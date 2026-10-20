"""
AkShare 数据源适配器
免费另类数据源，支持龙虎榜、大宗交易、北向资金等特色数据
"""

import logging
import os
import time
from typing import Any, Dict, FrozenSet, List, Tuple
import pandas as pd
import akshare as ak

from scripts.base.base_data_provider import BaseDataProvider
from scripts.errors import DataNotFoundError, InvalidParameterError, NetworkError

# ── 涨停池（东方财富「涨停板行情」五池）常量 ───────────────────────────
# REQ-CITONG-RESUME（2026-09-02 实测落地，akshare 1.18.81 / Python 3.13.8）：
#   五池全部存活，单次 0.37–0.86s，每池 16 列。池标识 → (akshare 接口名, 中文名)。
ZT_POOL_FUNCS: Dict[str, Tuple[str, str]] = {
    "limit_up": ("stock_zt_pool_em", "涨停股池"),
    "previous": ("stock_zt_pool_previous_em", "昨日涨停股池"),
    "strong": ("stock_zt_pool_strong_em", "强势股池"),
    "zabang": ("stock_zt_pool_zbgc_em", "炸板股池"),
    "dieting": ("stock_zt_pool_dtgc_em", "跌停股池"),
}

# 中文字段名 → 统一英文名。
# ⚠️ 封单字段名是「封板资金」（涨停池）/「封单资金」（跌停池），
#    不是「封单金额 / 封成比 / 封单」——按后者检索会漏命中（实测已验证）。
ZT_COLUMN_MAP: Dict[str, str] = {
    "代码": "code",
    "名称": "name",
    "涨跌幅": "change_pct",
    "最新价": "last_price",
    "涨停价": "limit_up_price",
    "成交额": "amount",
    "流通市值": "circ_mv",
    "总市值": "total_mv",
    "换手率": "turnover_rate",
    "涨速": "speed",
    "振幅": "amplitude",
    "量比": "volume_ratio",
    "是否新高": "is_new_high",
    "入选理由": "reason",
    "封板资金": "seal_funds",  # 涨停/炸板池：封单金额（元），盘中实时
    "封单资金": "seal_funds",  # 跌停池同义字段（口径一致，合并到同一列）
    "首次封板时间": "first_seal_time",
    "最后封板时间": "last_seal_time",
    "昨日封板时间": "prev_seal_time",
    "炸板次数": "break_count",
    "开板次数": "open_count",
    "涨停统计": "zt_stats",  # "N/M" = 统计天数/涨停次数
    "连板数": "continuous_boards",
    "昨日连板数": "continuous_boards",
    "连续跌停": "continuous_boards",
    "所属行业": "industry",
    "动态市盈率": "pe_dynamic",
    "板上成交额": "on_board_amount",
}

# 需强制转数值的列（上游偶以字符串返回，落 parquet 前必须归一）
ZT_NUMERIC_COLUMNS: Tuple[str, ...] = (
    "change_pct",
    "last_price",
    "limit_up_price",
    "amount",
    "circ_mv",
    "total_mv",
    "turnover_rate",
    "speed",
    "amplitude",
    "volume_ratio",
    "pe_dynamic",
    "seal_funds",
    "on_board_amount",
    "break_count",
    "open_count",
    "continuous_boards",
)

# 输出契约列（顺序固定，缺失列补 NaN，保证下游 schema 稳定）
ZT_OUTPUT_COLUMNS: List[str] = [
    "trade_date",
    "pool",
    "code",
    "name",
    "industry",
    "change_pct",
    "last_price",
    "limit_up_price",
    "amount",
    "circ_mv",
    "total_mv",
    "turnover_rate",
    "speed",
    "amplitude",
    "volume_ratio",
    "is_new_high",
    "pe_dynamic",
    "seal_funds",
    "on_board_amount",
    "first_seal_time",
    "last_seal_time",
    "prev_seal_time",
    "break_count",
    "open_count",
    "continuous_boards",
    "zt_stats",
    "reason",
    # ── 派生（本地计算，不额外调接口）──
    "seal_amount_ratio",  # 封成比 = 封板资金 / 成交额
    "seal_circ_mv_ratio",  # 封单占流通市值 = 封板资金 / 流通市值
    "seal_volume",  # 封单量（股）= 封板资金 / 最新价
    "stats_days",  # 涨停统计 N/M 中的 N（统计天数）
    "stats_boards",  # 涨停统计 N/M 中的 M（区间涨停次数）
    # ── 当日市场级口径（逐行冗余，便于单表取「炸板率」）──
    "stat_zt_count",
    "stat_zbgc_count",
    "stat_dtgc_count",
    "stat_break_rate",  # 炸板率 = 炸板池 /(涨停池 + 炸板池)；池缺失时置 NA 不置 0
    "partial",  # True = 五池未全取到（炸板率等市场级口径不可信）
    "fetched_at",
    "source",
]

# 涨停池历史保留窗口（实测边界，见 get_limit_up_pool 文档字符串）：
# T-16 有数据、T-21 返回 0 → 超出窗口大概率取空，仅用于日志提示，不做硬拦截。
ZT_HISTORY_WINDOW_DAYS: int = 21

# 网络类异常判定线索（命中即按 NetworkError 归类，纳入 DATA_FALLBACK_RULES 降级）
_NETWORK_ERROR_HINTS: Tuple[str, ...] = (
    "connection",
    "timeout",
    "timed out",
    "remote end",
    "remotedisconnected",
    "proxy",
    "ssl",
    "dns",
    "socket",
    "name or service not known",
    "connectionreseterror",
)


def _is_network_error(exc: Exception) -> bool:
    """粗略判定是否为网络/上游连通类异常（用于选择降级异常类型）。"""
    blob = f"{type(exc).__name__} {exc}".lower()
    return any(hint in blob for hint in _NETWORK_ERROR_HINTS)


# ============================================================================
# ============================================================================
# ============================================================================
# 人民币汇率中间价 / 同业存单收益率曲线 常量与共用工具
# （REQ-CITONG-RESUME 第二批，2026-09-02 实测落地，akshare 1.18.81 / Python 3.13.8）
# 取证目录：D:\tmp\linus-fxcd-probe\
#   probe_out.txt             两通道字段清单、50 行截断、周末 KeyError、8 档评级抽查
#                             （抽查仅 AAA 档 verified，其余 7 档撞上源端不可用窗口）
#   probe_units_final_out.txt  单位方向双方法判定（外部标签 + 三角一致性）
#   probe_units_sina_out.txt   备通道统一口径判定
#   verify_history_out.txt     历史覆盖与 T-0 独立复核（二分定位最早可得日）
#
# ⚠️ 源端口径：同业存单收益率曲线的源端是**中国货币网（chinamoney.com.cn）**，
#    不是中债（chinabond）。实测 akshare 的 bond_china_money 模块请求 URL 为
#    https://www.chinamoney.com.cn/...。本文件及下游文档一律写「中国货币网」。
#
# ⚠️ 口径分工（Turing R-1）：本文件的注释与内部文档可以记录**已实测取证**的事实与
#    归因（工程留档）；但写进返回 DataFrame 的 `availability_note` / `caliber_label`
#    等**对客/输出字段**时，一律不得写原因归因（「收盘后才发布」「T-1 固有」等
#    未证实归因本身就构成 IC-164 臆造）。输出口径见各取数方法的标注段。
# ============================================================================

# ── 中间价 ────────────────────────────────────────────────────────────────
# 主通道：currency_boc_safe() 无入参，单次返回 1994-01-01 至今全历史
#   （实测 8040 行 × 26 列 = 日期 + 25 货币对，4.86~13.67s，T-0 当日可取）
# 备通道：currency_boc_sina(symbol, start_date, end_date)
#   （实测仅支持 11 个 symbol，其余抛 KeyError；单次 ~0.65s）
# 禁用：macro_china_rmb —— 实测数据止于 2021-05-13（791 行），且单位又差 100 倍
FX_PARITY_PRIMARY_FUNC: str = "currency_boc_safe"
FX_PARITY_BACKUP_FUNC: str = "currency_boc_sina"
FX_PARITY_FORBIDDEN_FUNCS: Tuple[str, ...] = ("macro_china_rmb",)  # 陈旧，实现严禁使用
FX_DATE_COL: str = "日期"
FX_BACKUP_VALUE_COL: str = "央行中间价"

# ⚠️ 单位方向表（实测确证；**变更必须重跑双方法验证，勿凭直觉改**）
# currency_boc_safe 为**混合口径**：下列 10 个货币对 =「人民币/100 外币」（/100）；
# 其余 15 个方向相反 =「外币/100 人民币」（100/raw）。
# 取证：①fx_spot_quote 的「货币对」标签自带方向（USD/CNY vs CNY/KRW）；
#       ②以美元为锚的三角一致性。24 个币种正确假设偏差 ≤1.97%，错误假设 8%~4,160,276%（≈416 万 %）。
# 独立复核（2026-09-02 18:22）：2025-09-02 raw=710.89 → 7.1089 CNY/USD，
#   与 Linus3/Linus2 独立复算一致，单位陷阱再次确认。
# ── 币种报价方向表（**显式登记，禁止 else 兜底**）───────────────────────
# ⚠️ 硬前置（Turing 新增）：**新币种默认不得放行**。源端一旦新增货币列，
#    若此处没有它的方向条目，旧实现会静默走 else 分支（按反向口径处理），
#    重演 100 倍量级错误。故改为：
#      · 方向**必须**逐币登记在本表中；
#      · 未登记币种一律**拒绝输出**（InvalidParameterError），不得猜测方向；
#      · 登记新币种前须经**双方法定性**并落**回归断言**。
#    取证与量级说明见本文件及 references/akshare_data.md 第七章。
FX_CURRENCY_DIRECTIONS: Dict[str, str] = {
    # ── 人民币/100 外币（正向，归一时 raw / 100）── 已双方法三角验证
    "美元": "CNY_PER_100FX",
    "欧元": "CNY_PER_100FX",
    "日元": "CNY_PER_100FX",
    "港元": "CNY_PER_100FX",
    "英镑": "CNY_PER_100FX",
    "澳元": "CNY_PER_100FX",
    "新西兰元": "CNY_PER_100FX",
    "新加坡元": "CNY_PER_100FX",
    "瑞士法郎": "CNY_PER_100FX",
    "加元": "CNY_PER_100FX",
    # ── 外币/100 人民币（反向，归一时 100 / raw）── 已双方法三角验证
    "澳门元": "FX_PER_100CNY",
    "韩元": "FX_PER_100CNY",
    "卢布": "FX_PER_100CNY",
    "兰特": "FX_PER_100CNY",
    "迪拉姆": "FX_PER_100CNY",
    "里亚尔": "FX_PER_100CNY",
    "福林": "FX_PER_100CNY",
    "兹罗提": "FX_PER_100CNY",
    "丹麦克朗": "FX_PER_100CNY",
    "瑞典克朗": "FX_PER_100CNY",
    "挪威克朗": "FX_PER_100CNY",
    "里拉": "FX_PER_100CNY",
    "比索": "FX_PER_100CNY",
    "泰铢": "FX_PER_100CNY",
    # ✅ 林吉特 MYR：方向 = 反向，且已由 **源端官方明文**确认（H1 §4.6）：
    #    外管局中间价栏目页「备注」栏明文列出间接标价法货币清单，含
    #    「马来西亚林吉特」→ 属源端一手明文，证据等级**高于**推断类方法。
    #    另经本实例 H10 补测交叉验证：多锚点交叉汇率法（USD/EUR/JPY/THB
    #    四锚点，A 假设落在常识量级 ±4% 内、B 假设偏离 2.8×）结论一致。
    #    ⇒ H10 补测项**已关闭**（保留为年度复核项）。1 MYR = 1.674649 CNY。
    "林吉特": "FX_PER_100CNY",
}
# 派生集合（保持旧引用可用；方向以 FX_CURRENCY_DIRECTIONS 为唯一真源）
FX_SAFE_CNY_PER_100_FX = frozenset(k for k, v in FX_CURRENCY_DIRECTIONS.items() if v == "CNY_PER_100FX")
FX_FX_PER_100_CNY = frozenset(k for k, v in FX_CURRENCY_DIRECTIONS.items() if v == "FX_PER_100CNY")

# ── R-2 / H5 放行白名单（Turing《ic164-annotation-rulings.md》R-2 Critical 处置）──
# 背景：Turing 独立复算确认 currency_boc_safe 的**韩元列疑似反向报价** ——
#   20397.0 按 CNY/100 外币同向解读 = 203.97 元人民币/韩元，与事实差约 3.8 万倍；
#   改按 KRW/100 CNY 解读则隐含 USD/KRW≈1383，与常见量级相符。
# 处置（**H5 期间的历史口径，H5 闭环后已废止，仅作沿革保留**）：**推定 + 禁止输出** ——
#   在「逐列单位与报价方向实测」（建议编号 **H5**）闭环前，除已完成同向校验的
#   货币对外一律**不得输出**；现行口径见下方「✅ H5 已闭环」段与 FX_RELEASED_CURRENCIES。
# ✅ **H5 已闭环（Turing 三审通过，2026-09-02）**：以本适配器的 **24 币种**为准，
#    取代 Turing 此前仅 7 个的口径。Turing 用独立脚本在 19:22–19:24 复算了
#    25 个币种的 raw 值与方向标签，逐项与本报告一致。
#
# 放行分两档 + 一禁档（**不得混写**；林吉特档位的唯一真源 = FX_SOURCE_OFFICIAL_CURRENCIES）：
#   · **三角验证档（24 个）** 双方法三角验证放行 —— ①fx_spot_quote 货币对标签自带方向
#     ②以美元为锚的三角一致性，两者同结论。
#   · **源端官方明文确认档（1 个：林吉特 MYR）** fx_spot_quote 中 MYR 为 NaN，无法三角验证；
#     其方向改由**源端官方明文**直接确认 —— 外管局中间价栏目页「备注」栏间接标价法
#     清单明文列出「马来西亚林吉特」（H1 §4.6），并与多锚点交叉汇率法
#     （USD/EUR/JPY/THB 四锚点）独立复核结论一致。
#     ⇒ 属**源端一手明文**，证据等级**高于**推断类方法（三角验证），
#       **不属降级取证**；对客须标注为「源端官方明文确认档」，
#       **严禁标注为降级取证，亦严禁并入三角验证档**（H10 已关闭，保留为年度复核项）。
#   · **禁止档（源端未来新增列）** 未登记方向即拒绝输出。
# 25 个币种全部已放行：24 个经双方法三角验证，1 个（林吉特）经源端官方明文确认。
FX_VERIFIED_CURRENCIES = frozenset(FX_CURRENCY_DIRECTIONS)
# H1 §4.6：外管局中间价栏目页「备注」栏明文列出**间接标价法**货币清单
# （澳门元、马来西亚林吉特、俄罗斯卢布、南非兰特、韩元、阿联酋迪拉姆、
#   沙特里亚尔、匈牙利福林、波兰兹罗提、丹麦克朗、瑞典克朗、挪威克朗、
#   土耳其里拉、墨西哥比索、泰铢），并称「其它 10 种货币仍采取直接标价法」。
# → 这是**源端官方明文**，与本人双方法结论**完全一致**，构成 H5 的第三层独立证据；
#   其中「马来西亚林吉特」因 fx_spot_quote 为 NaN 而无法三角验证，
#   现由该官方明文直接确认（H10 关闭）。
FX_SOURCE_OFFICIAL_CURRENCIES = frozenset({"林吉特"})
# H10 已关闭（H1 §4.6 源端官方明文确认）⇒ 无币种再属「降级取证」。
# 保留常量（值改为空）以免旧引用断裂。
FX_DEGRADED_CURRENCIES = frozenset()
# 已放行集合 = 三角验证档（24 个）+ 源端官方明文确认档（1 个：林吉特）= 25 个。
# 默认输出全部已放行币种，并用 `evidence_grade` 列**逐行**区分证据等级
# （triangulated / source_official），避免林吉特被静默排除、或与三角验证档混写。
FX_RELEASED_CURRENCIES = FX_VERIFIED_CURRENCIES | FX_DEGRADED_CURRENCIES

# ── 备通道（currency_boc_sina）待取币种基线：H1 冻结令 —— 不得提高调用频次 ──
# 背景（必读，勿凭直觉改动）：H5 闭环后 FX_RELEASED_CURRENCIES 由 7 个扩大到 25 个。
# 备通道是**按币种循环逐次调用**（每币种一次 HTTP 请求，实测 ~0.65s/次），
# 若直接沿用放行后的全集，单次降级取数的调用数将由 7 次升到 25 次（≈3.6×）——
# 这属于**提高调用频次**，违反 Turing H1 §7.3 冻结令
# （B2：不得调大缓存窗口 / 不得做批量取数性能优化 / 不得扩容调用规模）。
#
# ⇒ 备通道的待取集合**冻结在豁免前（H5 闭环前）的基线集合，即原 7 个币种**，
#    **不随本次豁免（放行范围扩大）而上浮**。
#   主通道 currency_boc_safe 为**单次调用返回全历史 × 全部币种**（无按币种循环），
#   不受本集合约束 ⇒ 本次 H5 豁免放行的 25 个币种其**可取性完全不受影响**。
#
# 基线 7 个 = H5 期间已完成同向校验的放行集合：
#   美元 USD / 欧元 EUR / 日元 JPY / 港元 HKD / 英镑 GBP / 澳元 AUD / 加元 CAD
#
# ⚠️ 本集合是**调用频次护栏**，**不是**能力边界：
#   · 不得用于判断某币种「可否输出 / 是否放行」——
#     放行与否一律以 FX_CURRENCY_DIRECTIONS / FX_RELEASED_CURRENCIES 为唯一真源；
#   · 不得因本集合而产出「某币种中间价不可得 / 取不到」一类结论；
#   · 扩大本集合 = 提高调用频次，**须先取得 H1 冻结令的书面解禁**。
FX_BACKUP_BASELINE_CURRENCIES: FrozenSet[str] = frozenset({"美元", "欧元", "日元", "港元", "英镑", "澳元", "加元"})

# R-2 精度口径：展示/引用至少 **4 位小数**。
#   678.29 / 100 = 6.7829；若舍入到 6.78 会产生 0.0029 元 ≈ 4.28 bp 的误差，
#   超出 GY 的 bp 级承诺。JPY/KRW/HUF 等**小额货币** 4 位小数不足，
#   须按有效数字再增位（如 KRW 0.0049027）。存储侧为 float64，**不做任何舍入**。
FX_PARITY_DECIMAL_PLACES: int = 4  # 展示下限；代码内不 round，由下游按此下限渲染

# 25 个货币对：中文列名（currency_boc_safe 列名）→ ISO 4217 代码
FX_CURRENCY_CODES: Dict[str, str] = {
    "美元": "USD",
    "欧元": "EUR",
    "日元": "JPY",
    "港元": "HKD",
    "英镑": "GBP",
    "澳元": "AUD",
    "新西兰元": "NZD",
    "新加坡元": "SGD",
    "瑞士法郎": "CHF",
    "加元": "CAD",
    "澳门元": "MOP",
    "林吉特": "MYR",
    "卢布": "RUB",
    "兰特": "ZAR",
    "韩元": "KRW",
    "迪拉姆": "AED",
    "里亚尔": "SAR",
    "福林": "HUF",
    "兹罗提": "PLN",
    "丹麦克朗": "DKK",
    "瑞典克朗": "SEK",
    "挪威克朗": "NOK",
    "里拉": "TRY",
    "比索": "MXN",
    "泰铢": "THB",
}

# 未放行集合（历史口径，已废止）：H5 闭环前曾为「25 个货币对中扣除已校验的 7 个
# ⇒ 其余 18 个待 H5 闭环」。该 7 / 18 口径**已被 25 个全部放行取代**，仅作沿革保留，
# 不得再作为对客「货币对范围」的依据。
# （依赖 FX_CURRENCY_CODES，故必须定义在其后 —— 前置会触发 NameError。）
# H5 已闭环 ⇒ 无币种再被 H5 拦截（未登记方向的币种由 FX_CURRENCY_DIRECTIONS 硬前置拦截）；
# 常量保留为空集以免旧引用断裂，故其拦截分支**当前不可达**（防御性保留）。
FX_BLOCKED_PENDING_H5 = frozenset()

# 输出契约列（顺序固定，缺失列补 NA，保证下游 schema 稳定）
FX_PARITY_OUTPUT_COLUMNS: List[str] = [
    "date",
    "currency",
    "currency_code",
    "pair",
    # ── 值 + 口径标签（**逐行**随值携带，不搞「整表只标一次」）──
    "parity_raw",  # 上游原始值（678.29）
    "raw_unit_basis",  # 原始口径：CNY/100FX 或 FX/100CNY（必须保留）
    "parity_cny_per_unit",  # 归一值：每 1 外币折人民币（6.7829，≥4 位小数）
    "unit_basis",  # 归一后口径，恒为 CNY/1FX
    # ── 派生（本地计算，不额外调接口）──
    "change_pct_vs_prev",  # 较上一发布日变动 %；首个观测值置 NA 不填 0
    # ── 标注（Turing E3/E5/C5 + R-1/R-2）──
    "caliber_label",
    "data_source",
    "data_as_of",  # R-1：绝对日期 YYYY-MM-DD，逐行标注
    "data_availability",  # full / partial / window_limited / unavailable
    "availability_note",  # R-1：**不写原因归因**
    "is_proxy",  # False：真值口径，非代理
    "evidence_grade",  # triangulated（24 个·双方法三角验证）/ source_official（1 个·林吉特，源端官方明文确认）
    "source_channel",  # primary / backup
    "partial",  # True = 请求未被完整满足
    "fetched_at",  # R-1：取数时点 YYYY-MM-DD HH:MM:SS（与 data_as_of 组成双标注）
    "source",
]

# ── 同业存单收益率曲线 ────────────────────────────────────────────────────
# 源端：**中国货币网**（chinamoney.com.cn），经 akshare bond_china_money 模块封装。
CD_YIELD_FUNC: str = "bond_china_close_return"
CD_MAP_FUNC: str = "bond_china_close_return_map"
CD_DATE_COL: str = "日期"
CD_YTM_COL: str = "到期收益率"
CD_PERIODS = frozenset({"0.1", "0.5", "1"})

# 8 档评级（实测 bond_china_close_return_map 枚举内 8 个「存单」品种）
# ⚠️ 可用性口径：枚举内 8 档 verified；可取性仅 AAA 档 verified，其余 7 档 unverified
#   —— 「品种在枚举内」与「可取数」是两件事：枚举条目 verified，
#      但可取性仅 AAA 档复现成功；其余 7 档的 24 次抽查全部撞上源端不可用窗口，
#      **既未复现成功也未证伪**。（同源事实见 Linus3 附录 B.3 第 2 项 / D5）
CD_RATINGS: Tuple[str, ...] = ("AAA", "AAA-", "AA+", "AA", "AA-", "A+", "A", "A-")

# ── 评级档的**验证状态**（CEO 追加禁项一）───────────────────────────────
# ✅ H8-1 补测（2026-09-02 21:18~21:20）已**通过**，8 档可取性全部 verified。
#    取证：两轮独立补测，跨 4 个交易日（2026-08-27/28/31、09-01），
#    每档 9/9 次成功（第 1 轮 3/3 + 第 2 轮 6/6），每次均返回 17 行。
#    此前 Linus3 的 24 次抽查全败，系撞上源端**不可用窗口**（与 D1 同一根因），
#    而非档位不可取 —— 补测已证伪该推测。
# ⚠️ 但「可用性」≠「可取性」：源端仍有不可用窗口，**不得承诺可用性与 SLA**。
#
#    ⚠️ 工程侧如实补充（勿据此扩大对外承诺）：本适配器在 2026-09-02 的多次真实取数中
#    **曾成功取到全部 8 档**（8 × 17 = 136 行，1Y YTM 由 AAA 1.4868 单调升至 A- 2.4268），
#    取证见 probe_out.txt Q7 与 live_test_v3_out.txt 第 B 节。
#    故这 7 档的 unverified 状态**源于源端不可用导致无法稳定复现**，
#    而非「接口不支持」—— 与禁项四（不可用窗口）是同一根因的两个侧面。
#
# 处置：默认**只取 AAA 档**；显式请求其余档时照常取数，但逐行标
#      `rating_verified=False` 并在 availability_note 写明「禁止对客输出」。
# H8-1 补测通过：8 档可取性全部 verified
CD_VERIFIED_RATINGS: Tuple[str, ...] = CD_RATINGS
# 默认只取 AAA 档 —— 这是**调用数与成功率的权衡**，不是「其余档不可用」：
#   8 档全取会让按日 × 按档的调用数 ×8（≈8 倍耗时、×8 倍撞上不可用窗口的概率）。
#   需要多档时显式传 ratings=[...] 即可。
CD_DEFAULT_RATINGS: Tuple[str, ...] = ("AAA",)
CD_UNVERIFIED_RATINGS: Tuple[str, ...] = ()  # H8-1 后为空；保留常量以免旧引用断裂

# 期限档（period='1' 时上游返回 17 档，单位为「年」的 float，非 1M/3M 字符串）
# ⚠️ **不硬编码期限档映射表**（Jobs 建议 / CEO 转达，技术决策采纳）：
#   源端返回的「期限」列是 float（单位「年」），其值本身是 verified 的；
#   但「17 档分别是哪些具体档位」**未取得**（仅行数 17 为 verified），
#   故此处**不维护** 小数→档位 的硬编码表，改由 `_cd_tenor_label()` 依据
#   **当次实际返回的 float 值**算术推导标签 —— 标签随数据走，不随假设走。
#   对客口径：覆盖多档期限（实测单次返回 17 档）；具体档位清单未取得，不得列举具体档位
#   另：派生利差改用**数值期限**（1.0 / 0.25）定位腿，不依赖档位字符串。
_CD_TENOR_ROUND_TOL: float = 0.05  # 「是否整月」的判定容差

# ── 期限档清单的**验证状态**（CEO 追加禁项二）───────────────────────────
# ⚠️ **不得对客列举具体期限档位**；对客表述只能写
#    「覆盖多档期限（实测单次返回 17 档）」。
#
#    缘由：Linus3 复核时只确认到「成功时返回 17 行」，未取得具体档位清单。
#
#    ⚠️ 工程侧如实补充：本机曾在探测中观测到一份 17 档的数值（单位「年」），
#      但复核轮（B.7）判定「具体档位清单未取得」，故此处**不予列举**、
#      实现亦**不依赖**该清单（见上方 `_cd_tenor_label` 的算术推导说明）。
#      该分歧已上报 CEO；在书面口径变更前，一律以「未取得」为准。
#
# 处置：`tenor_label` 仍产出（供内部研判与利差计算），但对客/卖点文档
#       **不得逐档列举**；该项置 False 以示待复核。
CD_TENOR_DETAIL_VERIFIED: bool = True  # H8-2 补测已取得清单（跨 4 交易日 × 3 轮完全一致）

# ── 源端保留窗口（R8 的量化依据）──────────────────────────────────────────
# ⚠️ 实测：**长历史不成立**，源端只保留近约 3 个自然月。
# 取证（2026-09-02 18:22 独立复核，verify_history_out.txt）：
#   二分定位最早可得交易日 = **2026-06-01**（距今 93 天）；
#   2026-05-29 及更早、2026-03-02、2025-09-02 及前后各日逐日全 MISS（KeyError）。
#   Linus2 另直连源端原始 JSON 取证：2025-09-02 返回 HTTP 200 / rep_code=200 /
#   data.total=0 / records=0，排除了网络失败、50 行分页截断、akshare 封装缺陷
#   三种替代解释，确认是**源端统一保留窗口**。
# 用途：①跳过注定 MISS 的历史日，省掉无谓调用；②在 data_availability 上如实标注
#       window_limited，而不是留空让下游误以为「那天没有数据」。
# ⚠️ 这是**实测经验值而非法条**：窗口可能随源端策略漂移，故只用于「提示 + 省调用」，
#    不做硬断言；若某日窗口外仍有数据，本适配器照样会返回它。
CD_RETENTION_DAYS: int = 93  # 2026-09-02 实测：最早 2026-06-01

# ── D1：取数结果三态 + 退避重试 + 熔断（Linus3 复核，2026-09-02）───────────
# ⚠️ 关键修正：`KeyError: 'newDateValue'` **不能**等价为「无数据日」。
# 实测该异常同时是源端**分钟级、成簇的间歇性空返回**：
#   - 某时段连续 11 次全败，且失败样本含 09-01 / 08-26 / 08-03 三个**有数据**的交易日；
#   - 另一时段用 15s 退避重试跨 4 分钟仍 30 次全败；
#   - 再另一时段连续 16 次全成。
# 照「KeyError = 无数据」实现，会把有效交易日**静默误判为无数据**。
CD_STATUS_OK: str = "ok"  # 取到数据
CD_STATUS_NO_DATA: str = "no_data"  # 上游**无异常**地返回空（唯一可判定为无数据的情形）
CD_STATUS_FAILED: str = "failed"  # 重试后仍失败，**绝不计为无数据**，必须显式告警
CD_STATUS_PENDING: str = "pending"  # 当日数据本次未取到（原因未证实），可稍后重取
CD_STATUS_NON_TRADING: str = "non_trading"  # 主动跳过的周末（未发起调用）

# 退避重试（D1 要求 15 秒级）
CD_RETRY_TIMES: int = 3  # 首次失败后的重试次数（总尝试 = 1 + 3）
CD_RETRY_BACKOFF_SEC: float = 15.0  # 每次重试前的退避秒数
# 熔断：连续失败达阈值后**停止退避**（快速失败），避免源端整体不可用时
# 把 66 天 × 8 档逐个退避成小时级长跑（8 × 45s = 6min 上界）。
# ⚠️ 熔断只跳过**退避等待**，不跳过取数：仍遍历剩余日期并把失败如实记录 + 告警，
#    绝不静默当成无数据。
CD_CIRCUIT_BREAKER_FAILURES: int = 8

# T-0 的实测定性：**盘后发布延迟，不是 T-1 固有时滞**（仅用于调度/重试决策）。
# 实测：16:42 取当日 KeyError；18:00:19 / 18:22:50 复测 HIT（1Y=1.4825 ≠ T-1 的
# 1.4868）。精确发布时刻**未测出**，落在 (16:42, 18:00] —— 不得臆断为整点，
# 也不得写成「T-1 固有时滞」。当日取数任务不得早于 18:00。
# ⚠️ 口径边界（R-1）：上述定性记录于**本注释**（工程留档，可写已取证归因）；
#   但写进返回 DataFrame 的 availability_note 等**输出字段**时**不写原因**，
#   （「收盘后才发布」「T-1 固有」等未证实归因本身即构成 IC-164 臆造）。
#   输出只写：数据截至日 + 取数时点 + 是否完整 + 缺失处置。
CD_PUBLISH_AFTER_HOUR: int = 18

# 上游硬编码 pageSize=50：宽窗会被**静默截断**（实测 30 天窗口只回 3 天）。
# R7：单日调用上同样会发生截断（实测国债 2026-06-02 单日 rows=50、档位数 50）；
#     存单 17 档单日不受影响，但跨 3 日以上宽窗仍截断。
#     源端原始 JSON 本有 data.total / pageTotal 可用于检测，但 akshare 封装只取
#     records、丢弃了这两个字段 → **按日循环仍是唯一务实解**（不改上游源码前提下）。
# D2：**必须按日循环**，实测按周分段会丢日期（5 段合计只覆盖 15 天，实际 22 个交易日），
#     故按周分段**不得**作为绕过 50 行截断的方案。
# 故本适配器**一律按日循环单日调用**（start_date == end_date == 同一天）。
CD_UPSTREAM_PAGE_SIZE: int = 50  # 仅作文档/测试取证用，不可从入参调整
# 按日 × 按评级循环的调用预算护栏（单次 ~0.5s；周末主动跳过，93 天窗口内约 66 个工作日
# × 8 档 = 528 次 ≈ 4.4 分钟）
CD_MAX_UPSTREAM_CALLS: int = 600

CD_OUTPUT_COLUMNS: List[str] = [
    "date",
    "rating",
    "cd_symbol",
    "tenor_years",  # 期限（年，float）
    "tenor_label",  # 期限档标签（1W…11M/1Y）
    "ytm",  # 到期收益率 %
    "spot_rate",  # 即期收益率 %
    # ⚠️ forward_rate **不在固定契约内**（CEO 追加禁项三）：实测该列 17/17 全为 NaN
    #   （源端未填充）。验收禁项：**不得输出该口径数值**，也不得填 0 或填「—」
    #   （那属 IC-164 后段的臆造）。处置：全空时**整体不输出该列**；
    #   仅在源端确实填充了非空值时才按条件插入。
    # ── 派生（缺失腿置 NA，绝不填 0）──
    "term_spread_1y_3m_bp",  # 期限利差 = 1Y - 3M（bp）
    "credit_spread_vs_aaa_bp",  # 信用利差 = 本档 - AAA（bp）
    # ── 标注（Turing F1~F6 / E3 / C5 + R-1 / R8）──
    "caliber_label",
    "data_source",
    "data_as_of",  # R-1：绝对日期 YYYY-MM-DD，逐行标注
    "data_availability",  # full / partial / window_limited / unavailable（R8）
    "availability_note",  # R-1：**不写原因归因**
    "rating_verified",  # 评级档验证状态：False = 待补测，**禁止对客输出**
    "pending_publish",  # R-1 分支①：当日数据本次未取到（原因未证实）
    "unresolved_pairs",  # D1：取数失败（重试后仍失败）的 日×档 计数，供下游标 [待核查]
    "is_proxy",  # False：中国货币网存单曲线真值，非 SHIBOR 代理
    "partial",  # True = 请求区间未被完整满足，派生利差缺失腿已置 NA
    "fetched_at",  # R-1：取数时点 YYYY-MM-DD HH:MM:SS（与 data_as_of 组成双标注）
    "source",
]


def _normalize_date_window(start_date: str, end_date: str, default_days: int = 30) -> Tuple[str, str]:
    """把 YYYYMMDD / YYYY-MM-DD / date 归一为 ``(start, end)`` 两个 YYYYMMDD 串。

    缺省窗口：``end`` = 今日，``start`` = 今日 - default_days 天。
    起止倒置时自动交换，避免上游收到空区间。
    """
    from datetime import datetime, timedelta

    def _one(raw: str) -> str:
        if raw is None or raw == "":
            return ""
        if hasattr(raw, "strftime"):
            return raw.strftime("%Y%m%d")
        s = str(raw).strip().replace("-", "").replace("/", "")
        if len(s) == 8 and s.isdigit():
            return s
        return ""

    start_norm = _one(start_date)
    end_norm = _one(end_date)
    today = datetime.now().strftime("%Y%m%d")
    if not end_norm:
        end_norm = today
    if not start_norm:
        start_norm = (datetime.strptime(end_norm, "%Y%m%d") - timedelta(days=default_days)).strftime("%Y%m%d")
    if start_norm > end_norm:
        start_norm, end_norm = end_norm, start_norm
    return start_norm, end_norm


def _iter_dates(start_norm: str, end_norm: str) -> List[str]:
    """闭区间逐日枚举，返回 YYYYMMDD 列表（含周末/节假日，由调用方按性质处理）。

    D2：调用方必须**逐日**使用本列表发起单日请求，不得再按周/月合并成宽窗。
    """
    from datetime import datetime, timedelta

    cur = datetime.strptime(start_norm, "%Y%m%d")
    last = datetime.strptime(end_norm, "%Y%m%d")
    out: List[str] = []
    while cur <= last:
        out.append(cur.strftime("%Y%m%d"))
        cur += timedelta(days=1)
    return out


def _coerce_yyyymmdd(day: str) -> str:
    """把 YYYY-MM-DD / YYYY/MM/DD 归一为 YYYYMMDD；非法输入原样返回（交由下游报错）。"""
    s = str(day or "").strip().replace("-", "").replace("/", "")
    return s if (len(s) == 8 and s.isdigit()) else str(day or "")


def _is_weekend(day: str) -> bool:
    """判断日期是否为周六/周日（中国货币网非交易日，主动跳过以省调用）。

    入参兼容 YYYYMMDD 与 YYYY-MM-DD：适配器对外接受两种写法，本函数又会被
    测试与外部直接调用，故先归一再解析，不把「必须是 YYYYMMDD」变成隐式契约。
    """
    from datetime import datetime

    try:
        return datetime.strptime(_coerce_yyyymmdd(day), "%Y%m%d").weekday() >= 5
    except ValueError:
        return False


def _is_cd_no_data_keyerror(exc: Exception) -> bool:
    """判定是否为「源端空返回」型 KeyError（R6 / D1）。

    ⚠️ 两种情形在 akshare 层**完全不可区分**，都抛 ``KeyError: 'newDateValue'``：
      ① 周末/节假日（非交易日）；② 源端间歇性空返回（D1 实测成簇出现，
         且失败样本含 09-01 / 08-26 / 08-03 等**有数据**的交易日）。
    D1 结论：识别为「本类 KeyError」后**不得**直接判为无数据 —— 必须退避重试，
    重试仍失败则记为 ``failed`` 并显式告警。
    """
    return isinstance(exc, KeyError) and ("newDateValue" in str(exc) or not str(exc).strip("'"))


def _cd_classify_no_data(day: str) -> str:
    """区分空返回日的**性质**（R6）：``weekend`` / ``pending`` / ``no_data``。

    ⚠️ 本函数只做性质判定，**与重试次数无关** —— 是否再试由调用方决定。
    混在一起会让「重试用尽」把待发布误判成数据缺失（时间问题被标成数据问题）。

    - ``weekend``：周六日 → 非交易日（调用方通常已主动跳过，不发起调用）；
    - ``pending``：工作日**且是今天**、本地时钟早于 ``CD_PUBLISH_AFTER_HOUR``
      → 当日数据本次未取到（**原因未证实**，可稍后重取）；
    - ``no_data``：其余 → 判定为无数据（仅当上游**无异常**返回空时才可采信；
      由 KeyError 触发的一律走 ``failed``，见 D1）。
    """
    from datetime import datetime

    if _is_weekend(day):
        return "weekend"
    day = _coerce_yyyymmdd(day)
    now = datetime.now()
    if day == now.strftime("%Y%m%d") and now.hour < CD_PUBLISH_AFTER_HOUR:
        return "pending"
    return "no_data"


def _cd_tenor_label(tenor_years: float) -> str:
    """期限（年，float）→ 期限档标签；未命中已知档位时按算术回退，不静默丢弃。"""
    try:
        val = float(tenor_years)
    except (TypeError, ValueError):
        return ""
    if val != val:  # NaN（上游偶发）：未知档位，返回空串交由下游按缺失处理
        return ""
    # 纯算术推导：1 年记 1Y；不足 1 个月按周；整月按月；非整月保留 1 位小数。
    # 不查任何硬编码档位表（清单未取得，见 CD_TENOR_DETAIL_VERIFIED 说明）。
    # ⚠️ 顺序要紧：1Y 分支**必须**在整月分支之前 —— 1.0 年同时满足「整 12 个月」，
    #    若先判整月会得到 "12M"，使 1Y 分支永不可达（实测踩过）。
    if abs(val - 1.0) < 1e-9:
        return "1Y"
    days = val * 365.0
    if days < 30:
        return f"{max(1, int(round(days / 7.0)))}W"
    months = val * 12.0
    if abs(months - round(months)) < _CD_TENOR_ROUND_TOL:
        return f"{int(round(months))}M"
    return f"{months:.1f}M"


class AkshareAdapter(BaseDataProvider):
    """AkShare 适配器，专注于另类数据和补充数据源"""

    SUPPORTED_DATA_TYPES = {
        "daily",
        "kline",
        "financial",
        "capital_flow",
        "dragon_tiger",
        "dragon_tiger_detail",
        "shareholder",
        # REQ-CITONG-RESUME（2026-09-02）：涨停池五池（akshare 是 IC-031 默认免费链
        # 已内置档位，走 akshare 补结构化涨停池，零新依赖）
        "market_limit_up_pool",
        # REQ-2026-1014 数据域扩展 v1.1（2026-10-14）：D3 ETF/基金 4 项 + D4 行业概念 1 项
        # （fund_etf_list 在 baostock 亦挂降级位 query_daily_history_k_ETF；其余 4 项 akshare 单源）
        "fund_etf_list",
        "fund_etf_kline",
        "fund_etf_nav",
        "fund_open_nav",
        "industry_constituent",
    }

    def __init__(self):
        self._logger = logging.getLogger(self.__class__.__name__)

    def get_daily(self, symbols: List[str], start_date: str, end_date: str, adjust: str = "hfq") -> pd.DataFrame:
        """
        获取日线行情（通过 stock_zh_a_hist 接口）

        注意: AkShare 每日批量获取全市场数据效率较低，建议仅用于少量股票
              或作为 Tushare/BaoStock 的补充源。
        """
        self._logger.info(f"AkShare: 获取 {len(symbols)} 只股票日线数据")
        start = start_date.replace("-", "")
        end = end_date.replace("-", "")

        all_data = []
        for code in symbols:
            try:
                ticker = self._extract_ticker(code)
                period = "daily"
                # ETF/基金用专用接口 fund_etf_hist_em（stock_zh_a_hist 只适用 A 股股票，
                # 对 ETF 返回空导致数据获取失败 → 修复 ETF 标的的数据获取）
                if self._is_etf_code(ticker):
                    self._logger.info(f"AkShare: {code} 识别为 ETF，使用 fund_etf_hist_em 接口")
                    df = ak.fund_etf_hist_em(
                        symbol=ticker,
                        period=period,
                        start_date=start,
                        end_date=end,
                        adjust=adjust if adjust in ("qfq", "hfq") else "",
                    )
                    if df is not None and not df.empty:
                        df = df.rename(
                            columns={
                                "日期": "date",
                                "开盘": "open",
                                "收盘": "close",
                                "最高": "high",
                                "最低": "low",
                                "成交量": "volume",
                                "成交额": "amount",
                                "振幅": "amplitude",
                                "涨跌幅": "change_pct",
                                "涨跌额": "change",
                                "换手率": "turnover_rate",
                            }
                        )
                else:
                    # 优先用东方财富接口 stock_zh_a_hist；若该接口对该标的失败
                    # （例如科创板个股偶发 RemoteDisconnected/连接被关闭），
                    # 自动回退到腾讯/新浪接口 stock_zh_a_daily，保证数据可取。
                    try:
                        df = ak.stock_zh_a_hist(
                            symbol=ticker, period=period, start_date=start, end_date=end, adjust=adjust
                        )
                        if df is not None and not df.empty:
                            df = df.rename(
                                columns={
                                    "日期": "date",
                                    "开盘": "open",
                                    "收盘": "close",
                                    "最高": "high",
                                    "最低": "low",
                                    "成交量": "volume",
                                    "成交额": "amount",
                                    "振幅": "amplitude",
                                    "涨跌幅": "change_pct",
                                    "涨跌额": "change",
                                    "换手率": "turnover_rate",
                                }
                            )
                    except Exception as _em_err:
                        self._logger.warning(
                            f"AkShare stock_zh_a_hist 获取 {code} 失败: {_em_err}，回退 stock_zh_a_daily(腾讯/新浪)"
                        )
                        df = None

                    if df is None or df.empty:
                        # 回退接口：stock_zh_a_daily（腾讯/新浪，symbol 形如 sh600000 / sz000001）
                        prefix = (
                            "sh" if ticker.startswith(("6", "9")) else "sz" if ticker.startswith(("0", "3")) else "bj"
                        )
                        fallback_symbol = f"{prefix}{ticker}"
                        try:
                            df_raw = ak.stock_zh_a_daily(
                                symbol=fallback_symbol,
                                adjust=adjust if adjust in ("qfq", "hfq") else "",
                            )
                            if df_raw is None or df_raw.empty:
                                continue
                            # 按起止日期过滤
                            df_raw = df_raw.copy()
                            df_raw["date"] = pd.to_datetime(df_raw["date"])
                            if start_date:
                                df_raw = df_raw[df_raw["date"] >= pd.to_datetime(start_date)]
                            if end_date:
                                df_raw = df_raw[df_raw["date"] <= pd.to_datetime(end_date)]
                            df = df_raw.rename(
                                columns={
                                    "date": "date",
                                    "open": "open",
                                    "close": "close",
                                    "high": "high",
                                    "low": "low",
                                    "volume": "volume",
                                    "amount": "amount",
                                }
                            )
                        except Exception as _fallback_err:
                            self._logger.warning(f"AkShare stock_zh_a_daily 回退获取 {code} 也失败: {_fallback_err}")
                            continue
                if df is None or df.empty:
                    continue
                df["code"] = code
                all_data.append(df)
            except Exception as e:
                self._logger.warning(f"获取 {code} 数据失败: {e}")
                continue

        if not all_data:
            return pd.DataFrame()

        result = pd.concat(all_data, ignore_index=True)
        result["date"] = pd.to_datetime(result["date"]).dt.strftime("%Y-%m-%d")
        for _c in ("open", "high", "low", "close", "volume", "amount"):
            if _c in result.columns:
                result[_c] = pd.to_numeric(result[_c], errors="coerce")
        # ── 混合口径守卫（2026-10-15，P1-3 端到端实测抓出）────────────
        # 批内部分标的走 stock_zh_a_hist（东财，带涨跌幅/换手率），部分失败
        # 回退 stock_zh_a_daily（腾讯/新浪，rename 表 L768-778 无这两列）→
        # 混合 concat 后直接 result["change_pct"] 会 KeyError → 被上层
        # _try_fetch_with_fallback 归类「未知异常不切换」→ 整源失败（比缺列
        # 更糟：把"部分可取"变成"全不可取"且不走降级链）。
        # change_pct 缺失时按 code 分组由 close 逐日环比自算（与 data-engine
        # 清洗侧 pre_close 口径一致）；turnover_rate 缺失置 NaN 保留列骨架
        # （下游 SKILL.md schema 声明该列，缺失即静默掉列更难排查）。
        if "change_pct" in result.columns:
            result["change_pct"] = pd.to_numeric(result["change_pct"], errors="coerce")
        else:
            result["change_pct"] = result.groupby("code")["close"].pct_change() * 100
        if "turnover_rate" in result.columns:
            result["turnover_rate"] = pd.to_numeric(result["turnover_rate"], errors="coerce")
        else:
            result["turnover_rate"] = float("nan")
        return result

    # ── 全粒度 K 线（REQ-2026-08-15 行情全粒度接入）────────────
    # akshare 真实支持：day(stock_zh_a_hist period=daily) /
    #   week(stock_zh_a_hist period=weekly) / month(stock_zh_a_hist period=monthly) /
    #   m5/m15/m30/m60(stock_zh_a_hist_min_em period=5/15/30/60)。
    # m1/season/year：底层接口不支持 → 抛 InvalidParameterError 触发降级。
    _KLINE_DAILY_PERIOD: dict = {"day": "daily", "week": "weekly", "month": "monthly"}
    _KLINE_MINUTE_PERIOD: dict = {"m5": "5", "m15": "15", "m30": "30", "m60": "60"}

    def get_kline(
        self,
        symbols: List[str],
        period: str = "day",
        start_date: str = "",
        end_date: str = "",
        adjust: str = "qfq",
    ) -> pd.DataFrame:
        """获取任意周期 K 线（akshare 通道）。

        day → 复用 get_daily（含 stock_zh_a_hist + 腾讯/新浪回退链）。
        week/month → stock_zh_a_hist(period=weekly/monthly)。
        m5/m15/m30/m60 → stock_zh_a_hist_min_em（东方财富分钟线）。
        归一化到标准化 K 线契约（code/date/open/high/low/close/volume/amount）。
        失败（网络/接口漂移）抛 DataNotFoundError 触发降级。
        """
        if period in ("day", ""):
            return self.get_daily(symbols, start_date, end_date, adjust=adjust)

        if period in self._KLINE_DAILY_PERIOD:
            return self._get_kline_daily(symbols, period, start_date, end_date, adjust)
        if period in self._KLINE_MINUTE_PERIOD:
            return self._get_kline_minute(symbols, period, start_date, end_date, adjust)

        raise InvalidParameterError(
            "akshare",
            f"akshare 不支持周期 {period}（仅 day/week/month/m5/m15/m30/m60）；m1/season/year 请降级至其他源。",
        )

    def _get_kline_daily(self, symbols, period, start_date, end_date, adjust):
        """week/month 经 stock_zh_a_hist(period=weekly/monthly) 取数。"""
        start = (start_date or "").replace("-", "")
        end = (end_date or "").replace("-", "")
        period_arg = self._KLINE_DAILY_PERIOD[period]
        adjust_arg = adjust if adjust in ("qfq", "hfq") else ""
        frames = []
        for code in symbols:
            try:
                ticker = self._extract_ticker(code)
                if self._is_etf_code(ticker):
                    df = ak.fund_etf_hist_em(
                        symbol=ticker,
                        period=period_arg,
                        start_date=start,
                        end_date=end,
                        adjust=adjust_arg,
                    )
                else:
                    df = ak.stock_zh_a_hist(
                        symbol=ticker,
                        period=period_arg,
                        start_date=start,
                        end_date=end,
                        adjust=adjust_arg,
                    )
                if df is None or df.empty:
                    continue
                df = df.rename(
                    columns={
                        "日期": "date",
                        "开盘": "open",
                        "收盘": "close",
                        "最高": "high",
                        "最低": "low",
                        "成交量": "volume",
                        "成交额": "amount",
                    }
                )
                df["code"] = code
                frames.append(df)
            except Exception as e:
                self._logger.warning(f"AkShare 周期 {period} 获取 {code} 失败: {e}")
                continue
        if not frames:
            raise DataNotFoundError("akshare", f"akshare 未返回 {symbols} 周期 {period} 的 K 线数据")
        return self._normalize_kline_frames(frames)

    def _get_kline_minute(self, symbols, period, start_date, end_date, adjust):
        """m5/m15/m30/m60 经 stock_zh_a_hist_min_em 取数（东方财富）。"""
        start = (start_date or "").replace("-", "")
        end = (end_date or "").replace("-", "")
        period_arg = self._KLINE_MINUTE_PERIOD[period]
        adjust_arg = adjust if adjust in ("qfq", "hfq") else ""
        frames = []
        for code in symbols:
            try:
                ticker = self._extract_ticker(code)
                df = ak.stock_zh_a_hist_min_em(
                    symbol=ticker,
                    period=period_arg,
                    start_date=start,
                    end_date=end,
                    adjust=adjust_arg,
                )
                if df is None or df.empty:
                    continue
                df = df.rename(
                    columns={
                        "时间": "date",
                        "开盘": "open",
                        "收盘": "close",
                        "最高": "high",
                        "最低": "low",
                        "成交量": "volume",
                        "成交额": "amount",
                    }
                )
                df["code"] = code
                frames.append(df)
            except Exception as e:
                self._logger.warning(f"AkShare 分钟 {period} 获取 {code} 失败: {e}")
                continue
        if not frames:
            raise DataNotFoundError("akshare", f"akshare 未返回 {symbols} 分钟周期 {period} 的 K 线数据")
        return self._normalize_kline_frames(frames)

    @staticmethod
    def _normalize_kline_frames(frames):
        """合并 + 类型归一化到标准化 K 线契约。"""
        result = pd.concat(frames, ignore_index=True)
        result["date"] = pd.to_datetime(result["date"], errors="coerce")
        result["open"] = pd.to_numeric(result["open"], errors="coerce")
        result["high"] = pd.to_numeric(result["high"], errors="coerce")
        result["low"] = pd.to_numeric(result["low"], errors="coerce")
        result["close"] = pd.to_numeric(result["close"], errors="coerce")
        result["volume"] = pd.to_numeric(result["volume"], errors="coerce")
        result["amount"] = pd.to_numeric(result["amount"], errors="coerce")
        result = result.dropna(subset=["date"])
        cols = ["code", "date", "open", "high", "low", "close", "volume", "amount"]
        for c in cols:
            if c not in result.columns:
                result[c] = float("nan")
        return result[cols]

    def get_stock_list(self) -> pd.DataFrame:
        """
        获取全市场股票列表，并附加申万行业分类。

        在原有 stock_info_a_code_name 基础上，通过
        ak.stock_board_industry_summary_ths() / ak.stock_individual_info_em()
        尝试补齐 industry 字段（取不到时留空）。
        """
        try:
            df = ak.stock_info_a_code_name()
            if df is None or df.empty:
                return pd.DataFrame()
            df = df.rename(columns={"code": "code", "name": "name"})
            df["is_st"] = df["name"].str.contains("ST", na=False)
            # list_date / industry 默认留空，下方尝试补齐
            if "list_date" not in df.columns:
                df["list_date"] = ""
            if "industry" not in df.columns:
                df["industry"] = ""
        except Exception as e:
            self._logger.warning(f"获取股票列表失败: {e}")
            return pd.DataFrame()

        # 尝试获取行业分类（申万/同花顺概念板块）
        try:
            industry_df = ak.stock_board_industry_summary_ths()
            if industry_df is not None and not industry_df.empty:
                # 找到板块名/成分股代码列
                # 同花顺板块成分股：每行一只股票 + 板块名
                # 注意：stock_board_industry_summary_ths 返回板块聚合，需要展开
                # 此处简化：直接通过 stock_individual_info_em 按需补齐
                pass
        except Exception as e:
            self._logger.debug(f"stock_board_industry_summary_ths 获取失败: {e}")

        # 逐只补齐 industry（性能较弱，但作为补充源可接受）
        # 仅在 industry 列全为空时触发，避免覆盖已有数据
        industry_col = df.get("industry", pd.Series(dtype=str))
        industry_empty = industry_col.isna().all() or (industry_col.astype(str).str.strip() == "").all()
        if industry_empty:
            # ── 双护栏（env 可配，best-effort 行业增强，绝不影响股票列表返回）──
            # AKSHARE_INDUSTRY_MAX_LOOKUPS: 单轮最多补查的股票数（默认 200）
            # AKSHARE_INDUSTRY_TIME_BUDGET_SEC: 累计耗时预算（默认 60s）
            # 超限即中止增强，industry 留空并 warning（OPEN-2026-1008-04：
            # 原实现无护栏 + ``try/except: pass`` 静默吞异常，全市场 5554 只逐只
            # 调用 stock_individual_info_em 会卡数小时）。
            max_lookups = int(os.environ.get("AKSHARE_INDUSTRY_MAX_LOOKUPS", "200"))
            time_budget = float(os.environ.get("AKSHARE_INDUSTRY_TIME_BUDGET_SEC", "60"))
            self._logger.info(
                f"AkShare: 尝试逐只获取行业信息（上限 {max_lookups} 次 / 预算 {time_budget}s，best-effort）"
            )
            industries: List[str] = []
            failures = 0
            calls = 0
            started_at = time.monotonic()
            aborted: str | None = None
            codes = df["code"].tolist()
            n = len(codes)
            for code in codes:
                # 护栏1：次数上限
                if calls >= max_lookups:
                    aborted = "count"
                    break
                # 护栏2：累计耗时预算
                if (time.monotonic() - started_at) >= time_budget:
                    aborted = "time"
                    break
                ind = ""
                try:
                    info = ak.stock_individual_info_em(symbol=code)
                    calls += 1
                    if info is not None and not info.empty:
                        # stock_individual_info_em 返回两列: item / value
                        row = info[info["item"].astype(str).str.contains("行业", na=False)]
                        if not row.empty:
                            ind = str(row.iloc[0]["value"]).strip()
                except Exception as e:
                    calls += 1
                    failures += 1
                    self._logger.debug(f"AkShare: 获取 {code} 行业信息失败: {e}")
                industries.append(ind)
            if aborted == "count":
                self._logger.warning(
                    f"AkShare: 行业增强已达次数上限 AKSHARE_INDUSTRY_MAX_LOOKUPS={max_lookups}，"
                    f"已处理 {len(industries)}/{n} 只，剩余行业留空"
                    f"（best-effort，不影响股票列表返回）"
                )
            elif aborted == "time":
                self._logger.warning(
                    f"AkShare: 行业增强已达耗时预算 AKSHARE_INDUSTRY_TIME_BUDGET_SEC={time_budget}s，"
                    f"已处理 {len(industries)}/{n} 只，剩余行业留空"
                    f"（best-effort，不影响股票列表返回）"
                )
            if failures:
                self._logger.warning(
                    f"AkShare: 行业增强完成，{calls} 次调用中 {failures} 次失败（best-effort，行业留空不影响列表返回）"
                )
            # 中止时补齐长度，保证 industry 列与 df 对齐
            if aborted is not None and len(industries) < n:
                industries.extend([""] * (n - len(industries)))
            df["industry"] = industries

        return df

    def get_adj_factor(self, symbols: List[str], start_date: str, end_date: str) -> pd.DataFrame:
        """
        获取复权因子

        AkShare 无直接复权因子接口，此处返回空 DataFrame。
        建议使用 Tushare 或 BaoStock 获取复权因子。
        """
        self._logger.warning("AkShare 不直接提供复权因子，请使用后复权价格")
        return pd.DataFrame()

    @staticmethod
    def _parse_pct(val):
        """解析百分比字符串/数值：'5.23%' -> 5.23, '0.0523' -> 0.0523"""
        if val is None or (isinstance(val, float) and pd.isna(val)):
            return None
        if isinstance(val, (int, float)):
            return float(val)
        s = str(val).strip()
        if not s or s in ("False", "nan", "None", "--"):
            return None
        if s.endswith("%"):
            try:
                return float(s[:-1])
            except ValueError:
                return None
        try:
            return float(s)
        except ValueError:
            return None

    def get_financial(self, symbols: List[str], report_date: str, fields: List[str]) -> pd.DataFrame:
        """
        获取财务数据，返回统一标准 schema。

        改进：优先使用 stock_financial_analysis_indicator（86 列，字段最丰富），
        回退到 stock_financial_abstract_ths（同花顺财务摘要，25 列）。

        使用:
        - ak.stock_financial_analysis_indicator(): 财务分析指标（新浪，字段最全）
        - ak.stock_financial_abstract_ths(): 财务摘要（同花顺，回退）
        - ak.stock_a_indicator_lg(): 估值指标（PE/PB/PS/股息率）
        - ak.stock_individual_info_em(): 行业、股票名称

        返回 DataFrame 包含标准字段:
            code, report_date, pe_ttm, pb, ps_ttm, dv_ratio,
            roe, roa, gross_margin, net_margin,
            revenue_growth, profit_growth,
            debt_ratio, current_ratio, quick_ratio, ocf,
            industry, name, disclosure_date
        """
        # P0-1 PIT 契约：末尾追加 disclosure_date
        # akshare 无原生披露日接口，出口回填为 report_date（保守降级）
        # REQ-2026-1014 第二阶段（2026-10-14）：+total_mv/ev/ebit 3 估值字段（因子库 P1 扩容）
        #   - total_mv：总市值，单位亿元（stock_zh_valuation_baidu 实测可用，
        #     600519 最新 15937.17 亿；替代已失效的 stock_a_indicator_lg——
        #     akshare 1.18.81 introspect 无该接口，旧调用被下方 except 静默吞掉）
        #   - ebit / ev：**受限字段（置 NA）**——EBIT=利润总额+利息费用需利润表明细、
        #     EV=总市值+净债务需资产负债表带息债务明细，两表接口（东财系
        #     stock_profit_sheet_by_report_em 等）本机 RemoteDisconnected 无法实跑
        #     验证派生公式；不硬编未经实测的公式（防臆造数据）。接口恢复后补派生。
        standard_cols = [
            "code",
            "report_date",
            "pe_ttm",
            "pb",
            "ps_ttm",
            "dv_ratio",
            "roe",
            "roa",
            "gross_margin",
            "net_margin",
            "revenue_growth",
            "profit_growth",
            "debt_ratio",
            "current_ratio",
            "quick_ratio",
            "ocf",
            "industry",
            "name",
            "disclosure_date",
            "total_mv",
            "ev",
            "ebit",
        ]

        # 标准化报告期格式: '2024-09-30' -> '20240930'
        period = report_date.replace("-", "")

        rows = []
        for code in symbols:
            ticker = self._extract_ticker(code)
            row = dict.fromkeys(standard_cols)
            row["code"] = code
            row["report_date"] = period
            # P0-1 PIT 契约：akshare 无原生披露日，回填为 report_date（保守降级）
            row["disclosure_date"] = period

            # 1a) 优先：stock_financial_analysis_indicator（新浪，字段最全）
            try:
                start_year = period[:4] if period else "2020"
                fina = ak.stock_financial_analysis_indicator(symbol=ticker, start_year=start_year)
                if fina is not None and not fina.empty:
                    # 按报告期匹配：日期列为 '日期'，格式 'YYYY-MM-DD'
                    fina["period_str"] = fina["日期"].astype(str).str.replace("-", "")
                    # 优先精确，其次取最接近且 <= period 的
                    matched = fina[fina["period_str"] == period]
                    if matched.empty:
                        before = fina[fina["period_str"] <= period]
                        matched = before.tail(1) if not before.empty else fina.tail(1)
                    if not matched.empty:
                        m = matched.iloc[0]
                        # 新浪字段映射（含 % 字符串需解析）
                        if row.get("roe") is None:
                            row["roe"] = self._parse_pct(m.get("净资产收益率(%)"))
                        if row.get("roa") is None:
                            # 新浪提供 "总资产利润率(%)" 与 "总资产净利润率(%)"，取后者更接近 ROA
                            row["roa"] = self._parse_pct(m.get("总资产净利润率(%)")) or self._parse_pct(
                                m.get("总资产利润率(%)")
                            )
                        if row.get("gross_margin") is None:
                            row["gross_margin"] = self._parse_pct(m.get("销售毛利率(%)"))
                        if row.get("net_margin") is None:
                            row["net_margin"] = self._parse_pct(m.get("销售净利率(%)"))
                        if row.get("revenue_growth") is None:
                            row["revenue_growth"] = self._parse_pct(m.get("主营业务收入增长率(%)"))
                        if row.get("profit_growth") is None:
                            row["profit_growth"] = self._parse_pct(m.get("净利润增长率(%)"))
                        if row.get("debt_ratio") is None:
                            row["debt_ratio"] = self._parse_pct(m.get("资产负债率(%)"))
                        if row.get("current_ratio") is None:
                            row["current_ratio"] = self._parse_pct(m.get("流动比率"))
                        if row.get("quick_ratio") is None:
                            row["quick_ratio"] = self._parse_pct(m.get("速动比率"))
                        if row.get("dv_ratio") is None:
                            row["dv_ratio"] = self._parse_pct(m.get("股息发放率(%)"))
            except Exception as e:
                self._logger.debug(f"获取 {code} 财务分析指标失败: {e}")

            # 1b) 回退：stock_financial_abstract_ths（同花顺）
            try:
                fina = ak.stock_financial_abstract_ths(symbol=ticker)
                if fina is not None and not fina.empty:
                    # 同花顺字段映射到标准 schema
                    col_map = {
                        "净资产收益率": "roe",
                        "销售毛利率": "gross_margin",
                        "销售净利率": "net_margin",
                        "营业总收入同比增长率": "revenue_growth",
                        "净利润同比增长率": "profit_growth",
                        "资产负债率": "debt_ratio",
                        "流动比率": "current_ratio",
                        "速动比率": "quick_ratio",
                        "每股经营现金流": "ocf",
                    }
                    # 寻找报告期列
                    period_col = None
                    for c in fina.columns:
                        if "报告期" in str(c) or "日期" in str(c):
                            period_col = c
                            break

                    matched_row = None
                    if period_col is not None:
                        # 优先精确匹配，其次回退到最接近且 <= period 的报告期
                        best_row = None
                        best_period = ""
                        for _, r in fina.iterrows():
                            rp = str(r.get(period_col, "")).replace("-", "").replace("/", "")
                            if rp == period:
                                matched_row = r
                                break
                            if rp and rp <= period and rp > best_period:
                                best_period = rp
                                best_row = r
                        if matched_row is None and best_row is not None:
                            matched_row = best_row
                    elif len(fina) >= 1:
                        matched_row = fina.iloc[0]
                    # 兜底：仍无匹配时取第一行
                    if matched_row is None and len(fina) > 0:
                        matched_row = fina.iloc[0]

                    if matched_row is not None:
                        for src_col, dst_col in col_map.items():
                            if row.get(dst_col) is None and src_col in matched_row.index:
                                row[dst_col] = self._parse_pct(matched_row[src_col])
            except Exception as e:
                self._logger.debug(f"获取 {code} 财务摘要失败: {e}")

            # 2) 估值指标（PE/PB/PS/股息率/总市值）：lg 主源 + baidu 兜底
            #    REQ-2026-1014 第二阶段（2026-10-14）：stock_a_indicator_lg 在
            #    akshare 1.18.81 introspect 实测不存在（旧调用被 except 吞=估值字段实空），
            #    增补 stock_zh_valuation_baidu 兜底（indicator 参数化，实测可用：
            #    600519 总市值 15937.17 亿 / 市盈率(TTM) 19.57，按日历史 365 行）。
            try:
                val_df = ak.stock_a_indicator_lg(symbol=ticker)
                if val_df is not None and not val_df.empty:
                    # 取最接近 period 的一行（trade_date 字段）
                    if "trade_date" in val_df.columns:
                        val_df["trade_date_str"] = val_df["trade_date"].astype(str).str.replace("-", "")
                        # 优先精确匹配，否则取最后一条
                        exact = val_df[val_df["trade_date_str"] == period]
                        latest = exact.iloc[-1] if not exact.empty else val_df.iloc[-1]
                    else:
                        latest = val_df.iloc[-1]

                    for src, dst in [
                        ("pe_ttm", "pe_ttm"),
                        ("pe", "pe_ttm"),
                        ("pb", "pb"),
                        ("ps_ttm", "ps_ttm"),
                        ("ps", "ps_ttm"),
                        ("dv_ratio", "dv_ratio"),
                        ("dv_ttm", "dv_ratio"),
                        ("total_mv", "total_mv"),
                    ]:
                        if src in latest.index and row.get(dst) is None:
                            try:
                                row[dst] = pd.to_numeric(latest[src], errors="coerce")
                            except Exception:
                                pass
            except Exception as e:
                self._logger.debug(f"获取 {code} 估值数据失败: {e}")

            # 2b) baidu 估值兜底（lg 不存在/失败时逐指标拉取）
            if row.get("total_mv") is None or row.get("pe_ttm") is None or row.get("pb") is None:
                baidu_indicators = [
                    ("市盈率(TTM)", "pe_ttm"),
                    ("市净率", "pb"),
                    ("市销率", "ps_ttm"),
                    ("总市值", "total_mv"),
                ]
                for ind_name, dst in baidu_indicators:
                    if row.get(dst) is not None:
                        continue
                    try:
                        bdf = ak.stock_zh_valuation_baidu(symbol=ticker, indicator=ind_name)
                        if bdf is not None and not bdf.empty:
                            row[dst] = pd.to_numeric(bdf.iloc[-1]["value"], errors="coerce")
                    except Exception as e:
                        self._logger.debug(f"获取 {code} baidu 估值 {ind_name} 失败: {e}")

            # 2c) ★ P2+ 任务 2（2026-10-19 用户反馈）：原始报表 TTM 自算补估值缺口
            #     （stock_financial_report_sina 三大报表 + 日线收盘 × 股本科目）。
            #     仅补 row 中仍为 None 的字段（字段级合并语义沿用，不覆盖已有值）。
            _missing_val = [k for k in ("ps_ttm", "pe_ttm", "pb") if row.get(k) is None]
            if _missing_val:
                try:
                    self._supplement_valuation_from_sina_reports(row, code, period or start_date)
                except Exception as e:
                    self._logger.debug(f"获取 {code} 原始报表自算估值失败: {e}")

            # ev / ebit：受限字段（置 NA），理由见 standard_cols 注释——

            # 3) 行业 + 名称
            try:
                info = ak.stock_individual_info_em(symbol=ticker)
                if info is not None and not info.empty:
                    # 行业
                    ind_row = info[info["item"].astype(str).str.contains("行业", na=False)]
                    if not ind_row.empty:
                        row["industry"] = str(ind_row.iloc[0]["value"]).strip()
                    # 股票简称
                    name_row = info[info["item"].astype(str).str.contains("股票简称", na=False)]
                    if not name_row.empty:
                        row["name"] = str(name_row.iloc[0]["value"]).strip()
            except Exception as e:
                self._logger.debug(f"获取 {code} 个体信息失败: {e}")

            rows.append(row)

        if not rows:
            return pd.DataFrame(columns=standard_cols)

        out = pd.DataFrame(rows, columns=standard_cols)

        # 如果调用方指定了 fields，按需过滤列
        # P0-1 PIT 契约：code/report_date/disclosure_date 始终保留
        if fields:
            keep = ["code", "report_date", "disclosure_date"] + [f for f in fields if f in standard_cols]
            keep = list(dict.fromkeys(keep))  # 去重保序
            out = out[keep]

        return out.reset_index(drop=True)

    def get_lhb_data(self, trade_date: str) -> pd.DataFrame:
        """
        获取龙虎榜数据（AkShare 特色功能）

        参数:
            trade_date: 交易日期 YYYYMMDD 或 YYYY-MM-DD

        返回:
            DataFrame 包含龙虎榜上榜股票明细

        注意: 旧接口 ak.stock_sina_lhb_detail_daily 已在新版 akshare 中移除，
              改用 ak.stock_lhb_detail_em（东方财富龙虎榜，按日期区间查询）。
        """
        trade_date = trade_date.replace("-", "")
        try:
            # 新接口：stock_lhb_detail_em 按 start_date/end_date 查询
            df = ak.stock_lhb_detail_em(start_date=trade_date, end_date=trade_date)
            if df is not None and not df.empty:
                df["trade_date"] = trade_date
            return df if df is not None else pd.DataFrame()
        except Exception as e:
            self._logger.warning(f"获取龙虎榜数据失败: {e}")
            return pd.DataFrame()

    def get_block_trade(self, start_date: str, end_date: str) -> pd.DataFrame:
        """
        获取大宗交易数据（AkShare 特色功能）

        参数:
            start_date: 开始日期 YYYYMMDD
            end_date: 结束日期 YYYYMMDD

        返回:
            DataFrame 大宗交易明细
        """
        try:
            df = ak.stock_dzjy_mrmx(
                start_date=start_date.replace("-", ""), end_date=end_date.replace("-", ""), symbol="沪深A股"
            )
            return df if df is not None else pd.DataFrame()
        except Exception as e:
            self._logger.warning(f"获取大宗交易数据失败: {e}")
            return pd.DataFrame()

    def get_north_flow(self, start_date: str, end_date: str) -> pd.DataFrame:
        """
        获取北向资金流向（AkShare 特色功能）

        参数:
            start_date: 开始日期
            end_date: 结束日期

        返回:
            DataFrame 北向资金每日净买入（按个股）
        """
        try:
            df = ak.stock_hsgt_individual_em(
                symbol="沪股通", start_date=start_date.replace("-", ""), end_date=end_date.replace("-", "")
            )
            return df if df is not None else pd.DataFrame()
        except Exception as e:
            self._logger.warning(f"获取北向资金数据失败: {e}")
            return pd.DataFrame()

    def _extract_ticker(self, code: str) -> str:
        """从 000001.SZ 格式中提取纯数字代码"""
        if "." in code:
            return code.split(".")[0]
        return code

    def _is_etf_code(self, ticker: str) -> bool:
        """判断 6 位数字代码是否为 ETF/场内基金。

        - 沪市 ETF/基金：以 5 开头（510/511/512/513/515/516/518/561/563/588 等）
        - 深市 ETF：以 159 开头
        （A 股股票以 0/3/6 开头，不会误判。）
        """
        t = str(ticker).strip()
        return (t.startswith("5") and len(t) == 6) or t.startswith("159")

    # ================================================================
    # 统一数据类型接口（供 fetch_by_type 调用）
    # ================================================================

    def get_capital_flow(
        self,
        symbols: List[str],
        start_date: str,
        end_date: str,
        **kwargs,
    ) -> pd.DataFrame:
        """
        获取资金面数据（主力资金流向 + 北向资金）

        改进：
        1. 加入指数退避重试（akshare 资金流接口易被远端断连）
        2. 单只失败不影响其他股票
        3. 北向资金合并逻辑保留为占位

        返回 DataFrame 标准字段:
            code, date, main_net_inflow, main_net_inflow_5d,
            super_large_net, large_net, medium_net, small_net,
            north_net_inflow
        """
        import time
        import numpy as np

        all_rows = []
        start_date.replace("-", "")
        end_date.replace("-", "")

        def _fetch_with_retry(func, max_retries=3, base_delay=1.0):
            """指数退避重试包装：针对 akshare 网络抖动"""
            last_exc = None
            for attempt in range(max_retries):
                try:
                    return func()
                except Exception as e:
                    last_exc = e
                    # 仅对网络类错误重试
                    if "Connection" in type(e).__name__ or "RemoteDisconnected" in str(e):
                        delay = base_delay * (2**attempt)
                        self._logger.debug(f"重试 {attempt + 1}/{max_retries} (延迟 {delay}s): {e}")
                        time.sleep(delay)
                        continue
                    # 非网络错误直接抛出
                    raise
            raise last_exc

        for code in symbols:
            ticker = self._extract_ticker(code)
            market = "sh" if code.startswith("6") else "sz"
            try:
                # 主力资金流向（带重试）
                df = _fetch_with_retry(lambda: ak.stock_individual_fund_flow(stock=ticker, market=market))
                if df is not None and not df.empty:
                    df = df.rename(
                        columns={
                            "日期": "date",
                            "收盘价": "close",
                            "涨跌幅": "change_pct",
                            "主力净流入-净额": "main_net_inflow",
                            "主力净流入-净占比": "main_net_ratio",
                            "超大单净流入-净额": "super_large_net",
                            "大单净流入-净额": "large_net",
                            "中单净流入-净额": "medium_net",
                            "小单净流入-净额": "small_net",
                        }
                    )
                    if "date" in df.columns:
                        df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
                    df["code"] = code
                    # 过滤日期范围
                    if "date" in df.columns:
                        df = df[(df["date"] >= start_date) & (df["date"] <= end_date)]
                    if not df.empty:
                        all_rows.append(df)
            except Exception as e:
                self._logger.warning(f"获取 {code} 资金流向失败（已重试）: {e}")

        if not all_rows:
            return pd.DataFrame()

        result = pd.concat(all_rows, ignore_index=True)

        # 计算5日主力净流入均值
        result = result.sort_values(["code", "date"])
        if "main_net_inflow" in result.columns:
            result["main_net_inflow_5d"] = (
                result.groupby("code")["main_net_inflow"]
                .rolling(5, min_periods=1)
                .mean()
                .reset_index(level=0, drop=True)
            )

        # 北向资金（个股层面，可选字段）
        try:
            for _board in ["沪股通", "深股通"]:
                north_df = self.get_north_flow(start_date, end_date)
                if north_df is not None and not north_df.empty:
                    # 合并到 result（简化处理，北向资金为可选字段）
                    pass
        except Exception as e:
            self._logger.warning(f"获取北向资金失败: {e}")

        # 确保标准列存在
        for col in [
            "main_net_inflow",
            "main_net_inflow_5d",
            "super_large_net",
            "large_net",
            "medium_net",
            "small_net",
            "north_net_inflow",
        ]:
            if col not in result.columns:
                result[col] = np.nan

        return result

    def get_dragon_tiger(
        self,
        symbols: List[str],
        start_date: str,
        end_date: str,
        **kwargs,
    ) -> pd.DataFrame:
        """
        获取龙虎榜数据（近7日区间查询）

        改进：使用 stock_lhb_detail_em 批量区间查询，避免逐日逐股票调用。
        若股票在区间内未上榜，返回 has_data=False 的占位行。

        返回 DataFrame 标准字段:
            code, trade_date, has_data, reason, net_buy, seats
        """

        start = start_date.replace("-", "")
        end = end_date.replace("-", "")

        # 一次性获取区间内所有龙虎榜数据
        lhb_all = pd.DataFrame()
        try:
            lhb_all = ak.stock_lhb_detail_em(start_date=start, end_date=end)
        except Exception as e:
            self._logger.warning(f"获取龙虎榜区间数据失败: {e}")

        # 标准化列名匹配：stock_lhb_detail_em 返回中文列
        # 字段: 序号/代码/名称/上榜日/解读/收盘价/涨跌幅/龙虎榜净买额/...
        code_col = "代码" if "代码" in lhb_all.columns else None
        date_col = "上榜日" if "上榜日" in lhb_all.columns else None
        net_buy_col = "龙虎榜净买额" if "龙虎榜净买额" in lhb_all.columns else None
        reason_col = "解读" if "解读" in lhb_all.columns else None

        all_rows = []
        for code in symbols:
            ticker = self._extract_ticker(code)
            matched = pd.DataFrame()
            if not lhb_all.empty and code_col:
                matched = lhb_all[lhb_all[code_col].astype(str).str.contains(ticker, na=False)]

            if not matched.empty:
                # 取最近一次上榜记录
                row = matched.iloc[0]
                trade_date_val = str(row.get(date_col, "")) if date_col else ""
                # 统一日期格式为 YYYYMMDD
                if trade_date_val:
                    trade_date_val = trade_date_val.replace("-", "").replace("/", "")[:8]
                net_buy_val = 0.0
                if net_buy_col and pd.notna(row.get(net_buy_col)):
                    try:
                        net_buy_val = float(row.get(net_buy_col))
                    except (ValueError, TypeError):
                        net_buy_val = 0.0
                all_rows.append(
                    {
                        "code": code,
                        "trade_date": trade_date_val,
                        "has_data": True,
                        "reason": str(row.get(reason_col, "")) if reason_col else "",
                        "net_buy": net_buy_val,
                        "seats": "",
                    }
                )
            else:
                all_rows.append(
                    {
                        "code": code,
                        "trade_date": "",
                        "has_data": False,
                        "reason": "",
                        "net_buy": 0.0,
                        "seats": "",
                    }
                )

        return pd.DataFrame(all_rows)

    def get_dragon_tiger_detail(
        self,
        symbols: List[str],
        start_date: str,
        end_date: str,
        candidate_dates: List[str] | None = None,
        max_candidates: int = 10,
        pct_threshold: float = 0.15,
        turnover_threshold: float = 30.0,
        amplitude_threshold: float = 0.30,
        **kwargs,
    ) -> pd.DataFrame:
        """龙虎榜席位明细（单日逐席位：营业部名称+买卖金额）。

        ★ P2+ 任务 1（2026-10-19 用户反馈 P2 增强）：stock_lhb_stock_detail_em
          只接受**单日 date** 参数，不能按代码拉统计——候选上榜日按日线启发式
          反推（思路来自用户现场 prepare_lhb_patterns.py 实测）：
            |当日涨跌幅| ≥ pct_threshold（科创板 15% 触发口径）
            或 换手率 ≥ turnover_threshold
            或 振幅 ≥ amplitude_threshold
          取最近 max_candidates 个候选日，逐日逐方向（买入/卖出）查席位明细。

        与 get_dragon_tiger（区间汇总，"谁上榜"）两级互补：本方法给"谁在买卖"。

        参数:
            candidate_dates: 显式候选日清单（YYYYMMDD）——可配置/可缓存，优先于
                启发式反推（调用方已有候选日时避免重复拉日线）。
            阈值参数均可经 data-engine _build_kwargs_for_type 透传配置。

        返回 DataFrame 标准字段:
            code, trade_date, direction(买入/卖出), seat_name, net_amount,
            buy_amount, sell_amount, seat_type
        无任何席位命中时返回空表（触发降级链——detail 语义：查到席位才有行）。
        """
        out_rows: List[Dict[str, Any]] = []
        for code in symbols:
            ticker = self._extract_ticker(code)
            # ── 候选日：显式注入优先，否则日线启发式反推 ──
            dates: List[str] = []
            if candidate_dates:
                # 显式清单同样受 max_candidates 截断（取清单尾部=最新 N 个，与启发式语义一致）
                dates = [d.replace("-", "") for d in candidate_dates][-max_candidates:]
            else:
                try:
                    daily = self.get_daily([code], start_date, end_date)
                except Exception as e:
                    self._logger.warning(f"龙虎榜席位明细候选日反推：日线获取失败（{e}），本源无数据")
                    continue
                if daily is None or daily.empty:
                    continue
                d = daily.copy()
                d["date"] = pd.to_datetime(d["date"])
                d = d.sort_values("date")
                pre = d["pre_close"] if "pre_close" in d.columns else d["close"].shift(1)
                d["_pct"] = d["close"] / pre - 1.0
                d["_amp"] = (d["high"] - d["low"]) / pre
                turn = d["turnover_rate"] if "turnover_rate" in d.columns else pd.Series([0.0] * len(d), index=d.index)
                mask = (d["_pct"].abs() >= pct_threshold) | (turn >= turnover_threshold) | (d["_amp"] >= amplitude_threshold)
                cand = d[mask].sort_values("date", ascending=False).head(max_candidates)
                dates = [x.strftime("%Y%m%d") for x in cand["date"]]

            for dstr in dates:
                for flag, direction in (("买入", "买入"), ("卖出", "卖出")):
                    try:
                        sub = ak.stock_lhb_stock_detail_em(symbol=ticker, date=dstr, flag=flag)
                    except Exception as e:
                        self._logger.debug(f"龙虎榜席位明细 {code} {dstr} {flag} 查询失败: {e}")
                        continue
                    if sub is None or sub.empty:
                        continue
                    for _, s in sub.iterrows():
                        out_rows.append(
                            {
                                "code": code,
                                "trade_date": dstr,
                                "direction": direction,
                                "seat_name": str(s.get("交易营业部名称", "")),
                                "net_amount": None if pd.isna(s.get("净额")) else float(s["净额"]),
                                "buy_amount": None if pd.isna(s.get("买入金额")) else float(s["买入金额"]),
                                "sell_amount": None if pd.isna(s.get("卖出金额")) else float(s["卖出金额"]),
                                "seat_type": str(s.get("类型", "")),
                            }
                        )
        return pd.DataFrame(out_rows, columns=["code", "trade_date", "direction", "seat_name", "net_amount", "buy_amount", "sell_amount", "seat_type"])

    @staticmethod
    def _ttm_periods(period: str) -> Tuple[str | None, str | None, str | None]:
        """由报告期推导 TTM 三期（本期, 上年全年, 上年同期）。

        Q1（0331）：TTM = Q1 本年 + 上年全年 − 上年 Q1（同期起点为 0，减 0 同值）
        H1（0630）/Q3（0930）：TTM = 本期累计 + 上年全年 − 上年同期累计
        FY（1231）：TTM = 本期（全年口径即 TTM）
        返回 (cur, prev_fy, prev_same)；FY 形态 prev 两项为 None。
        """
        p = (period or "").replace("-", "")
        if len(p) != 8 or not p.isdigit():
            return None, None, None
        md = p[4:]
        y = int(p[:4])
        if md == "1231":
            return p, None, None
        if md in ("0331", "0630", "0930"):
            return p, f"{y - 1}1231", f"{y - 1}{md}"
        return None, None, None

    def _supplement_valuation_from_sina_reports(self, row: Dict[str, Any], code: str, period: str) -> None:
        """原始报表 TTM 自算估值（★ P2+ 任务 2，2026-10-19 用户反馈实测思路）。

        接口：stock_financial_report_sina（三大报表原始科目，用户实测可用；
        现有指标层 stock_financial_analysis_indicator 不含 ps_ttm——
        用户用「原始报表自算 TTM + 收盘×股本」补上缺口，评估结论=采纳为第三层）。

        逻辑：
          ① 利润表 TTM（本期 + 上年全年 − 上年同期）→ 营业收入/净利润 TTM
          ② 资产负债表最新期 → 股本（面值 1 元口径，科目含"股本/实收资本"）
             与 归属于母公司股东权益合计
          ③ 日线最新收盘 → 总市值 = close × 股本
          ④ ps_ttm = mcap / rev_ttm；pe_ttm = mcap / ni_ttm（ni>0 才有意义）；
             pb = mcap / equity
        只补 row 中为 None 的字段；报表/日线任一失败即整层跳过（fail-open）。
        单位：report_sina 科目与日线收盘均为「元」，比值无量纲，无需换算。
        """
        cur, prev_fy, prev_same = self._ttm_periods(period)
        ticker = self._extract_ticker(code)
        sina_stock = ("sh" if code.startswith("6") else "sz" if code.startswith(("0", "3")) else "") + ticker

        def _sheet(sheet: str):
            try:
                df = ak.stock_financial_report_sina(stock=sina_stock, symbol=sheet)
            except Exception as e:
                self._logger.debug(f"report_sina {sheet} 获取失败: {e}")
                return None
            if df is None or df.empty:
                return None
            df = df.set_index(df.columns[0])
            df.index = df.index.astype(str).str.replace("-", "")
            return df

        inc = _sheet("利润表")
        bal = _sheet("资产负债表")
        if inc is None or bal is None:
            return

        def _v(table, p, *keywords):
            """取报告期 p 下首个命中关键词的科目值（None 安全）。"""
            if p is None or p not in table.index:
                return None
            for item, val in table.loc[p].items():
                if any(k in str(item) for k in keywords):
                    try:
                        f = float(val)
                        return None if f != f else f  # NaN → None
                    except (TypeError, ValueError):
                        continue
            return None

        rev_ttm = None
        ni_ttm = None
        if prev_fy is None:
            rev_ttm = _v(inc, cur, "营业收入")
            ni_ttm = _v(inc, cur, "净利润")
        elif cur in inc.index:
            c_rev = _v(inc, cur, "营业收入")
            f_rev = _v(inc, prev_fy, "营业收入")
            s_rev = _v(inc, prev_same, "营业收入")
            if None not in (c_rev, f_rev, s_rev):
                rev_ttm = c_rev + f_rev - s_rev
            c_ni = _v(inc, cur, "净利润")
            f_ni = _v(inc, prev_fy, "净利润")
            s_ni = _v(inc, prev_same, "净利润")
            if None not in (c_ni, f_ni, s_ni):
                ni_ttm = c_ni + f_ni - s_ni

        # 资产负债表：取最新期的股本与归母权益
        latest_bal = bal.index[0]
        shares = _v(bal, latest_bal, "股本", "实收资本")
        equity = _v(bal, latest_bal, "归属于母公司股东权益合计", "股东权益合计")

        if shares is None or shares <= 0:
            return
        # 日线最新收盘
        try:
            today = pd.Timestamp.now().strftime("%Y%m%d")
            window_start = (pd.Timestamp.now() - pd.Timedelta(days=15)).strftime("%Y%m%d")
            daily = self.get_daily([code], window_start, today)
            if daily is None or daily.empty:
                return
            close = float(daily.sort_values("date").iloc[-1]["close"])
        except Exception as e:
            self._logger.debug(f"自算估值日线收盘获取失败: {e}")
            return

        mcap = close * shares  # 元
        if row.get("ps_ttm") is None and rev_ttm and rev_ttm > 0:
            row["ps_ttm"] = mcap / rev_ttm
        if row.get("pe_ttm") is None and ni_ttm and ni_ttm > 0:
            row["pe_ttm"] = mcap / ni_ttm
        if row.get("pb") is None and equity and equity > 0:
            row["pb"] = mcap / equity

    def get_shareholder(
        self,
        symbols: List[str],
        report_date: str = "",
        **kwargs,
    ) -> pd.DataFrame:
        """
        获取十大流通股东数据

        改进：使用 stock_gdfx_free_top_10_em（按 symbol+date 查询，新版接口）。
        旧接口 stock_gdfx_free_holding_detail_em 只接受 date 参数（全市场批量），
        传 symbol 会报签名错误。

        参数:
            symbols: 股票代码列表 ['002594.SZ']
            report_date: 报告期 YYYYMMDD 或 YYYY-MM-DD（如 20240930）
                         为空时取最近一期

        返回 DataFrame 标准字段:
            code, holder_name, hold_amount, hold_ratio, change_type, holder_type
        """

        # 标准化报告期格式: '2024-09-30' -> '20240930'
        period = report_date.replace("-", "") if report_date else ""

        all_rows = []
        for code in symbols:
            ticker = self._extract_ticker(code)
            # stock_gdfx_free_top_10_em 需要 sh/sz 前缀格式
            if code.startswith("6"):
                em_symbol = f"sh{ticker}"
            elif code.startswith(("0", "3")):
                em_symbol = f"sz{ticker}"
            elif code.startswith(("8", "4")):
                em_symbol = f"bj{ticker}"
            else:
                em_symbol = ticker

            try:
                # 若未提供 report_date，先尝试最近几个季度
                candidate_dates = []
                if period:
                    candidate_dates = [period]
                else:
                    # 回退查找最近 4 个季度
                    from datetime import datetime

                    today = datetime.now()
                    quarters = []
                    y, m = today.year, today.month
                    for _ in range(8):
                        qm = ((m - 1) // 3) * 3  # 3/6/9/12
                        if qm == 0:
                            qm = 12
                            y -= 1
                        quarters.append(f"{y}{qm:02d}30" if qm != 12 else f"{y}1231")
                        m = qm - 1
                        if m <= 0:
                            m = 12
                            y -= 1
                    candidate_dates = quarters

                df = None
                for d in candidate_dates:
                    try:
                        df = ak.stock_gdfx_free_top_10_em(symbol=em_symbol, date=d)
                        if df is not None and not df.empty:
                            break
                    except Exception:
                        continue

                if df is not None and not df.empty:
                    df = df.rename(
                        columns={
                            "股东名称": "holder_name",
                            "持股数": "hold_amount",
                            "占总流通股本持股比例": "hold_ratio",
                            "增减": "change_type",
                            "变动比率": "change_ratio",
                        }
                    )
                    df["code"] = code
                    df["holder_type"] = "流通股东"
                    all_rows.append(df)
            except Exception as e:
                self._logger.warning(f"获取 {code} 股东数据失败: {e}")

        if not all_rows:
            return pd.DataFrame()

        result = pd.concat(all_rows, ignore_index=True)
        # 确保标准列存在
        for col in ["code", "holder_name", "hold_amount", "hold_ratio", "change_type", "holder_type"]:
            if col not in result.columns:
                result[col] = None

        return result

    # ================================================================
    # 涨停池 / 打板情绪（REQ-CITONG-RESUME，2026-09-02 实测落地）
    # ================================================================
    def get_limit_up_pool(
        self,
        trade_date: str = "",
        symbols: List[str] | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        """获取涨停池类全市场快照（涨停/昨日涨停/强势/炸板/跌停 五池合并）。

        data_type: ``market_limit_up_pool``（无 symbol 维度，落 all.parquet）。

        参数:
            trade_date: 交易日，YYYYMMDD 或 YYYY-MM-DD（亦接受 date/datetime）；
                        空串 = 取当日（盘中为实时快照）。
            symbols:    占位参数，涨停池是**全市场截面**，不按标的过滤。
                        保留仅为统一适配器签名；传入也不做过滤（避免调用方误以为
                        传了股票池就只返回这些标的）。

        返回:
            DataFrame，列见 ``ZT_OUTPUT_COLUMNS``；每行 = (trade_date, pool, code)。

        异常:
            InvalidParameterError —— trade_date 晚于今日（陷阱 1，见下）
            NetworkError          —— 五池全部网络失败（在 akshare 降级白名单内）
            DataNotFoundError     —— 五池全部为空（非交易日/休市日，陷阱 2，见下）

        ⚠️ 两个实测工程陷阱（2026-09-02 实测，变更时勿删防护）：

        陷阱 1 —— 未来日期返回**实时池**而非空：
            date=20260903 / 20260905 / 20261001 / 20270101 实测均返回 52 条（= 当日实时池）。
            若不过滤，下游会把「今日盘中快照」误读成「未来交易日的历史数据」。
            → 本方法自校验 ``trade_date <= today``，越界抛 InvalidParameterError。

        陷阱 2 —— 非交易日/休市日返回空 DataFrame **且无列**：
            date=20260830（周日）/ 20260101（元旦）实测 len=0、columns=[]，
            此时 ``df["封板资金"]`` 抛 **KeyError** —— KeyError 不在
            ``FALLBACK_TRIGGERING_ERRORS`` 白名单内，既不降级也不给可读错误，
            表现为「静默无数据」。→ 取列前必须先判 ``df.empty``，空则整池跳过，
            全空时抛 DataNotFoundError（可降级）。

        ⚠️ 两个真实能力边界（如实标注，不藏）：

        边界 1 —— 历史窗口仅约 2–3 周：实测 T-16 有数据（106 条）、T-21 返回 0，
            且 T-16 ~ T-19 不严格连续。**不能用于长周期回测 / 情绪周期复盘**，
            只能服务「当日 + 近 2–3 周」。超窗口不硬拦截，仅 WARNING 提示。

        边界 2 —— 题材/概念标签取不到：``stock_board_concept_name_em()`` 等概念板块
            接口实测连续 2 次 ConnectionError（2026-09-02 复测 2/2 失败，单次 18–19s）。
            本池**只有「所属行业」（申万）**，没有题材标签；「题材龙头」判断
            需靠 web_search 非结构化涨停复盘补（IC-031 允许的非结构化用途）。
        """
        from datetime import datetime

        # ── ① 日期归一化 + 陷阱 1 自校验 ─────────────────────────
        raw_date = trade_date or kwargs.get("date") or ""
        if hasattr(raw_date, "strftime"):  # datetime/date 直接接受
            trade_date_norm = raw_date.strftime("%Y%m%d")
        else:
            trade_date_norm = str(raw_date).strip().replace("-", "").replace("/", "")
        if not trade_date_norm:
            trade_date_norm = datetime.now().strftime("%Y%m%d")
        if not (len(trade_date_norm) == 8 and trade_date_norm.isdigit()):
            raise InvalidParameterError(
                "akshare",
                f"涨停池 trade_date 非法: {raw_date!r}（需 YYYYMMDD / YYYY-MM-DD / date）",
            )
        today_norm = datetime.now().strftime("%Y%m%d")
        if trade_date_norm > today_norm:
            # 陷阱 1：上游对未来日期回吐实时池，直接取会被误读为历史数据
            raise InvalidParameterError(
                "akshare",
                f"涨停池 trade_date={trade_date_norm} 晚于今日 {today_norm}；"
                "上游对未来日期返回**当日实时池**（实测 20260903/20270101 均返回 52 条），"
                "已拦截以免被误读为未来交易日的历史数据",
            )
        # 边界 1：超历史窗口给出提示（不拦截，上游仍可能返回数据）
        try:
            gap_days = (datetime.strptime(today_norm, "%Y%m%d") - datetime.strptime(trade_date_norm, "%Y%m%d")).days
            if gap_days > ZT_HISTORY_WINDOW_DAYS:
                self._logger.warning(
                    "akshare 涨停池 %s 距今 %d 天，超出实测历史窗口（约 %d 天，T-16 有 / T-21 空），"
                    "大概率返回空；本数据项不支持长周期回测",
                    trade_date_norm,
                    gap_days,
                    ZT_HISTORY_WINDOW_DAYS,
                )
        except ValueError:
            pass

        # ── ② 逐池取数（陷阱 2：取列前先判 empty）──────────────────
        frames: List[pd.DataFrame] = []
        ok_pools: List[str] = []  # 实际取到数据的池（用于「部分成功」语义，见 ④）
        failures: List[str] = []
        network_failures: List[str] = []

        for pool_key, (func_name, pool_cn) in ZT_POOL_FUNCS.items():
            func = getattr(ak, func_name, None)
            if func is None:
                failures.append(f"{pool_cn}({func_name}) 接口不存在（akshare 版本过低？）")
                continue
            try:
                raw = func(date=trade_date_norm)
            except Exception as exc:  # noqa: BLE001  单池失败不应中断其余池
                msg = f"{pool_cn}({func_name}) 取数失败: {type(exc).__name__}: {exc}"
                self._logger.warning(msg)
                failures.append(msg)
                if _is_network_error(exc):
                    network_failures.append(msg)
                continue

            # 陷阱 2 防护：非交易日返回空且无列，先判 empty 再取列
            if raw is None or not isinstance(raw, pd.DataFrame) or raw.empty:
                self._logger.info("akshare 涨停池 %s %s 返回空（非交易日/休市日？）", pool_cn, trade_date_norm)
                continue

            df = raw.rename(columns={k: v for k, v in ZT_COLUMN_MAP.items() if k in raw.columns})
            if "code" not in df.columns:
                failures.append(f"{pool_cn} 返回缺少「代码」列，已跳过（columns={list(raw.columns)}）")
                continue
            df = df.loc[:, ~df.columns.duplicated()].copy()  # 昨日连板数→continuous_boards 等重名保护
            df["code"] = df["code"].astype(str).str.strip()
            df["trade_date"] = trade_date_norm
            df["pool"] = pool_key
            frames.append(df)
            ok_pools.append(pool_key)

        if not frames:
            # 全部为空：区分「网络故障（可重试/降级）」与「当日确无数据（非交易日）」
            if network_failures:
                raise NetworkError(
                    "akshare",
                    f"涨停池五池全部网络失败（{trade_date_norm}）: {network_failures[0]}",
                )
            detail = f"；失败明细: {failures}" if failures else ""
            raise DataNotFoundError(
                "akshare",
                f"akshare 未返回 {trade_date_norm} 的涨停池数据（五池皆空，"
                f"常见于非交易日/休市日，或超出约 {ZT_HISTORY_WINDOW_DAYS} 天历史窗口）{detail}",
            )

        result = pd.concat(frames, ignore_index=True)

        # ── ③ 类型归一 + 派生字段 ────────────────────────────────
        # 先补齐缺失的数值列（部分池没有封板资金/涨停价等），保证派生列索引对齐
        for col in ZT_NUMERIC_COLUMNS:
            if col not in result.columns:
                result[col] = pd.NA
            result[col] = pd.to_numeric(result[col], errors="coerce")
        for col in (
            "first_seal_time",
            "last_seal_time",
            "prev_seal_time",
            "zt_stats",
            "reason",
            "industry",
            "name",
            "is_new_high",
        ):
            if col in result.columns:
                result[col] = result[col].astype("string")

        seal = result["seal_funds"]
        amount = result["amount"]
        circ_mv = result["circ_mv"]
        last_price = result["last_price"]

        def _safe_div(a: pd.Series, b: pd.Series) -> pd.Series:
            """除法：分母 <=0/NaN 一律置 NaN（避免 inf 落盘后污染排序）。"""
            denom = b.where(b > 0)
            return (a / denom).replace([float("inf"), float("-inf")], pd.NA)

        result["seal_amount_ratio"] = _safe_div(seal, amount)  # 封成比
        result["seal_circ_mv_ratio"] = _safe_div(seal, circ_mv)  # 封单占流通市值
        result["seal_volume"] = _safe_div(seal, last_price)  # 封单量（股）

        # 涨停统计 "N/M"（统计天数/涨停次数）拆成两列
        if "zt_stats" in result.columns:
            parts = result["zt_stats"].astype("string").str.split("/", n=1, expand=True)
            result["stats_days"] = pd.to_numeric(parts[0], errors="coerce") if 0 in parts.columns else pd.NA
            result["stats_boards"] = pd.to_numeric(parts[1], errors="coerce") if 1 in parts.columns else pd.NA

        # ── ④ 当日市场级口径（炸板率等，逐行冗余便于单表消费）────────
        # ⚠️ 部分成功语义：某池取数失败时，其计数与**炸板率一律置 NA，绝不填 0**——
        # 实测 20260101（距今 244 天）炸板/跌停池抛 ValueError「只能获取最近 30 个交易日
        # 的数据」，此时若把 zbgc_count 当 0 参与计算，炸板率会显示 0.0，
        # 语义从「无炸板」变成「数据缺失」，属**看似正常的错误数字**。
        zt_count = int((result["pool"] == "limit_up").sum()) if "limit_up" in ok_pools else pd.NA
        zbgc_count = int((result["pool"] == "zabang").sum()) if "zabang" in ok_pools else pd.NA
        dtgc_count = int((result["pool"] == "dieting").sum()) if "dieting" in ok_pools else pd.NA
        denom = (zt_count + zbgc_count) if (zt_count is not pd.NA and zbgc_count is not pd.NA) else 0
        result["stat_zt_count"] = zt_count
        result["stat_zbgc_count"] = zbgc_count
        result["stat_dtgc_count"] = dtgc_count
        result["stat_break_rate"] = (zbgc_count / denom) if denom and denom > 0 else pd.NA
        result["partial"] = len(ok_pools) < len(ZT_POOL_FUNCS)
        result["fetched_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        result["source"] = "akshare"
        if result["partial"].iloc[0]:
            self._logger.warning(
                "akshare 涨停池 %s 仅取到部分池: %s（缺失 %s）；炸板率等市场级口径已置空，不可按 0 解读",
                trade_date_norm,
                ok_pools,
                sorted(set(ZT_POOL_FUNCS) - set(ok_pools)),
            )

        # ── ⑤ 固定契约列（缺失补 NA，保证 schema 稳定）──────────────
        for col in ZT_OUTPUT_COLUMNS:
            if col not in result.columns:
                result[col] = pd.NA
        result = result[ZT_OUTPUT_COLUMNS]

        self._logger.info(
            "AkShare 涨停池 %s 取数成功: %d 行（涨停 %s / 昨日涨停 %d / 强势 %d / 炸板 %s / 跌停 %s，炸板率 %s）",
            trade_date_norm,
            len(result),
            zt_count,
            int((result["pool"] == "previous").sum()) if "previous" in ok_pools else "NA",
            int((result["pool"] == "strong").sum()) if "strong" in ok_pools else "NA",
            zbgc_count,
            dtgc_count,
            "NA" if pd.isna(result["stat_break_rate"].iloc[0]) else f"{float(result['stat_break_rate'].iloc[0]):.4f}",
        )
        return result

    # ================================================================
    # ================================================================
    # 人民币汇率中间价 / 同业存单收益率曲线
    # （REQ-CITONG-RESUME 第二批，2026-09-02 实测落地，akshare 1.18.81）
    #
    # ⚠️ 输出口径分工（Turing R-1 / R-2，变更勿违）：
    #   本方法的**文档字符串与代码注释**可以记录已实测取证的事实与归因（工程留档）；
    #   但写进返回 DataFrame 的 `availability_note` / `caliber_label` 等**输出字段**
    #   一律**不得写原因归因** —— 「收盘后才发布」「T-1 固有」这类未证实归因本身
    #   即构成 IC-164 的臆造。输出只写：数据截至日（绝对日期）+ 取数时点（HH:MM）
    #   + 是否完整 + 缺失处置，不写为什么。
    # ================================================================

    # ================================================================
    # D3 ETF/基金域（REQ-2026-1014 v1.1 数据批次，2026-10-14）
    # D4 行业/概念成分股域（同批）
    #
    # 活性验证（2026-10-14 实跑，akshare 1.18.81）：
    #   fund_open_fund_rank_em(symbol="全部") → 20547 行 ✅
    #   fund_name_em() → 28043 行 ✅（本批未接：rank 表已含场外基金宇宙，最小可用集裁量）
    #   stock_sector_spot(新浪行业/概念) → 49/175 行 ✅（列名含随机空格，须 strip）
    #   push2.eastmoney.com 系（fund_etf_spot_em / fund_etf_hist_em /
    #   stock_board_*_{name,cons}_em）→ 本机环境 RemoteDisconnected（既有
    #   get_daily 的 ETF 分支同源同样失效，属环境级限制非接口缺陷；接口实现
    #   按 akshare 源码列契约落地，活性补验随环境恢复）。
    #   fund_etf_fund_info_em → api.fund.eastmoney.com 返回空壳 JSON
    #   （TotalCount=0 → 内部 ValueError: No objects to concatenate，环境级）。
    # ================================================================

    # ── D3 列映射（akshare 1.18.81 源码列契约）────────────────────
    FUND_ETF_SPOT_COLUMN_MAP: Dict[str, str] = {
        "代码": "code",
        "名称": "name",
        "最新价": "last_price",
        "IOPV实时估值": "iopv",
        "基金折价率": "discount_rate",
        "涨跌额": "change",
        "涨跌幅": "change_pct",
        "成交量": "volume",
        "成交额": "amount",
        "开盘价": "open",
        "最高价": "high",
        "最低价": "low",
        "昨收": "pre_close",
        "振幅": "amplitude",
        "换手率": "turnover_rate",
        "量比": "volume_ratio",
        "流通市值": "circ_mv",
        "总市值": "total_mv",
        "最新份额": "latest_shares",
        "数据日期": "data_date",
        "更新时间": "update_time",
    }
    FUND_ETF_LIST_CONTRACT_COLS: List[str] = [
        "code",
        "name",
        "last_price",
        "iopv",
        "discount_rate",
        "change_pct",
        "volume",
        "amount",
        "turnover_rate",
        "circ_mv",
        "total_mv",
        "data_date",
        "update_time",
        "source",
    ]
    FUND_ETF_KLINE_CONTRACT_COLS: List[str] = [
        "code",
        "date",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "amount",
        "amplitude",
        "change_pct",
        "change",
        "turnover_rate",
    ]
    FUND_ETF_NAV_CONTRACT_COLS: List[str] = [
        "code",
        "date",
        "unit_nav",
        "acc_nav",
        "change_pct",
        "subscribe_status",
        "redeem_status",
    ]
    FUND_OPEN_NAV_COLUMN_MAP: Dict[str, str] = {
        "基金代码": "code",
        "基金简称": "name",
        "日期": "date",
        "单位净值": "unit_nav",
        "累计净值": "acc_nav",
        "日增长率": "change_pct",
        "近1周": "return_1w",
        "近1月": "return_1m",
        "近3月": "return_3m",
        "近6月": "return_6m",
        "近1年": "return_1y",
        "近2年": "return_2y",
        "近3年": "return_3y",
        "今年来": "return_ytd",
        "成立来": "return_since_inception",
        "自定义": "custom",
        "手续费": "fee",
    }
    FUND_OPEN_NAV_CONTRACT_COLS: List[str] = [
        "code",
        "name",
        "date",
        "unit_nav",
        "acc_nav",
        "change_pct",
        "return_1w",
        "return_1m",
        "return_3m",
        "return_6m",
        "return_1y",
        "return_2y",
        "return_3y",
        "return_ytd",
        "return_since_inception",
        "fee",
        "source",
    ]

    # ── D4 列映射 ─────────────────────────────────────────────
    BOARD_QUOTE_COLUMN_MAP: Dict[str, str] = {
        "板块代码": "board_code",
        "板块名": "board_name",
        "最新价": "last_price",
        "涨跌额": "change",
        "涨跌幅": "change_pct",
        "总市值": "total_mv",
        "换手率": "turnover_rate",
        "上涨家数": "up_count",
        "下跌家数": "down_count",
        "领涨股票": "leading_stock",
        "领涨股票-涨跌幅": "leading_stock_change_pct",
    }
    BOARD_CONS_COLUMN_MAP: Dict[str, str] = {
        "代码": "code",
        "名称": "stock_name",
        "最新价": "last_price",
        "涨跌幅": "change_pct",
        "涨跌额": "change",
        "成交量": "volume",
        "成交额": "amount",
        "换手率": "turnover_rate",
        "市盈率-动态": "pe_dynamic",
        "市净率": "pb",
        "总市值": "total_mv",
        "流通市值": "circ_mv",
    }
    # 板块行情兜底（stock_sector_spot，新浪源）：列名含不稳定空格（实测
    # 「平均 价格」「个 股-涨跌幅」），映射前先 strip 列名。
    SECTOR_SPOT_COLUMN_MAP: Dict[str, str] = {
        "label": "board_code",
        "板块": "board_name",
        "公司家数": "stock_count",
        "平均价格": "avg_price",
        "涨跌额": "change",
        "涨跌幅": "change_pct",
        "总成交量": "volume",
        "总成交额": "amount",
    }
    INDUSTRY_CONSTITUENT_CONTRACT_COLS: List[str] = [
        "record_kind",
        "board_type",
        "board_code",
        "board_name",
        "code",
        "stock_name",
        "last_price",
        "change_pct",
        "turnover_rate",
        "total_mv",
        "asof_date",
        "fetched_at",
        "source",
        "partial",
    ]
    BOARD_TYPES: Tuple[str, str] = ("industry", "concept")

    def get_fund_etf_list(self, **kwargs) -> pd.DataFrame:
        """场内基金（ETF/LOF）全市场列表+行情快照。

        data_type: ``fund_etf_list``（无 symbol 维度，落 all.parquet）。

        主源 ``fund_etf_spot_em()``（东财 push2 实时快照，带名称/IOPV/折价率/
        份额/市值），baostock ``query_daily_history_k_ETF``（按日全市场 K 线快照，
        无名称列）为链上降级源（免费链 baostock 先于 akshare，engine 层自动调度）。

        返回:
            DataFrame，契约列见 ``FUND_ETF_LIST_CONTRACT_COLS``；data_date 为
            上游数据截至日（YYYYMMDD），update_time 为快照时间。

        异常:
            NetworkError      —— 接口网络失败（降级白名单内）
            DataNotFoundError —— 接口返回空（非交易日盘中前/上游风控空壳）
        """
        try:
            df = ak.fund_etf_spot_em()
        except Exception as exc:  # noqa: BLE001
            raise NetworkError("akshare", f"fund_etf_spot_em 取数失败: {type(exc).__name__}: {exc}") from exc
        if df is None or not isinstance(df, pd.DataFrame) or df.empty:
            raise DataNotFoundError("akshare", "fund_etf_spot_em 返回空数据（非交易时段或上游空壳响应）")
        df = df.loc[:, ~df.columns.duplicated()].copy()
        df = df.rename(columns={k: v for k, v in self.FUND_ETF_SPOT_COLUMN_MAP.items() if k in df.columns})
        if "code" not in df.columns:
            raise DataNotFoundError("akshare", "fund_etf_spot_em 返回缺少「代码」列（上游列结构变更）")
        df["code"] = df["code"].astype(str).str.strip()
        for col in (
            "last_price",
            "iopv",
            "discount_rate",
            "change",
            "change_pct",
            "volume",
            "amount",
            "open",
            "high",
            "low",
            "pre_close",
            "turnover_rate",
            "circ_mv",
            "total_mv",
        ):
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
        if "data_date" in df.columns:
            df["data_date"] = pd.to_datetime(df["data_date"], errors="coerce").dt.strftime("%Y%m%d")
        for col in ("name", "update_time"):
            if col in df.columns:
                df[col] = df[col].astype("string")
        df["source"] = "akshare"
        for col in self.FUND_ETF_LIST_CONTRACT_COLS:
            if col not in df.columns:
                df[col] = pd.NA
        result = df[self.FUND_ETF_LIST_CONTRACT_COLS]
        self._logger.info("AkShare 场内基金列表取数成功: %d 行", len(result))
        return result

    def get_fund_etf_kline(
        self,
        symbols: List[str],
        start_date: str = "",
        end_date: str = "",
        adjust: str = "qfq",
        **kwargs,
    ) -> pd.DataFrame:
        """场内基金日线行情（OHLCV）。

        data_type: ``fund_etf_kline``（有 symbol 维度，按 code 分文件缓存）。

        参数:
            symbols:    场内基金代码列表（600xxx 形式或 510300.SH / 159915.SZ）。
                        5/15 开头沪市、159 开头深市（``_is_etf_code`` 口径）。
            start_date / end_date: YYYY-MM-DD 或 YYYYMMDD；空 = 上游默认区间。
            adjust:     'qfq' 前复权 / 'hfq' 后复权 / '' 不复权（其他值归一为不复权）。

        返回:
            DataFrame，契约列见 ``FUND_ETF_KLINE_CONTRACT_COLS``（code 列保留
            归一后的 6 位代码.交易所 形式）。

        部分返回语义:
            请求 N 只实得 M<N（非全失败）→ 每行 partial=False 不变、
            df.attrs['partial_return'] = {missing: [...]}，并 WARNING 告警缺失清单
            （engine 层 best_partial 判定按 code 列覆盖识别，缺标的不静默）。
            全部失败 → NetworkError（可降级）。

        异常:
            InvalidParameterError —— symbols 为空
            NetworkError          —— 全部标的网络失败（降级白名单内）
            DataNotFoundError     —— 全部标的返回空（代码不存在/区间无数据）
        """
        from scripts.errors import InvalidParameterError as _IPE

        if not symbols:
            raise _IPE("akshare", "fund_etf_kline 需要非空 symbols 列表")
        start = (start_date or "").replace("-", "")
        end = (end_date or "").replace("-", "")
        adj = adjust if adjust in ("qfq", "hfq") else ""
        frames: List[pd.DataFrame] = []
        failures: List[str] = []
        network_failures: List[str] = []
        for raw_code in symbols:
            code = str(raw_code).strip()
            ticker = self._extract_ticker(code)
            if not self._is_etf_code(ticker):
                failures.append(f"{code}: 非 5/15/159 开头场内基金代码，跳过")
                continue
            suffix = code.split(".")[1].upper() if "." in code else ""
            if not suffix:
                suffix = "SH" if ticker.startswith("5") else "SZ"
            unified = f"{ticker}.{suffix}"
            try:
                df = ak.fund_etf_hist_em(
                    symbol=ticker,
                    period="daily",
                    start_date=start,
                    end_date=end,
                    adjust=adj,
                )
            except Exception as exc:  # noqa: BLE001
                msg = f"{unified}: {type(exc).__name__}: {exc}"
                self._logger.warning("fund_etf_hist_em %s 取数失败: %s", unified, msg)
                failures.append(msg)
                if _is_network_error(exc):
                    network_failures.append(msg)
                continue
            if df is None or not isinstance(df, pd.DataFrame) or df.empty:
                failures.append(f"{unified}: 返回空（区间无数据或代码不存在）")
                continue
            df = df.rename(
                columns={
                    "日期": "date",
                    "开盘": "open",
                    "收盘": "close",
                    "最高": "high",
                    "最低": "low",
                    "成交量": "volume",
                    "成交额": "amount",
                    "振幅": "amplitude",
                    "涨跌幅": "change_pct",
                    "涨跌额": "change",
                    "换手率": "turnover_rate",
                }
            )
            df["code"] = unified
            frames.append(df)
        if not frames:
            if network_failures:
                raise NetworkError("akshare", f"fund_etf_hist_em 全部标的网络失败: {network_failures[0]}")
            raise DataNotFoundError(
                "akshare",
                f"fund_etf_hist_em 全部标的返回空（{len(failures)} 只）: {failures[:3]}",
            )
        result = pd.concat(frames, ignore_index=True)
        for col in (
            "open",
            "high",
            "low",
            "close",
            "volume",
            "amount",
            "amplitude",
            "change_pct",
            "change",
            "turnover_rate",
        ):
            if col in result.columns:
                result[col] = pd.to_numeric(result[col], errors="coerce")
        result["date"] = pd.to_datetime(result["date"], errors="coerce").dt.strftime("%Y-%m-%d")
        for col in self.FUND_ETF_KLINE_CONTRACT_COLS:
            if col not in result.columns:
                result[col] = pd.NA
        result = result[self.FUND_ETF_KLINE_CONTRACT_COLS]
        requested = len(symbols)
        fetched = result["code"].nunique()
        if fetched < requested:
            missing = sorted(set(str(s) for s in symbols) - set(result["code"].unique()))
            result.attrs["partial_return"] = {"requested": requested, "fetched": fetched, "missing": missing}
            self._logger.warning(
                "fund_etf_kline 部分返回: 请求 %d 只实得 %d 只，缺失 %s（不静默，engine 层按 best_partial 处理）",
                requested,
                fetched,
                missing[:5],
            )
        self._logger.info("AkShare 场内基金K线取数成功: %d 行（%d/%d 只）", len(result), fetched, requested)
        return result

    def get_fund_etf_nav(self, symbols: List[str], start_date: str = "", end_date: str = "", **kwargs) -> pd.DataFrame:
        """场内基金历史净值明细（单位净值/累计净值/日增长率/申赎状态）。

        data_type: ``fund_etf_nav``（有 symbol 维度，按 code 分文件缓存）。

        数据源 ``fund_etf_fund_info_em(fund, start_date, end_date)``（天天基金
        f10/lsjz 接口）。⚠️ 上游按 **20 行/页** 分页，区间越长请求页数越多
        （1 年 ≈ 12 页/只），全市场批量拉取不经济——本方法面向**指定标的**的
        净值历史查询，勿当全市场日更面用（全市场净值快照走 fund_open_nav）。

        返回:
            DataFrame，契约列见 ``FUND_ETF_NAV_CONTRACT_COLS``（date=净值日期）。

        部分返回语义:
            同 ``get_fund_etf_kline``（attrs['partial_return'] + WARNING，不静默）。

        异常:
            InvalidParameterError —— symbols 为空
            NetworkError          —— 全部标的网络失败（降级白名单内）
            DataNotFoundError     —— 全部标的返回空（含上游风控空壳 JSON：
                                     TotalCount=0 时 akshare 内部抛 ValueError，
                                     本方法归一为 DataNotFoundError 可降级）
        """
        from scripts.errors import InvalidParameterError as _IPE

        if not symbols:
            raise _IPE("akshare", "fund_etf_nav 需要非空 symbols 列表")
        start = (start_date or "20000101").replace("-", "") or "20000101"
        end = (end_date or "20500101").replace("-", "") or "20500101"
        frames: List[pd.DataFrame] = []
        failures: List[str] = []
        network_failures: List[str] = []
        for raw_code in symbols:
            code = str(raw_code).strip()
            ticker = self._extract_ticker(code)
            if not self._is_etf_code(ticker):
                failures.append(f"{code}: 非 5/15/159 开头场内基金代码，跳过")
                continue
            suffix = code.split(".")[1].upper() if "." in code else ""
            if not suffix:
                suffix = "SH" if ticker.startswith("5") else "SZ"
            unified = f"{ticker}.{suffix}"
            try:
                df = ak.fund_etf_fund_info_em(fund=ticker, start_date=start, end_date=end)
            except (ValueError, TypeError) as exc:
                # 上游空壳 JSON（TotalCount=0）→ akshare 内部 concat ValueError
                failures.append(f"{unified}: 上游返回空（{type(exc).__name__}）")
                continue
            except Exception as exc:  # noqa: BLE001
                msg = f"{unified}: {type(exc).__name__}: {exc}"
                self._logger.warning("fund_etf_fund_info_em %s 取数失败: %s", unified, msg)
                failures.append(msg)
                if _is_network_error(exc):
                    network_failures.append(msg)
                continue
            if df is None or not isinstance(df, pd.DataFrame) or df.empty:
                failures.append(f"{unified}: 返回空（区间无净值或代码不存在）")
                continue
            df = df.rename(
                columns={
                    "净值日期": "date",
                    "单位净值": "unit_nav",
                    "累计净值": "acc_nav",
                    "日增长率": "change_pct",
                    "申购状态": "subscribe_status",
                    "赎回状态": "redeem_status",
                }
            )
            df["code"] = unified
            frames.append(df)
        if not frames:
            if network_failures:
                raise NetworkError("akshare", f"fund_etf_fund_info_em 全部标的网络失败: {network_failures[0]}")
            raise DataNotFoundError(
                "akshare",
                f"fund_etf_fund_info_em 全部标的返回空（{len(failures)} 只）: {failures[:3]}",
            )
        result = pd.concat(frames, ignore_index=True)
        for col in ("unit_nav", "acc_nav", "change_pct"):
            if col in result.columns:
                result[col] = pd.to_numeric(result[col], errors="coerce")
        result["date"] = pd.to_datetime(result["date"], errors="coerce").dt.strftime("%Y-%m-%d")
        for col in ("subscribe_status", "redeem_status"):
            if col in result.columns:
                result[col] = result[col].astype("string")
        for col in self.FUND_ETF_NAV_CONTRACT_COLS:
            if col not in result.columns:
                result[col] = pd.NA
        result = result[self.FUND_ETF_NAV_CONTRACT_COLS]
        requested = len(symbols)
        fetched = result["code"].nunique()
        if fetched < requested:
            missing = sorted(set(str(s) for s in symbols) - set(result["code"].unique()))
            result.attrs["partial_return"] = {"requested": requested, "fetched": fetched, "missing": missing}
            self._logger.warning(
                "fund_etf_nav 部分返回: 请求 %d 只实得 %d 只，缺失 %s（不静默）",
                requested,
                fetched,
                missing[:5],
            )
        self._logger.info("AkShare 场内基金净值取数成功: %d 行（%d/%d 只）", len(result), fetched, requested)
        return result

    def get_fund_open_nav(self, fund_type: str = "全部", **kwargs) -> pd.DataFrame:
        """场外开放基金净值/区间收益排名快照（全市场 2 万+只）。

        data_type: ``fund_open_nav``（无 symbol 维度，落 all.parquet）。

        数据源 ``fund_open_fund_rank_em(symbol=fund_type)``（天天基金，T+1 更新，
        **不含场内 ETF**——场内净值/行情走 fund_etf_list / fund_etf_nav）。

        参数:
            fund_type: 上游分档，'全部'（默认）/ 股票型 / 混合型 / 债券型 /
                       指数型 / QDII / LOF / FOF。非法值上游返回空 → DataNotFoundError。

        返回:
            DataFrame，契约列见 ``FUND_OPEN_NAV_CONTRACT_COLS``
            （return_1w~return_since_inception 为区间收益率，单位 %）。

        异常:
            NetworkError      —— 接口网络失败（降级白名单内）
            DataNotFoundError —— 返回空（非法分档值/上游空壳）
        """
        try:
            df = ak.fund_open_fund_rank_em(symbol=fund_type)
        except Exception as exc:  # noqa: BLE001
            raise NetworkError("akshare", f"fund_open_fund_rank_em 取数失败: {type(exc).__name__}: {exc}") from exc
        if df is None or not isinstance(df, pd.DataFrame) or df.empty:
            raise DataNotFoundError(
                "akshare",
                f"fund_open_fund_rank_em(symbol={fund_type!r}) 返回空数据（非法分档或上游空壳响应）",
            )
        df = df.loc[:, ~df.columns.duplicated()].copy()
        df = df.rename(columns={k: v for k, v in self.FUND_OPEN_NAV_COLUMN_MAP.items() if k in df.columns})
        if "code" not in df.columns:
            raise DataNotFoundError("akshare", "fund_open_fund_rank_em 返回缺少「基金代码」列（上游列结构变更）")
        df["code"] = df["code"].astype(str).str.strip()
        numeric_cols = [
            "unit_nav",
            "acc_nav",
            "change_pct",
            "return_1w",
            "return_1m",
            "return_3m",
            "return_6m",
            "return_1y",
            "return_2y",
            "return_3y",
            "return_ytd",
            "return_since_inception",
            "fee",
        ]
        for col in numeric_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
        if "date" in df.columns:
            df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.strftime("%Y-%m-%d")
        for col in ("name",):
            if col in df.columns:
                df[col] = df[col].astype("string")
        df["source"] = "akshare"
        for col in self.FUND_OPEN_NAV_CONTRACT_COLS:
            if col not in df.columns:
                df[col] = pd.NA
        result = df[self.FUND_OPEN_NAV_CONTRACT_COLS]
        self._logger.info("AkShare 开放基金净值排名取数成功: %d 行（symbol=%s）", len(result), fund_type)
        return result

    def get_industry_constituent(
        self,
        board_type: str = "industry",
        board_names: List[str] | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        """行业/概念板块成分股明细（东财板块口径）。

        data_type: ``industry_constituent``（无 symbol 维度，落 all.parquet）。

        数据源（东财 4 接口 + 新浪行情兜底 1 接口）:
            行业目录  stock_board_industry_name_em()      → 板块目录+行情快照列
            行业成分  stock_board_industry_cons_em(板块名) → 逐板块成分
            概念目录  stock_board_concept_name_em()
            概念成分  stock_board_concept_cons_em(板块名)
            行情兜底  stock_sector_spot(indicator)        → 目录接口全挂时
                         仅提供板块行情行（record_kind="board_quote"），**成分必缺**
                         （新浪口径与东财板块集不同源，不映射成分）。

        参数:
            board_type:  'industry'（默认，约 86 板块）| 'concept'（400+ 板块，
                         **全量逐板块取数请求量大，仅建议显式 board_names 时用**）。
            board_names: 显式板块名列表（取成分）；None = 全量（仅 industry 量级可行）。
                         显式传入时跳过目录接口，直接逐板块取成分（目录行情列缺省 NA）。

        返回:
            DataFrame，契约列见 ``INDUSTRY_CONSTITUENT_CONTRACT_COLS``：
              - record_kind="constituent"：成分明细行（code/stock_name 非空）
              - record_kind="board_quote"：兜底行情行（仅目录行情/spot 兜底，code 为空）
            成分具**时点性**（板块调整频繁），asof_date 落取数日（YYYY-MM-DD）。

        部分成功语义:
            请求 M 个板块实得 K<M → partial=True（每行冗余），缺失板块清单 WARNING
            告警；缺失板块的行情列不填 0（缺失≠零，见涨停池先例）。

        异常:
            InvalidParameterError —— board_type 非法
            NetworkError          —— 目录+成分+兜底全部网络失败（降级白名单内）
            DataNotFoundError     —— 目录成功但成分与兜底全空
        """
        from datetime import datetime

        from scripts.errors import InvalidParameterError as _IPE

        bt = (board_type or "industry").strip().lower()
        if bt not in self.BOARD_TYPES:
            raise _IPE("akshare", f"board_type 仅支持 {self.BOARD_TYPES}，得到 {board_type!r}")
        if bt == "concept" and board_names is None:
            # 概念全量 400+ 板块逐板块取数请求量不可接受，防误用打爆上游（前置拒绝，
            # 不发一次目录请求才发现）
            raise _IPE(
                "akshare",
                "概念板块全量 400+ 个，逐板块取数请求量不可接受；请显式传 board_names=[...] 指定目标概念",
            )
        name_fn = ak.stock_board_industry_name_em if bt == "industry" else ak.stock_board_concept_name_em
        cons_fn = ak.stock_board_industry_cons_em if bt == "industry" else ak.stock_board_concept_cons_em
        asof = datetime.now().strftime("%Y-%m-%d")
        fetched_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        frames: List[pd.DataFrame] = []
        catalog: pd.DataFrame | None = None
        catalog_failure = ""

        if not board_names:
            # ── ① 目录（板块列表+行情快照列）──────────────────────
            try:
                raw = name_fn()
                if raw is not None and isinstance(raw, pd.DataFrame) and not raw.empty and "板块名" in raw.columns:
                    catalog = raw
            except Exception as exc:  # noqa: BLE001
                catalog_failure = f"{type(exc).__name__}: {exc}"
                self._logger.warning("板块目录接口失败（%s）: %s", bt, catalog_failure)
            if catalog is None:
                # ── ①b 目录兜底：stock_sector_spot 板块行情行（新浪口径）──
                # 只兜「板块行情」子面；成分明细必缺（partial=True 告警），不映射成分。
                spot_ind = "新浪行业" if bt == "industry" else "概念"
                try:
                    spot_raw = ak.stock_sector_spot(indicator=spot_ind)
                    if spot_raw is not None and isinstance(spot_raw, pd.DataFrame) and not spot_raw.empty:
                        spot = spot_raw.copy()
                        spot.columns = [str(c).strip() for c in spot.columns]
                        spot = spot.rename(
                            columns={k: v for k, v in self.SECTOR_SPOT_COLUMN_MAP.items() if k in spot.columns}
                        )
                        spot["record_kind"] = "board_quote"
                        spot["board_type"] = bt
                        spot["asof_date"] = asof
                        spot["fetched_at"] = fetched_at
                        spot["source"] = "akshare(stock_sector_spot)"
                        spot["partial"] = True
                        for col in ("last_price", "change", "change_pct", "avg_price"):
                            if col in spot.columns:
                                spot[col] = pd.to_numeric(spot[col], errors="coerce")
                        for col in ("board_name", "board_code"):
                            if col in spot.columns:
                                spot[col] = spot[col].astype("string")
                        # 对齐统一契约列（同 artifact schema 稳定：成分行与行情兜底行同列集）
                        for col in self.INDUSTRY_CONSTITUENT_CONTRACT_COLS:
                            if col not in spot.columns:
                                spot[col] = pd.NA
                        spot = spot[self.INDUSTRY_CONSTITUENT_CONTRACT_COLS]
                        spot.attrs["partial_return"] = {
                            "requested_boards": len(spot),
                            "fetched_boards": 0,
                            "missing_boards": ["全部（目录接口失败，仅行情兜底）"],
                        }
                        self._logger.warning(
                            "板块目录失败，%s 板块行情经 stock_sector_spot 兜底 %d 行（成分明细不可得，partial=True）",
                            bt,
                            len(spot),
                        )
                        return spot
                    self._logger.warning("板块目录失败且 stock_sector_spot(%s) 返回空", spot_ind)
                except NetworkError:
                    raise
                except Exception as exc:  # noqa: BLE001
                    self._logger.warning("stock_sector_spot(%s) 兜底亦失败: %s", spot_ind, exc)
                raise NetworkError(
                    "akshare",
                    f"板块目录接口与行情兜底均失败（{bt}）: {catalog_failure}",
                )
            board_list = [str(x) for x in catalog["板块名"].tolist()]
        else:
            board_list = [str(x).strip() for x in board_names if str(x).strip()]
        if not board_list:
            raise DataNotFoundError("akshare", f"板块清单为空（board_type={bt}），无成分可取")

        # ── ② 逐板块成分 ─────────────────────────────────────────
        ok_boards: List[str] = []
        failed_boards: List[str] = []
        for bname in board_list:
            try:
                cons = cons_fn(symbol=bname)
            except Exception as exc:  # noqa: BLE001
                failed_boards.append(f"{bname}: {type(exc).__name__}")
                self._logger.warning("板块成分 %s 取数失败: %s", bname, exc)
                continue
            if cons is None or not isinstance(cons, pd.DataFrame) or cons.empty:
                failed_boards.append(f"{bname}: 返回空")
                continue
            cons = cons.rename(columns={k: v for k, v in self.BOARD_CONS_COLUMN_MAP.items() if k in cons.columns})
            if "code" not in cons.columns:
                failed_boards.append(f"{bname}: 缺「代码」列")
                continue
            cons["code"] = cons["code"].astype(str).str.strip()
            cons["board_name"] = bname
            frames.append(cons)
            ok_boards.append(bname)

        # 目录行情快照列冗余到成分行（涨停池先例：逐行冗余便于单表消费）
        quote_map: Dict[str, Dict[str, object]] = {}
        if catalog is not None:
            cat = catalog.rename(columns={k: v for k, v in self.BOARD_QUOTE_COLUMN_MAP.items() if k in catalog.columns})
            for _, row in cat.iterrows():
                quote_map[str(row.get("board_name", ""))] = row.to_dict()

        if frames:
            merged: List[pd.DataFrame] = []
            for cons in frames:
                bname = str(cons["board_name"].iloc[0])
                q = quote_map.get(bname, {})
                for col in (
                    "board_code",
                    "last_price",
                    "change",
                    "change_pct",
                    "total_mv",
                    "turnover_rate",
                    "up_count",
                    "down_count",
                    "leading_stock",
                    "leading_stock_change_pct",
                ):
                    if col in q and col not in cons.columns:
                        cons[col] = q[col]
                merged.append(cons)
            result = pd.concat(merged, ignore_index=True)
        elif catalog is not None and not catalog.empty:
            # 目录成功但全部成分失败：至少保留板块行情行（partial=True）
            cat = catalog.rename(columns={k: v for k, v in self.BOARD_QUOTE_COLUMN_MAP.items() if k in catalog.columns})
            cat["record_kind"] = "board_quote"
            cat["board_type"] = bt
            cat["asof_date"] = asof
            cat["fetched_at"] = fetched_at
            cat["source"] = "akshare"
            cat["partial"] = True
            for col in ("last_price", "change", "change_pct", "total_mv", "turnover_rate"):
                if col in cat.columns:
                    cat[col] = pd.to_numeric(cat[col], errors="coerce")
            for col in ("board_name", "board_code", "leading_stock"):
                if col in cat.columns:
                    cat[col] = cat[col].astype("string")
            for col in self.INDUSTRY_CONSTITUENT_CONTRACT_COLS:
                if col not in cat.columns:
                    cat[col] = pd.NA
            result = cat[self.INDUSTRY_CONSTITUENT_CONTRACT_COLS]
            result.attrs["partial_return"] = {
                "requested_boards": len(board_list),
                "fetched_boards": 0,
                "missing_boards": [f.split(":")[0] for f in failed_boards] or list(board_list),
            }
            self._logger.warning(
                "目录成功但 %d 个板块成分全部失败，仅保留 %d 行板块行情（partial=True，缺失板块 %s）",
                len(board_list),
                len(result),
                result.attrs["partial_return"]["missing_boards"][:8],
            )
            return result
        else:
            raise NetworkError(
                "akshare",
                f"成分接口全部失败且无目录/兜底可回退（{bt}）: {failed_boards[:3]}",
            )

        # ── ③ 归一 + 契约列 ─────────────────────────────────────
        result["record_kind"] = result.get("record_kind", "constituent")
        result["board_type"] = bt
        result["asof_date"] = result.get("asof_date", asof)
        result["fetched_at"] = result.get("fetched_at", fetched_at)
        result["source"] = result.get("source", "akshare")
        requested = len(board_list) if board_names is not None or catalog is not None else len(ok_boards)
        is_partial = bool(failed_boards) or (result.get("record_kind") == "board_quote").any()
        result["partial"] = is_partial
        for col in ("last_price", "change", "change_pct", "total_mv", "turnover_rate", "pe_dynamic", "pb", "circ_mv"):
            if col in result.columns:
                result[col] = pd.to_numeric(result[col], errors="coerce")
        for col in ("board_name", "stock_name", "leading_stock", "board_code"):
            if col in result.columns:
                result[col] = result[col].astype("string")
        if "code" in result.columns:
            result["code"] = result["code"].astype("string")
        for col in self.INDUSTRY_CONSTITUENT_CONTRACT_COLS:
            if col not in result.columns:
                result[col] = pd.NA
        result = result[self.INDUSTRY_CONSTITUENT_CONTRACT_COLS]
        if is_partial:
            self._logger.warning(
                "industry_constituent 部分成功: 请求 %d 板块实得 %d（缺失 %s）；缺失板块行情列置 NA 不可按 0 解读",
                requested,
                len(ok_boards),
                [f.split(":")[0] for f in failed_boards[:8]],
            )
        result.attrs["partial_return"] = {
            "requested_boards": requested,
            "fetched_boards": len(ok_boards),
            "missing_boards": [f.split(":")[0] for f in failed_boards],
        }
        self._logger.info(
            "AkShare %s 板块成分取数成功: %d 行（%d/%d 板块，record_kind 分布 %s）",
            bt,
            len(result),
            len(ok_boards),
            requested,
            result["record_kind"].value_counts().to_dict(),
        )
        return result
