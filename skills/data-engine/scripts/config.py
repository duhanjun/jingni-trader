"""
数据引擎专属配置
大部分全局配置从 master 继承，此处仅保留数据引擎特有设置
"""

from __future__ import annotations

import os
import logging
from typing import List, Dict


logger = logging.getLogger("data-engine.config")


# ── 系统支持的全部数据源（REQ-2026-08-14 实施：移除 neodata，恢复 9 旧源 + 接入 westock）──
# ⚠️ Damon 2026-08-14 最新拍板（最终版）：
#   neodata 离开 workbuddy 无法使用 → 数据层不接入 neodata（取数路径中不得出现）；
#   恢复 9 个旧 adapter（akshare/baostock/gm/ifind/tdxquant/tushare/websearch/wind/xtquant），
#   并新增 westock（腾讯公网直连免费源）；最终 11 个 backend = westock + local + 9 旧源。
# 默认免费链（5 源，按优先级降级）：local → westock → baostock → akshare → websearch。
#   ⚠️ local 是本地数据缓存，优先级高于 westock（Damon 确认）；
#   tushare 从免费链移除，移入按需调用组（见 PAID_OR_SPECIAL_BACKENDS）；
#   gm/xtquant/tdxquant/wind/ifind 亦属按需调用组，注册可用但不在默认链（避免默认链
#   引发现金/终端依赖），由用户对话或 DATA_BACKENDS 环境变量显式启用。
SUPPORTED_BACKENDS: List[str] = [
    "westock",  # 腾讯公网行情直连（免费、零鉴权）
    "local",  # 本地 Parquet 缓存（不联网，优先级高于 westock）
    "tushare",  # Tushare Pro 商业 API（需 TUSHARE_TOKEN）— 按需调用
    "baostock",  # 老虎量化开源项目（无需 Token）
    "akshare",  # 聚合库（爬虫，无需 Token）
    "websearch",  # 终极回退：经 WebSearch 工具查询
    "xtquant",  # 迅投 QMT/xtp（需本地券商客户端）— 按需调用
    "gm",  # 掘金量化（需 GM_TOKEN + 付费 SDK）— 按需调用
    "tdxquant",  # 通达信量化（需本地通达信金融终端）— 按需调用
    "wind",  # 万得 WindPy（需 Wind 金融终端 + WindPy）— 按需调用
    "ifind",  # 同花顺 iFinD（需 iFinDPy + 账号密码）— 按需调用
]


# ── 默认数据源（按优先级排序，免费链 5 源）────────────
# local（本地缓存，最高优先）→ westock（公网免费）→ baostock → akshare → websearch。
# 按需调用组（tushare/gm/xtquant/tdxquant/wind/ifind）需用户显式指定，不进默认链。
DEFAULT_DATA_SOURCES: List[str] = [
    s.strip()
    for s in os.environ.get("DATA_BACKENDS", "local,westock,baostock,akshare,websearch").split(",")
    if s.strip()
]

# ── 财务取数专用链：需要排到队尾的源（P0-2，2026-10-17）──────────────
# 背景（用户反馈 2026-10-17）：默认链 local→westock→baostock→akshare→websearch 中，
# baostock.get_financial 只要 symbols 非空就为每只股票构造一行**必然非空**的
# DataFrame；而其成长/盈利/偿债/现金流四个接口在部分环境全部返回空 → 该行只有
# 估值列有值、9 项财务指标全 None，却被降级链判为「取数成功」而停在这一跳，
# akshare（免费链里唯一能补全套指标的源）永远到不了。
#
# ADR-2026-1017-01（为何是「降尾」而不是「剔除」）：
#   ① 结构性缺口：baostock 适配器对 roa / ocf 是**源码级显式置 None**（不提供
#      ROA 与经营现金流绝对额），对 9 项指标而言它是 akshare 的严格下位候选，
#      排在 akshare 之前纯属抢占链位；
#   ② 但它仍是**唯一无需 Token** 且能提供 peTTM/pbMRQ/psTTM 的日线衍生估值源，
#      完全剔除会让 westock/akshare 同时不可用时失去最后一道估值兜底；
#   ③ 与 P0-1 字段级合并组合后，降尾既不抢占也不丢兜底；
#   ④ 对用户显式 DATA_BACKENDS 的意图无损——显式指定的源仍在链内，只是次序居后。
#
# 作用域：**财务类取数**——fetch_financial 与 fetch_by_type("financial")
# （后者是 run() 标准管线的实际路径）。fetch_valuation 按 data_sources 原序（不降尾）。
FINANCIAL_DEMOTED_BACKENDS: List[str] = ["baostock"]


# ── 数据源降级条件表 ──────────────────────────────
DATA_FALLBACK_RULES: Dict[str, Dict[str, str]] = {
    "local": {
        # OPEN-2026-0828-05：随 local_adapter 缓存未命中改抛 DataNotFoundError 同步更新。
        # 引擎 _should_fallback 第 2 步会按本表 trigger_errors 二次核对异常类型名，
        # 若仍留 "FileNotFoundError" 则新抛的 DataNotFoundError 会被规则表挡下、依旧不降级。
        "trigger_errors": "DataNotFoundError",
        "trigger_messages": "本地缓存无对应标的",
        "downgrade_to": "westock",
        "downgrade_reason": "本地缓存也无数据，转公网 westock",
    },
    "westock": {
        "trigger_errors": "NetworkError, DataNotFoundError, InvalidParameterError",
        "trigger_messages": "腾讯公网不可达 / 标的无覆盖",
        "downgrade_to": "baostock",
        "downgrade_reason": "腾讯公网通道不可用/无数据，走免费链下一源 baostock",
    },
    "baostock": {
        "trigger_errors": "BlacklistedError, DataNotFoundError, NetworkError",
        "trigger_messages": "服务器黑名单 / 标的未覆盖 / 网络错误",
        "downgrade_to": "akshare",
        "downgrade_reason": "Baostock 被服务器限制或未覆盖该标的",
    },
    "akshare": {
        "trigger_errors": "NetworkError, BlacklistedError, DataNotFoundError",
        "trigger_messages": "爬虫被服务器限制 / HTTPSConnectionPool 失败 / 标的未覆盖",
        "downgrade_to": "websearch",
        "downgrade_reason": "AkShare 爬虫被限制或未覆盖该标的",
    },
    "websearch": {
        "trigger_errors": "DataNotFoundError",
        "trigger_messages": "搜索引擎无相关数据 / 搜索结果无法解析为 OHLCV",
        "downgrade_to": "error（所有外部源都不可用，显式报错）",
        "downgrade_reason": "所有免费外部源都不可用",
    },
    # ── 以下是按需调用组（仅当用户显式启用对应源时生效）──
    "tushare": {
        "trigger_errors": "QuotaExceededError, RateLimitError",
        "trigger_messages": "积分不足 / 权限不足 / 访问频率超限",
        "downgrade_to": "baostock",
        "downgrade_reason": "Tushare 积分/权限/限频受限（按需调用时的内部降级）",
    },
}


# ── opt-in / 按需调用源（需前置条件：token/账号/本地终端 SDK）────────
# 默认不进入降级链；用户可通过对话（如"用 tushare 取数据"）或 DATA_BACKENDS 显式启用。
# ⚠️ 2026-08-14 最新拍板：tushare 从免费链移除，归入本组（按需调用，非免费源）。
PAID_OR_SPECIAL_BACKENDS: List[str] = ["tushare", "xtquant", "gm", "tdxquant", "wind", "ifind"]
PAID_OR_SPECIAL_DESCRIPTIONS = {
    "tushare": "Tushare Pro 商业 API（需 TUSHARE_TOKEN，https://tushare.pro/）— 按需调用，非免费源",
    "xtquant": "迅投 QMT/xtp（需本地券商客户端）— 按需调用",
    "gm": "掘金量化（需 GM_TOKEN + 付费 SDK，https://www.myquant.cn）— 按需调用",
    "tdxquant": "通达信量化（需本地通达信金融终端 TQ 策略，https://help.tdx.com.cn/quant/）— 按需调用",
    "wind": "万得 WindPy（需 Wind 金融终端 + WindPy，https://www.wind.com.cn/）— 按需调用",
    "ifind": "同花顺 iFinD（需 iFinDPy + 账号密码，http://ft.10jqka.com.cn/）— 按需调用",
}


# ── 兼容性：保留 DATA_BACKEND 单源选择 ───────────────
# ⚠️ P2 修复（2026-09-07）：当宿主/用户级环境残留 `DATA_BACKEND=xxx` 时，旧实现
#   会**静默**把默认 5 源免费降级链（local,westock,baostock,akshare,websearch）
#   覆盖为单源且不降级——一旦该源不可用即整体取数失败，且用户无从察觉原因。
#   现改为显式 WARNING 点名「已覆盖降级链」并提示改用 DATA_BACKENDS，可见、不静默。
DATA_BACKEND: str | None = os.environ.get("DATA_BACKEND")
if DATA_BACKEND and not os.environ.get("DATA_BACKENDS"):
    _default_chain = list(DEFAULT_DATA_SOURCES)
    # P2（2026-10-17）：旧实现是**整体覆盖**为单源（无降级），宿主/用户级环境一旦
    # 残留 `DATA_BACKEND=baostock`（实测发生），该源字段缺失/不可用时即整体取数失败
    # 且无从降级——正是本次「基本面报告全空壳」的第四条根因。
    # 现改为「首选源 + 默认链兜底」：既尊重用户指定的首选源，又保留降级能力。
    if DATA_BACKEND in _default_chain:
        _default_chain.remove(DATA_BACKEND)
    elif DATA_BACKEND not in SUPPORTED_BACKENDS:
        logger.warning(f"DATA_BACKEND={DATA_BACKEND} 不是已知数据源（系统支持: {SUPPORTED_BACKENDS}），仍按首选源处理")
    DEFAULT_DATA_SOURCES = [DATA_BACKEND] + _default_chain
    logger.warning(
        f"检测到 DATA_BACKEND={DATA_BACKEND}：已将其置为**首选源**，并把默认降级链 "
        f"{_default_chain} 追加在后面兜底（旧行为是整体覆盖为单源、无降级）。"
        f"如需严格单源请显式设置 DATA_BACKENDS={DATA_BACKEND}；"
        f"如需多源降级链请改用 DATA_BACKENDS=local,westock,baostock,akshare,websearch。"
    )


# ── 数据存储格式 ──────────────────────────
DATA_FORMAT = os.environ.get("DATA_FORMAT", "parquet")

# ── 指数代码别名表（P1-3，2026-10-15 CEO 批准）──────────────────
# 用户口语/别名/带后缀代码 → 6 位指数代码。DATA 层「指数→成分股展开」
# 的判定单一事实源：池内条目全部命中本表（归一化后）才执行展开。
# ⚠️ 与 baostock_adapter._INDEX_ALIASES 保持一致（该表另含
#    _INDEX_BS_MAP 方法映射，属适配器私有）；一致性由单测
#    test_index_alias_table_consistency 钉住，改一处忘另一处会红。
INDEX_ALIASES: Dict[str, str] = {
    "hs300": "000300",
    "沪深300": "000300",
    "sz50": "000016",
    "上证50": "000016",
    "zz500": "000905",
    "中证500": "000905",
    "zz1000": "000852",
    "中证1000": "000852",
}

# 已知指数代码集合（归一化后的 6 位码）——展开判定的命中集。
INDEX_CODES = set(INDEX_ALIASES.values())

# ── 并行下载线程数 ─────────────────────────
MAX_WORKERS = int(os.environ.get("DATA_MAX_WORKERS", 4))

# ── 行情复权方式 ──────────────────────────
# 默认使用前复权(qfq)：保证最新交易日价格 = 实际成交价，技术指标计算最准确。
# 注意：baostock 的 adjustflag 语义为 1=后复权、2=前复权，akshare 的 stock_zh_a_hist
#       与 stock_zh_a_daily 均支持 "qfq"。此默认值保证跨数据源复权口径一致。
ADJUST_MODE = os.environ.get("ADJUST_MODE", "qfq")

# ── 缓存目录 ──────────────────────────────
_WORK_DIR = os.environ.get("QUANT_WORK_DIR", "./workspace")
CACHE_DIR = os.environ.get("DATA_CACHE_DIR", os.path.join(_WORK_DIR, "data_cache"))
os.makedirs(CACHE_DIR, exist_ok=True)

# ── local 缓存写回开关（REQ-2026-08-16 cache write-back）──
# 「买菜放冰箱」：引擎联网取数成功后，同步写一份到 local 缓存目录，
# 下次查询直接命中缓存（不联网）。默认开启；设为 false 可关闭写回。
CACHE_WRITE_BACK: bool = os.environ.get("DATA_CACHE_WRITE_BACK", "true").lower() != "false"

# ── local 缓存增量更新开关（REQ-2026-08-16 优化：增量优先 + 修正感知）──
# 开启：序列类数据仅拉缓存截止日之后增量并合并；快照类仍整取。
# 关闭：维持原整删整取行为（兼容回滚）。
CACHE_INCREMENTAL: bool = os.environ.get("DATA_CACHE_INCREMENTAL", "true").lower() != "false"

# ── 缓存 TTL（秒）────────────────────────
# 各数据项新鲜度窗口；local 读取时检查 TTL，过期视为未命中触发联网重取。
#
# ⛔ H1 合规约束（Turing H1 §7.3 A2/A3，CEO 裁定）：
#   · 本缓存的**唯一合法用途**是**测试、验证、内部研判**所需的最小必要缓存；
#   · **不得**为生产级批量调用扩容（不得调大窗口、不得做批量取数性能优化、
#     不得增加保留时长）；
#   · 落盘的 parquet artifact **不得外发、不得复制给第三方、不得作为数据资产交付**；
#   · 在取得交易中心书面许可（或确认合规替代路径）前，以上持续有效。
#   ⚠️ 日频场景把 TTL 覆盖为 ≤1 天（DATA_CACHE_TTL）是**降低**风险的，与本条不冲突。
# 口径（Damon 沟通）：realtime=60s、daily=1d、financial/reference=7d、basic=30d。
_CACHE_TTL_SECONDS: Dict[str, int] = {
    "market_realtime": 60,  # 实时行情 60s
    "daily": 86400,  # 日线 1d
    "market_kline": 86400,  # K线（日级缓存）1d
    "financial": 604800,  # 财务 7d
    "financial_report": 604800,  # 财报 7d
    "capital_flow": 604800,  # 资金面 7d
    "dragon_tiger": 604800,  # 龙虎榜 7d
    "shareholder": 604800,  # 股东 7d
    "ref_dividend": 604800,  # 分红派息 7d
    "ref_suspend_resume": 604800,  # 停复牌 7d
    "ref_locked_shares": 604800,  # 限售解禁 7d
    "ref_forecast": 604800,  # 业绩预告 7d
    "basic_stock_list": 2592000,  # 股票列表 30d
    "basic_stock_info": 2592000,  # 股票信息 30d
    "basic_trade_calendar": 2592000,  # 交易日历 30d
    "basic_adjust_factor": 2592000,  # 复权因子 30d
    # ── REQ-CITONG-RESUME 新增 7 项（2026-09-02）：宏观/外汇为低频数据，
    #    不显式登记会落默认 1d → 天天重取（GDP 季频/CPI 月频根本没变化），故显式放宽。
    "market_breadth": 3600,  # 市场宽度：盘中截面，1h
    "macro_yield_curve": 604800,  # 国债收益率曲线：日更但低频引用，7d
    "macro_money_rate": 604800,  # 货币市场利率（SHIBOR/回购）：日更但低频引用，7d
    "macro_event": 86400,  # 宏观事件日历（LPR/财新PMI/期限利差）：按发布日更新，1d
    "macro_economic": 604800,  # 宏观经济（GDP 季频 / CPI·PMI 月频）：7d
    "fx_list": 2592000,  # 外汇品种清单：几乎不变，30d
    "fx_kline": 86400,  # 外汇 K 线：日线，1d
    # ── REQ-CITONG-RESUME 涨停池（2026-09-02）：akshare 东财 zt_pool 五池 ──
    # 盘中为**实时快照**（实测 20s 内 50/51 只标的封板资金变动），故与
    # market_realtime 同口径取 60s；未显式登记会落默认 1d，盘中封单强弱读到的是隔夜数据。
    "market_limit_up_pool": 60,  # 涨停池（实时快照）60s
    # ── REQ-2026-1014 数据域扩展 v1.1（2026-10-14）：D3 ETF/基金 + D4 行业概念 ──
    # 基金列表/净值/成分均为日频截面（收盘后当日定格），1d 与 daily 同口径；
    # 盘中 fund_etf_list 虽是实时快照，但本域主用途是「代码宇宙/净值查询」非盘中盯盘，
    # 不按 60s 实时口径登记（与涨停池的打板场景区分）。
    "fund_etf_list": 86400,  # 场内基金列表+行情快照 1d
    "fund_etf_kline": 86400,  # 场内基金 K 线 1d
    "fund_etf_nav": 86400,  # 场内基金净值历史 1d（T+1 更新）
    "fund_open_nav": 86400,  # 开放基金净值排名快照 1d（T+1 更新）
    "industry_constituent": 86400,  # 行业/概念成分股 1d（成分具时点性，落 as-of）
}
# 兜底 TTL（未显式登记的数据项按 1d 处理）
CACHE_TTL_DEFAULT: int = 86400
# 允许经环境变量整体覆盖（逗号分隔 data_type:ttl，可选；未提供项用上表）
_env_ttl = os.environ.get("DATA_CACHE_TTL")
if _env_ttl:
    for _pair in _env_ttl.split(","):
        if ":" in _pair:
            _k, _v = _pair.split(":", 1)
            try:
                _CACHE_TTL_SECONDS[_k.strip()] = int(_v.strip())
            except ValueError:
                logger.warning("忽略无效 DATA_CACHE_TTL 项: %s", _pair)


def cache_ttl_seconds(data_type: str) -> int:
    """返回某数据项的缓存 TTL（秒）。"""
    return _CACHE_TTL_SECONDS.get(data_type, CACHE_TTL_DEFAULT)


# ── 无 symbol 维度的全局缓存数据项 ─────────
# 这类数据不分标的（如交易日历、全市场股票列表），缓存文件统一用 all.parquet。
# ⚠️ REQ-CITONG-RESUME（2026-09-02）：新增 6 项无 symbol 维度的全局型
# （market_breadth / macro_* / fx_list）。未登记的类型会被 engine.write_cache 按
# ctx.stock_pool 逐个标的写 N 份**相同的全市场数据**（既浪费 IO 又让 local 读路径
# 按 symbol 找文件而永远 Miss）。fx_kline 有 symbol 维度（fx* 品种代码），故不在此列。
GLOBAL_CACHE_TYPES: set = {
    "basic_stock_list",
    "basic_trade_calendar",
    "market_breadth",
    "macro_yield_curve",
    "macro_money_rate",
    "macro_event",
    "macro_economic",
    "fx_list",
    # REQ-CITONG-RESUME 涨停池（2026-09-02）：五池均为**全市场截面**，无 symbol 维度。
    # 不登记则 engine.write_cache 会按 ctx.stock_pool 逐个标的写 N 份相同的全市场数据，
    # 且 local 读路径按 symbol 找文件 → 缓存永远 Miss、每轮都联网重取。
    "market_limit_up_pool",
    # REQ-2026-1014（2026-10-14）：三项全市场截面无 symbol 维度（同上理）。
    # fund_etf_kline / fund_etf_nav 有 symbol 维度（ETF 代码），按 symbol 分文件，不在此列。
    "fund_etf_list",
    "fund_open_nav",
    "industry_constituent",
}


# ── 缓存新鲜度元数据（轻量策略）───────────
# 每次写回在 parquet 同目录写一份 <name>.parquet.meta.json，记录 fetch_ts；
# local 读取时比对 TTL 决定是否过期。meta 文件仅含时间戳，绝不写 token/敏感信息。
def cache_meta_path(parquet_path: str) -> str:
    """返回 parquet 对应的 meta.json 路径。"""
    return parquet_path + ".meta.json"


def write_cache_meta(
    parquet_path: str,
    fetch_ts: float | None = None,
    adjust: str | None = None,
    cached_end: str | None = None,
    data_signature: str | None = None,
) -> None:
    """写入缓存新鲜度元数据（仅时间戳/口径/指纹，无敏感信息）。

    扩展字段（增量更新用）：
      - adjust: 复权口径（qfq/hfq/''），用于修正感知比对
      - cached_end: 缓存覆盖的截止日期（序列类），用于规划增量起始日
      - data_signature: 旧缓存数据指纹，用于重叠窗口修正检测
    """
    import json
    import time

    meta = {"fetch_ts": fetch_ts if fetch_ts is not None else time.time()}
    if adjust is not None:
        meta["adjust"] = adjust
    if cached_end is not None:
        meta["cached_end"] = cached_end
    if data_signature is not None:
        meta["data_signature"] = data_signature
    try:
        with open(cache_meta_path(parquet_path), "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False)
    except Exception as e:  # noqa: F841  元数据写入失败不阻断主流程（异常对象仅用于日志）
        logger.debug("缓存 meta 写入失败（忽略）: %s", e)


def read_cache_meta(parquet_path: str) -> dict:
    """读取缓存新鲜度元数据；不存在/损坏返回空 dict。"""
    import json

    p = cache_meta_path(parquet_path)
    if not os.path.exists(p):
        return {}
    try:
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    except Exception:  # noqa
        return {}


def cache_is_fresh(parquet_path: str, data_type: str, now: float | None = None) -> bool:
    """判断缓存文件是否仍在 TTL 内（新鲜）。"""
    import time

    meta = read_cache_meta(parquet_path)
    ts = meta.get("fetch_ts")
    if ts is None:
        # 无 meta（历史缓存）→ 视为过期，触发重取，保证策略生效
        return False
    now = now if now is not None else time.time()
    return (now - float(ts)) <= cache_ttl_seconds(data_type)


# ── 股票池默认文件 ─────────────────────────
STOCK_LIST_FILE = os.environ.get("STOCK_LIST_FILE", "")

# ── 数据质量阈值 ──────────────────────────
MAX_MISSING_RATIO = 0.05

# ── API 令牌（仅从环境变量读取，绝不打印/落盘明文）────────
# 仅 tushare/gm/ifind 三个按需调用源需要；其余源（tencent/baostock/akshare/websearch/
# local/xtquant/tdxquant/wind）经免费公网或本地终端 SDK，不读 token。
# 安全纪律：本文件只 os.environ.get 读取引用，任何位置不得 print/落盘 token 明文。
TUSHARE_TOKEN: str | None = os.environ.get("TUSHARE_TOKEN")
GM_TOKEN: str | None = os.environ.get("GM_TOKEN")
IFIND_USERNAME: str | None = os.environ.get("IFIND_USERNAME")
IFIND_PASSWORD: str | None = os.environ.get("IFIND_PASSWORD")

# ── 是否允许模拟数据 fallback ──────────────────
# 私有化纪律：默认关闭合成数据兜底，所有外部源失败即显式报错，
# 由调用方（agent）决定如何告知用户。绝不静默合成行情。
ALLOW_SYNTHETIC_FALLBACK: bool = os.environ.get("ALLOW_SYNTHETIC_FALLBACK", "false").lower() == "true"


# ── 数据源依赖自动安装 ─────────────────────────
# 私有化纪律：禁止运行时自动 pip install（避免联网/越权装包）。
AUTO_INSTALL_BACKENDS: bool = os.environ.get("AUTO_INSTALL_BACKENDS", "false").lower() == "true"

# ── westock 通道 node 前置自动安装（REQ-2026-08-15 方案 1）──
# 设计 §5.2：默认 off，守住「私有化禁止自动安装」基线；
# 仅无人值守客户部署（agent daemon 常驻）显式开启 AUTO_INSTALL_NODE=true，
# 此时 westock_adapter 检测到 NODE_MISSING 后按平台分支直接执行安装命令。
# 行为层（方案 2，SKILL.md 指令）始终优先：agent 检测→告知→征得同意→安装，
# 不依赖此开关；开关仅用于无人值守场景的代码层自动安装。
AUTO_INSTALL_NODE: bool = os.environ.get("AUTO_INSTALL_NODE", "false").lower() == "true"

# 各平台 node 安装命令（供方案 1 AUTO_INSTALL_NODE=true 时直接执行）。
# 与 SKILL.md「node 前置处理」章节的安装分支同源；win32 用 winget 并显式接受协议。
_NODE_INSTALL_CMDS: Dict[str, List[str]] = {
    "win32": ["winget", "install", "OpenJS.NodeJS", "--accept-package-agreements", "--accept-source-agreements"],
    "darwin": ["brew", "install", "node"],
    "linux": ["sudo", "apt", "install", "-y", "nodejs"],
}

# 后端名 -> 需要的 pip 包名（仅用于提示/文档，运行时不再自动 pip install）
BACKEND_PIP_PACKAGES: Dict[str, List[str]] = {
    "westock": [],  # urllib 直连公网（daily）+ npx westock-data-skillhub 子进程（其余 4 类）；均非 PyPI 依赖
    "local": [],  # 纯本地 IO
    "tushare": ["tushare"],  # 需 TUSHARE_TOKEN
    "baostock": ["baostock"],  # 无需 Token
    "akshare": ["akshare"],  # 无需 Token
    "websearch": [],  # 依赖注入 web_search_fn，无第三方包
    "xtquant": ["xtquant"],  # 需本地券商客户端
    "gm": ["gm"],  # 需 GM_TOKEN + 付费 SDK
    "tdxquant": [],  # 需本地通达信金融终端
    "wind": [],  # 需 Wind 金融终端 + WindPy（非 PyPI）
    "ifind": [],  # 需 iFinDPy（非 PyPI）+ 账号密码
}

# 后端名 -> pip **安装规格**（可选；缺省时回退到 BACKEND_PIP_PACKAGES 的同名包）
# ---------------------------------------------------------------------------
# 为何与 BACKEND_PIP_PACKAGES 分成两个字典（REQ-CITONG-RESUME 依赖治理，2026-09-02）：
#   BACKEND_PIP_PACKAGES 的条目会被 engine._ensure_backend_installed 直接喂给
#   importlib.import_module() 做「是否已安装」探测 —— 若把版本规格符
#   （如 "akshare>=1.12,<2.0.0"）塞进去，探测必然抛异常，随后即使 pip 安装成功，
#   复检仍用规格符做 import 而再次失败 → 该后端被误判为「安装失败」并跳过。
#   故**导入名**与**安装规格**必须分开存放：探测用前者、安装用后者。
#
# 为何 akshare 必须锁上限 <2.0.0：
#   akshare 不保证 semver，公开接口（返回列名、symbol 字面量、分页行为）在次版本
#   间即可能变更，2.x 属可自由破坏变更的大版本。data-engine 强依赖其返回结构：
#   中间价的「央行中间价」列、存单的「到期收益率」列与「同业存单(AAA)」symbol、
#   涨停池的「封板资金」列 —— 上游一旦改名就是**静默取空**，不是报错。
#   不锁上限等于把该风险留给客户环境（私有化部署尤其无法及时感知）。
#   口径与 requirements.txt / pyproject.toml 完全一致，改动须三处同步。
BACKEND_PIP_SPECS: Dict[str, List[str]] = {
    "akshare": ["akshare>=1.12,<2.0.0"],
}


def notify_supported_backends() -> None:
    """
    首次使用时提示用户：系统支持的数据源全景 + 降级条件

    设计意图：让用户知道每个源的优先级、降级条件、opt-in 源。
    """
    logger.info("=" * 60)
    logger.info("数据引擎已就绪。默认数据源（按优先级降级）：")
    for i, s in enumerate(DEFAULT_DATA_SOURCES, 1):
        rule = DATA_FALLBACK_RULES.get(s, {})
        trigger = rule.get("trigger_messages", "")
        logger.info(f"  {i}. {s}")
        if trigger:
            logger.info(f"     降级条件: {trigger}")
            logger.info(f"     降级到:   {rule.get('downgrade_to', '?')}")
    logger.info("")
    logger.info(f"系统还支持以下 {len(PAID_OR_SPECIAL_BACKENDS)} 个 opt-in 源（需显式启用）：")
    for name in PAID_OR_SPECIAL_BACKENDS:
        logger.info(f"  • {name}: {PAID_OR_SPECIAL_DESCRIPTIONS[name]}")
    logger.info("")
    logger.info(f"合成数据 fallback: {'[OK] 启用' if ALLOW_SYNTHETIC_FALLBACK else '[X] 禁用（失败会抛异常）'}")
    logger.info("")
    logger.info("启用方式：export DATA_BACKENDS=tencent,local（私有化仅两通道，外网/付费源已移除）")
    logger.info("=" * 60)
