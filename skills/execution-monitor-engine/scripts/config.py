"""
执行引擎专属配置
"""

import os
import warnings


def _clamped_ratio_env(name: str, default: float, upper: float) -> float:
    """读「比例型」环境变量：越界即回落，杜绝「改一个环境变量放大风控闸」。

    存在意义（OPEN-2026-0831-03 / E-3，2026-10-03 落地）
    ---------------------------------------------------
    ``TARGET_FILL_RATIO`` 是**真正决定建仓放行额**的那一道闸——台账实测：
    默认 1.0 时单笔 90 万（target=50 万）被进度闸拒；设为 **3.0** 时同一笔
    **转为放行**（进度闸被放大到 150 万）。而它与既有常量一样写成
    ``float(os.environ.get(...))`` 直解、**无任何范围校验**：改一次环境变量
    即可把建仓闸放大到任意倍数，且没有任何告警。

    为什么是「回落/钳制 + 告警」而不是「抛异常」
    -------------------------------------------
    抛异常会让引擎在**导入期**整体崩溃，代价远大于收益；本常量的不安全方向
    **只有一个** —— 放大。故：

      · ``value > upper``  → 钳制到 ``upper`` 并告警（防放大，本条核心）
      · ``value <= 0``     → **保持原值**并告警。下界本身即 fail-closed
        （进度闸上限 = 目标额 × 0 = 0 → 任何建仓单都被拒），不会造成放行；
        若把它改成 1.0，等于把「拒绝一切建仓」放宽成「允许建仓」——
        那才是真正的「为修红线反而改弱红线」，必须避免。
      · 解析失败          → 回落 ``default`` 并告警

    参数:
        name:    环境变量名
        default: 默认值（也是解析失败时的回落值）
        upper:   合法上界（含）；超过即视为放大，钳制到该值

    返回:
        钳制后的 float。
    """
    raw = os.environ.get(name)
    if raw is None:
        return float(default)
    try:
        value = float(str(raw).strip())
    except (TypeError, ValueError):
        warnings.warn(
            f"{name}={raw!r} 不是合法数字，回落默认值 {default}（该常量决定建仓放行额，非法值不得静默生效）",
            RuntimeWarning,
            stacklevel=2,
        )
        return float(default)
    if value > upper:
        warnings.warn(
            f"{name}={value!r} 超过合法上界 {upper}（会放大建仓闸、架空单笔风控），已钳制为 {upper}",
            RuntimeWarning,
            stacklevel=2,
        )
        return float(upper)
    if value <= 0:
        warnings.warn(
            f"{name}={value!r} 非正：建仓进度闸上限将变为 {value} ×目标额（≤0），"
            f"任何建仓单都会被拒（fail-closed，不放大，故保持原值而非改为 {default}）。"
            f"若要关闭建仓豁免请置 SINGLE_ORDER_BUILDUP_EXEMPT=off",
            RuntimeWarning,
            stacklevel=2,
        )
    return value


_WORK_DIR = os.environ.get("QUANT_WORK_DIR", "./workspace")
# 别名：兼容其他模块 `from scripts.config import WORK_DIR` 的解析（多 scripts 包共存时的命名统一）
WORK_DIR = _WORK_DIR
EXECUTION_DIR = os.environ.get("EXECUTION_DIR", os.path.join(_WORK_DIR, "execution"))
TRADE_MODE = os.environ.get("TRADE_MODE", "paper")
TRADE_BACKEND = os.environ.get("TRADE_BACKEND", "paper")
INIT_CAPITAL = float(os.environ.get("INIT_CAPITAL", 1000000))
MAX_DAILY_LOSS_RATIO = float(os.environ.get("MAX_DAILY_LOSS_RATIO", 0.02))
MAX_SINGLE_ORDER_RATIO = float(os.environ.get("MAX_SINGLE_ORDER_RATIO", 0.10))
MAX_SINGLE_STOCK_WEIGHT = float(os.environ.get("MAX_SINGLE_STOCK_WEIGHT", 0.10))
MAX_ORDER_FREQUENCY = int(os.environ.get("MAX_ORDER_FREQUENCY", 2))

# ── A 股最小交易单位（2026-08-31 新增）──────────────────────────────────
# 此前 100 股以字面量散落在 engine.py 三处（311 / 411 / 424 行）与
# sync_positions 的手数换算（406 行）——「阈值散落」正是本仓库反复出现的
# 缺陷模式（见 OPEN-2026-0828-12）。建仓豁免需要它做不可分割判定，故收口为常量。
LOT_SIZE = int(os.environ.get("LOT_SIZE", 100))

# ── 建仓豁免（2026-08-31，归因降级根因修复）────────────────────────────
# 背景：单笔闸 `order_value <= nav × MAX_SINGLE_ORDER_RATIO` 在组合建仓场景
#   下会让组合**永远无法建仓**（等权 50% → 单标的需 50 万 > 10 万闸值），
#   实测表现为 orders_executed=0 / orders_failed=2 → ledger 0 字节 →
#   绩效归因报告恒为降级产物。
#   更极端者：茅台 1 手 12.97 万 > 10 万闸值，最小可行委托单位本身即超限。
#
# 本开关**不是**放宽单笔上限：总资产闸 `nav × MAX_SINGLE_ORDER_RATIO` 仍是
#   硬约束，仅对「向目标权重建仓且客观上无法拆小」的委托开放受控通道，
#   并叠加建仓进度闸（TARGET_FILL_RATIO）双重约束。
#
# 置为 off 即退回修复前的严格行为（仅供风控审计/对照实验使用）。
SINGLE_ORDER_BUILDUP_EXEMPT = os.environ.get("SINGLE_ORDER_BUILDUP_EXEMPT", "1").strip().lower() in (
    "1",
    "true",
    "yes",
    "on",
)

# 建仓进度闸：单笔委托不得超过该标的**目标持仓金额**的此比例。
# 防止「以建仓为名一次打满」——把单笔规模与建仓目标绑定，而非与总资产脱钩。
#
# ⚠️ 本常量**决定实际放行额**（台账实测：1.0 时 90 万被拒 / 3.0 时同一笔放行），
#    故自 2026-10-03 起经 `_clamped_ratio_env` 校验：合法区间 (0, 1.0]，
#    越界即钳制并告警（OPEN-2026-0831-03）。此前为 `float(os.environ.get(...))`
#    直解无校验——改一次环境变量即可把本闸放大到任意倍数。
TARGET_FILL_RATIO = _clamped_ratio_env("TARGET_FILL_RATIO", 1.0, 1.0)

# 建仓硬顶：建仓场景下单笔委托不得超过**总资产**的此比例。
#
# 语义（勿与 MAX_SINGLE_ORDER_RATIO 混淆）：
#   · MAX_SINGLE_ORDER_RATIO(10%) = 常规单笔闸，防单笔失误造成重大损失；
#   · MAX_BUILDUP_NAV_RATIO(100%) = **建仓场景**下的更宽硬顶，防"以建仓为名
#     超额下单/误操作吞掉大半个账户"。
#
# 为何建仓场景不能沿用 10%：等权组合 + 少标的时（如 2 标的各 50%），
# 单标的需建仓 50 万 > 总资产 100 万 × 10% = 10 万 → 永远无法建仓，
# 实测表现为 orders_executed=0/orders_failed=2 → ledger 0 字节 →
# 绩效归因报告恒为降级产物。这与组合层 R-1 规则同构（少标的时放宽持仓上界），
# 本常量即执行层的对应规则。
#
# 设为 1.0 表示"建仓单笔不得超过总资产"——配合建仓进度闸（TARGET_FILL_RATIO）
# 已足够收紧，无需在此再打折。置 0 即完全禁止建仓豁免。
MAX_BUILDUP_NAV_RATIO = float(os.environ.get("MAX_BUILDUP_NAV_RATIO", 1.0))

# 建仓单笔倍率闸：建仓场景下单笔委托不得超过
# 「常规单笔闸（nav × MAX_SINGLE_ORDER_RATIO）」的此倍数。
#
# 三层闸分工（勿混淆，勿合并）：
#   · 建仓进度闸 TARGET_FILL_RATIO  —— 防「一次打满目标」：单笔 ≤ 目标额 × 该比例
#   · 建仓硬顶   MAX_BUILDUP_NAV_RATIO —— 防「超额下单吞掉账户」：单笔 ≤ 总资产 × 该比例
#   · 本倍率闸   MAX_BUILDUP_SINGLE_ORDER_MULTIPLIER —— 防「少标的时单笔过大」：
#     单笔 ≤ nav × MAX_SINGLE_ORDER_RATIO × 本倍数，把豁免幅度收敛为常规闸的
#     有限倍数，而非「过了进度闸就无边」。
#
# 为何取「常规闸的 k 倍」而非 min(target × TFR, nav × R × k)（CEO 2026-09-05
# 裁定：变体 B）——min 方案有两个硬伤：① 会撞既有 test_buildup_hard_cap 的
# ``assert "建仓硬顶" in r["reason"]``（该场景 order=150万/target=200万 会先被
# min 表达式判拒，reason 走不到建仓硬顶）；② 会让条件 4 退化为死闸（条件 4 的
# 判据被 min 吸收后永不独立触发）。变体 B 把新闸作为**条件 4 之后的第五道独立
# 条件**，既有四条一行不动，兼容性与可回滚性均优于 min 方案。
#
# 默认取值沿革（勿只看当前值，取值的**理由**随组合约束变化过）：
#   · 2026-09-05 定 5.0 —— 为覆盖「等权 2 标的各建仓 50 万」（nav=100万 时新闸=50万）。
#   · 2026-09-06 改 2.0 —— Damon 裁定收紧。5.0 时 n=1 满仓场景单笔可达
#     nav×100%（台账 OPEN-2026-0831-01 实测缺陷原值 90万/100万 均放行），
#     风控形同虚设；2.0 把上界压到 nav×20%。
#
# ⚠️ k=2 的代价（实测，非推测，勿当作纯收益）：
#   sync_positions 对**每个标的只发一笔全额委托**（本次改造前的形态：
#   target_value = nav × target_weight → target_volume → diff → 单笔委托，
#   全程无分批逻辑），故 k 直接决定
#   「组合能否建仓」——而非仅决定单笔大小。等权组合下：
#     k=2 → 仅 n≥5 可建仓（n=1..4 全部被拒）
#     k=5 → n≥2 可建仓（n=1 被拒）
#   即 k=2 会**重新触发** OPEN-2026-0828 系列「组合永远无法建仓 →
#   ledger 0 字节 → 归因报告降级」的根因场景（n=2/3/4 等权组合）。
#
# ✅ 该代价已于 2026-09-06 由**分批（tranche）化解**（Damon 裁定 k=2 保留
#   + CEO 选方案 A）：sync_positions 现按判据参数把全额委托拆成多笔，
#   每笔 ≤ 本上界，故「k 收紧」与「少标的组合能建仓」不再互斥。
#   开关 `ENABLE_BUILDUP_TRANCHE`（见下）关闭即退回本节描述的单笔全额行为，
#   此时 n=2/3/4 等权组合重新被拒——该反向行为由
#   ``test_equal_weight_n2_blocked_when_tranche_disabled`` 钉住。
#   设计取舍与实测数据见
#   knowledge/engineering/research/adr-buildup-tranche-2026-09-06.md。
MAX_BUILDUP_SINGLE_ORDER_MULTIPLIER = float(os.environ.get("MAX_BUILDUP_SINGLE_ORDER_MULTIPLIER", 2.0))

# ── 建仓目标额与总资产的耦合容差（OPEN-2026-0831-02 / E-2，2026-10-03）──
# 建仓豁免的**第六道闸**：目标持仓额不得超过「总资产 × 本比例」。
#
# 为什么需要它（缺陷原文 E-2）：
#   进度闸判据是「单笔 ≤ 目标额 × TARGET_FILL_RATIO」，只校验**目标额本身**，
#   不校验目标额与总资产是否成合理比例。target 一旦被放大（PORTFOLIO 产物
#   被外部篡改、或组合层权重归一化出错致权重和 > 1），进度闸即被架空。
#   台账实测 C8（target=1亿 / nav=100万 / 单笔 90 万）**放行**。
#
# 为什么取 1.05 而不是严格 1.0（关键，勿「顺手收紧」）
#   分批建仓时每笔成交都要付佣金，nav 会**逐笔微降**：
#   target 在 sync_positions 里按**建仓开始时**的 nav 算（`nav × weight`），
#   而断路器每笔读的是**当前** nav（= 现金 + 持仓市值，佣金已从现金扣掉、
#   未补回市值）。实测 5 笔 × 万2.5 ≈ nav 的 0.025%；即便按
#   MAX_TRANCHES_PER_ORDER=20 的最坏情形也 < 0.1%。
#   若写死 `target <= nav`，**第 2 笔及以后**会因 nav 掉了几十元而被拒
#   → 组合建仓失败 → ledger 0 字节 → 归因报告降级，
#   正是建仓豁免本要修掉的根因（OPEN-2026-0828 系列）。
#   取 5%：相对最坏合法漂移有 ≥50 倍余量，同时相对台账 C8 的
#   target=1亿/nav=100万（**100 倍**脱钩）仍有 20 倍拦截余量。
#
# 为何**不开放环境变量**（刻意为之，勿「顺手加开关」）：
#   本值是「结算漂移」的工程容差，不是风控阈值。开放即成为第二个可被
#   无校验放大的口子，与 OPEN-2026-0831-03（E-3）同源。需要调整时改代码
#   并同步本注释的量化依据，比加一个 env 旋钮更可审计。
MAX_BUILDUP_TARGET_NAV_RATIO = 1.05

# ── 建仓分批（tranche，2026-09-06）────────────────────────────────────
# 背景：k=2 把单笔上界压到 nav × R × k = nav × 20%，而 sync_positions 原先对
#   每个标的**只发一笔全额委托**（无分批），于是「能建仓的等权组合标的数」被
#   反向钳住：n_min = ceil(1/(R×k)) = 5，n=2/3/4 全部被拒 —— 这正是
#   OPEN-2026-0828/0830-04「组合永远无法建仓 → ledger 0 字节 → 归因降级」的
#   根因场景，k 收紧等于把老坑挖回来。
#
# 正解是**拆委托**而不是放大 k：把「一只股票一笔 50 万」拆成 n 笔、
# 每笔 ≤ 单笔上界。这样风控收紧与组合可建仓不再互斥。
#
# 笔数算式（与判据同源，勿写死常数）：
#     n_tranche = ceil(target_value / (nav × MAX_SINGLE_ORDER_RATIO × k))
#   与 circuit_breaker 条件 5 的上界算式逐字一致，故 R 或 k 变了拆分自动跟随。
#
# 置为 off 即退回「每标的单笔全额」的原行为（分批关闭时 n=2 等权仍被拒，
# 由 test_equal_weight_n2_blocked_when_tranche_disabled 钉住）。
ENABLE_BUILDUP_TRANCHE = os.environ.get("ENABLE_BUILDUP_TRANCHE", "1").strip().lower() in (
    "1",
    "true",
    "yes",
    "on",
)

# 拆分批数的硬顶（防病态参数下无限拆分）。
# nav × R × k 极小时（如 R=1% / k=0.5 → 上界 = nav × 0.5%），单标的 50% 权重
# 会算出 100 笔；笔数过多在实盘既无意义（手续费/冲击成本）也放大撤单重试风险。
# 达顶时不再保证每笔 ≤ 上界，由断路器照常拒单（fail-closed，不静默放行）。
MAX_TRANCHES_PER_ORDER = int(os.environ.get("MAX_TRANCHES_PER_ORDER", 20))

# P0-B/High-5（2026-08-28）：成本参数改为引用共享单一事实源
# scripts/trading_costs.py，与回测侧共享同一份定义。
# 注意：本侧原无 TRANSFER_FEE_RATE，现由共享模块一并供给（回测侧早已有该参数，
# 执行侧此前缺失属口径缺口，本次随收敛补齐；当前执行引擎未消费该参数，故无行为变化）。
# 注：走 _load_trading_costs（按文件路径加载）而非包名导入，原因见
# scripts/_load_trading_costs.py 模块注释。此处先确保主 scripts 目录在
# sys.path 上——子引擎 config 常由 spec_from_file_location 直接加载，
# 其所在目录未必是主 scripts 目录。
import os as _os
import sys as _sys

_MAIN_SCRIPTS = _os.path.abspath(
    _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "..", "..", "scripts")
)
while _MAIN_SCRIPTS in _sys.path:
    _sys.path.remove(_MAIN_SCRIPTS)
_sys.path.insert(0, _MAIN_SCRIPTS)  # 先移除再置顶（syspath.shadowing 门禁处方：只判存在不保证优先）

from _load_trading_costs import (  # noqa: E402
    COMMISSION_RATE,
    MIN_COMMISSION,
    SLIPPAGE,
    STAMP_TAX_RATE,
    TRANSFER_FEE_RATE,
)

AUDIT_LOG_PATH = os.path.join(EXECUTION_DIR, "trade_log.jsonl")
ACCOUNT_STATE_PATH = os.path.join(EXECUTION_DIR, "account_state.json")

# 实盘交易后端配置
XTQUANT_PATH = os.environ.get("XTQUANT_PATH", "")  # miniQMT userdata_mini 路径
XTQUANT_ACCOUNT = os.environ.get("XTQUANT_ACCOUNT", "")  # miniQMT 资金账号
GM_TOKEN = os.environ.get("GM_TOKEN", "")  # 掘金量化 token
GM_ACCOUNT_ID = os.environ.get("GM_ACCOUNT_ID", "")  # 掘金账户ID(终端获取)
TDXQUANT_USER_DIR = os.environ.get(
    "TDXQUANT_USER_DIR", ""
)  # 通达信 tqcenter.py 所在目录(客户端 <安装目录>/PYPlugins/user)
TDXQUANT_ACCOUNT = os.environ.get("TDXQUANT_ACCOUNT", "")  # 通达信资金账号

# ── live 单日亏损检查（二期，2026-08-28 Damon 批准）──────────────────────
# 背景：broker 账户接口均不提供 start_of_day_nav——xtquant 的 XtAsset 仅 6 字段
# （已全量枚举）、gm 的 Cashes.data 29 字段中 fpnl 口径未源证（[UNSOURCED]），
# 故改由本地文件按交易日持久化基线。
#
# 默认 **on**（2026-08-30 变更，原为 off）。
#
# 变更依据（实测枚举调用链，非推测）：
#   本开关唯一消费点是 base_executor._resolve_live_sod（config 外仅 1 处调用），
#   该方法唯一的调用方是 BaseExecutor._live_risk_guard；而 _live_risk_guard
#   全树仅被 3 个 **live** 适配器调用（gm/xtquant/tdxquant adapter）。
#   paper 与回测路径走 circuit_breaker.check_send_order（engine.py 下单入口），
#   与 _live_risk_guard 是完全不同的两条路径，且不经 _resolve_live_sod。
#   ⇒ 开启后 **不影响** paper 模拟盘与回测的任何既有行为。
#
# 为何必须开（风险不对称）：off 意味着 live 实盘唯一未闭环的硬风控缺口——
#   「单日亏损」这条最该拦的规则在实盘上形同虚设，而频率/单笔比例两条已在拦。
#   关着省下的只是"基线取不到时拒单"的误伤（见下），却留下无限亏损敞口。
#
# fail-closed 语义（开启后的已知行为，非缺陷）：
#   基线取不到（账户净值看不清 / 基线文件写入失败）→ 传 UNAVAILABLE_SOD →
#   **拒单**。这是刻意的：实盘"看不清账户还下单"远比"保守拒单"危险。
#   运维须知：确保 EXECUTION_DIR 可写，否则首次下单会被拒。
#
# 关闭方式（仅排障用，不建议长期关闭）：
#   环境变量 LIVE_DAILY_LOSS_CHECK=off。
# 基线来源与冷启动残余缺陷见 daily_baseline.py 模块说明、
# references/compliance-trading-mode.md「冷启动漏损」。
DEFAULT_LIVE_DAILY_LOSS_CHECK = "on"
_TRUTHY = ("1", "on", "true", "yes")

LIVE_DAILY_BASELINE_PATH = os.environ.get(
    "LIVE_DAILY_BASELINE_PATH", os.path.join(EXECUTION_DIR, "live_daily_baseline.json")
)


def live_daily_loss_enabled() -> bool:
    """实时判定 live 单日亏损检查是否开启（**不做构造期快照**）。

    刻意每次调用都现读环境变量，两个原因：① 运行期可能由运维/风控官切换开关，
    构造期快照会让切换失效；② 与 ``PaperCircuitBreaker._thresholds`` 同理——
    缓存会让 ``monkeypatch.setenv`` 失效，测试将无从覆盖开启态。
    """
    return os.environ.get("LIVE_DAILY_LOSS_CHECK", DEFAULT_LIVE_DAILY_LOSS_CHECK).strip().lower() in _TRUTHY


os.makedirs(EXECUTION_DIR, exist_ok=True)
