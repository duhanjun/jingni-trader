"""实盘（live）交易代码承载模块 —— 红线隔离层。

**本模块的存在意义（勿删、勿合并回 engine.py）**

R-EXEC 红线声明「真实下单/实盘交易代码不并入共享层（B 树）」。本模块是
该红线的**物理承载体**：所有能真实下单的代码集中于此，靠一个**模块名**
即可被同步脚本的 `REDLINE_FILENAMES` 精确命中并排除。

为何要抽成独立模块而不是留在 engine.py 里靠 `if mode == "live"` 区分
（2026-09-07 实测决策依据，勿改回）：

  1. **判据盲区**：现有 R-EXEC 判据是**内容模式匹配**
     （`buy_stock`/`sell_stock`/`place_order`/`xttrader`，见
     `scripts/adaptation_rules.yaml`）。实测 `gm_adapter.py` 的真实下单
     调用是 `gm.order_volume()` / `gm.order_cancel()`，**对上述 4 个模式
     零命中**——即内容扫描抓不到 gm 通道。若实盘代码散在 engine.py 内，
     一旦 engine.py 整体进入 B 树，门禁会**静默放行**。
  2. **粒度收口**：抽出后红线判据退化为「模块名是否存在」，是**结构性
     判据**（零误判、零漏判），不再依赖对下单 API 命名的穷举。
     历史教训同形态已发生过一次：`scripts/run_live_xtquant.py` 2026-08-29
     因不在原路径前缀规则内而漏进 B 树。
  3. **可达性证明可机检**：「B 树内不存在任何能真实下单的可达代码路径」
     这条判据，在本设计下等价于「B 树内不存在 live_trading.py 及其三个
     适配器」——可由 `core/tests/test_shared_jt_redline.py` 直接穷举验证。

**纪律**：
  - 新增任何真实下单能力，**必须**加在本模块（或 `adapters/` 下的适配器），
    不得写回 engine.py。
  - 本模块的任何 import 都必须是**惰性**的（函数内 import），engine.py
    顶层不得引用本模块——否则 B 树内 engine.py 会 ImportError。
  - 本模块**不进 B 树**（已登记 `REDLINE_FILENAMES`）。
"""

from __future__ import annotations

import json
import logging
import os
import sys
import time
from typing import Any, Dict

# 从执行引擎配置取实盘运行参数。
# ⚠️ 用相对导入（..config）：本模块被 engine.py 以 `scripts.live_trading` 惰性
# 导入，此时 sys.modules["scripts"] 已切到本包的 scripts 包，相对导入可稳定
# 解析到本包 config；绝对导入 `from scripts.config import ...` 同样可行但会
# 依赖 sys.modules 指向，相对导入对该依赖免疫。
from .config import EXECUTION_DIR, TRADE_BACKEND, TRADE_MODE
from .paper_ledger import resolve_run_id

logger = logging.getLogger("execution-monitor-engine.live_trading")


# ─────────────────────────────────────────────────────────────────────────
# 执行器构造（唯一能产出真实下单执行器的地方）
# ─────────────────────────────────────────────────────────────────────────


def _load_paper_executor_cls():
    """按 __file__ 绝对路径加载 engine.py 并取 PaperExecutor（兜底路径）。

    禁止改回裸 `from engine import PaperExecutor`：`engine` 是全局共享模块名，
    主调度器（jingni-trader/engine.py）与各子技能 engine.py 同名共存于
    sys.modules['engine'] 一个槽位。裸导入是否命中本技能的 engine.py 完全取决于
    sys.path 顺序与槽位占用状态——本技能 engine.py 顶层的 sys.path.insert(0,
    自身目录) 使平时恰好命中，但反向副作用是会把本技能 engine.py **缓存进该
    槽位**，后续所有 `import engine`（含主调度器测试）全部拿到错误模块
    （2026-10-10 全量测试 103 failed / 55 errors 的根因，OPEN-2026-1010-01）。
    正常路径 engine.run() 已显式传入 paper_executor_cls，本函数仅兜底。
    """
    import importlib.util

    engine_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "engine.py")
    spec = importlib.util.spec_from_file_location("_live_trading_engine_self", engine_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.PaperExecutor


def build_live_executor(backend: str, paper_executor_cls=None) -> tuple[Any, str, str]:
    """按 TRADE_BACKEND 构造实盘执行器。

    返回:
        (executor, mode, error)
        - executor: 实盘执行器实例；连接失败降级时为 PaperExecutor
        - mode:     "live" 或 "paper"（后端不可用时降级标记）
        - error:    非空表示构造失败（调用方应直接返回该错误）

    为何 backend 是入参而非读 config：
        保持本模块对 config 的最小依赖，便于调用方在测试/运维场景显式
        指定后端而不必 monkeypatch 环境变量或模块常量。

    为何 paper_executor_cls 是入参而非本模块自行导入：
        engine.py 与本模块是循环引用（engine 惰性导入本模块，本模块降级路径
        需要 engine 的 PaperExecutor）。由调用方显式传入类对象可彻底绕开
        sys.modules['engine'] 共享槽位（详见 _load_paper_executor_cls）。
    """
    if paper_executor_cls is None:
        paper_executor_cls = _load_paper_executor_cls()

    if backend == "xtquant":
        from scripts.adapters.xtquant_adapter import XtQuantExecutor

        executor = XtQuantExecutor()
        if not executor.connect():
            return None, "live", "miniQMT 连接失败,请检查 XTQUANT_PATH/XTQUANT_ACCOUNT 配置及客户端运行状态"
        return executor, "live", ""

    if backend == "gm":
        from scripts.adapters.gm_adapter import GMExecutor

        executor = GMExecutor()
        if not executor._try_connect():
            # gm 连接失败时降级到 PaperExecutor，保证执行监控流程不中断
            # （gm.api 的 get_cash 对仿真账户会报 1013；实盘账户终端未就绪也会失败）
            logger.warning(
                "掘金终端连接失败，降级到模拟交易模式(PaperExecutor)。"
                "如需实盘，请检查 GM_TOKEN/GM_ACCOUNT_ID、掘金终端登录状态及账户实盘交易权限。"
            )
            return paper_executor_cls(), "paper", ""
        return executor, "live", ""

    if backend == "tdxquant":
        from scripts.adapters.tdxquant_adapter import TdxQuantExecutor

        executor = TdxQuantExecutor()
        if not executor._try_connect():
            # tdxquant 交易接口缺失/占位（当前 SDK 无法实盘）时降级到 PaperExecutor，
            # 保证执行监控流程不中断；TdxQuantExecutor 内部已给出具体缺失原因告警。
            logger.warning(
                "通达信 tdxquant 交易接口不可用（缺失/占位），降级到模拟交易模式(PaperExecutor)。"
                "请检查 TDXQUANT_USER_DIR/TDXQUANT_ACCOUNT 配置、客户端交易登录状态；"
                "待通达信 TQ 补齐交易接口后即可启用实盘。"
            )
            return paper_executor_cls(), "paper", ""
        return executor, "live", ""

    return None, "live", f"不支持的交易后端: {backend}"


# ─────────────────────────────────────────────────────────────────────────
# P0-B/Critical-2：live 实时取价与可交易性校验
# ─────────────────────────────────────────────────────────────────────────


def resolve_live_prices(executor, target_weights: dict) -> tuple[dict, str]:
    """live 模式强制实时取价，失败即拒单（P0-B/Critical-2）。

    背景：prices 取自历史 Parquet 末行 close（非实时）。live 下用它算委托量会
    系统性偏离实际成交金额，且 `_live_risk_guard` 的 order_value 占比检查复用
    同一价格 → 硬风控的有效性依赖一个可能失真的输入。

    处置：以实时快照覆盖 prices；取不到即拒单，并校验停牌/涨跌停/无成交
    （无有效价 = 不下单）。paper 行为完全不变。

    返回:
        (prices, error) —— error 非空表示应拒单，调用方直接返回该错误。
    """
    quotes = executor.get_quotes(list(target_weights.keys()))
    missing = [c for c in target_weights if c not in quotes]
    if missing:
        return {}, (
            f"live 实时行情不可用，拒绝下单。缺失标的: {missing}。"
            "P0-B/Critical-2：实盘委托价必须来自实时快照，取不到即拒单"
            "（不允许部分下单，否则组合权重与实际成交不匹配）。"
            "请确认交易时段、标的代码格式及行情通道连通性。"
        )

    blocked: list[str] = []
    live_prices: dict[str, float] = {}
    for code, q in quotes.items():
        last = q.get("last")
        # 显式排除非正数/缺失/停牌：这类价格参与换算会产出荒谬委托量
        if not last or last <= 0 or q.get("paused"):
            blocked.append(f"{code}({('停牌' if q.get('paused') else f'无效价 {last}')})")
            continue
        # 涨跌停校验：无昨收时跳过（不臆造昨收），有昨收时按 ±10% 判定
        pre_close = q.get("pre_close")
        if pre_close and pre_close > 0:
            ratio = abs(last - pre_close) / pre_close
            if ratio >= 0.099:
                blocked.append(f"{code}(涨跌停 {ratio:.1%})")
                continue
        live_prices[code] = float(last)

    if blocked:
        return {}, (
            f"live 标的状态不可交易，拒绝下单: {blocked}。P0-B/Critical-2：停牌/涨跌停/无效价标的不参与实盘委托。"
        )

    logger.info(f"P0-B/Critical-2 live 实时取价成功，覆盖 {len(live_prices)} 个标的")
    return live_prices, ""


# ─────────────────────────────────────────────────────────────────────────
# P0-B/High-4：live 显式确认闸门
# ─────────────────────────────────────────────────────────────────────────


def enforce_live_confirm_gate(orders: list, prices: dict, executor, backend: str) -> Dict[str, Any] | None:
    """live 下单前的显式确认闸门。

    P0-B/High-4 背景：TRADE_MODE=live 时管线走到 EXECUTION 即直接 send_order，
    无人工确认。SKILL.md 又明确「实盘」是策略关键词——用户一句"帮我实盘跑一下
    这个策略"即可触发真实报单。叠加 Critical-1（降级仍可下单）后形成高危链路。

    默认**不**新增环境变量依赖：确认经 LIVE_CONFIRM_TOKEN 环境变量显式授予。

    返回:
        None  = 确认已授予（放行）
        dict  = 拒单结果，调用方应原样返回给主引擎
    """
    account = {}
    try:
        account = executor.query_account() or {}
    except Exception as e:  # noqa: BLE001 - 账户查询失败不阻断闸门判定
        logger.warning(f"P0-B/High-4 账户摘要查询失败: {e}")

    summary = _build_live_order_summary(orders, prices, account, backend=backend)
    logger.warning("P0-B/High-4 实盘下单确认摘要:\n" + summary)

    if not _live_confirm_granted():
        return {
            "success": False,
            "artifact_path": "",
            "metadata": {
                "mode": "live",
                "orders_planned": len(orders),
                "order_summary": summary,
                "confirm_required": True,
            },
            "error": (
                "live 实盘下单需显式确认，未提供确认令牌，已拒绝下单。\n"
                f"{summary}\n"
                "确认方式：设置环境变量 LIVE_CONFIRM_TOKEN=<本次下单摘要确认串>，"
                "或使用独立入口 run_live 并显式传入确认参数。"
                "（P0-B/High-4：把「误配环境变量即裸奔」降级为「必须显式宣告」）"
            ),
        }
    return None


# ============================================================================
# 以下函数于 2026-09-07 从 engine.py 原样迁入（R-EXEC 红线隔离）
# ----------------------------------------------------------------------------
# 迁入目的：engine.py 需整体进入共享层（B 树，paper 编排层），但 LIVE 模式入口
# 属「真实下单/实盘交易代码」，按 R-EXEC 不得进共享层。
# 故把整段 LIVE 区块搬到此文件，由同步脚本按文件名精确剔除。
# 原文未作任何逻辑改动，仅搬迁位置。
# ============================================================================


def _build_live_order_summary(orders: list, prices: dict, account: dict, backend: str = "") -> str:
    """生成实盘下单摘要（P0-B/High-4），供人工确认前审阅。

    必须包含：账户标识 / 可用资金 / 标的清单 / 每笔方向与数量与预估金额 /
    合计预估金额。缺项一律显式标注（不臆造）。
    """
    total = 0.0
    lines = []
    for o in orders:
        code = o.get("code", "?")
        side = o.get("side", "?")
        volume = o.get("volume", 0)
        price = o.get("price") or prices.get(code) or 0
        try:
            amount = float(price) * float(volume)
        except (TypeError, ValueError):
            amount = 0.0
        total += amount
        lines.append(f"  - {code}  {side:4s}  {volume:>8} 股  @{price}  预估 {amount:,.2f} 元")

    nav = account.get("total_assets")
    cash = account.get("available_cash")
    acct_id = account.get("account_id") or "[未提供]"

    return "\n".join(
        [
            f"交易后端 : {backend or '[未指定]'}",
            f"账户     : {acct_id}",
            f"总资产   : {f'{nav:,.2f} 元' if nav else '[未提供]'}",
            f"可用资金 : {f'{cash:,.2f} 元' if cash else '[未提供]'}",
            f"委托笔数 : {len(orders)}",
            "委托明细 :",
            *(lines or ["  （无委托）"]),
            f"合计预估 : {total:,.2f} 元",
            "",
            "⚠️ 以上为真实资金委托，成交后不可撤销。确认无误后方可下单。",
        ]
    )


def _live_confirm_granted() -> bool:
    """实盘下单确认是否已授予（P0-B/High-4）。

    确认方式：环境变量 ``LIVE_CONFIRM_TOKEN`` 存在且非空。
    设计取舍：
      - 用环境变量而非交互式 input()，是因为本引擎同时被 CLI、管线、定时监控
        调用，交互式会挂起无人值守流程。环境变量既可被运维显式注入，也便于
        在 CI/测试中隔离（默认不设 → 一律拒单，最安全侧）。
      - 仅判定「非空」而非比对具体内容：摘要会随每次下单变化，比对固定串会让
        运维脚本难以使用；真正的防呆来自**必须显式声明**这一动作本身。
      - 与既有 live 开关纪律一致：运行期实时读取，不固化。
    """
    return bool(os.environ.get("LIVE_CONFIRM_TOKEN", "").strip())


def _load_reports_engine_modules():
    """动态加载 reports-engine scripts 模块（运行时加载，避免硬依赖）

    注意: 会覆盖 sys.modules["scripts"] 指向 reports-engine。
    但 engine.py 顶层 import 已完成，不影响已绑定的变量。
    """
    import importlib.util as ilu
    from unittest import mock

    # 定位 reports-engine/scripts 目录
    engine_dir = os.path.dirname(os.path.abspath(__file__))
    skills_dir = os.path.dirname(engine_dir)
    reports_scripts = os.path.join(skills_dir, "reports-engine", "scripts")

    if not os.path.isdir(reports_scripts):
        logger.warning(f"reports-engine 目录不存在: {reports_scripts}")
        return None

    # 清理旧 scripts 模块
    for key in list(sys.modules.keys()):
        if key == "scripts" or key.startswith("scripts."):
            sys.modules.pop(key, None)

    # mock 可选依赖
    for _m in ("talib", "pandas_ta", "sklearn", "sklearn.linear_model", "sklearn.ensemble", "sklearn.model_selection"):
        if _m not in sys.modules:
            sys.modules[_m] = mock.MagicMock()

    # 加载 reports-engine scripts 包
    init_py = os.path.join(reports_scripts, "__init__.py")
    if not os.path.exists(init_py):
        logger.warning("reports-engine scripts/__init__.py 不存在")
        return None

    spec = ilu.spec_from_file_location(
        "scripts",
        init_py,
        submodule_search_locations=[reports_scripts],
    )
    pkg = ilu.module_from_spec(spec)
    sys.modules["scripts"] = pkg
    spec.loader.exec_module(pkg)

    # 加载所需子模块
    module_specs = [
        ("scripts.config", os.path.join(reports_scripts, "config.py")),
        ("scripts.cross_engine_adapter", os.path.join(reports_scripts, "cross_engine_adapter.py")),
        ("scripts.status_server", os.path.join(reports_scripts, "status_server.py")),
        ("scripts.renderers.svg_components", os.path.join(reports_scripts, "renderers", "svg_components.py")),
        (
            "scripts.templates.portfolio_charts_p1p2",
            os.path.join(reports_scripts, "templates", "portfolio_charts_p1p2.py"),
        ),
        (
            "scripts.templates.execution_charts_p1p2",
            os.path.join(reports_scripts, "templates", "execution_charts_p1p2.py"),
        ),
        ("scripts.templates.live_polling", os.path.join(reports_scripts, "templates", "live_polling.py")),
        ("scripts.templates.portfolio_report", os.path.join(reports_scripts, "templates", "portfolio_report.py")),
        ("scripts.templates.execution_report", os.path.join(reports_scripts, "templates", "execution_report.py")),
    ]
    for mod_name, mod_path in module_specs:
        if not os.path.exists(mod_path):
            continue
        spec = ilu.spec_from_file_location(mod_name, mod_path)
        mod = ilu.module_from_spec(spec)
        sys.modules[mod_name] = mod
        spec.loader.exec_module(mod)
    return True


def _generate_live_report_html(
    monitor,
    audit_path,
    ledger_path,
    mode,
    backend,
    live_mode="http",
    snapshot_file="snapshot.js",
    run_id: str | None = None,
):
    """生成 LIVE 模式执行监控报告 HTML

    设计（渲染收敛）：execution-monitor-engine 只负责"实时采集 + 触发"，
    报告的渲染组装统一复用 reports-engine 插件的统一入口
    ``scripts.templates.execution_report.build_execution_report``（插件 execution_report
    与 LIVE 模式共用同一套模板 + 轮询能力，避免渲染组装逻辑在两端重复维护）。

    参数:
        monitor: LiveMonitor 实例（实时账户快照来源）
        audit_path: 委托日志路径
        ledger_path: 成交账本路径
        mode: 交易模式 (paper/live)
        backend: 交易后端 (paper/xtquant/gm)
        live_mode: 数据传输方式 "http"（StatusServer）或 "jsonp"（snapshot.js 文件）
        snapshot_file: JSONP 模式下 snapshot.js 的相对路径
        run_id: 本轮任务归属（W7），缺省按 env JINGNI_RUN_ID 推导

    返回:
        完整的 HTML 字符串
    """
    if not _load_reports_engine_modules():
        return (
            "<html><body><h1>LIVE 模式（报告引擎不可用）</h1>"
            "<p>reports-engine 未安装，仅提供 API 服务。</p></body></html>"
        )

    try:
        from scripts.templates.execution_report import (
            build_execution_report,
            load_trade_log,
        )

        # ── 实时采集（保留 execution-monitor-engine 职责）：实时账户快照 + 委托日志 ──
        account_snapshot = monitor.unified_account_snapshot()
        loaded_trades = load_trade_log(audit_path)
        orders_executed = sum(1 for t in loaded_trades if t.get("status") == "filled")
        orders_failed = sum(1 for t in loaded_trades if t.get("status") == "rejected")

        # 组装成插件统一入口 build_execution_report 所需的 execution_metadata
        execution_metadata = {
            "mode": mode,
            "backend": backend,
            "backend_available": True,
            "account_snapshot": account_snapshot,
            "orders_executed": orders_executed,
            "orders_failed": orders_failed,
            # W7：本轮 run_id（LIVE 分支同样留痕，供归因判据与"本轮新增"对齐）
            "run_id": resolve_run_id(run_id),
        }

        # ── 渲染：复用插件统一入口 build_execution_report（含 LIVE 轮询）──
        # JSONP（推荐）用 snapshot.js 文件轮询（file:// 双击即看，无需 HTTP 服务器）。
        # HTTP（原方案）由 build_execution_report 内部启动 StatusServer 提供实时 API。
        return build_execution_report(
            execution_metadata=execution_metadata,
            audit_log_path=audit_path,
            ledger_path=ledger_path,
            include_p1=True,
            include_p2=True,
            enable_live_polling=True,
            live_mode=live_mode,
            live_snapshot_file=snapshot_file,
            live_poll_interval=3,
            serve_blocking=False,
        )
    except Exception as e:
        logger.exception("生成 LIVE 报告 HTML 失败")
        return f"<html><body><h1>LIVE 模式</h1><p>报告生成失败: {e}</p></body></html>"


def run_live(ctx, live_data_mode: str = "jsonp") -> Dict[str, Any]:
    """LIVE 模式入口: 启动实时监控服务

    将 LIVE 模式集成到 execution-monitor-engine 正式流程。
    通过 Context 调用，符合引擎调用规范。

    流程:
    1. 根据 TRADE_MODE/TRADE_BACKEND 初始化执行器
    2. 创建 LiveMonitor 统一数据格式
    3. 写入数据产物（account_state.json / trade_log.jsonl / ledger.jsonl）
    4. 动态加载 reports-engine 生成执行监控 HTML 报告
    5. 根据 live_data_mode 选择数据传输方式：
       - "jsonp": 写 snapshot.js 文件，HTML 双击即看，无需 HTTP 服务器（推荐）
       - "http": 启动 StatusServer 托管报告 + 提供 /api/snapshot 实时 API
    6. 阻塞运行直到 Ctrl+C

    参数:
        ctx: Context 对象（兼容接口，LIVE 模式不强制要求 artifacts）
        live_data_mode: 数据传输方式 "jsonp"（默认）或 "http"

    返回:
        {"success": bool, "port": int, "error": str, "report_path": str}
    """
    try:
        os.makedirs(EXECUTION_DIR, exist_ok=True)

        mode = TRADE_MODE
        backend = TRADE_BACKEND

        # PaperExecutor 按路径显式取（勿改回裸 `from engine import`——`engine` 是
        # 主调度器与各子技能共享的 sys.modules 槽位名，详见 _load_paper_executor_cls）
        paper_executor_cls = _load_paper_executor_cls()

        # 1. 初始化执行器
        if mode == "paper":
            executor = paper_executor_cls(run_id=getattr(ctx, "task_id", ""))
            executor.load_state()
        elif mode == "live":
            if backend == "xtquant":
                from scripts.adapters.xtquant_adapter import XtQuantExecutor

                executor = XtQuantExecutor()
                if not executor.connect():
                    return {
                        "success": False,
                        "port": 0,
                        "error": "xtquant 连接失败,请检查 XTQUANT_PATH/XTQUANT_ACCOUNT 配置及客户端运行状态",
                    }
            elif backend == "gm":
                from scripts.adapters.gm_adapter import GMExecutor

                executor = GMExecutor()
                if not executor._try_connect():
                    # gm 连接失败时降级到 PaperExecutor，保证 LIVE 监控流程不中断
                    logger.warning(
                        "掘金终端连接失败，降级到模拟交易模式(PaperExecutor)。"
                        "如需实盘，请检查 GM_TOKEN/GM_ACCOUNT_ID、掘金终端登录状态及账户实盘交易权限。"
                    )
                    executor = paper_executor_cls(run_id=getattr(ctx, "task_id", ""))
                    executor.load_state()
                    mode = "paper"  # 降级标记
            elif backend == "tdxquant":
                from scripts.adapters.tdxquant_adapter import TdxQuantExecutor

                executor = TdxQuantExecutor()
                if not executor._try_connect():
                    # tdxquant 交易接口缺失/占位（当前 SDK 无法实盘）时降级到 PaperExecutor，
                    # 保证 LIVE 监控流程不中断；TdxQuantExecutor 内部已给出具体缺失原因告警。
                    logger.warning(
                        "通达信 tdxquant 交易接口不可用（缺失/占位），降级到模拟交易模式(PaperExecutor)。"
                        "请检查 TDXQUANT_USER_DIR/TDXQUANT_ACCOUNT 配置、客户端交易登录状态；"
                        "待通达信 TQ 补齐交易接口后即可启用实盘。"
                    )
                    executor = paper_executor_cls(run_id=getattr(ctx, "task_id", ""))
                    executor.load_state()
                    mode = "paper"  # 降级标记
            else:
                return {"success": False, "port": 0, "error": f"不支持的后端: {backend}"}
        else:
            return {"success": False, "port": 0, "error": f"未知模式: {mode}"}

        # 2. 创建 LiveMonitor
        from scripts.live_monitor import LiveMonitor

        monitor = LiveMonitor(executor)

        # 3. 写入数据产物
        paths = monitor.write_artifacts(EXECUTION_DIR)

        # 4. 确定报告输出目录
        _work_dir = os.environ.get("QUANT_WORK_DIR", "./workspace")
        _report_dir = os.path.join(_work_dir, "reports")
        os.makedirs(_report_dir, exist_ok=True)

        if live_data_mode == "jsonp":
            # ── JSONP 模式：写 snapshot.js 文件，HTML 双击即看 ──
            # LIVE 报告独立子目录，避免污染静态报告
            live_dir = os.path.join(_report_dir, "live")
            os.makedirs(live_dir, exist_ok=True)
            snapshot_path = os.path.join(live_dir, "snapshot.js")

            # 首次写入 snapshot.js
            monitor.write_jsonp_snapshot(snapshot_path)

            # 生成 LIVE 报告 HTML（使用 JSONP 轮询脚本）
            report_html = _generate_live_report_html(
                monitor=monitor,
                audit_path=paths["audit_path"],
                ledger_path=paths["ledger_path"],
                mode=mode,
                backend=backend,
                live_mode="jsonp",
                snapshot_file="snapshot.js",
                run_id=getattr(ctx, "task_id", ""),
            )

            # 写入 execution_live.html
            html_path = os.path.join(live_dir, "execution_live.html")
            with open(html_path, "w", encoding="utf-8") as f:
                f.write(report_html)
            logger.info(f"LIVE 报告已生成（JSONP 模式）: {html_path}")

            # 更新报告门户 manifest
            try:
                import importlib.util as ilu

                _reports_scripts = os.path.join(
                    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "reports-engine", "scripts"
                )
                portal_spec = ilu.spec_from_file_location(
                    "report_portal", os.path.join(_reports_scripts, "report_portal.py")
                )
                portal_mod = ilu.module_from_spec(portal_spec)
                portal_spec.loader.exec_module(portal_mod)

                portal_mod.upsert_report(
                    report_dir=_report_dir,
                    report_type="execution_live",
                    file_path=html_path,
                    task_id=ctx.task_id if hasattr(ctx, "task_id") else "",
                    live=True,
                    backend=backend,
                    snapshot_file="live/snapshot.js",
                )
                portal_mod.generate_portal(_report_dir)
            except Exception as e:
                logger.warning(f"更新报告门户失败（不阻断）: {e}")

            print(f"\n{'=' * 60}")
            print(f"LIVE 实盘报告已就绪 ({backend} · JSONP 模式)")
            print("双击打开 HTML 文件即可查看实时数据:")
            print(f"  {html_path}")
            print("门户页:")
            print(f"  {os.path.join(_report_dir, 'index.html')}")
            print(f"数据来源: {backend} 实时接口（每 3 秒自动刷新 snapshot.js）")
            print("按 Ctrl+C 退出服务")
            print(f"{'=' * 60}\n", flush=True)

            # 6. 阻塞循环：定时写 snapshot.js
            # GAP 修复：每 60 次循环（约 3 分钟）追加一次 ledger，
            # 让 LIVE 模式下 ledger.jsonl 随实时成交增长，绩效归因可拿到新交易。
            _ledger_tick = 0
            _ledger_interval = max(int(os.environ.get("QUANT_LEDGER_APPEND_TICKS", "60")), 1)
            try:
                while True:
                    time.sleep(3)
                    monitor.write_jsonp_snapshot(snapshot_path)
                    _ledger_tick += 1
                    if _ledger_tick % _ledger_interval == 0:
                        try:
                            monitor.write_artifacts(EXECUTION_DIR)
                            logger.info(f"LIVE ledger 已周期追加（tick={_ledger_tick}）")
                        except Exception as e:
                            logger.warning(f"LIVE ledger 周期追加失败（不阻断）: {e}")
            except KeyboardInterrupt:
                print("\n服务已停止")
                return {"success": True, "port": 0, "error": "", "report_path": html_path}

        else:
            # ── HTTP 模式：由 build_execution_report 内部启动 StatusServer 托管报告 ──
            report_html = _generate_live_report_html(
                monitor=monitor,
                audit_path=paths["audit_path"],
                ledger_path=paths["ledger_path"],
                mode=mode,
                backend=backend,
                run_id=getattr(ctx, "task_id", ""),
            )

            # build_execution_report 的 HTTP 模式已在内部启动 StatusServer 并生成
            # 含真实端口轮询脚本的 HTML（不再需要二次启动 / 占位端口替换）。
            # 从 HTML 中提取实际端口（形如 http://127.0.0.1:{port} 或 :{port}/）。
            import re as _re

            port = 0
            m = _re.search(r"127\.0\.0\.1:(\d+)", report_html)
            if m:
                port = int(m.group(1))

            # 写端口文件
            port_file = os.path.join(os.path.dirname(EXECUTION_DIR), ".live_port")
            with open(port_file, "w") as f:
                f.write(str(port))

            print(f"\n{'=' * 60}")
            print(f"LIVE 实盘报告已就绪 ({backend} · HTTP 模式)，请用浏览器访问:")
            print(f"  http://127.0.0.1:{port}/")
            print(f"数据来源: {backend} 实时接口（每 3 秒自动刷新）")
            print("按 Ctrl+C 退出服务")
            print(f"{'=' * 60}\n", flush=True)

            # 6. 阻塞运行：StatusServer 由 build_execution_report 内部启动为守护线程，
            # 此处保持主线程存活直到 Ctrl+C。
            try:
                while True:
                    time.sleep(3)
                    # 实时刷新 account_state.json，供 StatusServer 的 /api/snapshot 返回最新快照
                    try:
                        monitor.write_artifacts(EXECUTION_DIR)
                    except Exception as e:
                        logger.warning(f"HTTP LIVE 刷新账本失败（不阻断）: {e}")
            except KeyboardInterrupt:
                print("\n服务已停止")

            return {"success": True, "port": port, "error": "", "report_path": ""}

    except Exception as e:
        logger.exception("LIVE 模式启动失败")
        return {"success": False, "port": 0, "error": str(e), "report_path": ""}
