"""定时刷新调度器：组合优化报告 & 绩效归因报告

基于标准库 threading，零依赖，常驻进程。

触发时间（可配置）：
- 组合优化报告：每日开盘前（默认 09:30）—— 强制刷新行情/因子，重算权重并展示最新
- 绩效归因报告：每日收盘后（默认 15:00）—— 拉取最新成交，追加 ledger，重建归因

用法：
    python scripts/report_scheduler.py                       # 常驻调度
    python scripts/report_scheduler.py --dry-run portfolio   # 立即执行组合优化刷新
    python scripts/report_scheduler.py --dry-run attribution # 立即执行绩效归因刷新

说明：
- 组合优化刷新默认重算并覆盖 weights.json、展示最新权重（不自动调仓）
- 自动调仓需显式在 scheduler_config.json 开启 execute_after（默认 false）
"""

import os
import sys
import json
import time
import logging
import argparse
import threading
import importlib
from datetime import datetime, date, timedelta

# ---------------------------------------------------------------------------
# 路径与日志
# ---------------------------------------------------------------------------
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
while PROJECT_ROOT in sys.path:
    sys.path.remove(PROJECT_ROOT)
sys.path.insert(0, PROJECT_ROOT)  # 先移除再置顶（syspath.shadowing 门禁处方：只判存在不保证优先）

_work_dir = os.environ.get("QUANT_WORK_DIR", os.path.join(PROJECT_ROOT, "workspace"))
CONFIG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "scheduler_config.json")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("report_scheduler")


# ---------------------------------------------------------------------------
# 配置加载
# ---------------------------------------------------------------------------
DEFAULT_CONFIG = {
    "portfolio_report": {
        "enabled": True,
        "hour": 9,
        "minute": 30,
        "execute_after": False,  # 刷新后是否自动调仓（默认关闭）
    },
    "attribution_report": {
        "enabled": True,
        "hour": 15,
        "minute": 0,
    },
    "ctx": {
        "stock_pool": [],
        "benchmark": "000300.SH",
        "start_date": "",
        "end_date": "",
        "strategy_name": "ma20",
        "strategy_params": {},
        "data_sources": None,
        "backend": "paper",  # paper / gm / xtquant
    },
}


def load_config() -> dict:
    """加载调度配置，缺失字段用默认值。"""
    cfg = json.loads(json.dumps(DEFAULT_CONFIG))  # 深拷贝默认值
    if os.path.exists(CONFIG_PATH):
        try:
            with open(CONFIG_PATH, encoding="utf-8") as f:
                user_cfg = json.load(f)
            _deep_merge(cfg, user_cfg)
        except Exception as e:
            logger.error(f"加载配置失败（使用默认）: {e}")
    return cfg


def _deep_merge(base: dict, override: dict) -> dict:
    """递归合并配置字典。"""
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _deep_merge(base[k], v)
        else:
            base[k] = v
    return base


# ---------------------------------------------------------------------------
# 子引擎驱动（复用 master 引擎的 scripts 包切换机制）
# ---------------------------------------------------------------------------
def _load_master_engine():
    """按 PROJECT_ROOT 绝对路径加载主调度器 engine（勿改回裸 `from engine import`）。

    `engine` 是主调度器与各子技能 engine.py 的共享模块名（OPEN-2026-1010-01 同族）：
    本模块若被「已跑过 run_pipeline 的进程」导入，sys.path 最前已被子技能目录占据，
    裸导入会命中子技能引擎（无 _register_subskill_scripts）→ AttributeError。
    已缓存的是主调度器实例时直接复用；否则按绝对路径加载并登记进共享槽位。
    """
    engine_path = os.path.join(PROJECT_ROOT, "engine.py")
    cached = sys.modules.get("engine")
    if cached is not None and os.path.abspath(getattr(cached, "__file__", "")) == os.path.abspath(engine_path):
        return cached
    spec = importlib.util.spec_from_file_location("engine", engine_path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["engine"] = mod
    spec.loader.exec_module(mod)
    return mod


_master_engine = _load_master_engine()
_register_subskill_scripts = _master_engine._register_subskill_scripts
SKILL_MODULES = _master_engine.SKILL_MODULES


def run_stage(stage: str, ctx) -> dict:
    """执行单个阶段子引擎，返回 run() 结果。

    复用 master 引擎的 scripts 包切换 + 模块加载机制，保证与主流程一致。
    成功后更新 ctx.artifacts[stage] 与 ctx.metadata[stage]。
    """
    module_name = SKILL_MODULES.get(stage)
    if not module_name:
        raise ValueError(f"未知阶段: {stage}")

    for key in list(sys.modules.keys()):
        if key == "scripts" or key.startswith("scripts."):
            del sys.modules[key]
    _register_subskill_scripts(stage)
    skill_module = importlib.import_module(module_name)

    logger.info(f"[{stage}] 开始执行...")
    result = skill_module.run(ctx)
    if result.get("success"):
        artifact = result.get("artifact_path", "")
        if artifact:
            ctx.update_artifact(stage, artifact)
        # 已知差异标注（OPEN-2026-0830-05）：此处为整键覆盖，未走主引擎的
        # _merge_stage_metadata 合并——因本调度器的 stage 组合
        # （DATA/FACTOR/PORTFOLIO/REPORT）**不含 BACKTEST**，而全 7 阶段中仅
        # BACKTEST 存在 run() 内自声明 metadata 的模式，覆盖不会丢声明。
        # ⚠️ 若将来给调度器新增 BACKTEST 阶段，必须同步接入 _merge_stage_metadata
        # （否则会静默复现「自声明 metadata 被整键覆盖丢失」缺陷），届时按台账转 P1。
        ctx.metadata[stage] = result.get("metadata", {})
        logger.info(f"[{stage}] 成功，产物: {artifact}")
    else:
        error = result.get("error", "未知错误")
        logger.error(f"[{stage}] 失败: {error}")
        ctx.add_error(f"{stage}: {error}")
    return result


def _set_force_refresh(on: bool = True):
    """设置/清除强制刷新环境变量。"""
    os.environ["QUANT_FORCE_REFRESH"] = "1" if on else "0"


def build_ctx(cfg: dict):
    """根据配置构造 Context。"""
    from scripts.context import Context

    c = cfg.get("ctx", {})
    today = date.today().isoformat()
    start_date = c.get("start_date") or _default_start_date()
    ctx = Context(
        task_id=f"scheduler_{datetime.now():%Y%m%d_%H%M%S}",
        user_intent="组合优化与绩效归因定时刷新",
        current_stage="IDLE",
        target_stages=[],
        stock_pool=c.get("stock_pool") or [],
        benchmark=c.get("benchmark") or "000300.SH",
        start_date=start_date,
        end_date=c.get("end_date") or today,
        strategy_name=c.get("strategy_name") or "",
        strategy_params=c.get("strategy_params") or {},
        data_sources=c.get("data_sources"),
        metadata={
            "backend": c.get("backend") or "paper",
            "scheduler": True,
        },
    )
    return ctx


def _default_start_date() -> str:
    """默认回溯 1 年。"""
    from datetime import timedelta

    return (date.today() - timedelta(days=365)).isoformat()


# ---------------------------------------------------------------------------
# 组合优化刷新任务
# ---------------------------------------------------------------------------
def refresh_portfolio(cfg: dict) -> dict:
    """组合优化报告刷新：DATA→FACTOR→PORTFOLIO→REPORT(portfolio)。"""
    logger.info("=== 开始组合优化报告刷新 ===")
    _set_force_refresh(True)  # 强制刷新 DATA/FACTOR，拿最新行情
    ctx = build_ctx(cfg)
    stages = ["DATA", "FACTOR", "PORTFOLIO"]
    for stage in stages:
        r = run_stage(stage, ctx)
        if not r.get("success"):
            return {"success": False, "error": f"组合优化刷新在 {stage} 失败", "ctx": ctx}

    # 设置组合优化意图，REPORT 阶段生成组合优化报告
    ctx.metadata["report_intent"] = "portfolio"
    ctx.metadata["backend"] = cfg.get("ctx", {}).get("backend", "paper")
    r = run_stage("REPORT", ctx)
    if not r.get("success"):
        return {"success": False, "error": f"组合优化报告生成失败: {r.get('error')}", "ctx": ctx}

    # 可选：刷新后自动调仓（默认关闭）
    if cfg.get("portfolio_report", {}).get("execute_after"):
        logger.info("execute_after=True，刷新后执行实际调仓")
        r_exec = run_stage("EXECUTION", ctx)
        if not r_exec.get("success"):
            return {"success": False, "error": f"自动调仓失败: {r_exec.get('error')}", "ctx": ctx}

    logger.info("=== 组合优化报告刷新完成 ===")
    return {"success": True, "artifact": ctx.get_artifact("REPORT"), "ctx": ctx}


# ---------------------------------------------------------------------------
# 绩效归因刷新任务
# ---------------------------------------------------------------------------
def daily_trading_review(cfg: dict) -> dict:
    """每日交易复盘（W7 由 `refresh_attribution` 改名，旧名保留 alias）。

    两个区块（§2.2）：
      · 本轮成交明细（增量区）：本轮 run_id 的成交，N=0 时出中性声明「本轮无成交」；
      · 账户累计归因（全量区）：照常呈现；与昨日**相同是正常的**（账户确实没变）。

    归因消费的是 EXECUTION 产生的 ledger.jsonl（由交易/LIVE 写入），因此本任务
    不重跑 DATA/FACTOR/EXECUTION，只定位已有 ledger 并重新生成报告。
    若 ledger 不存在，提示先执行模拟/实盘交易。

    ⚠️ W7 前本任务**无条件声明 `orders_executed=0`**（它确实一笔未成交），
    N2 据此 100% 跳过 —— 每日 15:00 空转（OPEN-2026-0831-31）。
    W7 之后：本轮新增由**账本实际算出**（记录内 `run_id`），不再写死，
    未跑 EXECUTION **不等于**降级（`degraded=False`），故不再空转。
    """
    logger.info("=== 开始绩效归因报告刷新 ===")
    ctx = build_ctx(cfg)

    # 定位 EXECUTION 产物（ledger 所在目录）
    execution_dir = os.path.join(_work_dir, "execution")
    ledger_path = os.path.join(execution_dir, "ledger.jsonl")
    if not os.path.exists(ledger_path):
        return {
            "success": False,
            "error": f"未找到 ledger 文件（{ledger_path}），请先执行模拟/实盘交易生成交易账本",
            "ctx": ctx,
        }

    # 设置 EXECUTION 产物路径为 execution 目录（而非具体文件），
    # 供 reports-engine 归因插件的 os.path.isfile 判断正确落在目录上，
    # 从而定位到 execution_dir/ledger.jsonl。
    ctx.update_artifact("EXECUTION", execution_dir)

    # W7（§5.7）：**必须**显式声明归因口径，且**不得**再写死 `orders_executed=0`。
    #
    # 旧实现无条件声明"本轮 0 成交"→ N2 100% skip → 每日 15:00 空转
    # （OPEN-2026-0831-31）。W7 之后：
    #   · `attribution_scope="account"`：定时任务要的是**账户全量复盘**；
    #   · `run_id=ctx.task_id`（scheduler_YYYYmmdd_HHMMSS）：本轮新增由账本
    #     按记录内 run_id **实际算出**，不写死；
    #   · `degraded=False`：未跑 EXECUTION **不等于**降级——降级语义专指
    #     "本轮数据不可信"，本任务只是不重新执行；声明 False 才不会被 N2 误拦。
    # source 留痕便于排障与审计。
    ctx.metadata["EXECUTION"] = {
        "degraded": False,
        "attribution_scope": "account",
        "run_id": ctx.task_id,
        "source": "scheduler",
    }

    # 设置归因意图，REPORT 阶段生成绩效归因报告
    ctx.metadata["report_intent"] = "attribution"
    ctx.metadata["backend"] = cfg.get("ctx", {}).get("backend", "paper")
    r = run_stage("REPORT", ctx)
    if not r.get("success"):
        return {"success": False, "error": f"绩效归因报告生成失败: {r.get('error')}", "ctx": ctx}

    # W3：报告级 skipped 契约——**读而不判**。
    # 正确的跳过 = success is True and artifact == "" and metadata["skipped"] is True。
    # 只满足前两者属契约违约：记 WARN 不阻断（仍是 success，退出码 0）。
    rmeta = r.get("metadata") or {}
    if rmeta.get("skipped"):
        logger.info(
            "本轮无成交，按契约跳过绩效归因报告（skip_reason=%s）：%s",
            rmeta.get("skip_reason", ""),
            rmeta.get("skip_message", ""),
        )
        logger.info("=== 绩效归因报告刷新完成（本轮跳过，零产物）===")
        return {"success": True, "skipped": True, "artifact": "", "ctx": ctx}

    if not ctx.get_artifact("REPORT"):
        logger.warning(
            "绩效归因报告契约违约：阶段成功但零产物且未声明 skipped"
            "（success=True, artifact='', skipped 缺失）→ 按跳过处理，不阻断"
        )
        return {"success": True, "skipped": True, "artifact": "", "ctx": ctx}

    logger.info("=== 每日交易复盘完成 ===")
    return {"success": True, "artifact": ctx.get_artifact("REPORT"), "ctx": ctx}


# W7（§2.2）：「刷新归因」这个名字**承诺内容每次会变**，而账户全量归因在当日
# 无新成交时内容天然不变 —— 名字承诺变化、内容不变，用户读作"没刷新成功"。
# 改名「每日交易复盘」后名字与内容一致。旧名保留为 alias（`--dry-run` 两个名字
# 都可用），避免已存在的调用方/脚本一夜间失效。
refresh_attribution = daily_trading_review


# ---------------------------------------------------------------------------
# 定时调度（标准库 threading）
# ---------------------------------------------------------------------------
def _next_run_time(hour: int, minute: int, now: datetime) -> datetime:
    """计算下一个触发时刻（每天 hour:minute，若今天已过则顺延到明天）。"""
    target = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
    if target <= now:
        target = (now + timedelta(days=1)).replace(hour=hour, minute=minute, second=0, microsecond=0)
    return target


def _schedule_daily(cfg: dict, name: str, hour: int, minute: int, run_fn, stop_event: threading.Event):
    """每日定时任务：到点触发 run_fn。"""
    logger.info(f"[{name}] 定时任务已注册，每天 {hour:02d}:{minute:02d} 触发")
    while not stop_event.is_set():
        now = datetime.now()
        target = _next_run_time(hour, minute, now)
        wait_sec = (target - now).total_seconds()
        if stop_event.wait(wait_sec):
            break
        try:
            result = run_fn(cfg)
            if result.get("success"):
                if result.get("skipped"):
                    # W3：跳过不是失败——不记 error，否则每日 15:00 都会有一条
                    # 刺眼的 ERROR，等于把"本轮无成交"伪装成故障（告警疲劳）。
                    logger.info(f"[{name}] 刷新完成，本轮按契约跳过（无产物）")
                else:
                    logger.info(f"[{name}] 刷新成功，产物: {result.get('artifact')}")
            else:
                logger.error(f"[{name}] 刷新失败: {result.get('error')}")
        except Exception as e:
            logger.exception(f"[{name}] 刷新异常: {e}")


def run_scheduler(cfg: dict):
    """常驻调度：注册两个定时任务并阻塞。"""
    stop_event = threading.Event()
    threads = []

    pr = cfg.get("portfolio_report", {})
    ar = cfg.get("attribution_report", {})

    if pr.get("enabled", True):
        t = threading.Thread(
            target=_schedule_daily,
            args=(cfg, "组合优化", pr.get("hour", 9), pr.get("minute", 30), refresh_portfolio, stop_event),
            daemon=True,
        )
        t.start()
        threads.append(t)

    if ar.get("enabled", True):
        t = threading.Thread(
            target=_schedule_daily,
            args=(cfg, "每日交易复盘", ar.get("hour", 15), ar.get("minute", 0), daily_trading_review, stop_event),
            daemon=True,
        )
        t.start()
        threads.append(t)

    if not threads:
        logger.warning("两个定时任务均被禁用，调度器空转")
    else:
        logger.info(f"调度器已启动，共 {len(threads)} 个定时任务。按 Ctrl+C 停止")

    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        logger.info("调度器停止")
        stop_event.set()


# ---------------------------------------------------------------------------
# 入口
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="组合优化/绩效归因报告定时刷新调度器")
    parser.add_argument(
        "--dry-run", choices=["portfolio", "attribution"], help="立即执行一次指定刷新（不进入常驻调度），用于验证"
    )
    args = parser.parse_args()

    cfg = load_config()

    if args.dry_run == "portfolio":
        result = refresh_portfolio(cfg)
        print(
            "\n组合优化刷新结果:",
            json.dumps(
                {
                    "success": result.get("success"),
                    "artifact": result.get("artifact"),
                    "error": result.get("error"),
                },
                ensure_ascii=False,
                indent=2,
            ),
        )
        sys.exit(0 if result.get("success") else 1)

    if args.dry_run == "attribution":
        result = daily_trading_review(cfg)
        print(
            "\n每日交易复盘结果:",
            json.dumps(
                {
                    "success": result.get("success"),
                    "skipped": result.get("skipped", False),
                    "artifact": result.get("artifact"),
                    "error": result.get("error"),
                },
                ensure_ascii=False,
                indent=2,
            ),
        )
        sys.exit(0 if result.get("success") else 1)

    run_scheduler(cfg)


if __name__ == "__main__":
    main()
