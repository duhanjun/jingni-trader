# ======================================================================
# attribution_ledger_path.py — 绩效归因账本路径的单一事实源
# ----------------------------------------------------------------------
# 背景（OPEN-2026-0828-06）：
#   attribution 管线的 ledger 路径此前在**两处各自推导**——
#     · reports-engine/engine.py（`_run_plugin_enhanced` 归因产物预检）
#     · plugins/attribution_report/render.py（渲染前定位账本）
#   二者都用 `os.path.dirname(artifact)` 求目录后拼 `ledger.jsonl`。
#
#   而 EXECUTION 阶段在 PORTFOLIO 权重缺失时**降级**返回
#   `artifact_path = AUDIT_LOG_PATH`（即 `.../execution/trade_log.jsonl`，
#   该文件并未生成）。此时 isfile/isdir 均为假，dirname 推导退化成
#   "把文件名当目录"，拼出 `trade_log.jsonl\ledger.jsonl` 畸形路径，
#   归因报告第 4 步（REPORT）必失败。
#
# 治理：路径推导收敛到本模块单一实现，两处调用方只消费结果：
#   1) 产物是已存在的文件 → 取其所在目录
#   2) 产物是已存在的目录 → 取该目录本身
#   3) 产物不存在（EXECUTION 降级）→ 复用 paper_ledger.get_default_ledger_path()
#      所在目录 —— 与 EXECUTION 写空账本用的是同一个函数，
#      保证"写到哪、就去哪读"，消除两处推导分叉。
#
# 零新依赖：仅标准库。paper_ledger 按**绝对文件路径**加载（跨 scripts 包安全），
#   与主 scripts 包当前指向哪个子引擎无关。
#
# 幂等：本模块只做纯路径计算，无写入、无全局副作用，可重复调用。
# ======================================================================
from __future__ import annotations

import importlib.util as _ilu
import json
import logging
import os
import sys

logger = logging.getLogger("reports-engine.attribution_ledger_path")

# execution-monitor-engine 的 scripts 目录（相对本文件：../../execution-monitor-engine/scripts）
_EXEC_SCRIPTS_DIR = os.path.abspath(
    os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "..",
        "..",
        "execution-monitor-engine",
        "scripts",
    )
)
_PAPER_LEDGER_FILE = os.path.join(_EXEC_SCRIPTS_DIR, "paper_ledger.py")

# 固定模块名：避免与运行期 `scripts.paper_ledger` 互相覆盖（两者是不同命名空间）
_PAPER_LEDGER_MOD = "_paper_ledger_shared"


def _load_paper_ledger():
    """按文件路径加载 execution-monitor-engine 的 paper_ledger 模块。

    返回 None 表示不可用（B 树无该运行代码 / pydantic 缺失 / 文件不存在），
    调用方必须走等价回退，不得因此抛错击穿管线。
    """
    cached = sys.modules.get(_PAPER_LEDGER_MOD)
    if cached is not None:
        return cached
    if not os.path.isfile(_PAPER_LEDGER_FILE):
        return None
    spec = _ilu.spec_from_file_location(_PAPER_LEDGER_MOD, _PAPER_LEDGER_FILE)
    if spec is None or spec.loader is None:
        return None
    mod = _ilu.module_from_spec(spec)
    sys.modules[_PAPER_LEDGER_MOD] = mod
    spec.loader.exec_module(mod)
    return mod


def get_default_ledger_path() -> str:
    """账本默认路径：优先复用 execution-monitor-engine 的权威实现。

    与 `skills/execution-monitor-engine/scripts/paper_ledger.py` 的
    `get_default_ledger_path()` 是同一口径（同一组环境变量）。

    B 树（`core/ir/_shared/skills/jingni-trader/`）按红线剔除
    execution-monitor-engine 运行代码，加载不到 paper_ledger.py，故保留等价
    回退分支——环境变量口径与权威实现逐字一致，仅在加载失败时启用。

    ⚠️ 回退分支必须与 paper_ledger 保持同口径（2026-08-28 D10）：
    paper_ledger 默认分支已改为纳入 QUANT_WORK_DIR；此处回退若仍硬编码
    "./workspace/execution"，B 树就会与 A 树分叉——B 树无 paper_ledger 可加载，
    **永远走回退分支**，分叉在 B 树侧是 100% 复现而非边缘场景。
    故回退分支同步改为同一表达式。一致性由
    tests/execution_monitor_engine/test_paper_ledger_path_parity.py 的三态
    （真实模块 / 回退分支 / config）交叉比对锁定。
    """
    mod = None
    try:
        mod = _load_paper_ledger()
    except Exception:  # noqa: BLE001 加载失败一律降级到等价回退，不击穿管线
        mod = None
    if mod is not None:
        fn = getattr(mod, "get_default_ledger_path", None)
        if callable(fn):
            return str(fn())
    default_execution_dir = os.path.join(os.environ.get("QUANT_WORK_DIR", "./workspace"), "execution")
    return os.environ.get(
        "PAPER_LEDGER_PATH",
        os.path.join(os.environ.get("EXECUTION_DIR", default_execution_dir), "ledger.jsonl"),
    )


def resolve_execution_dir(execution_artifact: str | None) -> str:
    """由 EXECUTION 产物路径解析其所在目录（账本/trade_log 的父目录）。

    推导优先级（顺序不可调换，每一条都由实测事故反向确立）：
      ① 产物是已存在的文件 → 取其所在目录
      ② 产物是已存在的目录 → 取该目录本身
      ③ 产物路径不存在 / 产物为 None
         → 回落到 `get_default_ledger_path()` 的目录，即** EXECUTION 阶段实际
            写账本的位置**。

    关于 ③ 为何必须回落默认账本目录（2026-08-28 二次修正，D10 根因治理后）：

    第一版此处是「取产物自身的 dirname，绝不回落默认」，那是**在特定缺陷下的
    临时规避**，不是正解。当时的实测依据是：
      `get_default_ledger_path()` 默认分支硬编码 "./workspace/execution"、不看
      QUANT_WORK_DIR，与 execution 侧 config 分叉，回落会读到他人遗留账本
      （0 成交任务产出 43KB 完整归因报告，把别人成交算成自己盈亏）。

    该缺陷现已在**根因处**治理：`paper_ledger.get_default_ledger_path()` 默认
    分支改为与 execution 侧 config 同口径（纳入 QUANT_WORK_DIR）。根因消除后，
    「回落到默认账本目录」重新成为**正确解而非错误解**，理由如下——

    关键判据：**EXECUTION 自己就是用 `get_default_ledger_path()` 写账本的**
    （engine.py:571 写空账本、PaperExecutor.__init__:185 决定真实成交写入位置）。
    因此「EXECUTION 写到哪」恒等于「get_default_ledger_path() 指到哪」，
    与产物声明的目录无关。反倒是「取产物 dirname」在下列场景会**读错位置**：

      | 场景                          | 产物 dirname              | EXECUTION 实际写账本处（=默认） | 取 dirname |
      |-------------------------------|---------------------------|----------------------------------|-----------|
      | 只设 QUANT_WORK_DIR（生产常态）| <QWD>/execution           | <QWD>/execution                  | ✓ 巧合对  |
      | 显式设 EXECUTION_DIR          | <QWD>/execution           | <EXD>                            | ✗ 读空目录 |
      | 显式设 PAPER_LEDGER_PATH      | <QWD>/execution           | <PLP 所在目录>                    | ✗ 读空目录 |

    即：取 dirname 只在默认场景下"碰巧对"，一旦用户显式覆盖环境变量（这正
    是该环境变量存在的意义）就会读到空目录、误判为「无交易」。而回落默认在
    **全部场景**都与写入侧一致。

    结论：删掉规避，回落到单一事实源。这是「根因治理后删除临时绕行」的
    标准收尾——保留规避反而是多余复杂度 + 潜在错误源。
    一致性由以下测试锁定（任一分叉即失败）：
      · tests/execution_monitor_engine/test_paper_ledger_path_parity.py（两处口径同源）
      · tests/reports_engine/test_attribution_ledger_path.py（③ 回落语义）

    参数:
        execution_artifact: `ctx.get_artifact("EXECUTION")` 的返回值，可能为 None。
    返回:
        目录路径字符串（调用方只用于 os.path.join，不做 isdir 假设）。
    """
    if execution_artifact:
        if os.path.isfile(execution_artifact):
            return os.path.dirname(execution_artifact) or "."
        if os.path.isdir(execution_artifact):
            return execution_artifact
        # 产物路径不存在（EXECUTION 降级，artifact 指向未生成的 AUDIT_LOG_PATH）：
        # 不得把"文件名"当目录拼接（OPEN-2026-0828-06 畸形路径根因）。
        # 此时产物不含可信目录信息，回落到 EXECUTION 实际写账本处。

    return os.path.dirname(get_default_ledger_path()) or "."


def resolve_ledger_path(execution_artifact: str | None) -> str:
    """解析 ledger.jsonl 路径（归因报告唯一权威入口）。"""
    return os.path.join(resolve_execution_dir(execution_artifact), "ledger.jsonl")


def resolve_trade_log_path(execution_artifact: str | None) -> str:
    """解析 trade_log.json 路径（与 ledger 同目录，AttributionAnalyzer 可选消费）。"""
    return os.path.join(resolve_execution_dir(execution_artifact), "trade_log.json")


# ----------------------------------------------------------------------
# W7（2026-09-01）：归因口径（窗口声明制）的 reports 侧转出口
# ----------------------------------------------------------------------
# 实现**只在** execution-monitor-engine 的 `paper_ledger.filter_records`
# （同 get_default_ledger_path 的跨引擎共享口径）：过滤若在两个引擎各写一遍，
# 就重回"两处各判一次"的分叉病——本模块的存在意义正是消灭这类分叉。
#
# B 树（`core/ir/_shared/skills/jingni-trader/`）按红线剔除 execution-monitor-engine
# 运行代码，加载不到 paper_ledger.py，故保留等价回退（与 get_default_ledger_path
# 同手法：回退分支与权威实现**逐字同口径**，仅在加载失败时启用）。
# ----------------------------------------------------------------------


def _filter_records_fallback(records, scope="account", run_id=None, since=None):
    """`paper_ledger.filter_records` 的等价回退（B 树专用，口径逐字一致）。"""
    if since is not None:
        raise NotImplementedError("since（增量口径）不在 W7 v1 范围（Backlog）")
    if scope not in ("account", "run"):
        raise ValueError(f"未知归因口径 scope={scope!r}，合法取值 ('account', 'run')")
    if scope == "account":
        return list(records)
    rid = str(run_id or "").strip()
    if not rid:
        logger.warning("scope='run' 但未给出 run_id → 无窗可切，按窗口内 0 笔处理")
        return []
    return [
        r
        for r in records
        if str((r.get("run_id", "") if isinstance(r, dict) else getattr(r, "run_id", "")) or "") == rid
    ]


def filter_records(records, scope="account", run_id=None, since=None):
    """按声明口径过滤成交记录（**唯一实现在 paper_ledger.filter_records**）。

    参数与语义见 `paper_ledger.filter_records`；本函数只负责跨引擎取得该实现。
    """
    mod = None
    try:
        mod = _load_paper_ledger()
    except Exception:  # noqa: BLE001 加载失败一律降级到等价回退，不击穿管线
        mod = None
    fn = getattr(mod, "filter_records", None) if mod is not None else None
    if callable(fn):
        return fn(records, scope=scope, run_id=run_id, since=since)
    return _filter_records_fallback(records, scope=scope, run_id=run_id, since=since)


def count_new_fills(records, run_id=None) -> int:
    """本轮新增笔数（run_id 精确匹配；空 run_id → 0，不告警）。

    实现同样在 `paper_ledger.count_new_fills`，B 树走等价回退。
    """
    mod = None
    try:
        mod = _load_paper_ledger()
    except Exception:  # noqa: BLE001
        mod = None
    fn = getattr(mod, "count_new_fills", None) if mod is not None else None
    if callable(fn):
        return int(fn(records, run_id))
    rid = str(run_id or "").strip()
    if not rid:
        return 0
    return sum(
        1
        for r in records
        if str((r.get("run_id", "") if isinstance(r, dict) else getattr(r, "run_id", "")) or "") == rid
    )


class DataLineageIncomplete(RuntimeError):
    """W7（§3.2 规则 3）：首屏数据血缘卡的**必填字段取不到**。

    血缘卡是出报告的**前置条件**，不是装饰。任一必填字段缺失 → 整份报告 skip：
    不留空占位、不填 0、不填"—"充数（与模板既有「卡片为空则整段省略」同红线）。

    为何做成独立异常类型而非裸 RuntimeError：调用方（reports-engine/engine.py）
    要能把「血缘卡渲染不出」与「报告生成真失败」区分开——前者按 **skipped 契约**
    返回（success=True + 零产物），后者才是管线失败。裸 RuntimeError 无法区分，
    会把"该 skip"错判成"该报错"（W3 层级语义的同一条纪律）。
    """


def _read_ledger_records(ledger_path: str) -> list:
    """读取账本记录（与 AttributionAnalyzer.load 同口径：逐行 json.loads，坏行跳过）。

    为何不用 `paper_ledger.read_paper_trades`（pydantic 校验）：判据侧只需
    `run_id` / `trade_date` 两个字段，且必须与归因侧**逐行一致**（否则
    "窗口内 N 笔"与报告里的 N 对不上，反而制造新的口径分叉）。
    """
    records = []
    if not ledger_path or not os.path.isfile(ledger_path):
        return records
    try:
        with open(ledger_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    records.append(json.loads(line))
                except Exception as e:  # noqa: BLE001 坏行跳过，与归因侧一致
                    logger.warning("ledger 损坏行已跳过: %s - %s", ledger_path, e)
    except Exception as e:  # noqa: BLE001 读不到 → 空列表（窗口不可推导，不推定）
        logger.warning("归因窗口统计：ledger 读取失败（按未知处理）: %s - %s", ledger_path, e)
        return []
    return records


# ----------------------------------------------------------------------
# W1（2026-08-31）：EXECUTION 本轮「是否零成交」判定的单一事实源
# ----------------------------------------------------------------------
# 缺陷背景（与本模块上一节同源，属同一类事故的第二形态）：
#   EXECUTION 在 PORTFOLIO 权重缺失时**降级**返回 `degraded=True` +
#   `orders_executed=0`，账本里躺着的仍是**上一轮/他人**的历史成交。归因报告
#   照常把这份历史账本渲染成一份"看起来完全正常的绩效归因"——
#   **静默把别人的成交算成本轮绩效**。本模块头部的注释已记录过第一次形态
#   （0 成交任务产出 43KB 完整归因报告）。
#
# 为什么判据必须收敛到一处（而不是 engine.py / render.py 各写一遍）：
#   消费方恰好是当年各写一遍路径推导的那两处——
#     · reports-engine/engine.py（`_run_plugin_enhanced` 归因路由：决定**出不出**报告）
#     · plugins/attribution_report/render.py（决定**怎么呈现**报告）
#   两处若各判定一次，就重新制造"一处出一个不出 / 一处标注一处不标注"的分叉，
#   与 OPEN-2026-0828-06 的治理结论直接冲突。故与本模块的路径推导同理，收敛。
#
# 契约（三态，不做二值假设）：
#   · `degraded` 为 None  ← ctx.metadata["EXECUTION"] 缺失（老调用方 / 单测）
#   · `orders_executed` 为 None ← 阶段未声明成交量（解析失败同样按未声明处理）
#   二者缺失时**不推定**降级、也不推定零成交：老路径行为保持原样（照常出报告），
#   避免把历史调用方一夜间变成"不出报告"。
#
# 幂等：纯函数，无 IO、无全局副作用。
#
# W1.5（2026-08-31 覆盖面补齐）：原 N2 判据要求 `degraded` 为真**且**成交 ≤ 0，
# 漏掉三类生产可达路径（Turing 64 组 metadata 真值表实测 12 组漏过）：
#   ① 定时任务 `report_scheduler.refresh_attribution` 不跑 EXECUTION、不设
#      ctx.metadata["EXECUTION"] → 判据读到 None → 既不出 skip 也不打横幅；
#   ② master 缓存命中分支不写 ctx.metadata[stage] → 同样裸奔
#      （W4/F5 已让 EXECUTION 缓存从"永不命中"变"可能命中"，此路径已变活）；
#   ③ 成功路径 0 成交：execution-monitor-engine 成功分支根本不写 `degraded` 键
#      （全仓仅降级分支写），故 `degraded` 前置使该路径永远拦不住。
# 处置：`degraded` **不再是 N2 的前置条件**——只要 EXECUTION **声明**了本轮
# 成交 ≤ 0，即判定本轮无成交。声明缺失（None）仍不推定，保持三态语义不变。
#
# 同时补类型归一化（同类缺陷的第二形态）：
#   · `degraded="false"/"0"` 旧实现走 `bool()` → True，**反向误伤**正常轮次；
#   · `orders_executed="abc"` 解析失败静默落 None → 闸门失效且无告警。
# ----------------------------------------------------------------------

# `degraded` 归一化的真/假字面量集合（大小写不敏感；1/0 与 True/False 等价）
_DEGRADED_TRUE = (True, "true", "1", 1)
_DEGRADED_FALSE = (False, "false", "0", 0)


def _normalize_degraded(raw) -> bool | None:
    """把 `degraded` 的原始值归一化为 True / False / None（不可判定）。

    仅 True / "true" / "1" / 1 判真，仅 False / "false" / "0" / 0 判假；
    其余非 None 值（脏数据，如 "yes" / "None" / {}）一律落 None 并 WARN——
    **不静默按真处理**（旧实现 `bool("false")` → True，属反向误伤）。
    """
    if raw is None:
        return None
    if isinstance(raw, str):
        _v = raw.strip().lower()
    else:
        _v = raw
    if _v in _DEGRADED_TRUE:
        return True
    if _v in _DEGRADED_FALSE:
        return False
    if isinstance(raw, (bool, int)):
        # bool/int 已在上面两分支覆盖，此处仅防御未来新增字面量
        return bool(raw)
    logger.warning("EXECUTION metadata degraded 取值不可判定（按未知处理，不推定降级）: %r", raw)
    return None


def _normalize_orders(raw) -> int | None:
    """把 `orders_executed` 的原始值归一化为 int / None（未声明）。

    解析失败落 None **并 WARN**——旧实现静默落 None 会让 N2 闸门失效且无任何
    告警留痕（"闸门静默失效"），此处按「不静默」红线补上。
    """
    if raw is None:
        return None
    if isinstance(raw, bool):
        # bool 是 int 子类，True/False 会被 int() 解析成 1/0，掩盖类型错误
        logger.warning("EXECUTION metadata orders_executed 为 bool（按未声明处理）: %r", raw)
        return None
    try:
        return int(raw)
    except (TypeError, ValueError):
        logger.warning("EXECUTION metadata orders_executed 无法解析为整数（按未声明处理）: %r", raw)
        return None


def inspect_execution_round(execution_metadata, ledger_path: str | None = None, scope=None) -> dict:
    """判定 EXECUTION 本轮成交状态与**归因窗口**，供归因报告「出不出」与「怎么标注」消费。

    W7 修订（窗口声明制，w7-semantics.md §4/§5.4）：
        · 「本轮」从**口径**降级为**标注**：账本自带 `run_id`，本轮新增恒可算；
          出不出报告改由**窗口**判据 `no_fill_in_window` 决定；
        · `no_fill_this_round` 语义收窄为「本轮新增 = 0」（用于标注与 run 切片判据），
          **不再单独决定出不出报告**——定时任务 0 成交不再 100% 空转（§2）。

    参数:
        execution_metadata: `ctx.metadata["EXECUTION"]`（dict 或 None）
        ledger_path: 账本路径（用于计算窗口笔数 / 本轮新增 / 窗口起止）；
            None 表示无从读取 → 相关字段落 None（不推定）。
        scope: 显式口径覆盖（缺省取 metadata["attribution_scope"]，再缺省 "account"）

    返回:
        {
            "degraded": bool | None,          # None = 无 EXECUTION metadata（口径未知，不推定）
            "orders_executed": int | None,    # None = 未声明/不可解析
            "no_fill_this_round": bool,       # 本轮新增 = 0（**只用于标注/run 切片判据**）
            "no_fill_in_window": bool,        # **N2 判据**：不得出带数字的报告
            "show_backfill_notice": bool,     # 红色横幅（异常专用）：口径不一致
            # ── W7 新增 ──
            "scope": str,                     # "account" / "run"
            "run_id": str,                    # 本次运行标识（空 = 老账本/未声明）
            "declaration_source": str,        # "explicit"（调用方声明）/ "default"（缺省 account）
            "window_fills": int | None,       # 窗口内成交笔数（None = 无从推导）
            "new_fills": int | None,          # 本轮新增笔数（run_id 精确匹配）
            "window_start": str, "window_end": str,
        }

    N2 判据（四选一即 skip，§4 表格第 2 条）：
        ① `scope=="run"` 且本轮新增 == 0；
        ② 窗口内成交 == 0（含账本全空 / 不可读）；
        ③ `degraded is True`（本轮数据不可信 → 全量口径同样不可信，§4.1：
           不可信的口径下不许出任何带数字的报告，否则是把 P0 从本轮扩散到全量）；
        ④ `scope` 未声明且无法从账本推导窗口（保留 OPEN-2026-0831-30 三态语义）。
    """
    meta = execution_metadata if isinstance(execution_metadata, dict) else {}

    degraded = _normalize_degraded(meta.get("degraded", None))
    orders = _normalize_orders(meta.get("orders_executed", None))

    # ── 口径声明（W7）：调用方显式声明 > metadata > 缺省 account ──────────────
    raw_scope = scope if scope is not None else meta.get("attribution_scope", None)
    declared_scope = False
    resolved_scope = "account"
    if isinstance(raw_scope, str):
        _s = raw_scope.strip().lower()
        if _s in ("account", "run"):
            resolved_scope = _s
            declared_scope = True
        elif _s == "":
            pass  # 空串按未声明处理（缺省 account，不告警：历史调用方普遍如此）
        else:
            logger.warning("EXECUTION metadata attribution_scope 取值非法（按 account 处理）: %r", raw_scope)

    run_id = str(meta.get("run_id") or "").strip()

    # ── 窗口统计：读得到就算，读不到落 None（不推定）───────────────────────────
    window_fills: int | None = None
    new_fills: int | None = None
    window_start = ""
    window_end = ""
    if ledger_path:
        all_records = _read_ledger_records(ledger_path)
        window_records = filter_records(all_records, scope=resolved_scope, run_id=run_id)
        window_fills = len(window_records)
        new_fills = count_new_fills(all_records, run_id)
        dates = sorted({str(r.get("trade_date", "") or "") for r in window_records} - {""})
        if dates:
            window_start, window_end = dates[0], dates[-1]

    # 本轮新增 = 0：账本能算则按账本；算不出才回落到 EXECUTION 声明值（三态：不推定）
    if new_fills is not None:
        no_fill_this_round = new_fills == 0
    else:
        no_fill_this_round = (orders is not None and orders <= 0) or (degraded is True and orders is None)

    no_fill_in_window = (
        (resolved_scope == "run" and (new_fills or 0) == 0)
        or (window_fills is not None and window_fills == 0)
        or (degraded is True)
        or (not declared_scope and window_fills is None)
    )

    # 红色横幅降级为**异常专用**（W7 §3.3）：正常路径（account 全量 + 血缘卡声明）下
    # 不再出现；仅在"声明 run 却渲染了不止本轮"这类**口径不一致**时触发。
    # ⚠️ 已归档（OPEN-2026-0831-35）：本判据**结构上不可达**。
    # `window_fills` = |filter_records(all, scope="run", run_id=rid)|，
    # `new_fills`    = count_new_fills(all, rid)，两者共用同一个
    # 「run_id 相等」谓词（paper_ledger._record_field），故恒等，`!=` 永不成立。
    # 穷举 7 种账本形态 × 2 口径 × 4 run_id = 56 组输入，show_backfill_notice 全为 False。
    # 不要「修」成另一个计数定义 —— 那是换口径，不是检出不一致。
    inconsistent_scope = (
        resolved_scope == "run" and window_fills is not None and new_fills is not None and window_fills != new_fills
    )

    return {
        "degraded": degraded,
        "orders_executed": orders,
        "no_fill_this_round": no_fill_this_round,
        "no_fill_in_window": no_fill_in_window,
        "show_backfill_notice": bool(inconsistent_scope),
        # ── W7 窗口声明制字段 ──
        "scope": resolved_scope,
        "run_id": run_id,
        "declaration_source": "explicit" if declared_scope else "default",
        "window_fills": window_fills,
        "new_fills": new_fills,
        "window_start": window_start,
        "window_end": window_end,
    }
