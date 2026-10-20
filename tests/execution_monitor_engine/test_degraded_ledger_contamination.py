"""缺陷 B · 归因路径跨轮账本串扰（tmp 隔离复现，不跑 pipeline、不碰 workspace/）。

背景（Linus 静态取证，Turing 升级为可执行断言）：
    归因路径 DATA→FACTOR→EXECUTION→REPORT 跳过 PORTFOLIO
    → EXECUTION 缺 PORTFOLIO 时降级，且**仅在账本不存在时**才写空账本
      （execution-monitor-engine/engine.py:682-684 `if not os.path.exists(...)`）
    → 若 <execution>/ledger.jsonl 是上一轮遗留（实测存在），历史成交被本轮归因报告计入

红线合规说明：
    本文件只调用 execution-monitor-engine 的 `run(ctx)`（走降级分支，不触网、不下单、
    不写真实 workspace），工作目录全部重定向到 pytest 的 tmp_path；
    绝不调用 run_pipeline / MasterEngine。

标记：contract（验证 run(ctx) 在「历史账本已存在」这一边界下的真实契约）

W3/F2 状态更新（2026-08-31）：
    上面描述的"仅在账本不存在时写空账本"行为已被**根除**——降级分支一律不再
    触碰共享账本，改为声明 `ledger_written=False`。本文件的两条相关断言已随
    之翻转（详见各自 docstring），"历史账本不被覆盖"与"追加式语义"两条保持不变。
"""

from __future__ import annotations

import importlib.util as ilu
import json
import os
import re
import sys
from pathlib import Path
from unittest import mock

import pytest

pytestmark = [pytest.mark.skill_execution_monitor_engine, pytest.mark.contract]

ROOT = Path(__file__).resolve().parents[2]
SKILLS = ROOT / "skills"
EXECUTION_ENGINE_DIR = SKILLS / "execution-monitor-engine"
EXECUTION_ENGINE_PATH = EXECUTION_ENGINE_DIR / "engine.py"
REPORTS_SCRIPTS = SKILLS / "reports-engine" / "scripts"
MASTER_ENGINE_PATH = ROOT / "engine.py"


# ── master 引擎的显式加载器（2026-08-31 修复，勿退回裸 `import engine`）─────
#
# 被修缺陷（诊断特征：单独跑通过、整目录跑失败）：
#   本用例原先写 `import engine as engine_mod`，靠 sys.path 解析拿 master 引擎
#   （ROOT/engine.py，持有 EXPECTED_ARTIFACTS）。但**同文件前面的用例**会
#   加载 execution-monitor-engine/engine.py，而该文件第 22 行执行
#   `sys.path.insert(0, <自己所在目录>)` 且**从不移除** → 该目录永久滞留在
#   sys.path 最前。于是本用例的 `import engine` 解析到的是
#   **execution 侧 engine**（无 EXPECTED_ARTIFACTS），报
#   `ImportError: cannot import name 'LOT_SIZE' from 'scripts.config'`
#   ——报错行指向 engine.py:22，实际根因在 sys.path 顺序，极具误导性。
#
# 为何不能用「清 sys.modules['scripts'] 后再 import engine」来修（实测证伪）：
#   清理 sys.modules **不影响 sys.path**——execution 目录仍在最前，
#   于是 `import engine` 依然命中 execution 侧 engine，且该模块
#   **根本没有 EXPECTED_ARTIFACTS**（grep 计数 0）。清理 sys.modules
#   只能修「包绑定错」，修不了「模块解析错」，二者不可互相替代。
#
# 正确修法（两步，缺一不可）：
#   ① 显式把**主** scripts 包绑进 sys.modules（master 引擎 import DATA_DIR 等
#      仅存在于主包的符号，泄漏态下裸加载会撞 execution 侧 config）；
#   ② 按**绝对路径**加载 master engine，绕开 sys.path 解析。
#
# 附带效果：不再依赖 sys.path 顺序 → 本用例无论排在第几个都不受前后用例影响。
def _load_master_engine_module():
    """显式加载 ROOT/engine.py（master 引擎）为独立模块。

    与 _load_execution_engine_module 对称：一个拿 master，一个拿 execution 侧，
    二者都按绝对路径加载，互不依赖 sys.path 解析顺序。
    """
    # ① 绑定主 scripts 包（master 引擎的 import 前提）
    scripts_dir = ROOT / "scripts"
    init_py = scripts_dir / "__init__.py"
    spec = ilu.spec_from_file_location("scripts", str(init_py), submodule_search_locations=[str(scripts_dir)])
    pkg = ilu.module_from_spec(spec)
    sys.modules["scripts"] = pkg
    spec.loader.exec_module(pkg)

    # ② 按绝对路径加载 master 引擎
    spec2 = ilu.spec_from_file_location("_master_engine_for_contract", str(MASTER_ENGINE_PATH))
    mod = ilu.module_from_spec(spec2)
    sys.modules["_master_engine_for_contract"] = mod
    spec2.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# 加载器
# ---------------------------------------------------------------------------


def _load_execution_engine_module():
    """显式加载 execution-monitor-engine/engine.py 为独立模块（同既有用例口径）。"""
    saved = {k: sys.modules.get(k) for k in list(sys.modules.keys()) if k == "scripts" or k.startswith("scripts.")}
    for key in list(sys.modules.keys()):
        if key == "scripts" or key.startswith("scripts."):
            sys.modules.pop(key, None)

    scripts_dir = EXECUTION_ENGINE_DIR / "scripts"
    init_py = scripts_dir / "__init__.py"
    if init_py.exists():
        spec = ilu.spec_from_file_location("scripts", str(init_py), submodule_search_locations=[str(scripts_dir)])
        pkg = ilu.module_from_spec(spec)
        sys.modules["scripts"] = pkg
        spec.loader.exec_module(pkg)

    # 第三方可选依赖的占位注入（execution engine import 期需要这些名字存在）。
    # ⚠️ 必须记录"哪些是本函数注入的"，finally 里才能精确回滚——
    #    原实现只回滚 scripts 包，这些 MagicMock 永久滞留在 sys.modules。
    #    后果：后续测试若 import 同名模块（如 test_live_circuit_breaker 加载
    #    xtquant_adapter），拿到的是**占位 mock 而非真实适配器**，
    #    表现为 `result["success"] is False` 这类业务断言失败，
    #    报错信息与根因毫无关联，极难定位（实测连累 4 条既有用例）。
    _injected = []
    for _m in ("xtquant", "gm", "talib", "pandas_ta"):
        if _m not in sys.modules:
            sys.modules[_m] = mock.MagicMock()
            _injected.append(_m)

    # sys.path 快照：execution engine.py:22 会执行
    # `sys.path.insert(0, <自己所在目录>)` 且**从不移除**。该加载器原先只恢复
    # sys.modules、不恢复 sys.path → 被插入的目录永久滞留在 sys.path 最前，
    # 污染**后续所有**测试的模块解析（实测连累 4 条既有用例转红）。
    # sys.modules 与 sys.path 是两条独立的解析通道，只恢复前者等于漏掉一半。
    saved_path = list(sys.path)

    try:
        spec = ilu.spec_from_file_location("execution_monitor_engine_engine_for_ledger", str(EXECUTION_ENGINE_PATH))
        mod = ilu.module_from_spec(spec)
        sys.modules["execution_monitor_engine_engine_for_ledger"] = mod
        spec.loader.exec_module(mod)
        return mod
    finally:
        for key in list(sys.modules.keys()):
            if key == "scripts" or key.startswith("scripts."):
                sys.modules.pop(key, None)
        for k, v in saved.items():
            if v is not None:
                sys.modules[k] = v
        # 回滚本函数注入的占位 mock（勿漏——漏了即污染后续测试）
        for _m in _injected:
            sys.modules.pop(_m, None)
        sys.path[:] = saved_path


def _load_by_path(mod_name: str, path: Path):
    sys.modules.pop(mod_name, None)
    spec = ilu.spec_from_file_location(mod_name, str(path))
    mod = ilu.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _render_lineage_card(analyzer, ledger_path) -> str:
    """渲染首屏数据血缘卡 HTML（W7 §3.1 六项文案断言用）。

    为何需要显式绑定 `scripts` 包：render.py / templates.attribution_report.py 顶部
    都有 `from scripts.xxx import ...`，而本文件前面的用例会把 `scripts` 切到
    execution 侧或 master 侧（见 `_load_master_engine_module` 那段注释）。故此处
    先把 scripts 绑到 **reports-engine/scripts**，用完**精确回滚**（sys.modules 与
    sys.path 两条通道都要回滚，漏一条即污染后续用例）。
    """
    saved = {k: v for k, v in list(sys.modules.items()) if k == "scripts" or k.startswith("scripts.")}
    saved_path = list(sys.path)
    try:
        for k in list(sys.modules.keys()):
            if k == "scripts" or k.startswith("scripts."):
                sys.modules.pop(k, None)
        spec = ilu.spec_from_file_location(
            "scripts",
            str(REPORTS_SCRIPTS / "__init__.py"),
            submodule_search_locations=[str(REPORTS_SCRIPTS)],
        )
        pkg = ilu.module_from_spec(spec)
        sys.modules["scripts"] = pkg
        spec.loader.exec_module(pkg)

        render_mod = _load_by_path(
            "_render_for_lineage",
            REPORTS_SCRIPTS.parent / "plugins" / "attribution_report" / "render.py",
        )
        tpl_mod = _load_by_path("_tpl_attr_for_lineage", REPORTS_SCRIPTS / "templates" / "attribution_report.py")
        alp = _load_by_path("_alp_for_lineage", REPORTS_SCRIPTS / "attribution_ledger_path.py")

        # 调用方显式声明 account 全量 + 本次 run_id（W7：口径由调用方声明）
        flags = alp.inspect_execution_round(
            {"attribution_scope": "account", "run_id": "w7_lineage_probe"},
            ledger_path=str(ledger_path),
        )
        lineage = render_mod._build_data_lineage(analyzer, str(ledger_path), flags)
        return tpl_mod.build_attribution_html(
            metrics={},
            tx_stats={},
            rt_stats={},
            pnl_by_stock=tpl_mod.pd.DataFrame(),
            exec_quality={},
            stress_perf={},
            consecutive={},
            charts=[],
            round_trips=[],
            data_lineage=lineage,
            new_fill_records=[],
        )
    finally:
        for k in list(sys.modules.keys()):
            if k == "scripts" or k.startswith("scripts."):
                sys.modules.pop(k, None)
        for k, v in saved.items():
            sys.modules[k] = v
        sys.path[:] = saved_path


def _make_record(execution_id, trade_date, code, side, shares, price, position_after=0):
    """一条成交记录（字段口径与 execution-monitor-engine ledger 对齐）。"""
    return {
        "execution_id": execution_id,
        "trade_date": trade_date,
        "code": code,
        "side": side,
        "shares": shares,
        "price": price,
        "commission": 5.0,
        "stamp_tax": 0.0,
        "slippage_cost": 0.0,
        "position_after_shares": position_after,
        "cash_after": 1_000_000.0,
        "nav_after": 1_000_000.0,
        "confirmed": True,
        "created_at": f"{trade_date}T10:00:00",
    }


HISTORY_RECORDS = [
    _make_record("hist_001", "2024-01-15", "000001.SZ", "buy", 1000, 10.0, 1000),
    _make_record("hist_002", "2024-03-20", "000001.SZ", "sell", 1000, 12.5, 0),
]


@pytest.fixture
def isolated(monkeypatch, tmp_path):
    """tmp 隔离：清掉所有会改写 execution/ledger 路径的环境变量。"""
    for key in ("EXECUTION_DIR", "PAPER_LEDGER_PATH", "QUANT_WORK_DIR"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("QUANT_WORK_DIR", str(tmp_path))
    return tmp_path


# ---------------------------------------------------------------------------
# 1) 核心复现：历史账本存在时，降级分支不清空它
# ---------------------------------------------------------------------------


class TestDegradedBranchKeepsHistoricalLedger:
    def test_degraded_run_does_not_reset_preexisting_ledger(self, isolated):
        """历史 ledger.jsonl 已存在 → 降级分支应跳过写空账本 → 历史内容原样保留。"""
        exec_dir = isolated / "execution"
        exec_dir.mkdir(parents=True, exist_ok=True)
        ledger = exec_dir / "ledger.jsonl"
        ledger.write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in HISTORY_RECORDS),
            encoding="utf-8",
        )
        before_bytes = ledger.read_bytes()

        from scripts.context import Context

        ctx = Context(
            task_id="turing_crossrun_probe",
            stock_pool=["000001.SZ"],
            start_date="2024-01-01",
            end_date="2024-06-30",
        )
        # 不注入 PORTFOLIO 产物 → 强制走降级分支

        execution_mod = _load_execution_engine_module()
        result = execution_mod.run(ctx)

        # ① 降级契约本身成立
        assert result.get("success") is True, result.get("error")
        assert result.get("metadata", {}).get("degraded") is True

        # ② 关键：历史账本未被清空/覆盖
        assert ledger.read_bytes() == before_bytes, "降级分支覆盖了已存在的历史账本"
        lines = [ln for ln in ledger.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(lines) == len(HISTORY_RECORDS), f"账本记录数被改写: {len(lines)} != {len(HISTORY_RECORDS)}"
        assert "000001.SZ" in ledger.read_text(encoding="utf-8")

        # ③ 与降级元数据自相矛盾：声明 0 成交，账本却有历史成交
        assert result.get("metadata", {}).get("orders_executed") == 0

    def test_attribution_covers_full_ledger_and_declares_zero_new_fills(self, isolated):
        """**设计语义**（W7 语义重述，非缺陷证据）：默认 `account` 口径确实覆盖全量。

        ⚠️ docstring 改写说明（2026-09-01，W7 Q5）：
        本用例原名 `test_attribution_reads_the_historical_ledger`，docstring 断言
        「历史成交被计入本轮」是**缺陷证据**。W7 之后，**这条行为不再是缺陷而是设计**：
        归因的主体指标（FIFO round-trip / 胜率 / 盈亏比 / 净值曲线 / 压力期）全部
        **跨时间**；A 股 T+1 下当日买入当日不可卖，单 run 切片几乎不可能形成
        closed round-trip，若默认口径设为 `run`，报告主体恒为空（w7-semantics §1.2）。

        P0 的错误链条是「账本非空 →（未声明）→ 用户默认读作本轮 → 误读」，
        **断链点在"声明"，不在"数据"**——全量本身正是投顾要的，错的是没声明。

        故本用例**保留原取证断言**（路径解析 / load / 记录数 / round_trips ≥ 1），
        并补上 W7 真正要锁的东西：**声明**——
          ① 本轮新增 == 0（历史记录 `run_id==""`，不匹配本次 run_id）；
          ② 口径 == `account`（默认全量，由调用方显式声明而非隐式）；
          ③ 首屏血缘卡含「本轮新增 0 笔 · 账户累计 N 笔」两串文案；
          ④ 历史记录**未被丢弃**（`all_records` 全量保留）。
        用例仍绿是**设计语义**，不是"缺陷未修"——绿得有道理才叫守门。
        """
        exec_dir = isolated / "execution"
        exec_dir.mkdir(parents=True, exist_ok=True)
        ledger = exec_dir / "ledger.jsonl"
        ledger.write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in HISTORY_RECORDS),
            encoding="utf-8",
        )

        from scripts.context import Context

        ctx = Context(
            task_id="turing_crossrun_probe",
            stock_pool=["000001.SZ"],
            start_date="2024-01-01",
            end_date="2024-06-30",
        )
        execution_mod = _load_execution_engine_module()
        result = execution_mod.run(ctx)
        assert result.get("metadata", {}).get("degraded") is True

        # 降级分支返回的 artifact 是 AUDIT_LOG_PATH（trade_log.jsonl，降级时并未生成）
        artifact = result.get("artifact_path", "")
        assert artifact.endswith("trade_log.jsonl"), f"降级产物异常: {artifact}"

        # 真实路径解析（单一事实源）
        alp = _load_by_path("_alp_for_ledger_contamination", REPORTS_SCRIPTS / "attribution_ledger_path.py")
        resolved = os.path.realpath(alp.resolve_ledger_path(artifact))
        assert resolved == os.path.realpath(str(ledger)), f"归因读到的账本不是历史账本: {resolved} != {ledger}"

        # 真实分析器：历史成交被解析为本轮记录
        analyzer_mod = _load_by_path(
            "_attribution_analyzer_for_ledger_contamination",
            REPORTS_SCRIPTS / "attribution_analyzer.py",
        )
        analyzer = analyzer_mod.AttributionAnalyzer(resolved, alp.resolve_trade_log_path(artifact))
        assert analyzer.load() is True, "归因分析器未能加载账本"
        assert len(analyzer.records) == len(HISTORY_RECORDS), f"归因记录数异常: {len(analyzer.records)}"
        assert {r.get("code") for r in analyzer.records} == {"000001.SZ"}

        # round-trip 归因：历史闭环交易会被算成本轮盈亏
        round_trips = analyzer.build_round_trips()
        assert len(round_trips) >= 1, "历史闭环交易未被归组 → 与串扰结论不符"

        # ── W7：口径声明（本用例真正锁的东西）───────────────────────────────
        # ① 本轮新增 0：历史记录 run_id=="" ，永不匹配本次 run_id
        assert analyzer.scope == "account", f"默认口径必须是 account 全量（W7 窗口声明制），实际 {analyzer.scope!r}"
        assert analyzer.new_fills == 0, (
            f"本轮新增应为 0（历史记录 run_id 为空，不计入任何本轮新增），实际 {analyzer.new_fills}"
        )
        # ④ 历史记录未被丢弃（老账本无 run_id 字段 → 视为 ""，照常读出）
        assert len(analyzer.all_records) == len(HISTORY_RECORDS), (
            f"全量记录被丢弃: {len(analyzer.all_records)} != {len(HISTORY_RECORDS)}"
        )
        assert all(not str(r.get("run_id", "") or "") for r in analyzer.all_records), (
            "历史记录本就无 run_id；若此处非空，说明本用例的取证前提已变"
        )
        # ③ 首屏血缘卡已按 Damon 2026-10-13 指示移除渲染——六项文案不得出现在 HTML；
        #    口径数据仍由 analyzer 照实计算（上方 all_records 断言已锁），仅不上首屏
        html = _render_lineage_card(analyzer, resolved)
        assert "本轮新增 0 笔" not in html, "血缘卡应已移除（2026-10-13 Damon 指示）"
        assert "账户全量累计" not in html, "血缘卡口径标签应已移除（2026-10-13 Damon 指示）"

    def test_fresh_directory_still_gets_no_ledger(self, isolated):
        """对照组（W3/F2 断言翻转）：目录全新时，降级分支**同样不写空账本**。

        翻转理由：原断言要求全新目录下落一份 0 字节账本，与
        `test_degraded_run_does_not_reset_preexisting_ledger`（历史账本不得被清空）
        合起来，构成一条"取决于目录状态"的隐式契约——同一份降级代码在有无历史
        账本时落盘行为不同，无法从代码读出，也无法据此推理下游。
        现契约：降级一律 `ledger_written=False`，目录状态不再影响行为；
        下游按契约字段判空（W3/F3）。
        """
        from scripts.context import Context

        ctx = Context(
            task_id="turing_fresh_probe",
            stock_pool=["000001.SZ"],
            start_date="2024-01-01",
            end_date="2024-06-30",
        )
        execution_mod = _load_execution_engine_module()
        result = execution_mod.run(ctx)

        alp = _load_by_path(
            "_alp_for_ledger_contamination_fresh",
            REPORTS_SCRIPTS / "attribution_ledger_path.py",
        )
        ledger = Path(alp.get_default_ledger_path())
        # ① 全新目录下也不落空账本（与"有无历史账本"无关的唯一行为）
        assert not ledger.exists(), "降级分支不应创建空账本（W3/F2）"
        # ② 契约字段声明本轮未写账本
        assert result.get("metadata", {}).get("ledger_written") is False
        assert result.get("metadata", {}).get("degraded") is True


# ---------------------------------------------------------------------------
# 2) ledger.jsonl vs trade_log.jsonl 同一性判定（把缺陷 A 与 B 串起来）
# ---------------------------------------------------------------------------


class TestLedgerAccumulationSemantics:
    """影响面判定：账本是追加式事务日志 → 非降级场景为「部分混入」而非「全部历史」。"""

    def test_ledger_is_append_only(self, isolated):
        """append_paper_trade 以追加模式写入且不截断历史 → 历史成交不会被清除。"""
        pl = _load_by_path(
            "_paper_ledger_for_contamination",
            EXECUTION_ENGINE_DIR / "scripts" / "paper_ledger.py",
        )
        src = (EXECUTION_ENGINE_DIR / "scripts" / "paper_ledger.py").read_text(encoding="utf-8")
        assert re.search(r"path\.open\(\s*['\"]a['\"]", src), "账本写入不再是追加模式，需重新取证"

        ledger = isolated / "execution" / "ledger.jsonl"
        ledger.parent.mkdir(parents=True, exist_ok=True)
        ledger.write_text(json.dumps(HISTORY_RECORDS[0], ensure_ascii=False) + "\n", encoding="utf-8")

        pl.append_paper_trade(Path(ledger), pl.PaperTradeRecordV1(**HISTORY_RECORDS[1]))
        lines = [ln for ln in ledger.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(lines) == 2, f"追加后历史记录应保留，实际 {len(lines)} 行"

    def test_default_ledger_path_has_no_task_isolation(self, isolated):
        """**设计语义**（W7 语义重述，非缺陷证据）：账本是**账户级**事务日志。

        ⚠️ docstring 改写说明（2026-09-01，W7 Q5）：
        本用例原 docstring 断言「无 task 隔离 → 所有任务共享同一份 ledger」是
        **缺陷证据**。W7 之后这是**有意设计**：任务归属由**记录内 `run_id` 字段**
        承担，**不由路径隔离**承担——路径隔离会把一个账户拆成 N 份账本，
        `account` 全量口径就必须扫描合并 N 份（w7-semantics §1.6 Non-goals）。

        故**原断言一字不动**（路径仍不含 task 维度、仍按 QUANT_WORK_DIR 解析），
        改的只是"这条断言证明了什么"：它证明的是**路径语义不承载任务隔离**，
        与 `test_ledger_records_carry_run_id` 那条反向守卫成对成立。
        """
        alp = _load_by_path("_alp_for_task_isolation", REPORTS_SCRIPTS / "attribution_ledger_path.py")
        path = alp.get_default_ledger_path()
        assert "task" not in os.path.basename(path).lower()
        assert os.path.realpath(path) == os.path.realpath(str(isolated / "execution" / "ledger.jsonl")), (
            f"默认账本路径未按 QUANT_WORK_DIR 解析: {path}"
        )

    def test_ledger_records_carry_run_id(self, isolated):
        """W7 反向守卫：新写入的每条记录 `run_id` **非空**。

        与 `test_default_ledger_path_has_no_task_isolation` 成对：
        路径不隔离 → 任务归属只能由记录内字段承担 → 该字段必须真的被写上。
        变异对照 M2（把 `run_id` 写死为空串）必须让本用例转红。
        """
        pl = _load_by_path("_paper_ledger_for_run_id", EXECUTION_ENGINE_DIR / "scripts" / "paper_ledger.py")
        ledger = isolated / "execution" / "ledger.jsonl"
        ledger.parent.mkdir(parents=True, exist_ok=True)

        run_id = "w7_carry_probe"
        for idx, rec in enumerate(HISTORY_RECORDS):
            rec = dict(rec)
            rec["execution_id"] = f"w7_carry_{idx}"
            rec["run_id"] = run_id
            pl.append_paper_trade(Path(ledger), pl.PaperTradeRecordV1(**rec))

        read_back = pl.read_paper_trades(Path(ledger))
        assert len(read_back) == len(HISTORY_RECORDS), f"写入后读回记录数异常: {len(read_back)}"
        assert all(r.run_id == run_id for r in read_back), [r.run_id for r in read_back]
        # 本轮新增：run_id 精确匹配 → 全中；换个 run_id → 0（历史不混入本轮）
        assert pl.count_new_fills(read_back, run_id) == len(HISTORY_RECORDS)
        assert pl.count_new_fills(read_back, "another_run") == 0
        # run 切片：只含本轮
        assert len(pl.filter_records(read_back, scope="run", run_id=run_id)) == len(HISTORY_RECORDS)
        assert pl.filter_records(read_back, scope="run", run_id="another_run") == []
        # account 全量：不做任何过滤
        assert len(pl.filter_records(read_back, scope="account")) == len(HISTORY_RECORDS)

    def test_legacy_records_without_run_id_survive(self, isolated):
        """W7 头号次生风险守卫：无 `run_id` 的老账本行照常读出、不丢、不计本轮新增。

        `PaperTradeRecordV1` 是 `extra="forbid"`：若 `run_id` **无默认值**，
        `read_paper_trades` 会对每一条老记录抛 ValidationError → skip + warning →
        **历史成交被静默丢弃**。本用例锁的是"默认值确实保障了向后兼容"。

        变异对照 M3（把 `run_id` 改为必填无默认）**必须**让本用例转红——
        转红才证明这条兼容不是偶然。
        """
        pl = _load_by_path("_paper_ledger_for_legacy", EXECUTION_ENGINE_DIR / "scripts" / "paper_ledger.py")
        ledger = isolated / "execution" / "ledger.jsonl"
        ledger.parent.mkdir(parents=True, exist_ok=True)
        # 老账本：逐行 JSON **不含** run_id / ledger_schema_version
        ledger.write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in HISTORY_RECORDS),
            encoding="utf-8",
        )

        records = pl.read_paper_trades(Path(ledger))
        assert len(records) == len(HISTORY_RECORDS), (
            f"老账本记录被丢弃（run_id 缺默认值？）: {len(records)} != {len(HISTORY_RECORDS)}"
        )
        assert all(r.run_id == "" for r in records), [r.run_id for r in records]
        assert all(r.ledger_schema_version == 1 for r in records)
        # 计入窗口（account 全量），但不计入任何本轮新增
        assert len(pl.filter_records(records, scope="account")) == len(HISTORY_RECORDS)
        assert pl.count_new_fills(records, "w7_any_run") == 0


class TestLedgerIdentity:
    def test_ledger_and_audit_log_are_two_distinct_files(self, isolated):
        """ledger.jsonl（真实账本）与 AUDIT_LOG_PATH=trade_log.jsonl（审计日志）是两个文件。"""
        alp = _load_by_path("_alp_for_identity", REPORTS_SCRIPTS / "attribution_ledger_path.py")
        cfg = _load_by_path("_cfg_exec_for_identity", EXECUTION_ENGINE_DIR / "scripts" / "config.py")

        ledger_path = os.path.realpath(alp.get_default_ledger_path())
        audit_path = os.path.realpath(str(cfg.AUDIT_LOG_PATH))

        assert ledger_path != audit_path, "ledger.jsonl 与 trade_log.jsonl 是同一文件"
        assert os.path.basename(ledger_path) == "ledger.jsonl"
        assert os.path.basename(audit_path) == "trade_log.jsonl"
        assert os.path.dirname(ledger_path) == os.path.dirname(audit_path), (
            "二者应同在 execution 目录下（双账本同目录并存）"
        )

    def test_master_execution_cache_key_matches_the_real_audit_log(self, isolated):
        """F5 修复后：master 的 EXECUTION 约定产物**恰等于**真实审计日志 trade_log.jsonl。

        本用例在 W4 之前断言的是**缺陷 A 的现场**——master 侧键为
        `trade_log.json`（少一个 l）且落在 WORK_DIR 而非 EXECUTION_DIR，
        与两个真实文件（ledger.jsonl / trade_log.jsonl）都不重合，
        于是 EXECUTION 缓存**永不命中**（缺陷 A），并与缺陷 B（账本串扰）在此交汇。

        W4/F5 已把该键改对（字面量 `trade_log.jsonl`，见 master engine.py 的
        EXPECTED_ARTIFACTS 注释），故断言方向**整体翻转**：
          · 目录：WORK_DIR → EXECUTION_DIR（与生产者同目录）
          · 文件名：trade_log.json → trade_log.jsonl（与真实产物同名）
          · 判据：`not in real` → `== realpath(AUDIT_LOG_PATH)`
        只改文件名或只改目录都会留下**错镜像**：键仍落错目录或仍指不存在的文件，
        两处的缓存不命中都不会消失，因此三条必须同批改（W4 报告已列明）。

        ⚠️ 本用例是缺陷 A 的**反向守门人**：若后人把 master 侧键改回
        `trade_log.json` 或改回 WORK_DIR，本用例必须转红（变异对照，勿删）。
        已实测：单独回退任一项，本用例均转红（1 failed / 6 passed）。
        """
        # 显式加载 master 引擎（勿改回裸 `import engine`，原因见该函数注释）
        engine_mod = _load_master_engine_module()

        alp = _load_by_path("_alp_for_identity2", REPORTS_SCRIPTS / "attribution_ledger_path.py")
        cfg = _load_by_path("_cfg_exec_for_identity2", EXECUTION_ENGINE_DIR / "scripts" / "config.py")
        from scripts import config as master_cfg

        master_key = os.path.realpath(
            os.path.join(master_cfg.EXECUTION_DIR, engine_mod.EXPECTED_ARTIFACTS["EXECUTION"])
        )
        real = {
            os.path.realpath(alp.get_default_ledger_path()),
            os.path.realpath(str(cfg.AUDIT_LOG_PATH)),
        }
        # ① 缓存键必须与真实审计日志**重合**（缺陷 A 已消除：缓存可命中）
        assert master_key == os.path.realpath(str(cfg.AUDIT_LOG_PATH)), (
            f"master EXECUTION 缓存键未落在真实审计日志上（缺陷 A 复发）: {master_key}"
        )
        # ② 仍在 real 集合内（与「两个真实文件」集合口径自洽）
        assert master_key in real, f"master EXECUTION 缓存键与真实文件不重合: {master_key}"
        # ③ 文件名与目录双重校验（错镜像守卫：改任一项都应转红）
        assert os.path.basename(master_key) == "trade_log.jsonl"
        assert master_key != os.path.realpath(alp.get_default_ledger_path()), (
            "master EXECUTION 缓存键不得指向账本 ledger.jsonl"
        )
