"""P0-1（REQ-2026-1017 开发者反馈）：归因「跳过契约」可达性 + 文档配方钉死。

背景（2026-10-17 开发者实测反馈，Linus2 独立复现全部三条）：
  A. 常规「做绩效归因」入口恒路由 DATA→FACTOR→PORTFOLIO→EXECUTION→REPORT，
     PORTFOLIO 始终在管线中 → EXECUTION 不降级 → `NO_FILL_IN_WINDOW` 跳过契约
     在常规交互路径下**不可达**；
  B. `-c` 模式从 target_stages 去掉 **EXECUTION** → reports-engine 产物预检
     硬失败（success=False → REPORT 阶段失败 → CLI 退出码 3），**到不了跳过分支**——
     旧测试任务文档「-c 去掉 EXECUTION 即可触发 skip」的配方是**错的**；
  C. 唯一可稳定触发的路径：`-c` 去掉 **PORTFOLIO**（保留 EXECUTION）→
     execution-monitor-engine 降级分支（degraded=True）→ N2 判据③ →
     skipped 契约（success=True + 零产物 + skip_reason=NO_FILL_IN_WINDOW）。

本文件把这三条钉为可执行断言：
  - 测试 A/B/C 全部走**真实模块**（master engine / execution-monitor-engine /
    reports-engine 的 `_run_plugin_enhanced`），不复刻判据逻辑；
  - 测试 D 钉 SKILL.md 文档与上述行为一致（防文档再次指错路）。

红线合规：本文件不触网、不下单、不写真实 workspace——QUANT_WORK_DIR 全部
重定向到 pytest tmp_path；不调用 run_pipeline（避免原生线程竞态面）。
"""

from __future__ import annotations

import importlib.util as ilu
import os
import sys
from pathlib import Path

import pytest

pytestmark = [pytest.mark.skill_reports_engine, pytest.mark.contract]

ROOT = Path(__file__).resolve().parents[2]  # core/skills/jingni-tech/jingni-trader
SKILL_ROOT = ROOT
MASTER_ENGINE_PATH = SKILL_ROOT / "engine.py"
EXECUTION_ENGINE_PATH = SKILL_ROOT / "skills" / "execution-monitor-engine" / "engine.py"
SKILL_MD_PATH = SKILL_ROOT / "SKILL.md"


def _load_master_engine():
    """按绝对路径加载主调度器 engine.py（绑主 scripts 包，勿退回裸 import）。"""
    scripts_dir = SKILL_ROOT / "scripts"
    spec = ilu.spec_from_file_location(
        "scripts", str(scripts_dir / "__init__.py"), submodule_search_locations=[str(scripts_dir)]
    )
    pkg = ilu.module_from_spec(spec)
    sys.modules["scripts"] = pkg
    spec.loader.exec_module(pkg)

    spec2 = ilu.spec_from_file_location("_p01_master_engine", str(MASTER_ENGINE_PATH))
    mod = ilu.module_from_spec(spec2)
    sys.modules["_p01_master_engine"] = mod
    spec2.loader.exec_module(mod)
    return mod


def _load_execution_engine():
    """按绝对路径加载 execution-monitor-engine/engine.py（自带 scripts 注册）。

    加载后恢复原 scripts 绑定，避免污染同进程后续用例（该引擎 import 时会
    把 scripts 重绑到自己目录，且 import 期即 `os.makedirs(EXECUTION_DIR)`——
    故调用方必须先设好 QUANT_WORK_DIR）。
    """
    saved = {k: sys.modules.get(k) for k in list(sys.modules) if k == "scripts" or k.startswith("scripts.")}
    for key in list(sys.modules):
        if key == "scripts" or key.startswith("scripts."):
            sys.modules.pop(key, None)
    spec = ilu.spec_from_file_location("_p01_execution_engine", str(EXECUTION_ENGINE_PATH))
    mod = ilu.module_from_spec(spec)
    sys.modules["_p01_execution_engine"] = mod
    try:
        spec.loader.exec_module(mod)
    finally:
        for key in list(sys.modules):
            if key == "scripts" or key.startswith("scripts."):
                sys.modules.pop(key, None)
        for k, v in saved.items():
            if v is not None:
                sys.modules[k] = v
    return mod


def _load_reports_engine_and_context():
    """复用既有加载器；返回 (reports_engine 模块, Context 类)。

    Context 经 test_attribution_report._get_context_class 按文件路径加载
    （主 scripts 包的 context.py，reports-engine 侧没有该模块）。
    """
    _here = os.path.dirname(os.path.abspath(__file__))
    if _here not in sys.path:
        sys.path.insert(0, _here)
    from test_attribution_report import _get_context_class, _load_reports_engine_module  # noqa: E402

    return _load_reports_engine_module(), _get_context_class()


def _make_ctx(Context, task_id="p01-skip-contract"):
    ctx = Context(
        task_id=task_id,
        stock_pool=["000001.SZ"],
        start_date="2024-01-01",
        end_date="2024-06-30",
        user_intent="做绩效归因（P0-1 跳过契约可达性验证）",
    )
    ctx.metadata["report_intent"] = "attribution"
    return ctx


def _apply_stage_result(ctx, stage, result):
    """复刻 master engine.execute_stage 成功路径的产物/元数据落盘（不跑管线）。"""
    ctx.update_artifact(stage, result.get("artifact_path", ""))
    merged = dict(ctx.metadata.get(stage) or {})
    merged.update(result.get("metadata") or {})
    ctx.metadata[stage] = merged


class TestRegularAttributionPathCannotTriggerSkip:
    """A：常规入口 PORTFOLIO+EXECUTION 恒在 → 跳过契约不可达。"""

    def test_regular_attribution_intent_keeps_portfolio_and_execution(self, monkeypatch):
        monkeypatch.delenv("JINGNI_URL", raising=False)
        monkeypatch.delenv("JINGNI_TOKEN", raising=False)
        m = _load_master_engine()
        eng = m.MasterEngine()
        ctx = eng.parse_intent("做绩效归因")

        assert "PORTFOLIO" in ctx.target_stages, (
            "常规「做绩效归因」入口必须含 PORTFOLIO（EXECUTION 硬前置）——"
            "否则归因报告必被 NO_FILL_IN_WINDOW 跳过，客户永远拿不到报告"
        )
        assert "EXECUTION" in ctx.target_stages, "常规归因入口必须含 EXECUTION"
        # 反馈原结论的钉法：两个前置都在 ⇒ EXECUTION 有目标权重 ⇒ 不降级 ⇒ 跳过契约不可达
        assert ctx.target_stages == ["DATA", "FACTOR", "PORTFOLIO", "EXECUTION", "REPORT"]


class TestDroppingExecutionHardFailsNotSkips:
    """B：去掉 EXECUTION → 硬失败（success=False），不是 skip。"""

    def test_dropping_execution_stage_hard_fails(self, monkeypatch, tmp_path):
        monkeypatch.setenv("QUANT_WORK_DIR", str(tmp_path / "workspace"))
        reports_mod, Context = _load_reports_engine_and_context()

        ctx = _make_ctx(Context, task_id="p01-no-execution")
        # 不设 EXECUTION 产物（模拟 -c 去掉 EXECUTION 阶段）

        result = reports_mod._run_plugin_enhanced(ctx, "attribution", "attribution_report")

        assert result["success"] is False, (
            "去掉 EXECUTION 阶段后归因报告必须硬失败（success=False）——这是上游失败，不是「本轮无成交」的 skip 契约"
        )
        assert result["artifact_path"] == ""
        assert "EXECUTION" in result["error"]
        meta = result.get("metadata") or {}
        assert not meta.get("skipped"), "去掉 EXECUTION 不得按 skipped 契约放过（那会把失败伪装成跳过）"
        # 管线级后果：REPORT 阶段失败 → failed_stages 非空 → CLI 退出码 3
        # （EXIT_CODE_PIPELINE_FAILED=3 由主调度器 engine.py 定义，此处经既有用例
        #  test_master.py 钉住；本断言只锁 reports 侧不滑入 skip 语义）


class TestDroppingPortfolioTriggersSkipContract:
    """C：-c 配方（去 PORTFOLIO、留 EXECUTION）→ 真实降级分支 → skipped 契约。"""

    def test_c_recipe_end_to_end_triggers_no_fill_in_window(self, monkeypatch, tmp_path):
        monkeypatch.setenv("QUANT_WORK_DIR", str(tmp_path / "workspace"))

        exec_mod = _load_execution_engine()
        reports_mod, Context = _load_reports_engine_and_context()

        ctx = _make_ctx(Context, task_id="p01-c-recipe")
        # -c 配方：复盘路径去掉 PORTFOLIO，保留 EXECUTION
        ctx.target_stages = ["DATA", "FACTOR", "EXECUTION", "REPORT"]
        # 不设 PORTFOLIO 产物 → EXECUTION 缺硬前置

        # ① 走**真实** execution-monitor-engine 降级分支（不复刻 metadata）
        exec_result = exec_mod.run(ctx)
        assert exec_result["success"] is True, "EXECUTION 降级分支按契约 success=True（不击穿管线）"
        assert exec_result["metadata"]["degraded"] is True
        assert exec_result["metadata"]["orders_executed"] == 0
        _apply_stage_result(ctx, "EXECUTION", exec_result)

        # ② 走**真实** reports-engine N2 判据
        result = reports_mod._run_plugin_enhanced(ctx, "attribution", "attribution_report")

        assert result["success"] is True, "skip 是报告级契约，阶段 success=True"
        assert result["artifact_path"] == "", "skip 契约零产物"
        meta = result["metadata"]
        assert meta["skipped"] is True
        assert meta["skip_reason"] == "NO_FILL_IN_WINDOW"
        assert meta["degraded"] is True
        assert meta["orders_executed"] == 0

    def test_control_non_degraded_with_fills_does_not_skip(self, monkeypatch, tmp_path):
        """对照组：非降级 + 窗口内有成交 → 不触发 NO_FILL_IN_WINDOW。

        证明 C 路径的 skip 确由「PORTFOLIO 缺失 → 降级」驱动，而非判据恒真。
        """
        monkeypatch.setenv("QUANT_WORK_DIR", str(tmp_path / "workspace"))
        reports_mod, Context = _load_reports_engine_and_context()

        _here = os.path.dirname(os.path.abspath(__file__))
        from test_attribution_report import _make_record, _write_ledger  # noqa: E402

        records = [
            _make_record(side="buy", price=10.0, trade_date="2024-01-15", nav_after=1000000.0, position_after=100),
            _make_record(side="sell", price=11.0, trade_date="2024-02-15", nav_after=1000094.5, position_after=0),
        ]
        exec_dir = _write_ledger(tmp_path, records)

        ctx = _make_ctx(Context, task_id="p01-control")
        ctx.target_stages = ["DATA", "FACTOR", "PORTFOLIO", "EXECUTION", "REPORT"]
        ctx.update_artifact("EXECUTION", exec_dir)
        ctx.metadata["EXECUTION"] = {
            "orders_executed": 2,
            "degraded": False,
            "ledger_written": True,
            "attribution_scope": "account",
        }

        result = reports_mod._run_plugin_enhanced(ctx, "attribution", "attribution_report")
        meta = result.get("metadata") or {}
        assert meta.get("skip_reason") != "NO_FILL_IN_WINDOW", (
            "对照组（非降级 + 窗口内有成交）不应触发 NO_FILL_IN_WINDOW——"
            "否则说明 skip 判据与 degraded 脱钩，C 路径的结论不成立"
        )


class TestSkillDocMatchesBehavior:
    """D：SKILL.md 必须写明跳过契约的真实触发条件与 -c 配方（防文档指错路）。"""

    def test_skill_md_documents_trigger_and_recipe(self):
        text = SKILL_MD_PATH.read_text(encoding="utf-8")
        # 1) 跳过契约名称与触发条件必须在文档中
        assert "NO_FILL_IN_WINDOW" in text, "SKILL.md 必须保留 NO_FILL_IN_WINDOW 契约说明"
        assert "降级" in text, "SKILL.md 必须说明跳过契约由 EXECUTION 降级触发"
        # 2) -c 复现配方锚点（本次修复新增的小节标题）
        assert "跳过契约触发条件" in text, (
            "SKILL.md 必须包含「跳过契约触发条件」小节（P0-1 修复新增）——"
            "反馈核心就是文档未说明契约如何在常规路径外被触发"
        )
        # 3) 必须警告「去掉 EXECUTION = 硬失败」而非跳过
        assert "去掉 EXECUTION" in text or "移除 EXECUTION" in text, (
            "SKILL.md 必须明确警告：从 target_stages 去掉 EXECUTION 会硬失败（退出码 3），不是跳过"
        )
