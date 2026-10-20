"""因子/IC 意图接管 REPORT 主路径的行为测试（OPEN-2026-1008-09）。

缺陷背景：因子/IC 意图此前无专项路由，report_template 落默认 both，
REPORT 阶段渲染个股技术+基本面报告**冒充**因子分析；且 factor_analysis_report
仅当 QUANT_ALPHALENS_REPORT=1（默认关）才产出，真实 IC 能力在报告层不可达。

修复契约（reports-engine 侧 `_run_plugin_auto` 新增 1.5 因子接管分支）：
1. report_intent=factor + alphalens 产物就绪（*_metrics.json 存在）
   → factor_analysis_report 作为主报告（经 _run_plugin 统一收口）；
2. report_intent=factor + 产物缺失
   → 降级说明报告（明确告知未启用原因/启用方法/IC 数据位置），**禁止渲染
   个股 technical/fundamental 报告冒充因子分析**（缺陷主体）；
3. 阴性：非 factor 意图不进因子接管分支（technical intent 行为不变）。

加载模式与 test_all_seven_reports.py 一致（sys.path 注入 reports-engine，
scripts 包重指到 reports-engine/scripts，talib/pandas_ta mock）。
"""

from __future__ import annotations

import importlib.util as ilu
import json
import os
import sys
from unittest import mock

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
REPORTS_ENGINE_DIR = os.path.join(ROOT, "skills", "reports-engine")
REPORTS_ENGINE_PATH = os.path.join(REPORTS_ENGINE_DIR, "engine.py")

if REPORTS_ENGINE_DIR not in sys.path:
    sys.path.insert(0, REPORTS_ENGINE_DIR)


def _load_engine():
    """加载 reports-engine/engine.py，并把 scripts 包指向 reports-engine/scripts。"""
    for key in list(sys.modules.keys()):
        if key == "scripts" or key.startswith("scripts."):
            sys.modules.pop(key, None)
    scripts_dir = os.path.join(REPORTS_ENGINE_DIR, "scripts")
    spec = ilu.spec_from_file_location(
        "scripts", os.path.join(scripts_dir, "__init__.py"), submodule_search_locations=[scripts_dir]
    )
    pkg = ilu.module_from_spec(spec)
    sys.modules["scripts"] = pkg
    spec.loader.exec_module(pkg)
    for _m in ("talib", "pandas_ta"):
        if _m not in sys.modules:
            sys.modules[_m] = mock.MagicMock()
    spec = ilu.spec_from_file_location("reports_engine_factor_intent", REPORTS_ENGINE_PATH)
    mod = ilu.module_from_spec(spec)
    sys.modules["reports_engine_factor_intent"] = mod
    spec.loader.exec_module(mod)
    return mod


class _Ctx:
    """轻量 ctx：仅承载 task_id / metadata / get_artifact（本测试不跑真实数据管线）。"""

    def __init__(self, task_id: str, metadata: dict):
        self.task_id = task_id
        self.metadata = dict(metadata)
        self.artifacts = {}

    def get_artifact(self, key):
        return self.artifacts.get(key)


@pytest.fixture()
def engine_mod():
    return _load_engine()


@pytest.fixture()
def work_dir(tmp_path, monkeypatch):
    """会话级临时 QUANT_WORK_DIR + 报告输出目录注入，不污染真实 workspace。"""
    monkeypatch.setenv("QUANT_WORK_DIR", str(tmp_path))
    return tmp_path


class TestFactorIntentTakesOver:
    """report_intent=factor 时 _run_plugin_auto 的两条走向。"""

    def test_alphalens_ready_routes_to_factor_plugin(self, engine_mod, work_dir, monkeypatch):
        """alphalens 产物就绪 → 主报告路由到 factor_analysis_report 插件。"""
        task_id = "t_factor_ready"
        meta = {"report_intent": "factor", "report_template": "factor", "report_output_dir": str(work_dir / "reports")}
        (work_dir / "reports" / "alphalens" / task_id).mkdir(parents=True)
        (work_dir / "reports" / "alphalens" / task_id / "reversal_20d_metrics.json").write_text("{}", encoding="utf-8")

        ctx = _Ctx(task_id, meta)
        calls = []
        monkeypatch.setattr(engine_mod, "_run_plugin", lambda c, p: calls.append(getattr(p, "id", "?")) or {})
        engine_mod._run_plugin_auto(ctx)
        assert calls == ["factor_analysis_report"], (
            f"factor 意图应路由 factor_analysis_report 主报告，实际调用: {calls}"
        )

    def test_alphalens_missing_renders_degradation_notice(self, engine_mod, work_dir, monkeypatch):
        """产物缺失 → 降级说明报告（非个股报告冒充），门户按 factor_analysis 登记。"""
        task_id = "t_factor_missing"
        meta = {"report_intent": "factor", "report_template": "factor", "report_output_dir": str(work_dir / "reports")}
        ctx = _Ctx(task_id, meta)

        portal_calls = []
        monkeypatch.setattr(
            engine_mod,
            "_update_report_portal",
            lambda path, report_type, **kw: portal_calls.append(report_type),
        )
        result = engine_mod._run_plugin_auto(ctx)

        assert result.get("success") is True
        assert result.get("degraded") is True, "缺失场景必须携带 degraded 标记（降级声明语义）"
        out_path = result.get("artifact_path", "")
        assert out_path and os.path.exists(out_path), f"降级说明文件应落盘: {out_path}"
        with open(out_path, encoding="utf-8") as f:
            text = f.read()
        # 说明内容三要素：未启用原因 + 启用方法 + IC 数据位置（均为可证实信息）
        assert "QUANT_ALPHALENS_REPORT" in text
        assert "ic_report.json" in text
        assert "冒充" in text, "降级说明须写明'不冒充'语义（缺陷主体）"
        assert portal_calls == ["factor_analysis"], f"门户登记 report_type 应为 factor_analysis，实际: {portal_calls}"
        # 产物文件名沿用 factor_analysis_report.html（门户位一致，启用后同位替换为真报告）
        assert os.path.basename(out_path) == "factor_analysis_report.html"

    def test_empty_alphalens_dir_is_not_ready(self, engine_mod, work_dir):
        """空 alphalens 目录（因子全失败场景）视为未就绪 → 走降级而非渲染空报告。"""
        task_id = "t_factor_empty"
        meta = {"report_intent": "factor", "report_template": "factor", "report_output_dir": str(work_dir / "reports")}
        (work_dir / "reports" / "alphalens" / task_id).mkdir(parents=True)
        ctx = _Ctx(task_id, meta)
        result = engine_mod._run_plugin_auto(ctx)
        assert result.get("degraded") is True


class TestNonFactorIntentUnchanged:
    """阴性：非 factor 意图不进因子接管分支（既有路由行为不变）。"""

    def test_technical_intent_does_not_enter_factor_branch(self, engine_mod, work_dir, monkeypatch):
        """technical intent → 走既有模板路径，factor 接管分支零触发。"""
        ctx = _Ctx(
            "t_technical",
            {
                "report_intent": "technical",
                "report_template": "technical",
                "report_output_dir": str(work_dir / "reports"),
            },
        )
        factor_entered = []
        monkeypatch.setattr(engine_mod, "_run_factor_intent_report", lambda c: factor_entered.append(True) or {})
        engine_mod._run_plugin_auto(ctx)
        assert factor_entered == [], "非 factor 意图不得进入因子接管分支"

    def test_both_template_not_affected(self, engine_mod, work_dir, monkeypatch):
        """report_template=both（无 factor intent）→ 不进 factor 接管分支。

        注：本用例用轻量 ctx（无 DATA 产物夹具），find_by_trigger 无命中时
        走兜底 fallback_report——both 联合生成的**完整夹具**行为由
        test_all_seven_reports.py（SIX_MAIN_REPORTS，带真实 DATA/产物）覆盖，
        此处承重点仅是「无 factor intent 时因子接管分支零触发」。
        """
        ctx = _Ctx(
            "t_both",
            {"report_intent": None, "report_template": "both", "report_output_dir": str(work_dir / "reports")},
        )
        factor_entered = []
        monkeypatch.setattr(engine_mod, "_run_factor_intent_report", lambda c: factor_entered.append(True) or {})
        engine_mod._run_plugin_auto(ctx)
        assert factor_entered == []


class TestICSummaryInDegradationNotice:
    """降级说明报告内嵌真实 IC 摘要（2026-10-13 用户实测反馈）。

    背景：alphalens 未启用时说明报告是纯文字（2.8KB），真实 IC 数据躺在
    ic_report.json 里不在报告内。修复后：FACTOR_DIR/ic_report.json 存在即内嵌
    IC 摘要表（真实键名结构，见 factor-engine ic_analysis.py 写入侧）；
    缺失则保持纯说明形态。success/degraded 语义两条路径均不变。
    """

    def _sample_ic_report(self) -> dict:
        # 键名/结构与 factor-engine scripts/processors/ic_analysis.py L158-171 一致
        return {
            "ret_forward_1d": [
                {
                    "factor": "reversal_20d",
                    "forward_period": "ret_forward_1d",
                    "ic_mean": -0.0023,
                    "ic_std": 0.12,
                    "ic_ir": -0.019,
                    "ic_positive_ratio": 0.397,
                    "ic_t_stat": -2.47,
                },
                {
                    "factor": "lncap",
                    "forward_period": "ret_forward_1d",
                    "ic_mean": 0.076,
                    "ic_std": 0.21,
                    "ic_ir": 0.362,
                    "ic_positive_ratio": 0.61,
                    "ic_t_stat": 3.67,
                },
            ],
            "ret_forward_20d": [
                {
                    "factor": "reversal_20d",
                    "forward_period": "ret_forward_20d",
                    "ic_mean": -0.0255,
                    "ic_std": 0.1,
                    "ic_ir": -0.255,
                    "ic_positive_ratio": 0.35,
                    "ic_t_stat": -2.47,
                }
            ],
        }

    def test_ic_json_present_renders_summary_table(self, engine_mod, work_dir, monkeypatch):
        """阳性：ic_report.json 存在 → 说明报告内嵌 IC 表 + metadata 标记。"""
        factors_dir = work_dir / "factors"
        factors_dir.mkdir(parents=True)
        (factors_dir / "ic_report.json").write_text(
            json.dumps(self._sample_ic_report(), ensure_ascii=False), encoding="utf-8"
        )
        ctx = _Ctx(
            "t_ic_present",
            {"report_intent": "factor", "report_template": "factor", "report_output_dir": str(work_dir / "reports")},
        )
        monkeypatch.setattr(engine_mod, "_update_report_portal", lambda path, report_type, **kw: None)
        result = engine_mod._run_plugin_auto(ctx)

        assert result["success"] is True and result["degraded"] is True, "语义不变：仍是降级说明报告"
        assert result["metadata"]["ic_summary_included"] is True
        with open(result["artifact_path"], encoding="utf-8") as f:
            text = f.read()
        assert "真实 IC 摘要" in text
        assert "reversal_20d" in text and "lncap" in text, "两个因子都应出现在表内"
        assert "IC -0.0023" in text or "IC +0.076" in text, "IC 值应格式化呈现"
        assert "ret_forward_20d" in text, "前瞻期应作为列出现"

    def test_ic_json_factor_names_are_html_escaped(self, engine_mod, work_dir, monkeypatch):
        """因子名含 HTML 特殊字符时必须被 escape（不产生可执行注入面）。"""
        malicious = self._sample_ic_report()
        malicious["ret_forward_1d"][0]["factor"] = "<script>alert(1)</script>"
        factors_dir = work_dir / "factors"
        factors_dir.mkdir(parents=True)
        (factors_dir / "ic_report.json").write_text(json.dumps(malicious, ensure_ascii=False), encoding="utf-8")
        ctx = _Ctx(
            "t_ic_escape",
            {"report_intent": "factor", "report_template": "factor", "report_output_dir": str(work_dir / "reports")},
        )
        monkeypatch.setattr(engine_mod, "_update_report_portal", lambda path, report_type, **kw: None)
        result = engine_mod._run_plugin_auto(ctx)
        with open(result["artifact_path"], encoding="utf-8") as f:
            text = f.read()
        assert "<script>alert(1)</script>" not in text, "因子名不得以原始 HTML 形态出现"
        assert "&lt;script&gt;" in text, "因子名应被转义呈现"

    def test_ic_json_missing_keeps_plain_notice(self, engine_mod, work_dir, monkeypatch):
        """阴性：无 ic_report.json → 纯说明形态不变，metadata 标记 False。"""
        ctx = _Ctx(
            "t_ic_missing",
            {"report_intent": "factor", "report_template": "factor", "report_output_dir": str(work_dir / "reports")},
        )
        monkeypatch.setattr(engine_mod, "_update_report_portal", lambda path, report_type, **kw: None)
        result = engine_mod._run_plugin_auto(ctx)
        assert result["success"] is True and result["degraded"] is True
        assert result["metadata"]["ic_summary_included"] is False
        with open(result["artifact_path"], encoding="utf-8") as f:
            text = f.read()
        assert "真实 IC 摘要" not in text, "无数据时不得渲染空表"
        assert "ic_report.json" in text, "纯说明形态仍须指明 IC 数据位置"


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
