"""reports-engine L1 契约测试。

验证 reports-engine.run(ctx) 的接口契约：
- 无任何上游产物 → success=True（生成空报告）或 success=False（不抛异常）
- result dict 含必需字段（success/artifact_path/metadata/error）

reports-engine 的设计是"尽力而为"——即使没有上游产物，也应生成一份基础报告，
不抛异常。本测试验证这一关键契约。
"""

from __future__ import annotations

import os
import sys
import importlib.util as ilu
from unittest import mock

import pytest


ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
REPORTS_ENGINE_DIR = os.path.join(ROOT, "skills", "reports-engine")
REPORTS_ENGINE_PATH = os.path.join(REPORTS_ENGINE_DIR, "engine.py")

# 预加载主项目的 Context 类，避免后续 scripts 包切换导致找不到
_CONTEXT_MODULE = None


def _get_context_class():
    """获取 Context 类（处理 scripts 包切换问题）"""
    global _CONTEXT_MODULE
    if _CONTEXT_MODULE is not None:
        return _CONTEXT_MODULE

    # 直接加载 context.py 避免 scripts 包名冲突
    context_path = os.path.join(ROOT, "scripts", "context.py")
    if os.path.exists(context_path):
        spec = ilu.spec_from_file_location("jingni_context", context_path)
        mod = ilu.module_from_spec(spec)
        sys.modules["jingni_context"] = mod
        spec.loader.exec_module(mod)
        _CONTEXT_MODULE = mod.Context
        return mod.Context

    raise ImportError("无法加载 Context 类")


def _load_reports_engine_module():
    """显式加载 reports-engine/engine.py 为独立模块。"""
    # 清理旧的 scripts 包，为 reports-engine 的 scripts 包腾出空间
    for key in list(sys.modules.keys()):
        if key == "scripts" or key.startswith("scripts."):
            sys.modules.pop(key, None)

    scripts_dir = os.path.join(REPORTS_ENGINE_DIR, "scripts")
    init_py = os.path.join(scripts_dir, "__init__.py")
    if os.path.exists(init_py):
        spec = ilu.spec_from_file_location(
            "scripts",
            init_py,
            submodule_search_locations=[scripts_dir],
        )
        pkg = ilu.module_from_spec(spec)
        sys.modules["scripts"] = pkg
        spec.loader.exec_module(pkg)

    for _m in ("talib", "pandas_ta"):
        if _m not in sys.modules:
            sys.modules[_m] = mock.MagicMock()

    spec = ilu.spec_from_file_location("reports_engine_engine", REPORTS_ENGINE_PATH)
    mod = ilu.module_from_spec(spec)
    sys.modules["reports_engine_engine"] = mod
    spec.loader.exec_module(mod)
    # 不清理 scripts 包：reports-engine 的 run() 函数依赖 scripts.template_engine 等子模块
    return mod


def _make_ctx(stock_pool=None):
    """构造 reports-engine 标准输入 Context"""
    Context = _get_context_class()
    return Context(
        task_id="test_report",
        stock_pool=stock_pool or ["000001.SZ", "600000.SH"],
        start_date="2024-01-01",
        end_date="2024-06-30",
    )


@pytest.mark.skill_reports_engine
@pytest.mark.contract
class TestReportsEngineRunContract:
    """验证 reports-engine.run(ctx) 接口契约。"""

    def test_does_not_raise_with_empty_context(self, monkeypatch, tmp_path):
        """无任何上游产物 → 不抛异常（生成空报告或返回失败，但不应 crash）"""
        monkeypatch.setenv("QUANT_REPORT_DIR", str(tmp_path))

        reports_mod = _load_reports_engine_module()
        ctx = _make_ctx()
        # 不更新任何 artifacts

        # 关键契约：不应抛异常
        result = reports_mod.run(ctx)

        assert isinstance(result, dict)
        assert "success" in result

    def test_result_has_required_fields(self, monkeypatch, tmp_path):
        """result dict 必含 success/artifact_path/metadata/error 四个字段"""
        monkeypatch.setenv("QUANT_REPORT_DIR", str(tmp_path))

        reports_mod = _load_reports_engine_module()
        ctx = _make_ctx()

        result = reports_mod.run(ctx)

        for field in ("success", "artifact_path", "metadata", "error"):
            assert field in result, f"result 缺少必需字段: {field}"


@pytest.mark.skill_reports_engine
@pytest.mark.contract
class TestReportV1SchemaConformance:
    """OPEN-2026-0815-04 回归：reports-engine 出口 metadata 须过 ReportV1 校验。

    历史问题：report HTML 已生成但未过结构化 schema 校验（pydantic extra_forbidden /
    field missing），日志出现 `schemas: [REPORT] schema 校验失败 (ReportV1)`。
    根因：各 _run_* 分支返回 metadata 仅含 plugin_id/report_type 等，与 ReportV1 契约
    （version/path/template/stock_pool/asof + 可选兼容字段）不对齐。
    修复点：run() 经 _to_reportv1_metadata 归一化为 ReportV1 形状。本类直接对归一化
    函数做契约测试，覆盖各分支原始 metadata → 归一化后须通过 ReportV1 校验
    （无 extra_forbidden、无 missing）。
    """

    @staticmethod
    def _load_reportv1():
        """加载主项目 scripts.schemas.ReportV1（与 master engine 校验同源）。

        注意：reports-engine 加载后 sys.modules["scripts"] 已被占用为其自带 scripts
        包，故此处按绝对路径显式加载主项目 schemas 模块，避免命名冲突。
        """
        schema_path = os.path.join(ROOT, "scripts", "schemas.py")
        spec = ilu.spec_from_file_location("jingni_schemas", schema_path)
        mod = ilu.module_from_spec(spec)
        sys.modules["jingni_schemas"] = mod
        spec.loader.exec_module(mod)
        return mod.ReportV1, mod.validate_payload

    def _ctx(self):
        Context = _get_context_class()
        return Context(
            task_id="test_reportv1",
            stock_pool=["000001.SZ", "600000.SH"],
            start_date="2024-01-01",
            end_date="2024-06-30",
        )

    def test_plugin_metadata_normalized_to_reportv1(self, monkeypatch, tmp_path):
        """单插件路径原始 metadata（plugin_id/report_type）归一化后过 ReportV1。"""
        monkeypatch.setenv("QUANT_REPORT_DIR", str(tmp_path))
        reports_mod = _load_reports_engine_module()
        ctx = self._ctx()
        raw = {
            "success": True,
            "artifact_path": str(tmp_path / "report.html"),
            "metadata": {"plugin_id": "technical_report", "report_type": "technical"},
        }
        normalized = reports_mod._to_reportv1_metadata(ctx, raw)
        ReportV1, validate_payload = self._load_reportv1()
        is_valid, err = validate_payload(normalized, ReportV1)
        assert is_valid, f"单插件归一化 metadata 不符合 ReportV1: {err}"
        # 基字段齐全 + 兼容字段透传
        assert normalized["version"] == "ReportV1"
        assert normalized["template"] in ("technical", "fundamental", "both")
        assert normalized["stock_pool"] == ["000001.SZ", "600000.SH"]
        assert normalized["asof"] == "2024-06-30"  # 取 end_date
        assert normalized["plugin_id"] == "technical_report"
        assert normalized["report_type"] == "technical"

    def test_both_aggregation_metadata_normalized(self, monkeypatch, tmp_path):
        """both 聚合路径原始 metadata（all_artifacts/report_data_path）归一化。"""
        monkeypatch.setenv("QUANT_REPORT_DIR", str(tmp_path))
        reports_mod = _load_reports_engine_module()
        ctx = self._ctx()
        ctx.metadata["report_template"] = "both"
        raw = {
            "success": True,
            "artifact_path": str(tmp_path / "technical_report.html"),
            "metadata": {
                "report_template": "both",
                "report_data_path": str(tmp_path / "report_data.json"),
                "all_artifacts": [str(tmp_path / "technical_report.html"), str(tmp_path / "fundamental_report.html")],
                "llm_status": "skipped",
            },
        }
        normalized = reports_mod._to_reportv1_metadata(ctx, raw)
        ReportV1, validate_payload = self._load_reportv1()
        is_valid, err = validate_payload(normalized, ReportV1)
        assert is_valid, f"both 聚合归一化 metadata 不符合 ReportV1: {err}"
        assert normalized["template"] == "both"
        assert normalized["all_artifacts"]  # 多产物清单保留
        assert normalized["report_data_path"].endswith("report_data.json")

    def test_enhanced_execution_metadata_normalized(self, monkeypatch, tmp_path):
        """执行监控增强分支 metadata（mode/orders_executed 等）归一化。"""
        monkeypatch.setenv("QUANT_REPORT_DIR", str(tmp_path))
        reports_mod = _load_reports_engine_module()
        ctx = self._ctx()
        raw = {
            "success": True,
            "artifact_path": str(tmp_path / "execution_report.html"),
            "metadata": {
                "report_type": "execution",
                "mode": "paper",
                "orders_executed": 2,
                "orders_failed": 0,
            },
        }
        normalized = reports_mod._to_reportv1_metadata(ctx, raw)
        ReportV1, validate_payload = self._load_reportv1()
        is_valid, err = validate_payload(normalized, ReportV1)
        assert is_valid, f"execution 归一化 metadata 不符合 ReportV1: {err}"
        assert normalized["mode"] == "paper"
        assert normalized["orders_executed"] == 2

    def test_backtest_metadata_normalized(self, monkeypatch, tmp_path):
        """回测分支 metadata（metrics/num_charts）归一化。"""
        monkeypatch.setenv("QUANT_REPORT_DIR", str(tmp_path))
        reports_mod = _load_reports_engine_module()
        ctx = self._ctx()
        raw = {
            "success": True,
            "artifact_path": str(tmp_path / "report.html"),
            "metadata": {
                "report_type": "backtest",
                "metrics": {"sharpe_ratio": 1.1},
                "report_data_path": str(tmp_path / "report_data.json"),
                "num_charts": 3,
            },
        }
        normalized = reports_mod._to_reportv1_metadata(ctx, raw)
        ReportV1, validate_payload = self._load_reportv1()
        is_valid, err = validate_payload(normalized, ReportV1)
        assert is_valid, f"backtest 归一化 metadata 不符合 ReportV1: {err}"
        assert normalized["metrics"] == {"sharpe_ratio": 1.1}
        assert normalized["num_charts"] == 3

    def test_empty_metadata_does_not_crash(self, monkeypatch, tmp_path):
        """空 metadata（失败分支）归一化不抛异常且版本字段正确。"""
        monkeypatch.setenv("QUANT_REPORT_DIR", str(tmp_path))
        reports_mod = _load_reports_engine_module()
        ctx = self._ctx()
        raw = {"success": False, "artifact_path": "", "metadata": {}}
        normalized = reports_mod._to_reportv1_metadata(ctx, raw)
        assert normalized["version"] == "ReportV1"
        assert normalized["template"] == "both"  # 默认值

    def test_skipped_metadata_normalized_to_reportv1(self, monkeypatch, tmp_path):
        """W3（新增 #17）：报告级 skipped 契约透传后仍过 ReportV1。

        为什么必须锁这一条：
        `ReportV1` 是 `extra="forbid"`，而 `_to_reportv1_metadata` 只透传
        `_passthrough_optional` 白名单里的键。skipped / skip_reason /
        skip_message 三个键若**任一处**漏加——schema 侧漏声明会判
        extra_forbidden，白名单侧漏加会被静默丢弃——master 管线与定时任务
        就读不到 skip，P0 会在消费侧原地复活（且是无日志的静默复活）。

        故此处双向锁定：① 归一化后过 ReportV1 校验；② 三个键都在；
        ③ 零产物路径（artifact_path 为 ""）不得破坏基字段。
        """
        monkeypatch.setenv("QUANT_REPORT_DIR", str(tmp_path))
        reports_mod = _load_reports_engine_module()
        ctx = self._ctx()
        raw = {
            "success": True,  # 阶段没失败，只是这份报告按契约跳过
            "artifact_path": "",  # 零产物
            "metadata": {
                "report_type": "attribution",
                "skipped": True,
                "skip_reason": "NO_FILL_IN_WINDOW",
                "skip_message": "本轮无成交记录可归因：EXECUTION 本轮成交 0 笔",
                "orders_executed": 0,
                "llm_status": "skipped",
            },
        }
        normalized = reports_mod._to_reportv1_metadata(ctx, raw)
        ReportV1, validate_payload = self._load_reportv1()
        is_valid, err = validate_payload(normalized, ReportV1)
        assert is_valid, f"skipped 归一化 metadata 不符合 ReportV1: {err}"
        # 契约三件套必须活着穿到消费方（缺任一即静默失效）
        assert normalized["skipped"] is True
        assert normalized["skip_reason"] == "NO_FILL_IN_WINDOW"
        assert normalized["skip_message"].startswith("本轮无成交记录可归因")
        # 基字段不受零产物影响
        assert normalized["version"] == "ReportV1"
        assert normalized["path"] == ""
        assert normalized["report_type"] == "attribution"


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
