"""FACTOR 阶段 skipped_categories 上浮测试（P2-6 可观测性 + P1 原因透出，2026-10-16）。

背景（20261015 部署端实测，用户反馈报告 REQ-2026-1015）
-----------------------------------------------------
pit_guard 压平布局路径解析失败 / report_date 缺失等使 financial/valuation
因子类别被跳过时，skipped_categories 只存在于 ctx.metadata["FACTOR"] 与
日志里——result JSON 顶层 capability_warnings 恒空、capability_degraded
恒 False，调用方（agent）无从感知基本面章节为何渲染空壳。

在飞修复（engine.py run_pipeline FACTOR 分支）：FACTOR 成功后回读
skipped_categories，非空即上浮 capability_warnings + capability_degraded。
本文件钉住该行为；P1 增补：skipped_reasons 结构化原因随告警透出。

隔离说明
--------
沿用 tests/master/test_skill_version.py 模式：monkeypatch
MasterEngine.execute_stage（FACTOR 时按需置 ctx.metadata["FACTOR"]），
engine.run(user_input=...) 跑完整管线；QUANT_WORK_DIR 重定向 tmp。
导入主调度器 engine（cvxpy/pypfopt 原生扩展）→ heavy + requires_sklearn
标记，与同目录一致（CI heavy 批进程隔离）。
"""

from __future__ import annotations

import pytest

# 本文件导入主调度器 engine（cvxpy/pypfopt 原生扩展），归入 heavy 批次以进程隔离运行，
# 默认安全子集跳过，避免 Windows 原生栈同进程加载竞态段错误（OPEN-2026-0814-13）。
pytestmark = [
    pytest.mark.heavy,
    pytest.mark.requires_sklearn,
]


def _run_with_factor_meta(monkeypatch, tmp_path, factor_meta, stage_results=None):
    """跑一轮管线：execute_stage 全成功，FACTOR 阶段按 factor_meta 置 metadata。

    factor_meta=None 表示完全不置 ctx.metadata["FACTOR"]（旧产物形态）。
    stage_results: {stage: bool} 覆盖指定阶段的成败（默认全 True）。
    """
    monkeypatch.setenv("QUANT_WORK_DIR", str(tmp_path))
    import engine

    stage_results = stage_results or {}

    def fake_execute_stage(self, stage, step_num):
        if stage == "FACTOR" and factor_meta is not None:
            self.ctx.metadata["FACTOR"] = factor_meta
        return stage_results.get(stage, True)

    monkeypatch.setattr(engine.MasterEngine, "execute_stage", fake_execute_stage)
    return engine.run(user_input="分析600000.SH的基本面")


class TestSkippedCategoriesSurfacing:
    def test_skipped_surfaces_capability_warning(self, monkeypatch, tmp_path):
        """skipped 非空 → capability_warnings 含 FACTOR 条目 + degraded=True。"""
        result = _run_with_factor_meta(
            monkeypatch,
            tmp_path,
            {"skipped_categories": ["financial", "valuation"]},
        )
        warnings = [w for w in result.get("capability_warnings", []) if w.get("stage") == "FACTOR"]
        assert warnings, "skipped 非空必须上浮 capability_warnings"
        msg = warnings[0]["message"]
        assert "financial" in msg and "valuation" in msg
        assert result.get("capability_degraded") is True

    def test_reasons_embedded_in_message(self, monkeypatch, tmp_path):
        """P1：skipped_reasons 随告警透出（category(reason) 形态）。"""
        result = _run_with_factor_meta(
            monkeypatch,
            tmp_path,
            {
                "skipped_categories": ["financial", "valuation"],
                "skipped_reasons": {"financial": "source_failed", "valuation": "source_failed"},
            },
        )
        warnings = [w for w in result.get("capability_warnings", []) if w.get("stage") == "FACTOR"]
        assert warnings
        msg = warnings[0]["message"]
        assert "financial(source_failed)" in msg
        assert "valuation(source_failed)" in msg

    def test_no_skip_no_warning(self, monkeypatch, tmp_path):
        """阴性对照：skipped 为空 → 无 FACTOR 告警、degraded 保持 False。"""
        result = _run_with_factor_meta(
            monkeypatch,
            tmp_path,
            {"skipped_categories": [], "skipped_reasons": {}},
        )
        warnings = [w for w in result.get("capability_warnings", []) if w.get("stage") == "FACTOR"]
        assert not warnings, "零跳过不得误告警"
        assert result.get("capability_degraded") is False

    def test_legacy_artifact_without_reasons_degrades_gracefully(self, monkeypatch, tmp_path):
        """旧产物无 skipped_reasons 键 → 退化为纯类别清单，不崩仍告警。"""
        result = _run_with_factor_meta(
            monkeypatch,
            tmp_path,
            {"skipped_categories": ["financial"]},
        )
        warnings = [w for w in result.get("capability_warnings", []) if w.get("stage") == "FACTOR"]
        assert warnings, "无 reasons 键仍须告警（兼容旧产物）"
        assert "financial" in warnings[0]["message"]
        assert "(" not in warnings[0]["message"].split("financial")[1][:1], "无 reasons 不得拼出空括号"

    def test_missing_factor_metadata_no_warning(self, monkeypatch, tmp_path):
        """ctx.metadata 无 FACTOR 键（旧版产物）→ 无告警不抛异常。"""
        result = _run_with_factor_meta(monkeypatch, tmp_path, None)
        warnings = [w for w in result.get("capability_warnings", []) if w.get("stage") == "FACTOR"]
        assert not warnings
        assert result.get("capability_degraded") is False

    def test_compute_failed_reason_embedded(self, monkeypatch, tmp_path):
        """compute_failed 原因同样透出（三态均可在告警中区分）。"""
        result = _run_with_factor_meta(
            monkeypatch,
            tmp_path,
            {"skipped_categories": ["patterns"], "skipped_reasons": {"patterns": "compute_failed"}},
        )
        warnings = [w for w in result.get("capability_warnings", []) if w.get("stage") == "FACTOR"]
        assert warnings
        assert "patterns(compute_failed)" in warnings[0]["message"]
