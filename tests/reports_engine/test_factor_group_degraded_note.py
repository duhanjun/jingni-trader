"""报告因子章节降级提示渲染护栏（P2-6，2026-10-16）。

背景（20261015 部署端实测）
---------------------------
FACTOR 阶段 financial/valuation 类别被跳过时，基本面报告
「估值分析/财务健康/股东结构与资本运作」三段只渲染「暂无数据」壳子，
用户分不清「该股没数据」与「数据源/环境坏了」（Damon 转发的第三方
分析即被误导为「数据拉取失败」）。

修复语义（本文件钉住）
----------------------
- 组内因子全部缺失 + FACTOR 阶段 skipped_categories 非空
  → 渲染显式降级提示（列出被跳过类别 + 不代表该股无数据），
  不再只给「暂无数据」。
- skipped_categories 为空 / FACTOR metadata 缺失 → 维持原「暂无数据」
  （零回归：正常路径与旧输出一致）。
- 组内因子齐全 → 正常渲染路径零改动（不含降级提示）。

隔离说明：ComputeReportDataEngine 只实例化不跑管线；
render_factor_group 经 registry 分发到 metric_grid 渲染器（纯函数）。
"""

from __future__ import annotations

import os
import sys
import tempfile

import pandas as pd
import pytest

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
JT_ROOT = os.path.normpath(os.path.join(_THIS_DIR, "..", ".."))
RE_ROOT = os.path.join(JT_ROOT, "skills", "reports-engine")


@pytest.fixture
def reports_scripts_isolated():
    """把 RE_ROOT 置于 sys.path 并清理 scripts.* 缓存，结束后还原。

    template_engine 内部 ``from scripts.renderers.registry import ...``
    须解析到 reports-engine/scripts/；同会话 factor-engine 测试可能
    缓存了同名 ``scripts`` 包，故先清后导入（与 factor 侧测试同款隔离）。
    """
    saved_scripts = {k: v for k, v in sys.modules.items() if k == "scripts" or k.startswith("scripts.")}
    for k in saved_scripts:
        sys.modules.pop(k, None)
    saved_path = list(sys.path)
    if RE_ROOT in sys.path:
        sys.path.remove(RE_ROOT)
    sys.path.insert(0, RE_ROOT)
    yield
    for k in [k for k in sys.modules if k == "scripts" or k.startswith("scripts.")]:
        sys.modules.pop(k, None)
    sys.modules.update(saved_scripts)
    sys.path[:] = saved_path


def _engine(reports_scripts_isolated):
    from scripts.template_engine import ComputeReportDataEngine

    return ComputeReportDataEngine()


def _group_cfg() -> dict:
    return {
        "id": "valuation",
        "title": "估值分析",
        "factors": ["pe_ttm", "pb"],
        "render_as": "metric_grid",
        "analysis_hint": "PE/PB 历史分位",
    }


def _factor_data_without_valuation() -> pd.DataFrame:
    """有 code/date（非空 DataFrame）但无估值因子列——命中 available_factors 为空分支。"""
    return pd.DataFrame({"code": ["600000.SH"], "date": pd.to_datetime(["2026-10-15"]), "ma5": [10.0]})


class TestDegradedNoteRendering:
    def test_skipped_categories_render_degraded_note(self, reports_scripts_isolated):
        """skipped 非空 + 因子缺失 → 降级提示替代「暂无数据」壳子。"""
        eng = _engine(reports_scripts_isolated)
        html, values = eng._render_factor_group(
            _group_cfg(),
            _factor_data_without_valuation(),
            "600000.SH",
            skipped_categories=["financial", "valuation"],
        )
        assert "degraded-note" in html
        # 2026-10-19 改动：只列与本组因子相关的失败类别（解耦误伤）。
        # 本组 id=valuation → 只应出现 valuation；financial 属他组，不得串入。
        assert "因子类别" in html and "valuation" in html
        assert "financial" not in html, "降级提示只应列本组相关类别，不得串入他组（2026-10-19 解耦）"
        assert "不代表该股无数据" in html
        assert "暂无数据" not in html, "降级提示不应再渲染空壳文案"
        assert values == {}

    def test_no_skipped_categories_keeps_legacy_no_data(self, reports_scripts_isolated):
        """skipped 为空 → 维持「暂无数据」旧行为（零回归）。"""
        eng = _engine(reports_scripts_isolated)
        html, values = eng._render_factor_group(_group_cfg(), _factor_data_without_valuation(), "600000.SH")
        assert 'class="no-data">暂无数据<' in html
        assert "degraded-note" not in html
        assert values == {}

    def test_empty_factor_data_with_skipped_renders_note(self, reports_scripts_isolated):
        """factor_data 整体为空 + skipped 非空 → 同样降级提示。"""
        eng = _engine(reports_scripts_isolated)
        html, values = eng._render_factor_group(
            _group_cfg(), pd.DataFrame(), "600000.SH", skipped_categories=["valuation"]
        )
        assert "degraded-note" in html
        assert values == {}

    def test_factors_available_renders_normally_without_note(self, reports_scripts_isolated):
        """因子齐全 → 正常渲染，不出现降级提示（正常路径零改动）。"""
        eng = _engine(reports_scripts_isolated)
        factor_data = pd.DataFrame(
            {
                "code": ["600000.SH"],
                "date": pd.to_datetime(["2026-10-15"]),
                "pe_ttm": [5.08],
                "pb": [0.50],
            }
        )
        html, values = eng._render_factor_group(_group_cfg(), factor_data, "600000.SH", skipped_categories=["momentum"])
        assert "degraded-note" not in html
        assert values.get("pe_ttm") == 5.08


class TestSkippedCategoriesExtraction:
    """_compute_report_data 的 ctx.metadata["FACTOR"]["skipped_categories"] 读取。"""

    def test_read_from_ctx_metadata(self, reports_scripts_isolated):
        """从 ctx.metadata.FACTOR.skipped_categories 读出（20261015 现场数据形态）。"""
        from scripts.template_engine import ComputeReportDataEngine

        captured = {}

        class _Eng(ComputeReportDataEngine):
            def _render_factor_group(self, group_cfg, factor_data, stock_code, skipped_categories=None):
                captured.setdefault("skipped", []).append(skipped_categories)
                return "", {}

        class _Ctx:
            metadata = {"FACTOR": {"skipped_categories": ["financial", "valuation"]}}

            def get_artifact(self, name):
                return None

        eng = _Eng()
        # _compute_report_data 在 DATA 产物缺失时提前返回——传一个真实 parquet
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "cleaned.parquet")
            pd.DataFrame({"code": ["600000.SH"], "date": pd.to_datetime(["2026-10-15"]), "close": [10.0]}).to_parquet(p)

            class _CtxWithArtifacts(_Ctx):
                _artifacts = {"DATA": p}

                def get_artifact(self, name):
                    return self._artifacts.get(name)

            result = eng._compute_report_data("fundamental", _CtxWithArtifacts())
        assert result.get("success") is True
        assert all(s == ["financial", "valuation"] for s in captured["skipped"]), (
            "每个因子组都应收到同一份 skipped_categories"
        )

    def test_ctx_without_factor_metadata_passes_empty(self, reports_scripts_isolated):
        """ctx 无 FACTOR metadata（如旧版产物）→ skipped 为空列表，不抛异常。"""
        from scripts.template_engine import ComputeReportDataEngine

        captured = {}

        class _Eng(ComputeReportDataEngine):
            def _render_factor_group(self, group_cfg, factor_data, stock_code, skipped_categories=None):
                captured.setdefault("skipped", []).append(skipped_categories)
                return "", {}

        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "cleaned.parquet")
            pd.DataFrame({"code": ["600000.SH"], "date": pd.to_datetime(["2026-10-15"]), "close": [10.0]}).to_parquet(p)

            class _Ctx:
                metadata = {}

                def get_artifact(self, name):
                    return p if name == "DATA" else None

            result = _Eng()._compute_report_data("fundamental", _Ctx())
        assert result.get("success") is True
        assert all(s == [] for s in captured["skipped"])
