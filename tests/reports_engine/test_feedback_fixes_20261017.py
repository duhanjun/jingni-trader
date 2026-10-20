"""2026-10-17 开发者反馈修复批 · reports-engine/factor-engine 项回归钉。

覆盖项（对应 REQ-2026-1017 反馈修复轮，CEO 派单 brief D/N 编号）：
- D1: debt_ratio 口径统一为百分数（阈值 70、显示不二次×100）。
      旧码 value>0.7 且 value*100 显示——上游为百分数单位时恒触发且显示 9018.3% 假警报。
- D2: reports-engine 渲染器中文标签桥接。9 个渲染器
      ``from scripts.factors.registry import get_factor_meta`` 曾恒败（包不存在），
      静默回退裸英文键。桥接模块转发 factor-engine 真注册表。
- D4: industry 元信息因子注册（非数值因子，无注册则标签回退裸键「industry」）。
- D5: current_ratio/quick_ratio 上游以 0.0 占位「不适用/缺失」（银行无流动比率），
      渲染为「—」而非真实测量值。
- D6: roe/roa 计入百分比关键词，显示带 %。
- D7: 风险提示区分「无数据」与「无风险」——全部风险因子无有效值时
      不得表述为「未检测到明显异常风险信号」（没体检 ≠ 体检正常）。
- D3: 深度解读占位符兜底清扫——LLM 不可用且兜底渲染未产出时，
      占位符不得原样暴露给用户。
- F2: 估值分位数学伪影。快照单点数据 rank(pct=True) 恒 0.5（每只股票都
      「50.0% 合理」），改为诚实 NA 占位 + 渲染层口径说明；
      真历史分位由 data-engine ValuationAnalyzer（baostock 日线）另行提供。

隔离约定：与 test_factor_group_degraded_note.py 同款——fixture 清理
scripts.* 模块缓存并临时把 reports-engine/scripts 置于 sys.path。
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from types import SimpleNamespace

import pandas as pd
import pytest

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
JT_ROOT = os.path.normpath(os.path.join(_THIS_DIR, "..", ".."))
RE_ROOT = os.path.join(JT_ROOT, "skills", "reports-engine")
FE_ROOT = os.path.join(JT_ROOT, "skills", "factor-engine")


@pytest.fixture
def reports_scripts_isolated():
    """把 RE_ROOT 置于 sys.path 并清理 scripts.* 缓存，结束后还原。"""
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


class TestD1DebtRatioScale:
    """D1：debt_ratio 百分数口径（阈值 70，显示不二次×100）。"""

    def test_high_debt_triggers_with_correct_scale(self, reports_scripts_isolated):
        eng = _engine(reports_scripts_isolated)
        msg = eng._check_risk("debt_ratio", 90.183)
        assert msg is not None, "90.183% 负债率应触发风险提示"
        assert "90.2%" in msg, f"显示应为百分数原值，实得: {msg!r}"
        assert "9018" not in msg, "不得出现二次×100 的假警报数值"

    def test_threshold_is_70_not_07(self, reports_scripts_isolated):
        eng = _engine(reports_scripts_isolated)
        assert eng._check_risk("debt_ratio", 70.1) is not None, "70.1% 应触发（阈值 70）"
        assert eng._check_risk("debt_ratio", 69.9) is None, "69.9% 不应触发（阈值 70）"

    def test_moderate_debt_not_triggered(self, reports_scripts_isolated):
        eng = _engine(reports_scripts_isolated)
        assert eng._check_risk("debt_ratio", 50.0) is None, "50% 不应触发"


class TestD2FactorRegistryBridge:
    """D2/D4：桥接模块使渲染器中文标签 import 真正生效。"""

    def test_bridge_exposes_real_registry(self, reports_scripts_isolated):
        from scripts.factors.registry import FACTOR_REGISTRY, get_factor_meta

        assert get_factor_meta is not None, "桥接未生效：get_factor_meta 为 None（渲染器将回退裸英文键）"
        assert FACTOR_REGISTRY, "注册表不应为空"
        meta = get_factor_meta("debt_ratio")
        assert meta is not None and meta.description == "资产负债率"

    def test_industry_meta_factor_registered(self, reports_scripts_isolated):
        from scripts.factors.registry import FACTOR_REGISTRY

        assert "industry" in FACTOR_REGISTRY, "industry 未注册则标签回退裸键「industry」"
        ind = FACTOR_REGISTRY["industry"]
        assert ind.description == "所属行业"
        assert ind.direction == 0, "industry 为中性元信息因子，不得参与多空打分"
        assert ind.category == "meta"


class TestD5D6MetricGridFormat:
    """D5：流动/速动比率 0 视为缺失；D6：roe/roa 带百分号。"""

    def test_zero_current_quick_ratio_is_missing(self, reports_scripts_isolated):
        from scripts.renderers.metric_grid import _format_value

        assert _format_value("current_ratio", 0.0) == "—"
        assert _format_value("quick_ratio", 0.0) == "—"

    def test_nonzero_current_ratio_kept(self, reports_scripts_isolated):
        from scripts.renderers.metric_grid import _format_value

        # 2026-10-17 CEO 裁定：current_ratio 量纲是「倍」，非 0 值保留且不得加 %
        out = _format_value("current_ratio", 1.5)
        assert out == "1.50", f"非 0 值是真实测量，不得吞掉；且为倍数口径无 %，实得: {out!r}"

    def test_real_zero_growth_still_zero(self, reports_scripts_isolated):
        from scripts.renderers.metric_grid import _format_value

        assert _format_value("growth", 0.0) == "0.00%", "D5 仅限流动/速动比率，growth 的 0 是真实值"

    def test_roe_roa_percent_suffix(self, reports_scripts_isolated):
        from scripts.renderers.metric_grid import _format_value

        assert _format_value("roe", 12.3) == "12.30%"
        assert _format_value("roa", 5.67) == "5.67%"


class TestMetricUnitSemantics:
    """单位语义分类（2026-10-17 CEO 裁定，D1 同族）：倍数 vs 百分比。

    pe_ttm/pb/current_ratio/quick_ratio 量纲是「倍」，显示裸数值不得加 %；
    debt_ratio/percentile/dv_/roe/roa 等仍是百分比口径。
    """

    @pytest.fixture
    def fmt(self, reports_scripts_isolated):
        from scripts.renderers.metric_grid import _format_value

        return _format_value

    def test_pe_ttm_is_multiple_not_percent(self, fmt):
        out = fmt("pe_ttm", 15.2)
        assert "%" not in out, f"PE 是倍数，不得显示百分比，实得: {out!r}"
        assert out == "15.20"

    def test_pb_is_multiple_not_percent(self, fmt):
        out = fmt("pb", 0.95)
        assert "%" not in out and out == "0.95"

    def test_current_ratio_nonzero_is_multiple(self, fmt):
        out = fmt("current_ratio", 1.5)
        assert "%" not in out, f"流动比率是倍数，不得显示百分比，实得: {out!r}"
        assert out == "1.50"

    def test_debt_ratio_still_percent(self, fmt):
        assert fmt("debt_ratio", 90.18) == "90.18%", "负债率是百分比口径，不得被误改成倍数"

    def test_percentile_keys_keep_percent(self, fmt):
        assert fmt("pe_percentile", 50.0) == "50.00%"
        assert fmt("pb_percentile", 30.0) == "30.00%"

    def test_dv_ratio_and_turnover_keep_percent(self, fmt):
        assert fmt("dv_ratio", 4.2) == "4.20%"
        assert fmt("turnover_rate", 3.5) == "3.50%"


class TestD7RiskWordingDataSufficiency:
    """D7：区分「无风险」与「无数据」。"""

    _CFG = {"source_factors": ["debt_ratio", "revenue_growth_yoy", "pe_ttm"]}

    @staticmethod
    def _li_items(html: str) -> list[str]:
        import re

        return re.findall(r"<li>(.*?)</li>", html)

    def test_all_missing_means_insufficient_data(self, reports_scripts_isolated):
        eng = _engine(reports_scripts_isolated)
        html = eng._render_risk_warning(self._CFG, {})
        items = self._li_items(html)
        assert items, "应至少产出一条风险提示项"
        assert any("数据不足" in it for it in items), f"全缺失应表述为数据不足，实得: {items}"
        assert not any("未检测到明显异常风险信号" in it for it in items), "没体检不得说成体检正常"

    def test_evaluated_but_below_threshold_means_no_risk(self, reports_scripts_isolated):
        eng = _engine(reports_scripts_isolated)
        vals = {"debt_ratio": 40.0, "revenue_growth_yoy": 8.0, "pe_ttm": 30.0}
        html = eng._render_risk_warning(self._CFG, vals)
        items = self._li_items(html)
        assert any("未检测到明显异常风险信号" in it for it in items), f"有值未触阈才是真·无风险，实得: {items}"


class TestD3DeepAnalysisPlaceholderSweep:
    """D3：未替换的深度解读占位符兜底清扫为降级提示。

    正常路径下 resp 缺失也会走规则模板兜底替换占位符（inject 内两个 if
    与清扫循环共用同一精确串），清扫段的可达触发场景是**渲染器故障回显
    占位符文本**（replace 后占位符仍残留）——用 mock render 模拟该故障。
    """

    @staticmethod
    def _load_module(name: str):
        spec = importlib.util.spec_from_file_location(name, os.path.join(RE_ROOT, "scripts", "deep_analysis.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    def test_echoed_placeholder_swept(self, tmp_path, monkeypatch):
        mod = self._load_module("deep_analysis_d3_probe")
        # 模拟渲染器故障：把占位符原样回显（replace 后占位符仍残留）
        monkeypatch.setattr(mod, "render_technical_analysis", lambda resp: "<!--LLM_TECHNICAL_ANALYSIS_PLACEHOLDER-->")
        monkeypatch.setattr(
            mod, "render_fundamental_analysis", lambda resp: "<!--LLM_FUNDAMENTAL_ANALYSIS_PLACEHOLDER-->"
        )
        html_path = tmp_path / "report.html"
        html_path.write_text(
            "<html><body>"
            "<!--LLM_TECHNICAL_ANALYSIS_PLACEHOLDER-->"
            "<!--LLM_FUNDAMENTAL_ANALYSIS_PLACEHOLDER-->"
            "</body></html>",
            encoding="utf-8",
        )
        mod.inject_deep_analysis([str(html_path)], {}, {})
        out = html_path.read_text(encoding="utf-8")
        assert "PLACEHOLDER" not in out, f"占位符不得原样暴露给用户，实得: {out!r}"
        assert "深度解读暂不可用" in out, "应兜底替换为降级提示"

    def test_real_content_rendered_untouched(self, tmp_path):
        mod = self._load_module("deep_analysis_d3_probe2")
        html_path = tmp_path / "report.html"
        html_path.write_text(
            "<html><body><!--LLM_TECHNICAL_ANALYSIS_PLACEHOLDER--></body></html>",
            encoding="utf-8",
        )
        resp = {"technical": {"overall_assessment": "正常解读内容"}}
        mod.inject_deep_analysis([str(html_path)], resp, {})
        out = html_path.read_text(encoding="utf-8")
        assert "正常解读内容" in out, "正常渲染路径不得被兜底清扫破坏"
        assert "PLACEHOLDER" not in out


class TestF2ValuationPercentileHonestNA:
    """F2：快照无历史序列时估值分位为诚实 NA，不得编造 0.5。"""

    @pytest.fixture
    def valuation_module(self):
        spec = importlib.util.spec_from_file_location(
            "valuation_factors_f2_probe", os.path.join(FE_ROOT, "factors", "valuation_factors.py")
        )
        mod = importlib.util.module_from_spec(spec)
        sys.modules.setdefault("valuation_factors_f2_probe", mod)
        spec.loader.exec_module(mod)
        return mod

    def test_percentile_columns_all_na(self, valuation_module, tmp_path):
        import numpy as np

        fin = pd.DataFrame(
            {
                "code": ["600036.SH"],
                "report_date": ["20260930"],
                "pe_ttm": [8.5],
                "pb": [0.95],
                "ps_ttm": [1.8],
                "dv_ratio": [4.2],
                "total_mv": [9000.0],
            }
        )
        fin_path = tmp_path / "financial_data.parquet"
        fin.to_parquet(fin_path)

        class _Ctx:
            def get_artifact(self, name):
                return str(fin_path) if name == "FINANCIAL" else None

        px = pd.DataFrame(
            {
                "code": ["600036.SH"] * 5,
                "date": pd.date_range("2026-01-05", periods=5),
                "close": [40.0, 41.0, 42.0, 41.5, 43.0],
            }
        )
        out = valuation_module.compute(px, _Ctx())
        for col in ("pe_percentile", "pb_percentile"):
            assert col in out.columns, f"分位列 {col} 应保留占位（渲染层依赖其存在性显示口径说明）"
            assert out[col].isna().all(), f"{col} 应为诚实 NA（快照无法构成历史分布，rank 恒 0.5 是伪影）"

    def test_percentile_chart_renders_caveat_for_none(self, reports_scripts_isolated):
        """渲染层配套：分位值 None 时显示口径说明，不留空值也不编造数值。"""
        from scripts.renderers.percentile_chart import render_percentile_chart

        html = render_percentile_chart({"pe_percentile": None}, hint="估值分析")
        assert "历史分位" in html and "未计算" in html, "None 分位应显示口径说明"
        assert "50.0%" not in html, "不得出现编造的 50% 分位"

    def test_percentile_chart_renders_caveat_for_nan(self, reports_scripts_isolated):
        """Turing 复审补（2026-10-18）：NaN 与 None 双形态同走诚实版式。

        旧码只判 val is not None——NaN 漏进渲染分支后 float(nan) 不抛异常，
        nan>80/nan<20 均 False → 输出「nan% 合理」假数据。
        """
        from scripts.renderers.percentile_chart import render_percentile_chart

        html = render_percentile_chart({"pe_percentile": float("nan")}, hint="估值分析")
        assert "历史分位" in html and "未计算" in html, f"NaN 分位应走诚实口径说明，实得: {html!r}"
        assert "nan%" not in html.lower(), "不得输出 nan% 假数据"
        assert "合理" not in html, "NaN 不得被误判为「合理」档位"


def _load_reports_engine_module():
    """加载 reports-engine/engine.py 为独立模块（test_run_contract 同款隔离）。

    清理 scripts.* 缓存 → 注入 reports-engine/scripts 包 → mock 可选重依赖
    → spec 加载 engine.py。加载后不清理 scripts（engine 依赖 scripts 子模块）。
    """
    from unittest import mock

    for key in [k for k in sys.modules if k == "scripts" or k.startswith("scripts.")]:
        sys.modules.pop(key, None)
    scripts_dir = os.path.join(RE_ROOT, "scripts")
    init_py = os.path.join(scripts_dir, "__init__.py")
    if os.path.exists(init_py):
        spec = importlib.util.spec_from_file_location("scripts", init_py, submodule_search_locations=[scripts_dir])
        pkg = importlib.util.module_from_spec(spec)
        sys.modules["scripts"] = pkg
        spec.loader.exec_module(pkg)
    for _m in ("talib", "pandas_ta"):
        if _m not in sys.modules:
            sys.modules[_m] = mock.MagicMock()
    spec = importlib.util.spec_from_file_location("reports_engine_engine", os.path.join(RE_ROOT, "engine.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["reports_engine_engine"] = mod
    spec.loader.exec_module(mod)
    return mod


class TestP15MetadataBackfill:
    """P1-5：result JSON REPORT.metadata 关键字段从 PORTFOLIO 产物回填。

    背景：S5 组合优化 result JSON 的 num_assets 曾恒为 0（只信任可能缺失的
    portfolio_metadata 键），而 portfolio_weights.json 实际含 10 资产权重和
    1.0——产物是单一事实源。attribution 的 llm_prompts 同理从 report_data
    回填，缺失时保留中性空结构。
    """

    def test_read_portfolio_weights_from_artifact(self, tmp_path):
        eng = _load_reports_engine_module()
        weights = {f"60000{i}.SH": 0.1 for i in range(10)}
        p = tmp_path / "portfolio_weights.json"
        p.write_text(json.dumps(weights), encoding="utf-8")
        ctx = SimpleNamespace(get_artifact=lambda name: str(p) if name == "PORTFOLIO" else None)
        num, wsum = eng._read_portfolio_weights(ctx)
        assert num == 10, "资产数应从产物回填而非恒 0"
        assert wsum == pytest.approx(1.0), "权重和应一并算出"

    def test_read_portfolio_weights_missing_returns_none(self, tmp_path):
        eng = _load_reports_engine_module()
        assert eng._read_portfolio_weights(SimpleNamespace(get_artifact=lambda name: None)) == (None, None)
        assert eng._read_portfolio_weights(SimpleNamespace(get_artifact=lambda name: str(tmp_path / "nope.json"))) == (
            None,
            None,
        )
        empty = tmp_path / "empty.json"
        empty.write_text("{}", encoding="utf-8")
        assert eng._read_portfolio_weights(
            SimpleNamespace(get_artifact=lambda name: str(empty) if name == "PORTFOLIO" else None)
        ) == (None, None), "空产物回退 None，调用方保留原回退值"

    def test_reportv1_metadata_passes_weight_sum(self):
        eng = _load_reports_engine_module()
        ctx = SimpleNamespace(metadata={}, stock_pool=[], end_date="2026-10-17")
        result = {
            "artifact_path": "p.html",
            "metadata": {
                "report_type": "portfolio",
                "num_assets": 10,
                "weight_sum": 1.0,
                "optimization_method": "hrp",
            },
        }
        meta = eng._to_reportv1_metadata(ctx, result)
        assert meta["num_assets"] == 10
        assert meta["weight_sum"] == 1.0, "weight_sum 须在 ReportV1 metadata 白名单内传递"
