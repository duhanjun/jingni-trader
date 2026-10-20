"""reports-engine 深度解读 P0 单元测试（backtest + factor_analysis）。

覆盖 requirement §1.2 / design.md G1-G6：
- G4 兜底不空白：无 QUANT_LLM_API_KEY → 规则兜底，占位符被替换；
- G2 真值约束：渲染输出含真值指标数值；
- G3 结构完整：含评分 badge + 方向/状态 badge + 要点 + 风险提示 + （agent 生成）署名；
- 统一底座：无置信度 badge、落款含「（agent 生成）」；
- 占位符残留断言（R2 测试兜底，不改成门禁）。
"""

from __future__ import annotations

import os
import sys
import importlib.util as ilu

import pytest


ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
REPORTS_ENGINE_DIR = os.path.join(ROOT, "skills", "reports-engine")
SCRIPTS_DIR = os.path.join(REPORTS_ENGINE_DIR, "scripts")


def _load_scripts_pkg():
    """加载 reports-engine/scripts 为独立包（处理模块缓存切换）。"""
    for key in list(sys.modules.keys()):
        if key == "scripts" or key.startswith("scripts."):
            sys.modules.pop(key, None)
    init_py = os.path.join(SCRIPTS_DIR, "__init__.py")
    spec = ilu.spec_from_file_location("scripts", init_py, submodule_search_locations=[SCRIPTS_DIR])
    pkg = ilu.module_from_spec(spec)
    sys.modules["scripts"] = pkg
    spec.loader.exec_module(pkg)
    return pkg


def _load_plugin_module(name: str, path: str):
    _load_scripts_pkg()
    spec = ilu.spec_from_file_location(f"scripts.{name}", path)
    mod = ilu.module_from_spec(spec)
    sys.modules[f"scripts.{name}"] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def no_llm_key(monkeypatch):
    """确保 LLM 不可用 → 走规则兜底。"""
    monkeypatch.setenv("QUANT_LLM_API_KEY", "")


# ───────────────────────── 统一底座 ─────────────────────────
class TestDeepAnalysisCommon:
    def setup_method(self):
        _load_scripts_pkg()

    def test_render_has_no_confidence_badge(self):
        from scripts.deep_analysis_common import DeepAnalysisReport, render_deep_analysis_html

        r = DeepAnalysisReport(
            title="测试深度解读（agent 生成）", score=72, direction="稳健", tl_dr="x", points=[], risk_note="y"
        )
        html = render_deep_analysis_html(r)
        assert "置信度" not in html

    def test_render_has_agent_signature(self):
        """落款守卫（2026-10-19 反转）：AI 声明行已按 Damon 指令移除。

        旧断言 `（agent 生成） in html` 曾被 title 意外满足（title 含同串），
        属弱断言；本用例改为钉两件事：时效行在位 + AI 声明行不复现。
        """
        from scripts.deep_analysis_common import DeepAnalysisReport, render_deep_analysis_html

        r = DeepAnalysisReport(title="测试深度解读", score=50, tl_dr="t", risk_note="r")
        html = render_deep_analysis_html(r)
        assert "llm-analysis-body" in html
        assert "llm-tag-meta" in html  # 时效行（生成时间+数据截至）在位
        assert "—— 本解读由" not in html  # AI 声明行已按 Damon 2026-10-19 指令移除
        assert "结论仅供参考" not in html

    def test_score_css_class_boundaries(self):
        from scripts.deep_analysis_common import score_css_class

        assert "positive" in score_css_class(60)
        assert "positive" in score_css_class(100)
        assert "negative" in score_css_class(39)
        assert "negative" in score_css_class(0)
        assert score_css_class(50) == ""  # 中性无修饰类

    def test_no_score_renders_data_insufficient(self):
        from scripts.deep_analysis_common import DeepAnalysisReport, render_deep_analysis_html

        r = DeepAnalysisReport(title="t（agent 生成）", no_score=True, direction="数据不足", tl_dr="d", risk_note="r")
        html = render_deep_analysis_html(r)
        assert "数据不足" in html
        assert "评分：" in html

    # ── 归因渲染器（REQ-2026-08-14 方案 A：统一深度解读形态）──
    def test_attribution_renderer_structure(self):
        """归因渲染器：h2 标题 + llm-analysis-body + h4 分段 + 落款。"""
        from scripts.deep_analysis_common import (
            DeepAnalysisReport,
            DeepAnalysisPoint,
            render_deep_analysis_attribution_html,
        )

        r = DeepAnalysisReport(
            title="深度解读（agent 生成）",
            score=72,
            direction="稳健",
            tl_dr="一句话总评。",
            points=[
                DeepAnalysisPoint(title="要点一", signal="结论一句话。"),
                DeepAnalysisPoint(title="要点二", signal="另一句结论。"),
            ],
            risk_note="风险评估内容。",
        )
        html = render_deep_analysis_attribution_html(r)
        assert '<section class="section llm-section">' in html
        assert "<h2>深度解读（agent 生成）</h2>" in html
        assert "llm-analysis-body" in html
        assert "<h4>总体评价</h4>" in html
        assert "<h4>要点一</h4>" in html
        assert "<h4>风险评估</h4>" in html
        # 2026-10-19（Damon 授权移除 AI 声明行）：原断言 llm-tag-a/（agent 生成）
        # 随 AI 声明行移除而反转；时效行 llm-tag-meta 须在位。
        assert "llm-tag-meta" in html
        assert "llm-tag-a" not in html
        assert "结论仅供参考" not in html

    def test_attribution_renderer_no_badge_no_three_seg(self):
        """归因渲染器：无评分/方向 badge、无【信号】【依据】【动作】三段式。"""
        from scripts.deep_analysis_common import (
            DeepAnalysisReport,
            DeepAnalysisPoint,
            render_deep_analysis_attribution_html,
        )

        r = DeepAnalysisReport(
            title="深度解读（agent 生成）",
            score=42,
            direction="需处置",
            tl_dr="总评",
            points=[DeepAnalysisPoint(title="p", signal="s")],
            risk_note="r",
        )
        html = render_deep_analysis_attribution_html(r)
        assert "llm-badge" not in html
        assert "llm-analysis-header" not in html
        assert "评分：" not in html
        assert "【信号】" not in html and "【依据】" not in html and "【动作】" not in html
        assert "置信度" not in html

    def test_attribution_renderer_h4_count_in_range(self):
        """归因渲染器：h4 分段数 ∈ [3,6]（tl_dr + 3 要点 + risk = 5）且每段 p 非空。"""
        from scripts.deep_analysis_common import (
            DeepAnalysisReport,
            DeepAnalysisPoint,
            render_deep_analysis_attribution_html,
        )

        r = DeepAnalysisReport(
            title="深度解读（agent 生成）",
            tl_dr="总评句。",
            points=[DeepAnalysisPoint(title=f"要点{i}", signal=f"结论{i}。") for i in range(1, 4)],
            risk_note="风险评估句。",
        )
        html = render_deep_analysis_attribution_html(r)
        n_h4 = html.count("<h4>")
        assert 3 <= n_h4 <= 6, f"h4 分段数越界: {n_h4}"
        # 每段 p 非空（h4 后紧跟 <p> 且非 <p></p>）
        import re as _re

        segs = _re.findall(r"<h4>.*?</h4><p>(.*?)</p>", html)
        assert len(segs) == n_h4
        assert all(s.strip() for s in segs), f"存在空段落: {segs}"

    def test_attribution_renderer_data_gap_section(self):
        """归因渲染器：data_gap_note 非空 → 「数据缺口说明」段在场。"""
        from scripts.deep_analysis_common import (
            DeepAnalysisReport,
            render_deep_analysis_attribution_html,
        )

        r = DeepAnalysisReport(
            title="深度解读（agent 生成）",
            tl_dr="总评",
            data_gap_note="数据暂缺：协方差矩阵、VaR/CVaR。",
        )
        html = render_deep_analysis_attribution_html(r)
        assert "<h4>数据缺口说明</h4>" in html
        assert "数据暂缺：协方差矩阵、VaR/CVaR。" in html

    def test_attribution_renderer_no_score_no_badge(self):
        """归因渲染器：no_score=True 时「评分：数据不足」badge 不复活（防回归）。"""
        from scripts.deep_analysis_common import (
            DeepAnalysisReport,
            render_deep_analysis_attribution_html,
        )

        r = DeepAnalysisReport(
            title="深度解读（agent 生成）",
            no_score=True,
            direction="数据不足",
            tl_dr="组合数据不足。",
            data_gap_note="数据暂缺：VaR/CVaR。",
        )
        html = render_deep_analysis_attribution_html(r)
        assert "评分：" not in html
        assert "数据缺口说明" in html
        assert "数据不足" in html


# ───────────────────────── backtest ─────────────────────────
class TestBacktestDeepAnalysis:
    @pytest.fixture
    def metrics(self):
        return {
            "annual_return": 0.182,
            "total_return": 0.205,
            "sharpe_ratio": 1.32,
            "sortino_ratio": 1.85,
            "max_drawdown": -0.182,
            "calmar_ratio": 0.62,
            "volatility": 0.213,
            "win_rate": 0.548,
            "profit_factor": 1.62,
            "backtest_start": "2024-01-01",
            "backtest_end": "2024-12-31",
            "backtest_days": 365,
            "n_trading_days": 243,
            "daily_var_95": -0.021,
        }

    def test_fallback_replaces_placeholder(self, no_llm_key):
        m = {
            "annual_return": 0.182,
            "total_return": 0.205,
            "sharpe_ratio": 1.32,
            "sortino_ratio": 1.85,
            "max_drawdown": -0.182,
            "calmar_ratio": 0.62,
            "volatility": 0.213,
            "win_rate": 0.548,
            "profit_factor": 1.62,
            "backtest_start": "2024-01-01",
            "backtest_end": "2024-12-31",
            "backtest_days": 365,
            "n_trading_days": 243,
            "daily_var_95": -0.021,
        }
        mod = _load_plugin_module(
            "backtest_report_llm",
            os.path.join(REPORTS_ENGINE_DIR, "plugins", "backtest_report", "backtest_report_llm.py"),
        )
        html = mod.run_backtest_deep_analysis(m)
        assert "LLM_BACKTEST_ANALYSIS_PLACEHOLDER" not in html
        assert "llm-analysis-body" in html
        # 2026-10-19（Damon 授权）：AI 声明行移除，原「（agent 生成）」断言反转；
        # 时效行 llm-tag-meta 须在位。
        assert "llm-tag-meta" in html
        assert "结论仅供参考" not in html

    def test_truth_value_present(self, no_llm_key):
        m = {
            "annual_return": 0.182,
            "total_return": 0.205,
            "sharpe_ratio": 1.32,
            "sortino_ratio": 1.85,
            "max_drawdown": -0.182,
            "calmar_ratio": 0.62,
            "volatility": 0.213,
            "win_rate": 0.548,
            "profit_factor": 1.62,
            "backtest_start": "2024-01-01",
            "backtest_end": "2024-12-31",
            "backtest_days": 365,
            "n_trading_days": 243,
            "daily_var_95": -0.021,
        }
        mod = _load_plugin_module(
            "backtest_report_llm",
            os.path.join(REPORTS_ENGINE_DIR, "plugins", "backtest_report", "backtest_report_llm.py"),
        )
        html = mod.run_backtest_deep_analysis(m)
        # 真值数值需在输出中（防幻觉：引用真值快照）
        assert "18.20%" in html or "0.182" in html
        assert "1.32" in html  # 夏普真值

    def test_data_as_of_wired_from_backtest_end(self, metrics, no_llm_key):
        """backtest 落款须接真值 backtest_end（2026-08-31 接线）。

        背景：``data_as_of`` 此前**零生产方**——4 个插件构造 DeepAnalysisReport
        时均不传该字段，导致落款恒为缺省态。本用例锁死 backtest 的接线。

        取**区间末端** 2024-12-31 而非起点 2024-01-01：读者关心"这份解读
        基于截至哪天的行情"，末端才是数据截止时间点。

        判据打在渲染输出（行为断言）：若接线被摘除，末端日期消失、退回
        「数据日期未获取到」→ 转红。
        """
        mod = _load_plugin_module(
            "backtest_report_llm",
            os.path.join(REPORTS_ENGINE_DIR, "plugins", "backtest_report", "backtest_report_llm.py"),
        )
        html = mod.run_backtest_deep_analysis(metrics)

        assert "2024-12-31" in html, f"backtest 落款未接入 backtest_end 真值: {html[-400:]!r}"
        assert "数据日期未获取到" not in html, "backtest 有 backtest_end 真值却显示未获取——接线失效"

    def test_data_as_of_empty_when_backtest_end_missing(self, metrics, no_llm_key):
        """backtest_end 缺失时须显式声明未获取，**不得**拿生成时间顶替。

        硬红线守卫：禁止借生成时间冒充数据日期（2026-08-31 CEO 裁定）。
        该模式最容易在"报告恰好当天生成"时蒙混过关——本用例用**不同的**
        生成日与缺失日制造可区分场景，若有人误接 generated_at 即转红。
        """
        m = dict(metrics)
        m.pop("backtest_end", None)
        mod = _load_plugin_module(
            "backtest_report_llm",
            os.path.join(REPORTS_ENGINE_DIR, "plugins", "backtest_report", "backtest_report_llm.py"),
        )
        html = mod.run_backtest_deep_analysis(m)

        assert "数据日期未获取到" in html, f"backtest_end 缺失时未显式声明: {html[-400:]!r}"
        # 起点仍可能在别处渲染，但**不得**被当作数据日期呈现
        assert "2024-12-31" not in html, "缺失时不应出现区间末端日期"

    def test_fallback_score_in_range(self, no_llm_key):
        m = {
            "annual_return": 0.05,
            "total_return": 0.06,
            "sharpe_ratio": 0.6,
            "sortino_ratio": 0.8,
            "max_drawdown": -0.30,
            "calmar_ratio": 0.2,
            "volatility": 0.18,
            "win_rate": 0.50,
            "profit_factor": 1.1,
            "backtest_start": "2024-01-01",
            "backtest_end": "2024-12-31",
            "backtest_days": 365,
            "n_trading_days": 243,
            "daily_var_95": -0.02,
        }
        mod = _load_plugin_module(
            "backtest_report_llm",
            os.path.join(REPORTS_ENGINE_DIR, "plugins", "backtest_report", "backtest_report_llm.py"),
        )
        resp = mod.build_fallback_backtest({"_metrics": m})
        assert 0 <= resp["backtest_score"] <= 100

    def test_fallback_style_exposure_from_truth(self, no_llm_key):
        """风格暴露解读落地：真值快照含 factor_exposures/alpha_score 时引用真值。"""
        m = {
            "annual_return": 0.182,
            "total_return": 0.205,
            "sharpe_ratio": 1.32,
            "sortino_ratio": 1.85,
            "max_drawdown": -0.182,
            "calmar_ratio": 0.62,
            "volatility": 0.213,
            "win_rate": 0.548,
            "profit_factor": 1.62,
            "backtest_start": "2024-01-01",
            "backtest_end": "2024-12-31",
            "backtest_days": 365,
            "n_trading_days": 243,
            "daily_var_95": -0.021,
        }
        style_exposures = {"市值": -0.35, "动量": 0.28, "alpha_score": 0.031}
        mod = _load_plugin_module(
            "backtest_report_llm",
            os.path.join(REPORTS_ENGINE_DIR, "plugins", "backtest_report", "backtest_report_llm.py"),
        )
        resp = mod.build_fallback_backtest({"_metrics": m, "_style_exposures": style_exposures})
        se_text = resp["style_exposure_analysis"]
        assert "市值 -0.350" in se_text
        assert "alpha_score 为 +0.0310" in se_text
        assert "数据暂缺" not in se_text

    def test_fallback_style_missing_still_gap_note(self, no_llm_key):
        """风格暴露缺失 → 明确写「数据暂缺」而非编造。"""
        m = {
            "annual_return": 0.182,
            "total_return": 0.205,
            "sharpe_ratio": 1.32,
            "sortino_ratio": 1.85,
            "max_drawdown": -0.182,
            "calmar_ratio": 0.62,
            "volatility": 0.213,
            "win_rate": 0.548,
            "profit_factor": 1.62,
            "backtest_start": "2024-01-01",
            "backtest_end": "2024-12-31",
            "backtest_days": 365,
            "n_trading_days": 243,
            "daily_var_95": -0.021,
        }
        mod = _load_plugin_module(
            "backtest_report_llm",
            os.path.join(REPORTS_ENGINE_DIR, "plugins", "backtest_report", "backtest_report_llm.py"),
        )
        resp = mod.build_fallback_backtest({"_metrics": m})
        assert "数据暂缺" in resp["style_exposure_analysis"]

    def test_direction_missing_annual_not_misjudged_as_loss(self, no_llm_key):
        """年化收益缺失不得被误判为「亏损需复盘」（缺失 ≠ 亏损）。"""
        m = {
            "sharpe_ratio": 1.32,
            "max_drawdown": -0.182,
            "volatility": 0.213,
            "n_trading_days": 243,
        }
        mod = _load_plugin_module(
            "backtest_report_llm",
            os.path.join(REPORTS_ENGINE_DIR, "plugins", "backtest_report", "backtest_report_llm.py"),
        )
        assert mod._compute_direction(m) != "亏损需复盘"


# ───────────────────────── factor_analysis ─────────────────────────
class TestFactorDeepAnalysis:
    @pytest.fixture
    def metrics_list(self):
        return [
            {
                "factor": "momentum_20",
                "suggested_verdict": "ACCEPT",
                "ic_mean": 0.085,
                "ic_ir": 0.62,
                "long_short_sharpe": 1.9,
                "long_short_return": 0.42,
                "avg_turnover_top_quantile": 0.18,
            },
            {
                "factor": "value_ep",
                "suggested_verdict": "ACCEPT",
                "ic_mean": -0.041,
                "ic_ir": 0.38,
                "long_short_sharpe": 1.1,
                "long_short_return": 0.21,
                "avg_turnover_top_quantile": 0.22,
            },
            {
                "factor": "size_ln",
                "suggested_verdict": "REVIEW",
                "ic_mean": 0.012,
                "ic_ir": 0.15,
                "long_short_sharpe": 0.3,
                "long_short_return": 0.05,
                "avg_turnover_top_quantile": 0.55,
            },
        ]

    def test_fallback_replaces_placeholder(self, no_llm_key):
        ml = [
            {
                "factor": "momentum_20",
                "suggested_verdict": "ACCEPT",
                "ic_mean": 0.085,
                "ic_ir": 0.62,
                "long_short_sharpe": 1.9,
                "long_short_return": 0.42,
                "avg_turnover_top_quantile": 0.18,
            },
            {
                "factor": "value_ep",
                "suggested_verdict": "ACCEPT",
                "ic_mean": -0.041,
                "ic_ir": 0.38,
                "long_short_sharpe": 1.1,
                "long_short_return": 0.21,
                "avg_turnover_top_quantile": 0.22,
            },
        ]
        mod = _load_plugin_module(
            "factor_analysis_report_llm",
            os.path.join(REPORTS_ENGINE_DIR, "plugins", "factor_analysis_report", "factor_analysis_report_llm.py"),
        )
        html = mod.run_factor_analysis_deep_analysis(ml, 2, 0)
        assert "LLM_FACTOR_ANALYSIS_PLACEHOLDER" not in html
        assert "llm-analysis-body" in html
        # 2026-10-19（Damon 授权）：AI 声明行移除，原「（agent 生成）」断言反转；
        # 时效行 llm-tag-meta 须在位。
        assert "llm-tag-meta" in html
        assert "结论仅供参考" not in html

    def test_truth_value_present(self, no_llm_key):
        ml = [
            {
                "factor": "momentum_20",
                "suggested_verdict": "ACCEPT",
                "ic_mean": 0.085,
                "ic_ir": 0.62,
                "long_short_sharpe": 1.9,
                "long_short_return": 0.42,
                "avg_turnover_top_quantile": 0.18,
            },
        ]
        mod = _load_plugin_module(
            "factor_analysis_report_llm",
            os.path.join(REPORTS_ENGINE_DIR, "plugins", "factor_analysis_report", "factor_analysis_report_llm.py"),
        )
        html = mod.run_factor_analysis_deep_analysis(ml, 1, 0)
        assert "0.0850" in html or "0.085" in html  # ic_mean 真值

    def test_missing_metrics_minimal_interpretation(self, no_llm_key):
        mod = _load_plugin_module(
            "factor_analysis_report_llm",
            os.path.join(REPORTS_ENGINE_DIR, "plugins", "factor_analysis_report", "factor_analysis_report_llm.py"),
        )
        resp = mod.build_fallback_factor_analysis({})
        assert "数据暂缺" in resp["overall_assessment"]
        html = mod.render_factor_analysis_analysis(resp, [], 0, 0)
        assert "数据暂缺" in html

    def test_fallback_score_in_range(self, no_llm_key):
        ml = [
            {
                "factor": "momentum_20",
                "suggested_verdict": "ACCEPT",
                "ic_mean": 0.085,
                "ic_ir": 0.62,
                "long_short_sharpe": 1.9,
                "long_short_return": 0.42,
                "avg_turnover_top_quantile": 0.18,
            },
        ]
        mod = _load_plugin_module(
            "factor_analysis_report_llm",
            os.path.join(REPORTS_ENGINE_DIR, "plugins", "factor_analysis_report", "factor_analysis_report_llm.py"),
        )
        resp = mod.build_fallback_factor_analysis({"_metrics_list": ml, "_accept_count": 1, "_review_count": 0})
        assert 0 <= resp["factor_score"] <= 100


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
