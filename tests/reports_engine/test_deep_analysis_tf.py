"""深度解读归因式 — technical / fundamental 渲染测试（REQ-2026-08-14 方案 A）。

覆盖 scripts/deep_analysis.py（render_technical_analysis / render_fundamental_analysis /
build_fallback_*）与 scripts/llm_analyst.py（render_html / response_schema）：
- 无评分/趋势/置信度 badge（llm-analysis-header 移除）；
- llm-analysis-body 内 h4 分段一句话结论（3-6 段）；
- 真值约束：fallback 渲染引用真值数值（防幻觉）；
- inject_deep_analysis 聚合注入链路输出归因式（占位符替换后无 badge）。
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


@pytest.fixture
def no_llm_key(monkeypatch):
    """确保 LLM 不可用 → 走规则兜底。"""
    monkeypatch.setenv("QUANT_LLM_API_KEY", "")


_TECH_PROMPT = (
    "MA5=310.35 MA10=305.20 MA20=300.10 MA60=280.00 current_price=312.00 "
    "DIF=0.997 DEA=0.500 K=60.00 D=55.00 J=70.00 上轨=320.00 下轨=280.00 中轨=300.00"
)

_FUND_PROMPT = "ROE=18.50 资产负债率=55.20 流动比率=1.80 PE=22.00 PB=4.20"


class TestTechnicalAttributionRender:
    def _da(self):
        _load_scripts_pkg()
        from scripts import deep_analysis

        return deep_analysis

    def test_technical_render_no_badge(self, no_llm_key):
        """技术面渲染：无评分/趋势/置信度 badge、无【】三段式、h4 分段在场。"""
        da = self._da()
        resp = da.build_fallback_technical({"user_prompt": _TECH_PROMPT})
        html = da.render_technical_analysis(resp)
        assert 'class="llm-badge' not in html
        assert "llm-analysis-header" not in html
        assert "技术评分" not in html
        assert "置信度：" not in html
        assert "【信号】" not in html
        assert html.count("<h4>") >= 6

    def test_technical_render_truth_values(self, no_llm_key):
        """真值约束：fallback 渲染引用均线/MACD 真值数值。"""
        da = self._da()
        resp = da.build_fallback_technical({"user_prompt": _TECH_PROMPT})
        html = da.render_technical_analysis(resp)
        assert "310.35" in html  # MA5 真值
        assert "305.20" in html  # MA10 真值
        assert "280.00" in html  # MA60 真值
        assert "DIF=1.00" in html  # DIF 真值（fallback 2 位小数格式化）


class TestFundamentalAttributionRender:
    def _da(self):
        _load_scripts_pkg()
        from scripts import deep_analysis

        return deep_analysis

    def test_fundamental_render_no_badge(self, no_llm_key):
        """基本面渲染：无评分/估值/评级 badge、无【】三段式、h4 分段在场。"""
        da = self._da()
        resp = da.build_fallback_fundamental({"user_prompt": _FUND_PROMPT})
        html = da.render_fundamental_analysis(resp)
        assert 'class="llm-badge' not in html
        assert "llm-analysis-header" not in html
        assert "基本面评分" not in html
        assert "估值：" not in html
        assert "【信号】" not in html
        assert html.count("<h4>") >= 5

    def test_fundamental_render_truth_values(self, no_llm_key):
        """真值约束：fallback 渲染引用 ROE/PE/负债率真值数值。"""
        da = self._da()
        resp = da.build_fallback_fundamental({"user_prompt": _FUND_PROMPT})
        html = da.render_fundamental_analysis(resp)
        assert "18.50" in html  # ROE 真值
        assert "22.0" in html  # PE 真值
        assert "55.20" in html  # 资产负债率真值


class TestFallbackMissingFields:
    """缺失字段防幻觉：数据缺失 → 「数据暂缺」，禁止 0 值冒充误导结论。"""

    def _da(self):
        _load_scripts_pkg()
        from scripts import deep_analysis

        return deep_analysis

    def test_technical_missing_fields_no_zero_impostor(self, no_llm_key):
        """technical 全字段缺失：不渲染 MA5=0.00/MA20(0.00)/布林上轨(0.00) 类误导。"""
        da = self._da()
        resp = da.build_fallback_technical({"user_prompt": ""})
        html = da.render_technical_analysis(resp)
        assert "MA5=0.00" not in html
        assert "MA10=0.00" not in html
        assert "MA20(0.00)" not in html
        assert "MA60(0.00)" not in html
        assert "布林上轨(0.00)" not in html
        assert "DIF=0.00" not in html
        assert "KDJ中性区域（K=0.0" not in html
        assert "数据暂缺" in html
        assert "当前技术面数据暂缺" in resp["overall_assessment"]
        assert "短期均线数据暂缺" in resp["trend_analysis"]
        assert "MACD数据暂缺" in resp["indicator_analysis"]
        assert "KDJ数据暂缺" in resp["indicator_analysis"]
        assert "近5日龙虎榜数据暂缺" in resp["dragon_tiger_analysis"]

    def test_technical_partial_missing_fields(self, no_llm_key):
        """technical 部分字段缺失：仅缺失项输出数据暂缺，不渲染 0.00。"""
        da = self._da()
        resp = da.build_fallback_technical({"user_prompt": "MA5=310.35 MA10=305.20 MA20=300.10"})
        html = da.render_technical_analysis(resp)
        assert "MA5=310.35" in html  # 在场真值保留
        assert "MA5=310.35" in resp["trend_analysis"]
        assert "MA60数据暂缺" in resp["trend_analysis"]
        assert "MA60(0.00)" not in html
        assert "布林带数据暂缺" in html
        assert "MA5=0.00" not in html

    def test_fundamental_missing_fields_no_zero_impostor(self, no_llm_key):
        """fundamental 全字段缺失：不渲染 ROE=0.00%/资产负债率0.00% 类误导，不评级。"""
        da = self._da()
        resp = da.build_fallback_fundamental({"user_prompt": ""})
        html = da.render_fundamental_analysis(resp)
        assert "ROE(TTM)为0.00%" not in html
        assert "资产负债率0.00%" not in html
        assert "流动比率0.00" not in html
        assert "减持评级" not in html
        assert "卖出评级" not in html
        assert "买入评级" not in html
        assert resp["investment_rating"] == "数据暂缺"
        assert resp["valuation_level"] == "数据暂缺"
        assert "核心财务数据暂缺" in resp["overall_assessment"]
        assert "ROE(TTM)数据暂缺" in resp["profitability_analysis"]
        assert "估值数据暂缺" in resp["valuation_analysis"]

    def test_fundamental_partial_missing_fields(self, no_llm_key):
        """fundamental 部分字段缺失：在场真值正常输出，缺失项数据暂缺。"""
        da = self._da()
        resp = da.build_fallback_fundamental({"user_prompt": "ROE=18.50 PE=22.00"})
        html = da.render_fundamental_analysis(resp)
        assert "18.50" in html  # ROE 真值在场
        assert "22.0" in html  # PE 真值在场
        assert "ROE(TTM)为18.50%" in html
        assert "资产负债率数据暂缺" in resp["financial_statement_analysis"]
        assert "流动比率数据暂缺" in resp["financial_statement_analysis"]
        assert "资产负债率0.00%" not in html
        assert "流动比率0.00" not in html


class TestInjectDeepAnalysisAttribution:
    """引擎聚合注入链路（inject_deep_analysis）输出归因式。"""

    def test_inject_replaces_placeholder_no_badge(self, no_llm_key, tmp_path):
        """LLM 失败 → fallback → 注入后占位符被替换且输出无 badge。"""
        _load_scripts_pkg()
        from scripts import deep_analysis

        html_path = os.path.join(str(tmp_path), "report.html")
        with open(html_path, "w", encoding="utf-8") as f:
            f.write(
                '<div class="section llm-section" id="deep_analysis">'
                "<h2>深度解读</h2>"
                "<!--LLM_TECHNICAL_ANALYSIS_PLACEHOLDER-->"
                "<!--LLM_FUNDAMENTAL_ANALYSIS_PLACEHOLDER-->"
                "</div>"
            )
        prompts = {
            "technical": {"user_prompt": _TECH_PROMPT},
            "fundamental": {"user_prompt": _FUND_PROMPT},
        }
        deep_analysis.inject_deep_analysis([html_path], {}, prompts)
        with open(html_path, encoding="utf-8") as f:
            html = f.read()
        assert "<!--LLM_TECHNICAL_ANALYSIS_PLACEHOLDER-->" not in html
        assert "<!--LLM_FUNDAMENTAL_ANALYSIS_PLACEHOLDER-->" not in html
        assert 'class="llm-badge' not in html
        assert "【信号】" not in html
        assert html.count("<h4>") >= 11  # 技术 7 段 + 基本面 6 段
        assert "310.35" in html  # 技术真值
        assert "18.50" in html  # 基本面真值


class TestLlMAnalystAttribution:
    """llm_analyst.py：render_html 无 badge + response_schema 一句话结论说明。"""

    def _la(self):
        _load_scripts_pkg()
        from scripts import llm_analyst

        return llm_analyst

    def test_technical_report_render_html_no_badge(self):
        la = self._la()
        r = la.TechnicalAnalysisReport(
            trend_direction="看涨",
            trend_confidence="中",
            technical_score=70,
            overall_assessment="o",
            trend_analysis="t",
            indicator_analysis="i",
            key_levels="k",
            risk_signals="r",
            short_term_outlook="s",
        )
        html = r.render_html()
        assert 'class="llm-badge' not in html
        assert "技术评分" not in html
        assert "趋势：" not in html
        assert "<h4>总体评价</h4>" in html

    def test_fundamental_report_render_html_no_badge(self):
        la = self._la()
        r = la.FundamentalAnalysisReport(
            valuation_level="合理",
            fundamental_score=65,
            investment_rating="增持",
            overall_assessment="o",
            valuation_analysis="v",
            profitability_analysis="p",
            growth_analysis="g",
            risk_factors="r",
        )
        html = r.render_html()
        assert 'class="llm-badge' not in html
        assert "基本面评分" not in html
        assert "估值：" not in html
        assert "<h4>总体评价</h4>" in html

    def test_response_schema_one_sentence_style(self):
        """response_schema 字段描述为「一句话结论」风格（归因式对齐）。"""
        la = self._la()
        assert "一句话结论" in la.TECHNICAL_REPORT_SCHEMA["fields"]["trend_analysis"]["description"]
        assert "一句话结论" in la.TECHNICAL_REPORT_SCHEMA["fields"]["indicator_analysis"]["description"]
        assert "一句话结论" in la.FUNDAMENTAL_REPORT_SCHEMA["fields"]["valuation_analysis"]["description"]
        assert "一句话结论" in la.FUNDAMENTAL_REPORT_SCHEMA["fields"]["profitability_analysis"]["description"]

    def test_build_system_prompt_one_sentence_rule(self):
        """系统提示词含「一句话结论」输出要求（不使用【】标签）。"""
        la = self._la()
        ctx = {
            "stock_code": "600000.SH",
            "stock_name": "x",
            "current_price": 10.0,
            "data_date": "2024-01-01",
            "technical_indicators": {},
            "multi_timeframe": {},
            "pattern_results": {},
            "support_resistance": {},
            "capital_flow": {},
            "dragon_tiger": {},
            "limit_analysis": {},
        }
        p = la.TechnicalAnalyst().prepare(ctx)
        assert "一句话结论" in p["system_prompt"]
        assert "【信号】【依据】【动作】标签" in p["system_prompt"]  # 禁令说明在场
        p2 = la.FundamentalsAnalyst().prepare(ctx)
        assert "一句话结论" in p2["system_prompt"]
        assert "【信号】【依据】【动作】标签" in p2["system_prompt"]


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
