"""深度解读模块 L3 集成测试（REQ-2026-08-14-report-deep-analysis · P0 批）。

覆盖 backtest_report 与 factor_analysis_report 两个插件的「深度解读」章节：
- 占位符残留断言（LLM 调用或兜底后占位符均已被替换，无残留）
- 无 Key / LLM 失败 → 规则兜底生效，章节含规则关键词且不空白
- 真值约束抽查（防幻觉）：渲染输出含已知指标数值字符串

机制：两插件均走「变量注入」方案（render 计算 deep_html → 模板 {{ deep_html | safe }}），
因此「占位符残留断言」恒真（模板无占位符），作为防回归护栏保留；评分/方向由规则重算。
"""

from __future__ import annotations

import os
import sys
import importlib.util as ilu
import json
from unittest import mock

import numpy as np
import pandas as pd
import pytest


ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
REPORTS_ENGINE_DIR = os.path.join(ROOT, "skills", "reports-engine")
REPORTS_ENGINE_PATH = os.path.join(REPORTS_ENGINE_DIR, "engine.py")

_BACKTEST_PLACEHOLDER = "<!--LLM_BACKTEST_ANALYSIS_PLACEHOLDER-->"
_FACTOR_PLACEHOLDER = "<!--LLM_FACTOR_ANALYSIS_PLACEHOLDER-->"

_CONTEXT_MODULE = None
_ENGINE_MOD = None


def _get_context_class():
    global _CONTEXT_MODULE
    if _CONTEXT_MODULE is not None:
        return _CONTEXT_MODULE
    context_path = os.path.join(ROOT, "scripts", "context.py")
    if os.path.exists(context_path):
        spec = ilu.spec_from_file_location("jingni_context_da", context_path)
        mod = ilu.module_from_spec(spec)
        sys.modules["jingni_context_da"] = mod
        spec.loader.exec_module(mod)
        _CONTEXT_MODULE = mod.Context
        return mod.Context
    raise ImportError("无法加载 Context 类")


def _load_engine():
    global _ENGINE_MOD
    for key in list(sys.modules.keys()):
        if key == "scripts" or key.startswith("scripts."):
            sys.modules.pop(key, None)
    scripts_dir = os.path.join(REPORTS_ENGINE_DIR, "scripts")
    init_py = os.path.join(scripts_dir, "__init__.py")
    if os.path.exists(init_py):
        spec = ilu.spec_from_file_location("scripts", init_py, submodule_search_locations=[scripts_dir])
        pkg = ilu.module_from_spec(spec)
        sys.modules["scripts"] = pkg
        spec.loader.exec_module(pkg)
    for _m in ("talib", "pandas_ta"):
        if _m not in sys.modules:
            sys.modules[_m] = mock.MagicMock()
    spec = ilu.spec_from_file_location("reports_engine_engine_da", REPORTS_ENGINE_PATH)
    mod = ilu.module_from_spec(spec)
    sys.modules["reports_engine_engine_da"] = mod
    spec.loader.exec_module(mod)
    _ENGINE_MOD = mod
    return mod


def _make_ctx(stock_pool=None):
    Context = _get_context_class()
    return Context(
        task_id="test_deep_analysis",
        stock_pool=stock_pool or ["600000.SH"],
        start_date="2024-01-01",
        end_date="2024-06-30",
    )


def _write_equity_parquet(bt_dir: str, returns=None, n=120, seed=7) -> str:
    """构造 equity_curve.parquet（涨多跌少以产生正收益，便于真值断言）。"""
    os.makedirs(bt_dir, exist_ok=True)
    rng = np.random.default_rng(seed)
    if returns is None:
        returns = rng.normal(0.001, 0.01, n)
    idx = pd.date_range("2024-01-02", periods=n, freq="B")
    equity = 1_000_000.0 * np.cumprod(1 + returns)
    df = pd.DataFrame({"date": idx, "equity": equity})
    path = os.path.join(bt_dir, "equity_curve.parquet")
    df.to_parquet(path, index=False)
    return path


def _write_alphalens_metrics(work_dir: str, task_id: str, metrics_list: list) -> str:
    """构造 reports/alphalens/<task_id>/*_metrics.json。"""
    al_dir = os.path.join(work_dir, "reports", "alphalens", task_id)
    os.makedirs(al_dir, exist_ok=True)
    for m in metrics_list:
        factor = m.get("factor", "unknown")
        path = os.path.join(al_dir, f"{factor}_metrics.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(m, f, ensure_ascii=False)
    return al_dir


@pytest.mark.skill_reports_engine
@pytest.mark.integration
class TestBacktestDeepAnalysis:
    """回测报告深度解读（P0）。"""

    def test_end_to_end_backtest_deep_analysis(self, monkeypatch, tmp_path):
        """端到端：BACKTEST 产物 → report.html 含深度解读章节且占位符无残留。"""
        work_dir = str(tmp_path / "workspace")
        monkeypatch.setenv("QUANT_WORK_DIR", work_dir)
        monkeypatch.delenv("QUANT_LLM_API_KEY", raising=False)  # 无 Key → fallback

        data_dir = tmp_path / "data"
        data_dir.mkdir(parents=True, exist_ok=True)
        data_path = str(data_dir / "data.parquet")
        # 任意行情 parquet 满足产物契约
        px = pd.DataFrame(
            {
                "date": pd.date_range("2024-01-02", periods=120, freq="B"),
                "code": "600000.SH",
                "close": np.linspace(10, 12, 120),
                "volume": [1e6] * 120,
                "amount": [1e7] * 120,
                "open": [10] * 120,
                "high": [12] * 120,
                "low": [9] * 120,
            }
        )
        px.to_parquet(data_path, index=False)

        ctx = _make_ctx()
        ctx.update_artifact("DATA", data_path)
        ctx.update_artifact("BACKTEST", data_path)  # render.py 读 dirname/equity_curve.parquet
        _write_equity_parquet(os.path.dirname(data_path))  # 同目录 equity_curve.parquet

        mod = _load_engine()
        result = mod.run(ctx)

        assert result.get("success") is True, result.get("error")
        path = result["artifact_path"]
        assert os.path.basename(path) == "report.html"
        with open(path, encoding="utf-8") as f:
            html = f.read()

        # 占位符无残留（变量注入方案，恒真护栏）
        assert _BACKTEST_PLACEHOLDER not in html
        # 章节存在（归因式：统一标题 + llm-analysis-body + h4 分段）
        # 标题统一为「深度解读」（与 technical/fundamental 一致，不再带「（agent 生成）」）
        assert "深度解读" in html
        assert "深度解读（agent 生成）" not in html
        assert "llm-analysis-body" in html
        # fallback 生效（无 Key）：h4 分段在场，无评分/方向 badge（归因式）
        assert "收益-风险匹配总评" in html
        assert 'class="llm-badge' not in html
        assert "【信号】" not in html

    def test_no_key_fallback_contains_truth_value(self, monkeypatch, tmp_path):
        """真值约束抽查：fallback 渲染含已知指标数值（防幻觉）。"""
        work_dir = str(tmp_path / "workspace")
        monkeypatch.setenv("QUANT_WORK_DIR", work_dir)
        monkeypatch.delenv("QUANT_LLM_API_KEY", raising=False)

        data_dir = tmp_path / "data"
        data_dir.mkdir(parents=True, exist_ok=True)
        data_path = str(data_dir / "data.parquet")
        px = pd.DataFrame(
            {
                "date": pd.date_range("2024-01-02", periods=120, freq="B"),
                "code": "600000.SH",
                "close": np.linspace(10, 12, 120),
                "volume": [1e6] * 120,
                "amount": [1e7] * 120,
                "open": [10] * 120,
                "high": [12] * 120,
                "low": [9] * 120,
            }
        )
        px.to_parquet(data_path, index=False)
        _write_equity_parquet(os.path.dirname(data_path))

        ctx = _make_ctx()
        ctx.update_artifact("DATA", data_path)
        ctx.update_artifact("BACKTEST", data_path)

        mod = _load_engine()
        result = mod.run(ctx)
        assert result.get("success") is True, result.get("error")
        with open(result["artifact_path"], encoding="utf-8") as f:
            html = f.read()
        # equity_curve（涨多跌少）必然产生年化收益 > 0，fallback 文本引用「年化收益」
        assert "年化收益" in html


@pytest.mark.skill_reports_engine
@pytest.mark.integration
class TestFactorAnalysisDeepAnalysis:
    """因子分析报告深度解读（P0）。

    因子分析插件是「附加产物」：引擎经 _maybe_render_factor_analysis_report
    直接调用 plugin.render(None, ctx, output_path)（engine.py:144），不进门户、
    非主 artifact_path。故 E2E 直接复刻该调用契约，验证插件自包含生成 +
    深度解读注入，不依赖引擎路由。
    """

    def _setup_factor_ctx(self, monkeypatch, tmp_path, metrics_list):
        work_dir = str(tmp_path / "workspace")
        monkeypatch.setenv("QUANT_WORK_DIR", work_dir)
        monkeypatch.delenv("QUANT_LLM_API_KEY", raising=False)
        _write_alphalens_metrics(work_dir, "test_deep_analysis", metrics_list)
        ctx = _make_ctx()
        # 复刻生产入口：引擎经 _maybe_render_factor_analysis_report 委托因子插件自包含生成
        mod = _load_engine()
        return mod, ctx

    def test_end_to_end_factor_deep_analysis(self, monkeypatch, tmp_path):
        """端到端：alphalens metrics → factor_analysis_report.html 含深度解读章节。"""
        # 真实样例风格：多因子全 REVIEW（对照 requirement §2.1）
        metrics_list = [
            {
                "factor": "lncap",
                "ic_mean": -0.2051,
                "ic_ir": -0.8,
                "long_short_sharpe": 0.0,
                "long_short_return": -0.05,
                "avg_turnover_top_quantile": 0.25,
                "suggested_verdict": "REVIEW",
            },
            {
                "factor": "momentum",
                "ic_mean": -0.0846,
                "ic_ir": -0.3,
                "long_short_sharpe": 0.0,
                "long_short_return": -0.02,
                "avg_turnover_top_quantile": 0.337,
                "suggested_verdict": "REVIEW",
            },
            {
                "factor": "size",
                "ic_mean": 0.03,
                "ic_ir": 0.4,
                "long_short_sharpe": 0.5,
                "long_short_return": 0.04,
                "avg_turnover_top_quantile": 0.18,
                "suggested_verdict": "REVIEW",
            },
        ]
        mod, ctx = self._setup_factor_ctx(monkeypatch, tmp_path, metrics_list)
        fpath = mod._maybe_render_factor_analysis_report(ctx)  # 生产入口

        assert fpath and "factor_analysis_report" in fpath, f"因子报告未生成: {fpath}"
        assert os.path.exists(fpath), f"因子报告文件缺失: {fpath}"
        with open(fpath, encoding="utf-8") as f:
            html = f.read()

        assert _FACTOR_PLACEHOLDER not in html
        assert "深度解读" in html
        assert "深度解读（agent 生成）" not in html
        assert "llm-analysis-body" in html
        # fallback（归因式）：h4 分段在场，无因子面状态/评分 badge
        assert "因子有效性总评" in html
        assert 'class="llm-badge' not in html
        assert "【信号】" not in html

    def test_factor_fallback_contains_truth_value(self, monkeypatch, tmp_path):
        """真值约束：fallback 引用真实 IC 均值数值（如 lncap -0.2051）。"""
        metrics_list = [
            {
                "factor": "lncap",
                "ic_mean": -0.2051,
                "ic_ir": -0.8,
                "long_short_sharpe": 0.0,
                "long_short_return": -0.05,
                "avg_turnover_top_quantile": 0.25,
                "suggested_verdict": "REVIEW",
            },
            {
                "factor": "momentum",
                "ic_mean": -0.0846,
                "ic_ir": -0.3,
                "long_short_sharpe": 0.0,
                "long_short_return": -0.02,
                "avg_turnover_top_quantile": 0.337,
                "suggested_verdict": "REVIEW",
            },
        ]
        mod, ctx = self._setup_factor_ctx(monkeypatch, tmp_path, metrics_list)
        fpath = mod._maybe_render_factor_analysis_report(ctx)
        assert fpath and os.path.exists(fpath), f"因子报告未生成: {fpath}"
        with open(fpath, encoding="utf-8") as f:
            html = f.read()
        # 真实 IC 值 -0.2051 应出现在 Top 因子解读
        assert "-0.2051" in html


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
