"""深度解读模块 L3 集成测试 — P1+P2 批（execution / portfolio）。

覆盖 execution_report 与 portfolio_report 两个插件的「深度解读」章节：
- 占位符残留断言（变量注入后占位符被替换，无残留）作为防回归护栏；
- 无 Key / LLM 失败 → 规则兜底生效，章节含规则关键词且不空白；
- 真值约束抽查（防幻觉）：渲染输出含已知指标数值字符串；
- portfolio 数据缺口感知：缺核心高级章节时 no_score（不猜分）+ 数据缺口说明。

机制：两插件均经「插件 render(data, ctx, output_path)」自包含生成（生产契约，
引擎 _run_plugin_enhanced 即如此调用），深度解读在 render 内部注入。
"""

from __future__ import annotations

import os
import sys
import json
import importlib.util as ilu
from unittest import mock

import pytest


ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
REPORTS_ENGINE_DIR = os.path.join(ROOT, "skills", "reports-engine")
REPORTS_ENGINE_PATH = os.path.join(REPORTS_ENGINE_DIR, "engine.py")

_EXEC_PLACEHOLDER = "<!--LLM_EXECUTION_ANALYSIS_PLACEHOLDER-->"
_PORTFOLIO_PLACEHOLDER = "<!--LLM_PORTFOLIO_ANALYSIS_PLACEHOLDER-->"

_CONTEXT_MODULE = None
_ENGINE_MOD = None


def _get_context_class():
    global _CONTEXT_MODULE
    if _CONTEXT_MODULE is not None:
        return _CONTEXT_MODULE
    context_path = os.path.join(ROOT, "scripts", "context.py")
    if os.path.exists(context_path):
        spec = ilu.spec_from_file_location("jingni_context_da2", context_path)
        mod = ilu.module_from_spec(spec)
        sys.modules["jingni_context_da2"] = mod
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
    spec = ilu.spec_from_file_location("reports_engine_engine_da2", REPORTS_ENGINE_PATH)
    mod = ilu.module_from_spec(spec)
    sys.modules["reports_engine_engine_da2"] = mod
    spec.loader.exec_module(mod)
    _ENGINE_MOD = mod
    return mod


def _make_ctx(task_id="test_deep_p1p2", stock_pool=None):
    Context = _get_context_class()
    return Context(
        task_id=task_id,
        stock_pool=stock_pool or ["600000.SH"],
        start_date="2024-01-01",
        end_date="2024-06-30",
    )


def _write_trade_log(path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    recs = [
        {
            "timestamp": "2024-03-01T09:31:00",
            "order_id": "o1",
            "code": "600000.SH",
            "side": "BUY",
            "volume": 1000,
            "price": 10.0,
            "status": "FILLED",
        },
        {
            "timestamp": "2024-03-01T09:35:00",
            "order_id": "o2",
            "code": "600519.SH",
            "side": "SELL",
            "volume": 200,
            "price": 1800.0,
            "status": "FILLED",
        },
        {
            "timestamp": "2024-03-01T10:00:00",
            "order_id": "o3",
            "code": "000001.SZ",
            "side": "BUY",
            "volume": 500,
            "price": 15.0,
            "status": "REJECTED",
        },
    ]
    with open(path, "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _write_ledger(path: str):
    """生产契约：paper ledger 记录使用 `shares`（非 `volume`）。

    execution_report_llm 从 ledger 读取 shares 派生滑点/成本 bps
    （execution_report.py:671 `_r.get("shares", 0)`），故 fixture 必须对齐
    生产字段名，否则滑点/成本真值路径被静默跳过（shares=0）。
    slippage_cost/commission/stamp_tax 取值使真值可断言：
      - 两笔 slip_rate 均为 10.0 bps → 中位数 10.0
      - cost_bps = (commission+stamp_tax+slippage)/amount_sum*10000 = 21.7 bps
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    recs = [
        {
            "timestamp": "2024-03-01T09:31:00",
            "code": "600000.SH",
            "side": "BUY",
            "shares": 1000,
            "price": 10.0,
            "amount": 10000.0,
            "commission": 2.0,
            "stamp_tax": 0.0,
            "slippage_cost": 10.0,
        },
        {
            "timestamp": "2024-03-01T09:35:00",
            "code": "600519.SH",
            "side": "SELL",
            "shares": 200,
            "price": 1800.0,
            "amount": 360000.0,
            "commission": 72.0,
            "stamp_tax": 360.0,
            "slippage_cost": 360.0,
        },
    ]
    with open(path, "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _write_portfolio_weights(path: str, weights: dict):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(weights, f, ensure_ascii=False)


@pytest.mark.skill_reports_engine
@pytest.mark.integration
class TestExecutionDeepAnalysis:
    """执行监控报告深度解读（P1）。"""

    def _setup(self, monkeypatch, tmp_path, *, any_triggered=False):
        work_dir = str(tmp_path / "workspace")
        monkeypatch.setenv("QUANT_WORK_DIR", work_dir)
        monkeypatch.delenv("QUANT_LLM_API_KEY", raising=False)  # 无 Key → fallback

        exec_dir = os.path.join(work_dir, "exec")
        _write_trade_log(os.path.join(exec_dir, "trade_log.jsonl"))
        _write_ledger(os.path.join(exec_dir, "ledger.jsonl"))

        getattr(self, "_ctx_meta", None)
        ctx = _make_ctx()
        # EXECUTION 产物指向 exec 目录（render.py: execution_dir = dirname(artifact)
        # if isfile(artifact) else artifact）。指向真实存在的目录 → ledger_path/trade_log
        # 正确解析为 exec_dir/ledger.jsonl、exec_dir/trade_log.jsonl（生产契约对齐）。
        # 此前指向不存在的 dummy.json 导致 isfile=False → ledger_path 错位为
        # dummy.json/ledger.jsonl，滑点/成本真值路径被静默跳过。
        ctx.update_artifact("EXECUTION", exec_dir)
        ctx.metadata["EXECUTION"] = {
            "mode": "paper",
            "backend_available": False,
            "account_snapshot": {
                "nav": 1_020_000.0,
                "available_cash": 300_000.0,
                "start_of_day_nav": 1_000_000.0,
                "positions": {
                    "600000.SH": {"volume": 1000, "available_volume": 1000, "avg_cost": 10.0},
                    "600519.SH": {"volume": 200, "available_volume": 200, "avg_cost": 1800.0},
                },
            },
            "orders_executed": 2,
            "orders_failed": 1,
        }
        ctx.metadata["portfolio_metadata"] = {
            "stop_signals": {
                "any_triggered": any_triggered,
                "portfolio_stop": {
                    "triggered": any_triggered,
                    "daily_return": -0.03 if any_triggered else 0.0,
                    "threshold": 0.02,
                    "reason": "日亏损超阈值" if any_triggered else "",
                },
                "individual_stops": {"600000.SH": any_triggered},
            }
        }
        mod = _load_engine()
        mod._ensure_plugins_loaded()
        from plugins.registry import get as _plugin_get

        plugin = _plugin_get("execution_report")
        assert plugin is not None and plugin.render is not None, "execution_report 插件未注册"
        out_dir = mod._resolve_report_output_dir(ctx)
        os.makedirs(out_dir, exist_ok=True)
        output_path = os.path.join(out_dir, "execution_report.html")
        return plugin, ctx, output_path

    def test_end_to_end_execution_deep_analysis(self, monkeypatch, tmp_path):
        """端到端：EXECUTION 产物 → execution_report.html 含深度解读章节且占位符无残留。"""
        plugin, ctx, output_path = self._setup(monkeypatch, tmp_path)
        plugin.render(None, ctx, output_path)
        assert os.path.exists(output_path), f"执行监控报告未生成: {output_path}"
        with open(output_path, encoding="utf-8") as f:
            html = f.read()
        assert _EXEC_PLACEHOLDER not in html
        # 标题统一为「深度解读」（与 technical/fundamental 一致，不再带「（agent 生成）」）
        assert "深度解读" in html
        assert "深度解读（agent 生成）" not in html
        assert "llm-analysis-body" in html
        # fallback（归因式）：h4 分段在场，无评分/状态 badge
        assert "执行质量总评" in html
        assert 'class="llm-badge' not in html
        assert "【信号】" not in html

    def test_execution_fallback_contains_truth_value(self, monkeypatch, tmp_path):
        """真值约束：fallback 引用真实成交率（2/3≈66.67%）。"""
        plugin, ctx, output_path = self._setup(monkeypatch, tmp_path)
        plugin.render(None, ctx, output_path)
        with open(output_path, encoding="utf-8") as f:
            html = f.read()
        # 成交率 2/3 = 66.67%
        assert "66.67%" in html

    def test_execution_slippage_cost_truth_value(self, monkeypatch, tmp_path):
        """真值约束：ledger shares 对齐后，滑点/成本 bps 进入深度解读（非静默跳过）。

        fixture 取值（见 _write_ledger）：
          - 两笔 slip_rate 均 = slippage_cost/(price*shares)*10000 = 10.0 bps
            → 中位数 10.0，渲染 `滑点 bps（成交记录中位数）: 10.0`
          - cost_bps = (commission+stamp_tax+slippage)/amount_sum*10000
            = (2+0+10 + 72+360+360)/370000*10000 = 21.7 bps
        """
        plugin, ctx, output_path = self._setup(monkeypatch, tmp_path)
        plugin.render(None, ctx, output_path)
        with open(output_path, encoding="utf-8") as f:
            html = f.read()
        # 滑点中位数真值（确定性）：render 输出格式 `滑点（成交记录中位数）10.0 bps`
        assert "滑点（成交记录中位数）10.0 bps" in html
        # 成本占比真值（确定性，保留 1 位）：`成本占比（佣金+印花税+滑点）21.7 bps`
        assert "成本占比（佣金+印花税+滑点）21.7 bps" in html
        # 滑点/成本明细未退化为「数据暂缺」占位（证明 shares 字段已生效且 ledger 已加载）
        assert "滑点与成本明细数据暂缺" not in html

    def test_execution_stop_triggered_direction(self, monkeypatch, tmp_path):
        """止损触发 → 方向词「超限」迁移进总体评价句（badge 移除后风险信号不丢失）。"""
        plugin, ctx, output_path = self._setup(monkeypatch, tmp_path, any_triggered=True)
        plugin.render(None, ctx, output_path)
        with open(output_path, encoding="utf-8") as f:
            html = f.read()
        assert "超限" in html
        assert 'class="llm-badge' not in html


@pytest.mark.skill_reports_engine
@pytest.mark.integration
class TestPortfolioDeepAnalysis:
    """组合优化报告深度解读（P2，含数据缺口感知）。"""

    def _setup(self, monkeypatch, tmp_path, *, with_weights_file=True, missing_core=False):
        work_dir = str(tmp_path / "workspace")
        monkeypatch.setenv("QUANT_WORK_DIR", work_dir)
        monkeypatch.delenv("QUANT_LLM_API_KEY", raising=False)  # 无 Key → fallback

        pf_dir = os.path.join(work_dir, "portfolio")
        weights = {"600000.SH": 0.30, "600519.SH": 0.25, "000001.SZ": 0.45}
        artifact_path = os.path.join(pf_dir, "portfolio_weights.json")
        if with_weights_file:
            _write_portfolio_weights(artifact_path, weights)

        ctx = _make_ctx()
        ctx.update_artifact("PORTFOLIO", artifact_path)
        # 生产契约结构（对齐 portfolio-risk-engine/engine.py:622-629）：
        # constraint_check = dict of bool；stop_signals = {any_triggered,
        # portfolio_stop{triggered,daily_return,threshold,reason},
        # individual_stops{code: bool}}。
        ctx.metadata["portfolio_metadata"] = {
            "optimization_method": "mean_variance",
            "num_assets": 3,
            "metrics": {
                "expected_return": 0.12,
                "volatility": 0.18,
                "sharpe_ratio": 1.1,
                "actual_turnover": 0.08,
            },
            "var_cvar": {"VaR": -0.04, "CVaR": -0.06, "confidence": 0.95} if not missing_core else {},
            "constraint_check": {"max_single_weight": True, "weights_sum_one": True},
            "stop_signals": {
                "any_triggered": False,
                "portfolio_stop": {"triggered": False, "daily_return": 0.0, "threshold": 0.02, "reason": ""},
                "individual_stops": {"600000.SH": False, "600519.SH": False, "000001.SZ": False},
            },
            "target_weights": {"600000.SH": 0.33, "600519.SH": 0.33, "000001.SZ": 0.34},
            "weights": weights,
        }
        mod = _load_engine()
        mod._ensure_plugins_loaded()
        from plugins.registry import get as _plugin_get

        plugin = _plugin_get("portfolio_report")
        assert plugin is not None and plugin.render is not None, "portfolio_report 插件未注册"
        out_dir = mod._resolve_report_output_dir(ctx)
        os.makedirs(out_dir, exist_ok=True)
        output_path = os.path.join(out_dir, "portfolio_report.html")
        return plugin, ctx, output_path

    def test_end_to_end_portfolio_deep_analysis(self, monkeypatch, tmp_path):
        """端到端：PORTFOLIO 产物 → portfolio_report.html 含深度解读章节且占位符无残留。"""
        plugin, ctx, output_path = self._setup(monkeypatch, tmp_path)
        plugin.render(None, ctx, output_path)
        assert os.path.exists(output_path), f"组合优化报告未生成: {output_path}"
        with open(output_path, encoding="utf-8") as f:
            html = f.read()
        assert _PORTFOLIO_PLACEHOLDER not in html
        assert "深度解读" in html
        assert "深度解读（agent 生成）" not in html
        assert "llm-analysis-body" in html
        # fallback（归因式）：h4 分段在场 + 方向词迁入总体评价句，无评分/状态 badge
        assert "优化收益-风险改善总评" in html
        assert "优化状态为「" in html
        assert 'class="llm-badge' not in html
        assert "【信号】" not in html

    def test_portfolio_fallback_contains_truth_value(self, monkeypatch, tmp_path):
        """真值约束：fallback 引用真实夏普 1.100。"""
        plugin, ctx, output_path = self._setup(monkeypatch, tmp_path)
        plugin.render(None, ctx, output_path)
        with open(output_path, encoding="utf-8") as f:
            html = f.read()
        assert "1.100" in html

    def test_portfolio_constraint_violation_noted(self, monkeypatch, tmp_path):
        """生产契约：constraint_check 存在违反 → 解读提示「约束检查存在 N 项不满足」。"""
        plugin, ctx, output_path = self._setup(monkeypatch, tmp_path)
        ctx.metadata["portfolio_metadata"]["constraint_check"] = {
            "max_single_weight": False,
            "weights_sum_one": True,
        }
        plugin.render(None, ctx, output_path)
        with open(output_path, encoding="utf-8") as f:
            html = f.read()
        # 深度解读要点4（约束合规与止损信号）必须提示违反项（生产键 constraint_check）
        assert "约束检查存在 1 项不满足" in html
        assert "单标的权重上限" in html

    def test_portfolio_data_gap_no_score(self, monkeypatch, tmp_path):
        """数据缺口感知：缺 VaR/CVaR 等核心章节 → no_score（不猜分）+ 数据缺口说明段。"""
        plugin, ctx, output_path = self._setup(monkeypatch, tmp_path, missing_core=True)
        # 制造数据缺口：移除 var_cvar 与约束检查，模拟高级分析缺失
        ctx.metadata["portfolio_metadata"]["var_cvar"] = {}
        ctx.metadata["portfolio_metadata"]["constraint_check"] = {}
        plugin.render(None, ctx, output_path)
        with open(output_path, encoding="utf-8") as f:
            html = f.read()
        # 归因式：badge 不复活（无「评分：数据不足」），数据缺口说明段在场
        assert "评分：" not in html
        assert "<h4>数据缺口说明</h4>" in html
        # 方向词迁入总体评价句（no_score → 「数据不足」）
        assert "优化状态为「数据不足」" in html
        # 数据缺口说明应出现（协方差/有效前沿/风险贡献/VaR/CVaR 等任一缺失）
        assert "数据暂缺" in html


def _load_portfolio_llm_module():
    """直接加载 portfolio_report_llm 模块（单测方向/评分规则用）。"""
    _load_engine()
    path = os.path.join(REPORTS_ENGINE_DIR, "plugins", "portfolio_report", "portfolio_report_llm.py")
    spec = ilu.spec_from_file_location("portfolio_llm_p1p2_unit", path)
    mod = ilu.module_from_spec(spec)
    sys.modules["portfolio_llm_p1p2_unit"] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.skill_reports_engine
class TestPortfolioDirectionRules:
    """组合优化方向/评分规则（design §3.4：优化有效/改善有限/数据不足）。"""

    @staticmethod
    def _md():
        return {
            "metrics": {"expected_return": 0.12, "volatility": 0.18, "sharpe_ratio": 1.1},
            "var_cvar": {"VaR": -0.04, "CVaR": -0.06, "confidence": 0.95},
            "constraint_check": {"max_single_weight": True, "weights_sum_one": True},
        }

    @staticmethod
    def _gaps_complete():
        return {
            "var_cvar": True,
            "efficient_frontier": True,
            "risk_contribution": True,
            "covariance": True,
            "optimization_compare": True,
        }

    def test_direction_optimization_effective(self):
        """数据齐 + 评分 ≥60 → 优化有效。"""
        mod = _load_portfolio_llm_module()
        weights = {"a": 0.5, "b": 0.3, "c": 0.2}
        score = mod._compute_rule_score(weights, self._md(), self._gaps_complete())
        # 50 + 集中度(Top1=0.5≤0.5 +5) + VaR 预算(+10) + 约束合规(+10) = 75
        assert score == 75
        assert mod._compute_direction(weights, self._md(), score) == "优化有效"

    def test_direction_improvement_limited_with_violation(self):
        """约束违反 + 高集中度 → 评分 <60 → 改善有限。"""
        mod = _load_portfolio_llm_module()
        weights = {"a": 0.9, "b": 0.1}
        md = self._md()
        md["constraint_check"] = {"max_single_weight": False, "weights_sum_one": True}
        score = mod._compute_rule_score(weights, md, self._gaps_complete())
        # 50 + 集中度(Top1=0.9>0.5 0分) + VaR(+10) - 约束(-10) = 50
        assert score == 50
        assert mod._compute_direction(weights, md, score) == "改善有限"

    def test_direction_data_insufficient_when_no_score(self):
        """no_score（VaR/CVaR 缺失）→ 方向「数据不足」，不输出业务枚举。"""
        mod = _load_portfolio_llm_module()
        weights = {"a": 0.5}
        gaps = self._gaps_complete()
        gaps["var_cvar"] = False
        score = mod._compute_rule_score(weights, self._md(), gaps)
        assert score is None
        assert mod._compute_direction(weights, self._md(), score) == "数据不足"

    def test_direction_uses_before_fields_when_present(self):
        """metadata 提供 before 字段时按改善幅度判定（≥10% → 优化有效）。"""
        mod = _load_portfolio_llm_module()
        md = self._md()
        md["metrics"]["volatility_before"] = 0.30  # 0.30 → 0.18 下降 40%
        weights = {"a": 0.9, "b": 0.1}
        score = mod._compute_rule_score(weights, md, self._gaps_complete())
        # 50 + 优化改善(+15) + 集中度(0) + VaR(+10) + 约束合规(+10) = 85
        assert score == 85
        assert mod._compute_direction(weights, md, score) == "优化有效"


@pytest.mark.skill_reports_engine
@pytest.mark.integration
class TestPortfolioStopSignals:
    """portfolio 止损信号解读（生产契约 stop_signals）。"""

    def test_portfolio_stop_triggered_noted(self, monkeypatch, tmp_path):
        """stop_signals.any_triggered → 深度解读要点4 提示「止损信号已触发」。"""
        plugin, ctx, output_path = TestPortfolioDeepAnalysis()._setup(monkeypatch, tmp_path)
        ss = ctx.metadata["portfolio_metadata"]["stop_signals"]
        ss["any_triggered"] = True
        ss["portfolio_stop"]["triggered"] = True
        ss["individual_stops"]["600000.SH"] = True
        plugin.render(None, ctx, output_path)
        with open(output_path, encoding="utf-8") as f:
            html = f.read()
        assert "止损信号已触发" in html


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
