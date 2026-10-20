"""执行监控报告模板单元测试（L2）。

覆盖 templates/execution_report.py：
- load_trade_log / load_ledger: 日志加载（含数据缺失容错）
- derive_risk_metrics: 风控指标派生
- build_status_bar_html: 状态条（F-P0-1）
- build_account_dashboard_html: 账户仪表盘（F-P0-3）
- build_risk_dashboard_html: 风控仪表盘（F-P0-4）
- build_execution_report: 主入口端到端

关键路径：数据缺失容错、风控阈值色阶、PAPER/LIVE 模式区分
"""

from __future__ import annotations

import json
import os
import sys
import importlib.util as ilu
from unittest import mock

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
REPORTS_ENGINE_DIR = os.path.join(ROOT, "skills", "reports-engine")
REPORTS_SCRIPTS = os.path.join(REPORTS_ENGINE_DIR, "scripts")


def _load_execution_module():
    """加载 execution_report 模块。"""
    for key in list(sys.modules.keys()):
        if key == "scripts" or key.startswith("scripts."):
            sys.modules.pop(key, None)

    for _m in ("talib", "pandas_ta", "sklearn", "sklearn.linear_model", "sklearn.ensemble", "sklearn.model_selection"):
        if _m not in sys.modules:
            sys.modules[_m] = mock.MagicMock()

    init_py = os.path.join(REPORTS_SCRIPTS, "__init__.py")
    spec = ilu.spec_from_file_location(
        "scripts",
        init_py,
        submodule_search_locations=[REPORTS_SCRIPTS],
    )
    pkg = ilu.module_from_spec(spec)
    sys.modules["scripts"] = pkg
    spec.loader.exec_module(pkg)

    # 加载 svg_components
    svg_path = os.path.join(REPORTS_SCRIPTS, "renderers", "svg_components.py")
    spec = ilu.spec_from_file_location("scripts.renderers.svg_components", svg_path)
    mod = ilu.module_from_spec(spec)
    sys.modules["scripts.renderers.svg_components"] = mod
    spec.loader.exec_module(mod)

    # 加载 execution_report
    exec_path = os.path.join(REPORTS_SCRIPTS, "templates", "execution_report.py")
    spec = ilu.spec_from_file_location("scripts.templates.execution_report", exec_path)
    mod = ilu.module_from_spec(spec)
    sys.modules["scripts.templates.execution_report"] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.skill_reports_engine
@pytest.mark.unit
class TestLoadTradeLog:
    """审计日志加载测试（数据缺失容错）。"""

    def test_none_path_returns_empty(self):
        mod = _load_execution_module()
        assert mod.load_trade_log(None) == []

    def test_nonexistent_path_returns_empty(self):
        mod = _load_execution_module()
        assert mod.load_trade_log("/nonexistent.jsonl") == []

    def test_valid_jsonl_file(self, tmp_path):
        mod = _load_execution_module()
        log_path = tmp_path / "trade_log.jsonl"
        log_path.write_text(
            json.dumps({"order_id": "1", "code": "000001.SZ", "side": "buy", "price": 10, "volume": 100})
            + "\n"
            + json.dumps({"order_id": "2", "code": "600000.SH", "side": "sell", "price": 11, "volume": 100})
            + "\n",
            encoding="utf-8",
        )
        records = mod.load_trade_log(str(log_path))
        assert len(records) == 2
        assert records[0]["code"] == "000001.SZ"


@pytest.mark.skill_reports_engine
@pytest.mark.unit
class TestDeriveRiskMetrics:
    """风控指标派生测试。"""

    def test_empty_snapshot(self):
        """空 account_snapshot 应返回 0 值，不抛异常。"""
        mod = _load_execution_module()
        result = mod.derive_risk_metrics({}, [])
        assert result["daily_loss_ratio"] == 0
        assert result["max_single_order_value"] == 0
        assert result["order_frequency"] == 0

    def test_daily_loss_calculation(self):
        """日亏损率应正确计算。"""
        mod = _load_execution_module()
        result = mod.derive_risk_metrics(
            account_snapshot={"nav": 980000, "start_of_day_nav": 1000000},
            trade_log=[],
        )
        assert result["daily_loss_ratio"] == -0.02  # 亏损 2%

    def test_max_single_order_value(self):
        """最大单笔成交额应正确提取。"""
        mod = _load_execution_module()
        trade_log = [
            {"price": 10, "volume": 100},  # 1000
            {"price": 20, "volume": 200},  # 4000
            {"price": 5, "volume": 50},  # 250
        ]
        result = mod.derive_risk_metrics(
            account_snapshot={"nav": 1000000, "start_of_day_nav": 1000000},
            trade_log=trade_log,
        )
        assert result["max_single_order_value"] == 4000

    def test_thresholds_passed_through(self):
        """阈值应正确传递。"""
        mod = _load_execution_module()
        result = mod.derive_risk_metrics(
            account_snapshot={},
            trade_log=[],
            max_daily_loss_ratio=0.05,
            max_single_order_ratio=0.2,
            max_order_frequency=5,
        )
        assert result["thresholds"]["MAX_DAILY_LOSS_RATIO"] == 0.05
        assert result["thresholds"]["MAX_SINGLE_ORDER_RATIO"] == 0.2
        assert result["thresholds"]["MAX_ORDER_FREQUENCY"] == 5


@pytest.mark.skill_reports_engine
@pytest.mark.unit
class TestBuildStatusBarHtml:
    """实盘连接状态条测试（F-P0-1）。"""

    def test_paper_mode_shows_disabled(self):
        """PAPER 模式应显示灰色未启用状态。"""
        mod = _load_execution_module()
        html = mod.build_status_bar_html(mode="paper", backend="paper", available=False)
        assert "模拟交易" in html
        assert "未启用实盘" in html

    def test_live_mode_connected(self):
        """LIVE 模式已连接应显示绿色脉冲。"""
        mod = _load_execution_module()
        html = mod.build_status_bar_html(mode="live", backend="xtquant", available=True)
        assert "实盘交易" in html
        assert "已连接" in html

    def test_live_mode_disconnected(self):
        """LIVE 模式断开应显示红色。"""
        mod = _load_execution_module()
        html = mod.build_status_bar_html(mode="live", backend="xtquant", available=False)
        assert "已断开" in html


@pytest.mark.skill_reports_engine
@pytest.mark.unit
class TestBuildAccountDashboardHtml:
    """账户概览仪表盘测试（F-P0-3）。"""

    def test_empty_snapshot_returns_placeholder(self):
        """空 snapshot 应返回占位符。"""
        mod = _load_execution_module()
        html = mod.build_account_dashboard_html({}, 0, 0, [])
        assert "数据不可用" in html

    def test_normal_snapshot_returns_four_cards(self):
        """正常 snapshot 应返回四宫格。"""
        mod = _load_execution_module()
        snapshot = {
            "nav": 1000000,
            "available_cash": 200000,
            "start_of_day_nav": 990000,
            "positions": {
                "000001.SZ": {"volume": 1000, "available_volume": 1000, "avg_cost": 10},
            },
        }
        html = mod.build_account_dashboard_html(snapshot, 8, 2, [])
        assert "账户净值" in html
        assert "1,000,000.00" in html
        assert "较昨日" in html
        assert "执行进度" in html
        assert "8/10" in html

    def test_fill_rate_below_threshold_uses_warning(self):
        """成交率低于 80% 应使用橙色。"""
        mod = _load_execution_module()
        snapshot = {"nav": 100, "available_cash": 0, "start_of_day_nav": 100, "positions": {}}
        # 5/10 = 50% < 80%
        html = mod.build_account_dashboard_html(snapshot, 5, 5, [])
        assert "50.0%" in html


@pytest.mark.skill_reports_engine
@pytest.mark.unit
class TestBuildRiskDashboardHtml:
    """风控仪表盘测试（F-P0-4）。"""

    def test_normal_risk_metrics(self):
        """正常风控指标应返回环形图组。"""
        mod = _load_execution_module()
        risk_metrics = {
            "daily_loss_ratio": 0.01,
            "max_single_order_value": 50000,
            "max_single_order_limit": 100000,
            "order_frequency": 1,
            "thresholds": {
                "MAX_DAILY_LOSS_RATIO": 0.02,
                "MAX_SINGLE_ORDER_RATIO": 0.1,
                "MAX_ORDER_FREQUENCY": 2,
            },
        }
        html = mod.build_risk_dashboard_html(risk_metrics, {})
        assert "风控指标" in html
        assert "日亏损" in html
        assert "断路器状态" in html

    def test_stop_signals_triggered_shows_alert(self):
        """止损信号触发时应显示告警。"""
        mod = _load_execution_module()
        risk_metrics = {
            "daily_loss_ratio": 0.03,  # 超限
            "max_single_order_value": 0,
            "max_single_order_limit": 0,
            "order_frequency": 0,
            "thresholds": {"MAX_DAILY_LOSS_RATIO": 0.02, "MAX_SINGLE_ORDER_RATIO": 0.1, "MAX_ORDER_FREQUENCY": 2},
        }
        stop_signals = {
            "any_triggered": True,
            "portfolio_stop": {"triggered": True, "daily_return": -0.03, "threshold": -0.02, "reason": "日亏损超限"},
            "individual_stops": {"000001.SZ": True, "600000.SH": False},
        }
        html = mod.build_risk_dashboard_html(risk_metrics, stop_signals)
        assert "组合日亏损止损触发" in html
        assert "个股止损触发" in html
        assert "000001.SZ" in html

    def test_no_stop_signals_shows_ok(self):
        """无止损信号时应显示正常状态。"""
        mod = _load_execution_module()
        risk_metrics = {
            "daily_loss_ratio": 0.005,
            "max_single_order_value": 0,
            "max_single_order_limit": 0,
            "order_frequency": 0,
            "thresholds": {"MAX_DAILY_LOSS_RATIO": 0.02, "MAX_SINGLE_ORDER_RATIO": 0.1, "MAX_ORDER_FREQUENCY": 2},
        }
        stop_signals = {
            "any_triggered": False,
            "portfolio_stop": {"triggered": False, "daily_return": -0.005, "threshold": -0.02},
            "individual_stops": {"000001.SZ": False},
        }
        html = mod.build_risk_dashboard_html(risk_metrics, stop_signals)
        assert "无止损信号触发" in html

    def test_empty_stop_signals_shows_placeholder(self):
        """空止损信号应显示占位符。"""
        mod = _load_execution_module()
        html = mod.build_risk_dashboard_html({}, {})
        assert "无止损信号数据" in html


@pytest.mark.skill_reports_engine
@pytest.mark.unit
class TestBuildExecutionReport:
    """主入口端到端测试。"""

    def test_paper_mode_full_report(self):
        """PAPER 模式完整报告生成。"""
        mod = _load_execution_module()
        execution_metadata = {
            "mode": "paper",
            "orders_executed": 5,
            "orders_failed": 1,
            "account_snapshot": {
                "nav": 1000000,
                "available_cash": 200000,
                "start_of_day_nav": 990000,
                "positions": {"000001.SZ": {"volume": 1000, "available_volume": 1000, "avg_cost": 10}},
            },
        }
        html = mod.build_execution_report(
            execution_metadata=execution_metadata,
            audit_log_path=None,
            stop_signals={"any_triggered": False},
        )
        assert "<!DOCTYPE html>" in html
        assert "交易监控报告" in html
        # PAPER 模式（非 LIVE）不带实时状态条
        assert "账户概览" in html
        assert "风控指标" in html

    def test_live_mode_full_report(self):
        """LIVE 模式完整报告生成。"""
        mod = _load_execution_module()
        execution_metadata = {
            "mode": "live",
            "orders_executed": 3,
            "orders_failed": 0,
            "account_snapshot": {
                "nav": 500000,
                "available_cash": 100000,
                "start_of_day_nav": 495000,
                "positions": {},
            },
        }
        html = mod.build_execution_report(
            execution_metadata=execution_metadata,
            audit_log_path=None,
            stop_signals={},
        )
        assert "<!DOCTYPE html>" in html
        assert "实盘交易" in html

    def test_empty_metadata_does_not_raise(self):
        """空 metadata 应不抛异常。"""
        mod = _load_execution_module()
        html = mod.build_execution_report(
            execution_metadata={},
            audit_log_path=None,
            stop_signals=None,
        )
        assert "<!DOCTYPE html>" in html

    def test_with_trade_log_file(self, tmp_path):
        """带审计日志文件时正确加载。"""
        mod = _load_execution_module()
        log_path = tmp_path / "trade_log.jsonl"
        log_path.write_text(
            json.dumps({"price": 10, "volume": 100, "code": "000001.SZ"}) + "\n",
            encoding="utf-8",
        )
        execution_metadata = {
            "mode": "paper",
            "account_snapshot": {"nav": 100000, "start_of_day_nav": 100000},
        }
        html = mod.build_execution_report(
            execution_metadata=execution_metadata,
            audit_log_path=str(log_path),
        )
        assert "<!DOCTYPE html>" in html


# ============================================================================
# F-2 / F-4 守卫（2026-08-31，Linus6）
#
# 变异纪律：每个守卫都必须能回答「缺陷版会不会红」。三组变异对照已在
# 交付时逐项实测（见回传的变异对照表），还原方式一律 `cp` 备份 + sha256 校验，
# 禁用 git checkout（实测会吞掉未提交改动）。
# ============================================================================


def _filled_log(n: int, exempt: bool = False) -> list:
    """构造 n 条 filled 审计记录（exempt=True 时附建仓豁免痕迹）。"""
    out = []
    for i in range(n):
        meta = {"order_price": 10.0}
        if exempt:
            meta["buildup_exempt"] = True
            meta["exempt_reason"] = "建仓豁免：属向目标权重受控建仓"
        out.append(
            {
                "timestamp": f"2026-08-31T01:0{i}:00",
                "order_id": f"ord-{i}",
                "code": "000858.SZ",
                "side": "buy",
                "volume": 100,
                "price": 10.0,
                "status": "filled",
                "metadata": meta,
            }
        )
    return out


@pytest.mark.skill_reports_engine
@pytest.mark.unit
class TestResolveOrderCounts:
    """F-2：成交计数真值来源（账本 trade_log 优先于 metadata）。

    ⚠️ 口径以 ``resolve_order_counts(execution_metadata, trade_log)`` 为准
    （与 Linus6 并行实现收敛后的统一签名），返回键为 filled/rejected/source。
    """

    def test_trade_log_wins_over_empty_metadata(self):
        """核心缺陷场景：metadata 为空、trade_log 5 单全 filled → 必须是 5 成交。

        实测 20260830 批次正是此形态：卡片 0/2、成交率 0.0%，而委托表 5 单全
        filled。修复后二者同源，卡片读数必须等于审计日志实计数。
        """
        mod = _load_execution_module()
        r = mod.resolve_order_counts(execution_metadata={}, trade_log=_filled_log(5))
        assert r["filled"] == 5, "成交数须取 trade_log 实计数，而非空 metadata 的 0"
        assert r["rejected"] == 0
        assert r["source"] == "ledger"

    def test_trade_log_wins_over_contradicting_metadata(self):
        """metadata 声称 0 成交 2 失败、账本 5 单 filled → 账本胜出。

        「取 max」或「相加」都会让陈旧 metadata 反过来压过真实账本——
        正是本次缺陷成因。故必须**账本优先、metadata 兜底**。
        """
        mod = _load_execution_module()
        r = mod.resolve_order_counts(
            execution_metadata={"orders_executed": 0, "orders_failed": 2},
            trade_log=_filled_log(5),
        )
        assert r["filled"] == 5
        assert r["rejected"] == 0, "账本无 rejected 记录时不得沿用 metadata 的陈旧失败数"

    def test_mixed_filled_and_rejected(self):
        """filled/rejected 混合时按实计数加权：成交率 = filled/(filled+rejected)。"""
        mod = _load_execution_module()
        log = _filled_log(3) + [
            {"status": "rejected", "code": "600000.SH", "price": 10, "volume": 100},
            {"status": "rejected", "code": "600001.SH", "price": 10, "volume": 100},
        ]
        r = mod.resolve_order_counts(execution_metadata={}, trade_log=log)
        assert r["filled"] == 3
        assert r["rejected"] == 2
        assert r["filled"] / (r["filled"] + r["rejected"]) == 0.6

    def test_falls_back_to_metadata_when_no_audit_log(self):
        """审计日志无记录时回退 metadata（不丢既有能力，且不除零）。"""
        mod = _load_execution_module()
        r = mod.resolve_order_counts(
            execution_metadata={"orders_executed": 7, "orders_failed": 3},
            trade_log=[],
        )
        assert r["filled"] == 7
        assert r["rejected"] == 3
        assert r["source"] == "metadata"

    def test_dirty_metadata_values_normalized_to_zero(self):
        """脏 metadata（None/str/负）按 0 处理，不得让 int() 抛异常击穿渲染。"""
        mod = _load_execution_module()
        r = mod.resolve_order_counts(
            execution_metadata={"orders_executed": None, "orders_failed": "abc"},
            trade_log=[],
        )
        assert r["filled"] == 0
        assert r["rejected"] == 0

    def test_negative_metadata_clamped_to_zero(self):
        """负计数钳制为 0（防「成交 -1 笔」这类荒谬读数）。"""
        mod = _load_execution_module()
        r = mod.resolve_order_counts(
            execution_metadata={"orders_executed": -5, "orders_failed": -1},
            trade_log=[],
        )
        assert r["filled"] == 0
        assert r["rejected"] == 0


@pytest.mark.skill_reports_engine
@pytest.mark.unit
class TestFillRateMatchesOrderTable:
    """F-2 配套守卫：卡片成交率必须与同页「当日委托」表**同源一致**。

    这是缺陷的**根症状**——同页两个数字互斥（卡片 0.0% vs 委托表 5 单全
    filled）。单测 resolve_order_counts 只能证明函数对，证明不了「报告里
    两处真的用了同一个数」，故必须走端到端 HTML 断言。
    """

    def test_card_and_order_panel_agree(self, tmp_path):
        """端到端：卡片与委托表的成交率/订单总数必须逐字一致。"""
        mod = _load_execution_module()
        log_path = tmp_path / "trade_log.jsonl"
        log_path.write_text(
            "\n".join(json.dumps(rec) for rec in _filled_log(5)) + "\n",
            encoding="utf-8",
        )
        # 刻意注入「自相矛盾」的 metadata：声称 0 成交 2 失败
        execution_metadata = {
            "mode": "paper",
            "orders_executed": 0,
            "orders_failed": 2,
            "account_snapshot": {"nav": 1000000, "available_cash": 900000, "start_of_day_nav": 1000000},
        }
        html = mod.build_execution_report(
            execution_metadata=execution_metadata,
            audit_log_path=str(log_path),
        )
        # 委托表统计卡（F-P2-5）与账户卡片（F-P0-3）都必须显示 5 单 / 100%
        assert "5/5" in html, "执行进度须为 5/5（审计日志实计数），不得回退到 metadata 的 0/2"
        assert "0/2" not in html, "不得再出现 metadata 口径的 0/2"
        # 成交率 100.0% 应在卡片与委托表各出现一次（同源）
        assert html.count("100.0%") >= 2, f"卡片与委托表应同源显示 100.0%，实际出现 {html.count('100.0%')} 次"


@pytest.mark.skill_reports_engine
@pytest.mark.unit
class TestBreachExemptionAnnotation:
    """F-4：超限时断路器文案必须含「豁免」标注（纯展示层）。"""

    def _risk_metrics(self, single=493_912.42, limit=100_000.0, freq=5, max_freq=2):
        return {
            "daily_loss_ratio": 0.0,
            "max_single_order_value": single,
            "max_single_order_limit": limit,
            "order_frequency": freq,
            "thresholds": {
                "MAX_DAILY_LOSS_RATIO": 0.02,
                "MAX_SINGLE_ORDER_RATIO": 0.10,
                "MAX_ORDER_FREQUENCY": max_freq,
            },
        }

    def test_breach_with_exempt_shows_exemption_wording(self):
        """核心场景：超限且经建仓豁免 → 断路器文案须含「豁免」。

        原缺陷：报告显示「单笔最大 493,912（限额 100,000）」与「断路器状态：
        正常」并排，读者无法区分「豁免放行」与「闸门未触发」。
        """
        mod = _load_execution_module()
        html = mod.build_risk_dashboard_html(
            risk_metrics=self._risk_metrics(),
            stop_signals={"any_triggered": False},
            trade_log=_filled_log(5, exempt=True),
        )
        assert "正常" in html, "断路器确实未触发，仍应显示「正常」"
        assert "豁免" in html, "存在经豁免放行的超限项时，断路器文案必须含「豁免」字样"
        assert "建仓豁免" in html
        assert "超限项明细" in html, "须渲染超限项明细表"
        assert "超限（建仓豁免放行）" in html

    def test_breach_count_is_dynamic_not_hardcoded(self):
        """超限计数须动态取，不得硬编码「2 项」。"""
        mod = _load_execution_module()
        # 仅单笔超限（频率 1 ≤ 阈值 2）→ 应报 1 项
        html1 = mod.build_risk_dashboard_html(
            risk_metrics=self._risk_metrics(freq=1, max_freq=2),
            stop_signals={"any_triggered": False},
            trade_log=_filled_log(5, exempt=True),
        )
        assert "1 项超限" in html1, (
            f"应动态报 1 项超限，实际: {html1[html1.find('断路器状态') - 200 : html1.find('断路器状态') + 400]}"
        )
        # 单笔 + 频率双超限 → 应报 2 项
        html2 = mod.build_risk_dashboard_html(
            risk_metrics=self._risk_metrics(freq=5, max_freq=2),
            stop_signals={"any_triggered": False},
            trade_log=_filled_log(5, exempt=True),
        )
        assert "2 项超限" in html2, "单笔+频率双超限时须报 2 项"

    def test_exempt_only_applies_to_single_order_not_frequency(self):
        """豁免标注**只用于单笔闸**——频率超限不得冒用豁免（防过度标注）。

        建仓豁免（_check_buildup_exempt）仅作用于单笔金额。若频率超限也标
        「豁免放行」，等于宣称「风控拦住的东西被放行了」，比原缺陷更误导。
        """
        mod = _load_execution_module()
        breach = mod.derive_breach_summary(
            trade_log=_filled_log(5, exempt=True),
            risk_metrics=self._risk_metrics(freq=5, max_freq=2),
        )
        by_name = {it["name"]: it for it in breach["items"]}
        assert by_name["单笔最大"]["exempt"] is True, "单笔超限应标注豁免"
        assert by_name["下单频率"]["exempt"] is False, "频率超限不得标注豁免（非豁免路径）"
        assert breach["count"] == 2
        assert breach["exempted_count"] == 1, "仅单笔一项属豁免放行"

    def test_no_breach_reports_clean_state(self):
        """无超限时不得出现「豁免」字样（防误报）。"""
        mod = _load_execution_module()
        html = mod.build_risk_dashboard_html(
            risk_metrics=self._risk_metrics(single=50_000.0, limit=100_000.0, freq=1, max_freq=2),
            stop_signals={"any_triggered": False},
            trade_log=_filled_log(1, exempt=True),
        )
        assert "无超限项" in html
        assert "豁免" not in html, "无超限时不得出现豁免标注"
        assert "所有风控指标正常" in html

    def test_breach_without_exempt_trace_is_flagged(self):
        """超限但审计日志无豁免痕迹 → 不得谎称豁免（须显式标「非豁免放行」）。"""
        mod = _load_execution_module()
        html = mod.build_risk_dashboard_html(
            risk_metrics=self._risk_metrics(),
            stop_signals={"any_triggered": False},
            trade_log=_filled_log(5, exempt=False),
        )
        assert "非豁免放行" in html, "无豁免痕迹时须明示「非豁免放行」，不得冒充豁免"


# ============================================================================
# F-3 渲染侧守卫（2026-08-31，Linus6；缺陷缺口由 Linus6-2 指出）
#
# 背景（为什么必须有这一组，而端到端 HTML 断言不够）：
#   上游 engine.py 的 ``Account.recalc_nav`` 修的是**写入正确**（引擎跑
#   EXECUTION 时生效）；本文件的 ``reconcile_account_snapshot`` 修的是
#   **读取正确**（重渲染既有产物时生效）。
#   本次 7 份报告是**重渲染**（render_one_plugin.py 读既有 ctx），走的是
#   渲染侧路径——**上游修好救不了重渲染**。
#   此前本函数零单测，只有端到端 HTML 读数断言；而端到端断言抓不到
#   「重算逻辑错但恰好读数对」的情形，且定位成本高。故补本组。
# ============================================================================


def _write_account_state(directory, snapshot: dict) -> str:
    """在目录下写 account_state.json，返回其路径。"""
    path = os.path.join(str(directory), "account_state.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(snapshot, f, ensure_ascii=False)
    return path


#: 复刻 20260830 批次的真值（3 只持仓 / 现金 66,194.97）
_TRUE_STATE = {
    "nav": 1_000_000.0,  # 冻结的陈旧宣称值，正是 F-3 缺陷产物
    "available_cash": 66_194.9680902501,
    "start_of_day_nav": 1_000_000.0,
    "positions": {
        "600000.SH": {"volume": 5000, "avg_cost": 10.01, "available_volume": 5000},
        "000858.SZ": {"volume": 6900, "avg_cost": 71.58151, "available_volume": 0},
        "600519.SH": {"volume": 300, "avg_cost": 1298.6974, "available_volume": 0},
    },
}
#: 复刻 EXECUTION metadata 里的陈旧快照（1 只持仓 / 现金 949,937.49）
_STALE_SNAPSHOT = {
    "nav": 1_000_000.0,
    "available_cash": 949_937.4875,
    "start_of_day_nav": 1_000_000.0,
    "positions": {"600000.SH": {"volume": 5000, "avg_cost": 10.01, "available_volume": 5000}},
}


@pytest.mark.skill_reports_engine
@pytest.mark.unit
class TestReconcileAccountSnapshot:
    """F-3 渲染侧：用 account_state.json 真值覆盖陈旧 metadata 快照。"""

    def test_stale_snapshot_overridden_by_state_file(self, tmp_path):
        """核心场景：陈旧快照（1 只持仓/94.9 万现金）被真值（3 只/6.6 万）覆盖。

        ⚠️ 这个夹具是缺陷现场的原样复刻——它与 Linus6-2 独立复算的结论同源：
        「0/2 成交率」与「5 单全 filled」之所以自相矛盾，是因为两个**不同时点**
        的快照被混用。本用例钉死「真值必须胜出」。
        """
        mod = _load_execution_module()
        state_path = _write_account_state(tmp_path, _TRUE_STATE)
        out = mod.reconcile_account_snapshot(
            account_snapshot=dict(_STALE_SNAPSHOT),
            audit_log_path=state_path.replace("account_state.json", "trade_log.jsonl"),
        )
        assert out["available_cash"] == pytest.approx(66_194.9680902501, abs=1e-6), (
            "陈旧现金 949,937.49 必须被真值 66,194.97 覆盖"
        )
        assert set(out["positions"]) == {"600000.SH", "000858.SZ", "600519.SH"}, (
            "陈旧快照只有 1 只持仓，必须被真值 3 只覆盖"
        )

    def test_nav_recomputed_as_cash_plus_positions(self, tmp_path):
        """nav = 现金 + Σ(volume × avg_cost)（无行情价时的成本法）。

        比「nav != 初值」更强——它钉住**正确数值**，缺陷版（照抄冻结值）必然红。
        真值：66,194.9680902501 + 933,571.639 = 999,766.6070902501
        """
        mod = _load_execution_module()
        state_path = _write_account_state(tmp_path, _TRUE_STATE)
        out = mod.reconcile_account_snapshot(
            account_snapshot=dict(_STALE_SNAPSHOT),
            audit_log_path=state_path.replace("account_state.json", "trade_log.jsonl"),
        )
        expected = 66_194.9680902501 + 5000 * 10.01 + 6900 * 71.58151 + 300 * 1298.6974
        assert out["nav"] == pytest.approx(expected, abs=1e-6), (
            f"nav 应为 {expected:.2f}（与 Turing2 独立验算 999,766.61 一致），实际 {out['nav']}"
        )
        assert out["nav_basis"] == "cost", "无行情价时必须标注成本法"

    def test_market_price_used_when_available(self, tmp_path):
        """有行情价时按市值法估值，并打 nav_basis="market"。"""
        mod = _load_execution_module()
        state_path = _write_account_state(tmp_path, _TRUE_STATE)
        snap = dict(_STALE_SNAPSHOT)
        snap["_latest_prices"] = {"600000.SH": 12.0, "000858.SZ": 80.0, "600519.SH": 1500.0}
        out = mod.reconcile_account_snapshot(
            account_snapshot=snap,
            audit_log_path=state_path.replace("account_state.json", "trade_log.jsonl"),
        )
        expected = 66_194.9680902501 + 5000 * 12.0 + 6900 * 80.0 + 300 * 1500.0
        assert out["nav"] == pytest.approx(expected, abs=1e-6)
        assert out["nav_basis"] == "market", "有行情价时必须标注市值法，不得冒充成本法"

    def test_declared_basis_when_no_state_file(self, tmp_path):
        """无 account_state.json 时退化为 declared，且**不得**臆造数据。"""
        mod = _load_execution_module()
        out = mod.reconcile_account_snapshot(
            account_snapshot=dict(_STALE_SNAPSHOT),
            audit_log_path=str(tmp_path / "nonexistent" / "trade_log.jsonl"),
            ledger_path=str(tmp_path / "nonexistent" / "ledger.jsonl"),
        )
        assert out["nav_basis"] == "declared", "无真值来源时必须标注未重算"
        assert out["nav"] == 1_000_000.0, "未重算时须原样保留宣称值，不得臆造"
        assert out["available_cash"] == pytest.approx(949_937.4875)

    def test_empty_snapshot_returns_declared(self):
        """空快照不应崩溃，返回 declared。"""
        mod = _load_execution_module()
        out = mod.reconcile_account_snapshot(account_snapshot={})
        assert out["nav_basis"] == "declared"

    def test_dirty_state_values_do_not_crash(self, tmp_path):
        """脏数据容错：cash 为 None / positions 非 dict 时不得抛异常。"""
        mod = _load_execution_module()
        state_path = _write_account_state(
            tmp_path,
            {"nav": 1_000_000.0, "available_cash": None, "positions": "not-a-dict"},
        )
        out = mod.reconcile_account_snapshot(
            account_snapshot=dict(_STALE_SNAPSHOT),
            audit_log_path=state_path.replace("account_state.json", "trade_log.jsonl"),
        )
        assert isinstance(out, dict)  # 不抛异常即通过

    def test_tolerance_avoids_float_noise_override(self, tmp_path):
        """重算值与宣称值差异 ≤0.005 时不覆盖（防浮点噪声刷写）。"""
        mod = _load_execution_module()
        snap = {
            "nav": 100_000.0,
            "available_cash": 50_000.0,
            "positions": {"600000.SH": {"volume": 5000, "avg_cost": 10.0}},
        }
        state_path = _write_account_state(tmp_path, snap)
        out = mod.reconcile_account_snapshot(
            account_snapshot=snap,
            audit_log_path=state_path.replace("account_state.json", "trade_log.jsonl"),
        )
        assert out["nav"] == 100_000.0, "差异在容差内时不得覆盖宣称值"


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
