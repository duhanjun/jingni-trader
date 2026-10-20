"""P0-B 流程 Critical 修复回归测试（REQ-2026-08-28-jt-improve）。

覆盖：
- Critical-1：live 实盘下，上游阶段失败降级后**不得**进入 EXECUTION（fail-closed）
- Critical-2：live 下单价必须来自实时行情快照；取不到/停牌/涨跌停一律拒单；
              彻底移除「10 元默认价」在 live 路径上的可用性

设计纪律（变异测试护栏）：
  每条断言都必须能被"撤销修复"所击穿。文件末尾 MUTATION_NOTES 记录了各测试的
  对应变异点与预期失败数，供后续复核者验证断言非空洞。

全部 mock，不触达真实 broker。
"""

from __future__ import annotations

import os
import sys
import json
import importlib.util as ilu
from unittest import mock

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EXECUTION_ENGINE_DIR = os.path.join(ROOT, "skills", "execution-monitor-engine")
SCRIPTS_DIR = os.path.join(EXECUTION_ENGINE_DIR, "scripts")


# ============================================================================
# 模块加载（复用 test_executor_enhanced.py 的 importlib 模式）
# ============================================================================


def _setup_exec_modules():
    """加载 execution-monitor-engine 的 scripts 包及 engine/adapters 模块。"""
    for key in list(sys.modules.keys()):
        if key == "scripts" or key.startswith("scripts."):
            sys.modules.pop(key, None)

    init_py = os.path.join(SCRIPTS_DIR, "__init__.py")
    spec = ilu.spec_from_file_location("scripts", init_py, submodule_search_locations=[SCRIPTS_DIR])
    pkg = ilu.module_from_spec(spec)
    sys.modules["scripts"] = pkg
    spec.loader.exec_module(pkg)

    spec = ilu.spec_from_file_location("scripts.config", os.path.join(SCRIPTS_DIR, "config.py"))
    config_mod = ilu.module_from_spec(spec)
    sys.modules["scripts.config"] = config_mod
    spec.loader.exec_module(config_mod)

    base_dir = os.path.join(SCRIPTS_DIR, "base")
    base_init = os.path.join(base_dir, "__init__.py")
    base_spec = ilu.spec_from_file_location("scripts.base", base_init, submodule_search_locations=[base_dir])
    base_pkg = ilu.module_from_spec(base_spec)
    sys.modules["scripts.base"] = base_pkg
    base_spec.loader.exec_module(base_pkg)

    for mod_name in ("base_executor", "circuit_breaker", "daily_baseline"):
        path = os.path.join(base_dir, f"{mod_name}.py")
        if not os.path.exists(path):
            continue
        s = ilu.spec_from_file_location(f"scripts.base.{mod_name}", path)
        m = ilu.module_from_spec(s)
        sys.modules[f"scripts.base.{mod_name}"] = m
        s.loader.exec_module(m)

    adapters_dir = os.path.join(SCRIPTS_DIR, "adapters")
    adapters_init = os.path.join(adapters_dir, "__init__.py")
    if os.path.exists(adapters_init):
        spec = ilu.spec_from_file_location("scripts.adapters", adapters_init, submodule_search_locations=[adapters_dir])
        apkg = ilu.module_from_spec(spec)
        sys.modules["scripts.adapters"] = apkg
        spec.loader.exec_module(apkg)

    # 预加载适配器模块，使 engine.run() 内的延迟 import 能解析
    for adapter_name in ("xtquant_adapter", "gm_adapter", "tdxquant_adapter"):
        path = os.path.join(adapters_dir, f"{adapter_name}.py")
        if not os.path.exists(path):
            continue
        s = ilu.spec_from_file_location(f"scripts.adapters.{adapter_name}", path)
        mod = ilu.module_from_spec(s)
        sys.modules[f"scripts.adapters.{adapter_name}"] = mod
        s.loader.exec_module(mod)

    engine_path = os.path.join(EXECUTION_ENGINE_DIR, "engine.py")
    spec = ilu.spec_from_file_location("execution_monitor_engine_engine", engine_path)
    engine = ilu.module_from_spec(spec)
    sys.modules["execution_monitor_engine_engine"] = engine
    spec.loader.exec_module(engine)

    return {"engine": engine, "config": config_mod}


@pytest.fixture
def exec_modules(tmp_path, monkeypatch):
    """加载 execution-monitor-engine 模块，路径重定向到 tmp_path。"""
    monkeypatch.setenv("EXECUTION_DIR", str(tmp_path / "exec"))
    return _setup_exec_modules()


class MockContext:
    """最小 Context mock，仅实现 get_artifact。"""

    def __init__(self, artifacts=None):
        self._artifacts = artifacts or {}

    def get_artifact(self, key):
        return self._artifacts.get(key)


def _write_portfolio(tmp_path, weights):
    path = str(tmp_path / "portfolio.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(weights, f)
    return path


def _patch_live_executor(engine_mod, fake_exec):
    """把 live 执行器替换为 mock（上下文管理器，退出自动还原）。

    重要：engine.run() 内部是**函数内延迟 import**
    （`from scripts.adapters.xtquant_adapter import XtQuantExecutor`），
    故必须 patch **源模块** `scripts.adapters.xtquant_adapter.XtQuantExecutor`，
    而不是 engine 模块的同名属性——后者根本不存在（hasattr=False），
    用 `mock.patch.object(engine_mod, "XtQuantExecutor", create=True)` 会
    静默失效，导致测试连上**真实** miniQMT 客户端并真实下单。
    本辅助函数即为此坑的护栏。
    """
    return mock.patch.object(sys.modules["scripts.adapters.xtquant_adapter"], "XtQuantExecutor", return_value=fake_exec)


# ============================================================================
# Critical-2：live 实时取价 / 拒单（含移除 10 元兜底）
# ============================================================================


class TestLiveRealtimePricing:
    """live 下单价必须来自实时快照，取不到即拒单。"""

    def test_live_without_quotes_rejects_order(self, exec_modules, tmp_path, monkeypatch):
        """live + 适配器无实时行情 → 拒单，且不触达 send_order。"""
        engine = exec_modules["engine"]
        monkeypatch.setattr(engine, "TRADE_MODE", "live")
        monkeypatch.setattr(engine, "TRADE_BACKEND", "xtquant")

        portfolio = _write_portfolio(tmp_path, {"600000.SH": 0.5})

        fake_exec = mock.MagicMock()
        fake_exec.get_quotes.return_value = {}  # 取不到行情
        fake_exec.connect.return_value = True
        fake_exec.query_account.return_value = {"total_assets": 1_000_000, "available_cash": 1_000_000}

        with _patch_live_executor(engine, fake_exec):
            result = engine.run(MockContext({"PORTFOLIO": portfolio}))

        assert result["success"] is False
        assert "实时行情" in result["error"] or "拒绝下单" in result["error"]
        # 关键：绝不触达下单接口
        fake_exec.send_order.assert_not_called()
        fake_exec.sync_positions.assert_not_called()

    def test_live_uses_realtime_price_not_history(self, exec_modules, tmp_path, monkeypatch):
        """live 下实时快照必须**覆盖**历史收盘价。"""
        engine = exec_modules["engine"]
        monkeypatch.setattr(engine, "TRADE_MODE", "live")
        monkeypatch.setattr(engine, "TRADE_BACKEND", "xtquant")

        # 本用例验证「实时价覆盖历史价」，需先通过 High-4 确认闸门才走得到下单
        monkeypatch.setenv("LIVE_CONFIRM_TOKEN", "yes-i-confirm")

        portfolio = _write_portfolio(tmp_path, {"600000.SH": 0.5})
        # 历史价故意给一个明显不同的值，用于证明被覆盖
        data_path = str(tmp_path / "cleaned.parquet")
        import pandas as pd

        pd.DataFrame(
            {"date": ["2024-01-01", "2024-01-01"], "code": ["600000.SH", "600001.SH"], "close": [10.0, 20.0]}
        ).to_parquet(data_path)

        fake_exec = mock.MagicMock()
        # 实时价 50.5 / 昨收 50.0（+1%，非涨跌停），历史收盘 10.0 → 证明被覆盖
        fake_exec.get_quotes.return_value = {
            "600000.SH": {"last": 50.5, "pre_close": 50.0, "volume": 1000, "paused": False}
        }
        fake_exec.connect.return_value = True
        fake_exec.sync_positions.return_value = []
        fake_exec.query_account.return_value = {"total_assets": 1_000_000, "available_cash": 1_000_000}

        with _patch_live_executor(engine, fake_exec):
            result = engine.run(MockContext({"PORTFOLIO": portfolio, "DATA": data_path}))

        assert result["success"] is True, f"预期成功，实际: {result.get('error')}"
        passed_prices = fake_exec.sync_positions.call_args[0][1]
        assert passed_prices["600000.SH"] == 50.5, "必须采用实时价 50.5，而非历史收盘 10.0"

    def test_live_paused_stock_rejects_order(self, exec_modules, tmp_path, monkeypatch):
        """停牌标的（paused=True）→ 拒单。"""
        engine = exec_modules["engine"]
        monkeypatch.setattr(engine, "TRADE_MODE", "live")
        monkeypatch.setattr(engine, "TRADE_BACKEND", "xtquant")

        portfolio = _write_portfolio(tmp_path, {"600000.SH": 0.5})
        fake_exec = mock.MagicMock()
        fake_exec.connect.return_value = True
        fake_exec.get_quotes.return_value = {
            "600000.SH": {"last": 10.0, "pre_close": 10.0, "volume": 0, "paused": True}
        }

        with _patch_live_executor(engine, fake_exec):
            result = engine.run(MockContext({"PORTFOLIO": portfolio}))

        assert result["success"] is False
        assert "停牌" in result["error"] or "不可交易" in result["error"]
        fake_exec.send_order.assert_not_called()

    def test_live_limit_up_rejects_order(self, exec_modules, tmp_path, monkeypatch):
        """涨跌停标的（相对昨收 ±10%）→ 拒单。"""
        engine = exec_modules["engine"]
        monkeypatch.setattr(engine, "TRADE_MODE", "live")
        monkeypatch.setattr(engine, "TRADE_BACKEND", "xtquant")

        portfolio = _write_portfolio(tmp_path, {"600000.SH": 0.5})
        fake_exec = mock.MagicMock()
        fake_exec.connect.return_value = True
        # 昨收 10.0，最新 11.0 → +10% 涨停
        fake_exec.get_quotes.return_value = {
            "600000.SH": {"last": 11.0, "pre_close": 10.0, "volume": 1000, "paused": False}
        }

        with _patch_live_executor(engine, fake_exec):
            result = engine.run(MockContext({"PORTFOLIO": portfolio}))

        assert result["success"] is False
        assert "涨跌停" in result["error"]
        fake_exec.send_order.assert_not_called()

    def test_live_never_uses_10yuan_fallback(self, exec_modules, tmp_path, monkeypatch):
        """live + 无 DATA 产物 + 无实时行情 → 拒单（绝不用 10 元兜底）。"""
        engine = exec_modules["engine"]
        monkeypatch.setattr(engine, "TRADE_MODE", "live")
        monkeypatch.setattr(engine, "TRADE_BACKEND", "xtquant")

        portfolio = _write_portfolio(tmp_path, {"600000.SH": 0.5})
        fake_exec = mock.MagicMock()
        fake_exec.connect.return_value = True
        fake_exec.get_quotes.return_value = {}

        # 不提供 DATA 产物（原代码会在此走 prices[code]=10.0 兜底）
        with _patch_live_executor(engine, fake_exec):
            result = engine.run(MockContext({"PORTFOLIO": portfolio}))

        assert result["success"] is False
        fake_exec.sync_positions.assert_not_called()
        # 兜底价不得出现在任何出错信息里
        assert "10元" not in result["error"] and "10 元" not in result["error"]

    def test_paper_still_uses_10yuan_fallback(self, exec_modules, tmp_path, monkeypatch):
        """paper 行为不变：无 DATA 时仍走 10 元兜底（回归护栏）。"""
        engine = exec_modules["engine"]
        monkeypatch.setattr(engine, "TRADE_MODE", "paper")

        portfolio = _write_portfolio(tmp_path, {"600000.SH": 0.05})
        result = engine.run(MockContext({"PORTFOLIO": portfolio}))

        # paper 不因取价失败而中断（既有行为保持）
        assert result["success"] is True
        assert result["metadata"]["mode"] == "paper"


class TestBaseExecutorQuoteContract:
    """BaseExecutor.get_quotes 默认不提供行情（不做静默兜底）。"""

    def test_default_get_quotes_returns_empty(self, exec_modules):
        """基类默认返回空 dict —— 未覆写即表示无法提供实时价。"""
        base = sys.modules["scripts.base.base_executor"]
        exec_cls = base.BaseExecutor

        class _Dummy(exec_cls):
            def query_account(self):
                return {}

            def send_order(self, code, side, volume, price=None, order_type="limit"):
                return {}

            def cancel_order(self, order_id):
                return {}

            def query_positions(self):
                import pandas as pd

                return pd.DataFrame()

            def sync_positions(self, target_weights, prices):
                return []

        assert _Dummy().get_quotes(["600000.SH"]) == {}


# ============================================================================
# Critical-1：live 下 DEGRADED 不得进入 EXECUTION
# ============================================================================


class TestDegradedLiveGuard:
    """_is_live_mode 判定 + live 降级拦截。"""

    def test_is_live_mode_parsing(self, monkeypatch):
        """_is_live_mode 大小写/空白容错，默认 paper（最安全侧）。

        F17（OPEN-2026-0831-18）：env 直写改 monkeypatch 自动还原。
        """
        spec = ilu.spec_from_file_location("master_engine", os.path.join(ROOT, "engine.py"))
        m = ilu.module_from_spec(spec)
        # 仅导入模块对象以取函数，不执行副作用重的部分
        spec.loader.exec_module(m)

        for val in ["live", "LIVE", " live "]:
            monkeypatch.setenv("TRADE_MODE", val)
            assert m._is_live_mode() is True, f"TRADE_MODE={val!r} 应判定为 live"
        for val in ["paper", "", "sim", "PAPER"]:
            monkeypatch.setenv("TRADE_MODE", val)
            assert m._is_live_mode() is False, f"TRADE_MODE={val!r} 应判定为非 live"
        monkeypatch.delenv("TRADE_MODE", raising=False)
        assert m._is_live_mode() is False, "未设置 TRADE_MODE 时应按 paper 处理"

    def test_live_degrade_blocked_before_execution(self, monkeypatch, tmp_path):
        """live + PORTFOLIO 失败 → 管线终止，EXECUTION **从未被调用**。

        端到端走真实 run_pipeline 的降级分支（不是复刻逻辑）：
        patch execute_stage 让 PORTFOLIO 返回 False，然后断言 EXECUTION
        不在调用列表中。若撤销修复，EXECUTION 会被调用 → 本测试失败。
        """
        spec = ilu.spec_from_file_location("master_engine_c1", os.path.join(ROOT, "engine.py"))
        m = ilu.module_from_spec(spec)
        spec.loader.exec_module(m)

        monkeypatch.setenv("TRADE_MODE", "live")
        monkeypatch.setattr(m, "ARCHIVE_DIR", str(tmp_path / "archive"))
        monkeypatch.setattr(m, "LOG_DIR", str(tmp_path / "logs"))

        eng = m.MasterEngine()
        ctx = m.Context()
        ctx.task_id = "c1-live-test"
        ctx.stock_pool = ["600000.SH"]
        ctx.target_stages = ["DATA", "FACTOR", "MODEL", "BACKTEST", "PORTFOLIO", "EXECUTION", "REPORT"]

        called = []

        def fake_execute_stage(stage, step_num):
            called.append(stage)
            # 只让 PORTFOLIO 失败（风控/组合优化失败），其余放行
            return stage != "PORTFOLIO"

        monkeypatch.setattr(eng, "execute_stage", fake_execute_stage)
        monkeypatch.setattr(eng, "_generate_summary", lambda: "")
        monkeypatch.setattr(eng, "_git_tracker", None)

        result = eng.run_pipeline(ctx=ctx)

        assert "PORTFOLIO" in called, "PORTFOLIO 应已执行（本次失败源）"
        assert "EXECUTION" not in called, (
            "live 实盘下 PORTFOLIO 失败后不得进入 EXECUTION（Critical-1）——否则是以未经风控验证的权重真实下单"
        )
        assert result["success"] is False

    def test_paper_degrade_still_continues(self, monkeypatch, tmp_path):
        """paper + 同样的 PORTFOLIO 失败 → 保持既有降级行为，EXECUTION 仍被调用。

        这是 Critical-1 的对照组：证明拦截只在 live 生效，未误伤 paper。
        """
        spec = ilu.spec_from_file_location("master_engine_c1b", os.path.join(ROOT, "engine.py"))
        m = ilu.module_from_spec(spec)
        spec.loader.exec_module(m)

        monkeypatch.setenv("TRADE_MODE", "paper")
        monkeypatch.setattr(m, "ARCHIVE_DIR", str(tmp_path / "archive2"))
        monkeypatch.setattr(m, "LOG_DIR", str(tmp_path / "logs2"))

        eng = m.MasterEngine()
        ctx = m.Context()
        ctx.task_id = "c1-paper-test"
        ctx.stock_pool = ["600000.SH"]
        ctx.target_stages = ["DATA", "FACTOR", "MODEL", "BACKTEST", "PORTFOLIO", "EXECUTION", "REPORT"]

        called = []

        def fake_execute_stage(stage, step_num):
            called.append(stage)
            return stage != "PORTFOLIO"

        monkeypatch.setattr(eng, "execute_stage", fake_execute_stage)
        monkeypatch.setattr(eng, "_generate_summary", lambda: "")
        monkeypatch.setattr(eng, "_git_tracker", None)

        eng.run_pipeline(ctx=ctx)

        assert "PORTFOLIO" in called
        assert "EXECUTION" in called, "paper 下必须保持既有降级行为（降级不阻断后续阶段）"


# ============================================================================
# High-4：live 显式确认闸门
# ============================================================================


class TestLiveConfirmGate:
    """live 下单必须显式确认；未确认即拒单，且提供可读摘要。"""

    def test_live_without_confirm_rejects_order(self, exec_modules, tmp_path, monkeypatch):
        """live 未确认 → 拒单，且不触达 send_order。"""
        engine = exec_modules["engine"]
        monkeypatch.setattr(engine, "TRADE_MODE", "live")
        monkeypatch.setattr(engine, "TRADE_BACKEND", "xtquant")
        monkeypatch.delenv("LIVE_CONFIRM_TOKEN", raising=False)

        portfolio = _write_portfolio(tmp_path, {"600000.SH": 0.01})
        fake_exec = mock.MagicMock()
        fake_exec.connect.return_value = True
        fake_exec.get_quotes.return_value = {
            "600000.SH": {"last": 10.0, "pre_close": 10.0, "volume": 1000, "paused": False}
        }
        fake_exec.query_account.return_value = {
            "total_assets": 1_000_000,
            "available_cash": 900_000,
            "account_id": "TEST-ACC",
        }

        with _patch_live_executor(engine, fake_exec):
            result = engine.run(MockContext({"PORTFOLIO": portfolio}))

        assert result["success"] is False
        assert result["metadata"].get("confirm_required") is True
        fake_exec.send_order.assert_not_called()

    def test_live_with_confirm_allows_order(self, exec_modules, tmp_path, monkeypatch):
        """live 已确认 → 允许下单（闸门不是永久阻断）。"""
        engine = exec_modules["engine"]
        monkeypatch.setattr(engine, "TRADE_MODE", "live")
        monkeypatch.setattr(engine, "TRADE_BACKEND", "xtquant")
        monkeypatch.setenv("LIVE_CONFIRM_TOKEN", "yes-i-confirm")

        portfolio = _write_portfolio(tmp_path, {"600000.SH": 0.005})
        fake_exec = mock.MagicMock()
        fake_exec.connect.return_value = True
        fake_exec.get_quotes.return_value = {
            "600000.SH": {"last": 10.0, "pre_close": 10.0, "volume": 1000, "paused": False}
        }
        fake_exec.query_account.return_value = {
            "total_assets": 1_000_000,
            "available_cash": 900_000,
            "account_id": "TEST-ACC",
        }
        fake_exec.sync_positions.return_value = []
        fake_exec.send_order.return_value = {"success": True}

        with _patch_live_executor(engine, fake_exec):
            result = engine.run(MockContext({"PORTFOLIO": portfolio}))

        assert result["success"] is True, f"已确认应放行，实际: {result.get('error')}"

    def test_summary_contains_account_and_orders(self, exec_modules):
        """摘要必须含账户/资金/标的/预估金额（缺项显式标注而非省略）。"""
        engine = exec_modules["engine"]
        summary = engine._build_live_order_summary(
            [{"code": "600000.SH", "side": "buy", "volume": 1000, "price": 10.0}],
            {"600000.SH": 10.0},
            {"total_assets": 1_000_000, "available_cash": 900_000, "account_id": "ACC-1"},
            backend="xtquant",
        )
        assert "ACC-1" in summary
        assert "600000.SH" in summary
        assert "1,000" in summary  # 数量
        assert "10,000.00" in summary  # 预估金额
        assert "xtquant" in summary

    def test_summary_handles_missing_account_gracefully(self, exec_modules):
        """账户信息缺失时显式标注，不臆造数字。"""
        engine = exec_modules["engine"]
        summary = engine._build_live_order_summary(
            [{"code": "600000.SH", "side": "buy", "volume": 100, "price": 5.0}],
            {},
            {},
        )
        assert "[未提供]" in summary
        assert "600000.SH" in summary

    def test_paper_never_requires_confirm(self, exec_modules, tmp_path, monkeypatch):
        """paper 不要求确认（保持既有默认行为）。"""
        engine = exec_modules["engine"]
        monkeypatch.setattr(engine, "TRADE_MODE", "paper")
        monkeypatch.delenv("LIVE_CONFIRM_TOKEN", raising=False)

        portfolio = _write_portfolio(tmp_path, {"600000.SH": 0.05})
        result = engine.run(MockContext({"PORTFOLIO": portfolio}))
        assert result["success"] is True
        assert result["metadata"]["mode"] == "paper"


# ============================================================================
# 变异测试护栏说明
# ============================================================================
MUTATION_NOTES = """
变异测试护栏（证明断言非空洞）—— **实测结果，非预期值**：

| # | 变异操作 | 实测失败数 | 判定 |
|---|----------|-----------|------|
| 1 | 撤销 Critical-2 实时取价块（`if mode == "live"` → 永假） | **5 failed** | ✅ 杀死 |
| 2 | 复活 live 路径的 10 元兜底 | **2 failed** | ✅ 杀死 |
| 3 | 撤销 High-4 确认闸门（`if not _live_confirm_granted()` → `if False`） | **1 failed** | ✅ 杀死 |
| 4 | 撤销 Critical-1 live 降级拦截 | **1 failed** | ✅ 杀死（见下方教训） |

**关键教训（务必读完再改动本文件）**：
    变异 4 首次施加时**存活**（15 passed，测试全绿却修复已被移除）——因为初版
    `test_live_degrade_blocked_before_execution` 只是**在测试里复刻了一遍判断逻辑**
    （`if _is_live_mode() and "EXECUTION" in target_stages: ...`），
    根本没跑真实的 run_pipeline 分支。这类"自证式断言"是无效护栏：
    它验证的是测试自己的代码，不是被测代码。

    修正方式：改为 patch `execute_stage` 后调用真实 `run_pipeline`，
    断言 EXECUTION **不在被调用列表**中。修正后变异 4 被杀死。

    同一教训也适用于其他用例——本文件所有断言均须"打穿到真实代码路径"，
    禁止在测试内重写业务判断。

**另一条实测收获**：
    端到端跑通 Critical-1 分支时，测试直接暴露了我实现里的
    `NameError: name 'STATE_FAILED' is not defined`（该常量未从 scripts.fsm 导入）。
    这是纯静态检查不会报、只有真跑该分支才会炸的缺陷——再次印证
    "必须打穿到真实代码路径"的价值。

复核方式：按上表 4 点逐一撤销修复并重跑本文件，确认失败数与「实测失败数」一致后还原。
"""


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
