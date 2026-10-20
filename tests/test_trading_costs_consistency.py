"""P0-B/High-5：跨引擎成本参数一致性测试（REQ-2026-08-28-jt-improve）。

目的：
    回测侧与执行侧此前各自 os.environ.get 同一组成本变量，靠"同名环境变量"
    隐式耦合，无共享定义、无一致性断言——任何单侧改动都会造成回测↔实盘
    成本口径静默漂移，且现有测试不会捕获。

    本文件把该耦合显式化为断言：两侧必须解析出**完全相同**的成本参数。

为何这样测（变异护栏）：
    - 只比对数值：任何一侧改默认值/改环境变量解析顺序都会被捕获。
    - 同时验证「环境变量覆盖在两侧一致生效」：若某侧绕过共享模块自行读取，
      环境变量变化时两侧会分歧，被 test_env_override_consistent 捕获。
"""

from __future__ import annotations

import os
import sys
import importlib.util as ilu

import pytest


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COST_KEYS = ["COMMISSION_RATE", "MIN_COMMISSION", "STAMP_TAX_RATE", "TRANSFER_FEE_RATE", "SLIPPAGE"]


def _load_module(name: str, path: str):
    spec = ilu.spec_from_file_location(name, path)
    mod = ilu.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def cost_modules(monkeypatch):
    """加载共享成本模块与两侧引擎 config（scripts 包指向 A 树主 scripts）。"""
    main_scripts = os.path.join(ROOT, "scripts")
    monkeypatch.syspath_prepend(ROOT)

    # 注册主 scripts 包（trading_costs 位于此）
    for key in list(sys.modules.keys()):
        if key == "scripts" or key.startswith("scripts."):
            sys.modules.pop(key, None)

    init_py = os.path.join(main_scripts, "__init__.py")
    spec = ilu.spec_from_file_location("scripts", init_py, submodule_search_locations=[main_scripts])
    pkg = ilu.module_from_spec(spec)
    sys.modules["scripts"] = pkg
    spec.loader.exec_module(pkg)

    costs = _load_module("scripts.trading_costs", os.path.join(main_scripts, "trading_costs.py"))

    bt = _load_module("bt_cfg", os.path.join(ROOT, "skills", "backtest-engine", "scripts", "config.py"))
    ex = _load_module(
        "ex_cfg",
        os.path.join(ROOT, "skills", "execution-monitor-engine", "scripts", "config.py"),
    )
    return {"costs": costs, "backtest": bt, "execution": ex}


class TestSingleSourceOfTruth:
    """两侧成本参数必须逐项相等。"""

    def test_shared_module_provides_all_keys(self, cost_modules):
        snap = cost_modules["costs"].snapshot()
        assert set(snap) == set(COST_KEYS), f"共享模块应提供全部 {COST_KEYS}"

    @pytest.mark.parametrize("key", COST_KEYS)
    def test_backtest_matches_execution(self, cost_modules, key):
        """回测侧与执行侧同一参数必须相等。"""
        bt_val = getattr(cost_modules["backtest"], key)
        ex_val = getattr(cost_modules["execution"], key)
        assert bt_val == ex_val, (
            f"成本参数 {key} 跨引擎不一致: 回测={bt_val} 执行={ex_val}。"
            "两侧必须共用 scripts/trading_costs.py 单一事实源。"
        )

    def test_both_sides_read_from_shared_module(self, cost_modules):
        """两侧取值必须来自共享模块（而非各自 os.environ.get）。"""
        shared = cost_modules["costs"]
        for side in ("backtest", "execution"):
            for key in COST_KEYS:
                assert getattr(cost_modules[side], key) == getattr(shared, key), f"{side} 侧 {key} 未取自共享模块"

    def test_env_override_consistent_across_engines(self, monkeypatch):
        """环境变量覆盖时，两侧必须同步生效（证明没有单侧绕过）。"""
        # 用一组与默认值明显不同的值覆盖
        overrides = {
            "COMMISSION_RATE": "0.00077",
            "MIN_COMMISSION": "9.5",
            "STAMP_TAX_RATE": "0.0013",
            "TRANSFER_FEE_RATE": "0.00005",
            "SLIPPAGE": "0.0021",
        }
        for k, v in overrides.items():
            monkeypatch.setenv(k, v)

        main_scripts = os.path.join(ROOT, "scripts")
        monkeypatch.syspath_prepend(ROOT)
        # 清掉全部相关缓存，强制重新解析环境变量（含共享模块与加载器）
        for key in list(sys.modules.keys()):
            if (
                key == "scripts"
                or key.startswith("scripts.")
                or key in ("_load_trading_costs", "_trading_costs_shared")
            ):
                sys.modules.pop(key, None)
        init_py = os.path.join(main_scripts, "__init__.py")
        spec = ilu.spec_from_file_location("scripts", init_py, submodule_search_locations=[main_scripts])
        pkg = ilu.module_from_spec(spec)
        sys.modules["scripts"] = pkg
        spec.loader.exec_module(pkg)
        _load_module("scripts.trading_costs", os.path.join(main_scripts, "trading_costs.py"))

        bt = _load_module("bt_cfg2", os.path.join(ROOT, "skills", "backtest-engine", "scripts", "config.py"))
        ex = _load_module("ex_cfg2", os.path.join(ROOT, "skills", "execution-monitor-engine", "scripts", "config.py"))

        for key, expected in overrides.items():
            expected_val = float(expected)
            assert getattr(bt, key) == pytest.approx(expected_val), f"{key} 回测侧未跟随环境变量"
            assert getattr(ex, key) == pytest.approx(expected_val), f"{key} 执行侧未跟随环境变量"
            assert getattr(bt, key) == getattr(ex, key), f"{key} 环境变量覆盖后两侧分歧"


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
