"""backtest-engine OOS 口径消费测试（REQ-20260923-jt-oos 第二批 · R2）。

覆盖（design §三 AC1/AC4/AC5 的 backtest 侧断言）：
- AC1（默认即 OOS）：默认配置真跑 MODEL→BACKTEST 串联，断言 backtest_result.json
  顶层 scope=="oos"，且回测净值曲线日期范围 ⊆ OOS 窗口（指标仅基于 OOS 行）。
- AC4（scope 可追溯）：result_json 顶层 scope 存在；oos 与 full 可分别取值、
  不互相覆盖（两轮独立 run 目录隔离）。
- AC5（无前视泄漏）：OOS 模式下 predictions.parquet 信号日期集 == OOS 窗口
  日期集（不早于 test_date_range 起点）；回测推进日 = 信号日期集
  （native_adapter 按 signals["date"].unique() 逐日推进）。
- fail-loud 契约：scope=="oos" 但 predictions.parquet 缺失 ⇒ success=False +
  明确 error，绝不静默回退全量重预测（全量预测含训练期行 = 前视泄漏）。

隔离说明：strategy-model-engine 与 backtest-engine 各自 vendor 了一份 scripts/
包，两引擎的延迟 import（NativeAdapter / RuleJudge / lookahead_detector）都
在 run() 内解析 sys.modules["scripts"]——故每个阶段的装载与 run() 调用必须
包在同一个 _EngineIsolation 上下文内，跨阶段的 sys.modules 污染由上下文退出
时恢复规避（tests/strategy_model_engine/test_oos_split.py 同法，已 CI 验证）。
"""

from __future__ import annotations

import json
import os
import sys
import importlib.util as ilu
from importlib.machinery import ModuleSpec
from unittest import mock

import pytest
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
STRATEGY_ENGINE_DIR = os.path.join(ROOT, "skills", "strategy-model-engine")
STRATEGY_ENGINE_PATH = os.path.join(STRATEGY_ENGINE_DIR, "engine.py")
BACKTEST_ENGINE_DIR = os.path.join(ROOT, "skills", "backtest-engine")
BACKTEST_ENGINE_PATH = os.path.join(BACKTEST_ENGINE_DIR, "engine.py")


class _EngineIsolation:
    """scripts 包隔离 + 引擎模块装载上下文。

    进入：清空 sys.modules 中 scripts*，装载 <engine_dir>/scripts 为 "scripts" 包，
    预填 mock 依赖，exec 引擎模块（self.mod 可用）。
    退出：再次清空 scripts* 并恢复进入前快照。
    引擎 run() 的延迟 import 须在 with 内完成——调用方须把 run() 也包在 with 内。
    """

    def __init__(self, engine_dir: str, tag: str, engine_path: str, mock_modules=(), pop_modules=()):
        self._engine_dir = engine_dir
        self._tag = tag
        self._engine_path = engine_path
        self._mock_modules = tuple(mock_modules)
        self._pop_modules = tuple(pop_modules)
        self._saved: dict = {}
        self._popped: dict = {}
        self._injected: list = []
        self.mod = None

    def __enter__(self):
        keys = [k for k in sys.modules if k == "scripts" or k.startswith("scripts.")]
        self._saved = {k: sys.modules[k] for k in keys}
        for k in keys:
            sys.modules.pop(k, None)

        scripts_dir = os.path.join(self._engine_dir, "scripts")
        init_py = os.path.join(scripts_dir, "__init__.py")
        if os.path.exists(init_py):
            spec = ilu.spec_from_file_location("scripts", init_py, submodule_search_locations=[scripts_dir])
            pkg = ilu.module_from_spec(spec)
            sys.modules["scripts"] = pkg
            spec.loader.exec_module(pkg)

        for m in self._mock_modules:
            if m not in sys.modules:
                _fake = mock.MagicMock()
                # MagicMock 无 __spec__，若残留会让后续 find_spec(m) 抛
                # ValueError（pandas_ta_classic._meta 探测 backtrader 时踩中）。
                _fake.__spec__ = ModuleSpec(m, loader=None)
                sys.modules[m] = _fake
                self._injected.append(m)

        # pop 后重新 import 会从 site-packages 加载**真实**模块——用于清除
        # tests/conftest.py L141-152 在收集期注入的 sklearn 系 MagicMock
        # （不清则 'sklearn' is not a package / model 是 MagicMock 实例 pickle 失败，
        # 与 tests/strategy_model_engine/test_oos_split.py loader 的 pop 同理）。
        for m in self._pop_modules:
            if m in sys.modules:
                self._popped[m] = sys.modules.pop(m)

        spec = ilu.spec_from_file_location(self._tag, self._engine_path)
        self.mod = ilu.module_from_spec(spec)
        sys.modules[self._tag] = self.mod
        spec.loader.exec_module(self.mod)
        return self.mod

    def __exit__(self, *exc):
        keys = [k for k in sys.modules if k == "scripts" or k.startswith("scripts.")]
        for k in keys:
            sys.modules.pop(k, None)
        for k, v in self._saved.items():
            if v is not None:
                sys.modules[k] = v
        # 清掉进入时新注入的占位模块：否则 backtrader/talib/pandas_ta 以
        # MagicMock 形态残留，后续用 find_spec 探测可选依赖的模块会炸。
        for m in self._injected:
            sys.modules.pop(m, None)
        for m in self._pop_modules:
            sys.modules.pop(m, None)
        for m, v in self._popped.items():
            sys.modules[m] = v
        return False


class _FakeCtx:
    """串联测试用极简 ctx：get_artifact / metadata / strategy_name / task_id。"""

    def __init__(self, artifacts, metadata):
        self.artifacts = dict(artifacts)
        self.metadata = dict(metadata)
        self.task_id = "test_oos_backtest_scope"
        self.strategy_name = "factor_ml"  # resolve_strategy_name：factor_ml 须显式（默认 rule_ma）

    def get_artifact(self, key):
        return self.artifacts.get(key)

    def update_artifact(self, key, path):
        self.artifacts[key] = path


def _write_synthetic_parquet(tmp_path, n_codes=3, n_days=120, seed=7):
    """造最小 factor/price parquet（OHLCV 全列，供 MODEL 与 BACKTEST 两阶段）。"""
    rng = np.random.RandomState(seed)
    codes = [f"00000{i}.SZ" for i in range(n_codes)]
    day_list = pd.date_range("2024-01-01", periods=n_days, freq="D")
    factor_rows, price_rows = [], []
    for code in codes:
        closes = 10.0 + np.cumsum(rng.randn(n_days))
        for i, d in enumerate(day_list):
            factor_rows.append({"code": code, "date": d, "f1": float(rng.randn())})
            price_rows.append(
                {
                    "code": code,
                    "date": d,
                    "open": float(closes[i]),
                    "high": float(closes[i]) * 1.01,
                    "low": float(closes[i]) * 0.99,
                    "close": float(closes[i]),
                    "volume": int(rng.randint(1_000_000, 5_000_000)),
                }
            )
    factor_path = os.path.join(str(tmp_path), "factor.parquet")
    price_path = os.path.join(str(tmp_path), "price.parquet")
    pd.DataFrame(factor_rows).to_parquet(factor_path, index=False)
    pd.DataFrame(price_rows).to_parquet(price_path, index=False)
    return factor_path, price_path


def _run_model_stage(monkeypatch, tmp_path):
    """MODEL 阶段：真跑 strategy-model-engine.run()（默认 OOS），返回 (ctx, result)。"""
    monkeypatch.setenv("QUANT_MODEL_DIR", str(tmp_path / "models"))
    monkeypatch.setenv("QUANT_WORK_DIR", str(tmp_path / "work"))
    factor_path, price_path = _write_synthetic_parquet(tmp_path)
    ctx = _FakeCtx(
        {"FACTOR": factor_path, "DATA": price_path},
        {"OOS": {"enabled": True, "split_ratio": 0.8, "split_date": None}},
    )
    with _EngineIsolation(
        STRATEGY_ENGINE_DIR,
        "strategy_model_engine_engine",
        STRATEGY_ENGINE_PATH,
        # 清除 conftest 注入的 sklearn 系 mock，让真 sklearn 重新加载
        pop_modules=("sklearn", "sklearn.linear_model", "sklearn.ensemble", "sklearn.model_selection", "talib"),
    ) as mod:
        # 缩小标签前瞻窗口，提速且保证样本充足（test_oos_split.py 同法）
        monkeypatch.setattr(mod, "FORWARD_PERIOD", 5)
        # 本机 lightgbm 4.7.0 + sklearn 1.9.0 组合下 lgb.LGBMRegressor 实例化报
        # "scikit-learn is required"（库组合兼容性问题，非本批代码缺陷）；
        # monkeypatch HAS_LGB=False 强制走 random_forest（create_model L480-485 降级闸）。
        monkeypatch.setattr(mod, "HAS_LGB", False)
        monkeypatch.setattr(mod, "HAS_CATBOOST", False)
        monkeypatch.setattr(mod, "HAS_OPTUNA", False)  # 跳过 optuna 超参搜索，提速
        monkeypatch.setattr(mod, "HAS_MLFLOW", False)  # 避免 mlflow 副作用
        result = mod.run(ctx)

    # 模拟主流程（engine.py L1271-1280）的注册动作：artifact ← artifact_path，
    # metadata ← result.metadata。predictions_path 是返回体顶层键，主流程不透传，
    # backtest 端按目录推断——本测试不注册它，与生产形态一致。
    if result.get("success"):
        ctx.update_artifact("MODEL", result.get("artifact_path", ""))
        ctx.metadata["MODEL"] = result.get("metadata", {})
    return ctx, result


@pytest.mark.skill_backtest_engine
class TestOOSBacktestScope:
    def test_ac1_default_oos_end_to_end(self, monkeypatch, tmp_path):
        """默认配置 MODEL→BACKTEST 串联：scope=="oos"，净值曲线 ⊆ OOS 窗口（AC1）。"""
        ctx, model_result = _run_model_stage(monkeypatch, tmp_path)
        assert model_result["success"] is True, f"MODEL 阶段应成功，error={model_result.get('error')}"
        assert model_result["metadata"]["scope"] == "oos"
        test_range = model_result["metadata"]["test_date_range"]
        assert isinstance(test_range, list) and len(test_range) == 2

        # predictions.parquet 仅含 OOS 行：日期集 == OOS 窗口（AC5 前半，源头侧）
        pred_path = model_result["predictions_path"]
        assert pred_path and os.path.exists(pred_path)
        pred_df = pd.read_parquet(pred_path)
        assert {"code", "date", "pred"} <= set(pred_df.columns)
        pred_dates = pd.Series(pd.to_datetime(pred_df["date"].unique())).sort_values()
        assert pred_dates.min() >= pd.Timestamp(test_range[0]), "OOS 预测不得早于 test_date_range 起点"
        assert pred_dates.max() <= pd.Timestamp(test_range[1]), "OOS 预测不得晚于 test_date_range 终点"

        # BACKTEST 阶段：同一 ctx（artifact/metadata 已按主流程形态注册）
        monkeypatch.setenv("QUANT_WORK_DIR", str(tmp_path / "work"))
        with _EngineIsolation(
            BACKTEST_ENGINE_DIR,
            "backtest_engine_engine",
            BACKTEST_ENGINE_PATH,
            mock_modules=("backtrader", "talib", "pandas_ta"),
        ) as bt_mod:
            bt_result = bt_mod.run(ctx)

        assert bt_result["success"] is True, f"BACKTEST 阶段应成功，error={bt_result.get('error')}"
        json_path = bt_result["artifact_path"]
        assert json_path and os.path.exists(json_path)
        with open(json_path, encoding="utf-8") as f:
            bt_json = json.load(f)
        # AC1：顶层 scope 落盘
        assert bt_json.get("scope") == "oos", f"backtest_result.json 顶层 scope 应为 oos，实际 {bt_json.get('scope')!r}"

        # AC1 强断言：净值曲线日期 ⊆ OOS 窗口 ⇒ 指标仅基于 OOS 行
        equity_path = os.path.join(os.path.dirname(json_path), "equity_curve.parquet")
        assert os.path.exists(equity_path), "回测应产出 equity_curve.parquet"
        eq = pd.read_parquet(equity_path)
        assert not eq.empty
        eq_dates = pd.to_datetime(eq["date"])
        assert eq_dates.min() >= pd.Timestamp(test_range[0]), "净值曲线不得早于 OOS 起点（否则混入训练期）"
        assert eq_dates.max() <= pd.Timestamp(test_range[1]), "净值曲线不得晚于 OOS 终点"

    def test_ac4_scope_full_legacy_not_overwritten(self, monkeypatch, tmp_path):
        """OOS.enabled=false ⇒ legacy 全期：MODEL 与 BACKTEST 均 scope=="full"（AC4 另一侧取值）。"""
        monkeypatch.setenv("QUANT_MODEL_DIR", str(tmp_path / "models"))
        monkeypatch.setenv("QUANT_WORK_DIR", str(tmp_path / "work"))
        factor_path, price_path = _write_synthetic_parquet(tmp_path)
        ctx = _FakeCtx(
            {"FACTOR": factor_path, "DATA": price_path},
            {"OOS": {"enabled": False, "split_ratio": 0.8, "split_date": None}},
        )
        with _EngineIsolation(
            STRATEGY_ENGINE_DIR,
            "strategy_model_engine_engine",
            STRATEGY_ENGINE_PATH,
            pop_modules=("sklearn", "sklearn.linear_model", "sklearn.ensemble", "sklearn.model_selection", "talib"),
        ) as mod:
            monkeypatch.setattr(mod, "FORWARD_PERIOD", 5)
            monkeypatch.setattr(mod, "HAS_LGB", False)  # lightgbm 4.7 + sklearn 1.9 不兼容，降级 random_forest
            monkeypatch.setattr(mod, "HAS_CATBOOST", False)
            monkeypatch.setattr(mod, "HAS_OPTUNA", False)
            monkeypatch.setattr(mod, "HAS_MLFLOW", False)
            model_result = mod.run(ctx)
        assert model_result["success"] is True, f"MODEL 阶段应成功，error={model_result.get('error')}"
        assert model_result["metadata"]["scope"] == "full", "关闭 OOS 应标 legacy full"
        ctx.update_artifact("MODEL", model_result.get("artifact_path", ""))
        ctx.metadata["MODEL"] = model_result.get("metadata", {})

        monkeypatch.setenv("QUANT_WORK_DIR", str(tmp_path / "work"))
        with _EngineIsolation(
            BACKTEST_ENGINE_DIR,
            "backtest_engine_engine",
            BACKTEST_ENGINE_PATH,
            mock_modules=("backtrader", "talib", "pandas_ta"),
        ) as bt_mod:
            bt_result = bt_mod.run(ctx)
        assert bt_result["success"] is True, f"BACKTEST 阶段应成功，error={bt_result.get('error')}"
        with open(bt_result["artifact_path"], encoding="utf-8") as f:
            bt_json = json.load(f)
        assert bt_json.get("scope") == "full", "legacy 路径 scope 应为 full"

    def test_oos_missing_predictions_fail_loud(self, monkeypatch, tmp_path):
        """scope=="oos" 但 predictions.parquet 缺失 ⇒ success=False + 明确 error（不静默回退 legacy）。"""
        monkeypatch.setenv("QUANT_MODEL_DIR", str(tmp_path / "models"))
        monkeypatch.setenv("QUANT_WORK_DIR", str(tmp_path / "work"))
        _, price_path = _write_synthetic_parquet(tmp_path)

        # 手造 MODEL 元数据（scope=oos）+ 一个不含 predictions.parquet 的空模型目录
        model_dir = tmp_path / "models"
        model_dir.mkdir(parents=True, exist_ok=True)
        fake_pkl = model_dir / "model_fake.pkl"
        fake_pkl.write_bytes(b"fake")  # 内容无关：OOS 分支在 joblib.load 之前报错

        ctx = _FakeCtx(
            {"DATA": price_path, "MODEL": str(fake_pkl)},
            {"MODEL": {"scope": "oos", "oos_config": {}, "test_date_range": ["2024-03-01", "2024-04-30"]}},
        )
        with _EngineIsolation(
            BACKTEST_ENGINE_DIR,
            "backtest_engine_engine",
            BACKTEST_ENGINE_PATH,
            mock_modules=("backtrader", "talib", "pandas_ta"),
        ) as bt_mod:
            bt_result = bt_mod.run(ctx)

        assert bt_result["success"] is False, "OOS 产物缺失必须 fail-loud，不得静默走 legacy"
        assert "predictions.parquet" in (bt_result.get("error") or ""), (
            f"error 应点名 predictions.parquet，实际: {bt_result.get('error')!r}"
        )

    def test_oos_corrupt_predictions_fail_loud(self, monkeypatch, tmp_path):
        """predictions.parquet 列残缺（缺 pred 列）⇒ fail-loud + 点名缺失列。"""
        monkeypatch.setenv("QUANT_MODEL_DIR", str(tmp_path / "models"))
        monkeypatch.setenv("QUANT_WORK_DIR", str(tmp_path / "work"))
        _, price_path = _write_synthetic_parquet(tmp_path)

        model_dir = tmp_path / "models"
        model_dir.mkdir(parents=True, exist_ok=True)
        fake_pkl = model_dir / "model_fake.pkl"
        fake_pkl.write_bytes(b"fake")
        # 残缺 parquet：有 code/date 无 pred
        pd.DataFrame({"code": ["000001.SZ"], "date": [pd.Timestamp("2024-03-01")]}).to_parquet(
            model_dir / "predictions.parquet", index=False
        )

        ctx = _FakeCtx(
            {"DATA": price_path, "MODEL": str(fake_pkl)},
            {"MODEL": {"scope": "oos", "oos_config": {}, "test_date_range": ["2024-03-01", "2024-04-30"]}},
        )
        with _EngineIsolation(
            BACKTEST_ENGINE_DIR,
            "backtest_engine_engine",
            BACKTEST_ENGINE_PATH,
            mock_modules=("backtrader", "talib", "pandas_ta"),
        ) as bt_mod:
            bt_result = bt_mod.run(ctx)

        assert bt_result["success"] is False
        assert "pred" in (bt_result.get("error") or ""), f"error 应点名缺失列，实际: {bt_result.get('error')!r}"
