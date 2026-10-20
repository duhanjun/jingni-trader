"""BUG-5 稀疏特征列防御回归测试（2026-10-14 用户反馈）。

缺陷：strategy-model-engine 只滤全 NaN 列后对全部特征做行级 dropna，
任一准全 NaN 稀疏列（实测 wq_101_96 NaN 99.9%、turnover_5d/size/lncap
~99.5%）即把样本交集清零（0 样本 → sklearn 报
``Input data must be 2 dimensional and non empty``）。

修复：``_filter_sparse_features`` 剔除缺失率 > 阈值（默认 0.6，可经
``MODEL_MAX_MISSING_RATIO`` 覆盖）的特征列。

不 mock sklearn/joblib/mlflow（与 test_model_persistence.py 同源加载模式）：
端到端用例用真实 RandomForest 完成「稀疏列被剔除后样本存活」验证。
"""

from __future__ import annotations

import os
import sys
import importlib.util as ilu
from unittest import mock

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
STRATEGY_ENGINE_DIR = os.path.join(ROOT, "skills", "strategy-model-engine")
STRATEGY_ENGINE_PATH = os.path.join(STRATEGY_ENGINE_DIR, "engine.py")


def _load_strategy_engine_module():
    """显式加载 strategy-model-engine/engine.py 为独立模块（不 mock 重型依赖）。"""
    saved = {k: sys.modules.get(k) for k in list(sys.modules.keys()) if k == "scripts" or k.startswith("scripts.")}
    for key in list(sys.modules.keys()):
        if key == "scripts" or key.startswith("scripts."):
            sys.modules.pop(key, None)

    scripts_dir = os.path.join(STRATEGY_ENGINE_DIR, "scripts")
    init_py = os.path.join(scripts_dir, "__init__.py")
    if os.path.exists(init_py):
        spec = ilu.spec_from_file_location(
            "scripts",
            init_py,
            submodule_search_locations=[scripts_dir],
        )
        pkg = ilu.module_from_spec(spec)
        sys.modules["scripts"] = pkg
        spec.loader.exec_module(pkg)

    # 撤销全局 conftest 对 sklearn/joblib 的 MagicMock 替换（真实训练需要）
    for _real in (
        "sklearn",
        "sklearn.linear_model",
        "sklearn.ensemble",
        "sklearn.model_selection",
        "joblib",
        "mlflow",
        "lightgbm",
        "catboost",
        "talib",
        "pandas_ta",
    ):
        sys.modules.pop(_real, None)

    try:
        spec = ilu.spec_from_file_location("strategy_model_engine_engine", STRATEGY_ENGINE_PATH)
        mod = ilu.module_from_spec(spec)
        sys.modules["strategy_model_engine_engine"] = mod
        spec.loader.exec_module(mod)
        return mod
    finally:
        for key in list(sys.modules.keys()):
            if key == "scripts" or key.startswith("scripts."):
                sys.modules.pop(key, None)
        for k, v in saved.items():
            if v is not None:
                sys.modules[k] = v


def _panel_with_sparse_cols(n_codes=4, n_dates=60, seed=3):
    """构造含稀疏列的因子面板：f0-f2 正常 / sparse_99 99% NaN / sparse_90 90% NaN / allnan 全 NaN。"""
    rng = np.random.RandomState(seed)
    codes = [f"00000{i}.SZ" for i in range(n_codes)]
    dates = pd.date_range("2024-01-01", periods=n_dates, freq="D")
    n = n_codes * n_dates
    factor_df = pd.DataFrame(
        {
            "code": np.repeat(codes, n_dates),
            "date": np.tile(dates, n_codes),
            "f0": rng.normal(0, 1, n),
            "f1": rng.normal(0, 1, n),
            "f2": rng.normal(0, 1, n),
        }
    )
    # sparse_99：99% NaN（仅前 1% 行有值）——报告实测形态
    sparse_99 = np.full(n, np.nan)
    sparse_99[: max(1, n // 100)] = rng.normal(0, 1, max(1, n // 100))
    factor_df["sparse_99"] = sparse_99
    # sparse_90：90% NaN（阈值边界区分用）
    sparse_90 = np.full(n, np.nan)
    sparse_90[: max(1, n // 10)] = rng.normal(0, 1, max(1, n // 10))
    factor_df["sparse_90"] = sparse_90
    # allnan：全 NaN（既有逻辑应剔除）
    factor_df["allnan"] = np.nan
    feature_cols = ["f0", "f1", "f2", "sparse_99", "sparse_90", "allnan"]
    price_df = factor_df[["code", "date"]].copy()
    price_df["close"] = 10.0 + rng.normal(0, 1, n).cumsum() * 0.01
    return factor_df, price_df, feature_cols


@pytest.mark.skill_strategy_model_engine
class TestSparseFeatureDefense:
    def test_default_threshold_filters_sparse_and_allnan(self):
        """默认阈值 0.6：99%/90% NaN 列与全 NaN 列被剔，正常列全保留、顺序不变。"""
        strategy_mod = _load_strategy_engine_module()
        factor_df, _, feature_cols = _panel_with_sparse_cols()
        filtered, removed = strategy_mod._filter_sparse_features(factor_df, feature_cols, 0.6)
        assert filtered == ["f0", "f1", "f2"], f"应仅剩正常列，实得 {filtered}"
        # removed 契约：仅含缺失率超阈值剔除的列；allnan 在全 NaN 过滤阶段已剔除、不重复计入
        assert removed == ["sparse_90", "sparse_99"], f"剔除清单异常: {removed}"
        assert "allnan" not in filtered

    def test_higher_threshold_keeps_moderate_sparse(self):
        """阈值 0.95：90% NaN 列保留、99% NaN 列仍被剔（阈值可配生效）。"""
        strategy_mod = _load_strategy_engine_module()
        factor_df, _, feature_cols = _panel_with_sparse_cols()
        filtered, removed = strategy_mod._filter_sparse_features(factor_df, feature_cols, 0.95)
        assert "sparse_90" in filtered, "阈值调高后 90% NaN 列应保留"
        assert "sparse_99" not in filtered
        assert "allnan" not in filtered
        assert set(removed) == {"sparse_99"}

    def test_ratio_at_one_disables_sparse_filter(self):
        """阈值 >=1.0 关闭稀疏过滤（仅保留全 NaN 过滤），供下游显式接管。"""
        strategy_mod = _load_strategy_engine_module()
        factor_df, _, feature_cols = _panel_with_sparse_cols()
        filtered, removed = strategy_mod._filter_sparse_features(factor_df, feature_cols, 1.0)
        assert "sparse_99" in filtered and "sparse_90" in filtered
        assert "allnan" not in filtered, "全 NaN 过滤仍须生效"
        assert removed == []

    def test_sparse_column_zeroes_samples_without_defense(self):
        """阴性对照：稀疏列不剔除时 prepare_data 行级 dropna 确实清零样本（缺陷机理钉）。"""
        strategy_mod = _load_strategy_engine_module()
        engine = strategy_mod.ModelEngine()
        factor_df, price_df, feature_cols = _panel_with_sparse_cols()
        with pytest.raises(Exception):
            # 缺陷机理：全部特征（含 sparse_99/allnan）行级 dropna → 0 样本 → 下游崩
            X, y, dates, codes = engine.prepare_data(factor_df, price_df, feature_cols)
            assert len(X) > 0, "若未清零则本阴性对照前提不成立"
        # 修复路径：剔除后同函数正常出样本
        filtered, _ = strategy_mod._filter_sparse_features(factor_df, feature_cols, 0.6)
        X2, y2, dates2, codes2 = engine.prepare_data(factor_df, price_df, filtered)
        assert len(X2) > 0, "剔除稀疏列后必须产出样本"
        assert list(X2.columns) == filtered

    def test_run_filters_sparse_columns_end_to_end(self, monkeypatch, tmp_path):
        """run(ctx) 端到端：含 99% NaN 列的因子面板正常训练落盘（修复前 0 样本崩溃）。"""
        # MODEL_DIR 是 config.py 读取的环境变量名（QUANT_MODEL_DIR 不生效，实测踩坑）
        monkeypatch.setenv("MODEL_DIR", str(tmp_path))
        # 强制 RandomForest：规避 lightgbm 原生扩展混合加载问题（OPEN-2026-0814-13）
        monkeypatch.setenv("MODEL_TYPE", "random_forest")
        # 缩短 optuna 调参：本测试验证稀疏列过滤链路，不验证调参质量
        monkeypatch.setenv("OPTUNA_TRIALS", "3")
        strategy_mod = _load_strategy_engine_module()

        factor_df, price_df, _ = _panel_with_sparse_cols()
        factor_path = os.path.join(str(tmp_path), "factor.parquet")
        data_path = os.path.join(str(tmp_path), "data.parquet")
        factor_df.to_parquet(factor_path)
        price_df.to_parquet(data_path)

        ctx = mock.MagicMock()
        ctx.task_id = "test_sparse_defense"
        ctx.get_artifact = lambda name: {"FACTOR": factor_path, "DATA": data_path}.get(name)

        result = strategy_mod.run(ctx)
        assert result.get("success") is True, f"run 应成功，实得 error={result.get('error')!r}"
        # strategy_factors.json 不得包含稀疏列（M4 清单口径）
        sf_path = os.path.join(str(tmp_path), "strategy_factors.json")
        assert os.path.exists(sf_path), "策略因子清单未落盘"
        import json

        with open(sf_path, encoding="utf-8") as f:
            sf = json.load(f)
        names = [x["name"] for x in sf.get("factors", [])]
        assert "sparse_99" not in names and "allnan" not in names, f"稀疏列泄漏进策略因子清单: {names}"
        assert {"f0", "f1", "f2"}.issubset(set(names)), f"正常列缺失: {names}"


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
