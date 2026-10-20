"""OOS 单折 holdout 切分单元测试（REQ-20260923-jt-oos R1）。

覆盖：
1. 比例切分正确性（AC2）：按唯一日期排序，前 ratio 训练 / 后 (1-ratio) 测试，时间不重叠。
2. purge gap 清洗期生效（AC7）：PURGE_GAP_DAYS>0 时训练末与测试首间隔 ≥ gap。
3. 显式日期切分正确性（AC3）：split_date 含之前训练、之后测试。
4. 边界：唯一日期<2 / 任一侧空 ⇒ 返回 None（AC6 降级信号）。
5. 配置解析 _resolve_oos_config：默认开启 / 互斥键合并 / 环境变量覆盖 / 脏数据归一 /
   显式性标记（ratio_explicit / date_explicit，AC3 互斥判据依据）。
6. run() 接线：默认 OOS 返回 scope="oos" + predictions_path（AC1 局部）；
   仅设日期（metadata parse_intent 形态 / env 形态）⇒ success=True 且 predictions 全部 > split_date
   （AC3 验收，修复前 run() 层不可达）；
   互斥配置（metadata / env 双形态）/ 数据不足 ⇒ fail-loud（success=False + 明确 error，不静默全期）。

加载策略：复用 test_purged_split 的 ilu 加载约定（撤销 sklearn mock 污染）。
切分为纯算法，不依赖 sklearn；run() 集成测试才会真正训练模型。
"""

from __future__ import annotations

import os
import sys
import importlib.util as ilu
from datetime import timedelta

import numpy as np
import pandas as pd
import pytest


ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
STRATEGY_ENGINE_DIR = os.path.join(ROOT, "skills", "strategy-model-engine")
STRATEGY_ENGINE_PATH = os.path.join(STRATEGY_ENGINE_DIR, "engine.py")


def _load_strategy_engine_module():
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


def _make_dates(n_codes=5, n_days=120, seed=0):
    """构造 dates Series：每个唯一日期跨多只股票重复（模拟截面）。"""
    rng = np.random.RandomState(seed)
    codes = [f"00000{i}.SZ" for i in range(n_codes)]
    day_list = pd.date_range("2024-01-01", periods=n_days, freq="D")
    rows = []
    for code in codes:
        for d in day_list:
            rows.append(d)
    return pd.Series(rows)


class _FakeCtx:
    """run() 集成测试用的极简 ctx：仅需 get_artifact / metadata / task_id。"""

    def __init__(self, artifacts, metadata):
        self.artifacts = artifacts
        self.metadata = metadata
        self.task_id = "test_oos"

    def get_artifact(self, key):
        return self.artifacts.get(key)


@pytest.mark.skill_strategy_model_engine
class TestOOSHoldoutSplitByRatio:
    """AC2 / AC7：比例切分 + purge gap。"""

    def test_ratio_split_train_test_disjoint_and_proportioned(self, monkeypatch, tmp_path):
        """前 80% / 后 20% 唯一日期；train 与 test 日期集合不相交（AC2）。"""
        monkeypatch.setenv("QUANT_MODEL_DIR", str(tmp_path))
        mod = _load_strategy_engine_module()
        engine = mod.ModelEngine()
        monkeypatch.setattr(mod, "PURGE_GAP_DAYS", 0)

        dates = _make_dates(n_days=120)
        n_dates = dates.nunique()
        res = engine.oos_holdout_split(dates, ratio=0.8)
        assert res is not None, "正常比例切分应返回 (train_idx, test_idx)"
        train_idx, test_idx = res

        train_dates = set(dates.iloc[train_idx].unique())
        test_dates = set(dates.iloc[test_idx].unique())
        assert train_dates.isdisjoint(test_dates)
        # 比例大约 0.8 / 0.2（120 唯一日期：cutoff=round(96)）
        assert len(train_dates) == 96, f"训练应含 96 个唯一日期，实际 {len(train_dates)}"
        assert len(test_dates) == 24, f"测试应含 24 个唯一日期，实际 {len(test_dates)}"

    def test_purge_gap_enforces_minimum_spacing(self, monkeypatch, tmp_path):
        """PURGE_GAP_DAYS>0 时训练末与测试首间隔 ≥ gap（AC7）。"""
        monkeypatch.setenv("QUANT_MODEL_DIR", str(tmp_path))
        mod = _load_strategy_engine_module()
        engine = mod.ModelEngine()
        gap = 5
        monkeypatch.setattr(mod, "PURGE_GAP_DAYS", gap)

        dates = _make_dates(n_days=120)
        train_idx, test_idx = engine.oos_holdout_split(dates, ratio=0.8)
        train_max = dates.iloc[train_idx].max()
        test_min = dates.iloc[test_idx].min()
        delta = (test_min - train_max).days
        assert delta >= gap, f"purge 间隔应 ≥ {gap} 天，实际 {delta} 天"
        # 连续日频数据下，purge 后恰好空出 gap 天（无额外窗口空洞）
        assert delta == gap, f"连续日频下 purged 间隔应恰为 {gap} 天，实际 {delta}"

    def test_gap_zero_no_purge(self, monkeypatch, tmp_path):
        """PURGE_GAP_DAYS=0 时仅按 cutoff 干净切分，间隔为相邻唯一日期（1 天）。"""
        monkeypatch.setenv("QUANT_MODEL_DIR", str(tmp_path))
        mod = _load_strategy_engine_module()
        engine = mod.ModelEngine()
        monkeypatch.setattr(mod, "PURGE_GAP_DAYS", 0)

        dates = _make_dates(n_days=120)
        train_idx, test_idx = engine.oos_holdout_split(dates, ratio=0.8)
        train_max = dates.iloc[train_idx].max()
        test_min = dates.iloc[test_idx].min()
        assert train_max < test_min, "gap=0 时训练最大日期应严格早于测试最小日期"
        assert (test_min - train_max).days == 1, "gap=0 时相邻唯一日期间隔应为 1 天"


@pytest.mark.skill_strategy_model_engine
class TestOOSHoldoutSplitByDate:
    """AC3：显式日期切分。"""

    def test_split_by_explicit_date(self, monkeypatch, tmp_path):
        """split_date（含）之前训练、之后测试；两侧非空。"""
        monkeypatch.setenv("QUANT_MODEL_DIR", str(tmp_path))
        mod = _load_strategy_engine_module()
        engine = mod.ModelEngine()
        monkeypatch.setattr(mod, "PURGE_GAP_DAYS", 0)

        dates = _make_dates(n_days=120)  # 2024-01-01 .. 2024-04-29
        res = engine.oos_holdout_split_by_date(dates, "2024-03-01")
        assert res is not None
        train_idx, test_idx = res
        train_dates = set(dates.iloc[train_idx].unique())
        test_dates = set(dates.iloc[test_idx].unique())
        assert all(d <= pd.Timestamp("2024-03-01") for d in train_dates)
        assert all(d > pd.Timestamp("2024-03-01") for d in test_dates)
        assert train_dates.isdisjoint(test_dates)
        assert len(train_dates) > 0 and len(test_dates) > 0

    def test_split_date_out_of_range_returns_none(self, monkeypatch, tmp_path):
        """split_date 早于所有日期 ⇒ 测试侧为空 ⇒ 返回 None（AC6 信号）。"""
        monkeypatch.setenv("QUANT_MODEL_DIR", str(tmp_path))
        mod = _load_strategy_engine_module()
        engine = mod.ModelEngine()
        monkeypatch.setattr(mod, "PURGE_GAP_DAYS", 0)

        dates = _make_dates(n_days=120)
        # 早于全部日期：训练含全部、测试为空
        assert engine.oos_holdout_split_by_date(dates, "2000-01-01") is None
        # 晚于全部日期：训练为空、测试含全部
        assert engine.oos_holdout_split_by_date(dates, "2999-01-01") is None


@pytest.mark.skill_strategy_model_engine
class TestOOSHoldoutSplitInsufficient:
    """AC6：数据不足降级信号（返回 None）。"""

    def test_fewer_than_two_unique_dates_returns_none(self, monkeypatch, tmp_path):
        monkeypatch.setenv("QUANT_MODEL_DIR", str(tmp_path))
        mod = _load_strategy_engine_module()
        engine = mod.ModelEngine()
        monkeypatch.setattr(mod, "PURGE_GAP_DAYS", 2)

        single = pd.Series(pd.date_range("2024-01-01", periods=1, freq="D"))
        assert engine.oos_holdout_split(single, ratio=0.8) is None

    def test_extreme_ratio_empties_one_side(self, monkeypatch, tmp_path):
        """ratio=1.0 ⇒ 测试侧空；ratio=0.0 ⇒ 训练侧空；均返回 None。"""
        monkeypatch.setenv("QUANT_MODEL_DIR", str(tmp_path))
        mod = _load_strategy_engine_module()
        engine = mod.ModelEngine()
        monkeypatch.setattr(mod, "PURGE_GAP_DAYS", 2)

        dates = _make_dates(n_days=120)
        assert engine.oos_holdout_split(dates, ratio=1.0) is None
        assert engine.oos_holdout_split(dates, ratio=0.0) is None


@pytest.mark.skill_strategy_model_engine
class TestResolveOOSConfig:
    """配置解析健壮性（R1/R4）。"""

    def test_default_enabled_and_ratio(self, monkeypatch, tmp_path):
        mod = _load_strategy_engine_module()
        ctx = _FakeCtx({}, {})
        cfg = mod._resolve_oos_config(ctx)
        assert cfg["enabled"] is True
        assert cfg["split_ratio"] == 0.8
        assert cfg["split_date"] is None
        # 无任何用户配置 ⇒ 双显式性标记均为 False（互斥不触发）
        assert cfg["ratio_explicit"] is False
        assert cfg["date_explicit"] is False

    def test_explicit_config_merged(self, monkeypatch, tmp_path):
        mod = _load_strategy_engine_module()
        ctx = _FakeCtx({}, {"OOS": {"enabled": True, "split_ratio": 0.7, "split_date": "2024-05-01"}})
        cfg = mod._resolve_oos_config(ctx)
        # 互斥键同时携带（run() 内部做互斥校验报错）；配置解析层只负责合并归一
        assert cfg["enabled"] is True
        assert abs(cfg["split_ratio"] - 0.7) < 1e-9
        assert cfg["split_date"] == "2024-05-01"
        # 双显式配置 ⇒ 双标记 True（互斥判据输入）
        assert cfg["ratio_explicit"] is True
        assert cfg["date_explicit"] is True

    def test_parse_intent_form_ratio_none_date_set(self, monkeypatch, tmp_path):
        """AC3 回归钉：parse_intent 真实形态（仅设日期、ratio=None）⇒ 仅 date 显式。

        修复前该形态被 ratio 归一化（None→0.8）后误判互斥，by_date 分支不可达。
        """
        monkeypatch.delenv("OOS_SPLIT_RATIO", raising=False)
        monkeypatch.delenv("OOS_SPLIT_DATE", raising=False)
        mod = _load_strategy_engine_module()
        ctx = _FakeCtx({}, {"OOS": {"enabled": True, "split_ratio": None, "split_date": "2024-03-01"}})
        cfg = mod._resolve_oos_config(ctx)
        assert cfg["ratio_explicit"] is False, "parse_intent 默认 None 不算显式配置"
        assert cfg["date_explicit"] is True
        # 比例值仍归一回落 0.8（供比例分支兜底），但不参与互斥判定
        assert cfg["split_ratio"] == 0.8
        assert cfg["split_date"] == "2024-03-01"

    def test_env_illegal_ratio_not_explicit(self, monkeypatch, tmp_path):
        """OPEN-2026-0923-04① 回归钉：env 非法 OOS_SPLIT_RATIO 不算显式配置。

        修复前：互斥判据按 env 存在性判 ratio_explicit=True，env 非法值 + DATE
        会误报「RATIO 与 DATE 互斥」而非「RATIO 非法回落默认」。
        语义分工（与 metadata 非法值对照）：env 非法 = parse_intent 视为未配置
        → 不显式；metadata 显式垃圾 = fail-loud 仍算显式（见 test_dirty_ratio_falls_back）。
        """
        for bad in ("abc", "1.5", "0", "-0.3"):
            monkeypatch.setenv("OOS_SPLIT_RATIO", bad)
            monkeypatch.setenv("OOS_SPLIT_DATE", "2024-03-01")
            mod = _load_strategy_engine_module()
            ctx = _FakeCtx({}, {})
            cfg = mod._resolve_oos_config(ctx)
            assert cfg["ratio_explicit"] is False, f"env 非法值 {bad!r} 不应算显式"
            assert cfg["date_explicit"] is True, "DATE 合法设置应保持显式"
            assert cfg["split_ratio"] == 0.8, f"env 非法值 {bad!r} 应回落默认 0.8"
            assert cfg["split_date"] == "2024-03-01"

    def test_env_override(self, monkeypatch, tmp_path):
        monkeypatch.setenv("OOS_SPLIT_RATIO", "0.6")
        monkeypatch.setenv("OOS_SPLIT_DATE", "2024-06-01")
        monkeypatch.setenv("OOS_ENABLED", "false")
        mod = _load_strategy_engine_module()
        ctx = _FakeCtx({}, {})
        cfg = mod._resolve_oos_config(ctx)
        assert cfg["enabled"] is False
        assert abs(cfg["split_ratio"] - 0.6) < 1e-9
        assert cfg["split_date"] == "2024-06-01"
        # env 显式设置 ⇒ 双标记 True
        assert cfg["ratio_explicit"] is True
        assert cfg["date_explicit"] is True

    def test_env_date_only_ratio_not_explicit(self, monkeypatch, tmp_path):
        """仅 env 设日期（probe2 AC3_splitdate 形态）⇒ 仅 date 显式。"""
        monkeypatch.delenv("OOS_SPLIT_RATIO", raising=False)
        monkeypatch.setenv("OOS_SPLIT_DATE", "2024-03-01")
        mod = _load_strategy_engine_module()
        ctx = _FakeCtx({}, {})
        cfg = mod._resolve_oos_config(ctx)
        assert cfg["ratio_explicit"] is False
        assert cfg["date_explicit"] is True
        assert cfg["split_date"] == "2024-03-01"

    def test_dirty_ratio_falls_back(self, monkeypatch, tmp_path):
        mod = _load_strategy_engine_module()
        ctx = _FakeCtx({}, {"OOS": {"split_ratio": "not-a-number"}})
        cfg = mod._resolve_oos_config(ctx)
        # 非法 ratio 回落默认 0.8，不抛异常
        assert cfg["split_ratio"] == 0.8
        # 非法值仍是用户显式提供 ⇒ 标记 True（fail-loud 语义：歧义配置宁可报互斥不静默吞）
        assert cfg["ratio_explicit"] is True
        assert cfg["date_explicit"] is False


# ---------------------------------------------------------------------------
# run() 集成测试：验证 OOS 接线（默认 scope / 互斥 fail-loud / AC6 fail-loud）
# ---------------------------------------------------------------------------


def _write_synthetic_parquet(tmp_path, n_codes=3, n_days=120):
    """造最小 factor/price parquet，供 run() 集成测试。"""
    rng = np.random.RandomState(7)
    codes = [f"00000{i}.SZ" for i in range(n_codes)]
    day_list = pd.date_range("2024-01-01", periods=n_days, freq="D")
    factor_rows, price_rows = [], []
    for code in codes:
        closes = 10.0 + np.cumsum(rng.randn(n_days))
        for i, d in enumerate(day_list):
            factor_rows.append({"code": code, "date": d, "f1": float(rng.randn())})
            price_rows.append({"code": code, "date": d, "close": float(closes[i])})
    factor_df = pd.DataFrame(factor_rows)
    price_df = pd.DataFrame(price_rows)
    factor_path = os.path.join(str(tmp_path), "factor.parquet")
    price_path = os.path.join(str(tmp_path), "price.parquet")
    factor_df.to_parquet(factor_path, index=False)
    price_df.to_parquet(price_path, index=False)
    return factor_path, price_path


@pytest.mark.skill_strategy_model_engine
class TestRunOOSWiring:
    def test_default_oos_returns_scope_and_predictions(self, monkeypatch, tmp_path):
        """默认配置跑通 run() ⇒ success=True、scope="oos"、predictions_path 非空（AC1 局部）。"""
        monkeypatch.setenv("QUANT_MODEL_DIR", str(tmp_path))
        monkeypatch.setenv("QUANT_WORK_DIR", str(tmp_path))
        mod = _load_strategy_engine_module()
        monkeypatch.setattr(mod, "FORWARD_PERIOD", 5)  # 缩小标签前瞻窗口，提速且保证样本充足

        factor_path, price_path = _write_synthetic_parquet(tmp_path)
        ctx = _FakeCtx(
            {"FACTOR": factor_path, "DATA": price_path},
            {"OOS": {"enabled": True, "split_ratio": 0.8, "split_date": None}},
        )
        result = mod.run(ctx)
        assert result["success"] is True, f"run() 应成功，实际 error={result.get('error')}"
        assert result["metadata"].get("scope") == "oos", "默认 OOS 应标注 scope=oos"
        assert result["metadata"].get("oos_config", {}).get("enabled") is True
        assert result["predictions_path"], "OOS 模式应产出 predictions.parquet"
        # 指标含 OOS 截面 IC（train() 在 test_dates 非空时算 ic）
        assert "ic" in result["metadata"]["metrics"], "OOS 切分应产出 IC 指标"

    def test_mutual_exclusion_fail_loud(self, monkeypatch, tmp_path):
        """split_ratio 与 split_date 同时配置 ⇒ success=False + 互斥 error，不标 scope=oos（AC3）。"""
        monkeypatch.setenv("QUANT_MODEL_DIR", str(tmp_path))
        monkeypatch.setenv("QUANT_WORK_DIR", str(tmp_path))
        mod = _load_strategy_engine_module()
        monkeypatch.setattr(mod, "FORWARD_PERIOD", 5)

        factor_path, price_path = _write_synthetic_parquet(tmp_path)
        ctx = _FakeCtx(
            {"FACTOR": factor_path, "DATA": price_path},
            {"OOS": {"enabled": True, "split_ratio": 0.8, "split_date": "2024-06-01"}},
        )
        result = mod.run(ctx)
        assert result["success"] is False, "互斥配置应 fail-loud"
        assert "互斥" in result["error"], f"error 应说明互斥，实际: {result['error']}"
        assert result["metadata"].get("scope") != "oos", "互斥失败时不标 scope=oos"

    def test_mutual_exclusion_env_form_fail_loud(self, monkeypatch, tmp_path):
        """互斥回归（env 形态，probe2 AC3_mutex 同构）：env 同设 RATIO+DATE ⇒ success=False。"""
        monkeypatch.setenv("QUANT_MODEL_DIR", str(tmp_path))
        monkeypatch.setenv("QUANT_WORK_DIR", str(tmp_path))
        monkeypatch.setenv("OOS_SPLIT_RATIO", "0.8")
        monkeypatch.setenv("OOS_SPLIT_DATE", "2024-03-01")
        mod = _load_strategy_engine_module()
        monkeypatch.setattr(mod, "FORWARD_PERIOD", 5)

        factor_path, price_path = _write_synthetic_parquet(tmp_path)
        ctx = _FakeCtx({"FACTOR": factor_path, "DATA": price_path}, {})
        result = mod.run(ctx)
        assert result["success"] is False, "env 双显式配置应 fail-loud（互斥回归不许破）"
        assert "互斥" in result["error"], f"error 应说明互斥，实际: {result['error']}"
        assert result["metadata"].get("scope") != "oos"

    def test_explicit_date_only_metadata_form_reaches_by_date(self, monkeypatch, tmp_path):
        """AC3 验收（parse_intent 真实形态）：仅设日期 ⇒ run() 层 success=True 且
        predictions 日期全部 > split_date（修复前该路径在 run() 层不可达，by_date 成死代码）。"""
        monkeypatch.setenv("QUANT_MODEL_DIR", str(tmp_path))
        monkeypatch.setenv("QUANT_WORK_DIR", str(tmp_path))
        monkeypatch.delenv("OOS_SPLIT_RATIO", raising=False)
        monkeypatch.delenv("OOS_SPLIT_DATE", raising=False)
        mod = _load_strategy_engine_module()
        monkeypatch.setattr(mod, "FORWARD_PERIOD", 5)

        factor_path, price_path = _write_synthetic_parquet(tmp_path)
        # parse_intent 修复后真实形态：未显式配置 ratio ⇒ None（不再预填 0.8）
        ctx = _FakeCtx(
            {"FACTOR": factor_path, "DATA": price_path},
            {"OOS": {"enabled": True, "split_ratio": None, "split_date": "2024-03-01"}},
        )
        result = mod.run(ctx)
        assert result["success"] is True, f"仅设 split_date 应成功，实际 error={result.get('error')}"
        md = result["metadata"]
        assert md.get("scope") == "oos", "仅设日期应标注 scope=oos"
        assert result["predictions_path"], "仅设日期应产出 predictions.parquet"
        pdf = pd.read_parquet(result["predictions_path"])
        assert len(pdf) > 0, "OOS 窗口 predictions 不应为空"
        pred_dates = pd.to_datetime(pdf["date"])
        split_ts = pd.Timestamp("2024-03-01")
        assert (pred_dates > split_ts).all(), f"predictions 日期应全部 > split_date，实际 min={pred_dates.min()}"
        # 钉住 OOS 窗口首日（合成数据连续日频 ⇒ split 后首个日期为 2024-03-02）：
        # 若 by_date 分支被变异掉（回落按比例切分），窗口首日会后移约一个月 → 此断言变红
        assert pred_dates.min() == pd.Timestamp("2024-03-02"), (
            f"OOS 窗口首日应为 split_date 次日，实际 {pred_dates.min()}"
        )

    def test_explicit_date_only_env_form_reaches_by_date(self, monkeypatch, tmp_path):
        """AC3 验收（env 形态，probe2 AC3_splitdate 同构）：空 metadata + 仅 env 日期 ⇒ 成功。"""
        monkeypatch.setenv("QUANT_MODEL_DIR", str(tmp_path))
        monkeypatch.setenv("QUANT_WORK_DIR", str(tmp_path))
        monkeypatch.delenv("OOS_SPLIT_RATIO", raising=False)
        monkeypatch.setenv("OOS_SPLIT_DATE", "2024-03-01")
        mod = _load_strategy_engine_module()
        monkeypatch.setattr(mod, "FORWARD_PERIOD", 5)

        factor_path, price_path = _write_synthetic_parquet(tmp_path)
        ctx = _FakeCtx({"FACTOR": factor_path, "DATA": price_path}, {})
        result = mod.run(ctx)
        assert result["success"] is True, f"仅 env 设日期应成功，实际 error={result.get('error')}"
        md = result["metadata"]
        assert md.get("scope") == "oos"
        assert result["predictions_path"]
        pdf = pd.read_parquet(result["predictions_path"])
        assert len(pdf) > 0
        pred_dates = pd.to_datetime(pdf["date"])
        assert (pred_dates > pd.Timestamp("2024-03-01")).all(), (
            f"predictions 日期应全部 > split_date，实际 min={pred_dates.min()}"
        )
        # 钉住 OOS 窗口首日（防 by_date 分支被变异后按比例切分假绿）
        assert pred_dates.min() == pd.Timestamp("2024-03-02"), (
            f"OOS 窗口首日应为 split_date 次日，实际 {pred_dates.min()}"
        )

    def test_data_insufficient_fail_loud_not_silent_full(self, monkeypatch, tmp_path):
        """唯一日期不足 ⇒ success=False + 明确 error，不静默全期（AC6）。"""
        monkeypatch.setenv("QUANT_MODEL_DIR", str(tmp_path))
        monkeypatch.setenv("QUANT_WORK_DIR", str(tmp_path))
        mod = _load_strategy_engine_module()
        monkeypatch.setattr(mod, "FORWARD_PERIOD", 5)

        # 仅 1 天数据 → 标签前瞻后全 NaN → dropna 后空 → 唯一日期<2
        rng = np.random.RandomState(7)
        factor_df = pd.DataFrame([{"code": "000001.SZ", "date": pd.Timestamp("2024-01-01"), "f1": float(rng.randn())}])
        price_df = pd.DataFrame([{"code": "000001.SZ", "date": pd.Timestamp("2024-01-01"), "close": 10.0}])
        factor_path = os.path.join(str(tmp_path), "factor.parquet")
        price_path = os.path.join(str(tmp_path), "price.parquet")
        factor_df.to_parquet(factor_path, index=False)
        price_df.to_parquet(price_path, index=False)

        ctx = _FakeCtx(
            {"FACTOR": factor_path, "DATA": price_path},
            {"OOS": {"enabled": True, "split_ratio": 0.8, "split_date": None}},
        )
        result = mod.run(ctx)
        assert result["success"] is False, "数据不足应 fail-loud"
        assert "数据不足" in result["error"], f"error 应说明数据不足，实际: {result['error']}"
        assert result["metadata"].get("scope") != "oos", "数据不足时不标 scope=oos（不伪装全期）"


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
