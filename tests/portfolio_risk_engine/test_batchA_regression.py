"""批次A 回归钉 · OPEN-2026-1008-02（PORTFOLIO 稀疏面板 dropna 全灭）

核验目标：portfolio-risk-engine/engine.py run() 的收益率计算。
缺陷（修复前）：`pivot_close.pct_change().dropna()` 中 dropna 默认 how='any'，
稀疏面板（含整列 NaN 的死列）经 pct_change 后整表大量 NaN → 全表被删 →
伪「收益率数据为空」→ 场景 5-8 在 PORTFOLIO 阶段集体失败。
修复后（CEO 合成方案）：先剔除整列全 NaN 的死列 + 告警；显式 ffill 复现
pandas 2.x 'pad' 语义；再 pct_change(fill_method=None).dropna(how='any')。

钉设计：调用真函数 run(ctx)（ctx 提供 DATA parquet 路径），构造三情形：
  1) 死列（1/5 股票整列 NaN）→ 不应判收益率数据为空
  2) 稠密面板 → 不应判收益率数据为空
  3) 稀疏内部缺失（每日部分缺失、无死列）→ 不应判收益率数据为空
变异承重：将源码回退为 `pivot_close.pct_change().dropna()`（裸）→
死列情形 returns 全空 → run 返回 error=="收益率数据为空" → 本测试（断言 !=）转红。
"""

from __future__ import annotations

import os
import sys
import importlib.util as ilu
from unittest import mock

import pytest
import pandas as pd
import numpy as np


ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PORTFOLIO_ENGINE_DIR = os.path.join(ROOT, "skills", "portfolio-risk-engine")
PORTFOLIO_ENGINE_PATH = os.path.join(PORTFOLIO_ENGINE_DIR, "engine.py")


def _load_portfolio_module():
    """显式加载 portfolio-risk-engine/engine.py 为独立模块（复用 reports_engine 模式）。"""
    for key in list(sys.modules.keys()):
        if key == "scripts" or key.startswith("scripts."):
            sys.modules.pop(key, None)
    for _m in ("talib", "pandas_ta", "sklearn", "sklearn.linear_model", "sklearn.ensemble", "sklearn.model_selection"):
        if _m not in sys.modules:
            sys.modules[_m] = mock.MagicMock()
    scripts_dir = os.path.join(PORTFOLIO_ENGINE_DIR, "scripts")
    init_py = os.path.join(scripts_dir, "__init__.py")
    spec = ilu.spec_from_file_location("scripts", init_py, submodule_search_locations=[scripts_dir])
    pkg = ilu.module_from_spec(spec)
    sys.modules["scripts"] = pkg
    spec.loader.exec_module(pkg)
    spec = ilu.spec_from_file_location("portfolio_risk_engine", PORTFOLIO_ENGINE_PATH)
    mod = ilu.module_from_spec(spec)
    sys.modules["portfolio_risk_engine"] = mod
    spec.loader.exec_module(mod)
    return mod


class _Ctx:
    """最小 Context：仅提供 get_artifact('DATA') 路径。"""

    def __init__(self, data_path):
        self._art = {"DATA": data_path}
        self.strategy_params = {}
        self.end_date = None

    def get_artifact(self, k):
        return self._art.get(k)


def _write_parquet(path, codes, n_days=30, dead_cols=(), missing_per_day=0, seed=7):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2024-01-02", periods=n_days, freq="B")
    rows = []
    for di, d in enumerate(dates):
        miss = set(rng.choice(len(codes), size=missing_per_day, replace=False)) if missing_per_day else set()
        for si, c in enumerate(codes):
            if c in dead_cols:
                val = np.nan
            elif si in miss:
                val = np.nan
            else:
                val = float(rng.uniform(10.0, 50.0))
            rows.append({"date": d, "code": c, "close": val})
    pd.DataFrame(rows).to_parquet(path, index=False)


def test_dead_column_not_empty_error(tmp_path):
    """情形1：1/5 股票整列 NaN（死列）→ 剔除后管线继续，不判收益率数据为空。"""
    mod = _load_portfolio_module()
    p = tmp_path / "data.parquet"
    _write_parquet(p, [f"00000{i}.SZ" for i in range(1, 6)], dead_cols=("000005.SZ",))
    res = mod.run(_Ctx(str(p)))
    assert res.get("error") != "收益率数据为空", "死列应被剔除，不应判收益率数据为空"
    assert res.get("error") != "全部标的整列缺失有效收盘: ['000005.SZ']", "单只死列不应触发全死亡错误"


def test_dense_panel_not_empty_error(tmp_path):
    """情形2：稠密面板 → 正常。"""
    mod = _load_portfolio_module()
    p = tmp_path / "data.parquet"
    _write_parquet(p, [f"00000{i}.SZ" for i in range(1, 6)])
    res = mod.run(_Ctx(str(p)))
    assert res.get("error") != "收益率数据为空"


def test_sparse_internal_missing_not_empty_error(tmp_path):
    """情形3：稀疏内部缺失（每日部分缺失、无死列）→ ffill 后正常。"""
    mod = _load_portfolio_module()
    p = tmp_path / "data.parquet"
    _write_parquet(p, [f"00000{i}.SZ" for i in range(1, 6)], missing_per_day=2)
    res = mod.run(_Ctx(str(p)))
    assert res.get("error") != "收益率数据为空"
