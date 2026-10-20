"""OPEN-2026-1008-05: IC 分析热路径 groupby 复用回归测试。

策略：
- 复用 conftest 的 fe_scripts_env（factor-engine scripts 隔离）+ sample_panel fixture
- 用改动前生成的 golden fixture（ic_analysis_golden.json）比对，断言输出等价
  （不得在测试中重写被测 IC 算法；golden 由改动前的旧实现离线生成并提交）
- 宽松性能冒烟（避免紧时限 flaky）

回归钉承重：test_ic_analysis_matches_golden 将重构后输出与 golden 逐值比对；
若重构破坏切分复用导致 IC 数值变化，该测试转红（已通过 ad-hoc 变异验证：将
date_groups 替换为空切片后输出为空、与 golden 不符 → 红）。
"""

from __future__ import annotations

import json
import math
import os
import time

import numpy as np
import pandas as pd
import pytest


HERE = os.path.dirname(os.path.abspath(__file__))
GOLDEN = os.path.join(HERE, "ic_analysis_golden.json")


def _load_golden():
    with open(GOLDEN, encoding="utf-8") as f:
        return json.load(f)


def _results_equal(a, b, abs_tol=1e-9):
    if set(a.keys()) != set(b.keys()):
        return False
    for fwd_col in a:
        la, lb = a[fwd_col], b[fwd_col]
        if len(la) != len(lb):
            return False
        for ia, ib in zip(la, lb):
            if ia["factor"] != ib["factor"] or ia["forward_period"] != ib["forward_period"]:
                return False
            for k in ("ic_mean", "ic_std", "ic_ir", "ic_positive_ratio", "ic_t_stat"):
                va, vb = ia[k], ib[k]
                if isinstance(va, float) and isinstance(vb, float):
                    if math.isnan(va) and math.isnan(vb):
                        continue
                    if math.isnan(va) or math.isnan(vb):
                        return False
                    if not math.isclose(va, vb, abs_tol=abs_tol, rel_tol=1e-9):
                        return False
                elif va != vb:
                    return False
    return True


def test_ic_analysis_matches_golden(fe_scripts_env, sample_panel):
    """重构后 IC 输出必须与改动前旧实现等价（golden fixture）。"""
    from scripts.processors.base import ProcessContext
    from scripts.processors.ic_analysis import ICAnalysisProcessor

    factor_df, forward_returns, factor_names = sample_panel
    ctx = ProcessContext(forward_returns=forward_returns, factor_names=factor_names)
    proc = ICAnalysisProcessor(forward_periods=[1, 5, 20], min_count=10)
    proc(factor_df, ctx)
    assert _results_equal(ctx.ic_results, _load_golden()), "重构后 IC 输出必须与旧实现等价"


def test_ic_analysis_perf_smoke(fe_scripts_env):
    """宽松性能冒烟：较大面板应在宽限时间内完成（避免紧时限 flaky）。"""
    from scripts.processors.base import ProcessContext
    from scripts.processors.ic_analysis import ICAnalysisProcessor

    rng = np.random.RandomState(7)
    n_days, n_stocks = 60, 100
    dates = pd.bdate_range("2024-01-01", periods=n_days)
    codes = [f"{i:06d}.SZ" for i in range(n_stocks)]
    rows = []
    for i, d in enumerate(dates):
        for j, c in enumerate(codes):
            rows.append(
                {
                    "code": c,
                    "date": d,
                    "factor_0": rng.normal(0, 1),
                    "factor_1": rng.normal(0, 1),
                }
            )
    factor_df = pd.DataFrame(rows)
    fwd_rows = []
    for c in codes:
        sub = factor_df[factor_df["code"] == c].sort_values("date").copy()
        closes = 10.0 + np.cumsum(rng.normal(0, 0.1, len(sub)))
        # 索引对齐（与 conftest.sample_panel 同因，OPEN-2026-1008-12）：
        # sub 带 factor_df 原始索引，pd.Series(closes) 默认 RangeIndex，直接赋值
        # 会让每行前瞻收益变 NaN，性能冒烟退化为「几乎不计算」的空跑。
        close_series = pd.Series(closes, index=sub.index)
        for p in [1, 5, 20]:
            sub[f"ret_forward_{p}d"] = close_series.shift(-p) / close_series - 1
        fwd_rows.append(sub[["code", "date", "ret_forward_1d", "ret_forward_5d", "ret_forward_20d"]])
    forward_returns = pd.concat(fwd_rows, ignore_index=True)

    ctx = ProcessContext(forward_returns=forward_returns, factor_names=["factor_0", "factor_1"])
    proc = ICAnalysisProcessor(forward_periods=[1, 5, 20], min_count=10)
    t0 = time.monotonic()
    proc(factor_df, ctx)
    elapsed = time.monotonic() - t0
    assert elapsed < 30.0, f"IC 分析耗时异常 {elapsed:.2f}s（应远低于此宽限）"
    assert ctx.ic_results, "应产出 IC 结果"
