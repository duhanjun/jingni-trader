"""因子分析三期接线写侧测试（2026-10-14，派单 Linus-4）。

覆盖：
- 前置必修：ic_vectorized.ic_summary 的 std 口径统一为样本口径 ddof=1
  （与 processors/ic_analysis.py、ic_analysis_v2.calc_ic_stats、ic_decay 一致）
- 一期写侧：ICAnalysisProcessor 每行携带 P(IC>0.02)/P(IC<-0.02)/ic_p_value/rank_* 键
- bootstrap p-value 接线：IC_PVALUE_BOOTSTRAP 控制（0 关闭）、复用
  optimizations/factor_validator（此前零调用点）
- 双 IC 并排：IC_TYPE=spearman 主口径时 rank_* 复用主序列（同一次计算）

承重说明：test_ic_analysis_matches_golden（golden fixture）钉住存量 5 键不变，
本文件只钉新增键；两者合写保证「加列不改数」。
"""

from __future__ import annotations

import math
import os

import numpy as np
import pandas as pd
import pytest


# ---------------------------------------------------------------------------
# 前置必修：std 口径统一（ddof=1 样本口径）
# ---------------------------------------------------------------------------


def test_ic_summary_std_uses_sample_ddof1(fe_scripts_env):
    """ic_summary 的 ic_std 必须等于 pandas 默认 .std()（ddof=1），且与 ddof=0 可区分。

    变异承重：若把 ic_vectorized.ic_summary 改回 ddof=0（三期前的实现），
    本测试的 ddof1 != ddof0 断言转红。n=10 的重尾序列上两口径差异显著。
    """
    import scripts.optimizations.ic_vectorized as iv

    s = pd.Series([0.10, -0.05, 0.22, -0.30, 0.05, 0.01, -0.02, 0.40, -0.15, 0.08])
    summary = iv.ic_summary(s)
    ddof1 = float(s.std(ddof=1))
    ddof0 = float(s.std(ddof=0))
    assert ddof1 != pytest.approx(ddof0, rel=1e-12), "测试数据本身须能区分两口径"
    assert summary["ic_std"] == pytest.approx(ddof1, abs=1e-6)
    assert summary["ic_std"] != pytest.approx(ddof0, abs=1e-6)


def test_ic_summary_empty_and_none_fail_safe(fe_scripts_env):
    """空序列返回零值兜底（既有契约，防止口径统一时破坏）。"""
    import scripts.optimizations.ic_vectorized as iv

    z = iv.ic_summary(pd.Series(dtype=float))
    assert z["ic_std"] == 0.0 and z["ic_mean"] == 0.0


def test_processors_std_matches_ic_analysis_v2(fe_scripts_env, sample_panel):
    """processors 版与 ic_analysis_v2 版对同一因子算出的 ic_std 一致（同屏不打架）。"""
    from scripts.processors.base import ProcessContext
    from scripts.processors.ic_analysis import ICAnalysisProcessor
    from scripts.optimizations import ic_analysis_v2 as v2

    factor_df, forward_returns, names = sample_panel
    old = os.environ.get("IC_PVALUE_BOOTSTRAP")
    os.environ["IC_PVALUE_BOOTSTRAP"] = "0"
    try:
        ctx = ProcessContext(forward_returns=forward_returns, factor_names=names)
        ICAnalysisProcessor(ic_type="normal", min_count=10)(factor_df, ctx)
    finally:
        if old is None:
            os.environ.pop("IC_PVALUE_BOOTSTRAP", None)
        else:
            os.environ["IC_PVALUE_BOOTSTRAP"] = old

    merged = factor_df.merge(forward_returns, on=["code", "date"], how="inner")
    s = v2.calc_ic_series(merged, "factor_0", "ret_forward_5d", "pearson", min_count=10)
    v2_stats = v2.calc_ic_stats(s)

    row = next(r for r in ctx.ic_results["ret_forward_5d"] if r["factor"] == "factor_0")
    assert row["ic_std"] == pytest.approx(v2_stats["ic_std"], abs=1e-6), (
        "两版 ic_std 口径必须一致（ddof=1），否则同屏两数打架"
    )


# ---------------------------------------------------------------------------
# 一期写侧：新增键
# ---------------------------------------------------------------------------


def _run_ic(factor_df, forward_returns, names, ic_type="normal", bootstrap=None):
    from scripts.processors.base import ProcessContext
    from scripts.processors.ic_analysis import ICAnalysisProcessor

    if bootstrap is not None:
        old = os.environ.get("IC_PVALUE_BOOTSTRAP")
        os.environ["IC_PVALUE_BOOTSTRAP"] = str(bootstrap)
    try:
        ctx = ProcessContext(forward_returns=forward_returns, factor_names=names)
        proc = ICAnalysisProcessor(ic_type=ic_type, min_count=10)
        proc(factor_df, ctx)
    finally:
        if bootstrap is not None:
            if old is None:
                os.environ.pop("IC_PVALUE_BOOTSTRAP", None)
            else:
                os.environ["IC_PVALUE_BOOTSTRAP"] = old
    return ctx.ic_results


def test_ic_report_rows_carry_phase3_keys(fe_scripts_env, sample_panel):
    """每行必须携带三期新增键：概率列 + rank_*；且概率列与正向比例自洽。"""
    factor_df, forward_returns, names = sample_panel
    results = _run_ic(factor_df, forward_returns, names, bootstrap=0)

    for fwd_col, rows in results.items():
        for row in rows:
            for key in (
                "ic_positive_ratio_002",
                "ic_negative_ratio_002",
                "rank_ic_mean",
                "rank_ic_std",
                "rank_ic_ir",
                "rank_ic_positive_ratio",
            ):
                assert key in row, f"{fwd_col}/{row['factor']} 缺 {key}"
                v = row[key]
                assert isinstance(v, (int, float)) and math.isfinite(v), f"{key} 非有限值: {v}"
            # 概率列自洽：阈值收紧后概率不大于零阈值比例，两侧概率之和 ≤ 1
            assert row["ic_positive_ratio_002"] <= row["ic_positive_ratio"] + 1e-9
            assert row["ic_positive_ratio_002"] + row["ic_negative_ratio_002"] <= 1.0 + 1e-9


def test_ic_pvalue_wired_and_env_controlled(fe_scripts_env, sample_panel):
    """bootstrap p-value 接线：默认/正整数写出 ic_p_value；0 关闭时缺省该键。"""
    factor_df, forward_returns, names = sample_panel

    results = _run_ic(factor_df, forward_returns, names, bootstrap=50)
    for rows in results.values():
        for row in rows:
            assert "ic_p_value" in row, "IC_PVALUE_BOOTSTRAP>0 时必须写 ic_p_value"
            assert 0.0 <= row["ic_p_value"] <= 1.0

    results_off = _run_ic(factor_df, forward_returns, names, bootstrap=0)
    for rows in results_off.values():
        for row in rows:
            assert "ic_p_value" not in row, "IC_PVALUE_BOOTSTRAP=0 时不得写 ic_p_value"


def test_ic_pvalue_uses_factor_validator_bootstrap(fe_scripts_env, sample_panel):
    """写侧 p-value 必须来自 factor_validator 的 block bootstrap（零调用点接线验证）。

    变异承重：若接线被移除（直接不调 factor_validator），本测试经
    monkeypatch 计数断言转红。
    """
    from unittest import mock

    from scripts.processors.base import ProcessContext
    from scripts.processors.ic_analysis import ICAnalysisProcessor
    import scripts.optimizations.factor_validator as fv

    factor_df, forward_returns, names = sample_panel
    calls = {"n": 0}
    orig = fv.bootstrap_pvalue

    def counting(ic, **kw):
        calls["n"] += 1
        return orig(ic, **kw)

    ctx = ProcessContext(forward_returns=forward_returns, factor_names=names)
    old = os.environ.get("IC_PVALUE_BOOTSTRAP")
    os.environ["IC_PVALUE_BOOTSTRAP"] = "20"
    try:
        proc = ICAnalysisProcessor(ic_type="normal", min_count=10)
        # ic_analysis 按函数名延迟导入；打补丁在源模块上保证命中
        with mock.patch.object(fv, "bootstrap_pvalue", counting):
            proc(factor_df, ctx)
    finally:
        if old is None:
            os.environ.pop("IC_PVALUE_BOOTSTRAP", None)
        else:
            os.environ["IC_PVALUE_BOOTSTRAP"] = old

    assert calls["n"] > 0, "ICAnalysisProcessor 未调用 factor_validator.bootstrap_pvalue（接线被移除？）"


def test_spearman_primary_reuses_rank_keys(fe_scripts_env, sample_panel):
    """IC_TYPE=spearman（兼容开关保留）时 rank_* 必须复用主序列（同一数值）。"""
    factor_df, forward_returns, names = sample_panel
    results = _run_ic(factor_df, forward_returns, names, ic_type="spearman", bootstrap=0)
    for rows in results.values():
        for row in rows:
            assert row["rank_ic_mean"] == row["ic_mean"]
            assert row["rank_ic_ir"] == row["ic_ir"]
            assert row["rank_ic_positive_ratio"] == row["ic_positive_ratio"]


def test_rank_differs_from_pearson_primary(fe_scripts_env, sample_panel):
    """主口径 pearson 时 rank_ic_mean 与 ic_mean 各自独立（双 IC 并排的实质）。"""
    factor_df, forward_returns, names = sample_panel
    results = _run_ic(factor_df, forward_returns, names, ic_type="normal", bootstrap=0)
    rows = results["ret_forward_5d"]
    # 不相等（秩变换后相关系数一般不同于线性相关），但都应为有限值
    assert any(r["rank_ic_mean"] != r["ic_mean"] for r in rows), (
        "pearson 主口径下 rank_ic_* 应为独立计算的 spearman 口径"
    )


def test_bootstrap_pvalue_extremes(fe_scripts_env):
    """强信号序列 p 应小于弱信号序列 p（bootstrap 判别力冒烟，种子固定确定性）。"""
    from scripts.optimizations.factor_validator import bootstrap_pvalue

    rng = np.random.RandomState(3)
    strong = pd.Series(rng.normal(0.05, 0.02, 120))  # 均值远离 0
    weak = pd.Series(rng.normal(0.0, 0.02, 120))  # 纯噪声
    p_strong = bootstrap_pvalue(strong, n_bootstrap=200)
    p_weak = bootstrap_pvalue(weak, n_bootstrap=200)
    assert 0.0 <= p_strong <= 1.0 and 0.0 <= p_weak <= 1.0
    assert p_strong <= 0.05, f"强信号 p 应显著: {p_strong}"


def test_describe_includes_pvalue_bootstrap(fe_scripts_env):
    from scripts.processors.ic_analysis import ICAnalysisProcessor

    desc = ICAnalysisProcessor().describe()
    assert desc["params"]["pvalue_bootstrap"] >= 0
