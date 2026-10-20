"""REQ-2026-1014 第二阶段 · 因子库 P1 扩容接线护栏（离线，不联网）。

覆盖：
- factors_config：4 个新类别（ta_library/alpha101/legacy_libs）注册 + 统一类别枚举
- ta_library：TA 库 89 因子 ta_ 前缀接线（talib 可用时全量，不可用时优雅空）
- legacy_libs：三套存量库（a158_47 / alib_44 / v2_8）前缀隔离接线，同名因子不撞列
- alpha101：83 条可译公式注册（IndNeutralize 18 条排除）+ 合成数据冒烟
- 命名隔离：ta_/a158_/alib_/v2_/wq_101_ 与硬编码裸名不冲突
"""

from __future__ import annotations

import importlib
import os
import sys

import numpy as np
import pandas as pd
import pytest

FE_ROOT = os.path.normpath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "skills", "factor-engine")
)
if FE_ROOT not in sys.path:
    sys.path.append(FE_ROOT)


def _synth_data(n_codes=20, n_days=120, with_lncap=True):
    rng = np.random.default_rng(7)
    dates = pd.bdate_range("2025-01-01", periods=n_days)
    codes = [f"6{i:05d}.SH" for i in range(n_codes)]
    frames = []
    for c in codes:
        base = 10 + rng.random() * 20
        ret = rng.normal(0, 0.02, n_days)
        close = base * np.cumprod(1 + ret)
        open_ = close * (1 + rng.normal(0, 0.005, n_days))
        high = np.maximum(close, open_) * (1 + np.abs(rng.normal(0, 0.004, n_days)))
        low = np.minimum(close, open_) * (1 - np.abs(rng.normal(0, 0.004, n_days)))
        volume = rng.lognormal(15, 0.5, n_days)
        amount = volume * close * (1 + rng.normal(0, 0.01, n_days))
        row = {
            "code": c,
            "date": dates,
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": volume,
            "amount": amount,
        }
        if with_lncap:
            row["lncap"] = np.log(close * 1e8)
        frames.append(pd.DataFrame(row))
    return pd.concat(frames, ignore_index=True)


# ── factors_config 接线 ──────────────────────────────────
@pytest.mark.unit
def test_new_categories_registered():
    from factors.factors_config import FACTOR_CATEGORIES, FACTOR_CATEGORY_ENUM

    for cat in ("ta_library", "alpha101", "legacy_libs"):
        assert cat in FACTOR_CATEGORIES, f"类别 {cat} 未接入生产调度表"
        cfg = FACTOR_CATEGORIES[cat]
        # enabled 的默认值与开关行为在 test_heavy_categories_default_off_and_env_toggle
        # 双向钉住（2026-10-14 用户反馈采纳：重型类别默认关闭，FACTOR_HEAVY=1 重开），
        # 此处只钉注册结构。
        assert "enabled" in cfg, f"{cat} 缺 enabled 键"
        assert cfg.get("requires") == "price_data", f"{cat} requires 异常: {cfg.get('requires')}"
        assert cfg.get("module", "").startswith("factors."), f"{cat} module 路径异常"
    # 统一类别枚举：FACTOR_CATEGORY_ENUM 是**单因子 category 字段**的取值集；
    # FACTOR_CATEGORIES 是**调度类别**（模块级容器）。库级容器类别
    # （ta_library/alpha101/legacy_libs）内含多来源因子，单因子 category 由库内
    # 元数据承载并统一到枚举，容器键本身不要求在枚举内。
    lib_level = {"ta_library", "alpha101", "legacy_libs"}
    for cat in FACTOR_CATEGORIES:
        if cat in lib_level:
            continue
        assert cat in FACTOR_CATEGORY_ENUM, f"调度类别 {cat} 不在统一枚举内（分类膨胀）"


@pytest.mark.unit
def test_heavy_categories_default_off_and_env_toggle():
    """FACTOR_HEAVY 双向钉（2026-10-14 用户反馈采纳）。

    默认（未设 FACTOR_HEAVY）：三重型类别 enabled=False（全量计算 10+ 分钟
    压垮默认路径，关闭后默认运行 ~5 分钟）；FACTOR_HEAVY=1 重开三类；
    普通类别（momentum 等）不受开关影响。
    factors_config 在模块导入期读环境变量，故用 reload 驱动两态。
    """
    import importlib

    import factors.factors_config as fc

    old = os.environ.pop("FACTOR_HEAVY", None)
    try:
        importlib.reload(fc)
        for cat in fc.HEAVY_CATEGORIES:
            assert fc.FACTOR_CATEGORIES[cat]["enabled"] is False, f"默认态 {cat} 必须关闭"
        assert fc.FACTOR_CATEGORIES["momentum"]["enabled"] is True, "普通类别不受 FACTOR_HEAVY 影响"

        os.environ["FACTOR_HEAVY"] = "1"
        importlib.reload(fc)
        for cat in fc.HEAVY_CATEGORIES:
            assert fc.FACTOR_CATEGORIES[cat]["enabled"] is True, f"FACTOR_HEAVY=1 时 {cat} 必须重开"
        assert fc.FACTOR_CATEGORIES["momentum"]["enabled"] is True
    finally:
        if old is None:
            os.environ.pop("FACTOR_HEAVY", None)
        else:
            os.environ["FACTOR_HEAVY"] = old
        importlib.reload(fc)  # 还原模块到环境还原后的状态，防测试间污染


@pytest.mark.unit
def test_category_modules_resolvable():
    """4 个新类别的 module 路径必须可解析且有 compute（防「注册不接线」）。"""
    for cat in ("ta_library", "alpha101", "legacy_libs"):
        from factors.factors_config import FACTOR_CATEGORIES

        mod = importlib.import_module(FACTOR_CATEGORIES[cat]["module"])
        assert callable(getattr(mod, "compute", None)), f"{cat} 模块缺 compute()"


# ── ta_library ────────────────────────────────────────────
@pytest.mark.unit
def test_ta_library_compute_prefixed():
    from factors.ta_library_factors import compute

    data = _synth_data()
    df = compute(data)
    assert not df.empty, "ta_library 在 talib 可用环境不应返回空"
    factor_cols = [c for c in df.columns if c.startswith("ta_")]
    assert len(factor_cols) >= 80, f"TA 库因子数异常: {len(factor_cols)}（预期约 89）"
    assert {"code", "date"}.issubset(df.columns)


# ── legacy_libs ───────────────────────────────────────────
@pytest.mark.unit
def test_legacy_libs_three_sets_prefixed():
    from factors.legacy_libs_factors import compute

    data = _synth_data()
    df = compute(data)
    assert not df.empty, "三套存量库不应全失败"
    a158 = [c for c in df.columns if c.startswith("a158_")]
    alib = [c for c in df.columns if c.startswith("alib_")]
    v2 = [c for c in df.columns if c.startswith("v2_")]
    assert len(a158) >= 40, f"a158_ 因子数异常: {len(a158)}"
    assert len(alib) >= 35, f"alib_ 因子数异常: {len(alib)}（缺 vol 适配?）"
    assert len(v2) == 8, f"v2_ 因子数异常: {len(v2)}"
    # 同名不同实现经前缀隔离：裸名 momentum_5d / ret_5d 等不得出现
    bare = [c for c in df.columns if c in ("momentum_5d", "ret_5d", "reversal_5d", "volatility_20d", "volume_ratio")]
    assert not bare, f"存量库因子未加前缀（撞列风险）: {bare}"


# ── alpha101 ──────────────────────────────────────────────
@pytest.mark.unit
def test_alpha101_registry_and_exclusion():
    from factors.alpha101_factors import EXCLUDED_INDNEUTRALIZE, get_formulas

    formulas = get_formulas()
    assert len(formulas) == 83, f"可译公式应 83 条，得 {len(formulas)}"
    # 排除集 = 全集 101 - 可译 83，且逐条与声明一致
    excluded = sorted(set(range(1, 102)) - set(formulas.keys()))
    assert excluded == sorted(EXCLUDED_INDNEUTRALIZE), f"排除集不符: {excluded}"
    # 排除的 18 条公式原文均含 IndNeutralize（对照论文公式表抽查关键条目）
    assert 48 in EXCLUDED_INDNEUTRALIZE and 100 in EXCLUDED_INDNEUTRALIZE


@pytest.mark.unit
def test_alpha101_smoke_and_manual_check():
    """合成数据冒烟 + #101 人工核对（(close-open)/(high-low+0.001)）。"""
    from factors.alpha101_factors import compute

    data = _synth_data(n_codes=15, n_days=90)
    result = compute(data, factor_names=[41, 101, 12])
    failed = result.attrs.get("failed", {})
    assert not failed, f"代表公式失败: {failed}"
    px_close = data.pivot_table(index="date", columns="code", values="close")
    px_open = data.pivot_table(index="date", columns="code", values="open")
    px_high = data.pivot_table(index="date", columns="code", values="high")
    px_low = data.pivot_table(index="date", columns="code", values="low")
    manual = (px_close - px_open) / ((px_high - px_low) + 0.001)
    got = result.pivot_table(index="date", columns="code", values="wq_101_101").dropna(how="all")
    manual = manual.dropna(how="all")
    assert np.nanmax(np.abs(manual.values - got.values)) < 1e-9, "#101 与手算不一致"
    # #12 布尔符号积
    F_vol = data.pivot_table(index="date", columns="code", values="volume")
    manual12 = np.sign(F_vol.diff(1)) * (-1 * px_close.diff(1))
    got12 = result.pivot_table(index="date", columns="code", values="wq_101_12").dropna(how="all")
    manual12 = manual12.dropna(how="all")
    assert np.nanmax(np.abs(manual12.values - got12.values)) < 1e-9, "#12 与手算不一致"


@pytest.mark.unit
def test_alpha101_prefix_no_collision():
    from factors.alpha101_factors import compute

    data = _synth_data(n_codes=10, n_days=90)
    result = compute(data, factor_names=[1, 42])
    cols = [c for c in result.columns if c.startswith("wq_101_")]
    assert cols == ["wq_101_1", "wq_101_42"]


@pytest.mark.unit
def test_alpha101_output_date_dtype_datetime64():
    """BUG-3 回归钉（2026-10-14 用户反馈）：输出 date 必须是 datetime64。

    原实现在输出前把 date 转 str（astype(str)），下游拿本结果与上游
    datetime64 价格面板 merge 时报
    ``ValueError: merge on datetime64[ns] and object columns for key 'date'``。
    修复=merge 前两侧统一 pd.to_datetime，输出保持 datetime64。
    """
    from factors.alpha101_factors import compute

    data = _synth_data(n_codes=5, n_days=60)
    result = compute(data, factor_names=[101])
    assert not result.empty
    assert pd.api.types.is_datetime64_any_dtype(result["date"]), (
        f"输出 date dtype 应为 datetime64，实得 {result['date'].dtype}"
    )
    # 复现用户报障场景：输出与上游 datetime64 面板 merge 不得崩
    panel = data[["code", "date"]].drop_duplicates().reset_index(drop=True)
    merged = panel.merge(result[["code", "date"]], on=["code", "date"], how="inner")
    assert not merged.empty, "与上游面板 inner merge 不应为空（dtype 冲突会直接 ValueError）"


@pytest.mark.unit
def test_alpha101_str_date_input_still_works():
    """BUG-3 配套回归钉：上游传 str date 时内部 merge 不崩且输出仍归一化为 datetime64。"""
    from factors.alpha101_factors import compute

    data = _synth_data(n_codes=5, n_days=60)
    data["date"] = data["date"].astype(str)
    result = compute(data, factor_names=[101])
    assert not result.empty
    assert pd.api.types.is_datetime64_any_dtype(result["date"]), (
        f"str 输入下输出 date 也应归一化为 datetime64，实得 {result['date'].dtype}"
    )


# ── 命名隔离总闸 ──────────────────────────────────────────
@pytest.mark.unit
def test_all_new_factors_namespaced():
    """四个来源的前缀互不重叠且不与硬编码裸名重叠。"""
    prefixes = ("ta_", "a158_", "alib_", "v2_", "wq_101_")
    assert len(set(prefixes)) == 5
    from factors.ta_library_factors import PREFIX as TA
    from factors.legacy_libs_factors import PREFIX_A158, PREFIX_ALIB, PREFIX_V2
    from factors.alpha101_factors import PREFIX as WQ

    assert TA == "ta_" and WQ == "wq_101_"
    assert {PREFIX_A158, PREFIX_ALIB, PREFIX_V2} == {"a158_", "alib_", "v2_"}


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short", "-rs"])
