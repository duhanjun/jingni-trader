"""信号分位阈值边界回归测试（OPEN-2026-0828-12）。

**存在意义：防「小样本 / 模型退化 → 信号数归零」缺陷复发。**

历史缺陷：
    `engine.py:145` 原为 `signals.loc[preds > np.percentile(preds, 80), "signal"] = 1`
    `>` 是严格比较。当第 80 分位值恰等于该分位处的样本值时，
    处于该分位的所有样本都不满足 `>`，被整体排除 → **信号数 = 0**。

    实测（run2 真实模型 model_20260828_182415.pkl）：
      260 行预测仅 2 个唯一值 {0.014873, 0.037037}
      80 分位 = 最大值 = 0.037037 → `>` 选出 **0 个**
    均匀分布 n=1000 时 `>` 选出 200 个，与预期一致，
    故该缺陷只在小样本/退化下暴露，长期被掩盖。

    后果：已交付 `tasks/active/reports-preview/` 8 份报告呈**全零值**
    （9 个指标全为 0.00% / 0.000 / ∞，因子清单 alpha_score 全 NA）。

**为何最终选 top-k 而非 `>=` 或 rank(pct=True)**（三方案实测对照）：

    | 场景              | n   | 期望 | `>` 原实现 | `>=` 百分位 | rank(pct)>= | top-k |
    |-------------------|-----|------|-----------|------------|-------------|-------|
    | 二值分布(run2真实)| 260 | 52   | 0 ❌       | 130 ❌ 50%  | 0 ❌         | 52 ✅ |
    | 常量分布          | 100 | 20   | 0 ❌       | 100 ❌ 全选 | 0 ❌         | 20 ✅ |
    | 全平局            | 2   | 1    | 0 ❌       | 2 ❌ 全选   | 0 ❌         | 1 ✅  |
    | 单样本            | 1   | 1    | 0 ❌       | 1 ✅        | 1 ✅         | 1 ✅  |
    | 均匀分布          | 10  | 2    | 2 ✅       | 2 ✅        | 3 ❌         | 2 ✅  |
    | 正态分布          |1000 | 200  | 200 ✅     | 200 ✅      | 201 ✅       | 200 ✅|

    `>=` 在退化场景下**选股比例失真**（本该选 20% 却选中 50%~100%）；
    rank(pct=True) 在二值分布下**比原实现更差**（选出 0 个）。
    仅 top-k 全部场景精确命中。

本测试锁定四条不变量：
    L1 退化场景必选得出信号且比例正确（二值 / 常量 / 全平局 / 极小样本）
    L2 正常场景选股比例正确（前 20%）
    L3 常量可配置且生效（QUANT_SIGNAL_HI_PCT）
    L4 反向证明：`>`、`>=`、rank(pct) 三种写法确有缺陷，本测试非空转

**为何调用生产实现而非复刻判定式（2026-08-29 改写，Open-2026-0829 测试盲区清理）**：

    本文件原自行复刻了 `_topk_select()` / `_topk_mask()` / `_expected_k()`，
    断言的是这三个复刻函数，**从未加载生产 engine.py**。后果是：生产代码
    被改坏而复刻版没跟着改，测试照样全绿——这类盲区本仓库已付出过实际代价
    （复刻版测试在缺陷复验中给出假 PASS，误判"已修复"）。

    同目录 `test_run_contract.py` 早已证明按文件路径加载生产 engine.py
    在本仓库完全可行，故复刻并非被迫，是可以且必须消除的债。

    现在改为：生产侧抽出的纯函数 `topk_count()` / `topk_mask()`
    （engine.py 模块级，FACTOR 与 MODEL 两条分支共用），本测试直接加载
    并调用。改生产逻辑 → 本测试必失败（已用变异测试验证，见文件末尾）。

    L4 四条反向证明**不调用生产代码**，而是原地重演三种被否决的写法并断言
    其确实产生错误结果——它们的作用是证明"本测试锁定的缺陷真实存在，
    测试非空洞"，若改成调用生产函数就失去该意义。
"""

from __future__ import annotations

import os
import sys
import importlib.util as ilu

import pytest
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BACKTEST_DIR = os.path.join(ROOT, "skills", "backtest-engine")
BACKTEST_SCRIPTS = os.path.join(BACKTEST_DIR, "scripts")
CONFIG_PATH = os.path.join(BACKTEST_SCRIPTS, "config.py")


def _ensure_scripts_package():
    """**强制**把 `scripts` 注册为 backtest-engine 的子包。

    为何必须强制（[实测] 踩坑记录，Turing-R 转达）：
        本仓库存在多个 `scripts` 目录（主引擎 scripts/ 与各子引擎
        skills/*/scripts/）。若 `sys.modules["scripts"]` 已被解析为主引擎包，
        则 `from scripts.config import QUANT_SIGNAL_HI_PCT` 会去主引擎
        config.py 找该常量 → ImportError（主 config 无此常量）。
        仅在「不存在时注册」是不够的，必须在已存在时**整体 pop 再注册**。

    与 test_rule_ma_end_to_end.py / test_run_contract.py 同一思路。
    """
    for key in [k for k in sys.modules if k == "scripts" or k.startswith("scripts.")]:
        sys.modules.pop(key, None)
    spec = ilu.spec_from_file_location(
        "scripts",
        os.path.join(BACKTEST_SCRIPTS, "__init__.py"),
        submodule_search_locations=[BACKTEST_SCRIPTS],
    )
    pkg = ilu.module_from_spec(spec)
    sys.modules["scripts"] = pkg
    spec.loader.exec_module(pkg)
    return pkg


def _load_engine(tag: str = "pct"):
    """按文件路径加载**生产** backtest-engine 的 engine.py。"""
    _ensure_scripts_package()
    sys.path.insert(0, BACKTEST_SCRIPTS)
    sys.path.insert(0, BACKTEST_DIR)
    spec = ilu.spec_from_file_location(f"_bt_engine_{tag}", os.path.join(BACKTEST_DIR, "engine.py"))
    mod = ilu.module_from_spec(spec)
    sys.modules[f"_bt_engine_{tag}"] = mod
    spec.loader.exec_module(mod)
    return mod


def _load_config(monkeypatch=None, env=None):
    """按文件路径加载 backtest-engine 的 config（避免 scripts 包命名空间污染）。"""
    if env:
        for k, v in env.items():
            monkeypatch.setenv(k, v)
    spec = ilu.spec_from_file_location("_bt_cfg_pct", CONFIG_PATH)
    mod = ilu.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# 默认阈值与 production config 对齐；各用例显式传参，不依赖默认值漂移
HI_PCT = 80.0

# ── 生产实现的懒加载句柄 ──────────────────────────────────────────────
# 为何必须懒加载（[实测] 踩坑，本轮修复）：
#   `_load_engine()` 会 pop 并重建 `sys.modules["scripts"]`，指向
#   backtest-engine 的子包。若在**模块导入期**就执行，本文件被收集的瞬间
#   即污染全局 `scripts` 命名空间，导致后续收集的 `tests/master/*`
#   （`from scripts import report_artifact_health`、`from scripts.config
#   import WORK_DIR` 等，它们要的是**主引擎** scripts）ImportError ——
#   实测整包 1226 项收集中断。
#   同目录 test_rule_ma_end_to_end.py 之所以安全，正因为它把加载放在
#   各测试函数内部（用时才建）。
#   改为模块级单例 + 首次调用才加载后，导入期零副作用，行为不变。

_ENGINE = None


def _engine():
    """返回生产 engine 模块（首次调用时加载，之后复用同一实例）。"""
    global _ENGINE
    if _ENGINE is None:
        _ENGINE = _load_engine()
    return _ENGINE


def topk_count(n: int, hi_pct: float = HI_PCT) -> int:
    """生产 topk_count 的直通转发。"""
    return _engine().topk_count(n, hi_pct)


def topk_mask(scores, hi_pct: float = HI_PCT):
    """生产 topk_mask 的直通转发。"""
    return _engine().topk_mask(scores, hi_pct)


def _topk_select(values, hi_pct: float = HI_PCT) -> int:
    """生产 topk_mask 的入选计数（薄适配层，不含任何判定逻辑）。"""
    return int(topk_mask(pd.Series(list(values)), hi_pct).sum())


def _topk_mask(values, hi_pct: float = HI_PCT):
    """生产 topk_mask 的入选取值集合（薄适配层，供语义断言）。"""
    s = pd.Series(list(values))
    return sorted(s[topk_mask(s, hi_pct)].tolist())


def _expected_k(n: int, hi_pct: float = HI_PCT) -> int:
    """生产 topk_count 的直通调用（薄适配层）。"""
    return topk_count(n, hi_pct)


# ── L0：生产契约 —— 抽出的函数必须存在且被两分支共用 ────────────────


def test_production_module_exposes_topk_functions():
    """生产 engine.py 必须暴露 topk_count / topk_mask（否则测试无从调用真实实现）。"""
    assert callable(topk_count), "engine.py 缺少 topk_count"
    assert callable(topk_mask), "engine.py 缺少 topk_mask"


def test_topk_count_matches_expected_formula():
    """topk_count 必须等于 max(1, ceil(n*(100-hi_pct)/100))，且 n≤0 时为 0。"""
    import math

    for n in (1, 2, 3, 7, 13, 50, 100, 260, 1000):
        for hi in (50.0, 80.0, 90.0, 95.0):
            expect = max(1, math.ceil(n * (100.0 - hi) / 100.0))
            assert topk_count(n, hi) == expect, f"n={n} hi={hi}"
    # 空截面不产生信号（不违反「至少 1」——n=0 时本就没有样本可选）
    assert topk_count(0, HI_PCT) == 0


def test_topk_mask_is_idempotent():
    """topk_mask 必须是纯函数——pandas transform 会对首组调用两次做路径探测。"""
    s = pd.Series([1.0, 5.0, 3.0, 9.0, 7.0])
    first = topk_mask(s, HI_PCT)
    second = topk_mask(s, HI_PCT)
    pd.testing.assert_series_equal(first, second)
    # 且不得就地改动入参
    assert s.tolist() == [1.0, 5.0, 3.0, 9.0, 7.0]


def test_topk_mask_never_selects_zero_for_nonempty():
    """任何非空截面至少选 1 只——本缺陷的核心不变量，直接验真值来源。"""
    for n in (1, 2, 3, 7, 13, 50):
        s = pd.Series(np.full(n, 0.5))
        assert int(topk_mask(s, HI_PCT).sum()) >= 1, f"n={n} 时生产实现归零"


def test_topk_count_clamps_when_percentile_leaves_no_room():
    """hi_pct ≥ 100 时 ceil 得 0 或负数，必须被 max(1, ...) 钳回 1。

    为何单列此用例：变异测试显示「去掉 max(1, ...) 守卫」这一改动**能存活**
    ——因为常规阈值（80/90/95）下 ceil 恒 ≥ 1，守卫从未被真正执行。
    只有 hi_pct ≥ 100 才触达该分支，缺此用例则该守卫形同虚设。
    """
    for n in (1, 5, 100, 1000):
        assert topk_count(n, 100.0) == 1, f"hi=100 n={n} 应钳为 1（原值为 0）"
        assert topk_count(n, 150.0) == 1, f"hi=150 n={n} 应钳为 1（原值为负）"
    # 掩码层同样不得归零
    s = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
    assert int(topk_mask(s, 100.0).sum()) == 1
    assert int(topk_mask(s, 150.0).sum()) == 1


def test_topk_mask_on_empty_cross_section_selects_nothing():
    """空截面必须返回全 False 的空掩码，不得越界或返回全 True。

    为何单列此用例：变异测试显示「把空守卫的 False 改成 True」这一改动
    **能存活**——因为 k ≤ 0 仅当 len(scores) == 0，而此前未覆盖空输入。
    """
    empty = pd.Series([], dtype=float)
    mask = topk_mask(empty, HI_PCT)
    assert len(mask) == 0, "空输入应返回空掩码"
    assert int(mask.sum()) == 0, "空截面不得选出任何标的"
    # hi_pct ≥ 100 时 k 被钳为 1，但空截面仍应返回空（无样本可选）
    assert len(topk_mask(empty, 100.0)) == 0


# ── L1：退化场景必选得出信号且比例正确 ──────────────────────────────


def test_binary_distribution_selects_correct_proportion():
    """二值分布（run2 真实情况）必须选出 20%，而非 0 或 50%。"""
    preds = np.array([0.014873] * 130 + [0.037037] * 130)
    assert _topk_select(preds, 80.0) == _expected_k(260, 80.0) == 52


def test_constant_distribution_selects_correct_proportion():
    """常量分布（模型完全退化）必须选出 20%，而非全部。"""
    preds = np.full(100, 0.5)
    assert _topk_select(preds, 80.0) == _expected_k(100, 80.0) == 20


def test_all_ties_selects_only_k():
    """全平局必须只选 k 只，而非全部（这是 `>=` 与 rank(pct) 的失效点）。"""
    for n in (2, 3, 5, 10):
        preds = np.full(n, 0.5)
        assert _topk_select(preds, 80.0) == _expected_k(n, 80.0), f"n={n} 全平局选股数错误"


def test_single_sample_selects_one():
    """单样本必须选出该样本。"""
    assert _topk_select([0.42], 80.0) == 1


def test_two_sample_pool_selects_one():
    """2 只标的的股票池必须选出 1 只（run2 的实际池大小）。"""
    assert _topk_select([0.1, 0.9], 80.0) == 1


@pytest.mark.parametrize("n", [1, 2, 3, 7, 13, 50])
def test_never_zero_for_any_sample_size(n):
    """任何样本量下都不得选出 0 个（本缺陷的核心不变量）。"""
    rng = np.random.default_rng(n)
    preds = rng.normal(size=n)
    assert _topk_select(preds, 80.0) >= 1, f"n={n} 时信号数归零"


# ── L2：正常场景选股比例正确 ────────────────────────────────────────


def test_uniform_distribution_selects_top_20_percent():
    """均匀分布 n=1000 应选前 20%，即 200 个。"""
    rng = np.random.default_rng(0)
    preds = rng.normal(size=1000)
    assert _topk_select(preds, 80.0) == 200


def test_selects_the_actual_highest_values():
    """选出的必须恰是取值最高的那批（语义正确，不只是数量对）。"""
    preds = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]
    assert _topk_mask(preds, 80.0) == [9.0, 10.0]


def test_proportion_scales_with_sample_size():
    """选股数应随样本量按比例增长。"""
    rng = np.random.default_rng(7)
    for n in (100, 500, 2000):
        preds = rng.normal(size=n)
        assert _topk_select(preds, 80.0) == _expected_k(n, 80.0)


def test_grouped_by_date_selects_per_cross_section():
    """FACTOR 分支语义：按日期分截面各自取前 k，而非全样本统一排序。

    这是生产实现与已删除的复刻版之间的实质差别——复刻版是单组 Series
    直接算，无法覆盖该语义。本用例直接锁死按日分截面行为。
    """
    scores = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0, 9.0, 8.0, 7.0])
    dates = ["d1"] * 5 + ["d2"] * 3
    df = pd.DataFrame({"date": dates, "alpha_score": scores})
    mask = df.groupby("date")["alpha_score"].transform(topk_mask)
    # d1(n=5) 取前 1 名 → 5.0；d2(n=3) 取前 1 名 → 9.0
    assert mask.tolist() == [False, False, False, False, True, True, False, False]
    assert int(mask.sum()) == 2, "按日分截面应每组各选 1，合计 2"


def test_grouped_and_flat_agree_on_single_group():
    """单组情形下，groupby-transform 路径与直接调用结果必须一致（幂等）。"""
    s = pd.Series([3.0, 1.0, 4.0, 1.0, 5.0, 9.0, 2.0, 6.0, 5.0, 3.0])
    df = pd.DataFrame({"date": ["d1"] * len(s), "alpha_score": s})
    via_group = df.groupby("date")["alpha_score"].transform(topk_mask)
    direct = topk_mask(s, HI_PCT)
    # 只比布尔取值：transform 会带上分组列名 alpha_score，与直接调用的
    # 无名 Series 在 name 属性上不同，属无关 incidental 差异。
    assert via_group.tolist() == direct.tolist()


# ── L3：常量可配置且生效 ────────────────────────────────────────────


def test_config_exposes_percentile_constants():
    """config 必须暴露 QUANT_SIGNAL_HI_PCT / QUANT_SIGNAL_LO_PCT。"""
    cfg = _load_config()
    assert hasattr(cfg, "QUANT_SIGNAL_HI_PCT"), "缺少 QUANT_SIGNAL_HI_PCT"
    assert hasattr(cfg, "QUANT_SIGNAL_LO_PCT"), "缺少 QUANT_SIGNAL_LO_PCT"
    assert cfg.QUANT_SIGNAL_HI_PCT == 80.0, f"默认应为 80，实际 {cfg.QUANT_SIGNAL_HI_PCT}"
    assert cfg.QUANT_SIGNAL_LO_PCT == 20.0, f"默认应为 20，实际 {cfg.QUANT_SIGNAL_LO_PCT}"


def test_config_constants_are_env_overridable(monkeypatch):
    """常量必须可由环境变量覆盖（阈值散落字面量的反面）。"""
    cfg = _load_config(monkeypatch, {"QUANT_SIGNAL_HI_PCT": "90", "QUANT_SIGNAL_LO_PCT": "10"})
    assert cfg.QUANT_SIGNAL_HI_PCT == 90.0
    assert cfg.QUANT_SIGNAL_LO_PCT == 10.0


def test_higher_percentile_selects_fewer():
    """提高分位阈值应减少选股数（证明常量真的参与判定）。"""
    rng = np.random.default_rng(1)
    preds = rng.normal(size=500)
    assert _topk_select(preds, 95.0) < _topk_select(preds, 80.0)


def test_engine_uses_config_constant_not_literal():
    """生产 QUANT_SIGNAL_HI_PCT 取自 config，不得是散落字面量。

    判定方式：engine 模块应持有从 scripts.config 导入的同名常量，
    且 topk_mask 默认值与其一致。改 config 默认值 → 生产行为随之改变。
    """
    cfg = _load_config()
    eng_default = getattr(_engine(), "QUANT_SIGNAL_HI_PCT", None)
    assert eng_default is not None, "engine.py 未导入 QUANT_SIGNAL_HI_PCT"
    assert eng_default == cfg.QUANT_SIGNAL_HI_PCT, "engine 常量与 config 不一致"
    import inspect

    default_hi = inspect.signature(topk_mask).parameters["hi_pct"].default
    assert default_hi == cfg.QUANT_SIGNAL_HI_PCT, "topk_mask 默认值未绑定 config 常量"


# ── L4：反向证明 —— 三种旧写法确有缺陷，本测试非空洞 ────────────────
# 这四条**故意不调用生产实现**：它们在原地重演被否决的写法，断言其确实
# 产生错误结果，以此证明本测试文件锁定的缺陷真实存在（非空转）。
# 若改成调用生产函数，反向证明即失去意义。


def test_rejected_strict_gt_fails_on_degenerate():
    """原实现 `>` 在二值分布下归零——证明缺陷真实存在。"""
    preds = np.array([0.014873] * 130 + [0.037037] * 130)
    assert int((preds > np.percentile(preds, 80)).sum()) == 0, "旧实现本应归零"


def test_rejected_ge_distorts_proportion_on_degenerate():
    """`>=` 百分位在退化场景下比例失真（本该 20% 却选 50%/100%）。"""
    preds = np.array([0.014873] * 130 + [0.037037] * 130)
    assert int((preds >= np.percentile(preds, 80)).sum()) == 130, "`>=` 本应选 130（占 50%）"
    # 全平局时更极端：n=10 全同分，`>=` 选中全部 10 个
    assert int((np.full(10, 0.5) >= np.percentile(np.full(10, 0.5), 80)).sum()) == 10


def test_rejected_rank_pct_worse_than_original():
    """rank(pct=True) >= 在二值分布下选出 0 个——比原实现更差。"""
    preds = pd.Series(np.array([0.014873] * 130 + [0.037037] * 130))
    assert int((preds.rank(pct=True) >= 0.8).sum()) == 0, "rank(pct) 本应选出 0 个"


def test_rejected_rank_average_zeroes_on_all_ties():
    """`method="average"`（pandas 默认）在全平局时归零——同一缺陷的另一副面孔。

    这是 topk_mask 必须写 `method="first"` 的直接理由：全平局时平均排名
    恒为 (n+1)/2，大于 k → 一个都选不出，退回本缺陷的原始形态。
    """
    s = pd.Series(np.full(10, 0.5))
    k = topk_count(10, HI_PCT)
    assert int((s.rank(method="average", ascending=False) <= k).sum()) == 0, "average 排名本应归零"
    # 生产实现（first）在同输入下必须选出 k 个
    assert int(topk_mask(s, HI_PCT).sum()) == k == 2
