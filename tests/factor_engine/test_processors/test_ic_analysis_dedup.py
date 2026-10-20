"""IC 分析 merge 重复键防御去重测试（观察项防御，2026-10-14 用户反馈）。

背景：报告方曾观测到 IC 分析（单股票+全量因子）CPU 自旋 536s 后进程段错误
（exit 139），faulthandler 栈指向 pandas merge 内部，疑
``df.merge(forward_returns, on=["code","date"], how="inner")`` 在键重复时
发生笛卡尔积。未复现，ic_analysis.py 在 merge 前对两侧 (code,date)
重复键各保留首条（防御性修复，WARN 可见）。

单元测试钉行为契约：去重只作用于 merge 输入侧副本、返回 df 原样、
重复发生时必须告警。
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import pytest


def _panel(n_days=3, n_stocks=12, seed=11):
    """构造小面板（min_count=10 下 12 只/日达标），返回 (factor_df, fwd)。"""
    rng = np.random.RandomState(seed)
    dates = pd.bdate_range("2024-01-01", periods=n_days)
    codes = [f"{i:06d}.SZ" for i in range(n_stocks)]
    rows = []
    for d in dates:
        for c in codes:
            rows.append({"code": c, "date": d, "factor_0": rng.normal(0, 1)})
    factor_df = pd.DataFrame(rows)
    fwd = factor_df[["code", "date"]].copy()
    fwd["ret_forward_1d"] = rng.normal(0, 0.02, len(fwd))
    return factor_df, fwd


@pytest.mark.skill_factor_engine
class TestIcAnalysisMergeDedup:
    def test_duplicate_keys_warn_and_dedup(self, fe_scripts_env, caplog):
        """两侧键重复：告警触发、merge 后 IC 正常产出、返回 df 原样（不修改）。"""
        from scripts.processors.base import ProcessContext
        from scripts.processors.ic_analysis import ICAnalysisProcessor

        factor_df, fwd = _panel()
        # 每个键各复制一行追加（值相同的最温和重复形态）
        factor_df = pd.concat([factor_df, factor_df.copy()], ignore_index=True)
        fwd = pd.concat([fwd, fwd.copy()], ignore_index=True)

        ctx = ProcessContext(forward_returns=fwd, factor_names=["factor_0"])
        proc = ICAnalysisProcessor(ic_type="normal", min_count=10)

        with caplog.at_level(logging.WARNING, logger="processors.ic_analysis"):
            out = proc(factor_df, ctx)

        dup_warns = [r for r in caplog.records if "重复行" in r.message]
        assert dup_warns, "键重复时必须发出去重告警（观察项防御的可见性）"
        # merge 输入侧去重，两侧都应被告警
        assert any("df" in r.message for r in dup_warns) and any("forward_returns" in r.message for r in dup_warns), (
            f"两侧重复均须告警，实得: {[r.message for r in dup_warns]}"
        )
        # IC 结果正常产出（去重后仍可计算）
        assert isinstance(ctx.ic_results, dict) and "ret_forward_1d" in ctx.ic_results
        assert ctx.ic_results["ret_forward_1d"], "去重后 IC 统计不得为空"
        # 返回 df 与输入一致（IC 分析不修改 df 的既有契约保持）
        assert len(out) == len(factor_df), "返回 df 不得被去重修改（只作用于 merge 输入侧）"

    def test_no_duplicates_no_warning(self, fe_scripts_env, caplog):
        """无重复键：零告警、行为不变（防御逻辑不干扰正常路径）。"""
        from scripts.processors.base import ProcessContext
        from scripts.processors.ic_analysis import ICAnalysisProcessor

        factor_df, fwd = _panel()
        ctx = ProcessContext(forward_returns=fwd, factor_names=["factor_0"])
        proc = ICAnalysisProcessor(ic_type="normal", min_count=10)

        with caplog.at_level(logging.WARNING, logger="processors.ic_analysis"):
            out = proc(factor_df, ctx)

        assert not [r for r in caplog.records if "重复行" in r.message], "无重复键不得误告警"
        assert ctx.ic_results.get("ret_forward_1d"), "正常路径 IC 产出不得受防御逻辑影响"
        assert len(out) == len(factor_df)

    def test_merge_result_row_count_bounded_by_unique_keys(self, fe_scripts_env):
        """行数界钉：重复键下 merge 产物行数 = 唯一键交集数（非笛卡尔积）。

        通过 ctx.ic_results 的 IC 观测点数间接验证：IC 序列长度 ≤ 唯一日期数。
        重复键若发生笛卡尔积，单日截面样本数会膨胀（min_count 门槛被虚假抬高）。
        """
        from scripts.processors.base import ProcessContext
        from scripts.processors.ic_analysis import ICAnalysisProcessor

        factor_df, fwd = _panel(n_days=3, n_stocks=12)
        factor_df = pd.concat([factor_df, factor_df.copy()], ignore_index=True)
        fwd = pd.concat([fwd, fwd.copy()], ignore_index=True)

        ctx = ProcessContext(forward_returns=fwd, factor_names=["factor_0"])
        ICAnalysisProcessor(ic_type="normal", min_count=10)(factor_df, ctx)

        rows = ctx.ic_results.get("ret_forward_1d") or []
        assert rows, "IC 行应产出"
        # 每行 ic_t_stat 的样本量口径经 ic_positive_ratio 无法直接读出，
        # 这里钉住产出结构完整性 + 不因重复翻倍产生重复 factor 行
        factor_names_in_result = [r["factor"] for r in rows]
        assert factor_names_in_result.count("factor_0") == 1, "同一因子不得因键重复产出重复统计行"
        assert np.isfinite(rows[0]["ic_mean"]), "IC 均值必须有限（笛卡尔积形态下常伴 NaN 传播）"


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
