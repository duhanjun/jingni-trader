"""BUG-8 alphalens 单股票横截面守卫回归测试（2026-10-14 用户反馈）。

缺陷：单股票输入（个股分析，合法形态）时 alphalens 方案 C 的 quantile 5
分层在横截面=1 下数学不可定义，234 个因子全部失败后被 D-3 fail-closed
误判 FACTOR 阶段故障。

修复（A 树既有守卫，本文件钉住其行为契约）：
``_maybe_generate_alphalens_reports`` 循环前守卫——唯一代码数 <5（覆盖单股票）
记 warning 并跳过，返回 ("", 0, 0)，不判阶段失败。

⚠️ 口径说明：报告方补丁为 <2 跳过，A 树采用更严格的 <5——quantile 5 分层
每分位至少需要 1 只股票，2~4 只的池子分层同样无统计意义。本测试钉 <5 口径。
"""

from __future__ import annotations

import logging
import os
import sys
import types
from unittest import mock

import pandas as pd
import pytest


def _factor_df(n_codes: int, n_days: int = 40) -> pd.DataFrame:
    dates = pd.bdate_range("2024-01-01", periods=n_days)
    rows = []
    for i in range(n_codes):
        code = f"00000{i}.SZ"
        for j, d in enumerate(dates):
            rows.append({"code": code, "date": d, "f1": float(j), "f2": float(-j)})
    return pd.DataFrame(rows)


def _price_df(n_codes: int, n_days: int = 40) -> pd.DataFrame:
    dates = pd.bdate_range("2024-01-01", periods=n_days)
    rows = []
    for i in range(n_codes):
        code = f"00000{i}.SZ"
        for j, d in enumerate(dates):
            rows.append({"code": code, "date": d, "close": 10.0 + j * 0.01})
    return pd.DataFrame(rows)


@pytest.fixture
def alphalens_env(tmp_path, monkeypatch):
    monkeypatch.setenv("QUANT_ALPHALENS_REPORT", "1")
    monkeypatch.setenv("QUANT_WORK_DIR", str(tmp_path))
    yield tmp_path


@pytest.mark.skill_factor_engine
class TestAlphalensUniverseGuard:
    def test_single_stock_skips_with_warning_no_failure(self, alphalens_env, caplog):
        """单股票（核心场景）→ warning 跳过，返回 ("",0,0)，不判阶段失败。"""
        import factor_engine_engine as fe

        with caplog.at_level(logging.WARNING, logger="a-share-factor-engine"):
            out = fe._maybe_generate_alphalens_reports(
                factor_df=_factor_df(1),
                price_df=_price_df(1),
                factor_names=["f1", "f2"],
                task_id="single",
            )
        assert out == ("", 0, 0), f"单股票应跳过并返回零计数，实得 {out!r}"
        warnings = [r for r in caplog.records if r.levelno == logging.WARNING and "跳过" in r.message]
        assert warnings, "跳过必须以 WARNING 级可见（BUG-8：info 级不可见会让用户无从知晓原因）"
        assert "1 < 5" in warnings[0].message or "截面宽度 1" in warnings[0].message
        # 不产生报告目录（跳过发生在建目录前）
        assert not os.path.exists(os.path.join(str(alphalens_env), "reports", "alphalens", "single")), (
            "守卫跳过不得创建报告目录"
        )

    def test_small_pool_below_five_still_skipped(self, alphalens_env, caplog):
        """口径钉：<5 跳过（quantile 5 分层下限），2~4 只同样适用。"""
        import factor_engine_engine as fe

        with caplog.at_level(logging.WARNING, logger="a-share-factor-engine"):
            out = fe._maybe_generate_alphalens_reports(
                factor_df=_factor_df(4),
                price_df=_price_df(4),
                factor_names=["f1"],
                task_id="small",
            )
        assert out == ("", 0, 0), f"4 只股票池应跳过（<5 口径），实得 {out!r}"

    def test_pool_at_five_passes_guard_into_loop(self, alphalens_env, caplog):
        """阴性对照：≥5 只股票池守卫放行，进入逐因子循环（fake adapter 计数）。"""
        import factor_engine_engine as fe

        calls = {"n": 0}

        class FakeAdapter:
            @staticmethod
            def generate_for_factor(**kwargs):
                calls["n"] += 1
                return "fake-report"

        fake_mod = types.ModuleType("scripts.alphalens_adapter")
        fake_mod.AlphalensAdapter = FakeAdapter
        with mock.patch.dict(sys.modules, {"scripts.alphalens_adapter": fake_mod}):
            out = fe._maybe_generate_alphalens_reports(
                factor_df=_factor_df(5),
                price_df=_price_df(5),
                factor_names=["f1", "f2"],
                task_id="five",
            )
        _dir, success_count, fail_count = out
        assert calls["n"] == 2, f"守卫应放行并逐因子调用 adapter，实得调用 {calls['n']} 次"
        assert success_count == 2 and fail_count == 0, f"5 只股票池应正常生成，实得 {out!r}"
        assert not [r for r in caplog.records if r.levelno >= logging.WARNING and "跳过" in r.message], (
            "放行路径不得出现跳过告警"
        )


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
