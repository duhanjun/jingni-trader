"""批次A 回归钉 · OPEN-2026-1008-01（exclude_new 遇 NaT list_date 静默清空全表）

核验目标：data-engine/engine.py fetch_and_clean 内的新股剔除逻辑。
缺陷（修复前）：list_date 经 pd.to_datetime(coerce) 为 NaT → listed_days=NaT →
`df[df["listed_days"] >= min_listed_days]` 比较恒 False → 含 NaT 的行被全部剔除，
且仅有 info 日志、无告警，表现为「数据被静默清空」。
修复后：NaT 行保留（跳过新股过滤），打印 warning；过滤后剩余 0 行且输入非空时升级 warning。

钉设计：调用真函数 DataEngine.fetch_and_clean（monkeypatch 掉网络拉取与股票列表），
构造含 NaT list_date 的股票列表，断言行不被静默删除且告警出现。
变异承重：将源码回退为 `df = df[df["listed_days"] >= min_listed_days]`（原比较）→
NaT 行被删 → 本测试（断言 NaT 行保留）转红。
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
DATA_ENGINE_DIR = os.path.join(ROOT, "skills", "data-engine")
DATA_ENGINE_PATH = os.path.join(DATA_ENGINE_DIR, "engine.py")


def _load_data_engine_module():
    """显式加载 data-engine/engine.py 为独立模块（复用 test_run_contract.py 模式）。"""
    for key in list(sys.modules.keys()):
        if key == "scripts" or key.startswith("scripts."):
            sys.modules.pop(key, None)
    scripts_dir = os.path.join(DATA_ENGINE_DIR, "scripts")
    init_py = os.path.join(scripts_dir, "__init__.py")
    if os.path.exists(init_py):
        spec = ilu.spec_from_file_location("scripts", init_py, submodule_search_locations=[scripts_dir])
        pkg = ilu.module_from_spec(spec)
        sys.modules["scripts"] = pkg
        spec.loader.exec_module(pkg)
    for _m in ("tushare", "baostock", "akshare", "xtquant", "talib", "pandas_ta"):
        if _m not in sys.modules:
            sys.modules[_m] = mock.MagicMock()
    spec = ilu.spec_from_file_location("data_engine_engine", DATA_ENGINE_PATH)
    mod = ilu.module_from_spec(spec)
    sys.modules["data_engine_engine"] = mod
    spec.loader.exec_module(mod)
    return mod


def _make_raw_df(codes, n_days=20, seed=42):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2024-01-02", periods=n_days, freq="B")
    rows = []
    for c in codes:
        base = rng.uniform(10.0, 50.0)
        for d in dates:
            rows.append(
                {
                    "date": d,
                    "code": c,
                    "close": float(base * (1 + 0.01 * rng.standard_normal())),
                    "open": float(base),
                    "high": float(base * 1.02),
                    "low": float(base * 0.98),
                    "vol": 1_000_000.0,
                    "volume": 1_000_000.0,
                    "is_limit_up": False,
                    "is_st": False,
                }
            )
    return pd.DataFrame(rows)


def test_exclude_new_preserves_nat_list_date(caplog, monkeypatch):
    """含 NaT list_date 的股票应被保留，且打印缺 list_date 告警。"""
    mod = _load_data_engine_module()
    engine = mod.DataEngine(provider=mock.MagicMock(), data_sources=["local"])
    engine.is_synthetic = False

    codes = ["000001.SZ", "000002.SZ", "000003.SZ"]
    raw = _make_raw_df(codes)

    monkeypatch.setattr(engine, "_try_fetch_with_fallback", lambda **kw: raw)
    # 000002.SZ 的 list_date 非法 → coerce 为 NaT；其余上市已久
    stock_info = pd.DataFrame({"code": codes, "list_date": ["2020-01-01", "not-a-date", "2020-01-01"]})
    monkeypatch.setattr(engine, "_get_stock_list", lambda: stock_info)

    with caplog.at_level("WARNING"):
        out = engine.fetch_and_clean(
            symbols=codes,
            start_date="2024-01-01",
            end_date="2024-02-01",
            exclude_new=True,
            min_listed_days=250,
            exclude_st=False,
            fill_suspend=True,
        )

    assert not out.empty, "NaT list_date 行不应被静默全删"
    assert "000002.SZ" in set(out["code"].unique()), "缺 list_date 的股票应被保留"
    assert "缺 list_date" in caplog.text, "应打印缺 list_date 告警"


def test_exclude_new_all_nat_not_emptied(caplog, monkeypatch):
    """全部 list_date=NaT 时，行保留而非清空（区别于真实新股剔除）。"""
    mod = _load_data_engine_module()
    engine = mod.DataEngine(provider=mock.MagicMock(), data_sources=["local"])
    engine.is_synthetic = False

    codes = ["000001.SZ", "000002.SZ"]
    raw = _make_raw_df(codes)
    monkeypatch.setattr(engine, "_try_fetch_with_fallback", lambda **kw: raw)
    stock_info = pd.DataFrame({"code": codes, "list_date": ["bad", "bad"]})
    monkeypatch.setattr(engine, "_get_stock_list", lambda: stock_info)

    with caplog.at_level("WARNING"):
        out = engine.fetch_and_clean(
            symbols=codes,
            start_date="2024-01-01",
            end_date="2024-02-01",
            exclude_new=True,
            min_listed_days=250,
            exclude_st=False,
            fill_suspend=True,
        )

    assert not out.empty, "全部 NaT list_date 也不应清空（应保留并告警）"
    assert "缺 list_date" in caplog.text


QUALITY_GATE_PATH = os.path.join(DATA_ENGINE_DIR, "scripts", "quality_gate.py")


def _load_quality_gate_module():
    """显式加载 data-engine/scripts/quality_gate.py 为独立模块。"""
    spec = ilu.spec_from_file_location("quality_gate_module", QUALITY_GATE_PATH)
    mod = ilu.module_from_spec(spec)
    sys.modules["quality_gate_module"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_freshness_uses_trading_day_calendar(caplog):
    """OPEN-2026-1008-07③：自然日墙钟 → 交易日历近似，节假周不误标 degraded。

    最新数据周五、asof 下周五：自然日差 = 7（> degraded 阈值 5，旧代码误标 degraded）；
    交易日历近似 = 5（不含周末），应 <= degraded 阈值，不判 degraded。
    调用真函数 DataQualityGate._compute_freshness，不重写被测逻辑。
    变异承重：将源码回退为 `(asof_dt - latest).days`（自然日）→ 返回 7 →
    本断言（期望 5）转红。
    """
    mod = _load_quality_gate_module()
    latest = pd.Timestamp("2024-01-05")  # 周五
    asof = "2024-01-12"  # 下周五（中间跨越一个周末）
    df = pd.DataFrame({"date": [latest]})
    days = mod.DataQualityGate._compute_freshness(df, asof)
    # 自然日算法会得到 7（误标 degraded）；交易日历近似应得 5
    assert days == 5, f"期望交易日历近似为 5，实际 {days}（自然日算法为 7，会误标 degraded）"
