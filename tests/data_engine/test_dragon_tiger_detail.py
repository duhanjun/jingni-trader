#!/usr/bin/env python3
"""P2+ 任务 1 golden：龙虎榜席位明细（get_dragon_tiger_detail）。

锚定 = mock 接口返回的结构化样例（字段形态来自用户现场 prepare_lhb_patterns.py
实测：交易营业部名称/净额/买入金额/卖出金额/类型）。变异承重见 mutate_check.py。
"""
import importlib.util
import sys
from pathlib import Path

import pandas as pd
import pytest

DE = Path(__file__).resolve().parent.parent.parent / "skills/data-engine"
sys.path.insert(0, str(DE))

import akshare as ak  # noqa: E402

spec = importlib.util.spec_from_file_location("de_akshare_adapter", DE / "scripts/adapters/akshare_adapter.py")
ak_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ak_mod)

from scripts.data_types import DATA_TYPES  # noqa: E402


def _mock_detail_df(name_a, name_b, sign=1):
    return pd.DataFrame(
        [
            {"交易营业部名称": name_a, "净额": 681_000_000.0 * sign, "买入金额": 700_000_000.0, "卖出金额": 19_000_000.0, "类型": "机构买入"},
            {"交易营业部名称": name_b, "净额": None, "买入金额": 34_380_000.0, "卖出金额": 1_757_000_000.0, "类型": "沪股通"},
        ]
    )


@pytest.fixture()
def adapter():
    return ak_mod.AkshareAdapter()


def test_registry_wiring(adapter):
    meta = DATA_TYPES["dragon_tiger_detail"]
    assert meta.method_name == "get_dragon_tiger_detail"
    assert adapter.supports("dragon_tiger_detail")


def test_normalization(adapter, monkeypatch):
    calls = []

    def fake_detail(symbol, date, flag):
        calls.append((symbol, date, flag))
        if flag == "买入":
            return _mock_detail_df("机构专用", "沪股通专用", sign=1)
        return _mock_detail_df("机构专用卖出席", "沪股通专用", sign=-1)

    monkeypatch.setattr(ak, "stock_lhb_stock_detail_em", fake_detail)
    df = adapter.get_dragon_tiger_detail(["688256.SH"], "20260401", "20260501", candidate_dates=["20260430"])
    assert list(calls[0]) == ["688256", "20260430", "买入"]  # ticker 去前缀 + 注入日期 + 双方向
    assert len(calls) == 2  # 单日 × 买入/卖出
    assert list(df.columns) == ["code", "trade_date", "direction", "seat_name", "net_amount", "buy_amount", "sell_amount", "seat_type"]
    assert len(df) == 4
    first = df.iloc[0]
    assert first["code"] == "688256.SH" and first["trade_date"] == "20260430"
    assert first["direction"] == "买入" and first["seat_name"] == "机构专用"
    assert first["net_amount"] == pytest.approx(681_000_000.0)
    null_row = df[df["seat_name"] == "沪股通专用"].iloc[0]
    assert pd.isna(null_row["net_amount"]) and null_row["buy_amount"] == pytest.approx(34_380_000.0)
    assert set(df["direction"]) == {"买入", "卖出"}


def test_candidate_dates_injection_skips_daily(adapter, monkeypatch):
    def fake_detail(symbol, date, flag):
        return _mock_detail_df("机构专用", "沪股通专用")

    monkeypatch.setattr(ak, "stock_lhb_stock_detail_em", fake_detail)
    monkeypatch.setattr(
        type(adapter), "get_daily",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("显式注入候选日时不得拉日线")),
    )
    df = adapter.get_dragon_tiger_detail(["688256.SH"], "20260401", "20260501", candidate_dates=["20260430", "20260515"])
    assert sorted(set(df["trade_date"])) == ["20260430", "20260515"]


def test_heuristic_candidates(adapter, monkeypatch):
    daily = pd.DataFrame(
        {
            "date": pd.to_datetime(["20260401", "20260402", "20260403", "20260407"]),
            "close": [100.0, 118.0, 117.0, 117.5],
            "pre_close": [99.0, 100.0, 118.0, 117.0],
            "high": [101.0, 119.0, 118.5, 118.0],
            "low": [98.0, 115.0, 116.0, 116.5],
            "turnover_rate": [5.0, 12.0, 8.0, 35.0],
        }
    )
    monkeypatch.setattr(type(adapter), "get_daily", lambda self, sy, s, e: daily)
    seen_dates = []

    def fake_detail(symbol, date, flag):
        seen_dates.append(date)
        return _mock_detail_df("机构专用", "沪股通专用")

    monkeypatch.setattr(ak, "stock_lhb_stock_detail_em", fake_detail)
    adapter.get_dragon_tiger_detail(["688256.SH"], "20260401", "20260407")
    # 0402 涨跌幅 18%≥15% 命中；0407 涨跌幅 0.43% 但换手 35≥30 命中；0403 不命中
    assert "20260402" in seen_dates and "20260407" in seen_dates
    assert "20260403" not in seen_dates


def test_empty_degradation(adapter, monkeypatch):
    def fake_detail(symbol, date, flag):
        raise RuntimeError("接口超时")

    monkeypatch.setattr(ak, "stock_lhb_stock_detail_em", fake_detail)
    df = adapter.get_dragon_tiger_detail(["688256.SH"], "20260401", "20260501", candidate_dates=["20260430"])
    assert df.empty  # 空表触发降级链（detail 语义：查到席位才有行）


def test_max_candidates(adapter, monkeypatch):
    # max_candidates 截断走 candidate_dates 注入路径（承重等价：上限逻辑两路径共用）；
    # 注入路径避开 get_daily patch 与 conftest sys.modules 重置的交互
    def fake_detail(symbol, date, flag):
        return _mock_detail_df("机构专用", "沪股通专用")

    monkeypatch.setattr(ak, "stock_lhb_stock_detail_em", fake_detail)
    dates_in = [f"202604{d:02d}" for d in range(1, 6)]  # 5 个候选日
    df = adapter.get_dragon_tiger_detail(["688256.SH"], "20260401", "20260408", candidate_dates=dates_in, max_candidates=3)
    assert sorted(set(df["trade_date"])) == ["20260403", "20260404", "20260405"]  # 最近 3 个
