"""OPEN-2026-1008-04: akshare get_stock_list 行业增强护栏回归测试。

测试策略：
- 复用 data-engine scripts 隔离（参考 test_financial_adapter 的 loader）
- mock akshare 为 MagicMock，注入确定性 df 与逐只查询桩
- 验证：双护栏（次数上限 / 耗时预算）提前中止、失败计数告警、股票列表完整返回

护栏行为（best-effort）：行业增强是补充源，无论是否中止/失败，股票列表本身必须照常返回。
"""

from __future__ import annotations

import importlib.util as ilu
import logging
import os
import sys
from unittest import mock

import pandas as pd
import pytest


ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_ENGINE_DIR = os.path.join(ROOT, "skills", "data-engine")


@pytest.fixture
def ak_adapter():
    """隔离 data-engine scripts，mock akshare，返回 (AkshareAdapter, 模块 ak 引用)。"""
    saved = {k: sys.modules.get(k) for k in list(sys.modules) if k == "scripts" or k.startswith("scripts.")}
    for key in list(sys.modules):
        if key == "scripts" or key.startswith("scripts."):
            sys.modules.pop(key, None)

    scripts_dir = os.path.join(DATA_ENGINE_DIR, "scripts")
    spec = ilu.spec_from_file_location(
        "scripts", os.path.join(scripts_dir, "__init__.py"), submodule_search_locations=[scripts_dir]
    )
    pkg = ilu.module_from_spec(spec)
    sys.modules["scripts"] = pkg
    spec.loader.exec_module(pkg)

    # mock 重量级依赖（含 akshare，便于注入确定性行为）
    # 关键隔离纪律：必须「无条件」覆盖为全新 MagicMock，而非仅在缺失时设置——
    # 否则邻居测试若已在 sys.modules 留下真实/異常的 akshare，本 fixture 不会覆盖它，
    # 导致 `ak.stock_individual_info_em.side_effect = fake` 对真实函数失效（"单独跑过、整目录挂"）。
    heavy = ("tushare", "baostock", "akshare", "xtquant", "talib", "pandas_ta")
    saved_heavy = {_m: sys.modules.get(_m) for _m in heavy}
    for _m in heavy:
        sys.modules[_m] = mock.MagicMock()

    try:
        from scripts.adapters.akshare_adapter import AkshareAdapter, ak

        yield AkshareAdapter, ak
    finally:
        for key in list(sys.modules):
            if key == "scripts" or key.startswith("scripts."):
                sys.modules.pop(key, None)
        for k, v in saved.items():
            if v is not None:
                sys.modules[k] = v
        for _m, v in saved_heavy.items():
            if v is None:
                sys.modules.pop(_m, None)
            else:
                sys.modules[_m] = v


def _make_list_df(n):
    return pd.DataFrame(
        {
            "code": [f"{i:06d}.SZ" for i in range(n)],
            "name": [f"股{i}" for i in range(n)],
        }
    )


def _industry_info_df(value):
    # stock_individual_info_em 返回 item/value 两列
    return pd.DataFrame({"item": ["股票简称", "行业", "总市值"], "value": ["x", value, "1"]})


def test_industry_guard_count_limit(ak_adapter, caplog):
    """次数上限护栏：超过 AKSHARE_INDUSTRY_MAX_LOOKUPS 即中止，列表完整返回。"""
    AkshareAdapter, ak = ak_adapter
    n_codes = 10
    ak.stock_info_a_code_name.return_value = _make_list_df(n_codes)
    ak.stock_board_industry_summary_ths.return_value = None
    calls = {"n": 0}

    def fake(symbol):
        calls["n"] += 1
        return _industry_info_df("银行")

    ak.stock_individual_info_em.side_effect = fake

    with caplog.at_level(logging.WARNING, logger="AkshareAdapter"):
        with mock.patch.dict(os.environ, {"AKSHARE_INDUSTRY_MAX_LOOKUPS": "3"}):
            adapter = AkshareAdapter()
            df = adapter.get_stock_list()

    assert len(df) == n_codes, "股票列表必须完整返回（best-effort 行业增强绝不影响列表）"
    # 负载承重断言：恰好 3 次调用；若护栏被移除会变成 10 次 → 测试转红
    assert calls["n"] == 3, "次数上限护栏必须提前中止增强"
    filled = df["industry"].astype(str).str.strip()
    assert (filled[:3] == "银行").all(), "已处理的 3 只应有行业"
    assert (filled[3:] == "").all(), "未处理的剩余股票行业留空"
    assert any("AKSHARE_INDUSTRY_MAX_LOOKUPS" in r.message for r in caplog.records), "中止须有 warning 说明"


def test_industry_guard_time_budget(ak_adapter, caplog):
    """耗时预算护栏：预算耗尽即中止，列表完整返回。"""
    AkshareAdapter, ak = ak_adapter
    n_codes = 10
    ak.stock_info_a_code_name.return_value = _make_list_df(n_codes)
    ak.stock_board_industry_summary_ths.return_value = None
    calls = {"n": 0}

    def fake(symbol):
        calls["n"] += 1
        return _industry_info_df("银行")

    ak.stock_individual_info_em.side_effect = fake

    with caplog.at_level(logging.WARNING, logger="AkshareAdapter"):
        with mock.patch.dict(os.environ, {"AKSHARE_INDUSTRY_TIME_BUDGET_SEC": "0.0"}):
            adapter = AkshareAdapter()
            df = adapter.get_stock_list()

    assert len(df) == n_codes, "股票列表必须完整返回"
    assert calls["n"] == 0, "耗时预算护栏必须立即中止（0 次调用）"
    assert (df["industry"].astype(str).str.strip() == "").all(), "未处理全部行业留空"
    assert any("AKSHARE_INDUSTRY_TIME_BUDGET_SEC" in r.message for r in caplog.records), "中止须有 warning 说明"


def test_industry_failure_counted_not_silent(ak_adapter, caplog):
    """失败不再静默吞掉：计数并在循环结束汇总告警（含失败数），成功项仍补齐。"""
    AkshareAdapter, ak = ak_adapter
    n_codes = 6
    ak.stock_info_a_code_name.return_value = _make_list_df(n_codes)
    ak.stock_board_industry_summary_ths.return_value = None
    calls = {"n": 0}

    def fake(symbol):
        calls["n"] += 1
        if calls["n"] % 2 == 0:
            raise RuntimeError("simulated network error")
        return _industry_info_df("银行")

    ak.stock_individual_info_em.side_effect = fake

    with caplog.at_level(logging.WARNING, logger="AkshareAdapter"):
        adapter = AkshareAdapter()
        df = adapter.get_stock_list()

    assert len(df) == n_codes, "股票列表必须完整返回"
    assert calls["n"] == n_codes, "默认上限 200，全部 6 只都应尝试"
    filled = df["industry"].astype(str).str.strip()
    # 奇数成功(银行)、偶数失败(留空) → 3 成功 3 失败
    assert (filled[0] == "银行") and (filled[1] == "")
    assert any("3" in r.message and "失败" in r.message for r in caplog.records), "须汇总失败计数告警"


def test_industry_default_all_attempted(ak_adapter):
    """默认（无 env 覆盖）：上限 200，10 只全部尝试并补齐行业。"""
    AkshareAdapter, ak = ak_adapter
    n_codes = 10
    ak.stock_info_a_code_name.return_value = _make_list_df(n_codes)
    ak.stock_board_industry_summary_ths.return_value = None
    calls = {"n": 0}

    def fake(symbol):
        calls["n"] += 1
        return _industry_info_df("科技")

    ak.stock_individual_info_em.side_effect = fake

    adapter = AkshareAdapter()
    df = adapter.get_stock_list()

    assert len(df) == n_codes
    assert calls["n"] == n_codes, "默认不触发护栏，应全部尝试"
    assert (df["industry"].astype(str).str.strip() == "科技").all()
