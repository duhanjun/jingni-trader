"""data-engine 财务降级链：字段级合并 + 财务专用链 + 单源兜底 回归护栏（2026-10-17）。

背景（Damon 用户反馈报告，严重度高）：个股综合分析/基本面分析场景下，
ROE/ROA/毛利率/净利率/营收增速/利润增速/负债率/流动比率/经营现金流**全 null**，
报告整体空壳。四条根因叠加：

1. 降级链是「数据源级」而非「字段级」：某个源只要返回一行非空的 DataFrame
   （哪怕只有估值列、9 项财务指标全 None）就 return，后续能补全指标的源
   永远到不了；fetch_financial 末尾只是把缺失列补成 None，不回源补值。
2. baostock 在默认链中段截胡 akshare（默认链 local→westock→baostock→akshare→
   websearch，而 baostock.get_financial 只要 symbols 非空就必然构造非空行）。
3. local 缓存脏数据忽略 --force：被污染成「只有估值」的缓存在 7 天 TTL 内持续吐出。
4. 宿主环境残留 DATA_BACKEND → 整条降级链被覆盖为单源，字段缺失时无兜底。

本文件按上述四点各钉一条可执行的测试用例。

测试纪律：
- **不联网**：provider 一律 mock / fixture，真实 baostock 接口在本环境返回空、
  akshare stock_individual_info_em 走代理会 ProxyError，落 pinnacle 依赖会让
  测试在别人的机器上随机红。
- **测试不重写被测逻辑**：合并行为一律经 DataEngine.fetch_financial /
  fetch_valuation 的真实实现观察，不在测试里自己实现一遍 coalesce。
- scripts 包登记：engine 与 adapter 必须在**同一次** scripts 注册下加载，否则
  二者持有不同的 errors 类对象，isinstance 降级判定必失败（既有踩坑记录）。
"""

from __future__ import annotations

import os
import sys
import json
import time
import importlib.util as ilu
from unittest import mock

import pytest
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_ENGINE_DIR = os.path.join(ROOT, "skills", "data-engine")
SCRIPTS_DIR = os.path.join(DATA_ENGINE_DIR, "scripts")

_MOCK_MODULES = ("tushare", "baostock", "akshare", "xtquant", "gm", "pytdx", "wind", "ifind", "talib", "pandas_ta")


def _register_scripts():
    """把 data-engine/scripts 登记为 sys.modules['scripts'] 并返回该包。"""
    for key in list(sys.modules.keys()):
        if key == "scripts" or key.startswith("scripts."):
            sys.modules.pop(key, None)
    init_py = os.path.join(SCRIPTS_DIR, "__init__.py")
    spec = ilu.spec_from_file_location("scripts", init_py, submodule_search_locations=[SCRIPTS_DIR])
    pkg = ilu.module_from_spec(spec)
    sys.modules["scripts"] = pkg
    spec.loader.exec_module(pkg)
    for _m in _MOCK_MODULES:
        sys.modules.setdefault(_m, mock.MagicMock())
    return sys.modules["scripts"]


@pytest.fixture(scope="module")
def engine_mod():
    """在同一次 scripts 注册下加载 data-engine 引擎模块。"""
    saved = {k: v for k, v in sys.modules.items() if k == "scripts" or k.startswith("scripts.")}
    try:
        _register_scripts()
        engine_py = os.path.join(DATA_ENGINE_DIR, "engine.py")
        spec = ilu.spec_from_file_location("_de_fin_merge_probe", engine_py)
        mod = ilu.module_from_spec(spec)
        sys.modules["_de_fin_merge_probe"] = mod
        spec.loader.exec_module(mod)
        return mod
    finally:
        for key in list(sys.modules.keys()):
            if key == "scripts" or key.startswith("scripts."):
                sys.modules.pop(key, None)
        for k, v in saved.items():
            sys.modules[k] = v


# ============================================================================
# 构造工具
# ============================================================================

_STD_COLS = [
    "code",
    "report_date",
    "pe_ttm",
    "pb",
    "ps_ttm",
    "dv_ratio",
    "roe",
    "roa",
    "gross_margin",
    "net_margin",
    "revenue_growth",
    "profit_growth",
    "debt_ratio",
    "current_ratio",
    "quick_ratio",
    "ocf",
    "industry",
    "name",
    "disclosure_date",
]

_METRIC_COLS = [
    "roe",
    "roa",
    "gross_margin",
    "net_margin",
    "revenue_growth",
    "profit_growth",
    "debt_ratio",
    "current_ratio",
    "quick_ratio",
    "ocf",
]


def _valuation_shell_df(code="600519.SH", pe=111.0, pb=9.9, ps=28.0, dv=1.1):
    """「只有估值」的空壳帧——本次缺陷的致病形态（finance 指标列全缺）。"""
    return pd.DataFrame(
        {
            "code": [code],
            "report_date": ["20240930"],
            "pe_ttm": [pe],
            "pb": [pb],
            "ps_ttm": [ps],
            "dv_ratio": [dv],
        }
    )


def _metrics_only_df(code="600519.SH"):
    """只有财务指标帧（无估值）——模拟 akshare 侧补齐。"""
    data = {"code": [code], "report_date": ["20240930"]}
    for col in _METRIC_COLS:
        data[col] = [3.95]
    return pd.DataFrame(data)


def _full_df(code="600519.SH", pe=12.5):
    """完整帧（估值 + 全部财务指标）。"""
    df = _valuation_shell_df(code=code, pe=pe)
    for col in _METRIC_COLS:
        df[col] = [3.95]
    return df


class _RecordingProviders(dict):
    """按 backend 返回指定 provider，并记录实际调用顺序。

    ⚠️ DataEngine.__init__ 会先加载一次首源适配器（_init_provider_with_fallback），
    它会污染调用顺序记录。故取数前必须显式 `reset()`，只记录**本次取数**的调用。
    """

    def __init__(self, mapping):
        super().__init__(mapping)
        self.call_order: list = []

    def reset(self):
        self.call_order.clear()

    def get(self, backend, **kwargs):  # noqa: D102
        self.call_order.append(backend)
        return self[backend]


def _provider_returning(df):
    p = mock.MagicMock()
    p.get_financial.return_value = df
    return p


def _provider_raising(exc):
    p = mock.MagicMock()
    p.get_financial.side_effect = exc
    return p


def _run_fetch(engine_mod, providers, data_sources, symbols=("600519.SH",), fields=None, method="financial"):
    """用给定 provider 映射跑一次 fetch_financial / fetch_valuation。"""
    recorder = _RecordingProviders(providers)

    def fake_load_adapter(backend, **kwargs):
        return recorder.get(backend, **kwargs)

    with mock.patch.object(engine_mod, "_load_adapter", side_effect=fake_load_adapter):
        engine = engine_mod.DataEngine(data_sources=list(data_sources))
        recorder.reset()  # 丢弃构造期对首源的加载
        if method == "financial":
            result = engine.fetch_financial(list(symbols), "20240930", fields=fields)
        else:
            result = engine.fetch_valuation(list(symbols), "20240930")
    return engine, result, recorder


# ============================================================================
# P0-1  字段级合并（根治：不再「首个非空源即 return」）
# ============================================================================


@pytest.mark.skill_data_engine
@pytest.mark.unit
class TestFieldLevelMerge:
    def test_financial_merge_fills_missing_fields_from_later_source(self, engine_mod):
        """源 A 只有估值（缺陷致病形态的空壳帧）、源 C 有指标 → 合并后两者都有值。

        这是本次缺陷的**核心承重用例**：旧实现在源 A（非空首帧）即 return，
        源 C 永远不会被调用，9 项指标全 None。回退到「首个非空即 return」时
        本用例必须转红（指标为 None / 源 C 未被调用）。
        """
        providers = {
            "local": _provider_returning(_valuation_shell_df(pe=111.0)),
            "westock": _provider_raising(engine_mod.DataNotFoundError("westock", "腾讯公网不可达")),
            "akshare": _provider_returning(_metrics_only_df()),
        }

        engine, result, recorder = _run_fetch(engine_mod, providers, ["local", "westock", "akshare"])

        # ① 后续源必须被调用（旧实现在这一断言上必红）
        assert "akshare" in recorder.call_order, "链路未向后续源补齐，仍是首个非空源即停"
        # ② 首源的估值要保留（先到为准），不能后续源覆盖
        assert result["pe_ttm"].iloc[0] == 111.0
        # ③ 后续源补的 9 项指标全部到位
        for col in _METRIC_COLS:
            assert not pd.isna(result[col].iloc[0]), f"{col} 仍为缺失值，字段级合并未生效"
        assert result["roe"].iloc[0] == 3.95
        # ④ 仍然是「一行一标的」
        assert len(result) == 1
        # ⑤ 标准 schema 列齐全
        assert list(result.columns) == _STD_COLS

    def test_financial_merge_first_wins_and_no_overwrite(self, engine_mod):
        """同一字段两源都有值时，保留**链上更靠前**的那个（不允许后来者覆盖）。"""
        first = _full_df(pe=111.0)
        second = _full_df(pe=222.0)
        providers = {
            "local": _provider_returning(first),
            "akshare": _provider_returning(second),
        }
        # 首帧已完备 → 不该再往下走（省一轮网络）。
        # ⚠️ call_order 在构造后被 reset：此时为空表示「取数过程没有加载任何新源」
        # （首源在 __init__ 里已由 _init_provider_with_fallback 加载完毕）。
        engine, result, recorder = _run_fetch(engine_mod, providers, ["local", "akshare"])
        assert result["pe_ttm"].iloc[0] == 111.0
        assert recorder.call_order == [], "字段已完备却仍加载了后续源（多余网络开销）"
        providers["akshare"].get_financial.assert_not_called(), "字段已完备仍调用了次源"
        assert engine.backend == "local"

    def test_valuation_merge_fills_missing_column_and_keeps_schema(self, engine_mod):
        """fetch_valuation 复用同一条链，也必须拿到字段级补齐，且列契约不变。"""
        partial = pd.DataFrame({"code": ["600519.SH"], "report_date": ["20240930"], "pe_ttm": [12.5]})
        full = pd.DataFrame(
            {
                "code": ["600519.SH"],
                "report_date": ["20240930"],
                "pe_ttm": [999.0],
                "pb": [9.9],
                "ps_ttm": [28.0],
                "dv_ratio": [1.1],
            }
        )
        providers = {
            "westock": _provider_returning(partial),
            "local": _provider_returning(full),
        }

        _, result, recorder = _run_fetch(engine_mod, providers, ["westock", "local"], method="valuation")

        expected_cols = ["code", "trade_date", "pe_ttm", "pb", "ps_ttm", "dv_ratio"]
        assert list(result.columns) == expected_cols, "估值列契约被破坏"
        assert result["pe_ttm"].iloc[0] == 12.5, "先到为准被破坏"
        for col in ("pb", "ps_ttm", "dv_ratio"):
            assert not pd.isna(result[col].iloc[0]), f"{col} 未被后续源补齐"
        assert "local" in recorder.call_order
        assert len(result) == 1

    def test_merge_does_not_drop_symbols_only_covered_by_later_source(self, engine_mod):
        """后续源覆盖到的新标的也要并入结果（不是只补字段）。"""
        only_a = _valuation_shell_df(code="600000.SH")
        only_b = _metrics_only_df(code="600001.SH")
        providers = {
            "local": _provider_returning(pd.concat([only_a], ignore_index=True)),
            "akshare": _provider_returning(only_b),
        }
        _, result, _ = _run_fetch(
            engine_mod,
            providers,
            ["local", "akshare"],
            symbols=("600000.SH", "600001.SH"),
        )
        codes = list(result["code"])
        assert set(codes) == {"600000.SH", "600001.SH"}, f"标的丢失: {codes}"

    def test_all_sources_fail_still_returns_empty_standard_df(self, engine_mod):
        """反向对照：全源失败仍返回标准 schema 空表（不抛、不伪造）。"""
        providers = {
            "local": _provider_raising(engine_mod.DataNotFoundError("local", "本地缓存无数据")),
            "akshare": _provider_raising(engine_mod.NetworkError("akshare", "网络错误")),
        }
        _, result, _ = _run_fetch(engine_mod, providers, ["local", "akshare"])
        assert result.empty
        assert list(result.columns) == _STD_COLS


# ============================================================================
# P0-1/P0-2  run() 标准管线的真实路径：fetch_by_type("financial")
#
# ⚠️ 为何单独钉这一段：DataEngine.fetch_financial 当前除测试外**没有调用方**，
# run() 的补充财务取数走的是 fetch_by_type（DEFAULT_SUPPLEMENTARY_TYPES 含
# "financial"）。它原本同样「首个非空源即 return」且用 self.data_sources 原序，
# 只改 fetch_financial 那条链不会修好用户侧症状。
# ============================================================================


def _adapter_returning(df):
    p = mock.MagicMock()
    p.supports.return_value = True
    p.fetch.return_value = df
    return p


@pytest.mark.skill_data_engine
@pytest.mark.unit
class TestFetchByTypeFieldLevelMerge:
    def test_fetch_by_type_financial_merges_across_sources(self, engine_mod):
        """生产路径：local 空壳 → akshare 补指标 → 仍缺一项则继续到链尾 baostock。"""
        aks_partial = _metrics_only_df().drop(columns=["ocf"])  # 故意留一个缺口
        bs_partial = pd.DataFrame({"code": ["600519.SH"], "report_date": ["20240930"], "ocf": [1.0e9]})
        providers = {
            "local": _adapter_returning(_valuation_shell_df(pe=111.0)),
            "baostock": _adapter_returning(bs_partial),
            "akshare": _adapter_returning(aks_partial),
        }
        recorder = _RecordingProviders(providers)

        def fake_load_adapter(backend, **kwargs):
            return recorder.get(backend, **kwargs)

        with mock.patch.object(engine_mod, "_load_adapter", side_effect=fake_load_adapter):
            engine = engine_mod.DataEngine(data_sources=["local", "baostock", "akshare"])
            recorder.reset()
            df, backend = engine.fetch_by_type(
                "financial",
                symbols=["600519.SH"],
                start_date="2024-01-01",
                end_date="2024-09-30",
                report_date="20240930",
            )

        assert not df.empty
        for col in _METRIC_COLS:
            assert not pd.isna(df[col].iloc[0]), f"{col} 在 fetch_by_type 路径上仍缺值"
        assert df["pe_ttm"].iloc[0] == 111.0, "首源估值应保留（后续源不得覆盖）"
        assert df["ocf"].iloc[0] == 1.0e9, "链尾源补的字段应生效"
        assert backend == "local", "active_backend 应指向首个贡献源"
        assert recorder.call_order.index("akshare") < recorder.call_order.index("baostock"), (
            "财务降尾链未生效（akshare 应排在 baostock 之前）"
        )

    def test_fetch_by_type_financial_all_empty_still_empty(self, engine_mod):
        """反向对照：全源空 → 仍返回空表，不伪造、不抛。"""
        providers = {
            "local": _adapter_returning(pd.DataFrame()),
            "akshare": _adapter_returning(pd.DataFrame(columns=_STD_COLS)),
        }

        def fake_load_adapter(backend, **kwargs):
            return providers[backend]

        with mock.patch.object(engine_mod, "_load_adapter", side_effect=fake_load_adapter):
            engine = engine_mod.DataEngine(data_sources=["local", "akshare"])
            df, backend = engine.fetch_by_type(
                "financial",
                symbols=["600519.SH"],
                start_date="2024-01-01",
                end_date="2024-09-30",
                report_date="20240930",
            )

        assert df.empty
        assert backend == ""

    def test_fetch_by_type_non_financial_unchanged(self, engine_mod):
        """非财务类型仍是「首个非空源即返回」（不扩大改动面）。"""
        dfa = pd.DataFrame({"code": ["600519.SH"], "date": ["2024-01-02"], "close": [1.0]})
        providers = {
            "local": _adapter_returning(dfa),
            "akshare": _adapter_returning(dfa.assign(close=2.0)),
        }
        recorder = _RecordingProviders(providers)

        def fake_load_adapter(backend, **kwargs):
            return recorder.get(backend, **kwargs)

        with mock.patch.object(engine_mod, "_load_adapter", side_effect=fake_load_adapter):
            engine = engine_mod.DataEngine(data_sources=["local", "akshare"])
            recorder.reset()
            df, backend = engine.fetch_by_type(
                "daily",
                symbols=["600519.SH"],
                start_date="2024-01-01",
                end_date="2024-09-30",
            )

        assert df["close"].iloc[0] == 1.0
        assert recorder.call_order == ["local"], "非财务类型不应被改成合并/继续降级行为"


# ============================================================================
# P0-2  财务取数专用链（baostock 降到尾部）
# ============================================================================


@pytest.mark.skill_data_engine
@pytest.mark.unit
class TestFinancialBackendChain:
    def test_financial_chain_demotes_baostock_to_tail(self, engine_mod):
        """财务链：baostock 从链中第三位降到末位，akshare 排到它前面。"""
        with mock.patch.object(engine_mod, "_load_adapter", return_value=_provider_returning(_full_df())):
            engine = engine_mod.DataEngine(data_sources=["local", "westock", "baostock", "akshare", "websearch"])
        assert engine.data_sources == ["local", "westock", "baostock", "akshare", "websearch"]
        assert engine.financial_data_sources() == ["local", "westock", "akshare", "websearch", "baostock"]

    def test_financial_fetch_reaches_akshare_before_baostock(self, engine_mod):
        """行为验证：baostock 返回空壳帧时，akshare 必须被排在它前面调用到。"""
        providers = {
            "local": _provider_raising(engine_mod.DataNotFoundError("local", "缓存无数据")),
            "baostock": _provider_returning(_valuation_shell_df(pe=99.0)),
            "akshare": _provider_returning(_metrics_only_df()),
        }

        _, result, recorder = _run_fetch(
            engine_mod,
            providers,
            ["local", "baostock", "akshare"],
        )

        assert recorder.call_order.index("akshare") < recorder.call_order.index("baostock"), (
            "财务链未按 P0-2 降尾，baostock 仍抢在 akshare 之前"
        )
        assert result["roe"].iloc[0] == 3.95
        assert result["pe_ttm"].iloc[0] == 99.0

    def test_valuation_chain_keeps_baostock_position(self, engine_mod):
        """估值链不套用降尾：baostock 能一次给全估值时就停在 baostock。"""
        providers = {
            "baostock": _provider_returning(_valuation_shell_df(pe=33.0, pb=8.8, ps=27.0, dv=2.2)),
            "akshare": _provider_returning(_valuation_shell_df(pe=1.0, pb=1.0, ps=1.0, dv=1.0)),
        }

        # data_sources 里 baostock 在 akshare 之前（默认链原序）
        engine, result, recorder = _run_fetch(
            engine_mod,
            providers,
            ["baostock", "akshare"],
            method="valuation",
        )

        assert recorder.call_order == [], "估值链被误套用了财务降尾（额外加载了后续源）"
        providers["akshare"].get_financial.assert_not_called(), "估值已完备仍调用了次源"
        assert engine.backend == "baostock"
        assert result["pe_ttm"].iloc[0] == 33.0


# ============================================================================
# P1-1  baostock.get_financial 语义修正
# ============================================================================


class _FakeRs:
    """baostock ResultSet 桩：error_code / next / get_row_data / fields。"""

    def __init__(self, fields, rows, error_code="0"):
        self._fields = fields
        self._rows = list(rows)
        self._idx = 0
        self.error_code = error_code

    def next(self):
        if self._idx < len(self._rows):
            self._idx += 1
            return True
        return False

    def get_row_data(self):
        return self._rows[self._idx - 1]

    @property
    def fields(self):
        return self._fields


def _load_baostock_adapter(bs_mock):
    """在同一次 scripts 注册下加载 baostock_adapter。"""
    saved = {k: v for k, v in sys.modules.items() if k == "scripts" or k.startswith("scripts.")}
    saved_bs = sys.modules.get("baostock")
    try:
        _register_scripts()
        sys.modules["baostock"] = bs_mock
        ada_py = os.path.join(SCRIPTS_DIR, "adapters", "baostock_adapter.py")
        spec = ilu.spec_from_file_location("_bs_adapter_probe", ada_py)
        mod = ilu.module_from_spec(spec)
        sys.modules["_bs_adapter_probe"] = mod
        spec.loader.exec_module(mod)
        return mod
    finally:
        for key in list(sys.modules.keys()):
            if key == "scripts" or key.startswith("scripts."):
                sys.modules.pop(key, None)
        for k, v in saved.items():
            sys.modules[k] = v
        if saved_bs is not None:
            sys.modules["baostock"] = saved_bs


def _bs_mock_empty_finance_with_valuation():
    """复刻本环境形态：四个财报接口全空，但日线衍生估值（peTTM/pbMRQ/psTTM）有值。"""
    bs = mock.MagicMock()
    bs.login.return_value = "0"
    empty = _FakeRs([], [])
    bs.query_stock_industry.return_value = _FakeRs(["code", "industry"], [["sh.600519", "食品饮料"]])
    bs.query_stock_basic.return_value = _FakeRs(["code", "code_name"], [["sh.600519", "贵州茅台"]])
    bs.query_growth_data.return_value = empty
    bs.query_profit_data.return_value = empty
    bs.query_balance_data.return_value = empty
    bs.query_cash_flow_data.return_value = empty
    bs.query_history_k_data_plus.return_value = _FakeRs(
        ["date", "code", "peTTM", "pbMRQ", "psTTM", "pcfNcfTTM"],
        [["2024-09-30", "sh.600519", "20.5", "8.8", "26.9", "30.1"]],
    )
    return bs


@pytest.mark.skill_data_engine
@pytest.mark.unit
class TestBaostockFinancialSemantics:
    def test_only_valuation_filled_returns_empty_to_trigger_fallback(self):
        """只有估值、9 项财务指标全缺 → 返回空表（不再伪装成取数成功）。"""
        mod = _load_baostock_adapter(_bs_mock_empty_finance_with_valuation())
        adapter = mod.BaostockAdapter()

        result = adapter.get_financial(["600519.SH"], "20240930", [])

        assert result.empty, "财务指标全缺却返回了非空帧——降级链会在此停住（本次缺陷根因）"
        # 列契约保持标准 schema，下游 `if df.empty` 与补列逻辑不受影响
        assert list(result.columns)[:2] == ["code", "report_date"]

    def test_metrics_present_returns_data(self):
        """阳性对照：财报接口正常返回时不得被判定为空（杜绝「一刀切返空表」）。"""
        bs = _bs_mock_empty_finance_with_valuation()
        bs.query_profit_data.return_value = _FakeRs(
            ["code", "roeAvg", "npMargin", "gpMargin"],
            [["sh.600519", "0.0395", "0.52", "0.91"]],
        )
        bs.query_balance_data.return_value = _FakeRs(
            ["code", "currentRatio", "quickRatio", "liabilityToAsset"],
            [["sh.600519", "4.2", "3.1", "0.17"]],
        )
        mod = _load_baostock_adapter(bs)
        adapter = mod.BaostockAdapter()

        result = adapter.get_financial(["600519.SH"], "20240930", [])

        assert not result.empty, "有真实财务指标却被判为空——本源被误永久踢出降级链"
        # ⚠️ 只断言「取到了值」，不断言具体数值：baostock 的 roeAvg / liabilityToAsset
        # 经 _to_num **原样透传**（小数形态，如 0.0395），与 akshare 的百分数口径（3.95）
        # 不是同一量纲。该差异本环境无法实盘核对（baostock 财报接口当前返回空），
        # 已作为遗留风险上报，此处不把它钉成契约。
        assert not pd.isna(result["roe"].iloc[0])
        assert not pd.isna(result["debt_ratio"].iloc[0])
        # baostock 不提供 ROA / OCF（源码级显式 None）——这两项不参与判空
        assert pd.isna(result["roa"].iloc[0])

    def test_valuation_only_request_is_not_treated_as_empty(self):
        """阴性对照：调用方只要估值时不得触发判空（估值本来就是它的强项）。"""
        mod = _load_baostock_adapter(_bs_mock_empty_finance_with_valuation())
        adapter = mod.BaostockAdapter()

        result = adapter.get_financial(["600519.SH"], "20240930", ["pe_ttm", "pb", "ps_ttm", "dv_ratio"])

        assert not result.empty, "仅请求估值字段时不应被判为空"
        assert result["pe_ttm"].iloc[0] == pytest.approx(20.5)


# ============================================================================
# P1-2  --force 穿透本地缓存
# ============================================================================


@pytest.fixture
def poisoned_cache(tmp_path):
    """写一份「新鲜但在 TTL 内被污染」的财务缓存（只有估值列）。"""
    cache_dir = str(tmp_path)
    sym_dir = os.path.join(cache_dir, "financial")
    os.makedirs(sym_dir, exist_ok=True)
    parquet = os.path.join(sym_dir, "600519.SH.parquet")
    _valuation_shell_df().to_parquet(parquet, index=False)
    with open(parquet + ".meta.json", "w", encoding="utf-8") as f:
        json.dump({"fetch_ts": time.time()}, f)
    return cache_dir


def _load_local_adapter():
    saved = {k: v for k, v in sys.modules.items() if k == "scripts" or k.startswith("scripts.")}
    try:
        _register_scripts()
        ada_py = os.path.join(SCRIPTS_DIR, "adapters", "local_adapter.py")
        spec = ilu.spec_from_file_location("_local_adapter_probe", ada_py)
        mod = ilu.module_from_spec(spec)
        sys.modules["_local_adapter_probe"] = mod
        spec.loader.exec_module(mod)
        return mod
    finally:
        for key in list(sys.modules.keys()):
            if key == "scripts" or key.startswith("scripts."):
                sys.modules.pop(key, None)
        for k, v in saved.items():
            sys.modules[k] = v


@pytest.mark.skill_data_engine
@pytest.mark.unit
class TestForceRefreshPiercesLocalCache:
    def test_cache_is_read_when_no_force(self, poisoned_cache, monkeypatch):
        """阳性对照（不 force 时缓存必须照常命中）：证明不是把缓存整体废掉。"""
        monkeypatch.delenv("QUANT_FORCE_REFRESH", raising=False)
        mod = _load_local_adapter()
        adapter = mod.LocalAdapter(cache_dir=poisoned_cache)

        df = adapter._read("600519.SH", "financial")

        assert df is not None and not df.empty, "未 force 时也应读到缓存"

    def test_force_env_bypasses_fresh_cache(self, poisoned_cache, monkeypatch):
        """--force（QUANT_FORCE_REFRESH=1）必须穿透 TTL 命中的缓存。"""
        monkeypatch.setenv("QUANT_FORCE_REFRESH", "1")
        mod = _load_local_adapter()
        adapter = mod.LocalAdapter(cache_dir=poisoned_cache)

        df = adapter._read("600519.SH", "financial")

        assert df is None, "强制刷新未穿透本地缓存——脏缓存会在 7 天 TTL 内持续吐出"

    def test_force_constructor_flag_and_file_survives(self, poisoned_cache, monkeypatch):
        """force_refresh 构造参数优先；且旁路读取不删除文件（缓存可再生，删除更激进）。"""
        monkeypatch.delenv("QUANT_FORCE_REFRESH", raising=False)
        mod = _load_local_adapter()

        forced = mod.LocalAdapter(cache_dir=poisoned_cache, force_refresh=True)
        assert forced._read("600519.SH", "financial") is None

        not_forced = mod.LocalAdapter(cache_dir=poisoned_cache, force_refresh=False)
        assert not_forced._read("600519.SH", "financial") is not None

        assert os.path.exists(os.path.join(poisoned_cache, "financial", "600519.SH.parquet")), (
            "强制刷新只应旁路读取，不应删除缓存文件"
        )


# ============================================================================
# P2  单源模式缺失字段兜底
# ============================================================================


@pytest.mark.skill_data_engine
@pytest.mark.unit
class TestDataBackendKeepsFallbackChain:
    def test_data_backend_prefers_source_but_keeps_chain(self, monkeypatch):
        """DATA_BACKEND=baostock：首选源置顶，默认链兜底追加在后（旧行为是整体覆盖）。"""
        monkeypatch.setenv("DATA_BACKEND", "baostock")
        monkeypatch.delenv("DATA_BACKENDS", raising=False)

        cfg_py = os.path.join(SCRIPTS_DIR, "config.py")
        saved = {k: v for k, v in sys.modules.items() if k == "scripts" or k.startswith("scripts.")}
        try:
            _register_scripts()
            spec = ilu.spec_from_file_location("scripts.config", cfg_py)
            mod = ilu.module_from_spec(spec)
            sys.modules["scripts.config"] = mod
            spec.loader.exec_module(mod)

            chain = list(mod.DEFAULT_DATA_SOURCES)
            assert chain[0] == "baostock", "DATA_BACKEND 指定的源应置顶"
            assert len(chain) > 1, "单源模式不应再整体覆盖降级链（残留 DATA_BACKEND 会整体失败）"
            assert "akshare" in chain, "默认链兜底未保留"
            assert chain.count("baostock") == 1, "首选源不应在链里重复出现"
        finally:
            for key in list(sys.modules.keys()):
                if key == "scripts" or key.startswith("scripts."):
                    sys.modules.pop(key, None)
            for k, v in saved.items():
                sys.modules[k] = v


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
