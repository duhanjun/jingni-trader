"""baostock 适配器单元测试（任务 #32：三项 reference 方法）。

覆盖：
- get_dividend（query_dividend_data）→ 标准分红契约 code/date/dividend_type/cash_dividend_ratio
- get_trade_calendar（query_trade_dates）→ 标准日历契约 date/is_trading/month_end/quarter_end/year_end
- get_forecast（query_forecast_report）→ 标准预告契约 code/report_date/profit_mean/min/max
- 失败/空返回 → 抛 DataNotFoundError（触发引擎降级，不静默空返回）
- SUPPORTED_DATA_TYPES 含 8 项（含新增 3 项）

设计：mock baostock 模块后动态加载适配器，构造假 ResultSet 模拟官方 API 返回。
锚点 600519（贵州茅台）用于 schema 校验。
"""

from __future__ import annotations

import os
import sys
import importlib.util as ilu
from unittest import mock

import pytest
import pandas as pd


ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_ENGINE_DIR = os.path.join(ROOT, "skills", "data-engine")
SCRIPTS_DIR = os.path.join(DATA_ENGINE_DIR, "scripts")
ADAPTER_PATH = os.path.join(SCRIPTS_DIR, "adapters", "baostock_adapter.py")
ERRORS_PATH = os.path.join(SCRIPTS_DIR, "errors.py")


class _FakeResultSet:
    """模拟 baostock 返回的 ResultSet：error_code / next / get_row_data / fields。"""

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


def _make_bs_mock(dividend_rs=None, calendar_rs=None, forecast_rs=None):
    """构造 baostock MagicMock，login 与三个 query 方法按需在 return_value 上替换。"""
    bs = mock.MagicMock()
    bs.login.return_value = "0"
    if dividend_rs is not None:
        bs.query_dividend_data.return_value = dividend_rs
    if calendar_rs is not None:
        bs.query_trade_dates.return_value = calendar_rs
    if forecast_rs is not None:
        bs.query_forecast_report.return_value = forecast_rs
    return bs


def _load_modules(bs_mock):
    """mock baostock 模块后动态加载 adapter + errors。"""
    for key in list(sys.modules.keys()):
        if key == "scripts" or key.startswith("scripts."):
            sys.modules.pop(key, None)
    sys.modules["baostock"] = bs_mock

    init_py = os.path.join(SCRIPTS_DIR, "__init__.py")
    spec = ilu.spec_from_file_location("scripts", init_py, submodule_search_locations=[SCRIPTS_DIR])
    pkg = ilu.module_from_spec(spec)
    sys.modules["scripts"] = pkg
    spec.loader.exec_module(pkg)

    err_spec = ilu.spec_from_file_location("scripts.errors", ERRORS_PATH)
    err_mod = ilu.module_from_spec(err_spec)
    sys.modules["scripts.errors"] = err_mod
    err_spec.loader.exec_module(err_mod)

    ad_spec = ilu.spec_from_file_location("scripts.adapters.baostock_adapter", ADAPTER_PATH)
    ad_mod = ilu.module_from_spec(ad_spec)
    sys.modules["scripts.adapters.baostock_adapter"] = ad_mod
    ad_spec.loader.exec_module(ad_mod)
    return ad_mod, err_mod


@pytest.mark.skill_data_engine
@pytest.mark.unit
class TestBaostockSupportedTypes:
    def test_declares_9_types(self):
        """REQ-2026-1014（2026-10-14）：+fund_etf_list（query_daily_history_k_ETF
        某日全市场 ETF 快照，接 fund_etf_list 降级位）→ 8+1=9。"""
        bs = _make_bs_mock()
        mod, _ = _load_modules(bs)
        expected = {
            "daily",
            "kline",
            "financial",
            "basic_stock_list",
            "basic_adjust_factor",
            "ref_dividend",
            "basic_trade_calendar",
            "ref_forecast",
            "fund_etf_list",
        }
        assert mod.BaostockAdapter.SUPPORTED_DATA_TYPES == expected


@pytest.mark.skill_data_engine
@pytest.mark.unit
class TestBaostockGetDividend:
    def test_normalizes_to_standard_contract(self):
        bs = _make_bs_mock(
            dividend_rs=_FakeResultSet(
                ["code", "dividendPeriod", "year", "dividendType", "cashDividendRatio"],
                [["sh.600519", "2023年中报", "2023", "10派X元", "1.5000"]],
            )
        )
        mod, errs = _load_modules(bs)
        adapter = mod.BaostockAdapter()
        df = adapter.get_dividend(["600519.SH"])
        assert not df.empty
        assert set(["code", "date", "dividend_type", "cash_dividend_ratio"]).issubset(df.columns)
        assert (df["code"] == "600519.SH").all()
        assert df["date"].iloc[0] == "2023"  # 报告期年份前缀
        assert df["dividend_type"].iloc[0] == "10派X元"
        assert abs(float(df["cash_dividend_ratio"].iloc[0]) - 1.5) < 1e-6

    def test_empty_raises_data_not_found(self):
        bs = _make_bs_mock(dividend_rs=_FakeResultSet(["code"], []))
        mod, errs = _load_modules(bs)
        adapter = mod.BaostockAdapter()
        with pytest.raises(errs.DataNotFoundError):
            adapter.get_dividend(["600519.SH"])

    def test_no_symbols_raises(self):
        bs = _make_bs_mock()
        mod, errs = _load_modules(bs)
        adapter = mod.BaostockAdapter()
        with pytest.raises(errs.DataNotFoundError):
            adapter.get_dividend([])


@pytest.mark.skill_data_engine
@pytest.mark.unit
class TestBaostockGetTradeCalendar:
    def test_normalizes_to_standard_contract(self):
        bs = _make_bs_mock(
            calendar_rs=_FakeResultSet(
                ["date", "is_trading_day"],
                [["2024-01-02", "1"], ["2024-01-01", "0"], ["2024-01-31", "1"]],
            )
        )
        mod, errs = _load_modules(bs)
        adapter = mod.BaostockAdapter()
        df = adapter.get_trade_calendar("2024-01-01", "2024-01-31")
        assert not df.empty
        assert set(["date", "is_trading", "month_end", "quarter_end", "year_end"]).issubset(df.columns)
        # 2024-01-02 为交易日，2024-01-01 非交易
        row_02 = df[df["date"] == "2024-01-02"].iloc[0]
        row_01 = df[df["date"] == "2024-01-01"].iloc[0]
        assert bool(row_02["is_trading"]) is True
        assert bool(row_01["is_trading"]) is False
        # 2024-01-31 是月末且交易日 → month_end 应为 True
        row_31 = df[df["date"] == "2024-01-31"].iloc[0]
        assert bool(row_31["month_end"]) is True

    def test_empty_raises_data_not_found(self):
        bs = _make_bs_mock(calendar_rs=_FakeResultSet(["date"], []))
        mod, errs = _load_modules(bs)
        adapter = mod.BaostockAdapter()
        with pytest.raises(errs.DataNotFoundError):
            adapter.get_trade_calendar("2024-01-01", "2024-01-31")

    def test_error_code_raises(self):
        bs = _make_bs_mock(calendar_rs=_FakeResultSet(["date"], [], error_code="1"))
        mod, errs = _load_modules(bs)
        adapter = mod.BaostockAdapter()
        with pytest.raises(errs.DataNotFoundError):
            adapter.get_trade_calendar("2024-01-01", "2024-01-31")


@pytest.mark.skill_data_engine
@pytest.mark.unit
class TestBaostockGetForecast:
    def test_normalizes_to_standard_contract(self):
        bs = _make_bs_mock(
            forecast_rs=_FakeResultSet(
                ["code", "statDate", "profitMean", "profitMin", "profitMax"],
                [["sh.600519", "2024-06-30", "3500000000", "3000000000", "4000000000"]],
            )
        )
        mod, errs = _load_modules(bs)
        adapter = mod.BaostockAdapter()
        df = adapter.get_forecast(["600519.SH"])
        assert not df.empty
        assert set(["code", "report_date", "profit_mean", "profit_min", "profit_max"]).issubset(df.columns)
        assert (df["code"] == "600519.SH").all()
        assert df["report_date"].iloc[0] == "2024-06-30"
        assert abs(float(df["profit_mean"].iloc[0]) - 3.5e9) < 1.0

    def test_empty_raises_data_not_found(self):
        bs = _make_bs_mock(forecast_rs=_FakeResultSet(["code"], []))
        mod, errs = _load_modules(bs)
        adapter = mod.BaostockAdapter()
        with pytest.raises(errs.DataNotFoundError):
            adapter.get_forecast(["600519.SH"])

    def test_no_symbols_raises(self):
        bs = _make_bs_mock()
        mod, errs = _load_modules(bs)
        adapter = mod.BaostockAdapter()
        with pytest.raises(errs.DataNotFoundError):
            adapter.get_forecast([])


# ── get_daily：isST 健壮性（问题3）+ 重试/熔断（问题7）────────────
_DAILY_FIELDS = [
    "date",
    "open",
    "high",
    "low",
    "close",
    "preclose",
    "volume",
    "amount",
    "turn",
    "adjustflag",
    "tradestatus",
    "isST",
]


def _make_daily_rs(rows, error_code="0"):
    return _FakeResultSet(_DAILY_FIELDS, rows, error_code=error_code)


@pytest.mark.skill_data_engine
@pytest.mark.unit
class TestBaostockGetDailyIsSt:
    def test_is_st_coercion_handles_1_0_empty(self):
        """isST "1"→ST(True)；"0"/空串→非ST(False)。空串经 astype(str) 得 "" ≠ "1" → False。"""
        rows = [
            ["2024-01-02", "10.0", "11.0", "9.0", "10.5", "10.0", "1000", "1e6", "1.2", "3", "1", "1"],
            ["2024-01-03", "10.5", "12.0", "10.0", "11.0", "10.5", "1100", "1.1e6", "1.3", "3", "1", "0"],
            ["2024-01-04", "11.0", "11.5", "10.5", "11.2", "11.0", "900", "9e5", "1.1", "3", "1", ""],
        ]
        bs = _make_bs_mock()
        bs.query_history_k_data_plus.return_value = _make_daily_rs(rows)
        mod, _ = _load_modules(bs)
        adapter = mod.BaostockAdapter()
        df = adapter.get_daily(["600519.SH"], "2024-01-01", "2024-01-31")
        assert not df.empty
        assert df["is_st"].dtype == bool, "is_st 应为 bool 类型"
        # isST "1"→True；"0"→False；""→False（空串/NaN 均非 ST，不被剔除）
        assert list(df["is_st"]) == [True, False, False]
        assert bool(df["is_st"].iloc[2]) is False, "空串 isST 应判为非 ST"


@pytest.mark.skill_data_engine
@pytest.mark.unit
class TestBaostockLoginPath:
    """登录路径回归（问题7 修复衍生）：bs.login() 成功返回 None（测试桩）/"0"（真实），
    失败返回 "1"；它不返回带 error_code 的 ResultData，故不能套用 _bs_query 的
    `rs is None → 限流` 判据，否则会把成功的 None 误判为限流（曾导致 kline 测试红）。"""

    def test_login_none_is_success(self):
        """bs.login() 返回 None（测试桩形态）→ 登录视为成功，不抛 DataSourceError。"""
        bs = _make_bs_mock()
        bs.login.return_value = None
        bs.query_history_k_data_plus.return_value = _make_daily_rs(
            [["2024-01-02", "10.0", "11.0", "9.0", "10.5", "10.0", "1000", "1e6", "1.2", "3", "1", "0"]]
        )
        mod, _ = _load_modules(bs)
        adapter = mod.BaostockAdapter()
        df = adapter.get_daily(["600519.SH"], "2024-01-01", "2024-01-31")
        assert not df.empty, "login 返回 None 应视为登录成功"

    def test_login_zero_is_success(self):
        """bs.login() 返回 '0'（真实形态）→ 登录成功。"""
        bs = _make_bs_mock()
        bs.login.return_value = "0"
        bs.query_history_k_data_plus.return_value = _make_daily_rs(
            [["2024-01-02", "10.0", "11.0", "9.0", "10.5", "10.0", "1000", "1e6", "1.2", "3", "1", "0"]]
        )
        mod, _ = _load_modules(bs)
        adapter = mod.BaostockAdapter()
        df = adapter.get_daily(["600519.SH"], "2024-01-01", "2024-01-31")
        assert not df.empty, "login 返回 '0' 应视为登录成功"

    def test_login_rejected_fail_open(self):
        """bs.login() 返回 '1'（被服务端拒绝）→ fail-open 抛 DataSourceError。"""
        bs = _make_bs_mock()
        bs.login.return_value = "1"
        mod, errs = _load_modules(bs)
        adapter = mod.BaostockAdapter()
        with pytest.raises(errs.DataSourceError):
            adapter.get_daily(["600519.SH"], "2024-01-01", "2024-01-31")


@pytest.mark.skill_data_engine
@pytest.mark.unit
class TestBaostockGetDailyRetry:
    def test_retries_once_on_connection_error(self, monkeypatch):
        """连接异常（WinError 10057）→ 冷却后单次重试成功，不静默跳过。"""
        bs = _make_bs_mock()
        rs = _make_daily_rs(
            [["2024-01-02", "10.0", "11.0", "9.0", "10.5", "10.0", "1000", "1e6", "1.2", "3", "1", "0"]]
        )
        bs.query_history_k_data_plus.side_effect = [OSError("WinError 10057"), rs]
        mod, _ = _load_modules(bs)
        monkeypatch.setattr(mod, "_BS_RETRY_COOLDOWN_SEC", 0.0)
        adapter = mod.BaostockAdapter()
        df = adapter.get_daily(["600519.SH"], "2024-01-01", "2024-01-31")
        assert not df.empty, "冷却后单次重试应成功返回数据"
        assert bs.query_history_k_data_plus.call_count == 2, "应恰好重试一次"

    def test_fail_open_on_exhausted_retry(self, monkeypatch):
        """连接异常重试仍失败 → fail-open 抛 DataSourceError（不静默返回空）。"""
        bs = _make_bs_mock()
        bs.query_history_k_data_plus.side_effect = [OSError("10057"), OSError("10057")]
        mod, errs = _load_modules(bs)
        monkeypatch.setattr(mod, "_BS_RETRY_COOLDOWN_SEC", 0.0)
        adapter = mod.BaostockAdapter()
        with pytest.raises(errs.DataSourceError):
            adapter.get_daily(["600519.SH"], "2024-01-01", "2024-01-31")

    def test_rate_limited_fail_open(self, monkeypatch):
        """rs.error_code != '0'（被限流）→ fail-open 抛 DataSourceError。"""
        bs = _make_bs_mock()
        bs.query_history_k_data_plus.return_value = _FakeResultSet(_DAILY_FIELDS, [], error_code="1")
        mod, errs = _load_modules(bs)
        adapter = mod.BaostockAdapter()
        with pytest.raises(errs.DataSourceError):
            adapter.get_daily(["600519.SH"], "2024-01-01", "2024-01-31")


@pytest.mark.skill_data_engine
@pytest.mark.unit
class TestBaostockGetIndexConstituent:
    def test_baostock_primary_returns_constituents(self):
        bs = _make_bs_mock()
        bs.query_hs300_stocks.return_value = _FakeResultSet(
            ["code", "code_name", "date"],
            [["sh.600519", "贵州茅台", "2024-01-01"], ["sh.000001", "平安银行", "2024-01-01"]],
        )
        mod, _ = _load_modules(bs)
        adapter = mod.BaostockAdapter()
        df = adapter.get_index_constituent("000300.SH")
        assert not df.empty
        assert "code" in df.columns

    def test_akshare_fallback_on_baostock_failure(self, monkeypatch):
        """baostock 连接失败 → 降级 akshare index_stock_cons_csindex（用户实测稳定路径）。"""
        bs = _make_bs_mock()
        bs.query_hs300_stocks.side_effect = OSError("WinError 10057")
        mod, _ = _load_modules(bs)
        monkeypatch.setattr(mod, "_BS_RETRY_COOLDOWN_SEC", 0.0)
        ak = mock.MagicMock()
        ak.index_stock_cons_csindex.return_value = pd.DataFrame({"code": ["600519.SH", "000001.SZ"]})
        monkeypatch.setitem(sys.modules, "akshare", ak)
        adapter = mod.BaostockAdapter()
        df = adapter.get_index_constituent("000300.SH")
        assert not df.empty
        assert list(df["code"]) == ["600519.SH", "000001.SZ"]
        ak.index_stock_cons_csindex.assert_called_once_with(symbol="000300")

    def test_fail_open_when_both_sources_fail(self, monkeypatch):
        """baostock + akshare 皆失败 → fail-open 抛 DataSourceError（不静默返回空）。"""
        bs = _make_bs_mock()
        bs.query_hs300_stocks.side_effect = OSError("WinError 10057")
        mod, errs = _load_modules(bs)
        monkeypatch.setattr(mod, "_BS_RETRY_COOLDOWN_SEC", 0.0)
        ak = mock.MagicMock()
        ak.index_stock_cons_csindex.side_effect = RuntimeError("akshare down")
        monkeypatch.setitem(sys.modules, "akshare", ak)
        adapter = mod.BaostockAdapter()
        with pytest.raises(errs.DataSourceError):
            adapter.get_index_constituent("000300.SH")


# ---------------------------------------------------------------------------
# P0-1（2026-10-16）：get_financial 入口 report_date 空值守卫
# 背景：None.replace("-","") AttributeError 是 20261015 部署端基本面空壳
# 的崩溃起点；修法=入口守卫 fail-open 返回空表 + warning（不崩、不伪装）。
# ---------------------------------------------------------------------------


@pytest.mark.skill_data_engine
@pytest.mark.unit
class TestGetFinancialEmptyReportDateGuard:
    def test_none_report_date_returns_empty_not_raise(self, caplog):
        """report_date=None → 空表 + 标准列 + warning，不抛 AttributeError。"""
        bs = _make_bs_mock()
        mod, _ = _load_modules(bs)
        adapter = mod.BaostockAdapter()

        with caplog.at_level("WARNING", logger="baostock"):
            df = adapter.get_financial(["600519.SH"], None, [])

        assert df.empty, "守卫必须返回空表（fail-open）"
        assert "disclosure_date" in df.columns, "空表须带标准列（下游 schema 依赖）"
        assert "report_date 为空" in caplog.text, "须留 warning 说明跳过原因"

    def test_empty_string_report_date_returns_empty_not_raise(self, caplog):
        """report_date='' 同款守卫（空串不会崩但同样取不到数，显式跳过）。"""
        bs = _make_bs_mock()
        mod, _ = _load_modules(bs)
        adapter = mod.BaostockAdapter()

        with caplog.at_level("WARNING", logger="baostock"):
            df = adapter.get_financial(["600519.SH"], "", [])

        assert df.empty
        assert "disclosure_date" in df.columns
        assert "report_date 为空" in caplog.text

    def test_valid_report_date_not_blocked_by_guard(self):
        """阳性对照：有效报告期不被守卫误伤（走到正常查询路径）。"""
        bs = _make_bs_mock()
        # 行业/盈利查询返回带一行的 ResultSet → 正常路径产出非空 df
        bs.query_stock_industry.return_value = _FakeResultSet(["code", "industry"], [["sh.600519", "白酒"]])
        bs.query_profit_data.return_value = _FakeResultSet(
            ["code", "roeAvg", "npMargin", "gpMargin", "netProfit"], [["sh.600519", "0.3", "0.4", "0.9", "100"]]
        )
        mod, _ = _load_modules(bs)
        adapter = mod.BaostockAdapter()

        df = adapter.get_financial(["600519.SH"], "20240930", [])

        assert not df.empty, "有效报告期必须走到正常查询路径"
        assert df["roe"].iloc[0] == 0.3


# ---------------------------------------------------------------------------
# P2（2026-10-16）：行业/名称映射空值告警
# 背景：部署端实测 query_stock_industry/query_stock_basic 对全部股票返回
# 空串 → industry 恒空 → 下游回填 UNKNOWN。修法=显式告警（不做跨源伪造
# 映射；结果 JSON 标注见 data-engine run() 的 field_annotation 留痕）。
# ---------------------------------------------------------------------------


@pytest.mark.skill_data_engine
@pytest.mark.unit
class TestIndustryNameMapEmptyWarning:
    def test_empty_industry_map_warns(self, caplog):
        """行业映射空（error_code!=0）→ warning 点名 industry 恒空后果。"""
        bs = _make_bs_mock()
        # query_stock_industry 返回 error_code!=0 → industry_map 保持空
        bs.query_stock_industry.return_value = _FakeResultSet(["code", "industry"], [], error_code="10001")
        mod, _ = _load_modules(bs)
        adapter = mod.BaostockAdapter()

        with caplog.at_level("WARNING", logger="baostock"):
            adapter.get_financial(["600519.SH"], "20240930", [])

        assert "行业映射为空" in caplog.text
        assert "UNKNOWN" in caplog.text, "告警须点名下游后果（报告行业显示 UNKNOWN）"

    def test_empty_name_map_warns(self, caplog):
        """名称映射空 → warning（与行业同款，可分别定位）。"""
        bs = _make_bs_mock()
        bs.query_stock_industry.return_value = _FakeResultSet(["code", "industry"], [["sh.600519", "白酒"]])
        bs.query_stock_basic.return_value = _FakeResultSet(["code", "name"], [], error_code="10002")
        mod, _ = _load_modules(bs)
        adapter = mod.BaostockAdapter()

        with caplog.at_level("WARNING", logger="baostock"):
            adapter.get_financial(["600519.SH"], "20240930", [])

        assert "名称映射为空" in caplog.text
        assert "行业映射为空" not in caplog.text, "行业有值时不得误告警（零误报）"
