"""REQ-2026-1014 D3 ETF/基金域 adapter 单测（离线 mock，不联网）。

覆盖：
- get_fund_etf_list：列映射/类型归一/契约列补齐/空与网络异常分型
- get_fund_etf_kline：逐标的取数/代码归一/复权参数透传/部分返回 attrs + 告警/全失败分型
- get_fund_etf_nav：净值列映射/上游空壳 ValueError 归一为 DataNotFoundError
- get_fund_open_nav：分档透传/数值列归一
- baostock get_fund_etf_list：fields 组帧/空结果分型（mock _bs_query）

活性锚点（2026-10-14 实跑记录，非 mock 证据）：
- fund_open_fund_rank_em(symbol='全部') → 20547 行（tmp/lin3_d3d4_liveness_result.json）
- fund_name_em() → 28043 行（本批未接，裁量记录见 _data.md）
- push2 系接口本机 RemoteDisconnected（环境级，get_daily ETF 分支同源同样失效）

⚠️ 加载必须在**测试函数体内**进行，不能放 module 级 fixture：
tests/conftest.py 的 function 级 autouse `_isolate_scripts_module` 会在每个用例
开始前把 sys.modules['scripts'] 归位到主包，module 级注册会被冲掉
（实测 ModuleNotFoundError: scripts.errors）。与 test_westock_seven_types_wiring.py 同口径。
"""

from __future__ import annotations

import importlib
import importlib.util as ilu
import os
import sys
from unittest import mock

import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_ENGINE_DIR = os.path.join(ROOT, "skills", "data-engine")
SCRIPTS_DIR = os.path.join(DATA_ENGINE_DIR, "scripts")


def _load_akshare_adapter():
    """加载 akshare 适配器模块（函数体内调用，复用 test_akshare_etf.py 模式）。"""
    for key in list(sys.modules.keys()):
        if key == "scripts" or key.startswith("scripts."):
            sys.modules.pop(key, None)
    init_py = os.path.join(SCRIPTS_DIR, "__init__.py")
    spec = ilu.spec_from_file_location("scripts", init_py, submodule_search_locations=[SCRIPTS_DIR])
    pkg = ilu.module_from_spec(spec)
    sys.modules["scripts"] = pkg
    spec.loader.exec_module(pkg)
    adapter_path = os.path.join(SCRIPTS_DIR, "adapters", "akshare_adapter.py")
    full_mod_name = "scripts.adapters.akshare_adapter"
    aspec = ilu.spec_from_file_location(full_mod_name, adapter_path)
    mod = ilu.module_from_spec(aspec)
    sys.modules[full_mod_name] = mod
    aspec.loader.exec_module(mod)
    return mod


def _load_baostock_adapter():
    """加载 baostock 适配器模块（同一 scripts 槽位下）。"""
    for k in list(sys.modules):
        if k == "scripts" or k.startswith("scripts."):
            sys.modules.pop(k, None)
    init_py = os.path.join(SCRIPTS_DIR, "__init__.py")
    spec = ilu.spec_from_file_location("scripts", init_py, submodule_search_locations=[SCRIPTS_DIR])
    pkg = ilu.module_from_spec(spec)
    sys.modules["scripts"] = pkg
    spec.loader.exec_module(pkg)
    adapter_path = os.path.join(SCRIPTS_DIR, "adapters", "baostock_adapter.py")
    full_mod_name = "scripts.adapters.baostock_adapter"
    aspec = ilu.spec_from_file_location(full_mod_name, adapter_path)
    mod = ilu.module_from_spec(aspec)
    sys.modules[full_mod_name] = mod
    aspec.loader.exec_module(mod)
    return mod


def _fresh():
    """测试函数体内加载：返回 (akshare_mod, errors_module)。"""
    return _load_akshare_adapter(), importlib.import_module("scripts.errors")


def _fresh_baostock():
    return _load_baostock_adapter(), importlib.import_module("scripts.errors")


# ── get_fund_etf_list ─────────────────────────────────────
class TestFundEtfList:
    def _spot_df(self):
        return pd.DataFrame(
            {
                "代码": ["510300", "159915"],
                "名称": ["沪深300ETF", "创业板ETF"],
                "最新价": ["3.912", "2.105"],
                "IOPV实时估值": ["3.911", "2.104"],
                "基金折价率": ["0.026", "0.048"],
                "涨跌额": ["0.012", "-0.005"],
                "涨跌幅": ["0.31", "-0.24"],
                "成交量": [1234567, 7654321],
                "成交额": [483000000, 161000000],
                "开盘价": ["3.900", "2.110"],
                "最高价": ["3.930", "2.120"],
                "最低价": ["3.895", "2.098"],
                "昨收": ["3.900", "2.110"],
                "换手率": ["1.23", "4.56"],
                "数据日期": ["20261013", "20261013"],
            }
        )

    def test_ok_mapping_and_contract(self):
        akshare_mod, _errs = _fresh()
        adapter = akshare_mod.AkshareAdapter()
        with mock.patch.object(akshare_mod.ak, "fund_etf_spot_em", return_value=self._spot_df()):
            df = adapter.get_fund_etf_list()
        assert list(df.columns) == akshare_mod.AkshareAdapter.FUND_ETF_LIST_CONTRACT_COLS
        assert df["code"].tolist() == ["510300", "159915"]
        assert df["last_price"].tolist() == [3.912, 2.105]  # 字符串→数值归一
        assert df["change_pct"].tolist() == [0.31, -0.24]
        assert (df["source"] == "akshare").all()
        assert df["data_date"].tolist() == ["20261013", "20261013"]

    def test_empty_raises_data_not_found(self):
        akshare_mod, errs = _fresh()
        adapter = akshare_mod.AkshareAdapter()
        with mock.patch.object(akshare_mod.ak, "fund_etf_spot_em", return_value=pd.DataFrame()):
            with pytest.raises(errs.DataNotFoundError):
                adapter.get_fund_etf_list()

    def test_network_error_raises(self):
        akshare_mod, errs = _fresh()
        adapter = akshare_mod.AkshareAdapter()
        with mock.patch.object(akshare_mod.ak, "fund_etf_spot_em", side_effect=ConnectionError("RemoteDisconnected")):
            with pytest.raises(errs.NetworkError):
                adapter.get_fund_etf_list()

    def test_missing_code_column(self):
        akshare_mod, errs = _fresh()
        adapter = akshare_mod.AkshareAdapter()
        with mock.patch.object(akshare_mod.ak, "fund_etf_spot_em", return_value=pd.DataFrame({"价格": [1.0]})):
            with pytest.raises(errs.DataNotFoundError):
                adapter.get_fund_etf_list()


# ── get_fund_etf_kline ────────────────────────────────────
class TestFundEtfKline:
    def _hist_df(self, ticker, days=3):
        return pd.DataFrame(
            {
                "日期": ["2026-10-09", "2026-10-12", "2026-10-13"][:days],
                "开盘": [3.90] * days,
                "收盘": [3.91] * days,
                "最高": [3.93] * days,
                "最低": [3.89] * days,
                "成交量": [100000] * days,
                "成交额": [391000.0] * days,
                "振幅": [1.03] * days,
                "涨跌幅": [0.26] * days,
                "涨跌额": [0.01] * days,
                "换手率": [1.11] * days,
            }
        )

    def test_ok_multi_symbol_and_contract(self):
        akshare_mod, _errs = _fresh()
        adapter = akshare_mod.AkshareAdapter()
        captured = {}

        def fake_hist(symbol, period, start_date, end_date, adjust):
            captured["symbol"] = symbol
            captured["adjust"] = adjust
            return self._hist_df(symbol)

        with mock.patch.object(akshare_mod.ak, "fund_etf_hist_em", side_effect=fake_hist):
            df = adapter.get_fund_etf_kline(["510300.SH", "159915.SZ"], "2026-10-01", "2026-10-13", adjust="qfq")
        assert list(df.columns) == akshare_mod.AkshareAdapter.FUND_ETF_KLINE_CONTRACT_COLS
        assert set(df["code"].unique()) == {"510300.SH", "159915.SZ"}
        assert df["close"].iloc[0] == 3.91
        assert captured["adjust"] == "qfq"
        assert "partial_return" not in df.attrs  # 全量返回无 partial

    def test_adjust_normalization(self):
        """非 qfq/hfq 的 adjust 值归一为不复权（上游只接受三态）。"""
        akshare_mod, _errs = _fresh()
        adapter = akshare_mod.AkshareAdapter()
        captured = {}

        def fake_hist(symbol, period, start_date, end_date, adjust):
            captured["adjust"] = adjust
            return self._hist_df(symbol, days=1)

        with mock.patch.object(akshare_mod.ak, "fund_etf_hist_em", side_effect=fake_hist):
            adapter.get_fund_etf_kline(["510300"], "20261001", "20261013", adjust="前复权")
        assert captured["adjust"] == ""

    def test_partial_return_warns_and_marks(self, caplog):
        """请求 2 只实得 1 只 → attrs['partial_return'] + WARNING（不静默）。"""
        akshare_mod, _errs = _fresh()
        adapter = akshare_mod.AkshareAdapter()

        def fake_hist(symbol, period, start_date, end_date, adjust):
            if symbol == "510300":
                return self._hist_df(symbol)
            raise ConnectionError("remote closed")

        with mock.patch.object(akshare_mod.ak, "fund_etf_hist_em", side_effect=fake_hist):
            df = adapter.get_fund_etf_kline(["510300.SH", "510500.SH"], "20261001", "20261013")
        assert df["code"].nunique() == 1
        assert "partial_return" in df.attrs
        assert df.attrs["partial_return"]["requested"] == 2
        assert df.attrs["partial_return"]["fetched"] == 1
        assert "510500.SH" in df.attrs["partial_return"]["missing"]
        assert any("部分返回" in r.message for r in caplog.records)

    def test_all_network_fail_raises_network_error(self):
        akshare_mod, errs = _fresh()
        adapter = akshare_mod.AkshareAdapter()
        with mock.patch.object(akshare_mod.ak, "fund_etf_hist_em", side_effect=ConnectionError("RemoteDisconnected")):
            with pytest.raises(errs.NetworkError):
                adapter.get_fund_etf_kline(["510300.SH", "510500.SH"], "20261001", "20261013")

    def test_all_empty_raises_data_not_found(self):
        akshare_mod, errs = _fresh()
        adapter = akshare_mod.AkshareAdapter()
        with mock.patch.object(akshare_mod.ak, "fund_etf_hist_em", return_value=pd.DataFrame()):
            with pytest.raises(errs.DataNotFoundError):
                adapter.get_fund_etf_kline(["510300.SH"], "20261001", "20261013")

    def test_non_etf_code_is_skipped_and_reported(self):
        """600xxx 股票代码混入 → 不调上游接口、直接判非基金代码（上游零调用）。"""
        akshare_mod, errs = _fresh()
        adapter = akshare_mod.AkshareAdapter()
        called = []
        with mock.patch.object(
            akshare_mod.ak,
            "fund_etf_hist_em",
            side_effect=lambda **kw: (called.append(kw["symbol"]), self._hist_df(kw["symbol"], days=1))[1],
        ):
            with pytest.raises(errs.DataNotFoundError) as exc_info:
                adapter.get_fund_etf_kline(["600519.SH"], "", "")
        assert called == []  # 未调上游（先代码校验后取数）
        assert "非 5/15/159" in str(exc_info.value)  # 失败明细可读

    def test_empty_symbols_raises_invalid_param(self):
        akshare_mod, errs = _fresh()
        adapter = akshare_mod.AkshareAdapter()
        with pytest.raises(errs.InvalidParameterError):
            adapter.get_fund_etf_kline([], "", "")


# ── get_fund_etf_nav ──────────────────────────────────────
class TestFundEtfNav:
    def _nav_df(self):
        return pd.DataFrame(
            {
                "净值日期": ["2026-10-11", "2026-10-13"],
                "单位净值": ["3.9115", "3.9120"],
                "累计净值": ["3.9115", "3.9120"],
                "日增长率": ["0.26", "0.01"],
                "申购状态": ["开放申购", "开放申购"],
                "赎回状态": ["开放赎回", "开放赎回"],
            }
        )

    def test_ok_mapping_and_contract(self):
        akshare_mod, _errs = _fresh()
        adapter = akshare_mod.AkshareAdapter()
        with mock.patch.object(akshare_mod.ak, "fund_etf_fund_info_em", return_value=self._nav_df()):
            df = adapter.get_fund_etf_nav(["511280.SH"], "20261001", "20261013")
        assert list(df.columns) == akshare_mod.AkshareAdapter.FUND_ETF_NAV_CONTRACT_COLS
        assert df["code"].tolist() == ["511280.SH", "511280.SH"]
        assert df["unit_nav"].tolist() == [3.9115, 3.912]
        assert df["date"].tolist() == ["2026-10-11", "2026-10-13"]

    def test_upstream_empty_shell_valueerror_normalized(self):
        """上游风控空壳 JSON（TotalCount=0）→ akshare 内部 ValueError →
        本方法必须归一为 DataNotFoundError（可降级），不得裸抛 ValueError
        （不在 FALLBACK_TRIGGERING_ERRORS 白名单内 = 既不降级也不给可读错误）。"""
        akshare_mod, errs = _fresh()
        adapter = akshare_mod.AkshareAdapter()
        with mock.patch.object(
            akshare_mod.ak, "fund_etf_fund_info_em", side_effect=ValueError("No objects to concatenate")
        ):
            with pytest.raises(errs.DataNotFoundError):
                adapter.get_fund_etf_nav(["511280.SH"], "20261001", "20261013")

    def test_all_network_fail_raises_network_error(self):
        akshare_mod, errs = _fresh()
        adapter = akshare_mod.AkshareAdapter()
        with mock.patch.object(
            akshare_mod.ak, "fund_etf_fund_info_em", side_effect=ConnectionError("RemoteDisconnected")
        ):
            with pytest.raises(errs.NetworkError):
                adapter.get_fund_etf_nav(["511280.SH", "510300.SH"], "20261001", "20261013")


# ── get_fund_open_nav ─────────────────────────────────────
class TestFundOpenNav:
    def _rank_df(self):
        return pd.DataFrame(
            {
                "序号": ["1", "2"],
                "基金代码": ["013835", "110011"],
                "基金简称": ["中加优享纯债债券C", "易方达优质精选混合"],
                "日期": ["2026-10-13", "2026-10-13"],
                "单位净值": ["3.2293", "8.9410"],
                "累计净值": ["3.2293", "8.9410"],
                "日增长率": ["0.02", "-0.31"],
                "近1周": ["0.11", "-1.20"],
                "近1月": ["0.35", "2.10"],
                "近3月": ["1.02", "5.33"],
                "近6月": ["2.10", "8.20"],
                "近1年": ["4.30", "12.00"],
                "近2年": ["8.00", "20.00"],
                "近3年": ["12.00", "30.00"],
                "今年来": ["5.00", "15.00"],
                "成立来": ["40.00", "700.00"],
                "自定义": ["", ""],
                "手续费": ["0.00", "0.15"],
            }
        )

    def test_ok_mapping_and_contract(self):
        akshare_mod, _errs = _fresh()
        adapter = akshare_mod.AkshareAdapter()
        captured = {}

        def fake_rank(symbol):
            captured["symbol"] = symbol
            return self._rank_df()

        with mock.patch.object(akshare_mod.ak, "fund_open_fund_rank_em", side_effect=fake_rank):
            df = adapter.get_fund_open_nav()
        assert captured["symbol"] == "全部"
        assert list(df.columns) == akshare_mod.AkshareAdapter.FUND_OPEN_NAV_CONTRACT_COLS
        assert df["code"].tolist() == ["013835", "110011"]
        assert df["unit_nav"].tolist() == [3.2293, 8.941]
        assert df["return_1w"].tolist() == [0.11, -1.2]
        # 「自定义」列不在契约内 → 丢弃
        assert "custom" not in df.columns

    def test_fund_type_passthrough(self):
        akshare_mod, _errs = _fresh()
        adapter = akshare_mod.AkshareAdapter()
        captured = {}

        def fake_rank(symbol):
            captured["symbol"] = symbol
            return self._rank_df()

        with mock.patch.object(akshare_mod.ak, "fund_open_fund_rank_em", side_effect=fake_rank):
            adapter.get_fund_open_nav(fund_type="股票型")
        assert captured["symbol"] == "股票型"

    def test_empty_raises_data_not_found(self):
        akshare_mod, errs = _fresh()
        adapter = akshare_mod.AkshareAdapter()
        with mock.patch.object(akshare_mod.ak, "fund_open_fund_rank_em", return_value=pd.DataFrame()):
            with pytest.raises(errs.DataNotFoundError):
                adapter.get_fund_open_nav(fund_type="不存在的分档")


# ── baostock get_fund_etf_list ────────────────────────────
class TestBaostockFundEtfList:
    def _mk_rs(self, fields, rows):
        rs = mock.MagicMock()
        rs.error_code = "0"
        rs.fields = fields
        rs.next.side_effect = [True] * len(rows) + [False]
        rs.get_row_data.side_effect = rows
        return rs

    def test_ok_frame(self):
        baostock_mod, _errs = _fresh_baostock()
        adapter = baostock_mod.BaostockAdapter()
        adapter._logged_in = True  # 跳过 login
        fields = ["date", "code", "open", "high", "low", "close", "volume", "amount", "preclose"]
        rows = [
            ["2026-10-13", "sh.510300", "3.90", "3.93", "3.89", "3.91", "100000", "391000", "3.90"],
            ["2026-10-13", "sz.159915", "2.11", "2.12", "2.098", "2.105", "700000", "161000", "2.11"],
        ]
        with mock.patch.object(adapter, "_bs_query", return_value=self._mk_rs(fields, rows)):
            df = adapter.get_fund_etf_list()
        assert df["code"].tolist() == ["sh.510300", "sz.159915"]
        assert df["close"].tolist() == [3.91, 2.105]  # 字符串→数值

    def test_empty_raises_data_not_found(self):
        baostock_mod, errs = _fresh_baostock()
        adapter = baostock_mod.BaostockAdapter()
        adapter._logged_in = True
        with mock.patch.object(adapter, "_bs_query", return_value=self._mk_rs(["date"], [])):
            with pytest.raises(errs.DataNotFoundError):
                adapter.get_fund_etf_list()

    def test_date_format_normalization(self):
        """YYYYMMDD → YYYY-MM-DD（baostock 日期参数口径）。"""
        baostock_mod, _errs = _fresh_baostock()
        adapter = baostock_mod.BaostockAdapter()
        adapter._logged_in = True
        captured = {}

        def fake_query(fn, *args, **kwargs):
            captured["date"] = kwargs.get("date") or (args[0] if args else None)
            return self._mk_rs(["date", "code"], [["2026-10-13", "sh.510300"]])

        with mock.patch.object(adapter, "_bs_query", side_effect=fake_query):
            adapter.get_fund_etf_list(trade_date="20261013")
        assert captured["date"] == "2026-10-13"


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short", "-rs"])
