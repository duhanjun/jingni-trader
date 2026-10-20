"""REQ-2026-1014 D4 行业/概念成分股 adapter 单测（离线 mock，不联网）。

覆盖：
- get_industry_constituent：目录+逐板块成分合并、目录行情列冗余、
  部分成功语义（请求 M 板块实得 K<M → partial=True + 缺失清单告警，缺失行情不填 0）、
  目录失败 → stock_sector_spot 兜底（board_quote 行，成分必缺）、
  概念全量拒绝（400+ 板块防误用）、非法 board_type、契约列补齐
- 板块成分接口异常分型：网络类 → NetworkError（降级白名单）

活性锚点（2026-10-14 实跑记录，非 mock 证据，tmp/lin3_d3d4_liveness_result.json）：
- stock_sector_spot(新浪行业/概念) → 49/175 行 ✅（列名含不稳定空格，代码 strip 处理）
- push2 系 stock_board_*_{name,cons}_em 本机 RemoteDisconnected（环境级）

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


def _fresh():
    """测试函数体内加载：返回 (akshare_mod, errors_module)。"""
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
    return mod, importlib.import_module("scripts.errors")


def _industry_catalog(boards=("银行", "保险", "小金属")):
    return pd.DataFrame(
        {
            "排名": [1, 2, 3][: len(boards)],
            "板块名": list(boards),
            "板块代码": [f"BK0{i}" for i in range(len(boards))],
            "最新价": ["3.91", "2.10", "5.20"][: len(boards)],
            "涨跌幅": ["0.31", "-0.24", "1.05"][: len(boards)],
            "总市值": [1e12, 2e12, 3e12][: len(boards)],
            "换手率": ["1.2", "0.8", "3.4"][: len(boards)],
            "上涨家数": [30, 10, 40][: len(boards)],
            "下跌家数": [10, 20, 5][: len(boards)],
        }
    )


def _cons_df(board):
    return pd.DataFrame(
        {
            "序号": [1, 2],
            "代码": ["601398", "601939"],
            "名称": ["工商银行", "建设银行"],
            "最新价": ["5.10", "6.20"],
            "涨跌幅": ["0.20", "0.50"],
            "换手率": ["0.3", "0.4"],
            "市盈率-动态": ["5.2", "4.9"],
            "总市值": [2e12, 1.8e12],
        }
    )


def _spot_df():
    return pd.DataFrame(
        {
            "label": ["new_yh", "new_bx"],
            "板块": ["银行", "保险"],
            "公司家数": ["42", "6"],
            "平均价格": ["5.5", "6.1"],
            "涨跌额": ["0.02", "-0.01"],
            "涨跌幅": ["0.31", "-0.24"],
            "总成交量": ["1000000", "500000"],
            "总成交额": ["55000000", "30500000"],
        }
    )


class TestIndustryConstituent:
    def test_ok_full_industry(self):
        akshare_mod, _errs = _fresh()
        adapter = akshare_mod.AkshareAdapter()
        with (
            mock.patch.object(akshare_mod.ak, "stock_board_industry_name_em", return_value=_industry_catalog()),
            mock.patch.object(
                akshare_mod.ak, "stock_board_industry_cons_em", side_effect=lambda symbol: _cons_df(symbol)
            ),
        ):
            df = adapter.get_industry_constituent(board_type="industry")
        assert list(df.columns) == akshare_mod.AkshareAdapter.INDUSTRY_CONSTITUENT_CONTRACT_COLS
        assert (df["record_kind"] == "constituent").all()
        assert set(df["board_name"].unique()) == {"银行", "保险", "小金属"}
        assert df["code"].nunique() == 2  # 两成分股
        assert df["last_price"].notna().all()  # 目录行情冗余列已合并
        assert df["partial"].iloc[0] == False  # noqa: E712 全量成功
        assert "partial_return" in df.attrs
        assert df.attrs["partial_return"]["fetched_boards"] == 3

    def test_explicit_board_names_skips_catalog(self):
        """显式 board_names：不调目录接口，直接逐板块取成分。

        行情列来自**成分接口本身**（cons 表自带最新价/涨跌幅），非目录行情——
        目录专属列（board_code/上涨家数等）此时为 NA。"""
        akshare_mod, _errs = _fresh()
        adapter = akshare_mod.AkshareAdapter()
        catalog_called = []
        with (
            mock.patch.object(
                akshare_mod.ak,
                "stock_board_industry_name_em",
                side_effect=lambda: catalog_called.append(1),
            ),
            mock.patch.object(
                akshare_mod.ak, "stock_board_industry_cons_em", side_effect=lambda symbol: _cons_df(symbol)
            ),
        ):
            df = adapter.get_industry_constituent(board_type="industry", board_names=["银行"])
        assert catalog_called == []  # 目录未调
        assert df["board_name"].unique().tolist() == ["银行"]
        assert df["last_price"].notna().all()  # 行情来自成分接口
        assert df["board_code"].isna().all()  # 目录专属列（板块代码/涨跌家数）缺省
        assert "up_count" not in df.columns or df["up_count"].isna().all()

    def test_partial_success_warns(self, caplog):
        """请求 3 板块实得 2 → partial=True + 缺失板块告警；缺失不填 0。"""
        akshare_mod, _errs = _fresh()
        adapter = akshare_mod.AkshareAdapter()

        def flaky_cons(symbol):
            if symbol == "小金属":
                raise ConnectionError("remote closed")
            return _cons_df(symbol)

        with (
            mock.patch.object(akshare_mod.ak, "stock_board_industry_name_em", return_value=_industry_catalog()),
            mock.patch.object(akshare_mod.ak, "stock_board_industry_cons_em", side_effect=flaky_cons),
        ):
            df = adapter.get_industry_constituent(board_type="industry")
        assert df["partial"].iloc[0] == True  # noqa: E712
        assert df.attrs["partial_return"]["fetched_boards"] == 2
        assert "小金属" in df.attrs["partial_return"]["missing_boards"]
        assert any("部分成功" in r.message for r in caplog.records)
        # 小金属无成分行，其余板块行情列正常——「缺失板块」不产生填 0 行
        assert "小金属" not in set(df["board_name"].unique())

    def test_catalog_fail_spot_fallback(self):
        """目录接口挂 → stock_sector_spot 兜底：board_quote 行、成分必缺、partial=True。"""
        akshare_mod, _errs = _fresh()
        adapter = akshare_mod.AkshareAdapter()
        with (
            mock.patch.object(akshare_mod.ak, "stock_board_industry_name_em", side_effect=ConnectionError("x")),
            mock.patch.object(akshare_mod.ak, "stock_sector_spot", side_effect=lambda indicator: _spot_df()),
        ):
            df = adapter.get_industry_constituent(board_type="industry")
        assert (df["record_kind"] == "board_quote").all()
        assert (df["partial"] == True).all()  # noqa: E712
        assert df["code"].isna().all()  # 无成分映射
        assert df["board_name"].tolist() == ["银行", "保险"]
        assert df.attrs["partial_return"]["fetched_boards"] == 0
        # 兜底行也对齐统一契约列（同 artifact schema 稳定）
        assert list(df.columns) == akshare_mod.AkshareAdapter.INDUSTRY_CONSTITUENT_CONTRACT_COLS

    def test_catalog_and_spot_all_fail_network_error(self):
        akshare_mod, errs = _fresh()
        adapter = akshare_mod.AkshareAdapter()
        with (
            mock.patch.object(akshare_mod.ak, "stock_board_industry_name_em", side_effect=ConnectionError("x")),
            mock.patch.object(akshare_mod.ak, "stock_sector_spot", side_effect=ConnectionError("y")),
        ):
            with pytest.raises(errs.NetworkError):
                adapter.get_industry_constituent(board_type="industry")

    def test_concept_full_rejected(self):
        """概念全量 400+ 板块：显式拒绝（防误用打爆上游），不发任何请求。"""
        akshare_mod, errs = _fresh()
        adapter = akshare_mod.AkshareAdapter()
        called = []
        with mock.patch.object(
            akshare_mod.ak,
            "stock_board_concept_name_em",
            side_effect=lambda: called.append(1),
        ):
            with pytest.raises(errs.InvalidParameterError):
                adapter.get_industry_constituent(board_type="concept")
        assert called == []

    def test_concept_explicit_ok(self):
        akshare_mod, _errs = _fresh()
        adapter = akshare_mod.AkshareAdapter()
        with (
            mock.patch.object(
                akshare_mod.ak, "stock_board_concept_name_em", return_value=_industry_catalog(("融资融券",))
            ),
            mock.patch.object(
                akshare_mod.ak, "stock_board_concept_cons_em", side_effect=lambda symbol: _cons_df(symbol)
            ),
        ):
            df = adapter.get_industry_constituent(board_type="concept", board_names=["融资融券"])
        assert set(df["board_type"].unique()) == {"concept"}
        assert (df["record_kind"] == "constituent").all()

    def test_invalid_board_type(self):
        akshare_mod, errs = _fresh()
        adapter = akshare_mod.AkshareAdapter()
        with pytest.raises(errs.InvalidParameterError):
            adapter.get_industry_constituent(board_type="future")

    def test_all_boards_empty_keeps_catalog_quotes(self):
        """目录成功但全部成分空 → 保留 board_quote 行情行（partial=True，不静默失败）。"""
        akshare_mod, _errs = _fresh()
        adapter = akshare_mod.AkshareAdapter()
        with (
            mock.patch.object(akshare_mod.ak, "stock_board_industry_name_em", return_value=_industry_catalog()),
            mock.patch.object(akshare_mod.ak, "stock_board_industry_cons_em", return_value=pd.DataFrame()),
        ):
            df = adapter.get_industry_constituent(board_type="industry")
        assert (df["record_kind"] == "board_quote").all()
        assert (df["partial"] == True).all()  # noqa: E712
        assert df["code"].isna().all()
        assert df.attrs["partial_return"]["fetched_boards"] == 0
        assert len(df) == 3  # 三个板块的行情行

    def test_spot_columns_with_unstable_spaces(self):
        """新浪 spot 列名含不稳定空格（实测「平均 价格」「个 股-涨跌幅」）→ strip 后正确映射。"""
        akshare_mod, _errs = _fresh()
        adapter = akshare_mod.AkshareAdapter()
        spacy = _spot_df().rename(columns={"平均价格": "平均 价格", "涨跌幅": "涨跌幅"})
        with (
            mock.patch.object(akshare_mod.ak, "stock_board_industry_name_em", side_effect=ConnectionError("x")),
            mock.patch.object(akshare_mod.ak, "stock_sector_spot", side_effect=lambda indicator: spacy),
        ):
            df = adapter.get_industry_constituent(board_type="industry")
        assert df["board_name"].tolist() == ["银行", "保险"]
        # strip 后数值列正常解析
        assert df["change_pct"].notna().any()


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short", "-rs"])
