"""P1-3 DATA 层指数→成分股展开测试（2026-10-15，方案C）。

覆盖派单要求的三块：
- 展开成功：mock get_index_constituent 返回成分股 → 回写 ctx.stock_pool
  + ctx_meta(expanded=True, n_constituents, source)；
- 失败回退：适配器与 akshare 通道全部失败 → fail-open（原池保留、
  expanded=False + reason，不崩管线、不静默装成功）；
- 判定边界：空池/混合池不展开（返回 {}，无副作用）。

测试不触网：_load_adapter 与 akshare 均为 mock/monkeypatch。
"""

from __future__ import annotations

import importlib.util as ilu
import os
import sys
from types import SimpleNamespace
from unittest import mock

import pandas as pd
import pytest

pytestmark = [pytest.mark.skill_data_engine, pytest.mark.unit]

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_ENGINE_DIR = os.path.join(ROOT, "skills", "data-engine")
DATA_ENGINE_PATH = os.path.join(DATA_ENGINE_DIR, "engine.py")


def _load_data_engine_module():
    """把 data-engine/engine.py 加载为独立模块（与 test_run_contract.py 同法）。"""
    saved = {k: sys.modules.get(k) for k in list(sys.modules.keys()) if k == "scripts" or k.startswith("scripts.")}
    for key in list(sys.modules.keys()):
        if key == "scripts" or key.startswith("scripts."):
            sys.modules.pop(key, None)

    scripts_dir = os.path.join(DATA_ENGINE_DIR, "scripts")
    init_py = os.path.join(scripts_dir, "__init__.py")
    spec = ilu.spec_from_file_location(
        "scripts",
        init_py,
        submodule_search_locations=[scripts_dir],
    )
    pkg = ilu.module_from_spec(spec)
    sys.modules["scripts"] = pkg
    spec.loader.exec_module(pkg)

    for _m in ("tushare", "baostock", "akshare", "xtquant", "talib", "pandas_ta"):
        if _m not in sys.modules:
            sys.modules[_m] = mock.MagicMock()

    try:
        spec = ilu.spec_from_file_location("data_engine_engine", DATA_ENGINE_PATH)
        mod = ilu.module_from_spec(spec)
        sys.modules["data_engine_engine"] = mod
        spec.loader.exec_module(mod)
        return mod
    finally:
        for key in list(sys.modules.keys()):
            if key == "scripts" or key.startswith("scripts."):
                sys.modules.pop(key, None)
        for k, v in saved.items():
            if v is not None:
                sys.modules[k] = v


def _make_engine(mod):
    """构造跳过 __init__ 的 DataEngine（_expand_index_pool 不用实例状态）。"""
    return object.__new__(mod.DataEngine)


def _make_ctx(pool):
    return SimpleNamespace(stock_pool=list(pool), metadata={})


def _constituent_df(codes, col="成分券代码"):
    return pd.DataFrame({col: codes})


class TestNormalizePoolCode:
    """池条目归一化：带后缀/裸码/别名 → 指数表命中形。"""

    @pytest.mark.parametrize(
        "raw,expected",
        [
            ("000300.SH", "000300"),
            ("000300", "000300"),
            ("hs300", "000300"),
            ("沪深300", "000300"),
            ("000016.SH", "000016"),
            ("上证50", "000016"),
            ("zz1000", "000852"),
        ],
    )
    def test_known_forms(self, raw, expected):
        mod = _load_data_engine_module()
        assert mod.DataEngine._normalize_pool_code(raw) == expected

    def test_unknown_code_passthrough(self):
        """非别名/非指数码原样返回段首（由 INDEX_CODES 判定自然落空）。"""
        mod = _load_data_engine_module()
        assert mod.DataEngine._normalize_pool_code("002594.SZ") == "002594"
        assert mod.DataEngine._normalize_pool_code("") == ""


class TestSuffixBareCode:
    """裸 6 位代码补交易所后缀（与主引擎 _extract_stock_codes 同口径）。"""

    @pytest.mark.parametrize(
        "raw,expected",
        [
            ("600000", "600000.SH"),
            ("688001", "688001.SH"),
            ("000001", "000001.SZ"),
            ("300750", "300750.SZ"),
            ("430047", "430047.BJ"),
            ("830799", "830799.BJ"),
            ("600000.SH", "600000.SH"),  # 已带后缀原样
            ("12345", "12345"),  # 非 6 位原样
        ],
    )
    def test_suffix_rules(self, raw, expected):
        mod = _load_data_engine_module()
        assert mod.DataEngine._suffix_bare_code(raw) == expected


class TestExpandIndexPool:
    """_expand_index_pool：成功展开 + 回写 / 降级 / fail-open。"""

    def _patch_adapter(self, monkeypatch, mod, adapter):
        monkeypatch.setattr(mod, "_load_adapter", lambda backend, **kw: adapter)

    def test_expand_success_writes_back_pool(self, monkeypatch):
        """适配器返回成分股 → ctx.stock_pool 被回写为补后缀后的成分清单。"""
        mod = _load_data_engine_module()
        adapter = mock.MagicMock()
        adapter.get_index_constituent.return_value = _constituent_df(
            ["600000", "000001", "300750", "600000"]  # 含重复，验证去重
        )
        self._patch_adapter(monkeypatch, mod, adapter)

        eng = _make_engine(mod)
        ctx = _make_ctx(["000300.SH"])
        meta = eng._expand_index_pool(ctx)

        assert meta["expanded"] is True
        assert meta["index"] == "000300"
        assert meta["n_constituents"] == 3
        assert meta["source"] == "baostock_adapter"
        assert ctx.stock_pool == ["600000.SH", "000001.SZ", "300750.SZ"]
        # 注：ctx.metadata["index_context"] 由 run() 接线层写入（端到端验证覆盖），
        # _expand_index_pool 本身只负责返回 ctx_meta。

    def test_expand_via_alias_form(self, monkeypatch):
        """别名形态（hs300）同样命中展开。"""
        mod = _load_data_engine_module()
        adapter = mock.MagicMock()
        adapter.get_index_constituent.return_value = _constituent_df(["600000"])
        self._patch_adapter(monkeypatch, mod, adapter)

        eng = _make_engine(mod)
        ctx = _make_ctx(["hs300"])
        meta = eng._expand_index_pool(ctx)
        assert meta["expanded"] is True
        assert meta["index"] == "000300"
        assert ctx.stock_pool == ["600000.SH"]

    def test_adapter_failure_falls_back_to_akshare(self, monkeypatch):
        """适配器抛错 → 降级 akshare index_stock_cons_csindex 成功。"""
        mod = _load_data_engine_module()
        adapter = mock.MagicMock()
        adapter.get_index_constituent.side_effect = RuntimeError("baostock down")
        self._patch_adapter(monkeypatch, mod, adapter)

        import akshare

        monkeypatch.setattr(
            akshare, "index_stock_cons_csindex", lambda symbol: _constituent_df(["600000", "000001"], col="成分券代码")
        )

        eng = _make_engine(mod)
        ctx = _make_ctx(["000905.SH"])
        meta = eng._expand_index_pool(ctx)

        assert meta["expanded"] is True
        assert meta["source"] == "akshare"
        assert meta["n_constituents"] == 2
        assert ctx.stock_pool == ["600000.SH", "000001.SZ"]

    def test_all_channels_fail_fail_open(self, monkeypatch):
        """全通道失败 → fail-open：原池保留、expanded=False、reason 记录、返回非空 dict。"""
        mod = _load_data_engine_module()
        adapter = mock.MagicMock()
        adapter.get_index_constituent.side_effect = RuntimeError("baostock down")
        self._patch_adapter(monkeypatch, mod, adapter)

        import akshare

        def _ak_fail(symbol):
            raise RuntimeError("akshare down")

        monkeypatch.setattr(akshare, "index_stock_cons_csindex", _ak_fail)

        eng = _make_engine(mod)
        ctx = _make_ctx(["000300.SH"])
        original_pool = ["000300.SH"]
        meta = eng._expand_index_pool(ctx)

        assert meta["expanded"] is False
        assert "成分股通道全部失败" in meta["reason"]
        assert ctx.stock_pool == original_pool  # 原池保留（不吞掉用户口径）

    def test_empty_constituent_result_fail_open(self, monkeypatch):
        """通道返回空 DataFrame → fail-open（reason=返回空）。

        ⚠️ akshare 通道必须一并受控：本用例单跑时 sys.modules["akshare"] 是
        _load_data_engine_module 预埋的 MagicMock；全量跑时可能被其他测试
        换成真模块（实测 2026-10-15 全量抓出：真 akshare 联网返回非空数据，
        展开成功 → 断言失败）。monkeypatch 保证确定性。
        """
        mod = _load_data_engine_module()
        adapter = mock.MagicMock()
        adapter.get_index_constituent.return_value = pd.DataFrame()
        self._patch_adapter(monkeypatch, mod, adapter)

        import akshare

        monkeypatch.setattr(akshare, "index_stock_cons_csindex", lambda symbol: pd.DataFrame())

        eng = _make_engine(mod)
        ctx = _make_ctx(["000300.SH"])
        meta = eng._expand_index_pool(ctx)
        assert meta["expanded"] is False
        assert "空" in meta["reason"]
        assert ctx.stock_pool == ["000300.SH"]

    def test_mixed_pool_not_expanded(self, monkeypatch):
        """混合池（指数 + 个股）→ 不展开、返回 {}、池不动（语义未定义即不做）。"""
        mod = _load_data_engine_module()
        adapter = mock.MagicMock()
        adapter.get_index_constituent.return_value = _constituent_df(["600000"])
        self._patch_adapter(monkeypatch, mod, adapter)

        eng = _make_engine(mod)
        ctx = _make_ctx(["000300.SH", "002594.SZ"])
        assert eng._expand_index_pool(ctx) == {}
        assert ctx.stock_pool == ["000300.SH", "002594.SZ"]

    def test_empty_pool_not_expanded(self):
        """空池 → 直接返回 {}。"""
        mod = _load_data_engine_module()
        eng = _make_engine(mod)
        assert eng._expand_index_pool(_make_ctx([])) == {}
