"""全市场股票列表的**能力感知**选取（OPEN-2026-0830-01 / F5）。

缺陷原文
--------
``self.provider`` 是「data_sources 链中第一个**初始化成功**的源」，与
「谁有全市场股票列表能力」毫无关系。websearch 位于默认链末，但在
``DATA_BACKENDS=websearch``（或前序源全部初始化失败）时就会成为 provider；
而它**原理上**拿不到全市场标的清单，其 ``get_stock_list`` 直接抛
``DataSourceError`` → 全市场选股（用户未显式给股票池）在 DATA 阶段
「取不到股票池」而失败，整条管线停止。

修法：BaseDataProvider 新增 ``SUPPORTS_STOCK_LIST`` 能力声明，
WebSearchAdapter 声明 ``False``；DataEngine 新增 ``_get_stock_list()``
**按能力**在链内挑源。

为何不是「撞异常再降级」
------------------------
降级由 ``DATA_FALLBACK_RULES`` 按异常**类型名**匹配，异常类型一改即失效；
且 ``_try_fetch_with_fallback`` 只管日线，管不到取列表这一段。能力声明是
显式的、可机检的，比碰运气可靠。

本文件钉住三件事
----------------
1. 无能力的源**根本不会被调用**（不是「调用了再捕获异常」）——``calls == 0``
2. 有能力的源被调用并返回其列表
3. 链内全都无能力时返回**空 DataFrame 而不抛异常**（调用方据此降级/报错）
"""

from __future__ import annotations

import importlib.util as ilu
import os
import sys
from unittest import mock

import pytest

pytestmark = [pytest.mark.skill_data_engine, pytest.mark.unit]

_HERE = os.path.dirname(os.path.abspath(__file__))
_SKILL_ROOT = os.path.abspath(os.path.join(_HERE, "..", ".."))
_DATA_ENGINE_DIR = os.path.join(_SKILL_ROOT, "skills", "data-engine")

_MOCKED_DEPS = ("tushare", "baostock", "akshare", "xtquant", "talib", "pandas_ta")


@pytest.fixture
def _isolated_sys_modules():
    """隔离并在测试结束后**完整恢复** sys.modules（槽位 `scripts` 是全局共享的）。"""
    saved = {k: v for k, v in sys.modules.items() if k == "scripts" or k.startswith("scripts.") or k in _MOCKED_DEPS}
    try:
        yield
    finally:
        for key in [k for k in sys.modules if k == "scripts" or k.startswith("scripts.")]:
            sys.modules.pop(key, None)
        for key in _MOCKED_DEPS:
            sys.modules.pop(key, None)
        for k, v in saved.items():
            if v is not None:
                sys.modules[k] = v
        sys.modules.pop("data_engine_engine_stocklist", None)


def _load_engine():
    """加载 data-engine/engine.py（恢复由 fixture 负责）。"""
    for key in [k for k in sys.modules if k == "scripts" or k.startswith("scripts.")]:
        sys.modules.pop(key, None)

    scripts_dir = os.path.join(_DATA_ENGINE_DIR, "scripts")
    init_py = os.path.join(scripts_dir, "__init__.py")
    if os.path.exists(init_py):
        spec = ilu.spec_from_file_location("scripts", init_py, submodule_search_locations=[scripts_dir])
        pkg = ilu.module_from_spec(spec)
        sys.modules["scripts"] = pkg
        spec.loader.exec_module(pkg)

    for _m in _MOCKED_DEPS:
        if _m not in sys.modules:
            sys.modules[_m] = mock.MagicMock()

    root = os.path.abspath(_SKILL_ROOT)
    atomic_path = os.path.join(root, "scripts", "atomic_io.py")
    if os.path.exists(atomic_path):
        try:
            sp = ilu.spec_from_file_location("scripts.atomic_io", atomic_path)
            mod = ilu.module_from_spec(sp)
            sys.modules["scripts.atomic_io"] = mod
            sp.loader.exec_module(mod)
            setattr(sys.modules["scripts"], "atomic_io", mod)
        except Exception:  # noqa: BLE001
            sys.modules.pop("scripts.atomic_io", None)

    spec = ilu.spec_from_file_location("data_engine_engine_stocklist", os.path.join(_DATA_ENGINE_DIR, "engine.py"))
    mod = ilu.module_from_spec(spec)
    sys.modules["data_engine_engine_stocklist"] = mod
    spec.loader.exec_module(mod)
    return mod


class _StubProvider:
    """替身适配器：只关心 SUPPORTS_STOCK_LIST 与 get_stock_list 的调用次数。"""

    def __init__(self, supports: bool, df=None, raises: bool = False):
        self.SUPPORTS_STOCK_LIST = supports
        self._df = df
        self._raises = raises
        self.calls = 0

    def get_stock_list(self):
        self.calls += 1
        if self._raises:
            from scripts.errors import DataSourceError

            raise DataSourceError("websearch", "WebSearchAdapter 不支持 get_stock_list")
        return self._df if self._df is not None else self._empty()

    @staticmethod
    def _empty():
        pd = pytest.importorskip("pandas")
        return pd.DataFrame()


def _make_engine(engine_mod, monkeypatch, stubs):
    """构造 DataEngine：provider 固定为链首源，_load_adapter 按名字返回替身。"""
    pd = pytest.importorskip("pandas")
    first = list(stubs)[0]
    eng = engine_mod.DataEngine(provider=stubs[first], data_sources=list(stubs))
    eng.backend = first
    monkeypatch.setattr(engine_mod, "_load_adapter", lambda backend, **kw: stubs[backend])
    return eng, pd


class TestStockListCapabilitySelection:
    def test_incapable_source_is_skipped_not_called(self, _isolated_sys_modules, monkeypatch):
        """无列表能力的源**一次都不会被调用**（能力声明生效，不是撞异常后兜）。

        这是本修复的核心：若改回「直接用 provider」再捕获异常，本用例的
        ``websearch_stub.calls`` 会变成 1，立即报红。
        """
        engine_mod = _load_engine()
        pd = pytest.importorskip("pandas")
        capable_df = pd.DataFrame({"code": ["600519.SH", "000858.SZ"], "name": ["A", "B"]})
        websearch = _StubProvider(supports=False, raises=True)
        baostock = _StubProvider(supports=True, df=capable_df)

        # 自证：websearch 替身若被调用确实会抛（否则"没被调用"无意义）
        with pytest.raises(Exception):
            websearch.get_stock_list()
        websearch.calls = 0  # 重置自证产生的计数

        eng, _ = _make_engine(engine_mod, monkeypatch, {"websearch": websearch, "baostock": baostock})
        got = eng._get_stock_list()

        assert websearch.calls == 0, (
            f"无列表能力的源被调用了 {websearch.calls} 次——能力声明未生效"
            f"（若改回『直接用 provider 再捕获异常』，此处必为 1）"
        )
        assert baostock.calls == 1, f"有列表能力的源未被调用（calls={baostock.calls}）"
        assert got is capable_df, "应返回有能力源给出的列表"

    def test_all_incapable_returns_empty_without_raising(self, _isolated_sys_modules, monkeypatch):
        """阴性对照：链内全无能力 → 返回空 DataFrame 且**不抛异常**。

        空表是调用方判定「降级/报错」的信号；抛异常会击穿 fetch_and_clean
        的清洗流程，把「取不到列表」变成整段崩溃。
        """
        engine_mod = _load_engine()
        websearch = _StubProvider(supports=False, raises=True)
        akshare = _StubProvider(supports=False, raises=True)

        eng, _ = _make_engine(engine_mod, monkeypatch, {"websearch": websearch, "akshare": akshare})
        got = eng._get_stock_list()

        assert got.empty, "链内无源具备列表能力时应返回空 DataFrame"
        assert websearch.calls == 0 and akshare.calls == 0, "无能力的源不应被调用"

    def test_capable_source_empty_result_falls_through(self, _isolated_sys_modules, monkeypatch):
        """有能力但返回空表 → 继续找下一个源（空表不等于「能力可用」）。"""
        engine_mod = _load_engine()
        pd = pytest.importorskip("pandas")
        later_df = pd.DataFrame({"code": ["000001.SZ"]})
        westock = _StubProvider(supports=True)  # 有能力但返回空
        baostock = _StubProvider(supports=True, df=later_df)

        eng, _ = _make_engine(engine_mod, monkeypatch, {"westock": westock, "baostock": baostock})
        got = eng._get_stock_list()

        assert westock.calls == 1 and baostock.calls == 1, "空结果应继续往后找"
        assert got is later_df, "应取到下一个非空结果"


class TestCapabilityDeclarations:
    """真实类的声明（替身测的是引擎逻辑，此处测的是**真类**的声明）。"""

    def test_websearch_declares_no_stock_list(self, _isolated_sys_modules):
        engine_mod = _load_engine()
        mod = ilu.spec_from_file_location(
            "websearch_adapter_cap",
            os.path.join(_DATA_ENGINE_DIR, "scripts", "adapters", "websearch_adapter.py"),
        )
        ws = ilu.module_from_spec(mod)
        sys.modules["websearch_adapter_cap"] = ws
        mod.loader.exec_module(ws)
        assert ws.WebSearchAdapter.SUPPORTS_STOCK_LIST is False, (
            "WebSearchAdapter 必须声明无列表能力——否则全市场选股会再次撞上它的异常"
        )

    def test_base_defaults_to_capable(self, _isolated_sys_modules):
        """基类默认 True：既有 11 个后端中 10 个确有该能力，逐个加 True 会漏。"""
        engine_mod = _load_engine()
        base = ilu.spec_from_file_location(
            "base_provider_cap",
            os.path.join(_DATA_ENGINE_DIR, "scripts", "base", "base_data_provider.py"),
        )
        bp = ilu.module_from_spec(base)
        sys.modules["base_provider_cap"] = bp
        base.loader.exec_module(bp)
        assert bp.BaseDataProvider.SUPPORTS_STOCK_LIST is True


class TestFetchAndCleanUsesHelper:
    """接线断言：三个取列表的点位都必须走 _get_stock_list。"""

    def test_no_direct_provider_stock_list_call(self, _isolated_sys_modules):
        engine_mod = _load_engine()
        import inspect

        src = inspect.getsource(engine_mod.DataEngine.fetch_and_clean)
        assert "_get_stock_list()" in src, "fetch_and_clean 未使用能力感知的取列表入口"
        assert "self.provider.get_stock_list()" not in src, (
            "fetch_and_clean 仍直连 provider——websearch 作为 provider 时会撞异常"
        )

    def test_mark_st_uses_helper(self, _isolated_sys_modules):
        """第三个点位 `_mark_st`（打 ST 标记）也必须走 _get_stock_list。

        为何不能只钉 `fetch_and_clean`：**两者是不同函数**。把 `_mark_st` 里的
        `self._get_stock_list()` 改回 `self.provider.get_stock_list()`，上一条
        断言**仍然全绿**——该点位会成为没有任何钉子的可回退点（websearch 作为
        provider 时它同样会撞上 DataSourceError）。
        """
        engine_mod = _load_engine()
        import inspect

        src = inspect.getsource(engine_mod.DataEngine._mark_st)
        assert "_get_stock_list()" in src, "_mark_st 未使用能力感知的取列表入口"
        assert "self.provider.get_stock_list()" not in src, (
            "_mark_st 仍直连 provider——websearch 作为 provider 时会撞异常"
        )


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
