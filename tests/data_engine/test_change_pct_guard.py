"""change_pct 混合口径守卫 + 未知异常降级测试（2026-10-15，CEO 批准修复）。

背景（P1-3 端到端实测）：akshare 批内部分标的 stock_zh_a_hist 失败回退
stock_zh_a_daily（腾讯/新浪，无涨跌幅/换手率列）→ 混合 concat 后直接
result["change_pct"] KeyError → 被归类「未知异常不切换」→ 整源失败且
不走降级链（比缺列更糟：把"部分可取"变成"全不可取"）。

覆盖：
- 归一化守卫：回退口径全批（缺列→按 close 分组自算）/ 混合口径（部分有列）
  / turnover_rate 缺列置 NaN（列骨架保留）；
- 异常分类：未知异常默认降级尝试下一源（旧行为可经
  DATA_FALLBACK_ON_UNKNOWN=false 恢复）；DataSourceError 仍硬抛。
"""

from __future__ import annotations

import importlib.util as ilu
import os
import sys
from unittest import mock

import pandas as pd
import pytest

pytestmark = [pytest.mark.skill_data_engine, pytest.mark.unit]

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_ENGINE_DIR = os.path.join(ROOT, "skills", "data-engine")
DATA_ENGINE_PATH = os.path.join(DATA_ENGINE_DIR, "engine.py")


def _load_data_engine_module():
    saved = {k: sys.modules.get(k) for k in list(sys.modules.keys()) if k == "scripts" or k.startswith("scripts.")}
    for key in list(sys.modules.keys()):
        if key == "scripts" or key.startswith("scripts."):
            sys.modules.pop(key, None)
    scripts_dir = os.path.join(DATA_ENGINE_DIR, "scripts")
    spec = ilu.spec_from_file_location(
        "scripts", os.path.join(scripts_dir, "__init__.py"), submodule_search_locations=[scripts_dir]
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


def _load_akshare_adapter():
    """按文件路径加载 akshare_adapter（独立命名空间，避免包名冲突）。"""
    saved = {k: sys.modules.get(k) for k in list(sys.modules.keys()) if k == "scripts" or k.startswith("scripts.")}
    for key in list(sys.modules.keys()):
        if key == "scripts" or key.startswith("scripts."):
            sys.modules.pop(key, None)
    scripts_dir = os.path.join(DATA_ENGINE_DIR, "scripts")
    spec = ilu.spec_from_file_location(
        "scripts", os.path.join(scripts_dir, "__init__.py"), submodule_search_locations=[scripts_dir]
    )
    pkg = ilu.module_from_spec(spec)
    sys.modules["scripts"] = pkg
    spec.loader.exec_module(pkg)
    for _m in ("akshare",):
        if _m not in sys.modules:
            sys.modules[_m] = mock.MagicMock()
    try:
        spec = ilu.spec_from_file_location(
            "akshare_adapter_mod", os.path.join(scripts_dir, "adapters", "akshare_adapter.py")
        )
        mod = ilu.module_from_spec(spec)
        sys.modules["akshare_adapter_mod"] = mod
        spec.loader.exec_module(mod)
        return mod
    finally:
        for key in list(sys.modules.keys()):
            if key == "scripts" or key.startswith("scripts."):
                sys.modules.pop(key, None)
        for k, v in saved.items():
            if v is not None:
                sys.modules[k] = v


def _hist_df(code, dates):
    """东财口径（stock_zh_a_hist 中文名列，含涨跌幅/换手率）。"""
    return pd.DataFrame(
        {
            "日期": pd.to_datetime(dates),
            "股票代码": code,
            "开盘": [10.0] * len(dates),
            "收盘": [10.8] * len(dates),
            "最高": [11.0] * len(dates),
            "最低": [9.9] * len(dates),
            "成交量": [1000] * len(dates),
            "成交额": [10500.0] * len(dates),
            "涨跌幅": [0.5] * len(dates),
            "换手率": [1.2] * len(dates),
        }
    )[: len(dates)]


def _fallback_df(code, dates):
    """腾讯/新浪口径（stock_zh_a_daily 英文列，无涨跌幅/换手率）。"""
    return pd.DataFrame(
        {
            "date": pd.to_datetime(dates),
            "open": [10.0] * len(dates),
            "close": [10.8] * len(dates),
            "high": [11.0] * len(dates),
            "low": [9.9] * len(dates),
            "volume": [1000] * len(dates),
            "amount": [10500.0] * len(dates),
        }
    )[: len(dates)]


class TestMixedConsensusGuard:
    """归一化守卫：混合口径 concat 缺列不 KeyError。"""

    def _adapter(self):
        mod = _load_akshare_adapter()
        return object.__new__(mod.AkshareAdapter), mod

    def test_fallback_only_batch_no_keyerror(self, monkeypatch):
        """整批走回退口径（全无 change_pct）→ 守卫自算，不 KeyError。"""
        adapter, mod = self._adapter()
        import akshare

        dates = ["2026-01-06", "2026-01-07", "2026-01-08"]

        def _hist_fail(**kw):
            raise RuntimeError("RemoteDisconnected")

        monkeypatch.setattr(akshare, "stock_zh_a_hist", _hist_fail)
        monkeypatch.setattr(
            akshare,
            "stock_zh_a_daily",
            lambda symbol, adjust: _fallback_df(symbol[2:] + ".SH", dates),
        )
        adapter._logger = mock.MagicMock()

        df = adapter.get_daily(["600000.SH"], "2026-01-06", "2026-01-08", adjust="")
        assert not df.empty
        assert "change_pct" in df.columns  # 守卫补列（自算）
        assert df["change_pct"].iloc[0] != df["change_pct"].iloc[0] or df["change_pct"].iloc[0] == 0  # 首日 NaN 或 0
        assert df["change_pct"].notna().any()  # 后续日有自算值
        assert "turnover_rate" in df.columns  # 列骨架保留
        assert df["turnover_rate"].isna().all()

    def test_mixed_batch_no_keyerror(self, monkeypatch):
        """混合批次：一只东财成功 + 一只回退 → concat 后守卫生效。"""
        adapter, mod = self._adapter()
        import akshare

        dates = ["2026-01-06", "2026-01-07"]

        calls = {"n": 0}

        def _hist(symbol, **kw):
            calls["n"] += 1
            if symbol.startswith("6"):
                return _hist_df(symbol, dates)  # 东财成功
            raise RuntimeError("RemoteDisconnected")

        monkeypatch.setattr(akshare, "stock_zh_a_hist", _hist)
        monkeypatch.setattr(
            akshare,
            "stock_zh_a_daily",
            lambda symbol, adjust: _fallback_df(symbol[2:] + ".SZ", dates),
        )
        adapter._logger = mock.MagicMock()

        df = adapter.get_daily(["600000.SH", "000001.SZ"], "2026-01-06", "2026-01-07", adjust="")
        assert not df.empty
        assert "change_pct" in df.columns
        assert "turnover_rate" in df.columns
        # 东财那只保留原始涨跌幅值；回退那只自算/NaN 均可，但不崩
        assert len(df) == 4


class TestUnknownExceptionFallback:
    """异常分类：未知异常默认降级（旧行为可配置恢复）。"""

    def _engine_with_chain(self, monkeypatch, mod, backends, failing_backend):
        """构造 mock 降级链：failing_backend 抛 KeyError，其余返回正常 df。"""
        providers = {}
        for b in backends:
            p = mock.MagicMock()
            if b == failing_backend:
                p.get_daily.side_effect = KeyError("change_pct")
            else:
                p.get_daily.return_value = pd.DataFrame(
                    {"code": ["600000.SH"], "date": pd.to_datetime(["2026-01-06"]), "close": [10.0]}
                )
            providers[b] = p
        monkeypatch.setattr(mod, "_load_adapter", lambda backend, **kw: providers[backend])
        return providers

    def _make_ctx(self):
        return mock.MagicMock(stock_pool=["600000.SH"], start_date="2026-01-01", end_date="2026-02-01")

    def test_unknown_exception_falls_to_next_backend(self, monkeypatch):
        """KeyError（未知异常）→ 默认降级尝试下一源，不再整链 raise。"""
        mod = _load_data_engine_module()
        eng = object.__new__(mod.DataEngine)
        eng.data_sources = ["akshare", "local"]
        eng.backend = "akshare"
        eng._websearch_extra_kwargs = lambda backend: {}
        eng._should_fallback = lambda backend, e: False  # 类型白名单不命中（未知异常）
        eng.is_synthetic = False
        self._engine_with_chain(monkeypatch, mod, ["akshare", "local"], "akshare")

        df = eng._try_fetch_with_fallback(["600000.SH"], "2026-01-01", "2026-02-01", "", False, False, 60, True)
        assert not df.empty  # 从 local 拿到数据（旧行为在这里直接 raise KeyError）

    def test_unknown_exception_hard_raise_when_disabled(self, monkeypatch):
        """DATA_FALLBACK_ON_UNKNOWN=false → 恢复旧行为（硬抛）。"""
        mod = _load_data_engine_module()
        eng = object.__new__(mod.DataEngine)
        eng.data_sources = ["akshare", "local"]
        eng.backend = "akshare"
        eng._websearch_extra_kwargs = lambda backend: {}
        eng._should_fallback = lambda backend, e: False
        eng.is_synthetic = False
        providers = self._engine_with_chain(monkeypatch, mod, ["akshare", "local"], "akshare")
        eng.provider = providers["akshare"]
        eng.backend = "akshare"
        monkeypatch.setenv("DATA_FALLBACK_ON_UNKNOWN", "false")

        with pytest.raises(KeyError):
            eng._try_fetch_with_fallback(["600000.SH"], "2026-01-01", "2026-02-01", "", False, False, 60, True)

    def test_datasource_error_still_hard_raise(self, monkeypatch):
        """DataSourceError 语义不变：仍直接抛（降级无意义的业务错误）。"""
        mod = _load_data_engine_module()
        DataSourceError = mod.DataSourceError  # 顶层已绑定（scripts 槽已恢复，延迟 import 会取错包）

        eng = object.__new__(mod.DataEngine)
        eng.data_sources = ["akshare", "local"]
        eng.backend = "akshare"
        eng._websearch_extra_kwargs = lambda backend: {}
        eng._should_fallback = lambda backend, e: False
        eng.is_synthetic = False
        providers = {}
        p = mock.MagicMock()
        p.get_daily.side_effect = DataSourceError("akshare", "invalid symbol semantics")
        providers["akshare"] = p
        monkeypatch.setattr(mod, "_load_adapter", lambda backend, **kw: providers[backend])
        eng.provider = providers["akshare"]
        eng.backend = "akshare"

        with pytest.raises(DataSourceError):
            eng._try_fetch_with_fallback(["600000.SH"], "2026-01-01", "2026-02-01", "", False, False, 60, True)
