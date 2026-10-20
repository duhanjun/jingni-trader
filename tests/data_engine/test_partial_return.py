"""回归钉 · OPEN-2026-1008-10（部分返回静默降级）

核验目标：data-engine/engine.py _try_fetch_with_fallback 的部分返回语义。
缺陷（修复前）：请求 N 只、源实得 M<N（非空）→ 直接 return，无告警、不续走
降级链 → 截面 IC 空转、下游产物退化而 success=True（伪绿）。
修复后：部分返回 = 「该源不满足需求」——
  非链尾源告警后继续降级链（后续源可全量则用全量）；
  链尾采用覆盖最大的部分结果（best_partial），显式告警缺失清单 +
  df.attrs['partial_return'] 与 engine.last_partial_return 双通道留痕。
红线 = 不允许静默。

钉设计：monkeypatch _load_adapter 注入可控 FakeAdapter（不依赖真实网络）。
变异承重：将成功分支的 missing 检测回退（无条件 return df）→
  用例1（westock 0 调用、返回 1 只）与用例2（无告警/无 attrs）转红。
"""

from __future__ import annotations

import os
import sys
import importlib.util as ilu
from unittest import mock

import pandas as pd
import numpy as np
import pytest


ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_ENGINE_DIR = os.path.join(ROOT, "skills", "data-engine")
DATA_ENGINE_PATH = os.path.join(DATA_ENGINE_DIR, "engine.py")

SYMBOLS = [f"60000{i}.SH" for i in range(10)] + [f"00000{i}.SZ" for i in range(1, 6)]  # 15 只
DATES = pd.date_range("2024-01-02", periods=10, freq="B")


def _load_data_engine_module():
    """显式加载 data-engine/engine.py 为独立模块（复用本目录既有模式）。"""
    for key in list(sys.modules.keys()):
        if key == "scripts" or key.startswith("scripts."):
            sys.modules.pop(key, None)
    scripts_dir = os.path.join(DATA_ENGINE_DIR, "scripts")
    init_py = os.path.join(scripts_dir, "__init__.py")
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


def _make_df(codes):
    rng = np.random.default_rng(7)
    rows = []
    for c in codes:
        base = float(rng.uniform(10, 50))
        for d in DATES:
            rows.append(
                {
                    "date": d,
                    "code": c,
                    "close": base,
                    "open": base,
                    "high": base * 1.01,
                    "low": base * 0.99,
                    "vol": 1e6,
                    "volume": 1e6,
                }
            )
    return pd.DataFrame(rows)


class FakeAdapter:
    """可控假适配器：按 backend 记录调用，按 preset 返回预设标的集。"""

    def __init__(self, backend, preset_codes):
        self.backend = backend
        self.preset_codes = list(preset_codes)
        self.calls = 0

    def get_daily(self, symbols, start_date, end_date, adjust=None):
        self.calls += 1
        return _make_df(self.preset_codes)


def _make_engine(mod, adapters, monkeypatch, caplog=None):
    """构造挂好 FakeAdapter 链的引擎；返回 (engine, adapters dict)。"""
    mod._load_adapter = lambda backend, **kw: adapters[backend]
    engine = mod.DataEngine(provider=adapters["local"], data_sources=list(adapters.keys()))
    engine.backend = "local"
    engine.is_synthetic = False
    return engine


def _run_fetch(engine):
    return engine.fetch_and_clean(
        symbols=SYMBOLS,
        start_date="2024-01-01",
        end_date="2024-01-15",
        exclude_st=False,
        exclude_new=False,
        fill_suspend=False,
    )


def test_partial_return_continues_fallback_chain(caplog, monkeypatch):
    """local 部分(1/15) → 告警并续走 westock 全量 → 返回全量。变异承重①。"""
    mod = _load_data_engine_module()
    adapters = {
        "local": FakeAdapter("local", SYMBOLS[:1]),  # 仅 1 只
        "westock": FakeAdapter("westock", SYMBOLS),  # 全量
    }
    engine = _make_engine(mod, adapters, monkeypatch)
    with caplog.at_level("WARNING", logger="data-engine"):
        out = _run_fetch(engine)

    got = set(out["code"].unique())
    assert got == set(SYMBOLS), f"应续走降级链取到全量, 实得 {len(got)} 只"
    assert adapters["westock"].calls == 1, "local 部分返回后必须尝试后续源（降级链不得被跳过）"
    assert any("部分返回" in r.message for r in caplog.records), "部分返回必须显式告警（不允许静默）"


def test_partial_return_chain_end_warns_and_attrs(caplog, monkeypatch):
    """单源链尾部分返回：接受部分结果 + 显式告警 + attrs/last_partial_return 双留痕。变异承重②。"""
    mod = _load_data_engine_module()
    adapters = {"local": FakeAdapter("local", SYMBOLS[:1])}
    engine = _make_engine(mod, adapters, monkeypatch)
    with caplog.at_level("WARNING", logger="data-engine"):
        out = _run_fetch(engine)

    assert not out.empty, "链尾部分返回应被接受（不误走合成兜底）"
    assert set(out["code"].unique()) == set(SYMBOLS[:1])
    assert any("部分返回" in r.message for r in caplog.records), "必须显式告警"
    info = out.attrs.get("partial_return")
    assert isinstance(info, dict), "df.attrs 必须留痕 partial_return（随产物走，下游可感知）"
    assert info["source"] == "local" and info["returned"] == 1 and info["requested"] == 15
    assert set(info["missing"]) == set(SYMBOLS[1:]), "留痕必须包含缺失标的清单"
    assert engine.last_partial_return == info, "引擎内存态留痕应与 attrs 一致"


def test_partial_return_best_partial_wins(caplog, monkeypatch):
    """链尾源覆盖小于此前源：采用此前覆盖更大的部分返回（不退化）。"""
    mod = _load_data_engine_module()
    adapters = {
        "local": FakeAdapter("local", SYMBOLS[:5]),  # 5 只
        "westock": FakeAdapter("westock", SYMBOLS[:3]),  # 链尾仅 3 只（更差）
    }
    engine = _make_engine(mod, adapters, monkeypatch)
    with caplog.at_level("WARNING", logger="data-engine"):
        out = _run_fetch(engine)

    assert set(out["code"].unique()) == set(SYMBOLS[:5]), "应采用覆盖更大的此前部分返回（local 5 只），而非链尾 3 只"
    info = out.attrs.get("partial_return")
    assert info["source"] == "local" and info["returned"] == 5
    assert len(info["missing"]) == 10
    assert any("采用覆盖更大者" in r.message for r in caplog.records), "链尾退化场景须有独立告警"
