"""REQ-2026-1014 D3/D4 新增 5 项 data_type 的**七处必改点**回归护栏（离线，不联网）。

背景（同 test_westock_seven_types_wiring.py 的七处形态，扩展到基金/板块域）：
    ① data_types.DATA_TYPES 注册
    ② config._CACHE_TTL_SECONDS 显式登记（否则落默认 1d）
    ③ config.GLOBAL_CACHE_TYPES（无 symbol 维度必加，否则按标的写 N 份全市场数据）
    ④ adapter.SUPPORTED_DATA_TYPES + get_* 方法
       （akshare：D3 4 项 + D4 1 项主源；baostock：fund_etf_list 降级源）
    ⑤ local_adapter.SUPPORTED_DATA_TYPES + get_* 方法（local 是默认链首源）
    ⑥ engine._build_kwargs_for_type 显式分支（否则 symbols/start/end 传不进去）
    ⑦ engine.run 的 supplementary_types 接线（否则标准管线根本不取数）

    漏任何一处 = 「已注册但取不到数」的静默死代码（OPEN-2026-0827-05 教训：
    只注册不接线 = 交付死代码）。

设计：
    - 全部离线、不联网；
    - ⚠️ 加载必须在**测试函数体内**进行，不能放 module 级 fixture：
      tests/conftest.py 的 function 级 autouse `_isolate_scripts_module` 会在每个用例
      开始前把 sys.modules['scripts'] 归位到**主** scripts 包，module 级 fixture 里
      注册的 data-engine 包会被它冲掉（与 test_westock_seven_types_wiring.py 同口径）。
    - 变异自证：test_supplementary_types_wired 的反向护栏保证移除接线必红
      （变异验证见测试报告）。
"""

from __future__ import annotations

import importlib
import importlib.util as ilu
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_ENGINE_DIR = os.path.join(ROOT, "skills", "data-engine")
SCRIPTS_DIR = os.path.join(DATA_ENGINE_DIR, "scripts")

NEW_DATA_TYPES = (
    # ── D3 ETF/基金域 ──
    "fund_etf_list",  # 场内基金列表+行情快照（baostock 降级源）
    "fund_etf_kline",  # 场内基金 K 线（akshare 主源）
    "fund_etf_nav",  # 场内基金净值历史（akshare 主源）
    "fund_open_nav",  # 开放基金净值排名快照（akshare 主源）
    # ── D4 行业/概念成分股域 ──
    "industry_constituent",
)
# 无 symbol 维度（全市场截面）→ 必须进 GLOBAL_CACHE_TYPES
GLOBAL_NEW_TYPES = (
    "fund_etf_list",
    "fund_open_nav",
    "industry_constituent",
)
# 有 symbol 维度（ETF 代码），必须**在**全局集合之外
SYMBOL_DIM_TYPES = ("fund_etf_kline", "fund_etf_nav")
# 各类型的真实取数通道（描述自检：防止退化成桩）
CHANNEL_EXPECT = {
    "fund_etf_list": "akshare",  # 双源（akshare 主 + baostock 降级），描述至少标 akshare
    "fund_etf_kline": "akshare",
    "fund_etf_nav": "akshare",
    "fund_open_nav": "akshare",
    "industry_constituent": "akshare",
}


def _register_scripts():
    """把 data-engine 自有 scripts 包注册为 sys.modules['scripts']。"""
    for k in list(sys.modules):
        if k == "scripts" or k.startswith("scripts."):
            sys.modules.pop(k, None)
    init_py = os.path.join(SCRIPTS_DIR, "__init__.py")
    spec = ilu.spec_from_file_location("scripts", init_py, submodule_search_locations=[SCRIPTS_DIR])
    pkg = ilu.module_from_spec(spec)
    sys.modules["scripts"] = pkg
    spec.loader.exec_module(pkg)
    return pkg


def _load(name: str, rel_path: str, abs_path: str | None = None):
    path = abs_path or os.path.join(SCRIPTS_DIR, rel_path)
    spec = ilu.spec_from_file_location(name, path)
    mod = ilu.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _load_bundle():
    """一次性注册包并加载 data_types / config / 三个适配器（同一 scripts 槽位下）。"""
    _register_scripts()
    dt = _load("scripts.data_types", "data_types.py")
    cfg = _load("scripts.config", "config.py")
    akshare = _load("scripts.adapters.akshare_adapter", "adapters/akshare_adapter.py")
    baostock = _load("scripts.adapters.baostock_adapter", "adapters/baostock_adapter.py")
    local = _load("scripts.adapters.local_adapter", "adapters/local_adapter.py")
    return dt, cfg, akshare, baostock, local


def _load_engine():
    _register_scripts()
    return _load("scripts.engine", "", os.path.join(DATA_ENGINE_DIR, "engine.py"))


# ── ① 注册表 ──────────────────────────────────────────────
@pytest.mark.skill_data_engine
@pytest.mark.unit
def test_five_types_registered():
    dt, _cfg, _a, _b, _l = _load_bundle()
    for key in NEW_DATA_TYPES:
        assert key in dt.DATA_TYPES, f"注册表缺失: {key}"
        meta = dt.DATA_TYPES[key]
        assert meta.method_name.startswith("get_"), f"{key} method_name 异常: {meta.method_name}"
        assert meta.artifact_key, f"{key} 缺 artifact_key"
        assert meta.allow_synthetic is False, f"{key} 不得允许合成兜底（行情/净值/成分必须真实）"
        assert meta.required is False, f"{key} 不得是管线必需项（缺项应告警跳过，不阻断）"
        assert CHANNEL_EXPECT[key] in meta.description.lower(), f"{key} 描述未标注真实取数通道（疑似仍是桩）"
    # 数据面分组
    assert dt.DATA_TYPES["fund_etf_kline"].group == "market"
    assert dt.DATA_TYPES["industry_constituent"].group == "reference"


# ── ② 缓存 TTL 显式登记 ────────────────────────────────────
@pytest.mark.skill_data_engine
@pytest.mark.unit
def test_cache_ttl_explicitly_registered():
    _dt, cfg, _a, _b, _l = _load_bundle()
    for key in NEW_DATA_TYPES:
        ttl = cfg._CACHE_TTL_SECONDS.get(key)
        assert ttl is not None, f"{key} 未显式登记 TTL，会落默认 {cfg.CACHE_TTL_DEFAULT}s"
        assert ttl > 0, f"{key} TTL 非正: {ttl}"


# ── ③ GLOBAL_CACHE_TYPES ──────────────────────────────────
@pytest.mark.skill_data_engine
@pytest.mark.unit
def test_global_cache_types_registered():
    _dt, cfg, _a, _b, _l = _load_bundle()
    for key in GLOBAL_NEW_TYPES:
        assert key in cfg.GLOBAL_CACHE_TYPES, (
            f"{key} 无 symbol 维度却未登记 GLOBAL_CACHE_TYPES —— "
            "engine.write_cache 会按股票池逐个标的写 N 份相同的全市场数据"
        )
    # ETF 代码维度类型必须在全局集合之外
    for key in SYMBOL_DIM_TYPES:
        assert key not in cfg.GLOBAL_CACHE_TYPES, f"{key} 有 symbol 维度却进了全局集合"


# ── ④ adapter 声明 + 方法可解析 ───────────────────────────
@pytest.mark.skill_data_engine
@pytest.mark.unit
def test_akshare_adapter_supports_and_implements():
    dt, _cfg, akshare, _b, _l = _load_bundle()
    cls = akshare.AkshareAdapter
    for key in NEW_DATA_TYPES:
        assert key in cls.SUPPORTED_DATA_TYPES, f"AkshareAdapter.SUPPORTED_DATA_TYPES 缺 {key}"
        method_name = dt.DATA_TYPES[key].method_name
        assert callable(getattr(cls, method_name, None)), f"AkshareAdapter 未实现 {method_name}（{key}）"


@pytest.mark.skill_data_engine
@pytest.mark.unit
def test_baostock_adapter_supports_fund_etf_list():
    """baostock 只接 fund_etf_list 降级源（query_daily_history_k_ETF 是某日全市场快照）。"""
    dt, _cfg, _a, baostock, _l = _load_bundle()
    cls = baostock.BaostockAdapter
    assert "fund_etf_list" in cls.SUPPORTED_DATA_TYPES, "BaostockAdapter 缺 fund_etf_list 降级位"
    assert callable(getattr(cls, "get_fund_etf_list", None)), "BaostockAdapter 未实现 get_fund_etf_list"
    # 其余 D3/D4 类型不得误挂 baostock（ETF K 线/净值是 akshare 单源）
    for key in ("fund_etf_kline", "fund_etf_nav", "fund_open_nav", "industry_constituent"):
        assert key not in cls.SUPPORTED_DATA_TYPES, f"baostock 不该声明 {key}（无对应接口）"


# ── ⑤ local_adapter 声明 + 方法可解析 ─────────────────────
@pytest.mark.skill_data_engine
@pytest.mark.unit
def test_local_adapter_supports_and_implements():
    dt, _cfg, _a, _b, local = _load_bundle()
    cls = local.LocalAdapter
    for key in NEW_DATA_TYPES:
        assert key in cls.SUPPORTED_DATA_TYPES, (
            f"LocalAdapter.SUPPORTED_DATA_TYPES 缺 {key} —— local 是默认链首源，"
            "不登记则写回的缓存永远读不到（每轮都联网重取）"
        )
        method_name = dt.DATA_TYPES[key].method_name
        assert callable(getattr(cls, method_name, None)), f"LocalAdapter 未实现 {method_name}（{key}）"


# ── ⑥ engine._build_kwargs_for_type 显式分支 ────────────────
@pytest.mark.skill_data_engine
@pytest.mark.unit
def test_build_kwargs_for_type_branches():
    engine_mod = _load_engine()
    dt = importlib.import_module("scripts.data_types").DATA_TYPES
    engine = engine_mod.DataEngine.__new__(engine_mod.DataEngine)

    symbols = ["510300.SH", "159915.SZ"]
    start, end, report = "2024-01-01", "2026-10-14", ""

    # 有 symbol 维度的两类：必须带 symbols + 区间
    kw = engine._build_kwargs_for_type("fund_etf_kline", symbols, start, end, report)
    assert kw.get("symbols") == symbols, f"fund_etf_kline 未传 symbols: {kw}"
    assert kw.get("start_date") == start and kw.get("end_date") == end, f"fund_etf_kline 未传区间: {kw}"
    assert "adjust" in kw, "fund_etf_kline 未传 adjust"

    kw = engine._build_kwargs_for_type("fund_etf_nav", symbols, start, end, report)
    assert kw.get("symbols") == symbols and kw.get("start_date") == start, f"fund_etf_nav 传参异常: {kw}"

    # 全局型三类：无入参
    for key in GLOBAL_NEW_TYPES:
        kw = engine._build_kwargs_for_type(key, symbols, start, end, report)
        assert kw == {}, f"{key} 无 symbol 维度，应无入参: {kw}"

    # 全部新类型必须命中显式分支（落 return {} 是全局型专属，带 symbols 的类型漏分支
    # 会导致参数传不进适配器）
    for key in NEW_DATA_TYPES:
        kw = engine._build_kwargs_for_type(key, symbols, start, end, report)
        if key in SYMBOL_DIM_TYPES:
            assert kw != {} and "symbols" in kw, f"{key} 未命中显式分支，symbols 传不进适配器"
        assert dt[key].method_name.startswith("get_")


# ── ⑦ supplementary_types 接线 ───────────────────────────
@pytest.mark.skill_data_engine
@pytest.mark.unit
def test_supplementary_types_wired():
    """engine.run 的 supplementary_types 必须包含全部 5 项——只注册不接线等于交付死代码。

    变异自证：从 DEFAULT_SUPPLEMENTARY_TYPES 移除任一新类型（或旧四项）本测试必红。
    """
    engine_mod = _load_engine()
    wired = list(engine_mod.DEFAULT_SUPPLEMENTARY_TYPES)
    for key in NEW_DATA_TYPES:
        assert key in wired, f"supplementary_types 未接线 {key}（标准管线不会取该数据）"
    # 旧批次不得被顶掉（回归护栏）
    for key in ("financial", "capital_flow", "dragon_tiger", "shareholder"):
        assert key in wired, f"旧补充类型 {key} 被误删"
    for key in (
        "market_breadth",
        "macro_yield_curve",
        "macro_money_rate",
        "macro_event",
        "macro_economic",
        "fx_list",
        "fx_kline",
        "market_limit_up_pool",
    ):
        assert key in wired, f"REQ-CITONG-RESUME 批次类型 {key} 被误删"


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short", "-rs"])
