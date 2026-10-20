"""REQ-CITONG-RESUME 新增 7 项 data_type 的**七处必改点**回归护栏（离线，不联网）。

背景：
    data-engine 新增一个 data_type 需要同时改七处，漏任何一处都会表现为
    「已注册但取不到数」的**静默死代码**（不报错，只是永远没数据）：
      ① data_types.DATA_TYPES 注册
      ② config._CACHE_TTL_SECONDS 显式登记（否则落默认 1d，宏观低频数据天天重取）
      ③ config.GLOBAL_CACHE_TYPES（无 symbol 维度必加，否则按标的写 N 份全市场数据）
      ④ westock_adapter.SUPPORTED_DATA_TYPES + get_* 方法
      ⑤ local_adapter.SUPPORTED_DATA_TYPES + get_* 方法（local 是默认链首源）
      ⑥ engine._build_kwargs_for_type 显式分支（否则 year/date/period 传不进去）
      ⑦ engine.run 的 supplementary_types 接线（否则标准管线根本不取数）

    本文件把这七点落成可执行断言——将来再补 data_type 时，漏改任何一处都会在这里红。

设计：
    - 全部离线、不联网、不依赖 npx；
    - ⚠️ 加载必须在**测试函数体内**进行，不能放 module 级 fixture：
      tests/conftest.py 的 function 级 autouse `_isolate_scripts_module` 会在每个用例
      开始前把 sys.modules['scripts'] 归位到**主** scripts 包，module 级 fixture 里
      注册的 data-engine 包会被它冲掉（实测 ModuleNotFoundError: scripts.errors）。
      与 test_local_cache_miss_fallback.py 同口径。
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
    "market_breadth",  # P0：LittleStar S3 大盘画像
    "macro_yield_curve",  # P1：GY 宏观利率主线
    "macro_money_rate",
    "macro_event",
    "macro_economic",  # P2
    "fx_list",
    "fx_kline",
)
# 无 symbol 维度（全市场 / 宏观 / 品种清单）→ 必须进 GLOBAL_CACHE_TYPES
GLOBAL_NEW_TYPES = (
    "market_breadth",
    "macro_yield_curve",
    "macro_money_rate",
    "macro_event",
    "macro_economic",
    "fx_list",
)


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
    """一次性注册包并加载 data_types / config / 两个适配器（同一 scripts 槽位下）。"""
    _register_scripts()
    dt = _load("scripts.data_types", "data_types.py")
    cfg = _load("scripts.config", "config.py")
    westock = _load("scripts.adapters.westock_adapter", "adapters/westock_adapter.py")
    local = _load("scripts.adapters.local_adapter", "adapters/local_adapter.py")
    return dt, cfg, westock, local


def _load_engine():
    _register_scripts()
    return _load("scripts.engine", "", os.path.join(DATA_ENGINE_DIR, "engine.py"))


# ── ① 注册表 ──────────────────────────────────────────────
@pytest.mark.skill_data_engine
@pytest.mark.unit
def test_seven_types_registered():
    dt, _cfg, _w, _l = _load_bundle()
    for key in NEW_DATA_TYPES:
        assert key in dt.DATA_TYPES, f"注册表缺失: {key}"
        meta = dt.DATA_TYPES[key]
        assert meta.method_name.startswith("get_"), f"{key} method_name 异常: {meta.method_name}"
        assert meta.artifact_key, f"{key} 缺 artifact_key"
        assert meta.allow_synthetic is False, f"{key} 不得允许合成兜底（宏观/行情必须真实）"
        assert meta.required is False, f"{key} 不得是管线必需项（缺项应告警跳过，不阻断）"
        assert "westock" in meta.description.lower(), f"{key} 描述未标注真实取数通道（疑似仍是桩）"


# ── ② 缓存 TTL 显式登记 ────────────────────────────────────
@pytest.mark.skill_data_engine
@pytest.mark.unit
def test_cache_ttl_explicitly_registered():
    _dt, cfg, _w, _l = _load_bundle()
    for key in NEW_DATA_TYPES:
        ttl = cfg._CACHE_TTL_SECONDS.get(key)
        assert ttl is not None, f"{key} 未显式登记 TTL，会落默认 {cfg.CACHE_TTL_DEFAULT}s"
        assert ttl > 0, f"{key} TTL 非正: {ttl}"
    # 低频宏观必须长于默认 1d，否则等于没登记
    for key in ("macro_yield_curve", "macro_money_rate", "macro_economic", "fx_list"):
        assert cfg._CACHE_TTL_SECONDS[key] > cfg.CACHE_TTL_DEFAULT, f"{key} TTL 未放宽到低频口径"


# ── ③ GLOBAL_CACHE_TYPES ──────────────────────────────────
@pytest.mark.skill_data_engine
@pytest.mark.unit
def test_global_cache_types_registered():
    _dt, cfg, _w, _l = _load_bundle()
    for key in GLOBAL_NEW_TYPES:
        assert key in cfg.GLOBAL_CACHE_TYPES, (
            f"{key} 无 symbol 维度却未登记 GLOBAL_CACHE_TYPES —— "
            "engine.write_cache 会按股票池逐个标的写 N 份相同的全市场数据"
        )
    # fx_kline 有 symbol 维度（fx* 品种代码），必须在全局集合之外
    assert "fx_kline" not in cfg.GLOBAL_CACHE_TYPES


# ── ④⑤ 适配器声明 + 方法可解析 ───────────────────────────
@pytest.mark.skill_data_engine
@pytest.mark.unit
@pytest.mark.parametrize("which", ["westock", "local"])
def test_adapters_support_and_implement(which):
    dt, _cfg, westock, local = _load_bundle()
    mod, cls = (westock, westock.WestockAdapter) if which == "westock" else (local, local.LocalAdapter)
    for key in NEW_DATA_TYPES:
        assert key in cls.SUPPORTED_DATA_TYPES, f"{cls.__name__}.SUPPORTED_DATA_TYPES 缺 {key}"
        method_name = dt.DATA_TYPES[key].method_name
        assert callable(getattr(cls, method_name, None)), f"{cls.__name__} 未实现 {method_name}（{key}）"


# ── ⑥ engine._build_kwargs_for_type 显式分支 ────────────────
@pytest.mark.skill_data_engine
@pytest.mark.unit
def test_build_kwargs_for_type_branches():
    engine_mod = _load_engine()
    dt = importlib.import_module("scripts.data_types").DATA_TYPES
    engine = engine_mod.DataEngine.__new__(engine_mod.DataEngine)

    symbols = ["600519.SH"]
    start, end, report = "2024-01-01", "2026-09-02", ""

    kw = engine._build_kwargs_for_type("macro_yield_curve", symbols, start, end, report)
    assert kw.get("start_year") == 2024 and kw.get("end_year") == 2026, f"宏观序列未按年份区间传参: {kw}"

    kw = engine._build_kwargs_for_type("macro_event", symbols, start, end, report)
    assert kw.get("date") == end, f"宏观事件未按日期传参: {kw}"

    for key in ("market_breadth", "fx_list"):
        kw = engine._build_kwargs_for_type(key, symbols, start, end, report)
        assert kw == {}, f"{key} 无 symbol 维度，应无入参: {kw}"

    kw = engine._build_kwargs_for_type("fx_kline", symbols, start, end, report)
    # symbols 必须已解析成 fx* 代码，否则缓存 key 与落盘 code 列错位（缓存永远 Miss）
    assert kw.get("symbols") == ["fxCNH"], f"fx_kline 的 symbols 未解析为外汇代码: {kw}"
    assert kw.get("period") == "day"
    # 已知坑 2：外汇通道不支持 --start/--end
    assert "start_date" not in kw and "end_date" not in kw

    for key in NEW_DATA_TYPES:
        kw = engine._build_kwargs_for_type(key, symbols, start, end, report)
        if key not in ("market_breadth", "fx_list"):
            assert kw != {}, f"{key} 未命中 _build_kwargs_for_type 显式分支，参数传不进适配器"
        assert set(kw) <= {"symbols", "period", "date", "start_year", "end_year"}, f"{key} 传了意外参数: {kw}"
        assert dt[key].method_name.startswith("get_")


# ── ⑦ supplementary_types 接线 ───────────────────────────
@pytest.mark.skill_data_engine
@pytest.mark.unit
def test_supplementary_types_wired():
    """engine.run 的 supplementary_types 必须包含全部 7 项——只注册不接线等于交付死代码。"""
    engine_mod = _load_engine()
    wired = list(engine_mod.DEFAULT_SUPPLEMENTARY_TYPES)
    for key in NEW_DATA_TYPES:
        assert key in wired, f"supplementary_types 未接线 {key}（标准管线不会取该数据）"
    # 旧四项不得被顶掉（回归护栏）
    for key in ("financial", "capital_flow", "dragon_tiger", "shareholder"):
        assert key in wired, f"旧补充类型 {key} 被误删"


# ── 已知坑 1：--raw 返回 null → 必须 DataNotFoundError，而非 AttributeError ──
@pytest.mark.skill_data_engine
@pytest.mark.unit
def test_parse_westock_output_null_raises_data_not_found():
    """`macro list --raw` 实测返回字面量 null：raw_decode 成功但值是 None。

    修复前：返回 None → 下游 `out.get(...)` 抛 AttributeError（不在降级白名单内，
    既不降级也不给可读错误）。修复后：视为无有效数据 → DataNotFoundError（可降级）。
    """
    _dt, _cfg, westock, _l = _load_bundle()
    # 取**同一个** scripts.errors 实例：重新 exec 一份 errors.py 会生成新的异常类对象，
    # isinstance 判定必失败（同 test_local_cache_miss_fallback 的坑）。
    errs = importlib.import_module("scripts.errors")
    with pytest.raises(errs.DataNotFoundError):
        westock._parse_westock_output("null")
    with pytest.raises(errs.DataNotFoundError):
        westock._parse_westock_output("  null\n")
    # 回归护栏：正常 JSON 不受影响
    assert westock._parse_westock_output('[{"a": 1}]') == [{"a": 1}]
    assert westock._parse_westock_output('{"a": 1}') == {"a": 1}


# ── 已知坑 2：外汇代码白名单（股票池代码不得混入命令行）──────
@pytest.mark.skill_data_engine
@pytest.mark.unit
def test_resolve_forex_codes_whitelist():
    _dt, _cfg, westock, _l = _load_bundle()
    resolve = westock.resolve_forex_codes
    assert resolve(["fxCNH"]) == ["fxCNH"]
    assert resolve(["CNH"]) == ["fxCNH"]  # 纯字母裸代码补前缀
    # 股票池代码 / 注入串必须被过滤掉（防命令注入 + 防查询不存在的品种）
    for bad in (["600519.SH"], ["sh600519"], ["600519"], ["../../etc/passwd"], ["fx CNH;rm -rf /"]):
        assert resolve(bad) == ["fxCNH"], f"未过滤非法外汇代码: {bad}"
    # 显式传入合法多品种时保留顺序并去重
    assert resolve(["fxCNH", "fxUSDCNY", "fxCNH"]) == ["fxCNH", "fxUSDCNY"]


# ── macro_event 事件型 schema 解析（异构值统一字符串，保证可落 parquet）──
@pytest.mark.skill_data_engine
@pytest.mark.unit
def test_parse_macro_event_mixed_schema():
    _dt, _cfg, westock, _l = _load_bundle()
    event_out = {
        "sections": [
            [
                {
                    "IndicatorName": "中国6月财新服务业PMI",
                    "OccurDate": 20250703,
                    "OccurTime": "09:45",
                    "ActualValue": "50.6",
                    "ForecastValue": "50.9",
                    "FormerValue": "51.1",
                }
            ]
        ]
    }
    snapshot_out = {
        "sections": [
            [
                {
                    "EndDate": 20260901,
                    "CurveFormD": "牛陡",  # 文本
                    "LongDifD": 0.1234,  # 数值 —— 混类型不做归一，落 parquet 必炸
                }
            ]
        ]
    }
    ev = westock.WestockAdapter._parse_macro_event(event_out, "cn_caixin_pmi")
    assert len(ev) == 1
    assert ev[0]["item"] == "" and ev[0]["actual_value"] == "50.6"
    assert str(ev[0]["date"]).startswith("2025-07-03")

    snap = westock.WestockAdapter._parse_macro_event(snapshot_out, "cn_term_spread")
    assert {r["item"] for r in snap} == {"CurveFormD", "LongDifD"}
    vals = {r["item"]: r["actual_value"] for r in snap}
    # 混类型统一转字符串，保证 pyarrow 能推断列类型
    assert vals["CurveFormD"] == "牛陡" and vals["LongDifD"] == "0.1234"
    assert all(isinstance(v, str) for v in vals.values())


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short", "-rs"])
