"""local 缓存未命中 → 逐级降级测试（OPEN-2026-0828-05 回归护栏）。

缺陷背景：
    `local_adapter.get_daily` 缓存未命中时抛裸 `FileNotFoundError`，而引擎
    `_should_fallback` 第 1 步按 `errors.FALLBACK_TRIGGERING_ERRORS` 类型白名单
    先行判定——`FileNotFoundError` 不在其中，故直接 log「未知异常…不切换」后 raise。
    配置表 `DATA_FALLBACK_RULES["local"].trigger_errors` 虽已声明 `FileNotFoundError`
    且 `downgrade_to: westock`，但规则表在第 2 步才生效，从未被走到。

后果：默认链 `local → westock → baostock → akshare → websearch` 在首源 local
    缓存缺失时**硬失败、永不降级**，首次运行 / 缓存被清 / 换标的环境全部触发。

修复：`local_adapter` 缓存未命中改抛 `DataNotFoundError`（已在降级白名单内，
    语义亦更准），并把 `DATA_FALLBACK_RULES["local"].trigger_errors` 同步为
    `DataNotFoundError`（否则引擎第 2 步规则核对仍会挡下降级）。

测试设计（不联网、不依赖真实缓存）：
    - 显式注册 data-engine 自有 scripts 包，并把 engine.py 与 local_adapter 放在
      **同一次**包注册下加载（否则二者拿到不同的 errors 类对象，isinstance 必失败）
    - 用 `DataEngine.__new__` 旁路构造实例，直接注入 local provider（指向空缓存目录）
    - 桩掉 westock/baostock 适配器，断言降级链被逐级走到、不再硬失败
"""

from __future__ import annotations

import os
import sys
import json
import time
import importlib.util as ilu
from unittest import mock

import pandas as pd
import pytest


ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_ENGINE_DIR = os.path.join(ROOT, "skills", "data-engine")
SCRIPTS_DIR = os.path.join(DATA_ENGINE_DIR, "scripts")


# 重量级第三方依赖：未安装时以 MagicMock 占位（本测试不真实调用它们）
_MOCK_MODULES = ("tushare", "baostock", "akshare", "xtquant", "gm", "pytdx", "wind", "ifind", "talib", "pandas_ta")

# engine.py 的独立模块名（避免污染顶层 engine 槽位：该槽位属于主调度器 MasterEngine）
_ENGINE_MOD_NAME = "data_engine_fallback_probe"


def _register_scripts():
    """把 data-engine/scripts 注册为 sys.modules['scripts']（覆盖 conftest 的 master 包）。"""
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


def _load_engine_and_local():
    """单次注册 scripts 包后，同批加载 engine 模块与 LocalAdapter。

    ⚠️ 关键：必须在**同一次** `scripts` 包注册下加载二者。engine.py 在模块加载时
    就把 `DataNotFoundError` 等类绑定到自身命名空间（`from scripts.errors import ...`），
    若先加载 engine、再重新注册 scripts 包然后 import local_adapter，二者持有的
    `DataNotFoundError` 将是两个不同的类对象，`isinstance()` 判定必然为 False，
    引擎第 1 步白名单就会误判为「不降级」——正是本缺陷的判定路径。
    """
    _register_scripts()

    engine_py = os.path.join(DATA_ENGINE_DIR, "engine.py")
    spec = ilu.spec_from_file_location(_ENGINE_MOD_NAME, engine_py)
    engine_mod = ilu.module_from_spec(spec)
    sys.modules[_ENGINE_MOD_NAME] = engine_mod
    spec.loader.exec_module(engine_mod)
    sys.modules.pop("engine", None)

    import scripts.adapters.local_adapter as local_mod  # noqa: E402  须在 scripts 注册后导入

    return engine_mod, local_mod.LocalAdapter


def _make_daily_df(code: str = "600519.SH", rows: int = 5) -> pd.DataFrame:
    """构造最小可用日线 DataFrame（含清洗所需列）。"""
    dates = pd.bdate_range("2024-01-01", periods=rows)
    return pd.DataFrame(
        {
            "date": dates,
            "code": code,
            "open": [10.0] * rows,
            "high": [11.0] * rows,
            "low": [9.0] * rows,
            "close": [10.5] * rows,
            "volume": [1_000_000] * rows,
        }
    )


def _build_engine(engine_mod, local_adapter_cls, data_sources, cache_dir):
    """旁路构造 DataEngine 实例：跳过 __init__ 的 provider 初始化降级链。

    原因：__init__ 会调 _init_provider_with_fallback 真实加载适配器；本测试只关心
    _try_fetch_with_fallback 的降级判定，故直接注入 local provider。
    """
    engine = engine_mod.DataEngine.__new__(engine_mod.DataEngine)
    engine.data_sources = list(data_sources)
    engine.backend = data_sources[0]
    engine.provider = local_adapter_cls(cache_dir=cache_dir)
    engine.is_synthetic = False
    engine.web_search_fn = None
    return engine


@pytest.mark.skill_data_engine
@pytest.mark.unit
class TestLocalCacheMissTriggersFallback:
    """local 缓存未命中必须触发降级，而非硬失败（OPEN-2026-0828-05）。"""

    def test_cache_miss_downgrades_to_next_source(self, tmp_path):
        """缓存未命中 → 降级到 westock 并成功取数（修复前此处直接 raise）。"""
        engine_mod, local_cls = _load_engine_and_local()
        empty_cache = str(tmp_path / "empty_cache")  # 空目录 = 缓存未命中场景

        # 桩掉 westock：返回非空 DataFrame，模拟公网可用
        fake_westock = mock.MagicMock()
        fake_westock.get_daily.return_value = _make_daily_df(rows=10)

        engine = _build_engine(engine_mod, local_cls, ["local", "westock"], empty_cache)
        with mock.patch.object(engine_mod, "_load_adapter", return_value=fake_westock) as load_mock:
            df = engine._try_fetch_with_fallback(
                ["600519.SH"], "2024-01-01", "2024-06-30", "qfq", False, False, 60, False
            )

        assert not df.empty, "应降级到 westock 并取到数据，而非硬失败"
        assert len(df) == 10
        # 关键断言：降级链确实走到了 westock（修复前 _load_adapter 根本不会被调用）
        called_backends = [c.args[0] for c in load_mock.call_args_list]
        assert "westock" in called_backends, f"应加载 westock 适配器，实际加载: {called_backends}"
        assert engine.backend == "westock"

    def test_cache_miss_skips_over_unavailable_source(self, tmp_path):
        """local 未命中 + westock 不可达 → 继续降级到 baostock（三级链全通）。"""
        engine_mod, local_cls = _load_engine_and_local()
        empty_cache = str(tmp_path / "empty_cache")

        # westock 抛 NetworkError（可降级类型），baostock 返回数据
        fake_westock = mock.MagicMock()
        fake_westock.get_daily.side_effect = engine_mod.NetworkError("westock", "模拟公网不可达")
        fake_baostock = mock.MagicMock()
        fake_baostock.get_daily.return_value = _make_daily_df(rows=8)

        engine = _build_engine(engine_mod, local_cls, ["local", "westock", "baostock"], empty_cache)

        def _fake_load(backend, **_kwargs):
            return {"westock": fake_westock, "baostock": fake_baostock}[backend]

        with mock.patch.object(engine_mod, "_load_adapter", side_effect=_fake_load):
            df = engine._try_fetch_with_fallback(
                ["600519.SH"], "2024-01-01", "2024-06-30", "qfq", False, False, 60, False
            )

        assert not df.empty, "westock 不可达后应继续降级到 baostock"
        assert len(df) == 8
        assert engine.backend == "baostock"

    def test_should_fallback_returns_true_for_cache_miss_error(self, tmp_path):
        """引擎 _should_fallback 对 local 缓存未命中异常必须返回 True（双重判定护栏）。

        覆盖引擎的两步判定：
          1) 类型是否在 FALLBACK_TRIGGERING_ERRORS 白名单
          2) 类型名是否在 DATA_FALLBACK_RULES["local"].trigger_errors 规则表内
        任一步失配都会导致「看似修好、实际仍不降级」，故此处直接断言引擎判定结果。
        """
        engine_mod, local_cls = _load_engine_and_local()
        adapter = local_cls(cache_dir=str(tmp_path / "empty_cache"))
        with pytest.raises(engine_mod.DataNotFoundError) as exc_info:
            adapter.get_daily(["600519.SH"], "2024-01-01", "2024-06-30")

        engine = _build_engine(engine_mod, local_cls, ["local", "westock"], str(tmp_path / "empty_cache"))
        assert engine._should_fallback("local", exc_info.value) is True, (
            f"{type(exc_info.value).__name__} 必须触发 local 源降级；"
            "若返回 False，检查 FALLBACK_TRIGGERING_ERRORS 白名单与 "
            'DATA_FALLBACK_RULES["local"].trigger_errors 是否同步'
        )

    def test_cache_hit_does_not_downgrade(self, tmp_path):
        """缓存命中时直接返回本地数据，不应触发任何降级（防过度修复）。"""
        engine_mod, local_cls = _load_engine_and_local()

        # 预置一份新鲜缓存（parquet + 含 fetch_ts 的 meta，确保未过 TTL）
        cache_dir = tmp_path / "seeded_cache"
        type_dir = cache_dir / "daily"
        type_dir.mkdir(parents=True, exist_ok=True)
        _make_daily_df(rows=7).to_parquet(type_dir / "600519.SH.parquet", index=False)
        (type_dir / "600519.SH.parquet.meta.json").write_text(json.dumps({"fetch_ts": time.time()}), encoding="utf-8")

        fake_westock = mock.MagicMock()
        fake_westock.get_daily.return_value = _make_daily_df(rows=99)

        engine = _build_engine(engine_mod, local_cls, ["local", "westock"], str(cache_dir))
        with mock.patch.object(engine_mod, "_load_adapter", return_value=fake_westock) as load_mock:
            df = engine._try_fetch_with_fallback(
                ["600519.SH"], "2024-01-01", "2024-06-30", "qfq", False, False, 60, False
            )

        assert len(df) == 7, "缓存命中应直接返回本地 7 行，不应联网取 99 行"
        assert load_mock.call_count == 0, "缓存命中时不应加载任何下游适配器"
        assert engine.backend == "local"


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short", "-rs"])
