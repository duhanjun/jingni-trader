"""data-engine L3 集成测试: 实际生效数据源真实连通性测试。

测试 data-engine 接入的真实数据源（westock 腾讯公网直连 / local 本地缓存）
是否能正常实例化、拉取真实日线行情、返回符合标准 schema 的 DataFrame。

设计:
- 每个数据源独立 skip/pass/fail
- tencent 需网络；不可达时 pytest.skip
- 测试股票: 600519.SH（贵州茅台），日期范围: 动态计算最近 90 天到昨天

注：baostock/akshare/tushare/xtquant/gm/tdxquant/wind/ifind/neodata/websearch 等
外部/付费/平台绑定源已在私有化裁剪中物理移除（见 REQ-2026-08-11 / REQ-2026-08-14），
其适配器文件已删除，故本测试不再覆盖；相关意图识别别名仅在顶层 engine.py 保留。
"""

from __future__ import annotations

import os
import sys
import importlib
import importlib.util as ilu
from datetime import datetime, timedelta
from unittest import mock

import pytest
import pandas as pd


# ============================================================================
# 路径常量
# ============================================================================

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_ENGINE_DIR = os.path.join(ROOT, "skills", "data-engine")
SCRIPTS_DIR = os.path.join(DATA_ENGINE_DIR, "scripts")


# ============================================================================
# 动态测试参数
# ============================================================================

TODAY = datetime.now()
END_DATE = (TODAY - timedelta(days=1)).strftime("%Y-%m-%d")
START_DATE = (TODAY - timedelta(days=90)).strftime("%Y-%m-%d")
TEST_SYMBOL = "600519.SH"


# ============================================================================
# 模块加载工具
# ============================================================================


def _load_adapter_module(adapter_name: str, extra_mocks: dict = None):
    """加载 data-engine/scripts/adapters/{adapter_name}_adapter.py 模块。"""
    for key in list(sys.modules.keys()):
        if key == "scripts" or key.startswith("scripts."):
            sys.modules.pop(key, None)

    init_py = os.path.join(SCRIPTS_DIR, "__init__.py")
    spec = ilu.spec_from_file_location(
        "scripts",
        init_py,
        submodule_search_locations=[SCRIPTS_DIR],
    )
    pkg = ilu.module_from_spec(spec)
    sys.modules["scripts"] = pkg
    spec.loader.exec_module(pkg)

    for _m in ("tushare", "baostock", "akshare", "xtquant", "gm", "pytdx"):
        if _m not in sys.modules:
            try:
                __import__(_m)
            except ImportError:
                sys.modules[_m] = mock.MagicMock()

    if extra_mocks:
        for mod_name, mock_obj in extra_mocks.items():
            sys.modules[mod_name] = mock_obj

    adapter_path = os.path.join(SCRIPTS_DIR, "adapters", f"{adapter_name}_adapter.py")
    full_mod_name = f"scripts.adapters.{adapter_name}_adapter"
    spec = ilu.spec_from_file_location(full_mod_name, adapter_path)
    mod = ilu.module_from_spec(spec)
    sys.modules[full_mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _load_errors_module():
    """加载 data-engine/scripts/errors.py 模块。"""
    for key in list(sys.modules.keys()):
        if key == "scripts" or key.startswith("scripts."):
            sys.modules.pop(key, None)
    init_py = os.path.join(SCRIPTS_DIR, "__init__.py")
    spec = ilu.spec_from_file_location("scripts", init_py, submodule_search_locations=[SCRIPTS_DIR])
    pkg = ilu.module_from_spec(spec)
    sys.modules["scripts"] = pkg
    spec.loader.exec_module(pkg)
    errors_path = os.path.join(SCRIPTS_DIR, "errors.py")
    spec = ilu.spec_from_file_location("scripts.errors", errors_path)
    mod = ilu.module_from_spec(spec)
    sys.modules["scripts.errors"] = mod
    spec.loader.exec_module(mod)
    return mod


# ============================================================================
# Schema 校验工具
# ============================================================================

DAILY_REQUIRED_COLS = {"code", "date", "open", "high", "low", "close", "volume"}


def _validate_daily_schema(df: pd.DataFrame, symbol: str):
    """校验 get_daily 返回的 DataFrame schema。"""
    assert df is not None, "get_daily 返回 None"
    assert not df.empty, "get_daily 返回空 DataFrame"

    missing = DAILY_REQUIRED_COLS - set(df.columns)
    assert not missing, f"缺少必需列: {missing}, 实际列: {list(df.columns)}"
    assert (df["code"] == symbol).all(), f"code 列值不一致,期望 {symbol}"
    assert pd.api.types.is_datetime64_any_dtype(df["date"]), f"date 列非 datetime 类型: {df['date'].dtype}"

    for col in ["close", "volume"]:
        if col in df.columns:
            assert not df[col].isna().all(), f"{col} 列全为 NaN"

    valid = df.dropna(subset=["high", "low", "close"])
    if not valid.empty:
        assert (valid["high"] >= valid["low"]).all(), "存在 high < low 的行"


# ============================================================================
# 1. westock 测试（免费公网源，腾讯公网直连 + westockdata 补充层）
# ============================================================================


@pytest.mark.skill_data_engine
@pytest.mark.integration
@pytest.mark.requires_network
class TestWestockLive:
    """腾讯公网行情数据源连通性测试（零鉴权直连，westock 适配器）。"""

    def test_adapter_instantiate(self):
        mod = _load_adapter_module("westock")
        adapter = mod.WestockAdapter()
        assert adapter is not None

    def test_get_daily_returns_valid_data(self):
        mod = _load_adapter_module("westock")
        adapter = mod.WestockAdapter()
        try:
            df = adapter.get_daily([TEST_SYMBOL], START_DATE, END_DATE, adjust="qfq")
            _validate_daily_schema(df, TEST_SYMBOL)
            assert len(df) > 0
        except Exception as e:
            err_msg = str(e)
            if any(kw in err_msg for kw in ["不可达", "网络", "无数据", "无覆盖", "K线为空"]):
                pytest.skip(f"腾讯公网受限/无数据: {err_msg}")
            raise

    def test_get_financial_live_contract(self):
        """westock finance 活测：断言适配器契约，不断言上游有无数据。

        2026-10-11 改口径（原名 test_get_financial_raises_data_not_found）：
        适配器自 westock-data-skillhub@1.0.5 起已支持 finance 三大报表
        （见 westock_adapter.get_financial docstring 契约段），上游同一查询
        实测会**间歇性**返回真实 sections / null——活测把「上游此刻有无数据」
        当断言必然间歇红。只承认两种合法结局，其余一律判适配器缺陷：
          1) 上游无数据 → DataNotFoundError（触发降级链）
          2) 上游有数据 → 非空 DataFrame 且标准列（code/report_date）在位
        """
        mod = _load_adapter_module("westock")
        adapter = mod.WestockAdapter()
        try:
            df = adapter.get_financial([TEST_SYMBOL], "20240930", [])
        except mod.DataNotFoundError:
            return  # 结局 1：上游无数据 → 降级契约达成
        except Exception as e:
            err_msg = str(e)
            if any(kw in err_msg for kw in ["不可达", "网络", "超时", "失败", "无数据", "受限"]):
                pytest.skip(f"westock 上游受限: {err_msg}")
            raise AssertionError(f"get_financial 抛出契约外异常: {type(e).__name__}: {err_msg}") from e
        # 结局 2：上游有数据 → 标准列契约
        assert isinstance(df, pd.DataFrame), f"get_financial 应返回 DataFrame，实得 {type(df)}"
        assert len(df) > 0, "get_financial 返回空 DataFrame"
        for col in ("code", "report_date"):
            assert col in df.columns, f"标准列缺失: {col}，实际列: {list(df.columns)}"


# ============================================================================
# 2. local 测试（本地缓存回退）
# ============================================================================


@pytest.mark.skill_data_engine
@pytest.mark.integration
class TestLocalLive:
    """本地缓存数据源连通性测试（纯本地 IO，不联网）。"""

    def test_adapter_instantiate(self):
        mod = _load_adapter_module("local")
        adapter = mod.LocalAdapter()
        assert adapter is not None

    def test_get_daily_empty_cache_raises(self):
        """本地缓存为空时 get_daily 抛 DataNotFoundError（OPEN-2026-0828-05）。

        原实现抛裸 FileNotFoundError，不在 errors.FALLBACK_TRIGGERING_ERRORS 白名单内，
        引擎 _should_fallback 判定「不切换」后直接 raise，导致默认链首源 local 一旦
        缓存未命中即硬失败、永不降级到 westock/baostock。现统一改抛 DataNotFoundError：
        语义更准（缓存无数据是「数据未找到」而非「文件不存在」），且已在降级白名单内。
        """
        mod = _load_adapter_module("local")
        adapter = mod.LocalAdapter(cache_dir=os.path.join(SCRIPTS_DIR, "_empty_cache_probe"))
        with pytest.raises(mod.DataNotFoundError):
            adapter.get_daily([TEST_SYMBOL], START_DATE, END_DATE)

    def test_get_daily_cache_miss_error_is_fallback_triggering(self):
        """缓存未命中所抛异常必须属于 FALLBACK_TRIGGERING_ERRORS（OPEN-2026-0828-05 回归护栏）。

        只断言「异常类型正确」不足以防回归：若有人日后把异常改回 FileNotFoundError
        却忘了同步 config.DATA_FALLBACK_RULES["local"].trigger_errors，引擎
        _should_fallback 第 2 步仍会挡下降级。故此处直接断言引擎判定函数返回 True。
        """
        mod = _load_adapter_module("local")
        adapter = mod.LocalAdapter(cache_dir=os.path.join(SCRIPTS_DIR, "_empty_cache_probe"))
        with pytest.raises(mod.DataNotFoundError) as exc_info:
            adapter.get_daily([TEST_SYMBOL], START_DATE, END_DATE)

        # ⚠️ 必须用与 adapter 同一次 scripts 包注册下的 errors 模块：
        # 若重新注册 scripts 包再加载 errors.py，二者持有的 DataNotFoundError 会是
        # 两个不同的类对象，isinstance 恒为 False，断言将失去意义（伪阴性）。
        errors_mod = importlib.import_module("scripts.errors")
        assert isinstance(exc_info.value, errors_mod.FALLBACK_TRIGGERING_ERRORS), (
            f"缓存未命中异常 {type(exc_info.value).__name__} 必须触发降级，"
            f"当前白名单: {[c.__name__ for c in errors_mod.FALLBACK_TRIGGERING_ERRORS]}"
        )

        # 规则表二次核对：引擎 _should_fallback 第 2 步按本表 trigger_errors 比对类型名
        config_path = os.path.join(SCRIPTS_DIR, "config.py")
        with open(config_path, encoding="utf-8") as f:
            config_src = f.read()
        assert '"trigger_errors": "DataNotFoundError"' in config_src, (
            'DATA_FALLBACK_RULES["local"].trigger_errors 须为 DataNotFoundError，否则引擎第 2 步规则核对会挡下降级'
        )

    def test_get_financial_empty_cache_raises_data_not_found(self):
        """财务数据缓存未命中同样抛 DataNotFoundError（与 get_daily 口径一致）。"""
        mod = _load_adapter_module("local")
        adapter = mod.LocalAdapter(cache_dir=os.path.join(SCRIPTS_DIR, "_empty_cache_probe"))
        with pytest.raises(mod.DataNotFoundError):
            adapter.get_financial([TEST_SYMBOL])


# ============================================================================
# 3. 汇总测试
# ============================================================================


@pytest.mark.skill_data_engine
@pytest.mark.integration
class TestDataSourcesSummary:
    """汇总所有数据源可用性状态。"""

    def test_summary_report(self):
        sources = [
            ("westock", "腾讯公网直连（免费零鉴权，westock 适配器）", "需网络"),
            ("local", "本地 Parquet 缓存（回退）", "需预置缓存"),
        ]

        print("\n" + "=" * 90)
        print("数据源可用性汇总（私有化裁剪版）")
        print("=" * 90)
        print(f"{'数据源':<16} {'说明':<28} {'前置条件'}")
        print("-" * 90)
        for name, desc, hint in sources:
            print(f"{name:<16} {desc:<28} {hint}")
        print("=" * 90)
        assert True


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short", "-rs"])
