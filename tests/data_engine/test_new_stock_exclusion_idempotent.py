"""新股剔除段 merge 幂等性回归钉（2026-10-09 外部用户实战反馈）。

缺陷现象
--------
外部用户真跑 jingni-trader 8 场景，场景 6/7/8 的 DATA 阶段崩溃：
`to_parquet` 抛 `Duplicate column names found`。

机制（data-engine/engine.py `fetch_and_clean` 新股剔除段）
--------------------------------------------------------
  1. 首轮清洗：`df.merge(stock_info[["_code_norm","list_date"]], on="_code_norm",
     suffixes=("", "_stock"))` 给 df 装上 `list_date`；随后算出 `listed_days`。
  2. 这一份**带 list_date 的 df 被写进本地缓存**。
  3. 下轮从缓存回读：df 已含 `list_date`（上一轮产出）+ `list_date_stock`
     （上一轮冲突侧改名列）。再跑同一段 merge：df 侧已占住 `list_date`，
     本轮股票列表的 list_date 被改名为 `list_date_stock` → 与残留列**撞名**
     → 重复列 → 新版 pandas 拒绝写 parquet。
  4. 更隐蔽的第二种后果：即便没撞名，`df["list_date"]` 取到的是**缓存里的旧值**
     而非本轮股票列表值，`listed_days` 随之算错 —— 新股剔除判据失效（静默错结果，
     比崩溃更危险）。

修复位置在 merge 源头（merge 前 drop 掉同名口径列），**不在** `to_parquet` 处去重。

本文件承重方式
--------------
调用**真实的** `fetch_and_clean`（只 mock 取数与股票列表两个 IO 边界），
断言输出无重复列、可落 parquet、且 `list_date` / `listed_days` 取到的是
**本轮股票列表的真实上市日**而非缓存残留值。

⚠️ 测试纪律：不得在本文件里复刻一遍「drop + merge」再断言（自引用假测试 ——
   那样被测代码回退时测试照样全绿）。期望值一律用**股票列表里的真实上市日**
   独立算出，与被测代码的实现路径零共享。
"""

from __future__ import annotations

import os
import sys
import importlib.util as ilu
from unittest import mock

import pytest
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_ENGINE_DIR = os.path.join(ROOT, "skills", "data-engine")
DATA_ENGINE_PATH = os.path.join(DATA_ENGINE_DIR, "engine.py")

# --- 场景常量 ---------------------------------------------------------------
START = "2024-06-03"
END = "2024-06-07"

OLD_CODE = "600519.SH"  # 老股：上市足够久，应保留
NEW_CODE = "301001.SZ"  # 新股：上市不足 min_listed_days，应被剔除

OLD_LIST_DATE = "2001-08-27"  # 老股真实上市日（股票列表权威值）
NEW_LIST_DATE = "2024-05-20"  # 新股真实上市日（距 START 约 14 天 < 60）

# 缓存残留的**污染值**：上一轮写进缓存的 list_date，与真实上市日相差十几年
STALE_LIST_DATE = "1990-01-01"
STALE_SUFFIX_DATE = "1991-02-03"  # 上一轮冲突侧改名列 list_date_stock 的残留值

MIN_LISTED_DAYS = 60


# ============================================================================
# 模块加载：显式加载 data-engine/engine.py（同 test_cache_writeback 范式）
# ============================================================================


@pytest.fixture(scope="module")
def data_engine_module():
    """进程内缓存已加载的 engine 模块（加载一次约 19s，4 条用例各加载一次会拖到 76s）。

    ⚠️ 缓存只在本进程内生效；变异验证（回退修复 → 重跑）是**新进程**，
    必定重新读磁盘源码，故缓存不影响变异承重。
    """
    return _load_data_engine_module()


def _load_data_engine_module():
    """加载 data-engine/engine.py 为独立模块名 data_engine_engine。

    必须先把 data-engine/scripts 注册为 sys.modules['scripts']，否则 engine.py 顶层
    `from scripts.config import ...` 会解析到主调度器的 scripts 包（缺字段 → ImportError）。
    每次调用都重新加载（不缓存），保证变异验证时能读到磁盘上的最新源码。
    """
    saved = {k: sys.modules.get(k) for k in list(sys.modules.keys()) if k == "scripts" or k.startswith("scripts.")}
    for key in list(sys.modules.keys()):
        if key == "scripts" or key.startswith("scripts."):
            sys.modules.pop(key, None)

    scripts_dir = os.path.join(DATA_ENGINE_DIR, "scripts")
    init_py = os.path.join(scripts_dir, "__init__.py")
    if os.path.exists(init_py):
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


# ============================================================================
# 测试数据构造
# ============================================================================


def _make_stock_info() -> pd.DataFrame:
    """股票列表（权威侧）：提供 code + 真实 list_date。"""
    return pd.DataFrame(
        {
            "code": [OLD_CODE, NEW_CODE],
            "list_date": [OLD_LIST_DATE, NEW_LIST_DATE],
        }
    )


def _make_base_df() -> pd.DataFrame:
    """日线骨架：两只股票 × 若干交易日，含清洗所需的 date/code/close/volume。"""
    dates = pd.to_datetime(pd.bdate_range(START, END))
    rows = []
    for code in (OLD_CODE, NEW_CODE):
        for d in dates:
            rows.append(
                {
                    "code": code,
                    "date": d,
                    "open": 10.0,
                    "high": 11.0,
                    "low": 9.0,
                    "close": 10.5,
                    "volume": 1_000_000,
                }
            )
    df = pd.DataFrame(rows)
    # 预先给出涨跌停/ST 列，使 fetch_and_clean 跳过 _mark_price_limits / _mark_st，
    # 把断言焦点完全收敛在「新股剔除段的 merge」上
    df["is_limit_up"] = False
    df["is_st"] = False
    return df


def _make_cached_df() -> pd.DataFrame:
    """模拟**缓存回读**的 df：已带上一轮留下的 list_date / list_date_stock 残留列，
    且 list_date 是过期的旧值（这正是缺陷触发形态）。"""
    df = _make_base_df()
    df["list_date"] = pd.Timestamp(STALE_LIST_DATE)
    df["list_date_stock"] = pd.Timestamp(STALE_SUFFIX_DATE)
    return df


def _make_engine(mod, cached_df: pd.DataFrame, stock_info: pd.DataFrame):
    """构造最小 DataEngine 实例：只替换两个 IO 边界，清洗逻辑走真实实现。"""
    engine = mod.DataEngine.__new__(mod.DataEngine)
    engine.logger = mod.logger
    engine.is_synthetic = False
    engine._try_fetch_with_fallback = lambda **kwargs: cached_df.copy()
    engine._get_stock_list = lambda: stock_info.copy()
    return engine


def _run_fetch_and_clean(engine):
    return engine.fetch_and_clean(
        symbols=[OLD_CODE, NEW_CODE],
        start_date=START,
        end_date=END,
        exclude_st=False,
        exclude_new=True,
        min_listed_days=MIN_LISTED_DAYS,
        fill_suspend=False,
    )


# ============================================================================
# 回归钉
# ============================================================================


@pytest.mark.skill_data_engine
@pytest.mark.unit
class TestNewStockExclusionMergeIdempotent:
    """缓存回读场景下的新股剔除段：不产生重复列，且语义不被残留值污染。"""

    def test_cached_df_with_residual_columns_yields_no_duplicate_columns(self, tmp_path, data_engine_module):
        """缓存回读的 df 已含 list_date / list_date_stock → 清洗结果不得出现重复列。"""
        mod = data_engine_module
        engine = _make_engine(mod, _make_cached_df(), _make_stock_info())

        out = _run_fetch_and_clean(engine)

        cols = list(out.columns)
        assert len(set(cols)) == len(cols), (
            f"清洗结果出现重复列：{cols}（残留的 list_date / list_date_stock 未被清掉，merge 又追加了一次同名列）"
        )
        assert "list_date_stock" not in cols or cols.count("list_date_stock") == 1

        # 端到端现象判据：用户侧崩溃点就是 to_parquet 拒绝重复列
        out.to_parquet(tmp_path / "cleaned.parquet")

    def test_list_date_uses_current_stock_list_not_cache_residue(self, data_engine_module):
        """list_date / listed_days 必须取本轮股票列表的真实上市日，而非缓存残留值。"""
        mod = data_engine_module
        engine = _make_engine(mod, _make_cached_df(), _make_stock_info())

        out = _run_fetch_and_clean(engine)

        # 新股已被剔除，只剩老股
        assert set(out["code"]) == {OLD_CODE}, (
            f"新股 {NEW_CODE} 未被剔除（list_date 若取到缓存残留值 {STALE_LIST_DATE}，"
            "listed_days 会虚高，剔除判据失效 —— 静默错结果）"
        )
        # list_date 语义正确：等于股票列表里的真实上市日
        assert set(out["list_date"].dropna().unique()) == {pd.Timestamp(OLD_LIST_DATE)}, (
            f"list_date 取到了错误来源：{set(out['list_date'].dropna().unique())}，"
            f"应为股票列表权威值 {OLD_LIST_DATE}（缓存残留值 {STALE_LIST_DATE} 不得生效）"
        )
        # listed_days 用真实上市日独立复算（不复用被测代码的表达式路径）
        expected = (out["date"] - pd.Timestamp(OLD_LIST_DATE)).dt.days
        assert out["listed_days"].tolist() == expected.tolist(), "listed_days 与真实上市日算出的天数不一致"
        # 且明显大于「缓存残留值」会算出的天数，防止两者恰好相等使断言退化
        stale_expected = (out["date"] - pd.Timestamp(STALE_LIST_DATE)).dt.days
        assert expected.tolist() != stale_expected.tolist(), (
            "测试数据失效：真实上市日与污染值算出的天数相同，断言无法区分来源"
        )

    def test_first_round_without_residual_columns_is_unaffected(self, tmp_path, data_engine_module):
        """阳性对照：df 不含残留列（首轮）时行为不变 —— 老股保留、新股剔除、可落盘。

        防止「为修重入而把正常路径改坏」（drop 了不该 drop 的列 / stock_info
        不可用时把 df 原有列删掉却补不回来）。
        """
        mod = data_engine_module
        engine = _make_engine(mod, _make_base_df(), _make_stock_info())

        out = _run_fetch_and_clean(engine)

        assert set(out["code"]) == {OLD_CODE}, "首轮（无残留列）新股剔除行为不得被修复改变"
        assert set(out["list_date"].dropna().unique()) == {pd.Timestamp(OLD_LIST_DATE)}
        cols = list(out.columns)
        assert len(set(cols)) == len(cols)
        out.to_parquet(tmp_path / "cleaned.parquet")

    def test_repeated_runs_are_idempotent(self, tmp_path, data_engine_module):
        """同一份「已被清洗过的 df」再次喂回清洗（等价于多轮缓存回读），结果一致。

        判据按**列集合**而非列顺序：drop+merge 会把 list_date 追加到末尾，列顺序
        在重入时天然漂移；顺序非语义（parquet 按列名读写），真正的契约是
        「列名不重复 + 语义值不漂移」。
        """
        mod = data_engine_module
        stock_info = _make_stock_info()

        first = _run_fetch_and_clean(_make_engine(mod, _make_base_df(), stock_info))
        # 第二轮：把第一轮的输出（已带 list_date / listed_days）当成缓存回读喂回去
        second = _run_fetch_and_clean(_make_engine(mod, first.copy(), stock_info))
        third = _run_fetch_and_clean(_make_engine(mod, second.copy(), stock_info))

        for label, frame in (("第二轮", second), ("第三轮", third)):
            cols = list(frame.columns)
            assert len(set(cols)) == len(cols), f"{label}出现重复列：{cols}"
            assert set(cols) == set(first.columns), (
                f"{label}列集与第一轮不一致 —— 重入不幂等：{sorted(set(cols) ^ set(first.columns))}"
            )

        assert second["list_date"].tolist() == first["list_date"].tolist(), "第二轮 list_date 语义漂移"
        assert third["listed_days"].tolist() == first["listed_days"].tolist(), "多轮回读后 listed_days 发生漂移"
        third.to_parquet(tmp_path / "cleaned.parquet")
