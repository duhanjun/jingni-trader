"""调用侧分批拉取日线测试（2026-10-15 P1-3 前置实施，CEO 批准）。

缺陷背景：
    westock 适配器对单次 >WESTOCK_BATCH_SIZE（默认 20）只硬失败
    （InvalidParameterError，适配器内无分片），而调用侧
    `_try_fetch_with_fallback` 历史上整池下发 `provider.get_daily`——
    于是 >20 只的场景（指数成分股展开 300 只、大池 >500 只、全市场
    8995 只）在 westock 主源下必然触发该防御、整源失败。修复：调用侧
    按 ≤WESTOCK_BATCH_SIZE 分片顺序拉取、合并结果（`_get_daily_in_batches`）。
    适配器的 >20 硬失败是正确边界，不拆；分批只做调用侧。

覆盖（对应派单要求的四个场景 + 两个补充）：
    1. 恰好 20 只（=上限）→ 不分片，单次调用带全部 symbols；
    2. 21 只 → 分 2 片（20+1）；
    3. 41 只 → 分 3 片（20+20+1，末片 1 只）；
    4. 分片中途失败的整体语义：该源整批失败走降级链、下一源重拿全量、
       **无分片级部分成功**（batch-1 成果被丢弃，如实声明不新造容错）；
    5. 补充：批量大小常量可被 monkeypatch（env 口径的运行期等价物）；
    6. 补充：全部分片返回空 → 空 DataFrame（与未分批时空返回语义一致）。

环境解耦：不联网——engine.py 独立模块加载 + `DataEngine.__new__` 旁路构造
+ 假 provider（记录调用、按配置抛错），与 test_local_cache_miss_fallback.py
同模式（该文件证明了 scripts 包同批注册与 __new__ 旁路构造的可行性）。
"""

from __future__ import annotations

import importlib.util as ilu
import os
import sys
from unittest import mock

import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_ENGINE_DIR = os.path.join(ROOT, "skills", "data-engine")
SCRIPTS_DIR = os.path.join(DATA_ENGINE_DIR, "scripts")

# 重量级第三方依赖：未安装时以 MagicMock 占位（本测试不真实调用它们）
_MOCK_MODULES = (
    "tushare",
    "baostock",
    "akshare",
    "xtquant",
    "gm",
    "pytdx",
    "wind",
    "ifind",
    "talib",
    "pandas_ta",
)

# engine.py 的独立模块名（避免污染顶层 engine 槽位：该槽位属于主调度器 MasterEngine；
# 亦不复用 test_local_cache_miss_fallback 的模块名，防两文件互相覆盖加载态）
_ENGINE_MOD_NAME = "data_engine_batched_probe"


def _load_engine_mod():
    """单次注册 data-engine scripts 包后加载 engine.py 为独立模块。"""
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

    engine_py = os.path.join(DATA_ENGINE_DIR, "engine.py")
    spec = ilu.spec_from_file_location(_ENGINE_MOD_NAME, engine_py)
    engine_mod = ilu.module_from_spec(spec)
    sys.modules[_ENGINE_MOD_NAME] = engine_mod
    spec.loader.exec_module(engine_mod)
    sys.modules.pop("engine", None)
    return engine_mod


def _make_daily_df(code: str, rows: int = 2) -> pd.DataFrame:
    """构造最小日线 DataFrame（每只标的 rows 行，便于按行数判读来源）。"""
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


def _sym(i: int) -> str:
    """生成第 i 只标的的合法代码（600000.SH 起递增）。"""
    return f"{600000 + i}.SH"


class _FakeProvider:
    """假适配器：记录每次 get_daily 的 symbols；第 fail_on_call 次调用抛错。

    rows_per_symbol 控制每只标的返回行数——不同源给不同值时，可按总行数
    判读结果究竟来自哪个源（分批失败语义测试的关键判据）。
    """

    def __init__(self, rows_per_symbol: int = 2, fail_on_call: int | None = None, exc=None):
        self.calls: list[list[str]] = []
        self.rows_per_symbol = rows_per_symbol
        self.fail_on_call = fail_on_call
        self.exc = exc

    def get_daily(self, symbols, start_date, end_date, adjust="qfq"):
        self.calls.append(list(symbols))
        if self.fail_on_call is not None and len(self.calls) == self.fail_on_call:
            raise self.exc
        frames = [_make_daily_df(code=s, rows=self.rows_per_symbol) for s in symbols]
        return pd.concat(frames, ignore_index=True)


class _EmptyProvider:
    """全部返回空 DataFrame 的假适配器。"""

    def __init__(self):
        self.calls: list[list[str]] = []

    def get_daily(self, symbols, start_date, end_date, adjust="qfq"):
        self.calls.append(list(symbols))
        return pd.DataFrame()


def _bare_engine(engine_mod):
    """旁路构造 DataEngine 实例（helper 单测只需模块级常量与 logger）。"""
    engine = engine_mod.DataEngine.__new__(engine_mod.DataEngine)
    engine.is_synthetic = False
    return engine


def _engine_with_chain(engine_mod, providers: dict):
    """旁路构造带降级链的引擎：data_sources=providers 键序，provider=首源。

    `_load_adapter` 被打桩按 backend 名返回对应假适配器——复刻
    test_local_cache_miss_fallback 的降级链测试模式。
    """
    engine = engine_mod.DataEngine.__new__(engine_mod.DataEngine)
    engine.data_sources = list(providers.keys())
    engine.backend = engine.data_sources[0]
    engine.provider = providers[engine.backend]
    engine.is_synthetic = False
    engine.web_search_fn = None
    engine._fake_providers = providers
    return engine


def _patch_load_adapter(engine_mod, engine):
    """把 engine_mod._load_adapter 打桩为按 backend 返回 engine._fake_providers。"""

    def _fake_load(backend, **_kwargs):
        return engine._fake_providers[backend]

    return mock.patch.object(engine_mod, "_load_adapter", side_effect=_fake_load)


@pytest.mark.skill_data_engine
@pytest.mark.unit
class TestBatchedDailyFetch:
    """_get_daily_in_batches 分片行为（派单场景 1-3 + 补充 5/6）。"""

    def test_exactly_batch_size_single_call(self):
        """恰好 20 只（=上限）→ 不分片：单次调用且带全部 symbols。"""
        engine_mod = _load_engine_mod()
        provider = _FakeProvider()
        symbols = [_sym(i) for i in range(engine_mod.WESTOCK_BATCH_SIZE)]

        df = _bare_engine(engine_mod)._get_daily_in_batches(provider, symbols, "2024-01-01", "2024-06-30", "qfq")

        assert len(provider.calls) == 1, f"恰好上限应单次调用，实际 {len(provider.calls)} 次"
        assert provider.calls[0] == symbols
        assert len(df) == engine_mod.WESTOCK_BATCH_SIZE * 2

    def test_21_symbols_two_chunks(self):
        """21 只 → 分 2 片（20+1），顺序调用。"""
        engine_mod = _load_engine_mod()
        provider = _FakeProvider()
        symbols = [_sym(i) for i in range(21)]

        _bare_engine(engine_mod)._get_daily_in_batches(provider, symbols, "2024-01-01", "2024-06-30", "qfq")

        assert [len(c) for c in provider.calls] == [20, 1]
        assert provider.calls[0] == symbols[:20]
        assert provider.calls[1] == symbols[20:]

    def test_41_symbols_three_chunks(self):
        """41 只 → 分 3 片（20+20+1，末片 1 只）。"""
        engine_mod = _load_engine_mod()
        provider = _FakeProvider()
        symbols = [_sym(i) for i in range(41)]

        _bare_engine(engine_mod)._get_daily_in_batches(provider, symbols, "2024-01-01", "2024-06-30", "qfq")

        assert [len(c) for c in provider.calls] == [20, 20, 1]

    def test_merged_result_contains_all_symbols(self):
        """21 只合并后 21 只标的全部在结果里（分片不丢标的）。"""
        engine_mod = _load_engine_mod()
        provider = _FakeProvider()
        symbols = [_sym(i) for i in range(21)]

        df = _bare_engine(engine_mod)._get_daily_in_batches(provider, symbols, "2024-01-01", "2024-06-30", "qfq")

        assert set(df["code"].unique()) == set(symbols)

    def test_batch_size_constant_overridable(self, monkeypatch):
        """批量上限为模块级常量 → monkeypatch 生效（env WESTOCK_MAX_BATCH 的运行期等价物）。"""
        engine_mod = _load_engine_mod()
        monkeypatch.setattr(engine_mod, "WESTOCK_BATCH_SIZE", 5)
        provider = _FakeProvider()
        symbols = [_sym(i) for i in range(7)]

        _bare_engine(engine_mod)._get_daily_in_batches(provider, symbols, "2024-01-01", "2024-06-30", "qfq")

        assert [len(c) for c in provider.calls] == [5, 2]

    def test_all_chunks_empty_returns_empty(self):
        """全部分片返回空 → 空 DataFrame（与未分批时单次空返回语义一致）。"""
        engine_mod = _load_engine_mod()
        provider = _EmptyProvider()
        symbols = [_sym(i) for i in range(21)]

        df = _bare_engine(engine_mod)._get_daily_in_batches(provider, symbols, "2024-01-01", "2024-06-30", "qfz")

        assert df.empty
        assert len(provider.calls) == 2  # 仍然分片调用（空是源级语义，不是调用侧短路）


@pytest.mark.skill_data_engine
@pytest.mark.unit
class TestMidBatchFailureSemantics:
    """分片中途失败的整体语义（派单场景 4：整批失败、无分片级部分成功）。"""

    def test_mid_batch_failure_falls_back_and_next_source_gets_full_list(self):
        """westock 第 2 片抛 NetworkError → 降级 baostock；baostock 拿**全量** 21 只重拉。

        关键判据（无部分成功语义）：batch-1 已成功的 20 只成果被丢弃，
        最终结果全部来自 baostock（按每源行数判读：westock 2 行/只 vs baostock 3 行/只）。
        """
        engine_mod = _load_engine_mod()
        westock = _FakeProvider(rows_per_symbol=2, fail_on_call=2, exc=engine_mod.NetworkError("westock", "boom"))
        baostock = _FakeProvider(rows_per_symbol=3)
        symbols = [_sym(i) for i in range(21)]

        engine = _engine_with_chain(engine_mod, {"westock": westock, "baostock": baostock})
        with _patch_load_adapter(engine_mod, engine):
            df = engine._try_fetch_with_fallback(symbols, "2024-01-01", "2024-06-30", "qfq", False, False, 60, False)

        # westock 被分片调用 2 次（第 2 次抛错），baostock 自行分批且覆盖全量
        assert [len(c) for c in westock.calls] == [20, 1]
        assert [len(c) for c in baostock.calls] == [20, 1], "降级后的源同样按上限分批拉取"
        baostock_all = [s for call in baostock.calls for s in call]
        assert baostock_all == symbols, "降级后的源必须拿全量重拉，而非续传剩余分片"
        # 结果全部来自 baostock：21 只 × 3 行；若混入 westock 的 batch-1 成果则行数更多
        assert len(df) == 21 * 3
        assert set(df["code"].unique()) == set(symbols)

    def test_mid_batch_failure_chain_exhausted_raises_no_partial(self):
        """单源链第 2 片失败且禁合成兜底 → RuntimeError；batch-1 成果不充当部分成功。

        P0-3 契约冲突化解（REQ-2026-1017）后本测试钉的双重语义：
          1. 行为契约不变：响亮 RuntimeError，绝不把 batch-1 成果当成功返回，
             也不静默降级为空 DataFrame（有数据在手时伪装零数据更危险）；
          2. 留痕语义更新（解耦「留痕」与「成功」）：已成功片经
             _record_partial_return 记录事实（engine.py _get_daily_in_batches
             中途失败先留痕再 re-raise），供兜底分支区分「有部分成果被丢弃」
             与「真零数据」。留痕 ≠ 部分成功——返回值仍是异常。
        """
        engine_mod = _load_engine_mod()
        westock = _FakeProvider(rows_per_symbol=2, fail_on_call=2, exc=engine_mod.NetworkError("westock", "boom"))
        symbols = [_sym(i) for i in range(21)]

        engine = _engine_with_chain(engine_mod, {"westock": westock})
        with _patch_load_adapter(engine_mod, engine), mock.patch.object(engine_mod, "ALLOW_SYNTHETIC_FALLBACK", False):
            with pytest.raises(RuntimeError, match="所有数据源都失败"):
                engine._try_fetch_with_fallback(symbols, "2024-01-01", "2024-06-30", "qfq", False, False, 60, False)

        # 两片都被尝试过（第 2 片抛错）
        assert [len(c) for c in westock.calls] == [20, 1]
        # 留痕 = 事实记录（batch-1 的 20 只到手过、缺 1 只），非部分成功——
        # 兜底分支正是据此选择 RuntimeError（fail-closed）而非空 DF 降级
        lpr = getattr(engine, "last_partial_return", None)
        assert lpr is not None, "分批中途失败必须留痕已成功片（P0-3 契约化解的判据信号）"
        assert lpr["returned"] == 20 and lpr["requested"] == 21
        assert len(lpr["missing"]) == 1
