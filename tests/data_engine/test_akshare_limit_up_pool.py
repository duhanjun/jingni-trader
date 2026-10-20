"""涨停池 data_type（market_limit_up_pool）落地护栏（离线，不联网）。

背景（REQ-CITONG-RESUME 第二批迁移，2026-09-02）：
    LittleStar 打板语境需要「连板高度 + 封单强度 + 炸板率」，此前 data-engine 无结构化
    涨停池通道。本轮走 **akshare**（东财 zt_pool 五池）——它是 IC-031 默认免费链
    已内置档位（requirements.txt:11），**零新依赖**；web_search 仅可用于非结构化的
    「涨停复盘」，拿它补结构化涨停池与 IC-031 冲突。

新增一个 data_type 需要同时改六处，漏任何一处都表现为「已注册但取不到数」的静默死代码：
    ① data_types.DATA_TYPES 注册
    ② config._CACHE_TTL_SECONDS 显式登记（盘中实时快照 60s）
    ③ config.GLOBAL_CACHE_TYPES（五池均为全市场截面，无 symbol 维度）
    ④ akshare_adapter.SUPPORTED_DATA_TYPES + get_limit_up_pool（唯一真实取数源）
    ⑤ local_adapter.SUPPORTED_DATA_TYPES + get_limit_up_pool（local 是默认链首源，
       不登记则写回的缓存永远读不到）
    ⑥ engine._build_kwargs_for_type 分支 + DEFAULT_SUPPLEMENTARY_TYPES 接线

两个实测工程陷阱（2026-09-02 实测，本文件逐条落为用例）：
    陷阱 1 未来日期返回**实时池**而非空：date=20260903/20260905/20261001/20270101
          均返回 52 条（= 当日实时池）→ 适配器自校验 trade_date <= today。
    陷阱 2 非交易日/休市日返回空 DataFrame **且无列**：len=0、columns=[]，
          此时取列抛 KeyError（不在降级白名单内 → 既不降级也不给可读错误）
          → 必须先判 empty 并转 DataNotFoundError。

设计：
    - 全部离线、不联网；akshare 接口一律 monkeypatch（用 2026-09-02 实测抓到的真实列名）。
    - ⚠️ 模块加载必须在**测试函数体内**进行：tests/conftest.py 的 function 级 autouse
      `_isolate_scripts_module` 会在每个用例开始前把 sys.modules['scripts'] 归位到主
      scripts 包，module 级 fixture 里注册的会被冲掉（同 test_westock_seven_types_wiring.py）。
"""

from __future__ import annotations

import datetime as _dtlib  # 别名 _dtlib：与 data_types 模块别名 _dt 区分，避免遮蔽
import importlib
import importlib.util as ilu
import os
import sys

import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_ENGINE_DIR = os.path.join(ROOT, "skills", "data-engine")
SCRIPTS_DIR = os.path.join(DATA_ENGINE_DIR, "scripts")

DATA_TYPE = "market_limit_up_pool"

# ── 2026-09-02 实测抓到的**真实列名**（未改名，禁止臆造）─────────────
# 涨停池：序号/代码/名称/涨跌幅/最新价/成交额/流通市值/总市值/换手率/封板资金/
#         首次封板时间/最后封板时间/炸板次数/涨停统计/连板数/所属行业
ZT_COLS = [
    "序号",
    "代码",
    "名称",
    "涨跌幅",
    "最新价",
    "成交额",
    "流通市值",
    "总市值",
    "换手率",
    "封板资金",
    "首次封板时间",
    "最后封板时间",
    "炸板次数",
    "涨停统计",
    "连板数",
    "所属行业",
]
PREVIOUS_COLS = [
    "序号",
    "代码",
    "名称",
    "涨跌幅",
    "最新价",
    "涨停价",
    "成交额",
    "流通市值",
    "总市值",
    "换手率",
    "涨速",
    "振幅",
    "昨日封板时间",
    "昨日连板数",
    "涨停统计",
    "所属行业",
]
STRONG_COLS = [
    "序号",
    "代码",
    "名称",
    "涨跌幅",
    "最新价",
    "涨停价",
    "成交额",
    "流通市值",
    "总市值",
    "换手率",
    "涨速",
    "是否新高",
    "量比",
    "涨停统计",
    "入选理由",
    "所属行业",
]
ZABANG_COLS = [
    "序号",
    "代码",
    "名称",
    "涨跌幅",
    "最新价",
    "涨停价",
    "成交额",
    "流通市值",
    "总市值",
    "换手率",
    "涨速",
    "首次封板时间",
    "炸板次数",
    "涨停统计",
    "振幅",
    "所属行业",
]
DIETING_COLS = [
    "序号",
    "代码",
    "名称",
    "涨跌幅",
    "最新价",
    "成交额",
    "流通市值",
    "总市值",
    "动态市盈率",
    "换手率",
    "封单资金",
    "最后封板时间",
    "板上成交额",
    "连续跌停",
    "开板次数",
    "所属行业",
]


def _register_scripts():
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
    """注册包并加载 errors/config/data_types + akshare/local 两个适配器。"""
    _register_scripts()
    errors = _load("scripts.errors", "errors.py")
    cfg = _load("scripts.config", "config.py")
    dt = _load("scripts.data_types", "data_types.py")
    _load("scripts.base.base_data_provider", "base/base_data_provider.py")
    ak = _load("scripts.adapters.akshare_adapter", "adapters/akshare_adapter.py")
    local = _load("scripts.adapters.local_adapter", "adapters/local_adapter.py")
    return errors, cfg, dt, ak, local


def _load_engine():
    _register_scripts()
    _load("scripts.errors", "errors.py")
    _load("scripts.config", "config.py")
    _load("scripts.data_types", "data_types.py")
    _load("scripts.base.base_data_provider", "base/base_data_provider.py")
    return _load("scripts.engine", "", os.path.join(DATA_ENGINE_DIR, "engine.py"))


# ── mock 数据构造 ─────────────────────────────────────────────────
def _zt_frame(rows):
    return pd.DataFrame(rows, columns=ZT_COLS)


def _fake_pools(n_zt=2, n_zbgc=1, n_dtgc=1):
    """按真实列名构造五池返回；返回 dict: 接口名 → DataFrame。"""
    zt_rows = []
    for i in range(n_zt):
        zt_rows.append(
            [
                i + 1,
                f"00000{i}",
                f"涨停{i}",
                9.97,
                10.0,
                100_000_000,
                5_000_000_000,
                6_000_000_000,
                2.5,
                50_000_000,
                "092500",
                "093000",
                0,
                "3/3",
                3,
                "化学原料",
            ]
        )
    prev_rows = [
        [
            1,
            "100001",
            "昨涨1",
            5.0,
            11.0,
            11.5,
            200_000_000,
            3_000_000_000,
            4_000_000_000,
            3.1,
            0.5,
            8.8,
            "093000",
            2,
            "4/3",
            "影视院线",
        ]
    ]
    strong_rows = [
        [
            1,
            "200001",
            "强势1",
            8.0,
            20.0,
            22.0,
            300_000_000,
            7_000_000_000,
            8_000_000_000,
            5.0,
            1.2,
            "是",
            2.5,
            "9/5",
            "放量上涨",
            "IT服务Ⅱ",
        ]
    ]
    zbgc_rows = []
    for i in range(n_zbgc):
        zbgc_rows.append(
            [
                i + 1,
                f"30000{i}",
                f"炸板{i}",
                7.0,
                12.0,
                12.5,
                150_000_000,
                2_000_000_000,
                3_000_000_000,
                6.0,
                0.8,
                "094500",
                2,
                "1/1",
                9.9,
                "汽车零部",
            ]
        )
    dtgc_rows = []
    for i in range(n_dtgc):
        dtgc_rows.append(
            [
                i + 1,
                f"60000{i}",
                f"跌停{i}",
                -10.0,
                9.0,
                80_000_000,
                1_000_000_000,
                2_000_000_000,
                15.0,
                1.1,
                20_000_000,
                "140000",
                5_000_000,
                1,
                3,
                "一般零售",
            ]
        )
    return {
        "stock_zt_pool_em": pd.DataFrame(zt_rows, columns=ZT_COLS),
        "stock_zt_pool_previous_em": pd.DataFrame(prev_rows, columns=PREVIOUS_COLS),
        "stock_zt_pool_strong_em": pd.DataFrame(strong_rows, columns=STRONG_COLS),
        "stock_zt_pool_zbgc_em": pd.DataFrame(zbgc_rows, columns=ZABANG_COLS),
        "stock_zt_pool_dtgc_em": pd.DataFrame(dtgc_rows, columns=DIETING_COLS),
    }


def _patch_pools(monkeypatch, mod, pools=None, raises=None):
    """把五个接口替换为固定返回。raises: {接口名: Exception} 用于模拟单池失败。"""
    pools = pools if pools is not None else _fake_pools()
    raises = raises or {}
    calls = []

    def _make(name):
        def _fake(date=None, **kwargs):
            calls.append((name, date))
            if name in raises:
                raise raises[name]
            return pools[name]

        return _fake

    for name in pools:
        monkeypatch.setattr(mod.ak, name, _make(name), raising=False)
    return calls


# ── ① 字段归一化 + 派生字段（真实列名口径）──────────────────────────
@pytest.mark.skill_data_engine
@pytest.mark.unit
def test_fields_normalized_and_derived(monkeypatch):
    errors, _cfg, _dt, ak_mod, _local = _load_bundle()
    adapter = ak_mod.AkshareAdapter()
    today = _dtlib.datetime.now().strftime("%Y%m%d")
    _patch_pools(monkeypatch, ak_mod, _fake_pools(n_zt=2, n_zbgc=1, n_dtgc=1))

    df = adapter.get_limit_up_pool(trade_date=today)
    assert not df.empty

    # 池分布：涨停 2 / 昨日涨停 1 / 强势 1 / 炸板 1 / 跌停 1
    by_pool = df.groupby("pool").size().to_dict()
    assert by_pool == {"limit_up": 2, "previous": 1, "strong": 1, "zabang": 1, "dieting": 1}

    # 契约列齐备
    for col in ak_mod.ZT_OUTPUT_COLUMNS:
        assert col in df.columns, f"缺契约列 {col}"

    zt = df[df["pool"] == "limit_up"].iloc[0]
    # 字段名必须是实测真实名（封板资金，不是封单金额/封成比）
    assert zt["seal_funds"] == 50_000_000
    assert zt["continuous_boards"] == 3  # 连板数
    assert zt["zt_stats"] == "3/3"  # 涨停统计
    assert zt["break_count"] == 0  # 炸板次数
    assert zt["first_seal_time"] == "092500"  # 首次封板时间
    assert zt["last_seal_time"] == "093000"  # 最后封板时间
    assert zt["industry"] == "化学原料"  # 所属行业

    # 派生：封成比 = 封板资金 / 成交额 = 5e7 / 1e8 = 0.5
    assert abs(zt["seal_amount_ratio"] - 0.5) < 1e-9
    # 封单占流通市值 = 5e7 / 5e9 = 0.01
    assert abs(zt["seal_circ_mv_ratio"] - 0.01) < 1e-12
    # 封单量 = 5e7 / 10.0 = 5e6
    assert abs(zt["seal_volume"] - 5_000_000) < 1e-6
    # 涨停统计 "N/M" 拆分
    assert (zt["stats_days"], zt["stats_boards"]) == (3.0, 3.0)

    # 市场级口径：炸板率 = 炸板 1 /(涨停 2 + 炸板 1)
    assert df["stat_zt_count"].iloc[0] == 2
    assert df["stat_zbgc_count"].iloc[0] == 1
    assert df["stat_dtgc_count"].iloc[0] == 1
    assert abs(float(df["stat_break_rate"].iloc[0]) - 1 / 3) < 1e-9
    assert df["partial"].iloc[0] is False or not bool(df["partial"].iloc[0])


# ── ② 陷阱 1：未来日期拦截（且不得发起任何调用）──────────────────────
@pytest.mark.skill_data_engine
@pytest.mark.unit
@pytest.mark.parametrize("bad_date", ["20991231", "20270101"])
def test_future_date_rejected_without_calling_upstream(monkeypatch, bad_date):
    errors, _cfg, _dt, ak_mod, _local = _load_bundle()
    adapter = ak_mod.AkshareAdapter()

    def _boom(**kwargs):
        raise AssertionError("未来日期不得发起任何上游调用（上游会回吐实时池）")

    for name in _fake_pools():
        monkeypatch.setattr(ak_mod.ak, name, _boom, raising=False)

    with pytest.raises(errors.InvalidParameterError) as ei:
        adapter.get_limit_up_pool(trade_date=bad_date)
    # 错误信息必须点明「上游对未来日期返回实时池」，便于排障
    assert "实时池" in str(ei.value)


# ── ③ 陷阱 2：非交易日空 DataFrame（无列）→ DataNotFoundError，不是 KeyError ──
@pytest.mark.skill_data_engine
@pytest.mark.unit
@pytest.mark.parametrize("holiday", ["20260101", "20260830"])
def test_non_trading_day_raises_data_not_found(monkeypatch, holiday):
    errors, _cfg, _dt, ak_mod, _local = _load_bundle()
    adapter = ak_mod.AkshareAdapter()
    # 实测：非交易日返回 DataFrame(len=0, columns=[])，取列即 KeyError
    empty_no_cols = {name: pd.DataFrame() for name in _fake_pools()}
    _patch_pools(monkeypatch, ak_mod, empty_no_cols)

    try:
        adapter.get_limit_up_pool(trade_date=holiday)
        pytest.fail(f"{holiday} 应抛 DataNotFoundError（五池皆空）")
    except KeyError as e:  # 陷阱 2 复现即失败
        pytest.fail(f"{holiday} 抛了 KeyError（不会触发降级链）: {e}")
    except errors.DataNotFoundError as e:
        assert holiday in str(e)


# ── ④ 部分池失败：炸板率必须 NA，绝不能是 0 ──────────────────────────
@pytest.mark.skill_data_engine
@pytest.mark.unit
def test_partial_failure_market_stats_are_na_not_zero(monkeypatch):
    _errors, _cfg, _dt, ak_mod, _local = _load_bundle()
    adapter = ak_mod.AkshareAdapter()
    today = _dtlib.datetime.now().strftime("%Y%m%d")
    # 实测（2026-09-02）：超出 30 交易日窗口时 炸板/跌停池抛 ValueError
    # 「炸板股池只能获取最近 30 个交易日的数据」
    _patch_pools(
        monkeypatch,
        ak_mod,
        raises={
            "stock_zt_pool_zbgc_em": ValueError("炸板股池只能获取最近 30 个交易日的数据"),
            "stock_zt_pool_dtgc_em": ValueError("跌停股池只能获取最近 30 个交易日的数据"),
        },
    )
    df = adapter.get_limit_up_pool(trade_date=today)

    assert bool(df["partial"].iloc[0]) is True, "部分池失败时 partial 必须为 True"
    assert pd.isna(df["stat_zbgc_count"].iloc[0]), "炸板池缺失时计数必须是 NA"
    assert pd.isna(df["stat_dtgc_count"].iloc[0])
    assert pd.isna(df["stat_break_rate"].iloc[0]), "炸板率缺失必须 NA —— 填 0 会把「无数据」伪装成「无炸板」"
    # 涨停池仍在，行数不为 0
    assert (df["pool"] == "limit_up").sum() == 2


# ── ⑤ 全池网络失败 → NetworkError（在 akshare 降级白名单内）──────────
@pytest.mark.skill_data_engine
@pytest.mark.unit
def test_all_pools_network_error_raises_network_error(monkeypatch):
    errors, _cfg, _dt, ak_mod, _local = _load_bundle()
    adapter = ak_mod.AkshareAdapter()
    today = _dtlib.datetime.now().strftime("%Y%m%d")
    _patch_pools(
        monkeypatch,
        ak_mod,
        raises={n: ConnectionError("Remote end closed connection without response") for n in _fake_pools()},
    )
    with pytest.raises(errors.NetworkError):
        adapter.get_limit_up_pool(trade_date=today)


# ── ⑥ 派生除法边界：成交额 0 / NaN 不得产生 inf ──────────────────────
@pytest.mark.skill_data_engine
@pytest.mark.unit
def test_derived_division_never_produces_inf(monkeypatch):
    _errors, _cfg, _dt, ak_mod, _local = _load_bundle()
    adapter = ak_mod.AkshareAdapter()
    today = _dtlib.datetime.now().strftime("%Y%m%d")
    pools = _fake_pools(n_zt=2)
    zt = pools["stock_zt_pool_em"].copy()
    zt.loc[0, "成交额"] = 0  # 分母为 0
    zt.loc[1, "流通市值"] = 0
    pools["stock_zt_pool_em"] = zt
    _patch_pools(monkeypatch, ak_mod, pools)

    df = adapter.get_limit_up_pool(trade_date=today)
    sub = df[df["pool"] == "limit_up"]
    assert len(sub) == 2
    for col in ("seal_amount_ratio", "seal_circ_mv_ratio", "seal_volume"):
        vals = pd.to_numeric(sub[col], errors="coerce").tolist()
        assert all(pd.isna(v) or abs(v) != float("inf") for v in vals), f"{col} 出现 inf: {vals}"


# ── ⑦ 日期格式兼容：YYYYMMDD / YYYY-MM-DD / date ────────────────────
@pytest.mark.skill_data_engine
@pytest.mark.unit
@pytest.mark.parametrize("fmt", ["ymd", "dash", "dateobj"])
def test_trade_date_format_variants(monkeypatch, fmt):
    _errors, _cfg, _dt, ak_mod, _local = _load_bundle()
    adapter = ak_mod.AkshareAdapter()
    today = _dtlib.datetime.now()
    if fmt == "ymd":
        arg = today.strftime("%Y%m%d")
    elif fmt == "dash":
        arg = today.strftime("%Y-%m-%d")
    else:
        arg = today.date()
    calls = _patch_pools(monkeypatch, ak_mod)
    df = adapter.get_limit_up_pool(trade_date=arg)
    assert not df.empty
    # 上游必须收到归一化后的 YYYYMMDD
    assert {d for _n, d in calls} == {today.strftime("%Y%m%d")}
    assert set(df["trade_date"]) == {today.strftime("%Y%m%d")}


@pytest.mark.skill_data_engine
@pytest.mark.unit
def test_invalid_date_format_rejected(monkeypatch):
    errors, _cfg, _dt, ak_mod, _local = _load_bundle()
    adapter = ak_mod.AkshareAdapter()
    _patch_pools(monkeypatch, ak_mod)
    with pytest.raises(errors.InvalidParameterError):
        adapter.get_limit_up_pool(trade_date="not-a-date")


# ── ⑧ 六处接线护栏（注册 ≠ 接线）────────────────────────────────────
@pytest.mark.skill_data_engine
@pytest.mark.unit
def test_six_wiring_points():
    _errors, cfg, dt, ak_mod, local = _load_bundle()

    # ① 注册表
    meta = dt.DATA_TYPES.get(DATA_TYPE)
    assert meta is not None, "DATA_TYPES 未注册 market_limit_up_pool"
    assert meta.method_name == "get_limit_up_pool"
    assert meta.artifact_key == "MARKET_LIMIT_UP_POOL"
    assert meta.allow_synthetic is False, "涨停池绝不允许合成兜底"
    assert meta.required is False, "缺项应告警跳过，不阻断管线"

    # ② TTL（盘中实时快照，与 market_realtime 同口径 60s）
    ttl = cfg._CACHE_TTL_SECONDS.get(DATA_TYPE)
    assert ttl is not None, "未显式登记 TTL 会落默认 1d（盘中数据读到隔夜）"
    assert ttl == 60

    # ③ 全局缓存（五池无 symbol 维度）
    assert DATA_TYPE in cfg.GLOBAL_CACHE_TYPES, (
        "未登记 GLOBAL_CACHE_TYPES → write_cache 按股票池写 N 份全市场数据，且 local 永远 Miss"
    )

    # ④⑤ 适配器声明 + 方法可解析
    for cls in (ak_mod.AkshareAdapter, local.LocalAdapter):
        assert DATA_TYPE in cls.SUPPORTED_DATA_TYPES, f"{cls.__name__}.SUPPORTED_DATA_TYPES 缺 {DATA_TYPE}"
        assert callable(getattr(cls, meta.method_name, None)), f"{cls.__name__} 未实现 {meta.method_name}"

    # ⑥ engine 传参分支 + supplementary 接线
    engine_mod = _load_engine()
    engine = engine_mod.DataEngine.__new__(engine_mod.DataEngine)
    kw = engine._build_kwargs_for_type(DATA_TYPE, ["600519.SH"], "2026-08-01", "2026-09-02", "")
    assert kw.get("trade_date") == "2026-09-02", f"涨停池必须按**截止日**取数，实际: {kw}"
    assert DATA_TYPE in list(engine_mod.DEFAULT_SUPPLEMENTARY_TYPES), "只注册不接线 = 交付死代码"
    # 旧四项不得被顶掉（回归护栏）
    for key in ("financial", "capital_flow", "dragon_tiger", "shareholder"):
        assert key in list(engine_mod.DEFAULT_SUPPLEMENTARY_TYPES)


# ── ⑨ local 缓存往返（首源命中即不联网）───────────────────────────────
@pytest.mark.skill_data_engine
@pytest.mark.unit
def test_local_cache_roundtrip(tmp_path):
    errors, cfg, _dt, _ak, local_mod = _load_bundle()
    cache_dir = tmp_path / "data_cache"
    type_dir = cache_dir / DATA_TYPE
    type_dir.mkdir(parents=True)
    df_src = pd.DataFrame(
        {
            "trade_date": ["20260902", "20260902"],
            "pool": ["limit_up", "zabang"],
            "code": ["000001", "300001"],
            "seal_funds": [1.0, 2.0],
            "stat_break_rate": [0.5, 0.5],
        }
    )
    p = type_dir / "all.parquet"
    df_src.to_parquet(p, index=False)
    cfg.write_cache_meta(str(p))  # 写入 fetch_ts=now，保证在 TTL(60s) 内新鲜

    adapter = local_mod.LocalAdapter(cache_dir=str(cache_dir))
    assert adapter.supports(DATA_TYPE)
    got = adapter.get_limit_up_pool()
    assert len(got) == 2
    assert set(got["pool"]) == {"limit_up", "zabang"}

    # 未命中（其它 data_type 目录为空）→ 必须抛可降级的 DataNotFoundError，而非 FileNotFoundError
    empty_adapter = local_mod.LocalAdapter(cache_dir=str(tmp_path / "empty_cache"))
    with pytest.raises(errors.DataNotFoundError):
        empty_adapter.get_limit_up_pool()


# ── ⑩ 降级链集成：不支持的源跳过 → akshare 取数 → 失败不硬断 ──────────
@pytest.mark.skill_data_engine
@pytest.mark.unit
def test_fallback_chain_routes_to_akshare(monkeypatch):
    """local/westock/baostock/websearch 不支持该类型 → 全部跳过，由 akshare 交付。"""
    _errors, _cfg, _dt, _ak, _local = _load_bundle()
    engine_mod = _load_engine()

    class _FakeAdapter:
        def __init__(self, name, supported, result=None, exc=None):
            self.name = name
            self._supported = supported
            self._result = result
            self._exc = exc
            self.calls = []

        def supports(self, data_type):
            return data_type in self._supported

        def fetch(self, data_type, **kwargs):
            self.calls.append((data_type, kwargs))
            if self._exc is not None:
                raise self._exc
            return self._result

    fakes = {
        "local": _FakeAdapter("local", set()),
        "westock": _FakeAdapter("westock", set()),
        "baostock": _FakeAdapter("baostock", set()),
        "akshare": _FakeAdapter(
            "akshare",
            {DATA_TYPE},
            result=pd.DataFrame({"trade_date": ["20260902"], "pool": ["limit_up"], "code": ["000001"]}),
        ),
        "websearch": _FakeAdapter("websearch", set()),
    }
    monkeypatch.setattr(engine_mod, "_load_adapter", lambda backend, **kw: fakes[backend])

    engine = engine_mod.DataEngine.__new__(engine_mod.DataEngine)
    engine.data_sources = ["local", "westock", "baostock", "akshare", "websearch"]
    df, backend = engine.fetch_by_type(DATA_TYPE, symbols=["600519.SH"], start_date="2026-08-01", end_date="2026-09-02")
    assert backend == "akshare"
    assert len(df) == 1
    # 关键：engine 必须把**截止日**传进适配器（否则回测 8 月却取 9 月的池）
    assert fakes["akshare"].calls[0][1].get("trade_date") == "2026-09-02"
    # 不支持的源一个都不该被调用
    for name in ("local", "westock", "baostock", "websearch"):
        assert fakes[name].calls == [], f"{name} 不支持该类型，却被调用了"


@pytest.mark.skill_data_engine
@pytest.mark.unit
def test_fallback_chain_akshare_failure_is_not_fatal(monkeypatch):
    """akshare 全池失败 → 降级链走完返回空（非必需项跳过），且不硬断主管线。

    ⚠️ 诚实说明（2026-09-02 实测）：DATA_FALLBACK_RULES 里 akshare 的 downgrade_to
    是 websearch，但 websearch_adapter.SUPPORTED_DATA_TYPES 只有 {daily, financial}，
    **不支持结构化涨停池** → 该兜底档位对本项目为空转。真正的兜底在 agent/IR 层：
    涨停复盘（非结构化文本，IC-031 允许），不在 data-engine 层伪造结构化数据
    （合成/伪造会被 R2 verify_source_consistency 拦，且语义上更危险）。
    """
    errors, _cfg, _dt, _ak, _local = _load_bundle()
    engine_mod = _load_engine()

    class _FakeAdapter:
        def __init__(self, supported, exc=None):
            self._supported = supported
            self._exc = exc

        def supports(self, data_type):
            return data_type in self._supported

        def fetch(self, data_type, **kwargs):
            if self._exc is not None:
                raise self._exc
            return pd.DataFrame()

    fakes = {
        "akshare": _FakeAdapter({DATA_TYPE}, exc=errors.NetworkError("akshare", "上游不可达")),
        "websearch": _FakeAdapter(set()),
    }
    monkeypatch.setattr(engine_mod, "_load_adapter", lambda backend, **kw: fakes[backend])

    engine = engine_mod.DataEngine.__new__(engine_mod.DataEngine)
    engine.data_sources = ["akshare", "websearch"]
    df, backend = engine.fetch_by_type(DATA_TYPE, symbols=["600519.SH"], start_date="2026-08-01", end_date="2026-09-02")
    assert df.empty and backend == "", "全链失败应返回空（非 required → 管线跳过），不得抛硬错"
    # 合成兜底必须关闭（allow_synthetic=False），否则会落假数据
    importlib.import_module("scripts.data_types")
    from scripts.data_types import DATA_TYPES as _DT

    assert _DT[DATA_TYPE].allow_synthetic is False
