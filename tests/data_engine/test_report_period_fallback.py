"""报告期缺失回退 + 取数失败留痕测试（P0-2 / P1 / P2，2026-10-16）。

背景（用户反馈报告 REQ-2026-1015，20261015 部署端实测）
-----------------------------------------------------
意图含基本面但未显式指定报告期时 ``ctx.metadata["report_date"]`` 为 None/空：

- **旧行为**：financial 回落 ``start_date``（意图层默认 today-5y）→ 拉到
  5 年前陈旧报告期；shareholder 得空串；直接 ``get_financial(None)`` 更在
  ``baostock_adapter.py`` 抛 AttributeError（该守卫另见
  test_baostock_adapter.py 的 TestGetFinancialEmptyReportDateGuard）。
- **修复（P0-2）**：``run(ctx)`` 回退到 ``_latest_report_period(end_date)``
  （最近已完结季度末）——2026-10-16 → 20260930。
- **P1**：取数失败原因写入 ``ctx.metadata["data_fetch_warnings"]`` 与返回
  metadata（结果 JSON 透出），不再只进 logger。
- **P2**：financial 的 industry 列恒空时以同通道标注（源未提供，非漏填）。

隔离说明
--------
沿用 test_run_contract.py 的模块加载器（data-engine/engine.py 独立加载 +
scripts 包归位）；``DataEngine`` 整体 mock。⚠️ ``_maybe_incremental`` 必须
显式设 ``return_value=(None, False)``：MagicMock 默认返回不可解包对象，
异常会被 run() 内补充取数循环的 ``except`` 吞掉 → 接线断言**假绿**
（该 except 吞掉一切，实测确认）。
"""

from __future__ import annotations

import importlib.util as ilu
import os
import sys
import types
from unittest import mock

import pandas as pd
import pytest


ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_ENGINE_DIR = os.path.join(ROOT, "skills", "data-engine")
DATA_ENGINE_PATH = os.path.join(DATA_ENGINE_DIR, "engine.py")
SCRIPTS_DIR = os.path.join(DATA_ENGINE_DIR, "scripts")


def _load_data_engine_module():
    """显式加载 data-engine/engine.py 为独立模块（与 test_run_contract 同款）。

    scripts 包注册为 data-engine/scripts，mock 重量级第三方依赖。
    """
    saved = {k: sys.modules.get(k) for k in list(sys.modules.keys()) if k == "scripts" or k.startswith("scripts.")}
    for key in list(sys.modules.keys()):
        if key == "scripts" or key.startswith("scripts."):
            sys.modules.pop(key, None)

    init_py = os.path.join(SCRIPTS_DIR, "__init__.py")
    if os.path.exists(init_py):
        spec = ilu.spec_from_file_location("scripts", init_py, submodule_search_locations=[SCRIPTS_DIR])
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


def _daily_df() -> pd.DataFrame:
    """最小日线数据（run(ctx) 主产物；A4/R3 校验按真实 parquet 回读）。"""
    dates = pd.bdate_range("2026-09-01", periods=20)
    rows = []
    for code in ["600000.SH"]:
        for i, d in enumerate(dates):
            rows.append(
                {
                    "code": code,
                    "date": d,
                    "open": 10.0 + i * 0.01,
                    "high": 10.2 + i * 0.01,
                    "low": 9.8 + i * 0.01,
                    "close": 10.0 + i * 0.01,
                    "volume": 1_000_000 + i,
                }
            )
    return pd.DataFrame(rows)


def _financial_df(industry: str = "银行") -> pd.DataFrame:
    """最小财务数据（PIT 所需 disclosure_date <= asof=20261016）。"""
    return pd.DataFrame(
        {
            "code": ["600000.SH"],
            "report_date": ["20260930"],
            "disclosure_date": ["20260930"],
            "roe": [0.0815],
            "pe_ttm": [5.08],
            "pb": [0.50],
            "industry": [industry],
            "name": ["浦发银行"],
        }
    )


def _make_ctx(end_date: str = "2026-10-16", report_date=None):
    from scripts.context import Context

    ctx = Context(
        task_id="probe-fallback",
        stock_pool=["600000.SH"],
        start_date="2021-10-16",
        end_date=end_date,
    )
    if report_date is not None:
        ctx.metadata["report_date"] = report_date
    return ctx


@pytest.fixture
def supp_env(tmp_path, monkeypatch):
    """隔离运行态目录 + 只跑 financial 补充类型。"""
    monkeypatch.setenv("QUANT_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("QUANT_WORK_DIR", str(tmp_path))
    monkeypatch.setenv("DATA_ENGINE_SUPPLEMENTARY_TYPES", "financial")
    return tmp_path


def _mock_engine_instance(financial_df: pd.DataFrame | None, captured: dict):
    """构造 DataEngine mock 实例；financial_df=None 表示返回空表。"""
    inst = mock.MagicMock()
    inst.backend = "mock"
    inst.is_synthetic = False
    inst.data_sources = ["mock"]
    inst.fetch_and_clean.return_value = _daily_df()
    # ⚠️ 必须显式：(None, False)——否则 MagicMock 解包异常被 except 吞掉、假绿
    inst._maybe_incremental.return_value = (None, False)
    inst.save_data = lambda df, path: df.to_parquet(path, index=False)
    inst.write_cache = lambda *a, **k: None
    # P1/P2 留痕用真实 list（MagicMock 属性非 list，会被 isinstance 守卫跳过）
    inst.data_fetch_warnings = []

    def _capture_fetch(data_type, **kwargs):
        captured[data_type] = kwargs
        df = financial_df if financial_df is not None else pd.DataFrame()
        return df, "mock"

    inst.fetch_by_type.side_effect = _capture_fetch
    return inst


# ---------------------------------------------------------------------------
# 1) _latest_report_period 纯函数（P0-2 核心语义）
# ---------------------------------------------------------------------------


class TestLatestReportPeriod:
    @pytest.mark.parametrize(
        ("end_date", "expected"),
        [
            # 季度末当日算已完结
            ("2026-03-31", "20260331"),
            ("2026-06-30", "20260630"),
            ("2026-09-30", "20260930"),
            ("2026-12-31", "20261231"),
            # 季度内日期 → 上一已完结季度末
            ("2026-01-05", "20251231"),
            ("2026-04-01", "20260331"),
            ("2026-07-01", "20260630"),
            ("2026-10-16", "20260930"),
            # 无横线形态容忍
            ("20261016", "20260930"),
            ("20260101", "20251231"),
            # 空/非法 → ""（不猜日期，交上游兜底）
            ("", ""),
            (None, ""),
            ("garbage", ""),
            ("2026-13-01", ""),
            ("2026-10", ""),
            ("2026-10-1", ""),
        ],
    )
    def test_quarter_mapping(self, end_date, expected):
        mod = _load_data_engine_module()
        assert mod._latest_report_period(end_date) == expected

    def test_not_direct_end_date_fallback(self):
        """语义锚点：10-16 不得直接回落 '20261016'（Q4 未完结，baostock 查不到）。"""
        mod = _load_data_engine_module()
        got = mod._latest_report_period("2026-10-16")
        assert got == "20260930"
        assert got != "20261016"


# ---------------------------------------------------------------------------
# 2) run(ctx) 接线（P0-2）
# ---------------------------------------------------------------------------


class TestReportDateFallbackWiring:
    def test_missing_report_date_falls_back_to_quarter_end(self, supp_env):
        """metadata 无 report_date → financial 收到 end_date 所在已完结季度末。"""
        mod = _load_data_engine_module()
        captured: dict = {}
        inst = _mock_engine_instance(_financial_df(), captured)
        ctx = _make_ctx(end_date="2026-10-16")

        with mock.patch.object(mod, "DataEngine", return_value=inst):
            result = mod.run(ctx)

        assert result["success"] is True, f"run 失败: {result}"
        assert captured["financial"]["report_date"] == "20260930"

    def test_explicit_report_date_preserved(self, supp_env):
        """显式 report_date 原值透传，不被回退覆盖。"""
        mod = _load_data_engine_module()
        captured: dict = {}
        inst = _mock_engine_instance(_financial_df(), captured)
        ctx = _make_ctx(end_date="2026-10-16", report_date="20240630")

        with mock.patch.object(mod, "DataEngine", return_value=inst):
            result = mod.run(ctx)

        assert result["success"] is True
        assert captured["financial"]["report_date"] == "20240630"

    def test_empty_end_date_keeps_legacy_empty(self, supp_env):
        """end_date 也为空 → 回退得 ''，维持旧兜底语义（不猜日期、不崩）。"""
        mod = _load_data_engine_module()
        captured: dict = {}
        inst = _mock_engine_instance(_financial_df(), captured)
        ctx = _make_ctx(end_date="", report_date=None)

        with mock.patch.object(mod, "DataEngine", return_value=inst):
            result = mod.run(ctx)

        assert result["success"] is True
        assert captured["financial"]["report_date"] == ""


# ---------------------------------------------------------------------------
# 3) P1 取数失败留痕（fetch_by_type 记录 + fetch_financial except + run 出口 drain）
# ---------------------------------------------------------------------------


class _StubAdapterRaises:
    """supports=True 但 fetch 抛异常的适配器桩。"""

    def supports(self, data_type):
        return True

    def fetch(self, data_type, **kwargs):
        raise RuntimeError("模拟单源故障")


class TestFetchByTypeWarningRecording:
    def _bare_engine(self, mod):
        """最小 self 桩：只带 fetch_by_type 实际消费的属性/方法。"""
        obj = types.SimpleNamespace(
            data_sources=["local"],
            data_fetch_warnings=[],
            _websearch_extra_kwargs=lambda backend: {},
            _generate_synthetic_data=lambda *a, **k: pd.DataFrame(),
        )
        # _build_kwargs_for_type / _record_fetch_warning 不消费 self 之外的
        # 隐式状态（只用模块级常量/自身属性）——绑定真实方法，让被测路径
        # 覆盖真实代码（而非整体桩掉）
        obj._build_kwargs_for_type = types.MethodType(mod.DataEngine._build_kwargs_for_type, obj)
        obj._record_fetch_warning = types.MethodType(mod.DataEngine._record_fetch_warning, obj)
        return obj

    def test_single_backend_failure_recorded(self, monkeypatch):
        """单源异常 → {'stage': 'fetch'} 留痕 + 全链失败汇总。"""
        mod = _load_data_engine_module()
        monkeypatch.setattr(mod, "_load_adapter", lambda *a, **k: _StubAdapterRaises())
        obj = self._bare_engine(mod)

        df, backend = mod.DataEngine.fetch_by_type(
            obj, "financial", ["600000.SH"], "2026-01-01", "2026-10-16", "20260930"
        )

        assert df.empty and backend == ""
        stages = [w.get("stage") for w in obj.data_fetch_warnings]
        assert "fetch" in stages, "单源失败必须留痕"
        assert "all_sources_failed" in stages, "全链失败必须汇总留痕"
        fetch_w = next(w for w in obj.data_fetch_warnings if w.get("stage") == "fetch")
        assert fetch_w["data_type"] == "financial"
        assert "模拟单源故障" in fetch_w["error"]

    def test_adapter_load_failure_recorded_as_summary_only(self, monkeypatch):
        """适配器加载失败（无 fetch 调用）→ 仅全链汇总留痕，不伪造单源 error。"""
        mod = _load_data_engine_module()

        def _boom(*a, **k):
            raise ImportError("适配器不存在")

        monkeypatch.setattr(mod, "_load_adapter", _boom)
        obj = self._bare_engine(mod)

        mod.DataEngine.fetch_by_type(obj, "shareholder", ["600000.SH"], "2026-01-01", "2026-10-16", "20260930")

        stages = [w.get("stage") for w in obj.data_fetch_warnings]
        assert "fetch" not in stages, "加载失败不是 fetch 失败，不得伪造单源 error"
        assert stages == ["all_sources_failed"]

    def test_fetch_financial_except_records_reason(self):
        """fetch_financial 的 except 段（CEO 指定位置）写入失败原因。"""
        mod = _load_data_engine_module()

        def _boom(symbols, report_date, fields):
            raise ValueError("模拟财务拉取崩溃")

        obj = types.SimpleNamespace(
            data_fetch_warnings=[],
            _FINANCIAL_STANDARD_COLS=["code", "report_date"],
            # 桩设在实例属性上（未绑定调用，无 self）——class 级 patch 对
            # SimpleNamespace 桩不生效，实例属性才随 self 查找命中
            _try_fetch_financial_with_fallback=_boom,
        )
        # 留痕走真实方法（构造后绑定到 obj：本桩绕过 __init__，
        # 正好覆盖 _record_fetch_warning 的容错装载路径）
        obj._record_fetch_warning = types.MethodType(mod.DataEngine._record_fetch_warning, obj)
        df = mod.DataEngine.fetch_financial(obj, ["600000.SH"], "20260930", None)

        assert df.empty and list(df.columns) == ["code", "report_date"]
        assert len(obj.data_fetch_warnings) == 1
        w = obj.data_fetch_warnings[0]
        assert w["data_type"] == "financial" and w["stage"] == "fetch_financial"
        assert "模拟财务拉取崩溃" in w["error"]

    def test_run_drains_warnings_into_ctx_metadata(self, supp_env):
        """run(ctx) 出口把留痕汇入 ctx.metadata + 返回 metadata（结果 JSON 透出）。"""
        mod = _load_data_engine_module()
        captured: dict = {}
        inst = _mock_engine_instance(_financial_df(), captured)
        # 预置留痕（模拟 fetch_by_type 已记录）
        inst.data_fetch_warnings = [
            {"data_type": "financial", "stage": "all_sources_failed", "tried": ["local"], "errors": {"local": "x"}}
        ]
        ctx = _make_ctx()

        with mock.patch.object(mod, "DataEngine", return_value=inst):
            result = mod.run(ctx)

        ctx_w = ctx.metadata.get("data_fetch_warnings")
        md_w = result["metadata"].get("data_fetch_warnings")
        assert ctx_w and ctx_w[0]["stage"] == "all_sources_failed", "必须汇入 ctx.metadata"
        assert md_w == ctx_w, "返回 metadata 与 ctx.metadata 同源"


# ---------------------------------------------------------------------------
# 4) P2 行业列空值标注
# ---------------------------------------------------------------------------


class TestIndustryFieldAnnotation:
    def test_empty_industry_annotated_in_warnings(self, supp_env):
        """industry 全空 → data_fetch_warnings 出现 field_annotation 条目。"""
        mod = _load_data_engine_module()
        captured: dict = {}
        inst = _mock_engine_instance(_financial_df(industry=""), captured)
        ctx = _make_ctx()

        with mock.patch.object(mod, "DataEngine", return_value=inst):
            result = mod.run(ctx)

        warnings = ctx.metadata.get("data_fetch_warnings", [])
        ann = [w for w in warnings if w.get("stage") == "field_annotation" and w.get("field") == "industry"]
        assert ann, "industry 恒空必须留痕标注"
        assert "源未提供" in ann[0]["error"]

    def test_industry_present_no_annotation(self, supp_env):
        """阴性对照：industry 有值 → 不出现标注（零误报）。"""
        mod = _load_data_engine_module()
        captured: dict = {}
        inst = _mock_engine_instance(_financial_df(industry="银行"), captured)
        ctx = _make_ctx()

        with mock.patch.object(mod, "DataEngine", return_value=inst):
            result = mod.run(ctx)

        warnings = ctx.metadata.get("data_fetch_warnings", [])
        assert not [w for w in warnings if w.get("field") == "industry"], "有值不得误标"
