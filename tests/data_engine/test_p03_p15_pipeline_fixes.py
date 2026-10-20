"""P0-3 / P1-5（REQ-2026-1017 开发者反馈）：管线层修复钉死。

P0-3：非交易日 / 受限网络下增量拉取失败时，不再硬抛异常（退出码 3），
      而是回退到本地最近可得交易日数据 + 记录 no_trading_data 告警。
P1-5：REPORT.metadata 的 num_assets / weight_sum 从 PORTFOLIO 阶段产物回填，
      不再因 portfolio_metadata 键缺失而恒为 0。

本文件为**单元级**验证：用最小桩对象驱动真实方法，不触网、不写真实 workspace。
"""

from __future__ import annotations

import importlib.util as ilu
import json
import os
import sys
from types import SimpleNamespace

import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_ENGINE_DIR = os.path.join(ROOT, "skills", "data-engine")
DATA_ENGINE_PATH = os.path.join(DATA_ENGINE_DIR, "engine.py")
REPORTS_ENGINE_PATH = os.path.join(ROOT, "skills", "reports-engine", "engine.py")


class _EngineIsolation:
    """scripts 包隔离 + 引擎装载（同 test_shared_result_isolation.py 模式）。"""

    def __init__(self, engine_dir: str, tag: str, engine_path: str, mock_modules=()):
        self._engine_dir = engine_dir
        self._tag = tag
        self._engine_path = engine_path
        self._mock_modules = tuple(mock_modules)
        self._saved = {}
        self.mod = None

    def __enter__(self):
        keys = [k for k in sys.modules if k == "scripts" or k.startswith("scripts.")]
        self._saved = {k: sys.modules[k] for k in keys}
        for k in keys:
            sys.modules.pop(k, None)
        scripts_dir = os.path.join(self._engine_dir, "scripts")
        init_py = os.path.join(scripts_dir, "__init__.py")
        if os.path.exists(init_py):
            spec = ilu.spec_from_file_location("scripts", init_py, submodule_search_locations=[scripts_dir])
            pkg = ilu.module_from_spec(spec)
            sys.modules["scripts"] = pkg
            spec.loader.exec_module(pkg)
        for m in self._mock_modules:
            if m not in sys.modules:
                sys.modules[m] = __import__("unittest").mock.MagicMock()
        spec = ilu.spec_from_file_location(self._tag, self._engine_path)
        self.mod = ilu.module_from_spec(spec)
        sys.modules[self._tag] = self.mod
        spec.loader.exec_module(self.mod)
        return self.mod

    def __exit__(self, *exc):
        keys = [k for k in sys.modules if k == "scripts" or k.startswith("scripts.")]
        for k in keys:
            sys.modules.pop(k, None)
        for k, v in self._saved.items():
            if v is not None:
                sys.modules[k] = v
        return False


def _load_reports_engine_module():
    """复用 tests/reports_engine/test_attribution_report.py 的既有加载器。"""
    _re_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "reports_engine")
    if _re_dir not in sys.path:
        sys.path.insert(0, _re_dir)
    from test_attribution_report import _load_reports_engine_module as _l  # noqa: E402

    return _l()


def _load_reports_engine_and_context_helper():
    """(reports_engine 模块, Context 类)——复用 skip 可达性测试文件的加载器。"""
    _re_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "reports_engine")
    if _re_dir not in sys.path:
        sys.path.insert(0, _re_dir)
    from test_attribution_skip_contract_reachability import (  # noqa: E402
        _load_reports_engine_and_context as _l,
    )

    return _l()


def _make_ctx_helper(Context, task_id="p05-helper"):
    ctx = Context(
        task_id=task_id,
        stock_pool=["000001.SZ"],
        start_date="2024-01-01",
        end_date="2024-06-30",
        user_intent="做绩效归因（P1-5 回填链验证）",
    )
    ctx.metadata["report_intent"] = "attribution"
    return ctx


def _make_record_helper(**kw):
    _re_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "reports_engine")
    if _re_dir not in sys.path:
        sys.path.insert(0, _re_dir)
    from test_attribution_report import _make_record as _f  # noqa: E402

    return _f(**kw)


def _write_ledger_helper(tmp_path, records):
    _re_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "reports_engine")
    if _re_dir not in sys.path:
        sys.path.insert(0, _re_dir)
    from test_attribution_report import _write_ledger as _f  # noqa: E402

    return _f(tmp_path, records)


# ── P0-3：_safe_max_date 纯函数 ──────────────────────────────────────────────
def test_safe_max_date_picks_latest():
    with _EngineIsolation(DATA_ENGINE_DIR, "p03_de", DATA_ENGINE_PATH) as mod:
        df = pd.DataFrame({"date": ["2024-01-01", "2024-03-15", "2024-02-10"]})
        assert mod.DataEngine._safe_max_date(df) == "2024-03-15"


def test_safe_max_date_empty_returns_unknown():
    with _EngineIsolation(DATA_ENGINE_DIR, "p03_de2", DATA_ENGINE_PATH) as mod:
        assert mod.DataEngine._safe_max_date(pd.DataFrame()) == "未知"
        assert mod.DataEngine._safe_max_date(None) == "未知"


# ── P0-3：增量拉取空返回 → 回退最近交易日缓存 + 告警 ──────────────────────
def _make_fake_engine(mod, old_df: pd.DataFrame):
    """最小桩：_maybe_incremental 运行时只用到这几个 self 方法/属性。"""
    captured = {"warnings": [], "fetch_calls": 0}

    class FakeEng:
        data_fetch_warnings: list = []

        def _read_cached_series(self, data_type, symbol):
            return old_df, {}

        def fetch_and_clean(self, *a, **k):
            captured["fetch_calls"] += 1
            return pd.DataFrame()  # 模拟上游全失败（非交易日 / 网络受限）

        def _record_fetch_warning(self, entry):
            captured["warnings"].append(entry)

        _safe_max_date = staticmethod(mod.DataEngine._safe_max_date)
        _maybe_incremental = mod.DataEngine._maybe_incremental

    return FakeEng(), captured


def test_incremental_fallback_to_cached_on_empty_fetch(monkeypatch):
    with _EngineIsolation(DATA_ENGINE_DIR, "p03_de3", DATA_ENGINE_PATH) as mod:
        # 让 plan_incremental 返回非 None，使流程走到 fetch_and_clean（被桩返回空）
        import scripts.cache_incremental as cic  # noqa: E402

        monkeypatch.setattr(cic, "plan_incremental", lambda *a, **k: "2024-01-02")
        monkeypatch.setattr(cic, "is_series_type", lambda *a, **k: True)

        old_df = pd.DataFrame({"date": ["2024-01-01", "2024-06-30"], "close": [10.0, 12.0]})
        eng, captured = _make_fake_engine(mod, old_df)

        result, used_incremental = mod.DataEngine._maybe_incremental(
            eng, "daily", ["000001.SZ"], "2024-01-01", "2024-12-31"
        )

        assert used_incremental is True, "空取数应判定为走了增量回退"
        # 注意：引擎内部对多标的缓存 pd.concat 聚合（engine._maybe_incremental L1996），
        # 返回的是聚合后的新 DataFrame，与桩缓存**内容一致但非同一对象**——
        # 断言内容等价而非对象身份（`is` 会恒 False，被测代码行为是正确的）。
        assert isinstance(result, pd.DataFrame) and not result.empty, (
            "回退结果应为非空 DataFrame（本地最近可得交易日缓存内容）"
        )
        (
            pd.testing.assert_frame_equal(result.reset_index(drop=True), old_df.reset_index(drop=True)),
            "回退内容必须与本地缓存逐行一致（不多取新数据）",
        )
        assert captured["fetch_calls"] == 1
        assert any(w.get("kind") == "no_trading_data" for w in captured["warnings"]), (
            "必须记录 no_trading_data 告警，否则报告层拿不到回退文案"
        )
        assert any("最近交易日" in w.get("message", "") for w in captured["warnings"])


# ── P0-3：引擎层全链真零数据 → 空 DataFrame 优雅降级（非对既有契约回退）──
def test_engine_all_sources_empty_graceful_degrade(monkeypatch):
    """全链各源均返回空（非交易日形态，无任何部分留痕）→ 空 DF + no_trading_data 告警。

    对照：分批中途失败（有部分成果被丢弃）保持 RuntimeError——
    见 test_batched_daily_fetch.py::test_mid_batch_failure_chain_exhausted_raises_no_partial。
    两者以 last_partial_return 留痕为判据信号。
    """
    from unittest import mock as _mock

    class _EmptyProvider:
        def __init__(self):
            self.calls = []

        def get_daily(self, symbols, start_date, end_date, adjust="qfq"):
            self.calls.append(list(symbols))
            return pd.DataFrame()

    # with 块保持打开直到断言结束：引擎方法可能延迟 import scripts.*，
    # 退出隔离上下文后 sys.modules 的 scripts 绑定会被恢复为外部状态
    with _EngineIsolation(DATA_ENGINE_DIR, "p03_engine_mod", DATA_ENGINE_PATH) as engine_mod:
        engine = engine_mod.DataEngine.__new__(engine_mod.DataEngine)
        engine.data_sources = ["westock", "baostock"]
        engine.backend = "westock"
        empty_provider = _EmptyProvider()
        engine.provider = empty_provider
        engine.is_synthetic = False
        engine.web_search_fn = None
        engine._fake_providers = {"westock": empty_provider, "baostock": _EmptyProvider()}

        def _fake_load(backend, **_kw):
            return engine._fake_providers[backend]

        with (
            _mock.patch.object(engine_mod, "_load_adapter", side_effect=_fake_load),
            _mock.patch.object(engine_mod, "ALLOW_SYNTHETIC_FALLBACK", False),
        ):
            df = engine._try_fetch_with_fallback(
                ["000001.SZ", "000002.SZ"], "2024-01-01", "2024-06-30", "qfq", False, False, 60, False
            )

    assert isinstance(df, pd.DataFrame) and df.empty, "真零数据应优雅降级返回空 DF（非交易日场景，不硬抛）"
    assert getattr(engine, "last_partial_return", None) is None, "全链无任何成果，不应留痕"
    warns = getattr(engine, "data_fetch_warnings", [])
    assert any(w.get("kind") == "no_trading_data" for w in warns), "必须记 no_trading_data 告警供报告层呈现"


# ── P1-5：portfolio_weights.json 回填 num_assets / weight_sum ────────────────
def test_read_portfolio_weights_backfill(tmp_path):
    with _EngineIsolation(DATA_ENGINE_DIR, "p05_de", DATA_ENGINE_PATH):
        # 复用 reports-engine 的 _read_portfolio_weights（独立函数，仅需 ctx.get_artifact）
        rmod = _load_reports_engine_module()

        weights = {"000001.SZ": 0.6, "600000.SH": 0.4}
        p = tmp_path / "portfolio_weights.json"
        p.write_text(json.dumps(weights), encoding="utf-8")

        ctx = SimpleNamespace(get_artifact=lambda *a, **k: str(p))
        num, wsum = rmod._read_portfolio_weights(ctx)
        assert num == 2
        assert abs(wsum - 1.0) < 1e-6

        # 无产物时返回 (None, None)，调用方保留回退值，不抛异常
        ctx2 = SimpleNamespace(get_artifact=lambda *a, **k: "")
        assert rmod._read_portfolio_weights(ctx2) == (None, None)


def test_portfolio_metadata_backfills_num_assets_from_artifact(tmp_path):
    """组合优化报告 metadata：num_assets 从产物回填，而非恒为 0。"""
    rmod = _load_reports_engine_module()

    weights = {f"00000{i}.SZ": 0.1 for i in range(10)}
    p = tmp_path / "portfolio_weights.json"
    p.write_text(json.dumps(weights), encoding="utf-8")

    # 构造最小 ctx：get_artifact 指向产物；metadata 中 portfolio_metadata 缺失（复现旧缺陷）
    ctx = SimpleNamespace(
        get_artifact=lambda *a, **k: str(p),
        task_id="p05",
        metadata={},
    )
    meta = {"PORTFOLIO": {}, "portfolio_metadata": {}}  # 旧逻辑读 portfolio_metadata → 空
    num, wsum = rmod._read_portfolio_weights(ctx)
    assert num == 10, "应从 portfolio_weights.json 回填出 10 个资产"
    assert abs(wsum - 1.0) < 1e-6


# ── P0-3 报告层：数据新鲜度提示注入（用户可见文案）────────────────────────
def _freshness_mods():
    """加载 reports-engine 的 scripts.strategy_disclosure（scripts 绑 reports-engine/scripts）。"""
    rmod = _load_reports_engine_module()
    import scripts.strategy_disclosure as sd  # noqa: E402

    return rmod, sd


def test_freshness_notice_block_from_metadata():
    """纯函数：no_trading_data 告警 → 提示块含「已回退至最近交易日」。"""
    _, sd = _freshness_mods()
    meta = {
        "data_fetch_warnings": [
            {
                "data_type": "daily",
                "stage": "incremental_fallback",
                "kind": "no_trading_data",
                "message": "今日无交易数据（缺失区间取数失败），已回退至最近交易日 2024-06-30",
                "fallback_date": "2024-06-30",
            }
        ]
    }
    block = sd._data_freshness_notice_from_metadata(meta)
    assert "已回退至最近交易日 2024-06-30" in block
    assert sd.DATA_FRESHNESS_BEGIN in block and sd.DATA_FRESHNESS_END in block

    # 无告警 / 非 dict / 其他 kind → 空串（不注入）
    assert sd._data_freshness_notice_from_metadata({}) == ""
    assert sd._data_freshness_notice_from_metadata({"data_fetch_warnings": [{"kind": "other"}]}) == ""
    assert sd._data_freshness_notice_from_metadata(None) == ""

    # 缺 message 时 fallback_date 兜底拼句
    block2 = sd._data_freshness_notice_from_metadata(
        {"data_fetch_warnings": [{"kind": "no_trading_data", "fallback_date": "2025-01-02"}]}
    )
    assert "已回退至最近交易日 2025-01-02" in block2


def test_freshness_notice_escapes_html_in_message():
    """告警 message 中的 HTML 片段必须被转义（防上游注入）。"""
    _, sd = _freshness_mods()
    meta = {"data_fetch_warnings": [{"kind": "no_trading_data", "message": '回退至 <img src=x onerror="alert(1)">'}]}
    block = sd._data_freshness_notice_from_metadata(meta)
    assert "<img" not in block, "message 里的 HTML 必须被转义，不得原样进入报告"
    assert "&lt;img" in block


def test_freshness_notice_file_inject_and_idempotent(tmp_path):
    """文件级注入：<body> 内侧出现提示条；重复调用幂等；无告警不注入。"""
    _, sd = _freshness_mods()
    p = tmp_path / "report.html"
    p.write_text("<html><head></head><body><h1>回测报告</h1></body></html>", encoding="utf-8")

    meta = {
        "data_fetch_warnings": [
            {"kind": "no_trading_data", "message": "今日无交易数据（缺失区间取数失败），已回退至最近交易日 2024-06-30"}
        ]
    }
    assert sd.inject_data_freshness_notice_file(str(p), meta) is True
    injected = p.read_text(encoding="utf-8")
    assert "已回退至最近交易日 2024-06-30" in injected
    assert injected.index(sd.DATA_FRESHNESS_BEGIN) > injected.index("<body>"), "提示条应在 body 内侧"

    # 幂等：二次调用内容不变
    before = injected
    assert sd.inject_data_freshness_notice_file(str(p), meta) is True
    assert p.read_text(encoding="utf-8") == before, "重复注入必须字节级幂等"

    # 无告警 → 不注入、原文件不动
    p2 = tmp_path / "clean.html"
    p2.write_text("<html><body><h1>x</h1></body></html>", encoding="utf-8")
    clean_before = p2.read_text(encoding="utf-8")
    assert sd.inject_data_freshness_notice_file(str(p2), {}) is False
    assert p2.read_text(encoding="utf-8") == clean_before

    # 文件不存在 / 非 HTML → False 且不抛
    assert sd.inject_data_freshness_notice_file(str(tmp_path / "nope.html"), meta) is False
    txt = tmp_path / "a.txt"
    txt.write_text("hello", encoding="utf-8")
    assert sd.inject_data_freshness_notice_file(str(txt), meta) is False


def test_reports_run_plugin_injects_freshness_notice(tmp_path, monkeypatch):
    """收口验证：_run_plugin 在插件报告落盘后注入新鲜度提示（管线与报告两层打通）。"""
    rmod, sd = _freshness_mods()

    # 极简插件桩：render 返回完整 HTML（未自写盘，走框架代写路径）
    class _Plugin:
        id = "p03_freshness_probe"
        label = "新鲜度探针"
        requires: list = []

        def render(self, data, ctx, output_path):  # pragma: no cover - 桩
            return None

    _Plugin.render = staticmethod(
        lambda data, ctx, output_path: "<html><head></head><body><h1>探针报告</h1></body></html>"
    )

    meta = {
        "data_fetch_warnings": [
            {"kind": "no_trading_data", "message": "今日无交易数据（缺失区间取数失败），已回退至最近交易日 2024-06-30"}
        ]
    }
    ctx = SimpleNamespace(
        get_artifact=lambda *a, **k: None,
        update_artifact=lambda *a, **k: None,
        metadata=meta,
        task_id="p03-probe",
    )
    monkeypatch.setattr(rmod, "_resolve_report_output_dir", lambda _ctx: str(tmp_path))
    # 门户注册/披露注入的外部副作用桩掉（不在本测试范围）
    monkeypatch.setattr(rmod, "_update_report_portal", lambda *a, **k: None)
    monkeypatch.setattr(rmod, "_ctx_includes_backtest", lambda _ctx: False)

    result = rmod._run_plugin(ctx, _Plugin())
    assert result["success"] is True, result.get("error")

    out = tmp_path / "p03_freshness_probe.html"
    assert out.exists()
    html = out.read_text(encoding="utf-8")
    assert "已回退至最近交易日 2024-06-30" in html, (
        "报告 HTML 必须包含用户可见的回退文案（P0-3 反馈核心：报告层不能零消费）"
    )

    # 对照组：无告警时不注入（先删上一轮产物——文件已存在时框架不代写，
    # 会沿用在对照组里残留的旧 HTML，那是测试桩的假象不是产品行为）
    out.unlink(missing_ok=True)
    ctx2 = SimpleNamespace(
        get_artifact=lambda *a, **k: None,
        update_artifact=lambda *a, **k: None,
        metadata={},
        task_id="p03-probe-clean",
    )
    result2 = rmod._run_plugin(ctx2, _Plugin())
    assert result2["success"] is True
    assert out.exists()
    html2 = out.read_text(encoding="utf-8")
    assert sd.DATA_FRESHNESS_BEGIN not in html2, "无告警的报告不得出现新鲜度提示块"


# ── P1-5 报告层：attribution 插件 report_data.json 落盘必须含 llm_prompts ──
def test_attribution_report_data_json_writes_llm_prompts(tmp_path, monkeypatch):
    """修复链三段验证：插件落盘(report_data.json) → 归因路由回填 → result metadata。

    反馈实测断链根因：插件构造了 llm_prompts（render.py L439）但落盘时漏写该键，
    回填端 report_data.get("llm_prompts") 永远落空 → result JSON 恒空结构。
    """
    rmod, Context = _load_reports_engine_and_context_helper()

    records = [
        _make_record_helper(side="buy", price=10.0, trade_date="2024-01-15", nav_after=1000000.0, position_after=100),
    ]
    exec_dir = _write_ledger_helper(tmp_path, records)

    ctx = _make_ctx_helper(Context, task_id="p05-llm-prompts")
    ctx.target_stages = ["DATA", "FACTOR", "PORTFOLIO", "EXECUTION", "REPORT"]
    ctx.update_artifact("EXECUTION", exec_dir)
    ctx.metadata["EXECUTION"] = {
        "orders_executed": 1,
        "degraded": False,
        "ledger_written": True,
        "attribution_scope": "account",
    }

    monkeypatch.setenv("QUANT_WORK_DIR", str(tmp_path / "workspace"))
    result = rmod._run_plugin_enhanced(ctx, "attribution", "attribution_report")

    # 阶段 1：插件自落盘的 report_data.json 必须含 llm_prompts
    meta = result.get("metadata") or {}
    data_path = meta.get("report_data_path", "")
    assert data_path and os.path.exists(data_path), f"report_data.json 应落盘: {data_path}"
    with open(data_path, encoding="utf-8") as f:
        rd = json.load(f)
    assert "llm_prompts" in rd, "report_data.json 必须含 llm_prompts 键（P1-5 断链根因：插件落盘漏写）"
    assert rd["llm_prompts"].get("attribution"), "attribution 键下应有真实构造的 prompt 结构"
    assert rd["llm_prompts"]["attribution"].get("system_prompt"), "system_prompt 不应为空串"

    # 阶段 2：归因路由回填的 result metadata 与落盘值一致（不再恒空）
    assert meta.get("llm_prompts") == rd["llm_prompts"], (
        "result metadata 的 llm_prompts 必须等于 report_data.json 落盘值（回填链打通）"
    )
