"""7 份内置报告端到端生成测试。

覆盖 jingni-trader 内置的全部 7 份报告插件（SKILL.md「现有插件清单」），
校验每份报告在真实路由下可生成、HTML 结构完整、内容非空：

  1. technical_report       — report_intent=technical（DATA）
  2. fundamental_report     — report_intent=fundamental（DATA）
  3. attribution_report     — report_intent=attribution（EXECUTION，走 _run_plugin_enhanced）
  4. portfolio_report       — report_intent=portfolio（PORTFOLIO，走 _run_plugin_enhanced）
  5. execution_report       — report_intent=execution（EXECUTION，走 _run_plugin_enhanced）
  6. backtest_report        — {artifact: BACKTEST}，output_file=report.html
  7. factor_analysis_report — {artifact: FACTOR}，附加产物

第 8 个插件 fallback_report 为兜底件（无 trigger），单独在 TestFallbackReport 验证。
"""

from __future__ import annotations

import importlib.util as ilu
import json
import os
import shutil
import sys
import tempfile
from unittest import mock

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
REPORTS_ENGINE_DIR = os.path.join(ROOT, "skills", "reports-engine")
REPORTS_ENGINE_PATH = os.path.join(REPORTS_ENGINE_DIR, "engine.py")
PLUGINS_DIR = os.path.join(REPORTS_ENGINE_DIR, "plugins")

if REPORTS_ENGINE_DIR not in sys.path:
    sys.path.insert(0, REPORTS_ENGINE_DIR)

# 输出目录：OPEN-2026-0831-20 / W2——改为会话级临时目录，不再写真实 workspace。
# 原 `_OUT_DIR = os.path.join(ROOT, "workspace", "test_seven_reports")` 把报告 /
# 账本等运行态数据写进真实 `workspace/`，属本条目登记的污染来源之一。现由
# 模块级 autouse fixture `_clean_output` 在每模块运行期分配临时目录并赋值本全局。
_OUT_DIR = None

# 6 份报告可由 run() 主路由直接产出：插件 id → (report_intent, 所需产物, 内容关键词)
# 注：factor_analysis_report 是「附加产物」——仅由 _run_plugin_many 在 alphalens
# 目录存在时追加渲染，不参与 _run_plugin_auto 主匹配（engine.py:606 显式排除），
# 故不可通过 run() 单独触发，单独在 TestFactorAnalysisAttachment 中验证。
SIX_MAIN_REPORTS = {
    "technical_report": ("technical", ["DATA"], ["技术"]),
    "fundamental_report": ("fundamental", ["DATA"], ["基本面"]),
    "attribution_report": ("attribution", ["EXECUTION"], ["归因"]),
    "portfolio_report": ("portfolio", ["PORTFOLIO"], ["组合"]),
    "execution_report": ("execution", ["EXECUTION"], ["执行"]),
    "backtest_report": (None, ["BACKTEST"], ["回测"]),
}

# 全部 7 份内置报告插件 id（用于注册/契约类断言）
SEVEN_REPORTS = set(SIX_MAIN_REPORTS) | {"factor_analysis_report"}


def _get_context_class():
    """获取主引擎 Context 类。"""
    context_path = os.path.join(ROOT, "scripts", "context.py")
    spec = ilu.spec_from_file_location("jingni_context_seven", context_path)
    mod = ilu.module_from_spec(spec)
    sys.modules["jingni_context_seven"] = mod
    spec.loader.exec_module(mod)
    return mod.Context


def _load_engine():
    """加载 reports-engine/engine.py，并把 scripts 包指向 reports-engine/scripts。"""
    for key in list(sys.modules.keys()):
        if key == "scripts" or key.startswith("scripts."):
            sys.modules.pop(key, None)
    scripts_dir = os.path.join(REPORTS_ENGINE_DIR, "scripts")
    spec = ilu.spec_from_file_location(
        "scripts", os.path.join(scripts_dir, "__init__.py"), submodule_search_locations=[scripts_dir]
    )
    pkg = ilu.module_from_spec(spec)
    sys.modules["scripts"] = pkg
    spec.loader.exec_module(pkg)
    for _m in ("talib", "pandas_ta"):
        if _m not in sys.modules:
            sys.modules[_m] = mock.MagicMock()
    spec = ilu.spec_from_file_location("reports_engine_seven", REPORTS_ENGINE_PATH)
    mod = ilu.module_from_spec(spec)
    sys.modules["reports_engine_seven"] = mod
    spec.loader.exec_module(mod)
    return mod


def _make_price_frame(code="002594.SZ", start="2024-01-01", periods=90, seed=42):
    """构造日线行情 DataFrame。"""
    dates = pd.date_range(start, periods=periods, freq="B")
    rng = np.random.default_rng(seed)
    px = 100.0
    rows = []
    for d in dates:
        px *= 1 + rng.normal(0.001, 0.02)
        rows.append(
            {
                "date": d,
                "code": code,
                "open": px * 0.99,
                "high": px * 1.02,
                "low": px * 0.98,
                "close": px,
                "volume": int(1e6 + 1e5 * rng.random()),
                "amount": px * 1e6,
            }
        )
    return pd.DataFrame(rows)


def _write_parquet(df, sub_dir, name="data.parquet"):
    """写入 parquet 产物。

    原子写：先写临时文件再 replace，避免与并发/重入用例产生半截文件
    （parquet footer 不完整的损坏文件会让下游 pyarrow 报
    "Parquet file size is N bytes, smaller than the size reported by footer"）。
    """
    path = os.path.join(_OUT_DIR, sub_dir, name)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp_path = path + ".tmp"
    df.to_parquet(tmp_path, index=False)
    os.replace(tmp_path, path)
    return path


# W7（2026-09-01）：夹具账本的 run_id。生产侧 `paper_ledger.append_paper_trade`
# 恒写该字段（缺省 `""`），夹具不还原这一形态就等于拿一份生产不存在的账本验收报告。
_FIXTURE_RUN_ID = "test_seven_reports"


def _write_ledger(exec_dir):
    """写入含成交记录的账本（ledger.jsonl），使归因报告走完整路径而非降级页。

    W7 夹具修复（2026-09-01，CEO 裁定 2）：本夹具原先写的是 **trade_log 字段口径**
    （`datetime` / `volume` / `tax`），不是 **paper ledger 口径**
    （`trade_date` / `shares` / `stamp_tax`），且**不带 `run_id`**。

    后果链：归因侧按 `trade_date` 取「数据窗口」→ 取不到 → 按 §3.2 规则 3
    「缺失不猜值」整份 skip（`skip_reason=DATA_LINEAGE_INCOMPLETE`），用例转红。

    **裁定：规则不动，改夹具。**「缺失不猜值」是本方案的**地基**——
    窗口 / 笔数 / 路径任一取不到即整份 skip，不许留空占位、不许填 0、
    不许填"—"充数。绝不为让它变绿而放宽这条规则。

    真正错的是夹具本身：生产环境 `PaperTradeRecordV1` 恒写
    `trade_date` / `shares` / `stamp_tax`，且恒带 `run_id`
    （缺省 `""`——老账本正是靠这个默认值才不被静默丢弃）。
    用一份「生产不会写出来的账本」去验收报告，验的是夹具不是产品。

    `trade_log.jsonl` / `trade_log.json` 仍按旧口径落盘：执行监控报告读它，
    本批不改动其消费口径（红线：不顺手重构）。
    """
    os.makedirs(exec_dir, exist_ok=True)
    ledger = os.path.join(exec_dir, "ledger.jsonl")
    base = pd.Timestamp("2024-01-02")
    lines = []
    # 归因侧消费的 ledger.jsonl：**paper ledger 字段口径**（W7）+ run_id
    ledger_lines = []
    # 买入 2 只标的，随后卖出，构成完整 round-trip
    for i, (code, price) in enumerate([("002594.SZ", 100.0), ("600000.SH", 50.0)]):
        buy_day = base + pd.Timedelta(days=i)
        sell_day = base + pd.Timedelta(days=i + 30)
        sell_price = round(price * 1.12, 6)
        stamp_tax = round(sell_price * 1000 * 0.001, 6)
        lines.append(
            json.dumps(
                {
                    "datetime": buy_day.isoformat(),
                    "code": code,
                    "side": "buy",
                    "price": price,
                    "volume": 1000,
                    "amount": price * 1000,
                    "commission": 5.0,
                    "tax": 0.0,
                },
                ensure_ascii=False,
            )
        )
        lines.append(
            json.dumps(
                {
                    "datetime": sell_day.isoformat(),
                    "code": code,
                    "side": "sell",
                    "price": sell_price,
                    "volume": 1000,
                    "amount": sell_price * 1000,
                    "commission": 6.0,
                    "tax": stamp_tax,
                },
                ensure_ascii=False,
            )
        )
        ledger_lines.append(
            json.dumps(
                {
                    "execution_id": f"seven_{code}_{buy_day.date()}_buy",
                    "trade_date": buy_day.strftime("%Y-%m-%d"),
                    "code": code,
                    "side": "buy",
                    "shares": 1000,
                    "price": price,
                    "commission": 5.0,
                    "stamp_tax": 0.0,
                    "slippage_cost": 0.0,
                    "position_after_shares": 1000,
                    "cash_after": 1000000.0 - price * 1000,
                    "nav_after": 1000000.0,
                    "confirmed": True,
                    "created_at": buy_day.isoformat(),
                    "run_id": _FIXTURE_RUN_ID,
                    "ledger_schema_version": 1,
                },
                ensure_ascii=False,
            )
        )
        ledger_lines.append(
            json.dumps(
                {
                    "execution_id": f"seven_{code}_{sell_day.date()}_sell",
                    "trade_date": sell_day.strftime("%Y-%m-%d"),
                    "code": code,
                    "side": "sell",
                    "shares": 1000,
                    "price": sell_price,
                    "commission": 6.0,
                    "stamp_tax": stamp_tax,
                    "slippage_cost": 0.0,
                    "position_after_shares": 0,
                    "cash_after": 1000000.0 - price * 1000 + sell_price * 1000 - 11.0 - stamp_tax,
                    "nav_after": 1000000.0 + (sell_price - price) * 1000 - 11.0 - stamp_tax,
                    "confirmed": True,
                    "created_at": sell_day.isoformat(),
                    "run_id": _FIXTURE_RUN_ID,
                    "ledger_schema_version": 1,
                },
                ensure_ascii=False,
            )
        )
    with open(ledger, "w", encoding="utf-8") as f:
        f.write("\n".join(ledger_lines) + "\n")
    # 交易日志（执行监控报告读取 trade_log.jsonl；归因读 trade_log.json，两者都落盘）
    with open(os.path.join(exec_dir, "trade_log.jsonl"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    with open(os.path.join(exec_dir, "trade_log.json"), "w", encoding="utf-8") as f:
        json.dump([json.loads(x) for x in lines], f, ensure_ascii=False, indent=2)
    return ledger


@pytest.fixture(scope="module", autouse=True)
def _clean_output():
    """测试前清理输出目录，保证每次运行产物干净可比对。

    F17：QUANT_WORK_DIR 必须在本模块结束后还原。原实现裸写 os.environ 且不还原，
    env 会泄漏给同会话后续用例（把后续产物写进本测试目录或真实 workspace）。
    模块级 fixture 用不了函数级的 monkeypatch，故显式保存/还原。

    OPEN-2026-0831-20 / W2：输出目录由硬编码的 `workspace/test_seven_reports`
    改为临时目录（与全局隔离 fixture `_isolate_quant_work_dir_session` 同源），
    本模块运行态数据一律落在临时工作目录，不再污染真实 `workspace/`。
    """
    global _OUT_DIR
    _OUT_DIR = tempfile.mkdtemp(prefix="seven_reports_")
    os.makedirs(_OUT_DIR, exist_ok=True)
    _before = os.environ.get("QUANT_WORK_DIR")  # None 表示运行前未设置
    os.environ["QUANT_WORK_DIR"] = _OUT_DIR
    try:
        yield
    finally:
        if _before is None:
            os.environ.pop("QUANT_WORK_DIR", None)
        else:
            os.environ["QUANT_WORK_DIR"] = _before
        # 出口断言①：env 已精确还原为运行前的值（None = 未设置）
        assert os.environ.get("QUANT_WORK_DIR") == _before, f"F17：QUANT_WORK_DIR 未还原（运行前 {_before!r}）"
        # 出口断言②：不得残留真实 workspace 相对路径
        # （运行前 env 本身就是 './workspace' 时属 runner 配置，不判为泄漏）
        if _before != "./workspace":
            assert os.environ.get("QUANT_WORK_DIR") != "./workspace", (
                "F17：本模块结束后 QUANT_WORK_DIR 仍为 './workspace'"
            )


def _build_ctx(intent, artifacts):
    """按意图与所需产物构造 Context。"""
    Context = _get_context_class()
    ctx = Context(
        task_id=f"test_seven_{intent or 'artifact'}",
        user_intent=f"生成{intent or ''}报告",
        current_stage="REPORT",
        stock_pool=["002594.SZ", "600000.SH"],
        benchmark="000300.SH",
    )
    df = _make_price_frame()
    if "DATA" in artifacts:
        ctx.update_artifact("DATA", _write_parquet(df, "data"))
    if "FACTOR" in artifacts:
        ctx.update_artifact("FACTOR", _write_parquet(df, "factor", "factor.parquet"))
    if "BACKTEST" in artifacts:
        ctx.update_artifact("BACKTEST", _write_parquet(df, "backtest", "backtest.parquet"))
    if "PORTFOLIO" in artifacts:
        ctx.update_artifact("PORTFOLIO", _write_parquet(df, "portfolio", "weights.parquet"))
    if "EXECUTION" in artifacts:
        exec_dir = os.path.join(_OUT_DIR, "execution")
        _write_ledger(exec_dir)
        ctx.update_artifact("EXECUTION", os.path.join(exec_dir, "ledger.jsonl"))
    if intent:
        ctx.metadata["report_intent"] = intent
    return ctx


@pytest.mark.skill_reports_engine
@pytest.mark.integration
class TestSevenBuiltinReports:
    """7 份内置报告端到端生成。"""

    @pytest.mark.parametrize("plugin_id", sorted(SIX_MAIN_REPORTS))
    def test_report_generates_valid_html(self, plugin_id):
        """每份报告在真实路由下生成非空、结构完整的 HTML。"""
        intent, artifacts, keywords = SIX_MAIN_REPORTS[plugin_id]
        mod = _load_engine()
        from plugins import loader

        loader.scan(PLUGINS_DIR)

        ctx = _build_ctx(intent, artifacts)
        result = mod.run(ctx)

        assert result.get("success") is True, f"[{plugin_id}] 生成失败: {result.get('error')}"
        path = result.get("artifact_path") or ""
        assert path, f"[{plugin_id}] 未返回 artifact_path"
        assert os.path.exists(path), f"[{plugin_id}] 产物文件不存在: {path}"

        # with 关闭句柄：open(...).read() 留下的文件对象要等 GC 才回收，
        # 触发 ResourceWarning（unclosed file）。
        with open(path, encoding="utf-8") as _f:
            html = _f.read()
        assert len(html) > 500, f"[{plugin_id}] HTML 过短（{len(html)} 字节），疑似空壳"
        assert "<!DOCTYPE html>" in html, f"[{plugin_id}] 缺少 HTML5 文档声明"
        assert "</html>" in html, f"[{plugin_id}] HTML 未闭合"
        assert any(k in html for k in keywords), f"[{plugin_id}] 内容缺少关键词 {keywords}"

    @pytest.mark.parametrize("plugin_id", sorted(SEVEN_REPORTS))
    def test_report_plugin_registered_and_renderable(self, plugin_id):
        """插件已注册、启用且 render 可调用。"""
        _load_engine()
        from plugins import loader, registry

        loader.scan(PLUGINS_DIR)
        p = registry.get(plugin_id)
        assert p is not None, f"插件未注册: {plugin_id}"
        assert p.enabled, f"插件未启用: {plugin_id}"
        assert callable(p.render), f"插件 render 不可调用: {plugin_id}"
        assert p.report_type, f"插件缺少 report_type: {plugin_id}"

    def test_all_seven_registered(self):
        """扫描后 7 份报告插件全部注册（+1 兜底 = 8 个）。"""
        _load_engine()
        from plugins import loader, registry

        loaded = loader.scan(PLUGINS_DIR)
        for pid in SEVEN_REPORTS:
            assert pid in loaded, f"扫描未加载插件: {pid}"
        assert SEVEN_REPORTS.issubset(set(registry.REGISTRY.keys()))
        # 7 份报告 + 1 个兜底插件
        assert len([p for p in registry.all_plugins()]) == 8

    def test_backtest_outputs_fixed_filename(self):
        """backtest_report 声明 output_file，直接输出 report.html。"""
        mod = _load_engine()
        from plugins import loader

        loader.scan(PLUGINS_DIR)
        ctx = _build_ctx(None, ["BACKTEST"])
        result = mod.run(ctx)
        assert result.get("success") is True, result.get("error")
        assert os.path.basename(result.get("artifact_path", "")) == "report.html"


@pytest.mark.skill_reports_engine
@pytest.mark.integration
class TestFactorAnalysisAttachment:
    """factor_analysis_report：附加产物（alphalens 目录存在时由多命中聚合追加）。

    与其余 6 份不同，该插件不参与 _run_plugin_auto 主匹配（engine.py:606 排除），
    仅由 _run_plugin_many → _maybe_render_factor_analysis_report 按需追加；
    alphalens 目录缺失时静默跳过，不进门户、不阻断主报告。
    """

    def _make_alphalens_dir(self, task_id):
        """构造 alphalens 因子指标目录（*_metrics.json）。"""
        alphalens_dir = os.path.join(_OUT_DIR, "reports", "alphalens", task_id)
        os.makedirs(alphalens_dir, exist_ok=True)
        for fname, payload in [
            (
                "momentum_20_metrics.json",
                {
                    "factor": "momentum_20",
                    "ic_mean": 0.035,
                    "ic_std": 0.12,
                    "icir": 0.29,
                    "long_short_sharpe": 1.42,
                    "long_short_annual_return": 0.086,
                    "max_drawdown": -0.043,
                    "win_rate": 0.53,
                    "turnover": 0.61,
                },
            ),
            (
                "reversal_5_metrics.json",
                {
                    "factor": "reversal_5",
                    "ic_mean": -0.021,
                    "ic_std": 0.10,
                    "icir": -0.21,
                    "long_short_sharpe": -0.75,
                    "long_short_annual_return": -0.031,
                    "max_drawdown": -0.072,
                    "win_rate": 0.47,
                    "turnover": 0.88,
                },
            ),
        ]:
            with open(os.path.join(alphalens_dir, fname), "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, indent=2)
        return alphalens_dir

    def test_factor_report_rendered_directly_by_plugin(self):
        """插件 render 在 alphalens 目录就绪时可独立生成完整 HTML。"""
        _load_engine()
        from plugins import loader, registry

        loader.scan(PLUGINS_DIR)
        plugin = registry.get("factor_analysis_report")
        assert plugin is not None

        task_id = "test_factor_direct"
        self._make_alphalens_dir(task_id)
        ctx = _build_ctx(None, ["FACTOR"])
        ctx.task_id = task_id

        out_path = os.path.join(_OUT_DIR, "factor_direct", "factor_analysis_report.html")
        html = plugin.render({}, ctx, out_path)

        assert os.path.exists(out_path), "因子分析报告未落盘"
        assert len(html) > 500, "因子分析报告内容过短"
        assert "<!DOCTYPE html>" in html
        # 两个因子的指标均应被聚合渲染
        assert "momentum_20" in html, "未渲染 momentum_20 因子卡片"
        assert "reversal_5" in html, "未渲染 reversal_5 因子卡片"

    def test_factor_report_appended_in_multi_hit(self):
        """report_template=both 多命中时，因子报告作为附加产物被追加且不阻断主报告。"""
        mod = _load_engine()
        from plugins import loader

        loader.scan(PLUGINS_DIR)

        task_id = "test_factor_attach"
        self._make_alphalens_dir(task_id)

        Context = _get_context_class()
        ctx = Context(
            task_id=task_id,
            user_intent="分析 002594.SZ",
            current_stage="REPORT",
            stock_pool=["002594.SZ"],
            benchmark="000300.SH",
        )
        ctx.update_artifact("DATA", _write_parquet(_make_price_frame(), "data_multi"))
        ctx.update_artifact("FACTOR", _write_parquet(_make_price_frame(), "factor_multi", "factor.parquet"))
        ctx.metadata["report_template"] = "both"

        result = mod.run(ctx)
        assert result.get("success") is True, result.get("error")

        # 注：run() 返回的 metadata 已被 _to_reportv1_metadata 归一化为 ReportV1 形状
        # （extra="forbid"，仅保留 version/path/template/stock_pool/asof 等），
        # 故 factor_report_path / all_artifacts 等兼容字段不会出现在最终 metadata 中。
        # 附加产物的正确性以「文件真实落盘」为准（engine.py:_run_plugin_many 内部
        # 已把 factor_report_path 写入 report_data.json 的 artifacts）。
        assert result.get("success") is True

        reports_dir = os.path.join(_OUT_DIR, "reports")
        factor_html = os.path.join(reports_dir, "factor_analysis_report.html")
        assert os.path.exists(factor_html), "因子分析报告未作为附加产物落盘"

        report_data_path = os.path.join(reports_dir, "report_data.json")
        assert os.path.exists(report_data_path), "report_data.json 未生成"
        with open(report_data_path, encoding="utf-8") as f:
            report_data = json.load(f)
        joined = json.dumps(report_data, ensure_ascii=False)
        assert "factor_analysis_report" in joined, (
            f"因子报告未登记进 report_data.json artifacts: {report_data.get('artifacts')}"
        )
        # 主报告（技术面 + 基本面）同时存在，附加产物未阻断主流程
        assert os.path.exists(os.path.join(reports_dir, "technical_report.html"))
        assert os.path.exists(os.path.join(reports_dir, "fundamental_report.html"))

    def test_factor_report_silently_skipped_without_alphalens(self):
        """alphalens 目录缺失时静默跳过，主报告照常成功。"""
        mod = _load_engine()
        from plugins import loader

        loader.scan(PLUGINS_DIR)

        Context = _get_context_class()
        ctx = Context(
            task_id="test_factor_skip_no_alphalens",
            user_intent="分析 002594.SZ",
            current_stage="REPORT",
            stock_pool=["002594.SZ"],
            benchmark="000300.SH",
        )
        ctx.update_artifact("DATA", _write_parquet(_make_price_frame(), "data_skip"))
        ctx.metadata["report_template"] = "both"

        result = mod.run(ctx)
        assert result.get("success") is True, result.get("error")
        # 无 alphalens 目录 → 因子报告静默跳过（不抛错、不阻断主报告），
        # 且本次运行不产生 factor_analysis_report.html。
        # 先移除上一次用例可能留下的同名文件，避免误判。
        stale = os.path.join(_OUT_DIR, "reports", "factor_analysis_report.html")
        if os.path.exists(stale):
            os.remove(stale)
        result2_ctx = ctx
        mod.run(result2_ctx)
        assert not os.path.exists(stale), "无 alphalens 目录时不应生成因子分析报告"


@pytest.mark.skill_reports_engine
@pytest.mark.integration
class TestFallbackReport:
    """第 8 个插件：兜底报告（无 trigger，无插件命中时接管）。"""

    def test_fallback_generates_when_no_intent(self):
        """无 report_intent / 无 BACKTEST 时，兜底插件生成默认个股报告。"""
        mod = _load_engine()
        from plugins import loader

        loader.scan(PLUGINS_DIR)
        ctx = _build_ctx(None, ["DATA"])
        result = mod.run(ctx)
        assert result.get("success") is True, result.get("error")
        path = result.get("artifact_path") or ""
        assert os.path.exists(path), f"兜底报告未落盘: {path}"
        # with 关闭句柄：open(...).read() 留下的文件对象要等 GC 才回收，
        # 触发 ResourceWarning（unclosed file）。
        with open(path, encoding="utf-8") as _f:
            html = _f.read()
        assert "<!DOCTYPE html>" in html
        assert len(html) > 500


@pytest.mark.skill_reports_engine
@pytest.mark.unit
class TestRegistryOsImport:
    """registry.py 的 os 依赖（延迟 import 位于文件末尾，避免 NameError 回归）。"""

    def test_artifact_trigger_uses_os_without_nameerror(self):
        """artifact 触发走 _artifact_exists → os.path.exists。

        registry.py 在文件末尾（第 167 行）才 `import os`。虽模块级 import 在
        加载时即执行使其可用，但若后续重构把该 import 移入函数作用域或改为
        条件导入，_artifact_exists 将抛 NameError。本测试固化该行为。
        """
        _load_engine()
        from plugins import registry

        plugin = registry.ReportPlugin(id="os_probe", triggers=[{"artifact": "BACKTEST"}])
        ctx = _build_ctx(None, ["BACKTEST"])
        assert plugin.matches(ctx) is True, "artifact 触发失败（疑似 os 未导入）"

        ctx2 = _build_ctx(None, ["DATA"])
        plugin2 = registry.ReportPlugin(id="os_probe2", triggers=[{"artifact": "BACKTEST"}])
        assert plugin2.matches(ctx2) is False, "无产物时不应触发"

    def test_registry_module_has_os_bound(self):
        """registry 模块命名空间内 os 可用（防止延迟 import 被误删）。"""
        import plugins.registry as reg

        assert hasattr(reg, "os"), "registry.py 缺少 os 绑定"
        assert hasattr(reg.os, "path"), "registry.os 不完整"
