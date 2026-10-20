"""reports-engine 绩效归因报告 L3 集成测试。

验证端到端流程：
- 从 ledger.jsonl 到 attribution_report.html 的完整链路
- 无 EXECUTION 产物时返回友好错误
- LLM 不可用时规则模板兜底
- 报告 HTML 包含关键章节
"""

from __future__ import annotations

import os
import sys
import json
import importlib.util as ilu
from unittest import mock

import pytest


ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
REPORTS_ENGINE_DIR = os.path.join(ROOT, "skills", "reports-engine")
REPORTS_ENGINE_PATH = os.path.join(REPORTS_ENGINE_DIR, "engine.py")

_CONTEXT_MODULE = None


def _get_context_class():
    """获取 Context 类（处理 scripts 包切换问题）"""
    global _CONTEXT_MODULE
    if _CONTEXT_MODULE is not None:
        return _CONTEXT_MODULE

    context_path = os.path.join(ROOT, "scripts", "context.py")
    if os.path.exists(context_path):
        spec = ilu.spec_from_file_location("jingni_context", context_path)
        mod = ilu.module_from_spec(spec)
        sys.modules["jingni_context"] = mod
        spec.loader.exec_module(mod)
        _CONTEXT_MODULE = mod.Context
        return mod.Context

    raise ImportError("无法加载 Context 类")


def _load_reports_engine_module():
    """显式加载 reports-engine/engine.py 为独立模块。"""
    for key in list(sys.modules.keys()):
        if key == "scripts" or key.startswith("scripts."):
            sys.modules.pop(key, None)

    scripts_dir = os.path.join(REPORTS_ENGINE_DIR, "scripts")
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

    for _m in ("talib", "pandas_ta"):
        if _m not in sys.modules:
            sys.modules[_m] = mock.MagicMock()

    spec = ilu.spec_from_file_location("reports_engine_engine", REPORTS_ENGINE_PATH)
    mod = ilu.module_from_spec(spec)
    sys.modules["reports_engine_engine"] = mod
    spec.loader.exec_module(mod)
    return mod


def _make_ctx(stock_pool=None):
    """构造 Context，设置绩效复盘意图"""
    Context = _get_context_class()
    ctx = Context(
        task_id="test_attribution",
        stock_pool=stock_pool or ["000001.SZ"],
        start_date="2024-01-01",
        end_date="2024-06-30",
    )
    ctx.metadata["report_intent"] = "attribution"
    return ctx


def _write_ledger(tmp_path, records):
    """将记录列表写入 EXECUTION 目录下的 ledger.jsonl"""
    exec_dir = tmp_path / "execution"
    exec_dir.mkdir(parents=True, exist_ok=True)
    ledger_path = exec_dir / "ledger.jsonl"
    with open(ledger_path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return str(exec_dir)


def _make_record(
    code="000001.SZ",
    side="buy",
    shares=100,
    price=10.0,
    trade_date="2024-01-15",
    commission=5.0,
    stamp_tax=0.0,
    slippage_cost=0.5,
    nav_after=1000000.0,
    cash_after=999895.0,
    position_after=100,
    confirmed=True,
):
    """构造单条成交记录"""
    return {
        "execution_id": f"exec_{code}_{trade_date}_{side}",
        "trade_date": trade_date,
        "code": code,
        "side": side,
        "shares": shares,
        "price": price,
        "commission": commission,
        "stamp_tax": stamp_tax,
        "slippage_cost": slippage_cost,
        "position_after_shares": position_after,
        "cash_after": cash_after,
        "nav_after": nav_after,
        "confirmed": confirmed,
        "created_at": f"{trade_date}T10:00:00",
    }


@pytest.mark.skill_reports_engine
@pytest.mark.integration
class TestAttributionReportIntegration:
    """绩效归因报告端到端集成测试。"""

    def test_end_to_end_attribution_report(self, monkeypatch, tmp_path):
        """端到端：从 ledger.jsonl 到 attribution_report.html"""
        work_dir = str(tmp_path / "workspace")
        monkeypatch.setenv("QUANT_WORK_DIR", work_dir)

        # 构造成交记录：买→卖 形成闭环
        records = [
            _make_record(
                side="buy",
                price=10.0,
                trade_date="2024-01-15",
                nav_after=1000000.0,
                cash_after=999895.0,
                position_after=100,
            ),
            _make_record(
                side="sell",
                price=11.0,
                trade_date="2024-02-15",
                stamp_tax=5.5,
                commission=5.5,
                nav_after=1000094.5,
                cash_after=1000094.5,
                position_after=0,
            ),
        ]
        exec_dir = _write_ledger(tmp_path, records)

        reports_mod = _load_reports_engine_module()
        ctx = _make_ctx()
        ctx.update_artifact("EXECUTION", exec_dir)

        result = reports_mod.run(ctx)

        assert result["success"] is True
        assert result["artifact_path"] != ""
        assert os.path.exists(result["artifact_path"])
        assert result["metadata"]["report_type"] == "attribution"

        # 验证 HTML 包含关键章节
        with open(result["artifact_path"], encoding="utf-8") as f:
            html = f.read()
        assert "绩效归因报告" in html
        assert "交易统计" in html
        assert "Round-Trip" in html
        assert "执行质量分析" in html
        assert "深度解读" in html

    def test_attribution_report_no_ledger(self, monkeypatch, tmp_path):
        """无 EXECUTION 产物时返回友好错误（不崩溃）"""
        work_dir = str(tmp_path / "workspace")
        monkeypatch.setenv("QUANT_WORK_DIR", work_dir)

        reports_mod = _load_reports_engine_module()
        ctx = _make_ctx()
        # 不设置 EXECUTION artifact

        result = reports_mod.run(ctx)

        assert result["success"] is False
        assert "EXECUTION" in result["error"]

    def test_attribution_report_no_ledger_file(self, monkeypatch, tmp_path):
        """OPEN-2026-0828-06：EXECUTION 目录存在但 ledger.jsonl 不存在 → 按 skipped 契约跳过，不失败。

        行为变更说明（本用例断言已随修复反转）：
        修复前此处要求 `success is False` + error 含 "ledger"，即账本缺失直接判定
        REPORT 阶段失败。但该口径与 OPEN-2026-0815-03「不击穿管线」的设计意图
        冲突——账本缺失与账本为空同属「无交易记录」，不应一个报错一个降级。
        修复后统一走 `_render_empty_attribution` 降级渲染。

        保留 `success is False` 语义的场景见 `test_attribution_report_no_execution_artifact`
        （EXECUTION 产物本身缺失，属真正的上游失败，仍需友好报错）。

        W7 断言翻转（**触发条款 S3**：w7-semantics.md §2.4 行为矩阵 / §3.2 规则 3
        「缺失不猜值」）：账本读不到 → 窗口内成交 **0 笔** → 按 N2 判据②
        「窗口内 0 笔」**按 skipped 契约跳过**，不再出降级页。

        翻转方向：由「出一份降级页（含『无交易记录』）」改为「零产物 +
        skipped=True + skip_reason=NO_FILL_IN_WINDOW」。理由：血缘卡是出报告的
        **前置条件**（§3.2 规则 1），账本读不到时数据窗口/笔数/路径三项全部取不到，
        按「缺失不猜值」整份 skip——**不许留空占位、不许填 0、不许填"—"充数**，
        更不许拿一份没有数据源的降级页冒充报告。
        """
        work_dir = str(tmp_path / "workspace")
        monkeypatch.setenv("QUANT_WORK_DIR", work_dir)
        monkeypatch.setenv("EXECUTION_DIR", str(tmp_path / "execution"))

        exec_dir = tmp_path / "execution"
        exec_dir.mkdir(parents=True, exist_ok=True)

        reports_mod = _load_reports_engine_module()
        ctx = _make_ctx()
        ctx.update_artifact("EXECUTION", str(exec_dir))

        result = reports_mod.run(ctx)

        # W7（S3）：账本读不到 → 窗口内 0 笔 → 按 skipped 契约跳过
        assert result["success"] is True, result.get("error")
        assert result["artifact_path"] == "", "账本读不到时不得产出任何报告（缺失不猜值）"
        assert result["metadata"]["skipped"] is True
        assert result["metadata"]["skip_reason"] == "NO_FILL_IN_WINDOW"
        # 反向：不得再退回「降级页」——降级页没有数据源，属留空占位
        assert result["metadata"]["report_type"] == "attribution"
        _report_dir = str(tmp_path / "workspace" / "report")
        if os.path.isdir(_report_dir):
            assert not [f for f in os.listdir(_report_dir) if f.endswith(".html")], (
                f"skip 后仍落盘了报告产物: {os.listdir(_report_dir)}"
            )

    def test_attribution_report_degraded_artifact_no_malformed_path(self, monkeypatch, tmp_path):
        """OPEN-2026-0828-06 根因回归 + W3 skipped 契约：降级产物不得拼畸形路径，且按契约跳过。

        复现现场：EXECUTION 在 PORTFOLIO 权重缺失时降级返回
        `artifact_path = AUDIT_LOG_PATH`（`.../execution/trade_log.jsonl`，
        该文件并未生成）。修复前 `isfile` 为 False → 走 else 分支把该路径当目录
        → 拼出 `trade_log.jsonl\\ledger.jsonl`，归因报告第 4 步（REPORT）必失败。

        W3 断言翻转（2026-08-31）：本用例原先靠"账本文件不存在"触发降级页。
        W3/F2 之后 EXECUTION 不再落空账本，"账本是否为空"不再是判据——
        触发条件改按**契约字段** `ctx.metadata["EXECUTION"]={"degraded":True,
        "orders_executed":0}`（这才是"本轮无成交"的权威声明）。
        形态也随之改变：不再是"出一份降级页"，而是**按 skipped 契约零产出**：
        success=True + artifact_path=="" + metadata["skipped"] is True。
        （降级页仍由 `test_attribution_report_empty_ledger_degraded` 覆盖——
        那条路径是账本为空但 EXECUTION **未声明**本轮成交量，判据不推定。）
        """
        work_dir = str(tmp_path / "workspace")
        monkeypatch.setenv("QUANT_WORK_DIR", work_dir)
        exec_dir = tmp_path / "workspace" / "execution"
        exec_dir.mkdir(parents=True, exist_ok=True)
        monkeypatch.setenv("EXECUTION_DIR", str(exec_dir))

        # 降级产物：指向一个未生成的 trade_log.jsonl（与 execution engine:576 一致）
        degraded_artifact = str(exec_dir / "trade_log.jsonl")
        assert not os.path.exists(degraded_artifact)

        reports_mod = _load_reports_engine_module()
        ctx = _make_ctx()
        ctx.update_artifact("EXECUTION", degraded_artifact)
        # W3：按契约字段声明"本轮 0 成交"（替代原先依赖账本文件缺失）
        ctx.metadata["EXECUTION"] = {"degraded": True, "orders_executed": 0}

        result = reports_mod.run(ctx)

        # 1) 按 skipped 契约跳过：阶段没失败，但零产物
        assert result["success"] is True, result.get("error")
        assert result["artifact_path"] == ""
        assert result["metadata"]["skipped"] is True
        # W7 (S1): N2 criterion moved from "this round" to "window"
        assert result["metadata"]["skip_reason"] == "NO_FILL_IN_WINDOW"
        # 2) 零产物：报告目录里没有任何归因 HTML 落盘
        _report_dir = str(tmp_path / "workspace" / "report")
        if os.path.isdir(_report_dir):
            assert not [f for f in os.listdir(_report_dir) if f.endswith(".html")], (
                f"skip 后仍落盘了报告产物: {os.listdir(_report_dir)}"
            )
        # 3) 路径推导本身仍不得出现「文件名当目录」的畸形路径
        #    （skip 后不再渲染 HTML，故直接对单一事实源求值与断言）
        _alp_path = os.path.join(os.path.dirname(REPORTS_ENGINE_PATH), "scripts", "attribution_ledger_path.py")
        _spec = ilu.spec_from_file_location("w3_alp_for_malformed_path", _alp_path)
        _alp = ilu.module_from_spec(_spec)
        _spec.loader.exec_module(_alp)
        _resolved = _alp.resolve_ledger_path(degraded_artifact)
        assert "trade_log.jsonl\\ledger.jsonl" not in _resolved
        assert "trade_log.jsonl/ledger.jsonl" not in _resolved

    def test_attribution_report_no_execution_artifact(self, monkeypatch, tmp_path):
        """EXECUTION 产物本身缺失 → 仍是友好错误（真正的上游失败，不该降级）。

        与 test_attribution_report_no_ledger 重复场景不同：此处确认「产物存在但账本
        缺失 → 降级」没有把「产物都没有 → 静默降级」也一起放宽，避免修复过度。
        """
        work_dir = str(tmp_path / "workspace")
        monkeypatch.setenv("QUANT_WORK_DIR", work_dir)

        reports_mod = _load_reports_engine_module()
        ctx = _make_ctx()
        # 不设置 EXECUTION artifact

        result = reports_mod.run(ctx)

        assert result["success"] is False
        assert "EXECUTION" in result["error"]

    def test_llm_fallback(self, monkeypatch, tmp_path):
        """LLM 不可用时规则模板兜底（不崩溃，报告仍生成）"""
        work_dir = str(tmp_path / "workspace")
        monkeypatch.setenv("QUANT_WORK_DIR", work_dir)
        # 不设置 QUANT_LLM_API_KEY → LLM 不可用

        records = [
            _make_record(side="buy", price=10.0, trade_date="2024-01-15", nav_after=1000000.0, position_after=100),
            _make_record(
                side="sell",
                price=12.0,
                trade_date="2024-03-15",
                stamp_tax=6.0,
                commission=6.0,
                nav_after=1000188.0,
                position_after=0,
            ),
        ]
        exec_dir = _write_ledger(tmp_path, records)

        reports_mod = _load_reports_engine_module()
        ctx = _make_ctx()
        ctx.update_artifact("EXECUTION", exec_dir)

        result = reports_mod.run(ctx)

        assert result["success"] is True
        assert result["metadata"]["llm_status"] in ("skipped", "failed")

    def test_attribution_report_empty_ledger_degraded(self, monkeypatch, tmp_path):
        """OPEN-2026-0815-03：ledger.jsonl 存在但为空（无交易记录）→ 按 skipped 契约跳过。

        对应 EXECUTION 阶段目标权重缺失时的降级产物（空账本）。

        W7 断言翻转（**触发条款 S3**：w7-semantics.md §2.4 行为矩阵第 1 行
        / §3.2 规则 3「缺失不猜值」）：**账本空（从未交易）→ skip**。

        翻转方向：由「生成降级 HTML（清晰标注无交易记录）」改为「零产物 +
        skipped=True + skip_reason=NO_FILL_IN_WINDOW」。

        理由（与 W7 前的关键差别）：W7 前区分「账本为空」与「账本非空但本轮 0 成交」，
        前者出降级页、后者出完整报告。W7 的判定是——**降级页本身就是一种
        "不带数据源的报告"**：空账本下数据窗口 / 窗口笔数 / 数据源指纹三项全部
        取不到，按 §3.2 规则 3 必须整份 skip，不得用「无交易记录」的降级页充数。
        而「账本非空 + 本轮 0 成交」是另一回事，那条路径**必须出报告**
        （§2.4 第 2 行，由 `test_zero_fill_without_degrade_reports_account_scope` 覆盖）。
        """
        work_dir = str(tmp_path / "workspace")
        monkeypatch.setenv("QUANT_WORK_DIR", work_dir)

        # 写入空 ledger（EXECUTION 降级产物形态）
        exec_dir = tmp_path / "execution"
        exec_dir.mkdir(parents=True, exist_ok=True)
        (exec_dir / "ledger.jsonl").write_text("", encoding="utf-8")

        reports_mod = _load_reports_engine_module()
        ctx = _make_ctx()
        ctx.update_artifact("EXECUTION", str(exec_dir))

        result = reports_mod.run(ctx)

        # W7（S3）：空账本 = 窗口内 0 笔 → 按 skipped 契约跳过（从未交易）
        assert result["success"] is True, result.get("error")
        assert result["artifact_path"] == "", "空账本不得产出任何报告（缺失不猜值）"
        assert result["metadata"]["skipped"] is True
        assert result["metadata"]["skip_reason"] == "NO_FILL_IN_WINDOW"
        assert result["metadata"]["report_type"] == "attribution"

    def test_attribution_report_with_multiple_stocks(self, monkeypatch, tmp_path):
        """多标的交易 → 报告含按标的归因章节"""
        work_dir = str(tmp_path / "workspace")
        monkeypatch.setenv("QUANT_WORK_DIR", work_dir)

        records = [
            _make_record(
                code="000001.SZ",
                side="buy",
                price=10.0,
                trade_date="2024-01-15",
                nav_after=1000000.0,
                position_after=100,
            ),
            _make_record(
                code="000001.SZ",
                side="sell",
                price=11.0,
                trade_date="2024-02-15",
                stamp_tax=5.5,
                commission=5.5,
                nav_after=1000089.0,
                position_after=0,
            ),
            _make_record(
                code="600000.SH",
                side="buy",
                price=20.0,
                trade_date="2024-01-20",
                nav_after=1000089.0,
                position_after=100,
            ),
            _make_record(
                code="600000.SH",
                side="sell",
                price=19.0,
                trade_date="2024-02-20",
                stamp_tax=9.5,
                commission=5.0,
                nav_after=1000084.0,
                position_after=0,
            ),
        ]
        exec_dir = _write_ledger(tmp_path, records)

        reports_mod = _load_reports_engine_module()
        ctx = _make_ctx()
        ctx.update_artifact("EXECUTION", exec_dir)

        result = reports_mod.run(ctx)

        assert result["success"] is True

        with open(result["artifact_path"], encoding="utf-8") as f:
            html = f.read()
        assert "按标的盈亏明细" in html
        assert "000001.SZ" in html
        assert "600000.SH" in html


@pytest.mark.skill_reports_engine
@pytest.mark.unit
class TestAttributionOverviewSection:
    """「报告概览」空指标卡片容器回归守卫（2026-08-31，Damon 反馈）。

    缺陷现象
    --------
    归因报告「报告概览」标题下渲染出一个**空的** ``<div class="metrics-grid">``，
    与首个图表之间出现一段无内容空白，视觉上呈"断裂"。

    根因（实测，勿再猜）
    --------------------
    指标卡片的六个键全部来自 ``calc_performance_metrics`` 的返回值，而该函数在
    **净值序列不足 2 个点**时直接返回 ``{}``（report_generator.py:117-118）。
    净值序列由 ledger 按 ``trade_date`` 去重聚合（attribution_analyzer.py:340-345），
    故「同一天建仓、尚未产生次日净值」的账本只有 1 个净值点 → 指标为空 →
    卡片为空 → 模板仍照常输出 section，留下空容器。
    实测证据：workspace/execution/ledger.jsonl 两条记录均为 2026-08-31，
    nav_series 长度 = 1；report_data.json 的 metrics = {}。

    修法裁定
    --------
    卡片为空时**整段省略** section（不渲染标题、不渲染空 grid）。
    为何不塞占位值：与本项目「数据缺失不猜值」红线冲突——
    calc_performance_metrics 选择返回 {} 而非 0，模板层必须同口径。

    判据设计（防假绿 / 防假红）
    --------------------------
    · 空卡片 → 断言整个 section 与 metrics-grid **都不在场**；
    · 非空卡片 → 断言 section 与 metric-card **都在场**（双向对照，
      只测空的一侧会掩盖"把整个概览区删死、有数据时也不显示"的回归）；
    · 不断言具体的片段空白字符——那是格式选择，不是语义。
    """

    @staticmethod
    def _load_template_module():
        """按文件路径加载归因模板模块（避免 scripts 包命名空间污染）。"""
        for key in [k for k in list(sys.modules) if k == "scripts" or k.startswith("scripts.")]:
            del sys.modules[key]
        scripts_dir = os.path.join(REPORTS_ENGINE_DIR, "scripts")
        init_py = os.path.join(scripts_dir, "__init__.py")
        spec = ilu.spec_from_file_location("scripts", init_py, submodule_search_locations=[scripts_dir])
        pkg = ilu.module_from_spec(spec)
        sys.modules["scripts"] = pkg
        spec.loader.exec_module(pkg)

        path = os.path.join(scripts_dir, "templates", "attribution_report.py")
        spec2 = ilu.spec_from_file_location("scripts.attribution_report", path)
        mod = ilu.module_from_spec(spec2)
        sys.modules["scripts.attribution_report"] = mod
        spec2.loader.exec_module(mod)
        return mod

    @staticmethod
    def _empty_ctx():
        """最小可用上下文：只保证模板能被调到返回值，不关心业务数据。"""
        return dict(
            metrics={},
            tx_stats={},
            rt_stats={},
            pnl_by_stock=None,
            exec_quality={},
            stress_perf={},
            consecutive={},
            charts=[],
            round_trips=[],
        )

    def test_no_overview_section_when_no_cards(self):
        """指标为空 → 既无「报告概览」标题，也无空 metrics-grid（缺陷回归）。"""
        import pandas as pd

        mod = self._load_template_module()
        ctx = self._empty_ctx()
        ctx["pnl_by_stock"] = pd.DataFrame()
        html = mod.build_attribution_html(**ctx)

        assert "报告概览" not in html, "指标为空时仍渲染了「报告概览」标题"
        # ⚠️ 判据必须是 **DOM 元素** ``<div class="metrics-grid">``，不能只判类名
        # "metrics-grid"：page_css 里恒有 ``.metrics-grid { ... }`` 样式规则，
        # 按类名判 100% 命中（CSS 命中），断言永远为红——属假阳性。
        assert '<div class="metrics-grid">' not in html, (
            "指标为空时仍渲染了空的 metrics-grid 容器——"
            "会在标题与首个图表之间留下空白，视觉上呈断裂（Damon 2026-08-31 反馈）"
        )
        # 反向：其余章节仍在（防"把整个页面渲染崩了也算绿"）
        assert "绩效归因报告" in html
        assert "交易统计" in html

    def test_overview_section_present_when_cards_exist(self):
        """指标非空 → 「报告概览」与 metric-card 都在场（防删死回归）。"""
        import pandas as pd

        mod = self._load_template_module()
        ctx = self._empty_ctx()
        ctx["pnl_by_stock"] = pd.DataFrame()
        ctx["metrics"] = {
            "total_return": 0.12,
            "annual_return": 0.18,
            "sharpe_ratio": 1.32,
            "max_drawdown": -0.08,
            "calmar_ratio": 2.25,
            "win_rate": 0.55,
        }
        html = mod.build_attribution_html(**ctx)

        assert "报告概览" in html, "指标非空时「报告概览」缺失——概览区被删死"
        assert '<div class="metrics-grid">' in html
        # 同样按 DOM 元素计数（类名会被 page_css 的样式规则额外命中一次：
        # .metric-card 出现 1 次 + 6 个 <div class="metric-card"> = 7）。
        assert '<div class="metric-card">' in html, "指标非空时未渲染任何 metric-card"
        # 六张卡片全部到场（逐个键都在 metrics 里给了值）
        n_cards = html.count('<div class="metric-card">')
        assert n_cards == 6, f"metric-card 数量异常: {n_cards}（期望 6）"


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
