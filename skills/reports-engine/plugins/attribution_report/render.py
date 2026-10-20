"""绩效归因报告插件 — 渲染器（阶段 B：自包含）。

自包含化：本插件不再依赖 engine.py 内部函数 / _engine_access。
复用公共库（scripts.attribution_analyzer、scripts.report_generator、
scripts.templates.attribution_report、scripts.config），
在插件内完成归因全流程：读 EXECUTION → AttributionAnalyzer → 图表 → 渲染 →
LLM 解读 → 注入 → 写文件。
归因专属 LLM prompt/注入逻辑迁入本插件 attribution_llm 模块。
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

# 确保能导入同目录的 attribution_llm 辅助模块
_PLUGIN_DIR = os.path.dirname(os.path.abspath(__file__))
if _PLUGIN_DIR not in sys.path:
    sys.path.insert(0, _PLUGIN_DIR)

import pandas as pd

logger = logging.getLogger("attribution_report")

from scripts.attribution_ledger_path import (
    resolve_ledger_path,
    resolve_trade_log_path,
    inspect_execution_round,
    DataLineageIncomplete,
)
from scripts.attribution_analyzer import AttributionAnalyzer
from scripts.report_generator import ReportGenerator
from scripts.templates.attribution_report import (
    build_attribution_html,
    make_pnl_by_stock_chart,
    make_round_trip_scatter,
)
from scripts.config import CHART_THEME, INCLUDE_HEATMAP
from attribution_llm import (
    build_attribution_llm_prompt,
    inject_attribution_analysis,
)


def _render_empty_attribution(output_path: str, ctx, ledger_path: str) -> None:
    """降级归因报告：当 ledger 无交易记录时生成清晰提示页（不抛错中断管线）。

    产出一份结构完整、可落盘的 HTML，明确标注「无交易产物 / 无成交记录」，
    避免归因报告因空账本 RuntimeError 击穿整条管线（OPEN-2026-0815-03）。

    合规约束（2026-08-28 补齐三段式免责；2026-08-30 移除个人署名；
    2026-08-31 移除「生成信息」块）：
    降级产物**同样必须**携带完整三段式免责声明
    （仅模拟 / 绝不下单 / 不构成投资建议）＋版权行。
    降级只意味着「无数据可分析」，**不豁免**对外披露义务——读者读到任何一份
    产物都应看到风险提示，与数据是否完整无关。
    个人署名已于 2026-08-30 按 Damon 拍板移除：投资类产物对外以机构口径
    呈现，不落到个人姓名（降级页同步去掉，避免各承载点口径不一致）。
    「生成信息」块（生成时间 / 数据截至）已于 2026-08-31 按 Damon 拍板移除，
    降级页原本硬编码的「数据截至：—（降级产物，无归因数据）」随之删除。
    """
    import html as _html

    stock_pool = list(getattr(ctx, "stock_pool", []) or [])
    codes = "、".join(stock_pool) if stock_pool else "（未指定标的）"
    banner = (
        "本绩效归因报告为降级产物：未检测到交易记录"
        "（EXECUTION 阶段无目标权重文件，未产生任何成交）。"
        "以下仅作占位说明，不含归因数据。如需完整归因，请先执行组合优化并生成交易。"
    )
    html_doc = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="simulation_only" content="true">
<title>绩效归因报告（降级）</title>
<style>
body{{font-family:-apple-system,"PingFang SC",sans-serif;margin:40px;color:#333;}}
.notice{{background:#fff7e6;border:1px solid #ffd591;padding:16px 20px;border-radius:8px;}}
h1{{font-size:22px;}}
code{{background:#f5f5f5;padding:2px 6px;border-radius:4px;}}
.jm-disclaimer{{margin-top:24px;padding:16px 20px;background:#f6f6f6;border:1px solid #e0e0e0;border-radius:8px;font-size:13px;line-height:1.7;color:#555;}}
.jm-disclaimer-title{{font-weight:600;color:#333;margin-bottom:6px;}}
.jm-footer{{margin-top:16px;color:#888;font-size:12px;line-height:1.6;}}
</style>
</head>
<body>
<h1>绩效归因报告</h1>
<div class="notice">
  <p><strong>⚠️ 降级报告（无交易记录）</strong></p>
  <p>{_html.escape(banner)}</p>
  <p>标的池：<code>{_html.escape(codes)}</code></p>
  <p>账本路径：<code>{_html.escape(str(ledger_path))}</code></p>
</div>

<div class="jm-disclaimer">
  <div class="jm-disclaimer-title">⚠️ 免责声明</div>
  <p>本降级报告由 JingniTrader 自动生成。本报告<strong>仅为模拟环境下的策略回测与绩效归因记录</strong>，
  所有业绩指标均来自<strong>仅模拟</strong>撮合结果，<strong>绝不下单</strong>、不对接任何真实经纪账户或实盘资金。</p>
  <p>本报告<strong>不构成投资建议</strong>，亦不构成任何证券的买卖要约或操作指令。归因结论基于历史/模拟数据，
  历史业绩不代表未来收益，模拟环境与真实市场在流动性、冲击成本、撮合机制上存在差异。</p>
  <p>本报告为<strong>降级产物（无交易记录）</strong>，不含归因数据，仅供流程完整性说明，不应作为任何决策依据。
  实盘交易有风险，请结合自身风险承受能力独立判断。</p>
</div>

<footer class="jm-footer">
  <div>© 2026 JingniTrader · 惊泥科技</div>
  <div>本报告为模拟环境产物，仅供学习研究用途，不构成投资建议。</div>
</footer>
</body>
</html>
"""
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html_doc)
    # 同步落盘 report_data.json（供 reports-engine 元数据读取，保持一致结构）
    try:
        _report_dir = os.path.dirname(output_path)
        report_data = {
            "report_type": "attribution",
            "generated_at": datetime.now().isoformat(),
            "degraded": True,
            "degrade_reason": "无交易记录",
            "metrics": {},
            "tx_stats": {},
            "rt_stats": {},
            "llm_status": "skipped",
        }
        with open(os.path.join(_report_dir, "report_data.json"), "w", encoding="utf-8") as f:
            json.dump(report_data, f, ensure_ascii=False, indent=2, default=str)
    except Exception:
        pass


def _build_data_lineage(
    analyzer,
    ledger_path: str,
    round_flags: Dict[str, Any],
) -> Dict[str, Any]:
    """W7（§3.1 / §5.6）：构造首屏**数据血缘卡**的 6 项强制字段。

    与旧 `_build_backfill_notice` 的根本差别：旧函数是「0 成交时才出的红色横幅」，
    本函数是「**每次都出**的中性血缘卡」——P0 的根因不是"用了全量数据"，而是
    "用了全量却不声明"。把口径写在首屏，全量就是投顾真正要的东西（§1.3）。

    六项强制字段（缺一即 raise，不留空/不填 0/不填"—"，§3.2 规则 3）：
        ① 口径标签   ② 数据窗口   ③ 窗口内成交笔数（买 M / 卖 K）
        ④ 本轮新增   ⑤ 数据源路径 + sha256 前 8 位   ⑥ 生成时间（本地时区）

    参数:
        analyzer:    已 load 的 AttributionAnalyzer（records = 过滤后窗口，
                     all_records = 过滤前全量，new_fills = 本轮新增）
        ledger_path: 账本绝对路径（血缘卡的"数据源"）
        round_flags: inspect_execution_round(..., ledger_path=...) 的结果
    返回:
        血缘卡字段 dict（供模板渲染）
    异常:
        DataLineageIncomplete：任一必填字段取不到 → 整份报告 skip（上层按契约处理）
    """
    scope = round_flags.get("scope") or "account"
    run_id = str(round_flags.get("run_id") or "")

    # ① 口径标签（最醒目 badge）——标题也带口径，故此处恒可定
    if scope == "run":
        if not run_id:
            raise DataLineageIncomplete("血缘卡字段缺失：scope='run' 但 run_id 未声明（不猜值、不留空）")
        scope_label = f"本轮切片（run_id={run_id}）"
    else:
        scope_label = "账户全量累计"

    window_records = list(getattr(analyzer, "records", None) or [])
    if not window_records:
        raise DataLineageIncomplete("血缘卡字段缺失：窗口内成交 0 笔 —— 不得出带数字的归因报告")

    # ② 数据窗口（trade_date 最小 ~ 最大）
    dates = sorted({str(r.get("trade_date", "") or "") for r in window_records} - {""})
    if not dates:
        raise DataLineageIncomplete("血缘卡字段缺失：窗口内记录均无 trade_date（不填占位日期）")

    # ③ 窗口内成交笔数（买 M / 卖 K）
    window_buys = sum(1 for r in window_records if r.get("side") == "buy")
    window_sells = sum(1 for r in window_records if r.get("side") == "sell")

    # ④ 本轮新增（run_id 精确匹配；账本可读则恒可算）
    new_fills = round_flags.get("new_fills")
    if new_fills is None:
        new_fills = getattr(analyzer, "new_fills", None)
    if new_fills is None:
        raise DataLineageIncomplete("血缘卡字段缺失：本轮新增笔数不可得（账本不可读）")

    # ⑤ 数据源路径 + 指纹（前 8 位）
    src = os.path.abspath(str(ledger_path or ""))
    if not src or not os.path.isfile(src):
        raise DataLineageIncomplete(f"血缘卡字段缺失：数据源路径不可得 {ledger_path!r}")
    try:
        digest = hashlib.sha256(Path(src).read_bytes()).hexdigest()[:8]
    except Exception as e:  # noqa: BLE001 指纹算不出同样属"字段缺失"
        raise DataLineageIncomplete(f"血缘卡字段缺失：数据源指纹计算失败 {src} - {e}") from e

    return {
        "scope": scope,
        "scope_label": scope_label,
        "run_id": run_id,
        "window_start": dates[0],
        "window_end": dates[-1],
        "window_fills": len(window_records),
        "window_buys": window_buys,
        "window_sells": window_sells,
        "new_fills": int(new_fills),
        "source_path": src,
        "source_sha256": digest,
        # ⑥ 生成时间（本地时区）
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }


def _build_backfill_notice(analyzer, tx_stats: Dict[str, Any], round_flags: Dict[str, Any]) -> Dict[str, Any] | None:
    """F1 红色横幅（W7 §3.3 **降级为异常专用**）：仅在「口径不一致」时触发。

    正常路径（account 全量 + 血缘卡声明）下**不再出现**——0 成交是事实不是错误，
    红色会让投顾的第一反应是"系统坏了"（§2.3 硬要求 1）。
    仅当 `inspect_execution_round` 判定口径不一致（如声明 run 却渲染了全量/更多）
    时才出，红色 = 异常，与中性血缘卡视觉分层。

    ⚠️ **已归档（OPEN-2026-0831-35）：本通道按当前架构不可达。**
    判据 `window_fills != new_fills` 的两项由**同一个 run_id 相等谓词**算出，
    结构上恒等（56 组穷举无一为真），故本函数在生产路径上恒返回 None。
    函数本身仍由 `test_llm_prompt_carries_backfill_scope` 等单测以合成 notice
    直接覆盖，非死代码；**不可达的只是端到端触发路径**。
    """
    if not round_flags.get("show_backfill_notice"):
        return None

    scope = round_flags.get("scope") or "account"
    reason = (
        f"口径不一致：声明 scope={scope}，实际窗口内 {round_flags.get('window_fills')} 笔"
        f"与本轮新增 {round_flags.get('new_fills')} 笔不吻合"
    )

    records = getattr(analyzer, "records", None) or []
    dates = sorted({str(r.get("trade_date", "") or "") for r in records} - {""})
    n_fills = tx_stats.get("total_trades")
    if n_fills is None:
        n_fills = len(records)

    return {
        "reason": reason,
        "n_fills": int(n_fills or 0),
        "start_date": dates[0] if dates else "",
        "end_date": dates[-1] if dates else "",
    }


def render(data: Dict[str, Any], ctx, output_path: str) -> str:
    """渲染绩效归因报告。

    参数:
        data: 按 requires 收集的产物（含 "EXECUTION" 路径）
        ctx:  Context 对象
        output_path: 输出 HTML 路径
    """
    # 1. 定位 EXECUTION 产物
    execution_artifact = ctx.get_artifact("EXECUTION") if hasattr(ctx, "get_artifact") else None
    if not execution_artifact:
        raise RuntimeError("未找到 EXECUTION 产物，无法生成绩效归因报告。请先执行模拟/实盘交易。")

    # 1.1 账本路径**先行解析**（W7）：N2 判据要按账本实际内容算窗口/本轮新增，
    # 路径推导统一走 attribution_ledger_path 单一事实源（OPEN-2026-0828-06）。
    # 此前此处用 `dirname(artifact) if isfile else artifact`——EXECUTION 降级时
    # artifact 指向未生成的 trade_log.jsonl，两个分支都为假，拼出
    # `trade_log.jsonl\ledger.jsonl` 畸形路径，归因报告第 4 步必失败。
    ledger_path = resolve_ledger_path(execution_artifact)
    trade_log_path = resolve_trade_log_path(execution_artifact)

    # 1.2 本轮成交状态 + 归因窗口（W1 立 / W7 改窗口声明制；与 engine 侧同判据）
    _ctx_meta = getattr(ctx, "metadata", {}) or {}
    round_flags = inspect_execution_round(_ctx_meta.get("EXECUTION"), ledger_path=ledger_path)
    # W7：scope 由调用方显式声明（metadata['EXECUTION']['attribution_scope']，
    # 缺省 "account"）；缺省时 engine 侧已 WARN 留痕，此处只消费不再重复判。
    _scope = round_flags.get("scope") or "account"
    _run_id = str(round_flags.get("run_id") or "")

    # 1.3 N2（W7 收窄判据）：窗口内无成交 → 不产出归因报告。
    # 「没有数据」远好于「一份看起来正常的错数据」，这条产品判断不变；
    # 变的是：账本非空 + 本轮 0 成交**不再** skip（定时任务空转由此终结，§2）。
    #
    # 判据（与 engine 侧同源，勿各自实现，四选一即拦）：
    #   ① scope=run 且本轮新增 0；② 窗口内 0 笔；③ degraded=True（§4.1：
    #      不可信的口径下不许出任何带数字的报告）；④ scope 未声明且无法推导窗口。
    #
    # 引擎侧（`_run_plugin_enhanced`）已先拦一道并按 skipped 契约返回；此处是兜底，
    # 覆盖**直调插件**的路径（如 scripts/gen_attribution_report.py）——那条路径
    # 同样不得产出报告、不得读历史账本。
    if round_flags["no_fill_in_window"]:
        logger.warning(
            "attribution 插件拒绝渲染：窗口内无成交（scope=%s, run_id=%s, degraded=%s, 窗口内 %s 笔, 本轮新增 %s 笔）",
            _scope,
            _run_id,
            round_flags["degraded"],
            round_flags["window_fills"],
            round_flags["new_fills"],
        )
        raise RuntimeError(
            "窗口内无成交记录可归因：scope=%s（run_id=%s，窗口内 %s 笔，本轮新增 %s 笔）"
            "，已跳过绩效归因报告生成（W7：不可信/无数据的口径不出带数字的报告）。"
            % (
                _scope,
                _run_id or "未声明",
                round_flags["window_fills"],
                round_flags["new_fills"],
            )
        )

    # 以下按账本内容判定的分支，服务的是**契约未声明**的老路径
    # （metadata 缺失 → N2 不拦 → 行为与 W1 之前一致）。
    # 契约一旦声明，判空已在上方 N2 完成，故此处不再重复按契约字段判空
    # （重复分支不可达，留着会让人误判"这里还拦了一道"）。
    if not os.path.exists(ledger_path):
        # 不击穿管线：账本缺失（EXECUTION 降级且空账本未落到预期位置）时
        # 生成降级报告，与 ledger 为空的处理保持一致（OPEN-2026-0815-03 意图）。
        logger.warning(f"ledger 文件不存在，生成降级归因报告（仅提示，无归因数据）: {ledger_path}")
        _render_empty_attribution(output_path, ctx, ledger_path)
        return output_path

    # 2. 初始化分析器（W7：口径由调用方声明，过滤只在 analyzer.load() 发生一次）
    analyzer = AttributionAnalyzer(ledger_path, trade_log_path, scope=_scope, run_id=_run_id or None)
    if not analyzer.load():
        # OPEN-2026-0815-03：EXECUTION 降级为空账本（无交易产物）时，归因报告
        # 不再抛错中断，而是生成「降级报告」清晰标注无交易记录，保证管线不报错中断。
        # W7：scope=run 且本轮 0 笔时同样落到这里（窗口内无成交）。
        logger.warning("ledger 为空或窗口内无交易记录，生成降级归因报告（仅提示，无归因数据）")
        _render_empty_attribution(output_path, ctx, ledger_path)
        return output_path

    records_count = len(analyzer.records) if hasattr(analyzer, "records") else 0
    if records_count == 0:
        logger.warning("ledger 无成交记录，生成降级归因报告（仅提示，无归因数据）")
        _render_empty_attribution(output_path, ctx, ledger_path)
        return output_path

    analyzer.build_round_trips()

    # 3. 提取分析数据
    tx_stats = analyzer.get_transaction_stats()
    # 3.0 W7：首屏数据血缘卡（**每次都出**；任一必填字段取不到 → raise 由上层 skip）
    data_lineage = _build_data_lineage(analyzer, ledger_path, round_flags)
    # 本轮新增成交明细（run_id 精确匹配；空 run_id → 空列表 → 模板出中性声明）
    _new_fill_records = (
        [r for r in (getattr(analyzer, "all_records", None) or []) if str(r.get("run_id", "") or "") == _run_id]
        if _run_id
        else []
    )
    # 3.1 F1 红色横幅（W7 §3.3 降级为异常专用：仅在"口径不一致"时触发）
    backfill_notice = _build_backfill_notice(analyzer, tx_stats, round_flags)
    rt_stats = analyzer.get_round_trip_stats()
    pnl_by_stock = analyzer.get_pnl_by_stock()
    exec_quality = analyzer.get_execution_quality()
    stress_perf = analyzer.get_stress_period_performance()
    consecutive = analyzer.get_consecutive_stats()
    # Brinson-Fachler 三因素归因（2026-10-13 接线：此前唯一实现零引用未接线，
    # 文档却承诺该功能）。数据不足时为 None → 模板出中性声明，不编数字。
    brinson = analyzer.get_brinson_attribution()

    # 4. 生成图表
    generator = ReportGenerator(
        title=("绩效归因报告（账户全量）" if _scope == "account" else f"绩效归因报告（本轮切片 · run_id={_run_id}）")
    )
    charts: List[str] = []

    # 净值曲线
    # W7 §5.3：净值基于账户级 nav_after 快照，**恒用全量**；scope=run 时整段省略
    # （get_nav_series 已在 run 口径下返回空序列，此处不再渲染，与压力期同口径）。
    nav_series = analyzer.get_nav_series()
    metrics = {}
    if not nav_series.empty:
        equity_curve = pd.DataFrame(
            {
                "date": nav_series.index,
                "equity": nav_series.values,
            }
        )
        equity_chart = generator.make_equity_chart(equity_curve)
        if equity_chart:
            charts.append(equity_chart)

        # 月度热力图
        if INCLUDE_HEATMAP:
            heatmap = generator.make_monthly_heatmap(equity_curve)
            if heatmap:
                charts.append(heatmap)

        # 计算绩效指标
        metrics = generator.calc_performance_metrics(equity_curve)

    # 按标的盈亏图
    if pnl_by_stock is not None and not pnl_by_stock.empty:
        pnl_chart = make_pnl_by_stock_chart(pnl_by_stock, CHART_THEME)
        if pnl_chart:
            charts.append(pnl_chart)

    # Round-trip 散点图
    if analyzer.round_trips:
        rt_chart = make_round_trip_scatter(analyzer.round_trips, CHART_THEME)
        if rt_chart:
            charts.append(rt_chart)

    # 5. 构建 HTML
    html = build_attribution_html(
        metrics=metrics,
        tx_stats=tx_stats,
        rt_stats=rt_stats,
        pnl_by_stock=pnl_by_stock,
        exec_quality=exec_quality,
        stress_perf=stress_perf,
        consecutive=consecutive,
        charts=charts,
        round_trips=analyzer.round_trips,
        chart_theme=CHART_THEME,
        backfill_notice=backfill_notice,
        data_lineage=data_lineage,
        new_fill_records=_new_fill_records,
        brinson=brinson,
    )

    # 6. 写入文件
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html)

    # 7. 准备 LLM prompt
    # W1/F1：口径同步到 LLM 章节——notice 非 None 时强制「历史账本回溯」口径，
    # 避免页头写"非本轮绩效"、下面解读却按本轮绩效叙述的自相矛盾。
    llm_prompts = {
        "attribution": build_attribution_llm_prompt(rt_stats, pnl_by_stock, exec_quality, stress_perf, backfill_notice)
    }

    # 8. 尝试调用 LLM
    llm_status = "skipped"
    llm_responses: Dict[str, Any] = {}
    try:
        from scripts.llm_client import generate_analysis, is_available

        if is_available():
            resp = generate_analysis(llm_prompts["attribution"])
            if resp:
                llm_responses["attribution"] = resp
                llm_status = "success"
            else:
                llm_status = "failed"
    except Exception:
        llm_status = "failed"

    # 9. 替换占位符
    inject_attribution_analysis(output_path, llm_responses, llm_prompts, backfill_notice)

    # 10. 落盘 report_data.json（与 reports-engine 归因路由读取一致，供元数据使用）
    try:
        _report_dir = os.path.dirname(output_path)
        report_data = {
            "report_type": "attribution",
            "generated_at": datetime.now().isoformat(),
            "metrics": metrics,
            "tx_stats": tx_stats,
            "rt_stats": rt_stats,
            "llm_status": llm_status,
            # P1-5（REQ-2026-1017 开发者反馈）：llm_prompts 必须随本文件落盘——
            # _run_plugin_enhanced 归因路由的 metadata 回填读的就是本文件的
            # llm_prompts 键；漏写则回填端永远落到空结构（反馈实测的断链根因）。
            "llm_prompts": llm_prompts,
        }
        data_path_out = os.path.join(_report_dir, "report_data.json")
        with open(data_path_out, "w", encoding="utf-8") as f:
            json.dump(report_data, f, ensure_ascii=False, indent=2, default=str)
    except Exception:
        pass

    # 11. 返回 HTML（重新读取注入后的内容）
    with open(output_path, encoding="utf-8") as f:
        return f.read()
