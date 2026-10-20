"""绩效归因 LLM 解读（阶段 B：从 engine.py 迁入插件，自包含）。

包含：
- build_attribution_llm_prompt：构建归因 LLM prompt
- build_fallback_attribution：LLM 不可用时的规则兜底解读
- render_attribution_analysis：渲染归因解读 HTML
- inject_attribution_analysis：将解读注入报告（替换占位符）
"""

from __future__ import annotations

import html as _html_lib
import logging
import re
from typing import Any, Dict

import pandas as pd

logger = logging.getLogger("reports-engine.plugins.attribution_llm")


# ── W1/F1 → W7：口径声明前缀（与页头横幅同源话术）──────────────────────
# 为什么 LLM 章节也必须同步口径：页头横幅声明了口径，若下面的 LLM 解读仍按
# 「本轮绩效」口吻叙述，报告就**自相矛盾**——而 LLM 章节恰恰是用户最会读的部分。
# 只读解读、不看横幅的用户会拿到完全错误的印象，比不标注更危险（止血止一半等于
# 没止）。故此处与页头共用同一套措辞。
#
# ⚠️ W7（R4，2026-09-01）措辞重写：F1 通道的语义已由「本轮无成交 → 历史账本回溯」
# **收窄为「口径不一致」**（§3.3；不可达性见台账 `OPEN-2026-0831-35`）。旧文案
# 「本轮无成交 —— 以下为历史账本回溯，非本轮绩效」在新语义下是**假话**：
# 本通道仅在 `scope=="run"` 且 `window_fills != new_fills` 时触发，而 scope=run
# 进入渲染前已由 N2 判据①排除 `new_fills == 0` —— 即**触发时本轮必有成交**。
# 故横幅/标题/LLM 三处一律改为口径相对化表述，不再写「本轮无成交」。
BACKFILL_SCOPE_PREFIX = "【口径不一致 · 勿按声明口径解读】"


def _backfill_scope_lines(backfill_notice: dict | None) -> str:
    """口径声明文案（LLM prompt 与规则兜底解读共用，避免两处措辞漂移）。

    参数:
        backfill_notice: render.py 的 `_build_backfill_notice()` 产出；None 表示无需标注。
    返回:
        口径声明字符串；无需标注时为空串。
    """
    if not backfill_notice:
        return ""
    n_fills = int(backfill_notice.get("n_fills", 0) or 0)
    start = str(backfill_notice.get("start_date", "") or "—")
    end = str(backfill_notice.get("end_date", "") or "—")
    reason = str(backfill_notice.get("reason", "") or "口径不一致：未提供原因")
    return f"{reason}。共 {n_fills} 笔成交，区间 {start} ~ {end}；该数据窗口与报告声明的口径不一致，不代表纯本轮绩效。"


def build_attribution_llm_prompt(
    rt_stats: dict,
    pnl_by_stock: pd.DataFrame,
    exec_quality: dict,
    stress_perf: dict,
    backfill_notice: dict | None = None,
) -> dict:
    """构建绩效归因 LLM prompt

    参数:
        backfill_notice: W7 口径标注数据（None = 正常轮次，按报告声明的口径）。
            非 None 时（**仅「口径不一致」场景**，§3.3 / 台账 `OPEN-2026-0831-35`）
            在 system/user prompt 顶部追加口径约束，强制 LLM 按「窗口内全部成交」
            口径表述，不得把窗口数据称作本轮/本期业绩。
    """
    system_prompt = (
        "你是一位专业的量化投资绩效分析师。请根据以下绩效归因数据，"
        "生成一份结构化的绩效归因分析报告。要求：\n"
        "1. 分析盈亏的主要来源（按标的/按持仓时间/按交易方向）\n"
        "2. 评估交易执行质量（费用占比/滑点）\n"
        "3. 识别交易模式中的优势与不足\n"
        "4. 给出具体的改进建议\n"
        "请以 JSON 格式返回，包含以下字段：\n"
        '{"overall_summary": "总体评价", "pnl_source_analysis": "盈亏来源分析", '
        '"execution_quality_analysis": "执行质量分析", "pattern_analysis": "交易模式分析", '
        '"improvement_suggestions": "改进建议", "risk_assessment": "风险评估"}'
    )

    scope = _backfill_scope_lines(backfill_notice)
    if scope:
        # 口径约束置于 system prompt **最前**：优先级高于后续所有写作要求，
        # 避免模型先入为主地把账本数据读成"本轮绩效"。
        system_prompt = (
            "【数据口径约束（优先级最高，必须严格遵守）】\n"
            f"{scope}\n"
            "因此：\n"
            "① 所有分析、评价与改进建议一律按「窗口内全部成交」口径表述 —— "
            "该窗口含非本轮的历史账本记录，与报告声明的口径**不一致**，"
            "不代表纯本轮绩效；\n"
            "② 严禁将其描述为本轮/本期/本次的业绩、表现或绩效，"
            "也不得作为本轮业绩对外披露的依据；\n"
            "③ 涉及时间指涉时统一写「历史账本区间」或「回溯区间」，"
            "不写「本轮」「本期」「近期」。\n\n"
        ) + system_prompt

    # 构建用户 prompt
    parts = []
    if scope:
        parts.append("=== 数据口径（必读）===")
        parts.append(scope)
        parts.append("请按「窗口内全部成交」口径分析，不得表述为本轮/本期业绩。")
        parts.append("")
        parts.append("以下为窗口内全部成交数据（含非本轮记录）：")
    if rt_stats:
        parts.append("=== Round-Trip 统计 ===")
        parts.append(f"闭环交易数: {rt_stats.get('total_round_trips', 0)}")
        parts.append(f"胜率: {rt_stats.get('win_rate', 0) * 100:.1f}%")
        parts.append(f"总净盈亏: {rt_stats.get('total_net_pnl', 0):,.2f}")
        parts.append(f"盈亏比: {rt_stats.get('profit_factor', 0):.2f}")
        parts.append(f"平均持仓天数: {rt_stats.get('avg_holding_days', 0):.1f}")

    if pnl_by_stock is not None and not pnl_by_stock.empty:
        parts.append("\n=== 按标的盈亏（前10） ===")
        for _, row in pnl_by_stock.head(10).iterrows():
            parts.append(
                f"{row['code']}: 盈亏={row['total_pnl']:,.2f}, "
                f"交易次数={row['trade_count']}, 胜率={row['win_rate']:.1f}%, "
                f"平均收益={row['avg_return_pct']:.2f}%"
            )

    if exec_quality:
        parts.append("\n=== 执行质量 ===")
        parts.append(f"总成交额: {exec_quality.get('total_turnover', 0):,.2f}")
        parts.append(f"成本占比: {exec_quality.get('cost_ratio_bps', 0):.2f} bps")
        parts.append(f"滑点占比: {exec_quality.get('slippage_ratio_bps', 0):.2f} bps")

    if stress_perf:
        parts.append("\n=== 压力期表现 ===")
        for name, data in stress_perf.items():
            parts.append(f"{name}: 收益={data['return_pct']:.2f}%, 回撤={data['max_drawdown_pct']:.2f}%")

    return {
        "system_prompt": system_prompt,
        "user_prompt": "\n".join(parts),
    }


def build_fallback_attribution(
    prompt_data: Dict[str, Any],
    backfill_notice: dict | None = None,
) -> Dict[str, Any]:
    """LLM 不可用时，生成规则兜底绩效归因解读

    参数:
        backfill_notice: W7 口径标注数据（None = 正常轮次）。
            非 None 时（**仅「口径不一致」场景**），兜底文案的时间指涉由
            「本期交易」改为「窗口内成交」，并在总体评价前置口径标记——
            LLM 不可用时走的正是这条规则兜底路径，若此处仍写「本期交易」，
            用户读到的就是"本轮绩效"口吻（与页头声明自相矛盾）。
    """
    user_prompt = prompt_data.get("user_prompt", "")
    scope = _backfill_scope_lines(backfill_notice)
    # 时间指涉口径：口径不一致场景下不得用「本期」（会被读作本轮绩效）
    period = "窗口内成交" if scope else "本期交易"
    scope_prefix = BACKFILL_SCOPE_PREFIX if scope else ""

    # 从 prompt 中提取关键数据
    win_rate_match = re.search(r"胜率:\s*([\d.]+)%", user_prompt)
    win_rate = float(win_rate_match.group(1)) if win_rate_match else 0

    pnl_match = re.search(r"总净盈亏:\s*([-\d,.]+)", user_prompt)
    total_pnl = float(pnl_match.group(1).replace(",", "")) if pnl_match else 0

    pf_match = re.search(r"盈亏比:\s*([\d.]+)", user_prompt)
    profit_factor = float(pf_match.group(1)) if pf_match else 0

    cost_match = re.search(r"成本占比:\s*([\d.]+)\s*bps", user_prompt)
    cost_bps = float(cost_match.group(1)) if cost_match else 0

    # 规则生成
    if total_pnl > 0:
        overall = f"{period}整体盈利，总净盈亏 {total_pnl:,.2f} 元，胜率 {win_rate:.1f}%。"
    elif total_pnl < 0:
        overall = f"{period}整体亏损，总净盈亏 {total_pnl:,.2f} 元，胜率 {win_rate:.1f}%。"
    else:
        overall = f"{period}盈亏基本持平。"
    overall = scope_prefix + overall

    if profit_factor > 1.5:
        pnl_analysis = f"盈亏比 {profit_factor:.2f}，盈利交易的规模显著大于亏损交易，风险控制良好。"
    elif profit_factor > 1.0:
        pnl_analysis = f"盈亏比 {profit_factor:.2f}，略高于1，盈利略大于亏损，有改善空间。"
    else:
        pnl_analysis = f"盈亏比 {profit_factor:.2f}，低于1，亏损交易规模大于盈利，需加强止损管理。"

    if cost_bps > 30:
        exec_analysis = f"交易成本占比 {cost_bps:.2f} bps，偏高，建议减少交易频率或优化下单方式。"
    elif cost_bps > 10:
        exec_analysis = f"交易成本占比 {cost_bps:.2f} bps，适中，处于合理范围。"
    else:
        exec_analysis = f"交易成本占比 {cost_bps:.2f} bps，较低，执行效率良好。"

    if win_rate > 60:
        pattern = f"胜率 {win_rate:.1f}%，交易胜率较高，说明选股策略有一定的有效性。"
    elif win_rate > 40:
        pattern = f"胜率 {win_rate:.1f}%，胜率中等，建议结合盈亏比综合评估策略效果。"
    else:
        pattern = f"胜率 {win_rate:.1f}%，胜率偏低，建议优化入场条件或增加过滤条件。"

    suggestions = []
    if profit_factor < 1.5:
        suggestions.append("建议设置更严格的止损规则，控制单笔亏损规模。")
    if cost_bps > 20:
        suggestions.append("建议减少短线交易频率，降低交易成本对收益的侵蚀。")
    if win_rate < 50:
        suggestions.append("建议增加入场信号过滤条件，提高交易胜率。")
    if not suggestions:
        suggestions.append("当前策略表现稳定，建议持续监控并定期复盘。")

    if scope:
        risk_assessment = (
            f"{scope}该解读的数据窗口与报告声明的口径不一致，不代表纯本轮绩效，"
            "不构成未来收益保证，也不得作为本轮业绩对外披露；"
            "建议先核对口径声明与过滤实现后再行复盘。"
        )
    else:
        risk_assessment = "绩效归因基于历史交易数据，不构成未来收益保证。建议持续监控策略表现，及时调整。"

    return {
        "overall_summary": overall,
        "pnl_source_analysis": pnl_analysis,
        "execution_quality_analysis": exec_analysis,
        "pattern_analysis": pattern,
        "improvement_suggestions": " ".join(suggestions),
        "risk_assessment": risk_assessment,
    }


def render_attribution_analysis(resp: Dict[str, Any]) -> str:
    """渲染绩效归因 LLM 解读 HTML"""
    return (
        f'<div class="llm-analysis-body">'
        f"<h4>总体评价</h4><p>{_html_lib.escape(resp.get('overall_summary', ''))}</p>"
        f"<h4>盈亏来源分析</h4><p>{_html_lib.escape(resp.get('pnl_source_analysis', ''))}</p>"
        f"<h4>执行质量分析</h4><p>{_html_lib.escape(resp.get('execution_quality_analysis', ''))}</p>"
        f"<h4>交易模式分析</h4><p>{_html_lib.escape(resp.get('pattern_analysis', ''))}</p>"
        f"<h4>改进建议</h4><p>{_html_lib.escape(resp.get('improvement_suggestions', ''))}</p>"
        f"<h4>风险评估</h4><p>{_html_lib.escape(resp.get('risk_assessment', ''))}</p>"
        f"</div>"
    )


def inject_attribution_analysis(
    html_path: str,
    llm_responses: Dict[str, Any],
    llm_prompts: Dict[str, Any],
    backfill_notice: dict | None = None,
) -> None:
    """将 LLM 绩效归因解读注入 HTML 报告（替换占位符）

    参数:
        backfill_notice: W7 口径标注数据（透传给规则兜底解读，
            保证 LLM 不可用时兜底文案同样是「口径不一致」口径）。
    """
    with open(html_path, encoding="utf-8") as f:
        html_content = f.read()

    if "<!--LLM_ATTRIBUTION_PLACEHOLDER-->" in html_content:
        resp = llm_responses.get("attribution")
        if not resp:
            resp = build_fallback_attribution(llm_prompts.get("attribution", {}), backfill_notice)
        rendered = render_attribution_analysis(resp)
        html_content = html_content.replace("<!--LLM_ATTRIBUTION_PLACEHOLDER-->", rendered)
        with open(html_path, "w", encoding="utf-8") as f:
            f.write(html_content)
        logger.info(f"绩效归因解读已注入: {html_path}")
