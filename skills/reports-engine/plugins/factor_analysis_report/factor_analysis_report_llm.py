"""因子分析报告 — 深度解读（自包含 LLM 四件套，对齐 attribution_llm.py）。

机制：render → build prompt（真值快照 + 防幻觉规则）→ llm_client.generate_analysis
→ 占位符替换 + 规则兜底；章节永不空白。

数据源（render.py 已聚合的 metrics_list 全量）：
  每因子: ic_mean / ic_ir / long_short_sharpe / long_short_return /
          avg_turnover_top_quantile / suggested_verdict(ACCEPT/REVIEW/REJECT)
  汇总: accept_count / review_count / 因子总数 / |IC|>0.02 计数 / IC 绝对值 Top3
"""

from __future__ import annotations

import logging
import re
from typing import Any, Dict, List

from scripts.deep_analysis_common import (
    DeepAnalysisReport,
    DeepAnalysisPoint,
    render_deep_analysis_attribution_html,
)

logger = logging.getLogger("reports-engine.plugins.factor_llm")

PLACEHOLDER = "<!--LLM_FACTOR_ANALYSIS_PLACEHOLDER-->"
SECTION_TITLE = "深度解读"

RESPONSE_SCHEMA = {
    "factor_score": "float[0,100]",
    "overall_assessment": "str（一句话总评）",
    "icir_distribution_analysis": "str（要点1: IC/ICIR 分布统计，一句话结论）",
    "top_factor_analysis": "str（要点2: Top2-3 因子方向性解读，一句话结论）",
    "turnover_capacity_note": "str（要点3: 换手率/容量提示，一句话结论）",
    "risk_factors": "str（风险提示：REVIEW/REJECT 处置）",
}


def _safe(v: float | None, nd: int = 4) -> str:
    if v is None:
        return "数据暂缺"
    return f"{v:.{nd}f}"


def build_factor_analysis_llm_prompt(
    metrics_list: List[Dict[str, Any]],
    accept_count: int,
    review_count: int,
) -> Dict[str, Any]:
    """构建因子分析深度解读 LLM prompt（真值快照 + 防幻觉规则）。"""
    system_prompt = (
        "你是一位专业的量化因子研究员。请根据以下因子分析（alphalens）真值快照，"
        "生成一份结构化的因子面深度解读。\n"
        "硬性规则（防幻觉）：\n"
        "1. 仅引用下方真值快照中的指标（ic_mean/ic_ir/long_short_sharpe/"
        "long_short_return/avg_turnover_top_quantile/suggested_verdict）；\n"
        "2. 每条解读要点输出**一句话结论**（引用真值数值 + 研究判断/建议），"
        "不使用【信号】【依据】【动作】标签；\n"
        "3. 缺失字段直接写「数据暂缺」，不得用默认值冒充；\n"
        "4. 不输出任何因子交易信号或下单建议。\n"
        "请以 JSON 格式返回，包含以下字段：\n"
        '{"factor_score": 0-100 整数, "overall_assessment": "一句话总评", '
        '"icir_distribution_analysis": "因子有效性总评", "top_factor_analysis": "Top因子解读", '
        '"turnover_capacity_note": "换手率与容量提示", "risk_factors": "风险提示"}'
    )

    lines = ["=== 因子分析真值快照（alphalens metrics）==="]
    total = len(metrics_list)
    lines.append(f"因子总数: {total}")
    lines.append(f"ACCEPT: {accept_count} ｜ REVIEW: {review_count}")
    ic_valid = sum(1 for m in metrics_list if abs(m.get("ic_mean", 0)) > 0.02)
    lines.append(f"|IC|>0.02 因子数: {ic_valid}")

    top3 = sorted(metrics_list, key=lambda x: abs(x.get("ic_mean", 0)), reverse=True)[:3]
    lines.append("\n=== 全部因子指标 ===")
    for i, m in enumerate(metrics_list):
        lines.append(
            f"[{i + 1}] {m.get('factor', '?')} | verdict={m.get('suggested_verdict', '?')} | "
            f"ic_mean={_safe(m.get('ic_mean'))} ic_ir={_safe(m.get('ic_ir'))} "
            f"ls_sharpe={_safe(m.get('long_short_sharpe'))} "
            f"ls_return={_safe(m.get('long_short_return'))} "
            f"top_turnover={_safe(m.get('avg_turnover_top_quantile'))}"
        )
    lines.append("\n=== IC 绝对值 Top3 因子 ===")
    for m in top3:
        lines.append(
            f"{m.get('factor', '?')}: |ic_mean|={_safe(abs(m.get('ic_mean', 0.0)))} "
            f"ic_ir={_safe(m.get('ic_ir'))} ls_return={_safe(m.get('long_short_return'))}"
        )

    return {
        "system_prompt": system_prompt,
        "user_prompt": "\n".join(lines),
        "response_schema": RESPONSE_SCHEMA,
    }


def _compute_rule_score(metrics_list: List[Dict[str, Any]], accept_count: int, review_count: int) -> float:
    """可复算规则评分（基础 50，clamp 0-100，对照 design.md §3.1）。"""
    score = 50.0
    total = len(metrics_list) or 1
    if accept_count > 0:
        score += min(30.0, accept_count * 10.0)
    reject = sum(1 for m in metrics_list if m.get("suggested_verdict") == "REJECT")
    if reject > 0:
        score -= 5
    ic_valid_ratio = sum(1 for m in metrics_list if abs(m.get("ic_mean", 0)) > 0.02) / total
    if ic_valid_ratio >= 0.5:
        score += 10
    elif ic_valid_ratio >= 0.3:
        score += 5
    icir_ratio = sum(1 for m in metrics_list if (m.get("ic_ir") or 0) > 0.3) / total
    if icir_ratio >= 0.3:
        score += 10
    elif icir_ratio >= 0.15:
        score += 5
    ls_ratio = sum(1 for m in metrics_list if (m.get("long_short_sharpe") or 0) > 0) / total
    if ls_ratio >= 0.5:
        score += 10
    turnovers = [
        m.get("avg_turnover_top_quantile") for m in metrics_list if m.get("avg_turnover_top_quantile") is not None
    ]
    if turnovers:
        median_to = sorted(turnovers)[len(turnovers) // 2]
        if median_to > 0.30:
            score -= 10
    strong = sum(1 for m in metrics_list if abs(m.get("ic_mean", 0)) > 0.1)
    if strong > 0:
        score += 5
    return max(0.0, min(100.0, score))


def _compute_direction(metrics_list: List[Dict[str, Any]], accept_count: int, review_count: int) -> str:
    """因子面状态枚举（design.md §3.1，禁止自由造词）。"""
    total = len(metrics_list) or 1
    accept_ratio = accept_count / total
    has_reject = any(m.get("suggested_verdict") == "REJECT" for m in metrics_list)
    has_risky = any((m.get("ic_ir") or 0) < 0 and abs(m.get("ic_mean", 0)) > 0.05 for m in metrics_list)
    # 优先级：需处置 > 可入池 > 观察期（design.md §3.1 枚举，禁止自由造词）
    if has_reject or has_risky:
        return "需处置"
    if accept_ratio >= 0.5:
        return "可入池"
    return "观察期"


def build_fallback_factor_analysis(prompt_data: Dict[str, Any]) -> Dict[str, Any]:
    """LLM 不可用时，从真值快照生成规则兜底解读（满足 G3 结构）。"""
    metrics_list = prompt_data.get("_metrics_list") or []
    accept_count = prompt_data.get("_accept_count", 0)
    review_count = prompt_data.get("_review_count", 0)

    if not metrics_list:
        # 无 metrics → 必填缺失最小解读（design.md §3.1，归因式一句话结论）
        return {
            "factor_score": 50,
            "overall_assessment": "因子有效性数据暂缺，暂无因子可评估。",
            "icir_distribution_analysis": "因子 metrics 暂缺，需先运行 factor-engine 生成 alphalens metrics 后再评估。",
            "top_factor_analysis": "Top 因子数据暂缺，建议运行 alphalens 重算后解读。",
            "turnover_capacity_note": "换手率数据暂缺，建议关注因子容量后再评估。",
            "risk_factors": "当前因子数据链路未闭环，暂不给出风险提示，建议先补齐数据。",
        }

    total = len(metrics_list)
    ic_valid = sum(1 for m in metrics_list if abs(m.get("ic_mean", 0)) > 0.02)
    top3 = sorted(metrics_list, key=lambda x: abs(x.get("ic_mean", 0)), reverse=True)[:3]
    hi_turn = max(
        (m.get("avg_turnover_top_quantile") for m in metrics_list if m.get("avg_turnover_top_quantile") is not None),
        default=0.0,
    )
    hi_turn_factor = next((m.get("factor") for m in metrics_list if m.get("avg_turnover_top_quantile") == hi_turn), "?")

    score = _compute_rule_score(metrics_list, accept_count, review_count)
    direction = _compute_direction(metrics_list, accept_count, review_count)

    tl_dr = (
        f"共分析 {total} 个因子，ACCEPT {accept_count} 个 / REVIEW {review_count} 个，"
        f"|IC|>0.02 的因子 {ic_valid} 个，因子面整体处于「{direction}」。"
    )

    p1_signal = (
        f"共分析 {total} 个因子，ACCEPT {accept_count} 个 / REVIEW {review_count} 个，|IC|>0.02 的因子 {ic_valid} 个。"
    )
    p1_action = "建议将因子库置于「观察期/可入池」管理，暂不直接入池建仓；优先对 IC 稳定因子做分组与正交化后再评估。"

    p2_signal = "；".join(
        f"因子 {m.get('factor')} 的 IC 均值 {_safe(m.get('ic_mean'))}"
        f"（{'正向' if (m.get('ic_mean') or 0) >= 0 else '负向'}），"
        f"ICIR {_safe(m.get('ic_ir'))}，多空收益 {_safe(m.get('long_short_return'))}"
        for m in top3
    )
    p2_action = "建议按 IC 稳定性纳入因子池或剔除，并在样本外复测后决定。"

    p3_signal = f"因子 {hi_turn_factor} 的 Top 换手率 {_safe(hi_turn)}，处于偏高/需关注水平。"
    p3_action = "建议评估实盘换手成本，必要时降低调仓频率或替换因子。"

    risk_note = (
        f"REVIEW/REJECT 因子占比较高（{review_count} 个），多空夏普为 0 或信号缺失的因子存在失效风险；"
        f"负 IC 因子存在风格反转风险。避免直接使用 REVIEW 因子建仓，"
        f"建议补充因子分组、正交化与拥挤度检测后再评估。"
    )

    return {
        "factor_score": score,
        "overall_assessment": tl_dr,
        # 归因式：一句话结论 = 事实（真值数值）+ 建议（action），不再输出【】三段式
        "icir_distribution_analysis": f"{p1_signal} {p1_action}",
        "top_factor_analysis": f"{p2_signal} {p2_action}",
        "turnover_capacity_note": f"{p3_signal} {p3_action}",
        "risk_factors": risk_note,
    }


def _resp_to_report(
    resp: Dict[str, Any], metrics_list: List[Dict[str, Any]], accept_count: int, review_count: int
) -> DeepAnalysisReport:
    points = [
        DeepAnalysisPoint(
            title="因子有效性总评",
            signal=_split_seg(resp.get("icir_distribution_analysis", ""), "信号"),
            basis=_split_seg(resp.get("icir_distribution_analysis", ""), "依据"),
            action=_split_seg(resp.get("icir_distribution_analysis", ""), "动作"),
        ),
        DeepAnalysisPoint(
            title="Top 因子解读",
            signal=_split_seg(resp.get("top_factor_analysis", ""), "信号"),
            basis=_split_seg(resp.get("top_factor_analysis", ""), "依据"),
            action=_split_seg(resp.get("top_factor_analysis", ""), "动作"),
        ),
        DeepAnalysisPoint(
            title="换手率与容量提示",
            signal=_split_seg(resp.get("turnover_capacity_note", ""), "信号"),
            basis=_split_seg(resp.get("turnover_capacity_note", ""), "依据"),
            action=_split_seg(resp.get("turnover_capacity_note", ""), "动作"),
        ),
    ]
    # 评分按真值快照规则重算（铁律：LLM 与兜底共用同一口径）
    rule_score = (
        _compute_rule_score(metrics_list, accept_count, review_count)
        if metrics_list
        else float(resp.get("factor_score", 50))
    )
    return DeepAnalysisReport(
        title=SECTION_TITLE,
        score=rule_score,
        score_label="因子面评分",
        direction=_compute_direction(metrics_list, accept_count, review_count),
        direction_label="因子面状态",
        tl_dr=resp.get("overall_assessment", ""),
        points=points,
        risk_note=resp.get("risk_factors", ""),
    )


def _split_seg(text: str, key: str) -> str:
    if not text:
        return ""
    mm = re.search(rf"【{key}】(.*?)(?=【|$)", text, re.DOTALL)
    return mm.group(1).strip() if mm else text.strip()


def render_factor_analysis_analysis(
    resp: Dict[str, Any], metrics_list: List[Dict[str, Any]], accept_count: int, review_count: int
) -> str:
    """将 LLM / 兜底响应渲染为深度解读 HTML 片段。

    归因式渲染（REQ-2026-08-14 方案 A）：h2 + llm-analysis-body 内 h4 分段
    一句话结论，无评分/方向 badge、无【】三段式。
    """
    report = _resp_to_report(resp, metrics_list, accept_count, review_count)
    return render_deep_analysis_attribution_html(report)


def run_factor_analysis_deep_analysis(metrics_list: List[Dict[str, Any]], accept_count: int, review_count: int) -> str:
    """因子分析深度解读主入口：LLM → 兜底，返回已渲染 HTML 片段。"""
    from scripts.llm_client import generate_analysis, is_available

    prompt = build_factor_analysis_llm_prompt(metrics_list, accept_count, review_count)
    prompt["_metrics_list"] = metrics_list
    prompt["_accept_count"] = accept_count
    prompt["_review_count"] = review_count

    resp = None
    if is_available():
        try:
            resp = generate_analysis(prompt)
        except Exception as e:  # noqa: BLE001
            logger.warning(f"因子 LLM 解读失败，走规则兜底: {e}")
            resp = None

    if not resp:
        resp = build_fallback_factor_analysis(prompt)

    return render_factor_analysis_analysis(resp, metrics_list, accept_count, review_count)


def inject_factor_analysis_analysis(
    html_path: str, metrics_list: List[Dict[str, Any]], accept_count: int, review_count: int
) -> None:
    """将因子深度解读注入 HTML（替换占位符）。"""
    try:
        with open(html_path, encoding="utf-8") as f:
            html_content = f.read()
    except Exception as e:
        logger.warning(f"读取因子报告失败，跳过深度解读注入: {e}")
        return

    if PLACEHOLDER not in html_content:
        return

    deep_html = run_factor_analysis_deep_analysis(metrics_list, accept_count, review_count)
    html_content = html_content.replace(PLACEHOLDER, deep_html)
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(html_content)
    logger.info(f"因子深度解读已注入: {html_path}")
