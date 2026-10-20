"""组合优化报告 — 深度解读（自包含 LLM 四件套，对齐 backtest/factor_report_llm.py）。

机制：render → build prompt（真值快照 + 防幻觉 + 数据缺口感知）→
llm_client.generate_analysis → 占位符替换 + 规则兜底；章节永不空白。

数据缺口感知（CEO P2 拍板）：build prompt 时传入 data_gaps（各高级分析
章节的状态），数据缺失时输出「数据暂缺 + 已有数据最小解读」，且 no_score=True
（不猜分）。no_score 通过 DeepAnalysisReport.no_score 实现（底座已支持）。

数据源（render.py / portfolio_report.py 已聚合的真值，与生产契约一致）：
  - weights: {code: weight} 实际权重
  - metadata: {metrics{expected_return, volatility, sharpe_ratio, actual_turnover},
               optimization_method, num_assets, var_cvar{VaR, CVaR, confidence},
               constraint_check{max_single_weight: bool, weights_sum_one: bool},
               stop_signals{any_triggered, portfolio_stop{triggered, daily_return,
                           threshold, reason}, individual_stops{code: bool}}}
    （生产键为 constraint_check/stop_signals，见 portfolio-risk-engine/engine.py:622-629）
  - target_weights: 优化前目标权重（用于权重偏差）
  - data_gaps: {covariance: bool, efficient_frontier: bool, risk_contribution: bool,
               var_cvar: bool, optimization_compare: bool}（True=数据可用）
上述均为 render.py 已计算的同源数据，本模块经参数传入，不重复读文件。
"""

from __future__ import annotations

import logging
import re
from typing import Any, Dict

from scripts.deep_analysis_common import (
    DeepAnalysisReport,
    DeepAnalysisPoint,
    render_deep_analysis_attribution_html,
)

logger = logging.getLogger("reports-engine.plugins.portfolio_llm")

PLACEHOLDER = "<!--LLM_PORTFOLIO_ANALYSIS_PLACEHOLDER-->"
SECTION_TITLE = "深度解读"

RESPONSE_SCHEMA = {
    "portfolio_score": "float[0,100]（数据不足时省略）",
    "overall_assessment": "str（一句话总评）",
    "optimization_analysis": "str（要点1: 优化收益-风险改善总评，一句话结论）",
    "concentration_analysis": "str（要点2: 权重集中度与行业偏差，一句话结论）",
    "risk_metric_analysis": "str（要点3: VaR/CVaR 解读，一句话结论）",
    "compliance_analysis": "str（要点4: 约束合规与止损信号，一句话结论）",
    "risk_factors": "str（风险提示）",
}


def _fmt_pct(v: float | None) -> str:
    if v is None:
        return "数据暂缺"
    return f"{v * 100:.2f}%"


def _fmt_num(v: float | None, nd: int = 4) -> str:
    if v is None:
        return "数据暂缺"
    return f"{v:,.{nd}f}"


def _data_gap_summary(data_gaps: Dict[str, bool]) -> str:
    """将 data_gaps 转为人类可读缺口说明（给 prompt 与兜底用）。"""
    label_map = {
        "covariance": "协方差矩阵",
        "efficient_frontier": "有效前沿",
        "risk_contribution": "风险贡献分解",
        "var_cvar": "VaR/CVaR",
        "optimization_compare": "优化前后对比",
    }
    missing = [label_map.get(k, k) for k, avail in (data_gaps or {}).items() if not avail]
    if not missing:
        return "数据完整"
    return "数据暂缺：" + "、".join(missing)


def build_portfolio_llm_prompt(
    weights: Dict[str, float],
    metadata: Dict[str, Any],
    target_weights: Dict[str, float],
    data_gaps: Dict[str, bool],
) -> Dict[str, Any]:
    """构建组合优化深度解读 LLM prompt（真值快照 + 防幻觉 + 数据缺口感知）。"""
    system_prompt = (
        "你是一位专业的组合优化分析师。请根据以下组合优化真值快照，"
        "生成一份结构化的组合优化深度解读。\n"
        "硬性规则（防幻觉 + 数据缺口感知）：\n"
        "1. 仅引用下方真值快照中的指标数值，禁止编造列表外字段；\n"
        "2. 每条解读要点输出**一句话结论**（引用真值数值 + 研究判断/建议），"
        "不使用【信号】【依据】【动作】标签；\n"
        "3. 缺失字段直接写「数据暂缺」，不得用默认值冒充，不猜测分数；\n"
        "4. 若 data_gaps 标记某项数据缺失，仅就该缺失项输出「数据暂缺 + 已有数据最小解读」，"
        "不得虚构该章节结论；\n"
        "5. 不输出任何下单建议或交易信号，只给研究视角的解释与再平衡动作建议。\n"
        "请以 JSON 格式返回，包含以下字段：\n"
        '{"portfolio_score": 0-100 整数（数据完整时）或省略（数据不足时）, '
        '"overall_assessment": "一句话总评", "optimization_analysis": "优化收益-风险改善总评", '
        '"concentration_analysis": "权重集中度与行业偏差", "risk_metric_analysis": "VaR/CVaR 解读", '
        '"compliance_analysis": "约束合规与止损信号", "risk_factors": "风险提示"}'
    )

    m = metadata or {}
    metrics = m.get("metrics", {}) or {}
    var_cvar = m.get("var_cvar", {}) or {}
    constraint_check = m.get("constraint_check", {}) or {}
    stop_signals = m.get("stop_signals", {}) or {}
    gap_text = _data_gap_summary(data_gaps)

    lines = ["=== 组合优化真值快照 ==="]
    lines.append(f"优化方法: {m.get('optimization_method', '数据暂缺')}")
    lines.append(f"资产数: {m.get('num_assets', len(weights) if weights else '数据暂缺')}")
    lines.append(f"预期收益: {_fmt_pct(metrics.get('expected_return'))}")
    lines.append(f"波动率: {_fmt_pct(metrics.get('volatility'))}")
    lines.append(f"夏普比率: {_fmt_num(metrics.get('sharpe_ratio'), 3)}")
    if "actual_turnover" in metrics:
        lines.append(f"实际换手率: {_fmt_pct(metrics.get('actual_turnover'))}")
    lines.append(f"VaR: {_fmt_pct(var_cvar.get('VaR'))}（置信度 {var_cvar.get('confidence', '数据暂缺')}）")
    lines.append(f"CVaR: {_fmt_pct(var_cvar.get('CVaR'))}")

    lines.append("\n=== 权重分布（前 12）===")
    top_w = sorted(weights.items(), key=lambda x: abs(x[1] or 0), reverse=True)[:12] if weights else []
    for code, w in top_w:
        tw = target_weights.get(code)
        dev = (w - tw) if (tw is not None) else None
        lines.append(
            f"{code}: 实际 {_fmt_pct(w)}"
            + (f" / 目标 {_fmt_pct(tw)}（偏差 {_fmt_pct(dev)}）" if tw is not None else " / 目标 数据暂缺")
        )

    lines.append("\n=== 约束检查（constraint_check）===")
    _cc_labels = {"max_single_weight": "单标的权重上限", "weights_sum_one": "权重和为1"}
    if constraint_check:
        for _k, _v in constraint_check.items():
            lines.append(f"- {_cc_labels.get(_k, _k)}: {'✓ 满足' if _v else '✗ 违反'}")
    else:
        lines.append("约束检查: 数据暂缺")

    lines.append("\n=== 止损信号（stop_signals）===")
    if stop_signals:
        lines.append(f"是否触发止损: {'是' if stop_signals.get('any_triggered') else '否'}")
        ps = stop_signals.get("portfolio_stop", {}) or {}
        if ps:
            lines.append(
                f"组合止损: {'触发' if ps.get('triggered') else '未触发'}"
                f"（日亏损 {_fmt_pct(ps.get('daily_return'))} / 阈值 {_fmt_pct(ps.get('threshold'))}）"
            )
        istop = stop_signals.get("individual_stops", {}) or {}
        _triggered = [c for c, t in istop.items() if t]
        lines.append(f"个股止损触发数: {len(_triggered)}（{', '.join(_triggered[:10]) or '无'}）")
    else:
        lines.append("止损信号: 数据暂缺")

    lines.append(f"\n=== 数据缺口感知 ===\n{gap_text}")

    return {
        "system_prompt": system_prompt,
        "user_prompt": "\n".join(lines),
        "response_schema": RESPONSE_SCHEMA,
    }


def _compute_rule_score(
    weights: Dict[str, float],
    metadata: Dict[str, Any],
    data_gaps: Dict[str, bool],
) -> float | None:
    """可复算规则评分（基础 50，clamp 0-100，对照 design.md §3.4）；数据不足返回 None（no_score）。

    数据缺口感知（CEO P2 拍板，保持）：VaR/CVaR 是尾部风险核心输入，缺失即视为
    数据不足不猜分；或 ≥2 项高级分析章节（有效前沿/风险贡献/协方差）缺失也
    不猜分。其余轻度缺失仍给分并在 data_gap_note 标注。

    评分维度（design.md §3.4）：
    - 优化改善：优化后波动或 VaR 下降 ≥10% +15；下降但 <10% +8。
      metadata 未提供 before 字段（volatility_before / VaR_before）时该维度按
      0 计（design §2.2「缺失维度按 0 计」），并在缺口说明标注。
    - 集中度：Top1 权重 ≤20% +10；≤50% +5。
    - 行业偏差：最大超配 ≤10% +5（可选 metadata.industry_deviation，缺失 0 计）。
    - VaR 预算：日 VaR 在风险预算内（|VaR| ≤ 5%）+10。
    - 约束合规：constraint_check 全部通过 +10；存在违反 -10；缺失 0 计。
    """
    gaps = data_gaps or {}
    # VaR/CVaR 缺失 → 尾部风险无法评估 → 不猜分
    if not gaps.get("var_cvar", True):
        return None
    missing_core = [k for k in ("efficient_frontier", "risk_contribution", "covariance") if not gaps.get(k, True)]
    if len(missing_core) >= 2:
        return None

    score = 50.0
    m = metadata or {}
    metrics = m.get("metrics", {}) or {}
    var_cvar = m.get("var_cvar", {}) or {}

    # ── 优化改善（+15/+8）：需 before/after 对比，metadata 缺 before 字段时 0 计 ──
    vol_after = metrics.get("volatility")
    vol_before = metrics.get("volatility_before")
    var_after = var_cvar.get("VaR")
    var_before = var_cvar.get("VaR_before")
    improvements = []
    if vol_before is not None and vol_after is not None and vol_before > 0:
        improvements.append((vol_before - vol_after) / vol_before)
    if var_before is not None and var_after is not None and abs(var_before) > 1e-9:
        improvements.append((abs(var_before) - abs(var_after)) / abs(var_before))
    if improvements:
        best_imp = max(improvements)
        if best_imp >= 0.10:
            score += 15
        elif best_imp > 0:
            score += 8

    # ── 集中度（+10/+5）：Top1 权重 ──
    if weights:
        max_w = max((abs(w or 0) for w in weights.values()), default=0)
        if max_w <= 0.20:
            score += 10
        elif max_w <= 0.50:
            score += 5

    # ── 行业偏差（+5）：可选 metadata.industry_deviation（最大超配）──
    ind_dev = m.get("industry_deviation")
    if ind_dev is not None and abs(ind_dev) <= 0.10:
        score += 5

    # ── VaR 预算（+10）：日 VaR 在风险预算内（|VaR| ≤ 5%）──
    var = var_cvar.get("VaR")
    if var is not None and abs(var) <= 0.05:
        score += 10

    # ── 约束合规（±10）：constraint_check 全部通过 +10；存在违反 -10 ──
    constraint_check = m.get("constraint_check") or {}
    if constraint_check:
        if all(bool(v) for v in constraint_check.values()):
            score += 10
        else:
            score -= 10

    return max(0.0, min(100.0, score))


def _compute_direction(
    weights: Dict[str, float],
    metadata: Dict[str, Any],
    rule_score: float | None,
) -> str:
    """优化状态枚举（design.md §3.4，禁止自由造词）：优化有效 / 改善有限 / 数据不足。

    - 数据不足（rule_score 为 None，即 no_score 场景）→「数据不足」；
    - 有 before/after 对比真值时按改善幅度判定（≥10% → 优化有效；否则改善有限）；
    - metadata 缺 before 字段（当前生产契约）时以综合评分代理改善判定：
      ≥60 → 优化有效；<60 → 改善有限（口径见 design.md §3.4 修订注记）。
    """
    if rule_score is None:
        return "数据不足"
    m = metadata or {}
    metrics = m.get("metrics", {}) or {}
    var_cvar = m.get("var_cvar", {}) or {}
    vol_after = metrics.get("volatility")
    vol_before = metrics.get("volatility_before")
    var_after = var_cvar.get("VaR")
    var_before = var_cvar.get("VaR_before")
    improvements = []
    if vol_before is not None and vol_after is not None and vol_before > 0:
        improvements.append((vol_before - vol_after) / vol_before)
    if var_before is not None and var_after is not None and abs(var_before) > 1e-9:
        improvements.append((abs(var_before) - abs(var_after)) / abs(var_before))
    if improvements:
        return "优化有效" if max(improvements) >= 0.10 else "改善有限"
    return "优化有效" if rule_score >= 60 else "改善有限"


def build_fallback_portfolio(
    prompt_data: Dict[str, Any],
) -> Dict[str, Any]:
    """LLM 不可用时，从真值快照生成规则兜底解读（满足 G3 结构 + 数据缺口感知）。"""
    weights = prompt_data.get("_weights") or {}
    metadata = prompt_data.get("_metadata") or {}
    target_weights = prompt_data.get("_target_weights") or {}
    data_gaps = prompt_data.get("_data_gaps") or {}

    m = metadata or {}
    metrics = m.get("metrics", {}) or {}
    var_cvar = m.get("var_cvar", {}) or {}
    constraint_check = m.get("constraint_check", {}) or {}
    stop_signals = m.get("stop_signals", {}) or {}

    rule_score = _compute_rule_score(weights, metadata, data_gaps)
    direction = _compute_direction(weights, metadata, rule_score)
    gap_text = _data_gap_summary(data_gaps)

    er = metrics.get("expected_return")
    vol = metrics.get("volatility")
    sr = metrics.get("sharpe_ratio")
    var = var_cvar.get("VaR")
    cvar = var_cvar.get("CVaR")

    # 数据不足 → 不评分
    no_score = rule_score is None

    tl_dr = (
        f"组合 {m.get('optimization_method', '优化')} 完成，预期收益 {_fmt_pct(er)}、"
        f"波动率 {_fmt_pct(vol)}、夏普 {_fmt_num(sr, 3)}，优化状态为「{direction}」。"
        + (f"（注：{gap_text}，数据暂缺不猜分，结论置信度受限）" if no_score else "")
    )

    # 要点1 优化收益-风险改善
    o_signal = f"预期收益 {_fmt_pct(er)}、波动率 {_fmt_pct(vol)}、夏普 {_fmt_num(sr, 3)}。"
    o_action = "建议对比基准组合评估改善幅度，样本外复测夏普稳定性。"
    if not data_gaps.get("optimization_compare", True):
        o_signal += "优化前后对比数据暂缺，仅基于优化后指标最小解读。"

    # 要点2 权重集中度与行业偏差
    if weights:
        max_w = max((abs(w or 0) for w in weights.values()), default=0)
        top_code = max(weights.items(), key=lambda x: abs(x[1] or 0))[0]
        c_signal = f"最大单券权重 {_fmt_pct(max_w)}（{top_code}）；"
        devs = [abs(w - target_weights.get(c, 0)) for c, w in weights.items() if target_weights.get(c) is not None]
        if devs:
            c_signal += f"与目标权重平均偏差 {_fmt_pct(sum(devs) / len(devs))}。"
        else:
            c_signal += "目标权重缺失，行业偏差数据暂缺。"
    else:
        c_signal = "权重数据暂缺。"
    c_action = "建议关注单券集中度，必要时做行业中性化或上限约束。"

    # 要点3 VaR/CVaR
    if var is not None or cvar is not None:
        r_signal = f"VaR {_fmt_pct(var)}、CVaR {_fmt_pct(cvar)}（置信度 {var_cvar.get('confidence', '数据暂缺')}）。"
        r_action = "建议结合压力测试评估尾部风险，确认风险预算覆盖。"
    else:
        r_signal = "VaR/CVaR 数据暂缺，仅提示尾部风险需单独评估。"
        r_action = "建议补齐 var_cvar 指标后再评估风险预算。"

    # 要点4 约束合规与止损信号（生产契约：constraint_check + stop_signals）
    _cc_labels = {"max_single_weight": "单标的权重上限", "weights_sum_one": "权重和为1"}
    violated_keys = [k for k, v in constraint_check.items() if not bool(v)]
    comp_parts = []
    if constraint_check:
        if violated_keys:
            comp_parts.append(
                f"约束检查存在 {len(violated_keys)} 项不满足"
                f"（{'、'.join(_cc_labels.get(k, k) for k in violated_keys[:5])}）"
            )
        else:
            comp_parts.append("约束检查全部通过")
    else:
        comp_parts.append("约束检查数据暂缺")
    if stop_signals:
        if stop_signals.get("any_triggered"):
            ps = stop_signals.get("portfolio_stop", {}) or {}
            istop = stop_signals.get("individual_stops", {}) or {}
            trig = [c for c, t in istop.items() if t]
            comp_parts.append(
                f"止损信号已触发（组合止损 {'触发' if ps.get('triggered') else '未触发'}、个股触发 {len(trig)} 只）"
            )
        else:
            comp_parts.append("止损信号无触发")
    else:
        comp_parts.append("止损信号数据暂缺")
    comp_signal = "；".join(comp_parts)
    if violated_keys:
        comp_action = "建议在下轮优化中修正违反的约束项并重优化；"
    else:
        comp_action = "建议保持约束与止损信号的日常监控；"
    comp_action += (
        "止损信号触发时按预案暂停相关标的并核查。"
        if stop_signals.get("any_triggered")
        else "确认再平衡不触发硬约束与止损。"
    )

    _cc_desc = (
        "全部通过"
        if (constraint_check and not violated_keys)
        else (
            f"存在不满足项（{'、'.join(_cc_labels.get(k, k) for k in violated_keys[:5])}）"
            if violated_keys
            else "数据暂缺"
        )
    )
    _ss_desc = "已触发" if stop_signals.get("any_triggered") else ("无" if stop_signals else "数据暂缺")
    risk_note = (
        f"约束检查{_cc_desc}；止损信号{_ss_desc}。约束不满足项需在下轮优化中修正，"
        f"止损信号触发时暂停相关标的。组合优化结果依赖数据链路完整性，{gap_text}时结论置信度受限。"
        "本报告仅用于研究复盘，绝不下单、不构成投资建议。"
    )

    resp = {
        "overall_assessment": tl_dr,
        # 归因式：一句话结论 = 事实（真值数值）+ 建议（action），不再输出【】三段式
        "optimization_analysis": f"{o_signal} {o_action}",
        "concentration_analysis": f"{c_signal} {c_action}",
        "risk_metric_analysis": f"{r_signal} {r_action}",
        "compliance_analysis": f"{comp_signal} {comp_action}",
        "risk_factors": risk_note,
    }
    if not no_score:
        resp["portfolio_score"] = rule_score
    return resp


def _resp_to_report(
    resp: Dict[str, Any],
    weights: Dict[str, float],
    metadata: Dict[str, Any],
    data_gaps: Dict[str, bool],
) -> DeepAnalysisReport:
    points = [
        DeepAnalysisPoint(
            title="优化收益-风险改善总评",
            signal=_split_seg(resp.get("optimization_analysis", ""), "信号"),
            basis=_split_seg(resp.get("optimization_analysis", ""), "依据"),
            action=_split_seg(resp.get("optimization_analysis", ""), "动作"),
        ),
        DeepAnalysisPoint(
            title="权重集中度与行业偏差",
            signal=_split_seg(resp.get("concentration_analysis", ""), "信号"),
            basis=_split_seg(resp.get("concentration_analysis", ""), "依据"),
            action=_split_seg(resp.get("concentration_analysis", ""), "动作"),
        ),
        DeepAnalysisPoint(
            title="VaR/CVaR 解读",
            signal=_split_seg(resp.get("risk_metric_analysis", ""), "信号"),
            basis=_split_seg(resp.get("risk_metric_analysis", ""), "依据"),
            action=_split_seg(resp.get("risk_metric_analysis", ""), "动作"),
        ),
        DeepAnalysisPoint(
            title="约束合规与止损信号",
            signal=_split_seg(resp.get("compliance_analysis", ""), "信号"),
            basis=_split_seg(resp.get("compliance_analysis", ""), "依据"),
            action=_split_seg(resp.get("compliance_analysis", ""), "动作"),
        ),
    ]
    rule_score = _compute_rule_score(weights, metadata, data_gaps)
    no_score = rule_score is None
    return DeepAnalysisReport(
        title=SECTION_TITLE,
        score=rule_score if rule_score is not None else 50.0,
        score_label="组合优化评分",
        no_score=no_score,
        direction=_compute_direction(weights, metadata, rule_score),
        direction_label="优化状态",
        tl_dr=resp.get("overall_assessment", ""),
        points=points,
        risk_note=resp.get("risk_factors", ""),
        data_gap_note=_data_gap_summary(data_gaps) if no_score else "",
    )


def _split_seg(text: str, key: str) -> str:
    if not text:
        return ""
    mm = re.search(rf"【{key}】(.*?)(?=【|$)", text, re.DOTALL)
    return mm.group(1).strip() if mm else text.strip()


def render_portfolio_analysis(
    resp: Dict[str, Any],
    weights: Dict[str, float],
    metadata: Dict[str, Any],
    data_gaps: Dict[str, bool],
) -> str:
    report = _resp_to_report(resp, weights, metadata, data_gaps)
    return render_deep_analysis_attribution_html(report)


def run_portfolio_deep_analysis(
    weights: Dict[str, float],
    metadata: Dict[str, Any],
    target_weights: Dict[str, float],
    data_gaps: Dict[str, bool],
) -> str:
    """组合优化深度解读主入口：LLM → 兜底，返回已渲染 HTML 片段。

    无 API Key / LLM 失败 → 规则兜底（含数据缺口感知），章节永不空白。
    """
    from scripts.llm_client import generate_analysis, is_available

    prompt = build_portfolio_llm_prompt(weights, metadata, target_weights, data_gaps)
    prompt["_weights"] = weights
    prompt["_metadata"] = metadata
    prompt["_target_weights"] = target_weights
    prompt["_data_gaps"] = data_gaps

    resp = None
    if is_available():
        try:
            resp = generate_analysis(prompt)
        except Exception as e:  # noqa: BLE001
            logger.warning(f"组合优化 LLM 解读失败，走规则兜底: {e}")
            resp = None

    if not resp:
        resp = build_fallback_portfolio(prompt)

    return render_portfolio_analysis(resp, weights, metadata, data_gaps)


def inject_portfolio_analysis(html_path: str, *args, **kwargs) -> None:
    """将组合优化深度解读注入 HTML（替换占位符，兼容占位符残留护栏）。"""
    try:
        with open(html_path, encoding="utf-8") as f:
            html_content = f.read()
    except Exception as e:
        logger.warning(f"读取组合优化报告失败，跳过深度解读注入: {e}")
        return

    if PLACEHOLDER not in html_content:
        return

    deep_html = run_portfolio_deep_analysis(*args, **kwargs)
    html_content = html_content.replace(PLACEHOLDER, deep_html)
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(html_content)
    logger.info(f"组合优化深度解读已注入: {html_path}")
