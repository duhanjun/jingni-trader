"""执行监控报告 — 深度解读（自包含 LLM 四件套，对齐 backtest/factor_report_llm.py）。

机制：render → build prompt（真值快照 + 防幻觉规则）→ llm_client.generate_analysis
→ 占位符替换 + 规则兜底；章节永不空白。

数据源（render.py / execution_report.py 已聚合的真值）：
  - execution_metadata: mode / backend / account_snapshot{nav, available_cash,
    start_of_day_nav, positions} / orders_executed / orders_failed
  - derive_risk_metrics: daily_loss_ratio / max_single_order_value /
    order_frequency / max_single_order_limit / thresholds
  - ledger 成交明细派生: slippage_bps（中位数）/ cost_bps（佣金+印花税+滑点 占成交金额）
  - stop_signals: any_triggered / portfolio_stop / individual_stops
  - 目标权重偏差：target_weights vs account_snapshot.positions（实际权重）
  上述均为 render.py 已load的同源数据，本模块经参数传入，不重复读文件。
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

logger = logging.getLogger("reports-engine.plugins.execution_llm")

PLACEHOLDER = "<!--LLM_EXECUTION_ANALYSIS_PLACEHOLDER-->"
SECTION_TITLE = "深度解读"

RESPONSE_SCHEMA = {
    "execution_score": "float[0,100]",
    "overall_assessment": "str（一句话总评）",
    "execution_quality_analysis": "str（要点1: 执行质量总评，一句话结论）",
    "risk_control_analysis": "str（要点2: 风控状态，一句话结论）",
    "position_deviation_analysis": "str（要点3: 持仓偏差，一句话结论）",
    "stop_signal_analysis": "str（要点4: 止损信号，一句话结论）",
    "risk_factors": "str（风险提示）",
}


def _fmt_pct(v: float | None) -> str:
    if v is None:
        return "数据暂缺"
    return f"{v * 100:.2f}%"


def _fmt_num(v: float | None, nd: int = 2) -> str:
    if v is None:
        return "数据暂缺"
    return f"{v:,.{nd}f}"


def build_execution_llm_prompt(
    exec_snapshot: Dict[str, Any],
    risk_metrics: Dict[str, Any],
    stop_signals: Dict[str, Any],
    position_dev: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """构建执行监控深度解读 LLM prompt（真值快照 + 防幻觉规则）。

    exec_snapshot: {mode, backend, nav, available_cash, start_of_day_nav,
                    daily_pnl, orders_executed, orders_failed, fill_rate,
                    position_ratio, slippage_bps, cost_bps}
    risk_metrics: {daily_loss_ratio, max_single_order_value, order_frequency,
                  max_single_order_limit, thresholds{...}}
    stop_signals: {any_triggered, portfolio_stop{triggered,daily_return,threshold,reason},
                   individual_stops{code: bool}}
    position_dev: [{code, target_w, actual_w, dev}]
    """
    system_prompt = (
        "你是一位专业的交易执行监控分析师。请根据以下执行监控真值快照，"
        "生成一份结构化的交易执行深度解读。\n"
        "硬性规则（防幻觉）：\n"
        "1. 仅引用下方真值快照中的指标数值，禁止编造列表外字段；\n"
        "2. 每条解读要点输出**一句话结论**（引用真值数值 + 研究判断/建议），"
        "不使用【信号】【依据】【动作】标签；\n"
        "3. 缺失字段直接写「数据暂缺」，不得用默认值冒充；\n"
        "4. 不输出任何下单建议或交易信号，只给监控视角的解释与风控动作建议；"
        "本报告仅用于模拟/监控复盘，绝不下单。\n"
        "请以 JSON 格式返回，包含以下字段：\n"
        '{"execution_score": 0-100 整数, "overall_assessment": "一句话总评", '
        '"execution_quality_analysis": "执行质量总评（成交率/滑点/成本）", '
        '"risk_control_analysis": "风控状态（日亏损/单笔/频率/断路器）", '
        '"position_deviation_analysis": "持仓偏差（目标vs实际权重）", '
        '"stop_signal_analysis": "止损信号解读", "risk_factors": "风险提示"}'
    )

    es = exec_snapshot or {}
    rm = risk_metrics or {}
    th = rm.get("thresholds", {}) or {}
    lines = ["=== 执行监控真值快照 ==="]
    lines.append(f"交易模式: {es.get('mode', '数据暂缺')}（backend: {es.get('backend', '数据暂缺')}）")
    lines.append(f"账户净值: {_fmt_num(es.get('nav'))}")
    lines.append(f"可用资金: {_fmt_num(es.get('available_cash'))}")
    lines.append(f"较昨日净值变化: {_fmt_num(es.get('daily_pnl'))}")
    lines.append(
        f"成交订单: {es.get('orders_executed', '数据暂缺')} ｜ 失败订单: {es.get('orders_failed', '数据暂缺')}"
    )
    if es.get("fill_rate") is not None:
        lines.append(f"成交率: {es['fill_rate'] * 100:.2f}%")
    else:
        lines.append("成交率: 数据暂缺")
    lines.append(f"仓位水平: {_fmt_pct(es.get('position_ratio'))}")
    if es.get("slippage_bps") is not None:
        lines.append(f"滑点 bps（成交记录中位数）: {es['slippage_bps']:.1f}")
    else:
        lines.append("滑点 bps: 数据暂缺（需 ledger 成交记录）")
    if es.get("cost_bps") is not None:
        lines.append(f"成本占比: {es['cost_bps']:.1f} bps（佣金+印花税+滑点 占成交金额）")
    else:
        lines.append("成本占比: 数据暂缺（需 ledger 成交记录）")

    lines.append("\n=== 风控指标 ===")
    lines.append(
        f"当日亏损率: {_fmt_pct(rm.get('daily_loss_ratio'))}（阈值 {_fmt_pct(th.get('MAX_DAILY_LOSS_RATIO'))}）"
    )
    lines.append(
        f"单笔最大成交额: {_fmt_num(rm.get('max_single_order_value'))}（限额 {_fmt_num(rm.get('max_single_order_limit'))}）"
    )
    lines.append(
        f"下单频率: {rm.get('order_frequency', '数据暂缺')}（阈值 {th.get('MAX_ORDER_FREQUENCY', '数据暂缺')}）"
    )

    lines.append("\n=== 止损信号 ===")
    if stop_signals:
        lines.append(f"是否触发断路器: {'是' if stop_signals.get('any_triggered') else '否'}")
        ps = stop_signals.get("portfolio_stop", {}) or {}
        if ps:
            lines.append(
                f"组合止损: {'触发' if ps.get('triggered') else '未触发'}"
                f"（日亏损 {_fmt_pct(ps.get('daily_return'))} / 阈值 {_fmt_pct(ps.get('threshold'))}）"
            )
        istop = stop_signals.get("individual_stops", {}) or {}
        triggered = [c for c, t in istop.items() if t]
        lines.append(f"个股止损触发数: {len(triggered)}（{', '.join(triggered[:10]) or '无'}）")
    else:
        lines.append("止损信号: 数据暂缺")

    lines.append("\n=== 持仓偏差（目标 vs 实际）===")
    if position_dev:
        for d in position_dev[:10]:
            lines.append(
                f"{d.get('code')}: 目标 {_fmt_pct(d.get('target_w'))} / 实际 {_fmt_pct(d.get('actual_w'))}"
                f"（偏差 {_fmt_pct(d.get('dev'))}）"
            )
    else:
        lines.append("持仓偏差: 数据暂缺（目标权重缺失）")

    return {
        "system_prompt": system_prompt,
        "user_prompt": "\n".join(lines),
        "response_schema": RESPONSE_SCHEMA,
    }


def _count_risk_violations(
    risk_metrics: Dict[str, Any],
    stop_signals: Dict[str, Any],
) -> int:
    """风控超限次数（design.md §3.3 口径）：日亏损率 / 单笔限额 / 下单频率 /
    断路器（stop_signals.any_triggered）四项，每越线 1 项计 1 次。"""
    rm = risk_metrics or {}
    th = rm.get("thresholds", {}) or {}
    n = 0
    dlr = rm.get("daily_loss_ratio")
    max_daily = th.get("MAX_DAILY_LOSS_RATIO")
    if dlr is not None and max_daily and dlr > max_daily:
        n += 1
    mso = rm.get("max_single_order_value")
    mso_limit = rm.get("max_single_order_limit")
    if mso is not None and mso_limit and mso > mso_limit:
        n += 1
    of = rm.get("order_frequency")
    max_freq = th.get("MAX_ORDER_FREQUENCY")
    if of is not None and max_freq and of > max_freq:
        n += 1
    ss = stop_signals or {}
    if ss.get("any_triggered"):
        n += 1
    return n


def _compute_rule_score(
    exec_snapshot: Dict[str, Any],
    risk_metrics: Dict[str, Any],
    stop_signals: Dict[str, Any],
    position_dev: List[Dict[str, Any]],
) -> float:
    """可复算规则评分（基础 50，clamp 0-100，对照 design.md §3.3）。

    维度：成交率（+20/+10/+5）/ 滑点（±15）/ 成本占比（+5）/ 风控超限（±20）/
    持仓偏差（±5）；任一评分输入字段缺失则该维度按 0 计（design §2.2）。
    """
    score = 50.0
    es = exec_snapshot or {}

    # 成交率：100% +20；≥95% +10；≥90% +5
    fill = es.get("fill_rate")
    if fill is not None:
        if fill >= 1.0 - 1e-9:
            score += 20
        elif fill >= 0.95:
            score += 10
        elif fill >= 0.90:
            score += 5

    # 滑点（中位数 bps）：≤5 +15；≤10 +10；≤20 +5；>20 -10
    slip = es.get("slippage_bps")
    if slip is not None:
        if slip <= 5:
            score += 15
        elif slip <= 10:
            score += 10
        elif slip <= 20:
            score += 5
        else:
            score -= 10

    # 成本占比：≤10bps +5
    cost = es.get("cost_bps")
    if cost is not None and cost <= 10:
        score += 5

    # 风控超限：0 次 +10；1 次 -10；≥2 次 -20
    n_viol = _count_risk_violations(risk_metrics, stop_signals)
    if n_viol == 0:
        score += 10
    elif n_viol == 1:
        score -= 10
    else:
        score -= 20

    # 持仓偏差（最大 |偏差|）：≤5% +5；>20% -5
    if position_dev:
        max_dev = max((abs(d.get("dev") or 0) for d in position_dev), default=0)
        if max_dev <= 0.05:
            score += 5
        elif max_dev > 0.20:
            score -= 5

    return max(0.0, min(100.0, score))


def _compute_direction(
    risk_metrics: Dict[str, Any],
    stop_signals: Dict[str, Any],
    position_dev: List[Dict[str, Any]],
) -> str:
    """执行状态枚举（design.md §3.3，禁止自由造词）：健康 / 关注 / 超限。

    风控超限 0 次且持仓偏差 ≤10% → 健康；超限 1 次或偏差 >10% → 关注；
    超限 ≥2 次或断路器触发 → 超限。
    """
    ss = stop_signals or {}
    n_viol = _count_risk_violations(risk_metrics, stop_signals)
    if ss.get("any_triggered") or n_viol >= 2:
        return "超限"
    if n_viol == 1:
        return "关注"
    if position_dev:
        max_dev = max((abs(d.get("dev") or 0) for d in position_dev), default=0)
        if max_dev > 0.10:
            return "关注"
    return "健康"


def build_fallback_execution(
    prompt_data: Dict[str, Any],
) -> Dict[str, Any]:
    """LLM 不可用时，从真值快照生成规则兜底解读（满足 G3 结构）。"""
    es = prompt_data.get("_exec_snapshot") or {}
    rm = prompt_data.get("_risk_metrics") or {}
    ss = prompt_data.get("_stop_signals") or {}
    pos_dev = prompt_data.get("_position_dev") or []
    th = rm.get("thresholds", {}) or {}

    score = _compute_rule_score(es, rm, ss, pos_dev)
    direction = _compute_direction(rm, ss, pos_dev)

    fill = es.get("fill_rate")
    fill_str = f"{fill * 100:.2f}%" if fill is not None else "数据暂缺"
    nav = es.get("nav")
    nav_str = _fmt_num(nav)
    dlr = rm.get("daily_loss_ratio")
    dlr_str = _fmt_pct(dlr)
    mso = rm.get("max_single_order_value")
    mso_str = _fmt_num(mso)
    of = rm.get("order_frequency")
    of_str = str(of) if of is not None else "数据暂缺"

    tl_dr = (
        f"交易模式 {es.get('mode', '数据暂缺')}，成交率 {fill_str}，当日亏损率 {dlr_str}，执行状态为「{direction}」。"
    )

    # 要点1 执行质量（成交率/滑点 bps/成本占比）
    q_signal = f"成交率 {fill_str}，成交订单 {es.get('orders_executed', '数据暂缺')}／失败 {es.get('orders_failed', '数据暂缺')}，账户净值 {nav_str}。"
    slip = es.get("slippage_bps")
    cost = es.get("cost_bps")
    if slip is not None:
        q_signal += f"滑点（成交记录中位数）{slip:.1f} bps。"
    if cost is not None:
        q_signal += f"成本占比（佣金+印花税+滑点）{cost:.1f} bps。"
    if slip is None and cost is None:
        q_signal += "滑点与成本明细数据暂缺（需 ledger 成交记录）。"
    q_action = "建议评估改用限价单/拆单算法降低冲击成本，优先压降滑点占比。"

    # 要点2 风控状态
    rc_signal = (
        f"当日亏损率 {dlr_str}（阈值 {_fmt_pct(th.get('MAX_DAILY_LOSS_RATIO'))}）；"
        f"单笔最大 {mso_str}（限额 {_fmt_num(rm.get('max_single_order_limit'))}）；"
        f"下单频率 {of_str}（阈值 {th.get('MAX_ORDER_FREQUENCY', '数据暂缺')}）。"
    )
    rc_action = "建议监控日亏损逼近阈值时主动降频/降仓，单笔超限拆单，频率超限暂停新建。"

    # 要点3 持仓偏差
    if pos_dev:
        worst = max(pos_dev, key=lambda d: abs(d.get("dev") or 0))
        pd_signal = f"共 {len(pos_dev)} 只持仓，最大偏离为 {worst.get('code')} （偏差 {_fmt_pct(worst.get('dev'))}）。"
    else:
        pd_signal = "目标权重缺失，持仓偏差数据暂缺。"
    pd_action = "建议按再平衡阈值回归目标权重，避免风格漂移累积。"

    # 要点4 止损信号
    any_trig = ss.get("any_triggered")
    if any_trig:
        ps = ss.get("portfolio_stop", {}) or {}
        istop = ss.get("individual_stops", {}) or {}
        trig = [c for c, t in istop.items() if t]
        s_signal = (
            f"断路器已触发；组合日亏损 {_fmt_pct(ps.get('daily_return'))}；"
            f"个股止损触发 {len(trig)} 只（{', '.join(trig[:10]) or '无'}）。"
        )
        s_action = "建议立即核对持仓并执行风控预案（暂停下单/减仓/平仓），复盘触发原因。"
    else:
        s_signal = "无止损信号触发，所有风控指标正常。"
        s_action = "建议保持监控，确认阈值设置与账户快照实时性。"

    risk_note = (
        "执行监控数据存在传输延迟与统计口径差异；实盘交易有风险，"
        "本报告仅用于模拟/监控复盘，绝不下单、不构成投资建议。"
        "已触发风控信号仅作风险提示，不代表必须执行对应操作。"
    )

    return {
        "execution_score": score,
        "overall_assessment": tl_dr,
        # 归因式：一句话结论 = 事实（真值数值）+ 建议（action），不再输出【】三段式
        "execution_quality_analysis": f"{q_signal} {q_action}",
        "risk_control_analysis": f"{rc_signal} {rc_action}",
        "position_deviation_analysis": f"{pd_signal} {pd_action}",
        "stop_signal_analysis": f"{s_signal} {s_action}",
        "risk_factors": risk_note,
    }


def _resp_to_report(
    resp: Dict[str, Any],
    exec_snapshot: Dict[str, Any],
    risk_metrics: Dict[str, Any],
    stop_signals: Dict[str, Any],
    position_dev: List[Dict[str, Any]],
) -> DeepAnalysisReport:
    points = [
        DeepAnalysisPoint(
            title="执行质量总评",
            signal=_split_seg(resp.get("execution_quality_analysis", ""), "信号"),
            basis=_split_seg(resp.get("execution_quality_analysis", ""), "依据"),
            action=_split_seg(resp.get("execution_quality_analysis", ""), "动作"),
        ),
        DeepAnalysisPoint(
            title="风控状态",
            signal=_split_seg(resp.get("risk_control_analysis", ""), "信号"),
            basis=_split_seg(resp.get("risk_control_analysis", ""), "依据"),
            action=_split_seg(resp.get("risk_control_analysis", ""), "动作"),
        ),
        DeepAnalysisPoint(
            title="持仓偏差",
            signal=_split_seg(resp.get("position_deviation_analysis", ""), "信号"),
            basis=_split_seg(resp.get("position_deviation_analysis", ""), "依据"),
            action=_split_seg(resp.get("position_deviation_analysis", ""), "动作"),
        ),
        DeepAnalysisPoint(
            title="止损信号",
            signal=_split_seg(resp.get("stop_signal_analysis", ""), "信号"),
            basis=_split_seg(resp.get("stop_signal_analysis", ""), "依据"),
            action=_split_seg(resp.get("stop_signal_analysis", ""), "动作"),
        ),
    ]
    # 评分与方向按真值快照规则重算（铁律：LLM 与兜底共用同一口径）
    rule_score = _compute_rule_score(exec_snapshot, risk_metrics, stop_signals, position_dev)
    return DeepAnalysisReport(
        title=SECTION_TITLE,
        score=rule_score,
        score_label="执行质量评分",
        direction=_compute_direction(risk_metrics, stop_signals, position_dev),
        direction_label="执行状态",
        tl_dr=resp.get("overall_assessment", ""),
        points=points,
        risk_note=resp.get("risk_factors", ""),
    )


def _split_seg(text: str, key: str) -> str:
    if not text:
        return ""
    mm = re.search(rf"【{key}】(.*?)(?=【|$)", text, re.DOTALL)
    return mm.group(1).strip() if mm else text.strip()


def render_execution_analysis(
    resp: Dict[str, Any],
    exec_snapshot: Dict[str, Any],
    risk_metrics: Dict[str, Any],
    stop_signals: Dict[str, Any],
    position_dev: List[Dict[str, Any]],
) -> str:
    report = _resp_to_report(resp, exec_snapshot, risk_metrics, stop_signals, position_dev)
    return render_deep_analysis_attribution_html(report)


def run_execution_deep_analysis(
    exec_snapshot: Dict[str, Any],
    risk_metrics: Dict[str, Any],
    stop_signals: Dict[str, Any],
    position_dev: List[Dict[str, Any]],
) -> str:
    """执行监控深度解读主入口：LLM → 兜底，返回已渲染 HTML 片段。

    无 API Key / LLM 失败 → 规则兜底，章节永不空白。
    """
    from scripts.llm_client import generate_analysis, is_available

    prompt = build_execution_llm_prompt(exec_snapshot, risk_metrics, stop_signals, position_dev)
    prompt["_exec_snapshot"] = exec_snapshot
    prompt["_risk_metrics"] = risk_metrics
    prompt["_stop_signals"] = stop_signals
    prompt["_position_dev"] = position_dev

    resp = None
    if is_available():
        try:
            resp = generate_analysis(prompt)
        except Exception as e:  # noqa: BLE001
            logger.warning(f"执行监控 LLM 解读失败，走规则兜底: {e}")
            resp = None

    if not resp:
        resp = build_fallback_execution(prompt)

    return render_execution_analysis(resp, exec_snapshot, risk_metrics, stop_signals, position_dev)


def inject_execution_analysis(html_path: str, *args, **kwargs) -> None:
    """将执行监控深度解读注入 HTML（替换占位符，兼容占位符残留护栏）。"""
    try:
        with open(html_path, encoding="utf-8") as f:
            html_content = f.read()
    except Exception as e:
        logger.warning(f"读取执行监控报告失败，跳过深度解读注入: {e}")
        return

    if PLACEHOLDER not in html_content:
        return

    deep_html = run_execution_deep_analysis(*args, **kwargs)
    html_content = html_content.replace(PLACEHOLDER, deep_html)
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(html_content)
    logger.info(f"执行监控深度解读已注入: {html_path}")
