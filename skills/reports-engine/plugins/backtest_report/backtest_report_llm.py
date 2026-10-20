"""策略回测报告 — 深度解读（自包含 LLM 四件套，对齐 attribution_llm.py）。

机制：render → build prompt（真值快照 + 防幻觉规则）→ llm_client.generate_analysis
→ 占位符替换 + 规则兜底；章节永不空白。

数据源（report_generator.calc_performance_metrics 14 字段）：
  annual_return / sharpe_ratio / max_drawdown / calmar_ratio / volatility /
  win_rate / total_return / sortino_ratio / profit_factor /
  backtest_start/end/days / n_trading_days / daily_var_95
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

logger = logging.getLogger("reports-engine.plugins.backtest_llm")

PLACEHOLDER = "<!--LLM_BACKTEST_ANALYSIS_PLACEHOLDER-->"
SECTION_TITLE = "深度解读"

# 防幻觉：仅允许引用下列真值快照字段，缺失显示「数据暂缺」。
# 风格暴露（factor_exposures/alpha_score）经 style_exposures 参数独立传入（render.py 提取）。
_TRUTH_FIELDS = (
    "annual_return",
    "sharpe_ratio",
    "max_drawdown",
    "calmar_ratio",
    "volatility",
    "win_rate",
    "total_return",
    "sortino_ratio",
    "profit_factor",
    "backtest_start",
    "backtest_end",
    "backtest_days",
    "n_trading_days",
    "daily_var_95",
    "factor_exposures（市值/价值/动量/波动率/质量/成长）",
    "alpha_score",
)

RESPONSE_SCHEMA = {
    "backtest_score": "float[0,100]",
    "overall_assessment": "str（一句话总评）",
    "return_risk_analysis": "str（要点1: 收益-风险匹配，一句话结论）",
    "drawdown_analysis": "str（要点2: 回撤阶段定位，一句话结论）",
    "profit_quality_analysis": "str（要点3: 收益质量，一句话结论）",
    "style_exposure_analysis": "str（要点4: 风格暴露，一句话结论）",
    "risk_factors": "str（风险提示）",
}


def _fmt_pct(v: float | None) -> str:
    if v is None:
        return "数据暂缺"
    return f"{v * 100:.2f}%"


def _fmt_ratio(v: float | None, nd: int = 3) -> str:
    """比率类指标展示格式化（2-4 位，消除原始浮点精度）。"""
    if v is None:
        return "数据暂缺"
    return f"{v:.{nd}f}"


def build_backtest_llm_prompt(
    metrics: Dict[str, Any],
    style_exposures: Dict[str, float] | None = None,
) -> Dict[str, Any]:
    """构建回测深度解读 LLM prompt（真值快照 + 防幻觉规则）。

    style_exposures: {风格中文名: 最新暴露值, alpha_score: 最新值}，由
    render.py 从 factor_exposures.parquet / FACTOR 产物提取（缺失为 None/空）。
    """
    m = metrics or {}
    system_prompt = (
        "你是一位专业的量化策略研究员。请根据以下策略回测绩效真值快照，"
        "生成一份结构化的深度解读。\n"
        "硬性规则（防幻觉）：\n"
        "1. 仅引用下方真值快照中的指标数值，禁止编造列表外字段；\n"
        "2. 每条解读要点输出**一句话结论**（引用真值数值 + 研究判断/建议），"
        "不使用【信号】【依据】【动作】标签；\n"
        "3. 缺失字段直接写「数据暂缺」，不得用默认值冒充；\n"
        "4. 不输出任何交易信号或下单建议，只给研究视角的解释与动作建议。\n"
        "请以 JSON 格式返回，包含以下字段：\n"
        '{"backtest_score": 0-100 整数, "overall_assessment": "一句话总评", '
        '"return_risk_analysis": "收益-风险匹配解读", "drawdown_analysis": "回撤阶段定位", '
        '"profit_quality_analysis": "收益质量解读", "style_exposure_analysis": "风格暴露解读", '
        '"risk_factors": "风险提示（含过拟合/滑点敏感性）"}'
    )

    lines = ["=== 策略回测绩效真值快照 ==="]
    lines.append(f"年化收益: {_fmt_pct(m.get('annual_return'))}")
    lines.append(f"累计收益: {_fmt_pct(m.get('total_return'))}")
    lines.append(f"夏普比率: {_fmt_ratio(m.get('sharpe_ratio'))}")
    lines.append(f"Sortino比率: {_fmt_ratio(m.get('sortino_ratio'))}")
    lines.append(f"最大回撤: {_fmt_pct(m.get('max_drawdown'))}")
    lines.append(f"Calmar比率: {_fmt_ratio(m.get('calmar_ratio'))}")
    lines.append(f"年化波动率: {_fmt_pct(m.get('volatility'))}")
    lines.append(f"胜率: {_fmt_pct(m.get('win_rate'))}")
    lines.append(f"盈亏比: {_fmt_ratio(m.get('profit_factor'))}")
    lines.append(
        f"回测区间: {m.get('backtest_start', '—')} ~ {m.get('backtest_end', '—')}"
        f"（{m.get('backtest_days', 0)} 自然日 / {m.get('n_trading_days', 0)} 交易日）"
    )
    lines.append("\n=== 风格暴露（因子暴露度，最新值）===")
    if style_exposures:
        _se_items = [f"{k}: {v:+.4f}" for k, v in style_exposures.items() if v is not None]
        lines.append("、".join(_se_items) if _se_items else "风格暴露: 数据暂缺")
    else:
        lines.append("风格暴露与 alpha_score: 数据暂缺（需因子暴露度图）")
    user_prompt = "\n".join(lines)

    return {
        "system_prompt": system_prompt,
        "user_prompt": user_prompt,
        "response_schema": RESPONSE_SCHEMA,
    }


def _compute_rule_score(m: Dict[str, Any]) -> float:
    """可复算的规则评分（基础 50，clamp 0-100，对照 design.md §3.2）。"""
    score = 50.0
    ar = m.get("annual_return")
    if ar is not None:
        if ar >= 0.20:
            score += 15
        elif ar >= 0.10:
            score += 8
        elif ar >= 0:
            score += 3
        else:
            score -= 15
    sr = m.get("sharpe_ratio")
    if sr is not None:
        if sr >= 1.5:
            score += 15
        elif sr >= 1.0:
            score += 10
        elif sr >= 0.5:
            score += 5
        elif sr < 0:
            score -= 15
    mdd = m.get("max_drawdown")
    if mdd is not None:
        if mdd >= -0.15:
            score += 10
        elif mdd >= -0.25:
            score += 5
        elif mdd >= -0.40:
            score += 0
        else:
            score -= 10
    calmar = m.get("calmar_ratio")
    if calmar is not None:
        if calmar >= 1:
            score += 10
        elif calmar >= 0.5:
            score += 5
        elif calmar < 0.3:
            score -= 5
    wr = m.get("win_rate")
    if wr is not None and wr >= 0.55:
        score += 5
    pf = m.get("profit_factor")
    if pf is not None and pf >= 1.5:
        score += 5
    ntd = m.get("n_trading_days")
    if ntd is not None and ntd >= 250:
        score += 5
    return max(0.0, min(100.0, score))


def _compute_direction(m: Dict[str, Any]) -> str:
    """收益-风险画像枚举（design.md §3.2，禁止自由造词）。

    判定顺序对齐 design：年化 <0 → 亏损需复盘；年化 >0 且回撤 >-25% → 稳健；
    年化 ≥20% 且回撤 ≤-25% → 高波动进取；波动 <15% → 防守型；其余 → 稳健。
    年化收益缺失时不再误判为亏损（原实现缺失被归入「亏损需复盘」），
    仅按可用字段（回撤/波动率）判定，全缺省时回退「稳健」。
    """
    ar = m.get("annual_return")
    mdd = m.get("max_drawdown")
    vol = m.get("volatility")
    if ar is not None and ar < 0:
        return "亏损需复盘"
    if ar is not None and ar > 0 and mdd is not None and mdd > -0.25:
        return "稳健"
    if ar is not None and ar >= 0.20 and mdd is not None and mdd <= -0.25:
        return "高波动进取"
    if vol is not None and vol < 0.15:
        return "防守型"
    return "稳健"


def build_fallback_backtest(prompt_data: Dict[str, Any]) -> Dict[str, Any]:
    """LLM 不可用时，从真值快照生成规则兜底解读（满足 G3 结构）。"""
    # 优先用结构化 metrics；否则从 user_prompt 正则提取（与 attribution 一致）
    metrics = prompt_data.get("_metrics") or {}
    if not metrics:
        metrics = _extract_metrics_from_prompt(prompt_data.get("user_prompt", ""))
    style_exposures = prompt_data.get("_style_exposures") or {}

    ar = metrics.get("annual_return")
    sr = metrics.get("sharpe_ratio")
    mdd = metrics.get("max_drawdown")
    calmar = metrics.get("calmar_ratio")
    vol = metrics.get("volatility")
    wr = metrics.get("win_rate")
    pf = metrics.get("profit_factor")

    score = _compute_rule_score(metrics)
    direction = _compute_direction(metrics)

    tl_dr = (
        f"策略年化收益 {_fmt_pct(ar)}、最大回撤 {_fmt_pct(mdd)}、夏普 {_fmt_ratio(sr)}，整体呈现「{direction}」画像。"
    )

    rr_signal = (
        f"年化收益 {_fmt_pct(ar)}、最大回撤 {_fmt_pct(mdd)}、年化波动率 {_fmt_pct(vol)}，"
        f"Calmar {_fmt_ratio(calmar)}、夏普 {_fmt_ratio(sr)}。"
    )
    rr_action = "建议按资金风险预算核对回撤承受力，必要时降低仓位或增加对冲。"

    dd_signal = f"最大回撤 {_fmt_pct(mdd)}" + (
        f"（样本区间 {metrics.get('backtest_start', '—')} ~ {metrics.get('backtest_end', '—')}）"
        if metrics.get("backtest_start")
        else ""
    )
    dd_action = "建议回看该时段市场风格与策略暴露错配点，评估加入市场状态过滤。"

    pq_signal = f"胜率 {_fmt_pct(wr)}、盈亏比 {_fmt_ratio(pf)}。"
    pq_action = "建议为实盘准备对应的心理与资金管理预案（右侧收益需容忍回撤期）。"

    # 要点4 风格暴露解读（真值：factor_exposures/alpha_score，render.py 提取传入）
    _styles = {k: v for k, v in style_exposures.items() if k != "alpha_score" and v is not None}
    _alpha = style_exposures.get("alpha_score")
    if _styles:
        _top_styles = sorted(_styles.items(), key=lambda kv: abs(kv[1]), reverse=True)[:2]
        se_signal = "策略当前偏 " + "、".join(f"{k} {v:+.3f}" for k, v in _top_styles) + " 暴露"
        if _alpha is not None:
            se_signal += f"，alpha_score 为 {_alpha:+.4f}"
        se_signal += "。"
        se_action = "建议确认风格 beta 是否符合预期，必要时做风格中性化或对冲。"
    elif _alpha is not None:
        se_signal = f"风格暴露度数据有限，alpha_score 为 {_alpha:+.4f}。"
        se_action = "建议确认风格 beta 是否符合预期，必要时做风格中性化或对冲。"
    else:
        se_signal = "策略风格暴露与 alpha_score 数据暂缺（需因子暴露度图）。"
        se_action = "建议补齐因子暴露度数据后再评估风格 beta，必要时做风格中性化或对冲。"

    risk_note = (
        f"回测为样本区间内的模拟结果（{metrics.get('backtest_start', '—')} ~ "
        f"{metrics.get('backtest_end', '—')}，{metrics.get('n_trading_days', 0)} 交易日），"
        f"存在过拟合与滑点/手续费敏感性风险；实盘预期应低于回测。"
        f"建议做样本外检验与参数敏感性测试后再实盘。"
    )

    return {
        "backtest_score": score,
        "overall_assessment": tl_dr,
        # 归因式：一句话结论 = 事实（真值数值）+ 建议（action），不再输出【】三段式
        "return_risk_analysis": f"{rr_signal} {rr_action}",
        "drawdown_analysis": f"{dd_signal} {dd_action}",
        "profit_quality_analysis": f"{pq_signal} {pq_action}",
        "style_exposure_analysis": f"{se_signal} {se_action}",
        "risk_factors": risk_note,
    }


def _extract_metrics_from_prompt(user_prompt: str) -> Dict[str, Any]:
    """从 user_prompt 文本正则提取数值（兜底无结构化 metrics 时）。"""
    out: Dict[str, Any] = {}
    pat_map = {
        "annual_return": r"年化收益:\s*([-\d.]+)%",
        "total_return": r"累计收益:\s*([-\d.]+)%",
        "volatility": r"年化波动率:\s*([-\d.]+)%",
        "max_drawdown": r"最大回撤:\s*([-\d.]+)%",
        "win_rate": r"胜率:\s*([-\d.]+)%",
        "sharpe_ratio": r"夏普比率:\s*([-\d.]+)",
        "sortino_ratio": r"Sortino比率:\s*([-\d.]+)",
        "calmar_ratio": r"Calmar比率:\s*([-\d.]+)",
        "profit_factor": r"盈亏比:\s*([-\d.]+)",
        "backtest_start": r"回测区间:\s*([\d-]+)\s*~",
        "backtest_end": r"~\s*([\d-]+)",
        "n_trading_days": r"(\d+)\s*交易日",
    }
    for key, pat in pat_map.items():
        mm = re.search(pat, user_prompt)
        if mm:
            val = mm.group(1)
            out[key] = float(val) / 100 if "%" in pat else float(val)
    return out


def _resp_to_report(resp: Dict[str, Any], metrics: Dict[str, Any]) -> DeepAnalysisReport:
    """将 LLM / 兜底 dict 转为统一 DeepAnalysisReport。"""
    m = metrics or {}
    points = [
        DeepAnalysisPoint(
            title="收益-风险匹配总评",
            signal=_split_seg(resp.get("return_risk_analysis", ""), "信号"),
            basis=_split_seg(resp.get("return_risk_analysis", ""), "依据"),
            action=_split_seg(resp.get("return_risk_analysis", ""), "动作"),
        ),
        DeepAnalysisPoint(
            title="回撤阶段定位",
            signal=_split_seg(resp.get("drawdown_analysis", ""), "信号"),
            basis=_split_seg(resp.get("drawdown_analysis", ""), "依据"),
            action=_split_seg(resp.get("drawdown_analysis", ""), "动作"),
        ),
        DeepAnalysisPoint(
            title="收益质量",
            signal=_split_seg(resp.get("profit_quality_analysis", ""), "信号"),
            basis=_split_seg(resp.get("profit_quality_analysis", ""), "依据"),
            action=_split_seg(resp.get("profit_quality_analysis", ""), "动作"),
        ),
        DeepAnalysisPoint(
            title="风格暴露解读",
            signal=_split_seg(resp.get("style_exposure_analysis", ""), "信号"),
            basis=_split_seg(resp.get("style_exposure_analysis", ""), "依据"),
            action=_split_seg(resp.get("style_exposure_analysis", ""), "动作"),
        ),
    ]
    # 评分与方向一律按真值快照规则重算（铁律：LLM 与兜底共用同一口径，
    # 评分只基于真值字段，防止 LLM 返回分数漂移；direction 同理）。
    rule_score = _compute_rule_score(m) if m else float(resp.get("backtest_score", 50))
    return DeepAnalysisReport(
        title=SECTION_TITLE,
        score=rule_score,
        score_label="回测绩效评分",
        direction=_compute_direction(m),
        direction_label="收益-风险画像",
        tl_dr=resp.get("overall_assessment", ""),
        points=points,
        risk_note=resp.get("risk_factors", ""),
        # 数据日期接线（2026-08-31）：取回测区间**末端** backtest_end。
        # 为何是末端而非起点：读者关心"这份解读基于截至哪天的行情"，
        # 区间末端才是数据截止时间点；起点是回溯的开始，不表达时效。
        # 来源链路（实测，非推断）：report_generator.calc_performance_metrics()
        #   → metrics["backtest_end"]（L148，由净值序列 eq_idx[-1] 算出）
        #   → 本函数入参 metrics（render.py:79 传入）。
        # 该值**已在产物页首渲染**（"回测区间: … ~ 2026-08-28"），
        # 属"已算出未接线"，非新造数据。空则回退显式声明，不猜值。
        data_as_of=_data_date_from_backtest(m),
    )


def _data_date_from_backtest(metrics: Dict[str, Any]) -> str:
    """从回测 metrics 提取数据日期（区间末端），取不到返回空串。

    返回空串而非猜测值：调用方（DeepAnalysisReport.data_as_of）为空时，
    _build_signature 会渲染显式声明「数据日期未获取到」——**诚实缺 > 假日期**。

    为何不直接内联 `m.get("backtest_end", "")`：
      该字段可能是非字符串（如 Timestamp）或含前后空白，直接拼接会污染
      落款文案。此处统一收敛类型与空白，且给"值存在但为空串"留出显式分支。
    """
    if not metrics:
        return ""
    end = metrics.get("backtest_end")
    if end is None:
        return ""
    return str(end).strip()


def _split_seg(text: str, key: str) -> str:
    """从「【信号】...【依据】...【动作】...」中提取指定段。"""
    if not text:
        return ""
    mm = re.search(rf"【{key}】(.*?)(?=【|$)", text, re.DOTALL)
    return mm.group(1).strip() if mm else text.strip()


def render_backtest_analysis(resp: Dict[str, Any], metrics: Dict[str, Any]) -> str:
    """将 LLM / 兜底响应渲染为深度解读 HTML 片段（替换占位符用）。

    归因式渲染（REQ-2026-08-14 方案 A）：h2 + llm-analysis-body 内 h4 分段
    一句话结论，无评分/方向 badge、无【】三段式。
    """
    report = _resp_to_report(resp, metrics)
    return render_deep_analysis_attribution_html(report)


def run_backtest_deep_analysis(
    metrics: Dict[str, Any],
    style_exposures: Dict[str, float] | None = None,
) -> str:
    """回测深度解读主入口：LLM → 兜底，返回已渲染 HTML 片段。

    返回内容直接注入 backtest.html.j2 的 ``{{ deep_html | safe }}``。
    无 API Key / LLM 失败 → 规则兜底，章节永不空白。
    style_exposures: {风格中文名: 最新暴露值, alpha_score: 最新值}（可选）。
    """
    from scripts.llm_client import generate_analysis, is_available

    prompt = build_backtest_llm_prompt(metrics, style_exposures=style_exposures)
    # 让兜底能拿到结构化 metrics（避免二次正则解析漂移）
    prompt["_metrics"] = metrics
    prompt["_style_exposures"] = style_exposures or {}

    resp = None
    if is_available():
        try:
            resp = generate_analysis(prompt)
        except Exception as e:  # noqa: BLE001
            logger.warning(f"回测 LLM 解读失败，走规则兜底: {e}")
            resp = None

    if not resp:
        resp = build_fallback_backtest(prompt)

    return render_backtest_analysis(resp, metrics)


def inject_backtest_analysis(
    html_path: str,
    metrics: Dict[str, Any],
    style_exposures: Dict[str, float] | None = None,
) -> None:
    """将回测深度解读注入 HTML（替换占位符）。"""
    try:
        with open(html_path, encoding="utf-8") as f:
            html_content = f.read()
    except Exception as e:
        logger.warning(f"读取回测报告失败，跳过深度解读注入: {e}")
        return

    if PLACEHOLDER not in html_content:
        return

    deep_html = run_backtest_deep_analysis(metrics, style_exposures=style_exposures)
    html_content = html_content.replace(PLACEHOLDER, deep_html)
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(html_content)
    logger.info(f"回测深度解读已注入: {html_path}")
