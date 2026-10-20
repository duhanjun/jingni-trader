"""指标卡片网格渲染器"""

import logging
from typing import Dict, Any

logger = logging.getLogger("renderers.metric_grid")


def render_metric_grid(factor_values: Dict[str, Any], hint: str = "") -> str:
    """渲染指标卡片网格"""
    try:
        from scripts.factors.registry import get_factor_meta
    except Exception:
        get_factor_meta = None

    cards = []
    for name, val in factor_values.items():
        label = name
        direction = ""
        if get_factor_meta:
            meta = get_factor_meta(name)
            if meta:
                label = meta.description
                if meta.direction > 0:
                    direction = "positive"
                elif meta.direction < 0:
                    direction = "negative"

        formatted = _format_value(name, val)
        cards.append(f"""
        <div class="metric-card {direction}">
            <div class="metric-value">{formatted}</div>
            <div class="metric-label">{label}</div>
        </div>""")

    hint_html = f'<p class="analysis-hint">{hint}</p>' if hint else ""
    return f'{hint_html}<div class="metrics-grid">{"".join(cards)}</div>'


def _format_value(name: str, val: Any) -> str:
    """格式化数值显示"""
    if val is None or (isinstance(val, float) and val != val):
        return "—"
    # D5（2026-10-17）：流动比率 / 速动比率对银行业不适用，数据源以 0.0 占位；
    # 真实经营中这两项指标不可能恰好为 0（0 即意味着即时偿付能力归零 =
    # 破产），故把 0.0 视作「不适用 / 缺失」显示「—」，避免误导为真实测量值。
    # 其余指标（含 growth 可能为真实 0%）不受影响。
    _zero_means_missing = ("current_ratio", "quick_ratio")
    if name in _zero_means_missing and float(val) == 0.0:
        return "—"
    # 单位语义分类（2026-10-17 CEO 裁定，D1 同族单位口径修正）：倍数类指标
    # （市盈率/市净率/流动·速动比率）的量纲是「倍」不是「%」——旧码 pct_keywords
    # 的 "pe_"/"ratio" 关键词把它们渲染成 15.20% / 1.50%，属单位造假（与 D1
    # debt_ratio 双重×100 同族，客户感知同类）。显示裸数值，不加 %。
    # 注意：pe_percentile/pb_percentile 不在此列（分位数 0-100 口径，% 正确，
    # 由 "percentile" 关键词命中）；ps_ttm 本就走默认分支无 %，不动。
    _multiple_metrics = ("pe_ttm", "pb", "current_ratio", "quick_ratio")
    if name.lower() in _multiple_metrics:
        try:
            return f"{float(val):.2f}"
        except (ValueError, TypeError):
            return str(val)
    # 百分比类因子（D6：补 roe/roa，使 ROE/ROA 显示带 %）
    pct_keywords = ["ratio", "turnover", "growth", "margin", "percentile", "dv_", "roe", "roa"]
    if any(kw in name.lower() for kw in pct_keywords):
        try:
            return f"{float(val):.2f}%"
        except (ValueError, TypeError):
            return str(val)
    try:
        return f"{float(val):.2f}"
    except (ValueError, TypeError):
        return str(val)
