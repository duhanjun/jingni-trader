"""分位图渲染器"""

import logging
from typing import Dict, Any

logger = logging.getLogger("renderers.percentile_chart")


def render_percentile_chart(factor_values: Dict[str, Any], hint: str = "") -> str:
    """渲染分位图（PE/PB 历史分位）"""
    try:
        from scripts.factors.registry import get_factor_meta
    except Exception:
        get_factor_meta = None

    items = []
    for name, val in factor_values.items():
        label = name
        if get_factor_meta:
            meta = get_factor_meta(name)
            if meta:
                label = meta.description

        # 缺失判定（2026-10-18 Turing 复审补）：None 与 float NaN 双形态都视为
        # 「未计算」。旧码只判 val is not None——NaN 会漏进渲染分支，float(nan)
        # 不抛异常、nan>80/nan<20 均 False → 输出「nan% 合理」假数据。
        _val_missing = val is None or (isinstance(val, float) and val != val)
        if "percentile" in name and not _val_missing:
            try:
                pct = float(val) * 100
                if pct != pct:  # NaN 双保险（int 等非 float 形态经 float() 转换后仍可能为 NaN）
                    raise ValueError("percentile value is NaN")
                level = "高估" if pct > 80 else ("低估" if pct < 20 else "合理")
                level_cls = "overvalued" if pct > 80 else ("undervalued" if pct < 20 else "fair")
                items.append(f"""
                <div class="percentile-item">
                    <div class="percentile-label">{label}</div>
                    <div class="percentile-bar-container">
                        <div class="percentile-bar {level_cls}" style="width: {pct:.1f}%"></div>
                    </div>
                    <div class="percentile-value">{pct:.1f}% <span class="level-tag {level_cls}">{level}</span></div>
                </div>""")
            except (ValueError, TypeError):
                items.append(
                    f'<div class="percentile-item"><div class="percentile-label">{label}</div><div class="percentile-value">—</div></div>'
                )
        elif "percentile" in name and _val_missing:
            # 历史分位未计算（快照无行情历史序列），显示口径说明而非编造数值
            items.append(
                f'<div class="percentile-item"><div class="percentile-label">{label}</div>'
                f'<div class="percentile-value">— <span class="level-tag muted">历史分位需行情历史序列，本次快照未计算</span></div></div>'
            )
        else:
            formatted = _format_value(val)
            items.append(
                f'<div class="percentile-item"><div class="percentile-label">{label}</div><div class="percentile-value">{formatted}</div></div>'
            )

    hint_html = f'<p class="analysis-hint">{hint}</p>' if hint else ""
    return f'{hint_html}<div class="percentile-list">{"".join(items)}</div>'


def _format_value(val: Any) -> str:
    if val is None or (isinstance(val, float) and val != val):
        return "—"
    try:
        return f"{float(val):.2f}"
    except (ValueError, TypeError):
        return str(val)
