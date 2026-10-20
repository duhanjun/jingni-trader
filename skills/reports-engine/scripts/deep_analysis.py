"""深度解读注入（LLM 占位符替换）公共模块。

从 engine.py 抽出的技术/基本面深度解读渲染与注入逻辑，供插件路径复用：
- ``_run_plugin_many``（技术+基本面多命中聚合）
- ``fallback_report`` 兜底插件（自包含默认个股报告）

模块零 engine 依赖：仅用标准库 + prompt 中的因子数值做规则兜底渲染，
LLM 成功时用 LLM 输出，失败/未配置时用规则模板兜底，保证深度解读章节
始终有内容（与原内置 _run_template_report 行为一致）。
"""

from __future__ import annotations

import html as _html_lib
import logging
import re
from datetime import datetime as _datetime
from typing import Any, Dict, List

logger = logging.getLogger("reports-engine.deep_analysis")


def _inline_signature(analyst_label: str) -> str:
    """技术/基本面深度解读正文落款：生成时间 + 数据截至指向（单段）。

    （``analyst_label`` 参数自 2026-10-19 AI 声明行移除后已无消费者，
    保留签名以兼容既有调用方与测试。）

    ⚠️ **本函数与 :func:`scripts.deep_analysis_common._build_signature` 是两套
    独立实现，口径并不相同——改落款时两处都要改，只改一处必然留下分叉。**
    二者差异（2026-08-31 实测，勿再误以为"同一对外口径"）：
      · ``_build_signature``（deep_analysis_common.py）：收 ``DeepAnalysisReport``，
        有 ``data_as_of`` 字段，**渲染真实日期**，缺省显示 "—"。
      · ``_inline_signature``（本函数）：收 ``dict(resp)``，无 ``data_as_of``
        字段，**渲染指向性文案**，不渲染具体日期。
    之所以复写一份而非跨模块调用，是因为本模块两处渲染器收的是 dict 而非
    ``DeepAnalysisReport``，缺少 ``tag``/``data_as_of`` 字段。
    血缘提示：产物里看到「数据截至：—」多半来自 ``_build_signature``（真实值），
    看到「数据截至：见报告页x」则来自本函数（指向性文案），据此可反查来源。

    2026-08-30 变更（Damon 拍板）：移除「责任主体：风控官魏预警」署名行；
    生成时间与 AI 生成声明保留。（注：该次变更两处都改了，未留分叉。）

    2026-08-31 变更（OPEN-2026-0831-05）：「数据截至」的指向由**页脚**改为
    **页首**。原措辞指向页脚，但页脚的「生成信息」块（含生成时间/数据截至）
    已于 9319e57 按 Damon 拍板移除，该指向变成悬空引用——指向已不存在的内容。
    （刻意不在注释里复写原措辞全文，以免日后 grep 审计"悬空引用是否彻底修掉"
    时被本注释误命中。）
    实测依据（26/26 份产物穷举，无一例外）：本函数仅被技术面/基本面两处渲染器
    调用，二者所在模板（technical_report.html.j2 / fundamental_report.html.j2
    第 65 行）及委托它们的 fallback_report 均带页首 meta 行
    「数据日期: {data_date} | 当前价: … | 生成时间: …」，故改指页首可落实。
    注：``data_date`` 在 OHLCV 为空时取空串（template_engine.py:184），
    但本处措辞指向的是**位置**而非具体值，故不受该空值影响。

    2026-08-31 撤销记录（CEO 裁定）→ **已于 2026-10-19 获授权正式移除**：
    本函数曾于 2026-08-31 被移除 AI 生成声明行（第二段 ``<p class="llm-tag-a">``），
    注释署「Damon 拍板」——**该授权署名不实**（Damon 当日未发此指令；其原话
    「去掉报告尾部的『生成信息』」指页脚 ``jm-generated`` 块，与本行无关），
    当日撤销并恢复。
    **2026-10-19 变更（Damon 原话授权）**：Damon 指令「删除『—— 本解读由
    AI 分析师自动生成（agent 生成），结论仅供参考』这句黄色高亮文案提示」，
    本函数落款改为单段（生成时间 + 数据截至指向），AI 声明行移除。
    报告级免责（页首 compliance-badge + 页脚 jm-disclaimer）不受影响。
    血缘提示：产物里看到「数据截至：—」多半来自 ``_build_signature``（真实值），
    看到「数据截至：见报告页x」则来自本函数（指向性文案），据此可反查来源。
    """
    gen = _datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    return f'<p class="llm-tag-meta">生成时间：{gen} · 数据截至：见报告页首</p>'


# 深度解读降级提示（D3，2026-10-17）：LLM 不可用且兜底渲染也未能产出有效内容时，
# 兜底替换占位符，避免章节留下空壳（<!--...PLACEHOLDER--> 原样暴露给用户）。
# 复用 P2-6「降级提示」精神：区分「无内容」与「有意不渲染」，不给用户空白壳。
_DEEP_ANALYSIS_DEGRADED = (
    '<p class="no-data deep-analysis-degraded">深度解读暂不可用'
    "（LLM 未配置或因子数据不足，无法生成解读），本章节结论缺失，"
    "其余章节与尾部免责声明不受影响。</p>"
)

# 两个深度解读占位符（技术面 / 基本面），用于末尾兜底清扫
_DEEP_PLACEHOLDERS = (
    "<!--LLM_TECHNICAL_ANALYSIS_PLACEHOLDER-->",
    "<!--LLM_FUNDAMENTAL_ANALYSIS_PLACEHOLDER-->",
)


def inject_deep_analysis(
    html_paths: List[str],
    llm_responses: Dict[str, Any],
    llm_prompts: Dict[str, Any],
) -> None:
    """将 LLM 深度解读内容注入 HTML 报告（替换占位符）。

    LLM 成功时用 LLM 输出；失败时用规则模板从因子数据生成兜底内容。
    """
    for html_path in html_paths:
        with open(html_path, encoding="utf-8") as f:
            html_content = f.read()

        modified = False

        # 技术面占位符
        if "<!--LLM_TECHNICAL_ANALYSIS_PLACEHOLDER-->" in html_content:
            resp = llm_responses.get("technical")
            if not resp:
                resp = build_fallback_technical(llm_prompts.get("technical", {}))
            rendered = render_technical_analysis(resp)
            html_content = html_content.replace("<!--LLM_TECHNICAL_ANALYSIS_PLACEHOLDER-->", rendered)
            modified = True

        # 基本面占位符
        if "<!--LLM_FUNDAMENTAL_ANALYSIS_PLACEHOLDER-->" in html_content:
            resp = llm_responses.get("fundamental")
            if not resp:
                resp = build_fallback_fundamental(llm_prompts.get("fundamental", {}))
            rendered = render_fundamental_analysis(resp)
            html_content = html_content.replace("<!--LLM_FUNDAMENTAL_ANALYSIS_PLACEHOLDER-->", rendered)
            modified = True

        # D3（2026-10-17）：末尾清扫——任何未被替换的占位符（如本文件未被调用、
        # 或上游渲染异常导致占位符残留）一律兜底替换为降级提示，杜绝空壳章节。
        for _ph in _DEEP_PLACEHOLDERS:
            if _ph in html_content:
                html_content = html_content.replace(_ph, _DEEP_ANALYSIS_DEGRADED)
                modified = True

        if modified:
            with open(html_path, "w", encoding="utf-8") as f:
                f.write(html_content)
            logger.info(f"深度解读已注入: {html_path}")


def render_technical_analysis(resp: Dict[str, Any]) -> str:
    """渲染技术面深度解读 HTML（归因式，REQ-2026-08-14 方案 A）。

    移除评分/趋势/置信度 badge（llm-analysis-header）；保留 llm-analysis-body
    内 h4 分段一句话结论（模板容器已含 h2 深度解读标题）。
    """
    opt = []
    for key, title, tag in [
        ("capital_flow_analysis", "资金面分析", True),
        ("dragon_tiger_analysis", "龙虎榜解读", True),
        ("price_limit_analysis", "涨跌停分析", False),
    ]:
        v = resp.get(key, "")
        if v:
            t = " <span class='llm-tag-a'>A股特色</span>" if tag else ""
            opt.append(f"<h4>{title}{t}</h4><p>{_html_lib.escape(v)}</p>")
    return (
        f'<div class="llm-analysis-body">'
        f"<h4>总体评价</h4><p>{_html_lib.escape(resp.get('overall_assessment', ''))}</p>"
        f"<h4>多周期趋势分析</h4><p>{_html_lib.escape(resp.get('trend_analysis', ''))}</p>"
        f"<h4>技术指标信号解读</h4><p>{_html_lib.escape(resp.get('indicator_analysis', ''))}</p>"
        f"<h4>关键价位分析</h4><p>{_html_lib.escape(resp.get('key_levels', ''))}</p>"
        f"<h4>风险评估</h4><p>{_html_lib.escape(resp.get('risk_signals', ''))}</p>"
        f"<h4>短期展望</h4><p>{_html_lib.escape(resp.get('short_term_outlook', ''))}</p>"
        f"{''.join(opt)}"
        f"{_inline_signature('技术面')}"
        f"</div>"
    )


def render_fundamental_analysis(resp: Dict[str, Any]) -> str:
    """渲染基本面深度解读 HTML（归因式，REQ-2026-08-14 方案 A）。

    移除评分/估值/评级 badge（llm-analysis-header）；保留 llm-analysis-body
    内 h4 分段一句话结论（模板容器已含 h2 深度解读标题）。
    """
    opt = []
    for key, title, tag in [
        ("industry_analysis", "行业分析与景气度", False),
        ("financial_statement_analysis", "财务报表分析", False),
        ("shareholder_analysis", "股东结构与资本运作", True),
    ]:
        v = resp.get(key, "")
        if v:
            t = " <span class='llm-tag-a'>A股特色</span>" if tag else ""
            opt.append(f"<h4>{title}{t}</h4><p>{_html_lib.escape(v)}</p>")
    return (
        f'<div class="llm-analysis-body">'
        f"<h4>总体评价</h4><p>{_html_lib.escape(resp.get('overall_assessment', ''))}</p>"
        f"<h4>估值分析</h4><p>{_html_lib.escape(resp.get('valuation_analysis', ''))}</p>"
        f"<h4>盈利能力分析</h4><p>{_html_lib.escape(resp.get('profitability_analysis', ''))}</p>"
        f"<h4>成长性分析</h4><p>{_html_lib.escape(resp.get('growth_analysis', ''))}</p>"
        f"<h4>风险评估</h4><p>{_html_lib.escape(resp.get('risk_factors', ''))}</p>"
        f"{''.join(opt)}"
        f"{_inline_signature('基本面')}"
        f"</div>"
    )


def build_fallback_technical(prompt_data: Dict[str, Any]) -> Dict[str, Any]:
    """LLM 不可用时，从 prompt 中的因子数据生成规则兜底解读。

    解析 user_prompt 中的因子数值，基于简单规则生成分析文本。
    """
    user_prompt = prompt_data.get("user_prompt", "")

    # 提取因子数值（prompt 格式如 "MA5=310.35", "DIF=0.997" 等）
    factors = {}
    for match in re.finditer(r"(\w+)[=：]\s*(-?[\d.]+)", user_prompt):
        key, val = match.group(1).lower(), match.group(2)
        try:
            factors[key] = float(val)
        except ValueError:
            pass

    # 规则生成（prompt 中用 DIF/DEA/柱 等简写名）。
    # 缺失键返回 None（不默认 0 冒充，对齐 ma60/pe 既有「数据暂缺」保护）。
    ma5 = factors.get("ma5")
    ma10 = factors.get("ma10")
    ma20 = factors.get("ma20")
    ma60 = factors.get("ma60")
    current = factors.get("current_price", factors.get("close"))
    macd_dif = factors.get("macd_dif", factors.get("dif"))
    macd_dea = factors.get("macd_dea", factors.get("dea"))
    macd_hist = factors.get("macd_hist", factors.get("柱"))
    kdj_k = factors.get("kdj_k", factors.get("k"))
    kdj_d = factors.get("kdj_d", factors.get("d"))
    kdj_j = factors.get("kdj_j", factors.get("j"))
    boll_ub = factors.get("boll_ub", factors.get("上轨"))
    boll_lb = factors.get("boll_lb", factors.get("下轨"))
    boll_mid = factors.get("boll_mid", factors.get("中轨"))

    # 趋势方向（关键指标缺失 → 数据暂缺，不猜方向）
    ma_ok = all(v is not None for v in (ma5, ma10, ma20, ma60, current))
    if ma_ok:
        if ma5 > ma10 > ma20 and current > ma60:
            trend = "看涨"
            score = 70
        elif ma5 < ma10 < ma20 and current < ma60:
            trend = "看跌"
            score = 30
        else:
            trend = "震荡"
            score = 55
    else:
        trend = "数据暂缺"
        score = 55

    # MACD 信号（DIF/DEA 缺失 → 数据暂缺；仅柱状图缺失时维持转换期判断）
    if macd_dif is None or macd_dea is None:
        macd_desc = "MACD数据暂缺，无法判断短期动量"
    elif macd_hist is not None and macd_dif > macd_dea and macd_hist > 0:
        macd_desc = f"MACD金叉（DIF={macd_dif:.2f} > DEA={macd_dea:.2f}），柱状图转正（{macd_hist:.2f}），短期动量转强"
        score = min(score + 5, 100)
    elif macd_hist is not None and macd_dif < macd_dea and macd_hist < 0:
        macd_desc = f"MACD死叉（DIF={macd_dif:.2f} < DEA={macd_dea:.2f}），柱状图为负（{macd_hist:.2f}），短期动量偏弱"
        score = max(score - 5, 0)
    else:
        macd_desc = f"MACD处于转换期（DIF={macd_dif:.2f}, DEA={macd_dea:.2f}），趋势不明朗"

    # KDJ 信号（K/D/J 任一缺失 → 数据暂缺）
    if kdj_k is None or kdj_d is None or kdj_j is None:
        kdj_desc = "KDJ数据暂缺，无法判断超买超卖"
    elif kdj_j > 80:
        kdj_desc = f"KDJ超买（K={kdj_k:.1f}, D={kdj_d:.1f}, J={kdj_j:.1f}），短期有回调风险"
    elif kdj_j < 20:
        kdj_desc = f"KDJ超卖（K={kdj_k:.1f}, D={kdj_d:.1f}, J={kdj_j:.1f}），短期有反弹机会"
    else:
        kdj_desc = f"KDJ中性区域（K={kdj_k:.1f}, D={kdj_d:.1f}, J={kdj_j:.1f}），方向待选择"

    # 布林带（上/下轨任一缺失 → 数据暂缺；current 缺失不判位置）
    boll_width = None
    if boll_ub is not None and boll_lb is not None:
        boll_width = boll_ub - boll_lb
        if current is not None and current >= boll_ub * 0.98:
            boll_desc = f"价格接近布林上轨（{boll_ub:.2f}），短期偏强但注意回落"
        elif current is not None and current <= boll_lb * 1.02:
            boll_desc = f"价格接近布林下轨（{boll_lb:.2f}），短期偏弱但关注支撑"
        elif current is not None and boll_mid is not None:
            boll_desc = f"价格在布林带中轨（{boll_mid:.2f}）附近运行，带宽{boll_width:.2f}"
        elif current is not None:
            boll_desc = f"布林带带宽{boll_width:.2f}，中轨数据暂缺"
        else:
            boll_desc = "布林带数据暂缺，无法判断价格区间位置"
    else:
        boll_desc = "布林带数据暂缺"

    # 均线分析（MA5/MA10/MA20 任一缺失 → 数据暂缺）
    if ma5 is not None and ma10 is not None and ma20 is not None:
        if ma5 > ma10 > ma20:
            ma_desc = f"短期均线多头排列（MA5={ma5:.2f} > MA10={ma10:.2f} > MA20={ma20:.2f}），短期趋势偏多"
        elif ma5 < ma10 < ma20:
            ma_desc = f"短期均线空头排列（MA5={ma5:.2f} < MA10={ma10:.2f} < MA20={ma20:.2f}），短期趋势偏空"
        else:
            ma_desc = f"短期均线粘合（MA5={ma5:.2f}, MA10={ma10:.2f}, MA20={ma20:.2f}），方向待选择"
    else:
        ma_desc = "短期均线数据暂缺，无法判断均线排列"

    ma60_note = f"MA60={ma60:.2f}" if ma60 is not None and ma60 > 0 else "MA60数据暂缺"

    # 关键价位（MA20/MA60/布林上下轨缺失 → 数据暂缺，不输出 0.00 冒充）
    if ma20 is not None and ma60 is not None:
        key_levels = f"MA20({ma20:.2f})为短期支撑，MA60({ma60:.2f})为中期阻力"
    elif ma20 is not None:
        key_levels = f"MA20({ma20:.2f})为短期支撑，MA60数据暂缺"
    elif ma60 is not None:
        key_levels = f"MA60({ma60:.2f})为中期阻力，MA20数据暂缺"
    else:
        key_levels = "MA20/MA60数据暂缺，无法定位关键支撑阻力"
    if boll_ub is not None and boll_lb is not None:
        key_levels += f"。布林上轨({boll_ub:.2f})和下轨({boll_lb:.2f})为极端位置参考"
    else:
        key_levels += "。布林带上下轨数据暂缺"
    key_levels += "。"

    # 风险信号（布林带宽缺失时不输出「较宽/正常」类判断）
    if boll_width is None:
        risk_signals = "量能数据缺失，无法判断量价配合。布林带数据暂缺，无法判断波动区间。"
    elif boll_width < 30:
        risk_signals = "量能数据缺失，无法判断量价配合。布林带带宽变化需关注突破方向。"
    else:
        risk_signals = "布林带较宽，波动正常。"

    # 短期展望（MA20/MA60 缺失 → 数据暂缺）
    if ma20 is not None and ma60 is not None:
        short_term_outlook = f"关注MA20({ma20:.2f})支撑和MA60({ma60:.2f})阻力的突破方向。"
    elif ma20 is not None:
        short_term_outlook = f"关注MA20({ma20:.2f})支撑的突破方向（MA60数据暂缺）。"
    elif ma60 is not None:
        short_term_outlook = f"关注MA60({ma60:.2f})阻力的突破方向（MA20数据暂缺）。"
    else:
        short_term_outlook = "均线数据暂缺，无法给出关键价位展望。"

    # 龙虎榜（计数缺失 → 数据暂缺；在场为 0 → 无记录）
    lhb_count_raw = factors.get("lhb_count_5d")
    if lhb_count_raw is None:
        lhb_note = "近5日龙虎榜数据暂缺"
    elif int(lhb_count_raw) > 0:
        lhb_note = f"近5日上榜{int(lhb_count_raw)}次"
    else:
        lhb_note = "近5日无龙虎榜记录"

    macd_head = macd_desc.split("，")[0]
    if trend == "数据暂缺" and macd_head == "MACD数据暂缺":
        overall_assessment = "当前技术面数据暂缺，无法判断趋势方向。"
    elif trend == "数据暂缺":
        overall_assessment = f"当前技术面数据暂缺，{macd_head}。"
    else:
        overall_assessment = f"当前技术面{trend}，{macd_head}。"

    return {
        "trend_direction": trend,
        "trend_confidence": "中",
        "technical_score": score,
        "overall_assessment": overall_assessment,
        "trend_analysis": f"{ma_desc}。{ma60_note}。多周期共振情况需结合周线/月线判断。",
        "indicator_analysis": f"{macd_desc}。{kdj_desc}。{boll_desc}。",
        "key_levels": key_levels,
        "risk_signals": risk_signals,
        "short_term_outlook": short_term_outlook,
        "capital_flow_analysis": "",
        "dragon_tiger_analysis": lhb_note,
        "price_limit_analysis": "",
    }


def build_fallback_fundamental(prompt_data: Dict[str, Any]) -> Dict[str, Any]:
    """LLM 不可用时，从 prompt 中的因子数据生成规则兜底解读"""
    user_prompt = prompt_data.get("user_prompt", "")

    factors = {}
    for match in re.finditer(r"(\w+)[=：]\s*(-?[\d.]+)", user_prompt):
        key, val = match.group(1).lower(), match.group(2)
        try:
            factors[key] = float(val)
        except ValueError:
            pass

    # 缺失键返回 None（不默认 0 冒充，对齐 pe 既有「数据暂缺」保护）
    roe = factors.get("roe_ttm", factors.get("roe"))
    debt = factors.get("debt_ratio", factors.get("资产负债率"))
    current = factors.get("current_ratio", factors.get("流动比率"))
    pe = factors.get("pe_ttm", factors.get("pe"))
    pb = factors.get("pb")

    # 评分（缺失字段不参与加减分，避免 0 值扭曲评级）
    score = 50
    if roe is not None:
        if roe > 15:
            score += 15
        elif roe > 10:
            score += 8
        elif roe < 5:
            score -= 10

    if debt is not None:
        if debt > 70:
            score -= 10
        elif debt < 50:
            score += 5

    if current is not None:
        if current < 1:
            score -= 8
        elif current > 2:
            score += 5

    score = max(0, min(100, score))

    # 估值判断（PE 缺失 → 数据暂缺）
    if pe is not None and pe > 0:
        if pe < 15:
            valuation = "低估"
        elif pe < 30:
            valuation = "合理"
        elif pe < 50:
            valuation = "偏高"
        else:
            valuation = "高估"
    else:
        valuation = "数据暂缺"

    # 评级（核心指标全缺失 → 不评级，避免 0 值推导「减持/卖出」类误导）
    core_missing = roe is None and debt is None and current is None
    if core_missing:
        rating = "数据暂缺"
    elif score >= 70:
        rating = "买入"
    elif score >= 60:
        rating = "增持"
    elif score >= 40:
        rating = "中性"
    elif score >= 30:
        rating = "减持"
    else:
        rating = "卖出"

    if roe is not None:
        roe_desc = f"ROE(TTM)为{roe:.2f}%，" + (
            "股东回报效率优秀" if roe > 15 else "股东回报效率偏低" if roe < 8 else "股东回报效率适中"
        )
    else:
        roe_desc = "ROE(TTM)数据暂缺"
    if debt is not None:
        debt_desc = f"资产负债率{debt:.2f}%，" + (
            "杠杆水平偏高" if debt > 70 else "杠杆水平适中" if debt > 50 else "杠杆水平较低"
        )
    else:
        debt_desc = "资产负债率数据暂缺"
    if current is not None:
        current_desc = f"流动比率{current:.2f}，" + (
            "短期偿债能力偏弱" if current < 1 else "短期偿债能力良好" if current > 2 else "短期偿债能力一般"
        )
    else:
        current_desc = "流动比率数据暂缺"

    risk_items = []
    if debt is not None and debt > 70:
        risk_items.append(f"资产负债率{debt:.1f}%偏高，财务杠杆风险较大")
    if current is not None and current < 1:
        risk_items.append(f"流动比率{current:.2f}低于1，短期偿债压力较大")
    if roe is not None and roe < 5:
        risk_items.append(f"ROE仅{roe:.1f}%，盈利能力偏弱")
    if not risk_items:
        if core_missing:
            risk_items.append("核心财务数据暂缺，无法评估重大基本面风险信号")
        else:
            risk_items.append("未发现重大基本面风险信号")

    if core_missing:
        overall_assessment = "核心财务数据暂缺，无法评估股东回报与杠杆水平，暂不评级。"
    else:
        overall_assessment = f"{roe_desc}。{debt_desc}。综合评估给予{rating}评级。"

    if pe is not None and pe > 0:
        pb_part = f"，PB={pb:.2f}" if pb is not None else "，PB数据暂缺"
        valuation_analysis = f"PE(TTM)={pe:.1f}{pb_part}，估值水平{valuation}。"
    else:
        valuation_analysis = "估值数据暂缺，无法判断估值高低。"

    profitability_analysis = roe_desc + "。建议关注毛利率和净利率的改善趋势。" if roe is not None else roe_desc + "。"

    return {
        "valuation_level": valuation,
        "fundamental_score": score,
        "investment_rating": rating,
        "overall_assessment": overall_assessment,
        "valuation_analysis": valuation_analysis,
        "profitability_analysis": profitability_analysis,
        "growth_analysis": "营收和利润增速数据暂缺，建议关注后续财报和行业增速变化。",
        "risk_factors": "；".join(risk_items) + "。",
        "industry_analysis": "",
        "financial_statement_analysis": f"{debt_desc}。{current_desc}。",
        "shareholder_analysis": "",
    }
