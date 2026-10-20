"""深度解读共用底座（四报告复用）。

统一 ``DeepAnalysisReport`` 结构（评分 / 方向状态 / 一句话总评 / 解读要点 /
风险提示 / 数据缺口说明），并提供共用渲染辅助 ``render_deep_analysis_html``，
供 backtest / factor_analysis / execution / portfolio 四插件各自的
``<plugin>_llm.py`` 复用。

设计约束（CEO 2026-08-14 P0 拍板）：
- 四插件共用统一 ``DeepAnalysisReport`` schema，不各建独立 dataclass；
- 不引入置信度 badge（对照 technical/fundamental 已移除 confidence）；
- 落款按现有惯例标注「（agent 生成）」；
- 章节永不空白：评分/状态/要点/风险/缺口结构统一由渲染层保证。

落款（2026-08-30 调整，Damon 拍板）：
- 落款保留**生成时间 + 数据截至 + AI 生成声明**三段；
- **不再标注责任主体署名**——投资类产物对外以机构口径呈现，不落到个人姓名，
  避免读者把结论归因到某个自然人（原「责任主体：风控官魏预警」已全量移除）。

⚠️ 撤销记录（2026-08-31，CEO 裁定）→ **已于 2026-10-19 获授权正式移除**：
- 2026-08-31 曾短暂移除 **AI 生成声明行**（承载元素 ``<p class="llm-tag-a">``），
  并在注释中署名为「Damon 拍板」——**该授权署名系我方自撰，当时 Damon 未发此指令**。
  CEO 穷举 2026-08-31 微信入站台账 9 条 Damon 指令，无一提及 AI 声明 /
  AI 落款 / llm-tag-a；Damon 原话为「去掉报告**尾部**的『生成信息』」，
  指页脚 ``jm-generated`` 块，与正文内 AI 声明是**两个不同东西**。
  故当日撤销并恢复（AI 声明行回到落款三段式）。
- **2026-10-19 变更（Damon 原话授权）**：Damon 指令「删除『—— 本解读由
  AI 分析师自动生成（agent 生成），结论仅供参考』这句黄色高亮文案提示」。
  本日落款改为两段式（生成时间 + 数据截至），AI 声明行移除。
  **段级免责现状**：LLM 解读段内不再含免责措辞；报告级免责仍健在——
  技术面/基本面页首 compliance-badge「模拟数据 · 不构成投资建议」、
  attribution/execution/portfolio 各自 jm-disclaimer 或文本免责、
  base.html.j2 页脚免责声明与版权行均未动。
- ``.llm-tag-a`` 样式类**保留**：同类的「A股特色」标记（llm_analyst.py /
  deep_analysis.py 共 6 处）仍在使用该样式，删除样式会连带打断它们。
- ``DeepAnalysisReport.tag`` 字段保留（防构造兼容面破坏），当前无消费者。

本模块零三方依赖（仅标准库 + dataclasses），可被门禁纯函数复用。
"""

from __future__ import annotations

import html as _html_lib
from dataclasses import dataclass, field
from datetime import datetime as _datetime
from typing import List


# 数据日期未知时的显式声明（2026-08-31）：
#   单一真源——改这里即全模块生效，避免各处硬编码 "—" 后再逐个漏改。
#   措辞保留字段主语（「数据日期…」而非「未获取到」），使读者知道缺的是什么。
_DATA_AS_OF_UNKNOWN = "数据日期未获取到"


def _build_signature(report: DeepAnalysisReport) -> str:
    """构建 LLM 解读段落落款：生成时间 + 数据截至（两段式）。

    2026-10-19 变更（Damon 原话授权）：移除第三段 AI 生成声明行
    （「—— 本解读由 AI 分析师自动生成…结论仅供参考」，黄色高亮）。
    落款现为两段式：

        生成时间 / 数据截至

    ``generated_at`` 缺省取渲染时刻；``data_as_of`` 缺省显示
    ``_DATA_AS_OF_UNKNOWN``（「数据日期未获取到」），使读者能判断数据时效性，
    避免把过期快照当作当前行情。

    2026-08-30 变更（Damon 拍板）：移除「责任主体：风控官魏预警」署名行。
    投资类产物对外以机构口径呈现，不落到个人姓名。

    2026-08-31 撤销记录与 2026-10-19 授权链：见模块顶部 docstring「撤销记录」段。
    报告级免责（页首 compliance-badge + 页脚 jm-disclaimer）不受本变更影响。
    """
    gen = (report.generated_at or "").strip() or _datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    # 空值表达（2026-08-31，CEO 采纳 Jobs 措辞）：缺省不再显示 "—"。
    # 为何改：破折号是**歧义符号**——读者分不清是"系统没取到数"还是
    # "这里有个数但没渲染出来"，而这两种情形的可信度含义完全相反。
    # 明确写「数据日期未获取到」保留字段主语，读者知道缺的**是什么**，
    # 不会连带怀疑报告里其他数字。
    # ⚠️ 硬红线：此处**绝非**渲染时刻的容身处——用生成时间冒充数据日期
    # 是"说了假话"，比留空更糟。缺就是缺，诚实声明。
    as_of = (report.data_as_of or "").strip() or _DATA_AS_OF_UNKNOWN
    return f'<p class="llm-tag-meta">生成时间：{_html_lib.escape(gen)} · 数据截至：{_html_lib.escape(as_of)}</p>'


# ── 评分 → CSS 类（对齐 design.md §2.2：≥60 正向 / <40 警示 / 40-59 中性）──
def score_css_class(score: float) -> str:
    """评分映射到 llm-badge 的 CSS 修饰类（无置信度 badge）。"""
    if score >= 60:
        return "llm-badge-positive"
    if score < 40:
        return "llm-badge-negative"
    return ""  # 中性：仅默认 llm-badge（紫色）


@dataclass
class DeepAnalysisPoint:
    """单条解读要点（信号 + 依据 + 动作 三段式）。"""

    title: str
    signal: str = ""
    basis: str = ""
    action: str = ""


@dataclass
class DeepAnalysisReport:
    """四报告统一的深度解读结构（必填字段保证章节不空白）。"""

    title: str = ""  # 章节标题（各插件统一为「深度解读」，与 technical/fundamental 一致）
    score: float = 50.0  # 0-100，可复算；数据不足可置 None
    score_label: str = "综合评分"  # 评分 badge 前缀（如「因子面评分」）
    direction: str = ""  # 方向/状态 badge（枚举，禁止自由造词）
    direction_label: str = "状态"  # 方向/状态 badge 前缀
    tl_dr: str = ""  # 一句话总评
    points: List[DeepAnalysisPoint] = field(default_factory=list)
    risk_note: str = ""  # 风险提示段
    data_gap_note: str = ""  # 数据缺口说明（仅缺失时出现）
    no_score: bool = False  # 数据完整性不达标 → 不评分（portfolio）
    tag: str = "（agent 生成）"  # 落款署名角标
    generated_at: str = ""  # 报告生成时间（空 → 渲染时填当前时刻）
    # 数据截至日（空 → 渲染为 _DATA_AS_OF_UNKNOWN「数据日期未获取到」）。
    # ⚠️ 接线状态（2026-08-31 实测）：7 份报告中仅 3 份有真值可接
    #   ——technical / fundamental（页首 data_date）、backtest（回测区间末端）。
    #   execution 的订单时间戳是**下单时间非行情快照日**，按 CEO 红线不得充当；
    #   portfolio / factor-analysis 数据层未产出该日期。此三者均走"未获取到"。
    data_as_of: str = ""

    @property
    def is_blank(self) -> bool:
        """章节是否实质空白（用于兜底自检）。"""
        return not (self.tl_dr or self.points or self.risk_note or self.data_gap_note)


def render_deep_analysis_attribution_html(report: DeepAnalysisReport) -> str:
    """归因报告式渲染器（REQ-2026-08-14 方案 A：全量统一深度解读形态）。

    目标 DOM（对齐 attribution_report.html 深度解读章节）：
        <section class="section llm-section">
          <h2>{title}</h2>
          <div class="llm-analysis-body">
            <h4>总体评价</h4><p>{tl_dr}</p>
            <h4>{point.title}</h4><p>{point.signal 一句话结论}</p>
            <h4>风险评估</h4><p>{risk_note}</p>
            [<h4>数据缺口说明</h4><p>{data_gap_note}</p>]
            <p class="llm-tag-meta">生成时间：… · 数据截至：…</p>
          </div>
        </section>

    （AI 声明行已于 2026-10-19 经 Damon 授权移除，见模块顶部撤销记录段。）

    与旧渲染器差异：无评分/方向 badge、无【信号】【依据】【动作】三段式、
    无 llm-analysis-header；要点结论承载于 ``DeepAnalysisPoint.signal``
    （fallback/LLM 组句后不再带【】标签，``_split_seg`` 无标签时整体返回）。
    真值约束不放松：每段一句话结论仍引用真值快照数值（fallback 组句约束）。
    评分/方向纯函数保留（no_score 依赖），仅渲染层不消费。
    """
    body_parts = []
    if report.tl_dr:
        body_parts.append(f"<h4>总体评价</h4><p>{_html_lib.escape(report.tl_dr)}</p>")
    for pt in report.points:
        if not pt or not pt.title:
            continue
        body_parts.append(f"<h4>{_html_lib.escape(pt.title)}</h4><p>{_html_lib.escape(pt.signal or '')}</p>")
    if report.risk_note:
        body_parts.append(f"<h4>风险评估</h4><p>{_html_lib.escape(report.risk_note)}</p>")
    if report.data_gap_note:
        body_parts.append(f"<h4>数据缺口说明</h4><p>{_html_lib.escape(report.data_gap_note)}</p>")
    signature = _build_signature(report)
    body_html = f'<div class="llm-analysis-body">{"".join(body_parts)}{signature}</div>'

    return f'<section class="section llm-section"><h2>{_html_lib.escape(report.title)}</h2>{body_html}</section>'


def render_deep_analysis_html(report: DeepAnalysisReport) -> str:
    """将统一 ``DeepAnalysisReport`` 渲染为 llm-section 四件套 HTML。

    复用既有样式类（llm-section / llm-analysis-header / llm-analysis-body /
    llm-badge / llm-tag-a），不新增样式类；不渲染置信度 badge；
    含「（agent 生成）」落款。

    注意：本函数为 badge/三段式旧渲染器，保留作回滚锚点（REQ-2026-08-14
    方案 A 被 Damon 打回时四插件 render_* 切回一行调用）；
    新默认渲染请用 :func:`render_deep_analysis_attribution_html`。
    """
    # ── header：评分 badge + 方向/状态 badge（无置信度）──
    header_parts = []
    if report.no_score:
        header_parts.append('<span class="llm-badge">评分：数据不足</span>')
    else:
        sc = score_css_class(report.score)
        cls = f"llm-badge {sc}".strip()
        header_parts.append(f'<span class="{cls}">{_html_lib.escape(report.score_label)} {report.score:.0f}</span>')
    if report.direction:
        header_parts.append(
            f'<span class="llm-badge">{_html_lib.escape(report.direction_label)}：'
            f"{_html_lib.escape(report.direction)}</span>"
        )
    header_html = f'<div class="llm-analysis-header">{"".join(header_parts)}</div>'

    # ── body：一句话总评 + 要点（信号/依据/动作） + 风险 + 缺口 ──
    body_parts = []
    if report.tl_dr:
        body_parts.append(f"<h4>一句话总评</h4><p>{_html_lib.escape(report.tl_dr)}</p>")
    for i, pt in enumerate(report.points, 1):
        if not pt or not pt.title:
            continue
        body_parts.append(f"<h4>解读要点 {i}：{_html_lib.escape(pt.title)}</h4>")
        seg = []
        if pt.signal:
            seg.append(f"【信号】{_html_lib.escape(pt.signal)}")
        if pt.basis:
            seg.append(f"【依据】{_html_lib.escape(pt.basis)}")
        if pt.action:
            seg.append(f"【动作】{_html_lib.escape(pt.action)}")
        body_parts.append(f"<p>{'。'.join(seg)}。</p>" if seg else "<p></p>")
    if report.risk_note:
        body_parts.append(f"<h4>风险提示</h4><p>{_html_lib.escape(report.risk_note)}</p>")
    if report.data_gap_note:
        body_parts.append(f"<h4>数据缺口说明</h4><p>{_html_lib.escape(report.data_gap_note)}</p>")
    body_html = f'<div class="llm-analysis-body">{"".join(body_parts)}'

    # ── 落款（生成时间 + 数据截至 + agent 生成）──
    signature = _build_signature(report)
    body_html += signature + "</div>"

    return (
        f'<section class="section llm-section">'
        f'<div class="section-title">{_html_lib.escape(report.title)}</div>'
        f"{header_html}{body_html}"
        f"</section>"
    )


# 各报告复用的 LLM 章节 CSS（零新增样式类）。
# 唯一真源：所有报告的 LLM 深度解读章节样式一律引用本常量，禁止在模板里
# 另存手工拷贝（历史教训：backtest.html.j2 / factor_analysis_report.html.j2
# 曾各存一份拷贝，P0-A 新增 .llm-tag-meta 时未同步，
# 导致回测/因子报告的落款无样式）。
# 各报告承载点（backtest head_css / factor 内联 style / attribution 内联 style）
# 均通过 render_page 上下文注入本常量。
LLM_SECTION_CSS = """
        /* LLM 深度解读章节（四报告统一，复用 technical/fundamental 语义） */
        .llm-section { border-left: 4px solid #7c3aed; }
        .llm-section h2 { margin: 0 0 16px 0; font-size: 18px; color: #7c3aed;
                          border-bottom: 2px solid #ede9fe; padding-bottom: 8px; }
        .llm-section .section-title { color: #7c3aed; }
        .llm-analysis-header { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 14px; }
        .llm-badge { display: inline-block; padding: 4px 12px; border-radius: 14px;
                     font-size: 12px; font-weight: 600; background: #ede9fe; color: #6b21a8; }
        .llm-badge-positive { background: #dcfce7; color: #15803d; }
        .llm-badge-negative { background: #fee2e2; color: #b91c1c; }
        .llm-analysis-body h4 { margin: 16px 0 6px 0; font-size: 14px; color: #4c1d95; font-weight: 600; }
        .llm-analysis-body p { margin: 0 0 8px 0; font-size: 13.5px; line-height: 1.7; color: var(--text); }
        /* .llm-tag-a：现仅承载「A股特色」小标记（llm_analyst.py / deep_analysis.py）；
           AI 声明行已于 2026-10-19 经 Damon 授权移除，样式因仍有使用者而保留 */
        .llm-tag-a { display: inline-block; padding: 1px 6px; border-radius: 8px;
                     font-size: 10px; font-weight: 500; background: #fef3c7; color: #92400e; margin-left: 4px; }
        /* 落款（生成时间 / 数据截至）：可判断数据时效 */
        .llm-tag-meta { margin: 4px 0 4px 0 !important; font-size: 11.5px !important;
                        color: #6b7280; font-variant-numeric: tabular-nums; }
"""
