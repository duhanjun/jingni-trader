"""
绩效归因报告模板

生成完整的 HTML 绩效归因报告，包含：
1. 交易统计概览
2. Round-Trip 盈亏归因
3. 按标的盈亏明细
4. 净值曲线 + 回撤
5. 执行质量分析
6. A 股压力期表现
7. LLM 深度解读
"""

import logging

import pandas as pd

import plotly.graph_objects as go

from scripts.plotly_inline import fig_to_html
from scripts.simulation_only_mark import inject_simulation_only_meta as _inject_simulation_only

logger = logging.getLogger("reports-engine.attribution_template")


def make_pnl_by_stock_chart(pnl_df: pd.DataFrame, chart_theme: str = "plotly_white") -> str:
    """生成按标的盈亏条形图"""
    if pnl_df.empty:
        return ""

    df = pnl_df.head(20)  # 最多展示 20 只
    colors = ["#2ca02c" if v >= 0 else "#d62728" for v in df["total_pnl"]]

    fig = go.Figure(
        data=[
            go.Bar(
                x=df["code"],
                y=df["total_pnl"],
                marker_color=colors,
                text=[f"{v:,.2f}" for v in df["total_pnl"]],
                textposition="outside",
            )
        ]
    )

    fig.update_layout(
        title="按标的盈亏归因",
        height=500,
        template=chart_theme,
        yaxis=dict(title="净盈亏（元）", zeroline=True, zerolinecolor="black"),
        xaxis=dict(title="股票代码"),
        showlegend=False,
    )

    return fig_to_html(fig)


def make_round_trip_scatter(round_trips: list, chart_theme: str = "plotly_white") -> str:
    """生成 Round-Trip 散点图：持仓天数 vs 收益率，颜色区分盈亏"""
    if not round_trips:
        return ""

    holding_days = [rt.holding_days for rt in round_trips]
    returns = [rt.return_pct * 100 for rt in round_trips]
    codes = [rt.code for rt in round_trips]
    pnls = [rt.net_pnl for rt in round_trips]
    colors = ["#2ca02c" if rt.is_win else "#d62728" for rt in round_trips]

    fig = go.Figure(
        data=go.Scatter(
            x=holding_days,
            y=returns,
            mode="markers",
            marker=dict(size=8, color=colors, opacity=0.7),
            text=[
                f"{c}<br>盈亏: {p:,.2f}<br>持仓: {h}天<br>收益: {r:.2f}%"
                for c, p, h, r in zip(codes, pnls, holding_days, returns, strict=False)
            ],
            hoverinfo="text",
        )
    )

    fig.add_hline(y=0, line_dash="dash", line_color="gray")

    fig.update_layout(
        title="Round-Trip 分析（持仓天数 vs 收益率）",
        height=450,
        template=chart_theme,
        xaxis=dict(title="持仓天数"),
        yaxis=dict(title="收益率 (%)"),
        showlegend=False,
    )

    return fig_to_html(fig)


def build_attribution_html(
    metrics: dict,
    tx_stats: dict,
    rt_stats: dict,
    pnl_by_stock: pd.DataFrame,
    exec_quality: dict,
    stress_perf: dict,
    consecutive: dict,
    charts: list,
    round_trips: list,
    chart_theme: str = "plotly_white",
    backfill_notice: dict | None = None,
    data_lineage: dict | None = None,
    new_fill_records: list | None = None,
    brinson: dict | None = None,
) -> str:
    """构建绩效归因报告 HTML

    参数:
        metrics: 从净值曲线计算的绩效指标
        tx_stats: 交易统计概览
        rt_stats: Round-trip 统计
        pnl_by_stock: 按标的归因 DataFrame
        exec_quality: 执行质量分析
        stress_perf: 压力期表现
        consecutive: 连胜/连败统计
        charts: 图表 HTML 列表
        round_trips: RoundTrip 对象列表
        backfill_notice: W1/F1「本轮无成交」标注数据（None = 无需标注）。
            W7 起**降级为异常专用**：仅在「口径不一致」时触发（红色）。
            形如 {"reason": str, "n_fills": int, "start_date": str, "end_date": str}
        data_lineage: W7 首屏**数据血缘卡**（每次都出，中性色）。None = 不渲染
            ——生产路径由 render.py 保证非 None（取不到即 raise 由上层 skip）。
            形如 {"scope", "scope_label", "window_start", "window_end",
                  "window_fills", "window_buys", "window_sells", "new_fills",
                  "source_path", "source_sha256", "generated_at"}
        new_fill_records: 本轮新增成交明细（run_id 匹配的记录；无则出中性声明）
    """
    from datetime import datetime
    from scripts.deep_analysis_common import LLM_SECTION_CSS
    from scripts.templates.common_components import (
        build_page_css,
        build_nav_bar_html,
        build_footer_html,
    )

    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    page_css = build_page_css()
    # LLM 章节样式统一引用公共常量，避免与其余报告漂移
    llm_section_css = LLM_SECTION_CSS
    nav_html = build_nav_bar_html()
    footer_html = build_footer_html(
        disclaimer=(
            "本报告由 JingniTrader 基于历史持仓、交易流水与因子模型自动生成，仅供学习研究用途，不构成任何投资建议。"
            "收益归因（行业/风格/因子归因）建立在既定归因模型与历史持仓假设之上，"
            "模型对基准选择、因子定义与归因方法较为敏感，不同方法结论可能存在差异。"
            "归因结果用于解释历史收益来源，不代表未来收益结构，不构成交易依据。"
            "实盘交易有风险，请谨慎决策。"
        )
    )

    # 核心指标卡片
    # 注：card_items 六个键全部依赖 calc_performance_metrics 的返回值，而后者在
    # 净值序列不足 2 点时返回 {}（report_generator.py:117）。此时 cards_html 为空，
    # 模板层必须整段省略「报告概览」section——否则会渲染出一个空 metrics-grid，
    # 在标题与首个图表之间留下一块空白，视觉上呈"断裂"（Damon 2026-08-31 反馈）。
    cards_html = []
    if metrics:
        card_items = [
            ("total_return", "累计收益", True),
            ("annual_return", "年化收益", True),
            ("sharpe_ratio", "夏普比率", True),
            ("max_drawdown", "最大回撤", False),
            ("calmar_ratio", "Calmar比率", True),
            ("win_rate", "胜率", None),
        ]
        for key, label, positive_oriented in card_items:
            val = metrics.get(key)
            if val is None:
                continue
            if key in ("total_return", "annual_return", "max_drawdown", "win_rate", "volatility"):
                formatted = f"{val * 100:.2f}%"
            else:
                formatted = f"{val:.3f}"
            cls = ""
            if positive_oriented is True:
                cls = "positive" if val >= 0 else "negative"
            elif positive_oriented is False:
                cls = "negative" if val < 0 else "positive"
            cards_html.append(
                f'<div class="metric-card"><div class="metric-value {cls}">{formatted}</div>'
                f'<div class="metric-label">{label}</div></div>'
            )

    # 交易统计表
    tx_rows = ""
    if tx_stats:
        tx_rows = f"""
        <tr><td>总成交笔数</td><td>{tx_stats.get("total_trades", 0)}</td></tr>
        <tr><td>买入笔数</td><td>{tx_stats.get("total_buys", 0)}</td></tr>
        <tr><td>卖出笔数</td><td>{tx_stats.get("total_sells", 0)}</td></tr>
        <tr><td>涉及标的数</td><td>{tx_stats.get("unique_stocks", 0)}</td></tr>
        <tr><td>总佣金</td><td>{tx_stats.get("total_commission", 0):,.2f}</td></tr>
        <tr><td>总印花税</td><td>{tx_stats.get("total_stamp_tax", 0):,.2f}</td></tr>
        <tr><td>总滑点成本</td><td>{tx_stats.get("total_slippage", 0):,.2f}</td></tr>
        <tr><td>总交易成本</td><td><b>{tx_stats.get("total_cost", 0):,.2f}</b></td></tr>
        """

    # Round-trip 统计
    rt_rows = ""
    if rt_stats:
        win_rate_pct = rt_stats.get("win_rate", 0) * 100
        rt_rows = f"""
        <tr><td>闭环交易数</td><td>{rt_stats.get("total_round_trips", 0)}</td></tr>
        <tr><td>盈利次数</td><td style="color:#2ca02c">{rt_stats.get("win_count", 0)}</td></tr>
        <tr><td>亏损次数</td><td style="color:#d62728">{rt_stats.get("loss_count", 0)}</td></tr>
        <tr><td>胜率</td><td><b>{win_rate_pct:.1f}%</b></td></tr>
        <tr><td>总净盈亏</td><td><b>{rt_stats.get("total_net_pnl", 0):,.2f}</b></td></tr>
        <tr><td>平均收益率</td><td>{rt_stats.get("avg_return_pct", 0):.2f}%</td></tr>
        <tr><td>平均盈利</td><td style="color:#2ca02c">{rt_stats.get("avg_win", 0):,.2f}</td></tr>
        <tr><td>平均亏损</td><td style="color:#d62728">{rt_stats.get("avg_loss", 0):,.2f}</td></tr>
        <tr><td>盈亏比</td><td>{rt_stats.get("profit_factor", 0):.2f}</td></tr>
        <tr><td>平均持仓天数</td><td>{rt_stats.get("avg_holding_days", 0):.1f}</td></tr>
        """
        if consecutive:
            rt_rows += f"""
            <tr><td>最大连胜</td><td style="color:#2ca02c">{consecutive.get("max_win_streak", 0)}</td></tr>
            <tr><td>最大连败</td><td style="color:#d62728">{consecutive.get("max_loss_streak", 0)}</td></tr>
            """

    # 按标的归因表
    stock_rows = ""
    if not pnl_by_stock.empty:
        for _, row in pnl_by_stock.head(20).iterrows():
            pnl_cls = "positive" if row["total_pnl"] >= 0 else "negative"
            stock_rows += (
                f"<tr>"
                f"<td>{row['code']}</td>"
                f"<td class='{pnl_cls}'>{row['total_pnl']:,.2f}</td>"
                f"<td>{row['trade_count']}</td>"
                f"<td>{row['win_count']}</td>"
                f"<td>{row['win_rate']:.1f}%</td>"
                f"<td>{row['avg_return_pct']:.2f}%</td>"
                f"</tr>"
            )

    # 执行质量表
    eq_rows = ""
    if exec_quality:
        eq_rows = f"""
        <tr><td>总成交额</td><td>{exec_quality.get("total_turnover", 0):,.2f}</td></tr>
        <tr><td>总交易成本</td><td>{exec_quality.get("total_cost", 0):,.2f}</td></tr>
        <tr><td>成本占比</td><td>{exec_quality.get("cost_ratio_bps", 0):.2f} bps</td></tr>
        <tr><td>滑点占比</td><td>{exec_quality.get("slippage_ratio_bps", 0):.2f} bps</td></tr>
        <tr><td>平均单笔规模</td><td>{exec_quality.get("avg_trade_size", 0):,.2f}</td></tr>
        <tr><td>最大单笔规模</td><td>{exec_quality.get("max_trade_size", 0):,.2f}</td></tr>
        """

    # 压力期表现表
    stress_rows = ""
    if stress_perf:
        for name, data in stress_perf.items():
            ret_cls = "positive" if data["return_pct"] >= 0 else "negative"
            stress_rows += (
                f"<tr>"
                f"<td>{name}</td>"
                f"<td class='{ret_cls}'>{data['return_pct']:.2f}%</td>"
                f"<td class='negative'>{data['max_drawdown_pct']:.2f}%</td>"
                f"</tr>"
            )

    # Round-trip 明细表
    rt_detail_rows = ""
    if round_trips:
        for rt in round_trips[:50]:  # 最多 50 条
            pnl_cls = "positive" if rt.net_pnl >= 0 else "negative"
            rt_detail_rows += (
                f"<tr>"
                f"<td>{rt.code}</td>"
                f"<td>{rt.buy_date}</td>"
                f"<td>{rt.sell_date}</td>"
                f"<td>{rt.shares}</td>"
                f"<td>{rt.buy_price:.2f}</td>"
                f"<td>{rt.sell_price:.2f}</td>"
                f"<td>{rt.holding_days}</td>"
                f"<td class='{pnl_cls}'>{rt.net_pnl:,.2f}</td>"
                f"<td class='{pnl_cls}'>{rt.return_pct * 100:.2f}%</td>"
                f"</tr>"
            )

    # 图表区
    charts_html = "".join(f'<div class="section"><div class="chart-container">{c}</div></div>' for c in charts)

    # 「报告概览」section：卡片为空时**整段省略**，不留空 metrics-grid。
    #
    # 为什么是"整段省略"而不是"留个空容器"或"塞占位内容"：
    #   · 空容器 → 标题与首个图表之间出现一段无内容空白，被读作"报告断开"；
    #   · 塞占位（如 0.00% / "数据暂缺"）→ 与本项目"缺失不猜值"红线冲突
    #     （report_generator 在样本不足时返回 {} 而非 0，口径一致）。
    # 卡片为空的真实成因是净值序列不足 2 个交易日（见上方 cards_html 处注释），
    # 属"数据尚不足以计算绩效"，此时最诚实的呈现就是不给概览区。
    overview_html = ""
    if cards_html:
        overview_html = (
            '<div class="section">\n'
            "    <h2>报告概览</h2>\n"
            '    <div class="metrics-grid">\n'
            f"        {''.join(cards_html)}\n"
            "    </div>\n"
            "</div>"
        )

    # 首屏「数据血缘卡」已按 Damon 2026-10-13 指示**移除渲染**（历史背景：W7
    # 曾要求每次都出，实测用户反馈口径块占屏且暴露本机路径）。口径声明仍保留在
    # 报告标题（下方 §3.2 规则 2「标题必须带口径」）；数据源路径 + sha256 指纹
    # 仍完整记录在 JSON 产物 metadata（审计链不断，只是不再上 HTML 首屏）。
    # data_lineage 参数保留：标题与上游 skip 契约仍依赖它，签名不变。
    lineage_html = ""

    # W7（§2.2 / §5.6）：「本轮成交明细」区块——scope 为 account 时也渲染。
    # ⚠️ 措辞订正（2026-09-01，CEO 终审翻案）：本区块数据源是 `new_fill_records`
    # （**按 run_id 匹配 = 本轮**），不是按日期切分。原文统一写「本日」会造成
    # **谓词错配**——同一日二次运行时报告会写「本日无成交」而账户当日确有成交，
    # 这是一句**假话**。故统一为「本轮」（与门户角标 §4 表格第 4 条一致）。
    # N=0 时用**中性色**（0 成交是事实不是错误，禁用红色告警样式，§2.3 硬要求 1）。
    new_fill_html = ""
    if new_fill_records is not None:
        _rows = ""
        for _r in (new_fill_records or [])[:100]:
            _side = "买入" if str(_r.get("side", "")) == "buy" else "卖出"
            _rows += (
                f"<tr><td>{_r.get('trade_date', '')}</td><td>{_r.get('code', '')}</td>"
                f"<td>{_side}</td><td>{_r.get('shares', 0)}</td>"
                f"<td>{float(_r.get('price', 0) or 0):.2f}</td>"
                f"<td>{float(_r.get('commission', 0) or 0):,.2f}</td>"
                f"<td>{float(_r.get('slippage_cost', 0) or 0):,.2f}</td></tr>"
            )
        if _rows:
            new_fill_html = (
                '<div class="section"><h2>本轮成交明细</h2><table>'
                "<thead><tr><th>成交日</th><th>股票代码</th><th>方向</th><th>数量</th>"
                "<th>成交价</th><th>佣金</th><th>滑点成本</th></tr></thead>"
                f"<tbody>{_rows}</tbody></table></div>"
            )
        else:
            new_fill_html = (
                '<div class="section"><h2>本轮成交明细</h2>'
                '<div class="jm-no-fill" style="background:#f5f7fa;border:1px solid #d9e1ec;'
                'border-radius:8px;padding:14px 18px;color:#2f3b47;line-height:1.8;">'
                "本轮无成交：账本未记录属于本轮的成交，"
                "下方归因基于<strong>窗口内全部历史成交</strong>（本轮确实未发生新成交）。"
                "</div></div>"
            )

    # Brinson-Fachler 三因素归因（2026-10-13 接线：此前唯一实现零引用未接线，
    # 文档却承诺该功能）。口径与数值全部来自 analyzer 真实账本计算；数据不足
    # 时出**中性声明**（不编数字、非红色告警——数据不足是事实不是错误）。
    import html as _html_b

    brinson_html = ""
    if brinson:

        def _bfmt(key: str) -> str:
            v = brinson.get(key)
            return (
                f"{float(v):+.4f}" if isinstance(v, (int, float)) else _html_b.escape(str(v if v is not None else "—"))
            )

        brinson_html = (
            '<div class="section"><h2>Brinson 三因素归因（Brinson-Fachler）</h2><table>'
            "<thead><tr><th>效应</th><th>数值</th></tr></thead><tbody>"
            f"<tr><td>配置效应（仓位集中度贡献）</td><td>{_bfmt('allocation_effect')}</td></tr>"
            f"<tr><td>选择效应（选股质量贡献）</td><td>{_bfmt('selection_effect')}</td></tr>"
            f"<tr><td>交互效应</td><td>{_bfmt('interaction_effect')}</td></tr>"
            f"<tr><td><b>总超额收益</b></td><td><b>{_bfmt('total_excess_return')}</b></td></tr>"
            "</tbody></table>"
            f'<p style="color:#5b6b7a;font-size:.85rem;">口径声明：组合权重 = 各标的累计买入成交额占比；'
            f"组合收益 = 各标的 round-trip 净盈亏 / 该标的买入成交额；基准 = 持仓标的等权"
            f"（明示声明口径，链路当前无指数/行业基准数据）；标的数 "
            f"{_html_b.escape(str(brinson.get('n_assets', '—')))}。本节为相对等权口径的收益结构分解，不构成投资建议。</p>"
            "</div>"
        )
    else:
        brinson_html = (
            '<div class="section"><h2>Brinson 三因素归因</h2>'
            '<div style="background:#f5f7fa;border:1px solid #d9e1ec;border-radius:8px;'
            'padding:14px 18px;color:#2f3b47;line-height:1.8;font-size:.9rem;">'
            "本轮持仓标的不足 2 个或买入成交额数据不足，Brinson 归因未计算"
            "（结构性分解需要至少 2 个标的的权重与收益）。</div></div>"
        )

    # W1/F1 → W7：口径不一致 → 标题**追加**异常标记 + 页头醒目横幅。
    # 判据与横幅数据由调用方（plugins/attribution_report/render.py）经
    # inspect_execution_round 单一事实源给出；此处只负责**呈现**，
    # 不改写、不猜测任何数据（成交笔数/起止日期照实取自账本）。
    report_title = "绩效归因报告"
    backfill_banner = ""
    # W7（§3.2 规则 2）：标题**必须带口径**——口径不能只写在正文小字里。
    if data_lineage:
        if data_lineage.get("scope") == "run":
            import html as _html_t

            report_title = (
                f"绩效归因报告（本轮切片 · run_id={_html_t.escape(str(data_lineage.get('run_id', '') or ''))}）"
            )
        else:
            report_title = "绩效归因报告（账户全量）"
    # ⚠️ 已归档（OPEN-2026-0831-35）：本分支按当前架构**不可达**——`show_backfill_notice`
    # 的判据是「声明 scope=run 却渲染了不止本轮」，而渲染窗口正是由
    # `filter_records(scope="run", run_id=...)` 产出，与 `count_new_fills`
    # 共用同一个 run_id 相等谓词，二者**结构上恒等**，故该判据永不成立
    # （穷举 7 种账本形态 × 2 口径 × 4 run_id 共 56 组，无一为真）。
    # 保留代码是为了「口径不一致」通道的语义占位；**不得**为了让它触发而
    # 换一个不同的计数定义——那算出的差异是「另一套口径」，不是「不一致」。
    # 重新启用前须先让「渲染窗口」与「声明窗口」具备真正可分歧的构造。
    #
    # ⚠️ R4（2026-09-01）本分支文案重写：旧文案把标题**整体覆盖**为
    # 「历史账本回溯（非本轮绩效）」，横幅写「本轮无成交」。这两句在**新语义**
    # （口径不一致）下都是**假话**：本通道仅在 scope=run 且 window_fills 不等于
    # new_fills 时触发，而 scope=run 进入渲染前已由 N2 判据①排除 new_fills==0，
    # 即触发时本轮**必有成交**；此时标题若写「非本轮绩效」，会把一份「本轮切片」
    # 报告标记为与事实相反的口径，且**抹掉** §3.2 规则 2 要求的口径声明。
    # 故改为：标题**追加**异常标记（保留口径声明），横幅标题句由 `reason` 派生。
    if backfill_notice:
        import html as _html

        report_title = f"{report_title}（口径不一致 · 勿按声明口径解读）"
        _n_fills = int(backfill_notice.get("n_fills", 0) or 0)
        _start = str(backfill_notice.get("start_date", "") or "—")
        _end = str(backfill_notice.get("end_date", "") or "—")
        _reason = str(backfill_notice.get("reason", "") or "口径不一致：未提供原因")
        backfill_banner = (
            '<div class="jm-backfill-notice" style="background:#fff1f0;border:1px solid #ffa39e;'
            "border-left:6px solid #cf1322;border-radius:8px;padding:16px 20px;margin:0 0 16px 0;"
            'color:#5c0011;line-height:1.7;">'
            '<div style="font-weight:700;font-size:16px;">'
            f"⚠️ {_html.escape(_reason)} —— 口径不一致，勿按声明口径解读</div>"
            f'<p style="margin:8px 0 0 0;">{_html.escape(_reason)}。'
            f"下列数据为<strong>窗口内全部成交</strong>（含非本轮记录）："
            f"共 <b>{_n_fills}</b> 笔成交，"
            f"区间 <b>{_html.escape(_start)} ~ {_html.escape(_end)}</b>。"
            "该窗口与报告声明的口径<strong>不一致</strong>，"
            "不代表纯本轮绩效，请勿作为本轮业绩对外披露。</p>"
            "</div>"
        )

    return _inject_simulation_only(f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<meta name="simulation_only" content="true">
<title>{report_title}</title>
<style>
    /* 统一页面布局 + 导航栏 + 底部版权栏（与其余报告一致） */
    {page_css}
    /* ── 绩效归因报告特有样式 ── */
    tr:hover {{ background: #fafafa; }}
    .positive {{ color: var(--jm-accent); }}
    .negative {{ color: #12a05c; }}
    /* ── LLM 深度解读章节（唯一真源：deep_analysis_common.LLM_SECTION_CSS）── */
    {llm_section_css}
</style>
</head>
<body>
{nav_html}

<div class="header">
    {lineage_html}
    {backfill_banner}
    <h1>{report_title}</h1>
    <p>生成时间: {now_str}</p>
</div>

{overview_html}

{new_fill_html}

{charts_html}

<div class="section">
    <h2>交易统计</h2>
    <table>
        <thead><tr><th>指标</th><th>数值</th></tr></thead>
        <tbody>{tx_rows}</tbody>
    </table>
</div>

<div class="section">
    <h2>Round-Trip 盈亏归因</h2>
    <table>
        <thead><tr><th>指标</th><th>数值</th></tr></thead>
        <tbody>{rt_rows}</tbody>
    </table>
</div>

{brinson_html}

{'<div class="section"><h2>按标的盈亏明细</h2><table><thead><tr><th>股票代码</th><th>总净盈亏</th><th>交易次数</th><th>盈利次数</th><th>胜率</th><th>平均收益率</th></tr></thead><tbody>' + stock_rows + "</tbody></table></div>" if stock_rows else ""}

<div class="section">
    <h2>执行质量分析</h2>
    <table>
        <thead><tr><th>指标</th><th>数值</th></tr></thead>
        <tbody>{eq_rows}</tbody>
    </table>
</div>

{'<div class="section"><h2>A股压力期表现</h2><table><thead><tr><th>压力期</th><th>区间收益</th><th>最大回撤</th></tr></thead><tbody>' + stress_rows + "</tbody></table></div>" if stress_rows else ""}

{'<div class="section"><h2>Round-Trip 明细</h2><table><thead><tr><th>股票代码</th><th>买入日</th><th>卖出日</th><th>数量</th><th>买入价</th><th>卖出价</th><th>持仓天数</th><th>净盈亏</th><th>收益率</th></tr></thead><tbody>' + rt_detail_rows + "</tbody></table></div>" if rt_detail_rows else ""}

<div class="section llm-section">
    <h2>深度解读</h2>
    <!--LLM_ATTRIBUTION_PLACEHOLDER-->
</div>

{footer_html}
</body>
</html>""")
