"""因子分析报告插件 — 渲染器（阶段 C：自包含）。

自包含化：本插件不再依赖 engine.py 内部函数。复用公共库
（scripts.templates.common_components）与本插件 factor_analysis_report.html.j2
模板完成因子分析汇总报告：读 reports/alphalens/<task_id>/*_metrics.json →
聚合因子指标卡片 → 渲染 → 写文件。

触发条件（plugin.yaml）：存在 FACTOR 产物且 alphalens 目录存在（find_by_trigger）。

三期接线（2026-10-14，因子分析批次）：
- 指标卡补充行：从 FACTOR_DIR/ic_report.json 合并渲染 IC Std /
  P(IC>0.02) / P(IC<-0.02) / p(bootstrap) / Rank IC（一期①②③④）；
- 最新截面 Top 表：读 FACTOR 产物最新日期截面按因子值降序 Top N
  （QUANT_FACTOR_TOPN，默认 20，0 关闭）（一期⑤）；
- 自研图集：scripts/charts/factor_charts.py 生成 4 PNG + 分组收益表 +
  <factor>_charts.html（方案 C 精简形态），卡片附「查看图表」链接
  （二期⑥⑦⑧；Windows 默认 0 图环境下的唯一因子图路径）。
"""

from __future__ import annotations

import glob as _glob
import json
import logging
import math
import os
import sys
from datetime import datetime
from typing import Any, Dict, List

# 确保能导入同目录的 factor_analysis_report_llm 辅助模块（自包含约定，与 backtest_report/render.py 一致）
_PLUGIN_DIR = os.path.dirname(os.path.abspath(__file__))
if _PLUGIN_DIR not in sys.path:
    sys.path.insert(0, _PLUGIN_DIR)

# 三期二期（2026-10-14）：自研图集模块（scripts/charts/factor_charts.py）。
# 追加不置顶（OPEN-2026-1010-01 同族纪律：insert(0) 会制造同名模块遮蔽）；
# 图集模块自包含、零包内依赖，按裸名 ``factor_charts`` 导入避开 ``scripts``
# 包名在 sys.modules 的多义性（主调度器 vs 本引擎各自注册过 scripts）。
_CHARTS_DIR = os.path.join(os.path.dirname(os.path.dirname(_PLUGIN_DIR)), "scripts", "charts")
if _CHARTS_DIR not in sys.path:
    sys.path.append(_CHARTS_DIR)

from scripts.deep_analysis_common import LLM_SECTION_CSS
from scripts.templates.common_components import (
    build_page_css,
    build_nav_bar_html,
    build_footer_html,
    render_page,
)

logger = logging.getLogger("reports-engine.plugins.factor_analysis_render")

_DISCLAIMER = (
    "本报告由 JingniTrader 基于历史样本数据自动生成，仅供量化研究与学习用途，不构成任何投资建议。"
    "因子有效性指标（IC、多空收益、夏普等）基于历史截面样本统计，属于历史检验结果；"
    "统计上显著不代表未来仍有效，因子可能因市场结构变化、样本外失效或拥挤交易而衰减。"
    "因子分析结论不构成选股或交易依据，实盘交易有风险，请谨慎决策。"
)


# ---------------------------------------------------------------------------
# 三期接线辅助（2026-10-14）：ic_report.json 补充统计 / Top 表 / 自研图集
# ---------------------------------------------------------------------------


def _fmt_num(v: Any, fmt: str) -> str | None:
    """数值安全格式化：非数值/非有限值返回 None（渲染层不猜、不编）。"""
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(f):
        return None
    return fmt.format(f)


def _load_ic_report_stats(work_dir: str) -> tuple:
    """读 ``<FACTOR_DIR>/ic_report.json`` → ({factor: row}, horizon)。

    前瞻期取值优先级 ret_forward_5d → 1d → 20d → 首个可用键；文件缺失/
    解析失败返回 ({}, "")，卡片只渲染 metrics.json 原有 5 项（fail-open）。
    """
    factor_dir = os.environ.get("FACTOR_DIR") or os.path.join(work_dir, "factors")
    path = os.path.join(factor_dir, "ic_report.json")
    if not os.path.isfile(path):
        return {}, ""
    try:
        with open(path, encoding="utf-8") as fh:
            raw = json.load(fh)
    except (OSError, ValueError):
        return {}, ""
    if not isinstance(raw, dict) or not raw:
        return {}, ""
    for horizon in ("ret_forward_5d", "ret_forward_1d", "ret_forward_20d"):
        rows = raw.get(horizon)
        if isinstance(rows, list) and rows:
            stats = {}
            for row in rows:
                if isinstance(row, dict) and row.get("factor"):
                    stats[str(row["factor"])] = row
            return stats, horizon
    return {}, ""


def _merged_ic_stat_spans(row: Any) -> List[str]:
    """ic_report.json 行 → 汇总卡补充指标 spans（三期一期①②③④）。

    渲染项：IC Std / P(IC>0.02) / P(IC<-0.02) / p(bootstrap) / Rank IC。
    键缺失（旧产物、IC_PVALUE_BOOTSTRAP=0）或非有限值时逐项跳过。
    """
    spans: List[str] = []
    if not isinstance(row, dict):
        return spans
    std = _fmt_num(row.get("ic_std"), "{:.4f}")
    if std:
        spans.append(f"<span><b>IC Std</b>: {std}</span>")
    p_gt = _fmt_num(row.get("ic_positive_ratio_002"), "{:.1%}")
    if p_gt:
        spans.append(f"<span><b>P(IC&gt;0.02)</b>: {p_gt}</span>")
    p_lt = _fmt_num(row.get("ic_negative_ratio_002"), "{:.1%}")
    if p_lt:
        spans.append(f"<span><b>P(IC&lt;-0.02)</b>: {p_lt}</span>")
    pv = _fmt_num(row.get("ic_p_value"), "{:.4f}")
    if pv:
        spans.append(f"<span><b>p(bootstrap)</b>: {pv}</span>")
    ric = _fmt_num(row.get("rank_ic_mean"), "{:+.4f}")
    if ric:
        spans.append(f"<span><b>Rank IC</b>: {ric}</span>")
    return spans


def _load_factor_frame(data: Any, ctx: Any):
    """取因子面板 DataFrame：优先插件收集产物 data["FACTOR"]，否则读 ctx 产物路径。"""
    import pandas as _pd

    df = data.get("FACTOR") if isinstance(data, dict) else None
    if df is None and ctx is not None and hasattr(ctx, "get_artifact"):
        path = ctx.get_artifact("FACTOR")
        if path and os.path.exists(path):
            try:
                df = _pd.read_parquet(path)
            except Exception as e:  # noqa: BLE001
                logger.warning("读取 FACTOR 产物失败（Top 表/图集跳过）: %s", e)
    if isinstance(df, _pd.DataFrame) and not df.empty:
        return df
    return None


def _load_price_frame(ctx: Any):
    """取行情 DataFrame（需含 close 列，供分组/IC 图计算前瞻收益）。"""
    import pandas as _pd

    if ctx is None or not hasattr(ctx, "get_artifact"):
        return None
    path = ctx.get_artifact("DATA")
    if not path or not os.path.exists(path):
        return None
    try:
        df = _pd.read_parquet(path)
    except Exception as e:  # noqa: BLE001
        logger.warning("读取 DATA 行情产物失败（图集跳过）: %s", e)
        return None
    if isinstance(df, _pd.DataFrame) and not df.empty and "close" in df.columns:
        return df
    return None


def _generate_chart_sets(metrics_list: List[Dict[str, Any]], factor_df, price_df, alphalens_dir: str) -> Dict[str, str]:
    """自研图集（三期二期）：按 |IC IR| 降序限量生成，返回 {factor: charts.html 路径}。

    L3 决定性事实：Windows 默认 0 图——本图集是 Windows 用户在因子报告中
    看到图的唯一路径，默认开启；``QUANT_FACTOR_CHARTS=0`` 显式关闭，
    ``QUANT_FACTOR_CHARTS_MAX`` 限量（默认 12，控制报告阶段耗时）。
    单因子失败 fail-open（跳过并 warning，不阻断汇总报告）。
    """
    if os.environ.get("QUANT_FACTOR_CHARTS", "1") != "1":
        return {}
    if factor_df is None or price_df is None:
        return {}
    try:
        max_charts = int(os.environ.get("QUANT_FACTOR_CHARTS_MAX", "12"))
    except (TypeError, ValueError):
        max_charts = 12
    if max_charts <= 0:
        return {}

    import factor_charts  # 自包含裸名导入（sys.path 已追加 _CHARTS_DIR）

    results: Dict[str, str] = {}
    ranked = sorted(
        metrics_list,
        key=lambda m: -abs(float(m.get("ic_ir", 0) or 0)),
    )
    for m in ranked[:max_charts]:
        fname = str(m.get("factor", "") or "")
        if not fname or fname in results:
            continue
        try:
            res = factor_charts.generate_factor_chart_set(factor_df, price_df, alphalens_dir, fname)
            if res.get("html"):
                results[fname] = res["html"]
        except Exception as e:  # noqa: BLE001
            logger.warning("因子图集[%s]生成失败（跳过，不阻断报告）: %s", fname, e)
    return results


def _build_top_tables_html(factor_df, factor_names: List[str], top_n: int) -> str:
    """最新截面因子值 Top N 表（三期一期⑤）。fail-open：数据缺失返回空串。

    读 factor_data.parquet 最新日期截面，按因子值降序取前 top_n 只股票；
    每因子一个可折叠表（<details>），默认全部收起避免页面过载。
    """
    import html as _html_mod

    if factor_df is None or top_n <= 0:
        return ""
    for col in ("code", "date"):
        if col not in factor_df.columns:
            return ""
    try:
        latest = factor_df["date"].max()
        cross = factor_df[factor_df["date"] == latest]
    except Exception:  # noqa: BLE001
        return ""
    if cross.empty:
        return ""

    blocks: List[str] = []
    for fname in factor_names:
        if fname not in cross.columns:
            continue
        s = cross[["code", fname]].dropna(subset=[fname]).sort_values(fname, ascending=False).head(top_n)
        if s.empty:
            continue
        rows = "".join(
            f"<tr><td>{i + 1}</td><td>{_html_mod.escape(str(r['code']))}</td><td>{float(r[fname]):+.4f}</td></tr>"
            for i, (_, r) in enumerate(s.iterrows())
        )
        blocks.append(
            f"<details><summary>{_html_mod.escape(str(fname))}（{len(s)} 只）</summary>"
            '<table border="1" cellpadding="4" cellspacing="0" style="border-collapse:collapse;font-size:.85rem;">'
            "<thead><tr><th>#</th><th>代码</th><th>因子值</th></tr></thead>"
            f"<tbody>{rows}</tbody></table></details>"
        )
    if not blocks:
        return ""
    date_str = _html_mod.escape(str(latest)[:10])
    return (
        '<div class="top-tables"><h2>最新截面因子值 Top 表</h2>'
        f"<p>截面日期：<b>{date_str}</b>；按因子值降序取前 {top_n} 名，"
        "仅按因子值排序展示（不构成任何证券推荐）。</p>" + "".join(blocks) + "</div>"
    )


def render(data: Dict[str, Any], ctx, output_path: str) -> str:
    """渲染因子分析汇总报告。

    参数:
        data: 按 requires 收集的产物
        ctx:  Context 对象
        output_path: 输出 HTML 路径（factor_analysis_report.html）
    """
    _work_dir = os.environ.get("QUANT_WORK_DIR", "./workspace")
    task_id = getattr(ctx, "task_id", "") or "default"
    alphalens_dir = os.path.join(_work_dir, "reports", "alphalens", task_id)
    if not os.path.isdir(alphalens_dir):
        raise RuntimeError(f"未找到 alphalens 因子分析目录: {alphalens_dir}")

    metrics_files = sorted(_glob.glob(os.path.join(alphalens_dir, "*_metrics.json")))
    if not metrics_files:
        raise RuntimeError(f"alphalens 目录下无 *_metrics.json 文件: {alphalens_dir}")

    # 读取所有 metrics.json
    metrics_list = []
    for mf in metrics_files:
        try:
            with open(mf, encoding="utf-8") as f:
                metrics_list.append(json.load(f))
        except Exception:
            pass

    if not metrics_list:
        raise RuntimeError("alphalens metrics 解析结果为空")

    # ── 三期接线（2026-10-14）：补充统计 + Top 表 + 自研图集的数据准备 ──
    ic_stats, ic_horizon = _load_ic_report_stats(_work_dir)
    factor_df = _load_factor_frame(data, ctx)
    price_df = _load_price_frame(ctx)
    chart_links = _generate_chart_sets(metrics_list, factor_df, price_df, alphalens_dir)
    try:
        top_n = int(os.environ.get("QUANT_FACTOR_TOPN", "20"))
    except (TypeError, ValueError):
        top_n = 20

    # 渲染汇总卡片（统一惊泥科技样式）
    cards_html: List[str] = []
    factor_names_order: List[str] = []
    for m in metrics_list:
        verdict = m.get("suggested_verdict", "REVIEW")
        verdict_cls = {"ACCEPT": "signal-bullish", "REVIEW": "signal-warning", "REJECT": "signal-bearish"}.get(
            verdict, "signal-neutral"
        )
        factor_name = m.get("factor", "unknown")
        factor_names_order.append(factor_name)
        factor_html = os.path.join(alphalens_dir, f"{factor_name}_report.html")
        # relpath 基准使用运行时 work_dir/reports，与 output_path 一致
        _runtime_report_dir = os.path.join(_work_dir, "reports")
        factor_link = (
            f'<a href="{os.path.relpath(factor_html, _runtime_report_dir)}" target="_blank" '
            f'class="factor-link">查看详情</a>'
            if os.path.exists(factor_html)
            else ""
        )
        # 三期二期：自研图集链接（Windows 默认 0 图环境下的唯一因子图入口）
        charts_link = ""
        charts_html_path = chart_links.get(factor_name)
        if charts_html_path and os.path.exists(charts_html_path):
            charts_link = (
                f'<a href="{os.path.relpath(charts_html_path, _runtime_report_dir)}" target="_blank" '
                f'class="factor-link">查看图表</a>'
            )
        link_parts = [lnk for lnk in (factor_link, charts_link) if lnk]
        link_row_html = (
            f'<div class="link-row">{"".join(link_parts)}</div>' if link_parts else '<div class="link-row"></div>'
        )
        # 三期一期①②③④：ic_report.json 补充统计行（IC Std / P(IC>0.02) /
        # P(IC<-0.02) / p(bootstrap) / Rank IC），键缺失时整行不渲染
        merged_spans = _merged_ic_stat_spans(ic_stats.get(factor_name))
        merged_row_html = ""
        if merged_spans:
            merged_row_html = (
                f'<div class="metrics-row metrics-extra">{"".join(merged_spans)}</div>'
                f'<div class="metrics-sub">补充统计来源：ic_report.json@{ic_horizon}'
                "（IC Std 为样本口径 ddof=1；p 为 IC 均值 block-bootstrap 双侧检验）</div>"
            )
        cards_html.append(f"""
        <div class="factor-card">
          <h3>{factor_name} <span class="signal-tag {verdict_cls}">{verdict}</span></h3>
          <div class="metrics-row">
            <span><b>IC 均值</b>: {m.get("ic_mean", 0):.4f}</span>
            <span><b>IC IR</b>: {m.get("ic_ir", 0):.4f}</span>
            <span><b>多空夏普</b>: {m.get("long_short_sharpe", 0):.4f}</span>
            <span><b>多空收益</b>: {m.get("long_short_return", 0):.4f}</span>
            <span><b>Top 换手率</b>: {m.get("avg_turnover_top_quantile", 0):.4f}</span>
          </div>
          {merged_row_html}
          {link_row_html}
        </div>""")

    # ── 三期一期⑤：最新截面因子值 Top 表（附加章节，数据缺失时整节不渲染）──
    top_tables_html = _build_top_tables_html(factor_df, factor_names_order, top_n)
    extra_sections_html = top_tables_html

    accept_count = sum(1 for m in metrics_list if m.get("suggested_verdict") == "ACCEPT")
    review_count = sum(1 for m in metrics_list if m.get("suggested_verdict") == "REVIEW")

    # ── 深度解读（自包含 LLM，章节永不空白；无 Key → 规则兜底）──
    from factor_analysis_report_llm import run_factor_analysis_deep_analysis

    try:
        deep_html = run_factor_analysis_deep_analysis(metrics_list, accept_count, review_count)
    except Exception as e:  # noqa: BLE001
        logger.warning(f"因子深度解读生成失败，跳过该章节: {e}")
        deep_html = ""

    # 渲染模板
    html = render_page(
        "factor_analysis_report.html.j2",
        extra_template_dirs=[os.path.dirname(os.path.abspath(__file__))],
        page_css=build_page_css(),
        # LLM 章节样式统一引用公共常量，避免与其余报告漂移
        llm_section_css=LLM_SECTION_CSS,
        nav_html=build_nav_bar_html(),
        footer_html=build_footer_html(disclaimer=_DISCLAIMER),
        generated_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        task_id=task_id,
        num_factors=len(metrics_list),
        accept_count=accept_count,
        review_count=review_count,
        cards_html=cards_html,
        extra_sections_html=extra_sections_html,
        deep_html=deep_html,
    )

    # 写入文件（去末尾换行，与内置输出逐字节一致）
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    html = html.rstrip("\n")
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html)
    return html
