"""
绩效归因与可视化报告引擎主逻辑
整合全流程产物，生成 HTML 报告 + JSON 数据
"""

import os
import sys
import json
import logging
from typing import Dict, Any, List
from datetime import datetime

# ⚠️ 追加不置顶（OPEN-2026-1010-01）：本目录含与主调度器同名的 engine.py，置顶
# insert(0) 会让本引擎加载后的一切裸 `import engine` 命中本文件并缓存进全局共享
# 槽位 sys.modules['engine']（主调度器侧全部拿到错误模块）。追加（append-if-absent）
# 下本目录内部模块名全仓唯一（或已由 sys.modules 命中），解析不受影响。
_ENGINE_DIR = os.path.dirname(os.path.abspath(__file__))
if _ENGINE_DIR not in sys.path:
    sys.path.append(_ENGINE_DIR)
# 显式把本技能的 scripts 包登记进 sys.modules（2026-10-11，OPEN-2026-1010-01 同族收口）：
# `from scripts.config import …` 的解析优先走 sys.modules 而非 sys.path。测试加载器
# 清空 scripts* 缓存后按文件路径加载本引擎时，若仅靠追加位 sys.path 解析，会命中
# 主调度器 scripts（无本技能常量）→ ImportError（LOT_SIZE 实测）。注册后解析与
# sys.path 顺序、槽位残留彻底解耦；与主调度器 execute_stage 的
# _register_subskill_scripts 同机制，只是内置到引擎自身。
import importlib.util as _ilu

_scripts_dir = os.path.join(_ENGINE_DIR, "scripts")
_scripts_spec = _ilu.spec_from_file_location(
    "scripts", os.path.join(_scripts_dir, "__init__.py"), submodule_search_locations=[_scripts_dir]
)
_scripts_pkg = _ilu.module_from_spec(_scripts_spec)
sys.modules["scripts"] = _scripts_pkg
_scripts_spec.loader.exec_module(_scripts_pkg)

import pandas as pd

from scripts.config import REPORT_DIR, ENABLE_PLUGIN

# 归因账本路径单一事实源（OPEN-2026-0828-06：消除产物预检与插件渲染两处推导分叉）
from scripts.attribution_ledger_path import (
    resolve_ledger_path,
    inspect_execution_round,
    DataLineageIncomplete,
)

# 公共可视化报告生成器（阶段 B 提取：供归因/回测报告共用）

# 报告插件框架（懒加载避免循环依赖）
_PLUGIN_LOADED = False


def _ensure_plugins_loaded() -> None:
    """确保插件已扫描注册（懒加载，仅一次）。"""
    global _PLUGIN_LOADED
    if _PLUGIN_LOADED:
        return
    try:
        from plugins.loader import scan as _plugin_scan

        plugins_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "plugins")
        _plugin_scan(plugins_dir)
        _PLUGIN_LOADED = True
    except Exception as e:  # 插件框架异常不影响主流程
        logger.warning(f"报告插件加载异常（已跳过）: {e}")


logger = logging.getLogger("reports-engine")


def _resolve_report_output_dir(ctx) -> str:
    """解析报告输出目录。

    报告产物直接写入归档目录（master engine 在 REPORT 阶段注入
    ``ctx.metadata["report_output_dir"]`` = 归档 step 的 artifacts 目录），
    实现"报告直接生成在归档目录"；未注入时回退到默认 REPORT_DIR
    （保持 reports-engine 独立运行兼容）。

    返回: 报告输出目录绝对路径（目录不存在时自动创建）
    """
    meta = getattr(ctx, "metadata", None) or {}
    out_dir = meta.get("report_output_dir") or ""
    if out_dir and os.path.isdir(out_dir):
        return out_dir
    # 兜底：默认报告目录
    os.makedirs(REPORT_DIR, exist_ok=True)
    return REPORT_DIR


def _detect_report_template(ctx) -> str:
    """
    识别报告模板：technical / fundamental / both

    ⚠️ 本函数**不是意图识别入口**——意图识别唯一入口是 master 的 `parse_intent`，
    插件层不识别意图（声明见 SKILL.md「意图识别唯一入口」段，OPEN-2026-0831-17）。
    本关键词表仅做 REPORT 阶段的报告模板选择；与 parse_intent 的关键词表语义
    不同源，不得混用、不得据此在插件层扩展意图识别。

    统一路由逻辑，不再有量化/非量化标签区分。
    优先级：
    1. ctx.metadata["report_template"] 显式指定
    2. ctx.metadata["report_intent"] 兼容旧字段
    3. 通过用户意图关键词识别
    4. 默认 both（同时生成技术面与基本面两份报告）
    """
    meta = getattr(ctx, "metadata", {}) or {}

    # 1. 显式指定模板
    explicit = meta.get("report_template")
    if explicit in ("technical", "fundamental", "both"):
        return explicit

    # 2. 兼容旧的 report_intent 字段
    intent = meta.get("report_intent")
    if intent in ("technical", "fundamental", "both"):
        return intent

    # 3. 关键词识别
    text = (meta.get("user_intent") or meta.get("user_query") or "").lower()
    tech_keywords = [
        "技术面",
        "技术分析",
        "k线",
        "k 线",
        "趋势",
        "支撑",
        "阻力",
        "形态",
        "macd",
        "rsi",
        "kdj",
        "boll",
        "均线",
        "量价",
        "资金流",
        "龙虎榜",
        "涨跌停",
        "北向",
    ]
    fund_keywords = [
        "基本面",
        "财务",
        "估值",
        "roe",
        "毛利率",
        "净利率",
        "营收",
        "利润",
        "pe",
        "pb",
        "ps",
        "股东",
        "分红",
        "股息",
        "现金流",
        "资产负债",
        "成长性",
        "盈利能力",
        "解禁",
        "回购",
    ]

    tech_hits = sum(1 for kw in tech_keywords if kw in text)
    fund_hits = sum(1 for kw in fund_keywords if kw in text)

    if tech_hits > 0 and fund_hits == 0:
        return "technical"
    if fund_hits > 0 and tech_hits == 0:
        return "fundamental"
    if tech_hits > 0 and fund_hits > 0:
        if tech_hits - fund_hits >= 2:
            return "technical"
        if fund_hits - tech_hits >= 2:
            return "fundamental"
        return "both"

    # 4. 默认两份都生成
    return "both"


def _maybe_render_factor_analysis_report(ctx) -> str:
    """T3-8: 若存在 alphalens 因子分析报告目录，则聚合各因子 metrics.json
    生成独立的因子分析汇总报告 HTML（阶段 C：委托给 factor_analysis_report 插件自包含生成）。

    读取 workspace/reports/alphalens/<task_id>/*_metrics.json，渲染单页 HTML。

    返回
    ----
    生成的 HTML 路径；不存在或无 metrics.json 时返回空字符串
    """
    _work_dir = os.environ.get("QUANT_WORK_DIR", "./workspace")
    task_id = getattr(ctx, "task_id", "") or "default"
    alphalens_dir = os.path.join(_work_dir, "reports", "alphalens", task_id)
    if not os.path.isdir(alphalens_dir):
        return ""

    # 委托因子分析插件自包含生成（直接调用插件 render，不进门户）
    _ensure_plugins_loaded()
    from plugins.registry import get as _plugin_get

    plugin = _plugin_get("factor_analysis_report")
    if plugin is None or not plugin.render:
        logger.warning("factor_analysis_report 插件未注册，跳过因子分析报告")
        return ""

    _report_dir = _resolve_report_output_dir(ctx)
    os.makedirs(_report_dir, exist_ok=True)
    output_path = os.path.join(_report_dir, "factor_analysis_report.html")
    try:
        plugin.render(None, ctx, output_path)
        logger.info(f"因子分析汇总报告已生成: {output_path}")
        return output_path
    except Exception as e:
        logger.warning(f"因子分析汇总报告生成失败: {e}")
        return ""


def _ctx_includes_backtest(ctx) -> bool | None:
    """本流程是否含策略回测阶段（Damon 2026-10-13 指示的披露豁免判据）。

    判据 = ctx.target_stages **显式**不含 BACKTEST → False（不跑回测的报告
    ——归因/执行监控/技术面/基本面等——披露按「不适用 n/a」处理，警示装置
    不渲染）。拿不到 target_stages 时返回 None（调用方沿用 metadata 自声明
    旧口径，不猜——「回测流程忘自声明」仍须退化为 unknown 并被门禁拦下）。
    """
    ts = getattr(ctx, "target_stages", None)
    if ts is None:
        return None
    return "BACKTEST" in list(ts)


def _run_factor_intent_report(ctx) -> Dict[str, Any]:
    """因子/IC 分析意图接管主报告（OPEN-2026-1008-09）。

    主引擎 parse_intent 识别因子/IC 意图后注入 report_intent="factor"（且
    report_template 退位为 "factor" 非三值），本函数作为 REPORT 阶段主路径，两种走向：

    a) alphalens 产物就绪（QUANT_ALPHALENS_REPORT=1 且 FACTOR 阶段已产出
       metrics.json）→ factor_analysis_report 插件作为主报告（真实因子报告，
       走 _run_plugin 统一收口：门户注册 + 策略披露注入自动继承）；
    b) 产物缺失 → 渲染降级说明报告（_render_factor_degradation_notice）：
       明确告知意图已识别、alphalens 报告能力未启用、启用方法与 IC 数据
       所在位置，**绝不渲染个股 technical/fundamental 报告冒充因子分析**。

    返回与 _run_plugin 一致的结果 dict {success, artifact_path, metadata, ...}。
    """
    _ensure_plugins_loaded()
    from plugins.registry import get as _plugin_get

    plugin = _plugin_get("factor_analysis_report")
    task_id = getattr(ctx, "task_id", "") or "default"
    _work_dir = os.environ.get("QUANT_WORK_DIR", "./workspace")
    alphalens_dir = os.path.join(_work_dir, "reports", "alphalens", task_id)
    # 就绪判据 = 目录存在且含至少一份 *_metrics.json（空目录视为未就绪，
    # 避免 factor-engine 侧建了目录但因子全部失败时插件渲染空报告）
    has_alphalens = False
    if os.path.isdir(alphalens_dir):
        try:
            has_alphalens = any(fn.endswith("_metrics.json") for fn in os.listdir(alphalens_dir))
        except OSError:
            has_alphalens = False

    if plugin is not None and getattr(plugin, "render", None) and has_alphalens:
        logger.info("因子/IC 意图 + alphalens 产物就绪 → factor_analysis_report 作为主报告")
        return _run_plugin(ctx, plugin)

    return _render_factor_degradation_notice(
        ctx, plugin_ready=bool(plugin is not None and getattr(plugin, "render", None))
    )


def _render_ic_summary_block(work_dir: str) -> tuple:
    """读 ``<FACTOR_DIR>/ic_report.json`` 渲染真实 IC 摘要表（2026-10-13 用户实测反馈）。

    背景：alphalens 未启用时因子意图产出的是纯说明报告，真实 IC 数据在
    ic_report.json 里却不在报告内，用户须开 QUANT_ALPHALENS_REPORT=1 重跑才能看到。
    本块把 FACTOR 阶段**无条件写出**的 IC 统计直接内嵌进说明报告，让降级产物
    也带真实数据。

    JSON 结构（skills/factor-engine/scripts/processors/ic_analysis.py 写入侧）：
      {fwd_col: [{"factor", "forward_period", "ic_mean", "ic_std", "ic_ir",
                  "ic_positive_ratio", "ic_t_stat"}, ...]}
    三期接线（2026-10-14）新增可选键：ic_positive_ratio_002 / ic_negative_ratio_002 /
    ic_p_value / rank_ic_mean（写入侧详见 processors/ic_analysis.py 三期段），
    存在即随单元格第二行渲染；缺失（旧产物/关闭开关）保持第一行 5 项。
    键缺失/类型异常的单元格渲染 "—"（不猜、不编）；文件缺失/解析失败/空数据
    返回 ("", False)，说明报告保持原纯说明形态。

    返回:
        (html_block, included) — included=True 表示已内嵌 IC 表
    """
    import html as _html_mod
    import math as _math

    factor_dir = os.environ.get("FACTOR_DIR") or os.path.join(work_dir, "factors")
    ic_path = os.path.join(factor_dir, "ic_report.json")
    if not os.path.isfile(ic_path):
        return "", False
    try:
        with open(ic_path, encoding="utf-8") as fh:
            raw = json.load(fh)
    except (OSError, ValueError):
        return "", False
    if not isinstance(raw, dict) or not raw:
        return "", False

    # 转置为 {factor: {fwd_col: row}}，因子按首次出现顺序
    factors_order: List[str] = []
    matrix: Dict[str, Dict[str, Dict[str, Any]]] = {}
    horizons: List[str] = []
    for fwd_col, rows in raw.items():
        if not isinstance(rows, list):
            continue
        horizons.append(str(fwd_col))
        for row in rows:
            if not isinstance(row, dict):
                continue
            fname = str(row.get("factor") or "")
            if not fname:
                continue
            if fname not in matrix:
                matrix[fname] = {}
                factors_order.append(fname)
            matrix[fname][str(fwd_col)] = row
    if not factors_order or not horizons:
        return "", False

    def _esc(v) -> str:
        return _html_mod.escape(str(v))

    def _cell(row: Any) -> str:
        if not isinstance(row, dict):
            return "—"
        ic_mean = row.get("ic_mean")
        t_stat = row.get("ic_t_stat")
        ic_ir = row.get("ic_ir")
        pos = row.get("ic_positive_ratio")
        parts = []
        if ic_mean is not None:
            parts.append(f"IC {float(ic_mean):+.4f}")
        if t_stat is not None:
            parts.append(f"t {float(t_stat):+.2f}")
        if ic_ir is not None:
            parts.append(f"IR {float(ic_ir):+.3f}")
        if pos is not None:
            parts.append(f"正向 {float(pos) * 100:.1f}%")

        # 三期接线（2026-10-14）：第二行渲染新增统计——IC Std / P(IC>0.02) /
        # P(IC<-0.02) / bootstrap p / RankIC。写侧 processors/ic_analysis.py
        # 已随 ic_report.json 输出；键缺失（旧产物/关闭 IC_PVALUE_BOOTSTRAP）
        # 或非有限值时跳过对应片段（不猜、不编）。存量 5 项渲染语义不变。
        line2: List[str] = []
        ic_std = row.get("ic_std")
        if isinstance(ic_std, (int, float)) and _math.isfinite(float(ic_std)):
            line2.append(f"σ {float(ic_std):.4f}")
        pos002 = row.get("ic_positive_ratio_002")
        if isinstance(pos002, (int, float)) and _math.isfinite(float(pos002)):
            line2.append(f"P>+0.02 {float(pos002) * 100:.1f}%")
        neg002 = row.get("ic_negative_ratio_002")
        if isinstance(neg002, (int, float)) and _math.isfinite(float(neg002)):
            line2.append(f"P<-0.02 {float(neg002) * 100:.1f}%")
        pv = row.get("ic_p_value")
        if isinstance(pv, (int, float)) and _math.isfinite(float(pv)):
            line2.append(f"p值 {float(pv):.4f}")
        ric = row.get("rank_ic_mean")
        if isinstance(ric, (int, float)) and _math.isfinite(float(ric)):
            line2.append(f"RankIC {float(ric):+.4f}")

        line1 = " · ".join(parts)
        line2_str = " · ".join(line2)
        if line1 and line2_str:
            return _esc(line1) + "<br>" + _esc(line2_str)
        if line1:
            return _esc(line1)
        if line2_str:
            return _esc(line2_str)
        return "—"

    head = "".join(f"<th>{_esc(h)}</th>" for h in sorted(horizons))
    body_rows = []
    for fname in factors_order:
        cells = "".join(f"<td>{_cell(matrix[fname].get(h))}</td>" for h in sorted(horizons))
        body_rows.append(f"<tr><th>{_esc(fname)}</th>{cells}</tr>")
    block = (
        '<div class="ic-summary">'
        "<p><strong>真实 IC 摘要</strong>（FACTOR 阶段真实计算结果，数据源："
        f"<code>{_esc(ic_path)}</code>；完整 alphalens 报告默认生成（显式设 <code>QUANT_ALPHALENS_REPORT=0</code> 可关闭））"
        # F3 小单（2026-10-14）：IC_TYPE=spearman 时 rank_* 与 ic_* 同值（写侧复用
        # 主序列），诚实副标注而非前端隐藏——低成本消解「两列同值」的用户疑问。
        '<br><span style="font-size:.85rem;color:#666;">注：若 FACTOR 阶段主口径为 '
        "Rank IC（IC_TYPE=spearman），表中 IC 与 RankIC 两列同值。</span></p>"
        '<table border="1" cellpadding="6" cellspacing="0" style="border-collapse:collapse;font-size:.9rem;">'
        f"<thead><tr><th>因子</th>{head}</tr></thead>"
        f"<tbody>{''.join(body_rows)}</tbody>"
        "</table></div>"
    )
    return block, True


def _render_factor_degradation_notice(ctx, plugin_ready: bool = True) -> Dict[str, Any]:
    """因子意图下 alphalens 报告能力未启用时的降级说明报告（OPEN-2026-1008-09）。

    产出一份说明性 HTML（复用 factor_analysis_report.html 文件名，门户按
    report_type=factor_analysis 登记），内容只含可证实信息：
      - 意图已识别（引用用户原话）；
      - 未启用原因：QUANT_ALPHALENS_REPORT 默认开启（Damon 2026-10-14
        裁定，见 skills/factor-engine/scripts/alphalens_adapter.py）；本轮产物
        未就绪的常见原因：显式设 QUANT_ALPHALENS_REPORT=0 关闭、alphalens
        库不可用、或 FACTOR 阶段未产出报告产物；
      - 恢复方法：确认未显式设 0（默认开启）后重跑；
      - IC 数据默认可达：FACTOR 阶段无条件写出 <FACTOR_DIR>/ic_report.json
        （FACTOR_DIR 默认 <QUANT_WORK_DIR>/factors，见 factor-engine run()）。
    **不渲染个股报告冒充因子分析**——这是本缺陷的修复核心。

    返回与 _run_plugin 一致的结果 dict（success=True + degraded=True 标记）。
    """
    out_dir = _resolve_report_output_dir(ctx)
    os.makedirs(out_dir, exist_ok=True)
    output_path = os.path.join(out_dir, "factor_analysis_report.html")
    task_id = getattr(ctx, "task_id", "") or "default"
    user_intent = str(getattr(ctx, "user_intent", "") or "")
    _work_dir = os.environ.get("QUANT_WORK_DIR", "./workspace")

    reason = (
        "factor_analysis_report 插件未注册"
        if not plugin_ready
        else "QUANT_ALPHALENS_REPORT 默认开启；本轮 alphalens 产物未就绪（常见原因：显式设 0 关闭、alphalens 库不可用、或 FACTOR 阶段未产出报告）"
    )

    # 内嵌真实 IC 摘要（文件缺失/解析失败则保持纯说明形态，语义不变）
    ic_block, ic_included = _render_ic_summary_block(_work_dir)

    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>因子分析报告 — 能力未启用说明</title>
<style>
body {{ font-family: "Microsoft YaHei", sans-serif; margin: 2rem auto; max-width: 860px; color: #222; line-height: 1.7; }}
h1 {{ font-size: 1.4rem; border-bottom: 2px solid #4a7; padding-bottom: .4rem; }}
.notice {{ background: #fff8e1; border-left: 4px solid #f0a020; padding: .8rem 1rem; margin: 1rem 0; }}
code {{ background: #f4f4f4; padding: .1rem .35rem; border-radius: 3px; }}
ul {{ padding-left: 1.4rem; }}
</style>
</head>
<body>
<h1>因子分析报告 — 能力未启用说明</h1>
<p><strong>已识别意图</strong>：因子 / IC 分析{("（用户输入：" + user_intent + "）") if user_intent else ""}</p>
<div class="notice">
<p>本轮 <strong>未生成</strong> 个股技术面 / 基本面分析报告——因子分析意图下渲染个股报告会
<strong>冒充</strong>因子分析结论，属缺陷行为（OPEN-2026-1008-09），已禁止。</p>
</div>
<p><strong>原因</strong>：{reason}。</p>
<p><strong>因子计算本身已执行</strong>：FACTOR 阶段的因子值与 IC 结果默认无条件写出，
数据层可达，仅报告渲染层受门控：</p>
<ul>
<li>IC 结果 JSON：<code>&lt;FACTOR_DIR&gt;/ic_report.json</code>（FACTOR_DIR 默认 <code>{_work_dir}/factors</code>，可用 <code>FACTOR_DIR</code> 环境变量自定义）</li>
<li>因子值数据：同目录 <code>factor_data.parquet</code></li>
</ul>
<p><strong>恢复完整因子分析报告</strong>（IC 时序图 / 分层收益 / 换手率等 alphalens 产物）：</p>
<pre><code># 默认开启；确认未显式关闭后重跑同一意图
unset QUANT_ALPHALENS_REPORT        # Linux/macOS（如曾设为 0）
# Windows: set QUANT_ALPHALENS_REPORT= （清空）或设为 1</code></pre>
<p>重跑后本报告位置将替换为完整因子分析报告。</p>
{ic_block}
<p style="color:#888;font-size:.85rem;">任务ID: {task_id} · 本说明由 jingni-trader 自动生成（降级声明，非分析结论）</p>
</body>
</html>
"""
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html)
    logger.info(f"因子意图降级说明报告已生成（alphalens 未启用，不渲染个股报告冒充）: {output_path}")

    try:
        _update_report_portal(
            output_path,
            report_type="factor_analysis",
            title="因子分析（能力未启用说明）",
            task_id=task_id,
        )
    except Exception as e:
        logger.warning(f"降级说明报告门户注册失败（不阻断）: {e}")

    return {
        "success": True,
        "artifact_path": output_path,
        "metadata": {
            "report_type": "factor_analysis",
            "degraded": True,
            "reason": reason,
            "user_intent": user_intent,
            "ic_summary_included": ic_included,
        },
        "degraded": True,
        "message": "因子/IC 分析意图已识别；本轮 alphalens 产物未就绪（QUANT_ALPHALENS_REPORT 默认开启，显式设 0 可关闭），"
        "本轮未渲染个股报告冒充因子分析；IC 数据见 FACTOR_DIR/ic_report.json"
        + ("（真实 IC 摘要已内嵌本报告）" if ic_included else ""),
    }


def _collect_plugin_data(ctx, requires: List[str]) -> Dict[str, Any]:
    """按插件 requires 声明收集产物数据。

    支持的产物：
      - DATA:     行情数据 DataFrame（读 parquet）
      - FACTOR:   因子数据 DataFrame（读 parquet）
      - BACKTEST: 回测产物（返回 backtest_result.json 解析后的 dict + equity_curve）
      其余未知产物：返回其 artifact 路径字符串（由插件自行读取）。
    """
    import pandas as _pd

    data: Dict[str, Any] = {}
    for key in requires:
        if not hasattr(ctx, "get_artifact"):
            continue
        path = ctx.get_artifact(key)
        if not path:
            continue
        try:
            if key in ("DATA", "FACTOR"):
                data[key] = _pd.read_parquet(path) if os.path.exists(path) else None
            elif key == "BACKTEST":
                # 回测目录：返回 dir 路径 + 净值曲线
                bt = {"dir": os.path.dirname(path) if os.path.exists(path) else ""}
                eq_path = os.path.join(os.path.dirname(path), "equity_curve.parquet")
                bt["equity_curve"] = _pd.read_parquet(eq_path) if os.path.exists(eq_path) else None
                data[key] = bt
            else:
                data[key] = path
        except Exception as e:
            logger.warning(f"插件产物[{key}]收集失败: {e}")
            data[key] = None
    return data


def _run_plugin(ctx, plugin) -> Dict[str, Any]:
    """运行报告插件：收集产物 → 调 render → 写文件 → 注册门户。

    参数:
        ctx:    Context 对象
        plugin: ReportPlugin（已由 loader 注册，含 render 函数）
    返回:
        与其它 _run_*_report 一致的结果 dict {success, artifact_path, ...}
    """
    if plugin.render is None:
        return {
            "success": False,
            "artifact_path": "",
            "metadata": {},
            "error": f"插件[{plugin.id}]无 render 函数",
        }

    try:
        # 收集产物数据
        data = _collect_plugin_data(ctx, plugin.requires)

        # 输出路径：报告直接写入解析后的输出目录（默认 <QUANT_WORK_DIR>/reports，
        # master engine 注入 report_output_dir 时写入归档 step 目录）。
        # 文件名：插件可声明 output_file（如回测报告固定 report.html），缺省为 {id}.html。
        out_dir = _resolve_report_output_dir(ctx)
        os.makedirs(out_dir, exist_ok=True)
        out_name = getattr(plugin, "output_file", "") or f"{plugin.id}.html"
        output_path = os.path.join(out_dir, out_name)

        # 调用插件 render
        html = plugin.render(data, ctx, output_path)

        if not html or not os.path.exists(output_path):
            # render 未写文件则框架代写
            if html:
                with open(output_path, "w", encoding="utf-8") as f:
                    f.write(html)
            else:
                return {
                    "success": False,
                    "artifact_path": "",
                    "metadata": {},
                    "error": f"插件[{plugin.id}]未返回 HTML",
                }

        # ── 方案 C：策略披露标注强制注入（文件级）──────────────────────
        # 位置：**文件落盘之后、注册门户之前**。
        #   为何文件级而非内存字符串注入（[实测]）：9 个插件中 5 个自行
        #   open(output_path,"w") 写盘，框架仅在 render 未写文件时才代写；
        #   fallback 插件是复制文件（内存 html 与磁盘内容可不一致）。
        #   只有「落盘后读回 → 注入 → 写回」才能保证磁盘产物一定有标注。
        #   为何在此处：_run_plugin 是全部插件报告的唯一调度收口
        #   （[实测] 7 处调用：315/448/588/600/619/627/988），
        #   **新增插件自动继承，无需改动本段代码**。
        # 失败语义：注入失败**不阻断**报告生成（与门户注册同处理级别），
        #   仅记 warning——由门禁（扫真实产物）兜底拦截，避免单点故障击穿管线。
        try:
            from scripts.strategy_disclosure import (
                disclosure_from_metadata,
                inject_strategy_disclosure_file,
            )

            _sd_meta = ctx.metadata if hasattr(ctx, "metadata") else None
            _sd = disclosure_from_metadata(_sd_meta, includes_backtest=_ctx_includes_backtest(ctx))
            if not inject_strategy_disclosure_file(output_path, _sd):
                logger.warning(f"插件[{plugin.id}]策略披露标注注入失败（门禁将拦截）: {output_path}")
        except Exception as sd_e:
            logger.warning(f"插件[{plugin.id}]策略披露标注注入异常（不阻断）: {sd_e}")

        # ── P1-3 方案C §6.2：指数展开上下文披露（文件级，2026-10-15）──────
        # 与策略披露同收口同语义：_run_plugin 唯一收口、文件级注入、失败不阻断。
        # expanded=True 报展开口径（指数/只数/来源）；expanded=False 报失败
        # 原因 + 截面局限警示（P2-6 验收点：单资产退化报告必须自带解释）。
        # 无 index_context（非指数池）→ 不注入任何块。
        try:
            from scripts.strategy_disclosure import inject_index_context_notice_file

            _meta_src = ctx.metadata if hasattr(ctx, "metadata") else None
            if not inject_index_context_notice_file(output_path, _meta_src):
                # False 含「无上下文」的正常情形，仅记 debug 级信息，不告警
                logger.debug(f"插件[{plugin.id}]指数展开提示未注入（无上下文或不可注入）: {output_path}")
        except Exception as idx_e:
            logger.warning(f"插件[{plugin.id}]指数展开提示注入异常（不阻断）: {idx_e}")

        # ── P0-3（REQ-2026-1017 开发者反馈）：数据新鲜度提示（文件级）──────
        # 与上两个披露同收口同语义：ctx.metadata["data_fetch_warnings"] 含
        # no_trading_data 告警（非交易日 / 受限网络回退最近交易日 / 全链失败）
        # 时，在报告 body 顶部注入「今日无交易数据，已回退至最近交易日 X」
        # 用户可见提示条。无告警不注入；失败不阻断（同前两个披露的处理级别）。
        try:
            from scripts.strategy_disclosure import inject_data_freshness_notice_file

            _meta_src2 = ctx.metadata if hasattr(ctx, "metadata") else None
            if not inject_data_freshness_notice_file(output_path, _meta_src2):
                logger.debug(f"插件[{plugin.id}]数据新鲜度提示未注入（无告警或不可注入）: {output_path}")
        except Exception as df_e:
            logger.warning(f"插件[{plugin.id}]数据新鲜度提示注入异常（不阻断）: {df_e}")

        # 注册门户（report_type 使用插件声明的兼容类型，默认=插件 id）
        plugin_report_type = getattr(plugin, "report_type", None) or plugin.id
        try:
            _update_report_portal(
                output_path,
                report_type=plugin_report_type,
                title=f"{plugin.label}报告",
                task_id=ctx.task_id if hasattr(ctx, "task_id") else "",
            )
        except Exception as e:
            logger.warning(f"插件[{plugin.id}]门户注册失败: {e}")

        logger.info(f"插件[{plugin.id}]报告已生成: {output_path}")
        return {
            "success": True,
            "artifact_path": output_path,
            "metadata": {"plugin_id": plugin.id, "report_type": plugin_report_type},
            "error": "",
        }
    except DataLineageIncomplete:
        # W7（§3.2 规则 3 / AC7）：血缘卡必填字段取不到 → **原样向上抛**。
        # 绝不能在此被吞成 `success=False` 的通用失败：`_run_plugin_enhanced`
        # 依赖异常类型把它翻译成 **skipped 契约**（success=True + 零产物 +
        # skipped=True）；吞掉就退化成"报告生成失败"，与 W3 定下的层级语义冲突。
        raise
    except Exception as e:
        logger.error(f"插件[{plugin.id}]运行异常: {e}")
        return {
            "success": False,
            "artifact_path": "",
            "metadata": {},
            "error": str(e),
        }


def _run_plugin_by_id(ctx, plugin_id: str) -> str:
    """按插件 id 运行插件并返回生成的 HTML 路径。

    阶段 B：内置 _run_*_report 委托给自包含插件时使用。插件缺失或生成失败时抛异常。

    参数:
        ctx: Context 对象
        plugin_id: 插件 id（如 portfolio_report / execution_report / attribution_report）
    返回:
        生成的 HTML 文件绝对路径
    抛出:
        RuntimeError: 插件未注册或生成失败
    """
    _ensure_plugins_loaded()
    from plugins.registry import get as _plugin_get

    plugin = _plugin_get(plugin_id)
    if plugin is None:
        raise RuntimeError(f"插件未注册: {plugin_id}")

    result = _run_plugin(ctx, plugin)
    if not result or not result.get("success"):
        raise RuntimeError(result.get("error") if isinstance(result, dict) else f"插件[{plugin_id}]生成失败")
    return result.get("artifact_path")


def _augment_backtest_metadata(result: Dict[str, Any]) -> Dict[str, Any]:
    """为回测报告结果补充兼容 metadata（metrics / report_data_path / num_charts）。

    回测插件 render 已落盘 report_data.json（含 metrics），但 _run_plugin 的
    返回值仅含 plugin_id/report_type。此处从 report_data.json 还原原回测路由
    的 metadata 契约，保证下游（master engine / test_skill_pairs）兼容。
    """
    if not result or not result.get("success"):
        return result

    html_path = result.get("artifact_path", "")
    _report_dir = os.path.dirname(html_path) if html_path else ""
    data_path_out = os.path.join(_report_dir, "report_data.json") if _report_dir else ""

    report_data = {}
    if data_path_out and os.path.exists(data_path_out):
        try:
            with open(data_path_out, encoding="utf-8") as f:
                report_data = json.load(f)
        except Exception as e:
            logger.warning("读取 report_data.json 失败: %s", e)

    metadata = dict(result.get("metadata") or {})
    metadata["metrics"] = report_data.get("metrics", {}) or {}
    metadata["report_data_path"] = data_path_out
    metadata["num_charts"] = report_data.get("num_charts", 0)
    result["metadata"] = metadata
    return result


def _augment_fallback_metadata(result: Dict[str, Any]) -> Dict[str, Any]:
    """为兜底插件结果补充兼容 metadata（report_data_path / report_template）。

    兜底插件（fallback_report，自包含）委托技术/基本面插件生成默认个股报告，
    其 render 仅返回主报告 HTML，_run_plugin 只保留 plugin_id/report_type。
    此处从输出目录的 report_data.json 还原默认报告的 metadata 契约，供下游读取。
    """
    if not result or not result.get("success"):
        return result

    html_path = result.get("artifact_path", "")
    _report_dir = os.path.dirname(html_path) if html_path else ""
    data_path_out = os.path.join(_report_dir, "report_data.json") if _report_dir else ""

    report_data = {}
    if data_path_out and os.path.exists(data_path_out):
        try:
            with open(data_path_out, encoding="utf-8") as f:
                report_data = json.load(f)
        except Exception as e:
            logger.warning("读取 report_data.json 失败: %s", e)

    metadata = dict(result.get("metadata") or {})
    metadata["report_data_path"] = data_path_out
    metadata["report_template"] = report_data.get("report_template", "both")
    if report_data.get("artifacts"):
        metadata["all_artifacts"] = report_data["artifacts"]
    metadata["llm_status"] = report_data.get("llm_status", "")
    result["metadata"] = metadata
    return result


# 模板类报告插件（技术/基本面）的 report_type → 门户 type / 标题 / LLM analyst_type
_TEMPLATE_PLUGIN_INFO = {
    "technical_report": {
        "portal_type": "technical_report",
        "portal_title": "个股分析-技术面",
        "analyst_type": "technical",
    },
    "fundamental_report": {
        "portal_type": "fundamental_report",
        "portal_title": "个股分析-基本面",
        "analyst_type": "fundamental",
    },
}


def _collect_plugin_llm_prompts(ctx, plugins) -> Dict[str, Any]:
    """收集模板类报告插件的 LLM prompt（供深度解读注入）。

    技术/基本面插件渲染时已通过 compute_report_data 产出带占位符的 HTML，
    但未在插件内做 LLM 调用；此处复用同一公共计算提取 prompt，交由
    聚合层统一注入深度解读。
    """
    prompts: Dict[str, Any] = {}
    try:
        from scripts.template_engine import compute_report_data
    except Exception:
        return prompts

    for plugin in plugins:
        info = _TEMPLATE_PLUGIN_INFO.get(getattr(plugin, "id", ""))
        if not info:
            continue
        template_id = info["analyst_type"]  # technical / fundamental
        try:
            comp = compute_report_data(template_id, ctx)
            if comp and comp.get("llm_prompt"):
                prompts[template_id] = comp["llm_prompt"]
        except Exception as e:
            logger.warning(f"插件[{plugin.id}] LLM prompt 收集失败: {e}")
    return prompts


def _run_plugin_many(ctx, plugins: List) -> Dict[str, Any]:
    """多插件联合生成 + 统一汇总（门户注册 / LLM 解读 / report_data.json）。

    用于 report_template="both" 等技术+基本面多命中场景：
    1. 逐个运行插件生成 HTML（支持各自 output_file）
    2. 收集 LLM prompt → 注入深度解读（技术/基本面占位符）
    3. 逐个注册门户（技术/基本面分别注册，同类型不同文件共存）
    4. 汇总 report_data.json（artifacts + llm_status）

    返回:
        result dict {success, artifact_path, metadata, error}；
        metadata 含 report_data_path / all_artifacts。
    """
    _out_dir = _resolve_report_output_dir(ctx)
    os.makedirs(_out_dir, exist_ok=True)

    generated_paths: List[str] = []
    llm_prompts: Dict[str, Any] = {}
    errors: List[str] = []

    # ── 1. 逐个运行插件生成 HTML ──
    for plugin in plugins:
        try:
            result = _run_plugin(ctx, plugin)
            if result and result.get("success"):
                generated_paths.append(result["artifact_path"])
            else:
                err = (result or {}).get("error") or f"插件[{plugin.id}]生成失败"
                errors.append(err)
                logger.error(f"插件[{plugin.id}]生成失败: {err}")
        except Exception as e:
            errors.append(f"插件[{getattr(plugin, 'id', '?')}]异常: {e}")
            logger.error(f"插件[{getattr(plugin, 'id', '?')}]异常: {e}")

    if not generated_paths:
        return {
            "success": False,
            "artifact_path": "",
            "metadata": {},
            "error": "所有插件报告生成失败: " + "；".join(errors),
        }

    # ── 2. 收集 LLM prompt 并注入深度解读 ──
    llm_prompts = _collect_plugin_llm_prompts(ctx, plugins)
    llm_responses: Dict[str, Any] = {}
    llm_status = "skipped"
    if llm_prompts:
        try:
            from scripts.llm_client import generate_analysis, is_available

            if is_available():
                logger.info("开始调用 LLM 生成深度解读...")
                for analyst_type, prompt_data in llm_prompts.items():
                    resp = generate_analysis(prompt_data)
                    if resp:
                        llm_responses[analyst_type] = resp
                    else:
                        logger.warning(f"  {analyst_type}: LLM 返回为空，使用规则模板兜底")
                llm_status = "success" if llm_responses else "failed"
            else:
                llm_status = "skipped"
                logger.info("未配置 QUANT_LLM_API_KEY，跳过 LLM 调用，深度解读使用规则模板兜底")
        except Exception as e:
            llm_status = "failed"
            logger.warning(f"LLM 调用异常: {e}，深度解读使用规则模板兜底")
        # 无论 LLM 是否成功，都替换占位符（失败时用规则模板生成兜底内容）
        from scripts.deep_analysis import inject_deep_analysis

        inject_deep_analysis(generated_paths, llm_responses, llm_prompts)

    # ── 3. 逐个注册门户（技术/基本面分别注册） ──
    for path in generated_paths:
        fname = os.path.basename(path)
        info = None
        for pid, cfg in _TEMPLATE_PLUGIN_INFO.items():
            if fname.startswith(pid.split("_")[0]) and pid in fname:
                info = cfg
                break
        if info is None:
            # 按文件名猜测（兼容非标准命名）
            if "technical" in fname:
                info = _TEMPLATE_PLUGIN_INFO["technical_report"]
            elif "fundamental" in fname:
                info = _TEMPLATE_PLUGIN_INFO["fundamental_report"]
        _rtype = info["portal_type"] if info else "report"
        _title = info["portal_title"] if info else ""
        try:
            _update_report_portal(
                path,
                _rtype,
                title=_title,
                task_id=ctx.task_id if hasattr(ctx, "task_id") else "",
            )
        except Exception as e:
            logger.warning(f"门户注册失败（不阻断）: {e}")

    # ── 4. 汇总 report_data.json ──
    template_choice = _detect_report_template(ctx)
    report_data = {
        "report_template": template_choice,
        "generated_at": datetime.now().isoformat(),
        "artifacts": generated_paths,
        "llm_status": llm_status,
        # P1-5（REQ-2026-1017 开发者反馈）：llm_prompts 必须随 report_data.json
        # 落盘——attribution 插件路径的 metadata 回填读的就是本文件
        # （_run_plugin_enhanced → report_data.get("llm_prompts", ...)），
        # 不写则回填端永远落到空结构，反馈实测的「未回填」断链正在此处。
        "llm_prompts": llm_prompts,
    }
    data_path_out = os.path.join(_out_dir, "report_data.json")
    with open(data_path_out, "w", encoding="utf-8") as f:
        json.dump(report_data, f, ensure_ascii=False, indent=2, default=str)

    # T3-8: 若存在 alphalens 因子分析报告，则追加为附加产物（不进门户）
    factor_report_path = _maybe_render_factor_analysis_report(ctx)
    if factor_report_path:
        generated_paths.append(factor_report_path)
        report_data["artifacts"] = generated_paths
        with open(data_path_out, "w", encoding="utf-8") as f:
            json.dump(report_data, f, ensure_ascii=False, indent=2, default=str)

    return {
        "success": True,
        "artifact_path": generated_paths[0],
        "metadata": {
            "report_template": template_choice,
            "report_data_path": data_path_out,
            "all_artifacts": generated_paths,
            "llm_prompts": llm_prompts,
            "llm_status": llm_status,
            "factor_report_path": factor_report_path or "",
        },
        "error": "",
    }


# 无兜底插件时抛此异常，由 run() 回退到终极兜底 _run_builtin_fallback
class _NoPluginMatched(Exception):
    """无插件命中且无兜底插件，需回退终极兜底。"""


def _run_plugin_auto(ctx) -> Dict[str, Any]:
    """统一插件执行入口：匹配 → 聚合 → 兜底。

    路由语义（等价收敛后的两分支）：
    1. BACKTEST 产物存在且 backtest_report 命中 → 优先回测报告。
       回测是完整策略管线的明确产物，优先级高于默认 report_template
       （与 master engine 的 REPORT 产物判断一致：有 BACKTEST 时输出 report.html）。
    2. 显式 report_template（technical/fundamental/both，无 BACKTEST）→
       过滤出模板类插件，多命中（both）走 _run_plugin_many，单命中走 _run_plugin。
    3. 其余通用 find_by_trigger 匹配（技术/基本面/资金流等）。
    4. 全部未命中 → 兜底插件（find_fallback）生成默认个股报告。
    5. 无兜底插件 → 抛 _NoPluginMatched，由 run() 回退终极兜底 _run_builtin_fallback。
    """
    meta = getattr(ctx, "metadata", {}) or {}
    explicit_template = meta.get("report_template")
    if explicit_template not in ("technical", "fundamental", "both"):
        explicit_template = None

    _ensure_plugins_loaded()
    from plugins.registry import find_by_trigger as _plugin_find

    matched = _plugin_find(ctx)

    # ── 1. 回测优先：BACKTEST 产物存在且回测插件命中 ──
    backtest = [p for p in matched if getattr(p, "id", "") == "backtest_report"]
    if backtest:
        logger.info("命中回测插件 backtest_report（BACKTEST 产物优先）")
        result = _run_plugin(ctx, backtest[0])
        return _augment_backtest_metadata(result)

    # ── 1.5 因子/IC 分析意图接管（OPEN-2026-1008-09）─────────────────
    # 主引擎注入 report_intent="factor" 且 report_template="factor"（非三值 →
    # 分支 2 显式模板不会以 both 个股报告遮蔽）。本分支两种走向：
    #   a) alphalens 产物就绪 → factor_analysis_report 作为主报告（真实因子报告）；
    #   b) 产物缺失 → 渲染降级说明报告，**禁止渲染个股 technical/fundamental
    #      报告冒充因子分析**（该冒充即本缺陷的投诉主体）。
    if meta.get("report_intent") == "factor":
        return _run_factor_intent_report(ctx)

    # ── 2. 显式模板请求：仅保留模板类插件 ──
    if explicit_template:
        template_plugins = [p for p in matched if getattr(p, "id", "") in _TEMPLATE_PLUGIN_INFO]
        if template_plugins:
            if len(template_plugins) > 1:
                logger.info(f"显式模板 [{explicit_template}] 多插件命中: {[p.id for p in template_plugins]}，联合生成")
                return _run_plugin_many(ctx, template_plugins)
            plugin = template_plugins[0]
            logger.info(f"显式模板 [{explicit_template}] 命中插件: [{plugin.id}] {plugin.label}")
            return _run_plugin(ctx, plugin)
        # 模板插件未命中（如缺少 DATA）→ 落入兜底/内置
        logger.warning(f"显式模板 [{explicit_template}] 无插件命中，走兜底")

    # ── 3. 其余通用匹配（排除回测 + 附加产物插件，避免干扰） ──
    # factor_analysis_report 是"附加产物"：始终由 _run_plugin_many 内部
    # _maybe_render_factor_analysis_report 按需追加
    # （alphalens 目录缺失时静默跳过），不进门户、不阻断主报告，故不参与主匹配。
    generic = [
        p
        for p in matched
        if getattr(p, "id", "") != "backtest_report" and getattr(p, "id", "") != "factor_analysis_report"
    ]
    if generic:
        if len(generic) > 1:
            logger.info(f"多插件命中: {[p.id for p in generic]}，联合生成")
            return _run_plugin_many(ctx, generic)
        plugin = generic[0]
        logger.info(f"命中报告插件: [{plugin.id}] {plugin.label}")
        return _run_plugin(ctx, plugin)

    # ── 4. 兜底插件 ──
    from plugins.registry import find_fallback as _plugin_fallback

    fallback = _plugin_fallback()
    if fallback is not None:
        logger.info(f"使用兜底插件: [{fallback.id}] {fallback.label}")
        result = _run_plugin(ctx, fallback)
        return _augment_fallback_metadata(result)

    # ── 5. 无兜底插件 → 回退内置模板 ──
    raise _NoPluginMatched()


def _update_report_portal(
    html_path: str,
    report_type: str,
    title: str = "",
    task_id: str = "",
    live: bool = False,
    **extra: Any,
) -> None:
    """报告生成成功后更新 manifest.json 并刷新门户页 index.html。

    参数:
        html_path: 报告 HTML 文件绝对路径
        report_type: 报告类型（technical_report/fundamental_report/portfolio/execution/attribution/backtest）
        title: 报告标题（空时按类型取默认）
        task_id: 任务 ID
        live: 是否为 LIVE 实时报告
        **extra: 额外字段（如 backend/snapshot_file）
    """
    try:
        from scripts.report_portal import upsert_report, generate_portal

        _report_dir = os.path.dirname(html_path)
        upsert_report(
            report_dir=_report_dir,
            report_type=report_type,
            file_path=html_path,
            title=title or None,
            task_id=task_id,
            live=live,
            **extra,
        )
        generate_portal(_report_dir)
    except Exception as e:
        logger.warning(f"更新报告门户失败（不阻断）: {e}")


def _mark_report_skipped_in_portal(ctx, report_type: str, reason: str, message: str) -> None:
    """报告级 skip 时，把门户 manifest 中已有的同类型记录标记为「本轮已跳过」。

    为什么 skip 也必须碰门户（W3 / P0 根治，2026-08-31）：
        skip 是**零产物**语义。若只是"不产出、不登记"，manifest 里躺着的
        **上一轮**同类型报告会继续被门户展示，用户在 15:00 定时刷新后看到的仍
        是一份标题为「绩效归因报告」的旧报告，误读为"本轮刷新成功了"——而其中的
        盈亏来自历史成交。这与本次治理的 P0 是同一个缺陷的另一种呈现形态。

    失败语义：与 `_update_report_portal` 同级别，**不阻断**（仅 warning）。
    skip 本身的正确性不依赖门户留痕；留痕是防误读，不是判据。
    """
    try:
        from scripts.report_portal import generate_portal, mark_report_skipped

        _report_dir = _resolve_report_output_dir(ctx)
        mark_report_skipped(_report_dir, report_type, reason=reason, message=message)
        generate_portal(_report_dir)
    except Exception as e:
        logger.warning(f"skip 标记门户失败（不阻断）: {e}")


def _build_attribution_llm_prompt(
    rt_stats: dict,
    pnl_by_stock: pd.DataFrame,
    exec_quality: dict,
    stress_perf: dict,
) -> dict:
    """构建绩效归因 LLM prompt"""
    system_prompt = (
        "你是一位专业的量化投资绩效分析师。请根据以下绩效归因数据，"
        "生成一份结构化的绩效归因分析报告。要求：\n"
        "1. 分析盈亏的主要来源（按标的/按持仓时间/按交易方向）\n"
        "2. 评估交易执行质量（费用占比/滑点）\n"
        "3. 识别交易模式中的优势与不足\n"
        "4. 给出具体的改进建议\n"
        "请以 JSON 格式返回，包含以下字段：\n"
        '{"overall_summary": "总体评价", "pnl_source_analysis": "盈亏来源分析", '
        '"execution_quality_analysis": "执行质量分析", "pattern_analysis": "交易模式分析", '
        '"improvement_suggestions": "改进建议", "risk_assessment": "风险评估"}'
    )

    # 构建用户 prompt
    parts = []
    if rt_stats:
        parts.append("=== Round-Trip 统计 ===")
        parts.append(f"闭环交易数: {rt_stats.get('total_round_trips', 0)}")
        parts.append(f"胜率: {rt_stats.get('win_rate', 0) * 100:.1f}%")
        parts.append(f"总净盈亏: {rt_stats.get('total_net_pnl', 0):,.2f}")
        parts.append(f"盈亏比: {rt_stats.get('profit_factor', 0):.2f}")
        parts.append(f"平均持仓天数: {rt_stats.get('avg_holding_days', 0):.1f}")

    if not pnl_by_stock.empty:
        parts.append("\n=== 按标的盈亏（前10） ===")
        for _, row in pnl_by_stock.head(10).iterrows():
            parts.append(
                f"{row['code']}: 盈亏={row['total_pnl']:,.2f}, "
                f"交易次数={row['trade_count']}, 胜率={row['win_rate']:.1f}%, "
                f"平均收益={row['avg_return_pct']:.2f}%"
            )

    if exec_quality:
        parts.append("\n=== 执行质量 ===")
        parts.append(f"总成交额: {exec_quality.get('total_turnover', 0):,.2f}")
        parts.append(f"成本占比: {exec_quality.get('cost_ratio_bps', 0):.2f} bps")
        parts.append(f"滑点占比: {exec_quality.get('slippage_ratio_bps', 0):.2f} bps")

    if stress_perf:
        parts.append("\n=== 压力期表现 ===")
        for name, data in stress_perf.items():
            parts.append(f"{name}: 收益={data['return_pct']:.2f}%, 回撤={data['max_drawdown_pct']:.2f}%")

    return {
        "system_prompt": system_prompt,
        "user_prompt": "\n".join(parts),
    }


def _build_fallback_attribution(prompt_data: Dict[str, Any]) -> Dict[str, Any]:
    """LLM 不可用时，生成规则兜底绩效归因解读"""
    user_prompt = prompt_data.get("user_prompt", "")

    # 从 prompt 中提取关键数据
    import re

    win_rate_match = re.search(r"胜率:\s*([\d.]+)%", user_prompt)
    win_rate = float(win_rate_match.group(1)) if win_rate_match else 0

    pnl_match = re.search(r"总净盈亏:\s*([-\d,.]+)", user_prompt)
    total_pnl = float(pnl_match.group(1).replace(",", "")) if pnl_match else 0

    pf_match = re.search(r"盈亏比:\s*([\d.]+)", user_prompt)
    profit_factor = float(pf_match.group(1)) if pf_match else 0

    cost_match = re.search(r"成本占比:\s*([\d.]+)\s*bps", user_prompt)
    cost_bps = float(cost_match.group(1)) if cost_match else 0

    # 规则生成
    if total_pnl > 0:
        overall = f"本期交易整体盈利，总净盈亏 {total_pnl:,.2f} 元，胜率 {win_rate:.1f}%。"
    elif total_pnl < 0:
        overall = f"本期交易整体亏损，总净盈亏 {total_pnl:,.2f} 元，胜率 {win_rate:.1f}%。"
    else:
        overall = "本期交易盈亏基本持平。"

    if profit_factor > 1.5:
        pnl_analysis = f"盈亏比 {profit_factor:.2f}，盈利交易的规模显著大于亏损交易，风险控制良好。"
    elif profit_factor > 1.0:
        pnl_analysis = f"盈亏比 {profit_factor:.2f}，略高于1，盈利略大于亏损，有改善空间。"
    else:
        pnl_analysis = f"盈亏比 {profit_factor:.2f}，低于1，亏损交易规模大于盈利，需加强止损管理。"

    if cost_bps > 30:
        exec_analysis = f"交易成本占比 {cost_bps:.2f} bps，偏高，建议减少交易频率或优化下单方式。"
    elif cost_bps > 10:
        exec_analysis = f"交易成本占比 {cost_bps:.2f} bps，适中，处于合理范围。"
    else:
        exec_analysis = f"交易成本占比 {cost_bps:.2f} bps，较低，执行效率良好。"

    if win_rate > 60:
        pattern = f"胜率 {win_rate:.1f}%，交易胜率较高，说明选股策略有一定的有效性。"
    elif win_rate > 40:
        pattern = f"胜率 {win_rate:.1f}%，胜率中等，建议结合盈亏比综合评估策略效果。"
    else:
        pattern = f"胜率 {win_rate:.1f}%，胜率偏低，建议优化入场条件或增加过滤条件。"

    suggestions = []
    if profit_factor < 1.5:
        suggestions.append("建议设置更严格的止损规则，控制单笔亏损规模。")
    if cost_bps > 20:
        suggestions.append("建议减少短线交易频率，降低交易成本对收益的侵蚀。")
    if win_rate < 50:
        suggestions.append("建议增加入场信号过滤条件，提高交易胜率。")
    if not suggestions:
        suggestions.append("当前策略表现稳定，建议持续监控并定期复盘。")

    return {
        "overall_summary": overall,
        "pnl_source_analysis": pnl_analysis,
        "execution_quality_analysis": exec_analysis,
        "pattern_analysis": pattern,
        "improvement_suggestions": " ".join(suggestions),
        "risk_assessment": "绩效归因基于历史交易数据，不构成未来收益保证。建议持续监控策略表现，及时调整。",
    }


def _render_attribution_analysis(resp: Dict[str, Any]) -> str:
    """渲染绩效归因 LLM 解读 HTML"""
    import html as _html_lib

    return (
        f'<div class="llm-analysis-body">'
        f"<h4>总体评价</h4><p>{_html_lib.escape(resp.get('overall_summary', ''))}</p>"
        f"<h4>盈亏来源分析</h4><p>{_html_lib.escape(resp.get('pnl_source_analysis', ''))}</p>"
        f"<h4>执行质量分析</h4><p>{_html_lib.escape(resp.get('execution_quality_analysis', ''))}</p>"
        f"<h4>交易模式分析</h4><p>{_html_lib.escape(resp.get('pattern_analysis', ''))}</p>"
        f"<h4>改进建议</h4><p>{_html_lib.escape(resp.get('improvement_suggestions', ''))}</p>"
        f"<h4>风险评估</h4><p>{_html_lib.escape(resp.get('risk_assessment', ''))}</p>"
        f"</div>"
    )


def _inject_attribution_analysis(
    html_path: str,
    llm_responses: Dict[str, Any],
    llm_prompts: Dict[str, Any],
) -> None:
    """将 LLM 绩效归因解读注入 HTML 报告（替换占位符）"""
    with open(html_path, encoding="utf-8") as f:
        html_content = f.read()

    if "<!--LLM_ATTRIBUTION_PLACEHOLDER-->" in html_content:
        resp = llm_responses.get("attribution")
        if not resp:
            resp = _build_fallback_attribution(llm_prompts.get("attribution", {}))
        rendered = _render_attribution_analysis(resp)
        html_content = html_content.replace("<!--LLM_ATTRIBUTION_PLACEHOLDER-->", rendered)
        with open(html_path, "w", encoding="utf-8") as f:
            f.write(html_content)
        logger.info(f"绩效归因解读已注入: {html_path}")


def _run_plugin_enhanced(ctx, intent: str, plugin_id: str) -> Dict[str, Any]:
    """增强版插件委托：统一承载 attribution/portfolio/execution 三类报告的
    产物校验 + 插件委托 + metadata 组装（合并原三个独立薄包装函数）。

    相比纯 `_run_plugin`，本函数在委托插件前做产物存在性校验，缺失时返回
    明确错误（而非静默落入兜底模板），并对特定插件补充兼容 metadata。

    参数:
        ctx:      Context 对象
        intent:   报告意图（attribution / portfolio / execution）
        plugin_id: 目标插件 id（attribution_report / portfolio_report / execution_report）
    返回:
        与其它 _run_*_report 一致的 result dict {success, artifact_path, metadata, error}
    """
    meta = getattr(ctx, "metadata", {}) or {}

    # ── 1. 产物前置校验（缺失返回友好错误） ──
    required_artifact = {
        "attribution": "EXECUTION",
        "portfolio": "PORTFOLIO",
        "execution": "EXECUTION",
    }.get(intent)
    if required_artifact:
        artifact = ctx.get_artifact(required_artifact) if hasattr(ctx, "get_artifact") else None
        if not artifact:
            _hint = {
                "attribution": "请先执行模拟/实盘交易",
                "portfolio": "请先执行组合优化",
                "execution": "请先执行模拟/实盘交易",
            }[intent]
            return {
                "success": False,
                "artifact_path": "",
                "metadata": {},
                "error": f"未找到 {required_artifact} 产物，无法生成{_report_names[intent]}。{_hint}。",
            }

    # ── 1.5 N2（W1 立 / W3 改契约）：本轮零成交 → 按 skipped 契约跳过归因报告 ──
    # 「没有数据」远好于「一份看起来正常的错数据」。本轮成交 0 笔时，账本里残留的
    # 是历史/他人成交，照常渲染等于把历史账本当本轮绩效念给客户。
    # 判据与插件内 render.py 同源于 inspect_execution_round，避免两处分叉。
    #
    # ── 层级：skip 是**报告级产物**语义，不是管线级失败语义 ────────────────
    # W1 曾用 success=False 表达"没出报告"，但 `failed_stages` 是**管线级**语义：
    # master engine 由 execute_stage 返回 False 追加它，连带 FSM 转 DEGRADED +
    # CLI 非零退出。把"本轮无成交"升级成"管线失败"会让每日 15:00 的定时刷新
    # 天天以非零码收场、天天转 DEGRADED——**告警疲劳**，且掩盖真正的失败。
    # 故 W3 改为：success=True（阶段没失败）+ 零产物 + 报告级 metadata.skipped。
    #
    # 正确的跳过 = 三者同时成立：
    #     success is True and artifact_path == "" and metadata["skipped"] is True
    # 只满足前两者（旧止血语义）→ 契约违约，由消费方记 WARN 不阻断。
    if intent == "attribution":
        # W7：ledger 路径**先解析**——N2 判据要按账本实际内容算窗口/本轮新增，
        # 与下方账本预检共用同一路径（OPEN-2026-0828-06：推导只此一处）。
        ledger_path = resolve_ledger_path(artifact)
        _round = inspect_execution_round(meta.get("EXECUTION"), ledger_path=ledger_path)
        if _round["no_fill_in_window"]:
            # W7（§4 表格第 2 条 / §5.5）：N2 判据**收窄不取消**，四选一即 skip：
            #   ① scope=run 且本轮新增 0；② 窗口内 0 笔；③ degraded=True；
            #   ④ scope 未声明且无法推导窗口。
            # 「没有数据」远好于「一份看起来正常的错数据」，这条产品判断不变；
            # 变的是：账本非空 + 本轮 0 成交**不再** skip（定时任务空转由此终结）。
            _trigger = (
                "degraded=True（本轮数据不可信 → 全量口径同样不可信，§4.1）"
                if _round["degraded"] is True
                else (
                    f"scope={_round['scope']} 且本轮新增 {_round['new_fills']} 笔"
                    if _round["scope"] == "run"
                    else f"窗口内成交 {_round['window_fills']} 笔"
                )
            )
            logger.warning(
                "attribution 跳过：窗口内无成交可归因（%s；scope=%s, run_id=%s, 窗口 %s~%s, 账本=%s）",
                _trigger,
                _round["scope"],
                _round["run_id"] or "",
                _round["window_start"] or "—",
                _round["window_end"] or "—",
                ledger_path,
            )
            _skip_reason = "NO_FILL_IN_WINDOW"
            _orders = _round["orders_executed"]
            _skip_message = (
                "窗口内无成交记录可归因：%s（scope=%s，run_id=%s，账本=%s），"
                "已按契约跳过绩效归因报告生成（不可信的口径下不出任何带数字的报告）。"
                % (
                    _trigger,
                    _round["scope"],
                    _round["run_id"] or "未声明",
                    ledger_path,
                )
            )
            # 门户留痕：不放行上一轮的归因报告（详见 _mark_report_skipped_in_portal）
            _mark_report_skipped_in_portal(ctx, "attribution", _skip_reason, _skip_message)
            return {
                "success": True,
                "artifact_path": "",
                "metadata": {
                    "report_type": "attribution",
                    # 报告级 skip 契约三件套（机器可读 + 人读）
                    "skipped": True,
                    "skip_reason": _skip_reason,
                    "skip_message": _skip_message,
                    "degraded": _round["degraded"] if _round["degraded"] is not None else True,
                    "orders_executed": _orders if _orders is not None else 0,
                    # W7：口径声明留痕（供门户/审计回溯"当时按什么口径判的"）
                    "attribution_scope": _round["scope"],
                    "run_id": _round["run_id"],
                    "window_fills": _round["window_fills"],
                    "new_fills": _round["new_fills"],
                    "llm_status": "skipped",
                },
                "error": "",
            }
        if _round["declaration_source"] == "default":
            # ── 口径未声明：不推定、不拦（account 是默认口径），但**必须留痕** ──
            # W7 把「静默」改成「可见」：默认 account 全量出报告是设计语义，
            # 但若调用方本意是「本轮切片」，这份报告就会被读错。故 WARN 一条可检索
            # 告警（保留 WARN 不升 fail-closed：OPEN-2026-0831-30 #11/#12 仍互斥）。
            logger.warning(
                "attribution 口径未声明：EXECUTION 未设 ctx.metadata['ATTRIBUTION_SCOPE']"
                "（即 metadata['EXECUTION']['attribution_scope']），已按 "
                "`account` 全量出报告（scope=%s, run_id=%s, 窗口内 %s 笔，本轮新增 %s 笔）。"
                '若调用方意图为本轮切片，请显式声明 attribution_scope="run"。',
                _round["scope"],
                _round["run_id"] or "未声明",
                _round["window_fills"],
                _round["new_fills"],
            )

    # attribution 额外校验 ledger.jsonl 存在
    if intent == "attribution":
        # OPEN-2026-0828-06：ledger 路径推导统一走 attribution_ledger_path 单一事实源
        # （已在上方 N2 判据处解析，此处只做存在性预检，勿二次推导）。
        # 账本不存在时不再于此硬失败——交由插件走「降级归因报告」渲染，
        # 与 OPEN-2026-0815-03「不击穿管线」意图一致。
        if not os.path.exists(ledger_path):
            logger.warning(f"attribution 账本缺失，将由插件生成降级归因报告: {ledger_path}")

    # ── 2. 委托插件生成 ──
    try:
        html_path = _run_plugin_by_id(ctx, plugin_id)
    except DataLineageIncomplete as e:
        # ── W7（§3.2 规则 3）：血缘卡渲染不出 → 按 **skipped 契约**跳过 ────────
        # 「缺失不猜值」：不留空占位、不填 0、不填"—"充数。
        # 层级语义与 W3 一致：这是**报告级产物**语义（数据不足以声明），
        # 不是管线级失败——故 success=True + 零产物 + skipped=True，不进 failed_stages。
        logger.warning("attribution 跳过：首屏数据血缘卡字段不完整 —— %s", e)
        _skip_reason = "DATA_LINEAGE_INCOMPLETE"
        _skip_message = (
            f"首屏数据血缘卡字段不完整，已按契约跳过绩效归因报告生成：{e}"
            "（缺失不猜值：不留空占位、不填 0、不填占位符充数）。"
        )
        _mark_report_skipped_in_portal(ctx, "attribution", _skip_reason, _skip_message)
        return {
            "success": True,
            "artifact_path": "",
            "metadata": {
                "report_type": "attribution",
                "skipped": True,
                "skip_reason": _skip_reason,
                "skip_message": _skip_message,
                "llm_status": "skipped",
            },
            "error": "",
        }
    except Exception as e:
        logger.exception(f"报告[{intent}]生成失败")
        return {"success": False, "artifact_path": "", "metadata": {}, "error": str(e)}

    # ── 3. 门户注册 + metadata 组装（与迁移前内置路由返回一致） ──
    if intent == "portfolio":
        portfolio_metadata = meta.get("portfolio_metadata", {}) or {}
        # P1-5（REQ-2026-1017 开发者反馈）：从 PORTFOLIO 阶段**产物**回填关键元数据，
        # 而非只信任可能缺失的 portfolio_metadata 键（实测 S5 组合优化 num_assets 恒为 0、
        # 尽管 portfolio_weights.json 实际含 10 个资产）。产物是单一事实源，权重和一并算出。
        _pa_num, _pa_wsum = _read_portfolio_weights(ctx)
        if _pa_num is not None:
            portfolio_metadata["num_assets"] = _pa_num
        if _pa_wsum is not None:
            portfolio_metadata["weight_sum"] = _pa_wsum
        _update_report_portal(
            html_path,
            "portfolio",
            task_id=ctx.task_id if hasattr(ctx, "task_id") else "",
        )
        return {
            "success": True,
            "artifact_path": html_path,
            "metadata": {
                "report_type": "portfolio",
                "num_assets": portfolio_metadata.get("num_assets", 0),
                "weight_sum": portfolio_metadata.get("weight_sum"),
                "optimization_method": portfolio_metadata.get("optimization_method", "unknown"),
            },
            "error": "",
        }

    if intent == "execution":
        # 主引擎将 EXECUTION 阶段 metadata 存于 ctx.metadata["EXECUTION"]，兼容旧 key
        execution_metadata = (meta.get("EXECUTION") if isinstance(meta.get("EXECUTION"), dict) else {}) or (
            meta.get("execution_metadata") if isinstance(meta.get("execution_metadata"), dict) else {}
        )
        _update_report_portal(
            html_path,
            "execution",
            task_id=ctx.task_id if hasattr(ctx, "task_id") else "",
            backend=execution_metadata.get("backend", ""),
        )
        return {
            "success": True,
            "artifact_path": html_path,
            "metadata": {
                "report_type": "execution",
                "mode": execution_metadata.get("mode", "paper"),
                "orders_executed": execution_metadata.get("orders_executed", 0),
                "orders_failed": execution_metadata.get("orders_failed", 0),
            },
            "error": "",
        }

    # attribution：从插件落盘的 report_data.json 还原元数据
    _report_dir = os.path.dirname(html_path)
    data_path_out = os.path.join(_report_dir, "report_data.json")
    report_data = {}
    if os.path.exists(data_path_out):
        try:
            with open(data_path_out, encoding="utf-8") as f:
                report_data = json.load(f)
        except Exception as e:
            logger.warning(f"读取 report_data.json 失败: {e}")

    _update_report_portal(
        html_path,
        "attribution",
        task_id=ctx.task_id if hasattr(ctx, "task_id") else "",
        # W7：口径留痕 —— 门户据此渲染「口径标签」与「本轮无新成交」中性角标。
        # 判据取自 N2 处已算好的 `_round`（勿二次推导）。
        attribution_scope=_round.get("scope", "account"),
        new_fills=_round.get("new_fills"),
        window_fills=_round.get("window_fills"),
        run_id=_round.get("run_id", ""),
    )
    return {
        "success": True,
        "artifact_path": html_path,
        "metadata": {
            "report_type": "attribution",
            # P1-5（REQ-2026-1017）：llm_prompts 从 report_data.json 回填（插件路径经
            # _collect_plugin_llm_prompts 写入），缺失时保留中性空结构而非恒空。
            "llm_prompts": report_data.get("llm_prompts", {"attribution": {"system_prompt": "", "user_prompt": ""}}),
            "llm_status": report_data.get("llm_status", "skipped"),
            "metrics": report_data.get("metrics", {}) or {},
            "tx_stats": report_data.get("tx_stats", {}) or {},
            "rt_stats": report_data.get("rt_stats", {}) or {},
            "report_data_path": data_path_out,
        },
        "error": "",
    }


# 报告意图 → （报告名 / 目标插件 id），用于 run() 统一分发
_INTENT_PLUGIN = {
    "attribution": ("绩效归因报告", "attribution_report"),
    "portfolio": ("组合优化报告", "portfolio_report"),
    "execution": ("执行监控报告", "execution_report"),
}
_report_names = {k: v[0] for k, v in _INTENT_PLUGIN.items()}


def _run_builtin_fallback(ctx) -> Dict[str, Any]:
    """终极兜底：直接运行兜底插件（fallback_report）生成默认个股报告。

    仅在分支 A 不可用（ENABLE_PLUGIN 关闭）或插件匹配机制抛异常时触达。
    兜底插件已自包含（技术面 + 基本面，含 LLM 深度解读注入），不再依赖
    已删除的内置模板内核 _run_template_report。

    兜底插件缺失时返回 success=False（尽力而为契约：不抛异常）。
    """
    _ensure_plugins_loaded()
    from plugins.registry import find_fallback as _plugin_fallback

    fallback = _plugin_fallback()
    if fallback is None:
        return {
            "success": False,
            "artifact_path": "",
            "metadata": {},
            "error": "无兜底插件（fallback_report）可用，无法生成默认报告",
        }
    result = _run_plugin(ctx, fallback)
    return _augment_fallback_metadata(result)


def _read_portfolio_weights(ctx) -> tuple[int | None, float | None]:
    """从 PORTFOLIO 阶段产物（portfolio_weights.json）回填资产数与权重和。

    P1-5（REQ-2026-1017）：result JSON 的 REPORT.metadata 此前只信任
    ctx.metadata["portfolio_metadata"]（实际为空），导致 num_assets 恒为 0。
    产物文件是唯一事实源，权重和一并算出。读取失败/缺失时返回 (None, None)，
    调用方保留其原有回退值，不抛异常（红线：取数失败不得击穿报告生成）。
    """
    try:
        path = getattr(ctx, "get_artifact", lambda *a, **k: None)("PORTFOLIO")
        if not path or not os.path.exists(path):
            return None, None
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict) or not data:
            return None, None
        num_assets = len(data)
        weight_sum = round(float(sum(float(v) for v in data.values())), 6)
        return num_assets, weight_sum
    except Exception:  # noqa: BLE001
        return None, None


def _to_reportv1_metadata(ctx, result: Dict[str, Any]) -> Dict[str, Any]:
    """将 reports-engine run() 返回的 metadata 归一化为 ReportV1 契约形状。

    ReportV1 采用 extra="forbid"，要求 metadata 仅含：
        version / path / template / stock_pool / asof (+可选 plugin_id / report_type)
    各 _run_* 路径返回的原始 metadata 含 plugin_id/report_type/report_data_path/
    all_artifacts 等兼容字段，统一在此抽取 ReportV1 必填/可选字段，消除
    extra_forbidden 与 missing 两类 schema 校验失败。

    参数:
        ctx:    Context 对象（取 stock_pool / end_date / metadata 中的 asof）
        result: _run_plugin / _run_plugin_auto / _run_builtin_fallback 返回的结果 dict
    返回:
        归一化后的 metadata dict（保证 ReportV1 校验通过）
    """
    if not isinstance(result, dict):
        return {}
    raw_meta = result.get("metadata") or {}
    meta = getattr(ctx, "metadata", {}) or {}

    # template：优先用 ctx 检测的模板，其次原始 metadata 中的 report_template
    template = _detect_report_template(ctx)
    raw_template = raw_meta.get("report_template")
    if raw_template in ("technical", "fundamental", "both"):
        template = raw_template

    # stock_pool：ctx 持有的标的池
    stock_pool = list(getattr(ctx, "stock_pool", []) or [])

    # asof：数据截止日（end_date 优先，其次 metadata.asof）
    asof = getattr(ctx, "end_date", "") or meta.get("asof") or None

    normalized = {
        "version": "ReportV1",
        "path": result.get("artifact_path", "") or raw_meta.get("path", ""),
        "template": template,
        "stock_pool": stock_pool,
        "asof": asof,
    }
    # 保留下游路由兼容字段（已在 ReportV1 显式声明，不会触发 extra_forbidden）。
    # 这些字段由各 _run_* 分支回传，全部可选，缺失时不写入以保持 schema 最小契约。
    _passthrough_optional = (
        "plugin_id",
        "report_type",
        "report_data_path",
        "llm_status",
        "mode",
        "orders_executed",
        "orders_failed",
        "num_assets",
        "weight_sum",
        "optimization_method",
        "metrics",
        "num_charts",
        # W3：报告级 skip 契约。必须与 scripts/schemas.py 的 ReportV1 同步新增
        # （ReportV1 是 extra="forbid"）——少了这一组，`skipped/skip_reason/
        # skip_message` 会在归一化时被**静默丢弃**，master 管线与定时任务读不到
        # skip，P0 在消费侧复活。一致性由
        # tests/reports_engine/test_run_contract.py 的 skipped 透传用例锁定。
        "skipped",
        "skip_reason",
        "skip_message",
    )
    for _k in _passthrough_optional:
        _v = raw_meta.get(_k)
        if _v is not None:
            normalized[_k] = _v
    # 多产物场景（both 模式）附加产物清单：master engine 用于复制 sidecar manifest
    all_artifacts = raw_meta.get("all_artifacts")
    if isinstance(all_artifacts, list):
        normalized["all_artifacts"] = [str(p) for p in all_artifacts]
    return normalized


def run(ctx) -> Dict[str, Any]:
    """
    reports-engine 的 run 函数

    路由已收敛为两分支（统一走自包含插件路径，不再有内置模板内核重复组装）：
    - 分支 A（ENABLE_PLUGIN）：插件匹配（含多命中聚合 + 自定义输出文件名 +
      fallback 兜底），由 _run_plugin_auto 统一执行。7 份报告均走自包含插件，
      公共计算 compute_report_data 由 scripts.template_engine 提供。
    - 分支 B：终极兜底 _run_builtin_fallback（无插件机制 / 插件匹配异常时），
      直接运行兜底插件 fallback_report 生成默认个股报告。

    保留项（保证兼容）：
    - 意图产物校验：attribution/portfolio/execution 无产物时返回 success=False +
      明确错误（_run_plugin_enhanced 承载，插件 requires 缺失是静默跳过，故需保留显式校验）。

    参数:
        ctx: Context 对象

    返回:
        {
            "success": bool,
            "artifact_path": str,
            "metadata": {...},
            "error": str
        }
    """
    meta = getattr(ctx, "metadata", {}) or {}

    # ── 意图产物校验 + 委托（attribution / portfolio / execution） ──
    # 这三类报告走独立增强委托（含产物校验 + metadata 组装），不进入通用插件匹配。
    intent = meta.get("report_intent")
    if intent in _INTENT_PLUGIN:
        _name, _pid = _INTENT_PLUGIN[intent]
        logger.info(f"检测到 {_name} 意图，委托插件 [{_pid}]")
        return _normalize_report_result(ctx, _run_plugin_enhanced(ctx, intent, _pid))

    # ── 分支 A：插件匹配（含聚合 + 兜底） ──
    if ENABLE_PLUGIN:
        try:
            return _normalize_report_result(ctx, _run_plugin_auto(ctx))
        except _NoPluginMatched:
            logger.info("无插件命中且无兜底插件，回退终极兜底")
        except Exception as e:
            logger.warning(f"插件匹配异常，回退终极兜底: {e}")

    # ── 分支 B：终极兜底（无插件机制 / 无插件命中 / 匹配异常） ──
    return _normalize_report_result(ctx, _run_builtin_fallback(ctx))


def _normalize_report_result(ctx, result: Dict[str, Any]) -> Dict[str, Any]:
    """将 reports-engine run() 任一分支返回的结果 dict 归一化为 ReportV1 契约。

    仅改写 metadata 为 ReportV1 形状，保留 success / artifact_path / error 不变。

    附：本函数同时是**策略披露标注（方案 C）的最终收口注入点**，
    详见下方 `_inject_disclosure_marks` 的说明。
    """
    if not isinstance(result, dict):
        return result
    result = dict(result)
    result["metadata"] = _to_reportv1_metadata(ctx, result)
    _inject_disclosure_marks(ctx, result)
    return result


def _inject_disclosure_marks(ctx, result: Dict[str, Any]) -> None:
    """策略披露标注的**最终收口注入**（2026-08-29 生产侧根治）。

    ── 为什么要加这一层 ──────────────────────────────────────────────
    `_run_plugin`（engine.py:286）已在「插件落盘后、门户注册前」注入标注，
    按当时的设计它是「全部插件报告的唯一调度收口」。但**实测证明它并非唯一收口**：

    写盘调用栈实测（跑 7 份报告 e2e，21 passed）：
        report.html             <- render.py:247  (经 _run_plugin)
        fundamental_report.html <- render.py:79   (经 _run_plugin)
        technical_report.html   <- deep_analysis.py:81 (inject_deep_analysis)
        fundamental_report.html <- deep_analysis.py:81 (inject_deep_analysis)
    即 `inject_deep_analysis` 会**读回 HTML、替换占位符、再写回**，
    是 `_run_plugin` 之后的**第二次写盘**。而更重要的是：
    探针实测 `_run_plugin` 的注入对 technical / fundamental / index
    **从未执行**（0 次调用）——产物实际由其它路径产出并后处理。

    ── 为何放在 `_normalize_report_result` ────────────────────────────
    `run()` 的三条分支（_run_plugin_enhanced / _run_plugin_auto /
    _run_builtin_fallback）**全部**经过本函数归一化，它是整条链路唯一的
    最终收敛点。在此注入可覆盖所有路径，且天然位于 `inject_deep_analysis`
    等一切后处理**之后**，不会再被覆盖。
    这与 `_run_plugin` 的设计原则一致：**落盘后读回 → 注入 → 写回**。

    ── 幂等与失败语义 ────────────────────────────────────────────────
    幂等：`inject_strategy_disclosure_file` 对已含标注的文件原样返回 True，
    与本目录既有注入（_run_plugin）叠加也安全，不会重复插入。
    失败：**不阻断**报告生成（与 `_run_plugin` 同处理级别），仅记 warning，
    由门禁（扫真实产物）兜底拦截——避免单点故障击穿管线。

    ── 豁免 ──────────────────────────────────────────────────────────
    `index.html`（门户导航壳页）不参与：它由 report_portal.py 生成，
    是导航页而非分析报告，对其要求「策略披露」属误用（CEO 2026-08-29 裁定）。
    """
    if not result.get("success"):
        return
    paths: List[str] = []
    single = result.get("artifact_path")
    if single:
        paths.append(single)
    # 产物清单在不同分支里字段名不同，必须都覆盖（[实测]）：
    #   · _run_plugin_many 成功返回体把全部产物放在 metadata["all_artifacts"]
    #     （顶层 artifact_path 仅为 generated_paths[0]），只看顶层会漏掉
    #     technical_report / fundamental_report 等后续产物——这正是本缺口
    #     先前未被覆盖的直接原因。
    #   · 其余分支可能用顶层 artifacts / artifacts_list。
    meta = result.get("metadata") or {}
    for key in ("all_artifacts", "artifacts", "artifacts_list"):
        for extra in meta.get(key) or []:
            if extra and extra not in paths:
                paths.append(extra)
    for extra in result.get("artifacts") or []:
        if extra and extra not in paths:
            paths.append(extra)
    if not paths:
        return

    try:
        from scripts.strategy_disclosure import (
            disclosure_from_metadata,
            inject_strategy_disclosure_file,
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning(f"策略披露标注模块导入失败（不阻断）: {exc}")
        return

    disclosure = disclosure_from_metadata(
        ctx.metadata if hasattr(ctx, "metadata") else None,
        includes_backtest=_ctx_includes_backtest(ctx),
    )
    for path in paths:
        try:
            if not os.path.isfile(path):
                continue
            if os.path.basename(path) == "index.html":
                continue  # 门户导航壳页豁免（见 docstring）
            if not inject_strategy_disclosure_file(path, disclosure):
                logger.warning(f"策略披露标注注入失败（门禁将拦截）: {path}")
        except Exception as exc:  # noqa: BLE001
            logger.warning(f"策略披露标注注入异常（不阻断）: {path}: {exc}")


if __name__ == "__main__":
    # R5：调试入口的工作目录解析，改用与生产链路同一的单一事实源
    # （scripts/atomic_io.resolve_work_dir）。原实现硬编码 "./workspace"，
    # 与 QUANT_WORK_DIR 脱钩——虽仅影响调试路径（非生产），但会让
    # 「本地调试正常、生产异常」这类问题难以复现。
    def _wdj(subdir: str, filename: str) -> str:

        from scripts.atomic_io import load_atomic_io

        return os.path.join(load_atomic_io().resolve_under_work_dir(subdir), filename)

    import sys

    if len(sys.argv) > 1:
        with open(sys.argv[1], encoding="utf-8") as f:
            ctx_dict = json.load(f)
        from scripts.context import Context

        ctx = Context.from_dict(ctx_dict)
    else:
        from scripts.context import Context

        ctx = Context(task_id="test_report", stock_pool=[], start_date="2024-01-01", end_date="2024-12-31")
        ctx.update_artifact("DATA", _wdj("data", "cleaned_data.parquet"))
        ctx.update_artifact("FACTOR", _wdj("factors", "factor_data.parquet"))

    result = run(ctx)
    print(json.dumps(result, indent=2, ensure_ascii=False, default=str))
