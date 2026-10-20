"""策略回测报告插件 — 渲染器（阶段 C：自包含）。

自包含化：本插件不再依赖 engine.py 内部函数。复用公共库
（scripts.report_generator.ReportGenerator、scripts.config、scripts.templates
.common_components）与本插件 backtest_helpers 完成回测绩效报告全流程：
读 BACKTEST 产物 → 净值/指标/图表 → 归因 → M4 因子清单 → 渲染 backtest.html.j2
→ 写 report.html + report_data.json。
"""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime
from typing import Any, Dict

# 确保能导入同目录的 backtest_helpers 辅助模块
_PLUGIN_DIR = os.path.dirname(os.path.abspath(__file__))
if _PLUGIN_DIR not in sys.path:
    sys.path.insert(0, _PLUGIN_DIR)

import pandas as pd

from scripts.report_generator import ReportGenerator
from scripts.config import (
    REPORT_TITLE,
    BENCHMARK,
    INCLUDE_HEATMAP,
    INCLUDE_ATTRIBUTION,
)
from backtest_helpers import compute_portfolio_exposure_timeseries

# 行业/风格映射（M3 归因用）
_STYLE_MAP = {
    "size": "市值",
    "value": "价值",
    "momentum": "动量",
    "volatility": "波动率",
    "quality": "质量",
    "growth": "成长",
}

# REQ-2026-1014-B: 特征重要性章节 Top-N 截断上限（防 47+ 因子全表撑爆模板）
_FEATURE_IMPORTANCE_TOP_N = 20


def extract_feature_importance(model: Any, feature_names) -> Dict[str, float]:
    """从已加载的模型对象提取特征重要性 dict（REQ-2026-1014-B）。

    支持两类模型属性（与 strategy-model-engine/engine.py train() 的 MLflow
    落盘口径同构）：
      - feature_importances_（LightGBM / CatBoost / 随机森林）
      - coef_（逻辑回归：回归取 coef_ 本值、二分类取 abs(coef_[0])）

    两者皆无 → 返回空 dict（调用方按「模型类型不支持」处理）。
    """
    import numpy as _np

    names = list(feature_names)
    if hasattr(model, "feature_importances_"):
        vals = [float(v) for v in _np.asarray(model.feature_importances_).ravel()]
    elif hasattr(model, "coef_"):
        coefs = _np.asarray(model.coef_)
        vec = coefs.ravel() if coefs.ndim == 1 else _np.abs(coefs[0])
        vals = [float(v) for v in vec]
    else:
        return {}
    if not names or len(names) != len(vals):
        return {}
    return dict(zip(names, vals, strict=True))


def _render_feature_importance_section(ctx) -> str:
    """渲染「模型特征重要性」章节 HTML（空字符串 = 章节隐藏）。

    数据源：MODEL artifact（model_latest.pkl，strategy-model-engine F4 固定名
    指针）。joblib 加载失败/模型属性缺失/特征名不可得时返回 ""——
    归因/复盘路径无 MODEL，本章节自然隐藏，不阻断主报告。
    """
    model_path = None
    if hasattr(ctx, "get_artifact"):
        try:
            model_path = ctx.get_artifact("MODEL")
        except Exception:
            model_path = None
    if not model_path or not os.path.exists(str(model_path)):
        return ""
    try:
        import joblib

        model = joblib.load(str(model_path))
    except Exception:
        return ""

    feature_names = None
    # 特征名优先取模型自带（sklearn ≥1.0 的 feature_names_in_），否则退回
    # FACTOR 产物的列名（factor_data.parquet = 训练特征的同源宽表）。
    feature_names = getattr(model, "feature_names_in_", None)
    if feature_names is None:
        try:
            factor_path = ctx.get_artifact("FACTOR") if hasattr(ctx, "get_artifact") else None
            if factor_path and os.path.exists(str(factor_path)):
                _df = pd.read_parquet(str(factor_path))
                _drop = {"code", "date", "forward_return", "label", "target"}
                feature_names = [c for c in _df.columns if c not in _drop]
        except Exception:
            feature_names = None
    # ⚠️ feature_names_in_ 是 numpy 数组：禁用 `if not feature_names` 真值判断
    # （多元素数组抛 ambiguous truth ValueError），显式 None/len 判定。
    if feature_names is None or len(feature_names) == 0:
        return ""

    try:
        importance = extract_feature_importance(model, feature_names)
    except Exception:
        return ""
    if not importance:
        return ""

    items = sorted(importance.items(), key=lambda kv: abs(kv[1]), reverse=True)
    top = items[:_FEATURE_IMPORTANCE_TOP_N]
    rest = items[_FEATURE_IMPORTANCE_TOP_N:]

    rows = []
    for _name, _val in top:
        rows.append(f"<tr><td><b>{_name}</b></td><td>{_val:+.6f}</td></tr>")
    if rest:
        rows.append(
            f'<tr><td colspan="2" style="color:#888;">其余 {len(rest)} 个特征合并显示'
            f"（合计 |贡献| {sum(abs(v) for _, v in rest):.6f}）</td></tr>"
        )
    _model_type = type(model).__name__
    return (
        f'<p class="analysis-hint">训练模型 <b>{_model_type}</b> 的特征重要性 '
        f"Top {len(top)}（按 |贡献| 降序；特征名即 Alpha158/DSL 因子语义名）</p>"
        f"<table><thead><tr><th>特征</th><th>重要性</th></tr></thead>"
        f"<tbody>{''.join(rows)}</tbody></table>"
    )


def render(data: Dict[str, Any], ctx, output_path: str) -> str:
    """渲染策略回测绩效报告。

    参数:
        data: 按 requires 收集的产物（含 "BACKTEST" 路径）
        ctx:  Context 对象
        output_path: 输出 HTML 路径（report.html）
    """
    backtest_path = ctx.get_artifact("BACKTEST") if hasattr(ctx, "get_artifact") else None
    if not backtest_path or not os.path.exists(backtest_path):
        raise RuntimeError("未找到 BACKTEST 产物，无法生成回测报告。请先执行回测。")

    ctx.get_artifact("PORTFOLIO")
    data_path = ctx.get_artifact("DATA")
    factor_path = ctx.get_artifact("FACTOR")

    generator = ReportGenerator()
    # OPEN-14: 把标的池回显进报告副标题，使报告自证「算的是哪只票」
    generator.stock_pool = list(getattr(ctx, "stock_pool", None) or [])

    # ── 净值曲线 ──
    equity_curve = pd.DataFrame()
    if backtest_path and os.path.exists(backtest_path):
        equity_path = os.path.join(os.path.dirname(backtest_path), "equity_curve.parquet")
        if os.path.exists(equity_path):
            equity_curve = pd.read_parquet(equity_path)

    if equity_curve.empty and data_path and os.path.exists(data_path):
        data = pd.read_parquet(data_path)
        pivot = data.pivot(index="date", columns="code", values="close")
        eq = pivot.mean(axis=1)
        eq = eq / eq.iloc[0]
        equity_curve = pd.DataFrame({"date": eq.index, "equity": eq * 1e6})

    metrics = generator.calc_performance_metrics(equity_curve)
    generator.metrics = metrics

    equity_chart = generator.make_equity_chart(equity_curve)
    if equity_chart:
        generator.charts.append(equity_chart)

    if INCLUDE_HEATMAP:
        heatmap = generator.make_monthly_heatmap(equity_curve)
        if heatmap:
            generator.charts.append(heatmap)

    rolling_chart = generator.make_rolling_return_chart(equity_curve)
    if rolling_chart:
        generator.charts.append(rolling_chart)

    if INCLUDE_ATTRIBUTION:
        # ── M2/M3: 因子归因（基于回测持仓权重） ──
        bt_dir = os.path.dirname(backtest_path) if backtest_path else ""
        pw_path = os.path.join(bt_dir, "portfolio_weights.parquet") if bt_dir else ""
        fe_path = os.path.join(bt_dir, "factor_exposures.parquet") if bt_dir else ""

        portfolio_weights = pd.DataFrame()
        if pw_path and os.path.exists(pw_path):
            try:
                portfolio_weights = pd.read_parquet(pw_path)
            except Exception:
                pass

        factor_exposures = pd.DataFrame()
        if fe_path and os.path.exists(fe_path):
            try:
                factor_exposures = pd.read_parquet(fe_path)
            except Exception:
                pass

        n_held = portfolio_weights["code"].nunique() if not portfolio_weights.empty else 0
        is_single = n_held < 5

        factor_df = pd.DataFrame()
        if factor_path and os.path.exists(factor_path):
            try:
                factor_df = pd.read_parquet(factor_path)
            except Exception:
                pass

        style_cols = [c for c in _STYLE_MAP if c in factor_df.columns]

        if is_single:
            # ── 单股/少股：时序因子暴露（单图 + 下拉切换） ──
            ts_cols = [c for c in ["alpha_score"] + style_cols if c in factor_exposures.columns]
            ts_source = factor_exposures
            if not ts_cols and not factor_df.empty:
                try:
                    ts_source = compute_portfolio_exposure_timeseries(
                        portfolio_weights, factor_df, ["alpha_score"] + style_cols
                    )
                    ts_cols = [c for c in ["alpha_score"] + style_cols if c in ts_source.columns]
                except Exception:
                    pass
            if ts_cols:
                ts_labels = {c: _STYLE_MAP.get(c, c) for c in ts_cols}
                linked_chart = generator.make_equity_exposure_linked_chart(equity_curve, ts_source, ts_cols, ts_labels)
                if linked_chart:
                    if generator.charts:
                        generator.charts[0] = linked_chart
                    else:
                        generator.charts.append(linked_chart)
                else:
                    multi_chart = generator.make_factor_exposure_multi_chart(ts_source, ts_cols, ts_labels)
                    if multi_chart:
                        generator.charts.append(multi_chart)
        else:
            # ── 多股：持仓权重加权风格暴露 + 行业归因 ──
            style_exposures = {}
            if not factor_exposures.empty:
                latest = factor_exposures.sort_values("date")
                if not latest.empty:
                    last_row = latest.iloc[-1]
                    for col in style_cols:
                        if col in last_row.index and pd.notna(last_row[col]):
                            style_exposures[_STYLE_MAP[col]] = float(last_row[col])
            if style_exposures:
                style_chart = generator.make_style_exposure_chart(style_exposures)
                if style_chart:
                    generator.charts.append(style_chart)

            industry_contributions = {}
            if "industry" in factor_df.columns and "alpha_score" in factor_df.columns:
                latest_factor = factor_df[factor_df["date"] == factor_df["date"].max()]
                if not portfolio_weights.empty:
                    held = set(portfolio_weights["code"].unique())
                    latest_factor = latest_factor[latest_factor["code"].isin(held)]
                for ind in latest_factor["industry"].dropna().unique()[:10]:
                    ind_data = latest_factor[latest_factor["industry"] == ind]
                    industry_contributions[ind] = float(ind_data["alpha_score"].mean())
            if industry_contributions:
                ind_chart = generator.make_industry_attribution_chart(industry_contributions)
                if ind_chart:
                    generator.charts.append(ind_chart)

        # ── 风格暴露快照（深度解读真值：6 类风格 + alpha_score，缺失为空 dict）──
        # 优先取 factor_exposures.parquet 最新行；其次以 FACTOR 产物按持仓加权均值。
        style_snapshot: Dict[str, float] = {}
        try:
            if not factor_exposures.empty and "date" in factor_exposures.columns:
                _latest_fe = factor_exposures.sort_values("date")
                if not _latest_fe.empty:
                    _last_row = _latest_fe.iloc[-1]
                    for _col, _label in _STYLE_MAP.items():
                        if _col in _last_row.index and pd.notna(_last_row[_col]):
                            style_snapshot[_label] = float(_last_row[_col])
                    if "alpha_score" in _last_row.index and pd.notna(_last_row["alpha_score"]):
                        style_snapshot["alpha_score"] = float(_last_row["alpha_score"])
            if not style_snapshot and not factor_df.empty and "date" in factor_df.columns:
                _lf = factor_df[factor_df["date"] == factor_df["date"].max()]
                if not portfolio_weights.empty and "code" in _lf.columns:
                    _held = set(portfolio_weights["code"].unique())
                    _lf = _lf[_lf["code"].isin(_held)]
                if not _lf.empty:
                    for _col, _label in _STYLE_MAP.items():
                        if _col in _lf.columns and _lf[_col].notna().any():
                            style_snapshot[_label] = float(_lf[_col].mean())
                    if "alpha_score" in _lf.columns and _lf["alpha_score"].notna().any():
                        style_snapshot["alpha_score"] = float(_lf["alpha_score"].mean())
        except Exception:
            pass
    else:
        # INCLUDE_ATTRIBUTION=False：无风格暴露数据源，快照为空（兜底显「数据暂缺」）
        style_snapshot: Dict[str, float] = {}

    # ── M4: 策略因子清单章节（交叉引用 strategy_factors.json） ──
    _sf_path = os.path.join(os.path.dirname(backtest_path), "strategy_factors.json") if backtest_path else ""
    if _sf_path and os.path.exists(_sf_path):
        try:
            with open(_sf_path, encoding="utf-8") as _f:
                _sf = json.load(_f)
            _factors = _sf.get("factors", [])
            if _factors:
                _rows = []
                for _it in _factors:
                    _name = _it.get("name", "?")
                    _verdict = _it.get("verdict", "NA")
                    _cls = {"ACCEPT": "signal-bullish", "REVIEW": "signal-warning", "REJECT": "signal-bearish"}.get(
                        _verdict, "signal-neutral"
                    )
                    _rows.append(
                        f'<tr><td><b>{_name}</b></td><td><span class="signal-tag {_cls}">{_verdict}</span></td></tr>'
                    )
                _filtered = "已启用（仅用 ACCEPT/REVIEW）" if _sf.get("alphalens_filter") else "未启用（全部因子）"
                generator.factor_summary_html = (
                    f'<p class="analysis-hint">策略构建使用的因子清单 '
                    f"（alphalens 有效性筛选：{_filtered}）</p>"
                    f"<table><thead><tr><th>因子</th><th>alphalens 判定</th></tr></thead>"
                    f"<tbody>{''.join(_rows)}</tbody></table>"
                )
        except Exception:
            pass

    # ── REQ-2026-1014-B: 模型特征重要性章节（MODEL artifact 可选增强）──
    # 复盘路径（DATA→FACTOR→PORTFOLIO→EXECUTION→REPORT）不含 MODEL，缺失或
    # 加载失败时静默跳过本章节（不崩、不阻断主报告）——策略管线完整跑时才有。
    generator.feature_importance_html = _render_feature_importance_section(ctx)

    # ── R3（REQ-20260923-jt-oos ⑨）: OOS/全期双口径章节 ──
    # 主口径 = OOS（backtest_result.json 顶层 scope，R2 已随产物落盘）：
    # 其 metrics 由 backtest-engine 在「信号仅含 OOS 行」时产出，天然为 OOS 口径。
    # 全期口径按 CEO 裁定**不重跑回测**，以 in-sample train_score 警示框形态呈现
    # （design §1.3 定案：train() 已产出的 metrics["train_score"]，直接引用不重算）。
    _dual_scope_html = ""
    _bt_md = getattr(ctx, "metadata", None)
    _model_meta = _bt_md.get("MODEL") if isinstance(_bt_md, dict) else None
    _model_meta = _model_meta if isinstance(_model_meta, dict) else {}

    # scope 以 backtest_result.json 顶层为准；读不到产物时退回 MODEL 元数据，
    # 两者皆缺视为 legacy 全期口径（宁保守披露，不假装有 OOS）。
    _bt_scope = ""
    try:
        with open(backtest_path, encoding="utf-8") as _bf:
            _bt_payload = json.load(_bf)
        if isinstance(_bt_payload, dict):
            _bt_scope = str(_bt_payload.get("scope") or "")
    except Exception:
        pass
    if not _bt_scope:
        _bt_scope = str(_model_meta.get("scope") or "full")

    _train_score = _model_meta.get("metrics", {}).get("train_score")
    _test_range = _model_meta.get("test_date_range")

    if _bt_scope == "oos":
        _range_txt = ""
        if isinstance(_test_range, (list, tuple)) and len(_test_range) == 2:
            _range_txt = f"（OOS 窗口 {_test_range[0]} ~ {_test_range[1]}）"
        _score_txt = f"{float(_train_score):.4f}" if isinstance(_train_score, (int, float)) else "暂缺"
        _dual_scope_html = (
            '<div style="margin:18px 0;">'
            "<h2>回测口径说明（样本外 OOS 主口径）</h2>"
            f'<p class="analysis-hint" style="color:#0a7d33;font-weight:bold;">'
            f"✔ 本报告主指标为<strong>样本外（OOS）口径</strong>{_range_txt}，"
            "仅基于模型未见过的测试期数据计算。</p>"
            '<div style="border:2px solid #e6a700;background:#fff8e1;border-radius:8px;'
            'padding:12px 16px;margin:10px 0;">'
            '<p style="margin:0;"><strong>⚠ 样本内拟合参考（in-sample）</strong>：'
            f"train_score = {_score_txt} —— 该指标为<strong>样本内拟合，"
            "含前视偏差风险，仅供参考</strong>；不可与样本外指标直接比较，"
            "亦不构成策略有效性证据。</p>"
            "</div></div>"
        )
    else:
        _dual_scope_html = (
            '<div style="margin:18px 0;">'
            "<h2>回测口径说明</h2>"
            '<p class="analysis-hint">本报告为<strong>全期（legacy）口径</strong>：'
            "信号覆盖整个回测区间，未做样本外时间切分。如需样本外评估，"
            "请在 MODEL 阶段保持 OOS 启用（默认开启）后重跑。</p>"
            "</div>"
        )

    # ── 深度解读（自包含 LLM，章节永不空白；无 Key → 规则兜底）──
    from backtest_report_llm import run_backtest_deep_analysis

    deep_html = run_backtest_deep_analysis(metrics, style_exposures=style_snapshot)

    # 双口径章节拼在深度解读之前（build_html_report 的 deep_html 槽位，模板零改动）
    deep_html = _dual_scope_html + deep_html

    # ── 渲染 HTML ──
    html_report = generator.build_html_report(deep_html=deep_html)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html_report)

    # ── 落盘 report_data.json ──
    _report_dir = os.path.dirname(output_path)
    report_data = {
        "title": REPORT_TITLE,
        "generated_at": datetime.now().isoformat(),
        "benchmark": BENCHMARK,
        "metrics": metrics,
        "num_charts": len(generator.charts),
    }
    data_path_out = os.path.join(_report_dir, "report_data.json")
    with open(data_path_out, "w", encoding="utf-8") as f:
        json.dump(report_data, f, ensure_ascii=False, indent=2, default=str)

    return html_report
