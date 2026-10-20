"""因子分析自研图集（方案 C 形态扩展，零 alphalens 依赖）。

决定性事实（L3，2026-10-14）：alphalens 原生路径在 Windows 下有挂死锁风险
（alphalens_adapter.py 以 spawn 子进程 + 超时护栏绕开，超时即降级方案 C，
方案 C 无 PNG）——Windows 用户默认在因子分析报告中看到 0 张图。
本模块产出的图集是 Windows 用户看到因子图的**唯一路径**，产物定义以本
模块与消费方 render.py 实读为准，不依据 alphalens 通识。

产物（落 <QUANT_WORK_DIR>/reports/alphalens/<task_id>/，与 alphalens 产物同构命名）：
  <prefix>_quantile_nav.png       分组净值曲线（等权日频，Q1=最低组 → Qn=最高组）
  <prefix>_quantile_returns.png   分组累计收益柱状
  <prefix>_ic_series.png          IC 序列图（Rank IC， spearman）
  <prefix>_ic_decay.png           IC 衰减图（接 optimizations/ic_analysis_v2.calc_rank_ic_decay，
                                  该函数此前已在库但零接线——本图集是其唯一生产消费方）
  <prefix>_charts.html            方案 C 精简 HTML（4 图 + 分组收益表：年化/波动/胜率列）

工程约束：
- 全部自研 matplotlib（Agg 后端），不 import alphalens、不走其原生路径；
- 单图失败 fail-open：跳过该图并记 skipped 原因，不阻断因子分析汇总报告；
- IC 衰减依赖的 ic_analysis_v2 按文件路径加载（跨 skill 零 ``scripts`` 包名
  冲突；哨兵文件存在性判定，找不到 → 衰减图/IC 序列图跳过并记录）。
"""

from __future__ import annotations

import logging
import math
import os
from typing import Any, Dict, List

import numpy as np
import pandas as pd

logger = logging.getLogger("reports-engine.charts.factor_charts")

# A股颜色惯例：红涨绿跌（与 charts/kline_chart.py 同源配色）
_UP_COLOR = "#d62728"
_DOWN_COLOR = "#2ca02c"
_GROUP_COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2"]

_TRADING_DAYS = 252


# ---------------------------------------------------------------------------
# matplotlib 后端与中文字体（Windows 首选 YaHei，非 Windows 静默回退）
# ---------------------------------------------------------------------------


def _mpl():
    """惰性导入 matplotlib 并固定 Agg 后端（无人值守环境无显示器）。"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    matplotlib.rcParams["axes.unicode_minus"] = False
    for font in ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "WenQuanYi Micro Hei"):
        try:
            from matplotlib import font_manager

            if any(font.lower() in f.name.lower() for f in font_manager.fontManager.ttflist):
                matplotlib.rcParams["font.sans-serif"] = [font]
                break
        except Exception:  # noqa: BLE001
            break
    return plt


# ---------------------------------------------------------------------------
# 跨 skill 模块加载：factor-engine optimizations/ic_analysis_v2.py
# ---------------------------------------------------------------------------


def load_simulation_only_mark():
    """加载 simulation_only 注入器（单一事实源，F2 小单 2026-10-14）。

    候选：本模块所在 charts/ 目录的上级 scripts/simulation_only_mark.py
    （哨兵文件存在性判定）。注入器缺失时抛 RuntimeError——合规硬约束
    **禁止静默跳过**（与 alphalens_adapter._load_simulation_only_mark 同语义）：
    宁可不产出图集 HTML，也不产出未标记产物。

    审计侧确认（2026-10-14 实测）：core/generator/primitives.verify_simulation_only
    只读产物内容判 meta 标记，无「注入器身份」断言——注入后产物标记唯一，
    无双重来源问题。
    """
    import importlib.util as _ilu

    here = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(here, "..", "simulation_only_mark.py")
    if not os.path.isfile(path):
        raise RuntimeError(
            "simulation_only 注入器缺失：未找到 "
            f"{os.path.normpath(path)}。该标记为合规硬约束，禁止静默跳过；"
            "图集 HTML 不产出未标记产物。"
        )
    spec = _ilu.spec_from_file_location("_fe_sim_mark_charts", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("simulation_only 注入器加载失败（spec 为空）")
    mod = _ilu.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_ic_analysis_v2():
    """按文件路径加载 factor-engine 的 ic_analysis_v2 模块（零包名冲突）。

    候选顺序：
    1. 环境变量 ``FACTOR_ENGINE_SCRIPTS_DIR``（显式覆盖，部署端可用）；
    2. 相对本文件向上推导：本模块位于 <skill根>/skills/reports-engine/scripts/charts/，
       同级 <skill根>/skills/factor-engine/scripts/optimizations/ic_analysis_v2.py。

    用哨兵文件**存在性**判定（不判目录——空目录会静默产出空壳）；
    找不到返回 None，调用方 fail-open 跳过 IC 序列/衰减图。
    """
    filename = "ic_analysis_v2.py"
    candidates: List[str] = []
    env_dir = os.environ.get("FACTOR_ENGINE_SCRIPTS_DIR")
    if env_dir:
        candidates.append(os.path.join(env_dir, "optimizations", filename))
    here = os.path.dirname(os.path.abspath(__file__))
    # charts/ → scripts/ → reports-engine/ → skills/
    skills_dir = os.path.dirname(os.path.dirname(os.path.dirname(here)))
    candidates.append(os.path.join(skills_dir, "factor-engine", "scripts", "optimizations", filename))

    import importlib.util as _ilu

    for path in candidates:
        if os.path.isfile(path):
            spec = _ilu.spec_from_file_location("_fe_ic_analysis_v2_charts", path)
            if spec is None or spec.loader is None:
                continue
            mod = _ilu.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod
    return None


# ---------------------------------------------------------------------------
# 分组（quantile）收益计算
# ---------------------------------------------------------------------------


def compute_quantile_returns(
    factor_df: pd.DataFrame,
    price_df: pd.DataFrame,
    factor_col: str,
    n_quantiles: int = 5,
    fwd_period: int = 1,
    min_cross: int = 10,
) -> pd.DataFrame | None:
    """按最新惯用口径计算分组日收益矩阵。

    步骤：
    1. price_df（含 code/date/close）按 code 计算 ``fwd_ret = close.shift(-p)/close - 1``；
    2. 与 factor_df（含 code/date/<factor_col>）按 code+date 内连；
    3. 每日期截面按因子值分位分组（qcut，duplicates="drop"；
       Q1=因子值最低组 … Qn=最高组，等权）；
    4. 输出 index=date、columns=Q1..Qn 的**日均前瞻收益**矩阵。

    任一前置缺失（列缺失/数据不足）返回 None，由调用方跳过图集。
    """
    for col in ("code", "date"):
        if col not in factor_df.columns or col not in price_df.columns:
            return None
    if factor_col not in factor_df.columns or "close" not in price_df.columns:
        return None

    px = price_df[["code", "date", "close"]].sort_values(["code", "date"]).copy()
    px[f"_fwd_{fwd_period}"] = px.groupby("code")["close"].transform(lambda x: x.shift(-fwd_period) / x - 1)
    merged = (
        factor_df[["code", "date", factor_col]]
        .merge(px[["code", "date", f"_fwd_{fwd_period}"]], on=["code", "date"], how="inner")
        .dropna(subset=[factor_col, f"_fwd_{fwd_period}"])
    )
    if merged.empty:
        return None

    def _assign_q(s: pd.Series):
        if len(s) < min_cross:
            return np.full(len(s), np.nan)
        try:
            return np.asarray(pd.qcut(s, q=n_quantiles, labels=False, duplicates="drop"), dtype=float)
        except ValueError:
            return np.full(len(s), np.nan)

    # transform（而非 groupby.apply）：按原索引对齐、无 include_groups 兼容性告警
    merged["_q"] = merged.groupby("date")[factor_col].transform(_assign_q)
    merged = merged.dropna(subset=["_q"])
    if merged.empty:
        return None

    qt = merged.groupby(["date", "_q"])[f"_fwd_{fwd_period}"].mean().unstack("_q")
    qt.columns = [f"Q{int(c) + 1}" for c in qt.columns]
    qt.index = pd.to_datetime(qt.index)
    qt = qt.sort_index().dropna(how="all")
    return qt if not qt.empty else None


def quantile_stats(qt_ret: pd.DataFrame) -> Dict[str, Dict[str, float]]:
    """分组收益表统计：年化收益 / 年化波动 / 胜率 / 夏普（列）× 各分组（行）。

    口径：日频等权组合收益 → 年化 = mean×252、波动 = std(ddof=1)×√252、
    胜率 = (r>0) 占比、夏普 = 年化/波动（无风险利率 0，仅组间横向比较用）。
    末行附加多空价差（最高组-最低组日差）同口径统计。
    """
    stats: Dict[str, Dict[str, float]] = {}

    def _one(r: pd.Series) -> Dict[str, float]:
        r = r.dropna()
        if r.empty:
            return {"annual_return": 0.0, "annual_vol": 0.0, "win_rate": 0.0, "sharpe": 0.0}
        mean = float(r.mean())
        vol = float(r.std(ddof=1)) if len(r) > 1 else 0.0
        if not math.isfinite(vol) or vol <= 0:
            vol = 0.0
        ann = mean * _TRADING_DAYS
        ann_vol = vol * math.sqrt(_TRADING_DAYS)
        return {
            "annual_return": round(ann, 4),
            "annual_vol": round(ann_vol, 4),
            "win_rate": round(float((r > 0).mean()), 4),
            "sharpe": round(ann / ann_vol, 4) if ann_vol > 0 else 0.0,
        }

    cols = list(qt_ret.columns)
    for c in cols:
        stats[str(c)] = _one(qt_ret[c])
    if len(cols) >= 2:
        spread = qt_ret[cols[-1]] - qt_ret[cols[0]]
        stats["L-S(高-低)"] = _one(spread)
    return stats


# ---------------------------------------------------------------------------
# 单图生成（matplotlib，Agg）
# ---------------------------------------------------------------------------


def quantile_nav_fig(qt_ret: pd.DataFrame):
    """分组净值曲线：cumprod(1 + 日收益)，Q1 → Qn 各一条线。"""
    plt = _mpl()
    fig, ax = plt.subplots(figsize=(9, 4.5), dpi=110)
    for i, c in enumerate(qt_ret.columns):
        nav = (1 + qt_ret[c].fillna(0)).cumprod()
        color = (
            _UP_COLOR
            if i == len(qt_ret.columns) - 1
            else (_DOWN_COLOR if i == 0 else _GROUP_COLORS[i % len(_GROUP_COLORS)])
        )
        ax.plot(qt_ret.index, nav, label=str(c), linewidth=1.4, color=color)
    ax.set_title("分组净值曲线（等权日频，Q1=因子最低组）")
    ax.set_ylabel("净值")
    ax.legend(fontsize=8, ncol=min(len(qt_ret.columns), 6))
    ax.grid(alpha=0.3)
    fig.autofmt_xdate()
    fig.tight_layout()
    return fig


def quantile_bars_fig(qt_ret: pd.DataFrame):
    """分组累计收益柱状：各分组全窗口 (1+r).prod()-1。"""
    plt = _mpl()
    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=110)
    cum = [(1 + qt_ret[c].fillna(0)).prod() - 1 for c in qt_ret.columns]
    labels = [str(c) for c in qt_ret.columns]
    colors = [_UP_COLOR if v >= 0 else _DOWN_COLOR for v in cum]
    ax.bar(labels, cum, color=colors, width=0.6)
    for x, v in enumerate(cum):
        ax.text(x, v, f"{v * 100:.1f}%", ha="center", va="bottom" if v >= 0 else "top", fontsize=9)
    ax.set_title(f"分组累计收益（全窗口，{len(qt_ret)} 个交易日）")
    ax.set_ylabel("累计收益")
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    return fig


def ic_series_fig(ic_s: pd.Series, period: int):
    """IC 序列图（Rank IC 逐日 + 滚动均值）。"""
    plt = _mpl()
    fig, ax = plt.subplots(figsize=(9, 4.2), dpi=110)
    ax.bar(ic_s.index, ic_s.values, width=1.0, color=_UP_COLOR, alpha=0.55, label="Rank IC")
    if len(ic_s) >= 5:
        roll = ic_s.rolling(20, min_periods=5).mean()
        ax.plot(roll.index, roll.values, color="#1f77b4", linewidth=1.6, label="20日均值")
    ax.axhline(0, color="#666", linewidth=0.8)
    ax.set_title(f"IC 序列（Rank IC，前瞻 {period} 日）")
    ax.set_ylabel("IC")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.autofmt_xdate()
    fig.tight_layout()
    return fig


def ic_decay_fig(decay_df: pd.DataFrame):
    """IC 衰减图：calc_rank_ic_decay 产出的 period × ic_mean 曲线。"""
    plt = _mpl()
    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=110)
    x = decay_df["period"].astype(int)
    y = decay_df["ic_mean"].astype(float)
    colors = [_UP_COLOR if v >= 0 else _DOWN_COLOR for v in y]
    ax.bar(x, y, color=colors, width=max(0.4, 0.6 * (1.0 / max(len(x), 1))))
    ax.axhline(0, color="#666", linewidth=0.8)
    for xi, yi in zip(x, y, strict=True):
        ax.text(xi, yi, f"{yi:+.3f}", ha="center", va="bottom" if yi >= 0 else "top", fontsize=8)
    ax.set_title("IC 衰减（Rank IC 按持有期）")
    ax.set_xlabel("持有期（交易日）")
    ax.set_ylabel("IC 均值")
    ax.set_xticks(list(x))
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 方案 C 精简 HTML（图集 + 分组收益表）
# ---------------------------------------------------------------------------


def render_charts_html(factor_name: str, artifacts: Dict[str, Any], stats: Dict[str, Dict[str, float]]) -> str:
    """方案 C 形态精简 HTML：4 图 + 分组收益表（年化/波动/胜率/夏普列）。

    与 alphalens 产物 ``<factor>_report.html`` 同构命名（``<factor>_charts.html``）。
    F2 小单（2026-10-14）：simulation_only 机器标记**不再自带**，统一经
    reports-engine 注入器（simulation_only_mark，单一事实源）在返回前注入
    ——自带形态恰是绕开注入器单一事实源的旧缺陷（OPEN-2026-0901-01 架构
    初衷=防新渲染路径漏注入）；注入器缺失即抛错（合规硬约束，宁缺不裸）。
    人类可读免责声明（notice 区）属内容而非标记机制，保留。
    """
    mark = load_simulation_only_mark()  # 注入器缺失即抛：不产出未标记产物
    img_rows = []
    for key, title in (
        ("nav_png", "分组净值曲线"),
        ("bars_png", "分组累计收益"),
        ("ic_png", "IC 序列"),
        ("decay_png", "IC 衰减"),
    ):
        fname = artifacts.get(key)
        if not fname:
            continue
        img_rows.append(f'<h2>{title}</h2><img src="{os.path.basename(fname)}" alt="{title}" style="max-width:100%;">')

    stat_rows = []
    for g, s in stats.items():
        stat_rows.append(
            "<tr>"
            f"<td>{g}</td><td>{s['annual_return'] * 100:.2f}%</td>"
            f"<td>{s['annual_vol'] * 100:.2f}%</td><td>{s['win_rate'] * 100:.1f}%</td>"
            f"<td>{s['sharpe']:.2f}</td>"
            "</tr>"
        )
    stats_table = (
        '<table border="1" cellpadding="6" cellspacing="0" style="border-collapse:collapse;font-size:.9rem;">'
        "<thead><tr><th>分组</th><th>年化收益</th><th>年化波动</th><th>胜率</th><th>夏普</th></tr></thead>"
        f"<tbody>{''.join(stat_rows)}</tbody></table>"
        if stat_rows
        else "<p>分组收益统计不可用（样本不足）。</p>"
    )

    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<title>{factor_name} 因子图集（自研方案C）</title>
<style>
  body {{ font-family: -apple-system, "Microsoft YaHei", sans-serif; margin: 24px; color: #333; }}
  h1 {{ color: #1a3a6c; border-bottom: 2px solid #1a3a6c; padding-bottom: 8px; }}
  h2 {{ color: #2c5282; margin-top: 32px; }}
  .notice {{ background: #fff3cd; border: 1px solid #ffe69c; padding: 12px; border-radius: 4px; margin: 16px 0; font-size: .88rem; }}
  footer {{ margin-top: 48px; color: #6c757d; font-size: 12px; text-align: center; }}
</style>
</head>
<body>
<h1>{factor_name} — 因子分析图集（自研方案C）</h1>
<div class="notice">本页图表由 JingniTrader 自研 matplotlib 图集生成（历史样本回测统计，等权模拟组合），
仅供量化研究学习，不构成投资建议；统计显著不代表未来有效。</div>
{"".join(img_rows)}
<h2>分组收益表</h2>
{stats_table}
<footer>由 reports-engine 自研图集自动生成</footer>
</body>
</html>"""
    # F2：机器标记统一走注入器（幂等）；函数自守卫——任何调用方拿到的都是已标记产物
    return mark.inject_simulation_only_meta(html)


# ---------------------------------------------------------------------------
# 主入口
# ---------------------------------------------------------------------------


def generate_factor_chart_set(
    factor_df: pd.DataFrame,
    price_df: pd.DataFrame,
    output_dir: str,
    factor_name: str,
    n_quantiles: int = 5,
    fwd_period: int = 1,
    ic_fwd_period: int = 5,
    decay_periods: List[int] | None = None,
    min_cross: int = 10,
) -> Dict[str, Any]:
    """为单个因子生成图集（4 PNG + 分组收益表 + 1 精简 HTML）。

    返回 dict：{factor, nav_png, bars_png, ic_png, decay_png, html, stats, skipped}
    （PNG/HTML 键在对应图生成失败时缺席；skipped 列表记录跳过原因，便于排查）。
    任何单图失败 fail-open，不抛异常——图集是报告的增强件，不是阻断件。
    """
    out: Dict[str, Any] = {"factor": factor_name, "skipped": []}
    prefix = factor_name
    os.makedirs(output_dir, exist_ok=True)
    if decay_periods is None:
        decay_periods = [1, 5, 10, 20]

    mod = load_ic_analysis_v2()
    if mod is None:
        out["skipped"].append("ic_analysis_v2 模块不可达（IC 序列/衰减图跳过）")

    # ── 分组收益（净值/柱状/收益表共用一次计算）──
    qt_ret = None
    if price_df is None or price_df.empty:
        out["skipped"].append("price 数据缺失（分组图跳过）")
    else:
        try:
            qt_ret = compute_quantile_returns(
                factor_df, price_df, factor_name, n_quantiles=n_quantiles, fwd_period=fwd_period, min_cross=min_cross
            )
        except Exception as e:  # noqa: BLE001
            out["skipped"].append(f"分组收益计算失败: {e}")
        if qt_ret is None:
            out["skipped"].append("分组收益矩阵为空（样本不足或列缺失）")

    stats: Dict[str, Dict[str, float]] = {}
    if qt_ret is not None:
        try:
            stats = quantile_stats(qt_ret)
            out["stats"] = stats
        except Exception as e:  # noqa: BLE001
            out["skipped"].append(f"分组统计失败: {e}")

        plt = _mpl()
        try:
            fig = quantile_nav_fig(qt_ret)
            out["nav_png"] = os.path.join(output_dir, f"{prefix}_quantile_nav.png")
            fig.savefig(out["nav_png"])
            plt.close(fig)
        except Exception as e:  # noqa: BLE001
            out["skipped"].append(f"净值图失败: {e}")
        try:
            fig = quantile_bars_fig(qt_ret)
            out["bars_png"] = os.path.join(output_dir, f"{prefix}_quantile_returns.png")
            fig.savefig(out["bars_png"])
            plt.close(fig)
        except Exception as e:  # noqa: BLE001
            out["skipped"].append(f"柱状图失败: {e}")

    # ── IC 序列图 + IC 衰减图（依赖 ic_analysis_v2）──
    if mod is not None and price_df is not None and not price_df.empty:
        try:
            px = price_df[["code", "date", "close"]].sort_values(["code", "date"]).copy()
            px[f"_fwd_{ic_fwd_period}"] = px.groupby("code")["close"].transform(
                lambda x: x.shift(-ic_fwd_period) / x - 1
            )
            merged = (
                factor_df[["code", "date", factor_name]]
                .merge(px[["code", "date", f"_fwd_{ic_fwd_period}"]], on=["code", "date"], how="inner")
                .dropna(subset=[factor_name, f"_fwd_{ic_fwd_period}"])
            )
            ic_s = mod.calc_ic_series(merged, factor_name, f"_fwd_{ic_fwd_period}", "spearman", min_count=min_cross)
            if not ic_s.empty:
                plt = _mpl()
                fig = ic_series_fig(ic_s, ic_fwd_period)
                out["ic_png"] = os.path.join(output_dir, f"{prefix}_ic_series.png")
                fig.savefig(out["ic_png"])
                plt.close(fig)
            else:
                out["skipped"].append("IC 序列为空（样本不足）")
        except Exception as e:  # noqa: BLE001
            out["skipped"].append(f"IC 序列图失败: {e}")

        try:
            decay_df = mod.calc_rank_ic_decay(
                price_df.merge(factor_df[["code", "date", factor_name]], on=["code", "date"], how="inner"),
                factor_name,
                decay_periods,
                min_count=min_cross,
            )
            if decay_df is not None and not decay_df.empty:
                plt = _mpl()
                fig = ic_decay_fig(decay_df)
                out["decay_png"] = os.path.join(output_dir, f"{prefix}_ic_decay.png")
                fig.savefig(out["decay_png"])
                plt.close(fig)
            else:
                out["skipped"].append("IC 衰减数据为空（样本不足）")
        except Exception as e:  # noqa: BLE001
            out["skipped"].append(f"IC 衰减图失败: {e}")

    # ── 方案 C 精简 HTML（至少一张图或统计表可用才产出）──
    has_visual = any(k in out for k in ("nav_png", "bars_png", "ic_png", "decay_png")) or stats
    if has_visual:
        try:
            html_path = os.path.join(output_dir, f"{prefix}_charts.html")
            with open(html_path, "w", encoding="utf-8") as f:
                f.write(render_charts_html(factor_name, out, stats))
            out["html"] = html_path
        except Exception as e:  # noqa: BLE001
            out["skipped"].append(f"图集 HTML 失败: {e}")
    else:
        out["skipped"].append("无可用图与统计，未产出图集 HTML")

    if out["skipped"]:
        logger.info("因子图集[%s]部分跳过: %s", factor_name, "; ".join(out["skipped"]))
    return out
