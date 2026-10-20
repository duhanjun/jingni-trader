"""因子分析报告三期接线渲染层测试（2026-10-14，派单 Linus-4）。

覆盖（与写侧 test_ic_phase3_wiring.py 合写闭环）：
- 指标卡补充行：从 FACTOR_DIR/ic_report.json 合并渲染 IC Std / P(IC>0.02) /
  P(IC<-0.02) / p(bootstrap) / Rank IC；ic_std 属存量键（ic_report.json 恒有）→
  有行即渲；三期新键仅携带者渲染（键缺失逐项跳过，不猜不编）
- 最新截面因子值 Top 表：读 FACTOR 产物最新截面 Top N；QUANT_FACTOR_TOPN=0 关闭
- 自研图集：4 PNG + <factor>_charts.html 生成 + 卡片「查看图表」链接；
  QUANT_FACTOR_CHARTS=0 关闭
- 降级说明报告 _render_ic_summary_block：新键随单元格第二行渲染；旧格式
  保持第一行 5 项

变异自证契约：本文件各断言对应渲染项——任一新增渲染项被移除须转红。
"""

from __future__ import annotations

import importlib.util as ilu
import json
import os
import sys
from unittest import mock

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
REPORTS_ENGINE_DIR = os.path.join(ROOT, "skills", "reports-engine")
REPORTS_ENGINE_PATH = os.path.join(REPORTS_ENGINE_DIR, "engine.py")
PLUGINS_DIR = os.path.join(REPORTS_ENGINE_DIR, "plugins")

if REPORTS_ENGINE_DIR not in sys.path:
    sys.path.insert(0, REPORTS_ENGINE_DIR)


def _load_engine():
    """加载 reports-engine/engine.py，并把 scripts 包指向 reports-engine/scripts。"""
    for key in list(sys.modules.keys()):
        if key == "scripts" or key.startswith("scripts."):
            sys.modules.pop(key, None)
    scripts_dir = os.path.join(REPORTS_ENGINE_DIR, "scripts")
    spec = ilu.spec_from_file_location(
        "scripts", os.path.join(scripts_dir, "__init__.py"), submodule_search_locations=[scripts_dir]
    )
    pkg = ilu.module_from_spec(spec)
    sys.modules["scripts"] = pkg
    spec.loader.exec_module(pkg)
    spec = ilu.spec_from_file_location("reports_engine_phase3", REPORTS_ENGINE_PATH)
    mod = ilu.module_from_spec(spec)
    sys.modules["reports_engine_phase3"] = mod
    spec.loader.exec_module(mod)
    return mod


class _FakeCtx:
    """最小 ctx：task_id + get_artifact（与 _run_plugin 契约对齐的最小子集）。"""

    def __init__(self, task_id: str, artifacts: dict):
        self.task_id = task_id
        self._artifacts = artifacts
        self.metadata = {}

    def get_artifact(self, key):
        return self._artifacts.get(key)


def _make_workspace(tmp_path):
    """构造完整工作区：alphalens metrics ×2、ic_report.json（新/旧格式各一因子）、
    因子面板与行情 parquet。返回 (work_dir, ctx)。"""
    work = tmp_path
    task_id = "p3"
    al_dir = work / "reports" / "alphalens" / task_id
    fac_dir = work / "factors"
    al_dir.mkdir(parents=True)
    fac_dir.mkdir(parents=True)

    # metrics.json ×2：factor_new 带新键、factor_old 旧格式（缺三期键）
    (al_dir / "factor_new_metrics.json").write_text(
        json.dumps(
            {
                "factor": "factor_new",
                "ic_mean": 0.035,
                "ic_ir": 0.29,
                "long_short_sharpe": 1.42,
                "long_short_return": 0.086,
                "avg_turnover_top_quantile": 0.61,
                "suggested_verdict": "REVIEW",
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (al_dir / "factor_old_metrics.json").write_text(
        json.dumps(
            {
                "factor": "factor_old",
                "ic_mean": -0.021,
                "ic_ir": -0.21,
                "long_short_sharpe": -0.75,
                "long_short_return": -0.031,
                "avg_turnover_top_quantile": 0.88,
                "suggested_verdict": "REVIEW",
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    # ic_report.json：新写侧形态（仅 factor_new 携带三期键）
    ic_report = {
        "ret_forward_5d": [
            {
                "factor": "factor_new",
                "forward_period": "ret_forward_5d",
                "ic_mean": 0.033,
                "ic_std": 0.1801,
                "ic_ir": 0.1832,
                "ic_positive_ratio": 0.55,
                "ic_t_stat": 1.36,
                "ic_positive_ratio_002": 0.41,
                "ic_negative_ratio_002": 0.36,
                "ic_p_value": 0.256,
                "rank_ic_mean": 0.041,
                "rank_ic_std": 0.19,
                "rank_ic_ir": 0.2157,
                "rank_ic_positive_ratio": 0.57,
            },
            # factor_old：旧格式（无三期键）
            {
                "factor": "factor_old",
                "forward_period": "ret_forward_5d",
                "ic_mean": -0.02,
                "ic_std": 0.12,
                "ic_ir": -0.1667,
                "ic_positive_ratio": 0.45,
                "ic_t_stat": -1.1,
            },
        ]
    }
    (fac_dir / "ic_report.json").write_text(json.dumps(ic_report, ensure_ascii=False), encoding="utf-8")

    # 因子面板 + 行情
    rng = np.random.RandomState(7)
    n_days, n_stocks = 80, 30
    dates = pd.bdate_range("2024-01-01", periods=n_days)
    codes = [f"{i:06d}.SZ" for i in range(n_stocks)]
    sig = {c: rng.normal(0, 1) for c in codes}
    frows = []
    for d in dates:
        for c in codes:
            frows.append(
                {
                    "code": c,
                    "date": d,
                    "factor_new": sig[c] * 0.5 + rng.normal(0, 1) * 0.5,
                    "factor_old": rng.normal(0, 1),
                }
            )
    factor_df = pd.DataFrame(frows)
    prows = []
    for c in codes:
        drift = 0.001 if sig[c] > 0 else -0.0005
        cum = np.cumsum(drift + rng.normal(0, 0.015, n_days))
        for i, d in enumerate(dates):
            prows.append({"code": c, "date": d, "close": float(10 * np.exp(cum[i]))})
    price_df = pd.DataFrame(prows)

    fpath = fac_dir / "factor_data.parquet"
    ppath = fac_dir / "price.parquet"
    factor_df.to_parquet(fpath, index=False)
    price_df.to_parquet(ppath, index=False)

    ctx = _FakeCtx(task_id, {"FACTOR": str(fpath), "DATA": str(ppath)})
    return work, ctx


@pytest.fixture()
def phase3_env(tmp_path, monkeypatch):
    """注册插件 + 注入工作区环境变量（QUANT_WORK_DIR/FACTOR_DIR），结束后恢复。"""
    _load_engine()  # 先注册 sys.modules["scripts"] → reports-engine/scripts（插件 render 依赖）
    from plugins import loader, registry

    loader.scan(PLUGINS_DIR)
    work, ctx = _make_workspace(tmp_path)
    monkeypatch.setenv("QUANT_WORK_DIR", str(work))
    monkeypatch.setenv("FACTOR_DIR", str(work / "factors"))
    plugin = registry.get("factor_analysis_report")
    assert plugin is not None
    return plugin, work, ctx


# ---------------------------------------------------------------------------
# 指标卡补充行（一期①②③④）
# ---------------------------------------------------------------------------


def test_cards_render_merged_ic_stats(phase3_env, tmp_path):
    plugin, work, ctx = phase3_env
    out = tmp_path / "factor_analysis_report.html"
    html = plugin.render({}, ctx, str(out))

    assert "IC Std</b>: 0.1801" in html
    assert "P(IC&gt;0.02)</b>: 41.0%" in html
    assert "P(IC&lt;-0.02)</b>: 36.0%" in html
    assert "p(bootstrap)</b>: 0.2560" in html
    assert "Rank IC</b>: +0.0410" in html
    assert "补充统计来源：ic_report.json@ret_forward_5d" in html
    # ic_std 属存量键：两个因子在 ic_report.json 里都有 → 各渲染一次 IC Std；
    # 三期新键（概率列/p/RankIC）仅 factor_new 携带 → 各只出现一次
    assert html.count("IC Std</b>") == 2
    assert html.count("p(bootstrap)</b>") == 1
    assert html.count("Rank IC</b>") == 1
    assert html.count("P(IC&gt;0.02)</b>") == 1


def test_missing_ic_report_fail_open(phase3_env, tmp_path, monkeypatch):
    """ic_report.json 缺失时卡片照常渲染原 5 项，不抛异常、无补充行。"""
    plugin, work, ctx = phase3_env
    monkeypatch.setenv("FACTOR_DIR", str(work / "nonexistent"))
    out = tmp_path / "factor_analysis_report.html"
    html = plugin.render({}, ctx, str(out))
    assert "IC 均值</b>: 0.0350" in html
    assert "IC Std</b>" not in html
    assert "补充统计来源" not in html


# ---------------------------------------------------------------------------
# 最新截面 Top 表（一期⑤）
# ---------------------------------------------------------------------------


def test_top_table_rendered(phase3_env, tmp_path):
    plugin, work, ctx = phase3_env
    out = tmp_path / "factor_analysis_report.html"
    html = plugin.render({}, ctx, str(out))
    assert "最新截面因子值 Top 表" in html
    assert "截面日期" in html
    # 每个因子一个折叠表
    assert "<details><summary>factor_new" in html
    assert "<details><summary>factor_old" in html


def test_top_table_disabled_by_env(phase3_env, tmp_path, monkeypatch):
    plugin, work, ctx = phase3_env
    monkeypatch.setenv("QUANT_FACTOR_TOPN", "0")
    out = tmp_path / "factor_analysis_report.html"
    html = plugin.render({}, ctx, str(out))
    assert "最新截面因子值 Top 表" not in html


# ---------------------------------------------------------------------------
# 自研图集（二期⑥⑦⑧）
# ---------------------------------------------------------------------------


def test_chart_set_generated_and_linked(phase3_env, tmp_path):
    plugin, work, ctx = phase3_env
    monkeypatch_free = None  # 默认开启
    out = tmp_path / "factor_analysis_report.html"
    html = plugin.render({}, ctx, str(out))

    al_dir = work / "reports" / "alphalens" / "p3"
    charts_html = al_dir / "factor_new_charts.html"
    assert charts_html.exists(), "图集 HTML 未产出"
    charts_text = charts_html.read_text(encoding="utf-8")
    assert "分组收益表" in charts_text
    assert "年化收益" in charts_text and "胜率" in charts_text and "年化波动" in charts_text
    for png in (
        "factor_new_quantile_nav.png",
        "factor_new_quantile_returns.png",
        "factor_new_ic_series.png",
        "factor_new_ic_decay.png",
    ):
        assert (al_dir / png).exists(), f"{png} 未产出"
    # 卡片附「查看图表」链接
    assert "查看图表" in html
    assert "factor_new_charts.html" in html


def test_charts_simulation_only_via_injector(phase3_env, tmp_path):
    """F2 小单：charts.html 的 simulation_only 机器标记必须经注入器注入。

    双重断言（注入器路径变异须红）：
    - 产物级：meta 标记存在且唯一（注入器幂等，无双来源）；
    - 源码级：factor_charts.py 不再自带 `name="simulation_only"` 字面量
      （自带形态=绕开单一事实源，F2 整改对象）。
    变异：把 render_charts_html 的注入返回改为原样返回 → 产物级断言转红。
    """
    plugin, work, ctx = phase3_env
    out = tmp_path / "factor_analysis_report.html"
    plugin.render({}, ctx, str(out))

    charts_text = (work / "reports" / "alphalens" / "p3" / "factor_new_charts.html").read_text(encoding="utf-8")
    assert '<meta name="simulation_only" content="true">' in charts_text, "产物缺 simulation_only 标记"
    assert charts_text.count('name="simulation_only"') == 1, "标记必须唯一（无双重来源）"
    assert "· simulation_only" not in charts_text, "footer 不得残留自带标记字面量"

    src_path = os.path.join(ROOT, "skills", "reports-engine", "scripts", "charts", "factor_charts.py")
    src = open(src_path, encoding="utf-8").read()
    assert 'name="simulation_only"' not in src, "factor_charts 源码不得自带标记字面量（须走注入器）"
    assert "inject_simulation_only_meta" in src, "render_charts_html 必须经注入器返回"


def test_chart_set_disabled_by_env(phase3_env, tmp_path, monkeypatch):
    plugin, work, ctx = phase3_env
    monkeypatch.setenv("QUANT_FACTOR_CHARTS", "0")
    out = tmp_path / "factor_analysis_report.html"
    html = plugin.render({}, ctx, str(out))
    assert "查看图表" not in html
    assert not (work / "reports" / "alphalens" / "p3" / "factor_new_charts.html").exists()


# ---------------------------------------------------------------------------
# 降级说明报告 IC 摘要块（写侧新键随单元格第二行渲染）
# ---------------------------------------------------------------------------


def test_fallback_ic_summary_block_renders_new_cells(tmp_path):
    mod = _load_engine()
    work = tmp_path
    fac_dir = work / "factors"
    fac_dir.mkdir(parents=True)
    (fac_dir / "ic_report.json").write_text(
        json.dumps(
            {
                "ret_forward_5d": [
                    {
                        "factor": "f1",
                        "forward_period": "ret_forward_5d",
                        "ic_mean": 0.033,
                        "ic_std": 0.1801,
                        "ic_ir": 0.1832,
                        "ic_positive_ratio": 0.55,
                        "ic_t_stat": 1.36,
                        "ic_positive_ratio_002": 0.41,
                        "ic_negative_ratio_002": 0.36,
                        "ic_p_value": 0.256,
                        "rank_ic_mean": 0.041,
                    }
                ]
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    os.environ["FACTOR_DIR"] = str(fac_dir)
    try:
        block, included = mod._render_ic_summary_block(str(work))
    finally:
        os.environ.pop("FACTOR_DIR", None)
    assert included is True
    for marker in ("IC +0.0330", "σ 0.1801", "P&gt;+0.02 41.0%", "P&lt;-0.02 36.0%", "p值 0.2560", "RankIC +0.0410"):
        assert marker in block, f"IC 摘要块缺 {marker}"
    # F3 小单：spearman 主口径两列同值的诚实副标注（不隐藏）
    assert "若 FACTOR 阶段主口径为" in block and "两列同值" in block


def test_fallback_ic_summary_block_old_format_unchanged(tmp_path):
    """旧格式 ic_report.json（无三期键）：第二行仅 σ（ic_std 属存量键），无概率/p/RankIC。"""
    mod = _load_engine()
    fac_dir = tmp_path / "factors"
    fac_dir.mkdir(parents=True)
    (fac_dir / "ic_report.json").write_text(
        json.dumps(
            {
                "ret_forward_5d": [
                    {
                        "factor": "f1",
                        "forward_period": "ret_forward_5d",
                        "ic_mean": 0.033,
                        "ic_std": 0.12,
                        "ic_ir": 0.28,
                        "ic_positive_ratio": 0.55,
                        "ic_t_stat": 1.36,
                    }
                ]
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    os.environ["FACTOR_DIR"] = str(fac_dir)
    try:
        block, included = mod._render_ic_summary_block(str(tmp_path))
    finally:
        os.environ.pop("FACTOR_DIR", None)
    assert included is True
    assert "IC +0.0330" in block and "t +1.36" in block
    # ic_std 是存量键 → σ 照渲（三期把存量 ic_std 补进渲染）；三期新键缺席不渲染
    assert "σ 0.1200" in block
    assert "P&gt;+0.02" not in block and "P&lt;-0.02" not in block
    # 注意：F3 副标注散文含「RankIC」字样，此处锚定单元格数值形态（RankIC +x.xxxx）而非裸词
    assert "p值" not in block and "RankIC +" not in block
    assert "两列同值" in block  # F3 副标注在旧格式块同样存在（静态诚实声明）
