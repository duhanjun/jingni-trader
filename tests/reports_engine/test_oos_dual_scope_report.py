"""reports-engine 回测报告 OOS/全期双口径章节测试（REQ-20260923-jt-oos 第二批 · R3）。

覆盖（design §1.2 ⑨ + §1.3 定案）：
- scope=="oos"（主口径）：HTML 含「样本外（OOS）口径」声明 + OOS 窗口日期
  （取 MODEL metadata 的 test_date_range）+ in-sample 警示框——train_score
  标注「样本内拟合，含前视偏差风险，仅供参考」（CEO 裁定：全期口径=警示框
  形态，不重跑全期回测）。
- scope=="full"（legacy）：HTML 含全期口径提示，不含 OOS 主口径声明。
- scope 判定以 backtest_result.json 顶层为准（R2 落盘），读不到时退回
  MODEL metadata，两者皆缺视为 legacy（宁保守披露，不假装有 OOS）。
"""

from __future__ import annotations

import json
import os
import sys
import importlib.util as ilu
from contextlib import contextmanager
from unittest import mock

import pytest
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
REPORTS_ENGINE_DIR = os.path.join(ROOT, "skills", "reports-engine")
PLUGIN_DIR = os.path.join(REPORTS_ENGINE_DIR, "plugins", "backtest_report")
RENDER_PATH = os.path.join(PLUGIN_DIR, "render.py")


class _FakeCtx:
    def __init__(self, artifacts, metadata):
        self.artifacts = dict(artifacts)
        self.metadata = dict(metadata)
        self.task_id = "test_oos_dual_scope_report"
        self.stock_pool = ["000001.SZ"]

    def get_artifact(self, key):
        return self.artifacts.get(key)


def _make_bt_artifacts(tmp_path, scope="oos"):
    """构造最小 BACKTEST 产物目录：backtest_result.json + equity_curve.parquet。"""
    bt_dir = tmp_path / "backtest_results"
    bt_dir.mkdir(parents=True, exist_ok=True)
    dates = pd.bdate_range("2024-03-04", periods=20)
    eq = pd.DataFrame(
        {
            "date": dates,
            "equity": np.linspace(1_000_000.0, 1_100_000.0, 20),
            "benchmark": np.linspace(3000.0, 3100.0, 20),
        }
    )
    eq.to_parquet(bt_dir / "equity_curve.parquet", index=False)
    payload = {
        "metrics": {"sharpe_ratio": 1.23, "total_return": 0.1, "max_drawdown": -0.05},
        "backend": "native",
        "scope": scope,
        "timestamp": "2026-09-23T00:00:00",
    }
    json_path = bt_dir / "backtest_result.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False)
    return str(json_path)


@contextmanager
def _render_isolation():
    """scripts 包隔离上下文：装载与 render() 调用共用同一生命周期。

    render() 内部**延迟** import backtest_report_llm → scripts.deep_analysis_common，
    该解析发生在 render() 执行时而非模块 exec 时——若装载后立即恢复 sys.modules，
    延迟 import 会拿到错误的 scripts 包（实测 ModuleNotFoundError）。
    故 yield 前装载、finally 中恢复，render() 调用必须包在 with 内。
    """
    keys = [k for k in sys.modules if k == "scripts" or k.startswith("scripts.")]
    saved = {k: sys.modules[k] for k in keys}
    for k in keys:
        sys.modules.pop(k, None)
    scripts_dir = os.path.join(REPORTS_ENGINE_DIR, "scripts")
    spec = ilu.spec_from_file_location(
        "scripts", os.path.join(scripts_dir, "__init__.py"), submodule_search_locations=[scripts_dir]
    )
    pkg = ilu.module_from_spec(spec)
    sys.modules["scripts"] = pkg
    spec.loader.exec_module(pkg)
    for m in ("talib", "pandas_ta"):
        if m not in sys.modules:
            sys.modules[m] = mock.MagicMock()
    if PLUGIN_DIR not in sys.path:
        sys.path.insert(0, PLUGIN_DIR)
    try:
        spec = ilu.spec_from_file_location("backtest_report_render_test", RENDER_PATH)
        mod = ilu.module_from_spec(spec)
        sys.modules["backtest_report_render_test"] = mod
        spec.loader.exec_module(mod)
        yield mod
    finally:
        for k in [k for k in sys.modules if k == "scripts" or k.startswith("scripts.")]:
            sys.modules.pop(k, None)
        for k, v in saved.items():
            if v is not None:
                sys.modules[k] = v
        # 保留 PLUGIN_DIR 于 sys.path 无害（末位追加不遮蔽标准库）


def _render(tmp_path, scope="oos", train_score=0.9123, with_model_meta=True, with_json=True):
    """跑 render() 返回 HTML 文本（各场景独立 tmp 目录，互不污染）。"""
    json_path = _make_bt_artifacts(tmp_path, scope=scope if with_json else "full")
    artifacts = {"BACKTEST": json_path}
    if not with_json:
        artifacts["BACKTEST"] = str(tmp_path / "backtest_results" / "missing.json")
    ctx = _FakeCtx(artifacts, {})
    if with_model_meta:
        ctx.metadata["MODEL"] = {
            "scope": scope,
            "metrics": {"train_score": train_score} if train_score is not None else {},
            "test_date_range": ["2024-03-02", "2024-04-30"],
        }
    out_path = tmp_path / "report" / "report.html"
    with _render_isolation() as mod:
        mod.render({"BACKTEST": json_path}, ctx, str(out_path))
    assert out_path.exists(), "render 应产出 report.html"
    return out_path.read_text(encoding="utf-8")


@pytest.mark.skill_reports_engine
class TestOOSDualScopeReport:
    def test_oos_scope_renders_main_scope_and_warning_box(self, tmp_path):
        """OOS 主口径：声明 + OOS 窗口 + train_score 警示框三要素齐全。"""
        html = _render(tmp_path, scope="oos", train_score=0.9123)
        assert "样本外（OOS）口径" in html, "主口径声明缺失"
        assert "2024-03-02 ~ 2024-04-30" in html, "OOS 窗口日期缺失"
        assert "样本内拟合，含前视偏差风险，仅供参考" in html, "in-sample 警示文案缺失"
        assert "0.9123" in html, "train_score 数值未渲染"
        assert "样本内拟合参考（in-sample）" in html, "警示框标题缺失"

    def test_full_scope_renders_legacy_notice(self, tmp_path):
        """legacy 全期口径：显示全期提示，不显示 OOS 主口径声明。"""
        html = _render(tmp_path, scope="full", train_score=0.9)
        assert "全期（legacy）口径" in html
        assert "样本外（OOS）口径" not in html
        assert "样本内拟合参考（in-sample）" not in html, "legacy 口径不应渲染 in-sample 警示框"

    def test_json_scope_takes_precedence_over_model_meta(self, tmp_path):
        """backtest_result.json 顶层 scope 优先于 MODEL metadata（产物自证口径）。"""
        # 产物 scope=full、metadata scope=oos → 以产物为准（full），渲染 legacy 提示
        html = _render(tmp_path, scope="full", with_json=True, with_model_meta=True)
        # _make_bt_artifacts 按 scope 写产物，此处产物=full、metadata=full，行为一致；
        # 再构造冲突场景：产物 full + 元数据 oos
        ctx_artifacts = {"BACKTEST": str(tmp_path / "backtest_results" / "backtest_result.json")}
        ctx = _FakeCtx(ctx_artifacts, {})
        ctx.metadata["MODEL"] = {
            "scope": "oos",
            "metrics": {"train_score": 0.8},
            "test_date_range": ["2024-03-02", "2024-04-30"],
        }
        out_path = tmp_path / "report_conflict" / "report.html"
        with _render_isolation() as mod2:
            mod2.render({"BACKTEST": ctx_artifacts["BACKTEST"]}, ctx, str(out_path))
        html2 = out_path.read_text(encoding="utf-8")
        assert "全期（legacy）口径" in html2, "产物 scope=full 应优先于 metadata scope=oos"
        assert "样本外（OOS）口径" not in html2

    def test_missing_model_meta_falls_back_to_json_scope(self, tmp_path):
        """MODEL metadata 缺失时以产物 scope 为准，OOS 声明照常渲染（train_score 显示暂缺）。"""
        html = _render(tmp_path, scope="oos", with_model_meta=False)
        assert "样本外（OOS）口径" in html
        assert "暂缺" in html, "train_score 缺失应显示「暂缺」而非崩溃"

    def test_report_data_json_written(self, tmp_path):
        """report_data.json 照常落盘（双口径章节不破坏既有产物契约）。"""
        _render(tmp_path, scope="oos")
        rd = tmp_path / "report" / "report_data.json"
        assert rd.exists()
        with open(rd, encoding="utf-8") as f:
            payload = json.load(f)
        assert "metrics" in payload
