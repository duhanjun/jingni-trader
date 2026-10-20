"""Brinson-Fachler 三因素归因接线测试（2026-10-13，Damon 指示「接进归因报告」）。

背景：`optimizations/brinson_attribution.py` 是全仓唯一 Brinson 实现但零引用
未接线，而 SKILL.md/README 对外承诺「Brinson 分解（配置效应 vs 选择效应）」。
本文件锁定接线契约：
1. AttributionAnalyzer.get_brinson_attribution() 用真实账本数据计算
   （口径：w_p=买入成交额占比 / r_p=净盈亏÷买入额 / 基准=持仓标的等权——
   明示声明口径，报告页同文披露）；
2. 单标的/无数据 → None（不猜、不编）；
3. 模板渲染：有值出表格（配置/选择/交互/总超额 + 口径声明），None 出中性声明；
4. 接线钉：render.py 必须调用 get_brinson_attribution 并把结果传入模板
   （删接线即红，防「实现回归孤儿」复发）。
"""

from __future__ import annotations

import importlib.util as ilu
import json
import os
import sys

import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
REPORTS_ENGINE_DIR = os.path.join(ROOT, "skills", "reports-engine")

if REPORTS_ENGINE_DIR not in sys.path:
    sys.path.insert(0, REPORTS_ENGINE_DIR)

# 复用既有用例的账本构造助手（不触碰其断言）
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_attribution_report import _make_record, _write_ledger  # noqa: E402


def _bind_scripts():
    """把 scripts 包绑定到 reports-engine/scripts（测试内标准做法）。"""
    for k in list(sys.modules.keys()):
        if k == "scripts" or k.startswith("scripts."):
            sys.modules.pop(k, None)
    scripts_dir = os.path.join(REPORTS_ENGINE_DIR, "scripts")
    spec = ilu.spec_from_file_location(
        "scripts",
        os.path.join(scripts_dir, "__init__.py"),
        submodule_search_locations=[scripts_dir],
    )
    pkg = ilu.module_from_spec(spec)
    sys.modules["scripts"] = pkg
    spec.loader.exec_module(pkg)
    return scripts_dir


def _load_analyzer_cls():
    _bind_scripts()
    path = os.path.join(REPORTS_ENGINE_DIR, "scripts", "attribution_analyzer.py")
    spec = ilu.spec_from_file_location("brinson_test_attribution_analyzer", path)
    mod = ilu.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod.AttributionAnalyzer


def _load_template_fn():
    _bind_scripts()
    mod_name = "brinson_test_attribution_template"
    for k in [mod_name, "scripts.templates.attribution_report"]:
        sys.modules.pop(k, None)
    import scripts.templates.attribution_report as tpl  # noqa: E402

    return tpl.build_attribution_html


def _two_stock_ledger(tmp_path):
    """两只标的各一买一卖（真实闭环），买入额差异悬殊以产生非平凡权重。"""
    records = [
        _make_record(
            code="000001.SZ",
            side="buy",
            shares=1000,
            price=10.0,
            trade_date="2024-01-15",
            nav_after=1000000.0,
            position_after=1000,
        ),
        _make_record(
            code="000001.SZ",
            side="sell",
            shares=1000,
            price=11.0,
            trade_date="2024-01-20",
            nav_after=1010000.0,
            position_after=0,
        ),
        _make_record(
            code="600000.SH",
            side="buy",
            shares=100,
            price=50.0,
            trade_date="2024-01-16",
            nav_after=1010000.0,
            position_after=100,
        ),
        _make_record(
            code="600000.SH",
            side="sell",
            shares=100,
            price=49.0,
            trade_date="2024-01-22",
            nav_after=1009000.0,
            position_after=0,
        ),
    ]
    return _write_ledger(tmp_path, records)


class TestBrinsonComputation:
    """get_brinson_attribution：真实账本 → 三因素分解。"""

    def test_multi_stock_returns_closed_decomposition(self, tmp_path):
        """阳性：两标的 → 四效应齐全且闭合（total == direct，模块内建校验）。"""
        Attr = _load_analyzer_cls()
        exec_dir = _two_stock_ledger(tmp_path)
        az = Attr(os.path.join(exec_dir, "ledger.jsonl"), None, scope="account")
        assert az.load() is True
        az.build_round_trips()
        br = az.get_brinson_attribution()
        assert br is not None, "两标的不应返回 None"
        for k in (
            "allocation_effect",
            "selection_effect",
            "interaction_effect",
            "total_excess_return",
            "direct_excess_return",
        ):
            assert k in br, f"缺 {k}"
        assert abs(br["total_excess_return"] - br["direct_excess_return"]) < 1e-6, "分解不闭合"
        assert br["n_assets"] == 2
        assert br["benchmark_caliber"] == "equal_weight_of_traded_universe"

    def test_single_stock_returns_none(self, tmp_path):
        """阴性：单标的（结构性分解无意义）→ None，不编数字。"""
        Attr = _load_analyzer_cls()
        records = [
            _make_record(
                code="000001.SZ",
                side="buy",
                shares=1000,
                price=10.0,
                trade_date="2024-01-15",
                nav_after=1000000.0,
                position_after=1000,
            ),
            _make_record(
                code="000001.SZ",
                side="sell",
                shares=1000,
                price=11.0,
                trade_date="2024-01-20",
                nav_after=1010000.0,
                position_after=0,
            ),
        ]
        exec_dir = _write_ledger(tmp_path, records)
        az = Attr(os.path.join(exec_dir, "ledger.jsonl"), None, scope="account")
        az.load()
        az.build_round_trips()
        assert az.get_brinson_attribution() is None


class TestBrinsonTemplateRender:
    """模板渲染：有值出表格+口径声明；None 出中性声明。"""

    def test_renders_table_with_caliber(self):
        fn = _load_template_fn()
        sample = {
            "allocation_effect": 0.0123,
            "selection_effect": -0.0045,
            "interaction_effect": 0.0002,
            "total_excess_return": 0.008,
            "benchmark_caliber": "equal_weight_of_traded_universe",
            "n_assets": 2,
        }
        html = fn(
            metrics={},
            tx_stats={},
            rt_stats={},
            pnl_by_stock=pd.DataFrame(),
            exec_quality={},
            stress_perf={},
            consecutive={},
            charts=[],
            round_trips=[],
            brinson=sample,
        )
        assert "Brinson" in html and "配置效应" in html and "选择效应" in html
        assert "口径声明" in html and "等权" in html, "基准口径必须同文披露"
        assert "+0.0123" in html, "数值应格式化呈现"

    def test_none_renders_neutral_statement(self):
        fn = _load_template_fn()
        html = fn(
            metrics={},
            tx_stats={},
            rt_stats={},
            pnl_by_stock=pd.DataFrame(),
            exec_quality={},
            stress_perf={},
            consecutive={},
            charts=[],
            round_trips=[],
            brinson=None,
        )
        assert "未计算" in html, "数据不足应出中性声明"
        assert "配置效应" not in html, "无数据不得渲染空表格冒充结果"


class TestWiringPin:
    """接线钉：render.py 必须调用 analyzer 方法并把结果传入模板（防回归孤儿）。"""

    def test_render_wires_brinson(self):
        render_py = os.path.join(REPORTS_ENGINE_DIR, "plugins", "attribution_report", "render.py")
        src = open(render_py, encoding="utf-8").read()
        assert "get_brinson_attribution" in src, "render.py 未调用 get_brinson_attribution"
        assert "brinson=brinson" in src, "render.py 未把 brinson 传入模板"
        analyzer_py = os.path.join(REPORTS_ENGINE_DIR, "scripts", "attribution_analyzer.py")
        src2 = open(analyzer_py, encoding="utf-8").read()
        assert "from scripts.optimizations.brinson_attribution import brinson_fachler" in src2, (
            "analyzer 未使用唯一 Brinson 实现（实现回归孤儿）"
        )


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
