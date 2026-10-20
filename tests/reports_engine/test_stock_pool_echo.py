"""reports-engine L2 单元测试：报告标的池回显（OPEN-2026-0814-14 回归门禁）。

背景：
    Phase-2 数据源验证要求「报告 HTML 必须含目标标的真值（600519 命中 > 0）方可记成功」。
    原缺陷为 backtest 报告模板仅渲染 title/subtitle、从不接收标的信息，导致报告无法自证
    「算的是哪只票」。修复为 ReportGenerator.stock_pool + build_html_report 副标题标的段，
    并由 backtest_report 插件从 ctx.stock_pool 注入。

覆盖（把人工实证固化为门禁，防止「代码落地但未生效」再次发生）：
- 有标的池 → HTML 含「标的:」段且含标的代码真值
- 空标的池 → 不输出「标的:」段（向后兼容旧行为）
- None / 空串 / 空白串 → 视为空池，不回显（健壮性）
- 多标的 → 顿号连接；> 10 只折叠为「等 N 只」
- 插件注入链路 → ctx.stock_pool 能落到 generator.stock_pool（端到端防断链）
"""

from __future__ import annotations

import os
import sys
import importlib.util as ilu
from unittest import mock

import pytest


ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
REPORTS_ENGINE_DIR = os.path.join(ROOT, "skills", "reports-engine")


def _load_report_generator():
    """加载 reports-engine/scripts/report_generator.py（隔离 scripts 包槽位）。"""
    saved = {k: sys.modules.get(k) for k in list(sys.modules.keys()) if k == "scripts" or k.startswith("scripts.")}
    for key in list(sys.modules.keys()):
        if key == "scripts" or key.startswith("scripts."):
            sys.modules.pop(key, None)

    scripts_dir = os.path.join(REPORTS_ENGINE_DIR, "scripts")
    init_py = os.path.join(scripts_dir, "__init__.py")
    if os.path.exists(init_py):
        spec = ilu.spec_from_file_location(
            "scripts",
            init_py,
            submodule_search_locations=[scripts_dir],
        )
        pkg = ilu.module_from_spec(spec)
        sys.modules["scripts"] = pkg
        spec.loader.exec_module(pkg)

    for _m in ("talib", "pandas_ta"):
        if _m not in sys.modules:
            sys.modules[_m] = mock.MagicMock()

    try:
        target_path = os.path.join(REPORTS_ENGINE_DIR, "scripts/report_generator.py")
        spec = ilu.spec_from_file_location("_re_report_generator", target_path)
        mod = ilu.module_from_spec(spec)
        sys.modules["_re_report_generator"] = mod
        spec.loader.exec_module(mod)
        return mod
    finally:
        for key in list(sys.modules.keys()):
            if key == "scripts" or key.startswith("scripts."):
                sys.modules.pop(key, None)
        for k, v in saved.items():
            if v is not None:
                sys.modules[k] = v


@pytest.fixture(scope="module")
def rg_mod():
    return _load_report_generator()


def _make_generator(rg_mod, stock_pool=None):
    """构造带最小可渲染 metrics 的 ReportGenerator。"""
    gen = rg_mod.ReportGenerator()
    gen.metrics = {
        "annual_return": 0.12,
        "sharpe_ratio": 1.10,
        "max_drawdown": -0.08,
        "backtest_start": "2025-08-14",
        "backtest_end": "2026-08-14",
        "backtest_days": 365,
        "n_trading_days": 243,
    }
    if stock_pool is not None:
        gen.stock_pool = stock_pool
    return gen


class TestStockPoolEcho:
    """标的池回显（OPEN-14 核心断言）。"""

    def test_default_stock_pool_is_empty_list(self, rg_mod):
        """缺省 stock_pool 为空列表（新增字段不破坏既有构造）。"""
        gen = rg_mod.ReportGenerator()
        assert gen.stock_pool == []

    def test_single_stock_echoed_in_html(self, rg_mod):
        """有标的池 → HTML 含「标的:」段且含标的代码真值（Phase-2 严格判据）。"""
        gen = _make_generator(rg_mod, ["600519.SH"])
        html = gen.build_html_report()
        assert "标的:" in html, "标的段未渲染 → 报告无法自证标的"
        assert html.count("600519") > 0, "标的代码真值未出现在 HTML 中 → Phase-2 严格判据不达标"

    def test_empty_stock_pool_omits_segment(self, rg_mod):
        """空标的池 → 不输出「标的:」段（向后兼容，不污染旧报告版式）。"""
        gen = _make_generator(rg_mod, [])
        html = gen.build_html_report()
        assert "标的:" not in html

    @pytest.mark.parametrize("blank_pool", [None, [""], ["   "], ["", "  "]])
    def test_blank_like_pool_treated_as_empty(self, rg_mod, blank_pool):
        """None/空串/空白串 → 视为空池，不回显（健壮性，避免渲染「标的: 」空段）。"""
        gen = _make_generator(rg_mod)
        gen.stock_pool = blank_pool
        html = gen.build_html_report()
        assert "标的:" not in html

    def test_multiple_stocks_joined(self, rg_mod):
        """多标的 → 顿号连接，各代码均出现。"""
        gen = _make_generator(rg_mod, ["600519.SH", "000858.SZ", "601318.SH"])
        html = gen.build_html_report()
        assert "标的:" in html
        for code in ("600519", "000858", "601318"):
            assert code in html
        assert "、" in html

    def test_large_pool_collapsed_with_count(self, rg_mod):
        """> 10 只 → 折叠为「等 N 只」，避免副标题被标的列表淹没。"""
        pool = [f"60{i:04d}.SH" for i in range(15)]
        gen = _make_generator(rg_mod, pool)
        html = gen.build_html_report()
        assert "标的:" in html
        assert "等 15 只" in html

    def test_non_string_pool_entries_coerced(self, rg_mod):
        """非字符串元素 → 强制转字符串后回显，不抛异常。"""
        gen = _make_generator(rg_mod)
        gen.stock_pool = [600519, "000858.SZ"]
        html = gen.build_html_report()
        assert "600519" in html
        assert "000858" in html


class TestPluginInjectionContract:
    """插件注入链路契约（防「代码落地但未生效」断链）。"""

    def test_backtest_plugin_injects_ctx_stock_pool(self):
        """backtest_report/render.py 须从 ctx.stock_pool 注入 generator.stock_pool。

        以源码契约断言替代整管线实跑（后者需真实 BACKTEST 产物、成本高）：
        确保注入语句存在，避免修复被重构意外摘除导致 sym_hit 回退为 0。
        """
        render_py = os.path.join(REPORTS_ENGINE_DIR, "plugins", "backtest_report", "render.py")
        with open(render_py, encoding="utf-8") as f:
            src = f.read()
        assert "generator.stock_pool" in src, "backtest_report 插件未注入 stock_pool → 报告标的回显链路断裂"
        assert "stock_pool" in src and "ctx" in src, "注入来源应为 ctx.stock_pool"

    def test_generator_subtitle_uses_stock_pool(self):
        """report_generator.py 副标题装配须消费 self.stock_pool。"""
        gen_py = os.path.join(REPORTS_ENGINE_DIR, "scripts", "report_generator.py")
        with open(gen_py, encoding="utf-8") as f:
            src = f.read()
        assert "self.stock_pool" in src
        assert "标的:" in src, "副标题标的段文案缺失"
