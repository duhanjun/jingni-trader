"""BUG-7 plotly 内联 helper 回归测试（2026-10-14 用户反馈）。

缺陷：reports-engine 16 处 ``fig.to_html(full_html=False, include_plotlyjs="cdn")``
硬依赖 CDN；离线/受限网络环境下图表整块空白。

修复：``scripts/plotly_inline.py`` 的 ``fig_to_html``——进程内首图
``include_plotlyjs=True`` 内联完整 plotly.min.js，后续图 ``False`` 复用
``window.Plotly``；16 处调用点全部改走该 helper。

测试真实调用 plotly（不 mock to_html），首图 HTML 体量 ~4.7MB 属预期。
"""

from __future__ import annotations

import importlib.util as ilu
import os
import re
import sys

import plotly.graph_objects as go
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HELPER_PATH = os.path.join(ROOT, "skills", "reports-engine", "scripts", "plotly_inline.py")


def _load_helper():
    spec = ilu.spec_from_file_location("plotly_inline_test_mod", HELPER_PATH)
    mod = ilu.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.skill_reports_engine
class TestPlotlyInline:
    def test_first_call_inlines_plotly_js(self):
        """首图必须内联完整 plotly.min.js（离线可用），不得引用 cdn.plot.ly。"""
        helper = _load_helper()
        helper.reset_inline_state()
        fig = go.Figure(data=[go.Scatter(x=[1, 2, 3], y=[1, 2, 3])])
        html = helper.fig_to_html(fig)
        assert len(html) > 3_000_000, f"首图应内联完整 plotly.min.js（~4.7MB），实得 {len(html)} 字节"
        assert "Plotly.newPlot" in html, "内联脚本应含 Plotly.newPlot 运行时"
        # 判据说明：内联的 plotly.min.js 全文体内含 "cdn.plot.ly" 字符串（库内常量），
        # 不能用裸子串判 CDN 引用；正确判据是「<script src=https://cdn.plot.ly...> 外链形态」
        assert not re.search(r'<script[^>]+src="https://cdn\.plot\.ly', html), "首图不得外链 CDN"

    def test_subsequent_calls_reuse_window_plotly(self):
        """后续图复用 window.Plotly：不再内联（体量小），也不引用 CDN。"""
        helper = _load_helper()
        helper.reset_inline_state()
        fig = go.Figure(data=[go.Bar(x=["a"], y=[1])])
        first = helper.fig_to_html(fig)
        second = helper.fig_to_html(fig)
        third = helper.fig_to_html(fig, div_id="chart-3")
        assert len(first) > 3_000_000, "首图内联"
        for i, h in enumerate((second, third), start=2):
            assert len(h) < 200_000, f"第 {i} 图不应再内联（复用 window.Plotly），实得 {len(h)} 字节"
            assert not re.search(r'<script[^>]+src="https://cdn\.plot\.ly', h), f"第 {i} 图不得外链 CDN"
            assert "Plotly.newPlot" in h, f"第 {i} 图仍须有绘图调用（由已加载的 window.Plotly 执行）"
        assert 'id="chart-3"' in third, "kwargs 应透传（div_id）"

    def test_reset_inline_state_restarts_inlining(self):
        """reset 后重新以首图语义内联（测试装置自洽性）。"""
        helper = _load_helper()
        helper.reset_inline_state()
        fig = go.Figure(data=[go.Scatter(x=[1], y=[1])])
        assert len(helper.fig_to_html(fig)) > 3_000_000
        assert len(helper.fig_to_html(fig)) < 200_000
        helper.reset_inline_state()
        assert len(helper.fig_to_html(fig)) > 3_000_000, "reset 后应重新内联"

    def test_report_generator_wiring_importable(self):
        """16 处调用点接入冒烟：scripts 包内解析 report_generator 并确认 helper 接线。"""
        for key in list(sys.modules.keys()):
            if key == "scripts" or key.startswith("scripts."):
                sys.modules.pop(key, None)
        scripts_dir = os.path.join(ROOT, "skills", "reports-engine", "scripts")
        init_py = os.path.join(scripts_dir, "__init__.py")
        spec = ilu.spec_from_file_location("scripts", init_py, submodule_search_locations=[scripts_dir])
        pkg = ilu.module_from_spec(spec)
        sys.modules["scripts"] = pkg
        try:
            spec.loader.exec_module(pkg)
            mod_spec = ilu.spec_from_file_location(
                "scripts.report_generator", os.path.join(scripts_dir, "report_generator.py")
            )
            mod = ilu.module_from_spec(mod_spec)
            sys.modules["scripts.report_generator"] = mod
            mod_spec.loader.exec_module(mod)
            # 接线断言：模块全局 fig_to_html 必须来自 helper（改走 helper 的证据）
            import inspect

            assert "fig_to_html" in vars(mod), "report_generator 未接入 fig_to_html"
            src = inspect.getsource(mod)
            assert 'include_plotlyjs="cdn"' not in src, "report_generator 仍有 CDN 调用残留"
            assert src.count("fig_to_html(fig)") == 8, (
                f"report_generator 应 8 处调用，实得 {src.count('fig_to_html(fig)')}"
            )
        finally:
            for key in list(sys.modules.keys()):
                if key == "scripts" or key.startswith("scripts."):
                    sys.modules.pop(key, None)

    def test_no_cdn_residue_in_active_sources(self):
        """5 个激活源文件 CDN 调用清零（源码级回归钉）。"""
        active = [
            "scripts/report_generator.py",
            "scripts/templates/attribution_report.py",
            "scripts/templates/portfolio_charts_p1p2.py",
            "scripts/templates/execution_charts_p1p2.py",
            "scripts/templates/portfolio_report.py",
        ]
        base = os.path.dirname(os.path.dirname(HELPER_PATH))  # reports-engine/（rel 已含 scripts/）
        total = 0
        for rel in active:
            with open(os.path.join(base, rel), encoding="utf-8") as f:
                src = f.read()
            assert 'include_plotlyjs="cdn"' not in src, f"{rel} 仍有 CDN 调用"
            total += src.count("fig_to_html(fig)")
        assert total == 16, f"激活文件 fig_to_html 调用应 16 处，实得 {total}"


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
