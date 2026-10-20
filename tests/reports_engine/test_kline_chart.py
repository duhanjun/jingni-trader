"""reports-engine L2 单元测试：charts.kline_chart.KlineChartGenerator。

覆盖（TradingView lightweight-charts 内联引擎，lightweight-charts@4.1.3）：
- generate_kline_html 返回自包含 HTML 字符串
- HTML 内嵌图表库（LightweightCharts + Apache-2.0 头），离线可渲染
- HTML 含 K线 candlestick + MA 均线 series 创建
- HTML 含 OHLCV 数据
- 空 / None 数据走「无数据」文案，不抛异常
- 零外链回归钉：产物不得引用公网 script/link（CDN 硬依赖清零）

双向回归（RED-LINE）：
- 正向：内嵌库存在（HTML 内联了真实的 lightweight-charts 库，含 Apache License 头）
- 反向：外链不存在（<script src= / <link href=https 一律禁止）
"""

from __future__ import annotations

import os
import re
import sys
import importlib.util as ilu
from unittest import mock

import pytest
import pandas as pd

from synthetic_data import make_synthetic_daily


ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
REPORTS_ENGINE_DIR = os.path.join(ROOT, "skills", "reports-engine")
VENDOR_LIB_PATH = os.path.join(
    REPORTS_ENGINE_DIR,
    "scripts",
    "charts",
    "vendor",
    "lightweight-charts.standalone.production.js",
)


def _load_kline_chart_module():
    """加载 reports-engine/scripts/charts/kline_chart.py 为独立模块。

    临时把 scripts 包指向 reports-engine/scripts，使历史 `from scripts.config import ...`
    能正确解析；加载完毕后恢复原 scripts 缓存。
    """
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
        target_path = os.path.join(REPORTS_ENGINE_DIR, "scripts", "charts", "kline_chart.py")
        spec = ilu.spec_from_file_location("_re_kline_chart", target_path)
        mod = ilu.module_from_spec(spec)
        sys.modules["_re_kline_chart"] = mod
        spec.loader.exec_module(mod)
        return mod
    finally:
        for key in list(sys.modules.keys()):
            if key == "scripts" or key.startswith("scripts."):
                sys.modules.pop(key, None)
        for k, v in saved.items():
            if v is not None:
                sys.modules[k] = v


@pytest.mark.skill_reports_engine
@pytest.mark.unit
class TestKlineChartGenerator:
    """KlineChartGenerator（TradingView 内联引擎）单元测试。"""

    @pytest.fixture
    def generator(self):
        mod = _load_kline_chart_module()
        return mod.KlineChartGenerator()

    @pytest.fixture
    def ohlcv_df(self):
        """单只股票的 OHLCV 数据。"""
        df = make_synthetic_daily(codes=["000001.SZ"], start="2024-01-01", end="2024-06-30")
        return df

    def test_generate_kline_html_returns_str(self, generator, ohlcv_df):
        """generate_kline_html 返回非空 HTML 字符串。"""
        html = generator.generate_kline_html(ohlcv_df)
        assert isinstance(html, str)
        assert html.strip()

    def test_html_has_candlestick_and_ma_series(self, generator, ohlcv_df):
        """HTML 内创建 candlestick 主图 + 均线 line series。"""
        html = generator.generate_kline_html(ohlcv_df, ma_periods=[5, 10, 20, 60])
        assert "addCandlestickSeries" in html
        assert "addLineSeries" in html
        # 工具栏展示股票名 + 当前价
        assert "PingFang SC" in html or "Microsoft YaHei" in html

    def test_html_embeds_ohlcv_data(self, generator, ohlcv_df):
        """HTML 内嵌 OHLCV 数据（time/open/close 字段）。"""
        html = generator.generate_kline_html(ohlcv_df)
        assert '"time"' in html
        assert '"open"' in html
        assert '"close"' in html
        # 指标切换标签栏存在（成交量/MACD/RSI/KDJ/BOLL/WR/CCI/OBV）
        for label in ("成交量", "MACD", "RSI", "KDJ", "BOLL", "WR", "CCI", "OBV"):
            assert label in html

    def test_empty_dataframe_returns_no_data_text(self, generator):
        """空 DataFrame 走无数据文案，不抛异常。"""
        html = generator.generate_kline_html(pd.DataFrame())
        assert "无数据" in html

    def test_none_dataframe_returns_no_data_text(self, generator):
        """None DataFrame 走无数据文案，不抛异常。"""
        html = generator.generate_kline_html(None)
        assert "无数据" in html

    def test_vendored_library_file_present(self):
        """回归锚点（正向）：随仓内嵌库文件必须存在且为真实发布版。"""
        assert os.path.exists(VENDOR_LIB_PATH), "vendor/lightweight-charts.standalone.production.js 缺失"
        size = os.path.getsize(VENDOR_LIB_PATH)
        assert size > 100_000, f"内嵌库体积异常（{size} 字节），疑似被截断"
        with open(VENDOR_LIB_PATH, encoding="utf-8") as _f:
            head = _f.read(400)
        assert "TradingView Lightweight Charts" in head
        assert "Apache License" in head


@pytest.mark.skill_reports_engine
@pytest.mark.unit
class TestKlineHtmlZeroExternalLink:
    """零外链红线回归（2026-10-17，REQ-2026-1015 续）：K线图 HTML 必须自包含、零外链。

    钉住对象：generate_kline_html 不得再引用公网 CDN 脚本（BUG-7 同族第 17 处，
    原 TradingView lightweight-charts 实现硬编码 unpkg 外链；F-1 临时改用 Plotly 内联，
    现恢复 TradingView 并把库随仓内联）。
    """

    @pytest.fixture
    def generator(self):
        mod = _load_kline_chart_module()
        return mod.KlineChartGenerator()

    @pytest.fixture
    def ohlcv_df(self):
        df = make_synthetic_daily(codes=["000001.SZ"], start="2024-01-01", end="2024-06-30")
        return df

    def test_html_has_no_external_script_src(self, generator, ohlcv_df):
        """产物不得含任何外链 script/link（CDN 硬依赖清零）。

        判据用「外链属性形态」而非域名黑名单——内联的 lightweight-charts 库源码
        内部自带 cdn / unpkg 等域名字面（其自身注释与配置），词面判据必然误报；
        真正的风险形态是 ``<script src=`` 与外链 ``<link href="https://``。
        """
        html = generator.generate_kline_html(ohlcv_df)
        assert isinstance(html, str) and html.strip()
        has_ext_script = bool(re.search(r"<script[^>]+src\s*=", html))
        has_ext_link = bool(re.search(r'<link[^>]+href\s*=\s*["\']https?://', html))
        assert not has_ext_script, "K线图 HTML 含外链 script（CDN 依赖回退）"
        assert not has_ext_link, "K线图 HTML 含外链样式表"

    def test_html_inlines_vendored_library(self, generator, ohlcv_df):
        """正向回归：内嵌库真实存在（LightweightCharts 全局 + Apache License 头）。"""
        html = generator.generate_kline_html(ohlcv_df)
        assert "LightweightCharts" in html, "未见图表库全局对象（库未内联）"
        assert "Apache License" in html, "未见内嵌库版权头（疑似空库/占位库）"
        assert "<script" in html, "未见内联 script（图表库未内联）"

    def test_empty_dataframe_degrades_gracefully(self, generator):
        """空数据走无数据文案，不抛异常（与旧实现契约一致）。"""
        html = generator.generate_kline_html(None)
        assert "无数据" in html


def _css_decl(css_text: str, prop: str) -> str | None:
    """从 cssText 声明串中取单个属性值（不存在返回 None）。"""
    for decl in css_text.split(";"):
        if ":" in decl:
            k, v = decl.split(":", 1)
            if k.strip() == prop:
                return v.strip()
    return None


@pytest.mark.skill_reports_engine
@pytest.mark.unit
class TestKlineChartAxisClearance:
    """日期轴净空回归（2026-10-17 Damon 截图反馈修复）。

    根因：TradingView timeScale 绘制在画布**最底行**，而相邻块与画布底边零净空
    相接——主图日期轴紧贴成交量 Tab 栏上沿、指标图日期轴紧贴卡片下边缘，日期行
    呈「被裁切/遮挡」观感。修法：两个图表包裹层各预留固定净空
    （AXIS_CLEARANCE_PX=10，padding-bottom 落在 border 内侧，卡片边框连续）。

    本组钉住可机械断言的形态，防回退：净空预留存在且 ≥8px、各块禁负 margin
    （负 margin 会让相邻块互相重叠遮挡日期轴）。
    """

    @pytest.fixture
    def html(self):
        mod = _load_kline_chart_module()
        df = make_synthetic_daily(codes=["000001.SZ"], start="2024-01-01", end="2024-06-30")
        return mod.KlineChartGenerator().generate_kline_html(df)

    def test_main_chart_reserves_axis_clearance(self, html):
        """主图包裹层必须为日期轴预留 ≥8px 净空（与成交量 Tab 栏之间）。"""
        m = re.search(r"klineWrapper\.style\.cssText = '([^']+)'", html)
        assert m, "未找到 klineWrapper cssText"
        pad = _css_decl(m.group(1), "padding-bottom")
        assert pad and pad.endswith("px"), f"klineWrapper 缺 padding-bottom 净空预留: {m.group(1)}"
        assert int(pad[:-2]) >= 8, f"主图日期轴净空不足 8px: {pad}"

    def test_indicator_chart_reserves_axis_clearance(self, html):
        """指标图包裹层必须为日期轴预留 ≥8px 净空（与卡片底边之间）。"""
        m = re.search(r"indicatorWrapper\.style\.cssText = '([^']+)'", html)
        assert m, "未找到 indicatorWrapper cssText"
        pad = _css_decl(m.group(1), "padding-bottom")
        assert pad and pad.endswith("px"), f"indicatorWrapper 缺 padding-bottom 净空预留: {m.group(1)}"
        assert int(pad[:-2]) >= 8, f"指标图日期轴净空不足 8px: {pad}"

    def test_no_negative_margin_overlap(self, html):
        """图表各块禁负 margin（负 margin 让相邻块互相重叠、遮挡日期轴）。"""
        for block in ("toolbar", "klineWrapper", "klineDiv", "tabBar", "indicatorWrapper", "indicatorDiv"):
            m = re.search(block + r"\.style\.cssText = '([^']+)'", html)
            assert m, f"未找到 {block} cssText"
            for decl in m.group(1).split(";"):
                if ":" not in decl:
                    continue
                k, v = decl.split(":", 1)
                if k.strip().startswith("margin") and v.strip().startswith("-"):
                    raise AssertionError(f"{block} 含负 margin（相邻块将重叠）: {decl.strip()}")


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
