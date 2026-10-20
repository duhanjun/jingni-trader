"""混合架构 LIVE 报告 + 报告门户单元测试（L2）。

覆盖混合架构核心模块：
- scripts/templates/live_polling_jsonp.py: JSONP 轮询脚本生成
- scripts/report_portal.py: manifest.json + index.html 门户页

验收标准：
- AC-H1: JSONP 轮询脚本生成合法 <script> 标签，正确引用 snapshot.js
- AC-H2: 门户页 HTML 纯静态可双击打开，正确渲染卡片
- AC-H3: manifest.json 增量更新（同类型覆盖，原子写入）
- AC-H4: LIVE 卡片通过 data-snapshot 属性标识新鲜度
- AC-H5: 跨目录相对路径正确转换
"""

from __future__ import annotations

import json
import os
import re
import sys
import importlib.util as ilu

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
REPORTS_ENGINE_DIR = os.path.join(ROOT, "skills", "reports-engine")
REPORTS_SCRIPTS = os.path.join(REPORTS_ENGINE_DIR, "scripts")


# ============================================================
# 模块加载工具
# ============================================================
def _load_jsonp_module():
    """加载 live_polling_jsonp 模块。"""
    for key in list(sys.modules.keys()):
        if key == "scripts" or key.startswith("scripts."):
            sys.modules.pop(key, None)

    # 先注册 scripts 包
    init_py = os.path.join(REPORTS_SCRIPTS, "__init__.py")
    spec = ilu.spec_from_file_location(
        "scripts",
        init_py,
        submodule_search_locations=[REPORTS_SCRIPTS],
    )
    pkg = ilu.module_from_spec(spec)
    sys.modules["scripts"] = pkg
    spec.loader.exec_module(pkg)

    # 加载 live_polling_jsonp
    spec = ilu.spec_from_file_location(
        "scripts.templates.live_polling_jsonp",
        os.path.join(REPORTS_SCRIPTS, "templates", "live_polling_jsonp.py"),
    )
    mod = ilu.module_from_spec(spec)
    sys.modules["scripts.templates.live_polling_jsonp"] = mod
    spec.loader.exec_module(mod)
    return mod


def _load_portal_module():
    """加载 report_portal 模块。

    注意：report_portal.py 顶部有 `from scripts.simulation_only_mark import ...`，
    因此加载前必须先把 scripts 包注册好（指向 reports-engine/scripts），
    否则单独运行本文件时报 ModuleNotFoundError。历史上本函数未做该初始化，
    只在全量跑（别的用例先注册过 scripts）时侥幸通过。
    """
    for key in list(sys.modules.keys()):
        if key == "scripts" or key.startswith("scripts."):
            sys.modules.pop(key, None)

    init_py = os.path.join(REPORTS_SCRIPTS, "__init__.py")
    spec = ilu.spec_from_file_location(
        "scripts",
        init_py,
        submodule_search_locations=[REPORTS_SCRIPTS],
    )
    pkg = ilu.module_from_spec(spec)
    sys.modules["scripts"] = pkg
    spec.loader.exec_module(pkg)

    spec = ilu.spec_from_file_location(
        "report_portal",
        os.path.join(REPORTS_SCRIPTS, "report_portal.py"),
    )
    mod = ilu.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ============================================================
# JSONP 轮询脚本生成测试
# ============================================================
@pytest.mark.skill_reports_engine
@pytest.mark.unit
class TestJsonpPollingScript:
    """AC-H1: JSONP 轮询脚本生成正确性。"""

    def test_polling_script_contains_script_tag(self):
        """生成的脚本必须是 <script> 标签包裹。"""
        mod = _load_jsonp_module()
        html = mod.build_jsonp_polling_script("snapshot.js", 3)
        assert "<script>" in html
        assert "</script>" in html

    def test_polling_script_references_snapshot_file(self):
        """脚本内必须引用指定的 snapshot 文件名。"""
        mod = _load_jsonp_module()
        html = mod.build_jsonp_polling_script("snapshot.js", 5)
        assert "snapshot.js" in html
        # 必须有时间戳防缓存
        assert "Date.now()" in html or "ts=" in html

    def test_polling_script_uses_window_global(self):
        """脚本必须从 window.__LIVE_SNAPSHOT 读取数据。"""
        mod = _load_jsonp_module()
        html = mod.build_jsonp_polling_script("snapshot.js", 3)
        assert "__LIVE_SNAPSHOT" in html

    def test_polling_interval_embedded(self):
        """轮询间隔（秒）应嵌入到脚本中。"""
        mod = _load_jsonp_module()
        html = mod.build_jsonp_polling_script("snapshot.js", 7)
        # POLL_INTERVAL = 7（秒），setInterval(poll, POLL_INTERVAL * 1000)
        assert "POLL_INTERVAL = 7" in html
        assert "POLL_INTERVAL * 1000" in html

    def test_custom_snapshot_filename(self):
        """自定义 snapshot 文件名应正确传递。"""
        mod = _load_jsonp_module()
        html = mod.build_jsonp_polling_script("live/snapshot.js", 3)
        assert "live/snapshot.js" in html

    def test_no_external_http_dependency(self):
        """JSONP 脚本不应依赖 fetch/XMLHttpRequest（绕过 CORS）。"""
        mod = _load_jsonp_module()
        html = mod.build_jsonp_polling_script("snapshot.js", 3)
        # 不应使用 fetch API（file:// 协议下会触发 CORS）
        assert "fetch(" not in html
        assert "XMLHttpRequest" not in html


@pytest.mark.skill_reports_engine
@pytest.mark.unit
class TestJsonpLiveStatusBar:
    """AC-H1: LIVE 状态条 HTML 生成。"""

    def test_status_bar_contains_lamp(self):
        """状态条必须包含状态指示灯元素。"""
        mod = _load_jsonp_module()
        html = mod.build_jsonp_live_status_html(
            snapshot_file="snapshot.js",
            poll_interval=3,
            mode="live",
            backend="xtquant",
        )
        assert "status-lamp" in html
        assert "status-bar" in html

    def test_status_bar_shows_backend(self):
        """状态条应显示后端名称。"""
        mod = _load_jsonp_module()
        html = mod.build_jsonp_live_status_html(
            snapshot_file="snapshot.js",
            poll_interval=3,
            mode="live",
            backend="xtquant",
        )
        assert "xtquant" in html

    def test_status_bar_contains_sync_button(self):
        """状态条应包含手动同步按钮。"""
        mod = _load_jsonp_module()
        html = mod.build_jsonp_live_status_html(
            snapshot_file="snapshot.js",
            poll_interval=3,
            mode="live",
            backend="xtquant",
        )
        assert "sync-btn" in html

    def test_status_bar_includes_polling_script(self):
        """状态条 HTML 应内嵌 JSONP 轮询脚本。"""
        mod = _load_jsonp_module()
        html = mod.build_jsonp_live_status_html(
            snapshot_file="snapshot.js",
            poll_interval=3,
            mode="live",
            backend="xtquant",
        )
        # 必须包含轮询逻辑
        assert "__LIVE_SNAPSHOT" in html
        assert "setInterval" in html


# ============================================================
# 报告门户 manifest.json 测试
# ============================================================
@pytest.mark.skill_reports_engine
@pytest.mark.unit
class TestManifestUpsert:
    """AC-H3: manifest.json 增量更新。"""

    def test_upsert_creates_manifest_if_missing(self, tmp_path):
        """manifest.json 不存在时应创建。"""
        mod = _load_portal_module()
        report_dir = str(tmp_path)
        mod.upsert_report(
            report_dir=report_dir,
            report_type="technical_report",
            file_path="technical_report.html",
            title="测试报告",
            task_id="20260805_001",
        )
        manifest_path = os.path.join(report_dir, "manifest.json")
        assert os.path.exists(manifest_path)
        with open(manifest_path, encoding="utf-8") as f:
            manifest = json.load(f)
        assert manifest["task_id"] == "20260805_001"
        assert len(manifest["reports"]) == 1
        assert manifest["reports"][0]["type"] == "technical_report"
        assert manifest["reports"][0]["title"] == "测试报告"

    def test_upsert_same_type_overwrites(self, tmp_path):
        """同类型报告应覆盖，不重复。"""
        mod = _load_portal_module()
        report_dir = str(tmp_path)
        mod.upsert_report(
            report_dir=report_dir,
            report_type="execution_live",
            file_path="live/execution_live.html",
            title="旧报告",
        )
        mod.upsert_report(
            report_dir=report_dir,
            report_type="execution_live",
            file_path="live/execution_live.html",
            title="新报告",
        )
        with open(os.path.join(report_dir, "manifest.json"), encoding="utf-8") as f:
            manifest = json.load(f)
        # 仅 1 条记录
        assert len(manifest["reports"]) == 1
        assert manifest["reports"][0]["title"] == "新报告"

    def test_upsert_different_types_coexist(self, tmp_path):
        """不同类型报告应共存。"""
        mod = _load_portal_module()
        report_dir = str(tmp_path)
        mod.upsert_report(
            report_dir=report_dir,
            report_type="technical_report",
            file_path="technical_report.html",
        )
        mod.upsert_report(
            report_dir=report_dir,
            report_type="execution_live",
            file_path="live/execution_live.html",
            live=True,
        )
        with open(os.path.join(report_dir, "manifest.json"), encoding="utf-8") as f:
            manifest = json.load(f)
        assert len(manifest["reports"]) == 2

    def test_upsert_converts_absolute_path_to_relative(self, tmp_path):
        """绝对路径应转换为相对路径存储。"""
        mod = _load_portal_module()
        report_dir = str(tmp_path)
        abs_path = os.path.join(report_dir, "live", "execution_live.html")
        mod.upsert_report(
            report_dir=report_dir,
            report_type="execution_live",
            file_path=abs_path,
        )
        with open(os.path.join(report_dir, "manifest.json"), encoding="utf-8") as f:
            manifest = json.load(f)
        # 应存为相对路径
        assert manifest["reports"][0]["file"] == "live/execution_live.html"

    def test_upsert_preserves_live_metadata(self, tmp_path):
        """LIVE 标志和附加字段应保留。"""
        mod = _load_portal_module()
        report_dir = str(tmp_path)
        mod.upsert_report(
            report_dir=report_dir,
            report_type="execution_live",
            file_path="live/execution_live.html",
            live=True,
            backend="xtquant",
            snapshot_file="live/snapshot.js",
        )
        with open(os.path.join(report_dir, "manifest.json"), encoding="utf-8") as f:
            manifest = json.load(f)
        rec = manifest["reports"][0]
        assert rec["live"] is True
        assert rec["backend"] == "xtquant"
        assert rec["snapshot_file"] == "live/snapshot.js"

    def test_upsert_atomic_write(self, tmp_path):
        """写入应通过 .tmp 中转（不应残留 .tmp 文件）。"""
        mod = _load_portal_module()
        report_dir = str(tmp_path)
        mod.upsert_report(
            report_dir=report_dir,
            report_type="technical_report",
            file_path="technical_report.html",
        )
        # 不应残留 .tmp 文件
        assert not os.path.exists(os.path.join(report_dir, "manifest.json.tmp"))


# ============================================================
# 报告门户 index.html 生成测试
# ============================================================
@pytest.mark.skill_reports_engine
@pytest.mark.unit
class TestPortalHtmlGeneration:
    """AC-H2/AC-H4: 门户页 HTML 生成。"""

    def test_generate_portal_creates_index_html(self, tmp_path):
        """generate_portal 应生成 index.html。"""
        mod = _load_portal_module()
        report_dir = str(tmp_path)
        mod.upsert_report(
            report_dir=report_dir,
            report_type="technical_report",
            file_path="technical_report.html",
            title="测试报告",
        )
        index_path = mod.generate_portal(report_dir)
        assert os.path.exists(index_path)
        assert index_path.endswith("index.html")

    def test_portal_html_is_static_no_external_deps(self, tmp_path):
        """门户页应是纯静态 HTML，无外部 CDN/JS 依赖。"""
        mod = _load_portal_module()
        report_dir = str(tmp_path)
        mod.upsert_report(
            report_dir=report_dir,
            report_type="technical_report",
            file_path="technical_report.html",
        )
        mod.generate_portal(report_dir)
        with open(os.path.join(report_dir, "index.html"), encoding="utf-8") as f:
            html = f.read()
        # 不应引用外部 CDN
        assert "cdn.jsdelivr.net" not in html
        assert "unpkg.com" not in html
        assert "cdnjs.cloudflare.com" not in html

    def test_portal_renders_nav_btn_for_each_report(self, tmp_path):
        """每个报告应渲染为一个导航按钮。"""
        mod = _load_portal_module()
        report_dir = str(tmp_path)
        mod.upsert_report(report_dir, "portfolio", "portfolio_report.html", title="A")
        mod.upsert_report(
            report_dir, "execution_live", "live/execution_live.html", title="B", live=True, backend="xtquant"
        )
        mod.generate_portal(report_dir)
        with open(os.path.join(report_dir, "index.html"), encoding="utf-8") as f:
            html = f.read()
        # 2 个导航按钮
        assert html.count('class="nav-btn') == 2
        assert "A" in html
        assert "B" in html

    def test_portal_has_iframe_for_inline_display(self, tmp_path):
        """门户页应包含 iframe，用于当前页面切换报告内容。"""
        mod = _load_portal_module()
        report_dir = str(tmp_path)
        mod.upsert_report(report_dir, "portfolio", "portfolio_report.html", title="测试")
        mod.generate_portal(report_dir)
        with open(os.path.join(report_dir, "index.html"), encoding="utf-8") as f:
            html = f.read()
        # 必须有 iframe，且默认 src 指向第一份报告
        assert '<iframe id="report-frame"' in html
        assert 'src="portfolio_report.html"' in html

    def test_portal_nav_btn_has_data_src(self, tmp_path):
        """导航按钮应有 data-src 属性指向报告文件。"""
        mod = _load_portal_module()
        report_dir = str(tmp_path)
        mod.upsert_report(report_dir, "portfolio", "portfolio_report.html", title="测试")
        mod.generate_portal(report_dir)
        with open(os.path.join(report_dir, "index.html"), encoding="utf-8") as f:
            html = f.read()
        # 按钮通过 data-src 携带报告路径
        assert re.search(r'data-src="portfolio_report\.html"', html)

    def test_portal_has_switch_report_function(self, tmp_path):
        """门户页应内嵌 switchReport 切换函数。"""
        mod = _load_portal_module()
        report_dir = str(tmp_path)
        mod.upsert_report(report_dir, "portfolio", "portfolio_report.html")
        mod.generate_portal(report_dir)
        with open(os.path.join(report_dir, "index.html"), encoding="utf-8") as f:
            html = f.read()
        assert "function switchReport" in html

    def test_portal_first_btn_active_by_default(self, tmp_path):
        """第一个导航按钮应默认 active 高亮。"""
        mod = _load_portal_module()
        report_dir = str(tmp_path)
        mod.upsert_report(report_dir, "portfolio", "a.html", title="A")
        mod.upsert_report(report_dir, "attribution", "b.html", title="B")
        mod.generate_portal(report_dir)
        with open(os.path.join(report_dir, "index.html"), encoding="utf-8") as f:
            html = f.read()
        # 仅 1 个 active 按钮
        assert html.count("nav-btn active") == 1

    def test_live_nav_btn_has_data_snapshot_attribute(self, tmp_path):
        """LIVE 导航按钮应包含 data-snapshot 属性供新鲜度检测。"""
        mod = _load_portal_module()
        report_dir = str(tmp_path)
        mod.upsert_report(
            report_dir=report_dir,
            report_type="execution_live",
            file_path="live/execution_live.html",
            live=True,
            snapshot_file="live/snapshot.js",
        )
        mod.generate_portal(report_dir)
        with open(os.path.join(report_dir, "index.html"), encoding="utf-8") as f:
            html = f.read()
        # 必须有 data-snapshot 属性
        assert "data-snapshot" in html
        assert "live/snapshot.js" in html

    def test_portal_includes_freshness_detection_script(self, tmp_path):
        """门户页应内嵌 LIVE 新鲜度检测脚本。"""
        mod = _load_portal_module()
        report_dir = str(tmp_path)
        mod.upsert_report(
            report_dir=report_dir,
            report_type="execution_live",
            file_path="live/execution_live.html",
            live=True,
            snapshot_file="live/snapshot.js",
        )
        mod.generate_portal(report_dir)
        with open(os.path.join(report_dir, "index.html"), encoding="utf-8") as f:
            html = f.read()
        # 应有 setInterval 周期检测
        assert "setInterval" in html
        assert "checkFreshness" in html

    def test_portal_atomic_write(self, tmp_path):
        """门户页写入应原子（无 .tmp 残留）。"""
        mod = _load_portal_module()
        report_dir = str(tmp_path)
        mod.upsert_report(report_dir, "technical_report", "technical_report.html")
        mod.generate_portal(report_dir)
        assert not os.path.exists(os.path.join(report_dir, "index.html.tmp"))

    def test_portal_empty_manifest_renders_placeholder(self, tmp_path):
        """无报告时应渲染空状态提示。"""
        mod = _load_portal_module()
        report_dir = str(tmp_path)
        # 直接生成门户页（manifest 为空）
        mod.generate_portal(report_dir)
        with open(os.path.join(report_dir, "index.html"), encoding="utf-8") as f:
            html = f.read()
        assert "暂无报告" in html

    def test_portal_no_anchor_links_to_report_files(self, tmp_path):
        """门户页不应使用 <a> 标签跳转，改用 iframe 内嵌切换。"""
        mod = _load_portal_module()
        report_dir = str(tmp_path)
        mod.upsert_report(
            report_dir=report_dir,
            report_type="portfolio",
            file_path="portfolio_report.html",
        )
        mod.generate_portal(report_dir)
        with open(os.path.join(report_dir, "index.html"), encoding="utf-8") as f:
            html = f.read()
        # 不应有 <a href="..."> 跳转链接（改为 button + iframe）
        assert not re.search(r'<a[^>]*href="portfolio_report\.html"', html)


# ============================================================
# 报告类型配置测试
# ============================================================
@pytest.mark.skill_reports_engine
@pytest.mark.unit
class TestReportTypeConfig:
    """报告类型显示配置正确性。"""

    def test_all_required_types_have_config(self):
        """所有报告类型都应有显示配置。"""
        mod = _load_portal_module()
        required = {
            "technical_report",
            "fundamental_report",
            "portfolio",
            "execution",
            "execution_live",
            "attribution",
            "backtest",
        }
        assert required.issubset(set(mod.REPORT_TYPE_CONFIG.keys()))
        # 旧合并版个股分析类型已被技术/基本面报告取代，不应再存在
        assert "stock_analysis" not in mod.REPORT_TYPE_CONFIG

    def test_config_has_label_and_icon(self):
        """配置应包含 label 和 icon 字段。"""
        mod = _load_portal_module()
        for rtype, cfg in mod.REPORT_TYPE_CONFIG.items():
            assert "label" in cfg, f"{rtype} 缺少 label"
            assert "icon" in cfg, f"{rtype} 缺少 icon"
            assert "default_title" in cfg, f"{rtype} 缺少 default_title"

    def test_execution_label_is_trading_monitor(self):
        """execution 类型的 label 应为「交易监控」。"""
        mod = _load_portal_module()
        assert mod.REPORT_TYPE_CONFIG["execution"]["label"] == "交易监控"


# ============================================================
# 门户页过滤与排序测试
# ============================================================
@pytest.mark.skill_reports_engine
@pytest.mark.unit
class TestPortalFilterAndOrder:
    """门户页仅显示交易监控/组合优化/绩效归因，按指定顺序排序。"""

    def test_portal_excludes_stock_analysis(self, tmp_path):
        """个股分析报告不应出现在门户页。"""
        mod = _load_portal_module()
        report_dir = str(tmp_path)
        mod.upsert_report(report_dir, "technical_report", "technical_report.html", title="技术面")
        mod.upsert_report(report_dir, "execution_live", "live/execution_live.html", title="交易监控")
        mod.generate_portal(report_dir)
        with open(os.path.join(report_dir, "index.html"), encoding="utf-8") as f:
            html = f.read()
        # 个股分析不显示
        assert "技术面" not in html
        # 交易监控（LIVE）显示
        assert "交易监控" in html

    def test_portal_excludes_backtest(self, tmp_path):
        """回测报告不应出现在门户页。"""
        mod = _load_portal_module()
        report_dir = str(tmp_path)
        mod.upsert_report(report_dir, "backtest", "report.html", title="回测绩效")
        mod.upsert_report(report_dir, "portfolio", "portfolio_report.html", title="组合优化")
        mod.generate_portal(report_dir)
        with open(os.path.join(report_dir, "index.html"), encoding="utf-8") as f:
            html = f.read()
        assert "回测绩效" not in html
        assert "组合优化" in html

    def test_portal_order_execution_portfolio_attribution(self, tmp_path):
        """导航栏顺序应为：交易监控 → 组合优化 → 绩效归因。"""
        mod = _load_portal_module()
        report_dir = str(tmp_path)
        # 故意乱序注册
        mod.upsert_report(report_dir, "attribution", "a.html", title="绩效归因报告")
        mod.upsert_report(report_dir, "execution_live", "e.html", title="交易监控报告")
        mod.upsert_report(report_dir, "portfolio", "p.html", title="组合优化报告")
        mod.generate_portal(report_dir)
        with open(os.path.join(report_dir, "index.html"), encoding="utf-8") as f:
            html = f.read()
        # 验证顺序：交易监控 在 组合优化 之前，组合优化 在 绩效归因 之前
        pos_exec = html.find("交易监控报告")
        pos_port = html.find("组合优化报告")
        pos_attr = html.find("绩效归因报告")
        assert pos_exec < pos_port < pos_attr, "导航栏顺序应为 交易监控→组合优化→绩效归因"

    def test_portal_only_specified_types_displayed(self, tmp_path):
        """门户页应仅显示指定类型（交易监控/组合优化/绩效归因），排除个股分析和回测。"""
        mod = _load_portal_module()
        report_dir = str(tmp_path)
        # 注册 7 种类型
        mod.upsert_report(report_dir, "technical_report", "t.html", title="技术面")
        mod.upsert_report(report_dir, "fundamental_report", "f.html", title="基本面")
        mod.upsert_report(report_dir, "backtest", "b.html", title="回测")
        mod.upsert_report(report_dir, "execution", "e.html", title="交易监控")
        mod.upsert_report(report_dir, "execution_live", "el.html", title="交易监控报告")
        mod.upsert_report(report_dir, "portfolio", "p.html", title="组合优化")
        mod.upsert_report(report_dir, "attribution", "a.html", title="归因")
        mod.generate_portal(report_dir)
        with open(os.path.join(report_dir, "index.html"), encoding="utf-8") as f:
            html = f.read()
        # 仅 3 个导航按钮（execution_live + portfolio + attribution），静态 execution 已不进门户
        assert html.count('class="nav-btn') == 3
        # 个股分析、回测、静态 execution 均不显示
        assert "技术面" not in html
        assert "基本面" not in html
        assert "回测" not in html


# ============================================================
# W3 REVISE：门户 HTML 必须**消费** metadata.skipped
# ============================================================
@pytest.mark.skill_reports_engine
@pytest.mark.unit
class TestPortalConsumesSkipped:
    """skip 不能只写 manifest——index.html 必须让用户**看得见**。

    缺陷现场（Turing 终审 REVISE 必改 1）：
        `mark_report_skipped` 只把标记写进 manifest.json，而 `build_portal_html`
        **零消费**。于是归因报告被跳过时，index.html 照常把**上一轮**那份完整的
        「绩效归因报告」塞进 iframe，标题正常、无任何提示。用户每天 15:00 打开门户
        看到的仍是旧数，并误读为"本轮刷新成功了"——P0 的**用户可见症状**在此前
        并未闭环（闭环的只是数据侧不再产出错数）。

    故本类锁定两处可见性（缺一都算没修）：
        ① 导航按钮角标「⏸ 本轮跳过（无新数据）」+ 删除线 + title 提示；
        ② 正文顶部横幅（iframe 里是上一轮产物，角标在导航栏上、与正文不同区）。
    并反向锁定：未跳过的报告**不得**被误标（防一刀切把整个门户标成跳过）。
    """

    @staticmethod
    def _build(tmp_path, skipped: bool):
        """先造一份归因报告记录，再按 skipped 决定是否标记，最后生成门户页。"""
        mod = _load_portal_module()
        report_dir = str(tmp_path)
        mod.upsert_report(report_dir, "attribution", "a.html", title="绩效归因报告")
        if skipped:
            # 走与生产同一入口（reports-engine 的 _mark_report_skipped_in_portal）
            mod.mark_report_skipped(
                report_dir,
                "attribution",
                reason="NO_FILL_IN_WINDOW",
                message="本轮无成交记录可归因",
            )
        mod.generate_portal(report_dir)
        with open(os.path.join(report_dir, "index.html"), encoding="utf-8") as f:
            return mod, f.read()

    def test_skipped_report_shows_badge_and_banner(self, tmp_path):
        """预置 skipped 记录 → index.html 必须含跳过角标与正文横幅。

        W7 断言翻转（**触发条款 S1**：w7-semantics.md §4 表格第 4 条「角标文案
        二值化」）：真 skip 的角标文案由「⏸ 本轮跳过（无新数据）」改为
        「⏸ 跳过（窗口内无成交）」。

        为什么要改：新口径下「出了报告但本轮无新增」是**常态**（账户确实没变），
        若沿用「本轮跳过（无新数据）」这句**把"跳过"与"无新数据"绑定**的文案，
        用户会把"本轮没有新成交"误读成"没出报告"——**P0 的复发形态**。
        二值化后：「⏸ 跳过（窗口内无成交）」= 真 skip（零产物）；
        「本轮无新成交」= 出报告但本轮 0 笔（中性，非跳过态）。

        角标 / 横幅 / 按钮 class / 删除线的**机制断言全部原样保留**，只换文案。
        """
        _mod, html = self._build(tmp_path, skipped=True)

        # ① 导航按钮角标（用户可感知的文案，逐字锁定）
        assert "⏸ 跳过（窗口内无成交）" in html, "跳过报告未在导航栏标注（P0 用户可见症状未闭环）"
        # 反向：旧角标不得再出现（防两代文案并存导致用户口径分叉）
        assert '<span class="skip-badge">⏸ 本轮跳过（无新数据）</span>' not in html, (
            "导航栏角标仍在用旧文案「⏸ 本轮跳过（无新数据）」（§4 表格第 4 条）"
        )
        # 跳过态必须落到按钮 class（样式/选中态才能区分）。
        # 用 `"nav-btn skipped` 而非 `class="nav-btn skipped"` 匹配：首按钮还带
        # ` active`，写在 class 末尾，按带引号的完整串匹配会假红。
        assert '"nav-btn skipped' in html, "跳过态未落到按钮 class（样式/选中态无法区分）"
        # ② 正文顶部横幅：说清 iframe 里是上一轮产物
        # 判渲染出的**元素** `class="skip-banner"`，不判类名本身——CSS 里恒有
        # `.skip-banner { ... }` 规则，按类名判 100% 命中（假绿）。
        assert 'class="skip-banner"' in html
        # G2（§4 表格第 4 条）：横幅文案随角标一并改为「跳过（窗口内无成交）」，
        # 且不再断言「本轮无成交」——skip 亦可由 degraded=True 触发，措辞须与事实相符。
        assert "跳过（窗口内无成交）：绩效归因报告" in html
        assert "本轮跳过（无新数据）" not in html, "跳过横幅仍在用旧文案（§4 表格第 4 条）"
        assert "不代表本轮绩效" in html, "未声明所见产物不代表本轮绩效"
        # ③ 旧报告仍在（跳过是零产物，不是把旧报告删掉）
        assert 'data-src="a.html"' in html

    def test_not_skipped_report_has_no_skip_marks(self, tmp_path):
        """反向守卫：正常报告不得被顺带标成跳过（防一刀切）。"""
        _mod, html = self._build(tmp_path, skipped=False)

        assert "跳过（窗口内无成交）" not in html, "正常报告被误标为跳过"
        assert '"nav-btn skipped' not in html
        assert 'class="skip-banner"' not in html
        # 报告本身仍在
        assert 'data-src="a.html"' in html
        assert "绩效归因报告" in html

    def test_skipped_mark_survives_regeneration(self, tmp_path):
        """幂等：重复标记 + 重复生成门户，标记不叠加、不丢失（每日定时刷新路径）。"""
        mod = _load_portal_module()
        report_dir = str(tmp_path)
        mod.upsert_report(report_dir, "attribution", "a.html", title="绩效归因报告")
        for _ in range(3):  # 模拟连续 3 天刷新都无成交
            mod.mark_report_skipped(report_dir, "attribution", reason="NO_FILL_IN_WINDOW")
            mod.generate_portal(report_dir)
        with open(os.path.join(report_dir, "index.html"), encoding="utf-8") as f:
            html = f.read()
        # 标记在，但按钮不重复（去重键是 type+file）
        assert html.count('"nav-btn skipped') == 1
        assert html.count('class="skip-banner"') == 1
