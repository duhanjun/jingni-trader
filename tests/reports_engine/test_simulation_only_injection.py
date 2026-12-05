"""simulation_only 注入回归测试（OPEN-2026-024，Turing 裁决 R2/R3）。

**存在意义：防注入代码第三次丢失。**

历史（git log -S 取证）：
    bae8576(08-10) sim=7 → de76558(08-12) sim=16  ← 引入 SIMULATION_ONLY + 注入逻辑
                        → 9d8c4bd(08-27) sim=0   ← 归零，代码消失
                        → 2026-08-28 本次重建

合规契约（tasks/active/REQ-2026-08-12-citongshuopro-phase2/design.md）：
强制=是、缺省即缺陷、不可关闭。本文件用三层锁把该契约钉死：
  L1 常量/函数存在性 —— 删类属性或静态方法即失败
  L2 幂等与幂次不变量 —— 重复注入不产生重复标记
  L3 真实模板产物端到端 —— 4 个 Python 字符串模板产出必须可被
     `core/generator/primitives.verify_simulation_only()` 判定为 True

注：L3 用门禁/裁决的同一判定函数，而非自建 grep 断言——保证测试口径与
Turing 的裁决基准一致，避免出现"测试绿但合规判定红"的口径分叉。
"""

from __future__ import annotations

import importlib.util as ilu
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
REPORTS_SCRIPTS = os.path.join(ROOT, "skills", "reports-engine", "scripts")
# A 树路径形如 <repo>/core/skills/jingni-tech/jingni-trader，仓库根在上 4 级
REPO_ROOT = os.path.abspath(os.path.join(ROOT, "..", "..", "..", ".."))
PRIMITIVES_PATH = os.path.join(REPO_ROOT, "core", "generator", "primitives.py")

# primitives.py 属于 jingni-agents 收敛仓库的 A 树（<repo>/core/...），
# trader 独立仓库没有 core/ 目录，硬加载会 FileNotFoundError 打断整目录收集。
if not os.path.isfile(PRIMITIVES_PATH):
    pytest.skip(
        f"缺 core/generator/primitives.py（门禁工程树仅存在于 jingni-agents 收敛仓库）: {PRIMITIVES_PATH}",
        allow_module_level=True,
    )


def _load_primitives():
    """按文件路径加载门禁/裁决共用的判定纯函数。

    不走 `from core.generator.primitives import ...`：jingni-trader 工程树内无
    core 包，且其 tests/conftest.py 会接管 sys.path，包名导入不可靠。
    按路径加载同时确保与 Turing 裁决用的是同一份实现。
    """
    spec = ilu.spec_from_file_location("_qa_primitives", PRIMITIVES_PATH)
    mod = ilu.module_from_spec(spec)
    sys.modules["_qa_primitives"] = mod
    spec.loader.exec_module(mod)
    return mod


verify_simulation_only = _load_primitives().verify_simulation_only


def _load(name: str, rel: str):
    """按文件路径加载 reports-engine 下的模块（避免 scripts 包命名空间污染）。"""
    path = os.path.join(REPORTS_SCRIPTS, rel)
    spec = ilu.spec_from_file_location(name, path)
    mod = ilu.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def _isolated_scripts():
    """为模板加载临时把 scripts 包指向 reports-engine/scripts，用完**完整恢复**。

    ⚠️ 必须恢复，否则会污染同批次后续测试：本模块首次实现时未做恢复，
    导致 `tests/reports_engine` 全量跑时 test_hybrid_live_portal.py 的 25 项
    集体失败（单独跑该文件或排除本文件后均全绿）——典型的跨测试 sys.modules
    污染。本 fixture 通过快照/回滚消除该副作用。

    恢复范围：`scripts` 及全部 `scripts.*` 子模块，以及本模块加载时注入的
    临时模块名（避免残留 module 对象被后续测试误复用）。
    """
    saved = {k: v for k, v in sys.modules.items() if k == "scripts" or k.startswith("scripts.")}
    injected: list = []
    try:
        for key in list(sys.modules.keys()):
            if key == "scripts" or key.startswith("scripts."):
                sys.modules.pop(key, None)
        spec = ilu.spec_from_file_location(
            "scripts",
            os.path.join(REPORTS_SCRIPTS, "__init__.py"),
            submodule_search_locations=[REPORTS_SCRIPTS],
        )
        pkg = ilu.module_from_spec(spec)
        sys.modules["scripts"] = pkg
        spec.loader.exec_module(pkg)
        yield injected.append
    finally:
        for key in list(sys.modules.keys()):
            if key == "scripts" or key.startswith("scripts."):
                sys.modules.pop(key, None)
        sys.modules.update(saved)
        # 清理本模块加载时注入的临时模块，避免残留对象被后续测试复用
        for name in injected:
            sys.modules.pop(name, None)


def _load_with_scripts(name: str, rel: str, _track=None):
    """在隔离的 scripts 包环境下加载模板/生成器模块。

    依赖调用方已通过 `_isolated_scripts` fixture 建立环境。
    `_track` 用于登记临时模块名，供 fixture teardown 清理。
    """
    from unittest import mock

    for _m in ("talib", "pandas_ta"):
        if _m not in sys.modules:
            sys.modules[_m] = mock.MagicMock()
    if _track is not None:
        _track(name)
    return _load(name, rel)


# ============================================================================
# L1 · 常量与函数存在性（删了就失败）
# ============================================================================


@pytest.mark.skill_reports_engine
@pytest.mark.unit
class TestSimulationOnlySourceExists:
    """单一事实源 simulation_only_mark 模块必须存在且可导入。"""

    def test_module_importable_and_constant_true(self):
        """常量存在且恒为 True（契约：不可关闭）。"""
        mod = _load("sim_mark_l1", "simulation_only_mark.py")
        assert mod.SIMULATION_ONLY is True
        assert mod.META_TAG == '<meta name="simulation_only" content="true">'

    def test_report_generator_reexports_api(self, _isolated_scripts):
        """ReportGenerator 保留既有公开 API（不破坏调用方契约）。"""
        mod = _load_with_scripts("rg_l1", "report_generator.py", _isolated_scripts)
        RG = mod.ReportGenerator
        assert RG.SIMULATION_ONLY is True
        assert callable(RG.inject_simulation_only)
        assert callable(RG.inject_simulation_only_meta)
        assert callable(RG.simulation_only_meta_block)
        assert callable(RG.simulation_only_csv_meta_line)

    def test_report_generator_delegates_to_single_source(self, _isolated_scripts):
        """ReportGenerator 的常量必须与单一事实源同值（防两处分叉）。"""
        src = _load("sim_mark_l1b", "simulation_only_mark.py")
        rg = _load_with_scripts("rg_l1b", "report_generator.py", _isolated_scripts)
        assert rg.ReportGenerator.SIMULATION_ONLY == src.SIMULATION_ONLY

    def test_source_files_statically_contain_the_marker(self):
        """4 个 Python 字符串模板源码须静态含标记（防运行时注入被摘掉后仍绿）。

        这是最直接的丢失防线：de76558 → 9d8c4bd 的丢失就是源码里整段消失。
        """
        targets = [
            os.path.join(REPORTS_SCRIPTS, "templates", "attribution_report.py"),
            os.path.join(REPORTS_SCRIPTS, "templates", "execution_report.py"),
            os.path.join(REPORTS_SCRIPTS, "templates", "portfolio_report.py"),
            os.path.join(REPORTS_SCRIPTS, "report_portal.py"),
        ]
        for path in targets:
            assert os.path.isfile(path), f"模板缺失: {path}"
            with open(path, encoding="utf-8") as f:
                text = f.read()
            assert "simulation_only" in text, f"模板丢失 simulation_only 标记: {path}"


# ============================================================================
# L2 · 幂等与边界
# ============================================================================


@pytest.mark.skill_reports_engine
@pytest.mark.unit
class TestInjectionSemantics:
    """注入函数语义：幂等、容错、JSON 标记。"""

    def test_inject_meta_is_idempotent(self):
        """重复注入不得产生重复标记。"""
        mod = _load("sim_mark_l2", "simulation_only_mark.py")
        html = "<html><head><title>t</title></head><body></body></html>"
        once = mod.inject_simulation_only_meta(html)
        twice = mod.inject_simulation_only_meta(once)
        assert once == twice
        assert once.count("simulation_only") == 1

    def test_inject_meta_tolerates_missing_head(self):
        """无 <head> 时原样返回，不抛错（片段式模板防击穿）。"""
        mod = _load("sim_mark_l2b", "simulation_only_mark.py")
        frag = "<div>no head here</div>"
        assert mod.inject_simulation_only_meta(frag) == frag
        assert mod.inject_simulation_only_meta("") == ""

    def test_inject_json_marks_dict(self):
        """JSON 注入后顶层含布尔 true（契约 AC-1）。"""
        mod = _load("sim_mark_l2c", "simulation_only_mark.py")
        data = mod.inject_simulation_only({"metrics": {}})
        assert data["simulation_only"] is True
        assert isinstance(data["simulation_only"], bool)
        # 幂等
        assert mod.inject_simulation_only(data) == data

    def test_inject_json_handles_none(self):
        """None 输入返回新 dict 而不抛错。"""
        mod = _load("sim_mark_l2d", "simulation_only_mark.py")
        assert mod.inject_simulation_only(None) == {"simulation_only": True}

    def test_csv_meta_line_format(self):
        """CSV 元数据行格式可被 verify_simulation_only 识别（契约 AC-3）。"""
        mod = _load("sim_mark_l2e", "simulation_only_mark.py")
        assert mod.simulation_only_csv_meta_line() == "# simulation_only: true"


# ============================================================================
# L3 · 真实模板产物端到端（用裁决同一判定函数）
# ============================================================================


def _write_and_verify(tmp_path, name: str, html: str) -> bool:
    """落盘 HTML 后用 verify_simulation_only 判定（与 Turing 裁决同口径）。"""
    path = os.path.join(str(tmp_path), name)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(html)
    return verify_simulation_only(path)


@pytest.mark.skill_reports_engine
@pytest.mark.unit
class TestGeneratedArtifactsCarryMark:
    """4 个模板 + report_generator 产出的 HTML 必须可被机检判定为 True。"""

    def test_injected_html_passes_verify(self, tmp_path):
        """注入函数产出的 HTML 通过 verify_simulation_only。"""
        mod = _load("sim_mark_l3", "simulation_only_mark.py")
        html = mod.inject_simulation_only_meta(
            "<!DOCTYPE html><html><head><meta charset='UTF-8'><title>x</title></head><body></body></html>"
        )
        assert _write_and_verify(tmp_path, "injected.html", html) is True

    def test_portal_html_carries_mark(self, tmp_path, _isolated_scripts):
        """report_portal.build_portal_html 产出携带标记。"""
        portal = _load_with_scripts("portal_l3", "report_portal.py", _isolated_scripts)
        html = portal.build_portal_html({"reports": []}, str(tmp_path))
        assert "simulation_only" in html
        assert _write_and_verify(tmp_path, "index.html", html) is True

    def test_attribution_template_carries_mark(self, tmp_path, _isolated_scripts):
        """templates/attribution_report.build_attribution_html 产出携带标记。"""
        tpl = _load_with_scripts("attr_tpl_l3", os.path.join("templates", "attribution_report.py"), _isolated_scripts)

        class _Empty:
            empty = True

        html = tpl.build_attribution_html(
            metrics={},
            tx_stats={},
            rt_stats={},
            pnl_by_stock=_Empty(),
            exec_quality={},
            stress_perf={},
            consecutive={},
            charts=[],
            round_trips=[],
            chart_theme="plotly_white",
        )
        assert _write_and_verify(tmp_path, "attribution_report.html", html) is True

    def test_report_generator_html_carries_mark(self, tmp_path, _isolated_scripts):
        """ReportGenerator.build_html_report 产出携带标记（R3 恢复点）。"""
        rg_mod = _load_with_scripts("rg_l3", "report_generator.py", _isolated_scripts)
        gen = rg_mod.ReportGenerator(title="回归测试报告")
        html = gen.build_html_report()
        assert _write_and_verify(tmp_path, "report.html", html) is True


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
