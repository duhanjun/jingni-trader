#!/usr/bin/env python3
"""P2+ 任务 3 golden：股东结构扩章与补充取数接线断言。

★ 背景（engine.py「注册 ≠ 接线」纪律）：data-engine run() 标准管线的补充取数
  走 DEFAULT_SUPPLEMENTARY_TYPES——注册了 DATA_TYPES 但没进该清单的类型
  永远不会被取数（本仓既有教训形态）。本测试钉住四类基本面/股东链路类型的
  接线状态，防「新增类型忘了接线」回归。

★ 任务 3 链路核验结论（2026-10-19）：股东结构扩章的实现链在 HEAD 已完整
  （shareholder 类型+取数 / factor-engine shareholder 类别+compute /
  fundamental.yaml 股东章+holder_table 渲染器 / llm_analyst
  shareholder_analysis 字段+deep_analysis 渲染+主引擎 prompt 调度）——
  用户环境缺失为旧版所致；本测试固化接线防回归。

★ sys.modules 撞名防护：reports-engine 与 data-engine 都有 scripts 包，
  本测试只加载 data-engine 侧（engine.py 的补充清单/因子类别）；
  reports 侧断言全部走文件文本与 YAML（不做 import，见 P0 golden 同款教训）。
"""
import importlib.util
import sys
from pathlib import Path

import yaml

BASE = Path(__file__).resolve().parent.parent.parent
DE = BASE / "skills/data-engine"
RE = BASE / "skills/reports-engine"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


# ★ 预注册 data-engine 的 scripts 包（conftest/rootdir 会把 `scripts` 解析到
#   jt 顶层 scripts/——回测参数 config，无 DEFAULT_DATA_SOURCES；与 B1 golden
#   同款预注册手法，见 test_b1_golden.py docstring）
if "scripts" not in sys.modules or getattr(sys.modules["scripts"], "__path__", [None])[0] != str(DE / "scripts"):
    import types as _types

    _sp = _types.ModuleType("scripts")
    _sp.__path__ = [str(DE / "scripts")]
    sys.modules["scripts"] = _sp

cfg = _load("p2plus_de_engine", DE / "engine.py")
data_types = _load("p2plus_de_types", DE / "scripts/data_types.py")
fe_cfg = _load("p2plus_fe_config", BASE / "skills/factor-engine/factors/factors_config.py")


def test_supplementary_types_wiring():
    """「注册 ≠ 接线」防回归钉：股东/龙虎榜链路四类型必须进补充取数清单。"""
    for t in ("financial", "capital_flow", "dragon_tiger", "dragon_tiger_detail", "shareholder"):
        assert t in cfg.DEFAULT_SUPPLEMENTARY_TYPES, f"{t} 未接入补充取数清单（注册了也不会被取数）"
        assert t in data_types.DATA_TYPES, f"{t} 未注册 DATA_TYPES"


def test_shareholder_factor_category_wiring():
    """factor-engine shareholder 类别已接线（enabled + module + requires）。"""
    cat = fe_cfg.FACTOR_CATEGORIES["shareholder"]
    assert cat["enabled"] is True
    assert cat["module"] == "factors.shareholder_factors"
    assert cat["requires"] == "SHAREHOLDER"


def test_shareholder_factors_registered():
    """reports 模板声明的两因子在 factor-engine 注册表有 Meta（category=shareholder）。"""
    reg = _load("p2plus_fe_registry", BASE / "skills/factor-engine/factors/registry.py")
    for name in ("top_holder_change", "holder_concentration"):
        assert name in reg.FACTOR_REGISTRY, f"{name} 未注册因子 Meta"
        assert reg.FACTOR_REGISTRY[name].category == "shareholder"


def test_template_and_renderer_chain_files():
    """reports 侧扩章链文件级断言（免 import，防 scripts 撞名）。"""
    tpl = yaml.safe_load((RE / "scripts/templates/config/fundamental.yaml").read_text(encoding="utf-8"))
    holder_groups = [g for g in tpl["factor_groups"] if g["id"] == "shareholder"]
    assert holder_groups and holder_groups[0]["title"] == "股东结构与资本运作"
    assert holder_groups[0]["render_as"] == "holder_table"
    assert (RE / "scripts/renderers/holder_table.py").is_file()
    reg_src = (RE / "scripts/renderers/registry.py").read_text(encoding="utf-8")
    assert '"holder_table"' in reg_src  # 渲染器已注册
    llm_src = (RE / "scripts/llm_analyst.py").read_text(encoding="utf-8")
    assert "shareholder_analysis" in llm_src
    da_src = (RE / "scripts/deep_analysis.py").read_text(encoding="utf-8")
    assert "股东结构与资本运作" in da_src
