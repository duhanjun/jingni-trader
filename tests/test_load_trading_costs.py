"""`_load_trading_costs.py` 回归测试（成本参数单一事实源的**路径加载器**）。

**存在意义：防「成本参数在 scripts 槽位切换时解析失败或静默取到错值」。**

为什么单独给这个加载器补测试（2026-08-29 覆盖率盲区排查发现）：
    成本参数**本身**（`scripts/trading_costs.py`）已有 8 条测试全过
    （`tests/test_trading_costs_consistency.py`），但它是由本加载器
    `_load_trading_costs.py` 引入各引擎的——**而加载器自身零测试**。

    即：**测试覆盖了被调用方，没覆盖调用方**。
    回测侧 `backtest-engine/scripts/config.py` 与执行侧
    `execution-monitor-engine/scripts/config.py` 都通过它导入
    COMMISSION_RATE / MIN_COMMISSION / STAMP_TAX_RATE /
    TRANSFER_FEE_RATE / SLIPPAGE，一旦它失效，两个引擎的成本口径
    会同时崩——而现有测试不会捕获。

本加载器存在的理由（其 docstring 记载的实测背景）：
    ``from scripts.trading_costs import ...`` 在 ``sys.modules["scripts"]``
    指向子引擎包时抛 ModuleNotFoundError（execution-monitor-engine 的
    89 条用例曾在该导入下全部 error）。故改为按**绝对文件路径**加载，
    以固定模块名 ``_trading_costs_shared`` 缓存，与包命名空间解耦。

本测试锁定四条不变量：
    L1  无论 ``sys.modules["scripts"]`` 指向何处（主包 / 子引擎包 / 不存在），
        加载器都能稳定解析出成本参数——**这是它存在的唯一理由**
    L2  加载结果与直接读 ``scripts/trading_costs.py`` 逐值一致
        （证明「单一事实源」属实，不是又一份拷贝）
    L3  幂等：重复加载返回同一模块对象（sys.modules 缓存生效，不重复执行）
    L4  重新导出的五个常量与 snapshot() 一致（防「常量重读 env、
        snapshot 不重读」这类分歧）

反面参照：本仓库已实际发生过一次「模块导入期重建 sys.modules["scripts"]
污染全局命名空间」的事故（整包 1259 项收集中断）。L1 用真实槽位切换
复演该场景，等于给这类问题加了一道回归网。
"""

from __future__ import annotations

import importlib.util as ilu
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MAIN_SCRIPTS = os.path.join(ROOT, "scripts")
LOADER_PATH = os.path.join(MAIN_SCRIPTS, "_load_trading_costs.py")
COSTS_PATH = os.path.join(MAIN_SCRIPTS, "trading_costs.py")

COST_KEYS = (
    "COMMISSION_RATE",
    "MIN_COMMISSION",
    "STAMP_TAX_RATE",
    "TRANSFER_FEE_RATE",
    "SLIPPAGE",
)

# 子引擎包目录（用于把 scripts 槽位切到别处，复演真实运行时场景）
SUBENGINE_SCRIPTS = os.path.join(ROOT, "skills", "backtest-engine", "scripts")


def _load_module(name: str, path: str):
    """按文件路径加载模块并登记到 sys.modules。"""
    spec = ilu.spec_from_file_location(name, path)
    mod = ilu.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _set_scripts_slot(target_dir: str | None) -> None:
    """把 sys.modules["scripts"] 指向指定目录的包；None 表示移除该槽位。"""
    for key in [k for k in sys.modules if k == "scripts" or k.startswith("scripts.")]:
        sys.modules.pop(key, None)
    if target_dir is None:
        return
    spec = ilu.spec_from_file_location(
        "scripts",
        os.path.join(target_dir, "__init__.py"),
        submodule_search_locations=[target_dir],
    )
    pkg = ilu.module_from_spec(spec)
    sys.modules["scripts"] = pkg
    spec.loader.exec_module(pkg)


@pytest.fixture
def loader(monkeypatch):
    """加载 _load_trading_costs，并在用后清理其 sys.modules 缓存（隔离各用例）。"""
    monkeypatch.syspath_prepend(MAIN_SCRIPTS)
    for key in [k for k in sys.modules if k in ("_load_trading_costs", "_trading_costs_shared")]:
        sys.modules.pop(key, None)
    mod = _load_module("_load_trading_costs", LOADER_PATH)
    yield mod
    for key in [k for k in sys.modules if k in ("_load_trading_costs", "_trading_costs_shared")]:
        sys.modules.pop(key, None)


# ── L1：槽位无关性 —— 本加载器存在的唯一理由 ──────────────────────


@pytest.mark.parametrize(
    "slot_label,slot_dir",
    [
        ("main_scripts", MAIN_SCRIPTS),
        ("subengine_scripts", SUBENGINE_SCRIPTS),
        ("slot_absent", None),
    ],
)
def test_resolves_regardless_of_scripts_slot(monkeypatch, slot_label, slot_dir):
    """无论 sys.modules["scripts"] 指向主包 / 子引擎包 / 不存在，都能解析。

    这是本加载器的核心价值：若改用 ``from scripts.trading_costs import ...``，
    在 slot_dir 指向子引擎包时必抛 ModuleNotFoundError（历史实测：
    execution-monitor-engine 89 条用例全 error）。
    """
    _set_scripts_slot(slot_dir)
    monkeypatch.syspath_prepend(MAIN_SCRIPTS)
    for key in [k for k in sys.modules if k in ("_load_trading_costs", "_trading_costs_shared")]:
        sys.modules.pop(key, None)

    mod = _load_module("_load_trading_costs", LOADER_PATH)
    for k in COST_KEYS:
        assert hasattr(mod, k), f"槽位={slot_label} 时缺少 {k}"
        assert isinstance(getattr(mod, k), float), f"槽位={slot_label} 时 {k} 非 float"


def test_scripts_slot_switch_does_not_break_package_import():
    """反向证明：确实存在「槽位切换会让包导入失败」的风险，本测试非空转。

    直接用 ``from scripts.trading_costs import ...`` 在槽位指向子引擎包时
    **应当失败**——这正是加载器按路径加载要绕开的问题。
    若此条某天变成「不失败」，说明槽位机制变了，加载器的存在理由需重估。
    """
    _set_scripts_slot(SUBENGINE_SCRIPTS)
    with pytest.raises((ImportError, ModuleNotFoundError)):
        import importlib

        sys.modules.pop("scripts.trading_costs", None)
        importlib.import_module("scripts.trading_costs")


# ── L2：与 trading_costs.py 逐值一致（单一事实源，非拷贝）──────────


def test_values_match_source_module(loader):
    """加载器重新导出的常量，必须与直接读 trading_costs.py 逐值相同。"""
    src = _load_module("_tc_direct_probe", COSTS_PATH)
    for k in COST_KEYS:
        assert getattr(loader, k) == getattr(src, k), f"{k} 与源模块不一致"


def test_no_duplicate_definition(loader):
    """加载器不得自己定义成本默认值——否则就是第二份事实源。

    判定方式：加载器模块内不应出现成本常量的字面量赋值，只能是重新导出。
    """
    import inspect

    src_text = inspect.getsource(loader)
    for k in COST_KEYS:
        # 允许 `X = _costs.X` 形式的重新导出；禁止 `X = 0.00025` 这类字面量
        assert f"{k} = _costs.{k}" in src_text, f"{k} 不是从单一事实源重新导出"
        for bad in (f"{k} = 0.", f"{k} = 5.", f"{k} = float("):
            assert bad not in src_text, f"{k} 出现了硬编码定义: {bad}"


# ── L3：幂等（sys.modules 缓存生效）───────────────────────────────


def test_repeated_load_returns_same_module(loader):
    """重复加载应返回同一模块对象（缓存生效，不重复 exec）。"""
    first = loader._load()
    second = loader._load()
    assert first is second, "_load() 未复用 sys.modules 缓存"
    assert sys.modules["_trading_costs_shared"] is first


def test_cached_module_is_reused_across_slot_switch(monkeypatch):
    """切换槽位后再次加载，仍复用同一实例（缓存与包命名空间无关）。"""
    monkeypatch.syspath_prepend(MAIN_SCRIPTS)
    for key in [k for k in sys.modules if k in ("_load_trading_costs", "_trading_costs_shared")]:
        sys.modules.pop(key, None)

    _set_scripts_slot(MAIN_SCRIPTS)
    first = _load_module("_load_trading_costs", LOADER_PATH)._load()

    _set_scripts_slot(SUBENGINE_SCRIPTS)
    for key in [k for k in sys.modules if k == "_load_trading_costs"]:
        sys.modules.pop(key, None)
    second = _load_module("_load_trading_costs", LOADER_PATH)._load()

    assert first is second, "槽位切换后未复用缓存实例"


# ── L4：常量与 snapshot() 一致（防两边分歧）───────────────────────


def test_constants_match_snapshot(loader):
    """重新导出的常量必须与 snapshot() 返回值一致。

    防「常量重读 env、snapshot 不重读」造成的分歧——trading_costs.py
    的注释已点明这是刻意设计，此处把它固化为断言。
    """
    snap = loader.snapshot()
    for k in COST_KEYS:
        assert k in snap, f"snapshot() 缺少 {k}"
        assert getattr(loader, k) == snap[k], f"{k} 与 snapshot() 不一致"


def test_env_override_reaches_loader(monkeypatch, loader):
    """环境变量覆盖必须能穿透到加载器（成本参数确实可配置）。"""
    monkeypatch.setenv("COMMISSION_RATE", "0.00123")
    for key in [k for k in sys.modules if k in ("_load_trading_costs", "_trading_costs_shared")]:
        sys.modules.pop(key, None)
    reloaded = _load_module("_load_trading_costs", LOADER_PATH)
    assert reloaded.COMMISSION_RATE == pytest.approx(0.00123)
    assert reloaded.snapshot()["COMMISSION_RATE"] == pytest.approx(0.00123)
