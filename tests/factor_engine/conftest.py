"""factor_engine 目录级 conftest。

职责：隔离顶层 `config` 模块污染，保证 `jingni_client` 的
`from config import JingniConfig` 始终解析到 jingni-datafeed 的 scripts/config.py。

背景（OPEN-2026-0816-01 根因）：
factor-engine/engine.py 在 `_try_load_factor_from_datafeed` 中**延迟导入**
`jingni_client` 与 `config`；而 `jingni_client.py` 顶层 `from config import JingniConfig`。
同目录其他测试（如 test_alphalens_adapter._load_adapter）加载位于
`skills/factor-engine/scripts/` 下的模块时，会把顶层 `config` 缓存为
factor-engine 自己的 scripts/config.py（不含 JingniConfig），且清理时只 pop
`scripts.*` 而遗漏顶层 `config`。其后执行的 datafeed 测试延迟导入
`jingni_client` 即命中错误的 `config` → ImportError，表现为目录级运行 5 失败、
单文件运行全绿（顺序依赖型污染）。

修复策略（M6 最小侵入、作用域收敛到本目录）：autouse fixture 在每个测试前
确保 `sys.modules['config']` 指向 jingni-datafeed 的 config.py；测试结束恢复。
这样 datafeed 测试不再依赖前序测试的 sys.modules 状态，独立运行与全目录运行均绿。

⚠️ 2026-09-01 修订（运行态副本缺失不再连坐整个目录）：
   skills/jingni-datafeed/ 是**git-ignored 运行态副本**（见 jingni-trader/.gitignore:43），
   运行时从远端克隆、从未入库。**干净检出（含 CI）没有该目录**，而原实现无条件
   exec_module(DATAFEED_CONFIG) → FileNotFoundError，使本目录下 98 条用例在
   **setup 期全挂**（不是失败，是一条都跑不到），进而把 fast tier 覆盖率从
   「有副本的开发机」的 ~51% 压到「干净 CI」的 48.26%（< --cov-fail-under=50）。
   ——与 skill.frontmatter 的「28 ↔ 27 漂移」同源：测试依赖了不入库的运行态产物。

   修订后判据：副本存在 → 维持原绑定行为（不降低任何隔离强度）；不存在 →
   退化为「清空顶层 config 缓存」，同样达成本 fixture 的真实目的（不被兄弟测试
   污染：延迟导入会重新解析，而非命中被兄弟测试缓存的错误 config）。
"""

from __future__ import annotations

import importlib.util
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATAFEED_SCRIPTS = os.path.join(ROOT, "skills", "jingni-datafeed", "scripts")
DATAFEED_CONFIG = os.path.join(DATAFEED_SCRIPTS, "config.py")


@pytest.fixture(autouse=True)
def _isolate_datafeed_config():
    """每个测试前后确保顶层 `config` 不被兄弟测试污染。

    防止兄弟测试（alphalens_adapter 等）加载 factor-engine scripts 时把
    顶层 `config` 缓存为 factor-engine 版本（无 JingniConfig）而污染本目录测试。

    运行态副本存在时：强制绑定到 jingni-datafeed 的 config.py（含 JingniConfig）。
    运行态副本缺失时（干净检出/CI）：无法绑定，退化为清空顶层 config 缓存 ——
    隔离目的不变，且不会让整个目录在 setup 期连坐崩溃。
    """
    saved = sys.modules.get("config")
    has_datafeed = os.path.isfile(DATAFEED_CONFIG)
    try:
        if has_datafeed:
            if DATAFEED_SCRIPTS not in sys.path:
                sys.path.insert(0, DATAFEED_SCRIPTS)
            # 强制把 config 绑定到 jingni-datafeed 的 config.py（含 JingniConfig）
            spec = importlib.util.spec_from_file_location("config", DATAFEED_CONFIG)
            mod = importlib.util.module_from_spec(spec)
            sys.modules["config"] = mod
            spec.loader.exec_module(mod)
        else:
            # 副本未克隆：不塞入不存在的 sys.path（无意义且可能遮蔽同名模块），
            # 仅清掉可能被兄弟测试缓存的错误 config，交由延迟导入重新解析。
            sys.modules.pop("config", None)
        yield
    finally:
        # 恢复测试前状态，避免过度隔离影响其他目录
        if saved is not None:
            sys.modules["config"] = saved
        else:
            sys.modules.pop("config", None)
