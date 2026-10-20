"""因子注册表桥接模块（reports-engine → factor-engine，D2 修复点 · 2026-10-17）。

背景（2026-10-17 实测，F1/F2 双审计同批）
--------------------------------------
9 个渲染器（metric_grid / info_card / indicator_panel / trend_chart /
percentile_chart / holder_table / flow_table / event_list / pattern_list）统一通过
``from scripts.factors.registry import get_factor_meta`` 取中文标签，但
reports-engine 自身**无 factors 包**——真注册表在 factor-engine
（``skills/factor-engine/factors/registry.py``，17/18 中文齐全）。

旧码 ``except Exception: get_factor_meta = None`` 静默 fail-open：import 失败
后标签回退为裸英文键（如 ``debt_ratio`` / ``pe_ttm``），用户看到的是标识符
而非「资产负债率 / 市盈率TTM」，且**无声复发**——没有任何报错。

本桥接模块动态加载 factor-engine 的 registry 并 re-export，使上述 9 处 import
真正生效；**不可用（factor-engine 缺失 / 路径异常）时仍退化为 None 容错**，
与旧 except 行为一致，不留硬依赖。

定位约定（与 ``cross_engine_adapter.ROOT`` 同源）：
    reports-engine/scripts/factors/registry.py
    → 上溯 4 级 == core/skills/jingni-tech/jingni-trader
    → 再进 skills/factor-engine/factors/registry.py
    == core/skills/jingni-tech/jingni-trader/skills/factor-engine/factors/registry.py
"""

from __future__ import annotations

import importlib.util
import os
import sys

_BRIDGE_DIR = os.path.dirname(os.path.abspath(__file__))
# reports-engine/scripts/factors → 上溯 4 级 = core/skills/jingni-tech
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(_BRIDGE_DIR))))
_FACTOR_REGISTRY_PATH = os.path.join(_ROOT, "skills", "factor-engine", "factors", "registry.py")

# 默认 None（与旧 except 行为一致：factor-engine 不可用时 fail-open 而不崩溃）
get_factor_meta = None
FACTOR_REGISTRY = None
FactorMeta = None

try:
    if os.path.exists(_FACTOR_REGISTRY_PATH):
        _spec = importlib.util.spec_from_file_location("_factor_registry_proxy", _FACTOR_REGISTRY_PATH)
        _mod = importlib.util.module_from_spec(_spec)
        sys.modules["_factor_registry_proxy"] = _mod
        _spec.loader.exec_module(_mod)
        get_factor_meta = _mod.get_factor_meta
        FACTOR_REGISTRY = _mod.FACTOR_REGISTRY
        FactorMeta = _mod.FactorMeta
except Exception:  # noqa: BLE001
    # 与旧码一致：极端布局异常下退化为 None，调用方面临式容错
    get_factor_meta = None
    FACTOR_REGISTRY = None
    FactorMeta = None
