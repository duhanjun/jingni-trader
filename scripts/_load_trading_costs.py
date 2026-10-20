"""成本参数单一事实源的**路径加载器**（P0-B/High-5）。

解决的问题：
    本仓库存在多个 ``scripts`` 包（主 ``scripts/`` + 各子引擎
    ``skills/*/scripts/``），运行期由主调度器动态切换
    ``sys.modules["scripts"]`` 的指向，以隔离各子引擎的配置命名空间。

    因此 ``from scripts.trading_costs import ...`` 在 scripts 指向子引擎包时
    会抛 ``ModuleNotFoundError``（实测：execution-monitor-engine 的 89 条用例
    在该导入下全部 error）。

解决方案：
    按**绝对文件路径**加载 ``scripts/trading_costs.py``，并以固定模块名
    ``_trading_costs_shared`` 缓存到 sys.modules。路径与包命名空间无关，
    因此无论 sys.modules["scripts"] 当前指向何处都可稳定解析。

用法（各引擎 config.py）：
    from _load_trading_costs import COMMISSION_RATE, MIN_COMMISSION, SLIPPAGE, ...

注意：
    本模块自身位于主 ``scripts/`` 目录下，仅靠 ``sys.path`` 而非包命名空间被
    导入——与子引擎 config 的既有加载方式（spec_from_file_location）一致。
"""

from __future__ import annotations

import importlib.util as _ilu
import os
import sys

# 主 scripts/trading_costs.py 的绝对路径（本文件与其同目录）
_HERE = os.path.dirname(os.path.abspath(__file__))
_COSTS_PATH = os.path.join(_HERE, "trading_costs.py")

# 固定模块名，避免与任何 scripts.* 命名空间冲突
_MOD_NAME = "_trading_costs_shared"


def _load():
    """加载（或返回已缓存的）共享成本模块。"""
    cached = sys.modules.get(_MOD_NAME)
    if cached is not None:
        return cached
    spec = _ilu.spec_from_file_location(_MOD_NAME, _COSTS_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(f"无法加载成本参数共享模块: {_COSTS_PATH}")
    mod = _ilu.module_from_spec(spec)
    sys.modules[_MOD_NAME] = mod
    spec.loader.exec_module(mod)
    return mod


_costs = _load()

# 重新导出成本参数（供各引擎 config 直接 from ... import）
COMMISSION_RATE = _costs.COMMISSION_RATE
MIN_COMMISSION = _costs.MIN_COMMISSION
STAMP_TAX_RATE = _costs.STAMP_TAX_RATE
TRANSFER_FEE_RATE = _costs.TRANSFER_FEE_RATE
SLIPPAGE = _costs.SLIPPAGE

# 便于需要重新读取环境变量的场景（测试/审计）
snapshot = _costs.snapshot
