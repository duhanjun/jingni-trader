"""
回测引擎专属配置
"""

import os

# ── 回测结果存储目录（优先读 QUANT_WORK_DIR 与主调度器对齐）──────────
_WORK_DIR = os.environ.get("QUANT_WORK_DIR", "./workspace")
BACKTEST_DIR = os.environ.get("BACKTEST_DIR", os.path.join(_WORK_DIR, "backtest_results"))

# ── A股交易费用 ───────────────────────────
# P0-B/High-5（2026-08-28）：成本参数改为引用共享单一事实源
# scripts/trading_costs.py，避免与执行侧（execution-monitor-engine）
# 各自 os.environ.get 同名变量导致的回测↔实盘成本口径静默漂移。
# 环境变量覆盖仍在 trading_costs 内统一读取一次，行为不变。
#
# 按**文件路径**加载而非 ``from scripts.trading_costs import ...``：
# 本仓库存在多个 scripts 包，运行期由主调度器动态切换 sys.modules["scripts"]
# 的指向；用包名导入会在指向子引擎包时抛 ModuleNotFoundError（实测）。
# 路径加载与包命名空间无关，稳定可解析。
import os as _os
import sys as _sys

_MAIN_SCRIPTS = _os.path.abspath(
    _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "..", "..", "scripts")
)
while _MAIN_SCRIPTS in _sys.path:
    _sys.path.remove(_MAIN_SCRIPTS)
_sys.path.insert(0, _MAIN_SCRIPTS)  # 先移除再置顶（syspath.shadowing 门禁处方：只判存在不保证优先）

from _load_trading_costs import (  # noqa: E402
    COMMISSION_RATE,
    MIN_COMMISSION,
    SLIPPAGE,
    STAMP_TAX_RATE,
    TRANSFER_FEE_RATE,
)

# ── 回测参数 ──────────────────────────────
INIT_CAPITAL = float(os.environ.get("INIT_CAPITAL", 1000000))
BENCHMARK = os.environ.get("BENCHMARK", "000300.SH")

# ── 绩效计算参数 ──────────────────────────
RISK_FREE_RATE = float(os.environ.get("RISK_FREE_RATE", 0.03))

# ── 信号分位阈值（OPEN-2026-0828-12）────────────────────────────────
# 高/低分位用于把连续预测值（MODEL 分支）或因子排序（FACTOR 分支）
# 转成离散买卖信号，取值域为 0-100 的百分位。
#
# 为何抽成常量：阈值此前以字面量 80 / 0.8 散落在 engine.py 两处分支，
# 改动需同时改两处且易漏；且与 A 方案（三态信号）的
# QUANT_SIGNAL_LO_PCT 属同一组概念，宜集中管理。
#
# 为何默认 80 / 20：与修复前的既有行为保持一致（前 20% 买入），
# 本轮只修「严格大于致信号数归零」的边界缺陷，不改变选股比例语义。
QUANT_SIGNAL_HI_PCT = float(os.environ.get("QUANT_SIGNAL_HI_PCT", 80))
QUANT_SIGNAL_LO_PCT = float(os.environ.get("QUANT_SIGNAL_LO_PCT", 20))

os.makedirs(BACKTEST_DIR, exist_ok=True)
