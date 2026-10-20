"""交易成本模型参数 —— 跨引擎单一事实源（P0-B/High-5）。

背景（Turing 2026-08-28 分析 + 既有台账）：
    回测侧（backtest-engine/scripts/config.py）与执行侧
    （execution-monitor-engine/scripts/config.py）各自独立 ``os.environ.get``
    同一组变量名，靠"同名环境变量"隐式耦合。当前默认值恰好一致，但两侧无共享
    定义、无一致性测试——任何单侧改动都会造成**回测↔实盘成本口径漂移**，
    且现有测试不会捕获（无跨引擎参数一致性断言）。

收敛原则：
    1. 本模块是成本参数的**唯一定义处**，两侧改为引用此处。
    2. 环境变量仍可覆盖（运维需要），但**只在本模块读取一次**——避免两侧
       各自读取导致同名变量解析出不同值。
    3. 默认值的选取以**回测侧既有口径**为准（回测是唯一的成本消费主力，
       且已有大量历史回测结果依赖该口径，改动会造成结论不可比）。

不在此收敛的内容（刻意保留边界）：
    风控阈值（MAX_DAILY_LOSS_RATIO / MAX_SINGLE_ORDER_RATIO / MAX_ORDER_FREQUENCY）
    各有其生效侧与消费方，且 execution 侧那套才是实际生效值——收敛方向相反
    （应以生效侧为真），不宜与本模块混为一谈。见 RISK_THRESHOLD_NOTE。
"""

from __future__ import annotations

import os

# ---------------------------------------------------------------------------
# 成本模型参数（回测与实盘必须一致）
# ---------------------------------------------------------------------------

#: 交易佣金费率（万分之 2.5）
COMMISSION_RATE = float(os.environ.get("COMMISSION_RATE", 0.00025))

#: 单笔最低佣金（元）
MIN_COMMISSION = float(os.environ.get("MIN_COMMISSION", 5.0))

#: 印花税率（千分之 1，仅卖出收取）
STAMP_TAX_RATE = float(os.environ.get("STAMP_TAX_RATE", 0.001))

#: 过户费率（万分之 0.2，沪深双向）
TRANSFER_FEE_RATE = float(os.environ.get("TRANSFER_FEE_RATE", 0.00002))

#: 滑点（回测与实盘撮合均按此偏离基准价）
SLIPPAGE = float(os.environ.get("SLIPPAGE", 0.001))


#: 成本参数全量快照，供跨引擎一致性测试与审计比对使用。
def snapshot() -> dict[str, float]:
    """返回全部成本参数的**当前生效值**（供一致性测试/审计使用）。

    注意：返回的是本模块加载时解析出的模块级常量，与上面导出的
    COMMISSION_RATE 等**必然一致**（不重新读环境变量）。
    这样设计是为了避免「snapshot 重读 env、常量不重读」造成二者分歧——
    快照的意义在于反映**实际生效值**，而非环境变量的瞬时值。
    需重新解析环境变量时，应重新加载本模块（清 sys.modules 缓存）。
    """
    return {
        "COMMISSION_RATE": COMMISSION_RATE,
        "MIN_COMMISSION": MIN_COMMISSION,
        "STAMP_TAX_RATE": STAMP_TAX_RATE,
        "TRANSFER_FEE_RATE": TRANSFER_FEE_RATE,
        "SLIPPAGE": SLIPPAGE,
    }


def _self_path() -> str:
    """返回本模块的文件路径（供两侧 config 按路径加载本模块使用）。

    为何需要按路径加载而非 ``from scripts.trading_costs import ...``：
    本仓库存在**多个 scripts 包**（主 scripts/、各子引擎 skills/*/scripts/），
    运行期由主调度器动态切换 sys.modules["scripts"] 的指向。若用包名导入，
    当 scripts 指向子引擎时会解析失败（ModuleNotFoundError）。
    按绝对路径加载则与本模块在哪个包命名空间下无关，稳定可解析。
    """
    return os.path.abspath(__file__)


RISK_THRESHOLD_NOTE = """
风控阈值未并入本模块的理由（P0-B/High-5 边界声明）：

根 scripts/config.py 的风控三参数（MAX_DAILY_LOSS_RATIO=0.03 /
MAX_SINGLE_ORDER_RATIO=0.02 / MAX_ORDER_FREQUENCY=5）经核查**无任何消费方**，
属死配置；实际生效的是 execution-monitor-engine/scripts/config.py 那套
（0.02 / 0.10 / 2）。二者单笔相差 5 倍，且根侧 MAX_ORDER_FREQUENCY 单位注释
（笔/分钟）与 execution 侧实测（笔/秒）不一致，进一步证明根侧已与实现脱节。

收敛方向须以**生效侧为真**（把根侧改为引用 execution 侧），而非取平均或取严者。
本次改动仅将根侧标记为死配置并注明指向，不直接删除——因根 config 还承担
xtquant_adapter 等模块的常量供给职责，删除动作需与 M 树同步一并评估，
超出 P0-B 范围。已记为待办。
"""
