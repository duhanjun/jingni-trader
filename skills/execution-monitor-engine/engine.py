"""
实盘执行与监控引擎主逻辑
支持 Paper 模拟 / Live 实盘双模式，含硬风控断路器和审计日志
"""

from __future__ import annotations

import os
import sys
import json
import logging
import time
from typing import Dict, Any, List
from dataclasses import dataclass, field
import uuid
from datetime import datetime
from pathlib import Path

# ⚠️ 追加不置顶（OPEN-2026-1010-01）：本目录含与主调度器同名的 engine.py，置顶
# insert(0) 会让本引擎加载后的一切裸 `import engine` 命中本文件并缓存进全局共享
# 槽位 sys.modules['engine']（主调度器侧全部拿到错误模块）。追加（append-if-absent）
# 下本目录内部模块名全仓唯一（或已由 sys.modules 命中），解析不受影响。
_ENGINE_DIR = os.path.dirname(os.path.abspath(__file__))
if _ENGINE_DIR not in sys.path:
    sys.path.append(_ENGINE_DIR)
# 显式把本技能的 scripts 包登记进 sys.modules（2026-10-11，OPEN-2026-1010-01 同族收口）：
# `from scripts.config import …` 的解析优先走 sys.modules 而非 sys.path。测试加载器
# 清空 scripts* 缓存后按文件路径加载本引擎时，若仅靠追加位 sys.path 解析，会命中
# 主调度器 scripts（无本技能常量）→ ImportError（LOT_SIZE 实测）。注册后解析与
# sys.path 顺序、槽位残留彻底解耦；与主调度器 execute_stage 的
# _register_subskill_scripts 同机制，只是内置到引擎自身。
import importlib.util as _ilu

_scripts_dir = os.path.join(_ENGINE_DIR, "scripts")
_scripts_spec = _ilu.spec_from_file_location(
    "scripts", os.path.join(_scripts_dir, "__init__.py"), submodule_search_locations=[_scripts_dir]
)
_scripts_pkg = _ilu.module_from_spec(_scripts_spec)
sys.modules["scripts"] = _scripts_pkg
_scripts_spec.loader.exec_module(_scripts_pkg)

import pandas as pd

from scripts.config import (
    EXECUTION_DIR,
    TRADE_MODE,
    TRADE_BACKEND,
    INIT_CAPITAL,
    LOT_SIZE,
    MAX_DAILY_LOSS_RATIO,
    MAX_SINGLE_ORDER_RATIO,
    MAX_ORDER_FREQUENCY,
    MAX_BUILDUP_SINGLE_ORDER_MULTIPLIER,
    ENABLE_BUILDUP_TRANCHE,
    MAX_TRANCHES_PER_ORDER,
    MIN_COMMISSION,
    COMMISSION_RATE,
    STAMP_TAX_RATE,
    SLIPPAGE,
    AUDIT_LOG_PATH,
    ACCOUNT_STATE_PATH,
)
from scripts.base.base_executor import BaseExecutor
from scripts.base.circuit_breaker import CircuitBreaker
from scripts.paper_ledger import (
    PaperTradeRecordV1,
    append_paper_trade,
    replay_ledger,
    migrate_legacy_state,
    get_default_ledger_path,
    resolve_run_id,
)

logger = logging.getLogger("execution-monitor-engine")


def split_volume_into_tranches(
    total_volume: int,
    tranche_count: int,
    lot_size: int = LOT_SIZE,
) -> List[int]:
    """把总股数拆成 ``tranche_count`` 笔，每笔均为 ``lot_size`` 整数倍且和为原总数。

    为何本函数是**纯函数**且独立于 ``sync_positions``：
      拆分是「等量守恒 + 最小单位整除」两件事的组合，与账户/行情/断路器全无耦合。
      做成纯函数后可直接被测试穷举（见
      ``tests/execution_monitor_engine/test_buildup_tranche.py``），
      不必构造 Account / 价格字典，从而让「拆分正确」与「接线正确」分开举证。

    算式（写实，勿改动语义）：

      lot_total  = total_volume // lot_size          # 总手数（total_volume 已是整手）
      base       = lot_total // tranche_count        # 每笔基准手数（向下取整）
      remainder  = lot_total % tranche_count         # 残差手数（< tranche_count）
      → 前 remainder 笔各 (base + 1) 手，其余各 base 手

    这样残差**按整手摊到前几笔**（而非全压最后一笔），保证：

      · Σ 各笔股数 == total_volume          （守恒，不多买也不少买）
      · 每笔股数 % lot_size == 0            （A 股最小单位约束）
      · 任意两笔股数差 ≤ lot_size           （均衡，不会前大后小地退化）

    边界：
      · ``tranche_count <= 1`` → 原样返回 ``[total_volume]``（不分批）
      · ``total_volume <= 0``  → 返回 ``[]``（无委托可拆）
      · ``lot_size <= 0``      → 抛 ValueError（配置非法，fail-fast 而非静默整除为 0）
      · ``base == 0``（手数不够拆，如 2 手拆 5 笔）→ 退化为按手逐笔，
        即返回 min(lot_total, tranche_count) 笔、每笔 1 手，守恒仍成立

    参数:
        total_volume:  待拆总股数（须已为 lot_size 整数倍）
        tranche_count: 目标批数（≥1）
        lot_size:      A 股最小交易单位，默认取 config.LOT_SIZE

    返回:
        每笔股数列表（升序排列，长度 ≤ tranche_count）
    """
    if lot_size <= 0:
        raise ValueError(f"lot_size 必须为正整数，当前 {lot_size}")
    if tranche_count <= 1:
        return [total_volume] if total_volume > 0 else []
    if total_volume <= 0:
        return []

    lot_total = total_volume // lot_size
    if lot_total < tranche_count:
        # 手数不足以铺满批数：按手逐笔，宁可少几笔也不产出 0 股的空委托
        return [lot_size] * lot_total

    base = lot_total // tranche_count
    remainder = lot_total % tranche_count
    return [(base + 1) * lot_size] * remainder + [base * lot_size] * (tranche_count - remainder)


def compute_tranche_count(
    volume: int,
    price: float,
    nav: float,
    max_single_order_ratio: float = MAX_SINGLE_ORDER_RATIO,
    multiplier: float = MAX_BUILDUP_SINGLE_ORDER_MULTIPLIER,
    slippage: float = SLIPPAGE,
    lot_size: int = LOT_SIZE,
    cap: int = MAX_TRANCHES_PER_ORDER,
) -> int:
    """按**实际判据参数**推导需要的批数，而非硬编码「3 笔」/「20%」。

    上界与 ``circuit_breaker._check_buildup_exempt`` 条件 5 **逐字同源**：

        per_tranche_cap = nav × max_single_order_ratio × multiplier

    同源是本函数存在的理由：R 或 k 任一变化，批数自动跟随，
    不会出现「判据收紧了但拆分还按老上界算」的口径断裂。

    ⚠️ 为何按「单笔最多几手」反推，而不是简单的 ``ceil(金额 / 上界)``
    ------------------------------------------------------------------
    朴素算式 ``n = ceil(target_value / per_tranche_cap)`` 在**两处取整**上会漏：

      ① **手数取整**：目标股数向下取整到手，拆分又按手均分并向上摊残差，
         于是最大一笔可达 ``ceil(lot_total / n)`` 手，比均值多出将近 1 手；
      ② **滑点上浮**：断路器比较的 ``order_value`` 是**含滑点**的成交金额
         （``send_order`` 里 ``fill_price = price × (1 + SLIPPAGE)``），
         不是按委托价算的名义金额。

    两者叠加会出现「名义上拆够了、实际仍超限」的假安全。实测可达的反例
    （nav=100 万 / 权重 0.5 / 股价 1000 元 / lot=100）：
        target_value=50 万，上界=20 万 → 朴素算法 n=3 → 拆成 [2手,2手,1手]
        前两笔各 2 手 = 200,000 名义，**含滑点 200,200 > 200,000 → 被拒**。
    即组合仍然建不了仓，缺陷只是从「一笔太大」变成「最后一笔太大」。

    故此处改为**按手反推**——先算「单笔最多能放几手」，再由总手数除它：

        lot_value  = lot_size × price × (1 + slippage)   # 单手含滑点金额
        max_lots   = floor(per_tranche_cap / lot_value)  # 单笔手数上界
        n          = ceil(lot_total / max_lots)          # lot_total = volume // lot_size

    该算式把 ① ② 一并纳入，可保证**拆分后每笔含滑点金额必定 ≤ 上界**
    （除非触到 ``cap`` 顶或单手本身即超限，见下）。

    边界（全部 fail-closed，不静默放行）：
      · ``per_tranche_cap <= 0``（R 或 k 配成 0）→ 返回 ``cap``
      · ``max_lots <= 0``（单手金额本身已超上界，如高价股 + 小账户）→ 返回 1，
        拆分无意义，交断路器按既有规则裁决（该放行/该拒由它定，本函数不越权）
      · ``lot_total <= max_lots`` → 返回 1（一笔即可，无需拆）
      · 结果被 ``[1, cap]`` 夹紧——至少 1 笔，至多 ``cap`` 笔；
        达顶仍超上界时由断路器照常拒单（不绕过风控）

    参数:
        volume:                待拆总股数（须已为 lot_size 整数倍）
        price:                 委托价（用于把金额上界换算成手数上界）
        nav:                   当前总资产
        max_single_order_ratio: 常规单笔闸比例（默认 config.MAX_SINGLE_ORDER_RATIO）
        multiplier:            建仓单笔倍率 k（默认 config.MAX_BUILDUP_SINGLE_ORDER_MULTIPLIER）
        slippage:              滑点（默认 config.SLIPPAGE，与 send_order 成交价同源）
        lot_size:              A 股最小交易单位（默认 config.LOT_SIZE）
        cap:                   批数硬顶（默认 config.MAX_TRANCHES_PER_ORDER）

    返回:
        批数（int，≥1 且 ≤ cap）
    """
    if volume <= 0 or price <= 0 or lot_size <= 0:
        return 1

    per_tranche_cap = nav * max_single_order_ratio * multiplier
    if per_tranche_cap <= 0:
        return max(1, cap)

    lot_value = lot_size * price * (1.0 + slippage)
    if lot_value <= 0:
        return max(1, cap)

    max_lots = int(per_tranche_cap // lot_value)
    if max_lots <= 0:
        # 单手即超上界 —— 拆无可拆（高价股 + 小账户），交断路器裁决
        return 1

    lot_total = volume // lot_size
    if lot_total <= max_lots:
        return 1

    n = -(-lot_total // max_lots)  # 等价 ceil，避免浮点边界误差
    return max(1, min(int(n), max(1, cap)))


@dataclass
class Account:
    """虚拟账户（模拟模式）"""

    nav: float = INIT_CAPITAL
    available_cash: float = INIT_CAPITAL
    start_of_day_nav: float = INIT_CAPITAL
    positions: Dict[str, Dict[str, Any]] = field(default_factory=dict)

    def reset_daily(self):
        self.start_of_day_nav = self.nav
        # T+1: 次日所有持仓可卖
        for pos in self.positions.values():
            pos["available_volume"] = pos["volume"]

    def get_current_nav(self, prices: Dict[str, float] | None = None) -> float:
        total = self.available_cash
        if prices:
            for code, pos in self.positions.items():
                price = prices.get(code, pos.get("avg_cost", 0))
                total += pos["volume"] * price
        return total

    def recalc_nav(self, prices: Dict[str, float] | None = None) -> float:
        """成交后重算并**落库**净值：nav = cash + Σ(volume × price)（F-3）。

        为何必须新增本方法、而不复用 ``get_current_nav``：

          - ``get_current_nav`` 是**风控判定用**的瞬时估值，且有一处刻意保留的
            历史语义——``prices`` 为空时**整体跳过持仓市值**（仅返回现金）。
            断路器（``check_send_order``）依赖该语义做保守判定，改动它等于
            改动风控行为，不在本修复范围内。
          - 本方法是**账务用**的净值记账：必须**把持仓计入**（否则持仓越多
            nav 越低，凭空造出虚假亏损），并把结果写回 ``self.nav``。

        为何此前 nav 会冻结在初始资金：``apply_buy/apply_sell`` 只动
        ``available_cash`` 与 ``positions``，从不更新 ``self.nav``。于是
        ``save_state`` 落盘的 nav 恒为建仓时的初值——实测 20260830 批次
        nav 冻结 1,000,000.00，而现金侧已如实扣减至 66,194.97，「较昨日 +0.00」
        是净值未更新造成的假信号（真实净值 999,766.61，差额 233.39 = 累计佣金）。

        估值口径（降级链，逐档保守）：
          1. 有行情价 → 按最新价市值法（真实净值）
          2. 无行情价 → 按持仓成本价（``avg_cost``）。此时**买入的滑点不计入
             净值减项**：滑点是相对"基准价"的偏离，成交瞬间按成交价记账的
             市值本就等于付出的现金，真实减项只有佣金/印花税（现金已扣、
             持仓未补回的部分）。故本档等价于 ``nav -= commission + stamp_tax``。

        参数:
            prices: 最新价 {code: price}；缺失的标的按 ``avg_cost`` 计价

        返回:
            重算后的净值（已写回 ``self.nav``）
        """
        total = float(self.available_cash)
        for code, pos in self.positions.items():
            price = (prices or {}).get(code)
            if not price or price <= 0:
                price = pos.get("avg_cost", 0) or 0
            total += float(pos.get("volume", 0) or 0) * float(price)
        self.nav = total
        return total

    def apply_buy(
        self,
        code: str,
        price: float,
        volume: int,
        commission: float,
        prices: Dict[str, float] | None = None,
    ):
        cost = price * volume + commission
        if cost > self.available_cash:
            raise ValueError(f"资金不足: 需要 {cost}, 可用 {self.available_cash}")
        self.available_cash -= cost
        if code not in self.positions:
            self.positions[code] = {"volume": 0, "avg_cost": 0.0, "available_volume": 0}
        old_cost = self.positions[code]["avg_cost"] * self.positions[code]["volume"]
        self.positions[code]["volume"] += volume
        self.positions[code]["avg_cost"] = (
            (old_cost + price * volume) / self.positions[code]["volume"] if self.positions[code]["volume"] > 0 else 0.0
        )
        # T+1: 买入当日 available_volume 不变,次日 reset_daily 后才可卖
        # F-3: 成交即重算净值（此前 nav 冻结在初始资金，致"较昨日 +0.00"假信号）
        self.recalc_nav(prices)

    def apply_sell(
        self,
        code: str,
        price: float,
        volume: int,
        commission: float,
        stamp_tax: float,
        prices: Dict[str, float] | None = None,
    ):
        if code not in self.positions or self.positions[code].get("available_volume", 0) < volume:
            raise ValueError(f"可用持仓不足: 需要 {volume}, 可用 {self.positions[code].get('available_volume', 0)}")
        total_fee = commission + stamp_tax
        revenue = price * volume - total_fee
        self.available_cash += revenue
        self.positions[code]["volume"] -= volume
        self.positions[code]["available_volume"] -= volume
        if self.positions[code]["volume"] <= 0:
            del self.positions[code]
        # F-3: 成交即重算净值
        self.recalc_nav(prices)

    def calc_commission(self, amount: float, is_sell: bool = False) -> float:
        commission = max(amount * COMMISSION_RATE, MIN_COMMISSION)
        stamp_tax = amount * STAMP_TAX_RATE if is_sell else 0
        return commission + stamp_tax

    def to_dict(self) -> Dict:
        return {
            "nav": self.nav,
            "available_cash": self.available_cash,
            "start_of_day_nav": self.start_of_day_nav,
            "positions": self.positions,
        }


class PaperCircuitBreaker(CircuitBreaker):
    """paper 路径断路器：阈值动态取自 engine 模块全局变量。

    ``CircuitBreaker`` 落在 ``scripts/base/`` 后，其默认实现读的是
    ``scripts.config`` 的构造期快照。但 engine 模块在导入时把 config 的值
    **复制**成了自己的模块级全局（MAX_SINGLE_ORDER_RATIO 等），既有测试与
    运行期调参都是通过改这些全局完成的。若 paper 侧改用 config 快照，
    ``monkeypatch.setattr(engine, "MAX_SINGLE_ORDER_RATIO", 10.0)`` 就会失效。

    故此处覆写 ``_thresholds``，每次检查实时回读 engine 模块的当前全局值，
    保持与下沉前完全一致的行为。

    直接引用模块级名字（而非 ``globals()["..."]``）：同为动态读取，效果一致，
    但静态分析可见、重命名时能同步、也不会被判为未使用导入。
    """

    def _thresholds(self) -> tuple[float, float, int]:
        return MAX_DAILY_LOSS_RATIO, MAX_SINGLE_ORDER_RATIO, MAX_ORDER_FREQUENCY


class AuditLogger:
    """审计日志记录器"""

    def __init__(self, log_path: str = AUDIT_LOG_PATH):
        self.log_path = log_path

    def log_order(
        self,
        order_id: str,
        code: str,
        side: str,
        volume: int,
        price: float,
        status: str,
        metadata: Dict | None = None,
    ):
        entry = {
            "timestamp": datetime.now().isoformat(),
            "order_id": order_id,
            "code": code,
            "side": side,
            "volume": volume,
            "price": price,
            "status": status,
            "metadata": metadata or {},
        }
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def read_logs(self, n: int = 100) -> List[Dict]:
        """读取最近 n 条日志"""
        if not os.path.exists(self.log_path):
            return []
        logs = []
        with open(self.log_path, encoding="utf-8") as f:
            for line in f:
                logs.append(json.loads(line.strip()))
        return logs[-n:]


class PaperExecutor(BaseExecutor):
    """模拟交易执行器（P1-1: 集成追加式 JSONL 账本）"""

    def __init__(self, init_capital: float = INIT_CAPITAL, run_id: str | None = None):
        super().__init__()
        # W7：任务归属（run_id）由**记录内字段**承担，不由账本路径隔离承担。
        # 取值优先级 `ctx.task_id` > `env JINGNI_RUN_ID` > `"unknown"`（后两者在
        # resolve_run_id 内，落 unknown 时打 WARN——空 run_id 会让 run 切片静默失效）。
        self.run_id = resolve_run_id(run_id)
        self.account = Account(nav=init_capital, available_cash=init_capital)
        # 用 paper 专用子类替换基类实例：阈值实时回读 engine 全局，
        # 保证 monkeypatch.setattr(engine, "MAX_*") 仍然生效（见 PaperCircuitBreaker 说明）
        self.circuit_breaker = PaperCircuitBreaker()
        self.audit = AuditLogger()
        self.orders: Dict[str, Dict] = {}

        # P1-1: 追加式 JSONL 账本配置
        self.ledger_path = get_default_ledger_path()
        self.init_capital = init_capital
        self._trade_seq = 0  # 用于生成 execution_id

        # 最近一次 sync_positions 使用的行情（2026-08-31 新增）。
        # 用途：send_order 计算 nav 时必须能估值**全部持仓**（含本次不在
        # target_weights 里的标的，如待清仓的 600000.SH）。不持有时
        # Account.get_current_nav 会把它们按 0 计 → nav 被低估 →
        # 单日亏损闸算出虚假亏损而拒单（归因降级根因链第二环）。
        self._current_prices: Dict[str, float] = {}

        # P1-1.6a: 旧状态自动迁移（account_state.json 存在但 ledger.jsonl 不存在）
        try:
            migrated = migrate_legacy_state(Path(self.ledger_path), Path(ACCOUNT_STATE_PATH), init_capital)
            if migrated:
                logger.info("P1-1 旧 account_state.json 已迁移为 ledger.jsonl")
        except Exception as e:
            logger.warning(f"P1-1 旧状态迁移失败（不阻断）: {e}")

        # P1-1.6: 启动时调用 replay_ledger 重建状态
        self._restore_from_ledger()

    def query_account(self) -> Dict[str, Any]:
        return self.account.to_dict()

    # ------------------------------------------------------------------
    # P1-1: JSONL 账本集成
    # ------------------------------------------------------------------

    def _restore_from_ledger(self) -> None:
        """P1-1.6: 启动时调用 replay_ledger 重建账户状态"""
        try:
            snapshot = replay_ledger(Path(self.ledger_path), self.init_capital)
        except Exception as e:
            logger.warning(f"P1-1 replay_ledger 失败（使用初始资金）: {e}")
            return
        if snapshot.last_trade_date:
            # 有历史记录，用重建结果覆盖 account
            self.account.available_cash = snapshot.cash
            self.account.nav = snapshot.nav
            # P1-1 下 ledger 是 source of truth 且**优先于** account_state.json
            # （load_state 见 _ledger_restored 即跳过），故日初净值必须在此一并
            # 恢复：否则重启后 nav=70 万而 sod 仍为 INIT_CAPITAL=100 万，当日盈亏
            # 被凭空算成 -30%，单日亏损检查永久误杀、账户无法交易（2026-08-28 实测）。
            # 保守取"上次有成交那日的收盘净值"作为当日基线——等价于"当日盈亏从 0
            # 起算"，不会虚增也不会洗白历史亏损。
            self.account.start_of_day_nav = self._resolve_sod_on_restore(snapshot)
            # PositionState → account.positions dict
            self.account.positions = {
                code: {
                    "volume": pos.shares,
                    "available_volume": pos.available,
                    "avg_cost": pos.cost,
                }
                for code, pos in snapshot.positions.items()
            }
            self._ledger_restored = True
            logger.info(
                f"P1-1 已从 ledger 重建状态: nav={snapshot.nav}, "
                f"sod={self.account.start_of_day_nav}, 持仓标的数={len(snapshot.positions)}"
            )
        else:
            self._ledger_restored = False

    def _resolve_sod_on_restore(self, snapshot) -> float:
        """从 ledger 快照推导重启后的日初净值基线。

        优先级：
        1. **同日已有成交** → 该日首笔成交前的净值（当日基线已存在于本次会话
           之外无从得知，取当日首笔的 ``nav_after`` 之前值不可得，故退化为
           ``snapshot.nav``）——此时当日盈亏已被当日成交体现，用当前净值作基线
           会洗白当日已实现亏损，但 ledger 未记录"成交前净值"，属数据缺失；
        2. **上次成交在往日** → 直接取 ``snapshot.nav``（= 上一交易日收盘净值），
           这正是严格意义上的"日初净值"，无信息损失。

        两种情形统一返回 ``snapshot.nav``：情形 2 精确，情形 1 是 ledger 未记录
        成交前净值的固有降级（与二期 live 侧"日内冷启动漏损"同源，已文档化）。

        绝不返回 ``INIT_CAPITAL``——历史盈亏会让它与真实净值脱节，直接导致
        单日亏损检查误杀或失效。
        """
        today = datetime.now().strftime("%Y-%m-%d")
        if snapshot.last_trade_date == today:
            logger.warning(
                "P1-1 ledger 含当日成交，日初净值降级取当前净值"
                "（ledger 未记录成交前净值，当日已实现亏损不纳入单日亏损计算）"
            )
        return float(snapshot.nav)

    def _append_trade_record(
        self,
        code: str,
        side: str,
        shares: int,
        price: float,
        base_price: float,
        commission: float,
        stamp_tax: float,
    ) -> None:
        """P1-1.5: 成交后追加一条 record 到 ledger.jsonl"""
        self._trade_seq += 1
        ts = datetime.now()
        pos = self.account.positions.get(code, {})
        position_after = pos.get("volume", 0)
        nav_after = self.account.nav
        # 滑点成本 = 成交价相对基准价的偏离 × 股数（仅 SLIPPAGE>0 时有意义）
        slippage_cost = abs(price - base_price) * shares if SLIPPAGE > 0 else 0.0
        try:
            record = PaperTradeRecordV1(
                execution_id=f"{ts.strftime('%Y%m%d%H%M%S')}_{self._trade_seq:04d}",
                trade_date=ts.strftime("%Y-%m-%d"),
                code=code,
                side=side,
                shares=shares,
                price=price,
                commission=commission,
                stamp_tax=stamp_tax,
                slippage_cost=slippage_cost,
                position_after_shares=position_after,
                cash_after=self.account.available_cash,
                nav_after=nav_after,
                confirmed=True,
                created_at=ts,
                # W7：任务归属随成交一起落账（account 全量口径下用于标注"本轮新增 N 笔"）
                run_id=self.run_id,
            )
            append_paper_trade(Path(self.ledger_path), record)
        except Exception as e:
            logger.warning(f"P1-1 追加 ledger 失败（不阻断交易）: {e}")

    def send_order(
        self,
        code: str,
        side: str,
        volume: int,
        price: float | None = None,
        order_type: str = "limit",
        target_value: float | None = None,
    ) -> Dict[str, Any]:
        # 数量校验: A股最小 LOT_SIZE 股（默认 100）
        if volume < LOT_SIZE or volume % LOT_SIZE != 0:
            return {
                "success": False,
                "error": f"下单数量需为{LOT_SIZE}的整数倍且≥{LOT_SIZE}, 当前 {volume}",
            }

        # 价格校验
        if order_type == "limit" and price is None:
            return {"success": False, "error": "限价单必须指定价格"}
        if price is not None and price <= 0:
            return {"success": False, "error": f"价格必须>0, 当前 {price}"}

        # 滑点模拟
        base_price = price if price is not None else 0
        if order_type == "market" and base_price == 0:
            return {"success": False, "error": "市价单需提供基准价格"}
        fill_price = base_price
        if SLIPPAGE > 0:
            if side == "buy":
                fill_price = base_price * (1 + SLIPPAGE)
            elif side == "sell":
                fill_price = base_price * (1 - SLIPPAGE)

        order_value = fill_price * volume
        check = self.circuit_breaker.check_send_order(
            self.account,
            code,
            order_value,
            # 必须传 prices（2026-08-31 修复，归因降级根因链的第二环）：
            # 不传时 Account.get_current_nav 对**不在 prices 里的持仓**按 0 估值
            # （`prices.get(code, avg_cost)` 在 prices 为 None 时整体跳过持仓市值），
            # 使 nav 被系统性低估 → 单日亏损闸算出虚假亏损而拒单。
            #   实测：账户持有 600000.SH 5000 股（成本 5.0 万），不传 prices 时
            #   nav = 94.99 万（仅现金）→ 单日亏损 -5.01% > 阈值 2% → 全部拒单
            #   → ledger 0 字节 → 归因报告降级。
            # 传入后 nav = 99.9987 万 → 单日亏损 -0.001% → 正常放行。
            prices=self._current_prices,
            target_value=target_value,
        )

        if not check["allowed"]:
            return {"success": False, "error": check["reason"]}

        order_id = str(uuid.uuid4())[:12]
        try:
            # F-3：成交后按最新价重算净值。``_current_prices`` 由 sync_positions
            # 记录（供断路器估值全部持仓），此处复用其作为行情来源；为空时
            # recalc_nav 自动降级为成本法（等价 nav -= 佣金+印花税）。
            if side == "buy":
                commission = self.account.calc_commission(order_value, is_sell=False)
                self.account.apply_buy(code, fill_price, volume, commission, prices=self._current_prices)
            elif side == "sell":
                total_fee = self.account.calc_commission(order_value, is_sell=True)
                stamp_tax = order_value * STAMP_TAX_RATE
                commission = total_fee - stamp_tax
                self.account.apply_sell(code, fill_price, volume, commission, stamp_tax, prices=self._current_prices)
            else:
                return {"success": False, "error": f"未知 side: {side}"}

            self.orders[order_id] = {
                "order_id": order_id,
                "code": code,
                "side": side,
                "volume": volume,
                "price": fill_price,
                "order_price": base_price,
                "status": "filled",
                "timestamp": datetime.now().isoformat(),
            }
            # 审计留痕：建仓豁免放行必须有痕迹（2026-08-31）。
            # 不放行时 check["reason"] 为空串（原有语义），放行且命中豁免时
            # reason 以「建仓豁免」开头——据此区分常规成交与豁免成交。
            _meta: Dict[str, Any] = {"order_price": base_price}
            if check.get("reason"):
                _meta["buildup_exempt"] = True
                _meta["exempt_reason"] = check["reason"]
            self.audit.log_order(order_id, code, side, volume, fill_price, "filled", _meta)
            # P1-1.5: 成交后追加 record 到 ledger.jsonl（事务日志）
            stamp_tax_amt = order_value * STAMP_TAX_RATE if side == "sell" else 0.0
            self._append_trade_record(code, side, volume, fill_price, base_price, commission, stamp_tax_amt)
            return {"success": True, "order_id": order_id, "status": "filled", "fill_price": fill_price}

        except Exception as e:
            self.audit.log_order(order_id, code, side, volume, fill_price, "rejected", {"error": str(e)})
            return {"success": False, "order_id": order_id, "status": "rejected", "error": str(e)}

    def cancel_order(self, order_id: str) -> Dict[str, Any]:
        if order_id in self.orders:
            self.orders[order_id]["status"] = "cancelled"
            return {"success": True, "order_id": order_id}
        return {"success": False, "error": "订单不存在"}

    def query_positions(self) -> pd.DataFrame:
        rows = []
        for code, pos in self.account.positions.items():
            rows.append(
                {
                    "code": code,
                    "volume": pos["volume"],
                    "available_volume": pos.get("available_volume", pos["volume"]),
                    "avg_cost": pos["avg_cost"],
                }
            )
        return pd.DataFrame(rows) if rows else pd.DataFrame(columns=["code", "volume", "available_volume", "avg_cost"])

    def sync_positions(
        self,
        target_weights: Dict[str, float],
        prices: Dict[str, float],
    ) -> List[Dict]:
        """同步目标仓位，生成买卖订单列表"""
        # 记录本次行情：供后续 send_order 估值全部持仓（含非目标标的）使用。
        # 见 __init__ 中 _current_prices 的说明——不记录会导致 nav 低估、
        # 单日亏损闸误判（2026-08-31 修复）。
        self._current_prices = dict(prices or {})
        nav = self.account.get_current_nav(prices)
        orders_to_execute = []

        for code, target_weight in target_weights.items():
            if code not in prices:
                continue
            price = prices[code]
            target_value = nav * target_weight
            pos = self.account.positions.get(code, {})
            current_volume = pos.get("volume", 0)
            current_available = pos.get("available_volume", current_volume)
            target_volume = int((target_value / price) // LOT_SIZE * LOT_SIZE)

            if target_volume > current_volume:
                # 需买入(看总持仓差额)
                diff = target_volume - current_volume
                if diff >= LOT_SIZE:
                    # 批数按**实际待成交量**推导（与条件 5 上界同源）：
                    # 首次建仓时 diff == target_volume；加仓时 diff 更小，
                    # 可能一笔即可——避免小额补仓被无谓拆成多笔。
                    # ENABLE_BUILDUP_TRANCHE 关闭时为 1（= 不分批的原行为）。
                    n_buy = compute_tranche_count(diff, price, nav) if ENABLE_BUILDUP_TRANCHE else 1
                    volumes = split_volume_into_tranches(diff, n_buy)
                    for idx, vol in enumerate(volumes):
                        orders_to_execute.append(
                            {
                                "code": code,
                                "side": "buy",
                                "volume": vol,
                                "price": price,
                                "order_type": "limit",
                                # 建仓豁免上下文（2026-08-31）：单笔闸需按「该标的的
                                # 目标持仓金额」判定，否则等权组合永远无法建仓。
                                #
                                # ⚠️ 分批后仍携带**完整** target_value（非单笔金额）：
                                # 条件 3/4/5 的判据都是 order_value 与「nav 或 target
                                # 的某个比例」比较，与"这是第几批"无关。若改成单笔
                                # 金额，进度闸（单笔 ≤ 目标额 × TFR）会退化成恒真，
                                # 豁免就变成"过了硬顶就无边"。
                                "target_value": target_value,
                                # 批次标识：供下游（live 摘要/审计/报告）识别同一标的
                                # 的多笔委托，避免 n 笔被误读成 n 个独立标的。
                                "tranche_index": idx + 1,
                                "tranche_total": len(volumes),
                            }
                        )
            elif target_volume < current_available:
                # 需卖出(只能卖可用部分,T+1约束)
                # 减仓与建仓共用同一套分批口径，避免两条路径规则分叉。
                diff = current_available - target_volume
                if diff >= LOT_SIZE:
                    n_sell = compute_tranche_count(diff, price, nav) if ENABLE_BUILDUP_TRANCHE else 1
                    volumes = split_volume_into_tranches(diff, n_sell)
                    for idx, vol in enumerate(volumes):
                        orders_to_execute.append(
                            {
                                "code": code,
                                "side": "sell",
                                "volume": vol,
                                "price": price,
                                "order_type": "limit",
                                # 减仓同样属「向目标权重调整」，一并传入目标额，
                                # 使建仓/减仓两条路径共用同一套判据（避免口径分叉）。
                                # 语义同上：完整目标额，非单笔金额。
                                "target_value": target_value,
                                "tranche_index": idx + 1,
                                "tranche_total": len(volumes),
                            }
                        )

        return orders_to_execute

    def save_state(self):
        """持久化账户状态。

        ⚠️ ``start_of_day_nav`` 必须一并落盘（2026-08-28 修复）：此前只写
        nav/available_cash/positions，导致 paper 侧日初净值不跨重启持久——
        重启后 ``Account`` 回落默认 ``INIT_CAPITAL``，单日亏损检查的基线被
        悄悄重置，当日已实现亏损被"洗白"。``Account.to_dict()`` 本就导出该
        字段，此处只是不再丢掉它。
        """
        state = {
            "nav": self.account.nav,
            "available_cash": self.account.available_cash,
            "start_of_day_nav": self.account.start_of_day_nav,
            "positions": self.account.positions,
            "updated_at": datetime.now().isoformat(),
        }
        os.makedirs(os.path.dirname(ACCOUNT_STATE_PATH), exist_ok=True)
        with open(ACCOUNT_STATE_PATH, "w", encoding="utf-8") as f:
            json.dump(state, f, ensure_ascii=False, indent=2)

    def load_state(self) -> bool:
        """加载持久化的账户状态。

        P1-1: 若 ledger 已重建状态（__init__ 中 _restore_from_ledger），
        则跳过 account_state.json 加载（ledger 是 source of truth）。
        """
        # P1-1: ledger 已恢复 → 不覆盖
        if getattr(self, "_ledger_restored", False):
            logger.debug("P1-1 ledger 已恢复状态，跳过 account_state.json 加载")
            return True
        if not os.path.exists(ACCOUNT_STATE_PATH):
            logger.info("无账户状态文件，使用初始资金")
            return False
        with open(ACCOUNT_STATE_PATH, encoding="utf-8") as f:
            state = json.load(f)
        self.account.nav = state.get("nav", INIT_CAPITAL)
        self.account.available_cash = state.get("available_cash", INIT_CAPITAL)
        # 与 save_state 对称读回日初净值；无该键（旧状态文件）时退化为当前 nav，
        # 而非 INIT_CAPITAL——后者在账户已盈亏时会凭空造出一个错误基线。
        self.account.start_of_day_nav = state.get("start_of_day_nav", self.account.nav)
        positions = state.get("positions", {})
        # 兼容旧状态文件:补齐 available_volume 字段
        for _code, pos in positions.items():
            if "available_volume" not in pos:
                pos["available_volume"] = pos.get("volume", 0)
        self.account.positions = positions
        logger.info(f"已加载账户状态: nav={self.account.nav}")
        return True


def run(ctx) -> Dict[str, Any]:
    """
    execution-monitor-engine 的 run 函数

    参数:
        ctx: Context 对象，需包含:
            - artifacts['PORTFOLIO']: 目标权重 JSON 路径
            - artifacts['DATA']: 行情数据

    返回:
        {
            "success": bool,
            "artifact_path": str,
            "metadata": {...},
            "error": str
        }
    """
    try:
        os.makedirs(EXECUTION_DIR, exist_ok=True)

        portfolio_path = ctx.get_artifact("PORTFOLIO")
        if not portfolio_path or not os.path.exists(portfolio_path):
            # OPEN-2026-0815-03：目标权重文件缺失时降级而非硬失败，返回
            # success=True + degraded=True，避免 `目标权重文件不存在` 击穿整条管线
            # （FSM DEGRADED → REPORT 失败）。
            #
            # W3/F2（2026-08-31 P0 根治）：**不再写空账本**。
            # 原实现 `Path(_empty_ledger).write_text("")` 会触碰**共享账本**——
            # 该文件由 paper/live 执行器以追加模式持有，是本轮与历史成交的唯一载体。
            # 降级分支本轮一笔未成交，却去创建一个 0 字节 ledger：
            #   · 目录全新时：凭空造出"本轮无成交"的伪证据，且一旦真实成交后续追加
            #     进来，这份账本会与"本轮 0 成交"的声明自相矛盾；
            #   · 目录已有历史账本时：写分支被 `if not exists` 挡住（看似安全），
            #     但"是否落空账本"变成取决于目录状态的**隐式行为**，无法从代码读出。
            # 处置：降级只**声明**契约字段（degraded / orders_executed=0 /
            # ledger_written=False），一律不触碰共享账本；下游归因改按契约字段判空
            # （W3/F3），不再依赖"账本文件是否为空"。
            logger.warning(
                "未找到目标权重文件（PORTFOLIO 产物缺失），EXECUTION 降级运行（本轮 0 成交，按 W3/F2 契约不写空账本）。"
            )
            os.makedirs(EXECUTION_DIR, exist_ok=True)
            return {
                "success": True,
                "artifact_path": AUDIT_LOG_PATH,
                "metadata": {
                    "orders_executed": 0,
                    "orders_failed": 0,
                    "account_snapshot": {"nav": INIT_CAPITAL, "cash": INIT_CAPITAL, "positions": {}},
                    "mode": TRADE_MODE,
                    "degraded": True,
                    "degrade_reason": "目标权重文件（PORTFOLIO 产物）缺失，无交易可执行",
                    # W3/F2：本轮未向共享账本写入任何记录（不再落空账本文件）
                    "ledger_written": False,
                    "ledger_path": get_default_ledger_path(),
                    # W7：本轮 run_id（降级分支一笔未成交，run_id 仍须留痕供归因判据对齐）
                    "run_id": resolve_run_id(getattr(ctx, "task_id", "")),
                },
                "error": "",
            }

        with open(portfolio_path, encoding="utf-8") as f:
            target_weights = json.load(f)

        # P0-B/Critical-2（2026-08-28）：模式判定上移，使取价逻辑可分模式处理。
        mode = TRADE_MODE

        data_path = ctx.get_artifact("DATA")
        prices = {}
        if data_path and os.path.exists(data_path):
            data = pd.read_parquet(data_path)
            latest = data[data["date"] == data["date"].max()]
            prices = dict(zip(latest["code"], latest["close"], strict=False))
        elif mode != "live":
            # paper 保留既有兜底行为（不改变 paper 默认行为）。
            # live **不在此兜底**——实盘价必须来自实时快照（见下方 get_quotes 校验），
            # 任由 10 元兜底进入 live 会让 权重→股数 换算完全失真，且该失真价会被
            # _live_risk_guard 复用于 order_value 占比检查，等于让硬风控基于一个
            # 假价格做判断后放行。
            for code in target_weights:
                prices[code] = 10.0
            logger.warning("无行情数据，使用默认价格10元（仅 paper 模式）")
        else:
            logger.info("live 模式：跳过历史收盘价兜底，委托价将由实时行情快照提供")

        if mode == "paper":
            executor = PaperExecutor(run_id=getattr(ctx, "task_id", ""))
            executor.load_state()
        elif mode == "live":
            # ── 实盘代码隔离（R-EXEC 红线，2026-09-07）──────────────────
            # 真实下单能力（三个券商适配器 + 确认闸门 + 实时取价）已全部迁出
            # 本文件，集中于 `scripts/live_trading.py`，由同步脚本按**文件名**
            # 精确剔除，不进共享层（B 树）。
            #
            # 为何用惰性 import + 委托，而不是留 `if mode == "live"` 内联：
            #   本文件需整体进入 B 树（编排层，paper 路径必须可达）。内联实盘
            #   代码意味着「B 树内含真实下单代码」，只能靠**内容模式扫描**去抓；
            #   而实测 R-EXEC 的内容模式（buy_stock/sell_stock/place_order/
            #   xttrader）对 gm 通道的 `gm.order_volume()` **零命中**——扫不出来。
            #   抽走后判据退化为「这个模块在不在」，结构性、零漏判。
            #
            # 惰性 import 使 B 树（无 live_trading.py）内本分支依然安全：
            #   导入失败即降级 paper，不会 ImportError 击穿管线。
            backend = TRADE_BACKEND
            try:
                from scripts.live_trading import build_live_executor

                # 显式传入本模块的 PaperExecutor：live_trading 侧绝不可裸
                # `from engine import`——`engine` 是主调度器与各子技能共享的
                # sys.modules 槽位名，裸导入会按 sys.path 顺序随机命中并反向
                # 污染该槽位（OPEN-2026-1010-01）。
                executor, mode, live_err = build_live_executor(backend, paper_executor_cls=PaperExecutor)
                if executor is None:
                    return {
                        "success": False,
                        "artifact_path": "",
                        "metadata": {},
                        "error": live_err,
                    }
                if mode == "paper":  # 后端不可用降级 → 需载入 paper 账本状态
                    executor.load_state()
            except ImportError as e:
                # B 树（共享层）无实盘能力：明确告警后降级 paper，不静默、不报错击穿。
                logger.warning(f"实盘能力不可用（共享层未含 scripts/live_trading.py），降级为模拟交易: {e}")
                executor = PaperExecutor(run_id=getattr(ctx, "task_id", ""))
                executor.load_state()
                mode = "paper"
        else:
            return {
                "success": False,
                "artifact_path": "",
                "metadata": {},
                "error": f"未知交易模式: {mode}(应为 paper/live)",
            }

        # ------------------------------------------------------------------
        # P0-B/Critical-2（2026-08-28）：live 下单强制实时取价，失败即拒单
        # ------------------------------------------------------------------
        # 背景：prices 取自历史 Parquet 末行 close（非实时）。live 下用它算委托量会
        # 系统性偏离实际成交金额，且 _live_risk_guard 的 order_value 占比检查复用
        # 同一价格 → 硬风控的有效性依赖一个可能失真的输入。
        # 处置：live 且执行器能提供实时行情时，以实时快照覆盖 prices；取不到即拒单，
        # 并校验停牌/涨跌停/无成交（无有效价 = 不下单）。paper 行为完全不变。
        # ------------------------------------------------------------------
        if mode == "live":
            # 实盘取价与可交易性校验已迁入 scripts/live_trading.py（红线隔离层）。
            # 惰性 import：B 树内该模块不存在 → ImportError → 降级 paper，不击穿管线。
            try:
                from scripts.live_trading import resolve_live_prices

                live_prices, live_price_err = resolve_live_prices(executor, target_weights)
            except ImportError:
                # 共享层无实盘能力时不可能走到 live（上面构造执行器已降级为 paper），
                # 此分支仅为防御：即便被绕过也不静默下单，直接拒单。
                return {
                    "success": False,
                    "artifact_path": "",
                    "metadata": {"mode": mode},
                    "error": "共享层不含实盘取价能力（scripts/live_trading.py 缺失），拒绝以实时价下单。",
                }
            if live_price_err:
                return {
                    "success": False,
                    "artifact_path": "",
                    "metadata": {"mode": mode},
                    "error": live_price_err,
                }
            prices = live_prices
        elif not prices:
            # 由 live 降级为 paper（gm/tdxquant 连接失败）且无历史数据时补齐兜底价，
            # 保证降级路径行为与「直接 paper 运行」一致——降级不应比原生 paper 更严。
            for code in target_weights:
                prices[code] = 10.0
            logger.warning("降级为 paper 且无行情数据，使用默认价格10元（保持与原生 paper 一致）")

        # 仅 paper 执行器有 account 字段和 reset_daily 语义
        if hasattr(executor, "account") and executor.account is not None:
            executor.account.reset_daily()
        orders = executor.sync_positions(target_weights, prices)

        # ------------------------------------------------------------------
        # P0-B/High-4（2026-08-28）：live 显式确认闸门
        # ------------------------------------------------------------------
        # 背景：TRADE_MODE=live 时管线走到 EXECUTION 即直接 send_order，无人工确认。
        # SKILL.md 又明确「实盘」是策略关键词——用户一句"帮我实盘跑一下这个策略"
        # 即可触发真实报单。叠加 Critical-1（降级仍可下单）后形成高危链路。
        # 处置：live 下必须先打印账户/标的/预估金额摘要，并取得显式确认，否则拒单。
        # 默认**不**新增环境变量依赖：确认经 ctx 显式传入（程序化调用）或
        # LIVE_CONFIRM_TOKEN 环境变量（CLI/运维场景，必需时新增，见下）。
        # ------------------------------------------------------------------
        if mode == "live":
            # 确认闸门实现已迁入 scripts/live_trading.py（红线隔离层），此处仅惰性委派。
            try:
                from scripts.live_trading import enforce_live_confirm_gate

                rejected = enforce_live_confirm_gate(orders, prices, executor, TRADE_BACKEND)
            except ImportError:
                # 与取价分支同纪律：无实盘能力即拒单，绝不静默放行真实下单。
                rejected = {
                    "success": False,
                    "artifact_path": "",
                    "metadata": {"mode": mode},
                    "error": "共享层不含实盘确认闸门（scripts/live_trading.py 缺失），拒绝下单。",
                }
            if rejected is not None:
                return rejected

        success_count = 0
        fail_count = 0
        for order in orders:
            result = executor.send_order(
                code=order["code"],
                side=order["side"],
                volume=order["volume"],
                price=order["price"],
                order_type=order.get("order_type", "limit"),
                # 建仓豁免上下文（2026-08-31）：由 sync_positions 写入；
                # 缺省 None 时退回修复前的严格判据（不影响其他调用方）。
                target_value=order.get("target_value"),
            )
            if result.get("success"):
                success_count += 1
            else:
                fail_count += 1
                logger.warning(f"订单失败: {result}")

        # 仅 paper 执行器支持本地状态持久化
        if hasattr(executor, "save_state"):
            executor.save_state()
        account_snapshot = executor.query_account()

        return {
            "success": True,
            "artifact_path": AUDIT_LOG_PATH,
            "metadata": {
                "orders_executed": success_count,
                "orders_failed": fail_count,
                "account_snapshot": account_snapshot,
                "mode": mode,
                # W7：本轮 run_id —— 成交记录落账时携带同一个值，归因据此算"本轮新增 N 笔"
                "run_id": getattr(executor, "run_id", resolve_run_id(getattr(ctx, "task_id", ""))),
            },
            "error": "",
        }

    except Exception as e:
        logger.exception("执行引擎执行失败")
        return {"success": False, "artifact_path": "", "metadata": {}, "error": str(e)}


# ============================================================================
# LIVE 模式入口
# ============================================================================
# 实现已于 2026-09-07 迁入 `scripts/live_trading.py`（R-EXEC 红线隔离层）。
#
# 为何只留薄包装而不是删掉：
#   `run_live` 是既有对外 API（CLI/运维脚本可能引用）。删除属破坏性变更，
#   且本次纪律明确「不删除任何文件、不改红线语义方向」——只收口代码位置。
#
# 为何用惰性 import：
#   本文件**整体进入共享层 B 树**，而 `live_trading.py` **不进**。若顶层 import，
#   B 树内 engine.py 将 ImportError，EXECUTION 阶段必挂（正是本次要修的问题）。
#   惰性 import 使 B 树内调用 `run_live()` 返回明确错误而非崩溃——实盘能力在
#   共享层本就不该可用，显式报错是正确行为（fail-closed）。


def run_live(ctx, live_data_mode: str = "jsonp") -> Dict[str, Any]:
    """LIVE 模式入口: 启动实时监控服务。

    实现位于 `scripts/live_trading.py`（实盘代码红线隔离层，不进共享层）。
    本函数为薄包装，仅做惰性委派；共享层内缺少该模块时返回明确错误。
    """
    try:
        from scripts.live_trading import run_live as _impl

        return _impl(ctx, live_data_mode=live_data_mode)
    except ImportError as e:
        return {
            "success": False,
            "port": 0,
            "error": (
                f"实盘能力不可用：未找到 scripts/live_trading.py（{e}）。"
                "共享层（B 树）按 R-EXEC 红线不含实盘交易代码，如需实盘请使用内部权威源 A 树。"
            ),
            "report_path": "",
        }


def _build_live_order_summary(orders: list, prices: dict, account: dict, backend: str = "") -> str:
    """实盘下单摘要（P0-B/High-4）——**兼容别名**，实现在 scripts/live_trading.py。

    为何保留本别名（而非直接删）：
      `tests/execution_monitor_engine/test_p0b_live_guard.py` 等既有测试直接
      以 `engine._build_live_order_summary(...)` 调用。实现虽已迁走，但**对外
      契约**应保持——重写测试会掩盖「契约是否稳定」这一信息，且本次纪律要求
      不删除既有能力（只收口代码位置）。
    ⚠️ 惰性 import 是**必需**的：本文件进 B 树而 live_trading.py 不进，
      顶层 import 会让 B 树 EXECUTION 阶段 ImportError。
    """
    from scripts.live_trading import _build_live_order_summary as _impl

    return _impl(orders, prices, account, backend=backend)


def _live_confirm_granted() -> bool:
    """实盘下单确认判定（P0-B/High-4）——**兼容别名**，实现在 scripts/live_trading.py。

    存在理由同 `_build_live_order_summary`（既有对外契约 + 惰性 import 必需）。
    """
    from scripts.live_trading import _live_confirm_granted as _impl

    return _impl()


if __name__ == "__main__":
    # R5：调试入口的工作目录解析，改用与生产链路同一的单一事实源
    # （scripts/atomic_io.resolve_work_dir）。原实现硬编码 "./workspace"，
    # 与 QUANT_WORK_DIR 脱钩——虽仅影响调试路径（非生产），但会让
    # 「本地调试正常、生产异常」这类问题难以复现。
    def _wdj(subdir: str, filename: str) -> str:

        from scripts.atomic_io import load_atomic_io

        return os.path.join(load_atomic_io().resolve_under_work_dir(subdir), filename)

    import sys

    if len(sys.argv) > 1:
        with open(sys.argv[1], encoding="utf-8") as f:
            ctx_dict = json.load(f)
        from scripts.context import Context

        ctx = Context.from_dict(ctx_dict)
    else:
        from scripts.context import Context

        ctx = Context(task_id="test_execution", stock_pool=[], start_date="2024-01-01", end_date="2024-12-31")
        ctx.update_artifact("PORTFOLIO", _wdj("portfolio", "portfolio_weights.json"))
        ctx.update_artifact("DATA", _wdj("data", "cleaned_data.parquet"))

    result = run(ctx)
    print(json.dumps(result, indent=2, ensure_ascii=False, default=str))
