"""
绩效归因分析器

从 execution-monitor-engine 的 ledger.jsonl / trade_log.json 产物中
提取成交记录，执行 round-trip 归组、盈亏归因、执行质量分析。
"""

from __future__ import annotations

import json
import logging
import os
import sys
from pathlib import Path
from typing import Dict, List
from datetime import datetime
from dataclasses import dataclass

import pandas as pd
import numpy as np

logger = logging.getLogger("attribution-analyzer")


# ----------------------------------------------------------------------
# W7：口径过滤的单一事实源入口
# ----------------------------------------------------------------------
# `filter_records` / `count_new_fills` 的**实现**在 execution-monitor-engine 的
# paper_ledger.py，reports 侧经 attribution_ledger_path 转出（同 get_default_ledger_path
# 的跨引擎共享口径）。本模块取得它们的方式刻意做成两级：
#
#   ① 同包导入（reports-engine 以 scripts 包加载时，正常生产路径）；
#   ② 按**本文件同级目录**的绝对路径加载 attribution_ledger_path.py
#      —— 单测按文件路径加载本模块时，`sys.modules["scripts"]` 可能指向**别的**
#      子引擎（execution / master，见 test_degraded_ledger_contamination 的同名坑），
#      包导入会拿到错误模块或 ImportError。兄弟文件恒在，无需任何 sys.modules 假设。
#
# ⚠️ 不要在 `get_*` 里各写一遍过滤：过滤只在 `load()` 里发生一次（w7 §5.3），
#    否则就重回"两处各判一次"的分叉病。
# ----------------------------------------------------------------------


def _load_scope_helpers():
    """返回 (filter_records, count_new_fills)。"""
    try:
        from scripts.attribution_ledger_path import (  # type: ignore[import-not-found]
            filter_records as _fr,
            count_new_fills as _cnf,
        )

        return _fr, _cnf
    except Exception:  # noqa: BLE001 包导入不可用时一律走路径加载，不击穿
        pass

    import importlib.util as _ilu

    _name = "_alp_shared_for_attribution_analyzer"
    _mod = sys.modules.get(_name)
    if _mod is None:
        _path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "attribution_ledger_path.py")
        _spec = _ilu.spec_from_file_location(_name, _path)
        if _spec is None or _spec.loader is None:  # pragma: no cover - 兄弟文件恒在
            raise ImportError(f"无法加载归因口径单一事实源: {_path}")
        _mod = _ilu.module_from_spec(_spec)
        sys.modules[_name] = _mod
        _spec.loader.exec_module(_mod)
    return _mod.filter_records, _mod.count_new_fills


# ============================================================================
# RoundTrip 数据类
# ============================================================================


@dataclass
class RoundTrip:
    """一次完整的买卖闭环"""

    code: str = ""
    buy_date: str = ""
    sell_date: str = ""
    buy_price: float = 0.0
    sell_price: float = 0.0
    shares: int = 0
    gross_pnl: float = 0.0  # 毛盈亏（不含费用）
    commission: float = 0.0  # 总佣金
    stamp_tax: float = 0.0  # 总印花税
    slippage_cost: float = 0.0  # 总滑点成本
    net_pnl: float = 0.0  # 净盈亏
    return_pct: float = 0.0  # 收益率
    holding_days: int = 0  # 持仓天数
    is_win: bool = False  # 是否盈利


# ============================================================================
# AttributionAnalyzer
# ============================================================================


class AttributionAnalyzer:
    """绩效归因分析器

    从 ledger.jsonl 加载成交记录，通过 FIFO 归组构建 round-trip，
    提供交易统计、按标的归因、执行质量分析、净值序列、压力期表现等。

    使用方式::

        analyzer = AttributionAnalyzer(ledger_path)
        analyzer.load()
        analyzer.build_round_trips()
        stats = analyzer.get_round_trip_stats()
    """

    def __init__(
        self,
        ledger_path: str,
        trade_log_path: str | None = None,
        init_capital: float = 1_000_000.0,
        scope: str = "account",
        run_id: str | None = None,
    ):
        """参数:
        scope: 归因口径（W7 窗口声明制）——`"account"`（默认，账本全量）/
            `"run"`（仅本次 run_id 的成交切片）。由**调用方显式声明**，本类不猜。
        run_id: 本次运行标识；`scope=="run"` 时为切片键，任何口径下都用于
            计算「本轮新增 N 笔」（`self.new_fills`，恒展示）。
        """
        self.ledger_path = Path(ledger_path)
        self.trade_log_path = Path(trade_log_path) if trade_log_path else None
        self.init_capital = init_capital
        self.scope = scope if scope in ("account", "run") else "account"
        self.run_id = run_id or ""
        self.records: List[dict] = []
        # 过滤**前**的全量记录：供数据血缘卡（账户累计 N 笔）与净值序列消费。
        # 净值/压力期恒用全量——nav_after 是账户级快照，按 run 切片会得到错曲线。
        self.all_records: List[dict] = []
        self.new_fills: int = 0  # 本轮新增笔数（run_id 精确匹配）
        self.round_trips: List[RoundTrip] = []
        self._nav_series: pd.Series | None = None

    # ------------------------------------------------------------------
    # 加载
    # ------------------------------------------------------------------

    def load(self) -> bool:
        """加载 ledger.jsonl → 按声明口径过滤 → 解析为 records 列表。

        损坏行自动跳过（与 paper_ledger.read_paper_trades 行为一致）。

        ⚠️ **过滤点只此一处**（W7 §5.3）：`self.all_records` 为过滤前全量，
        `self.records` 为过滤后窗口。返回 True 表示**过滤后**至少一条记录
        （窗口内 0 笔 → False → 上层按 skipped 契约处理）。
        """
        if not self.ledger_path.exists():
            logger.warning(f"ledger 文件不存在: {self.ledger_path}")
            return False

        records: List[dict] = []
        with self.ledger_path.open("r", encoding="utf-8") as f:
            for lineno, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    records.append(rec)
                except (json.JSONDecodeError, Exception) as e:
                    logger.warning(f"ledger 损坏行已跳过: {self.ledger_path}:{lineno} - {e}")
                    continue

        _filter_records, _count_new_fills = _load_scope_helpers()

        all_records = sorted(records, key=lambda r: r.get("trade_date", ""))
        self.all_records = all_records
        # 本轮新增：run_id 精确匹配；空 run_id（老账本 / 未声明）恒为 0，
        # 历史成交因此永不混入"本轮新增"。
        self.new_fills = _count_new_fills(all_records, self.run_id)
        self.records = _filter_records(all_records, scope=self.scope, run_id=self.run_id)
        logger.info(
            "归因口径 scope=%s run_id=%s：窗口内 %d 笔（全量 %d 笔），本轮新增 %d 笔",
            self.scope,
            self.run_id or "",
            len(self.records),
            len(self.all_records),
            self.new_fills,
        )
        return len(self.records) > 0

    # ------------------------------------------------------------------
    # Round-Trip 归组（FIFO 匹配）
    # ------------------------------------------------------------------

    def build_round_trips(self) -> List[RoundTrip]:
        """将零散成交记录归组为完整买卖闭环。

        按标的分组后按时间排序，使用 FIFO 匹配买入和卖出。
        支持部分卖出（一次卖出匹配多笔买入，或一次买入分多次卖出）。
        """
        from collections import defaultdict, deque

        by_code: Dict[str, list] = defaultdict(list)
        for rec in self.records:
            if rec.get("confirmed", True):
                code = rec.get("code", "")
                if code:
                    by_code[code].append(rec)

        round_trips: List[RoundTrip] = []

        for code, trades in by_code.items():
            trades.sort(key=lambda t: t.get("trade_date", ""))
            buy_queue: deque = deque()  # (buy_record, remaining_shares)

            for trade in trades:
                if trade.get("side") == "buy":
                    buy_queue.append((trade, trade.get("shares", 0)))
                    continue

                # 卖出：按 FIFO 匹配买入
                sell_shares = trade.get("shares", 0)
                while sell_shares > 0 and buy_queue:
                    buy_rec, buy_shares = buy_queue[0]
                    matched = min(buy_shares, sell_shares)
                    if matched <= 0:
                        buy_queue.popleft()
                        continue

                    buy_price = buy_rec.get("price", 0)
                    sell_price = trade.get("price", 0)
                    gross_pnl = (sell_price - buy_price) * matched

                    # 费用按比例分摊
                    buy_total_shares = buy_rec.get("shares", 1) or 1
                    sell_total_shares = trade.get("shares", 1) or 1
                    buy_comm = buy_rec.get("commission", 0) * (matched / buy_total_shares)
                    buy_slip = buy_rec.get("slippage_cost", 0) * (matched / buy_total_shares)
                    sell_comm = trade.get("commission", 0) * (matched / sell_total_shares)
                    sell_stamp = trade.get("stamp_tax", 0) * (matched / sell_total_shares)
                    sell_slip = trade.get("slippage_cost", 0) * (matched / sell_total_shares)

                    total_comm = buy_comm + sell_comm
                    total_stamp = sell_stamp
                    total_slip = buy_slip + sell_slip
                    net_pnl = gross_pnl - total_comm - total_stamp - total_slip

                    buy_date = buy_rec.get("trade_date", "")
                    sell_date = trade.get("trade_date", "")
                    holding_days = 1
                    if buy_date and sell_date:
                        try:
                            holding_days = max(
                                (
                                    datetime.strptime(sell_date, "%Y-%m-%d") - datetime.strptime(buy_date, "%Y-%m-%d")
                                ).days,
                                1,
                            )
                        except (ValueError, TypeError):
                            holding_days = 1

                    cost_basis = buy_price * matched
                    return_pct = (net_pnl / cost_basis) if cost_basis > 0 else 0.0

                    rt = RoundTrip(
                        code=code,
                        buy_date=buy_date,
                        sell_date=sell_date,
                        buy_price=buy_price,
                        sell_price=sell_price,
                        shares=matched,
                        gross_pnl=gross_pnl,
                        commission=total_comm,
                        stamp_tax=total_stamp,
                        slippage_cost=total_slip,
                        net_pnl=net_pnl,
                        return_pct=return_pct,
                        holding_days=holding_days,
                        is_win=net_pnl > 0,
                    )
                    round_trips.append(rt)

                    # 更新队列
                    buy_shares -= matched
                    sell_shares -= matched
                    if buy_shares <= 0:
                        buy_queue.popleft()
                    else:
                        buy_queue[0] = (buy_rec, buy_shares)

        self.round_trips = round_trips
        return round_trips

    # ------------------------------------------------------------------
    # 交易统计概览
    # ------------------------------------------------------------------

    def get_transaction_stats(self) -> dict:
        """交易统计概览：总成交笔数、买卖比、佣金/印花税/滑点汇总。"""
        if not self.records:
            return {}

        buys = [r for r in self.records if r.get("side") == "buy"]
        sells = [r for r in self.records if r.get("side") == "sell"]
        total_commission = sum(r.get("commission", 0) for r in self.records)
        total_stamp_tax = sum(r.get("stamp_tax", 0) for r in self.records)
        total_slippage = sum(r.get("slippage_cost", 0) for r in self.records)

        return {
            "total_trades": len(self.records),
            "total_buys": len(buys),
            "total_sells": len(sells),
            "total_commission": round(total_commission, 2),
            "total_stamp_tax": round(total_stamp_tax, 2),
            "total_slippage": round(total_slippage, 2),
            "total_cost": round(total_commission + total_stamp_tax + total_slippage, 2),
            "unique_stocks": len(set(r.get("code", "") for r in self.records if r.get("code"))),
        }

    # ------------------------------------------------------------------
    # Round-Trip 统计
    # ------------------------------------------------------------------

    def get_round_trip_stats(self) -> dict:
        """Round-trip 统计：胜率、盈亏比、平均持仓天数等。"""
        if not self.round_trips:
            return {}

        net_pnls = [rt.net_pnl for rt in self.round_trips]
        returns = [rt.return_pct for rt in self.round_trips]
        holding_days = [rt.holding_days for rt in self.round_trips]
        wins = [rt for rt in self.round_trips if rt.is_win]
        losses = [rt for rt in self.round_trips if not rt.is_win]

        total_net_pnl = sum(net_pnls)
        avg_win = np.mean([w.net_pnl for w in wins]) if wins else 0
        avg_loss = np.mean([l.net_pnl for l in losses]) if losses else 0

        gross_profit = sum(w.net_pnl for w in wins)
        gross_loss = abs(sum(l.net_pnl for l in losses))
        profit_factor = (gross_profit / gross_loss) if gross_loss > 0 else 0.0

        return {
            "total_round_trips": len(self.round_trips),
            "win_count": len(wins),
            "loss_count": len(losses),
            "win_rate": round(len(wins) / len(self.round_trips), 4) if self.round_trips else 0,
            "total_net_pnl": round(total_net_pnl, 2),
            "avg_return_pct": round(np.mean(returns) * 100, 2) if returns else 0,
            "avg_win": round(avg_win, 2),
            "avg_loss": round(avg_loss, 2),
            "profit_factor": round(profit_factor, 2),
            "avg_holding_days": round(np.mean(holding_days), 1) if holding_days else 0,
        }

    # ------------------------------------------------------------------
    # 按标的归因
    # ------------------------------------------------------------------

    def get_pnl_by_stock(self) -> pd.DataFrame:
        """按标的归因：每只股票的总盈亏、交易次数、胜率、平均收益率。"""
        if not self.round_trips:
            return pd.DataFrame()

        data = []
        for code in sorted(set(rt.code for rt in self.round_trips)):
            stock_rts = [rt for rt in self.round_trips if rt.code == code]
            total_pnl = sum(rt.net_pnl for rt in stock_rts)
            wins = sum(1 for rt in stock_rts if rt.is_win)
            data.append(
                {
                    "code": code,
                    "total_pnl": round(total_pnl, 2),
                    "trade_count": len(stock_rts),
                    "win_count": wins,
                    "win_rate": round(wins / len(stock_rts) * 100, 1) if stock_rts else 0,
                    "avg_return_pct": round(np.mean([rt.return_pct for rt in stock_rts]) * 100, 2),
                }
            )

        df = pd.DataFrame(data)
        return df.sort_values("total_pnl", ascending=False).reset_index(drop=True)

    def get_brinson_attribution(self) -> dict:
        """Brinson-Fachler 三因素归因（按标的、单截面，2026-10-13 接线）。

        此前 `optimizations/brinson_attribution.py` 是全仓唯一 Brinson 实现
        但零引用未接线，而 SKILL.md/README 对外承诺「Brinson 分解（配置效应
        vs 选择效应）」——本方法把承诺兑现。

        口径（全部来自真实账本数据，报告页同文披露，不编造基准）：
          · 组合权重 w_p(s) = 该标的累计买入成交额 / 全部标的买入成交额
          · 组合收益 r_p(s) = 该标的 round-trip 净盈亏 / 该标的累计买入成交额
          · 基准（**声明口径**）= 持仓标的等权：w_b = 1/N、r_b = mean(r_p)。
            链路当前无指数/行业基准数据，等权口径是明示声明（衡量仓位集中
            度与选股质量相对等权的贡献），不是虚构的指数基准。
        数据不足（标的数 < 2 或买入成交额合计为 0）→ 返回 None（不猜）。
        模块自带闭合校验（残差 > 1e-6 即 raise，此处捕获后返回 None 不阻断）。
        """
        if not self.round_trips:
            return None
        buy_notional: dict = {}
        for r in self.records:
            if r.get("side") == "buy":
                code = str(r.get("code", ""))
                buy_notional[code] = buy_notional.get(code, 0.0) + float(r.get("price", 0) or 0) * float(
                    r.get("shares", 0) or 0
                )
        codes = sorted(set(rt.code for rt in self.round_trips))
        if len(codes) < 2:
            return None
        total_buy = sum(buy_notional.get(c, 0.0) for c in codes)
        if total_buy <= 0:
            return None

        w_p = pd.Series({c: buy_notional.get(c, 0.0) / total_buy for c in codes})
        r_p = pd.Series(
            {
                c: (sum(rt.net_pnl for rt in self.round_trips if rt.code == c) / max(buy_notional.get(c, 0.0), 1e-9))
                for c in codes
            }
        )
        n = len(codes)
        w_b = pd.Series(dict.fromkeys(codes, 1.0 / n))
        r_b = pd.Series({c: float(r_p.mean()) for c in codes})

        try:
            from scripts.optimizations.brinson_attribution import brinson_fachler

            result = brinson_fachler(w_p, w_b, r_p, r_b)
        except Exception as e:  # noqa: BLE001
            logger.warning(f"Brinson 归因计算失败（不阻断报告生成）: {e}")
            return None
        if not result:
            return None
        result["benchmark_caliber"] = "equal_weight_of_traded_universe"
        result["n_assets"] = n
        return result

    # ------------------------------------------------------------------
    # 执行质量分析
    # ------------------------------------------------------------------

    def get_execution_quality(self) -> dict:
        """执行质量分析：费用占比(bps)、滑点占比(bps)、成交规模。"""
        if not self.records:
            return {}

        total_cost = sum(
            r.get("commission", 0) + r.get("stamp_tax", 0) + r.get("slippage_cost", 0) for r in self.records
        )
        total_turnover = sum(r.get("price", 0) * r.get("shares", 0) for r in self.records)
        total_slippage = sum(r.get("slippage_cost", 0) for r in self.records)

        all_volumes = [r.get("price", 0) * r.get("shares", 0) for r in self.records]

        return {
            "total_turnover": round(total_turnover, 2),
            "total_cost": round(total_cost, 2),
            "cost_ratio_bps": round(total_cost / total_turnover * 10000, 2) if total_turnover > 0 else 0,
            "avg_trade_size": round(np.mean(all_volumes), 2) if all_volumes else 0,
            "max_trade_size": round(max(all_volumes), 2) if all_volumes else 0,
            "slippage_ratio_bps": round(total_slippage / total_turnover * 10000, 2) if total_turnover > 0 else 0,
        }

    # ------------------------------------------------------------------
    # 净值序列
    # ------------------------------------------------------------------

    def get_nav_series(self) -> pd.Series:
        """从 ledger 提取每日净值序列（按日期取最后一条记录的 nav_after）。

        ⚠️ 两条硬约束（W7 §5.3，M 级次生风险）：
        ① **恒基于全量记录**（`all_records`）：`nav_after` 是**账户级**快照，
           按 run 切片会得到一条"从某个中间净值起算"的错曲线；
        ② `scope=="run"` 时**整段省略**（返回空序列）——此时曲线无法在切片口径下
           成立，宁缺勿错（与模板「卡片为空则整段省略」同口径）。
        """
        if self.scope == "run":
            return pd.Series(dtype=float)

        if self._nav_series is not None:
            return self._nav_series

        if not self.all_records:
            return pd.Series(dtype=float)

        nav_by_date: Dict[str, float] = {}
        for rec in self.all_records:
            date_str = rec.get("trade_date", "")
            nav = rec.get("nav_after")
            if date_str and nav is not None:
                nav_by_date[date_str] = float(nav)

        if not nav_by_date:
            return pd.Series(dtype=float)

        df = pd.DataFrame(
            {
                "date": list(nav_by_date.keys()),
                "nav": list(nav_by_date.values()),
            }
        )
        df["date"] = pd.to_datetime(df["date"])
        df = df.sort_values("date").set_index("date")

        self._nav_series = df["nav"]
        return self._nav_series

    # ------------------------------------------------------------------
    # A 股压力期表现
    # ------------------------------------------------------------------

    def get_stress_period_performance(self) -> dict:
        """A 股特定压力期表现（若交易记录覆盖对应时间段）。

        ⚠️ 与 `get_nav_series` 同口径：基于账户级净值快照，`scope=="run"` 时
        **整段省略**（返回 {} → 模板不渲染该 section），不给一条基于切片的错曲线。
        """
        if self.scope == "run":
            return {}

        stress_periods = {
            "2015年股灾": ("2015-06-12", "2015-08-26"),
            "2016年熔断": ("2016-01-04", "2016-01-28"),
            "2018年熊市": ("2018-01-24", "2018-10-18"),
            "2020年疫情": ("2020-01-20", "2020-03-23"),
            "2024年初下跌": ("2024-01-02", "2024-02-05"),
        }

        nav = self.get_nav_series()
        if nav.empty:
            return {}

        results = {}
        for name, (start, end) in stress_periods.items():
            try:
                period_nav = nav.loc[start:end]
            except (KeyError, TypeError):
                continue
            if len(period_nav) < 2:
                continue
            first_val = float(period_nav.iloc[0])
            last_val = float(period_nav.iloc[-1])
            if first_val <= 0:
                continue
            period_return = last_val / first_val - 1
            period_mdd = float((period_nav / period_nav.cummax() - 1).min())
            results[name] = {
                "return_pct": round(period_return * 100, 2),
                "max_drawdown_pct": round(period_mdd * 100, 2),
            }

        return results

    # ------------------------------------------------------------------
    # 连胜/连败统计
    # ------------------------------------------------------------------

    def get_consecutive_stats(self) -> dict:
        """最大连胜/连败次数。"""
        if not self.round_trips:
            return {}

        max_win_streak = 0
        max_loss_streak = 0
        current_win = 0
        current_loss = 0

        for rt in self.round_trips:
            if rt.is_win:
                current_win += 1
                current_loss = 0
                max_win_streak = max(max_win_streak, current_win)
            else:
                current_loss += 1
                current_win = 0
                max_loss_streak = max(max_loss_streak, current_loss)

        return {
            "max_win_streak": max_win_streak,
            "max_loss_streak": max_loss_streak,
        }
