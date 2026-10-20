"""
迅投miniQMT (xtquant) 交易执行适配器
对接迅投交易终端，支持A股实盘及仿真交易
"""

from __future__ import annotations

import logging
from typing import Dict, List, Any
import pandas as pd

from ..base.base_executor import BaseExecutor
from ..config import XTQUANT_ACCOUNT, XTQUANT_PATH


class XtQuantExecutor(BaseExecutor):
    """迅投miniQMT交易执行适配器"""

    def __init__(self):
        super().__init__()
        self._connected = False
        self._available = False  # 是否可用(已连接且订阅成功)
        self._xt_trader = None
        self._acc = None

    @property
    def available(self) -> bool:
        """执行器是否可用(已连接)"""
        return self._available

    def connect(self, path: str = "", session_id: int = 0) -> bool:
        """
        连接miniQMT

        参数:
            path: miniQMT安装目录下的userdata_mini路径
            session_id: 会话ID，默认0

        返回:
            连接成功返回True,失败返回False(不抛异常)
        """
        # 使用传入 path 或 config XTQUANT_PATH
        path = path or XTQUANT_PATH
        try:
            from xtquant import xtdata

            xtdata.connect()
        except ImportError:
            self._logger.error("xtquant 未安装")
            self._available = False
            return False
        except Exception as e:
            self._logger.error(f"xtdata 连接失败: {e}")
            self._available = False
            return False

        try:
            from xtquant.xttrader import XtQuantTrader
            from xtquant.xttype import StockAccount

            self._xt_trader = XtQuantTrader(path, session_id)
            account_id = XTQUANT_ACCOUNT or ""
            self._acc = StockAccount(account_id, "STOCK")
            callback = _XtQuantCallback(self._logger)
            self._xt_trader.register_callback(callback)
            self._xt_trader.start()
            connect_result = self._xt_trader.connect()
            if connect_result != 0:
                self._logger.error(f"连接交易终端失败，错误码: {connect_result}")
                self._available = False
                return False
            subscribe_result = self._xt_trader.subscribe(self._acc)
            if subscribe_result != 0:
                self._logger.error(f"订阅账户失败，错误码: {subscribe_result}")
                self._available = False
                return False
            self._connected = True
            self._available = True
            self._logger.info("miniQMT交易终端连接成功")
            return True
        except Exception as e:
            self._logger.error(f"连接miniQMT失败: {e}")
            self._available = False
            return False

    def _ensure_connected(self) -> bool:
        """检查连接状态,返回bool不抛异常"""
        return self._connected and self._available

    def query_account(self) -> Dict[str, Any]:
        """查询账户资产信息"""
        if not self._ensure_connected():
            return {}
        try:
            asset = self._xt_trader.query_stock_asset(self._acc)
            if asset is None:
                return {}
            return {
                "total_assets": float(getattr(asset, "total_asset", 0)),
                "available_cash": float(getattr(asset, "cash", 0)),
                "market_value": float(getattr(asset, "market_value", 0)),
                "frozen_cash": float(getattr(asset, "frozen_cash", 0)),
                "account_id": self._acc.account_id if self._acc else "",
            }
        except Exception as e:
            self._logger.error(f"查询账户失败: {e}")
            return {}

    def get_quotes(self, codes: List[str]) -> Dict[str, Dict[str, float]]:
        """实时行情快照（xtdata 全推快照）。

        P0-B/Critical-2：live 下单取价唯一来源。取不到返回空 dict，由引擎层
        fail-closed 拒单——不臆造价格、不回落历史收盘价。

        字段口径（xtdata.get_full_tick 返回 ticks[code] 字典）：
          lastPrice  最新价
          open/high/low   当日开高低
          lastClose  昨收（涨跌停判定基准）
          volume     当日累计成交量（0 视为无成交/停牌）
          amount     当日累计成交额
        """
        if not self._ensure_connected() or not codes:
            return {}
        try:
            from xtquant import xtdata
        except ImportError:
            self._logger.error("xtquant 未安装，无法获取实时行情")
            return {}

        try:
            ticks = xtdata.get_full_tick(codes) or {}
        except Exception as e:  # noqa: BLE001 - 行情通道异常须降级为空而非抛出
            self._logger.error(f"获取实时行情失败: {e}")
            return {}

        quotes: Dict[str, Dict[str, float]] = {}
        for code in codes:
            t = ticks.get(code)
            if not t:
                continue
            last = float(t.get("lastPrice") or 0)
            pre_close = float(t.get("lastClose") or 0)
            vol = float(t.get("volume") or 0)
            quotes[code] = {
                "last": last,
                "open": float(t.get("open") or 0),
                "high": float(t.get("high") or 0),
                "low": float(t.get("low") or 0),
                "pre_close": pre_close,
                "volume": vol,
                "amount": float(t.get("amount") or 0),
                # 无成交（volume=0）或最新价为 0 → 判定不可交易（停牌/未开盘等），
                # 引擎层据此拒单。宁可拒单也不用一个可能是 0 或失真的价去算手数。
                "paused": bool(vol <= 0 or last <= 0),
            }
        return quotes

    def send_order(
        self, code: str, side: str, volume: int, price: float | None = None, order_type: str = "limit"
    ) -> Dict[str, Any]:
        """
        发送订单

        参数:
            code: 股票代码 (如 000001.SZ)
            side: buy / sell
            volume: 委托数量（股）
            price: 委托价格
            order_type: limit / market

        返回:
            订单信息字典(含 success 字段)
        """
        if not self._ensure_connected():
            return {"success": False, "error": "miniQMT 未连接"}

        order_price = price if price is not None else 0
        # 硬风控：下单频率 + 单笔金额占比（实盘下单前必须过闸，拒单直接返回）
        guard = self._live_risk_guard(code, volume, order_price)
        if guard is not None:
            self._logger.warning(f"miniQMT 订单被硬风控拦截: {guard['error']}")
            return guard

        try:
            from xtquant.xtconstant import STOCK_BUY, STOCK_SELL, FIX_PRICE, LATEST_PRICE

            xt_side = STOCK_BUY if side.lower() == "buy" else STOCK_SELL
            xt_price_type = LATEST_PRICE if order_type == "market" else FIX_PRICE

            seq = self._xt_trader.order_stock(
                account=self._acc,
                stock_code=code,
                order_type=xt_side,
                order_volume=volume,
                price_type=xt_price_type,
                price=order_price,
                strategy_name="quant_agent",
                order_remark="agent auto order",
            )

            return {
                "success": True,
                "order_id": str(seq),
                "code": code,
                "side": side,
                "volume": volume,
                "price": order_price,
                "status": "submitted",
            }
        except Exception as e:
            self._logger.error(f"发送订单失败 {code} {side}: {e}")
            return {"success": False, "error": str(e), "code": code, "side": side}

    def cancel_order(self, order_id: str) -> Dict[str, Any]:
        """撤单"""
        if not self._ensure_connected():
            return {"success": False, "error": "miniQMT 未连接", "order_id": order_id}
        try:
            seq = int(order_id)
            result = self._xt_trader.cancel_order_stock(self._acc, seq)
            return {"success": result == 0, "order_id": order_id, "status": "cancelled" if result == 0 else "failed"}
        except Exception as e:
            self._logger.error(f"撤单失败 {order_id}: {e}")
            return {"success": False, "order_id": order_id, "error": str(e)}

    def query_positions(self) -> pd.DataFrame:
        """查询当前持仓"""
        if not self._ensure_connected():
            return pd.DataFrame(columns=["code", "volume", "available_volume", "avg_cost", "market_value"])
        try:
            positions = self._xt_trader.query_stock_positions(self._acc)
            if positions is None or len(positions) == 0:
                return pd.DataFrame(columns=["code", "volume", "available_volume", "avg_cost", "market_value"])
            data = []
            for pos in positions:
                data.append(
                    {
                        "code": pos.stock_code,
                        "volume": pos.volume,
                        "available_volume": pos.can_use_volume,
                        "avg_cost": pos.avg_price,
                        "market_value": pos.market_value,
                    }
                )
            return pd.DataFrame(data)
        except Exception as e:
            self._logger.error(f"查询持仓失败: {e}")
            return pd.DataFrame(columns=["code", "volume", "available_volume", "avg_cost", "market_value"])

    def sync_positions(self, target_weights: Dict[str, float], prices: Dict[str, float]) -> List[Dict]:
        """
        同步目标仓位

        参数:
            target_weights: {code: weight}
            prices: {code: 最新价}

        返回:
            需要执行的订单列表
        """
        if not self._ensure_connected():
            self._logger.warning("miniQMT 未连接,无法生成调仓订单")
            return []
        orders = []
        try:
            account = self.query_account()
            total_assets = account.get("total_assets", 0)
            if total_assets <= 0:
                self._logger.warning("账户总资产为0，无法生成调仓订单")
                return orders

            current_positions = self.query_positions()
            if not current_positions.empty:
                current_holdings = dict(
                    zip(current_positions["code"], current_positions["available_volume"], strict=False)
                )
            else:
                current_holdings = {}

            for code, target_weight in target_weights.items():
                target_value = total_assets * target_weight
                price = prices.get(code, 0)
                if price <= 0:
                    continue
                target_volume = int(target_value / price / 100) * 100
                current_volume = current_holdings.get(code, 0)

                diff = target_volume - current_volume
                if diff == 0:
                    continue
                side = "buy" if diff > 0 else "sell"
                volume = abs(diff)

                orders.append(
                    {
                        "code": code,
                        "side": side,
                        "volume": volume,
                        "price": price,
                        "target_weight": target_weight,
                        "order_type": "limit",
                    }
                )

            self._logger.info(f"生成 {len(orders)} 笔调仓订单")
            return orders

        except Exception as e:
            self._logger.error(f"同步仓位失败: {e}")
            return orders


class _XtQuantCallback:
    """miniQMT交易回调处理器"""

    def __init__(self, logger: logging.Logger):
        self._logger = logger

    def on_disconnected(self):
        self._logger.warning("miniQMT 连接断开")

    def on_stock_order(self, order):
        self._logger.info(
            f"订单回报: {order.stock_code} 状态={order.order_status} 成交={order.traded_volume}/{order.order_volume}"
        )

    def on_stock_trade(self, trade):
        self._logger.info(f"成交回报: {trade.stock_code} 价格={trade.traded_price} 量={trade.traded_volume}")

    def on_order_error(self, order_error):
        self._logger.error(f"订单错误: {order_error.order_id} 错误={order_error.error_msg}")

    def on_cancel_error(self, cancel_error):
        self._logger.error(f"撤单错误: {cancel_error}")

    def on_stock_asset(self, asset):
        pass

    def on_stock_position(self, position):
        pass
