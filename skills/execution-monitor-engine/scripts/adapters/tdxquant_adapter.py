"""
通达信 TdxQuant 交易执行适配器
对接通达信量化（tqcenter）交易接口，面向 A 股实盘下单。

⚠️ 适配目标 = 官方新版交易 API（见 tdx-quant/SKILL.md 第十章）：
  - stock_account(account, account_type)                    -> 资金账户句柄(account_id)
  - query_stock_orders(account_id, stock_code, cancelable_only) -> 当日委托 List[Dict]
  - query_stock_positions(account_id)                       -> 持仓 List[Dict]
  - query_stock_asset(account_id)                           -> 账户资产 Dict
  - order_stock(account_id, stock_code, order_type, order_volume, price_type, price)
  - cancel_order_stock(account_id, stock_code, order_id)

若安装的 tqcenter.py 为【旧版占位 SDK】（仅 order_stock 且旧签名 account/strategy_name，
或缺失上述接口），`_try_connect()` 将如实返回 False，引擎据此降级到 PaperExecutor 模拟交易，
并给出清晰的缺失原因，避免在真实资金上产生任何上报"假成功"的下单。

环境变量：
  - TDXQUANT_USER_DIR ：tqcenter.py 所在目录（通达信客户端 <安装目录>/PYPlugins/user）
  - TDXQUANT_ACCOUNT  ：通达信资金账号（可选；留空则使用客户端当前已登录账户）
"""

from __future__ import annotations

import inspect
import os
import sys
import time
from typing import Dict, List, Any
import pandas as pd

from ..base.base_executor import BaseExecutor
from ..config import TDXQUANT_USER_DIR, TDXQUANT_ACCOUNT

# 官方实盘交易闭环所必需的接口。缺失任一 → 判定 SDK 交易不可用。
_REQUIRED_TDX_TRADE_APIS = (
    "stock_account",  # 获取资金账户句柄
    "query_stock_asset",  # 查询账户资产
    "query_stock_orders",  # 查询当日委托
    "query_stock_positions",  # 查询持仓
    "order_stock",  # 下单
    "cancel_order_stock",  # 撤单
)


def _tdx_res_ok(res: Dict[str, Any]) -> bool:
    """判定 tqcenter 交易返回是否为成功。

    不能只看 ErrorId==0：OMS 层可能返回 Msg='提交交易失败...'，此时
    ErrorId 虽为 0 但交易并未成功。据此同时检查 Msg 是否带失败语义。
    """
    if not isinstance(res, dict):
        return False
    if res.get("ErrorId") not in (None, "", "0"):
        return False
    msg = res.get("Msg") or ""
    _fail_markers = ("失败", "错误", "不支持", "异常", "拒绝", "无效单", "checked")
    return not any(m in msg for m in _fail_markers)


class TdxQuantExecutor(BaseExecutor):
    """通达信 TdxQuant 交易执行适配器（面向官方新版交易 API）。

    完整实现 BaseExecutor 抽象接口。受制于安装的 SDK 版本可能为旧版占位实现，
    `_try_connect()` 在检测到交易接口缺失/签名不符/账户获取失败时返回 False
    （引擎据此降级模拟交易），各交易方法亦对 SDK 缺失如实返回失败而非伪造成功。
    """

    def __init__(self):
        super().__init__()
        self._connected = False
        self._available = False
        self._tq = None
        self._account_id = -1  # 资金账户句柄（stock_account 返回值，<0 表示未获取）
        self._missing_apis: List[str] = []

    @property
    def available(self) -> bool:
        """执行器是否可用（已连接、接口齐备且已获取账户句柄）。"""
        return self._available

    @property
    def missing_apis(self) -> List[str]:
        """SDK 中缺失的交易接口清单（用于诊断）。"""
        return list(self._missing_apis)

    def get_quotes(self, codes: List[str]) -> Dict[str, Dict[str, float]]:
        """实时行情快照。

        P0-B/Critical-2：本适配器**不提供**实时行情——通达信 TQ SDK 当前无可用
        行情取价接口（与交易接口同属缺失态，见 missing_apis）。刻意继承基类默认
        返回空 dict（不臆造、不回落历史价），使引擎层据此 fail-closed 拒单。

        即：tdxquant 后端若真走到 live，会因取不到实时价而拒绝下单——这是预期
        的安全行为，而非缺陷。补齐行情接口后才可启用实盘取价。
        """
        self._logger.warning(
            "tdxquant 未提供实时行情接口，live 取价不可用（引擎将拒单）。"
            f"缺失接口: {self._missing_apis or '交易接口未就绪'}"
        )
        return {}

    def _try_connect(self) -> bool:
        """初始化通达信 TQ 连接，校验交易接口是否齐备并获取资金账户句柄。

        返回 True 表示连接成功且具备完整实盘交易闭环；否则返回 False，
        引擎将降级到 PaperExecutor。不抛异常。
        """
        self._missing_apis = []
        self._account_id = -1
        try:
            if not TDXQUANT_USER_DIR:
                self._logger.error("未配置 TDXQUANT_USER_DIR（通达信 tqcenter.py 所在目录），无法连接")
                self._available = False
                return False
            if not os.path.isdir(TDXQUANT_USER_DIR):
                self._logger.error(f"TDXQUANT_USER_DIR 目录不存在: {TDXQUANT_USER_DIR}")
                self._available = False
                return False

            # 动态导入 tqcenter（tq 类）——客户端目录是机器相关的，不硬编码依赖
            if TDXQUANT_USER_DIR not in sys.path:
                sys.path.insert(0, TDXQUANT_USER_DIR)
            from tqcenter import tq  # noqa

            # 初始化连接（传一个脚本路径供客户端识别策略）
            tq.initialize(os.path.abspath(__file__))
            self._tq = tq

            # ── 1) 接口存在性 ──
            self._missing_apis = [name for name in _REQUIRED_TDX_TRADE_APIS if not hasattr(tq, name)]

            # ── 2) order_stock 必须是官方新版签名（含 account_id），并非常占位 ──
            order_sig_ok = True
            order_stock = getattr(tq, "order_stock", None)
            if order_stock is None:
                order_sig_ok = False
            else:
                try:
                    params = set(inspect.signature(order_stock).parameters)
                    order_sig_ok = "account_id" in params
                except (TypeError, ValueError):
                    order_sig_ok = False
                if "暂无实际功能" in (order_stock.__doc__ or ""):
                    order_sig_ok = False

            if self._missing_apis or not order_sig_ok:
                reason_parts = [f"缺失 {m}" for m in self._missing_apis]
                if not order_sig_ok:
                    reason_parts.append("order_stock 为旧版占位实现（缺 account_id 参数或标注暂无实际功能）")
                reason = "；".join(reason_parts)
                self._logger.warning(
                    f"tdxquant 交易接口不完整，无法实盘（{reason}）。"
                    "请将 tqcenter.py 升级为官方新版（含完整交易接口）后启用；当前降级为模拟交易(PaperExecutor)。"
                )
                self._available = False
                return False

            # ── 3) 获取资金账户句柄（须为有效句柄，否则判定交易不可用） ──
            try:
                self._account_id = tq.stock_account(account=TDXQUANT_ACCOUNT or "", account_type="STOCK")
            except Exception as e:  # noqa: BLE001
                self._logger.error(f"获取通达信资金账户句柄异常（请确认客户端已登录交易账号）: {e}")
                self._available = False
                return False
            if self._account_id is None or self._account_id < 0:
                self._logger.warning(
                    "通达信交易接口齐备，但未获取到有效资金账户句柄（交易账号未登录或不识别），"
                    f"TDXQUANT_ACCOUNT='{TDXQUANT_ACCOUNT}'。请在客户端交易端登录后重试；当前降级为模拟交易(PaperExecutor)。"
                )
                self._available = False
                return False

            self._connected = True
            self._available = True
            self._logger.info(f"通达信 TQ 连接成功，交易接口齐备（account_id={self._account_id}）。")
            return True
        except Exception as e:  # noqa: BLE001
            self._logger.error(f"连接通达信 TQ 失败: {e}")
            self._available = False
            return False

    def _ensure_connected(self) -> bool:
        return self._connected and self._available

    def query_account(self) -> Dict[str, Any]:
        """查询账户资产（对接 tq.query_stock_asset）。"""
        if not self._ensure_connected():
            return {}
        try:
            asset = self._tq.query_stock_asset(account_id=self._account_id)
            if not asset:
                return {}
            return {
                "total_assets": float(str(asset.get("Asset", 0) or 0)),
                "available_cash": float(str(asset.get("Cash", 0) or 0)),
                "balance": float(str(asset.get("Balance", 0) or 0)),
                "market_value": float(str(asset.get("MarketValue", 0) or 0)),
                "currency": asset.get("Currency", ""),
                "account_id": self._account_id,
            }
        except Exception as e:  # noqa: BLE001
            self._logger.error(f"查询通达信账户资产失败: {e}")
            return {}

    def send_order(
        self, code: str, side: str, volume: int, price: float | None = None, order_type: str = "limit"
    ) -> Dict[str, Any]:
        """发送订单（对接官方 tq.order_stock）。"""
        if not self._ensure_connected():
            return {"success": False, "error": "tdxquant 未连接", "code": code, "side": side}

        order_price = float(price or 0.0)
        # 硬风控：下单频率 + 单笔金额占比（实盘下单前必须过闸，拒单直接返回）
        guard = self._live_risk_guard(code, volume, order_price)
        if guard is not None:
            self._logger.warning(f"通达信订单被硬风控拦截: {guard['error']}")
            return {**guard, "side": side}

        try:
            from tqcenter import tqconst

            tq_side = tqconst.STOCK_BUY if side.lower() == "buy" else tqconst.STOCK_SELL
            tq_price_type = tqconst.PRICE_MY if order_type == "limit" else tqconst.PRICE_SJ

            result = self._tq.order_stock(
                account_id=self._account_id,
                stock_code=code,
                order_type=tq_side,
                order_volume=int(volume),
                price_type=tq_price_type,
                price=order_price,
            )

            base = {"code": code, "side": side, "volume": int(volume), "price": order_price}
            # dict 返回：ErrorId 与 Msg 双条件判定成败
            if isinstance(result, dict):
                ok = _tdx_res_ok(result)
                err = result.get("ErrorId")
                return {
                    **base,
                    "success": bool(ok),
                    "order_id": str(result.get("Wtbh", "")),
                    "status": "submitted" if ok else "rejected",
                    "raw": result,
                    **({} if ok else {"error": f"tdxquant 下单失败(ErrorId={err}) msg={result.get('Msg', '')}"}),
                }
            # 数值返回：-1 / None 视为失败
            if result is None or result == -1:
                return {**base, "success": False, "error": "tdxquant order_stock 返回失败(-1)"}
            return {**base, "success": True, "order_id": str(result), "status": "submitted", "raw": result}
        except Exception as e:  # noqa: BLE001
            self._logger.error(f"通达信下单失败 {code} {side}: {e}")
            return {"success": False, "error": f"tdxquant 下单异常: {e}", "code": code, "side": side}

    def _resolve_order_code(self, order_id: str) -> str:
        """从当日委托反查 order_id 对应的股票代码。

        tq.cancel_order_stock 必须携带正确的 stock_code，否则服务器返回
        `ErrorId=2 codestr error`（代码为空/非法）而拒不撤单。撤单接口只收到
        order_id，故先查当日委托捞出该委托的 Code 一并传入。
        """
        try:
            orders = self._tq.query_stock_orders(account_id=self._account_id, stock_code="") or []
            for o in orders:
                if str(o.get("Wtbh", "")) == str(order_id):
                    return str(o.get("Code", ""))
        except Exception as e:  # noqa: BLE001
            self._logger.warning(f"反查委托 {order_id} 的股票代码失败，撤单将尝试空 code: {e}")
        return ""

    def _wait_order_canceled(self, order_id: str, attempts: int = 5, delay: float = 0.4) -> bool:
        """轮询等待该委托撤出可撤列表，确认撤单是否真正生效。

        服务器委托状态存在更新延迟：撤单指令已受理后，立即按 cancelable_only 查询
        仍可能短暂显示该委托可撤。故以带延迟的多次轮询为准，直到委托从可撤列表消失
        （视为撤单生效）或达到尝试次数上限（视为仍未撤出，交给调用方按失败处理）。
        """
        for i in range(attempts):
            if i > 0:
                time.sleep(delay)
            try:
                cancelable = (
                    self._tq.query_stock_orders(account_id=self._account_id, stock_code="", cancelable_only=True) or []
                )
                found = any(str(o.get("Wtbh", "")) == str(order_id) for o in cancelable)
                if not found:
                    return True
            except Exception as e:  # noqa: BLE001
                self._logger.warning(f"复查委托 {order_id} 可撤状态失败({i + 1}/{attempts}): {e}")
        return False

    def cancel_order(self, order_id: str) -> Dict[str, Any]:
        """撤单（对接官方 tq.cancel_order_stock）。

        ⚠️ 必须携带正确的股票代码：先通过当日委托反查该委托的 Code，
        再调用撤单，否则服务器返回 `codestr error` 拒不执行。

        服务器 Msg 可能误报失败（`提交撤单失败` 但实际已受理），据此增加复查兜底：
        当接口返回失败时，复查当日委托的可撤标记，若该委托已撤出可撤列表，
        则修正判定为实际撤单成功。
        """
        if not self._ensure_connected():
            return {"success": False, "error": "tdxquant 未连接", "order_id": order_id}
        try:
            code = self._resolve_order_code(order_id)
            result = self._tq.cancel_order_stock(
                account_id=self._account_id,
                stock_code=code,
                order_id=order_id,
            )
            raw_ok = None  # 存接口原始判定，用于与复查结果对账
            if isinstance(result, dict):
                raw_ok = _tdx_res_ok(result)
                if raw_ok:
                    return {
                        "success": True,
                        "order_id": order_id,
                        "status": "canceled",
                        "raw": result,
                        "note": result.get("Msg", ""),
                    }
                # 接口报失败 → 延迟复查兜底：若委托撤出可撤列表，说明实际撤单成功
                if self._wait_order_canceled(order_id):
                    return {
                        "success": True,
                        "order_id": order_id,
                        "status": "canceled",
                        "raw": result,
                        "note": "接口误报失败，但当日委托复查已撤出可撤列表（撤单实际成功）",
                    }
                return {
                    "success": False,
                    "order_id": order_id,
                    "status": "failed",
                    "error": f"tdxquant 撤单失败: {result.get('Msg', '')}",
                    "raw": result,
                }
            numeric_ok = result is not None and result != -1
            if numeric_ok:
                return {"success": True, "order_id": order_id, "status": "canceled", "raw": result}
            if self._wait_order_canceled(order_id):
                return {
                    "success": True,
                    "order_id": order_id,
                    "status": "canceled",
                    "raw": result,
                    "note": "接口返回-1但当日委托复查已撤出可撤列表（撤单实际成功）",
                }
            return {
                "success": False,
                "order_id": order_id,
                "status": "failed",
                "error": "tdxquant 撤单失败",
                "raw": result,
            }
        except Exception as e:  # noqa: BLE001
            self._logger.error(f"通达信撤单失败 {order_id}: {e}")
            return {"success": False, "order_id": order_id, "status": "failed", "error": f"tdxquant 撤单异常: {e}"}

    def query_positions(self) -> pd.DataFrame:
        """查询当前持仓（对接官方 tq.query_stock_positions）。"""
        cols = ["code", "volume", "available_volume", "avg_cost"]
        if not self._ensure_connected():
            return pd.DataFrame(columns=cols)
        try:
            rows = self._tq.query_stock_positions(account_id=self._account_id) or []
            data = [
                {
                    "code": p.get("Code", ""),
                    "volume": int(p.get("TotalVol", 0) or 0),
                    "available_volume": int(p.get("CanUseVol", 0) or 0),
                    "avg_cost": float(p.get("Cbj", 0) or 0),
                }
                for p in rows
            ]
            return pd.DataFrame(data, columns=cols)
        except Exception as e:  # noqa: BLE001
            self._logger.error(f"查询通达信持仓失败: {e}")
            return pd.DataFrame(columns=cols)

    def sync_positions(self, target_weights: Dict[str, float], prices: Dict[str, float]) -> List[Dict]:
        """按目标权重生成调仓订单。

        官方 SDK 未提供批量调仓原语，基于持仓/账户查询手动计算差额。
        缺少账户/持仓查询时返回空列表（上层据此跳过）。
        """
        try:
            positions = self.query_positions()
            if positions.empty:
                # 可能因未连接或 SDK 缺失返回空表，无法计算差额
                self._logger.warning("tdxquant 无法获取持仓，跳过调仓订单生成（返回空）。")
                return []
            account = self.query_account()
            cash = account.get("available_cash", 0.0)
            total = account.get("total_assets", 0.0)
            if not positions.columns.isin(["code", "volume", "avg_cost"]).all():
                return []
            pos_map = {str(r["code"]): int(r["volume"]) for _, r in positions.iterrows()}
            orders: List[Dict] = []
            for code, weight in target_weights.items():
                price = prices.get(code)
                if not price or price <= 0:
                    continue
                target_qty = int(total * weight // price // 100 * 100)  # 按手取整
                diff = target_qty - pos_map.get(code, 0)
                if diff >= 100:
                    orders.append({"code": code, "side": "buy", "volume": diff, "price": price, "order_type": "limit"})
                elif diff <= -100:
                    sell_qty = -diff
                    if sell_qty <= pos_map.get(code, 0):
                        orders.append(
                            {"code": code, "side": "sell", "volume": sell_qty, "price": price, "order_type": "limit"}
                        )
            return orders
        except Exception as e:  # noqa: BLE001
            self._logger.error(f"通达信生成调仓订单失败: {e}")
            return []
