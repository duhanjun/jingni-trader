"""
交易执行器抽象基类
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import Any, Dict, List
import pandas as pd

from .circuit_breaker import UNAVAILABLE_SOD, CircuitBreaker
from .daily_baseline import resolve_start_of_day_nav
from .. import config


class BaseExecutor(ABC):
    """交易执行器基类

    断路器在**基类**构造：这样 paper（PaperExecutor）与 live（xtquant/gm/tdxquant
    适配器）都持有 ``self.circuit_breaker``，风控不再只覆盖模拟盘。

    子类职责：各自在 ``send_order`` 内显式调用
    ``self.circuit_breaker.check_send_order``（paper，三项全查）或
    ``self.circuit_breaker.check_live_order``（live，频率 + 单笔比例）。
    基类不强制插入检查点——paper 的检查点夹在"价格/滑点计算之后、撮合成交之前"，
    位置由子类按自身撮合语义决定，基类无法代劳。
    """

    def __init__(self):
        self.circuit_breaker = CircuitBreaker()
        self._logger = logging.getLogger(self.__class__.__name__)

    def _live_risk_guard(
        self, code: str, volume: int, price: float | None, order_value: float | None = None
    ) -> Dict[str, Any] | None:
        """live 下单前的硬风控检查（供三个实盘适配器共用）。

        约定：命中风控返回 ``{"success": False, "error": ...}`` 由适配器直接透传；
        未命中返回 None 表示放行。这样三个适配器只需一行
        ``guard = self._live_risk_guard(...); if guard: return guard``。

        检查项（live 一期）：下单频率 + 单笔金额占总资产比例。
        单日亏损检查待 live 侧能稳定提供 start_of_day_nav 后二期接入——
        broker 返回的账户 dict 无该字段，强行用当日快照代替会算出错误盈亏。

        **fail-closed**：``query_account()`` 拿不到总资产（返回空/0）时判为拒单。
        实盘场景下"账户看不清还下单"远比"保守拒单"危险，故不采用 fail-open。

        参数:
            code: 标的代码（当前不参与判定，保留签名对称与未来扩展）
            volume: 委托股数
            price: 委托价格
            order_value: 委托金额；None 时自行按 price × volume 计算

        返回:
            None（放行）或 {"success": False, "error": str}（拒单）
        """
        if order_value is None:
            order_value = float(price or 0.0) * int(volume or 0)

        current_nav = 0.0
        account_id = ""
        try:
            account = self.query_account()
            if isinstance(account, dict):
                current_nav = float(account.get("total_assets") or 0.0)
                account_id = str(account.get("account_id") or "")
        except Exception as exc:  # noqa: BLE001 查询失败不得放行，按 nav=0 处理
            self._logger.warning(f"live 风控检查前查询账户失败，按拒单处理: {exc}")

        check = self.circuit_breaker.check_live_order(
            current_nav=current_nav,
            order_value=order_value,
            code=code,
            start_of_day_nav=self._resolve_live_sod(current_nav, account_id),
        )
        if not check["allowed"]:
            return {
                "success": False,
                "error": f"硬风控拒单: {check['reason']}",
                "code": code,
                "rejected_by": "circuit_breaker",
            }
        return None

    # ------------------------------------------------------------------
    # live 单日亏损：日初净值基线（二期，2026-08-28）
    # ------------------------------------------------------------------

    @staticmethod
    def _resolve_live_sod(current_nav: float, account_id: str) -> float | object | None:
        """解析 live 单日亏损检查所需的日初净值，返回三态之一。

        - 开关 ``LIVE_DAILY_LOSS_CHECK`` 关闭（默认）→ 返回 ``None``（不检查，
          行为与一期完全一致，灰度期不引入任何行为变化）；
        - 开关开启且基线可用 → 返回正数（正常检查）；
        - 开关开启但基线取不到（净值非正 / 基线文件写入失败）→ 返回
          ``UNAVAILABLE_SOD`` 哨兵，由 ``_check`` 判拒单（fail-closed）。

        基线来源为本地按交易日持久化的快照（broker 均不提供日初净值字段），
        详见 ``scripts/base/daily_baseline.py`` 模块说明与其声明的冷启动残余缺陷。
        """
        # 经 config 模块实时取（而非构造期导入快照）：运行期运维切换开关、
        # 测试 monkeypatch 才能生效——与 PaperCircuitBreaker._thresholds 同理。
        if not config.live_daily_loss_enabled():
            return None
        sod, source = resolve_start_of_day_nav(config.LIVE_DAILY_BASELINE_PATH, account_id, current_nav)
        if sod is None:
            logging.getLogger("daily-baseline").warning(
                f"live 单日亏损基线不可用（account_id={account_id!r}），本次下单按拒单处理"
            )
            return UNAVAILABLE_SOD
        logging.getLogger("daily-baseline").info(
            f"live 单日亏损基线: account_id={account_id!r} sod={sod:.2f} source={source}"
        )
        return sod

    @abstractmethod
    def query_account(self) -> Dict[str, Any]:
        """查询账户资产、可用资金、持仓"""
        ...

    @abstractmethod
    def send_order(
        self, code: str, side: str, volume: int, price: float | None = None, order_type: str = "limit"
    ) -> Dict[str, Any]:
        """
        发送订单

        参数:
            code: 股票代码
            side: buy / sell
            volume: 数量（股）
            price: 价格（限价单时必需）
            order_type: limit / market

        返回:
            订单信息字典
        """
        ...

    @abstractmethod
    def cancel_order(self, order_id: str) -> Dict[str, Any]:
        """撤单"""
        ...

    def get_quotes(self, codes: List[str]) -> Dict[str, Dict[str, float]]:
        """实时行情快照（供 live 下单取价使用）。

        P0-B/Critical-2（2026-08-28）：live 下单价格必须来自实时行情，不得复用
        历史 Parquet 末行收盘价，更不得回落固定兜底价（原 10 元）。

        基类默认**不支持**——刻意不做静默兜底。各实盘适配器须覆写本方法返回
        真实快照；未覆写即视为「该后端无法提供实时价」，调用方按 fail-closed
        拒单，绝不用估算值替代（与既有「缺失标 [待核查]、绝不臆造」纪律同源）。

        参数：
            codes: 标的代码列表

        返回：
            {code: {"last": 最新价, "open":..., "high":..., "low":...,
                    "pre_close": 昨收, "paused": 是否停牌, ...}}
            无法提供时返回空 dict（调用方据此拒单）。

        实现约定：
            - 返回空 dict 表示「取不到」，**不表示价格为 0**；
            - 单个标的取不到时直接省略该 code，由调用方整体拒单（不允许部分下单，
              否则组合权重与实际成交不匹配）；
            - 停牌/涨跌停/无成交等状态须在返回体中显式标注，供调用方校验。
        """
        return {}

    @abstractmethod
    def query_positions(self) -> pd.DataFrame:
        """查询当前持仓"""
        ...

    @abstractmethod
    def sync_positions(self, target_weights: Dict[str, float], prices: Dict[str, float]) -> List[Dict]:
        """
        同步目标仓位

        参数:
            target_weights: {code: weight}
            prices: {code: latest_price}

        返回:
            需要执行的订单列表
        """
        ...
