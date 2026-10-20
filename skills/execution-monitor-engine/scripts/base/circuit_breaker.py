"""交易硬风控断路器。

从 ``engine.py`` 下沉到本模块的原因：
``CircuitBreaker`` 原先定义在 ``engine.py``，导致 live 适配器（xtquant/gm/tdxquant）
无法复用它——适配器若 ``from engine import CircuitBreaker`` 会形成循环导入
（engine → adapters → engine），且测试用 importlib 以合成模块名加载 engine.py，
适配器侧的绝对导入根本解析不到。下沉到 ``scripts/base/`` 后，engine.py 与三个
live 适配器可共享同一份实现，paper 与 live 走同一把尺子。

对外两个入口（共用同一核心 ``_check``）：
- ``check_send_order``：paper 路径，完整三项检查（单日亏损 + 单笔比例 + 频率）
- ``check_live_order`` ：live 路径。**二期（2026-08-28）起在调用方传入
  start_of_day_nav 时同样检查单日亏损**；基线由 ``scripts/base/daily_baseline.py``
  本地按交易日持久化（broker 均不提供该字段），开关 ``LIVE_DAILY_LOSS_CHECK``
  默认 off。调用方取不到基线时传 ``UNAVAILABLE_SOD`` 哨兵，本方法据此 fail-closed
  拒单——与一期"账户看不清就拒单"同义，绝不静默跳过。
"""

from __future__ import annotations

import time
from typing import Any, Dict, List

from ..config import (
    MAX_BUILDUP_NAV_RATIO,
    MAX_BUILDUP_SINGLE_ORDER_MULTIPLIER,
    MAX_BUILDUP_TARGET_NAV_RATIO,
    MAX_DAILY_LOSS_RATIO,
    MAX_ORDER_FREQUENCY,
    MAX_SINGLE_ORDER_RATIO,
    SINGLE_ORDER_BUILDUP_EXEMPT,
    TARGET_FILL_RATIO,
)

#: 哨兵：live 侧"想要检查单日亏损，但基线不可用"。
#: 用哨兵而非 ``None`` 是因为 ``None`` 已有既定语义——「不检查该项」（paper 无
#: 日初净值时、开关关闭时都走这条）。二期新增的是第三种状态「**该查但查不到**」，
#: 必须判拒单。混用 ``None`` 会把"查不到基线"静默降级成"跳过检查"，正是本期要
#: 堵的口子。
UNAVAILABLE_SOD = object()


def _effective_fill_ratio() -> float:
    """``TARGET_FILL_RATIO`` 的**防放大**取值（OPEN-2026-0831-03 / E-3）。

    为何 config 侧已校验、此处还要再判一次：
      config 的钳制只在**导入期**生效，覆盖的是「环境变量」这一入口。而本模块
      把该常量**复制**成了模块全局（既有测试用 monkeypatch 覆盖的正是这个副本），
      运行期若有人直接改这个全局，config 的校验**拦不到**。故在**用点**再钳一次。

    只钳「放大」这一个方向（``> 1.0 → 1.0``）：
      **绝不**把 ``0`` / 负数改成 ``1.0`` —— 那会把「拒绝一切建仓」放宽成
      「允许建仓」，属「为修红线反而改弱红线」。下界本身即 fail-closed
      （进度闸上限 = 目标额 × 0 = 0 → 任何建仓单都被拒），无需改动。

    返回:
        参与进度闸计算的 fill ratio（>1.0 一律按 1.0 计）。
    """
    try:
        value = float(TARGET_FILL_RATIO)
    except (TypeError, ValueError):
        return 1.0
    return value if value <= 1.0 else 1.0


class CircuitBreaker:
    """硬风控断路器。

    阈值在**构造时**从 config 解析（未在构造时传入则取 config 默认值）。
    这让 ``PaperExecutor`` 可以显式传入 engine 模块的全局阈值，
    从而使既有的 ``monkeypatch.setattr(engine, "MAX_SINGLE_ORDER_RATIO", ...)``
    继续生效；live 适配器不传参，直接使用 config 默认值。
    """

    def __init__(
        self,
        max_daily_loss_ratio: float | None = None,
        max_single_order_ratio: float | None = None,
        max_order_frequency: int | None = None,
    ):
        self._max_daily_loss_ratio = (
            float(MAX_DAILY_LOSS_RATIO) if max_daily_loss_ratio is None else float(max_daily_loss_ratio)
        )
        self._max_single_order_ratio = (
            float(MAX_SINGLE_ORDER_RATIO) if max_single_order_ratio is None else float(max_single_order_ratio)
        )
        self._max_order_frequency = (
            int(MAX_ORDER_FREQUENCY) if max_order_frequency is None else int(max_order_frequency)
        )
        self.last_order_times: List[float] = []

    def _thresholds(self) -> tuple[float, float, int]:
        """返回本次检查使用的 (单日亏损阈值, 单笔比例阈值, 频率阈值)。

        抽成方法是为了让 engine 侧子类可以**动态**读取 engine 模块全局阈值
        （既有测试用 ``monkeypatch.setattr(engine, "MAX_SINGLE_ORDER_RATIO", ...)``
        覆盖，构造期快照会让该 patch 失效）。默认实现返回构造期解析的值。
        """
        return self._max_daily_loss_ratio, self._max_single_order_ratio, self._max_order_frequency

    def check_send_order(
        self,
        account: Any,
        code: str,
        order_value: float,
        prices: Dict[str, float] | None = None,
        target_value: float | None = None,
    ) -> Dict[str, Any]:
        """paper 路径检查：单日亏损 + 单笔比例 + 频率。

        参数:
            account: ``Account`` 实例（提供 get_current_nav 与 start_of_day_nav）
            code: 标的代码（当前不参与判定，保留以兼容既有调用签名）
            order_value: 本笔委托金额
            prices: 最新价，用于计算当前净值
            target_value: 该标的的**目标持仓金额**（nav × 目标权重）。
                建仓场景下由 sync_positions 传入，用于「建仓进度闸 / 建仓硬顶」
                判定；非建仓场景（如手动调仓）传 None，行为与修复前完全一致。

        返回:
            {"allowed": bool, "reason": str}
        """
        current_nav = account.get_current_nav(prices)
        return self._check(
            current_nav=current_nav,
            order_value=order_value,
            start_of_day_nav=account.start_of_day_nav,
            target_value=target_value,
        )

    def check_live_order(
        self,
        current_nav: float,
        order_value: float,
        code: str = "",
        start_of_day_nav: float | object | None = None,
    ) -> Dict[str, Any]:
        """live 路径检查：频率 + 单笔比例（+ 单日亏损，二期起可选）。

        ``start_of_day_nav`` 三态语义（**不可混淆**）：

        - ``None``（默认）：**不检查**单日亏损。用于开关关闭、或调用方明确
          不启用该项的场景——行为与一期完全一致，向后兼容。
        - ``UNAVAILABLE_SOD`` 哨兵：**该查但基线拿不到** → 直接拒单（fail-closed）。
        - 正数：正常按 ``(current_nav - sod) / sod`` 计算当日盈亏并检查。

        fail-closed 语义：拿不到账户总资产（nav<=0）时直接拒单。实盘环境下
        "看不清账户还下单" 比 "保守拒单" 危险得多，故此处不做 fail-open。

        参数:
            current_nav: 账户总资产（来自 query_account()["total_assets"]）
            order_value: 本笔委托金额（price × volume）
            code: 标的代码（当前不参与判定，保持与 paper 路径签名对称）
            start_of_day_nav: 日初净值；见上三态说明

        返回:
            {"allowed": bool, "reason": str}
        """
        return self._check(
            current_nav=current_nav,
            order_value=order_value,
            start_of_day_nav=start_of_day_nav,
        )

    def _check(
        self,
        current_nav: float,
        order_value: float,
        start_of_day_nav: float | object | None = None,
        target_value: float | None = None,
    ) -> Dict[str, Any]:
        """三项检查的唯一实现，paper/live 共用。

        参数:
            current_nav: 当前账户总资产
            order_value: 本笔委托金额
            start_of_day_nav: 当日起始净值；``None`` = 跳过该项检查，
                ``UNAVAILABLE_SOD`` = 该查但基线不可用（拒单），正数 = 正常检查
            target_value: 该标的目标持仓金额（建仓场景由 sync_positions 传入）；
                ``None`` = 非建仓场景，单笔闸按原语义（仅总资产闸）判定
        """
        max_daily_loss_ratio, max_single_order_ratio, max_order_frequency = self._thresholds()

        # 0) 基线不可用（live 二期）：不放行。与一期"账户看不清就拒单"同义——
        #    拿不到日初净值却继续下单，等于该项检查形同虚设。
        if start_of_day_nav is UNAVAILABLE_SOD:
            return {
                "allowed": False,
                "reason": "单日亏损基线不可用（无法取得日初净值），按拒单处理",
            }

        # 1) 单日亏损：仅在能提供当日起始净值时检查（paper 有，live 二期补）
        if start_of_day_nav is not None and start_of_day_nav > 0:
            daily_return = (current_nav - start_of_day_nav) / start_of_day_nav
            if not daily_return > -max_daily_loss_ratio:
                return {
                    "allowed": False,
                    "reason": f"单日亏损 {daily_return:.2%} 超过阈值 {max_daily_loss_ratio:.2%}",
                }

        # 2) 单笔委托金额占比
        single_order_limit = current_nav * max_single_order_ratio
        if order_value > single_order_limit:
            verdict = self._check_buildup_exempt(
                order_value=order_value,
                single_order_limit=single_order_limit,
                target_value=target_value,
                current_nav=current_nav,
            )
            if not verdict["allowed"]:
                return verdict
            # 放行（建仓豁免命中）——审计留痕由调用方落 ledger，
            # 此处在 reason 中标注，便于日志与排查可追溯。
            return {"allowed": True, "reason": verdict["reason"]}

        # 3) 下单频率
        if not self._check_frequency(max_order_frequency):
            return {"allowed": False, "reason": f"订单频率超过每秒 {max_order_frequency} 次限制"}

        self.last_order_times.append(time.time())
        return {"allowed": True, "reason": ""}

    def _check_buildup_exempt(
        self,
        order_value: float,
        single_order_limit: float,
        target_value: float | None,
        current_nav: float,
    ) -> Dict[str, Any]:
        """建仓豁免判定：单笔超过总资产闸时，是否属于「受控建仓」。

        存在意义（2026-08-31 归因降级根因修复）
        --------------------------------------
        原单笔闸判据为「单笔金额 ≤ 总资产 × MAX_SINGLE_ORDER_RATIO(10%)」。
        该判据在**组合建仓**场景下会让组合永远无法建仓：

            PORTFOLIO 等权 50%（2 标的）→ 单标的需建仓 50 万
            > 总资产 100 万 × 10% = 10 万  →  拒单
            → orders_executed=0 / orders_failed=2 → ledger 0 字节
            → 绩效归因报告恒为降级产物（OPEN-2026-0828 系列）

        更极端者：**A 股最小单位 100 股，茅台 1 手 = 12.97 万 > 10 万上限**，
        即"最小可行委托单位"本身就违反闸值——任何分仓拆单对此无解。

        为什么这不是削弱风控（关键论证，勿简化）
        ----------------------------------------
        闸的真实意图是**防单笔失误造成重大损失**，风险敞口 ∝ 单笔金额/总资产。
        本豁免**没有动** `nav × 10%` 这条硬上限的防误操作语义，只是承认：
        当"向目标权重建仓"客观上无法用 ≤10% 的单笔完成时，原闸的实际效果
        是「让组合永远无法建仓」，而非「防损失」。

        放行条件（**六条全满足**，缺一即拒）：
          1. 开关开启：`SINGLE_ORDER_BUILDUP_EXEMPT`（默认 on，可 off 退回原行为）
          2. 属建仓场景：`target_value` 非 None 且 > 0（由 sync_positions 传入）
          3. 受**建仓进度闸**约束：单笔 ≤ 目标额 × TARGET_FILL_RATIO
             ——把单笔规模与建仓目标绑定，防"以建仓为名一次打满"
          4. 受**建仓硬顶**约束：单笔 ≤ 总资产 × MAX_BUILDUP_NAV_RATIO
             ——总资产闸（nav × MAX_SINGLE_ORDER_RATIO）在**建仓场景**下
               不再作为判据（否则等权组合永远无法建仓，即本次根因），
               但改用更宽的硬顶拦住"超额下单/误操作吞掉大半个账户"
          5. 受**建仓单笔倍率闸**约束：
             单笔 ≤ 总资产 × MAX_SINGLE_ORDER_RATIO
                    × MAX_BUILDUP_SINGLE_ORDER_MULTIPLIER
             ——防「少标的时单笔过大」：把建仓豁免的放宽幅度收敛为常规单笔闸的
               有限倍数（默认 k=2，2026-09-06 Damon 裁定，原式 k=5），
               而不是「过了进度闸就无边」。条件 3/4 都锚在
               「目标额 / 总资产」这类**大尺度**上，标的数少时（如 2 标的等权）
               允许的单笔会显著大于日常单笔，本闸把该缺口补上。
          6. 受**目标额耦合闸**约束：目标持仓额 ≤ 总资产 ×
               MAX_BUILDUP_TARGET_NAV_RATIO（OPEN-2026-0831-02，带 5% 结算漂移容差）
             ——防「target 与 nav 脱钩」：进度闸只校验目标额本身，目标额被放大时
               会被架空。本条是最后一道兜底，故放在条件 5 之后（前置会抢走
               条件 4 的判定，详见该处注释）。

        与组合层 R-1 的对称性（重要，勿视为特例）：
            portfolio-risk-engine/engine.py:221-230 已有完全同构的规则——
            「max_weight × n_assets < 1 时放宽上界到 1/n」，即"少标的时
            放宽持仓上限"。执行层此前缺这条对应规则，形成两层口径断裂。
            本豁免即执行层的 R-1 等价物：少标的建仓时放宽**单笔**上限。

        审计：放行时 reason 标注 `建仓豁免`，调用方（PaperExecutor）
        将其写入 ledger 的 order 记录，任何放行都有痕迹可追溯。

        参数:
            order_value:        本笔委托金额
            single_order_limit: 总资产闸上限（nav × MAX_SINGLE_ORDER_RATIO）
            target_value:       该标的目标持仓金额（None = 非建仓场景）
            current_nav:        当前总资产（用于建仓硬顶计算）

        返回:
            {"allowed": bool, "reason": str}
        """
        if not SINGLE_ORDER_BUILDUP_EXEMPT:
            return {
                "allowed": False,
                "reason": f"单笔金额 {order_value:.0f} 超过上限 {single_order_limit:.0f}",
            }

        # 条件 2：非建仓场景（target_value 缺失）→ 不适用豁免，维持原判据
        if not target_value or target_value <= 0:
            return {
                "allowed": False,
                "reason": (
                    f"单笔金额 {order_value:.0f} 超过上限 {single_order_limit:.0f}（非建仓场景，不适用建仓豁免）"
                ),
            }

        # 条件 3：建仓进度闸——单笔不得一次打满目标仓位
        # ⚠️ 用 _effective_fill_ratio() 而非裸 TARGET_FILL_RATIO：
        #    后者可被环境变量放大到任意倍数（台账实测 3.0 即让 90 万放行），
        #    此处在**用点**钳住放大方向（OPEN-2026-0831-03 / E-3）。
        fill_ratio = _effective_fill_ratio()
        buildup_limit = target_value * fill_ratio
        if order_value > buildup_limit:
            return {
                "allowed": False,
                "reason": (
                    f"单笔金额 {order_value:.0f} 超过建仓进度上限 {buildup_limit:.0f}"
                    f"（目标持仓 {target_value:.0f} × TARGET_FILL_RATIO={fill_ratio:g}）"
                ),
            }

        # 条件 4：总资产闸。
        #
        # 建仓场景下，单笔规模应受**目标持仓额**约束（条件 3 已判），
        # 而非总资产闸——否则「等权组合 + 少标的」永远无法建仓（本修复的根因）。
        #
        # 但总资产闸不能完全失效：它仍防「误操作吞掉大半个账户」。
        # 故此处要求本笔不得超过**总资产的一个更宽的硬顶**
        # （MAX_BUILDUP_NAV_RATIO，默认 1.0 = 不得超过总资产），
        # 使"以建仓为名超额下单"仍被拦，同时允许正常建仓。
        if order_value > single_order_limit:
            hard_cap = current_nav * MAX_BUILDUP_NAV_RATIO
            if order_value > hard_cap:
                return {
                    "allowed": False,
                    "reason": (
                        f"单笔金额 {order_value:.0f} 超过建仓硬顶 {hard_cap:.0f}"
                        f"（总资产 {current_nav:.0f} × MAX_BUILDUP_NAV_RATIO="
                        f"{MAX_BUILDUP_NAV_RATIO:g}）"
                    ),
                }

        # 条件 5：建仓单笔倍率闸（OPEN-2026-0831-01，CEO 2026-09-05 裁定变体 B）
        #
        # 防「少标的时单笔过大」：单笔 ≤ nav × MAX_SINGLE_ORDER_RATIO
        #                         × MAX_BUILDUP_SINGLE_ORDER_MULTIPLIER
        #
        # 判据符号用 `>` 不用 `>=`（与条件 3/4 保持一致）：
        #   边界用例 order=50万 / target=100万 在 k=5.0 时**恰好等于**新闸
        #   （100万 × 10% × 5 = 50万），按契约必须放行；用 `>=` 会误拒。
        #   （k 已于 2026-09-06 由 5.0 收紧为 2.0，该边界用例随之转为被拒，
        #     此处保留 `>` 语义本身不变——它守的是「恰好等于上界须放行」。）
        #
        # ⚠️ 条件 4 可达性说明（参数选择的后果，非代码缺陷，勿误判为死代码）：
        #   k=2.0 下 MAX_SINGLE_ORDER_RATIO(0.10) × k(2.0) = 20%，
        #   而 MAX_BUILDUP_NAV_RATIO 默认 1.0 = 100%。新闸（20%）恒紧于
        #   硬顶（100%），故**条件 5 先于条件 4 触发，条件 4 在默认参数下不可达**；
        #   条件 4 仅在 MAX_BUILDUP_NAV_RATIO 被调低到 < 20% 时才重新可达
        #   （例如调至 0.1：hard_cap=10万 < 新闸 20万，此时条件 4 先拦）。
        #   （k=5.0 时代该临界点为 <50%；k 收紧后临界点同步下移，属参数联动，
        #     非实现改动——条件 5 与条件 4 的**相对顺序**未变。）
        #   本说明如实记录该可达性边界，避免后来者误以为条件 4 恒不生效而删除它。
        #   本闸**不修改** MAX_BUILDUP_NAV_RATIO 的默认值。
        multiplier_limit = current_nav * MAX_SINGLE_ORDER_RATIO * MAX_BUILDUP_SINGLE_ORDER_MULTIPLIER
        if order_value > multiplier_limit:
            return {
                "allowed": False,
                "reason": (
                    f"单笔金额 {order_value:.0f} 超过建仓单笔上限 {multiplier_limit:.0f}"
                    f"（总资产 {current_nav:.0f} × MAX_SINGLE_ORDER_RATIO="
                    f"{MAX_SINGLE_ORDER_RATIO:g} × 倍率 "
                    f"{MAX_BUILDUP_SINGLE_ORDER_MULTIPLIER:g}）"
                ),
            }

        # 条件 6：目标额与总资产的**耦合性**校验（OPEN-2026-0831-02 / E-2）
        #
        # 防的是什么：进度闸（条件 3）只校验「单笔 ≤ 目标额 × TFR」，**不校验
        # 目标额本身是否与总资产成合理比例**。target 一旦被放大（PORTFOLIO 产物
        # 被外部篡改、或组合层权重归一化出错致权重和 > 1），进度闸即被架空——
        # 台账实测 C8（target=1亿 / nav=100万）正是这个形态。
        #
        # 为什么放在**最后**（勿前移，否则会误伤既有守卫）：
        #   条件 3/4/5 的触发顺序已被既有用例逐条钉死（见
        #   TestMultiplierDoesNotShadowExistingGates / TestHardCapStillReachable），
        #   而它们构造的场景（如 target=200万 / nav=100万）**本身就脱钩**。
        #   若把本条件前置，会抢走条件 4 的判定，令那些用例在**实现没坏**的
        #   情况下报红——那是测试参数与实现打架，不是缺陷。放最后则只在
        #   前五道都放行时兜底：目标额异常本身不构成放行理由。
        #
        # 为什么带 5% 容差（MAX_BUILDUP_TARGET_NAV_RATIO=1.05）而非严格 ≤ nav：
        #   见 config.py 该常量的注释（佣金致 nav 逐笔微降，严格判会把分批建仓
        #   的第 2 笔起全部拒掉，重演 OPEN-2026-0828「组合建不了仓」的根因）。
        target_nav_cap = current_nav * MAX_BUILDUP_TARGET_NAV_RATIO
        if target_value > target_nav_cap:
            return {
                "allowed": False,
                "reason": (
                    f"目标持仓额 {target_value:.0f} 与总资产 {current_nav:.0f} 脱钩"
                    f"（上限 总资产 × MAX_BUILDUP_TARGET_NAV_RATIO="
                    f"{MAX_BUILDUP_TARGET_NAV_RATIO:g} = {target_nav_cap:.0f}）——不适用建仓豁免"
                ),
            }

        return {
            "allowed": True,
            "reason": (
                f"建仓豁免：单笔 {order_value:.0f}（总资产闸 {single_order_limit:.0f}"
                f" / 建仓进度闸 {buildup_limit:.0f}），属向目标权重受控建仓"
            ),
        }

    def _check_frequency(self, max_order_frequency: int | None = None) -> bool:
        if max_order_frequency is None:
            max_order_frequency = self._thresholds()[2]
        now = time.time()
        self.last_order_times = [t for t in self.last_order_times if now - t < 1.0]
        return len(self.last_order_times) < max_order_frequency
