"""建仓分批（tranche）守卫（2026-09-06，OPEN-2026-0831-01 收口下半场）。

存在意义
--------
k=2 把单笔上界压到 ``nav × R × k = nav × 20%``，而 ``sync_positions`` 原先对
每个标的**只发一笔全额委托**、无分批。于是「等权组合能否建仓」被反向钳住：

    n_min = ceil(1 / (R × k))
    k=5 → n_min=2   ；  k=2 → n_min=5

即 **n=2/3/4 的等权组合在 k=2 下全部被拒** —— 这正是 OPEN-2026-0828 /
OPEN-2026-0830-04「组合永远无法建仓 → ledger 0 字节 → 绩效归因报告降级」
的根因场景，k 收紧等于把老坑挖回来。当前实测 PORTFOLIO 产物**正是 2 标的
等权**（每只 50% / 50 万 / nav 100 万），故这不是理论风险。

正解是**拆分委托**而非放大 k。本文件锁定该拆分的三条性质：
  ① 守恒 —— Σ 各笔股数 == 拆分前总股数（不多买也不少买）
  ② 整除 —— 每笔股数均为 LOT_SIZE 整数倍（A 股最小单位约束）
  ③ 合规 —— 每笔**含滑点**金额 ≤ 条件 5 上界（否则照样被断路器拒，等于没拆）

⚠️ 为何 ③ 用「含滑点」而非名义金额（实测踩到的坑，勿简化）
------------------------------------------------------------
断路器比较的 ``order_value`` 来自 ``send_order`` 的**成交价**：
``fill_price = price × (1 + SLIPPAGE)``。按名义金额拆分会出现
「名义达标、实际超限」的假安全。实测反例（nav=100万 / 权重 0.5 / 股价 1000）：
    target 50 万 → 500 股 = 5 手；上界 20 万
    按金额拆 n=3 → [2手, 2手, 1手] → 前两笔含滑点 **200,200 > 200,000 被拒**
即组合仍然建不了仓，缺陷只是从"一笔太大"变成"前几笔太大"。
本文件 ``TestSlippageAwareSplit`` 用该反例钉死这条边界。

另一处反直觉（CEO brief 的设想与实测不符，如实记录）：
    brief 设想「50 万拆成 3 笔、约 16.7 万/笔」。但 LOT_SIZE=100 约束下
    500 股（5 手）拆 3 笔只能是 [2,2,1] 手，**做不到 16.7 万/笔**；
    整手约束下最小可行批数是 **5 笔（各 1 手 = 10.01 万）**。
    故测试断言"每笔 ≤ 上界 + 守恒"这类**不变量**，不写死"3 笔"。

变异敏感性（写完必问：缺陷版会不会红）
--------------------------------------
  ① ``compute_tranche_count`` 去掉滑点项 → TestSlippageAwareSplit 转红
  ② 用朴素 ``ceil(金额/上界)`` 代替按手反推     → 同上转红
  ③ ``split_volume_into_tranches`` 残差全压最后一笔 → 守恒仍成立但
     ``test_tranches_are_balanced`` 转红（防前小后大退化）
  ④ 残差不摊（直接丢）                          → ``test_volume_conserved`` 转红
  ⑤ ``ENABLE_BUILDUP_TRANCHE`` 默认改为 off      → TestEndToEnd 转红
  ⑥ 分批后 ``target_value`` 改成单笔金额          → ``test_target_value_unchanged`` 转红
  ⑦ 只改 buy 不分 sell                          → ``test_sell_path_also_tranched`` 转红

⚠️ 未覆盖范围（如实声明，勿当作已验证）：
  真实盘口下的**部分成交 / 撤单重试 / 分批间的行情漂移**均未经实盘验证。
  本文件只能证明"拆分算法正确 + 账本记账一致 + paper 路径可成交"。
"""

from __future__ import annotations

import importlib.util as ilu
import os
import sys

import pytest

pytestmark = [pytest.mark.skill_execution_monitor_engine, pytest.mark.unit]

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(_HERE))
_ENGINE_PATH = os.path.join(_ROOT, "skills", "execution-monitor-engine", "engine.py")


def _load_engine(work_dir: str, monkeypatch):
    """按文件路径加载 engine，并把工作目录隔离到 tmp（防污染真实账户状态）。

    ⚠️ 为何必须先设 ``QUANT_WORK_DIR`` 再加载（实测踩到的坑）：
    engine 在**模块导入时**就用 ``WORK_DIR`` 拼出 ``ACCOUNT_STATE_PATH`` /
    ledger 路径。若先加载再改环境变量，路径已固化，测试会读写真实的
    ``~/workspace/execution/account_state.json`` —— 我上一次运行就因此读到
    生产残留（cash=66,194.97），误把"资金不足"当成实现缺陷。
    """
    monkeypatch.setenv("QUANT_WORK_DIR", work_dir)
    for key in [k for k in list(sys.modules) if k == "scripts" or k.startswith("scripts.")]:
        sys.modules.pop(key, None)
    spec = ilu.spec_from_file_location("exec_engine_tranche", _ENGINE_PATH)
    mod = ilu.module_from_spec(spec)
    sys.modules["exec_engine_tranche"] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def eng(tmp_path, monkeypatch):
    work = str(tmp_path / "work")
    os.makedirs(work, exist_ok=True)
    return _load_engine(work, monkeypatch)


NAV = 1_000_000.0


def _cap(nav: float, eng) -> float:
    """条件 5 上界的不变量口径：nav × R × k（与 circuit_breaker 逐字同源）。"""
    return nav * eng.MAX_SINGLE_ORDER_RATIO * eng.MAX_BUILDUP_SINGLE_ORDER_MULTIPLIER


class TestSplitVolumePureFunction:
    """拆分纯函数：守恒 / 整除 / 均衡 / 边界。"""

    @pytest.mark.parametrize(
        "total,n",
        [(500, 1), (500, 2), (500, 3), (500, 5), (4200, 3), (100, 7), (1000, 3), (1234_00, 9)],
    )
    def test_volume_conserved_and_lot_aligned(self, eng, total, n):
        """核心不变量：Σ 各笔 == 原总数，且每笔均为 LOT_SIZE 整数倍。"""
        parts = eng.split_volume_into_tranches(total, n)
        assert sum(parts) == total, f"拆分不守恒: {parts} 之和 {sum(parts)} != {total}"
        assert parts, "不得返回空列表"
        for v in parts:
            assert v >= eng.LOT_SIZE, f"出现小于 1 手的碎单 {v}"
            assert v % eng.LOT_SIZE == 0, f"{v} 不是 {eng.LOT_SIZE} 的整数倍"

    @pytest.mark.parametrize("total,n", [(500, 3), (4200, 5), (12_300, 4), (700, 2)])
    def test_tranches_are_balanced(self, eng, total, n):
        """各笔差额 ≤ 1 手——防把残差全压最后一笔的退化实现。"""
        parts = eng.split_volume_into_tranches(total, n)
        assert max(parts) - min(parts) <= eng.LOT_SIZE, f"拆分过不均衡: {parts}"

    def test_n1_returns_original(self, eng):
        """n=1 即不分批，原样返回（关闭分批时的等价路径）。"""
        assert eng.split_volume_into_tranches(3700, 1) == [3700]

    def test_zero_volume_returns_empty(self, eng):
        assert eng.split_volume_into_tranches(0, 5) == []

    def test_negative_volume_returns_empty(self, eng):
        assert eng.split_volume_into_tranches(-500, 5) == []

    def test_more_tranches_than_lots_degrades_gracefully(self, eng):
        """手数不足铺满批数时（2 手拆 5 笔）退化为按手逐笔，不产出 0 股空委托。"""
        parts = eng.split_volume_into_tranches(200, 5)
        assert sum(parts) == 200
        assert all(v == eng.LOT_SIZE for v in parts), f"退化路径应为每笔 1 手，实际 {parts}"

    def test_invalid_lot_size_raises(self, eng):
        """lot_size <= 0 属配置非法，须 fail-fast 而非静默整除为 0。"""
        with pytest.raises(ValueError):
            eng.split_volume_into_tranches(500, 3, lot_size=0)


class TestComputeTrancheCount:
    """批数推导：与判据同源，随 R/k/nav 缩放。"""

    def test_derives_from_gate_parameters_not_hardcoded(self, eng):
        """R 或 k 变化时批数须跟随——防写死「3 笔 / 20%」。

        ⚠️ 为何取 px=100（而非 1000）：nav=100万 / px=1000 时单手含滑点
        10.01 万，k=1 的上界只有 10 万 → **单手即超上界**，函数按契约返回 1
        （拆无可拆）。此时 k 与批数不再单调，"越紧批数越多"的直觉失效。
        取 px=100（单手 1.001 万）可保证三档 k 均落在可拆区间。
        实测三档：k=1 → 6 笔 / k=2 → 3 笔 / k=5 → 2 笔。
        """
        px = 100.0
        vol = 5_000  # 50 手 @100 = 50 万
        base = eng.compute_tranche_count(vol, px, NAV)
        tighter = eng.compute_tranche_count(vol, px, NAV, multiplier=1.0)
        looser = eng.compute_tranche_count(vol, px, NAV, multiplier=5.0)
        assert tighter > base > looser, f"倍率收紧批数应单调增多：k=1 → {tighter} / k=2 → {base} / k=5 → {looser}"

    def test_small_volume_needs_no_split(self, eng):
        """小额委托一笔即可，不得无谓拆分。"""
        assert eng.compute_tranche_count(100, 1000.0, NAV) == 1

    def test_result_clamped_to_cap(self, eng):
        """批数硬顶：任何病态参数下都不超过 MAX_TRANCHES_PER_ORDER。"""
        n = eng.compute_tranche_count(1_000_000, 0.01, NAV, max_single_order_ratio=1e-9)
        assert n <= eng.MAX_TRANCHES_PER_ORDER, f"批数 {n} 突破硬顶"

    def test_zero_cap_value_returns_cap(self, eng):
        """R 配成 0（上界为 0）→ 返回硬顶，交断路器拒单，fail-closed 不静默放行。"""
        n = eng.compute_tranche_count(10_000, 10.0, NAV, max_single_order_ratio=0.0)
        assert n == eng.MAX_TRANCHES_PER_ORDER

    def test_single_lot_exceeds_cap_returns_one(self, eng):
        """单手金额本身即超上界（高价股 + 小账户）→ 拆无可拆，返回 1 交断路器裁决。"""
        # 上界 = 10000 × 10% × 2 = 2000；单手 = 100 × 1297.4 × 1.001 ≈ 129,870
        n = eng.compute_tranche_count(300, 1297.40, 10_000.0)
        assert n == 1, "单手即超上界时不应再拆"

    def test_invalid_inputs_return_one(self, eng):
        assert eng.compute_tranche_count(0, 1000.0, NAV) == 1
        assert eng.compute_tranche_count(500, 0.0, NAV) == 1
        assert eng.compute_tranche_count(500, -1.0, NAV) == 1


class TestSlippageAwareSplit:
    """③ 每笔**含滑点**金额须 ≤ 上界——本组是全文件存在的唯一理由。

    朴素按名义金额拆分在此必然翻车，详见模块 docstring 的反例。
    """

    def test_nominal_three_way_split_would_be_rejected(self, eng):
        """反向取证：先证明「按名义金额拆 3 笔」确实会超限（说明防护不是多余的）。"""
        px, cap = 1000.0, _cap(NAV, eng)
        naive = eng.split_volume_into_tranches(500, 3)  # [200, 200, 100]
        overflow = [v for v in naive if v * px * (1 + eng.SLIPPAGE) > cap]
        assert overflow, (
            f"前提失效：本例本应存在含滑点超限的批次（{naive}, 上界 {cap:.0f}），"
            f"若此断言红，说明参数已变，下面的正向用例需重新设计"
        )

    def test_derived_count_keeps_every_tranche_within_cap(self, eng):
        """正向：按本实现的批数拆分后，**每笔含滑点金额**均 ≤ 上界。"""
        px, cap = 1000.0, _cap(NAV, eng)
        vol = 500
        n = eng.compute_tranche_count(vol, px, NAV)
        for v in eng.split_volume_into_tranches(vol, n):
            assert v * px * (1 + eng.SLIPPAGE) <= cap, (
                f"批次 {v} 股含滑点 {v * px * (1 + eng.SLIPPAGE):,.0f} 超过上界 {cap:,.0f}——分批失效，组合仍将建不了仓"
            )

    @pytest.mark.parametrize("px", [10.0, 11.83, 48.20, 71.51, 1000.0, 1297.40, 12345.0])
    def test_within_cap_across_price_range(self, eng, px):
        """跨价格区间不变式：任意股价下 50% 权重委托拆分后每笔都合规。"""
        if px <= 0:
            return
        cap = _cap(NAV, eng)
        lots = int((NAV * 0.5 / px) // eng.LOT_SIZE)
        vol = lots * eng.LOT_SIZE
        if vol <= 0:
            pytest.skip(f"股价 {px} 下 50% 权重不足 1 手，非本组场景")
        n = eng.compute_tranche_count(vol, px, NAV)
        parts = eng.split_volume_into_tranches(vol, n)
        assert sum(parts) == vol
        worst = max(v * px * (1 + eng.SLIPPAGE) for v in parts)
        assert worst <= cap, f"px={px} 最大批次 {worst:,.0f} > 上界 {cap:,.0f}"

    def test_scales_with_nav(self, eng):
        """上界随 nav 缩放 → 同样股数在大账户下批数更少。

        ⚠️ 取 px=100 / 20 万与 200 万两档：px=1000 时 20 万账户的单手金额
        （10.01 万）已超过其 4 万上界 → 两档都退化返回 1，测不出缩放关系。
        取 px=100 后：nav=20万 → 上界 4万 / 单手 1.001万 → max_lots=3 → 17 笔；
        nav=200万 → 上界 40万 → max_lots=39 → 2 笔。
        """
        px, vol = 100.0, 5_000
        small = eng.compute_tranche_count(vol, px, 200_000.0)
        large = eng.compute_tranche_count(vol, px, 2_000_000.0)
        assert small > large, f"nav 越大上界越宽、批数应越少：{small} vs {large}"


class TestSyncPositionsTranche:
    """sync_positions 接线：两条路径都分批，target_value 语义不变。"""

    def test_buy_path_is_tranched(self, eng):
        """n=2 等权 → 买入被拆成多笔，且带批次标识。"""
        orders = eng.PaperExecutor(init_capital=NAV).sync_positions(
            {"600519.SH": 0.5, "000858.SZ": 0.5}, {"600519.SH": 1000.0, "000858.SZ": 1000.0}
        )
        by_code: dict[str, list] = {}
        for o in orders:
            by_code.setdefault(o["code"], []).append(o)
        assert len(by_code) == 2, "两个标的都应产生委托"
        for code, group in by_code.items():
            assert len(group) > 1, f"{code} 未被分批（仍是一笔全额委托）"
            assert [o["tranche_index"] for o in group] == list(range(1, len(group) + 1))
            assert all(o["tranche_total"] == len(group) for o in group)

    def test_target_value_unchanged_by_tranching(self, eng):
        """⚠️ 关键：分批后每笔仍携带**完整** target_value，而非单笔金额。

        断路器条件 3 是「单笔 ≤ 目标额 × TARGET_FILL_RATIO」。若改成单笔金额，
        该闸会退化成恒真（单笔 ≤ 单笔），豁免变成"过了硬顶就无边"。
        """
        nav = NAV
        orders = eng.PaperExecutor(init_capital=nav).sync_positions({"600519.SH": 0.5}, {"600519.SH": 1000.0})
        assert orders, "应有委托"
        for o in orders:
            assert o["target_value"] == pytest.approx(nav * 0.5), (
                f"target_value 应为完整目标额 {nav * 0.5:,.0f}，实际 {o['target_value']:,.0f}——"
                f"若改成单笔金额，建仓进度闸将退化为恒真"
            )

    def test_sell_path_also_tranched(self, eng):
        """卖出路径须同口径分批——防只改 buy 留下口径分叉。"""
        eng.ENABLE_BUILDUP_TRANCHE = True
        ex = eng.PaperExecutor(init_capital=NAV)
        # 持有 5000 股 @100（50 万市值）：单手 1.001 万 << 上界 20 万，
        # 落在**可拆区间**。若用 500 股 @1000，单手即 10.01 万、500 股仅 5 手，
        # 按手反推 max_lots=1 → 拆成 5 笔 1 手；虽仍会分批，但贴近退化边界，
        # 场景表达力差。此处取低价股以稳定覆盖"卖出也分批"这一口径。
        ex.account.positions["600036.SH"] = {
            "volume": 5_000,
            "available_volume": 5_000,
            "avg_cost": 100.0,
        }
        ex.account.available_cash = 0.0
        orders = ex.sync_positions({"600036.SH": 0.0}, {"600036.SH": 100.0})
        assert orders, "减仓应产生卖出委托"
        assert all(o["side"] == "sell" for o in orders)
        assert len(orders) > 1, "卖出路径未分批——与买入口径分叉"
        assert sum(o["volume"] for o in orders) == 5_000, "卖出总量须守恒"
        assert all(o["tranche_total"] == len(orders) for o in orders)

    def test_tranche_disabled_yields_single_order_per_code(self, eng):
        """开关关闭 → 退回原行为（每标的 1 笔），保证可回滚。"""
        eng.ENABLE_BUILDUP_TRANCHE = False
        orders = eng.PaperExecutor(init_capital=NAV).sync_positions({"600519.SH": 0.5}, {"600519.SH": 1000.0})
        assert len(orders) == 1, f"开关关闭时应为 1 笔，实际 {len(orders)}"
        assert orders[0]["tranche_total"] == 1


class TestEndToEnd:
    """端到端：n=2 等权组合在 k=2 下**真的能建仓**（原根因场景）。"""

    def test_equal_weight_n2_builds_under_k2(self, eng):
        """核心验收：分批后 n=2 等权组合能成交（非全拒）。

        对照：分批关闭时同场景 0/2 全拒（见下一条断言所在用例）。
        """
        ex = eng.PaperExecutor(init_capital=NAV)
        orders = ex.sync_positions({"600519.SH": 0.5, "000858.SZ": 0.5}, {"600519.SH": 1000.0, "000858.SZ": 1000.0})
        ok = 0
        rejects: list[str] = []
        for o in orders:
            r = ex.send_order(
                code=o["code"],
                side=o["side"],
                volume=o["volume"],
                price=o["price"],
                target_value=o.get("target_value"),
            )
            if r.get("success"):
                ok += 1
            else:
                rejects.append(r.get("error", ""))
        assert ok > 0, f"n=2 等权组合一笔都未成交——OPEN-2026-0828 根因场景重现。拒绝原因: {rejects[:3]}"
        # 不得因「单笔超限」被拒（那说明分批没生效）；资金不足属另一类约束，允许
        gate_rejects = [e for e in rejects if "单笔" in e or "建仓" in e]
        assert not gate_rejects, f"仍存在被单笔闸拒绝的委托，分批未生效: {gate_rejects[:3]}"
        assert ex.account.positions, "应有持仓落地"

    def test_tranche_disabled_still_blocked(self, eng):
        """反向断言：分批关闭时 n=2 等权仍被拒——守卫「关闭即退回原行为」。

        ⚠️ 本条是防「把分批做成永不生效的空壳」的关键对照：
        若哪天分批逻辑被写坏成恒不拆分，上面的正向用例会红、本条仍绿，
        两条一起才能定位「是拆分坏了」还是「是判据变了」。
        """
        eng.ENABLE_BUILDUP_TRANCHE = False
        ex = eng.PaperExecutor(init_capital=NAV)
        orders = ex.sync_positions({"600519.SH": 0.5, "000858.SZ": 0.5}, {"600519.SH": 1000.0, "000858.SZ": 1000.0})
        assert len(orders) == 2, f"关闭分批时应为每标的 1 笔，实际 {len(orders)}"
        ok = 0
        for o in orders:
            r = ex.send_order(
                code=o["code"],
                side=o["side"],
                volume=o["volume"],
                price=o["price"],
                target_value=o.get("target_value"),
            )
            if r.get("success"):
                ok += 1
        assert ok == 0, "分批关闭时 n=2 等权（单标的 50% > 上界 20%）应全部被拒"

    def test_ledger_records_every_tranche(self, eng):
        """账本记账一致性：n 笔委托 → n 条成交记录，股数守恒。

        分批的次生风险是"账本漏记或多记"，本条把它钉住。
        """
        ex = eng.PaperExecutor(init_capital=NAV)
        orders = ex.sync_positions({"600519.SH": 0.4, "000858.SZ": 0.4}, {"600519.SH": 1000.0, "000858.SZ": 1000.0})
        ok = 0
        for o in orders:
            r = ex.send_order(
                code=o["code"],
                side=o["side"],
                volume=o["volume"],
                price=o["price"],
                target_value=o.get("target_value"),
            )
            if r.get("success"):
                ok += 1
        assert ok == len(orders), f"应全部成交（0.4/0.4 留足现金），实际 {ok}/{len(orders)}"

        from scripts.paper_ledger import read_paper_trades

        records = read_paper_trades(ex.ledger_path)
        assert len(records) == ok, f"账本记录数 {len(records)} != 成交笔数 {ok}"

        by_code: dict[str, int] = {}
        for rec in records:
            by_code[rec.code] = by_code.get(rec.code, 0) + rec.shares
        for code, ordered in (("600519.SH", None), ("000858.SZ", None)):
            planned = sum(o["volume"] for o in orders if o["code"] == code)
            assert by_code.get(code, 0) == planned, (
                f"{code} 账本 {by_code.get(code, 0)} 股 != 委托 {planned} 股——分批导致记账漂移"
            )


class TestConfigConstants:
    """新增配置常量存在性与默认值（删即失败）。"""

    def test_constants_exist(self, eng):
        for name in ("ENABLE_BUILDUP_TRANCHE", "MAX_TRANCHES_PER_ORDER"):
            assert hasattr(eng, name), f"engine 未导入常量 {name}"

    def test_defaults_are_safe(self, eng):
        assert eng.ENABLE_BUILDUP_TRANCHE is True, "分批默认应开启（否则 k=2 下少标的组合无法建仓）"
        assert eng.MAX_TRANCHES_PER_ORDER == 20
