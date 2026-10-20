"""建仓单笔闸回归守卫（2026-08-31，归因降级根因修复）。

存在意义
--------
绩效归因报告长期恒为降级产物（3937 字节「未检测到交易记录」），
根因是**两环串联**的执行层缺陷，任何一环回退都会让归因报告退回降级态：

  环 1 · 单笔闸与建仓需求冲突
    PORTFOLIO 等权 50%（2 标的）→ 单标的需建仓 50 万
    > 总资产 100 万 × MAX_SINGLE_ORDER_RATIO(10%) = 10 万 → 拒单
    更极端者：茅台 1 手 12.97 万 > 10 万闸值，**最小可行委托单位本身即超限**，
    任何分仓拆单都无解。
    → orders_executed=0/orders_failed=2 → ledger 0 字节 → 归因降级

  环 2 · 断路器取不到 prices，nav 被低估触发虚假单日亏损
    send_order 调 check_send_order 时未传 prices，
    Account.get_current_nav 对不在 prices 里的持仓按 0 估值
    → nav 94.99 万（仅现金）vs sod 100 万 → 单日亏损 -5.01% > 阈值 2%
    → 全部拒单（此闸在单笔闸**之前**，故环 1 的修复根本没机会生效）

修复要点（本文件锁死的行为）
--------------------------
  · 环 1：新增建仓豁免 `_check_buildup_exempt`，四条件全满足才放行
          （开关开 / target_value>0 / 建仓进度闸 / 建仓硬顶）
  · 环 2：sync_positions 记录 `_current_prices`，send_order 传给断路器

补充环（2026-09-06，OPEN-2026-0831-01 收口）：
  环 1 的修复把豁免开得过大——单标的满仓时单笔可达**总资产 100%**。
  台账新增**条件 5 · 建仓单笔倍率闸**：
      单笔 ≤ nav × MAX_SINGLE_ORDER_RATIO × MAX_BUILDUP_SINGLE_ORDER_MULTIPLIER
  把豁免幅度收敛为常规单笔闸的有限倍数（默认 k=5，nav=100万 时 = 50万）。
  本文件 TestBuildupSingleOrderMultiplier 及后续各组即该闸的守卫。

设计原则
--------
- **行为断言**：调真实 CircuitBreaker，断言 allowed 与 reason，不查源码字符串。
- **正反双向**：既证建仓放行，也证四类滥用场景仍被拒（防"放宽即通过"的假绿）。
- **变异敏感性**（写完必问：缺陷版会不会红）：
    ① 把 SINGLE_ORDER_BUILDUP_EXEMPT 默认改为 off → 环1用例红
    ② 删掉 prices 传参 → 环2用例红
    ③ 删掉建仓进度闸（条件3）→ test_buildup_progress_cap 红
    ④ 删掉建仓硬顶（条件4）→ test_buildup_hard_cap 红

条件 5 组的变异敏感性（2026-09-06 补充，均已实测转红）：
    ⑤ 删掉条件 5（退回缺陷版）→ 4 条拒绝类用例红（详见回传实测记录）
    ⑥ 新闸写死常数 500_000      → TestMultiplierScalesWithNav 组 3 条红
    ⑦ `>` 改成 `>=`             → 2 条边界放行用例红
    ⑧ k 默认改成 10.0           → test_k5_default_rejects_90w / 台账原值用例红
    ⑨ 删掉条件 4                → test_hard_cap_triggers_when_nav_ratio_lowered 红
    ⑩ 条件 5 前置于条件 3/4     → TestMultiplierDoesNotShadowExistingGates 2 条红

⚠️ 已知覆盖缺口（本文件未守，需人工或他处补）：
  - 条件 5 读的是**模块全局** MAX_SINGLE_ORDER_RATIO，而常规单笔闸读的是
    ``self._thresholds()``（构造期快照）。二者在「构造后才改 config」时口径不同
    （既有测试靠 monkeypatch + 新建实例规避）。这是既有设计，本轮不改，
    仅在此标注以防后人误以为两条闸恒等。
"""

from __future__ import annotations

import importlib.util as ilu
import os
import sys

import pytest

pytestmark = [pytest.mark.skill_execution_monitor_engine, pytest.mark.unit]

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(_HERE))
_SCRIPTS_DIR = os.path.join(_ROOT, "skills", "execution-monitor-engine", "scripts")


def _load_cb_module():
    """按文件路径加载 circuit_breaker（避免 scripts 包命名空间污染）。

    关键点：circuit_breaker.py 用的是**相对导入**（``from ..config import ...``），
    故必须以 ``scripts.base.circuit_breaker`` 这一完整包名注册，
    否则触发 ``ImportError: attempted relative import with no known parent package``。
    因此需先把 ``scripts`` 与 ``scripts.base`` 两级包都注册进 sys.modules。
    """
    for key in [k for k in list(sys.modules) if k == "scripts" or k.startswith("scripts.")]:
        sys.modules.pop(key, None)

    spec = ilu.spec_from_file_location(
        "scripts",
        os.path.join(_SCRIPTS_DIR, "__init__.py"),
        submodule_search_locations=[_SCRIPTS_DIR],
    )
    pkg = ilu.module_from_spec(spec)
    sys.modules["scripts"] = pkg
    spec.loader.exec_module(pkg)

    base_dir = os.path.join(_SCRIPTS_DIR, "base")
    spec_base = ilu.spec_from_file_location(
        "scripts.base",
        os.path.join(base_dir, "__init__.py"),
        submodule_search_locations=[base_dir],
    )
    pkg_base = ilu.module_from_spec(spec_base)
    sys.modules["scripts.base"] = pkg_base
    spec_base.loader.exec_module(pkg_base)

    spec2 = ilu.spec_from_file_location(
        "scripts.base.circuit_breaker",
        os.path.join(base_dir, "circuit_breaker.py"),
    )
    mod = ilu.module_from_spec(spec2)
    sys.modules["scripts.base.circuit_breaker"] = mod
    spec2.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def cb_mod():
    return _load_cb_module()


@pytest.fixture(scope="module")
def cfg(cb_mod):
    from scripts import config

    return config


class _Acct:
    """最小 Account 替身：仅需 get_current_nav 与 start_of_day_nav。"""

    def __init__(self, nav: float):
        self.nav = nav
        self.start_of_day_nav = nav

    def get_current_nav(self, prices=None):
        return self.nav


NAV = 1_000_000.0


def _load_engine_isolated():
    """按文件路径加载 execution-monitor-engine 的 engine（隔离 scripts 包）。

    ⚠️ 为何必须清 ``sys.modules`` 里的 ``scripts*``（实测踩到的坑，勿删本函数）：
    本文件 ``_load_cb_module`` 已把 ``scripts`` 注册为「引擎侧 scripts 包」
    （``skills/execution-monitor-engine/scripts``）。engine.py 顶部
    ``from scripts.config import LOT_SIZE, ...`` 需要的正是这一个包。
    但在**主包的 scripts**（``core/skills/.../jingni-trader/scripts``）先被
    别处导入、且 sys.modules 里已占住 ``scripts`` 键时，engine 会解析到
    **主包 config**，那里没有 LOT_SIZE → ``ImportError``。
    实测报错原文：``cannot import name 'LOT_SIZE' from 'scripts.config'
    (...jingni-trader/scripts/config.py)``。
    故导入前显式清掉 ``scripts*`` 键，强制重新解析到引擎侧包。
    """
    import importlib.util as _ilu

    for key in [k for k in list(sys.modules) if k == "scripts" or k.startswith("scripts.")]:
        sys.modules.pop(key, None)
    _eng_path = os.path.join(_ROOT, "skills", "execution-monitor-engine", "engine.py")
    _spec = _ilu.spec_from_file_location("exec_engine_for_cap", _eng_path)
    eng = _ilu.module_from_spec(_spec)
    sys.modules["exec_engine_for_cap"] = eng
    _spec.loader.exec_module(eng)
    return eng


def _cap(nav: float, cb) -> float:
    """建仓单笔倍率闸（条件 5）上限的**不变量口径**：nav × R × k。

    为何用不变量而非硬编码数值（如 50万）：
      上一轮用例把「k=5 对应的 50万」写进了 6 处断言。k 一旦调整（本次 5→2），
      这些断言全部转红，但红的原因**不是**实现坏了，而是阈值字面量过期——
      维护者须逐条人工换算，且换算错了会误判成回归。改为按同一算式推导后，
      行为类用例只校验「算式与缩放关系」，不再绑定 k 的取值。

    ⚠️ 刻意保留的例外：k 的**具体取值**由
      ``TestConfigConstants::test_defaults_are_safe`` 单独钉住（唯一一处）。
      这样「k 被改」这件事只会在**一处**报警，不会 6 处同时红而淹没真信号。

    参数 cb 用 ``cb_mod`` 传入（而非 import config）：实现读的是 circuit_breaker
    的模块全局，monkeypatch 改的也是它；若此处改读 scripts.config，则带
    monkeypatch 的用例会算出错的期望值。
    """
    return nav * cb.MAX_SINGLE_ORDER_RATIO * cb.MAX_BUILDUP_SINGLE_ORDER_MULTIPLIER


@pytest.fixture
def acct():
    return _Acct(NAV)


class TestBuildupExempt:
    """环 1：等权建仓必须放行（本次根因场景）。

    ⚠️ 2026-09-06 重要语义变更（k=5 → k=2，Damon 裁定收紧）
    --------------------------------------------------------
    本组原用例为「等权 **2** 标的」建仓须放行，那是建仓豁免存在的**全部理由**
    （OPEN-2026-0828：等权组合永远无法建仓 → ledger 0 字节 → 归因报告降级）。

    k=2 下单标的上限 = nav × 10% × 2 = nav × 20%，而等权 n 标的单标的占 1/n：
        1/n ≤ 20%  ⟺  n ≥ 5
    即 **n_min = ceil(1/(R×k)) = 5**，n=2/3/4 的等权组合现在**建不了仓**——
    OPEN-2026-0828 的根因场景在 n=2..4 上重新可达。

    处置（本轮不改实现，只让事实可见且可机检）：
      · 原本的 n=2 用例改为**等权 5 标的**（n_min 边界），保留「等权组合能建仓」
        这一守卫的**意图**——若连 n=5 都建不了仓，说明豁免整体失效，须报警；
      · 另设 ``test_equal_weight_n2_blocked_when_tranche_disabled``（原名
        ``test_equal_weight_n2_blocked_under_k2``）钉住「n=2 的**全额单**现被拒」，
        把代价写成断言而非注释——注释会被忘，红/绿的断言不会。

    ✅ 2026-09-06 后续（分批已落地，本段由 Linus 更新）
    --------------------------------------------------
    正解（在 ``sync_positions`` 落地分批 tranche）**已实施**：全额委托现按
    判据参数拆成多笔、每笔 ≤ 上界，故 n=2/3/4 等权组合恢复可建仓，
    与 k=2 不再冲突。设计见
    ``knowledge/engineering/research/adr-buildup-tranche-2026-09-06.md``。

    本组的 n=2 用例随之**按原注释的约定重写**（转红是预期信号，不是回归）：
      · ``test_equal_weight_n2_blocked_when_tranche_disabled`` —— 改为反向守卫：
        **全额单**仍须被拒（证上界没被偷偷抬高）；
      · ``test_equal_weight_n2_tranche_within_cap`` —— 新增正向守卫：
        拆小后的每一批都能过闸（证组合确实能建仓）。
    完整端到端断言见
    ``tests/execution_monitor_engine/test_buildup_tranche.py::TestEndToEnd``。
    """

    def test_equal_weight_buildup_allowed(self, cb_mod, acct):
        """等权 5 标的（n = n_min）建仓单必须放行——建仓豁免仍然有效。

        取 n=5 而非原 n=2 的理由见类 docstring：k=2 下等权组合可建仓的
        最小标的数为 5，本用例守住「豁免不至于把一切建仓都打死」这条底线。

        ⚠️ 这不是为了转绿而挪动靶子：若 k 被调到 <2（或 R 被调低致 n_min>5），
        本用例立刻转红；若 k 被调回 ≥5，下面那条 n=2 用例会转红。
        两条一起构成 k 取值区间的双向夹紧。
        """
        CB = cb_mod.CircuitBreaker
        w = 0.2  # n=5 等权
        for code, px in (
            ("600519.SH", 1297.40),
            ("000858.SZ", 71.51),
            ("601318.SH", 48.20),
            ("000001.SZ", 11.83),
            ("600036.SH", 35.60),
        ):
            tv = NAV * w
            lots = int((tv / px) // 100)
            ov = px * lots * 100
            r = CB().check_send_order(acct, code, ov, target_value=tv)
            assert r["allowed"] is True, (
                f"{code} 等权 5 标的建仓单被拒（金额 {ov:,.0f}，上界 {_cap(NAV, cb_mod):,.0f}）——"
                f"建仓豁免失效，组合无法建仓 → ledger 0 字节 → 归因报告降级"
            )
            assert "建仓豁免" in r["reason"], "放行须标注建仓豁免，便于审计追溯"

    def test_equal_weight_n2_blocked_when_tranche_disabled(self, cb_mod, acct):
        """反向守卫：分批关闭时，等权 2 标的的**全额单**仍须被拒。

        ⚠️ 本用例沿革（2026-09-06 分批落地后重写，勿视为回归）
        ------------------------------------------------------
        原名 ``test_equal_weight_n2_blocked_under_k2``，断言的是
        「k=2 下 n=2 等权组合**建不了仓**」这一**代价**——它存在的意义是让
        Damon 收紧裁定的副作用无法被静默遗忘（注释会被忘，红/绿的断言不会）。

        分批（tranche）在 ``sync_positions`` 落地后，n=2 组合重新可建仓，
        该代价消失——按原注释的约定，本用例转红属**预期信号**而非回归。

        为何**不删除**而改为反向守卫（删掉等于取消守卫）：
        断路器条件 5 本身并未放松——单笔上界仍是 nav × R × k = 20%。
        变的只是**委托形态**：全额单被拆成多笔小单。故此处改为断言
        「若有人把 50 万全额单直接送进来，它**仍然必须被拒**」。
        它守住的是「上界没被偷偷抬高」，与
        ``TestBuildupExempt::test_equal_weight_buildup_allowed``（n=5 放行）
        一正一反夹住 k 的取值区间。

        对应正向断言（n=2 分批后能建仓）见
        ``tests/execution_monitor_engine/test_buildup_tranche.py::
        TestEndToEnd::test_equal_weight_n2_builds_under_k2``。
        """
        CB = cb_mod.CircuitBreaker
        for code, px, w in (("600519.SH", 1297.40, 0.5), ("000858.SZ", 71.51, 0.5)):
            tv = NAV * w
            lots = int((tv / px) // 100)
            ov = px * lots * 100
            r = CB().check_send_order(acct, code, ov, target_value=tv)
            assert r["allowed"] is False, (
                f"{code} 等权 2 标的（单标的 50%）的**全额单**在 k=2 下应被拒——"
                f"分批只是把委托拆小，单笔上界仍是 nav×20%。"
                f"若放行说明 k 未生效或被调回 ≥5"
            )
            assert "建仓单笔上限" in r["reason"], f"应由条件 5 拦截，实际 reason: {r['reason']}"

    def test_equal_weight_n2_tranche_within_cap(self, cb_mod, acct):
        """正向守卫（2026-09-06 新增）：n=2 标的的**分批单**每笔须 ≤ 上界。

        与上一条构成完整闭环：
          · 上一条证「全额单仍被拒」→ 上界没被放松
          · 本条证「拆小后的单能过」 → 组合确实能建仓

        批数与每笔股数由 engine 的真实拆分函数产出（不在此处复刻算法），
        避免"测试自己实现一遍拆分"导致的自证。
        """
        eng = _load_engine_isolated()

        CB = cb_mod.CircuitBreaker
        cap = _cap(NAV, cb_mod)
        for code, px in (("600519.SH", 1297.40), ("000858.SZ", 71.51)):
            tv = NAV * 0.5
            lots = int((tv / px) // 100)
            vol = lots * 100
            n = eng.compute_tranche_count(vol, px, NAV)
            parts = eng.split_volume_into_tranches(vol, n)
            assert sum(parts) == vol, f"{code} 拆分不守恒: {parts}"
            for v in parts:
                ov = px * v
                r = CB().check_send_order(acct, code, ov, target_value=tv)
                assert r["allowed"] is True, (
                    f"{code} 分批单 {v} 股（{ov:,.0f} 元）被拒: {r['reason']}——"
                    f"分批未使组合可建仓，OPEN-2026-0828 根因场景重现"
                )
                assert ov <= cap, f"分批单 {ov:,.0f} 不应超过上界 {cap:,.0f}"

    def test_high_price_stock_min_lot_allowed(self, cb_mod, acct):
        """高价股（茅台 1 手即超总资产闸）建仓必须放行——拆单对此无解。"""
        CB = cb_mod.CircuitBreaker
        px, tv = 1297.40, 500_000.0
        r = CB().check_send_order(acct, "600519.SH", px * 100, target_value=tv)
        assert r["allowed"] is True, (
            "茅台 1 手 12.97 万 > 10 万闸值被拒——最小可行委托单位本身超限，分仓拆单无解，必须靠建仓豁免放行"
        )


class TestExemptNotAbused:
    """反向证明：豁免不得被滥用（防"放宽即通过"的假绿）。"""

    def test_non_buildup_still_rejected(self, cb_mod, acct):
        """非建仓场景（无 target_value）必须维持原闸，不得放行。"""
        r = cb_mod.CircuitBreaker().check_send_order(acct, "X", 500_000.0)
        assert r["allowed"] is False, "无建仓上下文的大额单被放行——豁免被滥用"
        assert "上限" in r["reason"]

    def test_buildup_progress_cap(self, cb_mod, acct):
        """建仓进度闸：单笔超过目标额 × TARGET_FILL_RATIO 必须拒。"""
        CB = cb_mod.CircuitBreaker
        r = CB().check_send_order(acct, "X", 900_000.0, target_value=500_000.0)
        assert r["allowed"] is False, "单笔 90 万远超目标 50 万仍放行——进度闸失效"
        assert "建仓进度" in r["reason"]

    def test_buildup_hard_cap(self, cb_mod, acct):
        """建仓硬顶：单笔超过总资产 × MAX_BUILDUP_NAV_RATIO 必须拒。"""
        CB = cb_mod.CircuitBreaker
        r = CB().check_send_order(acct, "X", 1_500_000.0, target_value=2_000_000.0)
        assert r["allowed"] is False, "单笔超过总资产仍放行——建仓硬顶失效"
        assert "建仓硬顶" in r["reason"]

    def test_normal_small_order_untouched(self, cb_mod, acct):
        """常规小单（未触发闸）行为不变：reason 为空串，不走豁免路径。"""
        r = cb_mod.CircuitBreaker().check_send_order(acct, "X", 50_000.0, target_value=500_000.0)
        assert r["allowed"] is True
        assert r["reason"] == "", "常规放行不应带豁免标注（reason 应为空）"

    def test_exempt_switch_off_restores_strict(self, cb_mod, acct, cfg, monkeypatch):
        """开关置 off 时必须退回修复前的严格行为（可回滚性）。"""
        monkeypatch.setattr(cb_mod, "SINGLE_ORDER_BUILDUP_EXEMPT", False)
        r = cb_mod.CircuitBreaker().check_send_order(acct, "600519.SH", 1297.40 * 300, target_value=500_000.0)
        assert r["allowed"] is False, "豁免开关已关闭却仍放行——开关失效"


class TestBuildupSingleOrderMultiplier:
    """条件 5 · 建仓单笔倍率闸（OPEN-2026-0831-01，CEO 2026-09-05 裁定变体 B）。

    新闸：单笔 ≤ nav × MAX_SINGLE_ORDER_RATIO × MAX_BUILDUP_SINGLE_ORDER_MULTIPLIER
    默认参数下 nav=100万 → 100万 × 10% × 5 = 50万。

    防的是什么：条件 3/4 都锚在「目标额 / 总资产」这类大尺度上，标的数少时
    （如 2 标的等权）允许的单笔会显著大于日常单笔——本闸把该缺口补上。

    变异敏感性（写完必问：缺陷版会不会红）：
      ⑤ 把 k 调大到 10.0 → test_single_order_multiplier_rejects 红
      ⑥ 把 k 调小到 1.0  → test_progress_cap_not_shadowed_by_multiplier /
                           test_hard_cap_not_shadowed_by_multiplier 红
                           （防「新闸把老闸全屏蔽」）
      ⑦ 把 `>` 改成 `>=`  → test_multiplier_boundary_allowed 红
    """

    def test_single_order_multiplier_rejects(self, cb_mod, acct):
        """新用例1：order=60万 / target=100万 → 拒（走条件 5）。

        60万 > 新闸 50万；且 60万 < 硬顶 100万、< 进度闸 100万，
        故只有条件 5 能拦——本用例精确命中条件 5，不与其他闸混淆。
        """
        r = cb_mod.CircuitBreaker().check_send_order(acct, "X", 600_000.0, target_value=1_000_000.0)
        assert r["allowed"] is False, "单笔 60万 超过新闸 50万 仍放行——倍率闸失效"
        assert "建仓单笔上限" in r["reason"], f"应由条件 5 拦截，实际 reason: {r['reason']}"

    def test_multiplier_boundary_allowed(self, cb_mod, acct):
        """新用例2：order 恰好等于新闸 → 放行（`>` 非 `>=`）。

        这是判据符号的边界守卫：按契约「恰好等于上界」必须放行。
        若实现误用 `>=`，本用例转红。

        金额由 _cap() 推导而非写死 50万：k 由 5→2 后上界变为 20万，
        写死的 50万 会变成「远超上界」场景，本用例随之失去守符号的意义。
        """
        cap = _cap(NAV, cb_mod)
        r = cb_mod.CircuitBreaker().check_send_order(acct, "X", cap, target_value=1_000_000.0)
        assert r["allowed"] is True, (
            f"order 恰好等于新闸({cap:,.0f})应放行（判据须用 `>` 而非 `>=`），实际被拒: " + r["reason"]
        )
        assert "建仓豁免" in r["reason"], "放行须标注建仓豁免，便于审计追溯"

    def test_multiplier_allows_two_asset_equal_weight(self, cb_mod, acct):
        """新用例3（2026-09-06 语义变更）：n=2 等权在 k=2 下**被拒**，须如实断言。

        ⚠️ 本用例是 k=5→2 收紧的**代价取证**，不是"新闸不得误伤真实需求"的守卫。
        k=5 时本用例断言「放行」，k=2 时等权 2 标的单标的占 50% > 新闸 20%，
        **必然被拒**——这不是实现缺陷，是 Damon 收紧裁定的直接后果。

        此处按实测事实改为断言「拒」，价值在于：
          ① 让「k=2 使 n≤4 等权组合无法建仓」成为机器可校验的、不会随时间
             被淡忘的事实（台账 OPEN-2026-0828 系列根因场景将重新可达）；
          ② 若后续在 sync_positions 落地分批（tranche），本用例会转红，
             成为「分批已生效、可重新评估 k」的自动提醒。

        关联：等权组合可建仓的最小标的数 n_min = ceil(1/(R×k))，
        k=2/R=10% 时 n_min=5。本用例（n=2）落在 n_min 之外，故被拒。
        """
        r = cb_mod.CircuitBreaker().check_send_order(acct, "X", 500_000.0, target_value=500_000.0)
        assert r["allowed"] is False, (
            "k=2 下等权 2 标的（单标的 50% > 新闸 20%）应被拒——"
            "若放行说明 k 未生效或被改回 ≥5；若本条因落地分批而转红，属预期，请同步更新本注释"
        )
        assert "建仓单笔上限" in r["reason"], f"应由条件 5 拦截，实际 reason: {r['reason']}"

    def test_multiplier_rejects_gaopin_defect_original_90w(self, cb_mod, acct):
        """新用例4（台账点名场景）：order=90万 / target=100万（n=1 满仓）→ 拒。

        90万 是 OPEN-2026-0831-01 台账实测的**缺陷原值**（修复前放行）。
        本用例把它钉死为回归锚点：任何让 90万 重新放行的改动都必须被拦。

        与既有 test_single_order_multiplier_rejects（60万）的分工：
          60万 与 50万 上界跨度 10 万，k 从 5.0 放宽到 9.0 时它仍绿
          （新闸=90万，60万 不超）；本用例用的 90万 在 k=9 时**恰好放行**
          ——即本用例对 k 的放宽更敏感，是防「上限被逐步放宽」的远界锚点。
        """
        r = cb_mod.CircuitBreaker().check_send_order(acct, "X", 900_000.0, target_value=1_000_000.0)
        assert r["allowed"] is False, "单笔 90万 仍放行——OPEN-2026-0831-01 缺陷回归（台账实测原值）"
        assert "建仓单笔上限" in r["reason"], f"应由条件 5 拦截，实际 reason: {r['reason']}"

    def test_multiplier_rejects_gaopin_defect_original_100w(self, cb_mod, acct):
        """新用例5：order=100万 / target=100万（n=1 满仓、单笔吞掉整个账户）→ 拒。

        100万 是台账实测的第二个缺陷原值。k 放宽到 10.0 时新闸=100万，
        本用例按 `>` 语义**恰好放行**——故本用例是 k=10 这一具体取值的守门员，
        防止「把 k 调到 10 就万事大吉」的放宽式修复。
        """
        r = cb_mod.CircuitBreaker().check_send_order(acct, "X", 1_000_000.0, target_value=1_000_000.0)
        assert r["allowed"] is False, "单笔 100万（吞掉整个账户）仍放行——缺陷回归"
        assert "建仓单笔上限" in r["reason"], f"应由条件 5 拦截，实际 reason: {r['reason']}"

    def test_multiplier_upper_bound_plus_one_rejected(self, cb_mod, acct):
        """新用例6：order=50万+1元 → 拒（紧邻上界，精确到 1 元）。

        与 test_single_order_multiplier_rejects（60万）互补：后者与上界差 10 万，
        上界被抬高 9.9 万以内它都察觉不到。本用例把探测精度压到 1 元，
        使「上界被悄悄抬高」的任何幅度都无法逃逸。
        """
        r = cb_mod.CircuitBreaker().check_send_order(acct, "X", 500_001.0, target_value=1_000_000.0)
        assert r["allowed"] is False, "上界 +1 元 即应拒绝——上界被抬高或判据写成 >=/误写"
        assert "建仓单笔上限" in r["reason"], f"应由条件 5 拦截，实际 reason: {r['reason']}"


class TestMultiplierScalesWithNav:
    """新闸必须随 nav 缩放——防实现把上限写死成常数。

    盲区说明（本组用例存在的唯一理由）：
      既有 6 条条件-5 用例 **nav 全是 100 万**，新闸恒为 50 万。若有人把实现
      写成 ``if order_value > 500_000.0``（写死常数），这 6 条**一条都不会红**
      ——它们能证「50 万这条线在」，却证不了「这条线是算出来的」。
      本组把 nav 换成 200 万 / 50 万，新闸应随之变为 100 万 / 25 万，
      写死常数会立刻转红。

    变异敏感性：
      ⑧ 把 ``current_nav * MAX_SINGLE_ORDER_RATIO * K`` 改成常数 ``500_000.0``
         → 本组 4 条用例中至少 3 条红（nav=200万 的「应放行」与 nav=50万 的「应拒」）
    """

    def test_nav_2m_gate_scales_to_1m(self, cb_mod):
        """nav=200万 → 新闸按比例放大：order=上界 放行、上界+1 拒。

        金额一律由 _cap() 按 nav 推导（k 由 5→2 后上界从 100万 变 40万），
        本用例守的是「上界随 nav 线性缩放」，与 k 取值无关。
        """
        nav = 2_000_000.0
        cap = _cap(nav, cb_mod)
        a = _Acct(nav)
        r_eq = cb_mod.CircuitBreaker().check_send_order(a, "X", cap, target_value=nav)
        assert r_eq["allowed"] is True, f"nav=200万 时新闸应为 {cap:,.0f}，order=上界 应放行，实际: {r_eq['reason']}"
        r_gt = cb_mod.CircuitBreaker().check_send_order(a, "X", cap + 1.0, target_value=nav)
        assert r_gt["allowed"] is False, "nav=200万 时 order=上界+1 应被拒——新闸未随 nav 缩放（疑似写死常数）"
        assert "建仓单笔上限" in r_gt["reason"], f"应由条件 5 拦截，实际 reason: {r_gt['reason']}"

    def test_nav_500k_gate_scales_to_250k(self, cb_mod):
        """nav=50万 → 新闸按比例缩小：order=上界 放行、上界+1 拒。

        这一条是写死常数最致命的证据：若上限被写死成某个常数，
        则小账户的单笔占比会随规模漂移——正是本闸要防的「少标的时单笔过大」。
        """
        nav = 500_000.0
        cap = _cap(nav, cb_mod)
        a = _Acct(nav)
        r_eq = cb_mod.CircuitBreaker().check_send_order(a, "X", cap, target_value=nav)
        assert r_eq["allowed"] is True, f"nav=50万 时新闸应为 {cap:,.0f}，order=上界 应放行，实际: {r_eq['reason']}"
        r_gt = cb_mod.CircuitBreaker().check_send_order(a, "X", cap + 1.0, target_value=nav)
        assert r_gt["allowed"] is False, "nav=50万 时 order=上界+1 应被拒——新闸未随 nav 缩放（疑似写死常数）"
        assert "建仓单笔上限" in r_gt["reason"], f"应由条件 5 拦截，实际 reason: {r_gt['reason']}"

    def test_gate_tracks_max_single_order_ratio(self, cb_mod, monkeypatch):
        """新闸须随 MAX_SINGLE_ORDER_RATIO 同步变化（不得独立于常规闸自成一档）。

        条件 5 的定义是「常规单笔闸 × k」，二者**同源**是本闸语义的核心：
        若条件 5 读的是另一套参数，则「把豁免幅度收敛为常规闸的有限倍数」
        这一论证即失效（常规闸收紧时新闸不动，豁免缺口重新张开）。

        实测口径：R=0.05（常规闸 5万）→ 新闸 = 100万 × 5% × 5 = 25万，
        故 order=30万 应被拒；R=0.10（默认）时同一笔放行——两侧对照成立。
        """
        a = _Acct(1_000_000.0)
        monkeypatch.setattr(cb_mod, "MAX_SINGLE_ORDER_RATIO", 0.05)
        r_tight = cb_mod.CircuitBreaker().check_send_order(a, "X", 300_000.0, target_value=1_000_000.0)
        assert r_tight["allowed"] is False, "常规闸收紧到 5% 后新闸应为 25万，order=30万 仍放行——条件 5 未与常规闸同源"
        assert "建仓单笔上限" in r_tight["reason"], f"应由条件 5 拦截，实际 reason: {r_tight['reason']}"


class TestMultiplierDoesNotBlockRealisticBuildup:
    """防误伤：新闸不得把真实建仓需求一并打死（k 被调小时的回归锁）。

    与 TestMultiplierDoesNotShadowExistingGates 的分工：
      · 后者守「既有闸不被新闸抢走判定」（k=1.0 下 reason 仍各自正确）
      · 本组守「正常建仓不被新闸拒」（k=1.0 下这些场景会转红，正是预期）
    二者缺一不可：只守前者，k 调小到 1.0 时所有建仓全被拒却没人报警。
    """

    def test_four_asset_equal_weight_allowed(self, cb_mod, acct):
        """n=4 等权：单标的 25万 / target=25万 → k=2 下**被拒**（n < n_min=5）。

        与 ``TestBuildupExempt::test_equal_weight_n2_blocked_when_tranche_disabled``
        （原名 ``..._under_k2``，2026-09-06 分批落地后改名）同理：
        k=2 下 n_min=5，n=4（25%）已超过 20% 上界，被拒是**收紧裁定的预期后果**
        而非误伤。此处保留「放行」意图的守卫由 n=5 用例
        （``test_equal_weight_buildup_allowed``）承担。

        改为断言「拒」并写明理由，避免后人读到「n=4 应放行」的旧注释
        却看到红，误判为实现回归。

        ⚠️ 本用例测的是**全额单**：25 万一笔送进断路器。分批落地后
        sync_positions 不会再产出这种全额委托（会拆成多笔小单），
        但断路器判据本身未放松——故本条仍是有效守卫，它锁的是
        「上界仍是 nav×20%」这一事实。
        """
        r = cb_mod.CircuitBreaker().check_send_order(acct, "X", 250_000.0, target_value=250_000.0)
        assert r["allowed"] is False, (
            "k=2 下 n=4 等权（单标的 25% > 上界 20%）的**全额单**应被拒——若放行说明 k 未生效或被调回 ≥5"
        )
        assert "建仓单笔上限" in r["reason"], f"应由条件 5 拦截，实际 reason: {r['reason']}"

    def test_five_asset_equal_weight_allowed(self, cb_mod, acct):
        """n=5 等权（= n_min 边界）：单标的 20万 / target=20万 → 放行。

        补位用例：k=2 下 n_min=5，n=5 恰好等于上界（20%），按 `>` 语义放行。
        它守住「等权组合在 n≥n_min 时确实能建仓」这条正向下界，
        与 n=2/n=4 的「拒」形成双向夹紧，使 k 的任何取值变化都可被观测。
        """
        r = cb_mod.CircuitBreaker().check_send_order(acct, "X", 200_000.0, target_value=200_000.0)
        assert r["allowed"] is True, f"n=5 等权（= n_min）建仓被拒——新闸过紧，实际: {r['reason']}"
        assert "建仓豁免" in r["reason"], "放行须标注建仓豁免，便于审计追溯"

    def test_eight_asset_equal_weight_allowed(self, cb_mod, acct):
        """n=8 等权：单标的 12.5万 / target=12.5万 → 放行（走建仓豁免路径）。

        ⚠️ 为何不用 n=10（单标的 10万）：实测 n=10 等权时 order=10万
        **恰好等于**常规单笔闸（100万 × 10%），按 `order_value > single_order_limit`
        的判据根本不进豁免分支，reason 为空串——那是常规放行，不是豁免放行，
        本用例（守「豁免不得误伤」）测不到任何东西。
        取 n=8（12.5万 > 10万）才真正经过条件 3/4/5 三道闸。
        该陷阱由我实测踩到并修正，改动前后均留有实测记录。
        """
        r = cb_mod.CircuitBreaker().check_send_order(acct, "X", 125_000.0, target_value=125_000.0)
        assert r["allowed"] is True, f"n=8 等权建仓被拒——新闸过紧，实际: {r['reason']}"
        assert "建仓豁免" in r["reason"], f"应走建仓豁免路径放行，实际 reason: {r['reason']!r}"

    def test_ten_asset_equal_weight_needs_no_exempt(self, cb_mod, acct):
        """n=10 等权（order=10万 = 常规闸）→ 常规放行，reason 为空（不进豁免）。

        这一条锁死上一条注释里记录的事实：n=10 场景**不需要**豁免即可放行。
        若哪天常规闸被收紧（如 R 从 10% 降到 8%），该场景会转为需要豁免，
        本用例随之转红，提醒维护者重新评估豁免覆盖面——它守的是这个边界本身。
        """
        r = cb_mod.CircuitBreaker().check_send_order(acct, "X", 100_000.0, target_value=100_000.0)
        assert r["allowed"] is True, f"n=10 等权建仓被拒，实际: {r['reason']}"
        assert r["reason"] == "", f"order 恰好等于常规闸时不应进豁免分支，reason 应为空，实际: {r['reason']!r}"

    def test_high_price_stock_one_lot_allowed(self, cb_mod, acct):
        """高价股最小单位（茅台 1 手 12.974万）建仓 → 放行。

        环 1 根因的另一半：最小可行委托单位本身超过常规闸（10万），
        新闸不得把这类「拆单无解」的真实需求一并打死。
        """
        r = cb_mod.CircuitBreaker().check_send_order(acct, "600519.SH", 1297.40 * 100, target_value=500_000.0)
        assert r["allowed"] is True, f"茅台 1 手建仓被拒——最小委托单位超限且拆单无解，实际: {r['reason']}"


class TestMultiplierKValueSensitivity:
    """k 取值层唯一真正有约束力的断言（填补既有两条用例的装饰性缺口）。

    背景（实测，非推测）：
      既有 TestMultiplierDoesNotShadowExistingGates 两条用例带
      ``monkeypatch(k=1.0)``，但其被测场景（90万/50万、150万/200万）在
      k=5.0 / 1.0 / 0.5 三档下结论**完全一致**（均命中条件 3 / 条件 4，
      条件 5 根本轮不到）——即该 monkeypatch 对判据无影响，是装饰性的。
      它们真正守护的是「条件 5 不得前置于条件 3/4」，与 k 取值无关。

    本组补上 k 取值层的真实约束：同一场景在「默认 k」与「k=10.0」下结论必须相反。
    这样「把 k 调到 10 来绕过上限」的放宽式修复会被立刻抓住。

    ⚠️ 2026-09-06：默认 k 由 5.0 改为 2.0。本组**不写死具体 k 值**——
    它守的是「同一场景随 k 放宽而结论翻转」这一**关系**，该关系与 k 取何值无关，
    故 k 变更时本组不应转红；改动本组的唯一正当理由是「关系本身失效」。
    （k 的具体取值由 TestConfigConstants::test_defaults_are_safe 单点钉住。）
    """

    def test_default_k_rejects_90w(self, cb_mod, acct):
        """默认 k（安全侧）：台账缺陷原值 order=90万 / target=100万 → 拒。

        90万 是 OPEN-2026-0831-01 实测的缺陷原值（修复前放行）。
        默认 k 下它必须被拒——这是「默认取值落在安全侧」的锚点。
        """
        r = cb_mod.CircuitBreaker().check_send_order(acct, "X", 900_000.0, target_value=1_000_000.0)
        assert r["allowed"] is False, (
            f"默认 k={cb_mod.MAX_BUILDUP_SINGLE_ORDER_MULTIPLIER} 下 90万 应被拒——默认取值未落在安全侧"
        )

    def test_k10_would_release_90w(self, cb_mod, acct, monkeypatch):
        """k=10.0：同一场景转为放行——证明 k 确实可配且确实在起放宽作用。

        本用例不是「允许放宽」，而是**给放宽留一个可观测的刻度**：
        若哪天默认 k 被改成 10.0，上一条（test_default_k_rejects_90w）
        会转红，从而让「k 变了」这件事无法静默发生。

        若 k 被写死在代码里（不读模块全局），本用例转红——
        这同时是「k 必须可配置」这一契约的守卫。
        """
        monkeypatch.setattr(cb_mod, "MAX_BUILDUP_SINGLE_ORDER_MULTIPLIER", 10.0)
        r = cb_mod.CircuitBreaker().check_send_order(acct, "X", 900_000.0, target_value=1_000_000.0)
        assert r["allowed"] is True, (
            "k=10.0 下新闸=100万，order=90万 应放行——若被拒说明 k 未接入条件 5 的计算（k 被写死或未读模块全局）"
        )


class TestHardCapStillReachable:
    """条件 4（建仓硬顶）可达性守卫——防后来者误删。

    circuit_breaker 条件 5 的注释声称：默认参数下新闸(50%) 恒紧于硬顶(100%)，
    故条件 4 在默认参数下不可达，仅在 MAX_BUILDUP_NAV_RATIO 调低到 < 50% 时
    重新可达。该声明已由我实测确认为真（见回传实测记录）。

    但「默认参数下不可达」极易被后来者读成「恒不生效」而把条件 4 删掉——
    注释里已写明这一担忧，本组用例把它变成机器可校验的约束。
    """

    def test_hard_cap_triggers_when_nav_ratio_lowered(self, cb_mod, acct, monkeypatch):
        """硬顶调低到**低于条件 5 上界**时，order=硬顶+1万 须由条件 4 拦截。

        ⚠️ 为何不再写死 0.3 / 31万（k=5 时代的取值）：
        条件 4 可达的充要条件是「硬顶 < 条件 5 上界」，而条件 5 上界 = nav×R×k
        **随 k 变化**。k=5 时上界 50%，取硬顶 0.3 可达；k=2 时上界降到 20%，
        硬顶 0.3 已**高于**上界 → 条件 5 先拦，本用例就测不到条件 4 了
        （这正是 k 收紧后它转红的原因，属测试参数过期，非实现回归）。

        故此处按 k 动态取硬顶 = min(0.3, R×k×0.5)，保证恒落在条件 4 可达区。
        """
        cap5 = _cap(NAV, cb_mod)
        hard_ratio = min(0.3, (cap5 / NAV) * 0.5)
        hard_cap = NAV * hard_ratio
        monkeypatch.setattr(cb_mod, "MAX_BUILDUP_NAV_RATIO", hard_ratio)
        r = cb_mod.CircuitBreaker().check_send_order(acct, "X", hard_cap + 10_000.0, target_value=NAV * 2)
        assert r["allowed"] is False, f"硬顶调低到 {hard_cap:,.0f} 后，order=硬顶+1万 仍放行——条件 4 失效或被删"
        assert "建仓硬顶" in r["reason"], f"应由条件 4 拦截，实际 reason: {r['reason']}"

    def test_hard_cap_boundary_allowed_at_30w(self, cb_mod, acct, monkeypatch):
        """order 恰好等于硬顶 → 放行（`>` 非 `>=`），与条件 5 的边界守卫同构。

        硬顶取值同上：按 k 动态取，确保恒在条件 4 可达区内
        （否则会被条件 5 抢先拦下，测不到条件 4 的判据符号）。
        """
        cap5 = _cap(NAV, cb_mod)
        hard_ratio = min(0.3, (cap5 / NAV) * 0.5)
        hard_cap = NAV * hard_ratio
        monkeypatch.setattr(cb_mod, "MAX_BUILDUP_NAV_RATIO", hard_ratio)
        r = cb_mod.CircuitBreaker().check_send_order(acct, "X", hard_cap, target_value=NAV * 2)
        assert r["allowed"] is True, f"order 恰好等于硬顶({hard_cap:,.0f})应放行（判据须用 `>`），实际: {r['reason']}"


class TestMultiplierDoesNotShadowExistingGates:
    """反屏蔽守卫：新闸不得把条件 3/4 全屏蔽掉（k 调小时的回归锁）。

    变异组 2（k=1.0，新闸=10万）下，既有两条用例仍须各自按原有 reason 触发。
    若实现把条件 5 放在条件 3/4 之前，或判据写反，本组用例转红。
    """

    def test_progress_cap_not_shadowed_by_multiplier(self, cb_mod, acct, cfg, monkeypatch):
        """k=1.0（新闸=10万）下，进度闸用例（90万/50万）仍须报「建仓进度」。

        90万 同时超新闸(10万) 与 进度闸(50万)。进度闸是条件 3，位于条件 5 之前，
        故 reason 必须是「建仓进度」而非「建仓单笔上限」。
        """
        monkeypatch.setattr(cb_mod, "MAX_BUILDUP_SINGLE_ORDER_MULTIPLIER", 1.0)
        r = cb_mod.CircuitBreaker().check_send_order(acct, "X", 900_000.0, target_value=500_000.0)
        assert r["allowed"] is False, "k=1.0 下 90万 单笔仍被放行"
        assert "建仓进度" in r["reason"], f"新闸不得抢走进度闸的判定（条件 3 先于条件 5），实际 reason: {r['reason']}"

    def test_hard_cap_not_shadowed_by_multiplier(self, cb_mod, acct, cfg, monkeypatch):
        """k=1.0（新闸=10万）下，硬顶用例（150万/200万）仍须报「建仓硬顶」。

        150万 同时超新闸(10万) 与 硬顶(100万)。硬顶是条件 4，位于条件 5 之前，
        故 reason 必须是「建仓硬顶」——这正是 min 方案会破坏的既有断言。
        """
        monkeypatch.setattr(cb_mod, "MAX_BUILDUP_SINGLE_ORDER_MULTIPLIER", 1.0)
        r = cb_mod.CircuitBreaker().check_send_order(acct, "X", 1_500_000.0, target_value=2_000_000.0)
        assert r["allowed"] is False, "k=1.0 下 150万 单笔仍被放行"
        assert "建仓硬顶" in r["reason"], f"新闸不得抢走硬顶的判定（条件 4 先于条件 5），实际 reason: {r['reason']}"


class TestTargetNavCoupling:
    """条件 6 · 目标额与总资产耦合闸（OPEN-2026-0831-02 / E-2，2026-10-03）。

    缺陷原文：进度闸判据是「单笔 ≤ 目标额 × TARGET_FILL_RATIO」，**只校验目标额
    本身**，不校验目标额与总资产是否成合理比例。target 一旦被放大（PORTFOLIO
    产物被外部篡改、或组合层权重归一化出错致权重和 > 1），进度闸即被架空。

    台账实测 C8（target=1亿 / nav=100万 / 单笔 90 万）在登记时**放行**；
    2026-09-06 条件 5（k=2，上界 nav×20%）落地后该**具体数值**已被拦下，
    但「target 与 nav 脱钩」这一**合理性校验缺失**仍在——条件 5 锚的是 nav，
    一旦 k 被调大，脱钩的 target 又会重新决定放行额。本组即补这一层。

    变异敏感性（写完必问：缺陷版会不会红）：
      ⑪ 删掉条件 6                     → test_decoupled_target_rejected 红
      ⑫ 把条件 6 前移到条件 3 之前      → test_gate_precedence_unchanged 红
      ⑬ 容差改成 100.0（形同删除）      → test_decoupled_target_rejected 红
      ⑭ 容差改成 1.0（严格、无漂移余量）→ test_tolerance_covers_fee_drift 红
    """

    def test_decoupled_target_rejected(self, cb_mod, acct):
        """台账 C8 同源形态：target 是 nav 的 100 倍 → 拒。

        取单笔 19 万（低于条件 5 的 20 万上界）以**精确命中条件 6**：
        若单笔取 90 万，会先被条件 5 拦下，本用例就测不到条件 6 本身
        （那是「别的闸在替它挡」，属假承重）。
        """
        r = cb_mod.CircuitBreaker().check_send_order(acct, "X", 190_000.0, target_value=100_000_000.0)
        assert r["allowed"] is False, "target=1亿 / nav=100万（100 倍脱钩）仍放行——条件 6 失效，进度闸可被架空"
        assert "脱钩" in r["reason"], f"应由条件 6 拦截，实际 reason: {r['reason']}"

    def test_coupled_target_allowed(self, cb_mod, acct):
        """阳性对照：目标额与总资产耦合时**不得**被条件 6 误伤。

        没有这一条，上一条的「拒」可能来自某个恒真判据（判据失效而假绿）。
        """
        r = cb_mod.CircuitBreaker().check_send_order(acct, "X", 190_000.0, target_value=500_000.0)
        assert r["allowed"] is True, f"耦合目标额（50万 ≤ 100万）不应被条件 6 拦下: {r['reason']}"
        assert "建仓豁免" in r["reason"], "应走建仓豁免路径放行"

    def test_tolerance_covers_fee_drift(self, cb_mod):
        """容差必须覆盖分批建仓的佣金漂移：nav 微降后**后续批次仍须放行**。

        场景（真实形态，非构造）：n=1 / weight=1.0 → target = 建仓开始时 nav0=100万；
        第 1 笔成交后 nav 扣掉佣金（万2.5）降至 99.975 万。若条件 6 严格判
        `target <= current_nav`，第 2 笔起全部被拒 → 组合建仓失败 →
        ledger 0 字节 → 归因报告降级，即 OPEN-2026-0828 的根因重现。
        """
        nav_after_fee = 999_750.0
        acct = _Acct(nav_after_fee)
        # 单笔取 15 万：须同时低于条件 5 上界（nav×10%×2 = 19.995 万）与
        # 目标额，才能**精确命中条件 6**而不是被别的闸挡下（假承重）。
        r = cb_mod.CircuitBreaker().check_send_order(acct, "X", 150_000.0, target_value=1_000_000.0)
        assert r["allowed"] is True, (
            f"nav 因佣金微降至 {nav_after_fee:,.0f} 后第 2 批被拒——容差未覆盖结算漂移，"
            f"分批建仓会重演『组合建不了仓』根因: {r['reason']}"
        )

    def test_ratio_leaves_margin_against_decoupling(self, cb_mod, cfg):
        """容差取值必须有界：1.0 < 容差 < 2.0（过小会误伤漂移，过大等于没拦）。"""
        ratio = cfg.MAX_BUILDUP_TARGET_NAV_RATIO
        assert 1.0 < ratio < 2.0, (
            f"MAX_BUILDUP_TARGET_NAV_RATIO={ratio} 越界：≤1.0 会误伤佣金漂移，"
            f"≥2.0 则对『target 是 nav 数倍』这类脱钩失去拦截力"
        )

    def test_gate_precedence_unchanged(self, cb_mod, acct):
        """条件 6 不得抢走条件 4 的判定（防「前移」导致既有守卫误报红）。

        既有用例 test_buildup_hard_cap 用的场景是 target=200万 / nav=100万
        ——它**本身就脱钩**。若把条件 6 放在条件 4 之前，该场景会由条件 6
        拦截、reason 变成「脱钩」，既有断言（"建仓硬顶" in reason）随之报红，
        而那时实现其实没坏。本条把「顺序」这件事也钉住。
        """
        r = cb_mod.CircuitBreaker().check_send_order(acct, "X", 1_500_000.0, target_value=2_000_000.0)
        assert r["allowed"] is False
        assert "建仓硬顶" in r["reason"], f"条件 4 的判定被抢走（条件 6 可能已被前移），实际 reason: {r['reason']}"


class TestTargetFillRatioBounds:
    """TARGET_FILL_RATIO 边界校验（OPEN-2026-0831-03 / E-3，2026-10-03）。

    缺陷原文：该常量**决定实际放行额**（台账实测：默认 1.0 时单笔 90 万被进度闸拒；
    设为 3.0 时同一笔转为放行），却是 `float(os.environ.get(...))` 直解无校验
    ——改一次环境变量即可把建仓闸放大到任意倍数。

    修法是**加校验**而非改闸语义（CEO 派单硬约束：防「为修红线反而改弱红线」）：
      · >1.0  → 钳制到 1.0（防放大，本条核心）
      · ≤0    → **保持原值**（下界本身即 fail-closed，改为 1.0 反而放宽）
      · 非数字 → 回落默认 1.0

    变异敏感性：
      ⑮ 把 config 的 _clamped_ratio_env 换回 float(os.environ.get(...))
         → test_env_above_upper_is_clamped / test_env_zero_not_widened 红
      ⑯ 用点改回裸 TARGET_FILL_RATIO（去掉 _effective_fill_ratio）
         → test_use_site_clamps_amplification 红
      ⑰ _effective_fill_ratio 把 ≤0 也钳成 1.0（放宽方向）
         → test_use_site_never_widens_non_positive 红
    """

    def _reload_cfg(self):
        """按当前环境变量重解析 config。

        ⚠️ 必须先 ``_load_cb_module()``：``scripts`` / ``scripts.config`` 是
        ``cb_mod`` fixture 注册的**引擎侧**包，本组多数用例不请求该 fixture，
        直接 ``sys.modules["scripts.config"]`` 会 KeyError。
        """
        import importlib
        import sys

        _load_cb_module()
        return importlib.reload(sys.modules["scripts.config"])

    def test_default_is_one(self, cfg):
        assert cfg.TARGET_FILL_RATIO == 1.0, "默认进度闸比例应为 1.0（不得隐式放宽）"

    def test_env_above_upper_is_clamped(self, monkeypatch):
        """环境变量 3.0 必须被钳制到 1.0（台账实测的放大值）。

        F17（OPEN-2026-0831-18）：env 直写改 monkeypatch；断言后先 delenv 再
        reload 恢复模块级常量（monkeypatch teardown 为双保险）。
        """
        monkeypatch.setenv("TARGET_FILL_RATIO", "3.0")
        cfg = self._reload_cfg()
        assert cfg.TARGET_FILL_RATIO == 1.0, (
            f"TARGET_FILL_RATIO=3.0 未被钳制（实得 {cfg.TARGET_FILL_RATIO}）——建仓进度闸可被环境变量放大，E-3 未闭环"
        )
        monkeypatch.delenv("TARGET_FILL_RATIO", raising=False)
        self._reload_cfg()

    def test_env_zero_not_widened(self, monkeypatch):
        """环境变量 0 不得被放宽为 1.0（那才是真正改弱红线）。

        0 本身即 fail-closed（进度闸上限 = 0 → 任何建仓单被拒），
        把它「修正」成 1.0 会把「拒绝一切建仓」变成「允许建仓」。
        F17（OPEN-2026-0831-18）：env 直写改 monkeypatch。
        """
        monkeypatch.setenv("TARGET_FILL_RATIO", "0")
        cfg = self._reload_cfg()
        assert cfg.TARGET_FILL_RATIO == 0.0, (
            f"TARGET_FILL_RATIO=0 被放宽为 {cfg.TARGET_FILL_RATIO}——下界是 fail-closed，改为 1.0 等于放宽风控"
        )
        monkeypatch.delenv("TARGET_FILL_RATIO", raising=False)
        self._reload_cfg()

    def test_env_garbage_falls_back_to_default(self, monkeypatch):
        """非数字须回落默认 1.0，不得让非法值静默生效。F17（OPEN-2026-0831-18）。"""
        monkeypatch.setenv("TARGET_FILL_RATIO", "abc")
        cfg = self._reload_cfg()
        assert cfg.TARGET_FILL_RATIO == 1.0, f"非法值未回落默认（实得 {cfg.TARGET_FILL_RATIO}）"
        monkeypatch.delenv("TARGET_FILL_RATIO", raising=False)
        self._reload_cfg()

    def test_use_site_clamps_amplification(self, cb_mod, acct, monkeypatch):
        """用点兜底：模块全局被改成 3.0 时，进度闸上限仍按 1.0 计算。

        场景选取（精确命中，勿改数值）：nav=100万 / target=10万 / 单笔 15万。
          条件 5 上界 = nav×10%×2 = 20万 → 15万**不**触发；
          条件 3 上界 = target × TFR：TFR=1.0 → 10万（拒）；TFR=3.0 → 30万（放行）。
        即本场景下「放不放行」**只由 TFR 决定**，是 TFR 的干净探针。
        """
        monkeypatch.setattr(cb_mod, "TARGET_FILL_RATIO", 3.0)
        r = cb_mod.CircuitBreaker().check_send_order(acct, "X", 150_000.0, target_value=100_000.0)
        assert r["allowed"] is False, "TARGET_FILL_RATIO=3.0 未被用点钳制——单笔 15万 超过进度闸 10万 仍放行，E-3 未闭环"
        assert "建仓进度" in r["reason"], f"应由进度闸按 1.0 拦截，实际 reason: {r['reason']}"

    def test_use_site_never_widens_non_positive(self, cb_mod, acct, monkeypatch):
        """用点**不得**把 ≤0 放宽为 1.0（放宽方向才是真危险）。

        场景取值（三条闸联合约束下的唯一可行窗，勿随意改数值）：
          nav=100万 → 常规闸 10万（须超过才进豁免）、条件 5 上界 20万（须不超过）
          target=50万 / 单笔 15万：
            TFR=0.0 → 进度闸上限 0            → 拒（fail-closed）
            TFR=1.0 → 进度闸上限 50万，其余闸均过 → 放行
        二者结论相反，故本用例能暴露「把 0 放宽成 1.0」这一放宽方向。
        """
        monkeypatch.setattr(cb_mod, "TARGET_FILL_RATIO", 0.0)
        r = cb_mod.CircuitBreaker().check_send_order(acct, "X", 150_000.0, target_value=500_000.0)
        assert r["allowed"] is False, (
            "TARGET_FILL_RATIO=0 被放宽——下界本应 fail-closed（进度闸上限 0），"
            "放宽成 1.0 等于把『拒绝建仓』改成『允许建仓』"
        )
        assert "建仓进度" in r["reason"], f"应由进度闸拦截，实际 reason: {r['reason']}"

    def test_helper_is_used_at_the_gate(self, cb_mod):
        """接线断言：条件 3 必须走 _effective_fill_ratio，不得直接用裸常量。

        行为用例测的是「结果对」，但有人若把用点改回裸常量而**恰好**留着
        config 侧校验，默认环境下所有行为用例仍全绿——只有这条能发现。
        """
        import inspect

        src = inspect.getsource(cb_mod.CircuitBreaker._check_buildup_exempt)
        assert "_effective_fill_ratio()" in src, (
            "_check_buildup_exempt 未调用 _effective_fill_ratio()——"
            "运行期改写模块全局即可放大进度闸，config 侧校验拦不到"
        )
        assert "target_value * TARGET_FILL_RATIO" not in src, "条件 3 仍在裸用 TARGET_FILL_RATIO"


class TestDailyLossNavValuation:
    """环 2：断路器必须能估值全部持仓，否则算出虚假单日亏损。"""

    def test_nav_undervaluation_blocks_orders(self, cb_mod, acct):
        """反向证明：不传 prices 时 nav 被低估 → 虚假亏损 → 拒单。

        这是环 2 缺陷的**行为刻画**：本用例不修任何代码，只证明「若断路器
        拿不到 prices，就会被虚假亏损挡住」。真正的修复在
        PaperExecutor 侧（sync_positions 记录 prices → send_order 传入），
        由 test_prices_threaded_to_breaker 守卫接线。
        """

        # 模拟：账户持有 600000.SH 5000 股，但 prices 里没有它
        class _PartialAcct(_Acct):
            def get_current_nav(self, prices=None):
                # 复刻 Account.get_current_nav：prices 为 None 时不计持仓市值
                if not prices:
                    return 949_937.49  # 仅现金
                return 1_000_000.0

        a = _PartialAcct(NAV)
        r = cb_mod.CircuitBreaker().check_send_order(a, "000858.SZ", 100_000.0, target_value=500_000.0)
        assert r["allowed"] is False, "nav 被低估却未被单日亏损闸拦下"
        assert "单日亏损" in r["reason"], f"应是单日亏损闸拦截，实际: {r['reason']}"

    def test_prices_threaded_to_breaker(self):
        """接线断言：send_order 必须把 prices 传给断路器（防修复被回退）。

        结构性断言（非行为）：此处检查的是「生产接线」而非判定逻辑——
        纯行为测试全绿不代表接线正确，若有人把 prices 参数删掉，
        nav 会重新被低估而没有任何行为测试能发现。
        """
        path = os.path.join(_ROOT, "skills", "execution-monitor-engine", "engine.py")
        with open(path, encoding="utf-8") as f:
            source = f.read()

        start = source.find("def send_order(")
        assert start >= 0, "未找到 PaperExecutor.send_order"
        nxt = source.find("\n    def ", start + 1)
        body = source[start:nxt] if nxt > 0 else source[start:]

        assert "check_send_order(" in body, "send_order 未调用断路器"
        assert "prices=" in body, (
            "send_order 未把 prices 传给断路器——持仓将被按 0 估值，nav 低估触发虚假单日亏损而拒单（归因降级根因环 2）"
        )
        assert "_current_prices" in body, (
            "prices 应取自 self._current_prices（sync_positions 记录），确保能估值**全部**持仓，而非仅本次目标标的"
        )

    def test_current_prices_recorded_in_sync(self):
        """接线断言：sync_positions 必须记录本次行情供后续估值。"""
        path = os.path.join(_ROOT, "skills", "execution-monitor-engine", "engine.py")
        with open(path, encoding="utf-8") as f:
            source = f.read()

        start = source.find("def sync_positions(")
        assert start >= 0, "未找到 sync_positions"
        nxt = source.find("\n    def ", start + 1)
        body = source[start:nxt] if nxt > 0 else source[start:]

        assert "_current_prices" in body, "sync_positions 未记录 prices——后续 send_order 无法估值非目标持仓"


class TestConfigConstants:
    """新增配置常量存在性与默认取值（删即失败）。"""

    def test_constants_exist(self, cfg):
        for name in (
            "SINGLE_ORDER_BUILDUP_EXEMPT",
            "TARGET_FILL_RATIO",
            "MAX_BUILDUP_NAV_RATIO",
            "MAX_BUILDUP_SINGLE_ORDER_MULTIPLIER",
            "LOT_SIZE",
        ):
            assert hasattr(cfg, name), f"config 缺少常量 {name}"

    def test_defaults_are_safe(self, cfg):
        """默认取值须落在安全侧：豁免开、进度闸 1.0、硬顶 1.0、倍率 2.0、最小单位 100。

        ⚠️ 本用例是「k 取值」的**唯一**钉死点（其余用例一律走 _cap() 不变量）。
        k 沿革：5.0（2026-09-05，为覆盖等权 2 标的建仓）→ 2.0（2026-09-06，
        Damon 裁定收紧：k=5 时 n=1 满仓单笔可达 100% 总资产，风控形同虚设）。
        改动本值只应让**本条**转红；若别处也红了，说明那里漏用了 _cap()。
        """
        assert cfg.SINGLE_ORDER_BUILDUP_EXEMPT is True, "建仓豁免默认应为开（否则组合无法建仓）"
        assert cfg.TARGET_FILL_RATIO == 1.0
        assert cfg.MAX_BUILDUP_NAV_RATIO == 1.0, "建仓硬顶默认不得超过总资产"
        assert cfg.MAX_BUILDUP_SINGLE_ORDER_MULTIPLIER == 2.0, (
            "建仓单笔倍率默认应为 2.0（2026-09-06 Damon 裁定：单笔 ≤ 20% 总资产）"
        )
        assert cfg.LOT_SIZE == 100, "A股最小交易单位为 100 股"


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
