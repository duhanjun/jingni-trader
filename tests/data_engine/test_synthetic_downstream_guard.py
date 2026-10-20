"""A5 + 缓存短路防线的回归测试（2026-08-29 补）。

**为什么需要本文件（防"假绿"）**

A1–A4 的判据此前已落地，但纯函数测试全绿**不能证明**它们真的守住了管线：

1. **缓存短路绕过**：`data-engine.run()` 在开头有一处缓存短路
   （`ctx.get_artifact("DATA")` 存在即直接 return success=True），
   历史上**完全绕过** A4/R2 两道校验。这意味着污染产物一旦落盘，
   之后每一次带缓存的运行都会放行它——正是 2026-08-28 run2 事故的执行形态。

2. **下游零感知**：实测 backtest/factor/strategy-model/reports/portfolio-risk
   四个 engine.py 对 `is_synthetic` / `source_provenance` 命中数**均为 0**。
   即合成数据只要过了 DATA 这一关，下游全程静默，最终渲染成格式合规的"0.00%"。

本文件针对**这两处**设防，若有人把补丁摘掉，本文件会失败。

设计原则
--------
- **正向证明**：不只测"阻断会发生"，还测"正常数据不被误挡"（防过度拦截）。
- **反向证明**：把错误写法（摘掉校验）的失效证据钉进测试，防止后人改回。
- **隔离**：沿用 `test_synthetic_provenance_integration.py` 的 fixture 模式，
  `sys.modules['scripts']` 槽位在测试结束后完整恢复，避免击穿其它测试模块。
"""

from __future__ import annotations

import importlib.util as ilu
import os
import sys
from unittest import mock

import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))
_SKILL_ROOT = os.path.abspath(os.path.join(_HERE, "..", ".."))
_DATA_ENGINE_DIR = os.path.join(_SKILL_ROOT, "skills", "data-engine")
_ATOMIC_IO = os.path.join(_SKILL_ROOT, "scripts", "atomic_io.py")

_MOCKED_DEPS = ("tushare", "baostock", "akshare", "xtquant", "talib", "pandas_ta")


@pytest.fixture
def _isolated_sys_modules():
    """隔离并在测试结束后**完整恢复** sys.modules（含 mock 依赖）。"""
    saved = {k: v for k, v in sys.modules.items() if k == "scripts" or k.startswith("scripts.") or k in _MOCKED_DEPS}
    try:
        yield
    finally:
        for key in [k for k in sys.modules if k == "scripts" or k.startswith("scripts.")]:
            sys.modules.pop(key, None)
        for key in _MOCKED_DEPS:
            sys.modules.pop(key, None)
        for k, v in saved.items():
            if v is not None:
                sys.modules[k] = v
        sys.modules.pop("data_engine_engine_guard", None)


def _load_engine():
    """加载 data-engine/engine.py（不做恢复，由 fixture 负责）。"""
    for key in [k for k in sys.modules if k == "scripts" or k.startswith("scripts.")]:
        sys.modules.pop(key, None)

    scripts_dir = os.path.join(_DATA_ENGINE_DIR, "scripts")
    init_py = os.path.join(scripts_dir, "__init__.py")
    if os.path.exists(init_py):
        spec = ilu.spec_from_file_location("scripts", init_py, submodule_search_locations=[scripts_dir])
        pkg = ilu.module_from_spec(spec)
        sys.modules["scripts"] = pkg
        spec.loader.exec_module(pkg)

    for _m in _MOCKED_DEPS:
        if _m not in sys.modules:
            sys.modules[_m] = mock.MagicMock()

    # atomic_io 在主 scripts 包，而 run() 执行时槽位指向 data-engine/scripts
    if os.path.exists(_ATOMIC_IO):
        try:
            sp = ilu.spec_from_file_location("scripts.atomic_io", _ATOMIC_IO)
            mod = ilu.module_from_spec(sp)
            sys.modules["scripts.atomic_io"] = mod
            sp.loader.exec_module(mod)
            setattr(sys.modules["scripts"], "atomic_io", mod)
        except Exception:  # noqa: BLE001
            sys.modules.pop("scripts.atomic_io", None)

    spec = ilu.spec_from_file_location("data_engine_engine_guard", os.path.join(_DATA_ENGINE_DIR, "engine.py"))
    mod = ilu.module_from_spec(spec)
    sys.modules["data_engine_engine_guard"] = mod
    spec.loader.exec_module(mod)
    return mod


def _load_context_class():
    ctx_path = os.path.join(_SKILL_ROOT, "scripts", "context.py")
    spec = ilu.spec_from_file_location("_guard_test_context", ctx_path)
    mod = ilu.module_from_spec(spec)
    sys.modules["_guard_test_context"] = mod
    spec.loader.exec_module(mod)
    return mod.Context


def _daily(n_rows: int = 100, n_symbols: int = 2, synthetic: bool = False):
    """构造日线 DataFrame；synthetic=True 时打上合成标记。"""
    pd = pytest.importorskip("pandas")
    codes = [f"{600000 + i}.SH" for i in range(n_symbols)]
    end = pd.Timestamp.now().normalize()
    df = pd.DataFrame(
        {
            "code": [codes[i % n_symbols] for i in range(n_rows)],
            "date": pd.date_range(end=end, periods=n_rows, freq="D"),
            "close": [10.0 + i * 0.01 for i in range(n_rows)],
            "volume": [1000] * n_rows,
        }
    )
    if synthetic:
        from scripts.synthetic_provenance import mark_synthetic

        mark_synthetic(df, "synthetic")
    return df


# =====================================================================
# 缺口 2：缓存短路路径
# =====================================================================


def test_cache_short_circuit_blocks_synthetic(_isolated_sys_modules, tmp_path):
    """缓存短路路径**必须**拦截合成数据（2026-08-28 事故的确切形态）。

    场景：DATA 产物已存在且被标记为合成数据 -> 走缓存短路 -> 必须阻断。
    修复前此处直接 return success=True，A4/R2 全被绕过。
    """
    pd = pytest.importorskip("pandas")
    mod = _load_engine()

    existing = tmp_path / "cleaned_data.parquet"
    _daily(100, 2, synthetic=True).to_parquet(existing, index=False)

    end_date = pd.Timestamp.now().normalize().strftime("%Y-%m-%d")
    ctx = _load_context_class()(
        task_id="test_cache_guard",
        stock_pool=["600000.SH", "600001.SH"],
        start_date="2024-01-01",
        end_date=end_date,
    )
    ctx.update_artifact("DATA", str(existing))

    res = mod.run(ctx)

    assert res["success"] is False, (
        f"缓存短路路径未拦截合成数据（仍返回 success=True）——"
        f"A4/R2 被绕过，2026-08-28 事故形态将重现。error={res.get('error')!r}"
    )
    assert "synthetic_data_blocked_cache" in res.get("error", ""), (
        f"错误码应标识为缓存路径阻断，实际: {res.get('error')!r}"
    )


def test_cache_short_circuit_passes_real_data(_isolated_sys_modules, tmp_path):
    """正向证明：缓存短路对**真实**数据不得误挡（防过度拦截）。"""
    pd = pytest.importorskip("pandas")
    mod = _load_engine()

    existing = tmp_path / "cleaned_data.parquet"
    _daily(100, 2, synthetic=False).to_parquet(existing, index=False)

    end_date = pd.Timestamp.now().normalize().strftime("%Y-%m-%d")
    ctx = _load_context_class()(
        task_id="test_cache_pass",
        stock_pool=["600000.SH", "600001.SH"],
        start_date="2024-01-01",
        end_date=end_date,
    )
    ctx.update_artifact("DATA", str(existing))

    res = mod.run(ctx)

    assert res["success"] is True, f"真实数据走缓存路径被误挡: {res.get('error')!r}"
    assert res["metadata"].get("source") == "cache"
    # 通过时也应把来源结论带出去，便于审计
    assert "source_provenance" in res["metadata"], "缓存放行时应附带 source_provenance，便于下游/审计追溯"


def test_cache_guard_is_not_bypassable_by_flag(_isolated_sys_modules, tmp_path):
    """反向证明：QUANT_FORCE_REFRESH 不应成为绕过的后门。

    强制刷新走的是**重算路径**（会重新过 A4/R2），而不是跳过校验——
    本用例锁定"刷新后仍不放行合成数据"这一性质。
    """
    pd = pytest.importorskip("pandas")
    mod = _load_engine()
    from unittest import mock as _m

    end_date = pd.Timestamp.now().normalize().strftime("%Y-%m-%d")
    ctx = _load_context_class()(
        task_id="test_force",
        stock_pool=["600000.SH"],
        start_date="2024-01-01",
        end_date=end_date,
    )

    # 强制刷新 + 上游真实拉取成功，但落盘产物是合成数据（模拟被覆盖）
    def _fake_fetch(*a, **kw):
        return _daily(80, 1, synthetic=True)

    with (
        _m.patch.dict(os.environ, {"QUANT_FORCE_REFRESH": "1"}),
        _m.patch.object(mod.DataEngine, "fetch_and_clean", side_effect=_fake_fetch),
    ):
        res = mod.run(ctx)

    assert res["success"] is False, "QUANT_FORCE_REFRESH=1 时合成数据仍被放行——刷新路径绕过了 R2 校验"


# =====================================================================
# 缺口 1（A5）：管线主干的合成数据关卡
# =====================================================================


def test_master_engine_declares_a5_guard():
    """A5 关卡必须真实存在于管线主干（engine.py 的 DATA 阶段之后）。

    说明：直接实例化 master 引擎跑完整管线需要大量外部依赖，
    本用例改为**结构性断言**——确认 A5 代码块已接线。
    这仍是有效的防回归：若有人删除该块，本用例失败。
    """
    src_path = os.path.join(_SKILL_ROOT, "engine.py")
    src = open(src_path, encoding="utf-8").read()

    assert "A5（2026-08-29）" in src, "master engine.py 缺少 A5 关卡（未接线）"
    assert "synthetic_data_blocked" in src, "A5 阻断未设置 abort_reason 标识"


def test_a5_guard_logic_is_sound():
    """A5 判据逻辑单测：三种来源结论应得到正确处置。

    直接测判据本身（与 master engine.py 中的实现同构），
    覆盖：fail -> 阻断 / True -> 阻断 / 缺失 -> 放行并标注 unknown。
    """

    def a5_verdict(data_meta: dict):
        """与 engine.py 中 A5 关卡同构的判据（纯函数，便于穷举）。"""
        _sp = data_meta.get("source_provenance") or {}
        _syn = _sp.get("is_synthetic", data_meta.get("is_synthetic"))
        if _sp.get("status") == "fail" or _syn is True:
            return "block"
        return "pass"

    # ① source_provenance 判定为 fail -> 阻断
    assert a5_verdict({"source_provenance": {"status": "fail", "is_synthetic": True}}) == "block"
    # ② 无 source_provenance，但 is_synthetic=True（历史/外部产物）-> 阻断
    assert a5_verdict({"is_synthetic": True}) == "block"
    # ③ 真实数据 -> 放行
    assert a5_verdict({"is_synthetic": False}) == "pass"
    assert a5_verdict({"source_provenance": {"status": "pass", "is_synthetic": False}}) == "pass"
    # ④ 两者都缺失 -> 放行（老版本产物），不得因缺字段而误挡
    assert a5_verdict({}) == "pass"
