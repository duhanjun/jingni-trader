"""R2/R3 集成层测试：证明判据真的接进了 run()，而非只存在于模块里。

**为什么必须单独一个文件**

纯函数层的 22 条用例（`test_synthetic_provenance.py`）即使全绿，也**无法证明**
R2/R3 真的接进了 `run()`——判据若只留在模块里没接线，那些用例照样全绿。
这是**假绿**，与 A4 那次的教训完全相同。

本文件直接跑真实的 `data-engine.run()`，构造合成数据场景，断言管线被阻断。
若有人把 run() 里的 R2 调用摘掉，本文件会失败——这才是真正的防回归。

隔离要求
--------
加载 data-engine/engine.py 需要把 `sys.modules['scripts']` 指向
data-engine/scripts。该槽位是全局共享的，**恢复必须在测试结束后**（由 fixture
执行），不能像既有装置那样在"加载完成时"恢复——那样 run() 执行时槽位已错，
且 mock 依赖会泄漏给后续测试模块（实测曾击穿 execution_monitor_engine 4 条用例）。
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
        sys.modules.pop("data_engine_engine_r2", None)


def _load_engine():
    """加载 data-engine/engine.py（不做 sys.modules 恢复，由 fixture 负责）。"""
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

    # 他人未完成改动隔离：atomic_io 在主 scripts 包，而 run() 执行时槽位
    # 指向 data-engine/scripts。显式挂过去，避免被半成品阻塞。
    root = os.path.abspath(os.path.join(_SKILL_ROOT))
    atomic_path = os.path.join(root, "scripts", "atomic_io.py")
    if os.path.exists(atomic_path):
        try:
            sp = ilu.spec_from_file_location("scripts.atomic_io", atomic_path)
            mod = ilu.module_from_spec(sp)
            sys.modules["scripts.atomic_io"] = mod
            sp.loader.exec_module(mod)
            setattr(sys.modules["scripts"], "atomic_io", mod)
        except Exception:  # noqa: BLE001 兜底失败不影响 R2 验证目标
            sys.modules.pop("scripts.atomic_io", None)

    spec = ilu.spec_from_file_location("data_engine_engine_r2", os.path.join(_DATA_ENGINE_DIR, "engine.py"))
    mod = ilu.module_from_spec(spec)
    sys.modules["data_engine_engine_r2"] = mod
    spec.loader.exec_module(mod)
    return mod


def _load_context_class():
    """按路径加载主 scripts 包的 Context（槽位可能被切换，不能直接 import）。"""
    ctx_path = os.path.join(_SKILL_ROOT, "scripts", "context.py")
    spec = ilu.spec_from_file_location("_r2_test_context", ctx_path)
    mod = ilu.module_from_spec(spec)
    # pydantic 模型需在 sys.modules 中才能解析自身注解
    sys.modules["_r2_test_context"] = mod
    spec.loader.exec_module(mod)
    return mod.Context


def _daily(n_rows: int = 100, n_symbols: int = 2):
    pd = pytest.importorskip("pandas")
    codes = [f"{600000 + i}.SH" for i in range(n_symbols)]
    end = pd.Timestamp.now().normalize()  # 避开 P0-2 新鲜度 abort
    return pd.DataFrame(
        {
            "code": [codes[i % n_symbols] for i in range(n_rows)],
            "date": pd.date_range(end=end, periods=n_rows, freq="D"),
            "close": [10.0 + i * 0.01 for i in range(n_rows)],
            "volume": [1000] * n_rows,
        }
    )


def _run_with(mod, daily, tmp_path, save_impl):
    pd = pytest.importorskip("pandas")
    # ⚠️ end_date 必须与数据最后日期一致：P0-2 质量门用 ctx.end_date 作 asof
    # 计算 freshness（数据末日距 asof 天数），超出阈值即 abort，管线走不到
    # R2 校验。数据末日取今天，故 end_date 也须取今天（实测踩坑：写成
    # 2026-12-31 会得到 freshness 124 天 > 阈值 10 天而被提前 abort）。
    end_date = pd.Timestamp.now().normalize().strftime("%Y-%m-%d")
    ctx = _load_context_class()(
        task_id="test_r2",
        stock_pool=["600000.SH", "600001.SH"],
        start_date="2024-01-01",
        end_date=end_date,
    )
    ctx.external_data = {"daily": daily, "source": "test"}

    eng = mock.MagicMock()
    eng.fetch_and_clean.return_value = daily
    eng.backend = "external"
    eng.is_synthetic = False
    eng.data_sources = ["websearch"]
    eng.save_data = save_impl
    eng.write_cache = lambda *a, **k: None

    with mock.patch.object(mod, "DataEngine", return_value=eng):
        return mod.run(ctx)


@pytest.mark.usefixtures("_isolated_sys_modules")
def test_synthetic_artifact_blocks_real_run(tmp_path, monkeypatch):
    """**核心用例**：合成数据被写入产物时，run() 必须失败。

    ⚠️ 本用例刻意让 A4 **通过**、只让 R2 拦截——这是刻意的隔离设计。

    若用"行数也对不上"的合成数据（更接近事故原样），A4 会先拦下，
    于是**即使把 run() 里的 R2 调用整个摘掉，本用例仍然通过**——假绿。
    实测确认过这一点：摘除 R2 后测试全绿，说明它证明不了 R2 存在。

    故本用例构造：合成数据的行数/标的数与 metadata 自述**完全一致**
    （100 行 / 2 标的），使 A4 放行，只由 R2 的"产物自述为合成"拦下。
    这样 R2 一旦被摘除，本用例立刻失败——**它才真正证明 R2 已接线**。

    这体现了 A4 与 R2 的分工：A4 管「规模对不对」，R2 管「来源真不真」。
    """
    pd = pytest.importorskip("pandas")
    monkeypatch.setenv("QUANT_DATA_DIR", str(tmp_path))
    mod = _load_engine()

    daily = _daily()  # 100 行 / 2 标的，决定 metadata 自述

    # 按路径加载标记模块（run() 执行时槽位指向 data-engine/scripts）
    _sp_path = os.path.join(_DATA_ENGINE_DIR, "scripts", "synthetic_provenance.py")
    _sp_spec = ilu.spec_from_file_location("_r2_marker2", _sp_path)
    _sp_mod = ilu.module_from_spec(_sp_spec)
    sys.modules["_r2_marker2"] = _sp_mod
    _sp_spec.loader.exec_module(_sp_mod)

    # 合成数据：**与自述同规模**（100 行 / 2 标的）→ A4 放行，只靠 R2 拦
    codes = ["600000.SH", "600001.SH"]
    end = pd.Timestamp.now().normalize()
    synthetic = pd.DataFrame(
        {
            "code": [codes[i % 2] for i in range(100)],
            "date": list(pd.date_range(end=end, periods=100, freq="D")),
            "open": [1.0] * 100,
            "high": [1.1] * 100,
            "low": [0.9] * 100,
            "close": [1.0] * 100,
            "vol": [1000] * 100,
            "pre_close": [1.0] * 100,
            "change_pct": [0.0] * 100,
        }
    )
    synthetic = _sp_mod.mark_synthetic(synthetic, "synthetic")

    result = _run_with(
        mod,
        daily,
        tmp_path,
        save_impl=lambda df, path: synthetic.to_parquet(path, index=False),
    )

    assert result["success"] is False, f"同规模合成数据未被拦截——R2 未生效或未接线。result={result}"
    # 关键断言：必须是 R2 拦的（A4 在本场景下应放行）
    err = result.get("error", "")
    assert "synthetic_data_blocked" in err, (
        f"应由 R2 拦截（error 含 synthetic_data_blocked），实际 error: {err}。"
        f"若此处为 artifact_integrity_fail，说明本用例的隔离设计失效，需重新构造。"
    )
    # 同时确认 A4 确实放行了（证明隔离成立）
    assert result["metadata"].get("artifact_integrity", {}).get("status") == "pass", (
        "本用例要求 A4 放行以隔离 R2；若 A4 也失败，说明构造有误"
    )


@pytest.mark.usefixtures("_isolated_sys_modules")
def test_normal_artifact_passes_real_run(tmp_path, monkeypatch):
    """对照组：正常写入时 run() 必须成功（R2 不得误挡）。"""
    monkeypatch.setenv("QUANT_DATA_DIR", str(tmp_path))
    mod = _load_engine()

    daily = _daily()
    result = _run_with(
        mod,
        daily,
        tmp_path,
        save_impl=lambda df, path: df.to_parquet(path, index=False),
    )

    assert result["success"] is True, f"R2 误挡了正常产物: {result}"
    # 通过的结论也要落进 metadata，便于审计留痕
    assert result["metadata"].get("source_provenance", {}).get("status") == "pass"


@pytest.mark.usefixtures("_isolated_sys_modules")
def test_metadata_marks_source_from_artifact(tmp_path, monkeypatch):
    """R3：metadata 须标注 is_synthetic_source，说明值来自产物还是声明。"""
    monkeypatch.setenv("QUANT_DATA_DIR", str(tmp_path))
    mod = _load_engine()

    daily = _daily()
    result = _run_with(
        mod,
        daily,
        tmp_path,
        save_impl=lambda df, path: df.to_parquet(path, index=False),
    )

    src = result["metadata"].get("is_synthetic_source")
    assert src in ("artifact_marker", "upstream_declaration"), f"metadata 应标注来源，实际: {src}"
    # 本场景产物无标记 → 应为 upstream_declaration
    assert src == "upstream_declaration"
