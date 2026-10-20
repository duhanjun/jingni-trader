"""A4 判据回归测试：DATA 阶段元数据/产物一致性阻断。

**存在意义：防「合成兜底数据冒充真实行情」事故复发。**

历史缺陷（2026-08-28 实测，非转述）
-----------------------------------
run2 的 18:20 归档中，`step_1_DATA/summary.md` 自述：

    rows: 2420 · symbols_count: 5 · active_backend: baostock · is_synthetic: False

而同归档实际落盘的 `cleaned_data.parquet` 却是 **260 行 / 2 标的**。
经数值级复现确认（调用真实 `_generate_synthetic_data()`，7 列 × 260 行
逐位相同，最大绝对差 0），该产物是**合成兜底数据**。

根因：metadata 在 `engine.py` 中由真实 baostock 拉取结果填充完毕后，
产物文件被**并发进程的合成数据覆盖**。二者来自不同执行主体。

**为何这比一般的串数据危险**：缺陷会**反向掩盖自身**。审计者查 summary.md
会得出「baostock 真实数据、质量 normal、无 PIT 违规」的结论，
而实际产物是几何布朗运动生成的随机数——基于它算出的绩效指标全是噪声。

A4 判据的作用
-------------
「元数据自述 vs 实际落盘内容」的矛盾即本缺陷的**指纹特征**：
- 成本极低（一次 parquet 读取 + 两个计数器）
- 零误报（正常路径下 metadata 即由同一 df 算出，必然严格相等）
- 覆盖全部污染场景（合成覆盖 / 并发互盖 / 写入截断）

故 A4 是**阻断项**而非告警——告警会被忽略，阻断不会。

测试策略
--------
纯函数层 + 临时目录，不依赖网络与真实数据源。
各用例手工构造最小 parquet，直接复刻事故现场。

**阈值与常量一律从被测模块导入**，不硬编码——防止模块调参后测试仍拿
旧常量断言（假绿）。
"""

from __future__ import annotations

import os
import sys
from unittest import mock

import pytest

# data-engine/scripts 需在 path 上才能 import artifact_integrity
_DATA_ENGINE_SCRIPTS = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "skills",
    "data-engine",
    "scripts",
)
if _DATA_ENGINE_SCRIPTS not in __import__("sys").path:
    __import__("sys").path.insert(0, _DATA_ENGINE_SCRIPTS)

from artifact_integrity import (  # noqa: E402
    FAIL,
    PASS,
    _MIN_ROW_COVERAGE,
    _MIN_SYMBOL_COVERAGE,
    build_integrity_metadata,
    verify_daily_artifact,
)

# 加载 data-engine/engine.py 时需临时注入的重量级依赖替身。
# 记录在此是为了让 _isolated_sys_modules fixture 能**完整清理**，
# 不把 MagicMock 泄漏给后续测试模块（实测会击穿 execution_monitor_engine 用例）。
_MOCKED_DEPS = ("tushare", "baostock", "akshare", "xtquant", "talib", "pandas_ta")


def _write_parquet(path: str, n_rows: int, n_symbols: int) -> str:
    """写一份最小日线 parquet（n_rows 行 / n_symbols 个标的）。"""
    pd = pytest.importorskip("pandas")
    codes = [f"{600000 + i}.SH" for i in range(n_symbols)]
    df = pd.DataFrame(
        {
            "code": [codes[i % n_symbols] for i in range(n_rows)],
            "date": pd.date_range("2024-01-01", periods=n_rows, freq="D"),
            "close": [10.0 + i * 0.01 for i in range(n_rows)],
        }
    )
    df.to_parquet(path, index=False)
    return path


# ── 用例 1：事故现场必须被阻断（本测试的核心）──────────────────────────


def test_metadata_content_mismatch_blocks(tmp_path):
    """**核心用例**：自述 2420 行 / 5 标的，实际 260 行 / 2 标的 → FAIL。

    这是 2026-08-28 run2 事故现场的精确复刻。
    """
    path = _write_parquet(str(tmp_path / "cleaned_data.parquet"), 260, 2)

    result = verify_daily_artifact(path, declared_rows=2420, declared_symbols=5)

    assert result["status"] == FAIL
    assert result["actual_rows"] == 260
    assert result["actual_symbols"] == 2
    assert result["declared_rows"] == 2420
    assert result["declared_symbols"] == 5
    # 原因必须可读——只给 status 不给人话，运维无从处置
    assert "2420" in result["reason"]
    assert "260" in result["reason"]


def test_consistent_artifact_passes(tmp_path):
    """一致时 pass（防误报，避免 A4 变成见谁挡谁）。"""
    path = _write_parquet(str(tmp_path / "cleaned_data.parquet"), 2420, 5)

    result = verify_daily_artifact(path, declared_rows=2420, declared_symbols=5)

    assert result["status"] == PASS
    assert result["actual_rows"] == 2420
    assert result["actual_symbols"] == 5


# ── 用例 2：行数一致但标的数不符（另一种覆盖形态）──────────────────────


def test_symbol_count_mismatch_blocks(tmp_path):
    """行数恰好相同、但标的数被覆盖变少 → 仍须拦下。

    这个用例专门防「只校验行数」的偷懒实现——若只比行数，
    并发覆盖恰好写入相同行数时就会漏网。
    """
    path = _write_parquet(str(tmp_path / "cleaned_data.parquet"), 2420, 2)

    result = verify_daily_artifact(path, declared_rows=2420, declared_symbols=5)

    assert result["status"] == FAIL
    assert result["actual_symbols"] == 2
    assert "标的数" in result["reason"]


# ── 用例 3：fail-closed —— 各种「读不到/读不准」一律判 FAIL ──────────────


def test_missing_file_blocks(tmp_path):
    """产物不存在 → FAIL（不得因读不到就放行）。"""
    result = verify_daily_artifact(str(tmp_path / "nope.parquet"), declared_rows=10, declared_symbols=1)
    assert result["status"] == FAIL
    assert "不可读或不存在" in result["reason"]


def test_missing_code_column_blocks(tmp_path):
    """缺 code 列 → FAIL（无法校验标的数，按 fail-closed 处理）。"""
    pd = pytest.importorskip("pandas")
    path = str(tmp_path / "nocode.parquet")
    pd.DataFrame({"x": range(10)}).to_parquet(path, index=False)

    result = verify_daily_artifact(path, declared_rows=10, declared_symbols=1)

    assert result["status"] == FAIL
    assert "code" in result["reason"]


def test_missing_declared_rows_blocks(tmp_path):
    """元数据缺 rows 自述 → FAIL（无法校验，不放行）。"""
    path = _write_parquet(str(tmp_path / "cleaned_data.parquet"), 10, 1)

    result = verify_daily_artifact(path, declared_rows=None, declared_symbols=None)

    assert result["status"] == FAIL
    assert "rows" in result["reason"]


@pytest.mark.parametrize("bad_rows", [0, -1, "2420", 24.5])
def test_invalid_declared_rows_blocks(tmp_path, bad_rows):
    """rows 自述值非法（0/负/非整型）→ FAIL。"""
    path = _write_parquet(str(tmp_path / "cleaned_data.parquet"), 10, 1)
    result = verify_daily_artifact(path, declared_rows=bad_rows, declared_symbols=1)
    assert result["status"] == FAIL


def test_corrupt_parquet_blocks(tmp_path):
    """parquet 损坏 → FAIL，且不抛异常击穿调用方。"""
    path = str(tmp_path / "corrupt.parquet")
    with open(path, "wb") as f:
        f.write(b"not a parquet file at all")

    result = verify_daily_artifact(path, declared_rows=10, declared_symbols=1)

    assert result["status"] == FAIL


# ── 用例 4：declared_symbols 缺失时的容忍策略 ─────────────────────────────


def test_missing_declared_symbols_does_not_block_when_rows_match(tmp_path):
    """rows 一致但未提供 symbols 自述 → pass（不因元数据不全而误挡）。

    取舍：symbols_count 是可选校验项，缺失时降级为「只校验行数」；
    而 rows 是必需项，缺失即 FAIL。两者不对称是**有意为之**——
    rows 是主判据，symbols 是增强判据。
    """
    path = _write_parquet(str(tmp_path / "cleaned_data.parquet"), 100, 3)

    result = verify_daily_artifact(path, declared_rows=100, declared_symbols=None)

    assert result["status"] == PASS


# ── 用例 5：metadata 打包 ─────────────────────────────────────────────────


def test_build_integrity_metadata_serializable():
    """结论须可 JSON 序列化（要写进 summary.md / run_manifest）。"""
    import json

    meta = build_integrity_metadata(
        {
            "status": PASS,
            "declared_rows": 2420,
            "actual_rows": 2420,
            "declared_symbols": 5,
            "actual_symbols": 5,
        }
    )

    assert meta["artifact_integrity"]["status"] == PASS
    assert meta["artifact_integrity"]["actual_rows"] == 2420
    # 必须可序列化，否则落盘即炸
    json.dumps(meta, ensure_ascii=False)


def test_verify_result_itself_is_serializable(tmp_path):
    """verify_daily_artifact 的返回也须可序列化——它会被整体写进 metadata。"""
    import json

    path = _write_parquet(str(tmp_path / "cleaned_data.parquet"), 2420, 5)
    result = verify_daily_artifact(path, declared_rows=2420, declared_symbols=5)

    json.dumps(result, ensure_ascii=False, default=str)


def test_build_integrity_metadata_defaults_to_fail():
    """传入空结论时默认 FAIL（fail-closed，不静默变 pass）。"""
    meta = build_integrity_metadata({})
    assert meta["artifact_integrity"]["status"] == FAIL


# ── 用例 6：阈值契约 —— 测试不得硬编码 ────────────────────────────────────


def test_thresholds_are_strict_equality():
    """阈值须为严格相等（1.0）。

    正常路径下 metadata 即由同一 df 算出（len(df) / nunique()），
    二者必然严格相等。若将来有人放宽为 0.9 之类，本测试会拦下——
    因为放宽即意味着允许「少写 10% 数据」而放行，那正是本缺陷的形态。
    """
    assert _MIN_ROW_COVERAGE == 1.0
    assert _MIN_SYMBOL_COVERAGE == 1.0


def test_pass_and_fail_are_distinct_constants():
    """PASS/FAIL 常量须区分，避免比较时写错字符串。"""
    assert PASS != FAIL
    assert PASS == "pass"
    assert FAIL == "fail"


# ── 用例 7：集成层 —— A4 必须在真实 run() 路径上生效 ──────────────────────
#
# 上面全部是纯函数层用例。若 A4 只留在模块里没接进 run()，
# 那些用例仍会全绿——**假绿**。本组用例专门堵这个洞：
# 模拟「save_data 写下的内容与 df 不一致」（即并发覆盖/截断），
# 断言 run() 必须返回 success=False 而非静默成功。


@pytest.fixture
def _isolated_sys_modules():
    """隔离并**在测试结束后完整恢复** sys.modules 的 scripts 槽位与 mock 依赖。

    为何必须有这个 fixture（实测踩坑，勿删）
    ----------------------------------------
    `sys.modules['scripts']` 是**全局共享槽位**：主调度器
    `engine.py::_register_subskill_scripts()` 会为每个阶段把它指向该子技能的
    scripts 包。本测试为了加载 data-engine/engine.py，必须临时把槽位指向
    data-engine/scripts。

    若在**加载函数内部**用 try/finally 恢复（test_run_contract.py 的既有写法），
    恢复发生在**加载完成时**，而 `run()` 要到测试函数体内才执行——
    此时槽位已被还原，run() 内部的 `from scripts.xxx import` 会解析到别的包。
    更糟的是：本文件加载 engine 时会把 `xtquant` 等注入 sys.modules 的 MagicMock
    **永久留下**，污染后续测试模块——实测导致
    `execution_monitor_engine/test_live_circuit_breaker.py` 的 2 个用例失败
    （xtquant 被替换成 MagicMock，断言 `No module named 'xtquant.xtconstant'`）。

    本 fixture 把恢复推迟到**测试结束后**（yield 之后），
    保证 run() 执行期间槽位正确，且不把 mock 泄漏给后续模块。
    """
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
        sys.modules.pop("data_engine_engine_a4", None)


def _load_context_class():
    """按路径加载主 scripts 包的 Context 类。

    Context 位于 `<skill_root>/scripts/context.py`（主 scripts 包），
    **不在** data-engine/scripts 下。而本测试为加载 engine.py 会把
    `sys.modules['scripts']` 指向 data-engine/scripts，
    届时 `from scripts.context import Context` 会 ModuleNotFoundError
    （实测踩坑）。故此处按文件路径直接加载，不依赖槽位。
    """
    import importlib.util as ilu

    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    context_path = os.path.join(root, "scripts", "context.py")
    spec = ilu.spec_from_file_location("_a4_test_context", context_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"无法加载 Context: {context_path}")
    mod = ilu.module_from_spec(spec)
    # 必须先注册进 sys.modules 再 exec：Context 是 pydantic 模型，
    # 类定义时 pydantic 要解析自身类型注解，需要模块对象已在 sys.modules 中
    # （否则报 PydanticUserError: class not fully defined，实测踩坑）。
    sys.modules["_a4_test_context"] = mod
    spec.loader.exec_module(mod)
    return mod.Context


def _load_data_engine_module():
    """加载 data-engine/engine.py 为独立模块。

    ⚠️ 必须与 `_isolated_sys_modules` fixture 配合使用：本函数**故意不做**
    sys.modules 恢复（恢复由 fixture 在测试结束后统一执行）。
    这样 run() 在执行期间看到的仍是 data-engine 的 scripts 包。
    """
    import importlib.util as ilu

    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    data_engine_dir = os.path.join(root, "skills", "data-engine")
    engine_path = os.path.join(data_engine_dir, "engine.py")

    for key in [k for k in sys.modules if k == "scripts" or k.startswith("scripts.")]:
        sys.modules.pop(key, None)

    scripts_dir = os.path.join(data_engine_dir, "scripts")
    init_py = os.path.join(scripts_dir, "__init__.py")
    if os.path.exists(init_py):
        spec = ilu.spec_from_file_location("scripts", init_py, submodule_search_locations=[scripts_dir])
        pkg = ilu.module_from_spec(spec)
        sys.modules["scripts"] = pkg
        spec.loader.exec_module(pkg)

    for _m in _MOCKED_DEPS:
        if _m not in sys.modules:
            sys.modules[_m] = mock.MagicMock()

    # ── 隔离他人未完成改动（临时兜底，待其合入后移除）────────────────────
    # data-engine/engine.py 的 run() 内有 `from scripts.atomic_io import ...`
    # （2026-08-29 由其他成员引入，用于 R1 原子写）。但 atomic_io.py 位于
    # **主** scripts 包（<skill_root>/scripts/），而本测试执行 run() 时
    # sys.modules['scripts'] 指向 data-engine/scripts → 取不到，抛
    # ModuleNotFoundError。
    #
    # 这是**他人正在编写、尚未完成**的代码状态（同一个原因导致
    # test_cache_writeback.py 的 2 个用例当前也失败）。
    # 本测试的目标是 A4 判据，不应被他人的半成品阻塞，故在此把主包的
    # atomic_io 显式挂到 data-engine 的 scripts 槽位下。
    #
    # ⚠️ 待 atomic_io 正式合入（无论是移到 data-engine/scripts 还是改为
    # 按路径加载），本段即可删除。届时若忘记删，行为仍正确（同名覆盖）。
    _inject_atomic_io_into_slot(data_engine_dir, sys.modules.get("scripts"))

    spec = ilu.spec_from_file_location("data_engine_engine_a4", engine_path)
    mod = ilu.module_from_spec(spec)
    sys.modules["data_engine_engine_a4"] = mod
    spec.loader.exec_module(mod)
    return mod


def _inject_atomic_io_into_slot(data_engine_dir: str, scripts_pkg) -> None:
    """把主 scripts 包的 atomic_io 挂到当前 scripts 槽位下（临时兼容）。

    仅在本测试进程内生效，由 _isolated_sys_modules fixture 在测试结束后清理。
    不改变磁盘上的任何文件，也不影响其他测试模块。
    """
    import importlib.util as ilu

    if scripts_pkg is None:
        return
    # data_engine_dir = <skill_root>/skills/data-engine
    # 需上溯两级才是 <skill_root>（只上溯一级得到 <skill_root>/skills，实测踩过）
    root = os.path.dirname(os.path.dirname(data_engine_dir))
    atomic_path = os.path.join(root, "scripts", "atomic_io.py")
    if not os.path.exists(atomic_path):
        return
    try:
        spec = ilu.spec_from_file_location("scripts.atomic_io", atomic_path)
        if spec is None or spec.loader is None:
            return
        mod = ilu.module_from_spec(spec)
        sys.modules["scripts.atomic_io"] = mod
        spec.loader.exec_module(mod)
        setattr(scripts_pkg, "atomic_io", mod)
    except Exception:  # noqa: BLE001 兜底失败不影响 A4 本身的验证目标
        sys.modules.pop("scripts.atomic_io", None)


def _make_external_daily(n_rows=100, n_symbols=2):
    """构造 external_data.daily（n_rows 行 / n_symbols 个标的）。

    ⚠️ 日期必须取**当前时间附近**：data-engine 出口有 P0-2 数据质量门，
    `freshness`（数据最后日期距今天数）超过阈值即 abort，管线根本走不到
    A4 校验。用固定历史日期（如 2024-01-01）会让本测试永远卡在质量门，
    且随真实时间推移必然失效（实测踩坑：freshness 82 天 > 阈值 10 天）。
    故以 `pd.Timestamp.now()` 为终点倒推。
    """
    pd = pytest.importorskip("pandas")
    codes = [f"{600000 + i}.SH" for i in range(n_symbols)]
    end = pd.Timestamp.now().normalize()
    return pd.DataFrame(
        {
            "code": [codes[i % n_symbols] for i in range(n_rows)],
            "date": pd.date_range(end=end, periods=n_rows, freq="D"),
            "close": [10.0 + i * 0.01 for i in range(n_rows)],
        }
    )


@pytest.mark.usefixtures("_isolated_sys_modules")
def test_a4_blocks_in_real_run_path_when_artifact_truncated(tmp_path, monkeypatch):
    """**防假绿核心用例**：产物被截断（少于 df 行数）时，run() 必须失败。

    构造方式：让 save_data 写入**被截断的副本**（模拟并发覆盖/写入截断），
    而 context 中的 df 仍是完整的。此时 metadata 由完整 df 算出，
    产物却是不完整的——正是 2026-08-28 事故的形态。
    """
    pd = pytest.importorskip("pandas")
    monkeypatch.setenv("QUANT_DATA_DIR", str(tmp_path))

    mod = _load_data_engine_module()
    daily = _make_external_daily(n_rows=100, n_symbols=2)

    # 关键：save_data 只写前 10 行（模拟覆盖/截断），df 本身仍是 100 行
    def _truncating_save(df, path):
        df.head(10).to_parquet(path, index=False)

    mock_engine = mock.MagicMock()
    mock_engine.fetch_and_clean.return_value = daily
    mock_engine.backend = "external"
    mock_engine.is_synthetic = False
    mock_engine.data_sources = ["websearch"]
    mock_engine.save_data = _truncating_save
    mock_engine.write_cache = lambda *a, **k: None

    ctx = _load_context_class()(
        task_id="test_a4_trunc",
        stock_pool=["600000.SH", "600001.SH"],
        start_date="2024-01-01",
        end_date="2024-06-30",
    )
    ctx.external_data = {"daily": daily, "source": "test"}

    with mock.patch.object(mod, "DataEngine", return_value=mock_engine):
        result = mod.run(ctx)

    assert result["success"] is False, (
        f"A4 未生效：产物被截断（自述 100 行 / 实际 10 行），run() 却返回 success=True。result={result}"
    )
    assert "artifact_integrity_fail" in result.get("error", ""), (
        f"error 字段应标明 A4 阻断原因，实际: {result.get('error')}"
    )


@pytest.mark.usefixtures("_isolated_sys_modules")
def test_a4_passes_in_real_run_path_when_consistent(tmp_path, monkeypatch):
    """对照组：save_data 正常写入时，run() 必须成功（A4 不得误挡）。"""
    pd = pytest.importorskip("pandas")
    monkeypatch.setenv("QUANT_DATA_DIR", str(tmp_path))

    mod = _load_data_engine_module()
    daily = _make_external_daily(n_rows=100, n_symbols=2)

    mock_engine = mock.MagicMock()
    mock_engine.fetch_and_clean.return_value = daily
    mock_engine.backend = "external"
    mock_engine.is_synthetic = False
    mock_engine.data_sources = ["websearch"]
    mock_engine.save_data = lambda df, path: df.to_parquet(path, index=False)
    mock_engine.write_cache = lambda *a, **k: None

    ctx = _load_context_class()(
        task_id="test_a4_ok",
        stock_pool=["600000.SH", "600001.SH"],
        start_date="2024-01-01",
        end_date="2024-06-30",
    )
    ctx.external_data = {"daily": daily, "source": "test"}

    with mock.patch.object(mod, "DataEngine", return_value=mock_engine):
        result = mod.run(ctx)

    assert result["success"] is True, f"A4 误挡了正常产物: {result}"
    # 通过的结论也要落进 metadata，便于审计留痕
    assert result["metadata"].get("artifact_integrity", {}).get("status") == PASS
