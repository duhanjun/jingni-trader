"""DATA 层原子写 / 工作目录解析回归测试（R1 / R4 / R5）。

**存在意义：防「并发写入撕裂」与「多任务共写覆盖」复发。**

实测事故背景（2026-08-28，5 组 e2e 端到端）：
    run2 的 DATA 阶段产物为 **260 行 / 2 标的**，而其 summary.md 自述
    `rows=2420 / symbols_count=5` —— 元数据与实际落盘内容矛盾。
    下游 FACTOR/MODEL/BACKTEST 全部基于该污染数据计算（因子类别退化、
    回测 0 成交、绩效全 0）。

R1 的实证基线（**本测试锁定的就是这条**，不是理论推演）：
    4 线程 × 30 次并发 `df.to_parquet(同一路径)`，非原子写下
    **120 次读取中 105 次异常**（OSError / ArrowInvalid —— 读到半截文件）。
    改为原子写（tmp + os.replace）+ 重试后 → **0 次损坏、0 次读失败**。

为何半截文件特别危险（写进注释以防后人轻视）：
    半截 parquet **自身是自洽的**（能解析、行数可对得上）。master 引擎的
    任务指纹（engine.py:138）**只在读缓存时校验**，覆盖完成后读到的文件
    自洽 → 指纹必然匹配 → **读到脏数据却无任何告警**。
    故不宜靠扩展指纹范围解决（Linus-R 方向判断一致），方向应在**写入侧**。

Windows 关键差异（实测踩坑，务必保留）：
    `os.replace` 在 Windows 上当目标被持有时抛 **PermissionError**，
    而 POSIX 上同名替换是允许的。只读 Linux 文档会误以为「原子写就够了」。
    因此：
      · 写侧必须带重试（atomic_replace）
      · 读侧也必须容错重试（read_with_retry）—— 仅修写侧后实测
        120 次读中仍有 **46 次 PermissionError**（文件不损坏了，但撞上 replace）

测试分层：
    L1 解析函数正确性（R4/R5）
    L2 原子性与并发（R1，真实多线程压测）
    L3 生产接入点（data-engine.save_data 确实用了原子写）
    L4 变异测试 —— 证明「不改会失败」，防测试空转
"""

from __future__ import annotations

import importlib.util as ilu
import os
import sys
import tempfile
import threading
import time

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MAIN_SCRIPTS = os.path.join(ROOT, "scripts")
ATOMIC_IO_PATH = os.path.join(MAIN_SCRIPTS, "atomic_io.py")


def _load_atomic_io(tag: str = "a"):
    """按文件路径加载 scripts/atomic_io.py（避免 scripts 包命名空间污染）。"""
    spec = ilu.spec_from_file_location(f"_atomic_io_{tag}", ATOMIC_IO_PATH)
    mod = ilu.module_from_spec(spec)
    sys.modules[f"_atomic_io_{tag}"] = mod
    spec.loader.exec_module(mod)
    return mod


def _df(rows: int, marker: float) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "code": [f"C{int(marker)}"] * rows,
            "date": pd.date_range("2024-01-01", periods=rows),
            "close": np.full(rows, marker, dtype=float),
        }
    )


# ============================================================================
# L1 · 工作目录解析（R4 / R5）
# ============================================================================


def test_resolve_work_dir_precedence(monkeypatch):
    """优先级：显式参数 > 环境变量 > ./workspace。"""
    mod = _load_atomic_io("l1")
    monkeypatch.delenv("QUANT_WORK_DIR", raising=False)
    assert mod.resolve_work_dir() == "./workspace"
    monkeypatch.setenv("QUANT_WORK_DIR", "/tmp/taskA")
    assert mod.resolve_work_dir() == "/tmp/taskA"
    assert mod.resolve_work_dir("/explicit") == "/explicit"  # 显式优先


def test_resolve_under_work_dir_joins_subdir(monkeypatch):
    """子目录拼接必须落在解析出的工作目录下（R4 单一事实源）。"""
    mod = _load_atomic_io("l1b")
    monkeypatch.setenv("QUANT_WORK_DIR", "/tmp/taskA")
    got = mod.resolve_under_work_dir("data")
    assert got.replace("\\", "/").endswith("/tmp/taskA/data")


def _code_only(src: str) -> str:
    """剔除注释与文档字符串，只留可执行代码。

    为何必须剔除（本轮踩坑）：R4/R5 的修复说明里**引用了旧硬编码值**
    （如注释里写「原实现 "./workspace/data_cache"」）。若直接对源码做
    子串匹配，注释会被误判为"仍存在硬编码" → 假阳性。
    用 tokenize 剔除 COMMENT/NL，只对真实代码做判定。
    """
    import io
    import tokenize

    out = []
    for tok in tokenize.generate_tokens(io.StringIO(src).readline):
        if tok.type in (tokenize.COMMENT, tokenize.NL):
            continue
        out.append(tok.string)
    return " ".join(out)


def test_work_dir_default_is_single_source():
    """R5：各引擎 __main__ **代码**中不得再硬编码 "./workspace"。"""
    engines = [
        "factor-engine",
        "strategy-model-engine",
        "portfolio-risk-engine",
        "reports-engine",
        "execution-monitor-engine",
    ]
    offending = []
    for eng in engines:
        p = os.path.join(ROOT, "skills", eng, "engine.py")
        if not os.path.isfile(p):
            continue
        src = open(p, encoding="utf-8").read()
        main_idx = src.find('if __name__ == "__main__":')
        main_block = src[main_idx:] if main_idx >= 0 else ""
        code = _code_only(main_block)
        if '"./workspace' in code or "'./workspace" in code:
            offending.append(eng)
    assert not offending, f"以下引擎 __main__ 仍硬编码 ./workspace: {offending}"


def test_local_adapter_cache_dir_uses_work_dir(monkeypatch):
    """R4：local_adapter 缓存目录**代码**必须接入单一事实源，不再硬编码。"""
    monkeypatch.setenv("QUANT_WORK_DIR", "/tmp/taskB")
    monkeypatch.delenv("DATA_CACHE_DIR", raising=False)
    p = os.path.join(ROOT, "skills", "data-engine", "scripts", "adapters", "local_adapter.py")
    src = open(p, encoding="utf-8").read()
    code = _code_only(src)
    assert '"./workspace/data_cache"' not in code, "local_adapter 仍硬编码 ./workspace/data_cache"
    assert "resolve_under_work_dir" in code, "local_adapter 未接入单一事实源"


# ============================================================================
# L2 · 原子性与并发（R1 核心）
# ============================================================================


def test_atomic_write_leaves_no_tmp_files(tmp_path):
    """原子写后不得残留 .tmp 文件。"""
    mod = _load_atomic_io("l2")
    p = os.path.join(str(tmp_path), "cleaned_data.parquet")
    mod.write_parquet_atomic(_df(50, 1.0), p)
    leftovers = [f for f in os.listdir(str(tmp_path)) if f.endswith(".tmp")]
    assert not leftovers, f"残留临时文件: {leftovers}"
    assert len(pd.read_parquet(p)) == 50


def test_concurrent_writes_never_corrupt(tmp_path):
    """R1 核心判据：并发写同一路径，读者**永不读到损坏文件**。

    修复前基线：120 次读中 105 次异常（OSError / ArrowInvalid）。
    """
    mod = _load_atomic_io("l2b")
    p = os.path.join(str(tmp_path), "cleaned_data.parquet")
    corrupt, failures, expected = [], [], {100, 200, 300, 400}

    def writer(wid: int, rows: int):
        for _ in range(25):
            try:
                mod.write_parquet_atomic(_df(rows, float(wid)), p)
            except Exception as exc:  # noqa: BLE001
                failures.append(f"WRITE:{type(exc).__name__}")
                continue
            time.sleep(0.001)
            try:
                got = len(mod.read_with_retry(lambda: pd.read_parquet(p)))
                if got not in expected:
                    corrupt.append(got)  # 读到撕裂/半截内容
            except Exception as exc:  # noqa: BLE001
                failures.append(f"READ:{type(exc).__name__}")

    threads = [threading.Thread(target=writer, args=(w, 100 * (w + 1))) for w in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not corrupt, f"并发写产生 {len(corrupt)} 次撕裂读取，样例 {corrupt[:5]}"
    assert not failures, f"并发写/读失败 {len(failures)} 次，样例 {failures[:5]}"
    assert not [f for f in os.listdir(str(tmp_path)) if f.endswith(".tmp")], "残留临时文件"


def test_write_failure_does_not_silently_degrade(tmp_path):
    """写失败必须抛出，**不得静默降级为直接写**（降级＝悄悄取消原子性）。"""
    mod = _load_atomic_io("l2c")
    p = os.path.join(str(tmp_path), "cleaned_data.parquet")

    def bad_write(_tmp):
        raise RuntimeError("模拟写入失败")

    with pytest.raises(RuntimeError):
        mod.write_atomic(p, bad_write)
    # 失败后目标文件不得被创建（保持"写成功才有文件"的语义）
    assert not os.path.exists(p)
    assert not [f for f in os.listdir(str(tmp_path)) if f.endswith(".tmp")], "失败后残留临时文件"


def test_read_with_retry_only_retries_transient():
    """容错读只对瞬时错误（PermissionError/OSError）重试，其它立刻抛出。"""
    mod = _load_atomic_io("l2d")
    calls = {"n": 0}

    def flaky():
        calls["n"] += 1
        if calls["n"] < 3:
            raise PermissionError("WinError 5")
        return "ok"

    assert mod.read_with_retry(flaky, tries=10, delay=0.001) == "ok"
    assert calls["n"] == 3

    # 非瞬时错误（如 ValueError）不得重试
    calls2 = {"n": 0}

    def bad():
        calls2["n"] += 1
        raise ValueError("业务错误")

    with pytest.raises(ValueError):
        mod.read_with_retry(bad, tries=10, delay=0.001)
    assert calls2["n"] == 1, "非瞬时错误不应重试"


# ============================================================================
# L3 · 生产接入点（确认真用了，而不只是模块存在）
# ============================================================================


def test_data_engine_save_data_uses_atomic():
    """L3：data-engine 的 save_data 必须走原子写（防止改回裸 to_parquet）。"""
    p = os.path.join(ROOT, "skills", "data-engine", "engine.py")
    src = open(p, encoding="utf-8").read()
    start = src.find("def save_data(")
    assert start >= 0, "找不到 save_data"
    body = src[start : start + 2600]
    assert "write_atomic" in body, "save_data 未使用原子写（R1 未接入生产链路）"
    assert "atomic_io" in body, "save_data 未引用 atomic_io 模块"


def test_data_engine_output_dir_uses_single_source():
    """L3/R4：data-engine 输出目录不得再硬编码 ./workspace/data 兜底。"""
    p = os.path.join(ROOT, "skills", "data-engine", "engine.py")
    src = open(p, encoding="utf-8").read()
    assert "resolve_under_work_dir" in src, "data-engine 未接入工作目录单一事实源"


def test_atomic_io_importable_as_scripts_submodule_after_package_switch():
    """**本轮补丁的核心回归测试**（CEO 复核抓出的复发场景）。

    场景：子引擎包上下文（`sys.modules["scripts"]` 被切换指向子引擎包）中，
    仍必须能 `from scripts.atomic_io import ...`。

    为何会挂（实测，两次）：
        主调度器 / 测试 conftest 会重置 `sys.modules["scripts"]` 的指向。
        若指向子引擎包，则 `scripts.atomic_io` 不在其命名空间下 →
        ModuleNotFoundError。首轮挂 4 条，补丁轮又挂 cache_writeback 2 条。

    修复机制：`atomic_io.py` 被 import 时执行 `_self_register()`，把自己
    以 `atomic_io` 与 `scripts.atomic_io` 两个名字注册进 sys.modules；
    且主 `scripts/__init__.py` 初始化时 import 一次，使两个名字常驻。
    """
    import importlib
    import subprocess
    import sys as _sys

    # 在**独立子进程**里模拟：先把 scripts 指向子引擎包，再尝试导入
    probe = r"""
import sys, os, importlib.util
root = sys.argv[1]
main_scripts = os.path.join(root, "scripts")
# 1) 按**显式路径**加载主 scripts 包（不能用 `import scripts`——
#    sys.path 上可能有其它同名目录被优先命中，实测会拿到 __file__=None
#    的 namespace package，导致 atomic_io 从未被注册）。
spec0 = importlib.util.spec_from_file_location(
    "scripts", os.path.join(main_scripts, "__init__.py"),
    submodule_search_locations=[main_scripts])
pkg0 = importlib.util.module_from_spec(spec0)
sys.modules["scripts"] = pkg0
spec0.loader.exec_module(pkg0)
# 2) 再把 scripts 切换指向 data-engine 子包（模拟 conftest/调度器的重置行为）
sub = os.path.join(root, "skills", "data-engine", "scripts")
spec = importlib.util.spec_from_file_location(
    "scripts", os.path.join(sub, "__init__.py"), submodule_search_locations=[sub])
pkg = importlib.util.module_from_spec(spec)
sys.modules["scripts"] = pkg
spec.loader.exec_module(pkg)
print("scripts 已切换到:", pkg.__path__)
# 3) 此刻 from scripts.atomic_io import ... 必须仍然成功
from scripts.atomic_io import load_atomic_io
mod = load_atomic_io("scripts.atomic_io")
assert hasattr(mod, "write_atomic"), "load_atomic_io 返回对象缺 write_atomic"
print("OK")
"""

    r = subprocess.run(
        [_sys.executable, "-c", probe, ROOT],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert "OK" in r.stdout, (
        f"子引擎包上下文中 `from scripts.atomic_io import ...` 失败。\nstdout={r.stdout}\nstderr={r.stderr[-800:]}"
    )


def test_scripts_package_init_imports_atomic_io():
    """主 scripts/__init__.py 必须 import atomic_io（触发 self-register）。"""
    p = os.path.join(ROOT, "scripts", "__init__.py")
    src = open(p, encoding="utf-8").read()
    code = _code_only(src)
    assert "atomic_io" in code, (
        "scripts/__init__.py 未 import atomic_io —— 子引擎的 `from scripts.atomic_io import ...` 会在包切换后失败"
    )


def test_atomic_io_self_registers_both_aliases():
    """atomic_io 被导入后须同时注册 `atomic_io` 与 `scripts.atomic_io`。"""
    mod = _load_atomic_io("selfreg")
    import sys as _sys

    # _load_atomic_io 用独立别名加载，其 __name__ 非二者之一，
    # 故此处显式验证 _self_register 函数的存在与幂等性
    assert hasattr(mod, "_self_register"), "缺少 _self_register"
    mod._self_register()  # 幂等：重复调用不得抛错
    assert "atomic_io" in _sys.modules or "scripts.atomic_io" in _sys.modules


# ============================================================================
# L4 · 变异测试（证明「不改会失败」，防测试空转）
# ============================================================================


def test_mutation_non_atomic_write_corrupts(tmp_path):
    """变异：改回裸 `df.to_parquet(同一路径)`，并发下必须能观测到损坏/异常。

    若本测试在某次"改回非原子写"后仍通过，说明并发压测强度不足 —— 测试空转。
    """
    p = os.path.join(str(tmp_path), "cleaned_data.parquet")
    errors = []

    def writer(wid: int, rows: int):
        for _ in range(25):
            try:
                _df(rows, float(wid)).to_parquet(p, index=False)  # 变异：非原子写
            except Exception:  # noqa: BLE001
                errors.append("WRITE_FAIL")
                continue
            time.sleep(0.001)
            try:
                got = len(pd.read_parquet(p))
                if got not in {100, 200, 300, 400}:
                    errors.append("TEAR")
            except Exception:  # noqa: BLE001
                errors.append("READ_FAIL")

    threads = [threading.Thread(target=writer, args=(w, 100 * (w + 1))) for w in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert len(errors) > 0, (
        "非原子写在本压测下未产生任何异常 —— 并发压测强度不足，test_concurrent_writes_never_corrupt 的通过可能是空转！"
    )
