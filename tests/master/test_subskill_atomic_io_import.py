"""主路径冒烟测试：子引擎加载后 `from scripts.atomic_io import ...` 必须可用。

来源：2026-08-30 P0 阻断缺陷（F0）回归防护。

背景（勿删，这是本用例存在的理由）：
    execute_stage() 加载子引擎前会清空 sys.modules 中所有 `scripts` 与
    `scripts.*` 键，随后把 sys.modules["scripts"] 切到子引擎包，而子引擎包内
    没有 atomic_io.py。子引擎代码里的 `from scripts.atomic_io import ...`
    因此在子包内查找而抛 ModuleNotFoundError —— 实测 7 个阶段全部失败，
    开箱 0/7 阶段可跑。

    该缺陷此前**完全逃过默认测试集**：唯一覆盖子引擎加载的
    tests/master/test_subskill_loading.py 被标记 heavy，而 pytest.ini 的
    默认 addopts 排除 heavy → 1369 个用例绿灯，主路径却 100% 崩溃。

    本用例刻意保持轻量（不 import 重量级子引擎、不做网络/模型计算），
    因此**不标记 heavy**，能在默认集内被收集执行（由
    test_smoke_test_is_collected_in_default_subset 二次确认，防止
    后续有人误加 marker / 改 addopts 导致再次静默失效）。

覆盖：
- 复现 execute_stage 的清理与切换序列后，atomic_io 可正常导入
- 7 个阶段逐一验证（与 STAGES 常量联动，新增阶段自动纳入）
- 加载器与主引擎 `_ensure_atomic_io_importable` 的契约一致性
"""

from __future__ import annotations

import os
import sys
import importlib
import textwrap

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

# 参与编排的 7 个阶段（与主引擎 STAGES 保持一致，排除 IDLE）
PIPELINE_STAGES = ["DATA", "FACTOR", "MODEL", "BACKTEST", "PORTFOLIO", "EXECUTION", "REPORT"]


def _simulate_engine_stage_load(stage: str) -> None:
    """复现 engine.execute_stage 的模块加载序列（清理 → 切换 → 重建注册）。

    与生产路径的对应关系：
        engine.py  execute_stage:  del sys.modules[scripts.*]
                                  _register_subskill_scripts(stage)
                                  _ensure_atomic_io_importable()   ← 本次修复新增
                                  importlib.import_module(module_name)
    本函数执行前 3 步，随后由断言验证第 4 步所需的导入可用性。
    """
    import engine as master_engine

    for key in list(sys.modules.keys()):
        if key == "scripts" or key.startswith("scripts."):
            del sys.modules[key]
    master_engine._register_subskill_scripts(stage)
    assert master_engine._ensure_atomic_io_importable(), (
        f"阶段 {stage}: _ensure_atomic_io_importable() 返回 False，atomic_io 未能注册"
    )


def _run_engine_stage_load_sequence(stage: str) -> None:
    """**经真实生产代码路径**执行 execute_stage 的模块加载段。

    与 `_simulate_engine_stage_load` 的区别（关键，勿合并）：
        后者在本文件内**自行**调用 `_ensure_atomic_io_importable()`，
        等于"测试自己调用修复函数"，即便生产侧 execute_stage 根本没接上这行，
        测试依然全绿 —— 实测证明：撤销生产侧接线后 11 个用例仍全部 PASSED，
        是**假绿灯**。真正要保证的是"engine.py 里那几行的顺序与存在性"。

    本函数改为直接复用生产侧的加载逻辑，使撤销接线必然失败。
    实现手法：从 engine.py 源码中抽取 execute_stage 的加载块并 exec，
    不复制粘贴一份（复制会与生产代码漂移，再次变成空转断言）。
    """
    import engine as master_engine

    src = _load_engine_stage_block()
    namespace = {
        "sys": sys,
        "importlib": importlib,
        "_register_subskill_scripts": master_engine._register_subskill_scripts,
        "_ensure_atomic_io_importable": master_engine._ensure_atomic_io_importable,
        "stage": stage,
        "module_name": _STAGE_MODULE_PLACEHOLDER,
        "skill_module": None,
    }
    # 把子引擎 import 替换为轻量占位：只验证加载序列本身，不拉起重量级依赖
    namespace["importlib"] = _NoOpImportLib(master_engine)
    exec(compile(src, "<engine.execute_stage:load-block>", "exec"), namespace)

    # 加载序列执行完毕后，缺陷现场语句必须可用
    from scripts.atomic_io import load_atomic_io  # noqa: F401


class _NoOpImportLib:
    """替身 importlib：跳过真实子引擎导入，避免拉起重量级依赖。

    只保留 `import_module` 接口，且不做任何事——本用例关注的是"导入子引擎
    **之前** atomic_io 是否已可用"，子引擎本身是否被导入无关紧要。
    """

    def __init__(self, master_engine):
        self._engine = master_engine

    def import_module(self, name, package=None):  # noqa: D102
        return None


_STAGE_MODULE_PLACEHOLDER = "skills.<placeholder>.engine"


def _load_engine_stage_block() -> str:
    """从 engine.py 源码中定位并抽取 execute_stage 的模块加载块。

    定位方式：以 `for key in list(sys.modules.keys()):` 起始，到
    `skill_module = importlib.import_module(module_name)` 结束（含），
    再向后多取若干行以覆盖"调用被挪到 import 之后"的变异体。
    抽不到源码时抛 AssertionError 让用例失败——宁可红，不可静默跳过。
    """
    engine_path = os.path.join(ROOT, "engine.py")
    with open(engine_path, encoding="utf-8") as f:
        lines = f.readlines()

    start = None
    for i, line in enumerate(lines):
        if "for key in list(sys.modules.keys()):" in line:
            start = i
            break
    assert start is not None, f"engine.py 中未找到模块清理循环，源码结构已变: {engine_path}"

    end = None
    for j in range(start, min(start + 40, len(lines))):
        if "importlib.import_module(module_name)" in lines[j]:
            end = j
            break
    assert end is not None, f"engine.py 中未找到子引擎 import 语句，源码结构已变: {engine_path}"
    import_line_abs = end  # 子引擎 import 的绝对行号，供顺序断言使用

    # 边界向后再取若干行：覆盖"调用被挪到 import 之后"的变异体，
    # 使其由**顺序断言**（而非"未调用"断言）抓到。
    # 若只截到 import 行为止，该变异体会先被"块内找不到调用"拦截，
    # 顺序断言形同虚设——实测发现后修正。
    # 但不得越过 `except` / 更低缩进的语句，否则会把 try 的 except 子句
    # 一并截入，exec 时 IndentationError（实测踩坑，第二次修正）。
    base_indent = len(lines[start]) - len(lines[start].lstrip())
    tail_limit = min(end + 6, len(lines) - 1)
    end = tail_limit
    for j in range(tail_limit, start, -1):
        stripped = lines[j].strip()
        if not stripped:
            continue
        cur_indent = len(lines[j]) - len(lines[j].lstrip())
        # 遇到缩进回落到 try 层级或 except 子句 → 说明已越过 try 块末尾，回退
        if cur_indent <= base_indent or stripped.startswith("except"):
            end = j - 1
            continue
        # 遇到第一条有效语句即停（该行属于 try 块内，保留）
        end = j
        break

    block = "".join(lines[start : end + 1])
    # 源码块处于 try/except 内部，带一级缩进，直接 exec 会 IndentationError
    # （实测踩坑）。统一 dedent 后用 `if True:` 包裹恢复可执行的块级结构。
    # 刻意**不用** try/except 包裹：那会吞掉块内异常，把真实失败变成静默通过。
    block = textwrap.dedent(block)
    block = "if True:\n" + textwrap.indent(block, "    ") + "\n"
    # 结构性断言：生产代码必须包含修复调用，且必须位于子引擎 import 之前。
    # 注意——这里刻意**不**断言函数存在与否，而是断言**调用接线**存在，
    # 因为撤销接线的变异体仍保有函数定义（见 _simulate_engine_stage_load 的说明）。
    assert "_ensure_atomic_io_importable()" in block, (
        "engine.py 的 execute_stage 加载块中未调用 _ensure_atomic_io_importable()。\n"
        "这意味着 F0（DATA 阶段 ModuleNotFoundError: scripts.atomic_io）已回归。\n"
        f"抽取到的代码块:\n{block}"
    )
    seg = lines[start : end + 1]
    call_line = next(k for k, ln in enumerate(seg) if "_ensure_atomic_io_importable()" in ln)
    import_line = import_line_abs - start
    assert call_line < import_line, (
        "_ensure_atomic_io_importable() 必须位于子引擎 import 之前——"
        "顺序颠倒等于修复失效（清理循环已删掉注册，import 时仍会 ModuleNotFoundError）。"
        f"当前 call 行偏移={call_line}, import 行偏移={import_line}\n抽取到的代码块:\n{block}"
    )
    return block


@pytest.mark.parametrize("stage", PIPELINE_STAGES)
def test_atomic_io_importable_after_subskill_switch(stage):
    """每个阶段加载子引擎包后，`from scripts.atomic_io import load_atomic_io` 必须可用。

    这是 F0 的直接回归断言：修复前 7 个阶段全部 ModuleNotFoundError。
    """
    _simulate_engine_stage_load(stage)

    # 此处 import 语句即缺陷现场——不能用任何 try/except 包住后跳过，
    # 否则又变回"静默放行"。
    from scripts.atomic_io import load_atomic_io

    assert callable(load_atomic_io), f"阶段 {stage}: load_atomic_io 不可调用"


@pytest.mark.parametrize("stage", PIPELINE_STAGES)
def test_engine_execute_stage_wires_atomic_io_restore(stage):
    """engine.py 的 execute_stage 加载块**确实接上了** atomic_io 重建调用。

    这是本文件最重要的用例，也是唯一能抓到"撤销接线"变异体的用例。

    为何需要它（实测教训，勿删）：
        第一版只写了 test_atomic_io_importable_after_subskill_switch——它在测试
        内部自行调用 `_ensure_atomic_io_importable()`。注入变异（把 engine.py
        里那三行调用删掉）后，11 个用例**仍全部 PASSED**。原因是测试走的是
        "自己调修复函数"的路径，与生产代码是否接线无关，属**假绿灯**。

        本用例改为从 engine.py 源码抽取加载块并 exec，断言：
          ① 加载块中存在 `_ensure_atomic_io_importable()` 调用
          ② 该调用位于子引擎 import 之前
          ③ 执行该序列后缺陷现场语句可用
        撤销任一条件都会失败。
    """
    _run_engine_stage_load_sequence(stage)


def test_ensure_atomic_io_importable_is_idempotent():
    """重复调用无副作用（幂等性），返回 True 且不改变已注册模块对象。"""
    import engine as master_engine

    _simulate_engine_stage_load("DATA")
    first = sys.modules["scripts.atomic_io"]
    for _ in range(3):
        assert master_engine._ensure_atomic_io_importable() is True
    assert sys.modules["scripts.atomic_io"] is first, "幂等性被破坏：模块对象被重复替换"


def test_ensure_atomic_io_importable_reports_failure_when_file_missing(monkeypatch):
    """模块文件缺失时必须返回 False（不静默、不假装成功）。

    反向验证：确保该函数不是无条件返回 True 的"永远绿灯"实现。
    """
    import engine as master_engine

    for key in list(sys.modules.keys()):
        if key == "scripts" or key.startswith("scripts."):
            del sys.modules[key]

    monkeypatch.setattr(master_engine, "_ATOMIC_IO_PATH", os.path.join(ROOT, "scripts", "__definitely_missing__.py"))
    assert master_engine._ensure_atomic_io_importable() is False


def test_master_engine_module_uses_same_loader_as_this_test():
    """主引擎确实持有本用例所依赖的加载器（防止重命名后本用例空转）。"""
    import engine as master_engine

    assert callable(getattr(master_engine, "_ensure_atomic_io_importable", None))
    assert hasattr(master_engine, "_ATOMIC_IO_PATH")


def test_smoke_test_is_collected_in_default_subset():
    """本文件必须能被默认测试集收集（防止被 marker 或 addopts 排除而静默失效）。

    F0 之所以长期漏网，就是因为覆盖它的用例被 heavy 排除在默认集外。
    本断言在 collect-only 模式下跳过子进程调用（避免递归）。
    """
    if os.environ.get("PYTEST_COLLECT_ONLY"):
        pytest.skip("collect-only 模式下跳过子进程调用，避免递归")

    import subprocess

    result = subprocess.run(
        [sys.executable, "-m", "pytest", "--collect-only", "-q", os.path.abspath(__file__)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=180,
        env={**os.environ, "PYTEST_COLLECT_ONLY": "1"},
    )
    assert "test_atomic_io_importable_after_subskill_switch" in result.stdout, (
        f"本文件未被 pytest 收集（可能被 marker/addopts 排除）:\n{result.stdout[-2000:]}"
    )
    assert "no tests ran" not in result.stdout, f"collect-only 未收集到任何用例:\n{result.stdout[-2000:]}"


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
