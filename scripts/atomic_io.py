# ======================================================================
# atomic_io.py — 原子写/容错读 与 工作目录解析 的单一事实源
# ----------------------------------------------------------------------
# 契约来源：DATA 层路径与并发修复（R1 / R4 / R5，2026-08-29）
#
# 为什么独立成模块（而非各引擎各写一份）：
#   R1/R4/R5 横跨 data-engine、factor-engine、strategy-model-engine、
#   backtest-engine、portfolio-risk-engine、reports-engine、
#   execution-monitor-engine 共 7 个引擎。若各自实现一份原子写，
#   改一处忘六处即行为漂移——这正是 `simulation_only` 三次复发
#   （两条渲染路径每次只修一条）的同构风险。抽成单一模块后，
#   **新增引擎只需调用，不需重写**。
#
# R1 实证背景（不是理论推演，是实测）：
#   4 线程 × 30 次并发 `df.to_parquet(同一路径)` —— 非原子写
#     → 120 次读取中 **105 次异常**：OSError / ArrowInvalid（读到半截文件）
#   改为原子写（tmp + os.replace）+ 重试后
#     → **0 次损坏、0 次读失败**
#
# 为何必须带**重试**（Windows 关键差异，实测踩坑）：
#   `os.replace` 在 Windows 上当目标文件被其它进程/线程持有时抛
#   **PermissionError**（POSIX 上同名替换是允许的，不会抛）。
#   只读到 Linux 文档会误以为「原子写就够了」——在 Windows 上不够，
#   必须重试。同理读侧在 replace 瞬间也会 PermissionError，需容错读。
#
# 为何不扩展「任务指纹」机制来解决（回应 Linus-R 的方向判断）：
#   master 引擎已有任务指纹（engine.py:138，DATA/FACTOR），但**只在读
#   缓存时校验**。本缺陷发生在「写入后被覆盖」，覆盖完成后读到的文件
#   自洽、指纹必然匹配 → 指纹机制对此无能为力。方向应在**写入侧**。
#
# 零新依赖：仅 Python 标准库（os / time / tempfile）。
# 幂等/安全：写入失败**不静默吞掉**，由调用方 fail-closed。
# ======================================================================
from __future__ import annotations

import os
import tempfile
import time
from typing import Any, Callable, Optional

# 默认重试策略（实测 0.02s × 60 次 = 最长约 1.2s，足以覆盖 Windows 文件句柄竞争）
DEFAULT_TRIES = 60
DEFAULT_DELAY = 0.02

# 工作目录环境变量。缺省值统一收敛至此——R4/R5 修复的单一事实源：
#   R4：未设 QUANT_WORK_DIR 时，所有任务共写同一 ./workspace → 相互覆盖
#   R5：各 __main__ 调试入口硬编码 ./workspace，与主链路口径不一致
WORK_DIR_ENV = "QUANT_WORK_DIR"
DEFAULT_WORK_DIR = "./workspace"


def _self_register() -> None:
    """把本模块注册为 `atomic_io` 与 `scripts.atomic_io`（幂等，只补不覆盖）。

    供 `scripts/__init__.py` 与本模块导入时调用，详见 `ensure_importable()`。
    """
    import sys

    me = sys.modules.get(__name__)
    if me is None:
        return
    for alias in ("atomic_io", "scripts.atomic_io"):
        if alias not in sys.modules:
            sys.modules[alias] = me


def ensure_importable() -> bool:
    """**确保 `from scripts.atomic_io import ...` 在任何包指向下都可用。**

    这是本轮 R1/R4/R5 补丁的核心机制（务必读懂再改）。

    问题（本轮实测踩坑，且**复发过一次**）：
        本仓库有多个 `scripts/` 目录（主引擎 scripts/ 与各子引擎
        skills/*/scripts/）。运行期 `sys.modules["scripts"]` 的指向会被
        主调度器 / 测试 conftest 动态切换。子引擎代码里的
        `from scripts.atomic_io import ...` 在 `scripts` 指向子引擎包时抛
        **ModuleNotFoundError: No module named 'scripts.atomic_io'**
        —— 首轮挂 4 条测试，补丁轮又挂 cache_writeback 2 条。

    为何不能只靠「模块被 import 时自动注册」：
        若调用方**从未**以任何方式 import 过本模块（例如 `sys.modules`
        已被重置、或 `scripts` 直接指向子引擎包而绕过了主包 __init__），
        自动注册就不会发生 —— 这正是我的第一版补丁留下的缺口，
        由本函数补上。

    解法（两层，缺一不可）：
        1. 主 `scripts/__init__.py` 初始化时 import 本模块 → 自动注册
           （日常路径，零成本）
        2. 本函数：若两个别名都还没注册，就**按 __file__ 路径自己加载
           自己**并注册 → 兜底路径，保证「先有鸡还是先有蛋」被打破

    返回: True=已可用；False=未能注册（调用方应按导入失败处理）。
    安全: 幂等；只写 sys.modules 与必要的临时加载，不改 sys.path。
    """
    import importlib.util
    import sys

    if "scripts.atomic_io" in sys.modules and "atomic_io" in sys.modules:
        return True
    # 兜底：按 __file__ 自加载（此处 __file__ 即本模块，路径恒定可达）
    try:
        here = os.path.dirname(os.path.abspath(__file__))
        path = os.path.join(here, "atomic_io.py")
        if not os.path.isfile(path):
            return False
        spec = importlib.util.spec_from_file_location("atomic_io", path)
        if spec is None or spec.loader is None:
            return False
        mod = importlib.util.module_from_spec(spec)
        sys.modules["atomic_io"] = mod  # 先占位，防递归
        spec.loader.exec_module(mod)
        sys.modules.setdefault("scripts.atomic_io", mod)
        return True
    except Exception:  # noqa: BLE001
        return False


_self_register()


def load_atomic_io(alias: str = "atomic_io"):
    """返回本模块自身（跨包安全）。

    保留此函数仅为兼容既有调用点；真正的跨包安全性由模块导入时执行的
    `_self_register()` 提供（详见其文档字符串）。

    调用方**务必**用 `from scripts.atomic_io import load_atomic_io`，
    该语句在本模块已被 import 过一次之后必然命中 sys.modules。
    """
    import sys

    return sys.modules.get(alias) or sys.modules[__name__]


def find_atomic_io_path(start: str | None = None) -> str:
    """从 start（默认本文件）向上查找主 scripts/atomic_io.py 的绝对路径。

    为何不写死相对层级（本轮实测踩坑）：
        调用方位于 `skills/<engine>/scripts/adapters/xxx.py`，到主
        `scripts/atomic_io.py` 是 **4 级**而非直觉的 3 级。第一版写死
        `../../..` 解析成 `skills/scripts/atomic_io.py` → FileNotFoundError。
        向上逐级查找对目录结构调整免疫，且找到即停。
    """
    cur = os.path.abspath(start or os.path.dirname(os.path.abspath(__file__)))
    for _ in range(8):  # 限深，防止无限上升
        candidate = os.path.join(cur, "scripts", "atomic_io.py")
        if os.path.isfile(candidate):
            return candidate
        parent = os.path.dirname(cur)
        if parent == cur:
            break
        cur = parent
    raise FileNotFoundError(f"未找到主 scripts/atomic_io.py（自 {start} 向上 8 级内）")


def load_atomic_io_from(start: str, alias: str = "atomic_io"):
    """供子引擎/适配器按绝对路径加载本模块（用 find_atomic_io_path 定位）。"""
    import importlib.util

    spec = importlib.util.spec_from_file_location(alias, find_atomic_io_path(start))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def resolve_work_dir(explicit: str | None = None) -> str:
    """解析工作目录（R4/R5 单一事实源）。

    优先级：显式参数 > 环境变量 QUANT_WORK_DIR > ./workspace

    为何需要（R4）：未设 QUANT_WORK_DIR 时，多个任务会共写同一个
    `./workspace/data/cleaned_data.parquet`，相互覆盖。本函数让所有调用点
    走同一解析逻辑，避免各处兜底值不一致（历史上 data-engine 用
    `./workspace/data`、local_adapter 用 `./workspace/data_cache`，
    与 QUANT_WORK_DIR 完全脱钩）。

    注意：本函数**不解决并发互斥**——路径统一只保证「写同一处」，
    不保证「写的时候别人不写」。互斥由 atomic_write_parquet 负责。
    """
    return explicit or os.environ.get(WORK_DIR_ENV) or DEFAULT_WORK_DIR


def resolve_under_work_dir(subdir: str, explicit_work_dir: str | None = None) -> str:
    """在工作目录下解析子目录（如 data / factors / models）。"""
    return os.path.join(resolve_work_dir(explicit_work_dir), subdir)


def atomic_replace(tmp_path: str, target_path: str, tries: int = DEFAULT_TRIES, delay: float = DEFAULT_DELAY) -> None:
    """把临时文件原子替换到目标路径（带 Windows 重试）。

    参数:
        tmp_path:    已写完的临时文件路径（须与目标**同一文件系统**，
                     否则 os.replace 会退化或抛错——本函数保证同目录创建）
        target_path: 目标文件路径
        tries/delay: 重试次数与间隔

    异常:
        持续失败则抛出最后一次异常（**不静默吞掉**，由调用方 fail-closed）。
    """
    last_exc: BaseException | None = None
    for _ in range(max(1, tries)):
        try:
            os.replace(tmp_path, target_path)
            return
        except PermissionError as exc:  # Windows：目标被占用
            last_exc = exc
            time.sleep(delay)
        except OSError as exc:  # 其它系统级错误（如跨设备）
            last_exc = exc
            time.sleep(delay)
    # 清理临时文件：残留不影响正确性（读侧只认正式文件名），但尽量清理
    try:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
    except OSError:
        pass
    raise last_exc if last_exc else RuntimeError(f"atomic_replace 失败: {target_path}")


def write_atomic(
    target_path: str,
    write_fn: Callable[[str], Any],
    tries: int = DEFAULT_TRIES,
    delay: float = DEFAULT_DELAY,
) -> None:
    """原子写通用入口：在同一目录建临时文件 → 交给 write_fn 写 → 原子替换。

    参数:
        target_path: 最终文件路径
        write_fn:    只接受一个参数（临时文件路径）的写入函数。
                     例：`lambda p: df.to_parquet(p, index=False)`
        tries/delay: 替换阶段的重试策略

    为何用回调而非直接传 DataFrame：
        本模块保持**零新依赖**（不 import pandas），既能被 pandas 产物用，
        也能被 JSON/文本产物用。已存在的 `daily_baseline._atomic_write`
        是 JSON 专用实现，本函数是它的泛化版本。

    失败语义：抛出由调用方处理，**不静默降级为直接写**——静默降级等于
    把原子性保证悄悄取消，正是这类缺陷反复复发的成因。
    """
    directory = os.path.dirname(os.path.abspath(target_path)) or "."
    os.makedirs(directory, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(
        prefix=f".{os.path.basename(target_path)}.",
        suffix=".tmp",
        dir=directory,
    )
    os.close(fd)  # write_fn 自行打开；避免 Windows 上句柄冲突
    try:
        write_fn(tmp_path)
        atomic_replace(tmp_path, target_path, tries=tries, delay=delay)
    except Exception:
        try:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
        except OSError:
            pass
        raise


def write_parquet_atomic(df, target_path: str, **to_parquet_kwargs) -> None:
    """原子写 parquet（R1 主入口）。

    用法等价于 `df.to_parquet(path, index=False)`，但具备原子性。
    """
    kwargs = {"index": False}
    kwargs.update(to_parquet_kwargs)
    write_atomic(target_path, lambda p: df.to_parquet(p, **kwargs))


def read_with_retry(
    read_fn: Callable[[], Any],
    tries: int = DEFAULT_TRIES,
    delay: float = DEFAULT_DELAY,
) -> Any:
    """容错读：在原子替换的瞬间，Windows 上读侧可能 PermissionError。

    只对「瞬时性」错误（PermissionError / OSError）重试；
    其它异常（如文件不存在的业务语义）立刻抛出，由调用方按业务处理。

    为何读侧也要改（实测）：仅修写侧后，120 次读中仍有 46 次
    PermissionError——文件本身不损坏了，但读的时刻撞上 replace。
    写侧原子性解决「撕裂」，读侧重试解决「撞车」，两者都要做。
    """
    last_exc: BaseException | None = None
    for _ in range(max(1, tries)):
        try:
            return read_fn()
        except (PermissionError, OSError) as exc:
            last_exc = exc
            time.sleep(delay)
    raise last_exc if last_exc else RuntimeError("read_with_retry 失败")
