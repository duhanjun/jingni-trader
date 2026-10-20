"""factor-engine 调用 data-engine pit 模块的薄包装。

避免直接 import data-engine 的模块（会污染 sys.path），
改为动态加载并缓存模块引用。

参考 PRD 第十章 10.7 跨 Skill 依赖处理方案。
"""

from __future__ import annotations

import importlib.util as _ilu
import logging
import os
from pathlib import Path

logger = logging.getLogger("factor_engine.pit_guard")

_CACHED_MODULE = None
_PATH_POLICY_PATH: Path | None = None


def _resolve_pit_path() -> Path:
    """解析 data-engine/scripts/pit.py 的绝对路径。

    支持三种场景：
    1. 从项目根目录运行（cwd 或父目录含 skills/data-engine）
    2. 从 factor-engine 目录运行（向上查找 skills/data-engine）
    3. 部署端拍平布局（workbuddy 打包把 skills/X/scripts/pit.py
       拍平为 X/scripts__pit.py，如 factor-engine/scripts__pit_guard.py
       与 data-engine/scripts__pit.py 平级）——
       2026-10-16 修复：此前只探测嵌套路径，部署端必 FileNotFoundError，
       导致 financial/valuation 因子类别整体被跳过、基本面报告渲染空壳。

    嵌套与拍平两种布局形态都参与探测，existence 判定幂等，命中即缓存。
    """
    global _PATH_POLICY_PATH
    if _PATH_POLICY_PATH is not None and _PATH_POLICY_PATH.exists():
        return _PATH_POLICY_PATH

    # 候选路径：从本文件位置向上查找
    candidates = []
    current = Path(__file__).resolve().parent
    for _ in range(6):  # 最多向上 6 层
        # 嵌套布局（源侧）：skills/data-engine/scripts/pit.py
        candidates.append(current / "skills" / "data-engine" / "scripts" / "pit.py")
        candidates.append(current / "data-engine" / "scripts" / "pit.py")
        # 拍平布局（部署端）：data-engine/scripts__pit.py
        candidates.append(current / "skills" / "data-engine" / "scripts__pit.py")
        candidates.append(current / "data-engine" / "scripts__pit.py")
        current = current.parent

    # 也支持从项目根目录的 skills/factor-engine/scripts/ 向上找
    for c in candidates:
        if c.exists():
            _PATH_POLICY_PATH = c
            return c

    # 兜底：尝试 QUANT_WORK_DIR 环境变量
    work_dir = os.environ.get("QUANT_WORK_DIR", "")
    if work_dir:
        # 嵌套布局：<work_dir>/../skills/data-engine/scripts/pit.py
        p = Path(work_dir).parent / "skills" / "data-engine" / "scripts" / "pit.py"
        if p.exists():
            _PATH_POLICY_PATH = p
            return p
        # 拍平布局（部署端）：<work_dir>/../data-engine/scripts__pit.py
        p = Path(work_dir).parent / "data-engine" / "scripts__pit.py"
        if p.exists():
            _PATH_POLICY_PATH = p
            return p

    raise FileNotFoundError("无法定位 data-engine/scripts/pit.py，请确认从项目根目录运行")


def _load_pit_module():
    """动态加载 data-engine 的 pit 模块（缓存）。"""
    global _CACHED_MODULE
    if _CACHED_MODULE is not None:
        return _CACHED_MODULE
    pit_path = _resolve_pit_path()
    spec = _ilu.spec_from_file_location("_data_engine_pit", str(pit_path))
    mod = _ilu.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _CACHED_MODULE = mod
    logger.debug(f"已动态加载 pit 模块: {pit_path}")
    return mod


def pit_filter(df, asof: str, caller: str = ""):
    """PIT 过滤的薄包装，委托给 data-engine 的 pit_filter。"""
    mod = _load_pit_module()
    if caller:
        return mod.ensure_pit_filtered(df, asof, caller=caller)
    return mod.pit_filter(df, asof)


def is_strict_mode() -> bool:
    """是否严格模式。"""
    mod = _load_pit_module()
    return mod._is_strict_mode()
