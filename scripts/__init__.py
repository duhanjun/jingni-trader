"""jingnitrader 主调度器包"""

# ── atomic_io 跨包可用性注册（R1/R4/R5 补丁，2026-08-29）──────────────
# 为何在此 import（勿删）：
#   子引擎代码（skills/*/engine.py）里写 `from scripts.atomic_io import ...`。
#   当 `sys.modules["scripts"]` 被切换指向某个子引擎包时（主调度器 / 测试
#   conftest 的动态行为），该语句会抛
#       ModuleNotFoundError: No module named 'scripts.atomic_io'
#   （实测：首轮挂 4 条测试，补丁轮又挂 cache_writeback 2 条）。
#
#   atomic_io.py 在被 import 时会执行 `_self_register()`，把自己以
#   `atomic_io` 与 `scripts.atomic_io` 两个名字注册进 sys.modules。
#   **本包初始化时先 import 一次**，两个名字即常驻 sys.modules，
#   后续子引擎的 `from scripts.atomic_io import X` 直接从 sys.modules
#   命中，不再走包查找，因此不受 scripts 指向切换影响。
#
#   失败不阻断（导入环境异常时降级为「未注册」，由调用方报错暴露）。
try:  # noqa: SIM105
    from . import atomic_io as _atomic_io  # noqa: F401
except Exception:  # noqa: BLE001
    pass

# 兜底：即使上面的相对导入因故失败（如 __init__ 以非包方式被加载），
# 也按文件路径把 atomic_io 注册到 sys.modules，保证子引擎的
# `from scripts.atomic_io import ...` 始终可解析。
if "scripts.atomic_io" not in __import__("sys").modules:
    try:  # noqa: SIM105
        import importlib.util as _ilu
        import os as _os
        import sys as _sys

        _p = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "atomic_io.py")
        if _os.path.isfile(_p):
            _sp = _ilu.spec_from_file_location("atomic_io", _p)
            if _sp and _sp.loader:
                _m = _ilu.module_from_spec(_sp)
                _sys.modules["atomic_io"] = _m
                _sp.loader.exec_module(_m)
                _sys.modules.setdefault("scripts.atomic_io", _m)
    except Exception:  # noqa: BLE001
        pass
