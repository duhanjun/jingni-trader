"""pytest 全局配置与共享 fixture。

本文件位于 tests/ 根目录，pytest 启动时会自动加载。

职责：
1. 把项目根加入 sys.path，使 `import engine` / `from scripts.*` 可解析
2. 把 jingni-datafeed scripts 目录加入 sys.path（JingniClient 等模块依赖）
3. 把 tests/fixtures/ 目录加入 sys.path，使各子目录测试可 `import synthetic_data` 等
4. 在每个测试前后保存/恢复 sys.modules['scripts'] 缓存，防止子技能切换 scripts 包时污染
5. mock 掉重量级第三方依赖（sklearn 子模块 / talib / pandas_ta），使测试无需真实安装
6. 显式加载 factor-engine/engine.py 为 `factor_engine_engine` 模块，避免与主调度器 engine.py 同名冲突

目录结构约定（按子 Skill 边界组织）：
    tests/
    ├── conftest.py            ← 本文件（全局）
    ├── pytest.ini             ← 标记配置
    ├── fixtures/              ← 共享测试数据与构造器
    │   ├── synthetic_data.py
    │   ├── mock_datafeed.py
    │   └── sample_contexts.py
    ├── master/                ← 主调度器测试
    ├── data_engine/
    ├── factor_engine/
    ├── strategy_model_engine/
    ├── backtest_engine/
    ├── portfolio_risk_engine/
    ├── execution_monitor_engine/
    ├── reports_engine/
    └── integration/          ← 跨 skill 全链路
"""

import os
import shutil
import sys
import tempfile
import importlib.util
from unittest import mock

import pytest

# 环境级线程/进度护栏：收敛原生扩展（cvxpy/scipy/openblas）的并行线程数到 1，
# 降低 Windows 下原生栈线程竞态引发的 `Windows fatal exception: access violation`
# 概率（OPEN-2026-017 残余根因的长期缓解项，配合 requirements 中 cvxpy 版本 pin）。
# 同时禁用 tqdm 监控线程（该线程出现在 access violation 栈顶），进一步降低竞态面。
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("TQDM_DISABLE", "1")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

# jingni-datafeed scripts 目录（供 JingniClient 等模块 import）
DATAFEED_SCRIPTS = os.path.join(ROOT, "skills", "jingni-datafeed", "scripts")
if DATAFEED_SCRIPTS not in sys.path:
    sys.path.insert(0, DATAFEED_SCRIPTS)

# tests/fixtures/ 目录加入 sys.path，使各子目录测试可 `import synthetic_data` 等
FIXTURES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures")
if FIXTURES_DIR not in sys.path:
    sys.path.insert(0, FIXTURES_DIR)

# 主调度器的 scripts 目录，用于在每个测试前重置 sys.modules['scripts']
MASTER_SCRIPTS_DIR = os.path.join(ROOT, "scripts")
# 主调度器 engine.py 的权威路径：`engine` 是全局共享模块名（主调度器与各子技能
# engine.py 同名）。子技能 engine.py 顶层 `sys.path.insert(0, 自身目录)` 会在
# run_pipeline 运行期把子技能目录推到 sys.path 最前（OPEN-2026-1010-01），此后
# 任何裸 `import engine` 都会命中子技能引擎并缓存进 sys.modules['engine']——
# 仅「弹出污染项」不够（下一次 import 仍按被污染的 sys.path 重新命中），必须
# 由本 conftest 把主调度器引擎**主动预注册**进该槽位。
MASTER_ENGINE_PATH = os.path.join(ROOT, "engine.py")

_master_engine_cache = None


def _get_master_engine_cached():
    """返回主调度器 engine 模块（会话级单例，首次调用时按绝对路径加载）。"""
    global _master_engine_cache
    if _master_engine_cache is not None:
        return _master_engine_cache
    # 若自然 import 已产生主调度器实例，直接收编为单例，避免同进程双实例
    existing = sys.modules.get("engine")
    if existing is not None and os.path.abspath(getattr(existing, "__file__", "")) == os.path.abspath(
        MASTER_ENGINE_PATH
    ):
        _master_engine_cache = existing
        return existing
    spec = importlib.util.spec_from_file_location("engine", MASTER_ENGINE_PATH)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["engine"] = mod
    spec.loader.exec_module(mod)
    _master_engine_cache = mod
    return mod


def _register_master_engine() -> None:
    """把主调度器 engine.py 预注册为 sys.modules['engine']（幂等，覆盖污染态）。"""
    sys.modules["engine"] = _get_master_engine_cached()


@pytest.fixture(autouse=True, scope="session")
def _isolate_quant_work_dir_session():
    """全局隔离（OPEN-2026-0831-20 / W2）：把整测试会话的 QUANT_WORK_DIR 默认
    重定向到会话级临时目录，杜绝任何未显式隔离的测试把运行态数据写进真实
    `workspace/`。

    隔离维度遵循 `skills/reports-engine/scripts/attribution_ledger_path.py` 的既有
    设计：以「工作目录」（每 task 一个 QUANT_WORK_DIR）为隔离维度，而非文件名。

    机制：`scripts/config.py` 的 `WORK_DIR/DATA_DIR/...` 是**导入期模块级常量**
    （config.py:9-17），导入时已快照，裸 setenv 对已导入的模块无效；真正的重算由
    本 conftest 既有的 function 级 autouse fixture `_isolate_scripts_module` 在每个
    用例前重载 scripts 包时完成——本 session fixture 在其之前把 QUANT_WORK_DIR 设为
    临时目录，用例级重载即读到该值，从而 `config.WORK_DIR` 指向临时目录。

    为何 session 级而非 function 级：保留测试间「共享运行态目录」的既有语义，避免
    破坏依赖跨用例 / 跨模块共享同一运行态目录的测试；只是把共享目录从真实
    `workspace/` 移开。各测试模块若自带 `isolated_work_dir` / `_clean_output` 等
    fixture，会在本默认值之上再覆盖为本模块 / 本测试目录，互不影响。

    还原：会话结束后把 QUANT_WORK_DIR 还原为进入前的原值（runner 可能显式设为
    `./workspace`，须原样还原，不得把 `./workspace` 泄漏进后续进程）。

    位置：临时目录落在与仓库同盘符的 `D:/tmp` 下，避免引擎内部若对仓库与
    工作目录做 `os.path.relpath` 时跨盘符抛 ValueError（OPEN-2026-0831-42 同源）。
    """
    _repo_drive = os.path.splitdrive(ROOT)[0] or "D:"
    _backup_parent = os.path.join(_repo_drive, "tmp")
    os.makedirs(_backup_parent, exist_ok=True)
    work_dir = tempfile.mkdtemp(prefix="jingni_qwd_", dir=_backup_parent)
    prev = os.environ.get("QUANT_WORK_DIR")
    os.environ["QUANT_WORK_DIR"] = work_dir
    try:
        yield work_dir
    finally:
        if prev is None:
            os.environ.pop("QUANT_WORK_DIR", None)
        else:
            os.environ["QUANT_WORK_DIR"] = prev
        # 会话结束回收临时工作目录（2026-10-11）：原实现只还原环境变量、不删目录，
        # 每个测试会话在 D:/tmp 积累一个 jingni_qwd_* 目录（含 parquet/mlflow.db 等，
        # 单个可达数百 MB）。ignore_errors=True：Windows 下引擎若有句柄未释放
        # （sqlite/mlflow），残留部分留待系统清理，不因回收失败打断会话收尾。
        shutil.rmtree(work_dir, ignore_errors=True)


def _reset_master_scripts() -> None:
    """把主调度器的 scripts 包重新注册为 sys.modules['scripts']。

    MasterEngine.execute_stage 在切换子技能时会覆盖该槽位，这里在测试
    入口恢复为主 scripts 包，确保 `from scripts.context import Context`
    总能解析到 jingni-trader/scripts/context.py。
    """
    # 清掉所有 scripts.* 缓存
    for key in list(sys.modules.keys()):
        if key == "scripts" or key.startswith("scripts."):
            sys.modules.pop(key, None)
    # 用主 scripts 目录重新加载 scripts 包
    init_py = os.path.join(MASTER_SCRIPTS_DIR, "__init__.py")
    if os.path.exists(init_py):
        spec = importlib.util.spec_from_file_location(
            "scripts",
            init_py,
            submodule_search_locations=[MASTER_SCRIPTS_DIR],
        )
        pkg = importlib.util.module_from_spec(spec)
        sys.modules["scripts"] = pkg
        spec.loader.exec_module(pkg)


@pytest.fixture(scope="module", autouse=True)
def _isolate_scripts_module_at_module_boundary():
    """模块级边界上把 `sys.modules['scripts']` 归位到主 scripts 包（顺序护栏）。

    为什么需要这道闸（实测，非推测）：

    pytest 的 fixture 闭包按**作用域由大到小**排序（session → package → module →
    class → function），因此 **module 级 fixture 先于 function 级 autouse fixture
    执行**。也就是说，任何在 module 级 fixture 里 `import engine` 的用例
    （如 `tests/master/test_cache_fingerprint_scope.py` 的 `engine_mod`）都拿不到
    下面 `_isolate_scripts_module` 的归位保护——它看到的是上一个测试模块遗留的
    `sys.modules['scripts']` 槽位。

    该槽位是子技能共用的（engine.execute_stage 切换子技能时会覆盖它），
    一旦上一个模块把它留在 execution-monitor-engine 的包上，
    `from scripts.config import DATA_DIR` 就解析到子技能的 config.py
    （那里没有 DATA_DIR）→ ImportError → 整个文件 54 条用例在 setup 阶段全 error。
    远端 run 33471429647 的 54 errors 全部由此产生，且**只**在整套件连跑时
    复现（单跑该文件永远是绿的），故长期逃逸。

    本闸与 function 级那道是互补的两层：
      - 本闸：module 级 fixture 执行前归位（消掉 54 error 的根因）
      - function 级闸：每个用例前后隔离（既有行为，未改动）
    刻意**不在** teardown 恢复旧槽位：恢复会把污染态继续往下传，
    不恢复反而切断了跨模块传播链。

    2026-10-10（OPEN-2026-1010-01）增补 `engine` 槽位护栏：`engine` 与 `scripts`
    同为跨技能共享的全局槽位名，上一个模块若把子技能 engine.py 留在该槽位，
    本模块所有 `import engine` 全部命中错误模块（AttributeError: MasterEngine）。
    处理方式是**预注册**主调度器引擎（非仅弹出污染项）：弹出后下一次
    `import engine` 仍会按被 run_pipeline 污染的 sys.path 重新命中子技能引擎，
    只有把权威实例放进槽位才能与 sys.path 顺序彻底解耦；是主调度器实例时
    保留缓存单例（避免逐用例重复执行 engine.py）。
    """
    _reset_master_scripts()
    _register_master_engine()
    yield


@pytest.fixture(autouse=True)
def _isolate_scripts_module():
    """每个测试前后保存/恢复 sys.modules 中 scripts 相关缓存。

    防止某个测试调用的 MasterEngine.run_pipeline 污染后续测试。

    2026-10-10（OPEN-2026-1010-01）增补 `engine` 槽位：与 scripts 同理，
    用例内若发生「裸 import engine 命中子技能 engine.py」（sys.path 被子技能
    engine.py 顶层的 insert(0) 污染时），槽位会被错误模块占据；teardown 恢复
    用例前的值，可切断向同模块后续用例的传播（跨模块传播由 module 边界闸兜底）。
    """
    saved = {k: sys.modules.get(k) for k in list(sys.modules.keys()) if k == "scripts" or k.startswith("scripts.")}
    saved["engine"] = sys.modules.get("engine")
    # 测试开始前先重置为主 scripts 包，并预注册主调度器 engine（覆盖任何污染态）
    _reset_master_scripts()
    _register_master_engine()
    try:
        yield
    finally:
        # 测试结束后恢复到测试前的状态
        for key in list(sys.modules.keys()):
            if key == "scripts" or key.startswith("scripts."):
                sys.modules.pop(key, None)
        for k, v in saved.items():
            if v is not None:
                sys.modules[k] = v
            elif k == "engine":
                # engine 用例前不存在、用例中被引入 → 清掉，保持「用例前无」语义
                sys.modules.pop("engine", None)
            # scripts* 键用例前不存在时无需处理：上方循环已全部弹出


# Mock 重量级第三方依赖，使 factor-engine.engine 可在无 sklearn/talib 环境下 import
# strategy-model-engine 顶层有 `from sklearn.ensemble import ...` 等，需拆成多个子模块
# （neural_network：REQ-2026-1014 MLP 入库批引入的顶层 import，漏 mock 会使
#  tests/master/test_f7_f8_guards.py 在模块导入期 ModuleNotFoundError——2026-10-15 实测）
for _mod_name in (
    "sklearn",
    "sklearn.linear_model",
    "sklearn.ensemble",
    "sklearn.model_selection",
    "sklearn.neural_network",
    "talib",
    "pandas_ta",
):
    if _mod_name not in sys.modules:
        _mock_mod = mock.MagicMock()
        # 补 __spec__：MagicMock 是 dunder 缺失对象，getattr(mod, "__spec__", None)
        # 得 None，使 importlib.util.find_spec() 抛 ValueError（"__spec__ is not set"）。
        # pandas_ta_classic._meta 在 import 期就用 find_spec 探测 talib/backtrader
        # 等可选集成，实测会让 test_ta_library_compute_prefixed 等用例整片失败。
        from importlib.machinery import ModuleSpec as _ModuleSpec

        _mock_mod.__spec__ = _ModuleSpec(_mod_name, loader=None)
        sys.modules[_mod_name] = _mock_mod

# factor-engine 目录
FACTOR_ENGINE_DIR = os.path.join(ROOT, "skills", "factor-engine")

# 显式加载 factor-engine/engine.py 为独立模块（避免与主调度器 engine.py 同名冲突）
# 关键：factor-engine 和主调度器都有 `scripts/config.py`，但内容不同。
# 加载 factor_engine_engine 时临时让 factor-engine 的 scripts 包接管，
# 加载完后恢复原始缓存，使后续 `import engine`（主调度器）的
# `from scripts.config import WORK_DIR` 能正确解析到 jingni-trader/scripts/config.py
if "factor_engine_engine" not in sys.modules:
    # 保存可能已存在的 scripts 相关缓存
    _saved = {k: sys.modules.get(k) for k in ("scripts", "scripts.config", "scripts.context", "scripts.archive")}

    # 临时把 FACTOR_ENGINE_DIR 放到 sys.path 最前面
    sys.path.insert(0, FACTOR_ENGINE_DIR)

    _fe_engine_path = os.path.join(FACTOR_ENGINE_DIR, "engine.py")
    _spec = importlib.util.spec_from_file_location("factor_engine_engine", _fe_engine_path)
    _fe_mod = importlib.util.module_from_spec(_spec)
    sys.modules["factor_engine_engine"] = _fe_mod
    _spec.loader.exec_module(_fe_mod)

    # 加载完后：恢复原始 scripts 缓存（如果原来有就恢复，没有就清除）
    for _name, _orig in _saved.items():
        if _orig is not None:
            sys.modules[_name] = _orig
        else:
            sys.modules.pop(_name, None)

    # 从 sys.path 彻底移除 FACTOR_ENGINE_DIR
    # （expression/factors 等内部模块已加载到 sys.modules，不再需要 sys.path 查找）
    while FACTOR_ENGINE_DIR in sys.path:
        sys.path.remove(FACTOR_ENGINE_DIR)
