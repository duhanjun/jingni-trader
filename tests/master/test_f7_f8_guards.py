"""F7 / F8 守卫测试（OPEN-2026-0831-26）。

背景：
    W4 收敛轮修复了四条静默失效路径（F4 缓存键错配 / F5 EXECUTION 路径错配 /
    F7 模型回收 / F8 同名常量歧义），但 **F7 与 F8 没有守卫**：

    · F7：`strategy-model-engine/engine.py` 的 `_prune_timestamped_models()` 在回收
      `model_<ts>.pkl` 时靠 `name != "model_latest.pkl"` 这一行保护固定名指针。
      该指针正是 F4 修好的 MODEL 缓存键（`EXPECTED_ARTIFACTS["MODEL"]`）。
      一旦有人把这一行保护去掉，MODEL 缓存键被回收 → **F4 静默回退**，
      现象与修复前完全一致（每轮全量重跑，指纹校验对象为不存在的路径），
      而既有 `test_expected_artifacts_path_contract.py` 只断言「生产者源码含
      落盘语句」，**不覆盖回收路径，故不会转红**。

    · F8：master `scripts/config.py` 的常量原名 `AUDIT_LOG_PATH`，与
      execution 侧同名常量**取值不同**（那里=<EXECUTION_DIR>/trade_log.jsonl，
      这里=<LOG_DIR>/audit.log）。改名加 `MASTER_` 前缀以消除歧义。
      若后人改回旧名，「同名不同值」复现，而既有契约测试亦不转红。

本文件为这两处各补一条守卫，并声明对应的变异对照（见文件末 MUTATION 段）。

★ 与既有测试的关系：本文件**只做增量**，不修改既有断言语义
  （OPEN-2026-0831-26 硬约束：仅标准库、零新依赖、不得改动既有断言）。

★ 隔离：全部在 tmp_path 下操作，不触碰真实 workspace，无网络、无 pipeline。

标记：unit（无网络/无重型依赖/无 pipeline）
"""

from __future__ import annotations

import importlib.util as ilu
import os
import sys
from pathlib import Path

import pytest

pytestmark = [pytest.mark.skill_master, pytest.mark.unit]

ROOT = Path(__file__).resolve().parents[2]
SKILLS = ROOT / "skills"
STRATEGY_MODEL_ENGINE = SKILLS / "strategy-model-engine" / "engine.py"
MASTER_SCRIPTS_CONFIG = ROOT / "scripts" / "config.py"

# 覆盖 DIR 推导的环境变量：必须清空，否则 tmp 隔离失效
_ENV_OVERRIDES = (
    "QUANT_DATA_DIR",
    "MODEL_DIR",
    "FACTOR_DIR",
    "BACKTEST_DIR",
    "PORTFOLIO_DIR",
    "EXECUTION_DIR",
    "REPORT_DIR",
    "LOG_DIR",
    "WORK_DIR",
    "QUANT_WORK_DIR",
)


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch, tmp_path):
    """清空会污染 DIR 推导的环境变量，并把工作根目录钉在 tmp_path。

    ★ 同时**保存并还原 sys.modules**：本文件会把 sys.modules['scripts'] 显式
    绑定到子 skill 或主 scripts 包（见 _bind_scripts_pkg），若不还原，
    后续测试文件里的 `from scripts.config import ...` 会解析到本文件遗留的包，
    产生 ImportError —— 本仓已登记该类污染
    （project_sys_modules_contamination.md：诊断特征=单独跑过、整目录跑挂）。
    实测：不还原时，同目录 test_stage_metadata_merge.py 的 7 条用例全部 ERROR。
    """
    # 只保存 scripts 包相关的键（与既有 contract 测试同口径）
    saved_modules = {k: v for k, v in sys.modules.items() if k == "scripts" or k.startswith("scripts.")}
    saved_path = list(sys.path)
    for k in _ENV_OVERRIDES:
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("QUANT_WORK_DIR", str(tmp_path))
    try:
        yield
    finally:
        # 回滚两条通道（sys.modules=已导入通道，sys.path=待解析通道），
        # 并把 scripts 包**整个移除**而非复原 —— 与既有
        # test_expected_artifacts_path_contract.py 同口径。
        # 实测：仅 update(saved_modules) 还原时，master/engine.py 的
        # `from scripts.config import WORK_DIR` 仍解析到子 skill 包而 ImportError。
        sys.path[:] = saved_path
        for key in list(sys.modules.keys()):
            if key == "scripts" or key.startswith("scripts.") or key.startswith("_f7") or key.startswith("_f8"):
                sys.modules.pop(key, None)
        sys.modules.update(saved_modules)


def _reset_scripts_pkg() -> None:
    """清空 sys.modules 中的 scripts 包，使下一次 import 按当前环境变量重算 DIR。

    本仓库多个 skill 各有自己的 `scripts` 包（主包 + 各子 skill 包），
    `sys.modules['scripts']` 的优先级高于 `sys.path`，不清理会串到别的包
    （本仓已因此出过 ImportError，见 project_sys_modules_contamination.md）。
    """
    for key in list(sys.modules.keys()):
        if key == "scripts" or key.startswith("scripts."):
            sys.modules.pop(key, None)


def _bind_scripts_pkg(scripts_dir: Path) -> None:
    """把 sys.modules['scripts'] 显式绑定到指定 scripts 目录。

    不用 sys.path 抢占式导入：`sys.path[0]` 会被反复抢占（三次采样三个不同值），
    裸 `importlib.import_module("engine")` 能跑通纯属**时序侥幸**。
    显式绑定后，engine.py 内的 `from scripts.config import ...` 一定解析到
    目标 scripts 包，与 sys.path 当前状态无关。
    """
    _reset_scripts_pkg()
    spec = ilu.spec_from_file_location(
        "scripts",
        str(scripts_dir / "__init__.py"),
        submodule_search_locations=[str(scripts_dir)],
    )
    pkg = ilu.module_from_spec(spec)
    sys.modules["scripts"] = pkg
    spec.loader.exec_module(pkg)


def _load_by_path(mod_name: str, path: Path):
    """按文件路径加载模块（规避多个 skill 各有 scripts 包的冲突）。"""
    sys.modules.pop(mod_name, None)
    spec = ilu.spec_from_file_location(mod_name, str(path))
    mod = ilu.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _load_strategy_model_engine(mod_name: str):
    """加载 strategy-model-engine/engine.py，并**先绑定它自己的** scripts 包。

    ⚠️ 关键点：该 engine.py 顶部 `from scripts.config import (... MODEL_KEEP_N ...)`，
    而 `MODEL_KEEP_N` **只在子 skill 自己的 scripts/config.py 里定义**
    （主 scripts/config.py 没有）。故必须绑定子 skill 的 scripts 目录，
    绑到主包会 ImportError（首版守卫即因此 2 failed）。
    """
    _bind_scripts_pkg(SKILLS / "strategy-model-engine" / "scripts")
    return _load_by_path(mod_name, STRATEGY_MODEL_ENGINE)


def _load_master_scripts_config(mod_name: str):
    """加载主 scripts/config.py（该模块自身即 scripts 包成员，需绑定主包）。"""
    _bind_scripts_pkg(ROOT / "scripts")
    return _load_by_path(mod_name, MASTER_SCRIPTS_CONFIG)


# ---------------------------------------------------------------------------
# F7 守卫：模型回收不得误删固定名指针 model_latest.pkl
# ---------------------------------------------------------------------------


class TestF7ModelPointerPruneGuard:
    """F7 守卫：`model_latest.pkl` 是 MODEL 缓存键，回收逻辑**永不**删除它。

    既有 `test_expected_artifacts_path_contract.py` 只断言「生产者源码含
    `os.path.join(<dir>, 'model_latest.pkl')` 落盘语句」，**不调用回收函数**，
    故回收误删指针时它不转红。本类补上这个缺口。
    """

    def test_prune_never_removes_fixed_name_pointer(self, tmp_path):
        """构造含指针 + 超量时间戳文件的目录，调回收后指针必须仍在。

        场景（对应台账 OPEN-2026-0831-26 处置①）：
            目录内 1 个 model_latest.pkl + 6 个 model_<ts>.pkl，keep_n=2
            → 应只删最旧的 4 个时间戳文件，指针与最近 2 个时间戳文件保留。
        """
        mod = _load_strategy_model_engine("_f7_strategy_model_engine")
        prune = getattr(mod, "_prune_timestamped_models", None)
        assert callable(prune), (
            "strategy-model-engine/engine.py 未见 _prune_timestamped_models；"
            "若该函数已被重命名，本守卫须同步更新（守卫不得静默失效）"
        )

        model_dir = tmp_path / "models"
        # exist_ok=True：加载 engine 模块本身会以 MODEL_DIR 为副作用建目录
        model_dir.mkdir(exist_ok=True)
        pointer = model_dir / "model_latest.pkl"
        pointer.write_bytes(b"pointer")

        # 6 个时间戳文件，按 mtime 递增命名以保证删除顺序可预期
        ts_files = []
        for i in range(6):
            p = model_dir / f"model_2026083{i}_120000.pkl"
            p.write_bytes(b"model")
            ts_files.append(p)
            # 错开 mtime，使 sort(key=getmtime, reverse=True) 结果确定
            os.utime(p, (1_700_000_000 + i, 1_700_000_000 + i))

        prune(str(model_dir), 2)

        # ① 核心断言：指针必须存活（这是 F4 修复不静默回退的唯一保证）
        assert pointer.exists(), (
            "F7 回收误删了 model_latest.pkl —— 该指针是 master EXPECTED_ARTIFACTS['MODEL'] 的缓存键，删除即 F4 静默回退"
        )

        # ② 回收确实生效（防止「什么都不删」式的假通过）
        remaining = sorted(p.name for p in model_dir.iterdir())
        assert "model_latest.pkl" in remaining
        assert len(remaining) == 3, f"keep_n=2 时应剩 指针+最近2个时间戳文件=3 个，实测 {len(remaining)}: {remaining}"
        # ③ 保留的应是**最近**的两个（mtime 最大的 5、4 号）
        assert "model_20260835_120000.pkl" in remaining
        assert "model_20260834_120000.pkl" in remaining
        assert "model_20260830_120000.pkl" not in remaining, "最旧的文件应被回收"

    def test_prune_is_noop_when_keep_n_non_positive(self, tmp_path):
        """keep_n <= 0 视为停机开关：不回收任何文件（含指针）。"""
        mod = _load_strategy_model_engine("_f7_strategy_model_engine_noop")
        model_dir = tmp_path / "models_off"
        model_dir.mkdir(exist_ok=True)
        pointer = model_dir / "model_latest.pkl"
        pointer.write_bytes(b"pointer")
        olds = []
        for i in range(4):
            p = model_dir / f"model_2026083{i}_120000.pkl"
            p.write_bytes(b"model")
            os.utime(p, (1_700_000_000 + i, 1_700_000_000 + i))
            olds.append(p)

        mod._prune_timestamped_models(str(model_dir), 0)

        assert pointer.exists()
        for p in olds:
            assert p.exists(), f"keep_n=0 时不应回收任何文件，但 {p.name} 被删了"


# ---------------------------------------------------------------------------
# F8 守卫：master 侧审计日志常量必须为 MASTER_ 前缀，且不得复活旧名
# ---------------------------------------------------------------------------


class TestF8MasterAuditLogPathGuard:
    """F8 守卫：消除 `AUDIT_LOG_PATH` 「同名不同值」歧义。

    master `scripts/config.py:133` 的 `MASTER_AUDIT_LOG_PATH` = <LOG_DIR>/audit.log，
    而 execution 侧 `scripts/config.py` 的同名常量 = <EXECUTION_DIR>/trade_log.jsonl。
    二者同名不同值 → 照字面引用会引入路径错配。故 master 侧改名加前缀。
    """

    def test_master_config_uses_prefixed_name(self):
        """master 侧必须有 MASTER_AUDIT_LOG_PATH。"""
        src = MASTER_SCRIPTS_CONFIG.read_text(encoding="utf-8")
        assert "MASTER_AUDIT_LOG_PATH" in src, (
            "master scripts/config.py 缺少 MASTER_AUDIT_LOG_PATH；F8 改名若被回退，同名不同值歧义将复现"
        )

    def test_master_config_has_no_bare_audit_log_path(self):
        """master 侧不得再定义裸名 AUDIT_LOG_PATH（改名必须彻底）。

        ⚠️ 口径：只禁止**赋值定义**（`AUDIT_LOG_PATH =`），不禁止注释/文档中的
        提及——改名理由本身就需要写在注释里（config.py:128-132），
        把注释也禁掉会迫使后人删除改名理由，反而丢失防护语义。
        """
        import re

        src = MASTER_SCRIPTS_CONFIG.read_text(encoding="utf-8")
        # 逐行剔除注释后再判赋值，避免把改名说明注释误判为复活旧名
        code_lines = []
        for line in src.splitlines():
            stripped = line.strip()
            if stripped.startswith("#"):
                continue
            code_lines.append(line)
        code_only = "\n".join(code_lines)

        m = re.search(r"^\s*AUDIT_LOG_PATH\s*=", code_only, re.M)
        assert m is None, (
            "master scripts/config.py 重新定义了裸名 AUDIT_LOG_PATH —— 与 execution 侧同名不同值，属 F8 要根治的歧义"
        )

    def test_master_audit_path_points_under_log_dir(self, tmp_path):
        """MASTER_AUDIT_LOG_PATH 必须解析到 <LOG_DIR> 下（不是 EXECUTION_DIR）。"""
        cfg = _load_master_scripts_config("_f8_master_scripts_config")
        val = getattr(cfg, "MASTER_AUDIT_LOG_PATH", None)
        assert val, "master scripts/config.py 未导出 MASTER_AUDIT_LOG_PATH"
        # tmp_path 隔离下 LOG_DIR 应落在 tmp 内
        log_dir = str(getattr(cfg, "LOG_DIR", ""))
        assert log_dir, "master scripts/config.py 未导出 LOG_DIR"
        assert os.path.dirname(os.path.normpath(str(val))) == os.path.normpath(log_dir), (
            f"MASTER_AUDIT_LOG_PATH 应在 LOG_DIR 下，实测 val={val} LOG_DIR={log_dir}"
        )
        assert os.path.basename(str(val)) == "audit.log"


# ===========================================================================
# MUTATION（变异对照）—— 证明上述守卫真的在工作，缺少此项则绿灯无意义
# ---------------------------------------------------------------------------
# 对照 1（F7）：删除 strategy-model-engine/engine.py:117 的
#     `and name != "model_latest.pkl"`
#   预期：test_prune_never_removes_fixed_name_pointer **转红**（指针被回收）
#   实测：见交回报备（转红用例数 + 还原后回绿 + MUT 残留 0）
#
# 对照 2（F8）：把 master scripts/config.py:133 的
#     `MASTER_AUDIT_LOG_PATH = ...`
#   改回 `AUDIT_LOG_PATH = ...`
#   预期：test_master_config_uses_prefixed_name 与
#         test_master_audit_path_points_under_log_dir **转红**
#         （test_master_config_has_no_bare_audit_log_path 亦应转红）
#   实测：见交回报备
#
# 还原纪律：每轮变异后必须还原并用 sha256 校验与变异前一致，
#          终态 `grep -rn "MUT" <受影响文件>` 必须为 0。
# ===========================================================================
