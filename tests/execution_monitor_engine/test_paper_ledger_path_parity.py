"""paper_ledger 账本路径口径一致性测试（D10 根治 · 防退化锁）。

背景（2026-08-28，D10 根治）：
    `paper_ledger.get_default_ledger_path()` 的默认分支原**硬编码**
    `"./workspace/execution"`，不看 `QUANT_WORK_DIR`；而 execution 侧
    `scripts/config.py` 的默认分支是 `os.path.join(QUANT_WORK_DIR, "execution")`。
    二者仅在 QUANT_WORK_DIR 未设置时巧合一致，一旦设置必然分叉。

    实测危害（双向）：
      · 读侧：0 成交任务读到另一任务遗留的真实成交，产出 43KB 完整归因报告，
        把别人的成交算成自己的盈亏（应产出降级报告）
      · 写侧：PaperExecutor 把真实成交写进公共默认目录——既污染他任务账本，
        自己又读不回；且因日初净值降级取他人账本，误触发风控拒单
        （实测「单日亏损 -5.01% 超过阈值」，而本任务一笔未下）

本文件把「两侧口径必须逐场景一致」钉死为可执行断言。若未来任何一侧改动
默认分支表达式而另一侧未同步，本测试失败——这正是根治提交里注释所承诺的
「一致性由本文件锁定」。

口径对照（两处必须同值）：
    paper_ledger.get_default_ledger_path()
      = PAPER_LEDGER_PATH
        ?? EXECUTION_DIR/ledger.jsonl
        ?? os.path.join(QUANT_WORK_DIR ?? "./workspace", "execution")/ledger.jsonl
    scripts.config.EXECUTION_DIR
      = EXECUTION_DIR ?? os.path.join(QUANT_WORK_DIR ?? "./workspace", "execution")
"""

from __future__ import annotations

import importlib.util as ilu
import os
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXEC_SCRIPTS = REPO_ROOT / "skills" / "execution-monitor-engine" / "scripts"


@pytest.fixture
def paper_ledger_mod():
    """每次重新加载 paper_ledger（口径是运行时读环境变量，需隔离模块缓存）。"""
    mod_path = EXEC_SCRIPTS / "paper_ledger.py"
    spec = ilu.spec_from_file_location("_pl_path_parity", str(mod_path))
    mod = ilu.module_from_spec(spec)
    # 必须先注册：模块内用 @dataclass，dataclasses 需要 sys.modules[cls.__module__] 可解析
    sys.modules["_pl_path_parity"] = mod
    spec.loader.exec_module(mod)
    yield mod
    sys.modules.pop("_pl_path_parity", None)


def _clear_env(monkeypatch):
    for k in ("PAPER_LEDGER_PATH", "EXECUTION_DIR", "QUANT_WORK_DIR"):
        monkeypatch.delenv(k, raising=False)


def load_exec_config():
    """加载 execution 侧 config 并返回其模块对象。

    ⚠️ 必须做成**函数体内调用**而非 pytest fixture：config 在 import 期就把
    EXECUTION_DIR 固化为模块级常量，而 pytest 会在执行测试函数体**之前**解析
    全部 fixture 参数——若用 fixture，config 会在 monkeypatch.setenv 生效前
    就完成加载，拿到陈旧值（首版实现即犯此错：3 项断言全部指向
    ./workspace/execution）。故由用例在 setenv 之后显式调用本函数。
    """
    for key in list(sys.modules.keys()):
        if key == "scripts" or key.startswith("scripts."):
            sys.modules.pop(key, None)
    spec = ilu.spec_from_file_location(
        "scripts", str(EXEC_SCRIPTS / "__init__.py"), submodule_search_locations=[str(EXEC_SCRIPTS)]
    )
    pkg = ilu.module_from_spec(spec)
    sys.modules["scripts"] = pkg
    spec.loader.exec_module(pkg)

    cfg_spec = ilu.spec_from_file_location("_exec_cfg_parity", str(EXEC_SCRIPTS / "config.py"))
    mod = ilu.module_from_spec(cfg_spec)
    sys.modules["_exec_cfg_parity"] = mod
    cfg_spec.loader.exec_module(mod)
    return mod


@pytest.mark.skill_execution_monitor_engine
@pytest.mark.unit
class TestDefaultBranchParity:
    """默认分支与 execution 侧 config 逐场景同口径（核心断言）。"""

    def test_default_branch_follows_quant_work_dir(self, monkeypatch, paper_ledger_mod):
        """根治点：只设 QUANT_WORK_DIR 时，账本目录必须等于 config.EXECUTION_DIR。

        修复前此处会分叉——paper_ledger 返回 ./workspace/execution，
        而 config 返回 <QUANT_WORK_DIR>/execution。
        """
        _clear_env(monkeypatch)
        monkeypatch.setenv("QUANT_WORK_DIR", "D:/task_workspace")

        ledger = paper_ledger_mod.get_default_ledger_path()
        cfg = load_exec_config()
        expected = os.path.join(cfg.EXECUTION_DIR, "ledger.jsonl")

        assert ledger == expected
        # 目录级断言（更具可读性，失败时能直接看出谁偏了）
        assert os.path.dirname(ledger) == cfg.EXECUTION_DIR

    def test_quant_work_dir_unset_matches_config(self, monkeypatch, tmp_path, paper_ledger_mod):
        """QUANT_WORK_DIR 未设置时，两侧仍应同值（修复前的巧合一致，修复后仍成立）。

        注：execution 侧 config 在 **import 期** 就执行
        `os.makedirs(EXECUTION_DIR, exist_ok=True)`（config.py:75）。默认落点是
        相对路径 ./workspace/execution，若在工作目录下导入会真实建目录，污染工程树。
        故 monkeypatch.chdir 到 tmp_path 再加载，副作用被隔离在临时目录内。
        """
        _clear_env(monkeypatch)
        monkeypatch.chdir(tmp_path)

        ledger = paper_ledger_mod.get_default_ledger_path()
        cfg = load_exec_config()
        assert os.path.dirname(ledger) == cfg.EXECUTION_DIR
        # 默认落点保持 ./workspace/execution，不改变既有默认行为。
        # 用 normpath 归一化：Windows 下 os.path.join(".", "workspace") 得
        # ".\\workspace" 而字面量 "./workspace" 是 ".\\workspace" 的另一种
        # 等价写法，直接 == 比较会因分隔符差异误报（首版即踩此坑）。
        assert os.path.normpath(os.path.dirname(ledger)) == os.path.normpath(
            os.path.join(".", "workspace", "execution")
        )

    def test_execution_dir_env_still_wins_over_work_dir(self, monkeypatch, tmp_path, paper_ledger_mod):
        """EXECUTION_DIR 显式设置时优先级高于 QUANT_WORK_DIR（两侧一致）。

        与上一用例同理：config 导入期会 os.makedirs(EXECUTION_DIR)，故用 tmp_path
        下的真实路径而非虚构盘符（首版写 "E:/explicit/exec"，Windows 下
        makedirs 抛 FileNotFoundError: [WinError 3] 系统找不到指定的路径）。
        """
        _clear_env(monkeypatch)
        explicit = str(tmp_path / "explicit_exec")
        monkeypatch.setenv("QUANT_WORK_DIR", str(tmp_path / "task_workspace"))
        monkeypatch.setenv("EXECUTION_DIR", explicit)

        ledger = paper_ledger_mod.get_default_ledger_path()
        cfg = load_exec_config()
        assert ledger == os.path.join(explicit, "ledger.jsonl")
        assert os.path.dirname(ledger) == cfg.EXECUTION_DIR

    def test_paper_ledger_path_env_highest_priority(self, monkeypatch, paper_ledger_mod):
        """PAPER_LEDGER_PATH 最高优先级（既有语义，不得因根治改变）。"""
        _clear_env(monkeypatch)
        monkeypatch.setenv("QUANT_WORK_DIR", "D:/task_workspace")
        monkeypatch.setenv("EXECUTION_DIR", "E:/explicit/exec")
        monkeypatch.setenv("PAPER_LEDGER_PATH", "P:/custom/ledger.jsonl")

        assert paper_ledger_mod.get_default_ledger_path() == "P:/custom/ledger.jsonl"


@pytest.mark.skill_execution_monitor_engine
@pytest.mark.unit
class TestMultiTaskIsolation:
    """多任务隔离回归：不得读到其他任务目录下的遗留账本。"""

    def test_no_cross_task_ledger_read(self, monkeypatch, tmp_path, paper_ledger_mod):
        """复现原事故场景：任务 A 的账本不得被任务 B 的降级路径读到。

        原事故现场：QUANT_WORK_DIR=D:\\tmp\\X 的 0 成交任务，因默认分支硬编码
        ./workspace/execution，读到了另一任务遗留的 1 条真实成交记录。
        """
        task_dir = tmp_path / "task_workspace"
        (task_dir / "execution").mkdir(parents=True)
        # 公共默认目录（模拟 "./workspace/execution"）里放着"别人的账本"
        shared_dir = tmp_path / "shared_workspace" / "execution"
        shared_dir.mkdir(parents=True)
        (shared_dir / "ledger.jsonl").write_text('{"stolen":true}\n', encoding="utf-8")

        _clear_env(monkeypatch)
        monkeypatch.setenv("QUANT_WORK_DIR", str(task_dir))

        ledger = paper_ledger_mod.get_default_ledger_path()

        # 必须落在任务自己的目录下（该目录无账本 → 下游走降级渲染）
        assert os.path.dirname(ledger) == str(task_dir / "execution")
        assert not os.path.exists(ledger)

    def test_paper_executor_writes_into_own_task_dir(self, monkeypatch, tmp_path, paper_ledger_mod):
        """写侧回归：PaperExecutor 的账本不得落进公共默认目录而污染他任务。"""
        task_dir = tmp_path / "task_workspace"
        _clear_env(monkeypatch)
        monkeypatch.setenv("QUANT_WORK_DIR", str(task_dir))

        ledger = Path(paper_ledger_mod.get_default_ledger_path())

        # 模拟 PaperExecutor 写入（append_paper_trade 会自动 mkdir -p）
        ledger.parent.mkdir(parents=True, exist_ok=True)
        ledger.write_text("", encoding="utf-8")

        assert ledger.parent == task_dir / "execution"
        assert ledger.exists()


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
