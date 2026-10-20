"""attribution_ledger_path 单元测试（OPEN-2026-0828-06 路径推导单一事实源）。

覆盖 resolve_execution_dir / resolve_ledger_path / resolve_trade_log_path /
get_default_ledger_path 的分支判定，重点锁定三类场景：
  1. 产物是已存在的文件 → 取其所在目录
  2. 产物是已存在的目录 → 取该目录本身
  3. 产物不存在（EXECUTION 降级返回未生成的 AUDIT_LOG_PATH）
     → 取其 dirname，**不得**回落到默认账本目录（防读到他人遗留账本）

纯路径计算、无外部依赖、无网络，可安全并入 quick 批次。
"""

from __future__ import annotations

import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
REPORTS_SCRIPTS = os.path.join(ROOT, "skills", "reports-engine", "scripts")
PAPER_LEDGER = os.path.join(ROOT, "skills", "execution-monitor-engine", "scripts", "paper_ledger.py")


def _load_module():
    """按文件路径加载 attribution_ledger_path（避免 scripts 包命名空间污染）。"""
    import importlib.util as ilu

    # 每个用例重新加载：paper_ledger 在 sys.modules 中缓存，但环境变量是运行时读取的
    sys.modules.pop("_paper_ledger_shared", None)
    spec = ilu.spec_from_file_location("alp_under_test", os.path.join(REPORTS_SCRIPTS, "attribution_ledger_path.py"))
    mod = ilu.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.skill_reports_engine
@pytest.mark.unit
class TestResolveLedgerPath:
    """ledger / trade_log 路径解析分支。"""

    def test_existing_file_artifact_uses_its_dirname(self, monkeypatch, tmp_path):
        """产物是已存在文件 → 取其所在目录（回归原行为，不得改变）。"""
        mod = _load_module()
        exec_dir = tmp_path / "execution"
        exec_dir.mkdir()
        artifact = exec_dir / "trade_log.jsonl"
        artifact.write_text("", encoding="utf-8")

        assert mod.resolve_ledger_path(str(artifact)) == os.path.join(str(exec_dir), "ledger.jsonl")
        assert mod.resolve_trade_log_path(str(artifact)) == os.path.join(str(exec_dir), "trade_log.json")

    def test_existing_dir_artifact_uses_itself(self, monkeypatch, tmp_path):
        """产物是已存在目录 → 取该目录本身（七份报告测试的既有形态）。"""
        mod = _load_module()
        exec_dir = tmp_path / "execution"
        exec_dir.mkdir()

        assert mod.resolve_ledger_path(str(exec_dir)) == os.path.join(str(exec_dir), "ledger.jsonl")

    def test_nonexistent_artifact_no_malformed_path(self, monkeypatch, tmp_path):
        """OPEN-2026-0828-06 根因：产物不存在 → 不得把文件名当目录拼。

        降级产物 `.../execution/trade_log.jsonl` 未生成时，若把该路径当目录，
        会拼出 `trade_log.jsonl\\ledger.jsonl` 畸形路径。本用例只锁定
        「畸形路径不再出现」，落点由下方同场景用例按 EXECUTION 写侧判定。
        """
        mod = _load_module()
        exec_dir = tmp_path / "workspace" / "execution"
        exec_dir.mkdir(parents=True)
        monkeypatch.setenv("EXECUTION_DIR", str(exec_dir))
        monkeypatch.setenv("QUANT_WORK_DIR", str(tmp_path / "workspace"))

        degraded_artifact = str(exec_dir / "trade_log.jsonl")
        assert not os.path.exists(degraded_artifact)

        ledger = mod.resolve_ledger_path(degraded_artifact)

        assert ledger == os.path.join(str(exec_dir), "ledger.jsonl")
        # 畸形路径必须消失
        assert "trade_log.jsonl" not in os.path.dirname(ledger)

    def test_nonexistent_artifact_resolves_to_write_side_location(self, monkeypatch, tmp_path):
        """D10：产物不存在 → 回落到 EXECUTION **实际写账本处**（而非产物声明目录）。

        为何改成回落（2026-08-28 二次修正）：
        首版为规避「默认分支硬编码 ./workspace/execution 不看 QUANT_WORK_DIR」的
        缺陷，强制取产物 dirname。该缺陷现已在根因处治理，回落到默认重新成为正解——
        因为 **EXECUTION 自己就是用 get_default_ledger_path() 写账本的**，
        「写到哪」恒等于「默认指向哪」，与产物声明的目录无关。

        关键反例（取 dirname 会错）：显式设 EXECUTION_DIR / PAPER_LEDGER_PATH 时，
        EXECUTION 写到覆盖后的目录，而产物仍声明 <QWD>/execution —— 取 dirname
        会读到空目录、把有成交的任务误判为「无交易」。

        本用例即锁定该反例：产物声明 A 处、EXECUTION 实际写 B 处，必须解析到 B。
        """
        mod = _load_module()
        task_dir = tmp_path / "task_workspace"
        declared_dir = task_dir / "execution"  # 产物声明的位置（EXECUTION 并不写这里）
        write_dir = task_dir / "explicit_exec"  # EXECUTION_DIR 显式指向的写入位置
        declared_dir.mkdir(parents=True)
        write_dir.mkdir(parents=True)
        (write_dir / "ledger.jsonl").write_text('{"real":"data"}\n', encoding="utf-8")

        monkeypatch.setenv("QUANT_WORK_DIR", str(task_dir))
        monkeypatch.setenv("EXECUTION_DIR", str(write_dir))

        degraded_artifact = str(declared_dir / "trade_log.jsonl")
        assert not os.path.exists(degraded_artifact)

        ledger = mod.resolve_ledger_path(degraded_artifact)

        # 必须解析到 EXECUTION 实际写账本处，而非产物声明的目录
        assert os.path.dirname(ledger) == str(write_dir)
        assert os.path.exists(ledger)  # 且确实能读到真实账本

    def test_no_cross_task_ledger_read_after_d10(self, monkeypatch, tmp_path):
        """多任务隔离回归：不得读到其他任务目录下的遗留账本（原事故防线）。

        原事故现场（2026-08-28）：QUANT_WORK_DIR=D:\\tmp\\X 的 0 成交任务，因默认
        分支硬编码 ./workspace/execution，读到了另一任务遗留的 1 条真实成交记录。
        """
        mod = _load_module()
        task_dir = tmp_path / "task_workspace"
        (task_dir / "execution").mkdir(parents=True)
        # 别的任务目录里放着"别人的账本"
        other_dir = tmp_path / "other_task" / "execution"
        other_dir.mkdir(parents=True)
        (other_dir / "ledger.jsonl").write_text('{"stolen":true}\n', encoding="utf-8")

        monkeypatch.setenv("QUANT_WORK_DIR", str(task_dir))
        monkeypatch.delenv("EXECUTION_DIR", raising=False)
        monkeypatch.delenv("PAPER_LEDGER_PATH", raising=False)

        ledger = mod.resolve_ledger_path(str(task_dir / "execution" / "trade_log.jsonl"))

        # 必须落在任务自己的目录下（该目录无账本 → 下游走降级渲染）
        assert os.path.dirname(ledger) == str(task_dir / "execution")
        assert not os.path.exists(ledger)

    def test_none_artifact_falls_back_to_default_dir(self, monkeypatch, tmp_path):
        """产物为 None → 回落默认账本目录（不抛异常）。

        None 意味着连目录信息都没有，此时回落是唯一选择；且 render 侧对 None
        已提前报"未找到 EXECUTION 产物"，此分支仅作防御。
        """
        mod = _load_module()
        exec_dir = tmp_path / "execution"
        monkeypatch.setenv("EXECUTION_DIR", str(exec_dir))

        assert mod.resolve_ledger_path(None) == os.path.join(str(exec_dir), "ledger.jsonl")


@pytest.mark.skill_reports_engine
@pytest.mark.unit
class TestGetDefaultLedgerPath:
    """默认账本路径与 execution-monitor-engine 口径一致。"""

    def test_respects_paper_ledger_path_env(self, monkeypatch, tmp_path):
        """PAPER_LEDGER_PATH 环境变量优先（与 paper_ledger 实现同口径）。"""
        mod = _load_module()
        custom = str(tmp_path / "custom_ledger.jsonl")
        monkeypatch.setenv("PAPER_LEDGER_PATH", custom)

        assert mod.get_default_ledger_path() == custom

    def test_respects_execution_dir_env(self, monkeypatch, tmp_path):
        """未设 PAPER_LEDGER_PATH 时读 EXECUTION_DIR。"""
        mod = _load_module()
        monkeypatch.delenv("PAPER_LEDGER_PATH", raising=False)
        exec_dir = tmp_path / "exec"
        monkeypatch.setenv("EXECUTION_DIR", str(exec_dir))

        assert mod.get_default_ledger_path() == os.path.join(str(exec_dir), "ledger.jsonl")

    @pytest.mark.skipif(
        not os.path.isfile(PAPER_LEDGER),
        reason="B 树按红线剔除 execution-monitor-engine 运行代码，无 paper_ledger.py",
    )
    def test_matches_paper_ledger_authoritative_impl(self, monkeypatch, tmp_path):
        """与权威实现 paper_ledger.get_default_ledger_path() 逐场景对齐。

        修复的目标之一就是让「归因读账本的口径」与 execution 侧口径同源。
        本用例锁定这个等价关系不退化。
        """
        import importlib.util as ilu

        mod = _load_module()

        spec = ilu.spec_from_file_location("_paper_ledger_ref", PAPER_LEDGER)
        ref = ilu.module_from_spec(spec)
        # 必须先注册进 sys.modules 再 exec_module：paper_ledger 内用 dataclass，
        # dataclasses 需要 sys.modules[cls.__module__] 可解析，否则 exec 期抛
        # AttributeError（与被测模块 _load_paper_ledger 的注册顺序保持一致）。
        monkeypatch.setitem(sys.modules, "_paper_ledger_ref", ref)
        spec.loader.exec_module(ref)

        scenarios = [
            {"PAPER_LEDGER_PATH": str(tmp_path / "a.jsonl"), "EXECUTION_DIR": str(tmp_path / "x")},
            {"EXECUTION_DIR": str(tmp_path / "y")},
            {},  # 两者都不设 → 走 ./workspace/execution 默认
        ]
        for env in scenarios:
            for k in ("PAPER_LEDGER_PATH", "EXECUTION_DIR"):
                monkeypatch.delenv(k, raising=False)
            for k, v in env.items():
                monkeypatch.setenv(k, v)
            assert mod.get_default_ledger_path() == ref.get_default_ledger_path(), f"与权威实现不一致，环境变量={env}"

    def test_missing_paper_ledger_degrades_gracefully(self, monkeypatch, tmp_path):
        """paper_ledger.py 不可用时回退到等价实现，不抛异常（B 树兼容）。"""
        mod = _load_module()
        monkeypatch.setattr(mod, "_PAPER_LEDGER_FILE", str(tmp_path / "nonexistent.py"))
        if "_paper_ledger_shared" in sys.modules:
            monkeypatch.delitem(sys.modules, "_paper_ledger_shared")
        exec_dir = tmp_path / "exec"
        monkeypatch.setenv("EXECUTION_DIR", str(exec_dir))
        monkeypatch.delenv("PAPER_LEDGER_PATH", raising=False)

        # 不抛异常且仍返回正确的环境变量口径
        assert mod.get_default_ledger_path() == os.path.join(str(exec_dir), "ledger.jsonl")


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
