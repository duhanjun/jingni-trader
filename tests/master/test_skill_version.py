"""技能版本戳回归测试（OPEN-2026-1008-08①）。

外部用户副本疑似旧版，但运行日志无版本信息无法判定。本测试验证运行产物
（CLI 最终 JSON 输出 + RunArchiver 的 summary.md / pipeline_summary.md / run_manifest.json）
均携带 skill_version 版本戳。

覆盖：
- SKILL_VERSION 非空且与 SKILL.md frontmatter metadata.jingni.version 一致（权威源一致性）
- CLI 最终 JSON 输出（run_pipeline result）携带 skill_version（顶部 + metadata 子键）
- RunArchiver 三个产物顶部均含 skill_version
"""

from __future__ import annotations

import json
import os

import pytest

# 本文件导入主调度器 engine（cvxpy/pypfopt 原生扩展），归入 heavy 批次以进程隔离运行，
# 默认安全子集跳过，避免 Windows 原生栈同进程加载竞态段错误（OPEN-2026-0814-13）。
pytestmark = [
    pytest.mark.heavy,
    pytest.mark.requires_sklearn,
]


def _read_skill_md_version() -> str:
    """独立从 SKILL.md frontmatter 读取 metadata.jingni.version（与实现同口径，避免硬编码漂移）。

    与 scripts/archive._read_skill_version 解析逻辑逐字一致：权威源 = SKILL.md frontmatter。
    """
    skill_md = os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
        "SKILL.md",
    )
    with open(skill_md, encoding="utf-8") as f:
        text = f.read()
    assert text.startswith("---"), "SKILL.md 应以 frontmatter 开头"
    end = text.find("\n---", 3)
    assert end != -1, "SKILL.md frontmatter 未闭合"
    fm = text[3:end]
    in_jingni = False
    for line in fm.splitlines():
        stripped = line.strip()
        if stripped.startswith("jingni:"):
            in_jingni = True
            continue
        if in_jingni:
            if not line.startswith("    "):
                in_jingni = False
                continue
            if stripped.startswith("version:"):
                return stripped.split("version:", 1)[1].strip().strip('"').strip("'")
    raise AssertionError("SKILL.md frontmatter 未找到 metadata.jingni.version")


class TestSkillVersionSource:
    """版本权威源一致性：engine 与 archive 读同一 SKILL.md frontmatter。"""

    def test_version_nonempty_and_matches_source(self):
        """SKILL_VERSION 非空且与 SKILL.md frontmatter 权威源一致。"""
        import engine

        expected = _read_skill_md_version()
        assert expected, "SKILL.md frontmatter 版本字段不应为空"
        assert engine.SKILL_VERSION == expected, (
            f"engine.SKILL_VERSION ({engine.SKILL_VERSION!r}) 与 SKILL.md 权威源 ({expected!r}) 不一致"
        )
        # 交换律：archive 与 engine 读同一源，必须相等
        from scripts.archive import SKILL_VERSION as ARCHIVE_VERSION

        assert ARCHIVE_VERSION == expected
        assert ARCHIVE_VERSION == engine.SKILL_VERSION


class TestCliOutputVersionStamp:
    """CLI 最终 JSON 输出（run_pipeline result）携带 skill_version。"""

    def test_run_pipeline_output_stamps_skill_version(self, tmp_path, monkeypatch):
        """run_pipeline 返回的 result 含 skill_version（顶部 + metadata 子键）。"""
        monkeypatch.setenv("QUANT_WORK_DIR", str(tmp_path))
        import engine

        # 轻量化：mock 单阶段执行，避免真实数据拉取；仅验证版本戳注入逻辑。
        monkeypatch.setattr(
            engine.MasterEngine,
            "execute_stage",
            lambda self, stage, step_num: True,
        )

        result = engine.run(user_input="今天天气真好")
        assert result.get("skill_version") == engine.SKILL_VERSION, (
            f"CLI 输出缺少/错配 skill_version: {result.get('skill_version')!r}"
        )
        assert result.get("metadata", {}).get("skill_version") == engine.SKILL_VERSION, (
            "CLI 输出 metadata 子键缺少 skill_version"
        )


class TestArchiveVersionStamp:
    """RunArchiver 的三个产物（summary.md / pipeline_summary.md / run_manifest.json）含版本戳。"""

    def test_summaries_and_manifest_stamped(self, tmp_path):
        """三个产物顶部均含 skill_version（新增键，向后兼容）。"""
        from scripts.archive import RunArchiver, SKILL_VERSION

        assert SKILL_VERSION, "SKILL_VERSION 不应为空（否则戳无效）"

        archiver = RunArchiver(str(tmp_path))
        run_dir = archiver.create_run("test_version_001")
        assert os.path.isdir(run_dir)

        # 1) 每步 summary.md
        archiver.create_step_dir(1, "DATA")
        # ⚠️ artifact_path 用相对假路径（2026-10-11）：原 "/tmp/data.parquet" 字面量
        #    触发 bandit B108 hardcoded_tmp_directory（MEDIUM+，CI ratchet 阻断，
        #    远端 run 38154249322）——本测试只验 summary 版本戳写入，路径值任意。
        archiver.record_step_result(
            "DATA", {"success": True, "artifact_path": "artifacts/data.parquet", "metadata": {"rows": 100}}
        )
        archiver.write_step_summary("DATA", 1)
        step_summary = os.path.join(run_dir, "step_1_DATA", "summary.md")
        with open(step_summary, encoding="utf-8") as f:
            step_text = f.read()
        assert "Skill 版本" in step_text and SKILL_VERSION in step_text, f"summary.md 未含版本戳: {step_text[:200]!r}"

        # 2) 运行级 pipeline_summary.md
        archiver.write_pipeline_summary(
            completed=["DATA"],
            failed=[],
            target_stages=["DATA"],
            user_intent="测试",
            task_id="test_version_001",
            errors=[],
        )
        pipeline_summary = os.path.join(run_dir, "pipeline_summary.md")
        with open(pipeline_summary, encoding="utf-8") as f:
            pipe_text = f.read()
        assert "Skill 版本" in pipe_text and SKILL_VERSION in pipe_text, "pipeline_summary.md 未含版本戳"

        # 3) 运行级 run_manifest.json（对应 brief 的 _run_results.json 实体重映射）
        archiver.write_run_manifest()
        manifest_path = os.path.join(run_dir, "run_manifest.json")
        with open(manifest_path, encoding="utf-8") as f:
            manifest = json.load(f)
        assert manifest.get("skill_version") == SKILL_VERSION, f"run_manifest.json 未含版本戳: {manifest}"


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
