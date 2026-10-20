"""CLI 入口测试：`python engine.py -i ... -o ...`

来源：原 test_e2e_archive_cli.py::TestCliEntryPoint（1 用例）。

覆盖：
- CLI 命令能完整跑通最小回测链路，并把结果写入 -o 指定的 JSON 文件
- 退出码 0，输出 JSON 含 success/completed_stages/context 字段
"""

from __future__ import annotations

import os
import sys
import json
import subprocess

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class TestCliEntryPoint:
    """验证 `python engine.py -i ... -o ...` 命令行入口可用。"""

    # ⚠️ 本标记仍为「已知缺陷在册」，**不是**掩盖失败。
    #
    # 用 strict=True 而非普通 xfail：普通 xfail 在缺陷被修好后仍静默保持 XPASS，
    # 标记会永远烂在这里；strict=True 则一旦有人真修好 F5，本用例转 XPASS 即
    # **判定失败**，强制要求摘除标记，缺陷与标记不会脱节。
    #
    # 📌 2026-10-03 进度更新（Linus 实测，勿据此认为已闭环）：
    #   F5 的**能力层**已修——BaseDataProvider 新增 SUPPORTS_STOCK_LIST，
    #   WebSearchAdapter 声明 False，DataEngine 新增 _get_stock_list() 按能力
    #   在链内挑源。但本用例**仍失败**，原因有二（均属设计而非缺陷）：
    #     ① 本用例 DATA_BACKENDS=websearch（**链内唯一源**），websearch 既无
    #        列表能力、又在未注入 web_search_fn 时连日线也取不到；
    #     ② 即便走合成兜底，R2（synthetic_provenance.verify_source_consistency
    #        规则 2）会**无条件阻断**合成产物，故 ALLOW_SYNTHETIC_FALLBACK=true
    #        也跑不到成功——台账原文期待的「转 PASSED」在当前设计下不可达。
    #   → 是否改本用例的数据源（预置 local 缓存做离线全链路守卫）属**产品/测试
    #     策略裁定**，须 CEO 决定，工程侧不擅自改断言使其变绿。
    #
    # 详见台账 OPEN-2026-0830-01（tasks/OPEN-ISSUES.md）。
    @pytest.mark.xfail(
        strict=True,
        reason=(
            "F5：websearch 适配器不支持 get_stock_list，全市场选股场景在 DATA 阶段"
            "取不到股票池而失败。2026-10-03 能力层已修（按能力挑源），但本用例"
            "DATA_BACKENDS=websearch 为链内唯一源，且 R2 无条件阻断合成产物，"
            "故仍失败——转 PASSED 需 CEO 裁定改数据源或认可以失败语义钉住。"
            "本用例的断言**是正确的、不是断言写错**。修复后**必须摘除本标记**。"
        ),
    )
    def test_cli_with_synthetic_data(self, tmp_path):
        """CLI 命令能完整跑通最小回测链路，并把结果写入 -o 指定的 JSON 文件"""
        work_dir = tmp_path / "workspace"
        work_dir.mkdir()
        output_json = tmp_path / "result.json"

        env = os.environ.copy()
        env["QUANT_WORK_DIR"] = str(work_dir)
        env["ALLOW_SYNTHETIC_FALLBACK"] = "true"
        env["DATA_BACKENDS"] = "websearch"
        env["LOG_LEVEL"] = "INFO"
        # 避免真实 GitHub API 调用拖慢测试
        env["JINGNI_URL"] = ""
        env["JINGNI_TOKEN"] = ""

        intent = "获取近3年A股数据做一个反转因子选股回测并生成绩效报告"
        cmd = [
            sys.executable,
            "engine.py",
            "-i",
            intent,
            "-o",
            str(output_json),
        ]
        result = subprocess.run(
            cmd,
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
            encoding="utf-8",
            errors="replace",
        )

        # 输出 JSON 文件应被写入
        assert output_json.exists(), f"输出文件未生成: {output_json}"
        with open(output_json, encoding="utf-8") as f:
            data = json.load(f)
        assert "success" in data
        assert "completed_stages" in data
        assert "context" in data

        # 退出码必须与业务结果一致（2026-08-30 修正）。
        #
        # 原断言只写 `assert result.returncode == 0` 却**不校验 data["success"]**——
        # 实测该写法是**假绿灯**：HEAD 版本上 CLI 退出码恒为 0，而管线 DATA 阶段
        # 实际已崩溃（success=False, failed_stages=['DATA']），用例依然 PASSED。
        # 这正是 F3（退出码恒 0）能长期潜伏的原因：断言在验证"进程没崩"，
        # 却误以为在验证"业务跑通了"。
        #
        # 现改为双向绑定：成功必须 0，失败必须 EXIT_CODE_PIPELINE_FAILED。
        sys.path.insert(0, ROOT)
        import engine as master_engine

        expected = 0 if data.get("success") else master_engine.EXIT_CODE_PIPELINE_FAILED
        assert result.returncode == expected, (
            f"CLI 退出码与业务结果不一致: returncode={result.returncode}, 期望={expected}, "
            f"success={data.get('success')}, failed_stages={data.get('failed_stages')}\n"
            f"stdout:\n{result.stdout[-2000:]}\n"
            f"stderr:\n{result.stderr[-2000:]}"
        )

        # 业务必须真的跑通——本用例名为 test_cli_with_synthetic_data，
        # 允许合成数据兜底，故 DATA 阶段不应失败。
        # （此前遗漏本断言，导致"跑崩了但退出码 0"被判为通过。）
        assert data.get("success") is True, (
            f"CLI 业务未成功（此前仅断言退出码，掩盖了 DATA 阶段失败）: "
            f"failed_stages={data.get('failed_stages')}\n"
            f"stderr:\n{result.stderr[-2000:]}"
        )


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
