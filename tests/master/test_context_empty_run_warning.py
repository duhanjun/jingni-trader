"""-c 传入空 Context 的空跑告警测试（REQ-2026-1015 用户反馈③-2）。

背景：`-c` 传入 Context 会完全绕过 parse_intent；当 Context 的
user_intent/target_stages 均为空时，run_pipeline 的阶段循环零迭代，
管线以 success=True、退出码 0 空跑结束且无任何告警——调用方容易把
"空跑成功"误当"任务完成"。engine.run_pipeline 已在 ctx 装载处补
logging.warning（不改变空跑成功的语义，只加可见告警）。

覆盖：
- 空 Context（user_intent/target_stages 均空）→ 告警触发，且仍空跑成功
- 带 user_intent 的 Context → 不触发该告警（阴性对照，防恒真告警）
"""

from __future__ import annotations

import logging

import pytest

# 与 tests/master/test_pipeline_orchestration.py 同口径：本文件导入主调度器
# engine（cvxpy/pypfopt 原生扩展），归入 heavy 批次以进程隔离运行，
# 默认安全子集跳过，避免 Windows 原生栈同进程加载竞态段错误
# （OPEN-2026-0814-13）。
pytestmark = [
    pytest.mark.heavy,
    pytest.mark.requires_sklearn,
]

# 告警文案锚点子串（与 engine.py run_pipeline 中 warning 的措辞一致）
_WARN_SUBSTR = "-c 模式未含意图与目标阶段，管线将空跑"


def _jingni_warnings(caplog) -> list:
    """取本次捕获中 jingnitrader logger 的 WARNING 消息列表。"""
    return [r.getMessage() for r in caplog.records if r.name == "jingnitrader" and r.levelno == logging.WARNING]


class TestContextEmptyRunWarning:
    def test_empty_context_warns_and_still_succeeds(self, caplog):
        """-c 传入空 Context → 空跑告警触发；行为语义不变（仍空跑成功、0 阶段）"""
        import engine
        from scripts.context import Context

        ctx = Context(task_id="test-empty-ctx-warn")
        with caplog.at_level(logging.WARNING, logger="jingnitrader"):
            result = engine.MasterEngine().run_pipeline(ctx=ctx)

        # 告警必须触发（变异自证：移除 engine.py 中的 warning 后本断言红）
        assert any(_WARN_SUBSTR in m for m in _jingni_warnings(caplog)), (
            f"-c 空 Context 未触发空跑告警；实际 WARNING 记录: {_jingni_warnings(caplog)}"
        )
        # 行为语义不变：仍空跑成功、零完成阶段、零失败阶段
        assert result["success"] is True
        assert result["completed_stages"] == []
        assert result["failed_stages"] == []

    def test_context_with_intent_no_warning(self, caplog):
        """阴性对照：-c 传入带 user_intent 的 Context → 不触发空跑告警"""
        import engine
        from scripts.context import Context

        ctx = Context(task_id="test-intent-ctx-nowarn", user_intent="分析 002594.SZ 比亚迪")
        with caplog.at_level(logging.WARNING, logger="jingnitrader"):
            result = engine.MasterEngine().run_pipeline(ctx=ctx)

        # 带意图的 Context 不得触发空跑告警（防告警条件写反/恒真）
        assert not any(_WARN_SUBSTR in m for m in _jingni_warnings(caplog)), (
            f"带 user_intent 的 Context 不应触发空跑告警；实际 WARNING 记录: {_jingni_warnings(caplog)}"
        )
        assert result["success"] is True
        assert result["completed_stages"] == []


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
