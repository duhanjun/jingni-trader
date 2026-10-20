"""主引擎阶段 metadata 合并语义测试（2026-08-30，策略声明丢失回归守卫）。

存在意义
--------
`execute_stage` 原为无条件整键覆盖：

    self.ctx.metadata[stage] = result.get("metadata", {})

而 backtest-engine 的策略披露三元组（`strategy_label` / `strategy_actual` /
`data_provenance`）走的是**另一条路**：各信号生成分支在 `run()` 内部调
`_declare_strategy()` 直接写 `ctx.metadata["BACKTEST"]`，这三键**不在**其
返回值里（`_run_backtest_core` 只返回 metrics/backend/verdict/trade_count）。
整键覆盖于是把刚写的声明丢弃 → reports-engine 的 `disclosure_from_metadata`
读到全缺省 → 7 份报告策略披露块恒亮红灯「策略与实现不一致」（三批独立产物
实测全为 unknown，含 13:14 / 16:22 / 17:03）。

本文件锁死修复后的合并语义，**取代**原先的整键覆盖。

为什么是纯函数层 + 行为层两层
-----------------------------
· `_merge_stage_metadata` 是纯函数，可直接测全部分支（快、无原生扩展依赖）；
· 但「纯函数对」不等于「生产接线对」——若 `execute_stage` 忘了调它，
  纯函数测试依然全绿。故另有一层断言 `execute_stage` 源码确实调用该函数
  （结构性断言），两层叠加覆盖「逻辑对」与「接上线」。

变异敏感性（写完必问：缺陷版会不会红）
--------------------------------------
1. 把 `execute_stage` 改回 `ctx.metadata[stage] = result["metadata"]`
   → `test_execute_stage_uses_merge_helper` 红（结构性）
2. 让 `_merge_stage_metadata` 直接 `return returned`（丢弃声明）
   → `test_preserves_declared_keys` 红（行为性）
3. 让合并改为「整份保留 before」（复活陈旧值）
   → `test_does_not_resurrect_stale_keys` 红（行为性）
4. 让 `returned` 不覆盖声明键（声明优先）
   → `test_returned_metadata_wins_on_conflict` 红（行为性）
"""

from __future__ import annotations

import importlib.util as ilu
import os

import pytest

pytestmark = [pytest.mark.skill_master, pytest.mark.unit]

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(_HERE))
_ENGINE_PATH = os.path.join(_ROOT, "engine.py")


def _load_engine_module():
    """按文件路径加载主调度器 engine 模块（避免与子 engine.py 同名冲突）。"""
    for key in [k for k in list(__import__("sys").modules) if k == "scripts" or k.startswith("scripts.")]:
        del __import__("sys").modules[key]
    spec = ilu.spec_from_file_location("_jt_master_engine", _ENGINE_PATH)
    mod = ilu.module_from_spec(spec)
    __import__("sys").modules["_jt_master_engine"] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def engine_mod():
    return _load_engine_module()


class TestMergeStageMetadata:
    """`_merge_stage_metadata` 纯函数分支覆盖。"""

    def test_preserves_declared_keys(self, engine_mod):
        """核心场景：运行期自声明、但不在返回值里的键必须保留（本修复的目的）。"""
        declared_before = {}
        declared_after = {
            "strategy_actual": "factor_ml",
            "data_provenance": "engine_output",
            "strategy_label": "",
        }
        returned = {"metrics": {"annual_return": -0.15}, "backend": "native"}

        merged = engine_mod._merge_stage_metadata(declared_before, declared_after, returned)

        assert merged["strategy_actual"] == "factor_ml", (
            "策略声明被丢弃——正是本次修复的根因缺陷：整键覆盖会让报告的策略披露块恒亮红灯「策略与实现不一致」"
        )
        assert merged["data_provenance"] == "engine_output"
        assert merged["strategy_label"] == ""
        # 返回值里的契约字段不得丢
        assert merged["metrics"] == {"annual_return": -0.15}
        assert merged["backend"] == "native"

    def test_returned_metadata_wins_on_conflict(self, engine_mod):
        """键冲突以返回值为准：返回值是阶段产物的契约形状，声明只是补充。"""
        merged = engine_mod._merge_stage_metadata({}, {"backend": "declared_value"}, {"backend": "native"})
        assert merged["backend"] == "native", "冲突时应以 run() 返回值为准"

    def test_does_not_resurrect_stale_keys(self, engine_mod):
        """上一次运行遗留、本次未改动的键不得被复活。

        背景：ctx 可能由外部预置（如 `-c` 载入）带着上一轮 metadata 进入本阶段。
        若整份保留，A5 合成数据判据可能读到上一轮的 `source_provenance.status=fail`
        而误判阻断——安全侧过度拦截同样是缺陷。
        """
        before = {"source_provenance": {"status": "fail"}, "rows": 100}
        after = {"source_provenance": {"status": "fail"}, "rows": 100}  # 本次未改动
        returned = {"rows": 200}

        merged = engine_mod._merge_stage_metadata(before, after, returned)

        assert "source_provenance" not in merged, "本次运行未改动的陈旧键被复活了——会让 A5 读到上一轮判据而误阻断"
        assert merged["rows"] == 200, "返回值应正常生效"

    def test_handles_non_dict_inputs(self, engine_mod):
        """容错：非 dict 输入不得抛错（子引擎可能返回 None）。"""
        assert engine_mod._merge_stage_metadata({}, None, None) == {}
        assert engine_mod._merge_stage_metadata(None, {"a": 1}, None) == {"a": 1}
        assert engine_mod._merge_stage_metadata({}, None, {"b": 2}) == {"b": 2}

    def test_is_idempotent(self, engine_mod):
        """幂等：重复调用结果一致（合并语义可被安全重复施加）。"""
        declared = {"strategy_actual": "rule_ma"}
        returned = {"metrics": {}}
        first = engine_mod._merge_stage_metadata({}, declared, returned)
        second = engine_mod._merge_stage_metadata({}, first, returned)
        assert first == second, "重复合并结果应一致"


class TestExecuteStageWiring:
    """生产接线断言：execute_stage 必须真的调用合并函数。

    纯函数测试全绿不等于生产接线正确——若 execute_stage 忘了调它，
    `_merge_stage_metadata` 仍然全绿而缺陷照旧。本层堵这个洞。
    """

    def test_execute_stage_uses_merge_helper(self, engine_mod):
        with open(_ENGINE_PATH, encoding="utf-8") as f:
            source = f.read()

        start = source.find("def execute_stage(")
        assert start >= 0, "未找到 execute_stage 定义"
        # 取到下一个顶层 def/class 为止
        nxt = source.find("\n    def ", start + 1)
        nxt2 = source.find("\nclass ", start + 1)
        ends = [i for i in (nxt, nxt2) if i > 0]
        body = source[start : min(ends)] if ends else source[start:]

        assert "_merge_stage_metadata(" in body, (
            "execute_stage 未调用 _merge_stage_metadata——若已退回整键覆盖，策略声明会再次丢失（报告恒亮红灯）"
        )
        # 不得再出现整键覆盖写法
        assert 'self.ctx.metadata[stage] = result.get("metadata", {})' not in body, (
            "execute_stage 仍存在整键覆盖写法，与合并修复冲突"
        )

    def test_merge_helper_exists(self, engine_mod):
        """函数存在性（删即失败，L1 契约层）。"""
        assert callable(getattr(engine_mod, "_merge_stage_metadata", None)), (
            "_merge_stage_metadata 被删除——策略声明将再次丢失"
        )


class TestSnapshotIsDeepCopy:
    """OPEN-2026-0830-02 / F-1：before 快照必须是**深拷贝**。

    缺陷形态（浅拷贝为何会丢键）
    --------------------------
    ``dict(meta)`` 只复制外层 dict，**值对象仍与原 dict 共享**。子引擎若在
    run() 内**就地修改**某个可变值（``bt["metrics"]["x"] = 1``，而非替换
    ``bt["metrics"] = {...}``），快照里的那个值对象被同步污染 →
    ``before[key] != value`` 恒 False → 判「本次未改动」→ **该键被丢弃**。

    实测对照（本组两条用例分别钉住两侧）：
      · 深拷贝快照 → merged = ``{'m': {'a': 2}}``（键保留，修复后行为）
      · 浅拷贝快照 → merged = ``{}``          （键丢失，缺陷原行为）

    两条缺一不可：只留前者，判据可能在「值对象其实没被共享」的形态下恒绿；
    保留后者才能让「缺陷版会不会红」有可复现的读数。
    """

    def test_snapshot_isolated_from_inplace_mutation(self, engine_mod):
        """就地修改源 dict 的可变值，快照不得跟着变（深拷贝的定义性断言）。"""
        snap = engine_mod._snapshot_stage_metadata({"m": {"a": 1}, "n": 5})
        assert snap == {"m": {"a": 1}, "n": 5}
        src = {"m": {"a": 1}, "n": 5}
        snap2 = engine_mod._snapshot_stage_metadata(src)
        src["m"]["a"] = 2  # 就地修改（子引擎 _declare_strategy 的真实写法）
        assert snap2["m"]["a"] == 1, f"快照被源 dict 的就地修改污染（浅拷贝回归）: {snap2}"
        assert snap["m"] is not src.get("m"), "快照值对象应与源共享关系断开"

    def test_inplace_mutation_survives_merge(self, engine_mod):
        """端到端：就地修改后该键必须仍在合并结果里（缺陷版 merged == {}）。

        被测逻辑一律调真实函数（``_snapshot_stage_metadata`` +
        ``_merge_stage_metadata``），本用例不自己实现深拷贝或比较逻辑——
        自实现的测试在被测代码回退时仍会全绿（自引用假测试）。
        """
        src: dict = {"m": {"a": 1}}
        before = engine_mod._snapshot_stage_metadata(src)
        src["m"]["a"] = 2  # 子引擎就地修改
        merged = engine_mod._merge_stage_metadata(before, src, {})
        assert merged == {"m": {"a": 2}}, f"就地修改的键被丢弃（浅拷贝快照回归，OPEN-2026-0830-02）: merged={merged}"

    def test_shallow_snapshot_would_lose_the_key(self, engine_mod):
        """对照（阴性）：浅拷贝快照下同一场景必须丢键——证上一条不是恒真。

        这条是**对照**而非被测逻辑：它用 ``dict()`` 手工构造缺陷版快照，
        证明「深/浅」这一个变量确实决定结论，上一条用例才不是在测一个恒真式。
        """
        src: dict = {"m": {"a": 1}}
        shallow_before = dict(src)  # 缺陷版：浅拷贝
        src["m"]["a"] = 2
        merged = engine_mod._merge_stage_metadata(shallow_before, src, {})
        assert merged == {}, f"对照组应丢键（否则说明本组判据未真正区分深/浅拷贝）: merged={merged}"

    def test_non_dict_input_returns_empty(self, engine_mod):
        """非 dict 输入须返回空 dict（与修复前 isinstance 判定同义）。"""
        assert engine_mod._snapshot_stage_metadata(None) == {}
        assert engine_mod._snapshot_stage_metadata("x") == {}

    def test_deepcopy_failure_falls_back_to_shallow(self, engine_mod):
        """不可深拷贝对象（模拟 DataFrame 之类）须回退浅拷贝，不得击穿管线。"""

        class _Uncopyable:
            def __deepcopy__(self, memo):
                raise TypeError("unhashable / 不可深拷贝")

        src = {"df": _Uncopyable(), "ok": 1}
        snap = engine_mod._snapshot_stage_metadata(src)
        assert set(snap) == {"df", "ok"}, f"回退浅拷贝后键集合应保留: {snap}"
        assert snap["df"] is src["df"], "回退分支应为浅拷贝（值对象共享）"

    def test_execute_stage_uses_snapshot_helper(self, engine_mod):
        """接线断言：execute_stage 必须调深拷贝快照函数（防改回 dict(...)）。

        纯函数全绿 ≠ 生产接线正确：若有人把调用点改回
        ``dict(self.ctx.metadata.get(stage))``，上面几条**一条都不会红**，
        缺陷静默复活——这正是本仓库反复出现的「函数对、但没人用」缺口。
        """
        with open(_ENGINE_PATH, encoding="utf-8") as f:
            source = f.read()

        start = source.find("def execute_stage(")
        assert start >= 0, "未找到 execute_stage 定义"
        nxt = source.find("\n    def ", start + 1)
        nxt2 = source.find("\nclass ", start + 1)
        ends = [i for i in (nxt, nxt2) if i > 0]
        body = source[start : min(ends)] if ends else source[start:]

        assert "_snapshot_stage_metadata(" in body, (
            "execute_stage 未调用 _snapshot_stage_metadata——before 快照退回浅拷贝后，"
            "就地修改的键会被合并函数丢弃（OPEN-2026-0830-02）"
        )
        assert "dict(self.ctx.metadata.get(stage))" not in body, "execute_stage 仍存在浅拷贝快照写法，与深拷贝修复冲突"


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
