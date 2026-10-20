"""A5 判据 3（回读产物 attrs）的**端到端**守卫（2026-08-29，Turing 终审补）。

**为什么单独有本文件（防"结构性断言"造成的假绿）**

`test_synthetic_downstream_guard.py::test_master_engine_declares_a5_guard`
是一条**字符串结构性断言**——它只检查 engine.py 源码里是否出现
`"A5（2026-08-29）"` 与 `"synthetic_data_blocked"` 字样。

实测（Turing 2026-08-29 变异验证）：
- 把**整个 A5 块删除** → 该用例失败 ✅（它能防整块删除）
- 把 A5 **块内的判据 3 摘掉**（`or _artifact_syn is True` 删除）→
  该用例**仍然通过** ❌，且 data_engine 全集 358 条**全绿**

即：结构性断言只能证明"代码在"，**不能证明"逻辑对"**。而判据 3 恰是 A5 相对
data-engine 内部校验的**唯一独立价值**——它绕开了 `engine.py` L873
`ctx.metadata[stage] = result.get("metadata", {})` 的整键覆盖语义：
data-engine 在产物无信号时返回 `is_synthetic=None`，仅凭判据 1/2 会漏放，
只有回读产物 attrs 才能识别。

一旦判据 3 被误删，A5 退化为"只依赖 data-engine 的转述"，而该转述会被
L873 架空——**A5 形同虚设，且门禁与全部测试依然全绿**。
本文件即用**行为断言**锁死该判据。

**与既有用例的分工**
- `test_synthetic_downstream_guard.py`：缓存短路 R2 + A5 结构性存在性
- **本文件**：A5 判据 3 在真实 `run_pipeline()` 中的行为（合成阻断 / 真实放行）

设计原则
--------
- **行为断言而非结构断言**：驱动真实 `run_pipeline()`，断言结果 dict，不查源码字符串。
- **正反双向**：既证"合成数据被拦"，也证"真实数据不被误挡"（防过度拦截）。
- **不写工作区**：全部产物落在 pytest 的 tmp_path。
"""

from __future__ import annotations

import os
import sys

import pytest

pytestmark = [pytest.mark.skill_data_engine, pytest.mark.unit]

_HERE = os.path.dirname(os.path.abspath(__file__))
_SKILL_ROOT = os.path.abspath(os.path.join(_HERE, "..", ".."))
_DE_SCRIPTS = os.path.join(_SKILL_ROOT, "skills", "data-engine", "scripts")

_SUBDIR = {
    "DATA_DIR": "data",
    "FACTOR_DIR": "factors",
    "MODEL_DIR": "models",
    "BACKTEST_DIR": "backtest_results",
    "PORTFOLIO_DIR": "portfolio",
    "WORK_DIR": "",
    "REPORT_DIR": "reports",
}


@pytest.fixture
def master(monkeypatch, tmp_path):
    """构造 MasterEngine，并把模块级路径常量重定向到 tmp_path。

    注意：生产代码 `execute_stage` 读的是**engine 模块级常量**（值绑定），
    而非 `cfg.DATA_DIR`。conftest 每测试重置 scripts 包只能让 cfg 更新，
    engine 的常量会冻结在首个测试的目录——故此处必须直接 patch engine 常量，
    否则造产物的位置与生产查找的位置不同源。
    """
    monkeypatch.setenv("QUANT_WORK_DIR", str(tmp_path))
    import importlib

    em = importlib.import_module("engine")
    for const, sub in _SUBDIR.items():
        monkeypatch.setattr(em, const, str(tmp_path / sub) if sub else str(tmp_path), raising=True)
    m = em.MasterEngine()
    m.parse_intent("分析 比亚迪 近3年")
    return m


def _make_artifact(tmp_path, synthetic: bool) -> str:
    """造一个 DATA 产物（带/不带合成标记），返回绝对路径。

    打标记需 `scripts.synthetic_provenance`，该模块位于
    data-engine/scripts 下，故须先切 scripts 槽位（即时切，因 conftest
    的 autouse fixture 会在每测试前重置为主 scripts 包）。
    """
    import importlib.util as ilu

    import pandas as pd

    for key in [k for k in sys.modules if k == "scripts" or k.startswith("scripts.")]:
        del sys.modules[key]
    spec = ilu.spec_from_file_location(
        "scripts",
        os.path.join(_DE_SCRIPTS, "__init__.py"),
        submodule_search_locations=[_DE_SCRIPTS],
    )
    pkg = ilu.module_from_spec(spec)
    sys.modules["scripts"] = pkg
    spec.loader.exec_module(pkg)

    from scripts.synthetic_provenance import mark_synthetic

    df = pd.DataFrame(
        {
            "code": ["002594.SZ"] * 60,
            "date": pd.date_range("2024-01-01", periods=60),
            "close": [100.0 + i for i in range(60)],
            "volume": [1000] * 60,
        }
    )
    if synthetic:
        mark_synthetic(df, "synthetic")

    p = os.path.join(str(tmp_path), "data", "cleaned_data.parquet")
    os.makedirs(os.path.dirname(p), exist_ok=True)
    df.to_parquet(p, index=False)
    return p


def _wire_stages(master, monkeypatch, artifact_path: str, meta: dict):
    """把 DATA 阶段替换为「返回成功」的假 skill，其余阶段短路为成功。

    模拟的真实形态：data-engine 因产物无 attrs 信号而未识别合成，
    返回 `success=True` 且 metadata 中 `is_synthetic=None`——
    这正是 L873 整键覆盖后 A5 看到的状态，也是判据 3 必须生效的场景。
    """
    import engine as em

    monkeypatch.setattr(em, "SKILL_MODULES", dict(em.SKILL_MODULES), raising=True)
    for stage in em.SKILL_MODULES:
        mod_name = f"__turing_a5_{stage}__"
        if stage == "DATA":
            ret = {"success": True, "artifact_path": artifact_path, "metadata": meta}
        else:
            # 后续阶段短路成功，避免真实外部依赖
            ret = {"success": True, "artifact_path": "", "metadata": {}}
        mod = type(sys)(mod_name)
        mod.run = (lambda r: lambda ctx: r)(ret)
        monkeypatch.setitem(sys.modules, mod_name, mod)
        monkeypatch.setitem(em.SKILL_MODULES, stage, mod_name)


# ---------------------------------------------------------------------------
# 判据 3 的行为断言（变异敏感：摘掉 `or _artifact_syn is True` 本用例即失败）
# ---------------------------------------------------------------------------


def test_a5_criterion3_blocks_synthetic_artifact(master, tmp_path, monkeypatch):
    """判据 3 端到端：产物带合成标记 + 元数据 is_synthetic=None → 必须阻断。

    这是 A5 判据 3 的**核心场景**：判据 1（source_provenance.status=fail）
    与判据 2（is_synthetic is True）均无信号，只有回读产物 attrs 能识别。
    若判据 3 被摘掉，本用例失败——这正是它相对结构性断言的价值。
    """
    p = _make_artifact(tmp_path, synthetic=True)
    master.archiver = None
    _wire_stages(master, monkeypatch, p, {"is_synthetic": None, "rows": 60})

    res = master.run_pipeline(user_input="分析 比亚迪 近3年")

    assert res.get("success") is False, (
        f"A5 判据3 未拦住合成数据（管线返回 success=True）——"
        f"若只依赖判据1/2，data-engine 返回 is_synthetic=None 的产物会被放走。"
        f"completed_stages={res.get('completed_stages')}"
    )
    assert res.get("synthetic_data_blocked") is True, (
        f"A5 阻断未设置 synthetic_data_blocked 标识: {res.get('abort_reason')!r}"
    )
    # 阻断须发生在 DATA 之后的下游之前：不得有任何下游阶段完成
    assert res.get("completed_stages") == ["DATA"], f"合成数据被放行到下游阶段: {res.get('completed_stages')}"


def test_a5_criterion3_passes_real_artifact(master, tmp_path, monkeypatch):
    """正向证明：真实数据产物不得被 A5 误挡（防过度拦截）。"""
    p = _make_artifact(tmp_path, synthetic=False)
    master.archiver = None
    _wire_stages(master, monkeypatch, p, {"is_synthetic": False, "rows": 60})

    res = master.run_pipeline(user_input="分析 比亚迪 近3年")

    assert res.get("success") is True, f"真实数据被 A5 误挡: abort_reason={res.get('abort_reason')!r}"
    assert res.get("synthetic_data_blocked") is not True


def test_a5_criterion3_unknown_marker_not_treated_as_real(master, tmp_path, monkeypatch):
    """语义锚定：无标记产物读出 None（未知），不得被当作 False（真实）使用。

    `read_synthetic_marker` 契约：None = 未知，而非"已核实为真实"。
    本用例锁定该语义不被误用——否则本模块上线前的历史合成产物
    会在升级后继续冒充真实数据。
    """
    import importlib.util as ilu

    p = _make_artifact(tmp_path, synthetic=False)
    # 直接验证读标记函数的语义契约
    for key in [k for k in sys.modules if k == "scripts" or k.startswith("scripts.")]:
        del sys.modules[key]
    spec = ilu.spec_from_file_location(
        "scripts",
        os.path.join(_DE_SCRIPTS, "__init__.py"),
        submodule_search_locations=[_DE_SCRIPTS],
    )
    pkg = ilu.module_from_spec(spec)
    sys.modules["scripts"] = pkg
    spec.loader.exec_module(pkg)
    from scripts.synthetic_provenance import read_synthetic_marker

    assert read_synthetic_marker(p) is None, "无标记产物应返回 None（未知），返回 False 会让历史合成产物冒充真实数据"
