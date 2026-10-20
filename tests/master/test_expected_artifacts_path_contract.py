"""缺陷 A · 阶段产物路径契约测试：master 缓存键 vs 生产者真实落盘路径。

背景（Linus 静态取证，Turing 升级为可执行断言）：
    master 的缓存命中判定是 `os.path.exists(os.path.join(<stage_dir>, <artifact_file>))`
    （engine.py:914/931），其键来自 `EXPECTED_ARTIFACTS`（engine.py:183-191）。
    若该表声明的文件名/目录与子引擎真实落盘位置不一致，则该阶段缓存**永不命中**
    （每次全量重跑），且 `engine.py:200-202` 声明的「凡有约定产物的阶段都必须校验
    指纹」不变量在实质上是失效的（指纹校验的对象是一个永远不存在的路径）。

验证方法（不跑 pipeline，不触碰真实 workspace）：
    · master 侧：显式绑定主 scripts 包后按**绝对路径**加载 `engine.py`，取真实
      `EXPECTED_ARTIFACTS` + `scripts.config` 的 DIR 常量（在 QUANT_WORK_DIR=tmp_path 下重算）
    · 生产者侧：按**文件路径真实 import** 子引擎 `scripts/config.py` 的 DIR/路径常量，
      落盘文件名则从子引擎 `engine.py` 的**真实源码**中用正则提取（不复制字符串）
    · 两侧路径都在 tmp_path 下解析，不产生任何真实 workspace 副作用

标记：unit（无网络/无重型依赖/无 pipeline）
"""

from __future__ import annotations

import importlib
import importlib.util as ilu
import os
import re
import sys
from pathlib import Path

import pytest

pytestmark = [pytest.mark.skill_master, pytest.mark.unit]

ROOT = Path(__file__).resolve().parents[2]
SKILLS = ROOT / "skills"

# 会覆盖 DIR 推导的环境变量：必须清空，否则 tmp 隔离失效
_ENV_OVERRIDES = (
    "QUANT_DATA_DIR",
    "MODEL_DIR",
    "FACTOR_DIR",
    "BACKTEST_DIR",
    "PORTFOLIO_DIR",
    "EXECUTION_DIR",
    "PAPER_LEDGER_PATH",
    "REPORT_DIR",
    "BACKTEST_dir",
)


@pytest.fixture
def work_dir(tmp_path, monkeypatch):
    """隔离工作目录：清空所有 DIR 覆盖变量，只设 QUANT_WORK_DIR=tmp_path。"""
    for key in _ENV_OVERRIDES:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("QUANT_WORK_DIR", str(tmp_path))
    return str(tmp_path)


def _reset_scripts_pkg() -> None:
    """清空 sys.modules 中的 scripts 包，使下一次 import 按当前环境变量重算 DIR。"""
    for key in list(sys.modules.keys()):
        if key == "scripts" or key.startswith("scripts."):
            sys.modules.pop(key, None)


def _load_by_path(mod_name: str, path: Path):
    """按文件路径加载模块（规避多个 skill 各有 scripts 包的冲突）。"""
    sys.modules.pop(mod_name, None)
    spec = ilu.spec_from_file_location(mod_name, str(path))
    mod = ilu.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


_MASTER_ENGINE_MOD = "_master_engine_for_contract"


def _bind_master_scripts() -> None:
    """① 显式把 sys.modules['scripts'] 绑定到主 scripts 包（ROOT/scripts）。

    不用 sys.path 抢占式导入：本仓库多个 skill 各有自己的 scripts 包，sys.path[0]
    会被反复抢占（三次采样三个不同值）。因此裸 `importlib.import_module("engine")`
    能跑通纯属**时序侥幸**。显式绑定后，engine.py 内的
    `from scripts.config import ...` 一定解析到主 scripts 包，与 sys.path 当前状态无关。
    """
    _reset_scripts_pkg()
    scripts_dir = ROOT / "scripts"
    spec = ilu.spec_from_file_location(
        "scripts",
        str(scripts_dir / "__init__.py"),
        submodule_search_locations=[str(scripts_dir)],
    )
    pkg = ilu.module_from_spec(spec)
    sys.modules["scripts"] = pkg
    spec.loader.exec_module(pkg)


def _master_side(work_dir: str):
    """master 侧：EXPECTED_ARTIFACTS（真实常量）+ stage_dirs（按 tmp env 重算）。

    跨 skill 边界取模块的三步通则（凡跨 skill 一律照此办理）：
      ① 显式绑定所需 scripts 包（_bind_master_scripts）
      ② 按**绝对路径** spec_from_file_location 加载（_load_by_path）
      ③ finally **同时**回滚 sys.modules 与 sys.path

    ③ 必须回滚两条通道：sys.modules 是「已导入」通道，sys.path 是「待解析」通道，
    二者相互独立——只回滚其一等于漏掉一半污染。
    """
    saved_modules = {
        k: v for k, v in sys.modules.items() if k == "scripts" or k.startswith("scripts.") or k == _MASTER_ENGINE_MOD
    }
    saved_path = list(sys.path)
    try:
        _bind_master_scripts()
        engine = _load_by_path(_MASTER_ENGINE_MOD, ROOT / "engine.py")
        cfg = importlib.import_module("scripts.config")
        stage_dirs = {
            "DATA": cfg.DATA_DIR,
            "FACTOR": cfg.FACTOR_DIR,
            "MODEL": cfg.MODEL_DIR,
            "BACKTEST": cfg.BACKTEST_DIR,
            "PORTFOLIO": cfg.PORTFOLIO_DIR,
            "EXECUTION": cfg.EXECUTION_DIR,
            "REPORT": cfg.REPORT_DIR,
        }
        return engine.EXPECTED_ARTIFACTS, stage_dirs
    finally:
        sys.path[:] = saved_path
        for key in list(sys.modules.keys()):
            if key == "scripts" or key.startswith("scripts.") or key == _MASTER_ENGINE_MOD:
                sys.modules.pop(key, None)
        sys.modules.update(saved_modules)


def _join_literal_in_source(src: str, filename: str) -> bool:
    """判断生产者源码中是否存在 `os.path.join(<dir>, "<filename>")` 形式的落盘。"""
    pattern = r"os\.path\.join\(\s*[\w\.]+\s*,\s*['\"]" + re.escape(filename) + r"['\"]\s*\)"
    return re.search(pattern, src) is not None


def _sub_skill(skill: str) -> Path:
    return SKILLS / skill


# ---------------------------------------------------------------------------
# 1) 五个「对齐」阶段：DATA / FACTOR / BACKTEST / PORTFOLIO / REPORT
# ---------------------------------------------------------------------------


class TestAlignedStages:
    """Linus 未做的一步：核验另外五个阶段是否也存在同类错配。"""

    @pytest.mark.parametrize(
        "stage,skill,engine_rel",
        [
            ("DATA", "data-engine", "engine.py"),
            ("FACTOR", "factor-engine", "engine.py"),
            ("BACKTEST", "backtest-engine", "engine.py"),
            ("PORTFOLIO", "portfolio-risk-engine", "engine.py"),
        ],
    )
    def test_master_cache_key_equals_producer_output(self, work_dir, stage, skill, engine_rel):
        """master 期望的缓存路径 == 生产者真实落盘路径（目录 + 文件名两侧都比对）。"""
        expected, stage_dirs = _master_side(work_dir)
        producer_src = (_sub_skill(skill) / engine_rel).read_text(encoding="utf-8")

        # ① 文件名：生产者源码中必须存在 os.path.join(<dir>, "<master 期望名>") 的落盘
        name = expected[stage]
        assert _join_literal_in_source(producer_src, name), (
            f"[{stage}] 生产者 {skill}/{engine_rel} 未见落盘语句 os.path.join(<dir>, '{name}')"
        )

        # ② 目录：生产者侧 DIR 常量（按文件路径真实 import，非复制）
        cfg_path = _sub_skill(skill) / "scripts" / "config.py"
        producer_dir = None
        if cfg_path.exists():
            cfg = _load_by_path(f"_cfg_{skill.replace('-', '_')}", cfg_path)
            producer_dir = getattr(cfg, f"{stage}_DIR", None)
        if producer_dir is None and stage == "DATA":
            # data-engine 无 DATA_DIR 常量，走 atomic_io 的真实路径解析
            #
            # ⚠️ 2026-10-07 实测留痕（OPEN-2026-0831-19）：本行是**裸 import**，
            # 与本文件 L102-108 自述的「跨 skill 一律按文件路径加载」通则不一致。
            # 它当前能跑通靠的是 conftest 的两道保护，而非本文件自身：
            #   ① tests/conftest.py:50-51 无条件 sys.path.insert(0, ROOT)
            #   ② tests/conftest.py 的 function 级 autouse fixture 把
            #      sys.modules['scripts'] 归位到主 scripts 包
            #      （sys.modules 优先于 sys.path，故①只作兜底）
            # 机制实证（探针 tmp/_linus_0831_19_probe3.py）：撤掉保护并把
            # skills/data-engine 顶到 sys.path[0] 时，本行抛
            # ModuleNotFoundError: No module named 'scripts.atomic_io'
            # （data-engine/scripts 包内确无 atomic_io.py，实测 0 命中）。
            # 但在 pytest 会话内注入同等干扰（清 sys.modules 的 scripts* +
            # 顶入 data-engine）实测仍 10 passed —— 两道保护均在，
            # 当前**无法构造触发**。故按「无法反向注入使其发生则写注释不写断言/
            # 不改写」的纪律暂维持原写法；若本文件被移出该 conftest 覆盖范围，
            # 须先行把此处改为 _load_by_path(ROOT / "scripts" / "atomic_io.py")。
            atomic_io = importlib.import_module("scripts.atomic_io")
            producer_dir = atomic_io.load_atomic_io().resolve_under_work_dir("data")
        assert producer_dir, f"[{stage}] 未能从生产者侧解析出真实输出目录"

        master_path = os.path.realpath(os.path.join(stage_dirs[stage], name))
        producer_path = os.path.realpath(os.path.join(str(producer_dir), name))
        assert master_path == producer_path, f"[{stage}] 缓存键错配：master={master_path} != 生产者={producer_path}"

    def test_report_stage_candidates_are_real_plugin_outputs(self, work_dir):
        """REPORT 阶段的缓存键候选（report.html / technical_report.html）
        必须是插件真实声明的输出文件名。"""
        expected, _ = _master_side(work_dir)
        assert expected["REPORT"] == "report.html"

        plugins_dir = SKILLS / "reports-engine" / "plugins"
        candidates = set()
        for plugin_yaml in sorted(plugins_dir.glob("*/plugin.yaml")):
            text = plugin_yaml.read_text(encoding="utf-8")
            m_id = re.search(r"^id:\s*(\S+)", text, re.M)
            m_out = re.search(r"^output_file:\s*(\S+)", text, re.M)
            if not m_id:
                continue
            candidates.add(m_out.group(1) if m_out else f"{m_id.group(1)}.html")

        assert "report.html" in candidates, f"无插件声明输出 report.html，REPORT 默认缓存键悬空: {sorted(candidates)}"
        assert "technical_report.html" in candidates, (
            f"无插件声明输出 technical_report.html（engine.py:894-899 的模板特例依赖它）: {sorted(candidates)}"
        )


# ---------------------------------------------------------------------------
# 2) MODEL：生产者写时间戳名 model_<ts>.pkl + 固定名指针 model_latest.pkl
# ---------------------------------------------------------------------------


class TestModelStageAligned:
    """F4 修复后的对齐不变量。

    原名 TestModelStageMismatch（「缺陷 A-1：MODEL 阶段缓存永不命中」）。
    F6 把该类由「断言错配」翻转为「断言对齐」——F4 落地后错配已不复存在。
    """

    def test_producer_writes_fixed_name_pointer(self, work_dir):
        """生产者在保留时间戳文件的同时，额外写固定名指针 model_latest.pkl。"""
        expected, stage_dirs = _master_side(work_dir)

        producer_src = (_sub_skill("strategy-model-engine") / "engine.py").read_text(encoding="utf-8")
        # ① 时间戳文件仍在（历史模型可溯源，不因引入指针而废弃）
        # （f-string 内部含单引号 '%Y%m%d_%H%M%S'，故按成对分隔符提取）
        m_ts = re.search(r"f(['\"])(model_.*?\.pkl)\1", producer_src)
        assert m_ts, "strategy-model-engine 未见时间戳模型文件名（f-string）"
        concrete_name = re.sub(r"\{[^}]*\}", "20260831_120000", m_ts.group(2))

        # ② master 的缓存键必须由生产者真实落盘——这是 F4 的核心
        assert expected["MODEL"] == "model_latest.pkl"
        assert _join_literal_in_source(producer_src, expected["MODEL"]), (
            f"生产者未见落盘语句 os.path.join(<dir>, '{expected['MODEL']}')"
        )

        cfg = _load_by_path(
            "_cfg_strategy_model_engine",
            _sub_skill("strategy-model-engine") / "scripts" / "config.py",
        )
        model_dir = Path(str(cfg.MODEL_DIR))
        model_dir.mkdir(parents=True, exist_ok=True)

        # ③ 行为层：模拟生产者落盘后，master 期望的缓存键**确实存在**（缓存可命中）
        (model_dir / concrete_name).write_bytes(b"")
        (model_dir / expected["MODEL"]).write_bytes(b"")

        master_expected = Path(stage_dirs["MODEL"]) / expected["MODEL"]
        assert master_expected.exists(), f"MODEL 缓存键不存在: {master_expected}"
        assert os.path.realpath(str(master_expected)) == os.path.realpath(str(model_dir / expected["MODEL"])), (
            "master 缓存键与生产者落盘路径不一致"
        )
        # 指针名与时间戳名是两个文件（指针不覆盖历史模型）
        assert expected["MODEL"] != concrete_name


# ---------------------------------------------------------------------------
# 3) EXECUTION：目录（EXECUTION_DIR）+ 扩展名（.jsonl）双重对齐
# ---------------------------------------------------------------------------


class TestExecutionStageAligned:
    """F5 修复后的对齐不变量。

    原名 TestExecutionStageMismatch（「缺陷 A-2：EXECUTION 阶段缓存永不命中」）。
    F6 把该类由「断言错配」翻转为「断言对齐」——F5 落地后错配已不复存在。
    """

    def test_master_cache_key_equals_producer_artifact(self, work_dir):
        """master 期望的缓存路径 == 生产者声明的产物路径（目录 + 文件名两侧）。"""
        expected, stage_dirs = _master_side(work_dir)

        cfg = _load_by_path(
            "_cfg_execution_monitor_engine",
            _sub_skill("execution-monitor-engine") / "scripts" / "config.py",
        )
        audit_log_path = str(cfg.AUDIT_LOG_PATH)  # 生产者声明的产物：execution/trade_log.jsonl

        producer_src = (_sub_skill("execution-monitor-engine") / "engine.py").read_text(encoding="utf-8")
        assert re.search(r'"artifact_path":\s*AUDIT_LOG_PATH', producer_src), (
            "execution-monitor-engine 未把 AUDIT_LOG_PATH 作为 artifact_path 返回，需重新取证"
        )

        master_expected = os.path.realpath(os.path.join(stage_dirs["EXECUTION"], expected["EXECUTION"]))
        producer_path = os.path.realpath(audit_log_path)

        assert master_expected == producer_path, (
            f"EXECUTION 缓存键错配：master={master_expected} != 生产者={producer_path}"
        )
        assert os.path.dirname(master_expected) == os.path.dirname(producer_path), (
            f"目录应当一致: master={os.path.dirname(master_expected)} producer={os.path.dirname(producer_path)}"
        )
        assert os.path.splitext(master_expected)[1] == os.path.splitext(producer_path)[1], (
            f"扩展名应当一致: master={os.path.splitext(master_expected)[1]} "
            f"producer={os.path.splitext(producer_path)[1]}"
        )
        # 缓存键落在 execution 目录下（修复前指向 WORK_DIR 根），与 ledger 同目录
        assert os.path.basename(os.path.dirname(master_expected)) == "execution", (
            f"EXECUTION 缓存键应落在 execution/ 下: {master_expected}"
        )
        # 缓存键与真实账本 ledger.jsonl 仍是两个文件（不因对齐而与账本串扰）
        assert os.path.basename(master_expected) != "ledger.jsonl"


# ---------------------------------------------------------------------------
# 4) 不变量：7 阶段缓存键全部有写入侧（F6 守门人）
# ---------------------------------------------------------------------------

# 各阶段对应的子 skill。DATA 无 DATA_DIR 常量（落盘目录走 atomic_io），
# REPORT 无源码落盘语句（写入侧由插件 output_file 声明），二者单独处理。
_STAGE_SKILLS = {
    "DATA": "data-engine",
    "FACTOR": "factor-engine",
    "MODEL": "strategy-model-engine",
    "BACKTEST": "backtest-engine",
    "PORTFOLIO": "portfolio-risk-engine",
    "EXECUTION": "execution-monitor-engine",
}

# 可按 <STAGE>_DIR 常量比对目录的阶段（DATA / REPORT 不在此列）
_DIR_COMPARABLE_STAGES = ("FACTOR", "MODEL", "BACKTEST", "PORTFOLIO", "EXECUTION")


def _producer_dirs() -> dict:
    """按文件路径真实 import 各子引擎的 <STAGE>_DIR 常量（不复制字符串）。"""
    producer_dirs = {}
    for stage in _DIR_COMPARABLE_STAGES:
        skill = _STAGE_SKILLS[stage]
        cfg = _load_by_path(
            f"_cfg_scope_{skill.replace('-', '_')}",
            _sub_skill(skill) / "scripts" / "config.py",
        )
        producer_dirs[stage] = getattr(cfg, f"{stage}_DIR")
    return producer_dirs


def _report_plugin_outputs() -> set:
    """reports-engine 各插件真实声明的输出文件名集合。"""
    candidates = set()
    for plugin_yaml in sorted((SKILLS / "reports-engine" / "plugins").glob("*/plugin.yaml")):
        text = plugin_yaml.read_text(encoding="utf-8")
        m_id = re.search(r"^id:\s*(\S+)", text, re.M)
        if not m_id:
            continue
        m_out = re.search(r"^output_file:\s*(\S+)", text, re.M)
        candidates.add(m_out.group(1) if m_out else f"{m_id.group(1)}.html")
    return candidates


def _has_writer(stage: str, name: str) -> bool:
    """生产者侧是否真有 `os.path.join(<dir>, '<name>')` 落盘语句。

    取证范围：子引擎 engine.py + 其 scripts/config.py——两处都是真实落盘/声明点
    （EXECUTION 的 trade_log.jsonl 由 config.py 的 AUDIT_LOG_PATH 声明）。
    """
    skill = _STAGE_SKILLS[stage]
    for rel in ("engine.py", "scripts/config.py"):
        p = _sub_skill(skill) / rel
        if p.exists() and _join_literal_in_source(p.read_text(encoding="utf-8"), name):
            return True
    return False


def test_all_seven_stage_cache_keys_have_a_writer(work_dir):
    """F6 守门人：7 个阶段缓存键全部有写入侧（修复前 MODEL + EXECUTION 为 FAIL）。"""
    expected, stage_dirs = _master_side(work_dir)

    no_writer = []
    for stage in sorted(expected):
        if stage == "REPORT":
            if expected["REPORT"] not in _report_plugin_outputs():
                no_writer.append(f"REPORT: 无插件声明输出 {expected['REPORT']}")
            continue
        if not _has_writer(stage, expected[stage]):
            no_writer.append(
                f"{stage}: 生产者 {_STAGE_SKILLS[stage]} 未见落盘语句 os.path.join(<dir>, '{expected[stage]}')"
            )
    assert no_writer == [], f"以下阶段缓存键无写入侧: {no_writer}"


def test_stage_dirs_match_producers(work_dir):
    """目录对齐：master stage_dirs == 生产者 <STAGE>_DIR（修复前 EXECUTION 为 WORK_DIR）。"""
    _, stage_dirs = _master_side(work_dir)
    producer_dirs = _producer_dirs()

    dir_mismatch = [
        s for s in _DIR_COMPARABLE_STAGES if os.path.realpath(stage_dirs[s]) != os.path.realpath(str(producer_dirs[s]))
    ]
    assert dir_mismatch == [], f"目录错配: {dir_mismatch}"


def test_no_stage_mismatch_remains(work_dir):
    """F6 翻转：由「断言 MODEL/EXECUTION 错配」改为「断言 7 阶段无错配」。

    原名 test_mismatch_scope_is_exactly_model_and_execution——该函数原本是
    「错配范围汇总，供 Linus 定级参考」；定级完成、F4/F5 落地后，错配范围应为空。

    2026-10-11（OPEN-2026-0831-27 销项）：删除与 dir_mismatch 语义重叠的
    mismatched 分支——其循环 ("DATA","FACTOR","BACKTEST","PORTFOLIO") 受
    `if stage in producer_dirs` 约束，producer_dirs 仅含 _DIR_COMPARABLE_STAGES
    5 阶段（DATA 恒被跳过），故 mismatched 是 dir_mismatch 的真子集，任何一次
    错配两条 assert 必然先后命中同一原因。保留覆盖全 5 阶段的 dir_mismatch 单断言。
    """
    expected, stage_dirs = _master_side(work_dir)
    producer_dirs = _producer_dirs()

    dir_mismatch = [
        s for s in _DIR_COMPARABLE_STAGES if os.path.realpath(stage_dirs[s]) != os.path.realpath(str(producer_dirs[s]))
    ]
    assert dir_mismatch == [], f"目录错配范围变化: {dir_mismatch}"
    assert set(expected) == {
        "DATA",
        "FACTOR",
        "MODEL",
        "BACKTEST",
        "PORTFOLIO",
        "EXECUTION",
        "REPORT",
    }
