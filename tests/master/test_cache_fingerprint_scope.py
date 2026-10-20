"""缓存任务指纹的覆盖边界与命中语义测试（P0-B/Critical-3 · OPEN-2026-0828-10）。

背景：
2026-08-28 修复上线时按 Turing 建议先在 DATA/FACTOR 两阶段落地，其余 5 阶段
（MODEL/BACKTEST/PORTFOLIO/EXECUTION/REPORT）仍走「产物文件存在即命中」的 else 分支。
实测危害：15:53 的新任务命中 11:37 的陈旧缓存，报告总收益显示 +1511% 而强制刷新真值为
-22.60%（符号相反、量级差 67 倍）。2026-08-29 经 Damon 拍板扩到全 7 阶段。

本文件是 verify_cache_scope.py 的 pytest 固化版，覆盖：
1. 覆盖矩阵：全 7 阶段都有指纹校验，不再有「文件存在即命中」的 else 分支
2. 不变量：_FINGERPRINTED_CACHE_STAGES == EXPECTED_ARTIFACTS 键集合
3. 命中语义：同任务命中缓存 / 不同任务不命中（两类端到端行为断言）
4. 安全侧：无 sidecar 视为不匹配 → 重算
5. 指纹稳定性：同任务重跑指纹不变（防 task_id 挂钟时间戳污染回归）

标记：本文件只做文件级指纹判定，不触发子 skill 加载，无需 heavy 隔离。
"""

from __future__ import annotations

import importlib
import json
import os

import pytest

pytestmark = [pytest.mark.skill_master, pytest.mark.unit]


@pytest.fixture(scope="module")
def engine_mod():
    """导入主调度器 engine 模块。

    与 tests/master 其他用例一致：import engine 前由 tests/conftest.py 重置
    sys.modules['scripts']，此处依赖该 autouse fixture。
    """
    return importlib.import_module("engine")


@pytest.fixture
def master(engine_mod, monkeypatch, tmp_path):
    """构造 MasterEngine，并把工作目录重定向到 tmp_path，避免污染真实 workspace。

    注意：__init__ 后 self.ctx 为 None（真实行为，见 test_pipeline_orchestration），
    故本 fixture 先解析一次意图填充 ctx，使指纹方法可直接调用。
    """
    monkeypatch.setenv("QUANT_WORK_DIR", str(tmp_path))
    m = engine_mod.MasterEngine()
    m.parse_intent("回测 比亚迪 近3年")
    return m


def _seed_artifact(master, stage: str, content: str = "x") -> str:
    """在 tmp 工作目录下造一个「已存在」的阶段产物，返回其绝对路径。

    产物文件名与目录取自 engine 模块自身常量，避免测试与实现各写一份而产生漂移。
    """
    import engine as engine_mod
    from scripts import config as cfg

    stage_dirs = {
        "DATA": cfg.DATA_DIR,
        "FACTOR": cfg.FACTOR_DIR,
        "MODEL": cfg.MODEL_DIR,
        "BACKTEST": cfg.BACKTEST_DIR,
        "PORTFOLIO": cfg.PORTFOLIO_DIR,
        "EXECUTION": cfg.WORK_DIR,
        "REPORT": cfg.REPORT_DIR,
    }
    d = stage_dirs[stage]
    os.makedirs(d, exist_ok=True)
    name = engine_mod.EXPECTED_ARTIFACTS[stage]
    p = os.path.join(d, name)
    with open(p, "w", encoding="utf-8") as f:
        f.write(content)
    return p


# ---------------------------------------------------------------------------
# 1) 覆盖矩阵：全 7 阶段都有指纹保护
# ---------------------------------------------------------------------------


class TestCoverageMatrix:
    def test_all_seven_stages_are_fingerprinted(self, engine_mod):
        """全 7 阶段都在 _FINGERPRINTED_CACHE_STAGES 中（无遗漏阶段）。"""
        all_stages = set(engine_mod.EXPECTED_ARTIFACTS.keys())
        fp_stages = set(engine_mod._FINGERPRINTED_CACHE_STAGES)
        missing = all_stages - fp_stages
        assert not missing, f"以下阶段仍走「文件存在即命中」分支: {sorted(missing)}"

    def test_fingerprinted_stages_equals_expected_artifacts(self, engine_mod):
        """不变量：指纹阶段集合 == 约定产物阶段集合（防止将来新增阶段漏加）。"""
        assert set(engine_mod._FINGERPRINTED_CACHE_STAGES) == set(engine_mod.EXPECTED_ARTIFACTS.keys())

    def test_no_extra_unknown_stages(self, engine_mod):
        """不存在 EXPECTED_ARTIFACTS 之外的指纹阶段（防止手写错阶段名）。"""
        extra = set(engine_mod._FINGERPRINTED_CACHE_STAGES) - set(engine_mod.EXPECTED_ARTIFACTS.keys())
        assert not extra, f"指纹阶段含未知阶段名: {sorted(extra)}"

    def test_seven_stages_exactly(self, engine_mod):
        """阶段总数恰为 7（口径锚定，新增第 8 阶段须同步本测试与常量说明）。"""
        assert len(engine_mod.EXPECTED_ARTIFACTS) == 7


# ---------------------------------------------------------------------------
# 2) 安全侧：无 sidecar 视为不匹配
# ---------------------------------------------------------------------------


class TestSafeSideDesign:
    def test_missing_sidecar_is_treated_as_mismatch(self, master, tmp_path):
        """无 .cachefp.json sidecar → 视为不匹配（重算），不因文件存在而放行。"""
        p = _seed_artifact(master, "BACKTEST")
        assert os.path.exists(p)
        assert not os.path.exists(master._cache_fp_path(p))
        assert master._cache_fingerprint_matches("BACKTEST", p) is False

    @pytest.mark.parametrize("stage", ["DATA", "FACTOR", "MODEL", "BACKTEST", "PORTFOLIO", "EXECUTION", "REPORT"])
    def test_missing_sidecar_mismatch_all_stages(self, master, tmp_path, stage):
        """7 阶段逐一验证：仅落产物、无 sidecar → 全部判定为不匹配。"""
        p = _seed_artifact(master, stage)
        assert master._cache_fingerprint_matches(stage, p) is False, f"{stage} 无 sidecar 却判定为匹配"

    def test_corrupt_sidecar_is_treated_as_mismatch(self, master, tmp_path):
        """sidecar 内容损坏（非法 JSON）→ 不匹配，不得抛异常击穿主流程。"""
        p = _seed_artifact(master, "MODEL")
        with open(master._cache_fp_path(p), "w", encoding="utf-8") as f:
            f.write("{not valid json")
        assert master._cache_fingerprint_matches("MODEL", p) is False


# ---------------------------------------------------------------------------
# 3) 命中语义：同任务命中 / 不同任务不命中
# ---------------------------------------------------------------------------


class TestHitSemantics:
    @pytest.mark.parametrize("stage", ["DATA", "FACTOR", "MODEL", "BACKTEST", "PORTFOLIO", "EXECUTION", "REPORT"])
    def test_same_task_hits_cache(self, master, tmp_path, stage):
        """同任务：写入指纹后再判定 → 命中（7 阶段全覆盖）。"""
        p = _seed_artifact(master, stage)
        master._write_cache_fingerprint(stage, p)
        assert master._cache_fingerprint_matches(stage, p) is True, f"{stage} 同任务未命中缓存"

    @pytest.mark.parametrize("stage", ["DATA", "FACTOR", "MODEL", "BACKTEST", "PORTFOLIO", "EXECUTION", "REPORT"])
    def test_different_task_misses_cache(self, master, tmp_path, stage, engine_mod):
        """不同任务：写入指纹后改变任务参数 → 不命中（7 阶段全覆盖）。

        这是本修复的核心价值：跨任务不得复用产物（原缺陷即 15:53 任务命中 11:37 缓存）。
        """
        p = _seed_artifact(master, stage)
        master._write_cache_fingerprint(stage, p)
        assert master._cache_fingerprint_matches(stage, p) is True

        # 改为另一个任务：股票池 + 日期区间全变（模拟「比亚迪近3年」→「沪深300近1年」）
        master.ctx.stock_pool = ["000300.SH"]
        master.ctx.start_date = "2025-01-01"
        master.ctx.end_date = "2025-12-31"
        assert master._cache_fingerprint_matches(stage, p) is False, f"{stage} 跨任务仍命中缓存（串数据风险）"

    def test_pool_order_does_not_affect_identity(self, master, tmp_path, engine_mod):
        """股票池顺序不同但集合相同 → 视为同一任务（防误判为不同任务）。"""
        p = _seed_artifact(master, "DATA")
        master.ctx.stock_pool = ["000001.SZ", "000002.SZ"]
        master._write_cache_fingerprint("DATA", p)
        master.ctx.stock_pool = ["000002.SZ", "000001.SZ"]
        assert master._cache_fingerprint_matches("DATA", p) is True

    def test_different_stage_same_artifact_not_interchangeable(self, master, tmp_path):
        """同一产物按不同阶段名写入 → 阶段名参与指纹，跨阶段不可混用。"""
        p = _seed_artifact(master, "MODEL")
        master._write_cache_fingerprint("MODEL", p)
        assert master._cache_fingerprint_matches("BACKTEST", p) is False


# ---------------------------------------------------------------------------
# 4) 指纹稳定性：同任务重跑必须稳定（防 task_id 挂钟时间戳污染回归）
# ---------------------------------------------------------------------------


class TestFingerprintStability:
    def test_same_intent_stable_across_parse_calls(self, master):
        """同一意图文本多次 parse_intent → 指纹恒定。

        回归防线：task_id 由 parse_intent 生成为挂钟时间戳，若重新计入指纹，
        则每次运行指纹必变、缓存 100% 永不命中，本修复形同虚设。
        """
        fps = set()
        for _ in range(3):
            master.parse_intent("回测 比亚迪 近3年")
            fps.add(master._task_fingerprint("DATA"))
        assert len(fps) == 1, "同意图多次解析指纹不一致 → 缓存将永不命中（task_id 污染回归）"

    def test_fingerprint_excludes_task_id(self, master):
        """显式断言：task_id 变化不影响指纹（语义身份才是判据）。"""
        master.parse_intent("回测 比亚迪 近3年")
        fp_before = master._task_fingerprint("DATA")
        master.ctx.task_id = "20990101000000"  # 任意改成一个完全不同的 task_id
        fp_after = master._task_fingerprint("DATA")
        assert fp_before == fp_after, "task_id 仍参与指纹计算 → 缓存永不命中"

    def test_different_intent_yields_different_fingerprint(self, master):
        """不同意图 → 不同指纹（防指纹过粗导致跨任务串数据）。"""
        master.parse_intent("回测 比亚迪 近3年")
        fp_a = master._task_fingerprint("DATA")
        master.parse_intent("分析 沪深300 近1年")
        fp_b = master._task_fingerprint("DATA")
        assert fp_a != fp_b

    def test_data_source_change_changes_fingerprint(self, master):
        """数据源优先级变化 → 指纹变化（同股票同区间但取数通道不同，产物不可复用）。"""
        master.parse_intent("回测 比亚迪 近3年")
        base = master._task_fingerprint("DATA")
        master.ctx.data_sources = ["wind", "tencent"]
        assert master._task_fingerprint("DATA") != base

    def test_strategy_params_change_changes_fingerprint(self, master):
        """策略参数变化 → 指纹变化（MODEL/BACKTEST 阶段的关键区分维度）。"""
        master.parse_intent("回测 比亚迪 近3年")
        base = master._task_fingerprint("BACKTEST")
        master.ctx.strategy_params = {"n_estimators": 200}
        assert master._task_fingerprint("BACKTEST") != base


# ---------------------------------------------------------------------------
# 5) sidecar 落盘内容
# ---------------------------------------------------------------------------


class TestSidecarContent:
    def test_sidecar_records_stage_and_fingerprint(self, master, tmp_path):
        """sidecar 落盘含 fingerprint / stage / written_at 三字段，便于审计溯源。"""
        p = _seed_artifact(master, "PORTFOLIO")
        master._write_cache_fingerprint("PORTFOLIO", p)
        with open(master._cache_fp_path(p), encoding="utf-8") as f:
            saved = json.load(f)
        assert saved["stage"] == "PORTFOLIO"
        assert saved["fingerprint"] == master._task_fingerprint("PORTFOLIO")
        assert "written_at" in saved

    def test_sidecar_suffix_is_stable(self, master, tmp_path):
        """sidecar 后缀稳定为 .cachefp.json（产物完整性扫描脚本依赖该命名）。"""
        p = _seed_artifact(master, "EXECUTION")
        assert master._cache_fp_path(p).endswith(".cachefp.json")


# ---------------------------------------------------------------------------
# 6) 新鲜度校验（OPEN-2026-0828-10 二期，2026-08-29）
#
# 指纹回答「是不是本任务产的」，新鲜度回答「是否已过期」。两闸串联，
# 本组用例覆盖：新鲜命中 / 陈旧重算 / 边界值（恰等于阈值）。
#
# 阈值口径（重要）：本组**不依赖** config 默认值，统一用下列常量显式注入。
# 默认值本身由 test_default_threshold_is_thirty_days 单独锚定。
# 二者分离的意义：调整默认值只需改那一处用例，本组 17 项不受影响；
# 而本组失败只可能意味着「时效判据语义被改」，不会是「默认值变了」。
# ---------------------------------------------------------------------------

TEST_THRESHOLD_DAYS = 7.0


class TestCacheFreshness:
    """产物新鲜度第二道闸。

    注意：_cache_is_stale 只判**时效**，不含指纹语义。因此本组直接对
    _cache_is_stale 做单元测试（人工设置 mtime），而不经过指纹匹配。

    阈值口径：本组统一用模块级常量 TEST_THRESHOLD_DAYS 显式注入，
    **不依赖 config 默认值**——使本组断言只随「实现语义」变化，
    不随「Damon 调整默认值」变化。
    """

    @pytest.fixture
    def freshness_master(self, engine_mod, monkeypatch, tmp_path):
        """构造 master 并把新鲜度阈值**显式固定**为 TEST_THRESHOLD_DAYS。

        为何显式固定而非沿用 config 默认值：本组用例断言的是「时效判据本身的语义」
        （新鲜/陈旧/边界），若依赖默认值，则 Damon 每次调整默认值（如 2026-08-29
        的 7→30）都要同步改一堆用例，且改默认值时无法判断是"用例过时"还是
        "实现回归"。故本组与默认值**解耦**：阈值在 fixture 里显式注入，
        默认值本身另由 test_default_threshold_is_thirty_days 单独锚定。
        """
        monkeypatch.setenv("QUANT_WORK_DIR", str(tmp_path))
        monkeypatch.setattr(engine_mod, "CACHE_MAX_AGE_DAYS", TEST_THRESHOLD_DAYS)
        m = engine_mod.MasterEngine()
        m.parse_intent("回测 比亚迪 近3年")
        return m

    @staticmethod
    def _set_mtime(path: str, age_days: float) -> None:
        """把文件 mtime 回拨到距今 age_days 天。"""
        import time as _t

        ts = _t.time() - age_days * 86400.0
        os.utime(path, (ts, ts))

    @pytest.mark.parametrize("stage", ["DATA", "FACTOR", "MODEL", "BACKTEST", "PORTFOLIO", "EXECUTION", "REPORT"])
    def test_fresh_artifact_is_not_stale(self, freshness_master, stage):
        """新鲜产物（1 天）→ 不陈旧 → 可命中（7 阶段全覆盖）。"""
        p = _seed_artifact(freshness_master, stage)
        self._set_mtime(p, 1.0)
        assert freshness_master._cache_is_stale(stage, p) is False, f"{stage} 新鲜产物被误判为陈旧"

    @pytest.mark.parametrize("stage", ["DATA", "FACTOR", "MODEL", "BACKTEST", "PORTFOLIO", "EXECUTION", "REPORT"])
    def test_stale_artifact_is_stale(self, freshness_master, stage):
        """陈旧产物（远超阈值）→ 陈旧 → 不命中（7 阶段全覆盖）。

        这是二期修复的核心价值：任务参数未变，仅因产物过期而重算。

        取 4 倍阈值而非硬编码天数：既确保落在"陈旧"区间，又不与具体阈值耦合
        （默认值 7→30 的调整曾使"30 天"这一硬编码值从"远超阈值"变成"恰好等于
        阈值"，语义悄然失真——改为倍数后不再有此隐患）。
        """
        p = _seed_artifact(freshness_master, stage)
        self._set_mtime(p, TEST_THRESHOLD_DAYS * 4)
        assert freshness_master._cache_is_stale(stage, p) is True, f"{stage} 陈旧产物未被识别"

    def test_boundary_exact_threshold_is_fresh(self, freshness_master, monkeypatch):
        """边界值：冻结 time.time 使 age 恰等于阈值 → 不陈旧（放行）。

        判据用 `age_days <= CACHE_MAX_AGE_DAYS` 放行，故**恰等于阈值算新鲜**。
        该口径必须显式固化：将来若改成 `<`，本用例会立即失败。

        为何要冻结 time.time：直接回拨 mtime 后到断言之间会流逝毫秒级时间，
        age 会略微超过阈值导致用例不稳定（flaky），故用 monkeypatch 使其确定。

        阈值取自 TEST_THRESHOLD_DAYS（与 config 默认值解耦），故本用例在
        默认值由 7 调整为 30 后仍逐字成立，无需改动。
        """
        import time as _t

        import engine as engine_mod

        thr = TEST_THRESHOLD_DAYS
        stage = "BACKTEST"
        p = _seed_artifact(freshness_master, stage)
        mtime = _t.time() - thr * 86400.0
        os.utime(p, (mtime, mtime))

        # 冻结"当前时间"为 mtime + 恰好阈值 → age_days == 阈值
        monkeypatch.setattr(engine_mod.time, "time", lambda: mtime + thr * 86400.0)
        assert freshness_master._cache_is_stale(stage, p) is False, "恰等于阈值应判为新鲜（<= 放行）"

        # 越过阈值一秒 → 陈旧（验证边界确实在阈值处，而非宽松放行）
        monkeypatch.setattr(engine_mod.time, "time", lambda: mtime + thr * 86400.0 + 1.0)
        assert freshness_master._cache_is_stale(stage, p) is True, "超过阈值应判为陈旧"

    def test_disabled_when_threshold_non_positive(self, freshness_master, monkeypatch):
        """阈值 <=0 → 禁用新鲜度校验（恒不陈旧），保持二期前行为。

        这是停机开关：线上若因时效误判需要紧急回退，设 QUANT_CACHE_MAX_AGE_DAYS=0 即可，
        无需改代码。
        """
        import engine as engine_mod

        stage = "DATA"
        p = _seed_artifact(freshness_master, stage)
        self._set_mtime(p, 365.0)  # 一年前
        monkeypatch.setattr(engine_mod, "CACHE_MAX_AGE_DAYS", 0.0)
        assert freshness_master._cache_is_stale(stage, p) is False
        monkeypatch.setattr(engine_mod, "CACHE_MAX_AGE_DAYS", -1.0)
        assert freshness_master._cache_is_stale(stage, p) is False

    def test_default_threshold_is_thirty_days(self):
        """默认值锚定：config 的 QUANT_CACHE_MAX_AGE_DAYS 默认应为 30 天。

        Damon 2026-08-29 拍板（初版工程建议值 7 天 → 放宽到 30 天）。

        **本用例存在的意义**：默认值是"隐式契约"——它不出现在任何调用点代码里，
        被改回 7 天不会让其他任何用例失败，只会静默改变线上行为。故此处显式锚定，
        使任何默认值调整都必须同时修改本用例（即在 diff 里留下痕迹供评审）。

        注意：本用例是**唯一**依赖默认值的用例；TestCacheFreshness 其余用例
        均通过 TEST_THRESHOLD_DAYS 显式注入阈值，与默认值解耦。
        这样即使 Damon 再次调整默认值，只需改本用例一处，其余 17 项不受影响。
        """
        import subprocess
        import sys as _sys

        repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        config_path = os.path.join(repo_root, "scripts", "config.py")

        # 用**干净子进程**读取：避免继承当前 pytest 进程可能已设的
        # QUANT_CACHE_MAX_AGE_DAYS 环境变量，确保读到的是真正的默认值。
        env = {k: v for k, v in os.environ.items() if k != "QUANT_CACHE_MAX_AGE_DAYS"}
        code = (
            "import importlib.util,sys;"
            "spec=importlib.util.spec_from_file_location('cfg_under_test', sys.argv[1]);"
            "m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);"
            "print(m.CACHE_MAX_AGE_DAYS)"
        )
        proc = subprocess.run(
            [_sys.executable, "-c", code, config_path],
            capture_output=True,
            text=True,
            env=env,
            timeout=60,
        )
        assert proc.returncode == 0, f"读取 config 默认值失败: {proc.stderr}"
        actual = float((proc.stdout or "").strip())
        assert actual == 30.0, (
            f"缓存新鲜度默认值应为 30 天（Damon 2026-08-29 拍板），实测 {actual:g}。"
            f"若确需调整，请同步修改本用例的断言与 scripts/config.py 的注释口径。"
        )

    def test_missing_artifact_does_not_raise(self, freshness_master, tmp_path):
        """产物文件不存在 → 不抛异常，按「不陈旧」放行。

        容错口径：时效校验是优化项非安全项，拿不到 mtime 时不应击穿主流程
        （缺失产物另有 os.path.exists 前置判定兜底）。
        """
        missing = os.path.join(str(tmp_path), "nonexistent_artifact.json")
        assert freshness_master._cache_is_stale("BACKTEST", missing) is False

    def test_freshness_gate_is_second_gate_not_replacing_fingerprint(self, freshness_master):
        """语义锚定：新鲜度不得取代指纹——两闸职责分离。

        跨任务 + 新鲜产物：指纹不匹配，即便时效新鲜也必须不命中。
        （若只用时效替代指纹，此处会错误命中 → 串数据回归。）
        """
        stage = "DATA"
        p = _seed_artifact(freshness_master, stage)
        freshness_master._write_cache_fingerprint(stage, p)
        self._set_mtime(p, 0.0)  # 极新鲜
        assert freshness_master._cache_is_stale(stage, p) is False  # 时效通过
        freshness_master.ctx.stock_pool = ["000300.SH"]
        freshness_master.ctx.start_date = "2025-01-01"
        freshness_master.ctx.end_date = "2025-12-31"
        # 指纹匹配仍须为 False —— 新鲜度不得掩盖指纹失配
        assert freshness_master._cache_fingerprint_matches(stage, p) is False


# ---------------------------------------------------------------------------
# 7) OOS 配置进入缓存指纹（REQ-20260923-jt-oos R-DEP-3）
#
# 回归防护：OOS 配置（enabled / split_ratio / split_date）进入 _task_fingerprint
# payload，使「旧全期模型」无法被误当 OOS。切换任一字段 ⇒ 指纹变化 ⇒ 既有
# sidecar（按旧指纹写入）失配 → 自动重算（安全侧）。
# ---------------------------------------------------------------------------


class TestOOSFingerprintScope:
    def test_oos_enabled_change_changes_fingerprint(self, master):
        """OOS 开关变化 ⇒ 指纹变化（MODEL / BACKTEST 阶段）。"""
        master.parse_intent("回测 比亚迪 近3年")
        base_model = master._task_fingerprint("MODEL")
        base_backtest = master._task_fingerprint("BACKTEST")
        master.ctx.metadata["OOS"] = {"enabled": False, "split_ratio": 0.8, "split_date": None}
        assert master._task_fingerprint("MODEL") != base_model, "OOS 关闭应使 MODEL 指纹变化"
        assert master._task_fingerprint("BACKTEST") != base_backtest, "OOS 关闭应使 BACKTEST 指纹变化"

    def test_oos_ratio_change_changes_fingerprint(self, master):
        """split_ratio 变化 ⇒ 指纹变化。"""
        master.parse_intent("回测 比亚迪 近3年")
        base = master._task_fingerprint("MODEL")
        master.ctx.metadata["OOS"] = {"enabled": True, "split_ratio": 0.7, "split_date": None}
        assert master._task_fingerprint("MODEL") != base, "split_ratio 0.8→0.7 应使指纹变化"

    def test_oos_date_change_changes_fingerprint(self, master):
        """split_date 变化 ⇒ 指纹变化（显式日期切分身份参与指纹）。"""
        master.parse_intent("回测 比亚迪 近3年")
        base = master._task_fingerprint("MODEL")
        master.ctx.metadata["OOS"] = {"enabled": True, "split_ratio": 0.8, "split_date": "2024-06-01"}
        assert master._task_fingerprint("MODEL") != base, "split_date 设置应使指纹变化"

    def test_oos_field_participates_in_canonical(self, master):
        """结构化保证：OOS 三元组已进入 payload，否则旧（无 OOS）sidecar 不会被识别为失配。"""
        master.parse_intent("回测 比亚迪 近3年")
        fp_default = master._task_fingerprint("MODEL")
        # 改变 OOS 后指纹必须变 —— 反向证明 OOS 已写入 canonical
        master.ctx.metadata["OOS"] = {"enabled": True, "split_ratio": 0.9, "split_date": "2025-01-01"}
        assert master._task_fingerprint("MODEL") != fp_default

    def test_legacy_sidecar_mismatches_after_oos_enabled(self, master, tmp_path):
        """存量 sidecar 失配回归：默认 OOS 下写入 sidecar，切换 OOS 后该 sidecar 不再匹配 → 重算。

        模拟「上一轮以某 OOS 配置写入的产物」，本轮 OOS 配置变化 → 指纹失配 →
        不命中缓存（杜绝旧全期模型被当 OOS）。
        """
        master.parse_intent("回测 比亚迪 近3年")
        # 默认 OOS 配置下写入 sidecar
        p = _seed_artifact(master, "MODEL")
        master._write_cache_fingerprint("MODEL", p)
        assert master._cache_fingerprint_matches("MODEL", p) is True
        # 切换 OOS 配置（如改为显式日期切分）：旧 sidecar 必然失配
        master.ctx.metadata["OOS"] = {"enabled": True, "split_ratio": 0.8, "split_date": "2024-09-01"}
        assert master._cache_fingerprint_matches("MODEL", p) is False, "OOS 配置变化后旧 sidecar 应失配 → 重算"


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
