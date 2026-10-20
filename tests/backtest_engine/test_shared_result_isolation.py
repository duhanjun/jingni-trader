"""P0-2（REQ-2026-1017 开发者反馈）：共享 backtest_result.json 覆盖 + 归档隔离。

反馈实证：S4（factor_ml）真实 annual_return=-50.25%，但共享文件
`backtest_results/backtest_result.json` 残留 S3（rule_ma）的 +8.12%——
「跑完读指标」的脚本化验收因此拿到串味数值，隐蔽难排查。

机制（Linus2 2026-10-17 实测复现 + 修复）：
- 共享文件位于共享目录、固定名，每次运行**整体覆盖**，只代表最近一次运行；
- 权威的逐次记录在运行归档目录（RunArchiver 按时间戳隔离，主调度器
  execute_stage 每轮把产物复制进 <archive>/<时间戳>/step_N_BACKTEST/artifacts/）；
- 修复 = 共享文件**自我标注**（is_authoritative=False + task_id + archive_dir +
  shared_file_notice），文件名/路径不变（消费方零改动），误用者在读取时即可看到
  「仅最新一次、非权威」与正确去向。

本文件钉住：
  1. 连续两次不同回测 → 各自归档副本读数独立正确（归档隔离不回归）；
  2. 共享文件被第二次覆盖后必带非权威标注与本次归属（防误用）。
"""

from __future__ import annotations

import importlib.util as ilu
import json
import os
import sys
from datetime import datetime, timedelta
from unittest import mock

import numpy as np
import pandas as pd
import pytest

pytestmark = [pytest.mark.skill_backtest_engine, pytest.mark.unit]

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BACKTEST_ENGINE_DIR = os.path.join(ROOT, "skills", "backtest-engine")
BACKTEST_ENGINE_PATH = os.path.join(BACKTEST_ENGINE_DIR, "engine.py")


class _EngineIsolation:
    """scripts 包隔离 + backtest-engine 装载上下文（同 test_oos_backtest_scope.py 模式）。"""

    def __init__(self, engine_dir: str, tag: str, engine_path: str, mock_modules=()):
        self._engine_dir = engine_dir
        self._tag = tag
        self._engine_path = engine_path
        self._mock_modules = tuple(mock_modules)
        self._saved: dict = {}
        self.mod = None

    def __enter__(self):
        keys = [k for k in sys.modules if k == "scripts" or k.startswith("scripts.")]
        self._saved = {k: sys.modules[k] for k in keys}
        for k in keys:
            sys.modules.pop(k, None)

        scripts_dir = os.path.join(self._engine_dir, "scripts")
        init_py = os.path.join(scripts_dir, "__init__.py")
        if os.path.exists(init_py):
            spec = ilu.spec_from_file_location("scripts", init_py, submodule_search_locations=[scripts_dir])
            pkg = ilu.module_from_spec(spec)
            sys.modules["scripts"] = pkg
            spec.loader.exec_module(pkg)

        for m in self._mock_modules:
            if m not in sys.modules:
                sys.modules[m] = mock.MagicMock()

        spec = ilu.spec_from_file_location(self._tag, self._engine_path)
        self.mod = ilu.module_from_spec(spec)
        sys.modules[self._tag] = self.mod
        spec.loader.exec_module(self.mod)
        return self.mod

    def __exit__(self, *exc):
        keys = [k for k in sys.modules if k == "scripts" or k.startswith("scripts.")]
        for k in keys:
            sys.modules.pop(k, None)
        for k, v in self._saved.items():
            if v is not None:
                sys.modules[k] = v
        return False


class _FakeCtx:
    """极简 ctx：_run_backtest_core 只用 get_artifact/task_id/run_dir。"""

    def __init__(self, task_id="p02-test", run_dir=""):
        self.artifacts: dict = {}
        self.metadata: dict = {}
        self.task_id = task_id
        self.run_dir = run_dir

    def get_artifact(self, key):
        return self.artifacts.get(key)

    def update_artifact(self, key, path):
        self.artifacts[key] = path


def _make_price_data(n_codes=2, n_days=90, seed=11):
    """最小 OHLCV 数据（与 data-engine 产物同构）。"""
    rng = np.random.RandomState(seed)
    codes = [f"00000{i}.SZ" for i in range(n_codes)]
    day_list = pd.date_range("2024-01-01", periods=n_days, freq="D")
    rows = []
    for code in codes:
        closes = 10.0 + np.cumsum(rng.randn(n_days))
        for i, d in enumerate(day_list):
            rows.append(
                {
                    "code": code,
                    "date": d,
                    "open": float(closes[i]),
                    "high": float(closes[i]) * 1.01,
                    "low": float(closes[i]) * 0.99,
                    "close": float(closes[i]),
                    "volume": int(rng.randint(1_000_000, 5_000_000)),
                }
            )
    return pd.DataFrame(rows)


def _make_signals(data: pd.DataFrame, pattern: str) -> pd.DataFrame:
    """两种信号模式 → 两次回测绩效必然不同（测试有效性的前提）。"""
    codes = list(data["code"].unique())
    dates = sorted(data["date"].unique())
    n = len(dates)
    frames = []
    for code in codes:
        sig = [1] * n if pattern == "early_buy" else [0] * (n // 2) + [1] * (n - n // 2)
        frames.append(pd.DataFrame({"code": code, "date": dates, "signal": sig}))
    return pd.concat(frames, ignore_index=True)


def _read_shared(backtest_dir):
    path = os.path.join(backtest_dir, "backtest_result.json")
    assert os.path.exists(path), f"共享回测结果文件应存在: {path}"
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _load_run_archiver():
    """按文件路径加载主 scripts 包的 RunArchiver（backtest-engine 的 scripts 无该模块）。"""
    path = os.path.join(ROOT, "scripts", "archive.py")
    spec = ilu.spec_from_file_location("p02_master_archive", path)
    mod = ilu.module_from_spec(spec)
    sys.modules["p02_master_archive"] = mod
    spec.loader.exec_module(mod)
    return mod


class _TickDatetime(datetime):
    """每次 now() 前进 1 秒的假时钟：让同一测试内的两次 create_run 落不同时间戳目录。

    背景：RunArchiver.create_run 以**秒级**时间戳命名运行目录，同一测试内连续两次
    归档会撞同一目录（第二次覆盖第一次的副本）——那是测试速度造成的假象，不是
    产品缺陷（生产运行间隔远大于 1s）；本假时钟把该变量显式化。
    """

    _ticks = 0

    @classmethod
    def now(cls, tz=None):
        cls._ticks += 1
        return cls(2026, 10, 17, 12, 0, 0) + timedelta(seconds=cls._ticks)


class TestSharedBacktestResultIsolation:
    """P0-2：连续两次不同回测的归档隔离 + 共享文件标注。"""

    def test_two_runs_archive_copies_independent_and_shared_marked(self, monkeypatch, tmp_path):
        """两次不同回测：归档各自独立；共享文件带「仅最新一次、非权威」标注。"""
        work = tmp_path / "work"
        bt_dir = tmp_path / "backtest_results"
        monkeypatch.setenv("QUANT_WORK_DIR", str(work))
        monkeypatch.setenv("BACKTEST_DIR", str(bt_dir))

        data = _make_price_data()
        results = {}
        archive_mod = _load_run_archiver()
        RunArchiver = archive_mod.RunArchiver
        # 假时钟：两次 create_run 落不同时间戳目录（秒级目录名的显式控制）
        monkeypatch.setattr(archive_mod, "datetime", _TickDatetime)

        with _EngineIsolation(BACKTEST_ENGINE_DIR, "p02_bt_engine", BACKTEST_ENGINE_PATH) as mod:
            # ── 运行 A（early_buy） ──
            ctx_a = _FakeCtx(task_id="p02-run-A")
            res_a = mod._run_backtest_core(ctx_a, data, _make_signals(data, "early_buy"))
            assert res_a["success"] is True, f"运行 A 应成功: {res_a.get('error')}"
            ann_a = res_a["metadata"]["metrics"]["annual_return"]
            shared_a = _read_shared(str(bt_dir))
            assert shared_a["metrics"]["annual_return"] == ann_a, "运行 A 后共享文件应含 A 的值"

            # ── 归档 A（复刻主调度器 execute_stage 成功路径） ──
            arch_a = RunArchiver(str(tmp_path / "archive"))
            run_dir_a = arch_a.create_run("p02-run-A")
            arch_a.create_step_dir(4, "BACKTEST")
            arch_a.save_artifact_copy("BACKTEST", res_a["artifact_path"])
            copy_a = os.path.join(run_dir_a, "step_4_BACKTEST", "artifacts", "backtest_result.json")
            assert os.path.exists(copy_a), "运行 A 的归档副本应存在"
            results["A"] = (ann_a, copy_a)

            # ── 运行 B（late_buy，不同绩效） ──
            ctx_b = _FakeCtx(task_id="p02-run-B")
            res_b = mod._run_backtest_core(ctx_b, data, _make_signals(data, "late_buy"))
            assert res_b["success"] is True, f"运行 B 应成功: {res_b.get('error')}"
            ann_b = res_b["metadata"]["metrics"]["annual_return"]

            # 有效性前提：两次运行绩效必须不同，否则本测试证明不了隔离
            assert ann_a != ann_b, f"两次运行的 annual_return 应不同（早买 vs 晚买），实际都为 {ann_a}"

            # ── 归档 B ──
            arch_b = RunArchiver(str(tmp_path / "archive"))
            run_dir_b = arch_b.create_run("p02-run-B")
            arch_b.create_step_dir(4, "BACKTEST")
            arch_b.save_artifact_copy("BACKTEST", res_b["artifact_path"])
            copy_b = os.path.join(run_dir_b, "step_4_BACKTEST", "artifacts", "backtest_result.json")
            assert os.path.exists(copy_b), "运行 B 的归档副本应存在"

        # ── 断言 1：归档副本各自独立（反馈核心：脚本化验收应读归档） ──
        with open(results["A"][1], encoding="utf-8") as f:
            archived_a = json.load(f)
        with open(copy_b, encoding="utf-8") as f:
            archived_b = json.load(f)
        assert archived_a["metrics"]["annual_return"] == ann_a, "归档 A 必须保持 A 的读数（不得被 B 覆盖）"
        assert archived_b["metrics"]["annual_return"] == ann_b, "归档 B 必须含 B 的读数"
        assert archived_a["metrics"]["annual_return"] != archived_b["metrics"]["annual_return"]

        # ── 断言 2：共享文件 = 最近一次（B）+ 非权威标注 + 归属字段 ──
        shared = _read_shared(str(bt_dir))
        assert shared["metrics"]["annual_return"] == ann_b, "共享文件按设计只保存最近一次（B）"
        assert shared["is_authoritative"] is False, "共享文件必须标注非权威"
        assert shared["task_id"] == "p02-run-B", "共享文件必须带本次 task_id 归属"
        assert shared["archive_dir"] == "", "ctx 无 run_dir 时 archive_dir 为空串（不猜值）"
        notice = shared.get("shared_file_notice", "")
        assert "非权威" in notice and "归档" in notice, f"notice 须指明非权威与归档去向: {notice!r}"

    def test_shared_file_points_to_archive_dir_when_ctx_has_run_dir(self, monkeypatch, tmp_path):
        """ctx.run_dir 存在时（管线内运行），共享文件须带归档指引。"""
        work = tmp_path / "work"
        bt_dir = tmp_path / "backtest_results"
        monkeypatch.setenv("QUANT_WORK_DIR", str(work))
        monkeypatch.setenv("BACKTEST_DIR", str(bt_dir))

        run_dir = str(tmp_path / "archive" / "20261017_120000")
        data = _make_price_data()

        with _EngineIsolation(BACKTEST_ENGINE_DIR, "p02_bt_engine_b", BACKTEST_ENGINE_PATH) as mod:
            ctx = _FakeCtx(task_id="p02-run-C", run_dir=run_dir)
            res = mod._run_backtest_core(ctx, data, _make_signals(data, "early_buy"))
            assert res["success"] is True, res.get("error")

        shared = _read_shared(str(bt_dir))
        assert shared["task_id"] == "p02-run-C"
        assert shared["archive_dir"] == run_dir, "管线内运行时共享文件须指向本次归档目录"
        assert shared["is_authoritative"] is False
