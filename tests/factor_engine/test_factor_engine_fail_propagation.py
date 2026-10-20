"""FACTOR 阶段失败传导测试（D-3：engine.py:670 硬编码 success=True 假绿）。

背景（2026-09-16 Linus-4 实测定位）
-----------------------------------
`skills/factor-engine/engine.py` 的 `run()` 在成功路径**硬编码** `success: True`，
导致两条已算出的失败信号被丢弃：

1. `_maybe_generate_alphalens_reports()`（:291-311）逐个因子统计了
   `fail_count`，但返回值只有目录字符串，**计数未回传**；
   调用处（:662-667）只接收目录 → `fail_count` 计算即丢弃。
2. 逐类别因子计算（:556-590）把失败类别塞进 `skipped_categories` 后继续，
   **不与 `success` 挂钩**。

后果链：阶段报 success=True → 主引擎 `engine.py:1784`
（`if not result.get("success") or result.get("failed_stages")`）判定不成立
→ 不 `sys.exit(EXIT_CODE_PIPELINE_FAILED=3)` → **进程正常结束，EXIT=0**。
即 0908-04 记录的「31 个因子全部失败、退出码却是 0」。

⚠️ 主引擎那条退出码护栏本身是**对的**（`engine.py:322` 定义、
`:1784-1787` 消费，注释明示 2026-08-30 修过同类问题），
被本文件所测的**上游假成功信号短路**。

测试策略（0831-24/33 纪律：characterization 先钉住现状，再翻转）
--------------------------------------------------------------
- `TestCharacterizationBeforeFix`：**钉住修复前的假绿行为**。修复后这些断言
  必须随之翻转（本文件与代码修复**同批合入**），故此处不写"期望未来值"。
- `TestAlphalensFailPropagation`：**修复后的目标行为**——fail_count>0 时
  `success` 必须为 False 且 `error` 非空。
- 变异验证：把推导改回硬编码 `True`，`TestAlphalensFailPropagation` 应转红
  （死因必须是"success 仍为 True"，而非 import error 等噪声）。

隔离说明
--------
沿用本目录 conftest 的 `config` 隔离；`factor_engine_engine` 由 tests/conftest.py
按路径加载为独立模块（避免与主调度器 engine.py 同名冲突），本文件直接 import。
"""

from __future__ import annotations

import os
from unittest import mock

import pandas as pd
import pytest


# ---------------------------------------------------------------------------
# 辅助：直接测 _maybe_generate_alphalens_reports 的失败传导
# ---------------------------------------------------------------------------


def _price_df() -> pd.DataFrame:
    """最小可用价格数据（含 alphalens 所需的 code/date/close 三列）。

    6 只股票：须 ≥5 绕过 alphalens 横截面守卫（<5 跳过，BUG-8 修复），
    否则本文件测的失败传导逻辑在守卫处就被短路（实测 fail_count 恒 0）。
    """
    dates = pd.bdate_range("2024-01-01", periods=60)
    codes = ["000001.SZ", "600000.SH", "000002.SZ", "600036.SH", "000651.SZ", "601318.SH"]
    rows = []
    for code in codes:
        for i, d in enumerate(dates):
            rows.append({"code": code, "date": d, "close": 10.0 + i * 0.01})
    return pd.DataFrame(rows)


def _factor_df() -> pd.DataFrame:
    """最小可用因子数据（含两个因子列；6 只股票对齐 _price_df 绕过截面守卫）。"""
    dates = pd.bdate_range("2024-01-01", periods=60)
    codes = ["000001.SZ", "600000.SH", "000002.SZ", "600036.SH", "000651.SZ", "601318.SH"]
    rows = []
    for code in codes:
        for i, d in enumerate(dates):
            rows.append({"code": code, "date": d, "f1": float(i), "f2": float(-i)})
    return pd.DataFrame(rows)


@pytest.fixture
def alphalens_env(tmp_path, monkeypatch):
    """启用 alphalens 报告，并把工作目录指向 tmp_path（避免污染真实 workspace）。"""
    monkeypatch.setenv("QUANT_ALPHALENS_REPORT", "1")
    monkeypatch.setenv("QUANT_WORK_DIR", str(tmp_path))
    yield tmp_path


# ---------------------------------------------------------------------------
# 1) Characterization：钉住修复前的行为（修复后必须翻转，与代码同批合入）
# ---------------------------------------------------------------------------


class TestFailCountPropagation:
    """修复后的行为（D-3）。

    本组原为 characterization（钉住「fail_count 被丢弃」的缺陷），
    修复与断言翻转**同批合入**（0831-24/33 纪律），现断言目标行为。
    """

    def test_alphalens_fail_count_is_returned(self, alphalens_env):
        """修复后（B2）：函数回传 (目录, 成功数, 失败数) 三元组。"""
        import factor_engine_engine as fe

        class BoomAdapter:
            @staticmethod
            def generate_for_factor(**kwargs):
                raise RuntimeError("模拟因子报告生成失败")

        with (
            mock.patch.object(fe, "AlphalensAdapter", BoomAdapter, create=True),
            mock.patch.object(fe, "_alphalens_available", lambda: True, create=True),
        ):
            out = fe._maybe_generate_alphalens_reports(
                factor_df=_factor_df(),
                price_df=_price_df(),
                factor_names=["f1", "f2"],
                task_id="probe",
            )

        assert isinstance(out, tuple) and len(out) == 3, "B2：回传 (dir, success_count, fail_count) 三元组"
        _dir, success_count, fail_count = out
        assert success_count == 0, "全部失败时成功数应为 0"
        assert fail_count == 2, "2 个因子全部失败应回传 2"

    def test_run_propagates_failures_to_success(self, alphalens_env, monkeypatch, tmp_path):
        """修复后（假绿核心断言翻转）：全因子失败 → success=False、error 非空。"""
        import factor_engine_engine as fe

        calls = {"n": 0}

        def fake_generate(factor_df, price_df, factor_names, task_id):
            calls["n"] += 1
            # (dir, success_count=0, fail_count=全部) → 全失败，应硬失败
            return (
                os.path.join(str(tmp_path), "reports", "alphalens", task_id or "default"),
                0,
                len(factor_names or []),
            )

        monkeypatch.setattr(fe, "_maybe_generate_alphalens_reports", fake_generate)

        # 构造：走本地计算路径，数据齐全（保证失败只来自 alphalens 环节）
        data_path = str(tmp_path / "cleaned_data.parquet")
        dates = pd.bdate_range("2024-01-01", periods=120)
        codes = ["000001.SZ", "600000.SH"]
        rows = []
        for code in codes:
            for i, d in enumerate(dates):
                rows.append(
                    {
                        "code": code,
                        "date": d,
                        "open": 10.0 + i * 0.01,
                        "high": 10.2 + i * 0.01,
                        "low": 9.8 + i * 0.01,
                        "close": 10.0 + i * 0.01,
                        "volume": 1_000_000 + i,
                    }
                )
        pd.DataFrame(rows).to_parquet(data_path, index=False)

        factor_dir = str(tmp_path / "factors")
        os.makedirs(factor_dir, exist_ok=True)
        monkeypatch.setattr(fe, "FACTOR_DIR", factor_dir)

        from scripts.context import Context

        ctx = Context(
            task_id="probe-fail",
            stock_pool=["000001.SZ", "600000.SH"],
            start_date="2024-01-01",
            end_date="2024-06-30",
        )
        ctx.metadata["factor_source"] = "local"
        ctx.update_artifact("DATA", data_path)

        result = fe.run(ctx)

        # 翻转后：失败必须传导，不再恒为 True
        assert result["success"] is False, "修复后：alphalens 全因子失败时 success 必须为 False"
        assert result.get("error"), "修复后：必须给出非空错误信息"
        assert calls["n"] == 1


# ---------------------------------------------------------------------------
# 2) 修复后的目标行为（当前应失败；修复落地后转绿）
# ---------------------------------------------------------------------------


class TestAlphalensFailPropagation:
    """端到端传导：失败 → success=False → 主引擎 sys.exit(3) 路径成立。

    与上一组的差别：上一组直接断言返回值结构，本组走完整 `run()`
    （含本地因子计算），验证传导链路不被中间步骤吞掉。
    """

    def test_failures_make_stage_fail(self, alphalens_env, monkeypatch, tmp_path):
        """全部 alphalens 因子失败 → success=False 且 error 非空。"""
        import factor_engine_engine as fe

        def fake_generate_all_failed(factor_df, price_df, factor_names, task_id):
            # 返回 (dir, success_count, fail_count) 三元组：全部失败
            return (os.path.join(str(tmp_path), "reports", "alphalens", "probe"), 0, len(factor_names or []))

        monkeypatch.setattr(fe, "_maybe_generate_alphalens_reports", fake_generate_all_failed)

        data_path = str(tmp_path / "cleaned_data.parquet")
        dates = pd.bdate_range("2024-01-01", periods=120)
        codes = ["000001.SZ", "600000.SH"]
        rows = []
        for code in codes:
            for i, d in enumerate(dates):
                rows.append(
                    {
                        "code": code,
                        "date": d,
                        "open": 10.0 + i * 0.01,
                        "high": 10.2 + i * 0.01,
                        "low": 9.8 + i * 0.01,
                        "close": 10.0 + i * 0.01,
                        "volume": 1_000_000 + i,
                    }
                )
        pd.DataFrame(rows).to_parquet(data_path, index=False)

        factor_dir = str(tmp_path / "factors")
        os.makedirs(factor_dir, exist_ok=True)
        monkeypatch.setattr(fe, "FACTOR_DIR", factor_dir)

        from scripts.context import Context

        ctx = Context(
            task_id="probe-fail2",
            stock_pool=["000001.SZ", "600000.SH"],
            start_date="2024-01-01",
            end_date="2024-06-30",
        )
        ctx.metadata["factor_source"] = "local"
        ctx.update_artifact("DATA", data_path)

        result = fe.run(ctx)

        assert result["success"] is False, "修复后：存在因子报告失败时 success 必须为 False"
        assert result.get("error"), "修复后：必须给出非空错误信息供主引擎记录"

    def test_all_success_keeps_stage_success(self, alphalens_env, monkeypatch, tmp_path):
        """反向边界：全部成功时仍须 success=True，不得误伤正常路径。"""
        import factor_engine_engine as fe

        def fake_generate_all_ok(factor_df, price_df, factor_names, task_id):
            # (dir, success_count=全部, fail_count=0) → 零失败
            return (
                os.path.join(str(tmp_path), "reports", "alphalens", "probe"),
                len(factor_names or []),
                0,
            )

        monkeypatch.setattr(fe, "_maybe_generate_alphalens_reports", fake_generate_all_ok)

        data_path = str(tmp_path / "cleaned_data.parquet")
        dates = pd.bdate_range("2024-01-01", periods=120)
        codes = ["000001.SZ", "600000.SH"]
        rows = []
        for code in codes:
            for i, d in enumerate(dates):
                rows.append(
                    {
                        "code": code,
                        "date": d,
                        "open": 10.0 + i * 0.01,
                        "high": 10.2 + i * 0.01,
                        "low": 9.8 + i * 0.01,
                        "close": 10.0 + i * 0.01,
                        "volume": 1_000_000 + i,
                    }
                )
        pd.DataFrame(rows).to_parquet(data_path, index=False)

        factor_dir = str(tmp_path / "factors")
        os.makedirs(factor_dir, exist_ok=True)
        monkeypatch.setattr(fe, "FACTOR_DIR", factor_dir)

        from scripts.context import Context

        ctx = Context(
            task_id="probe-ok",
            stock_pool=["000001.SZ", "600000.SH"],
            start_date="2024-01-01",
            end_date="2024-06-30",
        )
        ctx.metadata["factor_source"] = "local"
        ctx.update_artifact("DATA", data_path)

        result = fe.run(ctx)

        assert result["success"] is True, "反向边界：零失败不得误判为失败"
        assert not result.get("error"), "反向边界：零失败时不应带错误信息"

    def test_partial_failures_do_not_block_stage(self, alphalens_env, monkeypatch, tmp_path):
        """B2 降级边界：部分因子报告失败（success>0 且 fail>0）→ 降级为告警，不阻断。

        这与全失败（success=0）的硬失败形成对照，确保修复未把「部分失败」
        误升格为阻断（旧缺陷的反向误伤）。
        """
        import factor_engine_engine as fe

        def fake_generate_partial(factor_df, price_df, factor_names, task_id):
            # 成功 1 个、失败 1 个 → 部分失败
            return (os.path.join(str(tmp_path), "reports", "alphalens", "probe"), 1, 1)

        monkeypatch.setattr(fe, "_maybe_generate_alphalens_reports", fake_generate_partial)

        data_path = str(tmp_path / "cleaned_data.parquet")
        dates = pd.bdate_range("2024-01-01", periods=120)
        codes = ["000001.SZ", "600000.SH"]
        rows = []
        for code in codes:
            for i, d in enumerate(dates):
                rows.append(
                    {
                        "code": code,
                        "date": d,
                        "open": 10.0 + i * 0.01,
                        "high": 10.2 + i * 0.01,
                        "low": 9.8 + i * 0.01,
                        "close": 10.0 + i * 0.01,
                        "volume": 1_000_000 + i,
                    }
                )
        pd.DataFrame(rows).to_parquet(data_path, index=False)

        factor_dir = str(tmp_path / "factors")
        os.makedirs(factor_dir, exist_ok=True)
        monkeypatch.setattr(fe, "FACTOR_DIR", factor_dir)

        from scripts.context import Context

        ctx = Context(
            task_id="probe-partial",
            stock_pool=["000001.SZ", "600000.SH"],
            start_date="2024-01-01",
            end_date="2024-06-30",
        )
        ctx.metadata["factor_source"] = "local"
        ctx.update_artifact("DATA", data_path)

        result = fe.run(ctx)

        assert result["success"] is True, "部分失败须降级为告警，不得阻断 FACTOR 阶段"
        assert not result.get("error"), "部分失败不应产生阻断性错误信息"
        md = result.get("metadata", {})
        assert md.get("alphalens_fail_count") == 1, "失败计数须如实回传"
        assert md.get("alphalens_success_count") == 1, "成功计数须如实回传"


# ---------------------------------------------------------------------------
# 3) P1（2026-10-16）：skipped_reasons 结构化区分（用户反馈报告 §6）
#    旧行为 skipped_categories 只有类别名——下游分不清「该股真没数据」与
#    「取数链/计算挂了」，20261015 部署端空壳报告正因如此被误读。
#    三态：source_failed（依赖产物缺失）/ no_data（算完为空）/
#    compute_failed（计算异常单列，避免把因子 bug 误报成数据源故障）。
# ---------------------------------------------------------------------------


def _write_price_parquet(tmp_path) -> str:
    """本地价格数据（走 local 计算路径，避免真实数据拉取）。"""
    data_path = str(tmp_path / "cleaned_data.parquet")
    dates = pd.bdate_range("2024-01-01", periods=120)
    codes = ["000001.SZ", "600000.SH"]
    rows = []
    for code in codes:
        for i, d in enumerate(dates):
            rows.append(
                {
                    "code": code,
                    "date": d,
                    "open": 10.0 + i * 0.01,
                    "high": 10.2 + i * 0.01,
                    "low": 9.8 + i * 0.01,
                    "close": 10.0 + i * 0.01,
                    "volume": 1_000_000 + i,
                }
            )
    pd.DataFrame(rows).to_parquet(data_path, index=False)
    return data_path


def _write_financial_parquet(tmp_path, empty: bool = False) -> str:
    """财务数据（PIT 所需 disclosure_date）；empty=True 造「有产物无数据」场景。"""
    p = str(tmp_path / "financial_data.parquet")
    if empty:
        pd.DataFrame(
            columns=["code", "report_date", "disclosure_date", "roe", "debt_ratio", "pe_ttm", "pb"]
        ).to_parquet(p, index=False)
    else:
        pd.DataFrame(
            {
                "code": ["600000.SH"],
                "report_date": ["20240930"],
                "disclosure_date": ["20241030"],
                "roe": [0.0815],
                "debt_ratio": [0.92],
                "pe_ttm": [5.08],
                "pb": [0.50],
            }
        ).to_parquet(p, index=False)
    return p


def _make_ctx_with_data(tmp_path, financial_path=None):
    from scripts.context import Context

    ctx = Context(
        task_id="probe-reasons",
        stock_pool=["000001.SZ", "600000.SH"],
        start_date="2024-01-01",
        end_date="2024-06-30",
    )
    ctx.metadata["factor_source"] = "local"
    ctx.update_artifact("DATA", _write_price_parquet(tmp_path))
    if financial_path:
        ctx.update_artifact("FINANCIAL", financial_path)
    return ctx


class TestSkippedReasons:
    """P1：skipped_reasons 三态区分 + skipped_categories 向后兼容。"""

    def test_missing_dependency_marked_source_failed(self, monkeypatch, tmp_path):
        """FINANCIAL 产物缺失 → financial/valuation 记 source_failed（取数链未交付）。"""
        monkeypatch.setenv("QUANT_ALPHALENS_REPORT", "0")
        monkeypatch.setenv("QUANT_WORK_DIR", str(tmp_path))
        import factor_engine_engine as fe

        factor_dir = str(tmp_path / "factors")
        os.makedirs(factor_dir, exist_ok=True)
        monkeypatch.setattr(fe, "FACTOR_DIR", factor_dir)

        ctx = _make_ctx_with_data(tmp_path, financial_path=None)
        result = fe.run(ctx)

        md = result["metadata"]
        assert isinstance(md["skipped_categories"], list), "向后兼容：类别清单仍是 list"
        assert "financial" in md["skipped_categories"] and "valuation" in md["skipped_categories"]
        assert md["skipped_reasons"]["financial"] == "source_failed"
        assert md["skipped_reasons"]["valuation"] == "source_failed"

    def test_empty_financial_marked_no_data(self, monkeypatch, tmp_path):
        """FINANCIAL 产物存在但为空 → 算完返回空 → no_data（该股/该期真无数据）。"""
        monkeypatch.setenv("QUANT_ALPHALENS_REPORT", "0")
        monkeypatch.setenv("QUANT_WORK_DIR", str(tmp_path))
        import factor_engine_engine as fe

        factor_dir = str(tmp_path / "factors")
        os.makedirs(factor_dir, exist_ok=True)
        monkeypatch.setattr(fe, "FACTOR_DIR", factor_dir)

        ctx = _make_ctx_with_data(tmp_path, financial_path=_write_financial_parquet(tmp_path, empty=True))
        result = fe.run(ctx)

        md = result["metadata"]
        assert "financial" in md["skipped_categories"], "空表须走「算完为空」分支而非依赖缺失"
        assert md["skipped_reasons"]["financial"] == "no_data"

    def test_compute_exception_marked_compute_failed(self, monkeypatch, tmp_path):
        """估值模块 import 抛异常 → compute_failed 单列（不误报成数据源故障）。"""
        monkeypatch.setenv("QUANT_ALPHALENS_REPORT", "0")
        monkeypatch.setenv("QUANT_WORK_DIR", str(tmp_path))
        import factor_engine_engine as fe

        factor_dir = str(tmp_path / "factors")
        os.makedirs(factor_dir, exist_ok=True)
        monkeypatch.setattr(fe, "FACTOR_DIR", factor_dir)

        real_import_module = fe.importlib.import_module

        def _fake_import(name, *a, **k):
            if name == "factors.valuation_factors":
                raise RuntimeError("模拟估值模块加载故障")
            return real_import_module(name, *a, **k)

        monkeypatch.setattr(fe.importlib, "import_module", _fake_import)

        ctx = _make_ctx_with_data(tmp_path, financial_path=_write_financial_parquet(tmp_path, empty=False))
        result = fe.run(ctx)

        md = result["metadata"]
        assert "valuation" in md["skipped_categories"]
        assert md["skipped_reasons"]["valuation"] == "compute_failed"
        # 对照组：financial 依赖同在且计算成功，不得被误标
        assert md["skipped_reasons"].get("financial") in (None,), "financial 计算成功不应出现在 skipped_reasons"
        assert "financial" in md["computed_categories"]

    def test_reasons_only_for_skipped(self, monkeypatch, tmp_path):
        """skipped_reasons 与 skipped_categories 键集合一致（无多无漏）。"""
        monkeypatch.setenv("QUANT_ALPHALENS_REPORT", "0")
        monkeypatch.setenv("QUANT_WORK_DIR", str(tmp_path))
        import factor_engine_engine as fe

        factor_dir = str(tmp_path / "factors")
        os.makedirs(factor_dir, exist_ok=True)
        monkeypatch.setattr(fe, "FACTOR_DIR", factor_dir)

        ctx = _make_ctx_with_data(tmp_path, financial_path=None)
        result = fe.run(ctx)

        md = result["metadata"]
        assert set(md["skipped_reasons"]) == set(md["skipped_categories"]), "原因表与类别清单必须一一对应"
