"""P1-4 账本驱动 DATA 分流测试（方案C：A+B，2026-10-15 CEO 批准）。

覆盖三分支（派单要求）：
- 有账本（方案 A）：派生池写回 ctx.stock_pool + pool_source 留痕；
- 无账本（方案 B）：不发行情请求，产出显式 ledger_only 产物
  （success=True + metadata.data_skipped 声明——不得静默放行）；
- 非账本驱动（阴性对照）：空池 = 现行为不变（全市场拉数 + 告警），防过度拦截。

另覆盖 PORTFOLIO 缺失为预期路径的防误修钉（方案 §5.3）与
EXECUTION 降级契约（W3/F2 不写空账本）的关键字段。
"""

from __future__ import annotations

import importlib.util as ilu
import json
import os
import sys
from unittest import mock

import pandas as pd
import pytest

pytestmark = [pytest.mark.skill_data_engine, pytest.mark.unit]

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_ENGINE_DIR = os.path.join(ROOT, "skills", "data-engine")
DATA_ENGINE_PATH = os.path.join(DATA_ENGINE_DIR, "engine.py")
EXECUTION_ENGINE = os.path.join(ROOT, "skills", "execution-monitor-engine", "engine.py")


def _load_data_engine_module():
    """把 data-engine/engine.py 加载为独立模块（与 test_run_contract.py 同法）。"""
    saved = {k: sys.modules.get(k) for k in list(sys.modules.keys()) if k == "scripts" or k.startswith("scripts.")}
    for key in list(sys.modules.keys()):
        if key == "scripts" or key.startswith("scripts."):
            sys.modules.pop(key, None)

    scripts_dir = os.path.join(DATA_ENGINE_DIR, "scripts")
    init_py = os.path.join(scripts_dir, "__init__.py")
    spec = ilu.spec_from_file_location("scripts", init_py, submodule_search_locations=[scripts_dir])
    pkg = ilu.module_from_spec(spec)
    sys.modules["scripts"] = pkg
    spec.loader.exec_module(pkg)

    for _m in ("tushare", "baostock", "akshare", "xtquant", "talib", "pandas_ta"):
        if _m not in sys.modules:
            sys.modules[_m] = mock.MagicMock()

    try:
        spec = ilu.spec_from_file_location("data_engine_engine", DATA_ENGINE_PATH)
        mod = ilu.module_from_spec(spec)
        sys.modules["data_engine_engine"] = mod
        spec.loader.exec_module(mod)
        return mod
    finally:
        for key in list(sys.modules.keys()):
            if key == "scripts" or key.startswith("scripts."):
                sys.modules.pop(key, None)
        for k, v in saved.items():
            if v is not None:
                sys.modules[k] = v


def _make_ctx(ledger_driven=False, stock_pool=None):
    from scripts.context import Context

    ctx = Context(
        task_id="test_p14",
        stock_pool=list(stock_pool) if stock_pool is not None else [],
        start_date="2026-01-01",
        end_date="2026-02-01",
    )
    if ledger_driven:
        ctx.metadata["ledger_driven"] = True
    return ctx


def _write_ledger(path, codes):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for i, c in enumerate(codes):
            fh.write(
                json.dumps(
                    {
                        "execution_id": f"e{i}",
                        "trade_date": "2026-01-06",
                        "code": c,
                        "side": "buy",
                        "shares": 100,
                        "price": 10.0,
                        "position_after_shares": 100,
                        "cash_after": 99000.0,
                        "nav_after": 100000.0,
                        "confirmed": True,
                        "created_at": "2026-01-06T15:00:00",
                        "run_id": "",
                        "ledger_schema_version": 1,
                    }
                )
                + "\n"
            )


class TestLedgerDrivenBranchA:
    """方案 A：账本驱动 + 空池 + 有账本 → 派生池走既有拉数链路。"""

    def test_pool_derived_from_ledger(self, tmp_path, monkeypatch):
        mod = _load_data_engine_module()
        monkeypatch.setenv("QUANT_DATA_DIR", str(tmp_path))
        monkeypatch.setenv("PAPER_LEDGER_PATH", str(tmp_path / "ledger.jsonl"))
        _write_ledger(str(tmp_path / "ledger.jsonl"), ["600000.SH", "000001.SZ"])

        fetch_calls = []

        def _fake_fetch(symbols, **kw):
            fetch_calls.append(list(symbols))
            return pd.DataFrame(
                {
                    "code": ["600000.SH", "000001.SZ"] * 3,
                    "date": pd.to_datetime(["2026-01-06"] * 6),
                    "close": [10.0] * 6,
                }
            )

        eng = mock.MagicMock()
        eng._maybe_incremental.return_value = (None, False)
        eng.fetch_and_clean.side_effect = _fake_fetch
        eng.backend = "external"
        eng.is_synthetic = False
        eng.data_sources = ["external"]
        eng.save_data = lambda df, path: df.to_parquet(path, index=False)

        ctx = _make_ctx(ledger_driven=True, stock_pool=[])
        with mock.patch.object(mod, "DataEngine", return_value=eng):
            result = mod.run(ctx)

        assert ctx.stock_pool == ["600000.SH", "000001.SZ"]
        assert ctx.metadata["pool_source"] == "ledger_derived"
        assert fetch_calls and fetch_calls[0] == ["600000.SH", "000001.SZ"]  # 派生池进拉数链路
        assert result["success"] is True


class TestLedgerDrivenBranchB:
    """方案 B：账本驱动 + 空池 + 无账本 → 显式 ledger_only 产物。"""

    def test_ledger_only_skip_no_fetch(self, tmp_path, monkeypatch):
        mod = _load_data_engine_module()
        monkeypatch.setenv("QUANT_DATA_DIR", str(tmp_path))
        monkeypatch.setenv("PAPER_LEDGER_PATH", str(tmp_path / "absent.jsonl"))  # 无账本

        eng = mock.MagicMock()
        eng.fetch_and_clean.side_effect = AssertionError("方案 B 不得发起任何行情请求")

        ctx = _make_ctx(ledger_driven=True, stock_pool=[])
        with mock.patch.object(mod, "DataEngine", return_value=eng):
            result = mod.run(ctx)

        # 显式性契约：success=True 但 data_skipped 声明在位（不得静默放行）
        assert result["success"] is True
        assert result["metadata"]["data_skipped"] == "ledger_driven"
        assert (
            "无可用账本" in result["metadata"]["ledger_skip_reason"]
            or "账本不存在" in result["metadata"]["ledger_skip_reason"]
        )
        assert result["metadata"]["rows"] == 0
        assert result["metadata"]["data_source"] == "ledger_only"
        # A5 兼容：不得被主调度器合成数据阻断（is_synthetic 必须 False）
        assert result["metadata"]["is_synthetic"] is False
        # 产物落盘且为空面板（FACTOR 读到 df.empty → 报「数据为空」走 DEGRADED）
        assert os.path.isfile(result["artifact_path"])
        assert pd.read_parquet(result["artifact_path"]).empty

    def test_ledger_only_with_present_but_empty_ledger(self, tmp_path, monkeypatch):
        """账本存在但无有效记录 → 同走方案 B（原因不同）。"""
        mod = _load_data_engine_module()
        monkeypatch.setenv("QUANT_DATA_DIR", str(tmp_path))
        lp = tmp_path / "ledger.jsonl"
        lp.write_text("", encoding="utf-8")
        monkeypatch.setenv("PAPER_LEDGER_PATH", str(lp))

        eng = mock.MagicMock()
        eng.fetch_and_clean.side_effect = AssertionError("空账本同样不得发起行情请求")

        ctx = _make_ctx(ledger_driven=True, stock_pool=[])
        with mock.patch.object(mod, "DataEngine", return_value=eng):
            result = mod.run(ctx)
        assert result["metadata"]["data_skipped"] == "ledger_driven"


class TestNegativeControl:
    """阴性对照：非账本驱动空池 = 现行为不变（防过度拦截）。"""

    def test_non_ledger_empty_pool_goes_full_market(self, tmp_path, monkeypatch):
        mod = _load_data_engine_module()
        monkeypatch.setenv("QUANT_DATA_DIR", str(tmp_path))
        monkeypatch.setenv("PAPER_LEDGER_PATH", str(tmp_path / "ledger.jsonl"))
        _write_ledger(str(tmp_path / "ledger.jsonl"), ["600000.SH"])  # 有账本但非账本驱动

        eng = mock.MagicMock()
        eng._maybe_incremental.return_value = (None, False)
        eng.fetch_and_clean.return_value = pd.DataFrame(
            {"code": ["600000.SH"], "date": pd.to_datetime(["2026-01-06"]), "close": [10.0]}
        )
        eng.backend = "external"
        eng.is_synthetic = False
        eng.data_sources = ["external"]
        eng.save_data = lambda df, path: df.to_parquet(path, index=False)

        ctx = _make_ctx(ledger_driven=False, stock_pool=[])  # 空池、未打标
        with mock.patch.object(mod, "DataEngine", return_value=eng):
            result = mod.run(ctx)

        assert result["success"] is True
        assert "data_skipped" not in result["metadata"]
        assert ctx.metadata.get("pool_source") != "ledger_derived"
        # 现行为：空池原样传给 fetch_and_clean（其内部拉全市场清单）
        args, kwargs = eng.fetch_and_clean.call_args
        assert kwargs.get("symbols", args[0] if args else None) == []

    def test_non_empty_pool_untouched(self, tmp_path, monkeypatch):
        """账本驱动但池非空（用户显式指定）→ 分流不激活、池原样。"""
        mod = _load_data_engine_module()
        monkeypatch.setenv("QUANT_DATA_DIR", str(tmp_path))
        monkeypatch.setenv("PAPER_LEDGER_PATH", str(tmp_path / "ledger.jsonl"))
        _write_ledger(str(tmp_path / "ledger.jsonl"), ["600000.SH", "000001.SZ"])

        eng = mock.MagicMock()
        eng._maybe_incremental.return_value = (None, False)
        eng.fetch_and_clean.return_value = pd.DataFrame(
            {"code": ["300750.SZ"], "date": pd.to_datetime(["2026-01-06"]), "close": [10.0]}
        )
        eng.backend = "external"
        eng.is_synthetic = False
        eng.data_sources = ["external"]
        eng.save_data = lambda df, path: df.to_parquet(path, index=False)

        ctx = _make_ctx(ledger_driven=True, stock_pool=["300750.SZ"])
        with mock.patch.object(mod, "DataEngine", return_value=eng):
            mod.run(ctx)
        assert ctx.stock_pool == ["300750.SZ"]  # 用户显式池不被账本覆盖


class TestDownstreamContractsPinned:
    """下游既有契约防误修钉（方案 §5.3：PORTFOLIO 缺失在纯账本路径是预期行为）。"""

    def test_execution_degrade_contract_fields(self):
        """EXECUTION 降级分支契约字段在位：PORTFOLIO 缺失 → success=True +
        degraded=True + orders_executed=0（W3/F2 不写空账本）。改这些字段
        之前必须先改本测试——它们是纯账本路径的承重墙。"""
        src = open(EXECUTION_ENGINE, encoding="utf-8").read()
        assert '"degraded": True' in src
        assert '"orders_executed": 0' in src
        assert "不再写空账本" in src or "不写空账本" in src

    def test_master_engine_data_failure_stops_pipeline(self):
        """主调度器对 DATA 失败硬停止（方案 B 必须 success=True 的根因）。
        本钉防后人把 DATA 硬停止「放宽」后使方案 B 的显式性语义漂移。"""
        src = open(os.path.join(ROOT, "engine.py"), encoding="utf-8").read()
        assert 'if stage in ["DATA", "BACKTEST"]:' in src
        assert "关键阶段" in src

    def test_factor_empty_data_reports_error(self):
        """FACTOR 对空 DATA 产物报「数据为空」（方案 B 依赖此走 DEGRADED
        continue 而非静默通过）。"""
        src = open(os.path.join(ROOT, "skills", "factor-engine", "engine.py"), encoding="utf-8").read()
        assert "if df.empty:" in src
        assert '"数据为空"' in src
