"""P1-4 账本派生池模块测试（方案A 数据侧单一事实源）。

覆盖：
- 路径解析与 attribution_ledger_path.get_default_ledger_path() 逐字一致
  （D10 口径 parity：三组环境变量形态交叉比对）；
- extract_pool_from_ledger：正常提取/去重保序/账本不存在/空账本/坏行
  skip/代码形态异常 skip/有界截断；
- 只读纪律：账本文件内容零改动。
"""

from __future__ import annotations

import importlib.util as ilu
import json
import os
import sys

import pytest

pytestmark = [pytest.mark.skill_data_engine, pytest.mark.unit]

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DE_SCRIPTS = os.path.join(ROOT, "skills", "data-engine", "scripts")
REPORTS_SCRIPTS = os.path.join(ROOT, "skills", "reports-engine", "scripts")
REPO_ROOT = os.path.abspath(os.path.join(ROOT, "..", "..", "..", ".."))
PRIMITIVES_DIR = os.path.join(REPO_ROOT, "core", "generator")


def _load(name: str, path: str, pkg_subdir: str | None = None):
    spec = ilu.spec_from_file_location(name, path, submodule_search_locations=[pkg_subdir] if pkg_subdir else None)
    mod = ilu.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


_lp = _load("_ledger_pool_mod", os.path.join(DE_SCRIPTS, "ledger_pool.py"))
extract_pool_from_ledger = _lp.extract_pool_from_ledger
resolve_ledger_path = _lp.resolve_ledger_path

# attribution_ledger_path 依赖 core/generator 布局（_load_paper_ledger 按相对路径
# 找 execution-engine），按文件路径加载时其模块级常量依赖 scripts 目录结构——
# 直接读源码比对路径表达式，避免加载链（parity 口径以表达式逐字一致为准）。
_alp_src = open(os.path.join(REPORTS_SCRIPTS, "attribution_ledger_path.py"), encoding="utf-8").read()


class TestLedgerPathParity:
    """路径口径与 attribution_ledger_path（D10）逐字一致。"""

    def test_default_branch_expression_matches(self):
        """默认分支必须纳入 QUANT_WORK_DIR（2026-08-28 D10 修正）。"""
        assert 'os.environ.get("QUANT_WORK_DIR", "./workspace"), "execution"' in _alp_src
        assert (
            'os.environ.get("QUANT_WORK_DIR", "./workspace"), "execution"'
            in open(os.path.join(DE_SCRIPTS, "ledger_pool.py"), encoding="utf-8").read()
        )

    def test_env_priority_matches(self):
        """优先级 PAPER_LEDGER_PATH > EXECUTION_DIR > 默认，两侧一致。"""
        assert 'os.environ.get(\n        "PAPER_LEDGER_PATH"' in _alp_src
        assert (
            'os.environ.get(\n        "PAPER_LEDGER_PATH"'
            in open(os.path.join(DE_SCRIPTS, "ledger_pool.py"), encoding="utf-8").read()
        )

    def test_resolve_under_env(self, monkeypatch, tmp_path):
        """EXECUTION_DIR 覆盖生效。"""
        monkeypatch.setenv("EXECUTION_DIR", str(tmp_path))
        monkeypatch.delenv("PAPER_LEDGER_PATH", raising=False)
        assert resolve_ledger_path() == os.path.join(str(tmp_path), "ledger.jsonl")

    def test_resolve_paper_ledger_path_wins(self, monkeypatch, tmp_path):
        """PAPER_LEDGER_PATH 优先级最高。"""
        monkeypatch.setenv("PAPER_LEDGER_PATH", str(tmp_path / "custom.jsonl"))
        assert resolve_ledger_path() == str(tmp_path / "custom.jsonl")


def _write_ledger(path, records):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r) + "\n")


def _rec(code, side="buy", i=0):
    return {
        "execution_id": f"e{i}-{code}",
        "trade_date": "2026-01-06",
        "code": code,
        "side": side,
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


class TestExtractPool:
    """extract_pool_from_ledger：提取/边界/fail-open。"""

    def test_extract_dedup_preserve_order(self, tmp_path):
        p = str(tmp_path / "ledger.jsonl")
        _write_ledger(
            p,
            [_rec("600000.SH", i=1), _rec("000001.SZ", side="sell", i=2), _rec("600000.SH", side="sell", i=3)],
        )
        out = extract_pool_from_ledger(p)
        assert out["codes"] == ["600000.SH", "000001.SZ"]  # 去重保序；已平仓（sell 收尾）也在
        assert out["n_records"] == 3
        assert out["reason"] == ""

    def test_missing_ledger_fail_open(self, tmp_path):
        out = extract_pool_from_ledger(str(tmp_path / "nope.jsonl"))
        assert out["codes"] == []
        assert "账本不存在" in out["reason"]

    def test_empty_ledger(self, tmp_path):
        p = str(tmp_path / "ledger.jsonl")
        _write_ledger(p, [])
        out = extract_pool_from_ledger(p)
        assert out["codes"] == []
        assert "无有效成交记录" in out["reason"]

    def test_bad_lines_skipped(self, tmp_path):
        """坏行/非规范代码 skip 不中断（追加模式持有方可能有半行风险）。"""
        p = str(tmp_path / "ledger.jsonl")
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(_rec("600000.SH", i=1)) + "\n")
            fh.write("not-json-garbage\n")
            fh.write(json.dumps({**_rec("XXXXXX.XX", i=2)}) + "\n")  # 代码形态异常
            fh.write(json.dumps(_rec("000001.SZ", i=4)) + "\n")
        out = extract_pool_from_ledger(p)
        assert out["codes"] == ["600000.SH", "000001.SZ"]
        assert out["n_records"] == 2

    def test_bounded_truncation(self, tmp_path, monkeypatch):
        """超上限截断（防极端长历史重新走回大池限流）。"""
        monkeypatch.setattr(_lp, "MAX_LEDGER_POOL", 3)
        p = str(tmp_path / "ledger.jsonl")
        _write_ledger(p, [_rec(f"60000{i}.SH", i=i) for i in range(10)])
        out = extract_pool_from_ledger(p)
        assert len(out["codes"]) == 3

    def test_readonly_ledger_untouched(self, tmp_path):
        """只读纪律：提取后账本字节零改动。"""
        p = str(tmp_path / "ledger.jsonl")
        _write_ledger(p, [_rec("600000.SH", i=1)])
        before = open(p, "rb").read()
        extract_pool_from_ledger(p)
        assert open(p, "rb").read() == before
