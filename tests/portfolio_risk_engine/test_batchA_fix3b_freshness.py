"""批次A Fix3b 回归钉 · OPEN-2026-1008-07③（risk_engine 数据新鲜度 自然日→交易日龄）

核验目标：portfolio-risk-engine/scripts/optimizations/risk_engine.py check_data_freshness。
缺陷（修复前）：`(datetime.now() - latest).days` 为自然日墙钟差，节假周（含周末）整段计入
→ 数据实际仅滞后数个交易日却被判 data.staleness BLOCK（周末/长假误拦交易）。
修复后：bdate_range 交易日龄（latest..now 的 business day 数，不含两端点）；
阈值 env 化 DATA_FRESHNESS_MAX_AGE_DAYS（默认 5，单位=交易日）。

钉设计：调用真函数 check_data_freshness / RiskEngine.data_freshness_check，
monkeypatch 模块级 datetime 冻结 now，构造确定性日期组合：
  1) 承重：周五数据 + 下周五 now → 交易日龄 5 ≤ 5 不拦（旧自然日算法=7 → 误拦）
  2) 阳性：4 周前数据 → 交易日龄 20 > 5 必拦（防"恒放行"，与用例1构成双向）
  3) env：DATA_FRESHNESS_MAX_AGE_DAYS=30 放行 20 日龄；非法值回退默认 5
  4) 构造链：RiskEngine() 默认 None → env 流通（生产路径 L506/522）
变异承重：①交易日龄回退自然日 .days → 用例1/4 转红；
②env 解析删除（恒默认 5）→ 用例3/4 转红。
"""

from __future__ import annotations

import os
import sys
import importlib.util as ilu
from datetime import datetime
from unittest import mock

import pandas as pd


ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PORTFOLIO_DIR = os.path.join(ROOT, "skills", "portfolio-risk-engine")
RISK_ENGINE_PATH = os.path.join(PORTFOLIO_DIR, "scripts", "optimizations", "risk_engine.py")


def _load_risk_engine_module():
    """显式加载 optimizations/risk_engine.py 为独立模块（复用本目录既有加载模式）。"""
    for key in list(sys.modules.keys()):
        if key == "scripts" or key.startswith("scripts."):
            sys.modules.pop(key, None)
    scripts_dir = os.path.join(PORTFOLIO_DIR, "scripts")
    init_py = os.path.join(scripts_dir, "__init__.py")
    spec = ilu.spec_from_file_location("scripts", init_py, submodule_search_locations=[scripts_dir])
    pkg = ilu.module_from_spec(spec)
    sys.modules["scripts"] = pkg
    spec.loader.exec_module(pkg)
    for _m in (
        "talib",
        "pandas_ta",
        "sklearn",
        "sklearn.linear_model",
        "sklearn.ensemble",
        "sklearn.model_selection",
    ):
        if _m not in sys.modules:
            sys.modules[_m] = mock.MagicMock()
    spec = ilu.spec_from_file_location("risk_engine_opt", RISK_ENGINE_PATH)
    mod = ilu.module_from_spec(spec)
    sys.modules["risk_engine_opt"] = mod
    spec.loader.exec_module(mod)
    return mod


class _FrozenDatetime(datetime):
    """冻结被测模块内 datetime.now() 的子类（2024-01-12 周五 15:00）。"""

    @classmethod
    def now(cls, tz=None):
        return datetime(2024, 1, 12, 15, 0)


def test_freshness_weekend_not_blocked(monkeypatch):
    """周五数据+下周五 now：交易日龄 5 ≤ 5 不拦（自然日算法=7 会误拦）。变异承重①。"""
    mod = _load_risk_engine_module()
    monkeypatch.setattr(mod, "datetime", _FrozenDatetime)
    df = pd.DataFrame({"date": [pd.Timestamp("2024-01-05")], "close": [10.0]})
    decisions = mod.check_data_freshness(df)
    rules = [d.rule for d in decisions]
    assert "data.staleness" not in rules, f"周末跨周不应误拦, 实际: {[(d.rule, d.detail) for d in decisions]}"
    assert "data.passed" in rules, f"应含 data.passed, 实际: {rules}"


def test_freshness_stale_blocked():
    """4 周前数据（真实时钟下交易日龄远超 5）必须被拦——防"恒放行"阳性对照。"""
    mod = _load_risk_engine_module()
    df = pd.DataFrame({"date": [pd.Timestamp("2023-12-15")], "close": [10.0]})
    decisions = mod.check_data_freshness(df, max_age_days=5)
    rules = [d.rule for d in decisions]
    assert "data.staleness" in rules, f"陈旧数据必须被拦, 实际: {rules}"


def test_freshness_env_override(monkeypatch):
    """env DATA_FRESHNESS_MAX_AGE_DAYS：30 放行 20 日龄；非法值回退默认 5。变异承重②。"""
    mod = _load_risk_engine_module()
    monkeypatch.setattr(mod, "datetime", _FrozenDatetime)  # 冻结 now=2024-01-12 → 2023-12-15 数据交易日龄=20
    df = pd.DataFrame({"date": [pd.Timestamp("2023-12-15")], "close": [10.0]})
    assert "data.staleness" in [d.rule for d in mod.check_data_freshness(df)], "默认 5 应拦 20 日龄"
    monkeypatch.setenv("DATA_FRESHNESS_MAX_AGE_DAYS", "30")
    assert "data.staleness" not in [d.rule for d in mod.check_data_freshness(df)], "env=30 应放行"
    monkeypatch.setenv("DATA_FRESHNESS_MAX_AGE_DAYS", "abc")
    assert "data.staleness" in [d.rule for d in mod.check_data_freshness(df)], "非法 env 应回退默认 5"


def test_freshness_engine_default_flows_env(monkeypatch):
    """RiskEngine() 默认 None → env 流通（生产路径）；env=0 时 5 交易日龄被拦。变异承重①②。"""
    mod = _load_risk_engine_module()
    monkeypatch.setattr(mod, "datetime", _FrozenDatetime)
    monkeypatch.setenv("DATA_FRESHNESS_MAX_AGE_DAYS", "0")
    engine = mod.RiskEngine()
    df = pd.DataFrame({"date": [pd.Timestamp("2024-01-05")], "close": [10.0]})
    report = engine.data_freshness_check(df)
    rules = [d.rule for d in report.decisions]
    assert "data.staleness" in rules, f"env=0 时 5 交易日龄必须被拦（验证 env 经 RiskEngine 默认链生效）, 实际: {rules}"
