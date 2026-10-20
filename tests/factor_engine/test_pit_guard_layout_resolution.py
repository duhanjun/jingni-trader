"""pit_guard 布局解析与 PIT 降级护栏（2026-10-16，20261015 部署端空壳报告修复）。

背景（20261015 部署端实测，5 场景系统性复现）
---------------------------------------------
workbuddy 部署端把源侧 ``skills/X/scripts/pit.py`` 拍平为 ``X/scripts__pit.py``，
而 ``factor-engine/scripts/pit_guard.py`` 的 ``_resolve_pit_path()`` 此前只探测
嵌套路径 → 部署端必 ``FileNotFoundError`` → financial/valuation 因子类别
整体被上游类别级 try/except 跳过 → 基本面报告「估值分析/财务健康」
渲染「暂无数据」空壳（Damon 测试现场 ws_jt result_1~5 全部命中）。

覆盖
----
1. 拍平布局（部署端形态）：factor-engine/scripts__pit_guard.py 平级
   data-engine/scripts__pit.py 可解析（修复前必 FileNotFoundError）
2. 嵌套布局（源侧形态）：skills/{factor-engine,data-engine}/scripts/ 可解析
   （防修复把源侧改坏）
3. 阴性对照：两布局皆无 pit.py → FileNotFoundError（判据活着，
   防「解析器恒成功」假绿）
4. 降级护栏：pit_guard 抛 FileNotFoundError 时 financial_factors.compute /
   valuation_factors.compute 降级为「跳过 PIT 继续计算」而非上抛
   （修复前只捕 ImportError，FileNotFoundError 直接炸掉整个类别）
5. 变异承重说明：若把 except 分支回退为仅 ImportError，用例 4 必红
   （死因=FileNotFoundError 上抛，而非 import error 噪声）；
   若删掉拍平候选，用例 1 必红；若删掉嵌套候选，用例 2 必红。

隔离说明
--------
- 布局解析用例把真实源文件拷入 tmp_path 组装两种布局，用独立 spec 名加载，
  不污染 sys.modules。
- 因子降级用例需 ``scripts.pit_guard`` 解析到 factor-engine/scripts/，
  故显式清理 ``scripts.*`` 模块缓存并把 FE_ROOT 置于 sys.path 首位
  （沿用本目录 conftest 对 config 污染的同款隔离思路，作用域收敛到本文件）。
- 所有布局用例 monkeypatch 删除 QUANT_WORK_DIR，防止环境变量兜底分支
  意外解析到本仓真实源侧 pit.py（实测路径存在，会让阴性对照假红/假绿）。
"""

from __future__ import annotations

import importlib.util
import logging
import os
import shutil
import sys

import pandas as pd
import pytest

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
JT_ROOT = os.path.normpath(os.path.join(_THIS_DIR, "..", ".."))
FE_ROOT = os.path.join(JT_ROOT, "skills", "factor-engine")
PIT_GUARD_SRC = os.path.join(FE_ROOT, "scripts", "pit_guard.py")
PIT_SRC = os.path.join(JT_ROOT, "skills", "data-engine", "scripts", "pit.py")

_DEGRADED_WARN = "PIT 守卫不可用"


# ---------------------------------------------------------------------------
# 辅助
# ---------------------------------------------------------------------------


def _load_pit_guard_from(path: str, spec_name: str):
    """从指定文件加载 pit_guard 为独立模块实例（globals 全新，无跨用例缓存）。"""
    spec = importlib.util.spec_from_file_location(spec_name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def no_quant_work_dir(monkeypatch):
    """删除 QUANT_WORK_DIR：布局用例只允许走候选路径循环，不许走 env 兜底。"""
    monkeypatch.delenv("QUANT_WORK_DIR", raising=False)
    return monkeypatch


@pytest.fixture
def factor_scripts_isolated():
    """把 FE_ROOT 置于 sys.path 首位并清理 scripts.* 缓存，结束后还原。

    保证 financial_factors.compute 内的 ``from scripts.pit_guard import ...``
    解析到 factor-engine/scripts/pit_guard.py，而不是同会话其他测试
    （如 reports-engine）缓存的同名包。
    """
    saved_scripts = {k: v for k, v in sys.modules.items() if k == "scripts" or k.startswith("scripts.")}
    for k in saved_scripts:
        sys.modules.pop(k, None)
    saved_path = list(sys.path)
    if FE_ROOT in sys.path:
        sys.path.remove(FE_ROOT)
    sys.path.insert(0, FE_ROOT)
    yield
    # 还原：弹出本文件引入的 scripts.*，恢复被清掉的缓存与 sys.path
    for k in [k for k in sys.modules if k == "scripts" or k.startswith("scripts.")]:
        sys.modules.pop(k, None)
    sys.modules.update(saved_scripts)
    sys.path[:] = saved_path


def _write_financial_parquet(tmp_path) -> str:
    """最小财务数据：估值/财务映射字段 + PIT 所需 disclosure_date。"""
    df = pd.DataFrame(
        {
            "code": ["600000.SH"],
            "report_date": ["20250930"],
            "disclosure_date": ["20251028"],
            "roe": [0.0815],
            "debt_ratio": [0.92],
            "pe_ttm": [5.08],
            "pb": [0.50],
        }
    )
    p = os.path.join(str(tmp_path), "financial_data.parquet")
    df.to_parquet(p)
    return p


def _price_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "code": ["600000.SH", "600000.SH"],
            "date": pd.to_datetime(["2026-10-14", "2026-10-15"]),
            "close": [10.0, 10.1],
        }
    )


class _CtxStub:
    """duck-typed Context：只用 get_artifact（financial_factors 实际消费面）。"""

    def __init__(self, artifacts: dict):
        self._artifacts = artifacts

    def get_artifact(self, name):
        return self._artifacts.get(name)


# ---------------------------------------------------------------------------
# 1) 布局解析
# ---------------------------------------------------------------------------


class TestPitPathResolution:
    def test_flattened_layout_resolves(self, tmp_path, no_quant_work_dir):
        """部署端拍平布局：factor-engine/scripts__pit_guard.py ↔ data-engine/scripts__pit.py。"""
        fe_dir = tmp_path / "factor-engine"
        de_dir = tmp_path / "data-engine"
        fe_dir.mkdir()
        de_dir.mkdir()
        shutil.copy(PIT_GUARD_SRC, fe_dir / "scripts__pit_guard.py")
        shutil.copy(PIT_SRC, de_dir / "scripts__pit.py")

        mod = _load_pit_guard_from(str(fe_dir / "scripts__pit_guard.py"), "_pit_guard_flat_test")
        resolved = mod._resolve_pit_path()
        assert resolved.name == "scripts__pit.py"
        assert resolved.parent.name == "data-engine"
        assert resolved.exists()

    def test_nested_layout_resolves(self, tmp_path, no_quant_work_dir):
        """源侧嵌套布局（回归防护）：skills/{factor-engine,data-engine}/scripts/。"""
        fe_scripts = tmp_path / "skills" / "factor-engine" / "scripts"
        de_scripts = tmp_path / "skills" / "data-engine" / "scripts"
        fe_scripts.mkdir(parents=True)
        de_scripts.mkdir(parents=True)
        shutil.copy(PIT_GUARD_SRC, fe_scripts / "pit_guard.py")
        shutil.copy(PIT_SRC, de_scripts / "pit.py")

        mod = _load_pit_guard_from(str(fe_scripts / "pit_guard.py"), "_pit_guard_nested_test")
        resolved = mod._resolve_pit_path()
        assert resolved.name == "pit.py"
        assert resolved.exists()

    def test_missing_everywhere_raises(self, tmp_path, no_quant_work_dir):
        """阴性对照：两布局皆无 pit.py → FileNotFoundError（判据必须活着）。"""
        fe_scripts = tmp_path / "skills" / "factor-engine" / "scripts"
        fe_scripts.mkdir(parents=True)
        shutil.copy(PIT_GUARD_SRC, fe_scripts / "pit_guard.py")

        mod = _load_pit_guard_from(str(fe_scripts / "pit_guard.py"), "_pit_guard_missing_test")
        with pytest.raises(FileNotFoundError, match="无法定位 data-engine/scripts/pit.py"):
            mod._resolve_pit_path()

    def test_real_source_layout_still_resolves(self, no_quant_work_dir):
        """本仓真实源侧布局可解析（部署修复不破坏源侧运行）。"""
        mod = _load_pit_guard_from(PIT_GUARD_SRC, "_pit_guard_real_src_test")
        resolved = mod._resolve_pit_path()
        assert resolved.exists()
        assert resolved.name in ("pit.py", "scripts__pit.py")


# ---------------------------------------------------------------------------
# 2) 因子计算降级护栏（FileNotFoundError → 跳过 PIT 继续计算）
# ---------------------------------------------------------------------------


class TestFactorDegradeOnPitGuardUnavailable:
    @pytest.fixture(autouse=True)
    def _setup(self, factor_scripts_isolated, caplog):
        self.caplog = caplog

    def _run_compute(self, factors_module_name: str, tmp_path, price_df: pd.DataFrame):
        import factors.financial_factors as ff
        import factors.valuation_factors as vf
        import scripts.pit_guard as pg

        fin_path = _write_financial_parquet(tmp_path)
        ctx = _CtxStub({"FINANCIAL": fin_path})

        def _boom():
            raise FileNotFoundError("无法定位 data-engine/scripts/pit.py，请确认从项目根目录运行")

        pg._load_pit_module = _boom

        mod = ff if factors_module_name == "financial" else vf
        with (
            self.caplog.at_level(logging.WARNING, logger="financial_factors"),
            self.caplog.at_level(logging.WARNING, logger="valuation_factors"),
        ):
            result = mod.compute(price_df, ctx)
        return result

    def test_financial_factors_degrade_not_raise(self, tmp_path):
        """pit_guard FileNotFoundError → 财务因子降级计算（修复前整体上抛）。"""
        result = self._run_compute("financial", tmp_path, _price_df())
        assert isinstance(result, pd.DataFrame)
        assert not result.empty, "降级路径应继续算出因子，而不是返回空"
        assert "roe_ttm" in result.columns
        assert result["roe_ttm"].notna().any()
        assert _DEGRADED_WARN in self.caplog.text

    def test_valuation_factors_degrade_not_raise(self, tmp_path):
        """pit_guard FileNotFoundError → 估值因子降级计算（同款护栏）。"""
        result = self._run_compute("valuation", tmp_path, _price_df())
        assert isinstance(result, pd.DataFrame)
        assert not result.empty
        assert "pe_ttm" in result.columns
        assert result["pe_ttm"].notna().any(), "降级路径应把财务数据里的 pe_ttm 映射出来"
        assert _DEGRADED_WARN in self.caplog.text

    def test_financial_factors_raise_when_guard_raises_other_error(self, tmp_path):
        """对照：守卫抛其他异常（如 ValueError 之外的 RuntimeError）仍上抛——
        降级仅针对「守卫不可用」（ImportError/FileNotFoundError），不吞真实计算错误。
        """
        import factors.financial_factors as ff
        import scripts.pit_guard as pg

        fin_path = _write_financial_parquet(tmp_path)
        ctx = _CtxStub({"FINANCIAL": fin_path})

        def _boom():
            raise RuntimeError("非布局问题")

        pg._load_pit_module = _boom
        with pytest.raises(RuntimeError):
            ff.compute(_price_df(), ctx)
