"""alphalens 报告 simulation_only 结构化标记测试（OPEN-2026-0901-01 / P0）。

背景：
    skills/factor-engine/scripts/alphalens_adapter.py 使用**内联 HTML f-string
    模板**拼装报告，绕开了 reports-engine 的统一注入通道，是 simulation_only
    治理（OPEN-2026-0828-07）三次根治后仍未覆盖的**第四条渲染路径**。本文件锁定
    该路径的修复，覆盖全部 3 个写盘点：

        写盘点 1：完整版 metrics JSON（generate_full_report）
        写盘点 2：完整版 HTML（_generate_html_report）
        写盘点 3：fallback 方案 C 的 metrics JSON + HTML（_fallback_layered_backtest）

断言策略：
    **调用真实实现的** core/generator/primitives.verify_simulation_only() 做终审，
    不在本文件复刻判据（复刻判据 = 判据漂移时测试仍绿，本仓已多次踩坑）。

变异验证（本测试必须可被证伪）：
    把 alphalens_adapter.py 中的 _mark_report_data / _mark_report_html 调用注掉，
    下列全部产物断言必须转红。
"""

from __future__ import annotations

import importlib.util as ilu
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FACTOR_ENGINE_DIR = os.path.join(ROOT, "skills", "factor-engine")
ADAPTER_PATH = os.path.join(FACTOR_ENGINE_DIR, "scripts", "alphalens_adapter.py")
# ROOT = <repo>/core/skills/jingni-tech/jingni-trader；仓库根需再上溯 4 层
# （jingni-tech → skills → core → <repo>）
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(ROOT))))
PRIMITIVES_PATH = os.path.join(REPO_ROOT, "core", "generator", "primitives.py")


def _load_module(name: str, path: str):
    """以私有模块名加载单文件模块，避免污染顶层包名（如 scripts / config）。"""
    spec = ilu.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None, f"无法加载 {path}"
    module = ilu.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        sys.modules.pop(name, None)
    return module


@pytest.fixture(scope="module")
def verify_simulation_only():
    """真实实现的产物校验函数（单一事实源判据，不在此复刻）。

    primitives.py 属 jingni-agents 收敛仓库的 A 树（<repo>/core/...），
    trader 独立仓库无 core/ 目录：此处跳过并说明归属，而不是让用例 error。
    """
    if not os.path.isfile(PRIMITIVES_PATH):
        pytest.skip(
            f"缺 core/generator/primitives.py（门禁工程树仅存在于 jingni-agents 收敛仓库）: {PRIMITIVES_PATH}"
        )
    return _load_module("_jt_primitives_for_sim", PRIMITIVES_PATH).verify_simulation_only


@pytest.fixture(scope="module")
def adapter():
    """加载被测适配器模块。"""
    return _load_module("_fe_alphalens_adapter_sim", ADAPTER_PATH)


def _make_factor_and_price(n_days=60, n_stocks=30, seed=42):
    """构造因子 + 价格数据（与 test_alphalens_adapter.py 同口径）。"""
    rng = np.random.RandomState(seed)
    dates = pd.bdate_range("2024-01-01", periods=n_days)
    codes = [f"{i:06d}.SZ" for i in range(n_stocks)]

    rows_factor, rows_price = [], []
    for i, d in enumerate(dates):
        for j, c in enumerate(codes):
            factor_val = rng.normal(0, 1) + i * 0.01
            base_price = 10.0 + j * 0.5
            close = base_price * (1 + factor_val * 0.01) + rng.normal(0, 0.1)
            rows_factor.append({"date": d, "code": c, "test_factor": factor_val})
            rows_price.append({"date": d, "code": c, "close": close})

    return pd.DataFrame(rows_factor), pd.DataFrame(rows_price)


# ---------------------------------------------------------------------------
# 写盘点 1 + 2：完整版路径（需 alphalens-reloaded）
# ---------------------------------------------------------------------------


@pytest.mark.skill_factor_engine
@pytest.mark.unit
def test_full_report_artifacts_carry_simulation_only(tmp_path, adapter, verify_simulation_only):
    """完整版路径：metrics JSON 与 HTML 均携带 simulation_only 标记。"""
    if not adapter._alphalens_available():
        pytest.skip("alphalens-reloaded 不可用，跳过完整版路径")

    # 与既有用例同口径：forward_periods=(1, 5)。若含 20 期，n_days=60 下
    # 前瞻收益计算会丢弃 20/60=33.3% 样本，触发 alphalens MaxLossExceededError
    # （默认 max_loss=25%）——那是测试数据形态问题，与被测的标记注入无关。
    factor_df, price_df = _make_factor_and_price(n_days=30, n_stocks=20)
    factor_data = adapter.AlphalensAdapter.to_alphalens_format(
        factor_df, price_df, "test_factor", forward_periods=(1, 5)
    )
    output_dir = tmp_path / "full_reports"
    output_dir.mkdir(parents=True, exist_ok=True)

    paths = adapter.AlphalensAdapter.generate_full_report(factor_data, str(output_dir), "test_factor")

    # 写盘点 1：JSON 产物
    metrics_json = paths["metrics_json"]
    assert Path(metrics_json).exists(), f"metrics.json 未生成: {metrics_json}"
    assert json.loads(Path(metrics_json).read_text(encoding="utf-8"))["simulation_only"] is True
    assert verify_simulation_only(metrics_json) is True, "完整版 JSON 未通过 verify_simulation_only"

    # 写盘点 2：HTML 产物
    html_path = paths["html"]
    assert Path(html_path).exists(), f"HTML 未生成: {html_path}"
    html_text = Path(html_path).read_text(encoding="utf-8")
    assert '<meta name="simulation_only" content="true">' in html_text
    assert verify_simulation_only(html_path) is True, "完整版 HTML 未通过 verify_simulation_only"


# ---------------------------------------------------------------------------
# 写盘点 3：fallback 方案 C 路径（不依赖 alphalens）
# ---------------------------------------------------------------------------


@pytest.mark.skill_factor_engine
@pytest.mark.unit
def test_fallback_artifacts_carry_simulation_only(tmp_path, adapter, verify_simulation_only):
    """fallback 路径：metrics JSON 与 HTML 均携带 simulation_only 标记。"""
    from unittest import mock

    factor_df, price_df = _make_factor_and_price()
    output_dir = tmp_path / "fallback_reports"

    with mock.patch.object(adapter, "_alphalens_available", return_value=False):
        result = adapter.AlphalensAdapter.generate_for_factor(
            factor_df=factor_df,
            price_df=price_df,
            factor_name="test_factor",
            output_dir=str(output_dir),
        )

    assert result is not None and result.get("backend") == "fallback_lite"

    # 写盘点 3a：JSON 产物
    metrics_json = result["metrics_json"]
    assert json.loads(Path(metrics_json).read_text(encoding="utf-8"))["simulation_only"] is True
    assert verify_simulation_only(metrics_json) is True, "fallback JSON 未通过 verify_simulation_only"

    # 写盘点 3b：HTML 产物
    html_path = result["html"]
    html_text = Path(html_path).read_text(encoding="utf-8")
    assert '<meta name="simulation_only" content="true">' in html_text
    assert verify_simulation_only(html_path) is True, "fallback HTML 未通过 verify_simulation_only"


# ---------------------------------------------------------------------------
# 幂等性
# ---------------------------------------------------------------------------


@pytest.mark.skill_factor_engine
@pytest.mark.unit
def test_injection_is_idempotent(adapter):
    """幂等性：连续注入两次，标记只出现一次（JSON 键 / HTML meta 各 1 处）。"""
    mark = adapter._load_simulation_only_mark()

    data = {"factor": "f"}
    mark.inject_simulation_only(data)
    mark.inject_simulation_only(data)
    assert data["simulation_only"] is True
    # dict 键天然唯一，此处额外确认注入未产生重复/嵌套结构
    assert sum(1 for k in data if k == "simulation_only") == 1

    html = "<!DOCTYPE html>\n<html>\n<head>\n<title>t</title>\n</head>\n<body></body>\n</html>"
    once = mark.inject_simulation_only_meta(html)
    twice = mark.inject_simulation_only_meta(once)
    assert twice == once, "HTML 二次注入结果应与一次注入完全一致"
    assert twice.count('name="simulation_only"') == 1, "HTML 中标记应恰好出现 1 次"


# ---------------------------------------------------------------------------
# 失败语义：注入器缺失必须显式 raise，不得静默跳过
# ---------------------------------------------------------------------------


@pytest.mark.skill_factor_engine
@pytest.mark.unit
def test_missing_injector_raises_instead_of_silent_skip(adapter, monkeypatch, tmp_path):
    """注入器找不到时显式 raise RuntimeError（静默跳过 = 检查从不执行）。

    强制查找失败分支的手法：把「注入器文件名是否存在」的判定统一置为 False，
    使 env 候选 / 相对候选 / 向上搜索候选**全部**落空（否则相对候选仍会命中
    真实文件，测不到失败分支——这正是本测试第一版踩的坑）。
    """
    real_isfile = adapter.os.path.isfile
    mark_name = adapter._SIM_ONLY_MARK_FILENAME

    def _fake_isfile(path):
        # 仅对注入器文件名撒谎，其余路径保持真实语义（缩小伪造面）
        if path and os.path.basename(str(path)) == mark_name:
            return False
        return real_isfile(path)

    monkeypatch.setattr(adapter.os.path, "isfile", _fake_isfile)
    monkeypatch.setattr(adapter, "_SIM_ONLY_MARK_CACHE", None, raising=False)

    with pytest.raises(RuntimeError, match="simulation_only"):
        adapter._load_simulation_only_mark()
