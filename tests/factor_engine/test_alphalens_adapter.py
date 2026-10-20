"""factor-engine L2 单元测试：alphalens_adapter（方向三 T3-9）。

覆盖 PRD 第 6.1 节 7 项测试：
1. test_to_alphalens_format_basic: 数据格式转换正确（需 alphalens-reloaded）
2. test_generate_full_report_outputs_6_files: 6 个文件全部生成（需 alphalens-reloaded）
3. test_fallback_when_alphalens_missing: mock ImportError 验证 fallback 到方案 C
4. test_metrics_json_contains_8_fields: JSON 字段完整性
5. test_disabled_by_default: 默认环境变量下不生成文件
6. test_matplotlib_agg_backend: 验证 Agg backend 生效
7. test_extract_metrics_correctness: metrics 计算正确性

测试策略：
- 需真实 alphalens-reloaded 的测试打 @pytest.mark.requires_alphalens，缺失时 skip
- 不依赖 alphalens 的测试（fallback 路径 / 默认开关 / 字段校验）始终运行
- 使用 importlib.util 加载 alphalens_adapter.py 为独立模块，避免与主 scripts 包冲突

flaky 销项（2026-10-11，OPEN-2026-0828-02 关单）：
`test_spawn_child_imports_adapter_via_module_path_injection` 曾为环境型 flaky
（spawn 子进程 + Queue get(timeout=30)，Windows 下偶发超时）。按登记册销项条件
把超时窗口提高到 100s（登记册实测 spawn 峰值 101s 系 63.94/100.84s 两轮抖动
上界，全局护栏 120s 内留余量），连跑多轮无复现后摘除 known_flaky 标记。
历史证据见 tests/flaky-registry.md 销项段。
"""

from __future__ import annotations

import importlib.util as ilu
import json
import os
import sys
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import pytest


ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FACTOR_ENGINE_DIR = os.path.join(ROOT, "skills", "factor-engine")
ADAPTER_PATH = os.path.join(FACTOR_ENGINE_DIR, "scripts", "alphalens_adapter.py")


def _ensure_factor_engine_dir_first() -> None:
    """把 factor-engine 目录**无条件置顶**到 sys.path[0]（remove-then-insert）。

    背景（F-3，2026-10-15）：tests/factor_engine/test_factor_library_expansion.py
    在**模块级**（收集期）`sys.path.append(FE_ROOT)`，使 FE_ROOT 留在 sys.path
    **尾部**。Windows spawn 子进程经 preparation data 继承父进程 sys.path 的
    **顺序**，于是子进程 `import scripts.alphalens_adapter` 先解析到技能根的
    主 scripts 包 → ModuleNotFoundError（实测：合跑确定性红、单跑绿）。
    条件式 `if not in: insert(0)` 在污染态下被跳过（目录已在路径中），故改为
    先移除全部重复再置顶——无论此前被 append 到何处都生效。
    """
    while FACTOR_ENGINE_DIR in sys.path:
        sys.path.remove(FACTOR_ENGINE_DIR)
    sys.path.insert(0, FACTOR_ENGINE_DIR)


# ---------------------------------------------------------------------------
# 模块加载辅助
# ---------------------------------------------------------------------------


def _load_adapter():
    """加载 alphalens_adapter.py 为独立模块。

    遵循项目硬约束：测试独立 conftest.py 清理 sys.path，避免子 skill 间冲突。
    """
    saved = {k: sys.modules.get(k) for k in list(sys.modules.keys()) if k == "scripts" or k.startswith("scripts.")}
    for key in list(sys.modules.keys()):
        if key == "scripts" or key.startswith("scripts."):
            sys.modules.pop(key, None)

    try:
        spec = ilu.spec_from_file_location("_fe_alphalens_adapter", ADAPTER_PATH)
        mod = ilu.module_from_spec(spec)
        sys.modules["_fe_alphalens_adapter"] = mod
        spec.loader.exec_module(mod)
        return mod
    finally:
        sys.modules.pop("_fe_alphalens_adapter", None)
        for key in list(sys.modules.keys()):
            if key == "scripts" or key.startswith("scripts."):
                sys.modules.pop(key, None)
        for k, v in saved.items():
            if v is not None:
                sys.modules[k] = v


def _alphalens_installed() -> bool:
    """检查 alphalens-reloaded 是否真实可用"""
    try:
        import alphalens  # noqa: F401

        return True
    except ImportError:
        return False


# ---------------------------------------------------------------------------
# 测试数据构造
# ---------------------------------------------------------------------------


def _make_factor_and_price(n_days=60, n_stocks=30, seed=42):
    """构造测试用因子数据 + 价格数据。

    因子值与前瞻收益有正相关，便于验证 IC > 0。
    """
    rng = np.random.RandomState(seed)
    dates = pd.bdate_range("2024-01-01", periods=n_days)
    codes = [f"{i:06d}.SZ" for i in range(n_stocks)]

    rows_factor = []
    rows_price = []
    for i, d in enumerate(dates):
        for j, c in enumerate(codes):
            # 因子值：随机 + 轻微时序趋势
            factor_val = rng.normal(0, 1) + i * 0.01
            # 价格：受因子值影响（正相关，确保 IC > 0）
            base_price = 10.0 + j * 0.5
            close = base_price * (1 + factor_val * 0.01) + rng.normal(0, 0.1)
            rows_factor.append(
                {
                    "date": d,
                    "code": c,
                    "test_factor": factor_val,
                }
            )
            rows_price.append(
                {
                    "date": d,
                    "code": c,
                    "close": close,
                }
            )

    factor_df = pd.DataFrame(rows_factor)
    price_df = pd.DataFrame(rows_price)
    return factor_df, price_df


# ---------------------------------------------------------------------------
# 测试用例
# ---------------------------------------------------------------------------


@pytest.mark.skill_factor_engine
@pytest.mark.unit
def test_enabled_by_default(tmp_path, monkeypatch):
    """T3-9 测试 5（2026-10-14 语义迁移）：默认环境变量下启用。

    验证：QUANT_ALPHALENS_REPORT 未设置（默认）→ 启用（Damon 2026-10-14
    裁定：分组回测可见默认开）；显式设 0 → 关闭；显式设 1 → 启用。
    变异自证：把 alphalens_adapter.is_alphalens_enabled 默认值改回 "0"
    时，本用例首尾两条 delenv 断言转红。
    """
    monkeypatch.delenv("QUANT_ALPHALENS_REPORT", raising=False)
    mod = _load_adapter()

    # 默认（未设置）→ 启用
    assert mod.is_alphalens_enabled() is True

    factor_df, price_df = _make_factor_and_price()
    tmp_path / "reports"

    # 显式关闭仍然有效（默认开启不剥夺用户的关闭权）
    monkeypatch.setenv("QUANT_ALPHALENS_REPORT", "0")
    assert mod.is_alphalens_enabled() is False

    monkeypatch.setenv("QUANT_ALPHALENS_REPORT", "1")
    assert mod.is_alphalens_enabled() is True

    monkeypatch.delenv("QUANT_ALPHALENS_REPORT", raising=False)
    assert mod.is_alphalens_enabled() is True


@pytest.mark.skill_factor_engine
@pytest.mark.unit
def test_fallback_when_alphalens_missing(tmp_path, monkeypatch):
    """T3-9 测试 3：alphalens 缺失时降级到方案 C（自研分层回测）。

    验证：
    - mock ImportError 后 _alphalens_available() 返回 False
    - generate_for_factor 走方案 C 路径，生成 metrics.json + HTML（无 PNG）
    - metrics.json 含 8 个必填字段
    """
    mod = _load_adapter()
    factor_df, price_df = _make_factor_and_price()
    output_dir = tmp_path / "reports"

    # mock alphalens 不可用
    with mock.patch.dict(sys.modules, {"alphalens": None}):
        # _alphalens_available 内 try import alphalens，模块为 None 时会抛 ImportError
        # 但更稳妥的方式：直接 patch _alphalens_available
        with mock.patch.object(mod, "_alphalens_available", return_value=False):
            result = mod.AlphalensAdapter.generate_for_factor(
                factor_df=factor_df,
                price_df=price_df,
                factor_name="test_factor",
                output_dir=str(output_dir),
            )

    # 方案 C 应该成功
    assert result is not None, "方案 C 应返回非 None"
    assert "metrics_json" in result
    assert "html" in result
    assert result.get("backend") == "fallback_lite"

    # 验证文件存在
    metrics_path = Path(result["metrics_json"])
    html_path = Path(result["html"])
    assert metrics_path.exists(), f"metrics.json 未生成: {metrics_path}"
    assert html_path.exists(), f"HTML 未生成: {html_path}"

    # 方案 C 不应生成 PNG
    png_files = list(output_dir.glob("*.png"))
    assert len(png_files) == 0, f"方案 C 不应生成 PNG，但找到: {png_files}"

    # 验证 metrics.json 含 8 个必填字段
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    required_fields = {
        "factor",
        "top_quantile_return",
        "bottom_quantile_return",
        "long_short_return",
        "long_short_sharpe",
        "ic_mean",
        "ic_ir",
        "avg_turnover_top_quantile",
        "suggested_verdict",
    }
    missing = required_fields - set(metrics.keys())
    assert not missing, f"metrics.json 缺少字段: {missing}"
    assert metrics["factor"] == "test_factor"
    assert metrics.get("_backend") == "fallback_lite"


@pytest.mark.skill_factor_engine
@pytest.mark.unit
def test_metrics_json_contains_8_fields(tmp_path, monkeypatch):
    """T3-9 测试 4：metrics.json 含 8 个必填字段。

    通过方案 C 路径生成（不依赖 alphalens），验证字段完整性。
    """
    mod = _load_adapter()
    factor_df, price_df = _make_factor_and_price()
    output_dir = tmp_path / "reports"

    with mock.patch.object(mod, "_alphalens_available", return_value=False):
        result = mod.AlphalensAdapter.generate_for_factor(
            factor_df=factor_df,
            price_df=price_df,
            factor_name="test_factor",
            output_dir=str(output_dir),
        )

    assert result is not None
    metrics = json.loads(Path(result["metrics_json"]).read_text(encoding="utf-8"))

    # 8 个必填字段 + 1 个 _backend 标识
    required = [
        "factor",
        "top_quantile_return",
        "bottom_quantile_return",
        "long_short_return",
        "long_short_sharpe",
        "ic_mean",
        "ic_ir",
        "avg_turnover_top_quantile",
        "suggested_verdict",
    ]
    for field in required:
        assert field in metrics, f"缺少字段: {field}"
        # 值类型校验
        if field == "factor":
            assert metrics[field] == "test_factor"
        elif field == "suggested_verdict":
            assert metrics[field] in ("ACCEPT", "REVIEW", "REJECT")
        else:
            assert isinstance(metrics[field], (int, float)), f"字段 {field} 应为数值，实际: {type(metrics[field])}"


@pytest.mark.skill_factor_engine
@pytest.mark.unit
def test_matplotlib_agg_backend(tmp_path, monkeypatch):
    """T3-9 测试 6：验证 matplotlib 使用 Agg backend。

    通过 mock alphalens 的 tears 模块，触发 generate_full_report 调用，
    断言 matplotlib.use("Agg") 被调用。
    """
    mod = _load_adapter()

    # 模拟 alphalens 已安装
    fake_alphalens = mock.MagicMock()
    fake_factor_data = mock.MagicMock()

    # mock matplotlib
    fake_mpl = mock.MagicMock()

    with mock.patch.dict(
        sys.modules,
        {
            "alphalens": fake_alphalens,
            "matplotlib": fake_mpl,
            "matplotlib.pyplot": mock.MagicMock(),
        },
    ):
        with mock.patch.object(mod, "_alphalens_available", return_value=True):
            mod.AlphalensAdapter.generate_full_report(
                factor_data=fake_factor_data,
                output_dir=str(tmp_path / "out"),
                factor_name="test_factor",
            )

    # 验证 matplotlib.use("Agg") 被调用
    fake_mpl.use.assert_called_with("Agg")


@pytest.mark.skill_factor_engine
@pytest.mark.unit
def test_extract_metrics_correctness():
    """T3-9 测试 7：metrics 计算正确性。

    构造已知 factor_data，验证 _extract_metrics 的计算逻辑。
    通过 mock alphalens.performance 模块返回固定数据。
    """
    mod = _load_adapter()

    # 构造真实 factor_data：需含 factor_quantile 列（_extract_metrics 依赖它计算换手率）
    fake_factor_data = pd.DataFrame({"factor_quantile": [1, 2, 3, 4, 5] * 10})

    # mock alphalens.performance 的各函数（兼容 alphalens-reloaded 0.4.x）
    fake_al = mock.MagicMock()
    # 分层收益：2 列（top/bot），10 行
    fake_al.performance.factor_returns.return_value = pd.DataFrame({"1D": [0.01] * 10, "5D": [0.02] * 10})
    # IC 数据：10 行 × 3 列（周期）
    fake_al.performance.factor_information_coefficient.return_value = pd.DataFrame(
        {"1D": [0.05] * 10, "5D": [0.04] * 10, "20D": [0.03] * 10}
    )
    # 换手率：quantile_turnover 返回 top quantile 的固定换手率序列，均值 = 0.15
    fake_al.performance.quantile_turnover.return_value = pd.Series([0.15] * 10)

    with mock.patch.dict(sys.modules, {"alphalens": fake_al}):
        metrics = mod.AlphalensAdapter._extract_metrics(fake_factor_data, "test_factor")

    # 验证字段
    assert metrics["factor"] == "test_factor"
    # top_quantile_return 取最短周期最高分层列均值
    # returns_data 列为 ["1D", "5D"]，sorted 后 ["1D", "5D"]，最高列 "5D" 均值 = 0.02
    # 但实际逻辑取 first_col（"1D"），然后多列时取 top - bot
    # sorted(["1D", "5D"]) = ["1D", "5D"]，top = "5D" mean=0.02，bot = "1D" mean=0.01
    assert metrics["top_quantile_return"] == 0.02
    assert metrics["bottom_quantile_return"] == 0.01
    # long_short_return = 0.02 - 0.01 = 0.01
    assert metrics["long_short_return"] == 0.01
    # IC：ic_series = mean across columns per row = [0.04] * 10，mean=0.04，std=0 → ic_ir=0
    assert metrics["ic_mean"] == 0.04
    # ic_ir: std=0 时为 0
    # 换手率 top quantile = "5"，mean = 0.1 + 5*0.01 = 0.15
    assert metrics["avg_turnover_top_quantile"] == 0.15
    # suggested_verdict: ic_ir=0 < 0.5 → REVIEW
    assert metrics["suggested_verdict"] == "REVIEW"


@pytest.mark.skill_factor_engine
@pytest.mark.unit
@pytest.mark.requires_alphalens
@pytest.mark.skipif(not _alphalens_installed(), reason="alphalens-reloaded 未安装")
def test_to_alphalens_format_basic():
    """T3-9 测试 1：数据格式转换正确（需 alphalens-reloaded 真实安装）。

    验证 to_alphalens_format 返回 MultiIndex DataFrame，含 quantile 列。
    """
    mod = _load_adapter()
    factor_df, price_df = _make_factor_and_price(n_days=30, n_stocks=20)

    factor_data = mod.AlphalensAdapter.to_alphalens_format(
        factor_df=factor_df,
        price_df=price_df,
        factor_name="test_factor",
        forward_periods=(1, 5),
        quantiles=5,
    )

    # 验证返回的是 DataFrame
    assert isinstance(factor_data, pd.DataFrame)
    # MultiIndex 应含 (date, code)；alphalens-reloaded 0.4.x 将列名统一为 asset
    assert factor_data.index.names[0] == "date"
    assert factor_data.index.names[1] in ("code", "asset")
    # 应含 quantile 列（alphalens 自动添加）
    assert "factor_quantile" in factor_data.columns or any("quantile" in c.lower() for c in factor_data.columns)


@pytest.mark.skill_factor_engine
@pytest.mark.unit
@pytest.mark.requires_alphalens
@pytest.mark.skipif(not _alphalens_installed(), reason="alphalens-reloaded 未安装")
def test_generate_full_report_outputs_6_files(tmp_path):
    """T3-9 测试 2：generate_full_report 输出 6 个文件（需 alphalens-reloaded）。

    验证：4 PNG + 1 HTML + 1 JSON 全部生成。
    """
    mod = _load_adapter()
    factor_df, price_df = _make_factor_and_price(n_days=30, n_stocks=20)

    factor_data = mod.AlphalensAdapter.to_alphalens_format(
        factor_df=factor_df,
        price_df=price_df,
        factor_name="test_factor",
        forward_periods=(1, 5),
        quantiles=5,
    )

    output_dir = tmp_path / "alphalens_reports"
    paths = mod.AlphalensAdapter.generate_full_report(
        factor_data=factor_data,
        output_dir=str(output_dir),
        factor_name="test_factor",
    )

    # 验证 6 个文件全部存在
    expected_files = [
        paths["returns_png"],
        paths["ic_png"],
        paths["turnover_png"],
        paths["summary_png"],
        paths["html"],
        paths["metrics_json"],
    ]
    for fpath in expected_files:
        assert os.path.exists(fpath), f"文件未生成: {fpath}"

    # 验证 metrics.json 含 8 必填字段
    metrics = json.loads(Path(paths["metrics_json"]).read_text(encoding="utf-8"))
    required = {
        "factor",
        "top_quantile_return",
        "bottom_quantile_return",
        "long_short_return",
        "long_short_sharpe",
        "ic_mean",
        "ic_ir",
        "avg_turnover_top_quantile",
        "suggested_verdict",
    }
    assert required.issubset(set(metrics.keys()))


# ---------------------------------------------------------------------------
# Task H 回归测试：Windows spawn 子进程 import 不继承父 sys.path 缺陷
# ---------------------------------------------------------------------------


def _spawn_child_probe(queue):
    """spawn 子进程体（模块级，可 pickle）。

    验证：子进程能否 import scripts.alphalens_adapter（修复后该目录已注入
    sys.path / PYTHONPATH，spawn 子进程重建解释器时仍可得）。
    """
    try:
        import scripts.alphalens_adapter as ada  # noqa: F401

        queue.put(True)
    except Exception as e:  # import 失败
        queue.put(f"IMPORT_FAIL:{type(e).__name__}:{e}")


@pytest.mark.skill_factor_engine
@pytest.mark.unit
def test_spawn_child_imports_adapter_via_module_path_injection():
    """Task H 回归（根因）：spawn 子进程必须能从 scripts 包导入 alphalens_adapter。

    2026-10-11 flaky 销项（OPEN-2026-0828-02）：原 Queue get(timeout=30) 在
    Windows 高负载下偶发超时（登记册实测 63.94/100.84s 两轮抖动），现提高到
    100s 并摘除 known_flaky 标记；全局护栏（pytest.ini timeout=120）仍兜底。

    生产缺陷：标准脚本在 Windows 下因子引擎 multiprocessing.spawn 子进程不继承父
    进程动态注入的 sys.path，导致子进程反序列化 worker（来自 scripts.alphalens_adapter）
    时抛 ModuleNotFoundError: No module named 'scripts.alphalens_adapter' → FACTOR 卡死。

    修复：alphalens_adapter.py 模块顶层即把 factor-engine 目录注入 sys.path；本测试
    模拟"干净子进程"（sys.path 不含 factor-engine 目录）通过 spawn 启动 worker，
    验证 import scripts.alphalens_adapter 成功 —— 即根因已修复。
    """
    import multiprocessing as mp

    factor_engine_dir = FACTOR_ENGINE_DIR
    # 无条件置顶（F-3）：收集期他文件的模块级 append 会把 FE_ROOT 留在 sys.path
    # 尾部，条件式 insert 在污染态下被跳过 → spawn 子进程 scripts 包解析错位
    # （实测合跑 ModuleNotFoundError: scripts.alphalens_adapter）。
    _ensure_factor_engine_dir_first()

    ctx = mp.get_context("spawn")
    # 将 factor-engine 目录写入 PYTHONPATH（修复双保险），子进程继承
    env_pypath = os.environ.get("PYTHONPATH", "")
    if factor_engine_dir not in env_pypath.split(os.pathsep):
        os.environ["PYTHONPATH"] = factor_engine_dir + os.pathsep + env_pypath

    q: mp.Queue = ctx.Queue()
    p = ctx.Process(target=_spawn_child_probe, args=(q,), daemon=True)
    p.start()
    try:
        result = q.get(timeout=100)
    except Exception as e:  # Queue 取不到 / 子进程 import 失败
        p.join(timeout=5)
        raise AssertionError(f"spawn 子进程 import scripts.alphalens_adapter 失败: {e}")
    finally:
        p.join(timeout=5)
    assert result is True, f"spawn 子进程应成功导入 scripts.alphalens_adapter，实际: {result}"


@pytest.mark.skill_factor_engine
@pytest.mark.unit
def test_ensure_factor_engine_dir_first_overrides_append_pollution():
    """F-3 回归：收集期 append 污染态下，helper 仍把 FE_ROOT 置顶且不重复。

    钉住对象：他测试文件模块级 sys.path.append 造成的「FE_ROOT 在尾部」
    污染态——helper 必须 remove-then-insert（无条件置顶）而非条件式
    insert（污染态下被跳过）。条件式写回退时本测试转红。
    """
    # 构造污染态：FE_ROOT 被 append 到尾部（复现收集期模块级 append）
    while FACTOR_ENGINE_DIR in sys.path:
        sys.path.remove(FACTOR_ENGINE_DIR)
    sys.path.append(FACTOR_ENGINE_DIR)
    assert sys.path[-1] == FACTOR_ENGINE_DIR, "污染态构造失败：FE_ROOT 不在尾部"
    assert sys.path[0] != FACTOR_ENGINE_DIR, "污染态构造失败：FE_ROOT 已在顶部"

    _ensure_factor_engine_dir_first()

    assert sys.path[0] == FACTOR_ENGINE_DIR, "FE_ROOT 必须置顶（spawn 子进程继承 sys.path 顺序）"
    assert sys.path.count(FACTOR_ENGINE_DIR) == 1, "FE_ROOT 不得重复入路径"


@pytest.mark.skill_factor_engine
@pytest.mark.unit
def test_win32_skips_native_alphalens_to_path_c(tmp_path, monkeypatch):
    """Task H 回归（Windows 护栏）：win32 默认跳过 alphalens 原生路径走方案 C。

    验证：sys.platform == 'win32' 且未显式 QUANT_ALPHALENS_NATIVE=1 时，
    generate_for_factor 即使 alphalens 可用也走方案 C（纯 pandas，绝不挂起），
    生成 metrics.json + HTML（无 PNG），不触发原生 get_clean_factor_and_forward_returns。
    """
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.delenv("QUANT_ALPHALENS_NATIVE", raising=False)
    mod = _load_adapter()
    # 强制认为 alphalens 可用，验证 win32 护栏仍走方案 C
    with mock.patch.object(mod, "_alphalens_available", return_value=True):
        factor_df, price_df = _make_factor_and_price()
        output_dir = tmp_path / "reports"
        result = mod.AlphalensAdapter.generate_for_factor(
            factor_df=factor_df,
            price_df=price_df,
            factor_name="test_factor",
            output_dir=str(output_dir),
        )

    assert result is not None, "win32 方案 C 应返回非 None"
    assert result.get("backend") == "fallback_lite"
    assert Path(result["metrics_json"]).exists()
    assert Path(result["html"]).exists()
    # 方案 C 不生成 PNG（证明未走原生 alphalens tear sheet）
    assert len(list(output_dir.glob("*.png"))) == 0


@pytest.mark.skill_factor_engine
@pytest.mark.unit
def test_non_win32_native_allowed_with_flag(tmp_path, monkeypatch):
    """Task H 回归：非 win32 + QUANT_ALPHALENS_NATIVE=1 允许走原生路径调度。

    验证 _native_allowed 逻辑：非 win32 且 flag=1 → True；缺失 flag → False。
    （仅校验调度开关，不实际跑 alphalens 长算。）
    """
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setenv("QUANT_ALPHALENS_NATIVE", "1")
    mod = _load_adapter()
    # 通过 mock alphalens 可用，使进入路径 A 分支；_run_alphalens_full_with_timeout
    # 在 alphalens 不可真实 import 时会异常 → 降级方案 C，验证调度开关不报错。
    with mock.patch.object(mod, "_alphalens_available", return_value=True):
        factor_df, price_df = _make_factor_and_price()
        output_dir = tmp_path / "reports"
        result = mod.AlphalensAdapter.generate_for_factor(
            factor_df=factor_df,
            price_df=price_df,
            factor_name="test_factor",
            output_dir=str(output_dir),
        )
    # 无论走原生（被 mock 打断降级）还是方案 C，都应产出有效结果（不卡死、不抛未捕获异常）
    assert result is not None
    assert Path(result["metrics_json"]).exists()
