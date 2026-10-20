"""B 方案（真 MA20 规则层）端到端验收测试 —— V-1 ~ V-5 判据。

**存在意义：防「又变成一个标签」。**

历史教训（[实测] 2026-08-28）：
    报告标题写着 MA20，实际跑的是 LightGBM 多因子选股——因为标签来自
    `scheduler_config.json` 静态字符串，**从未与执行逻辑绑定**。
    回测引擎两条既有分支只写 `{0,1}`，而卖出判定要求 `sig < 0`
    （`native_adapter._split_signals`）→ `sell_codes` 恒空 → 策略退化为
    「买入并持有」（run4 实测：484 交易日，买入 4 天 / **卖出 0 天**）。

验收判据（design §12.2，五条**全部**必须满足）：
    V-1  rules/ 目录存在且含可 import 的 ma_cross 实现
    V-2  ctx.strategy_name 在引擎中真实被消费（分派分支存在且生效）
    V-3  信号取值域**含 -1**（三态，非 {0,1}）
    V-4  **真的产生了卖出**（卖出笔数 > 0）—— 与过去所有「标签工程」的分界线
    V-5  与参考实现 run_true_ma20.py（-21.10%）偏差 **< 1 个百分点**

V-5 阈值的设计意图（design §12.4）：
    1pp 阈值要求实现**必须与参考实现用同一套成本参数**
    （引擎默认：佣金 0.00025 / 印花税 0.001 / 滑点 0.001 /
    过户费 0.00002 / 最低佣金 5 元）。若实现方偷用另一套参数，
    仅成本差异即可造成 2~2.55pp 偏差（13 号缺陷实测）→ V-5 失败。
    **这是把上一个事故的教训直接编码进验收标准。**

为何用真实数据而非合成数据：
    V-5 需要与参考实现（-21.10%）对照，必须用同一份真实行情
    （002594.SZ，2025-05-09~2026-08-28，321 行）。合成数据无法对照。
    数据文件缺失时测试**跳过**而非伪造（避免用假数据给出假 PASS）。

变异测试（design §12.5）：本文件另含三条变异验证，证明「不改会失败」——
    防测试空转（Turing 在分位复验中发现的同类盲区）。

纪律：仅模拟，绝不下单，不构成投资建议。
"""

from __future__ import annotations

import importlib.util as ilu
import os
import sys
import tempfile

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BACKTEST_DIR = os.path.join(ROOT, "skills", "backtest-engine")
BACKTEST_SCRIPTS = os.path.join(BACKTEST_DIR, "scripts")

# 参考实现的真实行情（与 run_true_ma20.py 同一份，MD5 一致）
_REF_DATA_CANDIDATES = (
    os.path.join(
        os.path.expanduser("~"),
        ".workbuddy",
        "skills",
        "jingni-trader",
        "workspace",
        "archives",
        "20260828_170806",
        "step_1_DATA",
        "artifacts",
        "cleaned_data.parquet",
    ),
    os.path.join(
        os.path.expanduser("~"),
        ".workbuddy",
        "skills",
        "jingni-trader",
        "workspace",
        "archives",
        "20260828_162005",
        "step_1_DATA",
        "artifacts",
        "cleaned_data.parquet",
    ),
)

# 参考实现实测值（run_true_ma20.py 实跑输出，2026-08-29 复现）
REF_TOTAL_RETURN = -0.2110  # -21.10%
REF_N_BUY = 17
REF_N_SELL = 16
V5_TOLERANCE = 0.01  # 1 个百分点（design §12.4）


def _ensure_scripts_package():
    """**强制**把 `scripts` 注册为 backtest-engine 的子包。

    为何必须强制（[实测] 踩坑记录）：
        本仓库存在多个 `scripts` 目录（主引擎 scripts/ 与各子引擎
        skills/*/scripts/）。若 `sys.modules["scripts"]` 已被解析为主引擎包，
        则 `from scripts.config import QUANT_SIGNAL_HI_PCT` 会去主引擎
        config.py 找该常量 → ImportError（主 config 无此常量）。
        仅在「不存在时注册」是不够的，必须在已存在时**整体替换**。

    与 test_run_contract.py 同一思路（它也先 pop 再注册）。
    """
    for key in [k for k in sys.modules if k == "scripts" or k.startswith("scripts.")]:
        sys.modules.pop(key, None)
    spec = ilu.spec_from_file_location(
        "scripts",
        os.path.join(BACKTEST_SCRIPTS, "__init__.py"),
        submodule_search_locations=[BACKTEST_SCRIPTS],
    )
    pkg = ilu.module_from_spec(spec)
    sys.modules["scripts"] = pkg
    spec.loader.exec_module(pkg)
    return pkg


def _load_engine(tag: str = "bt"):
    """按文件路径加载 backtest-engine 的 engine.py。"""
    _ensure_scripts_package()
    sys.path.insert(0, BACKTEST_SCRIPTS)
    sys.path.insert(0, BACKTEST_DIR)
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    spec = ilu.spec_from_file_location(f"_rule_ma_engine_{tag}", os.path.join(BACKTEST_DIR, "engine.py"))
    mod = ilu.module_from_spec(spec)
    sys.modules[f"_rule_ma_engine_{tag}"] = mod
    spec.loader.exec_module(mod)
    return mod


def _load_ma_cross(tag: str = "mc"):
    """按文件路径加载 rules/ma_cross.py。"""
    _ensure_scripts_package()
    sys.path.insert(0, BACKTEST_SCRIPTS)
    spec = ilu.spec_from_file_location(f"_rm_ma_cross_{tag}", os.path.join(BACKTEST_SCRIPTS, "rules", "ma_cross.py"))
    mod = ilu.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _native_adapter():
    """加载 NativeAdapter（供端到端直接跑回测拿 trades）。"""
    import importlib

    _ensure_scripts_package()
    return importlib.import_module("scripts.adapters.native_adapter").NativeAdapter


def _run_adapter(data, signals):
    """用**引擎默认成本参数**跑一次回测，返回 (trades_df, final_nav)。

    参数硬编码而非读 config：V-5 的语义就是「与参考实现同参数」，
    若从 config 读，则 config 被误改时测试仍通过 —— 失去鉴别力。
    """
    Adapter = _native_adapter()
    out = Adapter().run_backtest(
        data=data,
        signals=signals,
        init_capital=1_000_000.0,
        benchmark="000300.SH",
        commission_rate=0.00025,
        stamp_tax_rate=0.001,
        t_plus_1=True,
        price_limit=True,
        slippage=0.001,
        transfer_fee_rate=2e-05,
        min_commission=5.0,
    )
    return out["trades"], float(out["equity_curve"]["equity"].iloc[-1])


def _ref_data_path():
    for p in _REF_DATA_CANDIDATES:
        if os.path.isfile(p):
            return p
    return None


@pytest.fixture(scope="module")
def ref_data():
    """真实行情数据；缺失则跳过（不伪造，避免假 PASS）。"""
    p = _ref_data_path()
    if p is None:
        pytest.skip("参考行情数据不可用（G 树 archive 缺失），跳过 V-5 对照")
    import pandas as pd

    df = pd.read_parquet(p)
    df["date"] = pd.to_datetime(df["date"])
    return df.sort_values(["code", "date"]).reset_index(drop=True)


class _Ctx:
    """最小 Context 替身（与 test_run_contract.py 同思路）。"""

    def __init__(self, artifacts, metadata=None, strategy_name=""):
        self._a = artifacts
        self.metadata = metadata if metadata is not None else {"BACKTEST": {}}
        self.strategy_name = strategy_name
        self.strategy_params = {}
        self.task_id = "rule_ma_test"

    def get_artifact(self, k):
        return self._a.get(k)


# ============================================================================
# V-1 · 规则层存在且可用
# ============================================================================


def test_v1_rules_package_exists():
    """V-1：rules/ 包必须存在且 ma_cross 可 import。"""
    rules_dir = os.path.join(BACKTEST_SCRIPTS, "rules")
    assert os.path.isdir(rules_dir), "rules/ 目录不存在（B 落地前基线：不存在）"
    assert os.path.isfile(os.path.join(rules_dir, "__init__.py"))
    assert os.path.isfile(os.path.join(rules_dir, "ma_cross.py"))


def test_v1_ma_cross_importable_and_symbol():
    """V-1：ma_cross 必须暴露 generate_signals 与默认窗口常量。"""
    mod = _load_ma_cross("v1")
    assert callable(mod.generate_signals), "缺 generate_signals"
    assert mod.DEFAULT_FAST_WINDOW == 20, "默认窗口应为 20"


def test_v1_generate_signals_emits_tri_state(ref_data):
    """V-1：规则层输出必须是三态信号（含 -1），而非 {0,1}。"""
    mod = _load_ma_cross("v1b")
    sig = mod.generate_signals(ref_data, fast_window=20)
    assert set(sig.columns) >= {"code", "date", "signal"}
    assert -1 in set(sig["signal"].unique()), "信号取值域不含 -1（规则层退化）"


# ============================================================================
# V-2 · strategy_name 真实被消费
# ============================================================================


def test_v2_strategy_name_consumed_in_engine():
    """V-2：engine.py 必须真实消费 strategy_name（历史基线：零命中）。"""
    src = open(os.path.join(BACKTEST_DIR, "engine.py"), encoding="utf-8").read()
    assert "resolve_strategy_name" in src, "缺策略解析函数"
    # 分派分支：必须在信号生成前引用解析结果
    assert "_strategy == STRATEGY_RULE_MA" in src, "缺 rule_ma 分派分支"


def test_v2_default_is_rule_ma():
    """V-2/R-1：未指定策略时默认走 rule_ma（而非失真的 factor_ml）。"""
    eng = _load_engine("v2")
    ctx = _Ctx({})
    assert eng.DEFAULT_STRATEGY == "rule_ma"
    assert eng.resolve_strategy_name(ctx) == "rule_ma", "默认策略应为 rule_ma"


def test_v2_factor_ml_requires_explicit_opt_in():
    """V-2/R-2：factor_ml 必须显式指定才生效。"""
    eng = _load_engine("v2b")
    ctx = _Ctx({}, metadata={"BACKTEST": {"strategy_name": "factor_ml"}})
    assert eng.resolve_strategy_name(ctx) == "factor_ml"


def test_v2_alias_normalization():
    """V-2：「MA20」「均线」等自然语言必须归一到 rule_ma。"""
    eng = _load_engine("v2c")
    for alias in ("MA20", "ma20", "ma_cross", "均线", "rule_ma"):
        ctx = _Ctx({}, metadata={"BACKTEST": {"strategy_name": alias}})
        assert eng.resolve_strategy_name(ctx) == "rule_ma", f"别名 {alias} 未归一"


# ============================================================================
# V-3 / V-4 / V-5 · 端到端（真实数据）
# ============================================================================


def _run_rule_ma(eng, ref_data, workdir, monkeypatch):
    """跑一次 rule_ma 端到端，返回 (signals, trades_df, final_nav)。

    env 隔离走 monkeypatch（F17，OPEN-2026-0831-18）：自动还原，不再手写
    save/finally——隔离维度是工作目录（每 task 一个 QUANT_WORK_DIR）。
    """
    dp = os.path.join(workdir, "cleaned_data.parquet")
    ref_data.to_parquet(dp, index=False)
    monkeypatch.setenv("QUANT_WORK_DIR", workdir)
    ctx = _Ctx({"DATA": dp})
    res = eng.run(ctx)
    assert res.get("success"), f"rule_ma 执行失败: {res.get('error')}"
    sig = eng._build_rule_ma_signals(ref_data, ctx)
    trades, nav = _run_adapter(ref_data, sig)
    return sig, trades, nav


def test_v3_signals_contain_negative_one(ref_data, monkeypatch):
    """V-3：端到端信号取值域必须含 -1（三态，非 {0,1}）。"""
    eng = _load_engine("v3")
    with tempfile.TemporaryDirectory() as wd:
        sig, _trades, _nav = _run_rule_ma(eng, ref_data, wd, monkeypatch)
    vals = set(sig["signal"].unique().tolist())
    assert -1 in vals, f"信号取值域不含 -1，实际 {sorted(vals)}"


def test_v4_actually_produces_sells(ref_data, monkeypatch):
    """V-4：**真的产生卖出** —— 与过去所有「标签工程」的分界线。

    历史基线：run4 实测买入 4 天 / 卖出 0 天（OPEN-2026-0828-09）。
    """
    eng = _load_engine("v4")
    with tempfile.TemporaryDirectory() as wd:
        _sig, trades, _nav = _run_rule_ma(eng, ref_data, wd, monkeypatch)
    n_sell = int((trades["action"] == "sell").sum())
    n_buy = int((trades["action"] == "buy").sum())
    assert n_sell > 0, "卖出笔数为 0 —— B 未真正解决只买不卖（退化成标签工程）"
    assert n_buy > 0, "买入笔数为 0"
    # 与参考实现同一量级（允许 ±2 笔的实现差异，但不允许量级错误）
    assert abs(n_sell - REF_N_SELL) <= 2, f"卖出笔数 {n_sell} 与参考 {REF_N_SELL} 差异过大"


def test_v5_matches_reference_within_1pp(ref_data, monkeypatch):
    """V-5：与参考实现 -21.10% 偏差 < 1pp（倒逼成本参数对齐引擎默认）。

    若实现偷用另一套成本参数，仅成本差异即为 2~2.55pp（13 号实测）
    → 本测试失败。这是有意为之。
    """
    eng = _load_engine("v5")
    with tempfile.TemporaryDirectory() as wd:
        _sig, _trades, nav = _run_rule_ma(eng, ref_data, wd, monkeypatch)
    actual = nav / 1_000_000.0 - 1.0
    dev = abs(actual - REF_TOTAL_RETURN)
    assert dev < V5_TOLERANCE, (
        f"与参考实现偏差 {dev * 100:.4f}pp 超过 {V5_TOLERANCE * 100:.0f}pp 阈值；"
        f"实际 {actual * 100:.4f}% vs 参考 {REF_TOTAL_RETURN * 100:.2f}%。"
        f"常见成因：成本参数未对齐引擎默认（佣金0.00025/印花税0.001/滑点0.001/"
        f"过户费0.00002/最低佣金5元）或仓位预算非 0.95"
    )


def test_run_declares_rule_ma_self_disclosure(ref_data, tmp_path, monkeypatch):
    """分支自声明：rule_ma 执行后 ctx.metadata 必须声明 actual=rule_ma。

    F17（OPEN-2026-0831-18）：env 走 monkeypatch 自动还原、产物落 tmp_path
    （原实现写固定名全局临时文件 + 手写 finally 还原）。
    """
    eng = _load_engine("decl")
    dp = str(tmp_path / "_rm_decl_data.parquet")
    ref_data.to_parquet(dp, index=False)
    monkeypatch.setenv("QUANT_WORK_DIR", str(tmp_path / "work"))
    ctx = _Ctx({"DATA": dp})
    assert eng.run(ctx).get("success")
    bt = ctx.metadata.get("BACKTEST", {})
    assert bt.get("strategy_actual") == "rule_ma", f"自声明缺失/错误: {bt}"
    assert bt.get("data_provenance") == "engine_output"


# ============================================================================
# 变异测试（design §12.5）—— 证明「不改会失败」，防测试空转
# ============================================================================


def test_mutation_fast_window_change_breaks_v5(ref_data):
    """变异：MA 窗口 20 → 60，结果必须显著不同（否则 V-5 空转）。"""
    mod = _load_ma_cross("mut1")
    _tr60, nav60 = _run_adapter(ref_data, mod.generate_signals(ref_data, fast_window=60))
    _tr20, nav20 = _run_adapter(ref_data, mod.generate_signals(ref_data, fast_window=20))
    assert abs(nav60 - nav20) > 1.0, "窗口 20→60 后收益未变化，V-5 判据空转！"


def test_mutation_no_negative_signal_kills_sells(ref_data):
    """变异：去掉 -1 写入（模拟退化回 {0,1}），卖出必须为 0。

    这证明 V-4 真的在检测「有没有卖出」，而非恒真。
    """
    mod = _load_ma_cross("mut2")
    sig = mod.generate_signals(ref_data, fast_window=20)
    mutated = sig.copy()
    mutated.loc[mutated["signal"] < 0, "signal"] = 0  # 变异：消灭 -1
    trades, _nav = _run_adapter(ref_data, mutated)
    n_sell = int((trades["action"] == "sell").sum())
    assert n_sell == 0, "消灭 -1 后仍有卖出 —— V-4 判据空转！"


def test_mutation_wrong_cost_params_break_v5(ref_data):
    """变异：改用 13 号缺陷那套参数，结果必须显著不同（证明 V-5 有鉴别力）。"""
    import importlib

    mod = _load_ma_cross("mut3")
    sig = mod.generate_signals(ref_data, fast_window=20)
    _ensure_scripts_package()
    Adapter = importlib.import_module("scripts.adapters.native_adapter").NativeAdapter

    # 13 号缺陷中重建脚本的参数：佣金0.0003 / 印花税0.0005 / 滑点0.0002
    out_wrong = Adapter().run_backtest(
        data=ref_data,
        signals=sig,
        init_capital=1_000_000.0,
        benchmark="000300.SH",
        commission_rate=0.0003,
        stamp_tax_rate=0.0005,
        t_plus_1=True,
        price_limit=True,
        slippage=0.0002,
        transfer_fee_rate=2e-05,
        min_commission=5.0,
    )
    wrong = float(out_wrong["equity_curve"]["equity"].iloc[-1]) / 1_000_000.0 - 1.0
    _tr, ok_nav = _run_adapter(ref_data, sig)
    ok = ok_nav / 1_000_000.0 - 1.0
    assert abs(wrong - ok) > 0.005, (
        f"换用另一套成本参数后收益几乎不变（差 {abs(wrong - ok) * 100:.4f}pp），V-5 无法鉴别成本口径 —— 判据空转！"
    )
