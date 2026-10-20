"""
回测引擎主逻辑
统一接口，调度原生后端，计算绩效，生成报告
"""

import os
import sys
import json
import math
import logging
from typing import Dict, Any
from datetime import datetime

# ⚠️ 追加不置顶（OPEN-2026-1010-01）：本目录含与主调度器同名的 engine.py，置顶
# insert(0) 会让本引擎加载后的一切裸 `import engine` 命中本文件并缓存进全局共享
# 槽位 sys.modules['engine']（主调度器侧全部拿到错误模块）。追加（append-if-absent）
# 下本目录内部模块名全仓唯一（或已由 sys.modules 命中），解析不受影响。
_ENGINE_DIR = os.path.dirname(os.path.abspath(__file__))
if _ENGINE_DIR not in sys.path:
    sys.path.append(_ENGINE_DIR)
# 显式把本技能的 scripts 包登记进 sys.modules（2026-10-11，OPEN-2026-1010-01 同族收口）：
# `from scripts.config import …` 的解析优先走 sys.modules 而非 sys.path。测试加载器
# 清空 scripts* 缓存后按文件路径加载本引擎时，若仅靠追加位 sys.path 解析，会命中
# 主调度器 scripts（无本技能常量）→ ImportError（LOT_SIZE 实测）。注册后解析与
# sys.path 顺序、槽位残留彻底解耦；与主调度器 execute_stage 的
# _register_subskill_scripts 同机制，只是内置到引擎自身。
import importlib.util as _ilu

_scripts_dir = os.path.join(_ENGINE_DIR, "scripts")
_scripts_spec = _ilu.spec_from_file_location(
    "scripts", os.path.join(_scripts_dir, "__init__.py"), submodule_search_locations=[_scripts_dir]
)
_scripts_pkg = _ilu.module_from_spec(_scripts_spec)
sys.modules["scripts"] = _scripts_pkg
_scripts_spec.loader.exec_module(_scripts_pkg)

import pandas as pd
import numpy as np

from scripts.config import (
    BACKTEST_DIR,
    INIT_CAPITAL,
    COMMISSION_RATE,
    MIN_COMMISSION,
    STAMP_TAX_RATE,
    TRANSFER_FEE_RATE,
    SLIPPAGE,
    BENCHMARK,
    QUANT_SIGNAL_HI_PCT,
)

logger = logging.getLogger("backtest-engine")


def _declare_strategy(ctx, actual: str, provenance: str) -> None:
    """方案 C：在 ctx.metadata["BACKTEST"] 写入策略披露三元组（供 reports-engine 消费）。

    为何由**各信号生成分支自行调用**（design §3.2）：
      若改由上层根据 ctx.strategy_name 推断，则将来新增规则层分支
      （如 rule_ma）时，忘了更新推断逻辑就会标错——这正是 simulation_only
      三次复发（改 A 路径忘 B 路径）的同构风险。让声明与分支同处一处，
      物理上无法遗漏。

    容错：ctx 结构异常时静默跳过（不击穿回测），由门禁兜底——
      此时 strategy_actual 取 unknown，门禁 provenance_known 判 FAIL（有意为之）。

    参数:
        ctx:        Context 对象
        actual:     实际执行的策略（rule_ma / factor_ml / unknown）
        provenance: 绩效数据来源（engine_output / rebuilt_ledger / cached_artifact / unknown）
    """
    try:
        md = getattr(ctx, "metadata", None)
        if not isinstance(md, dict):
            return
        bt = md.get("BACKTEST")
        if not isinstance(bt, dict):
            bt = {}
            md["BACKTEST"] = bt
        bt["strategy_actual"] = actual
        bt["data_provenance"] = provenance
        # strategy_label 仅在尚未赋值时补空串，不覆盖上游声明的用户意图
        bt.setdefault("strategy_label", "")
    except Exception as ds_e:
        logger.warning(f"策略披露声明失败（不阻断回测）: {ds_e}")


# ── 策略分派（方案 B）────────────────────────────────────────────────
# 取值域与常量集中在此，避免字面量散落（「阈值散落」是本仓库反复出现的
# 缺陷模式，见 OPEN-2026-0828-12 修复说明）。
STRATEGY_RULE_MA = "rule_ma"
STRATEGY_FACTOR_ML = "factor_ml"
# R-1：**默认走 rule_ma**。用户未指定策略时，应给「能买卖的正确结果」，
# 而非「只买不卖的失真结果」（OPEN-2026-0828-09 未修的路径）。
DEFAULT_STRATEGY = STRATEGY_RULE_MA
# 「MA20 / 均线」等自然语言与内部枚举的映射（供 intent 解析层复用）
STRATEGY_ALIASES = {
    "rule_ma": STRATEGY_RULE_MA,
    "ma": STRATEGY_RULE_MA,
    "ma20": STRATEGY_RULE_MA,
    "ma_cross": STRATEGY_RULE_MA,
    "均线": STRATEGY_RULE_MA,
    "factor_ml": STRATEGY_FACTOR_ML,
    "factor": STRATEGY_FACTOR_ML,
    "多因子": STRATEGY_FACTOR_ML,
}


def resolve_strategy_name(ctx) -> str:
    """解析本次回测应执行的策略名（R-1 默认 rule_ma，R-2 factor_ml 须显式）。

    取值优先级：
        1. ctx.metadata["BACKTEST"]["strategy_name"]（上游显式声明）
        2. ctx.strategy_name（Context 字段，历史上从未被消费——V-2 基线）
        3. 缺省 → DEFAULT_STRATEGY（= rule_ma）

    为何默认 rule_ma 而非保持 factor_ml（design §10.3 R-1）：
        B 只新增一条路径，不修复既有路径。若默认仍是 factor_ml，则
        「用户什么都没说」时拿到的仍是只买不卖的失真结果——系统仍有
        一个默认产出失真结果的路径，不能称为可发布。

    为何 factor_ml 必须显式指定（R-2）：
        它是已交付的产品能力，不删除；但使用者须明确知道自己选了它，
        且其产物会带 R-3 已落地的失真警示。

    别名归一：允许 "MA20" / "均线" 等自然语言写法命中 rule_ma，
    降低"标签写了 MA20 却没跑 MA20"的复发概率。
    """
    name = ""
    try:
        md = getattr(ctx, "metadata", None)
        if isinstance(md, dict):
            bt = md.get("BACKTEST")
            if isinstance(bt, dict):
                name = str(bt.get("strategy_name") or "")
    except Exception:  # noqa: BLE001
        name = ""
    if not name:
        try:
            name = str(getattr(ctx, "strategy_name", "") or "")
        except Exception:  # noqa: BLE001
            name = ""
    if not name:
        return DEFAULT_STRATEGY
    key = name.strip().lower()
    return STRATEGY_ALIASES.get(key, STRATEGY_ALIASES.get(name.strip(), DEFAULT_STRATEGY))


# ── 选股判定：按截面取前 k 名（OPEN-2026-0828-12）────────────────────
# 抽成纯函数的原因（可测性 + 防漂移）：
#   FACTOR 分支与 MODEL 分支原本各写一遍同构逻辑（一处 groupby-transform、
#   一处单组 Series），注释也各复制一份。两处复制 → 改一处忘另一处即产生
#   行为漂移，这正是本仓库 simulation_only 三次复发（改 A 路径忘 B 路径）
#   的同构风险。抽出后两分支共用同一判定，且测试可直接调真实实现，
#   不再需要复刻副本（复刻版测试断言的是副本而非生产代码，属测试盲区）。


def topk_count(n: int, hi_pct: float = QUANT_SIGNAL_HI_PCT) -> int:
    """计算一个截面内应入选的标的数量 k。

    「至少 1」是硬约束：n 很小时 ceil(n*(100-hi_pct)/100) 会得 0 或负数，
    信号数归零即本缺陷的原始形态（已交付 8 份报告全零值，见
    OPEN-2026-0828-12）。hi_pct ≥ 100 时亦然。

    参数:
        n:      截面样本量（该日期的候选标的数，或模型预测总数）
        hi_pct: 高分位阈值，选中分值最高的 (100 - hi_pct)%

    返回:
        入选数量 k（n ≤ 0 时为 0，其余情况 ≥ 1）
    """
    if n <= 0:
        return 0
    return max(1, math.ceil(n * (100.0 - hi_pct) / 100.0))


def topk_mask(scores: pd.Series, hi_pct: float = QUANT_SIGNAL_HI_PCT) -> pd.Series:
    """返回布尔掩码：True 表示该行是截面内分值最高的前 k 名。

    为何用 rank(method="first") 而非百分位比较（三方案实测对照，
    用例见 tests/backtest_engine/test_signal_percentile_boundary.py）：

        | 场景                | `>` 原实现 | `>=` 百分位   | rank(pct)  | top-k  |
        |---------------------|-----------|--------------|-----------|--------|
        | 二值分布(run2 真实) | 0 ❌       | 130 ❌ 占 50% | 0 ❌       | 52 ✅  |
        | 常量分布            | 0 ❌       | 100 ❌ 全选   | 0 ❌       | 20 ✅  |
        | 全平局              | 0 ❌       | 全部 ❌ 全选  | 0 ❌       | k ✅   |
        | 均匀分布 / 正态分布 | ✅         | ✅            | 多 1 个 ❌ | ✅     |

        · `>` 严格大于分位数：分位返回值恰等于该分位处的样本值，
          处于该分位的所有样本都不满足 `>` → 整体排除（选出 0 个）
        · `>=` 分位数      ：全平局时全部选中，二值分布选中 50% 而非 20%，
          **选股比例失真**
        · rank(pct=True)   ：全平局时排名全 1.0 → 全部选中；
          二值分布时排名仅 {0.5, 1.0} → 选出 0 个（比原实现更差）

    `method="first"` 是必须的：pandas 默认 "average" 会让平局样本取平均
    排名，全平局时排名恒为 (n+1)/2 > k → **同样归零**，是同一缺陷的另一
    副面孔。仅 top-k（first + max(1, ceil)）在所有退化场景精确命中比例。

    幂等无副作用：本函数会被 pandas `groupby(...).transform()` 对首组调用
    两次（pandas 的路径探测），纯函数保证重复调用结果一致。

    参数:
        scores: 截面分值序列（FACTOR 分支为 alpha_score，MODEL 分支为模型预测值）
        hi_pct: 高分位阈值，缺省取 config.QUANT_SIGNAL_HI_PCT（支持环境变量覆盖）

    返回:
        与 scores 同索引的 bool Series，True = 入选
    """
    k = topk_count(len(scores), hi_pct)
    if k <= 0:
        return pd.Series(False, index=scores.index, dtype=bool)
    return scores.rank(method="first", ascending=False) <= k


def _build_oos_signals(ctx):
    """R2（REQ-20260923-jt-oos §1.2 ⑦）：OOS 模式下从 predictions.parquet 构造信号。

    三态语义：
      - 返回 None     ：MODEL 元数据非 scope=="oos"（legacy），调用方走原 pkl/FACTOR 路径。
      - 返回 DataFrame：仅含 OOS 窗口行的信号（code, date, signal）。
      - 抛 ValueError ：scope=="oos" 但 predictions.parquet 缺失/损坏。

    为何缺失时 fail-loud 而不回退 legacy（design §1.2 ⑦ 加粗项）：
      pkl 重预测路径对**全量 factor_df** 调 model.predict（含训练期行），
      训练期预测混入回测即前视泄漏——静默回退等于把「OOS 报告」悄悄换成
      「全期报告」，数字看似可用实则口径已变，比直接报错危险得多。
      （同本仓 fail-open 静默降级为红线教训的定性。）

    predictions.parquet 路径如何定位：
      run() 返回体的顶层 predictions_path 不经过主流程（engine.py L1271 只注册
      artifact_path、L1275 只合并 metadata 键），故 ctx 拿不到该顶层键；
      但 pkl 与 predictions.parquet 同在 MODEL_DIR（strategy-model-engine
      L706/L911 同一常量拼接），按 artifact 目录 + 固定文件名推断，缺失即报错。

    选股判定复用 topk_mask()（§1.3 ⑦，不重写）：OOS 预测与 pkl 重预测同构
    （同一模型同一截面产出，天然可比），按**全样本池**取前 k，不按日分组——
    与本文件 MODEL pkl 分支（L421-426 注释）口径一致。
    """
    md = getattr(ctx, "metadata", None)
    model_meta = md.get("MODEL") if isinstance(md, dict) else None
    if not isinstance(model_meta, dict) or str(model_meta.get("scope") or "") != "oos":
        return None

    pkl_path = ctx.get_artifact("MODEL") or ""
    pred_path = os.path.join(os.path.dirname(pkl_path), "predictions.parquet") if pkl_path else ""
    if not pred_path or not os.path.exists(pred_path):
        raise ValueError(
            "OOS 模式（MODEL.scope=oos）未找到 predictions.parquet"
            f"（期望路径: {pred_path or '<未知，MODEL artifact 为空>'}）。"
            "拒绝回退到全量 factor_df 重预测——全量预测含训练期行，混入回测即前视泄漏。"
            "请先运行 strategy-model-engine（OOS 默认开启）产出 predictions.parquet。"
        )
    try:
        pred_df = pd.read_parquet(pred_path)
    except Exception as e:
        raise ValueError(f"OOS predictions.parquet 读取失败（{pred_path}）: {e}") from e

    required = {"code", "date", "pred"}
    missing = required - set(pred_df.columns)
    if missing:
        raise ValueError(
            f"OOS predictions.parquet 缺少必需列 {sorted(missing)}（期望列 code/date/pred，"
            f"实际列 {sorted(map(str, pred_df.columns))}）"
        )
    if pred_df.empty:
        raise ValueError("OOS predictions.parquet 为空（OOS 窗口无预测行），无法回测")

    signals = pred_df[["code", "date"]].copy()
    signals["signal"] = 0
    _pred_scores = pd.Series(pred_df["pred"].values, index=signals.index)
    signals.loc[topk_mask(_pred_scores), "signal"] = 1
    # 分支自声明（方案 C，与 pkl 重预测分支同构）：策略仍是 factor_ml 模型，
    # 只是消费口径限定在 OOS 窗口；不自声明 → 门禁 provenance_known 判 FAIL（有意为之）。
    _declare_strategy(ctx, actual="factor_ml", provenance="engine_output")
    return signals


def _build_rule_ma_signals(data: pd.DataFrame, ctx) -> pd.DataFrame:
    """用 MA 均线交叉规则生成三态信号（B 方案核心链路）。

    参数:
        data: DATA 产物（行情）
        ctx:  Context（读取 strategy_params.fast_window，缺省 20）
    返回:
        DataFrame[code, date, signal]，signal ∈ {-1, 0, +1}

    为何规则层必须自带三态（design §12.2 V-3）：
        卖出判定要求 `sig < 0`（native_adapter._split_signals）。
        若规则层只输出 {0,1}，则 sell_codes 恒空 —— 等于没解决
        OPEN-2026-0828-09，B 就退化成了又一个「标签工程」。
    """
    from scripts.rules.ma_cross import DEFAULT_FAST_WINDOW, generate_signals

    fast_window = DEFAULT_FAST_WINDOW
    try:
        md = getattr(ctx, "metadata", None)
        if isinstance(md, dict):
            bt = md.get("BACKTEST")
            if isinstance(bt, dict):
                params = bt.get("strategy_params")
                if isinstance(params, dict) and params.get("fast_window"):
                    fast_window = int(params["fast_window"])
        params = getattr(ctx, "strategy_params", None)
        if isinstance(params, dict) and params.get("fast_window"):
            fast_window = int(params["fast_window"])
    except Exception as fw_e:  # noqa: BLE001
        logger.warning(f"fast_window 解析失败，回退默认 {DEFAULT_FAST_WINDOW}: {fw_e}")

    logger.info(f"策略分派: rule_ma（fast_window={fast_window}）")
    return generate_signals(data, fast_window=fast_window)


# 说明：策略回测的 HTML 绩效报告由 reports-engine 统一生成（report.html），
# 本引擎不再生成 quantstats 第三方样式的 backtest_report_*.html。


class BacktestEngine:
    """统一回测引擎"""

    def __init__(self):
        from scripts.adapters.native_adapter import NativeAdapter

        self.adapter = NativeAdapter()

    def run(
        self,
        data: pd.DataFrame,
        signals: pd.DataFrame,
        init_capital: float = INIT_CAPITAL,
        benchmark: str = BENCHMARK,
        commission_rate: float = COMMISSION_RATE,
        stamp_tax_rate: float = STAMP_TAX_RATE,
        slippage: float = SLIPPAGE,
        t_plus_1: bool = True,
        price_limit: bool = True,
    ) -> Dict[str, Any]:
        """执行回测"""
        logger.info("开始回测，后端: native")
        return self.adapter.run_backtest(
            data=data,
            signals=signals,
            init_capital=init_capital,
            benchmark=benchmark,
            commission_rate=commission_rate,
            stamp_tax_rate=stamp_tax_rate,
            t_plus_1=t_plus_1,
            price_limit=price_limit,
            slippage=slippage,
            transfer_fee_rate=TRANSFER_FEE_RATE,
            min_commission=MIN_COMMISSION,
        )


def run(ctx) -> Dict[str, Any]:
    """
    backtest-engine 的 run 函数

    参数:
        ctx: Context 对象，需包含:
            - artifacts['DATA']: 清洗后数据路径
            - artifacts['MODEL'] 或 artifacts['FACTOR']

    返回:
        {
            "success": bool,
            "artifact_path": str,
            "report_path": str,
            "metadata": {...},
            "error": str
        }
    """
    try:
        data_path = ctx.get_artifact("DATA")
        if not data_path or not os.path.exists(data_path):
            return {"success": False, "artifact_path": "", "metadata": {}, "error": "数据产物不存在"}
        data = pd.read_parquet(data_path)

        # ── 方案 B · 策略分派（V-2：ctx.strategy_name 真实被消费）──────
        # 放在信号生成**之前**：只有在这里分派，用户的「MA20」才会真正
        # 决定执行路径，而不是只影响报告标题。
        # 历史教训（[实测]）：报告标题写 MA20 实际跑 LightGBM，因为
        # 标签来自 scheduler_config.json 静态字符串，从未与执行逻辑绑定。
        #
        # 分派优先级：
        #   1. 解析出的 strategy == rule_ma（**默认**）→ 走规则层，产出三态信号
        #   2. == factor_ml（须显式指定）→ 走既有 FACTOR/MODEL 分支（行为不变）
        #
        # 为何 rule_ma 分支不依赖 MODEL/FACTOR 产物：
        #   均线规则只需行情（DATA）即可计算。若要求 FACTOR 产物存在，
        #   则上游未跑因子时 MA20 就跑不起来，违背「MA20 能真跑」的目标。
        _strategy = resolve_strategy_name(ctx)
        if _strategy == STRATEGY_RULE_MA:
            try:
                signals = _build_rule_ma_signals(data, ctx)
                if signals.empty:
                    return {
                        "success": False,
                        "artifact_path": "",
                        "metadata": {},
                        "error": "rule_ma 未能生成信号（行情数据为空或列名不匹配）",
                    }
                # 分支自声明（design §3.2）：让「新增分支」与「声明策略」
                # 在同一处完成。忘记声明 → actual=unknown → 门禁阻断。
                _declare_strategy(ctx, actual=STRATEGY_RULE_MA, provenance="engine_output")
                # 记录实际执行的策略，供报告披露标签比对
                try:
                    md = getattr(ctx, "metadata", None)
                    if isinstance(md, dict) and isinstance(md.get("BACKTEST"), dict):
                        md["BACKTEST"]["strategy_label"] = str(
                            md["BACKTEST"].get("strategy_name") or getattr(ctx, "strategy_name", "") or STRATEGY_RULE_MA
                        )
                except Exception:  # noqa: BLE001
                    pass
                logger.info(
                    f"rule_ma 信号生成完成: 行数={len(signals)}, "
                    f"买入={int((signals['signal'] > 0).sum())}, "
                    f"卖出={int((signals['signal'] < 0).sum())}"
                )
                return _run_backtest_core(ctx, data, signals)
            except Exception as rule_e:  # noqa: BLE001
                # 规则层失败**不静默回退**到 factor_ml——那会让用户以为跑的是
                # MA20 而实际跑的是别的。直接报错，由调用方决定。
                logger.error(f"rule_ma 执行失败（不回退到 factor_ml）: {rule_e}")
                return {
                    "success": False,
                    "artifact_path": "",
                    "metadata": {},
                    "error": f"rule_ma 执行失败: {rule_e}",
                }

        signal_path = ctx.get_artifact("MODEL")

        # ── R2（REQ-20260923-jt-oos ⑦）：OOS 信号优先消费 predictions.parquet ──
        # scope=="oos" ⇒ 信号仅含 OOS 窗口行，禁止落入下方 pkl 全量重预测路径
        # （全量预测含训练期行 = 前视泄漏）；产物缺失时 fail-loud 转明确 error，
        # 绝不静默回退 legacy——静默回退会让「OOS 报告」悄悄变成「全期报告」。
        try:
            _oos_signals = _build_oos_signals(ctx)
        except ValueError as _oos_e:
            logger.error(f"OOS 信号构造失败（不回退 legacy 路径）: {_oos_e}")
            return {"success": False, "artifact_path": "", "metadata": {}, "error": str(_oos_e)}
        if _oos_signals is not None:
            logger.info(
                "OOS 模式: 信号仅含 OOS 窗口行 行数=%d, 买入=%d, 日期范围=%s ~ %s",
                len(_oos_signals),
                int((_oos_signals["signal"] > 0).sum()),
                _oos_signals["date"].min(),
                _oos_signals["date"].max(),
            )
            return _run_backtest_core(ctx, data, _oos_signals, scope="oos")

        if not signal_path or not os.path.exists(signal_path):
            factor_path = ctx.get_artifact("FACTOR")
            if factor_path and os.path.exists(factor_path):
                factor_df = pd.read_parquet(factor_path)
                if "alpha_score" in factor_df.columns:
                    factor_df["rank"] = factor_df.groupby("date")["alpha_score"].rank(pct=True)
                    signals = factor_df[["code", "date"]].copy()
                    signals["signal"] = 0
                    # OPEN-2026-0828-12：选股改用「按日截面取前 k 名」。
                    # 判定语义统一由 topk_mask() 承载（三方案实测对照与
                    # 为何排除 `>` / `>=` / rank(pct) 见其 docstring），
                    # 阈值来自 config.QUANT_SIGNAL_HI_PCT（非字面量）。
                    # 按 date 分组是本分支的语义要点：逐日截面各自取前 k，
                    # 而非全样本池统一排序——跨日比较 alpha_score 无意义。
                    _topk = factor_df.groupby("date")["alpha_score"].transform(topk_mask)
                    signals.loc[_topk, "signal"] = 1
                    # 方案 C · 策略自声明（design §3.2）：
                    #   由**信号生成分支自己**声明实际执行的策略，不靠上层推断。
                    #   让「新增分支」与「声明策略」在同一处完成，物理上无法遗漏——
                    #   这正是 simulation_only 三次复发（改 A 路径忘 B 路径）的同构风险。
                    #   新增分支若不自声明，data_provenance/strategy_actual 将取 unknown
                    #   → 门禁 provenance_known 判 FAIL，有意为之（宁可阻断不可含糊）。
                    _declare_strategy(ctx, actual="factor_ml", provenance="engine_output")
                else:
                    return {"success": False, "artifact_path": "", "metadata": {}, "error": "无有效信号"}
            else:
                return {"success": False, "artifact_path": "", "metadata": {}, "error": "无信号数据"}
        else:
            if signal_path.endswith(".parquet"):
                signals = pd.read_parquet(signal_path)
            else:
                import joblib

                model = joblib.load(signal_path)
                factor_path = ctx.get_artifact("FACTOR")
                if factor_path:
                    factor_df = pd.read_parquet(factor_path)
                    # 优先使用 MODEL 阶段训练时的特征列顺序（ctx.metadata["MODEL"]["feature_cols"]）。
                    # 训练/预测特征顺序必须完全一致，否则 sklearn 等模型会因 feature_names 不匹配
                    # 抛 "The feature names should match those that were passed during fit"。
                    feature_cols = None
                    try:
                        trained_cols = ctx.metadata.get("MODEL", {}).get("feature_cols")
                        if isinstance(trained_cols, list) and trained_cols:
                            # 只取 factor_df 中实际存在的列，保持训练顺序；缺失列则回退到本地推导
                            missing = [c for c in trained_cols if c not in factor_df.columns]
                            if not missing:
                                feature_cols = trained_cols
                    except Exception:
                        feature_cols = None
                    if not feature_cols:
                        # 回退：按因子列序推导（训练时 alpha_score 置尾）
                        feature_cols = [
                            c for c in factor_df.columns if c not in ["code", "date", "industry", "alpha_score"]
                        ]
                        feature_cols = [c for c in feature_cols if not factor_df[c].isna().all()]
                        if "alpha_score" in factor_df.columns:
                            feature_cols.append("alpha_score")
                    X = factor_df[feature_cols].fillna(0)
                    preds = model.predict(X)
                    signals = factor_df[["code", "date"]].copy()
                    signals["signal"] = 0
                    # OPEN-2026-0828-12：**严格大于 + 分位数**在小样本/模型退化时
                    # 会让信号数归零。根因：np.percentile 在预测值高度集中时，
                    # 其返回值恰等于该分位处的样本值，而 `>` 是严格比较，
                    # 处于该分位的所有样本都不满足，被整体排除。
                    #   实测（run2 真实模型 model_20260828_182415.pkl）：
                    #   260 行预测仅 2 个唯一值 0.014873 / 0.037037，
                    #   80 分位 = 最大值 = 0.037037 → `>` 选出 0 个。
                    #   均匀分布 n=1000 时 `>` 与 top-k 均为 200，故缺陷只在
                    #   小样本/退化下暴露，长期被掩盖。
                    # 修复：与 FACTOR 分支共用 topk_mask()（同一判定语义，
                    # 不再各写一遍）。本分支按**全样本池**一次性取前 k，
                    # 与 FACTOR 分支的「按日期分截面」不同——模型预测值是
                    # 同一模型、同一截面产出，天然可比，无需再按日分组。
                    _pred_scores = pd.Series(preds, index=signals.index)
                    signals.loc[topk_mask(_pred_scores), "signal"] = 1
                    # 方案 C · 策略自声明（与 FACTOR 分支同构，见上方注释）：
                    #   本分支同样只写 {0,1}（无卖出信号，OPEN-2026-0828-09），
                    #   故 actual 恒为 factor_ml，且门禁会因其 degraded 状态强制警示。
                    _declare_strategy(ctx, actual="factor_ml", provenance="engine_output")
                else:
                    return {"success": False, "artifact_path": "", "metadata": {}, "error": "无法生成信号"}

        return _run_backtest_core(ctx, data, signals)

    except Exception as e:
        logger.exception("回测引擎执行失败")
        return {"success": False, "artifact_path": "", "metadata": {}, "error": str(e)}


def _run_backtest_core(ctx, data: pd.DataFrame, signals: pd.DataFrame, scope: str = "full") -> Dict[str, Any]:
    """回测执行公共段：跑引擎 → 落盘产物 → RuleJudge 评审。

    抽出来的原因（方案 B）：
        rule_ma 分支与既有 FACTOR/MODEL 分支最终都要走同一段执行逻辑。
        若各自复制一份，将来改一处忘另一处即产生行为漂移——这正是
        `simulation_only` 三次复发的同构风险。抽成单一函数后，
        **新增策略分支只需产出 signals，执行段零改动**。

    参数 scope（R2，REQ-20260923-jt-oos ⑧）：信号覆盖窗口口径，随 result_json
        顶层与 metadata 双落（backtest_result.json 可追溯 + ctx.metadata 供
        reports-engine 消费）。OOS 分支传 "oos"；rule_ma/FACTOR/pkl 重预测的
        信号覆盖全期，缺省 "full"——语义是「信号覆盖了什么窗口」，不是
        「模型训练用什么窗口」。

    参数:
        ctx:     Context 对象
        data:    DATA 产物（行情）
        signals: 信号 DataFrame[code, date, signal]
    返回:
        与 run() 同构的结果 dict
    """
    try:
        if signals.empty:
            return {"success": False, "artifact_path": "", "metadata": {}, "error": "信号为空"}

        os.makedirs(BACKTEST_DIR, exist_ok=True)
        engine = BacktestEngine()
        result = engine.run(data=data, signals=signals)

        result_json = {
            "metrics": result["metrics"],
            "backend": "native",
            # R2（REQ-20260923-jt-oos ⑧）：口径标注随产物落盘，供报告与验收追溯。
            "scope": scope,
            "timestamp": datetime.now().isoformat(),
            # ── P0-2（REQ-2026-1017 开发者反馈）：共享文件自我标注 ──────────
            # 本文件位于共享目录且为固定名，每次运行整体覆盖，只代表**最近一次**
            # 运行。反馈实证：S4 真实 annual_return=-50.25% 时，从共享文件读到的
            # 是 S3 残留的 +8.12%——「跑完读指标」的脚本化验收因此串味。
            # 权威的逐次记录在运行归档目录（RunArchiver 按时间戳隔离，execute_stage
            # 已在每轮把本文件复制进 <archive>/<时间戳>/step_N_BACKTEST/artifacts/）。
            # 处置：文件名/路径不变（消费方零改动），但把「仅最新一次、非权威」
            # 与本次归属（task_id / archive_dir）写进文件本身，让误用者在读取时
            # 就能看到警示与正确去向。
            "task_id": getattr(ctx, "task_id", "") or "",
            "archive_dir": getattr(ctx, "run_dir", "") or "",
            "is_authoritative": False,
            "shared_file_notice": (
                "本文件为共享目录固定名缓存，仅保存最近一次回测结果，非权威记录；"
                "本次运行的权威记录见 archive_dir 指向的归档目录"
                "（<archive_dir>/step_*_BACKTEST/artifacts/backtest_result.json）。"
                "脚本化验收请读归档副本，勿读本文件。"
            ),
        }
        json_path = os.path.join(BACKTEST_DIR, "backtest_result.json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(result_json, f, ensure_ascii=False, indent=2, default=str)

        # 标准回测绩效 HTML 报告（report.html）由 reports-engine 统一生成，
        # 本引擎不再生成 quantstats 第三方样式的 backtest_report_*.html。
        report_path = ""

        equity_path = os.path.join(BACKTEST_DIR, "equity_curve.parquet")
        if "equity_curve" in result and not result["equity_curve"].empty:
            result["equity_curve"].to_parquet(equity_path)

        # ============================================================
        # M2: 因子归因数据（portfolio_weights + factor_exposures）
        # ============================================================
        pw_path = os.path.join(BACKTEST_DIR, "portfolio_weights.parquet")
        if "portfolio_weights" in result and not result["portfolio_weights"].empty:
            result["portfolio_weights"].to_parquet(pw_path)

        factor_exposure_path = ""
        try:
            fpath = ctx.get_artifact("FACTOR")
            pw = result.get("portfolio_weights", pd.DataFrame())
            if fpath and os.path.exists(fpath) and not pw.empty:
                fdf = pd.read_parquet(fpath)
                # 归因用风格列（M1 在 factor_data 中补齐）与 alpha_score
                expose_cols = [
                    c
                    for c in ["size", "value", "momentum", "volatility", "quality", "growth", "alpha_score"]
                    if c in fdf.columns
                ]
                if expose_cols:
                    pw_f = pw.merge(fdf[["code", "date"] + expose_cols], on=["code", "date"], how="left")
                    # 组合逐日暴露 = Σ(权重 × 因子值)，按日期聚合（矢量化，避免 apply 索引问题）
                    for col in expose_cols:
                        pw_f[col] = pd.to_numeric(pw_f[col], errors="coerce")
                    pw_f["_weight"] = pd.to_numeric(pw_f["weight"], errors="coerce").fillna(0.0)
                    weighted = pw_f[expose_cols].multiply(pw_f["_weight"], axis=0)
                    weighted["date"] = pw_f["date"]
                    expose = weighted.groupby("date", as_index=False)[expose_cols].sum()
                    factor_exposure_path = os.path.join(BACKTEST_DIR, "factor_exposures.parquet")
                    expose.to_parquet(factor_exposure_path, index=False)
                    logger.info("M2 因子暴露已生成: %s", factor_exposure_path)
        except Exception as exp_e:
            logger.warning("M2 因子暴露计算失败（不阻塞）: %s", exp_e)

        # ── M4: 把策略因子清单复制到 BACKTEST_DIR，供回测报告交叉引用 ──
        strategy_factors_path = ""
        try:
            _work = os.environ.get("QUANT_WORK_DIR", "./workspace")
            _sf = os.path.join(_work, "models", "strategy_factors.json")
            if os.path.exists(_sf):
                _dst = os.path.join(BACKTEST_DIR, "strategy_factors.json")
                with open(_sf, encoding="utf-8") as _fin, open(_dst, "w", encoding="utf-8") as _fout:
                    _fout.write(_fin.read())
                strategy_factors_path = _dst
                logger.info("M4: strategy_factors.json 已复制到 %s", _dst)
        except Exception as _e:
            logger.warning("M4: 复制 strategy_factors.json 失败: %s", _e)

        # ============================================================
        # P0-3 RuleJudge 五硬门评审（PRD P0-3.5）
        # ============================================================
        # 计算完成交易笔数：每次 signal 从 0→1 或 1→0 算一笔
        trade_count = 0
        try:
            if not signals.empty and "signal" in signals.columns:
                sig_sorted = signals.sort_values(["code", "date"])
                sig_diff = sig_sorted.groupby("code")["signal"].diff().abs()
                trade_count = int((sig_diff > 0).sum())
        except Exception as tc_e:
            logger.warning(f"trade_count 计算异常（默认 0）: {tc_e}")

        verdict_dict = {}
        try:
            from scripts.rule_judge import RuleJudge

            judge = RuleJudge()
            equity_curve_for_judge = result.get("equity_curve", pd.DataFrame())
            verdict = judge.judge(
                metrics=result["metrics"],
                equity_curve=equity_curve_for_judge,
                trade_count=trade_count,
            )
            verdict_dict = verdict.to_dict()
            if verdict.recommended_state == "rejected":
                logger.warning(f"P0-3 策略未通过 RuleJudge 评审: failed_gates={verdict.failed_gates}")
            else:
                logger.info(f"P0-3 策略通过 RuleJudge 评审: passed_gates={verdict.passed_gates}")
        except Exception as rj_e:
            logger.warning(f"P0-3 RuleJudge 评审异常（不阻断流程）: {rj_e}")

        return {
            "success": True,
            "artifact_path": json_path,
            "report_path": report_path,
            "metadata": {
                "metrics": result["metrics"],
                "backend": "native",
                # R2（REQ-20260923-jt-oos ⑧）：metadata 同步落 scope（与 result_json
                # 顶层同值），供 reports-engine 在不读产物文件时消费。
                # 注：BACKTEST 阶段 schema（BacktestResultV1, extra="forbid"）为软校验，
                # 现有 equity_curve_path 等键同样未声明，本键不引入新警告类别。
                "scope": scope,
                "equity_curve_path": equity_path,
                "portfolio_weights_path": pw_path,  # M2
                "factor_exposure_path": factor_exposure_path,  # M2
                "strategy_factors_path": strategy_factors_path,  # M4
                # P0-3.5 新增：评审结果写入 result["verdict"]
                "verdict": verdict_dict,
                "trade_count": trade_count,
            },
            "error": "",
        }

    except Exception as e:
        logger.exception("回测引擎执行失败")
        return {"success": False, "artifact_path": "", "metadata": {}, "error": str(e)}


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        with open(sys.argv[1], encoding="utf-8") as f:
            ctx_dict = json.load(f)
        from scripts.context import Context

        ctx = Context.from_dict(ctx_dict)
    else:
        from scripts.context import Context

        ctx = Context(task_id="test_bt", stock_pool=[], start_date="2024-01-01", end_date="2024-12-31")
        ctx.update_artifact("DATA", "./workspace/data/cleaned_data.parquet")
        ctx.update_artifact("FACTOR", "./workspace/factors/factor_data.parquet")

    result = run(ctx)
    print(json.dumps(result, indent=2, ensure_ascii=False, default=str))
