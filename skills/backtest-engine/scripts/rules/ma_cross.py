"""MA 均线交叉规则（rule_ma）—— 把 MA20 因子变成真正的买卖规则。

**存在意义：让「报告标题写 MA20」与「实际执行 MA20」成为同一件事。**

背景（[实测] 2026-08-29）：
    `ma20` 因子早已存在（`factor-engine/factors/registry.py:55`），
    但从未有人消费它生成交易信号。回测引擎的两条既有分支
    （FACTOR / MODEL）只写 `{0,1}`，卖出判定要求 `sig < 0`
    （`native_adapter.py:_split_signals`）→ `sell_codes` 恒空
    → 策略退化为「首日买入并持有」（OPEN-2026-0828-09）。
    实测 run4：484 交易日，买入 4 天 / **卖出 0 天**。

本模块输出**标准三态信号** `+1 / 0 / -1`：
    +1 = 金叉（上穿均线）→ 买入
    -1 = 死叉（下穿均线）→ 卖出
     0 = 无动作（含均线未成形、以及持仓/空仓状态不匹配的情形）

为何「无动作」要含状态不匹配（关键语义）：
    金叉只在**空仓**时产生 +1，死叉只在**持仓**时产生 -1。
    这是与参考实现 `run_true_ma20.py` 逐行对齐的语义，也是 V-5
    （与参考 -21.10% 偏差 < 1pp）能成立的前提。**改动此语义会使 V-5 失败**，
    这是有意为之的耦合——防止重演 OPEN-2026-0828-13「另一套参数/口径」的事故。

纪律：仅模拟，绝不下单，不构成投资建议。
"""

from __future__ import annotations

from typing import Any, Dict

import pandas as pd

# 默认窗口。BUDGET_RATIO 等资金参数**不在此处**——资金管理由执行层
# （native_adapter）负责，规则层只输出信号，避免职责混淆与双重调参。
DEFAULT_FAST_WINDOW = 20


def generate_signals(
    data: pd.DataFrame,
    fast_window: int = DEFAULT_FAST_WINDOW,
    code_col: str = "code",
    date_col: str = "date",
    price_col: str = "close",
) -> pd.DataFrame:
    """由行情数据生成 MA 均线交叉三态信号。

    参数:
        data:        行情 DataFrame，需含 code / date / close 列
        fast_window: 均线窗口（默认 20，即 MA20）
        code_col / date_col / price_col: 列名（可按数据源适配）

    返回:
        DataFrame[code, date, signal]，signal ∈ {-1, 0, +1}

    算法（与参考实现 `run_true_ma20.py` 逐行对齐）：
        按标的分组，按日期排序：
          ma = close.rolling(fast_window).mean()
          prev_close <= prev_ma  and  close >  ma  and  空仓 → +1（金叉买入）
          prev_close >= prev_ma  and  close <  ma  and  持仓 → -1（死叉卖出）
        其余 → 0
        均线未成形（NaN）的行 → 0

    为什么金叉/死叉要带仓位状态判断：
        若不带，连续多日站在均线上方会每日重复发 +1，产生大量冗余买入信号。
        参考实现即如此，本模块保持一致以确保 V-5 可比。
    """
    if data is None or data.empty:
        return pd.DataFrame(columns=["code", "date", "signal"])

    fast_window = int(fast_window)
    if fast_window < 2:
        raise ValueError(f"fast_window 必须 >= 2，实际 {fast_window}")

    need = {code_col, date_col, price_col}
    missing = need - set(data.columns)
    if missing:
        raise ValueError(f"行情数据缺少必要列: {sorted(missing)}")

    df = data[[code_col, date_col, price_col]].copy()
    df[date_col] = pd.to_datetime(df[date_col])
    df = df.sort_values([code_col, date_col]).reset_index(drop=True)

    out_rows = []
    for code, grp in df.groupby(code_col, sort=False):
        grp = grp.reset_index(drop=True)
        close = pd.to_numeric(grp[price_col], errors="coerce")
        ma = close.rolling(fast_window, min_periods=fast_window).mean()

        prev_close = close.shift(1)
        prev_ma = ma.shift(1)

        # 金叉：昨日在均线下方（含持平）、今日上穿
        golden = (prev_close <= prev_ma) & (close > ma)
        # 死叉：昨日在均线上方（含持平）、今日下穿
        death = (prev_close >= prev_ma) & (close < ma)
        # NaN 参与比较得 False，故无需额外 mask

        # 逐bar推进仓位状态：金叉仅空仓时生效，死叉仅持仓时生效
        sig = []
        holding = False
        for i in range(len(grp)):
            g = bool(golden.iloc[i])
            d = bool(death.iloc[i])
            if g and not holding:
                sig.append(1)
                holding = True
            elif d and holding:
                sig.append(-1)
                holding = False
            else:
                sig.append(0)

        out_rows.append(
            pd.DataFrame(
                {
                    "code": grp[code_col].values,
                    "date": grp[date_col].values,
                    "signal": sig,
                }
            )
        )

    if not out_rows:
        return pd.DataFrame(columns=["code", "date", "signal"])

    out = pd.concat(out_rows, ignore_index=True)
    out["signal"] = out["signal"].astype(int)
    return out


def get_rule_meta() -> Dict[str, Any]:
    """返回规则元信息（供报告披露与自检消费）。"""
    return {
        "id": "rule_ma",
        "name": "MA 均线交叉",
        "default_fast_window": DEFAULT_FAST_WINDOW,
        "signal_domain": [-1, 0, 1],
        "description": "上穿均线买入（金叉）、下穿均线卖出（死叉）",
    }
