"""规则层（策略规则集合）。

存在意义：把「因子」变成「买卖规则」的那层。

背景（[实测] 2026-08-29）：
    `ma20` **作为因子早已存在**（`factor-engine/factors/registry.py:55`），
    但因子 ≠ 交易规则。这正是「报告标题写着 MA20、实际跑的是 LightGBM」
    的根因——标签来自 `scheduler_config.json` 静态字符串，从未与执行逻辑绑定。

    本包提供把因子/价格序列转换为**标准三态信号**的规则实现，
    输出固定为 `-1 / 0 / +1` 的 DataFrame（code, date, signal）。

为什么必须是三态而非二态：
    卖出判定在 `scripts/adapters/native_adapter.py:_split_signals` 要求
    `sig < 0`。二态 {0,1} 会导致 `sell_codes` 恒空——即 OPEN-2026-0828-09
    信号缺陷（策略退化为买入持有）。**这是本包存在的直接理由。**

纪律：仅模拟，绝不下单，不构成投资建议。
"""

from __future__ import annotations

__all__ = ["ma_cross"]
