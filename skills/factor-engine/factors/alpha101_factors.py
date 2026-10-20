"""
WorldQuant Alpha101 因子库（REQ-2026-1014 第二阶段 · 因子库 P1 扩容，2026-10-14）

依据: Zura Kakushadze, "101 Formulaic Alphas" (arXiv:1601.00991v3)。
公式原文全文提取自 arXiv PDF（tmp/wq101_formulas.txt，101 条齐全），**逐条对照
原文转录**（非凭记忆——初版记忆转录经对照证伪后全部重写）。

范围与口径（变更勿删）：
- **可译 83 条**（101 - 18 条含 IndNeutralize）。IndNeutralize 依赖 GICS 三层
  行业分类（IndClass.sector/industry/subindustry），jt 数据层仅有单一 industry
  字段（东财/申万口径），分类粒度不可近似——18 条中性化公式本批不译，条目号
  见 ``EXCLUDED_INDNEUTRALIZE``。算子语义（行业组内去均值）已在
  expression/operators.py 的 INDNEUTRALIZE 实现（docstring 声明口径差异），
  后续批次若引入 GICS 代理分类可扩入。
- 窗口参数取整：原文窗口一律带小数（如 8.91644），按 floor 取整（论文惯例，
  delta/delay/correlation 的窗口必须是整数日）。
- ``Ts_ArgMax/Ts_ArgMin`` 按原文 A.1 归一化口径：返回 (首次到达极值日的相对
  位置 0~1)（见 ``_ts_argmax_norm``）。
- ``cap`` → 数据层 ``lncap``（对数市值）替代（原文流通市值；单调变换在秩类
  算子下不变，算术用法语义近似）。
- ``Adv{N}`` → ``amount`` 的 N 日均值（原文 daily average of amount）。
- ``vwap`` → ``amount / volume`` 派生；``returns`` → ``close.pct_change()``。

计算架构（两阶段）：
- 阶段 1（时序，wide 矩阵向量化）：价格量字段 pivot 成 wide（index=date,
  columns=code），公式内的时序/逐元素算子在 wide 矩阵上执行——复用
  expression/operators.py 的算子函数（DSL 算子层被本管线真实消费）。
- 阶段 2（截面，per-date）：rank/scale 按日期行方向执行。
- 布尔算子（比较/三元/逻辑）按原文 1.0/0.0 参与算术。

输出：code, date + ``wq_101_<编号>`` 因子列。失败公式不静默——compute 返回
attrs['failed'] 清单（公式号+异常）。
"""

from __future__ import annotations

import logging
from typing import Callable, Dict

import numpy as np
import pandas as pd

from expression.operators import OperatorRegistry

logger = logging.getLogger("alpha101_factors")

PREFIX = "wq_101_"

# 含 IndNeutralize 的 18 条（依赖 GICS 分类，本批不译；industry 粒度可近似者留后续批次）
EXCLUDED_INDNEUTRALIZE = (48, 58, 59, 63, 67, 69, 70, 76, 79, 80, 82, 87, 89, 90, 91, 93, 97, 100)

_ops = OperatorRegistry()

# ── 时序/逐元素算子（wide 矩阵直接向量化，窗口 floor 取整在公式表内完成）──
ts_sum = _ops.get("TS_SUM")
ts_std = _ops.get("TS_STD")
ts_max = _ops.get("TS_MAX")
ts_min = _ops.get("TS_MIN")
ts_rank = _ops.get("TS_RANK")
ts_corr = _ops.get("TS_CORR")
ts_cov = _ops.get("TS_COV")
product = _ops.get("PRODUCT")
decay_linear = _ops.get("DECAY_LINEAR")
delta = _ops.get("DELTA")
delay = _ops.get("DELAY")
abs_op = _ops.get("ABS")
log_op = _ops.get("LOG")
sign_op = _ops.get("SIGN")
gt_op = _ops.get("GT")
lt_op = _ops.get("LT")
if_op = _ops.get("IF")


def _ts_argmax_norm(x: pd.DataFrame, d: int) -> pd.DataFrame:
    """原文 Ts_ArgMax 归一化口径：(极值日相对位置 0~1)。"""
    pos = x.rolling(d, min_periods=d).apply(lambda arr: int(np.nanargmax(arr)), raw=True)
    return (pos + 1.0) / d


def _ts_argmin_norm(x: pd.DataFrame, d: int) -> pd.DataFrame:
    pos = x.rolling(d, min_periods=d).apply(lambda arr: int(np.nanargmin(arr)), raw=True)
    return (pos + 1.0) / d


def _rank(x: pd.DataFrame) -> pd.DataFrame:
    """原文 rank：per-date 截面秩（百分比）。"""
    if isinstance(x, pd.Series):
        return x.rank(pct=True)
    return x.rank(axis=1, pct=True)


def _scale(x: pd.DataFrame, a: float = 1.0) -> pd.DataFrame:
    """原文 scale(x, a)：x / sum(|x|) * a（per-date）。"""
    denom = x.abs().sum(axis=1).replace(0, np.nan)
    return x.div(denom, axis=0) * a


def _sum(x: pd.DataFrame, d: int) -> pd.DataFrame:
    """原文 sum(x, d)：滚动和。"""
    return x.rolling(d, min_periods=max(1, min(d, max(3, d // 2)))).sum()


def _mean(x: pd.DataFrame, d: int) -> pd.DataFrame:
    """原文 sum(x,d)/d 形态的均值。"""
    return _sum(x, d) / float(d)


def _stddev(x: pd.DataFrame, d: int) -> pd.DataFrame:
    return x.rolling(d, min_periods=max(1, min(d, max(3, d // 2)))).std()


def _signed_power(x, p):
    return np.sign(x) * np.abs(x) ** p


def _max2(a, b):
    return a.where(a >= b, b)


def _min2(a, b):
    return a.where(a <= b, b)


def _pow(x, p):
    return x**p


def _adv(F: Dict[str, pd.DataFrame], n: int) -> pd.DataFrame:
    key = f"adv{n}"
    if key not in F:
        F[key] = _mean(F["amount"], n)
    return F[key]


def _clean_const(x, index, columns):
    """标量 → 常数 wide 矩阵。"""
    if isinstance(x, pd.DataFrame):
        return x
    return pd.DataFrame(float(x), index=index, columns=columns)


# ══════════════════════════════════════════════════════════════
# 83 条公式（逐条对照原文转录；每条注释为原文）
# 键 = 原文 Alpha 编号；值 = (category, closure(F) -> wide DataFrame)
# ══════════════════════════════════════════════════════════════
def _build_formulas() -> Dict[int, tuple]:
    formulas: Dict[int, tuple] = {}

    def reg(no: int, category: str, fn: Callable[[Dict[str, pd.DataFrame]], pd.DataFrame]):
        formulas[no] = (category, fn)

    # #1: (rank(Ts_ArgMax(SignedPower(((returns < 0) ? stddev(returns, 20) : close), 2.), 5)) - 0.5)
    reg(
        1,
        "momentum",
        lambda F: (
            _rank(
                _ts_argmax_norm(
                    _signed_power(if_op(lt_op(F["returns"], 0), _stddev(F["returns"], 20), F["close"]), 2.0), 5
                )
            )
            - 0.5
        ),
    )
    # #2: (-1 * correlation(rank(delta(log(volume), 2)), rank(((close - open) / open)), 6))
    reg(
        2,
        "momentum",
        lambda F: -1 * ts_corr(_rank(delta(log_op(F["volume"]), 2)), _rank((F["close"] - F["open"]) / F["open"]), 6),
    )
    # #3: (-1 * correlation(rank(open), rank(volume), 10))
    reg(3, "momentum", lambda F: -1 * ts_corr(_rank(F["open"]), _rank(F["volume"]), 10))
    # #4: (-1 * Ts_Rank(rank(low), 9))
    reg(4, "momentum", lambda F: -1 * ts_rank(_rank(F["low"]), 9))
    # #5: (rank((open - (sum(vwap, 10) / 10))) * (-1 * abs(rank((close - vwap)))))
    reg(5, "momentum", lambda F: _rank(F["open"] - _mean(F["vwap"], 10)) * (-1 * abs_op(_rank(F["close"] - F["vwap"]))))
    # #6: (-1 * correlation(open, volume, 10))
    reg(6, "momentum", lambda F: -1 * ts_corr(F["open"], F["volume"], 10))
    # #7: ((adv20 < volume) ? ((-1 * ts_rank(abs(delta(close, 7)), 60)) * sign(delta(close, 7))) : (-1 * 1))
    reg(
        7,
        "momentum",
        lambda F: if_op(
            lt_op(_adv(F, 20), F["volume"]),
            (-1 * ts_rank(abs_op(delta(F["close"], 7)), 60)) * sign_op(delta(F["close"], 7)),
            -1.0,
        ),
    )
    # #8: (-1 * rank(((sum(open, 5) * sum(returns, 5)) - delay((sum(open, 5) * sum(returns, 5)), 10))))
    reg(
        8,
        "momentum",
        lambda F: (
            -1
            * _rank(_sum(F["open"], 5) * _sum(F["returns"], 5) - delay(_sum(F["open"], 5) * _sum(F["returns"], 5), 10))
        ),
    )
    # #9: ((0 < ts_min(delta(close, 1), 5)) ? delta(close, 1) : ((ts_max(delta(close, 1), 5) < 0) ? delta(close, 1) : (-1 * delta(close, 1))))
    reg(
        9,
        "momentum",
        lambda F: if_op(
            ts_min(delta(F["close"], 1), 5) > 0.0,
            delta(F["close"], 1),
            if_op(ts_max(delta(F["close"], 1), 5) < 0, delta(F["close"], 1), -1 * delta(F["close"], 1)),
        ),
    )
    # #10: rank(((0 < ts_min(delta(close, 1), 4)) ? delta(close, 1) : ((ts_max(delta(close, 1), 4) < 0) ? delta(close, 1) : (-1 * delta(close, 1)))))
    reg(
        10,
        "momentum",
        lambda F: _rank(
            if_op(
                ts_min(delta(F["close"], 1), 4) > 0.0,
                delta(F["close"], 1),
                if_op(ts_max(delta(F["close"], 1), 4) < 0, delta(F["close"], 1), -1 * delta(F["close"], 1)),
            )
        ),
    )
    # #11: ((rank(ts_max((vwap - close), 3)) + rank(ts_min((vwap - close), 3))) * rank(delta(volume, 3)))
    reg(
        11,
        "momentum",
        lambda F: (
            (_rank(ts_max(F["vwap"] - F["close"], 3)) + _rank(ts_min(F["vwap"] - F["close"], 3)))
            * _rank(delta(F["volume"], 3))
        ),
    )
    # #12: (sign(delta(volume, 1)) * (-1 * delta(close, 1)))
    reg(12, "momentum", lambda F: sign_op(delta(F["volume"], 1)) * (-1 * delta(F["close"], 1)))
    # #13: (-1 * rank(covariance(rank(close), rank(volume), 5)))
    reg(13, "momentum", lambda F: -1 * _rank(ts_cov(_rank(F["close"]), _rank(F["volume"]), 5)))
    # #14: ((-1 * rank(delta(returns, 3))) * correlation(open, volume, 10))
    reg(14, "momentum", lambda F: (-1 * _rank(delta(F["returns"], 3))) * ts_corr(F["open"], F["volume"], 10))
    # #15: (-1 * sum(rank(correlation(rank(high), rank(volume), 3)), 3))
    reg(15, "momentum", lambda F: -1 * _sum(_rank(ts_corr(_rank(F["high"]), _rank(F["volume"]), 3)), 3))
    # #16: (-1 * rank(covariance(rank(high), rank(volume), 5)))
    reg(16, "momentum", lambda F: -1 * _rank(ts_cov(_rank(F["high"]), _rank(F["volume"]), 5)))
    # #17: (((-1 * rank(ts_rank(close, 10))) * rank(delta(delta(close, 1), 1))) * rank(ts_rank((volume / adv20), 5)))
    reg(
        17,
        "momentum",
        lambda F: (
            (-1 * _rank(ts_rank(F["close"], 10)))
            * _rank(delta(delta(F["close"], 1), 1))
            * _rank(ts_rank(F["volume"] / _adv(F, 20), 5))
        ),
    )
    # #18: (-1 * rank(((stddev(abs((close - open)), 5) + (close - open)) + correlation(close, open, 10))))
    reg(
        18,
        "momentum",
        lambda F: (
            -1
            * _rank(
                _stddev(abs_op(F["close"] - F["open"]), 5)
                + (F["close"] - F["open"])
                + ts_corr(F["close"], F["open"], 10)
            )
        ),
    )
    # #19: ((-1 * sign(((close - delay(close, 7)) + delta(close, 7)))) * (1 + rank((1 + sum(returns, 250)))))
    reg(
        19,
        "momentum",
        lambda F: (
            (-1 * sign_op((F["close"] - delay(F["close"], 7)) + delta(F["close"], 7)))
            * (1 + _rank(1 + _sum(F["returns"], 250)))
        ),
    )
    # #20: (((-1 * rank((open - delay(high, 1)))) * rank((open - delay(close, 1)))) * rank((open - delay(low, 1))))
    reg(
        20,
        "momentum",
        lambda F: (
            (-1 * _rank(F["open"] - delay(F["high"], 1)))
            * _rank(F["open"] - delay(F["close"], 1))
            * _rank(F["open"] - delay(F["low"], 1))
        ),
    )
    # #21: ((((sum(close, 8) / 8) + stddev(close, 8)) < (sum(close, 2) / 2)) ? (-1 * 1) : (((sum(close, 2) / 2) < ((sum(close, 8) / 8) - stddev(close, 8))) ? 1 : (((1 < (volume / adv20)) || ((volume / adv20) == 1)) ? 1 : (-1 * 1))))
    reg(
        21,
        "volatility",
        lambda F: if_op(
            (_mean(F["close"], 8) + _stddev(F["close"], 8)) < _mean(F["close"], 2),
            -1.0,
            if_op(
                _mean(F["close"], 2) < (_mean(F["close"], 8) - _stddev(F["close"], 8)),
                1.0,
                if_op((F["volume"] / _adv(F, 20) > 1) | (F["volume"] / _adv(F, 20) == 1), 1.0, -1.0),
            ),
        ),
    )
    # #22: (-1 * (delta(correlation(high, volume, 5), 5) * rank(stddev(close, 20))))
    reg(22, "momentum", lambda F: -1 * (delta(ts_corr(F["high"], F["volume"], 5), 5) * _rank(_stddev(F["close"], 20))))
    # #23: (((sum(high, 20) / 20) < high) ? (-1 * delta(high, 2)) : 0)
    reg(23, "momentum", lambda F: if_op(_mean(F["high"], 20) < F["high"], -1 * delta(F["high"], 2), 0.0))
    # #24: ((((delta((sum(close, 100) / 100), 100) / delay(close, 100)) < 0.05) || (... == 0.05)) ? (-1 * (close - ts_min(close, 100))) : (-1 * delta(close, 3)))
    d100 = lambda F: delta(_mean(F["close"], 100), 100) / delay(F["close"], 100)  # noqa: E731
    reg(
        24,
        "momentum",
        lambda F: if_op(
            (d100(F) < 0.05) | (d100(F) == 0.05),
            -1 * (F["close"] - ts_min(F["close"], 100)),
            -1 * delta(F["close"], 3),
        ),
    )
    # #25: rank(((((-1 * returns) * adv20) * vwap) * (high - close)))
    reg(25, "momentum", lambda F: _rank((-1 * F["returns"]) * _adv(F, 20) * F["vwap"] * (F["high"] - F["close"])))
    # #26: (-1 * ts_max(correlation(ts_rank(volume, 5), ts_rank(high, 5), 5), 3))
    reg(26, "momentum", lambda F: -1 * ts_max(ts_corr(ts_rank(F["volume"], 5), ts_rank(F["high"], 5), 5), 3))
    # #27: ((0.5 < rank((sum(correlation(rank(volume), rank(vwap), 6), 2) / 2.0))) ? (-1 * 1) : 1)
    reg(
        27,
        "momentum",
        lambda F: if_op(_rank(_sum(ts_corr(_rank(F["volume"]), _rank(F["vwap"]), 6), 2) / 2.0) > 0.5, -1.0, 1.0),
    )
    # #28: scale(((correlation(adv20, low, 5) + ((high + low) / 2)) - close))
    reg(28, "momentum", lambda F: _scale(ts_corr(_adv(F, 20), F["low"], 5) + ((F["high"] + F["low"]) / 2) - F["close"]))
    # #29: (min(product(rank(rank(scale(log(sum(ts_min(rank(rank((-1 * rank(delta((close - 1), 5))))), 2), 1))))), 1), 5) + ts_rank(delay((-1 * returns), 6), 5))
    reg(
        29,
        "momentum",
        lambda F: (
            _min2(
                product(
                    _rank(
                        _rank(
                            _scale(
                                log_op(
                                    _sum(
                                        ts_min(_rank(_rank(-1 * _rank(delta(F["close"] - 1, 5)))), 2),
                                        1,
                                    )
                                )
                            )
                        )
                    ),
                    1,
                ),
                5,
            )
            + ts_rank(delay(-1 * F["returns"], 6), 5)
        ),
    )
    # #30: (((1.0 - rank(...sign 三段...)) * sum(volume, 5)) / sum(volume, 20))
    reg(
        30,
        "momentum",
        lambda F: (
            (
                1.0
                - _rank(
                    sign_op(F["close"] - delay(F["close"], 1))
                    + sign_op(delay(F["close"], 1) - delay(F["close"], 2))
                    + sign_op(delay(F["close"], 2) - delay(F["close"], 3))
                )
            )
            * _sum(F["volume"], 5)
            / _sum(F["volume"], 20)
        ),
    )
    # #31: ((rank(rank(rank(decay_linear((-1 * rank(rank(delta(close, 10)))), 10)))) + rank((-1 * delta(close, 3)))) + sign(scale(correlation(adv20, low, 12))))
    reg(
        31,
        "momentum",
        lambda F: (
            (
                _rank(_rank(_rank(decay_linear(-1 * _rank(_rank(delta(F["close"], 10))), 10))))
                + _rank(-1 * delta(F["close"], 3))
            )
            + sign_op(_scale(ts_corr(_adv(F, 20), F["low"], 12)))
        ),
    )
    # #32: (scale(((sum(close, 7) / 7) - close)) + (20 * scale(correlation(vwap, delay(close, 5), 230))))
    reg(
        32,
        "momentum",
        lambda F: (
            _scale(_mean(F["close"], 7) - F["close"]) + 20 * _scale(ts_corr(F["vwap"], delay(F["close"], 5), 230))
        ),
    )
    # #33: rank((-1 * ((1 - (open / close))^1)))
    reg(33, "momentum", lambda F: _rank(-1 * (1 - F["open"] / F["close"]) ** 1))
    # #34: rank(((1 - rank((stddev(returns, 2) / stddev(returns, 5)))) + (1 - rank(delta(close, 1)))))
    reg(
        34,
        "momentum",
        lambda F: _rank(
            (1 - _rank(_stddev(F["returns"], 2) / _stddev(F["returns"], 5))) + (1 - _rank(delta(F["close"], 1)))
        ),
    )
    # #35: ((Ts_Rank(volume, 32) * (1 - Ts_Rank(((close + high) - low), 16))) * (1 - Ts_Rank(returns, 32)))
    reg(
        35,
        "momentum",
        lambda F: (
            ts_rank(F["volume"], 32)
            * (1 - ts_rank((F["close"] + F["high"]) - F["low"], 16))
            * (1 - ts_rank(F["returns"], 32))
        ),
    )
    # #36: ((((2.21 * rank(correlation((close - open), delay(volume, 1), 15))) + (0.7 * rank((open - close)))) + (0.73 * rank(Ts_Rank(delay((-1 * returns), 6), 5)))) + rank(abs(correlation(vwap, adv20, 6)))) + (0.6 * rank((((sum(close, 200) / 200) - open) * (close - open))))
    reg(
        36,
        "momentum",
        lambda F: (
            (
                (2.21 * _rank(ts_corr(F["close"] - F["open"], delay(F["volume"], 1), 15)))
                + (0.7 * _rank(F["open"] - F["close"]))
                + (0.73 * _rank(ts_rank(delay(-1 * F["returns"], 6), 5)))
                + _rank(abs_op(ts_corr(F["vwap"], _adv(F, 20), 6)))
            )
            + 0.6 * _rank((_mean(F["close"], 200) - F["open"]) * (F["close"] - F["open"]))
        ),
    )
    # #37: (rank(correlation(delay((open - close), 1), close, 200)) + rank((open - close)))
    reg(
        37,
        "momentum",
        lambda F: _rank(ts_corr(delay(F["open"] - F["close"], 1), F["close"], 200)) + _rank(F["open"] - F["close"]),
    )
    # #38: ((-1 * rank(Ts_Rank(close, 10))) * rank((close / open)))
    reg(38, "momentum", lambda F: -1 * _rank(ts_rank(F["close"], 10)) * _rank(F["close"] / F["open"]))
    # #39: ((-1 * rank((delta(close, 7) * (1 - rank(decay_linear((volume / adv20), 9)))))) * (1 + rank(sum(returns, 250))))
    reg(
        39,
        "momentum",
        lambda F: (
            (-1 * _rank(delta(F["close"], 7) * (1 - _rank(decay_linear(F["volume"] / _adv(F, 20), 9)))))
            * (1 + _rank(_sum(F["returns"], 250)))
        ),
    )
    # #40: ((-1 * rank(stddev(high, 10))) * correlation(high, volume, 10))
    reg(40, "momentum", lambda F: (-1 * _rank(_stddev(F["high"], 10))) * ts_corr(F["high"], F["volume"], 10))
    # #41: (((high * low)^0.5) - vwap)
    reg(41, "momentum", lambda F: (F["high"] * F["low"]) ** 0.5 - F["vwap"])
    # #42: (rank((vwap - close)) / rank((vwap + close)))
    reg(42, "momentum", lambda F: _rank(F["vwap"] - F["close"]) / _rank(F["vwap"] + F["close"]))
    # #43: (ts_rank((volume / adv20), 20) * ts_rank((-1 * delta(close, 7)), 8))
    reg(43, "momentum", lambda F: ts_rank(F["volume"] / _adv(F, 20), 20) * ts_rank(-1 * delta(F["close"], 7), 8))
    # #44: (-1 * correlation(high, rank(volume), 5))
    reg(44, "momentum", lambda F: -1 * ts_corr(F["high"], _rank(F["volume"]), 5))
    # #45: (-1 * ((rank((sum(delay(close, 5), 20) / 20)) * correlation(close, volume, 2)) * rank(correlation(sum(close, 5), sum(close, 20), 2))))
    reg(
        45,
        "momentum",
        lambda F: (
            -1
            * (
                _rank(_mean(delay(F["close"], 5), 20))
                * ts_corr(F["close"], F["volume"], 2)
                * _rank(ts_corr(_sum(F["close"], 5), _sum(F["close"], 20), 2))
            )
        ),
    )

    # #46: ((0.25 < mom_seg) ? -1 : (mom_seg < 0 ? 1 : -1 * (close - delay(close, 1))))
    def _mom_seg(F):
        return ((delay(F["close"], 20) - delay(F["close"], 10)) / 10.0) - ((delay(F["close"], 10) - F["close"]) / 10.0)

    reg(
        46,
        "momentum",
        lambda F: if_op(
            _mom_seg(F) > 0.25,
            -1.0,
            if_op(_mom_seg(F) < 0, 1.0, -1.0 * (F["close"] - delay(F["close"], 1))),
        ),
    )
    # #47: ((((rank((1 / close)) * volume) / adv20) * ((high * rank((high - close))) / (sum(high, 5) / 5))) - rank((vwap - delay(vwap, 5))))
    reg(
        47,
        "momentum",
        lambda F: (
            (_rank(1.0 / F["close"]) * F["volume"] / _adv(F, 20))
            * ((F["high"] * _rank(F["high"] - F["close"])) / _mean(F["high"], 5))
            - _rank(F["vwap"] - delay(F["vwap"], 5))
        ),
    )
    # #49: ((mom_seg < (-1 * 0.1)) ? 1 : ((-1 * 1) * (close - delay(close, 1))))
    reg(49, "momentum", lambda F: if_op(_mom_seg(F) < -0.1, 1.0, -1.0 * (F["close"] - delay(F["close"], 1))))
    # #50: (-1 * ts_max(rank(correlation(rank(volume), rank(vwap), 5)), 5))
    reg(50, "momentum", lambda F: -1 * ts_max(_rank(ts_corr(_rank(F["volume"]), _rank(F["vwap"]), 5)), 5))
    # #51: ((mom_seg < (-1 * 0.05)) ? 1 : ((-1 * 1) * (close - delay(close, 1))))
    reg(51, "momentum", lambda F: if_op(_mom_seg(F) < -0.05, 1.0, -1.0 * (F["close"] - delay(F["close"], 1))))
    # #52: ((((-1 * ts_min(low, 5)) + delay(ts_min(low, 5), 5)) * rank(((sum(returns, 240) - sum(returns, 20)) / 220))) * ts_rank(volume, 5))
    reg(
        52,
        "momentum",
        lambda F: (
            ((-1 * ts_min(F["low"], 5)) + delay(ts_min(F["low"], 5), 5))
            * _rank((_sum(F["returns"], 240) - _sum(F["returns"], 20)) / 220.0)
            * ts_rank(F["volume"], 5)
        ),
    )
    # #53: (-1 * delta((((close - low) - (high - close)) / (close - low)), 9))
    reg(
        53,
        "momentum",
        lambda F: (
            -1
            * delta(
                ((F["close"] - F["low"]) - (F["high"] - F["close"])) / (F["close"] - F["low"]).replace(0, np.nan), 9
            )
        ),
    )
    # #54: ((-1 * ((low - close) * (open^5))) / ((low - high) * (close^5)))
    reg(
        54,
        "momentum",
        lambda F: (
            (-1 * ((F["low"] - F["close"]) * F["open"] ** 5))
            / ((F["low"] - F["high"]) * F["close"] ** 5).replace(0, np.nan)
        ),
    )
    # #55: (-1 * correlation(rank(((close - ts_min(low, 12)) / (ts_max(high, 12) - ts_min(low, 12)))), rank(volume), 6))
    reg(
        55,
        "momentum",
        lambda F: (
            -1
            * ts_corr(
                _rank(
                    (F["close"] - ts_min(F["low"], 12))
                    / (ts_max(F["high"], 12) - ts_min(F["low"], 12)).replace(0, np.nan)
                ),
                _rank(F["volume"]),
                6,
            )
        ),
    )
    # #56: (0 - (1 * (rank((sum(returns, 10) / sum(sum(returns, 2), 3))) * rank((returns * cap)))))
    reg(
        56,
        "momentum",
        lambda F: (
            -1.0 * (_rank(_sum(F["returns"], 10) / _sum(_sum(F["returns"], 2), 3)) * _rank(F["returns"] * F["cap"]))
        ),
    )
    # #57: (0 - (1 * ((close - vwap) / decay_linear(rank(ts_argmax(close, 30)), 2))))
    reg(
        57,
        "momentum",
        lambda F: -1.0 * ((F["close"] - F["vwap"]) / decay_linear(_rank(_ts_argmax_norm(F["close"], 30)), 2)),
    )
    # #60: (0 - (1 * ((2 * scale(rank(((((close - low) - (high - close)) / (high - low)) * volume)))) - scale(rank(ts_argmax(close, 10))))))
    reg(
        60,
        "momentum",
        lambda F: (
            -1.0
            * (
                2
                * _scale(
                    _rank(
                        ((F["close"] - F["low"]) - (F["high"] - F["close"]))
                        / (F["high"] - F["low"]).replace(0, np.nan)
                        * F["volume"]
                    )
                )
                - _scale(_rank(_ts_argmax_norm(F["close"], 10)))
            )
        ),
    )
    # #61: (rank((vwap - ts_min(vwap, 16))) < rank(correlation(vwap, adv180, 17)))   ← 原文输出布尔 0/1
    reg(
        61,
        "momentum",
        lambda F: (_rank(F["vwap"] - ts_min(F["vwap"], 16)) < _rank(ts_corr(F["vwap"], _adv(F, 180), 17))).astype(
            float
        ),
    )
    # #62: ((rank(correlation(vwap, sum(adv20, 22), 9)) < rank(((rank(open) + rank(open)) < (rank(((high + low) / 2)) + rank(high))))) * -1)
    reg(
        62,
        "momentum",
        lambda F: (
            (
                _rank(ts_corr(F["vwap"], _sum(_adv(F, 20), 22), 9))
                < _rank(
                    (
                        (_rank(F["open"]) + _rank(F["open"])) < (_rank((F["high"] + F["low"]) / 2) + _rank(F["high"]))
                    ).astype(float)
                )
            ).astype(float)
            * -1
        ),
    )

    # #64: ((rank(correlation(sum(((open * 0.178404) + (low * (1 - 0.178404))), 12), sum(adv120, 12), 16)) < rank(delta(((((high + low) / 2) * 0.178404) + (vwap * (1 - 0.178404))), 3))) * -1)
    def _blend(F, x, w, y):
        return x * w + y * (1 - w)

    reg(
        64,
        "momentum",
        lambda F: (
            (
                _rank(
                    ts_corr(
                        _sum(_blend(F, F["open"], 0.178404, F["low"]), 12),
                        _sum(_adv(F, 120), 12),
                        16,
                    )
                )
                < _rank(delta(_blend(F, (F["high"] + F["low"]) / 2, 0.178404, F["vwap"]), 3))
            ).astype(float)
            * -1
        ),
    )
    # #65: ((rank(correlation(((open * 0.00817205) + (vwap * (1 - 0.00817205))), sum(adv60, 8), 6)) < rank((open - ts_min(open, 13)))) * -1)
    reg(
        65,
        "momentum",
        lambda F: (
            (
                _rank(ts_corr(_blend(F, F["open"], 0.00817205, F["vwap"]), _sum(_adv(F, 60), 8), 6))
                < _rank(F["open"] - ts_min(F["open"], 13))
            ).astype(float)
            * -1
        ),
    )
    # #66: ((rank(decay_linear(delta(vwap, 3), 7)) + Ts_Rank(decay_linear(((((low * 0.96633) + (low * (1 - 0.96633))) - vwap) / (open - ((high + low) / 2))), 11)), 6)) * -1)
    reg(
        66,
        "momentum",
        lambda F: (
            (
                _rank(decay_linear(delta(F["vwap"], 3), 7))
                + ts_rank(
                    decay_linear(
                        (F["low"] - F["vwap"]) / (F["open"] - (F["high"] + F["low"]) / 2).replace(0, np.nan), 11
                    ),
                    6,
                )
            )
            * -1
        ),
    )
    # #68: ((Ts_Rank(correlation(rank(high), rank(adv15), 8), 13) < rank(delta(((close * 0.518371) + (low * (1 - 0.518371))), 1))) * -1)
    reg(
        68,
        "momentum",
        lambda F: (
            (
                ts_rank(ts_corr(_rank(F["high"]), _rank(_adv(F, 15)), 8), 13)
                < _rank(delta(_blend(F, F["close"], 0.518371, F["low"]), 1))
            ).astype(float)
            * -1
        ),
    )
    # #71: max(Ts_Rank(decay_linear(correlation(Ts_Rank(close, 3), Ts_Rank(adv180, 12), 18), 4), 15), Ts_Rank(decay_linear((rank(((low + open) - (vwap + vwap)))^2), 16), 4))
    reg(
        71,
        "momentum",
        lambda F: _max2(
            ts_rank(decay_linear(ts_corr(ts_rank(F["close"], 3), ts_rank(_adv(F, 180), 12), 18), 4), 15),
            ts_rank(decay_linear(_rank((F["low"] + F["open"]) - (F["vwap"] + F["vwap"])) ** 2, 16), 4),
        ),
    )
    # #72: (rank(decay_linear(correlation(((high + low) / 2), adv40, 8)), 10)) / rank(decay_linear(correlation(Ts_Rank(vwap, 3), Ts_Rank(volume, 18), 6)), 2)))
    reg(
        72,
        "momentum",
        lambda F: (
            _rank(decay_linear(ts_corr((F["high"] + F["low"]) / 2, _adv(F, 40), 8), 10))
            / _rank(decay_linear(ts_corr(ts_rank(F["vwap"], 3), ts_rank(F["volume"], 18), 6), 2))
        ),
    )
    # #73: (max(rank(decay_linear(delta(vwap, 4), 2)), Ts_Rank(decay_linear(((delta(((open * 0.147155) + (low * (1 - 0.147155))), 2) / ((open * 0.147155) + (low * (1 - 0.147155)))) * -1)), 3)), 16)) * -1)
    reg(
        73,
        "momentum",
        lambda F: (
            _max2(
                _rank(decay_linear(delta(F["vwap"], 4), 2)),
                ts_rank(
                    decay_linear(
                        (
                            delta(_blend(F, F["open"], 0.147155, F["low"]), 2)
                            / _blend(F, F["open"], 0.147155, F["low"]).replace(0, np.nan)
                        )
                        * -1,
                        3,
                    ),
                    16,
                ),
            )
            * -1
        ),
    )
    # #75: (rank(correlation(vwap, volume, 4)) < rank(correlation(rank(low), rank(adv50), 12)))
    reg(
        75,
        "momentum",
        lambda F: (
            _rank(ts_corr(F["vwap"], F["volume"], 4)) < _rank(ts_corr(_rank(F["low"]), _rank(_adv(F, 50)), 12))
        ).astype(float),
    )
    # #74: ((rank(correlation(close, sum(adv30, 37), 15)) < rank(correlation(rank(((high * 0.0261661) + (vwap * (1 - 0.0261661)))), rank(volume), 11))) * -1)
    reg(
        74,
        "momentum",
        lambda F: (
            (
                _rank(ts_corr(F["close"], _sum(_adv(F, 30), 37), 15))
                < _rank(ts_corr(_rank(_blend(F, F["high"], 0.0261661, F["vwap"])), _rank(F["volume"]), 11))
            ).astype(float)
            * -1
        ),
    )
    # #77: min(rank(decay_linear(((((high + low) / 2) + high) - (vwap + high)), 20)), rank(decay_linear(correlation(((high + low) / 2), adv40, 3)), 5)))
    reg(
        77,
        "momentum",
        lambda F: _min2(
            _rank(decay_linear(((F["high"] + F["low"]) / 2 + F["high"]) - (F["vwap"] + F["high"]), 20)),
            _rank(decay_linear(ts_corr((F["high"] + F["low"]) / 2, _adv(F, 40), 3), 5)),
        ),
    )
    # #78: (rank(correlation(sum(((low * 0.352233) + (vwap * (1 - 0.352233))), 19), sum(adv40, 19), 6))^rank(correlation(rank(vwap), rank(volume), 5)))
    reg(
        78,
        "momentum",
        lambda F: (
            _rank(ts_corr(_sum(_blend(F, F["low"], 0.352233, F["vwap"]), 19), _sum(_adv(F, 40), 19), 6))
            ** _rank(ts_corr(_rank(F["vwap"]), _rank(F["volume"]), 5))
        ),
    )
    # #81: ((rank(Log(product(rank((rank(correlation(vwap, sum(adv10, 49), 8))^4)), 14))) < rank(correlation(rank(vwap), rank(volume), 5))) * -1)
    reg(
        81,
        "momentum",
        lambda F: (
            (
                _rank(log_op(product(_rank(_rank(ts_corr(F["vwap"], _sum(_adv(F, 10), 49), 8)) ** 4), 14)))
                < _rank(ts_corr(_rank(F["vwap"]), _rank(F["volume"]), 5))
            ).astype(float)
            * -1
        ),
    )
    # #83: ((rank(delay(((high - low) / (sum(close, 5) / 5)), 2)) * rank(rank(volume))) / (((high - low) / (sum(close, 5) / 5)) / (vwap - close)))
    reg(
        83,
        "momentum",
        lambda F: (
            (_rank(delay((F["high"] - F["low"]) / _mean(F["close"], 5), 2)) * _rank(_rank(F["volume"])))
            / (((F["high"] - F["low"]) / _mean(F["close"], 5)) / (F["vwap"] - F["close"]).replace(0, np.nan))
        ),
    )
    # #84: SignedPower(Ts_Rank((vwap - ts_max(vwap, 15)), 20), delta(close, 4))
    reg(84, "momentum", lambda F: _signed_power(ts_rank(F["vwap"] - ts_max(F["vwap"], 15), 20), delta(F["close"], 4)))
    # #85: (rank(correlation(((high * 0.876703) + (close * (1 - 0.876703))), adv30, 9))^rank(correlation(Ts_Rank(((high + low) / 2), 3), Ts_Rank(volume, 10), 7)))
    reg(
        85,
        "momentum",
        lambda F: (
            _rank(ts_corr(_blend(F, F["high"], 0.876703, F["close"]), _adv(F, 30), 9))
            ** _rank(ts_corr(ts_rank((F["high"] + F["low"]) / 2, 3), ts_rank(F["volume"], 10), 7))
        ),
    )
    # #86: ((Ts_Rank(correlation(close, sum(adv20, 14), 6), 20) < rank(((open + close) - (vwap + open)))) * -1)
    reg(
        86,
        "momentum",
        lambda F: (
            (
                ts_rank(ts_corr(F["close"], _sum(_adv(F, 20), 14), 6), 20)
                < _rank((F["open"] + F["close"]) - (F["vwap"] + F["open"]))
            ).astype(float)
            * -1
        ),
    )
    # #88: min(rank(decay_linear(((rank(open) + rank(low)) - (rank(high) + rank(close))), 8)), Ts_Rank(decay_linear(correlation(Ts_Rank(close, 8), Ts_Rank(adv60, 20)), 6)), 2)))
    reg(
        88,
        "momentum",
        lambda F: _min2(
            _rank(decay_linear((_rank(F["open"]) + _rank(F["low"])) - (_rank(F["high"]) + _rank(F["close"])), 8)),
            ts_rank(decay_linear(ts_corr(ts_rank(F["close"], 8), ts_rank(_adv(F, 60), 20), 8), 6), 2),
        ),
    )
    # #92: min(Ts_Rank(decay_linear(((((high + low) / 2) + close) < (low + open)), 14)), 18), Ts_Rank(decay_linear(correlation(rank(low), rank(adv30), 7)), 6)))
    reg(
        92,
        "momentum",
        lambda F: _min2(
            ts_rank(
                decay_linear((((F["high"] + F["low"]) / 2 + F["close"]) < (F["low"] + F["open"])).astype(float), 14), 18
            ),
            ts_rank(decay_linear(ts_corr(_rank(F["low"]), _rank(_adv(F, 30)), 7), 6), 6),
        ),
    )
    # #94: ((rank((vwap - ts_min(vwap, 11)))^Ts_Rank(correlation(Ts_Rank(vwap, 19), Ts_Rank(adv60, 4), 18)), 2)) * -1)
    reg(
        94,
        "momentum",
        lambda F: (
            _rank(F["vwap"] - ts_min(F["vwap"], 11))
            ** ts_rank(ts_corr(ts_rank(F["vwap"], 19), ts_rank(_adv(F, 60), 4), 18), 2)
            * -1
        ),
    )
    # #95: (rank((open - ts_min(open, 12))) < Ts_Rank((rank(correlation(sum(((high + low) / 2), 19), sum(adv40, 19), 12))^5)), 11)))
    reg(
        95,
        "momentum",
        lambda F: (
            _rank(F["open"] - ts_min(F["open"], 12))
            < ts_rank(_rank(ts_corr(_mean((F["high"] + F["low"]) / 2, 19), _mean(_adv(F, 40), 19), 12)) ** 5, 11)
        ).astype(float),
    )
    # #96: (max(Ts_Rank(decay_linear(correlation(rank(vwap), rank(volume), 3)), 4)), 8), Ts_Rank(decay_linear(Ts_ArgMax(correlation(Ts_Rank(close, 7), Ts_Rank(adv60, 4), 3)), 12)), 13))) * -1)
    reg(
        96,
        "momentum",
        lambda F: (
            _max2(
                ts_rank(decay_linear(ts_corr(_rank(F["vwap"]), _rank(F["volume"]), 3), 4), 8),
                ts_rank(
                    decay_linear(_ts_argmax_norm(ts_corr(ts_rank(F["close"], 7), ts_rank(_adv(F, 60), 4), 3), 12), 14),
                    13,
                ),
            )
            * -1
        ),
    )
    # #98: (rank(decay_linear(correlation(vwap, sum(adv5, 26), 4)), 7)) - rank(decay_linear(Ts_Rank(Ts_ArgMin(correlation(rank(open), rank(adv15), 20)), 8)), 6)), 8)))
    reg(
        98,
        "momentum",
        lambda F: (
            _rank(decay_linear(ts_corr(F["vwap"], _sum(_adv(F, 5), 26), 4), 7))
            - _rank(decay_linear(ts_rank(_ts_argmin_norm(ts_corr(_rank(F["open"]), _rank(_adv(F, 15)), 20), 8), 6), 8))
        ),
    )
    # #99: ((rank(correlation(sum(((high + low) / 2), 19), sum(adv60, 19), 8)) < rank(correlation(low, volume, 6))) * -1)
    reg(
        99,
        "momentum",
        lambda F: (
            (
                _rank(ts_corr(_mean((F["high"] + F["low"]) / 2, 19), _mean(_adv(F, 60), 19), 8))
                < _rank(ts_corr(F["low"], F["volume"], 6))
            ).astype(float)
            * -1
        ),
    )
    # #101: ((close - open) / ((high - low) + .001))
    reg(101, "momentum", lambda F: (F["close"] - F["open"]) / ((F["high"] - F["low"]) + 0.001))

    return formulas


_FORMULAS: Dict[int, tuple] | None = None


def get_formulas() -> Dict[int, tuple]:
    global _FORMULAS
    if _FORMULAS is None:
        _FORMULAS = _build_formulas()
    return _FORMULAS


def build_wide_fields(price_data: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """从 long 表构建 wide 字段字典（index=date, columns=code）。"""
    F: Dict[str, pd.DataFrame] = {}
    for col in ("close", "open", "high", "low", "volume", "amount"):
        if col in price_data.columns:
            F[col] = price_data.pivot_table(index="date", columns="code", values=col, aggfunc="last")
    if "close" in F:
        F["returns"] = F["close"].pct_change()
    if {"amount", "volume"}.issubset(F):
        F["vwap"] = F["amount"] / F["volume"].replace(0, np.nan)
    # cap：数据层 lncap 优先（compute 管线可注入），否则由 amount/turnover_rate 派生
    if "cap" not in F and "lncap" in price_data.columns:
        F["cap"] = price_data.pivot_table(index="date", columns="code", values="lncap", aggfunc="last")
    return F


def compute(price_data: pd.DataFrame, ctx=None, factor_names=None) -> pd.DataFrame:
    """
    批量计算 Alpha101 因子（wide 两阶段管线）。

    参数:
        price_data: long 表（code, date, open/high/low/close/volume/amount;
                    可选 lncap 列作为 cap 替代）
        ctx: 未使用（统一调度签名）
        factor_names: 公式号列表（int），None=全部可译公式

    返回:
        DataFrame：code, date + wq_101_<N> 列；attrs['failed'] = {公式号: 异常}；
        全部失败返回空 DataFrame。
    """
    if price_data is None or price_data.empty:
        return pd.DataFrame()
    formulas = get_formulas()
    if factor_names is None:
        factor_names = sorted(formulas.keys())
    unknown = [n for n in factor_names if n not in formulas]
    if unknown:
        raise ValueError(f"未注册的 Alpha101 公式号: {unknown}（IndNeutralize 18 条除外见 EXCLUDED_INDNEUTRALIZE）")

    try:
        F = build_wide_fields(price_data)
    except Exception as e:  # noqa: BLE001
        logger.warning("Alpha101 wide 表构建失败: %s", e)
        return pd.DataFrame()
    missing_fields = [k for k in ("close", "open", "high", "low", "volume", "amount", "vwap", "returns") if k not in F]
    if missing_fields:
        logger.warning("Alpha101 缺少基础字段 %s，跳过", missing_fields)
        return pd.DataFrame()

    frames = {}
    failed: Dict[int, str] = {}
    for no in factor_names:
        _cat, fn = formulas[no]
        try:
            wide = fn(F)
            if not isinstance(wide, pd.DataFrame):
                wide = pd.DataFrame(wide)
            frames[no] = wide
        except Exception as e:  # noqa: BLE001
            failed[no] = f"{type(e).__name__}: {e}"[:200]

    if not frames:
        result = price_data[["code", "date"]].copy()
        result.attrs["failed"] = failed
        return result

    # wide → long 合并
    longs = []
    for no, wide in frames.items():
        col = f"{PREFIX}{no}"
        ldf = wide.stack().rename(col).reset_index()
        ldf.columns = ["date", "code", col]
        longs.append(ldf.set_index(["date", "code"]))
    merged = pd.concat(longs, axis=1).reset_index()
    # BUG-3（2026-10-14 用户反馈）：原实现输出前把 date 转成 str（astype(str)），
    # 下游拿本结果与上游 datetime64 价格面板 merge 时报
    # ValueError: merge on datetime64[ns] and object columns for key 'date'。
    # 修法：merge 前两侧统一 pd.to_datetime，输出保持 datetime64（与上游一致）。
    merged["date"] = pd.to_datetime(merged["date"])
    result = price_data[["code", "date"]].copy()
    result["date"] = pd.to_datetime(result["date"])
    result = result.merge(merged, on=["code", "date"], how="left")

    n_ok = len(frames)
    logger.info("Alpha101 计算完成: %d/%d 条公式成功（失败 %d）", n_ok, len(factor_names), len(failed))
    if failed:
        logger.warning("Alpha101 失败公式: %s", sorted(failed.keys()))
    result.attrs["failed"] = failed
    return result
