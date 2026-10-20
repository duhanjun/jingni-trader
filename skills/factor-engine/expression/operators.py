"""
算子注册表
借鉴: quant-stream 函数库分层设计 (Cross-sectional / Rolling / Technical / Math)
"""

import pandas as pd
import numpy as np
from typing import Callable, Dict


class OperatorRegistry:
    """算子注册表，按操作类型分类，支持动态扩展"""

    CATEGORY_LABELS = {
        "cross_sectional": "横截面",
        "rolling_window": "滚动窗口",
        "element_wise": "逐元素",
        "technical": "技术指标",
    }

    def __init__(self):
        self._operators: Dict[str, dict] = {}
        self._register_defaults()

    def _register_defaults(self):
        # ── 横截面算子 ──
        self.register("RANK", self._op_rank, "cross_sectional")
        self.register("SCALE", self._op_scale, "cross_sectional")
        self.register("ZSCORE", self._op_zscore, "cross_sectional")
        self.register("MEAN", self._op_cross_mean, "cross_sectional")
        self.register("STD", self._op_cross_std, "cross_sectional")
        self.register("MAX", self._op_cross_max, "cross_sectional")
        self.register("MIN", self._op_cross_min, "cross_sectional")

        # ── 滚动窗口算子 ──
        self.register("TS_MEAN", self._op_ts_mean, "rolling_window")
        self.register("TS_STD", self._op_ts_std, "rolling_window")
        self.register("TS_MAX", self._op_ts_max, "rolling_window")
        self.register("TS_MIN", self._op_ts_min, "rolling_window")
        self.register("TS_RANK", self._op_ts_rank, "rolling_window")
        self.register("TS_CORR", self._op_ts_corr, "rolling_window")
        # REQ-2026-1014 第二阶段（2026-10-14）：Alpha101 公式面所需时序算子
        self.register("TS_SUM", self._op_ts_sum, "rolling_window")
        self.register("TS_ARGMAX", self._op_ts_argmax, "rolling_window")
        self.register("TS_ARGMIN", self._op_ts_argmin, "rolling_window")
        self.register("TS_COV", self._op_ts_cov, "rolling_window")
        self.register("PRODUCT", self._op_product, "rolling_window")
        self.register("DECAY_LINEAR", self._op_decay_linear, "rolling_window")

        # ── 逐元素算子 ──
        self.register("DELTA", self._op_delta, "element_wise")
        self.register("DELAY", self._op_delay, "element_wise")
        self.register("ABS", self._op_abs, "element_wise")
        self.register("LOG", self._op_log, "element_wise")
        self.register("EXP", self._op_exp, "element_wise")
        self.register("SQRT", self._op_sqrt, "element_wise")
        # REQ-2026-1014 第二阶段：逐元素比较与逻辑（Alpha101 公式面）
        self.register("SIGN", self._op_sign, "element_wise")
        self.register("GT", self._op_gt, "element_wise")
        self.register("LT", self._op_lt, "element_wise")
        self.register("EQ", self._op_eq, "element_wise")
        self.register("IF", self._op_if, "element_wise")
        # 行业中性化（口径声明见 _op_indneutralize docstring）
        self.register("INDNEUTRALIZE", self._op_indneutralize, "element_wise")

        # ── 技术指标 ──
        self.register("SMA", self._op_sma, "technical")
        self.register("EMA", self._op_ema, "technical")
        self.register("RSI", self._op_rsi, "technical")
        self.register("MACD", self._op_macd, "technical")

    def register(self, name: str, fn: Callable, category: str = "custom"):
        self._operators[name.upper()] = {"fn": fn, "category": category}

    def get(self, name: str) -> Callable:
        name = name.upper()
        if name not in self._operators:
            raise ValueError(f"未知算子: {name}. 可用: {list(self._operators.keys())}")
        return self._operators[name]["fn"]

    def get_category(self, name: str) -> str:
        return self._operators.get(name.upper(), {}).get("category", "unknown")

    def list_all(self) -> Dict[str, str]:
        return {k: v["category"] for k, v in self._operators.items()}

    # ── 横截面算子实现 ──
    @staticmethod
    def _op_rank(series: pd.Series) -> pd.Series:
        return series.rank(pct=True)

    @staticmethod
    def _op_scale(series: pd.Series) -> pd.Series:
        mn, mx = series.min(), series.max()
        if mx == mn:
            return pd.Series(0.5, index=series.index)
        return (series - mn) / (mx - mn)

    @staticmethod
    def _op_zscore(series: pd.Series) -> pd.Series:
        std = series.std()
        if std == 0 or pd.isna(std):
            return pd.Series(0.0, index=series.index)
        return (series - series.mean()) / std

    @staticmethod
    def _op_cross_mean(series: pd.Series) -> pd.Series:
        return pd.Series(series.mean(), index=series.index)

    @staticmethod
    def _op_cross_std(series: pd.Series) -> pd.Series:
        return pd.Series(series.std(), index=series.index)

    @staticmethod
    def _op_cross_max(series: pd.Series) -> pd.Series:
        return pd.Series(series.max(), index=series.index)

    @staticmethod
    def _op_cross_min(series: pd.Series) -> pd.Series:
        return pd.Series(series.min(), index=series.index)

    # ── 滚动窗口算子 ──
    def _op_ts_mean(self, series: pd.Series, window: int) -> pd.Series:
        return series.rolling(window, min_periods=max(1, min(window, max(3, window // 2)))).mean()

    def _op_ts_std(self, series: pd.Series, window: int) -> pd.Series:
        return series.rolling(window, min_periods=max(1, min(window, max(3, window // 2)))).std()

    def _op_ts_max(self, series: pd.Series, window: int) -> pd.Series:
        return series.rolling(window, min_periods=max(1, min(window, max(3, window // 2)))).max()

    def _op_ts_min(self, series: pd.Series, window: int) -> pd.Series:
        return series.rolling(window, min_periods=max(1, min(window, max(3, window // 2)))).min()

    def _op_ts_rank(self, series: pd.Series, window: int) -> pd.Series:
        return series.rolling(window, min_periods=max(2, min(window, max(5, window // 2)))).rank(pct=True)

    def _op_ts_corr(self, series_a: pd.Series, series_b: pd.Series, window: int) -> pd.Series:
        # min_periods 上限必须是 window（同 _op_ts_cov 的 Alpha101 小窗口踩坑）
        return series_a.rolling(window, min_periods=max(1, min(window, max(3, window // 2)))).corr(series_b)

    def _op_ts_cov(self, series_a: pd.Series, series_b: pd.Series, window: int) -> pd.Series:
        # min_periods 上限必须是 window（Alpha101 小窗口 d<20 实测踩坑：max(10, w//2)
        # 在 window=5 时 min_periods=10 > window 直接 ValueError）
        return series_a.rolling(window, min_periods=max(1, min(window, max(3, window // 2)))).cov(series_b)

    # ── Alpha101 时序算子（REQ-2026-1014 第二阶段，2026-10-14）──
    @staticmethod
    def _op_ts_sum(series: pd.Series, window: int) -> pd.Series:
        return series.rolling(window, min_periods=max(1, min(window, max(3, window // 2)))).sum()

    @staticmethod
    def _op_ts_argmax(series: pd.Series, window: int) -> pd.Series:
        """窗口内最大值的**天数位置**（0=窗口首日，window-1=最新日），与 101 原文口径一致。"""
        return series.rolling(window, min_periods=window).apply(lambda arr: int(np.nanargmax(arr)), raw=True)

    @staticmethod
    def _op_ts_argmin(series: pd.Series, window: int) -> pd.Series:
        return series.rolling(window, min_periods=window).apply(lambda arr: int(np.nanargmin(arr)), raw=True)

    @staticmethod
    def _op_product(series: pd.Series, window: int) -> pd.Series:
        return series.rolling(window, min_periods=max(1, min(window, max(3, window // 2)))).apply(np.prod, raw=True)

    @staticmethod
    def _op_decay_linear(series: pd.Series, window: int) -> pd.Series:
        """线性衰减加权均值：权重 w_i = (window - i) / sum，i=0 为最旧日（101 原文口径）。"""

        def _decay(arr: np.ndarray) -> float:
            n = len(arr)
            # 权重按实际窗长重算（rolling 在 min_periods < window 时传入短窗——
            # 固定 window 长的 weights 会形状失配，Alpha101 短窗实测踩坑）
            w_full = np.arange(1, window + 1, dtype=float)[-n:] if n <= window else np.arange(1, n + 1, dtype=float)
            w_full /= w_full.sum()
            if np.isnan(arr).any():
                # 窗口含 NaN：只对非 NaN 位置重算权重（保持线性衰减结构）
                mask = ~np.isnan(arr)
                if mask.sum() < max(2, min(n, max(3, window // 2))):
                    return np.nan
                w = w_full[mask] / w_full[mask].sum()
                return float((arr[mask] * w).sum())
            return float((arr * w_full).sum())

        return series.rolling(window, min_periods=max(1, min(window, max(3, window // 2)))).apply(_decay, raw=True)

    # ── 逐元素比较与逻辑（Alpha101 公式面）──
    # ⚠️ 输入双形态：pd.Series（per-code 引擎，expression/parser 路径）或
    # pd.DataFrame（Alpha101 wide 矩阵，index=date/columns=code）。
    # 标量入参**不得**包成 Series：wide 形态下 pd.Series(scalar, index=date)
    # 会按 columns 对齐失败（实测 ValueError/全 NaN）。标量直接参与 numpy 广播。
    @staticmethod
    def _op_sign(series):
        return np.sign(series)

    @staticmethod
    def _op_gt(series_a, series_b):
        """a > b → 1.0，否则 0.0（101 原文布尔按 1/0 参与算术）。"""
        return (series_a > series_b).astype(float)

    @staticmethod
    def _op_lt(series_a, series_b):
        return (series_a < series_b).astype(float)

    @staticmethod
    def _op_eq(series_a, series_b):
        return (series_a == series_b).astype(float)

    @staticmethod
    def _op_if(cond, a, b):
        """cond 非零取 a，否则取 b（101 原文 condition ? a : b）。"""
        cond_v = (
            (np.asarray(cond.fillna(0)) != 0) if isinstance(cond, (pd.Series, pd.DataFrame)) else np.asarray(cond) != 0
        )
        a_v = a.values if isinstance(a, (pd.Series, pd.DataFrame)) else a
        b_v = b.values if isinstance(b, (pd.Series, pd.DataFrame)) else b
        out = np.where(cond_v, a_v, b_v)
        if isinstance(cond, pd.DataFrame):
            return pd.DataFrame(out, index=cond.index, columns=cond.columns)
        if isinstance(cond, pd.Series):
            return pd.Series(out, index=cond.index)
        return out

    @staticmethod
    def _op_indneutralize(series: pd.Series, data: pd.DataFrame | None = None) -> pd.Series:
        """行业中性化（横截面：按行业组去均值）。

        ⚠️ 口径声明（REQ-2026-1014 第二阶段，变更勿删）：
        WorldQuant 101 原文的 IndNeutralize 按 **GICS 行业分类**组内去均值；
        jt 数据层无 GICS，使用既有 industry 字段（东财/申万口径，来自 FINANCIAL
        产物或数据层行业列）。行业分类口径与原文不同——组内去均值的**算子语义**
        （行业组 demean）一致，分类粒度/边界不同，IC 结果不保证与原文可比。
        实现形态：本算子在 per-code 分组逐元素调用时无法感知横截面——真正的
        行业去均值在 alpha101_factors.py 的后处理段完成（需要同日全市场截面 +
        industry 列）；此处注册占位实现（透传原值 + 警告），公式翻译时
        INDNEUTRALIZE(x, ind) 会被识别并在截面层执行（见 alpha101_factors 计算管线）。
        """
        import logging as _logging

        _logging.getLogger("operators").debug("INDNEUTRALIZE 占位透传（真实中性化在截面层执行）")
        return series

    # ── 逐元素算子 ──
    def _op_delta(self, series: pd.Series, periods: int = 1) -> pd.Series:
        return series.diff(periods)

    def _op_delay(self, series: pd.Series, periods: int = 1) -> pd.Series:
        return series.shift(periods)

    def _op_abs(self, series: pd.Series) -> pd.Series:
        return series.abs()

    def _op_log(self, series: pd.Series) -> pd.Series:
        return np.log(series.replace(0, np.nan))

    def _op_exp(self, series: pd.Series) -> pd.Series:
        return np.exp(series)

    def _op_sqrt(self, series: pd.Series) -> pd.Series:
        return np.sqrt(series.abs())

    # ── 技术指标 ──
    def _op_sma(self, series: pd.Series, window: int) -> pd.Series:
        return series.rolling(window, min_periods=max(1, min(window, max(3, window // 2)))).mean()

    def _op_ema(self, series: pd.Series, window: int) -> pd.Series:
        return series.ewm(span=window, min_periods=max(1, min(window, max(3, window // 2)))).mean()

    def _op_rsi(self, series: pd.Series, window: int = 14) -> pd.Series:
        delta = series.diff()
        gain = delta.clip(lower=0)
        loss = (-delta).clip(lower=0)
        avg_gain = gain.ewm(alpha=1 / window, min_periods=window).mean()
        avg_loss = loss.ewm(alpha=1 / window, min_periods=window).mean()
        rs = avg_gain / avg_loss.replace(0, np.nan)
        return 100 - (100 / (1 + rs))

    def _op_macd(self, series: pd.Series) -> pd.Series:
        ema12 = series.ewm(span=12, min_periods=12).mean()
        ema26 = series.ewm(span=26, min_periods=26).mean()
        return ema12 - ema26
