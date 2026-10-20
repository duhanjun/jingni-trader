"""T1-2: ICAnalysisProcessor - 因子 IC 分析

复用现有 ``FactorEngine.ic_analysis`` 逻辑，将其包装为 Processor。

行为：
- 读取 ctx.forward_returns（前瞻收益 DataFrame，含 ret_forward_1d/5d/20d）
- 对每个因子 × 每个前瞻期计算 IC 序列与统计量
- 结果写入 ctx.ic_results（供 FusionProcessor 读取权重）
- 不修改 df（IC 分析是只读的，仅产生元数据）

兼容性：
- 与旧 ``FactorEngine.ic_analysis`` 输出结构完全一致
- 支持 ``IC_TYPE`` 环境变量（spearman / normal）

三期接线（2026-10-14，因子分析批次）：
- 双 IC 并排：每行额外携带 ``rank_ic_*`` 键（spearman 口径恒定输出，
  ``IC_TYPE`` 仅继续切换主 ``ic_*`` 口径，保留为兼容开关）
- P(IC>0.02)/P(IC<-0.02)：``ic_positive_ratio_002`` / ``ic_negative_ratio_002``
- bootstrap p-value：``ic_p_value``（复用 optimizations/factor_validator 的
  circular block bootstrap；次数由 ``IC_PVALUE_BOOTSTRAP`` 控制，默认 500
  保守档，设 0 关闭）
"""

from __future__ import annotations

import logging
import os
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy import stats

from scripts.processors.base import Processor, ProcessContext

logger = logging.getLogger("processors.ic_analysis")

# 0.02 阈值概率列的阈值（P(IC>0.02) / P(IC<-0.02)）
IC_PROB_THRESHOLD = 0.02


class ICAnalysisProcessor(Processor):
    """因子 IC 分析工序。

    Parameters
    ----------
    ic_type:
        ``"spearman"`` / ``"normal"``（pearson）；为空时读取环境变量 ``IC_TYPE``
    forward_periods:
        前瞻期列表，默认 ``[1, 5, 20]``
    min_count:
        单日截面最小样本数，默认 10
    factor_names:
        显式指定待分析的因子列；为空时自动推断
    """

    requires: List[str] = ["code", "date"]

    def __init__(
        self,
        ic_type: str | None = None,
        forward_periods: List[int] = None,
        min_count: int = 10,
        factor_names: List[str] = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            ic_type=ic_type,
            forward_periods=forward_periods,
            min_count=min_count,
            factor_names=factor_names,
            **kwargs,
        )
        self.ic_type = ic_type or os.environ.get("IC_TYPE", "normal")
        self.forward_periods = list(forward_periods) if forward_periods else [1, 5, 20]
        self.min_count = int(min_count)
        self.factor_names = list(factor_names) if factor_names else None
        # 三期接线：bootstrap p-value 次数（保守默认 500；0 = 关闭不写 ic_p_value）
        try:
            self.pvalue_bootstrap = int(os.environ.get("IC_PVALUE_BOOTSTRAP", "500"))
        except (TypeError, ValueError):
            logger.warning("IC_PVALUE_BOOTSTRAP 非法（非整数），回退默认 500")
            self.pvalue_bootstrap = 500

    def _infer_factor_names(self, df: pd.DataFrame) -> List[str]:
        """推断待分析的因子列。

        优先级：
        1. 显式指定的 factor_names（过滤存在的列）
        2. ctx.factor_names
        3. 自动推断（排除 code/date/industry/estimated_mv 等非因子列）
        """
        if self.factor_names:
            return [f for f in self.factor_names if f in df.columns]
        if ctx_factor_names := getattr(self, "_ctx_factor_names", None):
            return [f for f in ctx_factor_names if f in df.columns]
        exclude = {
            "code",
            "date",
            "industry",
            "estimated_mv",
            "money_flow_raw",
            "ret_1d",
            "ret_5d",
            "ret_20d",
            "ret_60d",
            "turnover_5d",
        }
        return [c for c in df.columns if c not in exclude]

    def __call__(self, df: pd.DataFrame, ctx: ProcessContext) -> pd.DataFrame:
        if df.empty:
            return df

        # 前瞻收益必须存在
        if ctx.forward_returns is None or ctx.forward_returns.empty:
            logger.warning("ICAnalysisProcessor: ctx.forward_returns 为空，跳过 IC 分析")
            ctx.ic_results = {}
            return df

        # 同步 ctx.factor_names 到本实例（供 _infer_factor_names 使用）
        self._ctx_factor_names = ctx.factor_names

        factors = self._infer_factor_names(df)
        if not factors:
            logger.warning("ICAnalysisProcessor: 未找到待分析的因子列，跳过")
            ctx.ic_results = {}
            return df

        # 合并 df 与 forward_returns
        fwd_cols = ["code", "date"] + [
            f"ret_forward_{p}d" for p in self.forward_periods if f"ret_forward_{p}d" in ctx.forward_returns.columns
        ]

        # 观察项防御（2026-10-14 用户反馈）：报告方曾观测到 IC 分析 CPU 自旋
        # 536s 后进程段错误（exit 139），faulthandler 栈指向 pandas merge 内部，
        # 疑 (code, date) 键重复导致 merge 笛卡尔积（1211 行 × 重复键 → 行数爆炸）。
        # 未复现，属防御性修复：merge 前对两侧重复键各保留首条。
        # 注意 df 是本工序返回值（IC 分析不修改 df），去重仅作用于 merge 输入侧副本。
        def _dedup_merge_keys(frame: pd.DataFrame, tag: str) -> pd.DataFrame:
            dup_mask = frame.duplicated(subset=["code", "date"], keep="first")
            if dup_mask.any():
                n_dup = int(dup_mask.sum())
                logger.warning(
                    "ICAnalysisProcessor: %s 存在 %d 条 (code,date) 重复行，保留首条去重后合并（防 merge 笛卡尔积）",
                    tag,
                    n_dup,
                )
                return frame[~dup_mask].reset_index(drop=True)
            return frame

        _df_dedup = _dedup_merge_keys(df, "df")
        _fwd_dedup = _dedup_merge_keys(ctx.forward_returns[fwd_cols], "forward_returns")
        data = _df_dedup.merge(
            _fwd_dedup,
            on=["code", "date"],
            how="inner",
        )

        if data.empty:
            logger.warning("ICAnalysisProcessor: 合并 forward_returns 后数据为空")
            ctx.ic_results = {}
            return df

        # 一次性按日期切片，避免 _calc_ic 内对每个因子重复全表扫描
        # （OPEN-2026-1008-05：原实现每个因子都 data[data["date"]==dt] 重扫全表，
        #  M 因子 × P 日期次 = 海量冗余布尔索引；此处 groupby 一次复用）。
        # ⚠️ 禁改写为 dict(groupby)：CPython dict() 走 keys() 协议，而 pandas
        # GroupBy.keys() 返回分组键名字符串（"date"）而非键集合 → TypeError:
        # 'str' object is not callable（实测踩坑，ruff 亦将此 fix 归为 unsafe 隐藏）。
        date_groups: Dict[Any, pd.DataFrame] = {  # noqa: C416
            dt: sub for dt, sub in data.groupby("date", sort=False)
        }

        results: Dict[str, Any] = {}
        for period in self.forward_periods:
            fwd_col = f"ret_forward_{period}d"
            if fwd_col not in data.columns:
                continue

            ic_results = []
            for factor in factors:
                if factor not in data.columns:
                    continue

                primary_series, rank_series = self._calc_ic_dual(data, factor, fwd_col, date_groups=date_groups)
                if primary_series is None or primary_series.empty:
                    continue

                ic_mean = primary_series.mean()
                ic_std = primary_series.std()
                ic_ir = ic_mean / ic_std if ic_std > 0 else 0
                ic_positive_ratio = (primary_series > 0).mean()

                row = {
                    "factor": factor,
                    "forward_period": fwd_col,
                    "ic_mean": round(float(ic_mean), 6),
                    "ic_std": round(float(ic_std), 6),
                    "ic_ir": round(float(ic_ir), 4),
                    "ic_positive_ratio": round(float(ic_positive_ratio), 4),
                    "ic_t_stat": round(
                        float(ic_mean / (ic_std / np.sqrt(len(primary_series)))) if ic_std > 0 else 0,
                        4,
                    ),
                }

                # ── 三期接线①：P(IC>0.02) / P(IC<-0.02) ──
                # 与 ic_positive_ratio 同法（阈值 0.02 取代 0），ic_series 在手零额外成本
                row["ic_positive_ratio_002"] = round(float((primary_series > IC_PROB_THRESHOLD).mean()), 4)
                row["ic_negative_ratio_002"] = round(float((primary_series < -IC_PROB_THRESHOLD).mean()), 4)

                # ── 三期接线②：bootstrap p-value（此前零调用点，接进 ic_report.json）──
                p_value = self._bootstrap_pvalue(primary_series)
                if p_value is not None:
                    row["ic_p_value"] = p_value

                # ── 三期接线③：双 IC 并排的 rank_* 键（spearman 恒定口径）──
                # 主口径即 spearman 时 rank_series 为 None，复用主序列（同一次计算）
                rank_s = rank_series if rank_series is not None else primary_series
                rank_std = float(rank_s.std()) if len(rank_s) > 1 else 0.0
                if not np.isfinite(rank_std):
                    rank_std = 0.0
                rank_mean = float(rank_s.mean())
                row["rank_ic_mean"] = round(rank_mean, 6)
                row["rank_ic_std"] = round(rank_std, 6)
                row["rank_ic_ir"] = round(rank_mean / rank_std if rank_std > 0 else 0.0, 4)
                row["rank_ic_positive_ratio"] = round(float((rank_s > 0).mean()), 4)

                ic_results.append(row)

            results[fwd_col] = ic_results

        ctx.ic_results = results
        logger.info(f"ICAnalysisProcessor: 完成 {len(factors)} 个因子 × {len(self.forward_periods)} 个前瞻期的 IC 分析")
        return df  # IC 分析不修改 df

    def _bootstrap_pvalue(self, ic_series: pd.Series) -> float | None:
        """IC 均值的 circular block bootstrap 双侧 p-value（三期接线①②）。

        - 次数由 ``IC_PVALUE_BOOTSTRAP`` 控制（__init__ 固化，默认 500 保守档；
          性能权衡：bootstrap 作用于 IC 时间序列（长度=有效截面数，通常数百），
          M 因子 × P 前瞻期 × 500 次重采样在 A 股全市场量级仍为秒级；
          设 0 直接关闭，渲染侧对缺失键显示占位符（不猜、不编）。
        - 复用 optimizations/factor_validator 的实现（此前零调用点），
          导入/计算失败时静默省略该键（fail-open，不阻塞 IC 主统计）。
        """
        if self.pvalue_bootstrap <= 0:
            return None
        try:
            from scripts.optimizations.factor_validator import bootstrap_pvalue

            return round(
                float(bootstrap_pvalue(ic_series, n_bootstrap=self.pvalue_bootstrap)),
                4,
            )
        except Exception as e:  # noqa: BLE001
            logger.warning("bootstrap p-value 计算失败，ic_p_value 省略: %s", e)
            return None

    def _calc_ic(
        self,
        data: pd.DataFrame,
        factor_col: str,
        forward_col: str,
        date_groups: Dict[Any, pd.DataFrame] | None = None,
    ) -> pd.Series | None:
        """计算单个因子的 IC 时间序列（与 FactorEngine._calc_ic 一致）。

        三期起为兼容封装：内部委托 ``_calc_ic_dual`` 并仅返回主口径序列。
        """
        primary, _ = self._calc_ic_dual(data, factor_col, forward_col, date_groups=date_groups)
        return primary

    def _calc_ic_dual(
        self,
        data: pd.DataFrame,
        factor_col: str,
        forward_col: str,
        date_groups: Dict[Any, pd.DataFrame] | None = None,
    ) -> Tuple[pd.Series | None, pd.Series | None]:
        """单次截面循环同时计算主口径 IC 与 Rank IC（spearman）。

        三期接线③（双 IC 并排）：为不把日期循环成本翻倍，两种口径在同一次
        日期遍历内计算；主口径即 spearman 时第二列返回 None（调用方复用主序列，
        避免同一次 spearmanr 算两遍）。

        ``date_groups`` 为 __call__ 预先按日期切分好的 ``{日期: 子表}`` 映射，传入后
        每个因子复用同一份切片，避免 M 因子 × P 日期次的全表重扫
        （OPEN-2026-1008-05）。为兼容旧调用方，未传时回退为按 data 现场切片。

        返回:
            (primary_series, rank_series) —— rank_series 在 ic_type=="spearman"
            时为 None。
        """
        primary_list = []
        rank_list = []
        if date_groups is not None:
            date_items = sorted(date_groups.keys())
            get_sub = date_groups.__getitem__
        else:
            date_items = sorted(data["date"].unique())
            get_sub = lambda dt: data[data["date"] == dt]  # noqa: E731

        for dt in date_items:
            cross = get_sub(dt).dropna(subset=[factor_col, forward_col])
            if len(cross) < self.min_count:
                continue

            if self.ic_type == "spearman":
                ic, _ = stats.spearmanr(cross[factor_col], cross[forward_col], nan_policy="omit")
            else:
                ic, _ = stats.pearsonr(cross[factor_col].fillna(0), cross[forward_col].fillna(0))

            if not np.isnan(ic):
                primary_list.append({"date": dt, "ic": ic})

            # Rank IC：spearman 恒定口径（rank 前不做 fillna，防平秩失真）
            if self.ic_type != "spearman":
                rank_ic, _ = stats.spearmanr(cross[factor_col], cross[forward_col], nan_policy="omit")
                if not np.isnan(rank_ic):
                    rank_list.append({"date": dt, "ic": rank_ic})

        def _to_series(rows):
            if not rows:
                return None
            df = pd.DataFrame(rows)
            df["date"] = pd.to_datetime(df["date"])
            return df.set_index("date")["ic"]

        return _to_series(primary_list), _to_series(rank_list)

    def describe(self) -> Dict[str, Any]:
        return {
            "processor": self.name,
            "params": {
                "ic_type": self.ic_type,
                "forward_periods": self.forward_periods,
                "min_count": self.min_count,
                "factor_names": self.factor_names,
                "pvalue_bootstrap": self.pvalue_bootstrap,
            },
            "requires": list(self.requires),
            "provides": ["ctx.ic_results"],
        }
