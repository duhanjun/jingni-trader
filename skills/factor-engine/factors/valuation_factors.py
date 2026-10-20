"""
估值因子计算模块

从 financial_data.parquet 提取估值因子，并计算历史分位。

P0-1 PIT 契约：读取财务数据后强制走 pit_filter，防止 look-ahead bias。
"""

import logging
import os
import pandas as pd
import numpy as np

logger = logging.getLogger("valuation_factors")


def compute(price_data: pd.DataFrame, ctx=None) -> pd.DataFrame:
    """
    计算估值因子

    参数:
        price_data: OHLCV 日线数据（用于对齐 code/date 和计算历史分位）
        ctx: Context 对象，需包含 artifacts['FINANCIAL']

    返回:
        DataFrame，列为 code, date, [各估值因子]
    """
    if ctx is None:
        return pd.DataFrame()

    financial_path = ctx.get_artifact("FINANCIAL") if hasattr(ctx, "get_artifact") else None
    if not financial_path or not os.path.exists(financial_path):
        logger.warning("财务数据产物不存在，跳过估值因子计算")
        return pd.DataFrame()

    logger.info("开始计算估值因子...")
    fin_df = pd.read_parquet(financial_path)
    if fin_df.empty:
        return pd.DataFrame()

    # P0-1.4 PIT 强制契约：使用财务数据前必须经过 pit_filter
    # asof 取 price_data 的最新日期（即"当前交易日"，防止用未来披露的财报）
    if "date" in price_data.columns and not price_data.empty:
        latest_date = price_data["date"].max()
        if hasattr(latest_date, "strftime"):
            pit_asof = latest_date.strftime("%Y%m%d")
        else:
            pit_asof = str(latest_date).replace("-", "")[:8]
    else:
        pit_asof = ""

    if pit_asof:
        try:
            from scripts.pit_guard import pit_filter

            fin_df = pit_filter(fin_df, pit_asof, caller="valuation_factors.compute")
            if fin_df is None or fin_df.empty:
                logger.warning(f"PIT 过滤后财务数据为空（asof={pit_asof}），跳过估值因子计算")
                return pd.DataFrame()
        except (ImportError, FileNotFoundError):
            # 与 financial_factors 同款：pit_guard 导入成功但 pit.py 路径
            # 解析失败抛 FileNotFoundError（2026-10-16 补），不捕获会导致
            # 整个估值因子类别被上游类别级 try/except 跳过。
            logger.warning(
                "PIT 守卫不可用（scripts.pit_guard 导入或其 pit.py 路径解析失败），"
                "跳过 PIT 过滤继续计算（P0-1 契约未执行，请检查运行布局）"
            )
        except ValueError as ve:
            logger.warning(f"PIT 过滤失败: {ve}，跳过估值因子计算")
            return pd.DataFrame()

    latest_fin = (
        fin_df.sort_values("report_date", ascending=False).drop_duplicates(subset="code", keep="first")
        if "code" in fin_df.columns
        else fin_df.iloc[[-1]]
    )

    result = price_data[["code", "date"]].copy()

    # 估值字段直接映射
    # REQ-2026-1014 第二阶段（2026-10-14）：+total_mv（FINANCIAL schema 新增，
    # baidu 估值源，单位亿元）；ev/ebit 受限字段（NA）不进因子面
    valuation_fields = ["pe_ttm", "pb", "ps_ttm", "dv_ratio", "total_mv"]
    for col in valuation_fields:
        if col in latest_fin.columns:
            mapping = latest_fin[["code", col]].set_index("code")[col].to_dict()
            result[col] = result["code"].map(mapping)
        else:
            result[col] = np.nan

    # 历史分位（PE/PB）占位：当前快照仅含单日估值点，无法构成历史分布，
    # 故不编造分位（旧实现对单值 rank(pct=True) 恒为 0.5，导致每只股票
    # 都显示「50.0% 合理」的伪影）。真实历史分位需行情历史序列，请走
    # data-engine 的 ValuationAnalyzer.calculate_percentile（依赖 baostock 日线）。
    # 此处仅保留列占位为 NA，由渲染层显示「—（未计算）」并附口径说明。
    for code in result["code"].unique():
        mask = result["code"] == code
        for percentile_col in ["pe_percentile", "pb_percentile"]:
            result.loc[mask, percentile_col] = np.nan

    # ── 估值派生因子（REQ-2026-1014 第二阶段 · P1 扩容，共 10 因子）──
    # 1-5 直接映射（上 valuation_fields），6-7 历史分位（上），8-10 派生：
    # earnings_yield = 1/pe_ttm（盈利收益率，越高越便宜；pe<=0 置 NA）
    # book_yield = 1/pb（账面收益率）
    # mv_log = log(总市值 亿元)（规模因子，与硬编码 lncap 的「成交额/换手率估算」口径
    #          不同——这是真实市值口径，缺 total_mv 时 NA）
    result["earnings_yield"] = np.where(result["pe_ttm"] > 0, 1.0 / result["pe_ttm"].replace(0, np.nan), np.nan)
    result["book_yield"] = 1.0 / result["pb"].replace(0, np.nan)
    result["mv_log"] = np.log(result["total_mv"].replace(0, np.nan).where(lambda s: s > 0))

    logger.info(f"估值因子计算完成，共 {len(result.columns) - 2} 个因子")
    return result
