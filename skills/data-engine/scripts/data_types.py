"""
数据类型注册表

定义所有数据类型及其元数据，用于按数据类型粒度的独立降级。
每种数据类型独立遍历优先级链，互不影响。

分类体系（2026-08-16 对齐行业标准，三阶段实施 P1/P2/P3）：
  - group（数据分组）：basic（基础）/ market（行情）/ financial（财务）/ reference（参考）
  - instrument_types（适用标的类型）：stock（股票，默认）/ index（指数）/ future（期货）/ option（期权）
  旧键 daily/financial/capital_flow/dragon_tiger/shareholder 全部保留，method_name 不变，管线零改动。
  新增 11 个 P0 叶子项元数据（basic_*/market_*/ref_*）：P1 定义元数据，P2 补齐取数实现
  （除 market_kline/market_realtime/financial_report 复用既有通道外，其余 8 项均经 westock CLI 实测落地）。

   REQ-CITONG-RESUME 第二批迁移前置（2026-09-02）再补 7 项 westock 可覆盖 data_type（16 → 23）：
   market_breadth / macro_yield_curve / macro_money_rate / macro_event / macro_economic /
   fx_list / fx_kline。取数全部经 westock CLI 子进程通道（npx），零新依赖。
   分类口径说明：宏观/外汇/全市场宽度均非个股维度，而 INSTRUMENT_TYPES 当前仅
   stock/index/future/option 四枚举、无 macro/fx 取值，故统一登记为市场级 index；
   扩展该枚举属分类体系调整，已作为 finding 上报（本轮不擅自改枚举）。

   REQ-CITONG-RESUME 涨停池补数据（2026-09-02）再补 1 项（23 → 24）：market_limit_up_pool。
   走 **akshare**（东财 zt_pool 五池：涨停/昨日涨停/强势/炸板/跌停），不占 westock 通道；
   akshare 已在 requirements.txt（IC-031 默认免费链内置档位），零新依赖。

   REQ-2026-1014 数据域扩展 v1.1 批次（2026-10-14）再补 5 项（24 → 29）：D3 ETF/基金域
   4 项 + D4 行业/概念成分股 1 项。走 **akshare fund_* / stock_board_*（东财）** 与
   **baostock query_daily_history_k_ETF**（ETF 快照降级源），零新 pip 依赖。
   分类口径说明：基金/板块均非 stock 枚举维度，而 INSTRUMENT_TYPES 当前仅
   stock/index/future/option 四枚举（同 REQ-CITONG-RESUME 宏观/外汇先例，扩展枚举属
   分类体系调整不擅自改），统一登记为 index 市场级。

"""

from dataclasses import dataclass, field
from typing import Dict, List


@dataclass
class DataTypeMeta:
    """数据类型元数据"""

    name: str  # 数据类型标识：daily/financial/capital_flow/...
    display_name: str  # 中文名
    method_name: str  # 适配器方法名：get_daily/get_financial/get_capital_flow/...
    artifact_filename: str  # 落盘文件名
    artifact_key: str  # ctx.artifacts 中的键名
    allow_synthetic: bool  # 是否允许模拟数据兜底
    required: bool  # 是否为管线必需（缺失则报错）
    description: str  # 描述
    # —— 分类体系维度（2026-08-16 对齐行业标准，P1 先行落地）——
    group: str = "market"  # basic/market/financial/reference（数据分组）
    instrument_types: List[str] = field(default_factory=lambda: ["stock"])  # 适用标的类型：stock/index/future/option


# ── 行情周期维度（REQ-2026-08-15 行情全粒度接入）──────────────
# 标准化 K 线周期类型。适配器 get_kline(period=...) 接受以下取值；
# 各数据源底层映射见 adapters/*_adapter.py 的 _PERIOD_FREQ 表。
# 实证（2026-08-16 经 npx westock-data-skillhub@1.0.5 kline sh600519 --period <p> 实测，锚点 600519）：
#   westock 真实支持 m1/m5/m15/m30/m60/m120/day/week/month/season/year 共 10 种粒度，
#   其中分钟级仅 A 股个股支持；m250 不存在（westock 对应别名为 m120），故本集以 m120 取代 m250。
#   分钟/周/月/季/年线均由 westock CLI 真实交付，不再依赖 baostock/akshare 兜底。
KLINE_PERIODS: set = {
    "m1",
    "m5",
    "m15",
    "m30",
    "m60",
    "m120",
    "day",
    "week",
    "month",
    "season",
    "year",
}

# 周期 → 人类可读中文（用于日志/报告）
PERIOD_DISPLAY: dict = {
    "m1": "1分钟",
    "m5": "5分钟",
    "m15": "15分钟",
    "m30": "30分钟",
    "m60": "60分钟",
    "m120": "120日线",
    "day": "日线",
    "week": "周线",
    "month": "月线",
    "season": "季线",
    "year": "年线",
}

# 复权方式 → 标准化取值（与 get_daily 对齐：qfq 前复权 / hfq 后复权 / '' 不复权）
ADJUST_MODES: set = {"qfq", "hfq", ""}

# 标准化 K 线返回契约列（get_kline / get_daily 均归一化到此）
KLINE_CONTRACT_COLS: list = [
    "code",
    "date",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "amount",
]

# 标的类型标准化取值（Phase 3 显式 asset_type 维度；当前经 symbol 前缀隐式编码）
INSTRUMENT_TYPES: set = {"stock", "index", "future", "option"}

# 数据分组标准化取值（对齐行业标准四类）
DATA_GROUPS: set = {"basic", "market", "financial", "reference"}


# 所有数据类型注册（29 项：5 旧键 + 11 P0 叶子项 + 7 项 REQ-CITONG-RESUME 新增
#                        + 1 项涨停池 + 5 项 REQ-2026-1014 数据域扩展）
# 旧键（daily/financial/capital_flow/dragon_tiger/shareholder）保留，group 按 Jobs 口径归类。
DATA_TYPES: Dict[str, DataTypeMeta] = {
    # ===================== 行情 market =====================
    "daily": DataTypeMeta(
        name="daily",
        display_name="日线行情",
        method_name="get_daily",
        artifact_filename="cleaned_data.parquet",
        artifact_key="DATA",
        allow_synthetic=True,
        required=True,
        description="OHLCV 日线行情，管线必需数据",
        group="market",
        instrument_types=["stock", "index"],
    ),
    "capital_flow": DataTypeMeta(
        name="capital_flow",
        display_name="资金面数据",
        method_name="get_capital_flow",
        artifact_filename="capital_flow.parquet",
        artifact_key="CAPITAL_FLOW",
        allow_synthetic=False,
        required=False,
        description="主力资金流向、北向资金",
        group="reference",
        instrument_types=["stock"],
    ),
    "dragon_tiger": DataTypeMeta(
        name="dragon_tiger",
        display_name="龙虎榜数据",
        method_name="get_dragon_tiger",
        artifact_filename="dragon_tiger.parquet",
        artifact_key="DRAGON_TIGER",
        allow_synthetic=False,
        required=False,
        description="龙虎榜上榜明细",
        group="reference",
        instrument_types=["stock"],
    ),
    "dragon_tiger_detail": DataTypeMeta(
        name="dragon_tiger_detail",
        display_name="龙虎榜席位明细",
        method_name="get_dragon_tiger_detail",
        artifact_filename="dragon_tiger_detail.parquet",
        artifact_key="DRAGON_TIGER_DETAIL",
        allow_synthetic=False,
        required=False,
        description="龙虎榜单日逐席位明细（前五营业部名称+买卖金额；候选日按日线涨跌幅/换手/振幅启发式反推，2026-10-19 用户反馈 P2 增强）",
        group="reference",
        instrument_types=["stock"],
    ),
    "shareholder": DataTypeMeta(
        name="shareholder",
        display_name="股东结构数据",
        method_name="get_shareholder",
        artifact_filename="shareholder_data.parquet",
        artifact_key="SHAREHOLDER",
        allow_synthetic=False,
        required=False,
        description="十大股东、持股变动",
        group="reference",
        instrument_types=["stock"],
    ),
    # ===================== 财务 financial =====================
    "financial": DataTypeMeta(
        name="financial",
        display_name="财务数据",
        method_name="get_financial",
        artifact_filename="financial_data.parquet",
        artifact_key="FINANCIAL",
        allow_synthetic=False,
        required=False,
        description="PE/PB/ROE/毛利率等财务指标",
        group="financial",
        instrument_types=["stock", "index"],
    ),
    # ===================== 基础 basic（P0 叶子项，Phase 2 补实现）=====================
    "basic_stock_list": DataTypeMeta(
        name="basic_stock_list",
        display_name="股票列表",
        method_name="get_stock_list",
        artifact_filename="stock_list.parquet",
        artifact_key="STOCK_LIST",
        allow_synthetic=False,
        required=False,
        description="股票列表（westock connect 陆股通标的聚合，约 2k+；全量回退 local）",
        group="basic",
        instrument_types=["stock"],
    ),
    "basic_stock_info": DataTypeMeta(
        name="basic_stock_info",
        display_name="股票基本信息",
        method_name="get_stock_info",
        artifact_filename="stock_info.parquet",
        artifact_key="STOCK_INFO",
        allow_synthetic=False,
        required=False,
        description="个股基本信息（行业/上市日期/总股本等，westock profile）",
        group="basic",
        instrument_types=["stock"],
    ),
    "basic_trade_calendar": DataTypeMeta(
        name="basic_trade_calendar",
        display_name="交易日历",
        method_name="get_trade_calendar",
        artifact_filename="trade_calendar.parquet",
        artifact_key="TRADE_CALENDAR",
        allow_synthetic=False,
        required=False,
        description="交易日历（开市/休市标记，westock trade-calendar）",
        group="basic",
        instrument_types=["stock", "index", "future", "option"],
    ),
    "basic_adjust_factor": DataTypeMeta(
        name="basic_adjust_factor",
        display_name="复权因子",
        method_name="get_adj_factor",
        artifact_filename="adjust_factor.parquet",
        artifact_key="ADJUST_FACTOR",
        allow_synthetic=False,
        required=False,
        description="复权因子（qfq/raw 价反算，westock kline --fq）",
        group="basic",
        instrument_types=["stock"],
    ),
    # ===================== 行情扩展 market（P0 叶子项）=====================
    "market_kline": DataTypeMeta(
        name="market_kline",
        display_name="K线行情",
        method_name="get_kline",
        artifact_filename="kline.parquet",
        artifact_key="KLINE",
        allow_synthetic=False,
        required=False,
        description="多周期 K 线（m1~m120/day/week/month/season/year，westock kline）",
        group="market",
        instrument_types=["stock", "index"],
    ),
    "market_realtime": DataTypeMeta(
        name="market_realtime",
        display_name="实时行情",
        method_name="get_realtime_quote",
        artifact_filename="realtime_quote.parquet",
        artifact_key="REALTIME_QUOTE",
        allow_synthetic=False,
        required=False,
        description="实时快照（最新价/买卖盘/涨跌幅，westock qt.gtimg.cn）",
        group="market",
        instrument_types=["stock", "index"],
    ),
    # ===================== 涨停池 market（REQ-CITONG-RESUME 第二批，akshare）=====================
    # 走 akshare（东财 zt_pool 五池）而非 westock：westock 无涨停池通道。
    # 历史与题材两条能力边界见 adapters/akshare_adapter.get_limit_up_pool 文档字符串。
    # 而 akshare 是 IC-031 默认免费链已内置档位（零新依赖）。
    "market_limit_up_pool": DataTypeMeta(
        name="market_limit_up_pool",
        display_name="涨停池/打板情绪",
        method_name="get_limit_up_pool",
        artifact_filename="market_limit_up_pool.parquet",
        artifact_key="MARKET_LIMIT_UP_POOL",
        allow_synthetic=False,
        required=False,
        description="涨停/昨日涨停/强势/炸板/跌停 五池全市场快照（连板数·封板资金·炸板次数·封成比·炸板率，"
        "akshare stock_zt_pool_em；无 symbol 维度，落 all.parquet）。"
        "边界：历史仅约 2-3 周不可回测；无题材标签，仅申万行业",
        group="market",
        instrument_types=["index"],
    ),
    # ===================== 财务扩展 financial（P0 叶子项）=====================
    "financial_report": DataTypeMeta(
        name="financial_report",
        display_name="财报数据",
        method_name="get_financial_report",
        artifact_filename="financial_report.parquet",
        artifact_key="FINANCIAL_REPORT",
        allow_synthetic=False,
        required=False,
        description="三大报表（利润表/资产负债表/现金流，复用 westock finance）",
        group="financial",
        instrument_types=["stock", "index"],
    ),
    # ===================== 参考 reference（P0 叶子项，Phase 2 已实测落地）=====================
    "ref_dividend": DataTypeMeta(
        name="ref_dividend",
        display_name="分红派息",
        method_name="get_dividend",
        artifact_filename="dividend.parquet",
        artifact_key="DIVIDEND",
        allow_synthetic=False,
        required=False,
        description="分红派息记录（预案/实施/除权除息，westock dividend list）",
        group="reference",
        instrument_types=["stock"],
    ),
    "ref_suspend_resume": DataTypeMeta(
        name="ref_suspend_resume",
        display_name="停复牌",
        method_name="get_suspend_resume",
        artifact_filename="suspend_resume.parquet",
        artifact_key="SUSPEND_RESUME",
        allow_synthetic=False,
        required=False,
        description="停复牌事件（停牌原因/预计复牌日，westock suspension）",
        group="reference",
        instrument_types=["stock"],
    ),
    "ref_locked_shares": DataTypeMeta(
        name="ref_locked_shares",
        display_name="限售解禁",
        method_name="get_locked_shares",
        artifact_filename="locked_shares.parquet",
        artifact_key="LOCKED_SHARES",
        allow_synthetic=False,
        required=False,
        description="限售股解禁安排（解禁日/解禁数量，westock calendar lockup_release）",
        group="reference",
        instrument_types=["stock"],
    ),
    "ref_forecast": DataTypeMeta(
        name="ref_forecast",
        display_name="业绩预告",
        method_name="get_forecast",
        artifact_filename="forecast.parquet",
        artifact_key="FORECAST",
        allow_synthetic=False,
        required=False,
        description="业绩预告（EPS 区间，westock calendar financial_report）",
        group="reference",
        instrument_types=["stock"],
    ),
    # ===================== 市场宽度 market（REQ-CITONG-RESUME：LittleStar S3 大盘画像）=====================
    "market_breadth": DataTypeMeta(
        name="market_breadth",
        display_name="市场宽度/大盘画像",
        method_name="get_market_breadth",
        artifact_filename="market_breadth.parquet",
        artifact_key="MARKET_BREADTH",
        allow_synthetic=False,
        required=False,
        description="全市场涨跌/涨跌停/停牌家数 + 两市成交额（westock changedist + market-overview "
        "--type updown,trade；无 symbol 维度，落 all.parquet）",
        group="market",
        instrument_types=["index"],
    ),
    # ===================== 宏观 reference（REQ-CITONG-RESUME：GY 主线）=====================
    "macro_yield_curve": DataTypeMeta(
        name="macro_yield_curve",
        display_name="国债收益率曲线",
        method_name="get_macro_yield_curve",
        artifact_filename="macro_yield_curve.parquet",
        artifact_key="MACRO_YIELD_CURVE",
        allow_synthetic=False,
        required=False,
        description="中债国债收益率曲线（6M/1Y~30Y 各期限 YTM，westock macro indicator cn_yield_curve "
        "--start/--end 年份区间；无 symbol 维度）",
        group="reference",
        instrument_types=["index"],
    ),
    "macro_money_rate": DataTypeMeta(
        name="macro_money_rate",
        display_name="货币市场利率",
        method_name="get_macro_money_rate",
        artifact_filename="macro_money_rate.parquet",
        artifact_key="MACRO_MONEY_RATE",
        allow_synthetic=False,
        required=False,
        description="货币市场资金成本（SHIBOR 各期限 + 银行间质押式回购 R/FR/FDR/GC，"
        "westock macro indicator cn_fundcost --start/--end 年份区间；无 symbol 维度）",
        group="reference",
        instrument_types=["index"],
    ),
    "macro_event": DataTypeMeta(
        name="macro_event",
        display_name="宏观事件日历",
        method_name="get_macro_event",
        artifact_filename="macro_event.parquet",
        artifact_key="MACRO_EVENT",
        allow_synthetic=False,
        required=False,
        description="宏观事件与期限利差形态（cn_lpr/cn_caixin_pmi 为事件型 schema，cn_term_spread 为曲线形态快照；"
        "westock macro indicator <短名> --date，独立分支解析；无 symbol 维度）",
        group="reference",
        instrument_types=["index"],
    ),
    "macro_economic": DataTypeMeta(
        name="macro_economic",
        display_name="宏观经济指标",
        method_name="get_macro_economic",
        artifact_filename="macro_economic.parquet",
        artifact_key="MACRO_ECONOMIC",
        allow_synthetic=False,
        required=False,
        description="宏观经济核心指标（cn_gdp 季度 / cn_cpi_ppi 月度 / cn_pmi 月度，"
        "westock macro indicator <短名> --start/--end 年份区间；无 symbol 维度）",
        group="reference",
        instrument_types=["index"],
    ),
    # ===================== 外汇 fx（REQ-CITONG-RESUME）=====================
    "fx_list": DataTypeMeta(
        name="fx_list",
        display_name="外汇品种清单",
        method_name="get_forex_list",
        artifact_filename="fx_list.parquet",
        artifact_key="FOREX_LIST",
        allow_synthetic=False,
        required=False,
        description="外汇品种清单（代码/名称，westock forex list；无 symbol 维度，落 all.parquet）",
        group="basic",
        instrument_types=["index"],
    ),
    "fx_kline": DataTypeMeta(
        name="fx_kline",
        display_name="外汇K线",
        method_name="get_forex_kline",
        artifact_filename="fx_kline.parquet",
        artifact_key="FOREX_KLINE",
        allow_synthetic=False,
        required=False,
        description="外汇 K 线（fx* 品种代码，仅支持 --limit 不支持 --start/--end，"
        "复用 westock kline 通道；按 symbol 分文件缓存）",
        group="market",
        instrument_types=["index"],
    ),
    # ===================== D3 ETF/基金（REQ-2026-1014 v1.1 数据批次）=====================
    # 走 akshare fund_*（东财/天天基金）为主源；fund_etf_list 另挂 baostock
    # query_daily_history_k_ETF 降级源（date 语义=某日全市场 ETF 快照，introspect 实测）。
    # 与 daily 的 ETF 兼容分支（akshare_adapter._is_etf_code）分工：那是「股票池混入
    # ETF 代码」的兼容路径；本组是显式基金域（代码宇宙/净值/排名），供报告与选基消费。
    "fund_etf_list": DataTypeMeta(
        name="fund_etf_list",
        display_name="场内基金列表",
        method_name="get_fund_etf_list",
        artifact_filename="fund_etf_list.parquet",
        artifact_key="FUND_ETF_LIST",
        allow_synthetic=False,
        required=False,
        description="场内基金（ETF/LOF）全市场列表+行情快照（代码/名称/最新价/涨跌幅/成交额，"
        "akshare fund_etf_spot_em 主源，baostock query_daily_history_k_ETF 按日全市场快照降级源；"
        "无 symbol 维度，落 all.parquet）",
        group="basic",
        instrument_types=["index"],
    ),
    "fund_etf_kline": DataTypeMeta(
        name="fund_etf_kline",
        display_name="场内基金K线",
        method_name="get_fund_etf_kline",
        artifact_filename="fund_etf_kline.parquet",
        artifact_key="FUND_ETF_KLINE",
        allow_synthetic=False,
        required=False,
        description="场内基金日线行情（OHLCV+涨跌幅/换手率，akshare fund_etf_hist_em，"
        "支持 qfq/hfq 复权；按 symbol 分文件缓存；仅 5/15 开头沪市与 159 开头深市代码）",
        group="market",
        instrument_types=["index"],
    ),
    "fund_etf_nav": DataTypeMeta(
        name="fund_etf_nav",
        display_name="场内基金净值",
        method_name="get_fund_etf_nav",
        artifact_filename="fund_etf_nav.parquet",
        artifact_key="FUND_ETF_NAV",
        allow_synthetic=False,
        required=False,
        description="场内基金净值历史（单位净值/累计净值/IOPV/基金折价率，akshare fund_etf_fund_info_em，"
        "按 symbol+日期区间；按 symbol 分文件缓存）",
        group="market",
        instrument_types=["index"],
    ),
    "fund_open_nav": DataTypeMeta(
        name="fund_open_nav",
        display_name="开放基金净值排名",
        method_name="get_fund_open_nav",
        artifact_filename="fund_open_nav.parquet",
        artifact_key="FUND_OPEN_NAV",
        allow_synthetic=False,
        required=False,
        description="场外开放基金净值/区间收益排名快照（2 万+只：单位净值/累计净值/日增长率/"
        "近1周~近3年区间收益，akshare fund_open_fund_rank_em symbol=全部 一次全量；"
        "无 symbol 维度，落 all.parquet；T+1 更新，不含场内 ETF）",
        group="basic",
        instrument_types=["index"],
    ),
    # ===================== D4 行业/概念成分股（REQ-2026-1014 v1.1 数据批次）=====================
    # 走 akshare 东财板块 4 接口（行业/概念 目录+成分）+ stock_sector_spot（新浪板块行情，
    # 目录接口失败时的行情兜底位，口径差异见 adapter docstring）。
    # 消费面：factor-engine 行业中性化（README L150 已声明能力的成分数据基础）。
    # ⚠️ 标准管线默认只取行业板块全量成分（86 板块×1 请求量级）；概念板块 400+ 个，
    #    全量逐板块取数不可行，概念成分经显式调用 get_industry_constituent(board_type="concept",
    #    board_names=[...]) 走（缓存按 board_type 分段，见 GLOBAL_CACHE_TYPES 备注）。
    "industry_constituent": DataTypeMeta(
        name="industry_constituent",
        display_name="行业/概念成分股",
        method_name="get_industry_constituent",
        artifact_filename="industry_constituent.parquet",
        artifact_key="INDUSTRY_CONSTITUENT",
        allow_synthetic=False,
        required=False,
        description="行业/概念板块成分股明细（board_type=industry 默认行业全量；成分具时点性，"
        "落 as-of 日期；akshare stock_board_{industry,concept}_{name,cons}_em 四接口，"
        "目录行情列由 stock_sector_spot 兜底；无 symbol 维度，落 all.parquet）",
        group="reference",
        instrument_types=["index"],
    ),
}


# 旧键 → 新键 兼容映射（Phase 2 前保留，供旧管线引用；新代码直接用新键）
# 说明：daily/financial/capital_flow/dragon_tiger/shareholder 在 P1 中已作为正式键保留，
# 此处映射仅作显式文档化，不引入额外别名键，避免双份维护。
LEGACY_KEY_MAP: Dict[str, str] = {}
