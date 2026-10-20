"""
因子类别开关配置

控制哪些因子类别启用，声明依赖的数据产物。
factor-engine 的 run() 按此配置调度各类因子模块。

统一类别枚举（REQ-2026-1014 第二阶段 · 因子库 P1 扩容，2026-10-14）：
新增因子的 category 一律取自 FACTOR_CATEGORY_ENUM，防第四套分类膨胀
（三套未接线资产 47/44/8 各带私有枚举，接线时统一映射到本枚举）。
"""

import os

# 统一类别枚举（canonical set）：类别键 → 中文说明
FACTOR_CATEGORY_ENUM = {
    "momentum": "动量/趋势",
    "reversal": "反转",
    "volatility": "波动率",
    "volume": "成交量/额",
    "technical": "技术指标",
    "money_flow": "资金流向",
    "valuation": "估值",
    "financial": "财务质量",
    "shareholder": "股东结构",
    "dragon_tiger": "龙虎榜",
    "capital_flow": "资金面（capital_flow 类别，主力/北向）",
    "trend": "趋势强度（ma_ratio/rsi 等趋势度量）",
    "quality": "盈利质量（PIT 演示类，delay>0）",
    "pattern": "形态/统计套利",
    "general": "通用（未归类）",
}

FACTOR_CATEGORIES = {
    "momentum": {
        "enabled": True,
        "module": "engine.compute_a_share_factors",
        "requires": "price_data",
        "description": "动量/反转/量价/波动率/资金流代理因子（硬编码在 FactorEngine 中）",
    },
    "technical": {
        "enabled": True,
        "module": "factors.technical_factors",
        "requires": "price_data",
        "description": "技术指标因子：MACD/RSI/KDJ/BOLL/MA/WR/CCI/OBV",
    },
    "financial": {
        "enabled": True,
        "module": "factors.financial_factors",
        "requires": "FINANCIAL",
        "description": "财务因子：ROE/ROA/毛利率/净利率/增速/偿债能力",
    },
    "valuation": {
        "enabled": True,
        "module": "factors.valuation_factors",
        "requires": "FINANCIAL",
        "description": "估值因子：PE/PB/PS/股息率 + 历史分位",
    },
    "capital_flow": {
        "enabled": True,
        "module": "factors.capital_flow_factors",
        "requires": "CAPITAL_FLOW",
        "description": "资金面因子：主力净流入/北向资金",
    },
    "dragon_tiger": {
        "enabled": True,
        "module": "factors.dragon_tiger_factors",
        "requires": "DRAGON_TIGER",
        "description": "龙虎榜因子：上榜次数/净买入额",
    },
    "shareholder": {
        "enabled": True,
        "module": "factors.shareholder_factors",
        "requires": "SHAREHOLDER",
        "description": "股东结构因子：持股变动/集中度",
    },
    # ── REQ-2026-1014 第二阶段（2026-10-14）：未接线资产接入生产调度 ──
    # ta_library：talib_calculator 已注册的 89 个 TA 因子（此前 calculator 从未被
    # engine.run 消费=死代码），经 factors/ta_library_factors.py 接线，ta_ 前缀隔离。
    # ⚠️ 重型类别默认关闭（2026-10-14 用户反馈采纳，见文件尾 FACTOR_HEAVY 说明）：
    # 三类合计全量计算 10+ 分钟，FACTOR_HEAVY=1 重开。
    "ta_library": {
        "enabled": False,
        "module": "factors.ta_library_factors",
        "requires": "price_data",
        "description": "TA 技术指标库（talib_calculator 89 因子全量，ta_ 前缀；"
        "FACTOR_BACKEND 选择 talib/pandas_ta，不可用时类别级跳过）",
    },
    # alpha101：WorldQuant 83 条可译公式（101-18 条 IndNeutralize 依赖 GICS 分类不译），
    # 原文对照转录（arXiv:1601.00991v3 全文提取），wq_101_ 前缀，wide 两阶段管线。
    "alpha101": {
        "enabled": False,
        "module": "factors.alpha101_factors",
        "requires": "price_data",
        "description": "WorldQuant Alpha101（83 条可译公式，wq_101_<编号> 前缀；"
        "需 amount 列派生 vwap/Adv；IndNeutralize 18 条见 EXCLUDED_INDNEUTRALIZE）",
    },
    # legacy_libs：三套存量库统一接线（a158_ 47 + alib_ 44 + v2_ 8 = 99 列），
    # 与硬编码 12 因子同名不同实现的列经前缀隔离。
    "legacy_libs": {
        "enabled": False,
        "module": "factors.legacy_libs_factors",
        "requires": "price_data",
        "description": "存量因子库统一接线（a158_ Alpha158 47 / alib_ 表达式库 44 / "
        "v2_ 注册表 8；前缀隔离防撞列；单库失败不阻断）",
    },
}


# ── FACTOR_HEAVY：重型因子类别开关（2026-10-14 用户反馈采纳）──────────────
# 三类重型因子（ta_library 89 因子 / alpha101 83 公式 / legacy_libs 99 列）
# 全量计算耗时 10+ 分钟，压垮默认路径可用性；默认关闭后默认运行降至 ~5 分钟。
# 设 FACTOR_HEAVY=1（或 true/yes）重开全部三类；普通类别不受本开关影响。
HEAVY_CATEGORIES = ("ta_library", "alpha101", "legacy_libs")
_HEAVY_ENABLED = os.environ.get("FACTOR_HEAVY", "").strip().lower() in ("1", "true", "yes")
if _HEAVY_ENABLED:
    for _cat in HEAVY_CATEGORIES:
        FACTOR_CATEGORIES[_cat]["enabled"] = True
