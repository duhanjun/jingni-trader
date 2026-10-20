"""
全局配置文件
所有路径、后端选择、风控阈值等集中管理
"""

import os

# ── 工作目录 ──────────────────────────────
WORK_DIR = os.environ.get("QUANT_WORK_DIR", "./workspace")
DATA_DIR = os.path.join(WORK_DIR, "data")
FACTOR_DIR = os.path.join(WORK_DIR, "factors")
MODEL_DIR = os.path.join(WORK_DIR, "models")
BACKTEST_DIR = os.path.join(WORK_DIR, "backtest_results")
PORTFOLIO_DIR = os.path.join(WORK_DIR, "portfolio")
REPORT_DIR = os.path.join(WORK_DIR, "reports")
LOG_DIR = os.path.join(WORK_DIR, "logs")
ARCHIVE_DIR = os.path.join(WORK_DIR, "archives")

# ── 多后端选择 ────────────────────────────
# 可选: tushare / baostock / akshare / xtquant / gm
DATA_BACKEND = os.environ.get("DATA_BACKEND", "tushare")

# 仅 native 可用：回测引擎为纯 pandas/numpy 原生实现，全仓无 rqalpha / backtrader / gm
# 分支的加载与分发代码（2026-08-28 复核确认）。此处保留变量仅为兼容旧配置的读取，
# 设为其他值不会切换任何后端、也不会报错——属**无消费方的兼容变量**，勿据此认为
# 存在多回测框架支持。
BACKTEST_BACKEND = os.environ.get("BACKTEST_BACKEND", "native")

# 可选: xtquant / gm
TRADE_BACKEND = os.environ.get("TRADE_BACKEND", "xtquant")

# ── 因子计算后端 ──────────────────────────
# 可选: talib / pandas_ta
FACTOR_BACKEND = os.environ.get("FACTOR_BACKEND", "pandas_ta")

# ── A股市场配置 ────────────────────────────
A_SHARE_COMMISSION_RATE = 0.00025  # 佣金 万2.5
A_SHARE_STAMP_TAX = 0.001  # 印花税 千1（卖出）
A_SHARE_MIN_COMMISSION = 5.0  # 最低佣金 5元
A_SHARE_MIN_LOT = 100  # 最小交易单位
A_SHARE_T_PLUS_1 = True  # T+1 交易

# ── 回测参数（兼容子 Skill）────────────────
INIT_CAPITAL = 1000000.0  # 初始资金 100万
COMMISSION_RATE = 0.00025  # 交易佣金（万分之2.5）
MIN_COMMISSION = 5.0  # 最低佣金
STAMP_TAX_RATE = 0.001  # 印花税（千分之1）
TRANSFER_FEE_RATE = 0.00002  # 过户费（万分之0.2）
SLIPPAGE = 0.0001  # 滑点（万分之1）
BENCHMARK = "000300.SH"  # 基准指数（沪深300）
RISK_FREE_RATE = 0.03  # 无风险利率（3%）

# ── 风控阈值 ──────────────────────────────
MAX_DAILY_LOSS_RATIO = 0.03  # 单日最大亏损 3%
MAX_SINGLE_STOCK_WEIGHT = 0.10  # 单票最大持仓 10%
MAX_INDUSTRY_DEVIATION = 0.05  # 行业偏离基准 ±5%
NEW_STOCK_EXCLUDE_DAYS = 60  # 新股保护期

# ── 阶段产物缓存新鲜度（OPEN-2026-0828-10 二期，2026-08-29）──────────
# 任务指纹校验回答的是「这份产物是不是本任务产的」；本阈值回答的是
# 「即使是本任务产的，它是否已经过期」。二者是串联的两道闸，缺一不可：
# 仅有指纹时，同一任务一年前的产物仍会被当作有效缓存复用。
#
# 取值语义：产物 mtime 距今超过 N 天 → 视为陈旧，指纹即使匹配也不命中，走重算。
#   - 默认 30 天（Damon 2026-08-29 拍板）：初版工程建议值为 7 天，经 Damon 裁定放宽
#     到 30 天——回测/因子类产物在月级尺度上仍具复用价值，7 天过短会导致大量无谓重算。
#   - env 覆盖：QUANT_CACHE_MAX_AGE_DAYS
#   - 关闭新鲜度校验：设为 0 或负数（<=0 即禁用，仅指纹一道闸，等同 2026-08-29 之前的行为）
# 注：判定用产物文件自身的 mtime，不依赖 sidecar 的 written_at——sidecar 可能
# 缺失（存量产物），而 mtime 恒存在。
# 注：默认值由 tests/master/test_cache_fingerprint_scope.py::test_default_threshold_is_thirty_days
# 锚定（防再次被悄悄改回）：修改本默认值须同步改该用例。
CACHE_MAX_AGE_DAYS = float(os.environ.get("QUANT_CACHE_MAX_AGE_DAYS", "30"))

# ── 数据采集参数 ──────────────────────────
DATA_FORMAT = "parquet"  # 数据格式：parquet / csv / hdf5
# 注：本文件 scripts/config.py 为历史遗留副本，主引擎实际消费 skills/data-engine/scripts/config.py
# （ADJUST_MODE 经环境变量 ADJUST_MODE 注入，默认 "qfq"）。下方常量已不被主引擎导入，属死配置，
# 为避免误导保留并修正注释口径：hfq=后复权，qfq=前复权（原注释前后复权标注相反，已订正）。
ADJUST_MODE = "hfq"  # 复权模式（死配置，不被主引擎消费）：hfq（后复权）/ qfq（前复权）/ None
CACHE_DIR = os.path.join(WORK_DIR, "cache")
MAX_MISSING_RATIO = 0.3  # 最大缺失比例

# ── 因子参数 ──────────────────────────────
IC_TYPE = "normal"  # IC类型：normal / rank
NEUTRALIZE_INDUSTRY = True  # 是否行业中性化
NEUTRALIZE_MARKET_CAP = True  # 是否市值中性化
QUANTILES = 5  # 分位数数量
MIN_IC = 0.02  # 最小IC阈值
MIN_IC_IR = 0.5  # 最小IC_IR阈值
MAX_CORRELATION = 0.7  # 最大因子相关性

# ── 模型训练参数 ──────────────────────────
MODEL_TYPE = "lightgbm"  # 模型类型：lightgbm / xgboost / catboost
OPTUNA_TRIALS = 50  # Optuna超参搜索次数
OPTUNA_TIMEOUT = 600  # Optuna超时时间（秒）
TRAIN_WINDOW_MONTHS = 36  # 训练窗口（月）
VALIDATION_WINDOW_MONTHS = 12  # 验证窗口（月）
TEST_WINDOW_MONTHS = 12  # 测试窗口（月）
PURGE_GAP_DAYS = 5  # 清洗期（天）
FORWARD_PERIOD = 1  # 前视期（天）
LABEL_TYPE = "return"  # 标签类型：return / classification
MLFLOW_TRACKING_URI = ""  # MLflow跟踪URI（可选）
MLFLOW_EXPERIMENT_NAME = "jingnitrader"  # MLflow实验名

# ── 组合优化参数（与 portfolio-risk-engine/scripts/config.py 保持一致）──
OPTIMIZATION_METHOD = "max_sharpe"  # 优化方法
ESTIMATION_PERIOD = 252  # 协方差估计周期（交易日）
MAX_TURNOVER = 0.30  # 最大换手率
COVARIANCE_METHOD = "ledoit_wolf"  # 协方差估计方法：ledoit_wolf / sample_cov / shrinkage
EXPECTED_RETURNS_METHOD = "ema_historical"  # 预期收益估计方法：ema_historical / mean_historical / capm_return
INDIVIDUAL_STOP_LOSS = 0.08  # 个股止损阈值
VAR_CONFIDENCE = 0.95  # VaR置信度
CVAR_CONFIDENCE = 0.95  # CVaR置信度
MIN_WEIGHT = 0.0  # 最小持仓权重（不可做空）

# ── 执行监控参数 ──────────────────────────
EXECUTION_DIR = os.path.join(WORK_DIR, "execution")
# 交易模式：paper（默认，模拟）/ live（实盘）。从环境变量读取，支持切换后端测试。
TRADE_MODE = os.environ.get("TRADE_MODE", "paper")
# ⚠️ P0-B/High-5（2026-08-28）：以下两项为**死配置**，无消费方，勿据此评估风险。
# 实际生效的风控阈值在 skills/execution-monitor-engine/scripts/config.py
# （MAX_SINGLE_ORDER_RATIO=0.10 / MAX_ORDER_FREQUENCY=2），单笔相差 5 倍。
# 保留原因：本模块还承担 xtquant_adapter 等模块的常量供给职责，删除需与 M 树
# 同步一并评估，超出 P0-B 范围。收敛方向以**生效侧为真**（根侧改引用 execution 侧）。
MAX_SINGLE_ORDER_RATIO = 0.02  # ⚠️ 死配置，无消费方；生效值见 execution 侧 = 0.10
MAX_ORDER_FREQUENCY = 5  # ⚠️ 死配置，无消费方；生效值见 execution 侧 = 2（笔/秒）
# F8（2026-08-31，OPEN-2026-0831-15）：本常量原名 AUDIT_LOG_PATH，与
# skills/execution-monitor-engine/scripts/config.py:84 的同名常量**取值不同**
# （那里 = <EXECUTION_DIR>/trade_log.jsonl，这里 = <LOG_DIR>/audit.log）。
# 「同名不同值」下照字面引用会引入新的路径错配，故改名并加 MASTER_ 前缀。
# 全仓 grep 确认：主 scripts 包内无任何消费方（唯一出现点即本行），改名不断链。
MASTER_AUDIT_LOG_PATH = os.path.join(LOG_DIR, "audit.log")
ACCOUNT_STATE_PATH = os.path.join(WORK_DIR, "account_state.json")
# 实盘交易后端配置（与 execution-monitor-engine 保持一致，从环境变量读取）。
# 主 scripts.config 补充这些常量，保证 xtquant_adapter 等 `from scripts.config import ...`
# 在子 skill scripts 包切换时不会因缺失而 ImportError。
XTQUANT_PATH = os.environ.get("XTQUANT_PATH", "")  # miniQMT userdata_mini 路径
XTQUANT_ACCOUNT = os.environ.get("XTQUANT_ACCOUNT", "")  # miniQMT 资金账号
GM_TOKEN = os.environ.get("GM_TOKEN", "")  # 掘金量化 token
GM_ACCOUNT_ID = os.environ.get("GM_ACCOUNT_ID", "")  # 掘金账户ID(终端获取)

# ── 报告生成参数 ──────────────────────────
REPORT_TITLE = "jingnitrader 回测报告"
REPORT_FORMAT = "html"  # 报告格式：html / pdf
INDUSTRY_STANDARD = "sw"  # 行业分类标准：sw（申万）/ zz（中信）
INCLUDE_TEARSHEET = True  # 是否包含完整绩效单页
INCLUDE_HEATMAP = True  # 是否包含因子收益热力图
INCLUDE_ATTRIBUTION = True  # 是否包含收益归因
INCLUDE_TRADES = True  # 是否包含交易记录
CHART_THEME = "plotly_white"  # 图表主题（plotly_white / plotly_dark）

# ── 数据库配置 ────────────────────────────
DATABASE_URL = os.environ.get("QUANT_DB_URL", f"sqlite:///{WORK_DIR}/quant.db")

# ── API 密钥（只从环境变量读取）────────────
TUSHARE_TOKEN = os.environ.get("TUSHARE_TOKEN", "")
GM_TOKEN = os.environ.get("GM_TOKEN", "")
XTQUANT_ACCOUNT = os.environ.get("XTQUANT_ACCOUNT", "")

# ── 自动创建目录 ──────────────────────────
for _dir in [WORK_DIR, DATA_DIR, FACTOR_DIR, MODEL_DIR, BACKTEST_DIR, PORTFOLIO_DIR, REPORT_DIR, LOG_DIR]:
    os.makedirs(_dir, exist_ok=True)
