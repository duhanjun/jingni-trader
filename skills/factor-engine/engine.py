"""
A股因子引擎主逻辑
负责因子计算（行业中性化/IC分析/相关性去冗余/多因子融合已迁移到 ProcessorChain）
"""

from __future__ import annotations

import os
import re
import sys
import logging
import json
import importlib
from pathlib import Path
from typing import List, Dict, Any, Tuple

# ⚠️ 追加不置顶（OPEN-2026-1010-01）：本目录含与主调度器同名的 engine.py，置顶
# insert(0) 会让本引擎加载后的一切裸 `import engine` 命中本文件并缓存进全局共享
# 槽位 sys.modules['engine']（主调度器侧全部拿到错误模块）。追加（append-if-absent）
# 下本目录内部模块名全仓唯一（或已由 sys.modules 命中），解析不受影响。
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

import numpy as np
import pandas as pd

from scripts.config import FACTOR_BACKEND, FACTOR_DIR

# 表达式引擎和扩展因子库
from expression import FactorExpressionEngine as ExpressionEngine
from factors import Alpha158FactorEngine
from factors.factors_config import FACTOR_CATEGORIES

logger = logging.getLogger("a-share-factor-engine")

# ── SQL 白名单（bandit B608 / CWE-89 防护，2026-09-02）─────────────────────
# jingni-datafeed 的 query_sql() 是远端 /api/ds/query 的 rawSql 透传，
# 不支持参数化绑定，故所有进入 SQL 字面量的外部值必须白名单校验：
#   _DATE8_RE —— 交易日 YYYYMMDD（入参常见形态 YYYY-MM-DD 已先去掉连字符）
#   _CODE_RE  —— 证券代码，形如 600000.SH / 000001.SZ / 510300.SH
_DATE8_RE = re.compile(r"\d{8}")
_CODE_RE = re.compile(r"[A-Za-z0-9._-]{1,16}")


class FactorEngine:
    """A股因子引擎"""

    def __init__(self):
        self.calculator = self._load_calculator()

    def _load_calculator(self):
        """根据配置加载因子计算器"""
        try:
            if FACTOR_BACKEND == "talib":
                from adapters.talib_calculator import TalibCalculator

                return TalibCalculator()
            elif FACTOR_BACKEND == "pandas_ta":
                from adapters.pandas_ta_calculator import PandasTaCalculator

                return PandasTaCalculator()
            else:
                raise ValueError(f"不支持的因子后端: {FACTOR_BACKEND}")
        except ImportError:
            logger.warning(f"因子计算后端 {FACTOR_BACKEND} 不可用，使用内置计算")
            return None

    def compute_a_share_factors(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        计算A股专有Alpha因子

        参数:
            data: 清洗后的日线数据

        返回:
            DataFrame，列为 code, date, [各Alpha因子]
        """
        if data.empty:
            return data

        logger.info("开始计算A股专用Alpha因子...")
        df = data.sort_values(["code", "date"]).copy()
        result = df[["code", "date"]].copy()

        # 一次 groupby，所有 transform 复用
        grouped_close = df.groupby("code")["close"]
        result["ret_1d"] = grouped_close.pct_change()
        result["ret_5d"] = grouped_close.pct_change(5)
        result["ret_20d"] = grouped_close.pct_change(20)
        result["ret_60d"] = grouped_close.pct_change(60)

        result["reversal_5d"] = -result["ret_5d"]
        result["reversal_20d"] = -result["ret_20d"]

        has_amount = "amount" in df.columns and not df["amount"].isna().all()
        has_turnover = "turnover_rate" in df.columns and not df["turnover_rate"].isna().all()

        # estimated_mv 仅作为 lncap 的中间变量，不输出到结果
        if has_amount and has_turnover:
            mv = df["amount"] / df["turnover_rate"].replace(0, np.nan) * 100
            result["lncap"] = mv.replace(0, np.nan).apply(lambda x: np.log(x) if x > 0 else np.nan)
        else:
            result["lncap"] = np.nan

        if has_turnover:
            grouped_turnover = df.groupby("code")["turnover_rate"]
            result["turnover_20d"] = grouped_turnover.transform(lambda x: x.rolling(20, min_periods=5).mean())
            result["turnover_5d"] = grouped_turnover.transform(lambda x: x.rolling(5, min_periods=3).mean())
            result["turnover_change"] = result["turnover_5d"] / result["turnover_20d"].replace(0, np.nan) - 1
        else:
            result["turnover_20d"] = np.nan
            result["turnover_5d"] = np.nan
            result["turnover_change"] = np.nan

        result["volatility_20d"] = grouped_close.transform(lambda x: x.pct_change().rolling(20, min_periods=10).std())

        result["volume_20d"] = df.groupby("code")["volume"].transform(lambda x: x.rolling(20, min_periods=5).mean())
        result["volume_ratio"] = df["volume"] / result["volume_20d"].replace(0, np.nan)

        if "change_pct" in df.columns:
            result["money_flow_raw"] = df["change_pct"] * df.get("amount", df["volume"])
        else:
            result["money_flow_raw"] = result["ret_1d"] * df.get("amount", df["volume"])
        result["money_flow_20d"] = result.groupby("code")["money_flow_raw"].transform(
            lambda x: x.rolling(20, min_periods=5).sum()
        )

        # ── 基础因子 8 个（REQ-2026-1014 第二阶段 · P1 扩容，2026-10-14）──
        # PandaAI「基础」类对照缺口的最小集：收益/价格位置/量额原始派生。
        # 注册即接线（硬编码区=生产调度主路径），列名保持裸名（基础原语）。
        grouped_high = df.groupby("code")["high"]
        grouped_low = df.groupby("code")["low"]
        grouped_amount = df.groupby("code")["amount"] if "amount" in df.columns else None

        result["ret_10d"] = grouped_close.pct_change(10)
        result["ret_120d"] = grouped_close.pct_change(120)

        high_20 = grouped_high.transform(lambda x: x.rolling(20, min_periods=10).max())
        low_20 = grouped_low.transform(lambda x: x.rolling(20, min_periods=10).min())
        result["close_to_high_20d"] = df["close"] / high_20.replace(0, np.nan) - 1
        result["close_to_low_20d"] = df["close"] / low_20.replace(0, np.nan) - 1
        result["price_pos_20d"] = (df["close"] - low_20) / (high_20 - low_20).replace(0, np.nan)

        result["vol_cv_20d"] = df.groupby("code")["volume"].transform(
            lambda x: x.rolling(20, min_periods=10).std() / x.rolling(20, min_periods=10).mean().replace(0, np.nan)
        )

        if grouped_amount is not None:
            amount_5 = grouped_amount.transform(lambda x: x.rolling(5, min_periods=3).mean())
            amount_20 = grouped_amount.transform(lambda x: x.rolling(20, min_periods=10).mean())
            result["amount_ma_ratio_5_20"] = amount_5 / amount_20.replace(0, np.nan)
        else:
            result["amount_ma_ratio_5_20"] = np.nan

        ret_1d = grouped_close.pct_change()
        vol_5 = grouped_close.transform(lambda x: x.pct_change().rolling(5, min_periods=3).std())
        vol_20 = grouped_close.transform(lambda x: x.pct_change().rolling(20, min_periods=10).std())
        result["ret_std_ratio_5_20"] = vol_5 / vol_20.replace(0, np.nan)

        logger.info(f"A股因子计算完成，共 {len(result.columns) - 2} 个因子")
        return result

    def compute_expression_factors(self, data: pd.DataFrame, expressions: dict = None) -> pd.DataFrame:
        """
        使用表达式引擎计算因子（借鉴 quant-stream）
        支持声明式因子定义: RANK(DELTA($close, 5))

        参数:
            data: 含 code, date, close, volume 等列的 DataFrame
            expressions: {因子名: 表达式} 字典，默认使用预设表达式

        返回:
            含所有表达式因子的 DataFrame
        """
        engine = ExpressionEngine()
        if expressions is None:
            return engine.compute_preset(data)
        result = data[["code", "date"]].copy()
        for name, expr in expressions.items():
            factor_result = engine.compute(data, expr, name=name)
            result = result.merge(factor_result, on=["code", "date"], how="left")
        return result

    def compute_extended_factors(self, data: pd.DataFrame, factor_names: list = None) -> pd.DataFrame:
        """
        计算扩展因子库（借鉴 Qlib Alpha158）
        47 个因子，覆盖动量/反转/波动率/成交量/技术指标/资金流向 6 大类

        参数:
            data: 含 code, date, close, volume, high, low, open 等列的 DataFrame
            factor_names: 要计算的因子名列表，默认全部

        返回:
            含所有扩展因子的 DataFrame
        """
        engine = Alpha158FactorEngine()
        return engine.compute(data, factor_names)


def _try_load_factor_from_datafeed(ctx) -> pd.DataFrame | None:
    """尝试从jingni-datafeed(惊泥因子库)加载已沉淀的因子数据。

    返回 None 表示未启用或取数失败，调用方应回退到本地计算路径。
    """
    factor_source = ctx.metadata.get("factor_source", "local")
    if factor_source == "local":
        return None

    if not (os.environ.get("JINGNI_URL") and os.environ.get("JINGNI_TOKEN")):
        return None

    try:
        datafeed_scripts = os.path.normpath(
            os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "jingni-datafeed", "scripts")
        )
        # ⚠️ 必须"置顶"而非"仅存在"（P0 全量收集事故同源修复，2026-08-29）：
        #   仓库内 22 个互不相干的 skills/*/scripts 目录都有 config.py，均被
        #   平铺插入 sys.path。旧写法 `if not in sys.path: insert(0, ...)` 只
        #   保证路径**存在**、不保证**优先**，后注入者会顶到 [0] 抢走解析权，
        #   使下面的 `from config import JingniConfig` 误命中别人的 config.py
        #   （factor-engine 自身的 scripts/config.py 无 JingniConfig）。
        while datafeed_scripts in sys.path:
            sys.path.remove(datafeed_scripts)
        sys.path.insert(0, datafeed_scripts)

        from jingni_client import JingniClient
        from config import JingniConfig

        client = JingniClient(JingniConfig.from_env())
        uid = os.environ.get("JINGNI_DEFAULT_DATASOURCE_UID", "factor-store")

        # ⚠️ SQL 注入防护（2026-09-02 修复，bandit B608 / CWE-89）：
        #    start / end / stock_pool 三个变量旧代码以 f-string 直拼进 raw_sql，
        #    无类型校验、无转义、无参数化。SQL 经 client.query_sql(raw_sql=...)
        #    发往远端数据服务；ctx.start_date 是**字符串入参**（同文件 :677 有
        #    默认构造为证），在 agent 产品中可能源自任务描述 / LLM 输出 / CLI，
        #    因此属于「输入可影响的注入汇点」。
        #    已查证 jingni_client.py:227-269 —— query_sql() 是远端
        #    POST /api/ds/query 的 rawSql **透传**（签名无 params 形参，
        #    也无从做绑定变量），**不支持参数化**，故采用白名单校验 + 逐项拒绝。
        start = (ctx.start_date or "").replace("-", "")
        end = (ctx.end_date or "").replace("-", "")
        if not _DATE8_RE.fullmatch(start):
            raise ValueError(f"start_date 非法（须为 YYYY-MM-DD 或 YYYYMMDD）: {ctx.start_date!r}")
        if not _DATE8_RE.fullmatch(end):
            raise ValueError(f"end_date 非法（须为 YYYY-MM-DD 或 YYYYMMDD）: {ctx.end_date!r}")

        sql = (
            "SELECT ts_code AS code, trade_date AS date, factor_name, factor_value "
            "FROM factor_daily "
            # nosec B608 # start/end 经 _DATE8_RE、stock_pool 逐项经 _CODE_RE 白名单校验（非法即拒绝）；query_sql() 为远端 rawSql 透传、签名无 params，不支持参数化；bandit 无法识别该白名单，属已缓解的残留告警
            f"WHERE trade_date BETWEEN '{start}' AND '{end}'"
        )
        if ctx.stock_pool:
            safe_codes = []
            for c in ctx.stock_pool:
                sc = str(c)
                if _CODE_RE.fullmatch(sc):
                    safe_codes.append(sc)
                else:
                    # 不能静默丢：非法代码必须留痕
                    logger.warning(f"stock_pool 含非法证券代码，已跳过: {c!r}")
            if not safe_codes:
                # 全部被过滤时绝不能退化成「不带 IN 子句 = 全表查询」
                raise ValueError(f"stock_pool 全部代码非法，拒绝执行查询: {ctx.stock_pool!r}")
            codes = ",".join(f"'{c}'" for c in safe_codes)
            sql += f" AND ts_code IN ({codes})"

        result = client.query_sql(uid=uid, raw_sql=sql, format="table")
        rows = result.to_table()
        if not rows:
            return None

        df = pd.DataFrame(rows)
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        df["factor_value"] = pd.to_numeric(df["factor_value"], errors="coerce")
        logger.info(f"从惊泥因子库加载 {len(df)} 行因子数据")
        return df
    except Exception as e:
        logger.warning(f"从jingni-datafeed取因子数据失败，将回退到本地计算: {e}")
        return None


def _maybe_generate_alphalens_reports(
    factor_df: pd.DataFrame,
    price_df: pd.DataFrame,
    factor_names: List[str],
    task_id: str,
) -> Tuple[str, int, int]:
    """T3-6: 可选生成 alphalens 完整因子分析报告。

    环境变量 QUANT_ALPHALENS_REPORT 默认开启（Damon 2026-10-14 裁定：
    分组回测可见默认开）；显式设 QUANT_ALPHALENS_REPORT=0 可关闭。
    产物形态以后端为准：Windows 走自研分层方案 C（指标 JSON + 精简 HTML，无 PNG）；
    非 Windows 且显式设 QUANT_ALPHALENS_NATIVE=1 时走 alphalens 原生全量
    （4 PNG + 1 HTML + 1 JSON）。统一输出目录 workspace/reports/alphalens/<task_id>/。
    alphalens-reloaded 不可用时自动降级到方案 C（自研轻量分层回测，仅 JSON+HTML）。
    单个因子失败时记录日志并继续其余因子，成功/失败数一并回传（见下方 D-3）。

    ⚠️ D-3 修复（2026-09-16，Linus-4）：原实现只返回目录字符串，`fail_count`
    算出即丢弃 → 调用方无从感知 → `run()` 硬编码 `success=True` → 主引擎
    `engine.py:1784` 的 `sys.exit(3)` 判定永不成立 → **31 因子全失败而 EXIT=0**
    （0908-04）。现改为回传计数，由调用方决定成败语义。

    ⚠️ B2 修复（2026-10-07）：**必须同时回传成功数**。D-3 首版只回传 fail_count，
    调用方「fail_count>0 即硬失败」——但实测完整 5 源链有 19/31 因子失败、
    baostock 单源 7 个失败，属数据形态差异而非管线故障，硬失败会让 FACTOR 阶段
    整体失败并触发 CLI 非零退出。故改为回传 (目录, 成功数, 失败数)，把
    「全失败」与「部分失败」分开：前者仍硬失败（正是 D-3 要防的静默假绿），
    后者降级为告警（不阻断 MODEL 阶段）。

    返回
    ----
    (报告目录路径, 成功因子数, 失败因子数)；未启用时返回 ("", 0, 0)
    """
    if os.environ.get("QUANT_ALPHALENS_REPORT", "1") != "1":
        return "", 0, 0

    # 截面宽度护栏：alphalens 方案 C 的分层回测按日期截面做 quantile 5 分层，
    # 单股票池（个股分析场景）每日截面仅 1 个样本，分层无统计意义——全部因子
    # 会经 quantile_returns.empty 静默失败，进而被 D-3 判定「全失败」误阻断
    # FACTOR 阶段。属数据形态不适用而非管线故障（同 B2 口径），跳过且不计失败。
    n_universe = int(factor_df["code"].nunique()) if "code" in factor_df.columns else 0
    if n_universe < 5:
        # BUG-8（2026-10-14 用户反馈）：跳过须以 warning 可见——info 级在默认日志
        # 过滤下不可见，用户无从知道「为什么没出 alphalens 报告」（报告方补丁口径）。
        logger.warning(
            f"alphalens 报告生成跳过：股票池截面宽度 {n_universe} < 5（分层回测需多股票截面），"
            "属数据形态不适用而非故障，不阻断 FACTOR 阶段"
        )
        return "", 0, 0

    # 延迟导入避免 alphalens 缺失时影响模块加载
    try:
        from scripts.alphalens_adapter import AlphalensAdapter
    except ImportError:
        # 跨 skill 加载场景下 scripts 包可能指向子 skill，按相对路径加载
        import importlib.util as _ilu

        _adapter_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "scripts", "alphalens_adapter.py")
        _spec = _ilu.spec_from_file_location("_alphalens_adapter_tmp", _adapter_path)
        _mod = _ilu.module_from_spec(_spec)
        _spec.loader.exec_module(_mod)
        AlphalensAdapter = _mod.AlphalensAdapter

    # 输出目录：workspace/reports/alphalens/<task_id>/
    _work_dir = os.environ.get("QUANT_WORK_DIR", "./workspace")
    report_dir = os.path.join(_work_dir, "reports", "alphalens", task_id or "default")
    os.makedirs(report_dir, exist_ok=True)

    # 价格数据：从原始 df 提取 code/date/close
    price_cols = {"code", "date", "close"}
    if not price_cols.issubset(price_df.columns):
        logger.warning("alphalens 报告生成跳过：price_df 缺少 code/date/close 列")
        return report_dir, 0, 0

    success_count = 0
    fail_count = 0
    for factor_name in factor_names or []:
        if factor_name not in factor_df.columns:
            continue
        try:
            result = AlphalensAdapter.generate_for_factor(
                factor_df=factor_df,
                price_df=price_df,
                factor_name=factor_name,
                output_dir=report_dir,  # 字符串路径，AlphalensAdapter 内部会转 Path
            )
            if result:
                success_count += 1
            else:
                fail_count += 1
        except Exception as e:
            logger.warning(f"alphalens 报告生成失败（因子 {factor_name}）: {e}")
            fail_count += 1

    logger.info(f"alphalens 报告生成完成：成功 {success_count} 个，失败 {fail_count} 个，目录 {report_dir}")
    # B2（2026-10-07）：日志措辞与成败语义严格对齐，不再自相矛盾。
    #   部分失败（success_count > 0）：属数据形态差异（个别因子样本不足/缺列），
    #     降级为告警，**不**传导至 FACTOR 阶段 success。
    #   全部失败（success_count == 0 且 fail_count > 0）：管线级故障，
    #     传导至 FACTOR success → 触发 CLI 非零退出（D-3 要防的静默假绿）。
    if fail_count and success_count:
        logger.warning(
            f"alphalens 报告部分因子失败（成功 {success_count} 个 / 失败 {fail_count} 个，"
            f"目录 {report_dir}）——降级为告警，不阻断 FACTOR 阶段"
        )
    elif fail_count and not success_count:
        logger.error(
            f"alphalens 报告全部 {fail_count} 个因子失败（成功 0 个，目录 {report_dir}）。"
            f"该失败将传导至 FACTOR 阶段 success，进而触发 CLI 非零退出（D-3）。"
        )
    return report_dir, success_count, fail_count


# ---------------------------------------------------------------------------
# Processor Pipeline 路径（旧硬编码路径已在 v3.0 移除）
# ---------------------------------------------------------------------------


def _run_processor_chain(
    factor_df: pd.DataFrame,
    forward_returns: pd.DataFrame,
    factor_names: List[str],
    task_id: str,
    data_path: str,
) -> Tuple[pd.DataFrame, Dict[str, Any], List[str], List[str]]:
    """ProcessorChain 路径。

    通过 ``pipeline.yaml`` 声明式配置因子处理流程，自动记录实验元数据到
    ``ExperimentRecorder``（manifest.json 含 7 字段，接入 P1-3 sha256 机制）。

    使用模块顶部已导入的 `_ProcessorChain` / `_ProcessContext` / `_load_pipeline_config`
    / `_ExperimentRecorder`，避免在测试环境中 `sys.modules['scripts']` 被重置后
    延迟导入失败。

    Returns
    -------
    (final_df, ic_results, selected_factors, removed_factors)
    """
    # 加载 pipeline 配置（work_dir 优先 → skill 默认 → 兜底默认链）
    _work_dir = os.environ.get("QUANT_WORK_DIR", "./workspace")
    work_dir = Path(_work_dir) if _work_dir else None

    try:
        processor_list = _load_pipeline_config(work_dir=work_dir)
    except Exception as e:
        logger.warning(f"加载 pipeline.yaml 失败 ({e})，回退兜底默认链")
        processor_list = _default_processors()

    # 构造 ProcessorChain
    chain = _ProcessorChain(processor_list, fail_fast=False)

    # 初始化 Recorder
    _archive_dir = os.path.join(_work_dir, "archives", "factor_engine")
    try:
        recorder = _ExperimentRecorder(
            archive_dir=Path(_archive_dir),
            pipeline_config=chain.describe_chain(),
            input_data_paths=[data_path] if data_path else None,
        )
    except Exception as e:
        logger.warning(f"ExperimentRecorder 初始化失败，降级为无记录模式: {e}")
        recorder = None

    # 构造 ProcessContext
    proc_ctx = _ProcessContext(
        forward_returns=forward_returns,
        factor_names=list(factor_names),
        task_id=task_id or "",
        work_dir=work_dir,
        recorder=recorder,
    )

    # 执行 ProcessorChain
    final_df = chain.run(factor_df, proc_ctx)

    # 从 ctx 提取 IC 结果与选中因子
    ic_results = proc_ctx.ic_results or {}
    selected_factors = proc_ctx.selected_factors or []
    corr_meta = proc_ctx.metadata.get("correlation_result", {})
    removed_factors = corr_meta.get("removed_factors", [])

    # 记录输出产物并 finalize Recorder
    if recorder is not None:
        try:
            recorder.log_output_artifact("factor_data", "<runtime>")
            recorder.finalize()
        except Exception as e:
            logger.warning(f"Recorder finalize 失败（不阻塞主流程）: {e}")

    # 如果 final_df 没有 alpha_score 列（如 Fusion 被禁用），补一个空列保持结构兼容
    if "alpha_score" not in final_df.columns:
        logger.warning("ProcessorChain 输出未包含 alpha_score 列（FusionProcessor 可能被禁用）")
        final_df["alpha_score"] = 0.0

    return final_df, ic_results, selected_factors, removed_factors


# ---------------------------------------------------------------------------
# M1: 归因辅助列增强 —— 为标准风格暴露 + 行业归因提供因子列
# 对齐 reports-engine `make_style_exposure_chart`（size/value/momentum/volatility/
# quality/growth）与 `make_industry_attribution_chart`（industry + alpha_score）。
# 多股横截面时逐期 z-score 标准化；单股/少股时保留原始映射值（供时序归因）。
# ---------------------------------------------------------------------------
_STYLE_FACTOR_MAP = {
    "size": "lncap",
    "value": "pe_ttm",
    "momentum": "ret_20d",
    "volatility": "volatility_20d",
    "quality": "roe_ttm",
    "growth": "revenue_growth_yoy",
}
# value 类因子越小越便宜，取负号使其“越大越好”以便统一正向暴露语义
_INVERTED_STYLE = {"value"}


def _cross_section_zscore(series: pd.Series) -> pd.Series:
    """单期截面 z-score：`(x - mean) / std`，std 为 0/NaN 时整列返回 NaN。

    ⚠️ M1 修复（2026-10-07）：原实现内联 `(x - x.mean()) / x.std().replace(0, np.nan)`。
    `Series.std()` 返回的是 **numpy 标量（float）**，没有 `.replace` 方法，故一旦
    走到该分支即抛 `AttributeError: 'float' object has no attribute 'replace'`。
    该异常被 `run()` 的 try/except 吞成 warning（「M1 归因列增强失败（不阻塞主流程）」），
    归因风格列因此**从未真正标准化**，静默失效。改用显式分支处理零方差。

    用模块级函数而非 lambda：lambda 内无法承载 `if` 分支，且此处需可单测。
    """
    std = series.std()
    if std is None or pd.isna(std) or std == 0:
        return pd.Series(np.nan, index=series.index)
    return (series - series.mean()) / std


def _augment_attribution_columns(
    factor_df: pd.DataFrame,
    financial_df: pd.DataFrame | None = None,
    data_df: pd.DataFrame | None = None,
    min_cross_section: int = 5,
) -> pd.DataFrame:
    """为因子表补充行业列与标准风格列，供回测报告因子归因使用。

    参数
    ----
    factor_df: 合并后的因子宽表（含 code/date）。
    financial_df: 财务数据（可选），用于提取 industry 列。
    data_df: 行情数据（可选），兜底 industry 来源。
    min_cross_section: 横截面股票数阈值，>= 该值才做逐期 z-score 标准化。

    返回增强后的 factor_df（原地新增列，不破坏原有列）。
    """
    if factor_df is None or factor_df.empty:
        return factor_df

    # ── 1) industry 列：优先财务数据，其次行情数据，最后 UNKNOWN ──
    if "industry" not in factor_df.columns:
        factor_df["industry"] = "UNKNOWN"
        src = None
        if financial_df is not None and "industry" in financial_df.columns:
            src = financial_df[["code", "industry"]].drop_duplicates("code")
        elif data_df is not None and "industry" in data_df.columns:
            src = data_df[["code", "industry"]].drop_duplicates("code")
        if src is not None and not src.empty:
            merged = factor_df[["code"]].merge(src, on="code", how="left")
            # 空字符串 / NaN / 空白 / 字面量 "None" 均视为未知行业
            # （D4，2026-10-17：source 中 None 经 astype(str) 会变成字符串
            #  "None"，若不排除会与真实行业名混淆并渲染成标签字符串 "None"）
            ind = merged["industry"].astype(str).str.strip()
            factor_df["industry"] = np.where(
                (ind == "") | (ind.astype(str) == "nan") | (ind == "None") | (ind == "NONE"),
                "UNKNOWN",
                ind,
            )
        logger.info(
            "M1 归因列增强: industry 填充完成（来源=%s）",
            "financial"
            if (financial_df is not None and "industry" in financial_df.columns)
            else "data"
            if (data_df is not None and "industry" in data_df.columns)
            else "UNKNOWN",
        )

    # ── 2) 标准风格列：映射 + 多股横截面逐期 z-score ──
    for style, src_col in _STYLE_FACTOR_MAP.items():
        if style in factor_df.columns:
            continue  # 已存在则不覆盖
        if src_col not in factor_df.columns:
            factor_df[style] = np.nan
            continue
        vals = pd.to_numeric(factor_df[src_col], errors="coerce")
        if style in _INVERTED_STYLE:
            vals = -vals
        factor_df[style] = vals

    # 计算每期横截面股票数（用于决定是否 z-score）
    n_codes = factor_df.groupby("date")["code"].nunique()
    max_cross = int(n_codes.max()) if not n_codes.empty else 1
    do_zs = max_cross >= min_cross_section

    if do_zs:
        # 横截面逐期 z-score（行业中性化可选，此处做简单截面标准化）
        zcols = [s for s in _STYLE_FACTOR_MAP if s in factor_df.columns]
        factor_df[zcols] = factor_df.groupby("date")[zcols].transform(_cross_section_zscore)
        logger.info("M1 归因列增强: %d 个风格列已做横截面 z-score（截面 %d 只）", len(zcols), max_cross)
    else:
        logger.info(
            "M1 归因列增强: 横截面股票数 %d < %d，保留风格列原始值（时序归因模式）",
            max_cross,
            min_cross_section,
        )

    return factor_df


def run(ctx) -> Dict[str, Any]:
    """
    a-share-factor-engine 的 run 函数
    由 jingnitrader 调度

    参数:
        ctx: Context 对象，需包含:
            - artifacts['DATA']: 清洗后数据文件路径

    返回:
        {
            "success": bool,
            "artifact_path": str,
            "metadata": {...},
            "error": str
        }
    """
    try:
        data_path = ctx.get_artifact("DATA")
        if not data_path or not os.path.exists(data_path):
            return {
                "success": False,
                "artifact_path": "",
                "metadata": {},
                "error": "数据产物不存在，请先运行 a-share-data-engine",
            }

        existing = ctx.get_artifact("FACTOR")
        if existing and os.path.exists(existing):
            return {"success": True, "artifact_path": existing, "metadata": {"source": "cache"}, "error": ""}

        # 优先尝试从惊泥因子库取数（factor_source=jingni/auto 时）
        datafeed_df = _try_load_factor_from_datafeed(ctx)

        if datafeed_df is not None:
            # 走 jingni-datafeed 路径
            os.makedirs(FACTOR_DIR, exist_ok=True)
            output_path = os.path.join(FACTOR_DIR, "factor_data.parquet")
            datafeed_df.to_parquet(output_path, index=False)
            return {
                "success": True,
                "artifact_path": output_path,
                "metadata": {
                    "factor_source": "jingni",
                    "rows": len(datafeed_df),
                    "source": "jingni-datafeed",
                },
                "error": "",
            }

        # 回退到本地计算路径
        df = pd.read_parquet(data_path)
        if df.empty:
            return {"success": False, "artifact_path": "", "metadata": {}, "error": "数据为空"}

        engine = FactorEngine()

        # ── 按 FACTOR_CATEGORIES 配置调度各类因子模块 ──
        # 每类因子独立计算，缺失依赖数据时自动跳过，互不影响
        all_factor_dfs: List[pd.DataFrame] = []
        computed_categories: List[str] = []
        skipped_categories: List[str] = []
        # P1（2026-10-16）：跳过原因结构化区分（用户反馈报告 §6）。旧行为只有
        # 类别名清单，下游分不清「该股真没数据」与「取数链/计算挂了」——
        # 20261015 部署端空壳报告正因如此被误读为「数据拉取失败」。
        # 取值（三态，报告要求的 source_failed/no_data 二分 plus 计算异常单列）：
        #   source_failed  —— 依赖产物缺失（上游取数链未交付，如 FINANCIAL 空表）
        #   no_data        —— 计算成功但返回空（该股/该期确实无数据）
        #   compute_failed —— 因子计算本身抛异常（代码/环境问题，非数据问题）
        skipped_reasons: Dict[str, str] = {}

        for category, cfg in FACTOR_CATEGORIES.items():
            if not cfg.get("enabled", True):
                continue

            requires = cfg.get("requires", "price_data")
            module_path = cfg.get("module", "")

            # 检查依赖数据产物是否存在
            if requires != "price_data":
                dep_path = ctx.get_artifact(requires) if hasattr(ctx, "get_artifact") else None
                if not dep_path or not os.path.exists(dep_path):
                    logger.warning(f"跳过 {category} 因子：缺少依赖数据 {requires}")
                    skipped_categories.append(category)
                    # P1（2026-10-16）：依赖产物缺失 = 上游取数链未交付（源故障），
                    # 不是「该股没数据」——data-engine 侧 data_fetch_warnings
                    # 留痕可进一步定位是哪个源、什么原因。
                    skipped_reasons[category] = "source_failed"
                    continue

            # 调度因子计算
            try:
                if module_path == "engine.compute_a_share_factors":
                    # 动量/量价因子：调用 FactorEngine 内置方法
                    factor_df_part = engine.compute_a_share_factors(df)
                else:
                    # 其余类别：动态导入模块并调用 compute(price_data, ctx)
                    mod = importlib.import_module(module_path)
                    factor_df_part = mod.compute(df, ctx)

                if factor_df_part is not None and not factor_df_part.empty:
                    all_factor_dfs.append(factor_df_part)
                    computed_categories.append(category)
                    logger.info(f"因子类别 [{category}] 计算完成: {len(factor_df_part.columns) - 2} 个因子")
                else:
                    logger.warning(f"因子类别 [{category}] 返回空数据，已跳过")
                    skipped_categories.append(category)
                    # P1（2026-10-16）：算完但空 = 真无数据（区别于源故障）
                    skipped_reasons[category] = "no_data"
            except Exception as e:
                logger.warning(f"因子类别 [{category}] 计算失败，已跳过: {e}")
                skipped_categories.append(category)
                # P1（2026-10-16）：计算异常单列——归因于代码/环境而非数据源，
                # 避免把因子模块 bug 误报成「数据源故障」
                skipped_reasons[category] = "compute_failed"

        if not all_factor_dfs:
            return {"success": False, "artifact_path": "", "metadata": {}, "error": "所有因子类别计算失败或无数据"}

        # 统一 date 列类型：不同因子模块返回的 date 可能是 datetime64 或字符串
        # （如 westock 适配器返回字符串日期），混合类型直接 merge 会报
        # "datetime64[ns] and object columns for key 'date'" 错误。
        for _fd in all_factor_dfs:
            if "date" in _fd.columns and not pd.api.types.is_datetime64_any_dtype(_fd["date"]):
                _fd["date"] = pd.to_datetime(_fd["date"])

        # 合并所有因子列（按 code, date 对齐）
        factor_df = all_factor_dfs[0]
        for extra_df in all_factor_dfs[1:]:
            merge_cols = [c for c in ["code", "date"] if c in extra_df.columns]
            factor_cols = [c for c in extra_df.columns if c not in merge_cols]
            if factor_cols:
                factor_df = factor_df.merge(extra_df[merge_cols + factor_cols], on=merge_cols, how="left")

        forward_returns = pd.DataFrame()
        forward_returns["code"] = df["code"]
        forward_returns["date"] = df["date"]
        for period in [1, 5, 20]:
            forward_returns[f"ret_forward_{period}d"] = df.groupby("code")["close"].transform(
                lambda x: x.shift(-period) / x - 1
            )

        factor_names = [
            c
            for c in factor_df.columns
            if c
            not in [
                "code",
                "date",
                "industry",
                "money_flow_raw",
                "ret_1d",
                "ret_5d",
                "ret_20d",
                "ret_60d",
                "turnover_5d",
            ]
        ]

        # ── ProcessorChain 路径（旧硬编码路径已在 v3.0 移除） ──
        logger.info("走 ProcessorChain 路径（pipeline.yaml 声明式配置）")
        final_df, ic_results, selected_factors, removed_factors = _run_processor_chain(
            factor_df=factor_df,
            forward_returns=forward_returns,
            factor_names=factor_names,
            task_id=ctx.task_id,
            data_path=data_path,
        )

        # M1: 归因辅助列增强（industry + 6 风格列），供回测报告因子归因使用
        try:
            fin_path = ctx.get_artifact("FINANCIAL") if hasattr(ctx, "get_artifact") else None
            financial_df = None
            if fin_path and os.path.exists(fin_path):
                financial_df = pd.read_parquet(fin_path)
            final_df = _augment_attribution_columns(
                final_df,
                financial_df=financial_df,
                data_df=df,
            )
        except Exception as e:
            logger.warning("M1 归因列增强失败（不阻塞主流程）: %s", e)

        os.makedirs(FACTOR_DIR, exist_ok=True)
        output_path = os.path.join(FACTOR_DIR, "factor_data.parquet")
        final_df.to_parquet(output_path, index=False)

        ic_report_path = os.path.join(FACTOR_DIR, "ic_report.json")
        with open(ic_report_path, "w", encoding="utf-8") as f:
            json.dump(ic_results, f, ensure_ascii=False, indent=2, default=str)

        # T3-6: alphalens 完整因子分析报告（默认开启，显式设 0 关闭）
        # 产物形态以后端为准：Windows 方案 C = 指标 JSON+HTML（无 PNG）；
        # 非 Windows + QUANT_ALPHALENS_NATIVE=1 = 原生全量 4 PNG + 1 HTML + 1 JSON
        # D-3/B2：返回 (目录, 成功数, 失败数)，计数参与下方 success 推导（不再丢弃）。
        (
            alphalens_report_dir,
            alphalens_success_count,
            alphalens_fail_count,
        ) = _maybe_generate_alphalens_reports(
            factor_df=factor_df,
            price_df=df,
            factor_names=factor_names,
            task_id=ctx.task_id,
        )

        # ── D-3（2026-09-16）/ B2（2026-10-07）：success 由实际结果推导 ────────
        # 背景：原实现恒为 True，使 alphalens 全因子失败也不上传导，主引擎
        # `engine.py:1784` 的 `sys.exit(EXIT_CODE_PIPELINE_FAILED)` 永不触发
        # → 0908-04「31 因子全失败、EXIT=0」的静默假绿。
        #
        # 语义选择（为何是 False 而非 degraded 标记）：主引擎判定只读
        # `success` 与 `failed_stages`；`capability_degraded` 虽存在但**不参与
        # 退出码判定**（实测：仅初始化、置位，无消费方）。故只加标记不修 success，
        # EXIT 仍为 0——护栏形同虚设。故「全失败」按 fail-closed 取 False。
        #
        # B2 收口（为何要区分「全失败」与「部分失败」）：D-3 首版「fail_count>0
        # 即 False」在真实数据下过度触发——实测完整 5 源链 19/31 因子失败、
        # baostock 单源 7 个失败（个别因子样本不足/缺列，属数据形态差异而非管线
        # 故障），却导致 FACTOR 阶段整体失败、CLI 非零退出，E2E 3 组全红。
        # 现按「成功数是否为 0」二分：
        #   · 全失败（fail>0 且 success==0）→ 硬失败（D-3 的目标场景）；
        #   · 部分失败（fail>0 且 success>0）→ 仅告警，不阻断 MODEL 阶段。
        #
        # 告警疲劳考量：本开关默认开启（Damon 2026-10-14 裁定；未设 env 即
        # 生成），默认路径下 alphalens 会真实运行——部分失败会出 warning
        # （B2 语义：仅告警不阻断），全失败仍硬失败（D-3 fail-closed）。
        # 用户显式设 QUANT_ALPHALENS_REPORT=0 可回到安静模式。
        _errors: List[str] = []
        if alphalens_fail_count > 0 and alphalens_success_count == 0:
            _errors.append(
                f"alphalens 因子报告全部失败（{alphalens_fail_count} 个，成功 0 个，目录 {alphalens_report_dir}）"
            )
        elif alphalens_fail_count > 0:
            logger.warning(
                "alphalens 因子报告部分失败 %d 个（成功 %d 个）——降级为告警，不阻断 FACTOR 阶段；目录 %s",
                alphalens_fail_count,
                alphalens_success_count,
                alphalens_report_dir,
            )

        return {
            "success": not _errors,
            "artifact_path": output_path,
            "metadata": {
                "factor_names": factor_names,
                "selected_factors": selected_factors,
                "removed_factors": removed_factors,
                "ic_results": ic_results,
                "fusion_method": "ic_weighted",
                "computed_categories": computed_categories,
                "skipped_categories": skipped_categories,
                # P1（2026-10-16）：跳过原因结构化透出（category → reason），
                # 与 skipped_categories 并列；下游（主引擎能力降级告警、
                # reports 降级提示、调用方排查）按 reason 分派处置
                "skipped_reasons": skipped_reasons,
                "alphalens_report_dir": alphalens_report_dir,
                "alphalens_success_count": alphalens_success_count,
                "alphalens_fail_count": alphalens_fail_count,
            },
            "error": "；".join(_errors),
        }

    except Exception as e:
        logger.exception("因子引擎执行失败")
        return {"success": False, "artifact_path": "", "metadata": {}, "error": str(e)}


if __name__ == "__main__":
    # R5：调试入口的工作目录解析，改用与生产链路同一的单一事实源
    # （scripts/atomic_io.resolve_work_dir）。原实现硬编码 "./workspace"，
    # 与 QUANT_WORK_DIR 脱钩——虽仅影响调试路径（非生产），但会让
    # 「本地调试正常、生产异常」这类问题难以复现。
    def _wdj(subdir: str, filename: str) -> str:

        from scripts.atomic_io import load_atomic_io

        return os.path.join(load_atomic_io().resolve_under_work_dir(subdir), filename)

    import sys

    if len(sys.argv) > 1:
        with open(sys.argv[1], encoding="utf-8") as f:
            ctx_dict = json.load(f)
        from scripts.context import Context

        ctx = Context.from_dict(ctx_dict)
    else:
        from scripts.context import Context

        ctx = Context(task_id="test_factor", stock_pool=[], start_date="2024-01-01", end_date="2024-12-31")
        ctx.update_artifact("DATA", _wdj("data", "cleaned_data.parquet"))

    result = run(ctx)
    print(json.dumps(result, indent=2, ensure_ascii=False, default=str))


# ---------------------------------------------------------------------------
# 优化模块入口（已整合到 scripts/optimizations/）
# 按需导入，例如: from scripts.optimizations.ic_vectorized import ic_analysis_batch
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Processor Pipeline 模块入口
# 使用方式: from engine import processors
#           processors.ProcessorChain / processors.NeutralizeProcessor / ...
# ---------------------------------------------------------------------------
from scripts.processors.base import (
    Processor as _Processor,
    ProcessContext as _ProcessContext,
    ProcessorRequirementError as _ProcessorRequirementError,
)
from scripts.processors.chain import (
    ProcessorChain as _ProcessorChain,
    ChainValidationError as _ChainValidationError,
)
from scripts.processors.loader import (
    load_pipeline_config as _load_pipeline_config,
    parse_yaml_to_processors as _parse_yaml_to_processors,
    register_processor as _register_processor,
    PROCESSOR_REGISTRY as _PROCESSOR_REGISTRY,
    _default_processors as _default_processors,
)
from scripts.processors.neutralize import NeutralizeProcessor as _NeutralizeProcessor
from scripts.processors.winsorize import WinsorizeProcessor as _WinsorizeProcessor
from scripts.processors.fillna import FillnaProcessor as _FillnaProcessor
from scripts.processors.standardize import StandardizeProcessor as _StandardizeProcessor
from scripts.processors.ic_analysis import ICAnalysisProcessor as _ICAnalysisProcessor
from scripts.processors.correlation_filter import (
    CorrelationFilterProcessor as _CorrelationFilterProcessor,
)
from scripts.processors.fusion import FusionProcessor as _FusionProcessor
from scripts.recorder import ExperimentRecorder as _ExperimentRecorder


class processors:
    """因子引擎 Processor Pipeline 模块集合

    通过 ``from engine import processors`` 访问所有 Processor 相关类与工具函数。
    """

    # 基类与异常
    Processor = _Processor
    ProcessContext = _ProcessContext
    ProcessorRequirementError = _ProcessorRequirementError
    ChainValidationError = _ChainValidationError

    # 调度器与加载器
    ProcessorChain = _ProcessorChain
    load_pipeline_config = _load_pipeline_config
    parse_yaml_to_processors = _parse_yaml_to_processors
    register_processor = _register_processor
    PROCESSOR_REGISTRY = _PROCESSOR_REGISTRY

    # 7 个内置 Processor
    NeutralizeProcessor = _NeutralizeProcessor
    WinsorizeProcessor = _WinsorizeProcessor
    FillnaProcessor = _FillnaProcessor
    StandardizeProcessor = _StandardizeProcessor
    ICAnalysisProcessor = _ICAnalysisProcessor
    CorrelationFilterProcessor = _CorrelationFilterProcessor
    FusionProcessor = _FusionProcessor

    # 实验记录器
    ExperimentRecorder = _ExperimentRecorder

    @staticmethod
    def get_all_processors():
        """返回所有已注册的 Processor 类"""
        return dict(_PROCESSOR_REGISTRY)

    @staticmethod
    def create_default_chain():
        """创建默认 ProcessorChain（兜底默认链，仅 IC + Correlation + Fusion）"""
        return _ProcessorChain(_default_processors())
