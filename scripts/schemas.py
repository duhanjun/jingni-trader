"""P1-4 Pydantic V2 Schema 全链路强校验

定义全链路 Pydantic V2 模型，用于阶段间产物结构强校验。
所有模型 extra="forbid"（PRD P1-4.2），防止字段拼写错误。

⚠️ extra="forbid" 的**生效边界**（P1-M2 澄清，2026-09-07）：
  该约束只在**强校验调用方**下真正拦截——即直接调用 `model_validate()` /
  `validate_payload()`（返回 (ok, err)）并据此拒绝/修正产物的代码路径。
  本模块默认出口的 `safe_validate_payload()` 是**软校验**：校验失败仅记 warning、
  仍返回原始 payload（"零回归"原则，不阻断流程）。因此若无强校验调用方消费
  其返回值，extra="forbid" 实际处于空转——这属**已知设计取舍**，非缺陷。
  若某阶段需要硬约束，须显式改用 validate_payload 并对失败分支做处理。

字段约束（PRD P1-4.3）：
- shares: int = Field(ge=0, multiple_of=100)
- price: float = Field(gt=0)
- code: str = Field(min_length=8, max_length=10, pattern=r"^\\d{6}\\.(SH|SZ|BJ)$")
- side: Literal["buy", "sell"]

兼容性：
- 现有 run() 函数返回 dict，本模块提供 validate_payload 辅助函数做出口校验
- 校验失败时记 warning 并返回原始 dict（不阻断流程，遵循"零回归"原则）
- 各 Skill 可在出口处调用 validate_payload(result, schema_cls) 做结构校验
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Literal, Optional, Tuple, Type

from pydantic import BaseModel, ConfigDict, Field, ValidationError

logger = logging.getLogger("schemas")


# ============================================================================
# 基础配置：所有 V1 模型共享 extra="forbid"
# ============================================================================

_MODEL_CONFIG = ConfigDict(extra="forbid")

# A股代码正则：6位数字 + .SH/.SZ/.BJ
_CODE_PATTERN = r"^\d{6}\.(SH|SZ|BJ)$"


# ============================================================================
# 订单与执行类 Schema
# ============================================================================


class OrderIntentV1(BaseModel):
    """下单意图（PRD P1-4.1 / 3.4）"""

    model_config = _MODEL_CONFIG

    code: str = Field(min_length=8, max_length=10, pattern=_CODE_PATTERN)
    side: Literal["buy", "sell"]
    shares: int = Field(ge=0, multiple_of=100)
    price: float = Field(gt=0)
    order_type: Literal["limit", "market"] = "limit"


class PositionSnapshotV1(BaseModel):
    """持仓快照"""

    model_config = _MODEL_CONFIG

    code: str = Field(min_length=8, max_length=10, pattern=_CODE_PATTERN)
    shares: int = Field(ge=0)
    available: int = Field(ge=0)  # 可卖数量（T+1 余额）
    cost: float = Field(ge=0)  # 持仓成本
    market_price: float = Field(ge=0)
    market_value: float = Field(ge=0)


class ExecutionReportV1(BaseModel):
    """执行结果出口（PRD P1-4.1 / 3.4）

    对应 execution-monitor-engine run() 返回的 metadata 结构：
        {
            "orders_executed": int,
            "orders_failed": int,
            "account_snapshot": Dict[str, Any] | None,
            "mode": "paper" | "live",
        }
    """

    model_config = _MODEL_CONFIG

    version: Literal["ExecutionReportV1"] = "ExecutionReportV1"
    orders_executed: int = Field(ge=0)
    orders_failed: int = Field(ge=0)
    account_snapshot: Dict[str, Any] | None = None
    mode: Literal["paper", "live"] = "paper"
    # W3/F2（2026-08-31）：降级分支新增的账本契约字段。extra="forbid" 下须显式
    # 声明，否则每次降级都会多两条 extra_forbidden 软校验 WARN——噪声会淹没
    # 真正需要人看的 schema 告警（告警可信度清零）。
    ledger_written: bool | None = None
    ledger_path: str | None = None
    # OPEN-2026-1008-06：execution-monitor-engine/engine.py 降级分支（L799-835）实际产出
    # degraded / degrade_reason / run_id 三键，本 schema 漏声明导致 extra="forbid"
    # 下每次降级触发 soft-warning 噪声（同族复发：OPEN-2026-0815-04 修 ReportV1 时漏改此处）。
    # 补声明后降级 payload 可正常通过校验；带默认值保持向后兼容。
    degraded: bool = False
    degrade_reason: str | None = None
    run_id: str | None = None


class RiskLimitV1(BaseModel):
    """风控限额"""

    model_config = _MODEL_CONFIG

    max_position_pct: float = Field(ge=0, le=1.0)
    max_single_stock_pct: float = Field(ge=0, le=1.0)
    max_drawdown: float = Field(ge=0, le=1.0)
    daily_loss_limit: float = Field(ge=0, le=1.0)


# ============================================================================
# 回测类 Schema
# ============================================================================


class VerdictV1(BaseModel):
    """RuleJudge 判定结果 Schema（对应 P0-3 Verdict）"""

    model_config = _MODEL_CONFIG

    recommended_state: Literal["candidate", "rejected"]
    passed_gates: List[str] = Field(default_factory=list)
    failed_gates: List[str] = Field(default_factory=list)
    segment_stats: Dict[str, Any] = Field(default_factory=dict)
    skipped_gates: List[str] = Field(default_factory=list)


class BacktestResultV1(BaseModel):
    """回测结果（PRD P1-4.5）

    对应 backtest-engine run() 返回的 metadata 结构。
    兼容 dict 风格访问：result["metrics"] / BacktestResultV1.metrics
    """

    model_config = _MODEL_CONFIG

    version: Literal["BacktestResultV1"] = "BacktestResultV1"
    metrics: Dict[str, Any] = Field(default_factory=dict)
    backend: str = "native"
    verdict: VerdictV1 | None = None
    trade_count: int = Field(ge=0, default=0)
    timestamp: str | None = None


# ============================================================================
# 数据与因子类 Schema
# ============================================================================


class CleanedDataV1(BaseModel):
    """清洗后数据产物（PRD P1-4.5）"""

    model_config = _MODEL_CONFIG

    version: Literal["CleanedDataV1"] = "CleanedDataV1"
    path: str
    rows: int = Field(ge=0)
    columns: List[str] = Field(default_factory=list)
    asof: str | None = None  # 数据截止日 YYYY-MM-DD
    quality_mode: Literal["normal", "degraded", "abort"] = "normal"


class FactorDataV1(BaseModel):
    """因子数据产物（PRD P1-4.5）"""

    model_config = _MODEL_CONFIG

    version: Literal["FactorDataV1"] = "FactorDataV1"
    path: str
    factor_names: List[str] = Field(default_factory=list)
    rows: int = Field(ge=0)
    asof: str | None = None


class ReportV1(BaseModel):
    """报告产物（PRD P1-4.5）

    reports-engine run() 出口 metadata 契约。基字段为阶段产物信封，可选字段为
    各报告插件实际回传的兼容信息（extra="forbid" 下须显式声明，否则误判
    extra_forbidden）。run() 经 _to_reportv1_metadata 归一化产出，保证：
    - 基字段齐全（version/path/template/stock_pool/asof）→ 消除 missing
    - 仅含已声明字段 → 消除 extra_forbidden
    """

    model_config = _MODEL_CONFIG

    # ── 阶段产物信封（基字段） ──
    version: Literal["ReportV1"] = "ReportV1"
    path: str
    template: Literal["technical", "fundamental", "both"] = "both"
    stock_pool: List[str] = Field(default_factory=list)
    asof: str | None = None

    # ── 引擎路由兼容字段（各插件 run 回传，均为可选） ──
    plugin_id: str | None = None
    report_type: str | None = None
    # 多产物场景（both 模式生成技术面+基本面两份报告）附加产物路径清单，
    # 由 master engine 用于复制 sidecar manifest（engine.py:641）
    all_artifacts: List[str] = Field(default_factory=list)
    # 报告数据 JSON 路径（backtest / both 聚合 / attribution 落盘 report_data.json）
    report_data_path: str | None = None
    # LLM 深度解读状态（skipped / success / failed）
    llm_status: str | None = None

    # ── 执行监控报告兼容字段（ExecutionReport 信息透传） ──
    mode: str | None = None
    orders_executed: int | None = None
    orders_failed: int | None = None

    # ── 组合优化报告兼容字段 ──
    num_assets: int | None = None
    weight_sum: float | None = None  # P1-5（REQ-2026-1017）：权重和，从 portfolio_weights.json 回填
    optimization_method: str | None = None

    # ── 回测报告兼容字段 ──
    metrics: Dict[str, Any] | None = None
    num_charts: int | None = None

    # ── 报告级 skip 契约（W3，2026-08-31）──────────────────────────────
    # extra="forbid" 下**必须显式声明**，否则 `_to_reportv1_metadata` 归一化时
    # 透传的这三个键会被判 extra_forbidden，skip 语义被静默吞掉——
    # master 管线与定时任务就再也读不到 `skipped`，P0 会在消费侧复活。
    # 语义：阶段没失败（success=True），但**这份报告按契约跳过**（零产物）。
    skipped: bool | None = None
    skip_reason: str | None = None
    skip_message: str | None = None


# ============================================================================
# 校验辅助函数
# ============================================================================


def validate_payload(payload: Any, schema_cls: Type[BaseModel]) -> Tuple[bool, str | None]:
    """校验 dict/payload 是否符合 schema。

    参数：
        payload: 待校验的字典或对象
        schema_cls: Pydantic V1 模型类

    返回：
        (is_valid, error_message)
        - is_valid=True 时 error_message 为 None
        - is_valid=False 时 error_message 包含校验失败详情
    """
    if payload is None:
        return False, "payload is None"
    try:
        if isinstance(payload, BaseModel):
            # 已是 Pydantic 模型，重新校验
            schema_cls.model_validate(payload.model_dump())
        else:
            schema_cls.model_validate(payload)
        return True, None
    except ValidationError as e:
        return False, str(e)


def safe_validate_payload(
    payload: Any,
    schema_cls: Type[BaseModel],
    stage: str = "",
) -> Any:
    """安全校验 payload（不阻断流程）。

    校验失败时仅记 warning 并返回原始 payload，遵循"零回归"原则。
    校验通过时也返回原始 payload（保持 dict 风格访问兼容）。

    参数：
        payload: 待校验的字典
        schema_cls: Pydantic V1 模型类
        stage: 阶段名（用于日志）

    返回：
        原始 payload（无论校验是否通过）
    """
    if payload is None:
        return payload
    is_valid, err = validate_payload(payload, schema_cls)
    if is_valid:
        logger.debug(f"[{stage}] schema 校验通过: {schema_cls.__name__}")
    else:
        logger.warning(f"[{stage}] schema 校验失败 ({schema_cls.__name__}): {err}")
    return payload


# ============================================================================
# 各阶段产物 → 对应 Schema 映射
# ============================================================================

STAGE_SCHEMA_MAP: Dict[str, Type[BaseModel]] = {
    "DATA": CleanedDataV1,
    "FACTOR": FactorDataV1,
    "BACKTEST": BacktestResultV1,
    "EXECUTION": ExecutionReportV1,
    "REPORT": ReportV1,
}
