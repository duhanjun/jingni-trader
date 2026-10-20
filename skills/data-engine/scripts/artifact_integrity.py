"""DATA 阶段产物完整性校验（A4 判据，纯函数层）。

背景：2026-08-28 事故 —— 元数据与产物来自不同执行主体
------------------------------------------------------
run2 的 18:20 归档中，`step_1_DATA/summary.md` 自述：

    rows: 2420 · symbols_count: 5 · active_backend: baostock · is_synthetic: False

而同归档实际落盘的 `cleaned_data.parquet` 却是 **260 行 / 2 标的**，
且经数值级复现确认是 `_generate_synthetic_data()` 的**合成兜底数据**
（与真实生成器输出逐位相同，7 列 × 260 行全零差）。

即：**元数据由真实 baostock 拉取写入，产物文件随后被并发进程的合成数据覆盖**。
二者来自不同的执行主体，元数据完全无法反映产物真实内容。

为何这是高危缺陷：它**反向掩盖自身**。审计者查 `summary.md` 会得出
「数据来自 baostock、质量 normal、无 PIT 违规」的结论，而实际产物是
几何布朗运动生成的随机数——基于它算出的任何绩效指标都是无意义噪声。

A4 判据的作用
-------------
「元数据自述 vs 实际落盘内容」的矛盾，是本缺陷的**指纹特征**：
- 成本极低（一次 parquet 读取 + 两个计数器）
- 零误报风险（正常路径下元数据即由同一 DataFrame 计算得出，必然一致）
- 覆盖全部污染场景（无论是合成数据覆盖、并发互盖还是截断）

故 A4 定为**阻断项**而非告警——告警会被忽略，阻断不会。

设计约束
--------
- **零新依赖**：仅 Python 标准库 + pandas（本模块被 data-engine 引用，
  pandas 已是硬依赖）。
- **纯函数**：不写文件、不改状态、不打日志（日志留给调用方），便于单测。
- **失败安全（fail-closed）**：读不到 / 读坏了 / 缺列 → 一律返回 FAIL。
  宁可误挡一次正常任务，也不放行一份可疑产物——与 `_cache_fingerprint_matches`
  「无 sidecar 视为不匹配」的安全侧取舍一致。

复用说明
--------
`scripts/report_artifact_health.py` 的 `data_content_vs_metadata` 检查项是
本判据的**事后检测版**（用于报告产物挑选）。两者判据同源，但：
- 本模块位于**写入侧**，判定结果为**阻断**；
- 报告侧位于**消费侧**，判定结果为**健康度降级 + 告警**。
改动判据阈值时两处须同步，否则会出现「写入时放行、消费时报警」的割裂。
"""

from __future__ import annotations

import os
from typing import Any, Dict

# ── 判定状态 ──────────────────────────────────────────────────────────────
PASS = "pass"
FAIL = "fail"

# ── 阈值 ──────────────────────────────────────────────────────────────────
# 实际行数 / 标的数 不得低于自述值的该比例。
# 设为 1.0 表示**严格相等**——正常路径下元数据即由同一 DataFrame 计算得出
# （engine.py: metadata["rows"] = len(df)、symbols_count = df["code"].nunique()），
# 二者必然严格相等，故无需容差。留作常量是为将来若引入「允许部分标的失败」
# 的降级策略时只需改此一处。
_MIN_ROW_COVERAGE = 1.0
_MIN_SYMBOL_COVERAGE = 1.0

# 校验所需的列
_CODE_COL = "code"


def _read_parquet(path: str) -> Any | None:
    """惰性读取 parquet；文件缺失或读取失败返回 None（吞异常，交由调用方判 FAIL）。"""
    if not path or not os.path.isfile(path):
        return None
    try:
        import pandas as pd  # 惰性：便于在无 pandas 环境 import 本模块
    except ImportError:
        return None
    try:
        return pd.read_parquet(path)
    except Exception:  # noqa: BLE001 产物损坏/版本不兼容一律按「读不到」处理
        return None


def verify_daily_artifact(
    artifact_path: str,
    declared_rows: int | None,
    declared_symbols: int | None,
) -> Dict[str, Any]:
    """校验日线产物与元数据自述是否一致（A4 判据核心）。

    参数:
        artifact_path:    落盘的 cleaned_data.parquet 路径
        declared_rows:    元数据自述的行数（engine.py metadata["rows"]）
        declared_symbols: 元数据自述的标的数（metadata["symbols_count"]）

    返回:
        {
          "status": "pass" | "fail",
          "reason": str,              # 人类可读判定说明（pass 时也给出，便于审计留痕）
          "declared_rows": int|None,
          "actual_rows": int|None,
          "declared_symbols": int|None,
          "actual_symbols": int|None,
        }
    """
    result: Dict[str, Any] = {
        "status": FAIL,
        "reason": "",
        "declared_rows": declared_rows,
        "actual_rows": None,
        "declared_symbols": declared_symbols,
        "actual_symbols": None,
    }

    # ① 产物必须存在且可读（fail-closed）
    df = _read_parquet(artifact_path)
    if df is None:
        result["reason"] = f"A4 阻断：日线产物不可读或不存在: {artifact_path}"
        return result

    # ② 自述值必须存在且为正整数 —— 缺失即无法校验，按 fail-closed 处理
    if not isinstance(declared_rows, int) or declared_rows <= 0:
        result["reason"] = f"A4 阻断：元数据未提供有效的 rows 自述值（收到 {declared_rows!r}），无法校验产物完整性"
        return result

    actual_rows = int(len(df))
    result["actual_rows"] = actual_rows

    # ③ 标的数：缺 code 列即无法校验，同样 fail-closed
    if _CODE_COL not in getattr(df, "columns", []):
        result["reason"] = f"A4 阻断：日线产物缺少 {_CODE_COL} 列，无法校验标的数"
        return result
    actual_symbols = int(df[_CODE_COL].nunique())
    result["actual_symbols"] = actual_symbols

    # ④ 核心判据：行数严格一致
    if actual_rows < declared_rows * _MIN_ROW_COVERAGE:
        result["reason"] = (
            "A4 阻断：DATA 产物与元数据自相矛盾 —— "
            f"自述 {declared_rows} 行，实际落盘仅 {actual_rows} 行"
            f"（标的数 自述 {declared_symbols} / 实际 {actual_symbols}）。"
            "该产物疑似被并发任务覆盖或写入被截断，下游结论不可信。"
        )
        return result

    # ⑤ 标的数一致（declared_symbols 缺失时跳过此项，不因缺元数据而误挡）
    if isinstance(declared_symbols, int) and declared_symbols > 0:
        if actual_symbols < declared_symbols * _MIN_SYMBOL_COVERAGE:
            result["reason"] = (
                "A4 阻断：DATA 产物标的数与元数据自相矛盾 —— "
                f"自述 {declared_symbols} 个标的，实际落盘仅 {actual_symbols} 个"
                f"（行数 自述 {declared_rows} / 实际 {actual_rows}）。"
                "该产物疑似被并发任务覆盖，下游结论不可信。"
            )
            return result

    result["status"] = PASS
    result["reason"] = f"A4 通过：产物与元数据一致（{actual_rows} 行 / {actual_symbols} 标的）"
    return result


def build_integrity_metadata(verdict: Dict[str, Any]) -> Dict[str, Any]:
    """把校验结论整理为可写入 metadata 的结构（供 summary.md / run_manifest 消费）。

    保持扁平、可 JSON 序列化，字段名与 verify_daily_artifact 对齐，
    便于审计时直接对账。
    """
    return {
        "artifact_integrity": {
            "status": verdict.get("status", FAIL),
            "declared_rows": verdict.get("declared_rows"),
            "actual_rows": verdict.get("actual_rows"),
            "declared_symbols": verdict.get("declared_symbols"),
            "actual_symbols": verdict.get("actual_symbols"),
        }
    }
