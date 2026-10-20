"""合成数据溯源与同源校验（R2/R3，纯函数层）。

R2：合成数据在任何路径下都不可被当作真实数据使用
R3：`is_synthetic` 元数据必须反映产物的真实来源

背景：2026-08-28 事故 —— 声明与产物不是同一个东西
--------------------------------------------------
run2 的 18:20 归档中，`summary.md` 自述：

    active_backend: baostock · is_synthetic: False · rows: 2420 · symbols_count: 5

而同归档落盘的 `cleaned_data.parquet` 实际是 **260 行 / 2 标的**，
且经数值级复现确认是 `_generate_synthetic_data()` 的**合成兜底数据**。

根因是三个值来自**三个不同来源**：
- `is_synthetic` 来自 `engine.is_synthetic` —— **上游内存状态**，记录的是"拉取时的意图"
- `rows` / `symbols_count` 来自落盘前的 `df` —— **上游 DataFrame**
- 产物文件内容 —— 落盘后**可能被他人覆盖**，与上面两者无关

只要元数据不从产物推导，"声明"与"产物"就可以是两回事。
**本模块把三者绑成物理同源。**

设计：标记随产物走，元数据从产物算
----------------------------------
1. **产物自证（R2）**：合成数据落盘时把标记写进 **parquet 自身的 `attrs`**，
   而不是 sidecar 文件。理由：sidecar 是独立文件，会被复制/移动/删除时与产物
   分离；而 `attrs` 存在 parquet 内部，**产物在哪标记就在哪，无法被剥离**。
   实测：`attrs` 能经受 parquet 往返与 `pd.concat` 而不丢失。

2. **元数据从产物推导（R3）**：`is_synthetic` / `rows` / `symbols_count`
   一律在落盘后**回读产物**重新计算，不复用上游 df 的值。
   这样即使产物被覆盖，元数据也会反映被覆盖后的真实内容。

3. **同源校验**：三者（产物标记、推导元数据、上游声明）任一不符即 FAIL。
   这是**阻断**而非告警——合成数据冒充真实数据是 Critical 级，
   静默放行的代价远高于误挡。

为何用 attrs 而非列名
---------------------
加一列（如 `is_synthetic`）会污染 schema，导致下游因子计算、质量门、
IC 计算把标记列当成数据列处理。attrs 是 pandas 的元数据通道，
**不进 columns**，实测往返与 concat 均保留。

失败安全（fail-closed）
-----------------------
读不到 / 读坏了 / 标记缺失时，按**保守**处理：
- `read_synthetic_marker` 缺标记 → 返回 `None`（未知），交由调用方按策略处置
- `verify_source_consistency` 遇未知标记且上游声明为合成 → FAIL（宁可挡）

零新依赖：仅标准库 + pandas（pandas 已是 data-engine 硬依赖）。
"""

from __future__ import annotations

import os
from typing import Any, Dict

# ── 标记键（写进 parquet attrs）────────────────────────────────────────────
# 用前缀避免与 pandas 自有元数据或将来其它用途冲突
MARKER_KEY = "jingni_synthetic"
MARKER_VERSION_KEY = "jingni_marker_version"
MARKER_BACKEND_KEY = "jingni_backend"
MARKER_VERSION = "1.0"

# ── 判定状态 ──────────────────────────────────────────────────────────────
PASS = "pass"
FAIL = "fail"


def mark_synthetic(df: Any, backend: str = "synthetic") -> Any:
    """给 DataFrame 打上合成数据标记（原地修改并返回同一个对象）。

    参数:
        df:      待标记的 DataFrame
        backend: 实际后端名（通常为 "synthetic"）
    返回:
        同一个 df（便于链式调用）

    注意：只写 attrs，**不新增任何列**——避免污染 schema 影响下游因子/质量门。
    """
    df.attrs[MARKER_KEY] = True
    df.attrs[MARKER_VERSION_KEY] = MARKER_VERSION
    df.attrs[MARKER_BACKEND_KEY] = str(backend)
    return df


def read_synthetic_marker(path: str) -> bool | None:
    """读取产物中的合成标记。

    返回:
        True  = 产物自述为合成数据
        False = 产物自述为真实数据（显式打了 False 标记）
        None  = **无标记或无法读取**（历史产物 / 文件损坏）

        ⚠️ None 是"未知"而非"真实"：本模块上线前落盘的产物都没有标记，
        一律返回 None。调用方不得把 None 当作 False 使用——那会让
        历史合成数据在升级后继续冒充真实数据。
    """
    if not path or not os.path.isfile(path):
        return None
    try:
        import pandas as pd  # 惰性：便于在无 pandas 环境 import 本模块
    except ImportError:
        return None
    try:
        df = pd.read_parquet(path)
    except Exception:  # noqa: BLE001 损坏/不兼容一律按"未知"处理
        return None
    val = getattr(df, "attrs", {}).get(MARKER_KEY, None)
    if val is None:
        return None
    return bool(val)


def read_provenance(path: str) -> Dict[str, Any]:
    """读取产物的完整溯源信息（合成标记 + 由产物推导的规模）。

    **关键点**：rows / symbols_count 一律**从产物本身**计算，
    不接收任何上游传入的值——这是 R3「元数据必须反映产物真实来源」的核心。

    返回:
        {
          "readable": bool,            # 产物是否可读
          "synthetic_marker": bool|None,
          "marker_version": str|None,
          "marker_backend": str|None,
          "rows": int|None,            # 由产物推导
          "symbols_count": int|None,   # 由产物推导
        }
    """
    out: Dict[str, Any] = {
        "readable": False,
        "synthetic_marker": None,
        "marker_version": None,
        "marker_backend": None,
        "rows": None,
        "symbols_count": None,
    }
    if not path or not os.path.isfile(path):
        return out
    try:
        import pandas as pd
    except ImportError:
        return out
    try:
        df = pd.read_parquet(path)
    except Exception:  # noqa: BLE001
        return out

    out["readable"] = True
    attrs = getattr(df, "attrs", {}) or {}
    if MARKER_KEY in attrs:
        out["synthetic_marker"] = bool(attrs[MARKER_KEY])
        out["marker_version"] = attrs.get(MARKER_VERSION_KEY)
        out["marker_backend"] = attrs.get(MARKER_BACKEND_KEY)
    out["rows"] = int(len(df))
    out["symbols_count"] = int(df["code"].nunique()) if "code" in getattr(df, "columns", []) else None
    return out


# 合成生成器的 schema 指纹（_generate_synthetic_data 的固定输出列）。
# 用于识别**未标记的**历史合成产物——本模块上线前落盘的产物没有 attrs 标记，
# 但仍是合成数据。实测区分度：
#   合成产物 12 列：含 vol / pre_close / change_pct，无 volume
#   真实产物 10 列：含 volume，无 vol / pre_close / change_pct
# 该指纹是**启发式**判据，仅在无标记时作为补充信号，不单独定案
# （保留误报可能，故检测结果记为疑似，交由调用方按策略处置）。
_SYNTHETIC_SCHEMA_MARKERS = ("vol", "pre_close", "change_pct")
_SYNTHETIC_SCHEMA_ABSENT = "volume"


def detect_synthetic_by_schema(df: Any) -> Dict[str, Any]:
    """按 schema 指纹**疑似**判定合成数据（无标记时的补充信号）。

    返回:
        {
          "suspected": bool,    # 是否疑似合成
          "confidence": str,    # "schema_fingerprint" | "none"
          "detail": str,
        }

    ⚠️ 这是启发式判据，不是确定性判据：真实后端理论上也可能输出同名列。
    故只作为**无标记时**的补充信号，且结果标记为"疑似"，
    由调用方决定阻断还是告警——本模块自身不据此直接定案。
    """
    cols = set(getattr(df, "columns", []))
    out: Dict[str, Any] = {"suspected": False, "confidence": "none", "detail": ""}
    if not cols:
        out["detail"] = "无列可判"
        return out

    present = [c for c in _SYNTHETIC_SCHEMA_MARKERS if c in cols]
    absent_ok = _SYNTHETIC_SCHEMA_ABSENT not in cols

    if len(present) == len(_SYNTHETIC_SCHEMA_MARKERS) and absent_ok:
        out["suspected"] = True
        out["confidence"] = "schema_fingerprint"
        out["detail"] = (
            f"命中合成生成器 schema 指纹（含 {present}，缺 {_SYNTHETIC_SCHEMA_ABSENT}）——疑似未标记的合成兜底数据"
        )
    else:
        out["detail"] = (
            f"未命中 schema 指纹（命中 {present or '无'}，{'缺' if absent_ok else '含'} {_SYNTHETIC_SCHEMA_ABSENT}）"
        )
    return out


def verify_source_consistency(
    artifact_path: str,
    declared_synthetic: bool | None = None,
    block_unmarked_synthetic_schema: bool = False,
) -> Dict[str, Any]:
    """校验「产物自述来源」与「上游声明来源」是否同源（R2/R3 核心判据）。

    参数:
        artifact_path:     已落盘的产物路径
        declared_synthetic: 上游声明的 is_synthetic（可空，空则跳过声明比对）

    返回:
        {
          "status": "pass" | "fail",
          "reason": str,
          "provenance": {...},       # 由产物推导的完整溯源
          "declared_synthetic": bool|None,
        }

    参数:
        block_unmarked_synthetic_schema:
            无标记产物命中合成 schema 指纹时是否阻断。
            默认 **False**（仅记录疑似，不阻断）——因为该判据是启发式，
            存在误报可能。生产写入侧建议保持 False，由 A4 的规模矛盾
            判据兜底；**历史扫描**场景可置 True 以最大化检出。

    判定规则（按优先级）：
      1. 产物不可读                      → FAIL（无法自证来源）
      2. 产物标记为合成                  → FAIL（R2：合成数据不得冒充真实数据）
      3. 上游声明合成、产物无标记        → FAIL（fail-closed：宁可挡，
                                            防止标记丢失后被当真实数据）
      4. 上游声明与产物标记矛盾          → FAIL（R3：声明与产物不是同源）
      5. 无标记 + 命中 schema 指纹 + 开关开启 → FAIL（R2 启发式）
      6. 其余                            → PASS
    """
    prov = read_provenance(artifact_path)
    result: Dict[str, Any] = {
        "status": FAIL,
        "reason": "",
        "provenance": prov,
        "declared_synthetic": declared_synthetic,
    }

    if not prov["readable"]:
        result["reason"] = f"R2/R3 阻断：产物不可读，无法自证数据来源: {artifact_path}"
        return result

    marker = prov["synthetic_marker"]

    # 规则 2：产物自述为合成 → 无论上游怎么声明，一律阻断
    if marker is True:
        result["reason"] = (
            "R2 阻断：产物自述为合成兜底数据"
            f"（标记版本 {prov.get('marker_version')}，后端 {prov.get('marker_backend')}）。"
            "合成数据不得被当作真实行情使用——基于它的任何回测结论都是无意义噪声。"
        )
        return result

    # 规则 3：上游声明合成但产物无标记 → fail-closed
    if declared_synthetic is True and marker is None:
        result["reason"] = (
            "R3 阻断：上游声明本次为合成数据，但产物缺少合成标记"
            "（标记丢失或被覆盖）。按 fail-closed 处理，不予放行——"
            "宁可挡下一次正常任务，也不让未标记的模拟数据流入下游。"
        )
        return result

    # 规则 4：声明与产物标记明确矛盾
    if declared_synthetic is False and marker is True:
        # 实际上面的规则 2 已覆盖，此处保留以显式表达该组合的语义，
        # 便于将来若调整规则 2 的处置方式时不会漏掉这条。
        result["reason"] = (
            "R3 阻断：上游声明为真实数据，产物却自述为合成数据——声明与产物来自不同执行主体，元数据不可信。"
        )
        return result

    # 规则 5：无标记 + 命中 schema 指纹（启发式，受开关控制）
    schema_hint: Dict[str, Any] = {"suspected": False, "confidence": "none", "detail": ""}
    if marker is None:
        try:
            import pandas as pd

            schema_hint = detect_synthetic_by_schema(pd.read_parquet(artifact_path))
        except Exception:  # noqa: BLE001 读不到就不做该判据，不击穿
            schema_hint = {"suspected": False, "confidence": "none", "detail": "产物不可读，跳过 schema 判据"}
    result["schema_hint"] = schema_hint

    if schema_hint.get("suspected") and block_unmarked_synthetic_schema:
        result["reason"] = (
            "R2 阻断：产物无合成标记但命中合成生成器 schema 指纹——"
            f"{schema_hint.get('detail')}。历史产物若确为真实数据，请核实后端 schema 后放行。"
        )
        return result

    result["status"] = PASS
    if marker is None:
        src = "产物无标记（历史产物或真实数据）"
    else:
        src = "产物标记为真实数据"
    if schema_hint.get("suspected"):
        # 疑似但不阻断时，必须把信号留在结论里，避免静默吞掉
        result["reason"] = f"R2/R3 通过：{src}，与上游声明一致；⚠️ 但疑似合成（{schema_hint.get('detail')}）"
    else:
        result["reason"] = f"R2/R3 通过：{src}，与上游声明一致"
    return result


def build_provenance_metadata(verdict: Dict[str, Any]) -> Dict[str, Any]:
    """把校验结论整理为可写入 metadata 的结构（供 summary.md / run_manifest 消费）。

    保持扁平、可 JSON 序列化。注意 `is_synthetic` 字段的值取自
    **产物自述**（而非上游声明）——这正是 R3 的要求。
    """
    prov = verdict.get("provenance", {}) or {}
    marker = prov.get("synthetic_marker")
    return {
        "source_provenance": {
            "status": verdict.get("status", FAIL),
            # 产物自述优先；无标记时回落上游声明，并显式标注来源
            "is_synthetic": marker if marker is not None else verdict.get("declared_synthetic"),
            "is_synthetic_source": "artifact_marker" if marker is not None else "upstream_declaration",
            "marker_version": prov.get("marker_version"),
            "marker_backend": prov.get("marker_backend"),
        }
    }
