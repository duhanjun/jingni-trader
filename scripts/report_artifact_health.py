#!/usr/bin/env python3
"""报告产物健康度评估与选取（纯函数层，零副作用、可单测）。

背景：2026-08-28 事故，本模块根治其中两个缺陷
------------------------------------------------
缺陷 A · 覆盖式汇集
    ``validate_7_reports_e2e.py`` 用 ``glob.glob(archives/**/artifacts/*.html)``
    收集报告后逐个 ``shutil.copy2`` 到同一汇集目录。**同一 run 的多个归档批次
    会静默互相覆盖**，glob 返回序的最后一个胜出。实测 run2 有两个归档：
    10:31 批次（真跑：成交 4 笔、年化 -3.81%、回撤 -35.25%）与 18:20 批次
    （空跑：130 天零持仓零成交、绩效全 0）。汇集时后者覆盖前者，交付出去的
    report.html 因此呈「年化 0.00% / 夏普 0.000 / 回撤 0.00%」。

缺陷 B · 退化无告警
    空跑产物被当作正常报告渲染，HTML 上没有任何「零成交 / 数据退化」提示，
    读者无从分辨「策略真的不赚钱」与「压根没跑起来」。静默产出看似正常的
    错误数字，比直接报错危险得多。

修复策略（职责边界）
--------------------
本模块**只评估与选取，不拷贝、不删改任何产物**：
  1. ``assess_archive_health`` 逐归档判定健康度，输出可审计的逐项明细；
  2. ``pick_best_candidate`` 按「健康优先、其次最新」挑选；全部退化时
     返回最新一个**并附显式告警**——绝不静默交付，也绝不假装成功。

已知局限（诚实标注，勿据此过度推断）
------------------------------------
- ``ledger.jsonl`` 位于 run 工作目录（不在归档内），反映该 run **最新**账本
  状态；单归档 run 无歧义，多归档 run 下该检查对旧归档可能失真，故其权重
  低于归档内的 ``backtest_result.json``（后者是归档内自包含的权威记录）。
- 本模块只回答「哪份产物更可信」，**不修复数据本身**。run3/run4 虽非空跑，
  仍受 OPEN-2026-0828-09（信号取值域 {0,1} 致只买不卖）污染，须待 Damon
  裁定信号缺陷修法后全量重跑。
"""

from __future__ import annotations

import glob
import json
import os
import re
from typing import Any, Dict, List, Tuple

# ── 健康度状态 ────────────────────────────────────────────────────────────
STATUS_HEALTHY = "healthy"
STATUS_DEGRADED = "degraded"
STATUS_UNKNOWN = "unknown"

# 状态优先级（数值越小越优先被选中）：健康 > 退化 > 未知
_STATUS_RANK: Dict[str, int] = {
    STATUS_HEALTHY: 0,
    STATUS_DEGRADED: 1,
    STATUS_UNKNOWN: 2,
}

# ── 退化判据阈值 ──────────────────────────────────────────────────────────
# 净值序列至少要有 2 个不同取值；恒为初始资金即零成交空跑
_MIN_EQUITY_UNIQUE = 2
# 实际行数不得低于 summary.md 自述行数的该比例（元数据与内容自相矛盾即退化）
_MIN_ROW_COVERAGE = 0.9
# 实际标的数不得低于 summary.md 自述标的数的该比例
_MIN_SYMBOL_COVERAGE = 0.9

# 降级占位报告的特征串（reports-engine 降级渲染器产出，见 attribution render.py）
_DEGRADED_HTML_MARKERS = ("降级报告", "未检测到交易记录")

_SUMMARY_ROWS_RE = re.compile(r"\*\*rows\*\*\s*[:：]\s*(\d+)")
_SUMMARY_SYMBOLS_RE = re.compile(r"\*\*symbols_count\*\*\s*[:：]\s*(\d+)")


# ── 底层只读工具（全部惰性、全部吞异常转 None，绝不击穿调用方）──────────────


def _read_json(path: str) -> Dict[str, Any] | None:
    """读取 JSON；文件缺失或解析失败返回 None。"""
    if not path or not os.path.isfile(path):
        return None
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _read_parquet(path: str) -> Any | None:
    """惰性读取 parquet；pandas 缺失或读取失败返回 None（不引入硬依赖）。"""
    if not path or not os.path.isfile(path):
        return None
    try:
        import pandas as pd  # 惰性导入：本模块在无 pandas 环境亦可 import
    except ImportError:
        return None
    try:
        return pd.read_parquet(path)
    except Exception:  # noqa: BLE001 产物损坏按「读不到」处理，交由调用方降级
        return None


def _first_existing(base_dir: str, pattern: str) -> str | None:
    """在 base_dir 下按 pattern 取第一个匹配的文件路径（无匹配返回 None）。"""
    if not base_dir or not os.path.isdir(base_dir):
        return None
    hits = sorted(glob.glob(os.path.join(base_dir, pattern), recursive=True))
    for hit in hits:
        if os.path.isfile(hit):
            return hit
    return None


def _parse_summary_md(path: str) -> Dict[str, int | None]:
    """从 step_1_DATA/summary.md 解析元数据自述的 rows / symbols_count。"""
    out: Dict[str, int | None] = {"rows": None, "symbols_count": None}
    if not path or not os.path.isfile(path):
        return out
    try:
        with open(path, encoding="utf-8") as f:
            text = f.read()
    except OSError:
        return out
    m = _SUMMARY_ROWS_RE.search(text)
    if m:
        out["rows"] = int(m.group(1))
    m = _SUMMARY_SYMBOLS_RE.search(text)
    if m:
        out["symbols_count"] = int(m.group(1))
    return out


# ── 健康度评估 ────────────────────────────────────────────────────────────


def assess_archive_health(
    archive_dir: str,
    html_path: str | None = None,
    work_dir: str | None = None,
    execution_metadata: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """评估单个归档目录的产物健康度。

    参数:
        archive_dir: 形如 ``<work_dir>/archives/<YYYYMMDD_HHMMSS>`` 的归档目录
        html_path:   该归档下的报告 HTML（用于检测降级占位页），可空
        work_dir:    run 工作目录；缺省由 archive_dir 上溯两级推导
        execution_metadata: EXECUTION 阶段 metadata（``orders_executed`` /
            ``ledger_written``）。**强烈建议传入**：W3/F2 之后账本文件大小已
            不能作为"本轮有无成交"的判据（详见「检查 4」注释），不传时该检查
            回落到文件大小判据，无法识别「本轮 0 成交但历史账本非空」这一形态。

    返回:
        {
          "archive_dir": str,
          "archive_name": str,          # 归档时间戳目录名（用于「最新」比较）
          "status": healthy|degraded|unknown,
          "reasons": [str, ...],        # 退化原因（空列表=健康），可直接对外展示
          "checks": {name: {...}},      # 逐项明细，便于审计与回归定位
        }
    """
    archive_dir = os.path.abspath(archive_dir)
    archive_name = os.path.basename(archive_dir.rstrip(os.sep)) or archive_dir
    if work_dir is None:
        # <work_dir>/archives/<ts> → 上溯两级
        work_dir = os.path.dirname(os.path.dirname(archive_dir))

    checks: Dict[str, Dict[str, Any]] = {}
    reasons: List[str] = []

    def _record(name: str, state: str, detail: Dict[str, Any], reason: str = "") -> None:
        """登记一项检查；state ∈ {pass, fail, skip}。fail 即记入退化原因。"""
        entry = {"status": state}
        entry.update(detail)
        checks[name] = entry
        if state == "fail" and reason:
            reasons.append(reason)

    # ── 检查 1：回测成交笔数（归档内自包含，权重最高）─────────────────────
    bt_json = _first_existing(archive_dir, os.path.join("step_*_BACKTEST", "artifacts", "backtest_result.json"))
    bt = _read_json(bt_json) if bt_json else None
    metrics = bt.get("metrics") if bt else None
    if isinstance(metrics, dict) and "total_trades" in metrics:
        trades = metrics.get("total_trades")
        if isinstance(trades, (int, float)) and trades > 0:
            _record("backtest_trades", "pass", {"total_trades": trades})
        else:
            _record(
                "backtest_trades",
                "fail",
                {"total_trades": trades},
                f"回测零成交（total_trades={trades}）——本次回测未产生任何交易，绩效指标无意义",
            )
    else:
        _record("backtest_trades", "skip", {"reason": "归档内无 backtest_result.json（非回测类报告）"})

    # ── 检查 2：净值序列是否有波动（恒值=空跑）─────────────────────────────
    eq_path = _first_existing(archive_dir, os.path.join("step_*_BACKTEST", "artifacts", "equity_curve.parquet"))
    eq_df = _read_parquet(eq_path) if eq_path else None
    if eq_df is not None and "equity" in getattr(eq_df, "columns", []):
        n_unique = int(eq_df["equity"].nunique())
        max_pos = int(eq_df["position_count"].max()) if "position_count" in eq_df.columns else None
        if n_unique >= _MIN_EQUITY_UNIQUE:
            _record("equity_variation", "pass", {"equity_unique": n_unique, "max_position_count": max_pos})
        else:
            _record(
                "equity_variation",
                "fail",
                {"equity_unique": n_unique, "max_position_count": max_pos},
                f"净值恒定无波动（equity 仅 {n_unique} 个取值"
                + (f"，全程持仓数最大 {max_pos}" if max_pos is not None else "")
                + "）——策略未实际建仓",
            )
    else:
        _record("equity_variation", "skip", {"reason": "归档内无 equity_curve.parquet（该产物仅存于 run 工作目录）"})

    # ── 检查 3：DATA 阶段「元数据自述 vs 实际落盘内容」一致性 ──────────────
    # run2 空跑的直接成因即在此：summary.md 自述 2420 行 / 5 标的，
    # 实际落盘却只有 260 行 / 2 标的（落到共享路径被他人覆盖后的陈旧内容）。
    cleaned = _first_existing(archive_dir, os.path.join("step_*_DATA", "artifacts", "cleaned_data.parquet"))
    summary_md = _first_existing(archive_dir, os.path.join("step_*_DATA", "summary.md"))
    declared = _parse_summary_md(summary_md) if summary_md else {"rows": None, "symbols_count": None}
    df = _read_parquet(cleaned) if cleaned else None
    if df is not None and declared.get("rows"):
        rows_actual = int(len(df))
        rows_declared = int(declared["rows"])
        sym_actual = int(df["code"].nunique()) if "code" in getattr(df, "columns", []) else None
        sym_declared = declared.get("symbols_count")
        ratio = rows_actual / rows_declared if rows_declared else 0.0
        detail = {
            "rows_declared": rows_declared,
            "rows_actual": rows_actual,
            "symbols_declared": sym_declared,
            "symbols_actual": sym_actual,
        }
        sym_bad = (
            sym_declared is not None and sym_actual is not None and sym_actual < sym_declared * _MIN_SYMBOL_COVERAGE
        )
        if ratio < _MIN_ROW_COVERAGE or sym_bad:
            _record(
                "data_content_vs_metadata",
                "fail",
                detail,
                "DATA 产物与元数据自相矛盾：summary.md 自述 "
                f"{rows_declared} 行 / {sym_declared} 标的，实际落盘仅 {rows_actual} 行"
                + (f" / {sym_actual} 标的" if sym_actual is not None else "")
                + "——数据被截断或遭共享路径覆盖",
            )
        else:
            _record("data_content_vs_metadata", "pass", detail)
    else:
        _record(
            "data_content_vs_metadata",
            "skip",
            {"reason": "归档内无 cleaned_data.parquet 或 summary.md 未提供 rows 自述"},
        )

    # ── 检查 4：执行账本（W3/F3 口径：优先按 EXECUTION **契约字段**判定）────
    # 为什么不能只看文件大小（F2 之后）：
    #   W3/F2 起 EXECUTION 降级时**不再写空账本**。于是
    #     · "0 字节"不再等价于"本轮无成交"（该文件可能压根不是本轮产物）；
    #     · **更危险的是**："非空"也不等价于"本轮有成交"——历史/他人账本非空
    #       而本轮 0 成交，正是本次 P0 的成因形态，而旧判据会把它判成 **pass**，
    #       「本轮无成交」在这一处彻底失明。
    # 故判据改为契约字段优先（与 plugins/attribution_report/render.py 的 F3 同口径）：
    #   · orders_executed 声明 ≤ 0        → fail（本轮无成交，账本里的成交非本轮）
    #   · ledger_written is False         → fail（EXECUTION 声明本轮未写账本）
    #   · 契约未声明（未提供 metadata）    → 回落到文件大小判据（保持既有行为）
    ledger = _first_existing(archive_dir, os.path.join("step_*_EXECUTION", "artifacts", "*.jsonl"))
    if ledger is None and work_dir:
        ledger = _first_existing(work_dir, os.path.join("execution", "ledger.jsonl"))
    size = os.path.getsize(ledger) if ledger else None

    _orders = None
    if isinstance(execution_metadata, dict):
        _raw = execution_metadata.get("orders_executed", None)
        if _raw is not None and not isinstance(_raw, bool):
            try:
                _orders = int(_raw)
            except (TypeError, ValueError):
                _orders = None
    _written = execution_metadata.get("ledger_written") if isinstance(execution_metadata, dict) else None

    if _orders is not None and _orders <= 0:
        _record(
            "execution_ledger",
            "fail",
            {
                "ledger_bytes": size,
                "ledger_path": ledger,
                "orders_executed": _orders,
                "judged_by": "contract",
            },
            f"EXECUTION 声明本轮成交 {_orders} 笔（契约字段 orders_executed）——"
            "账本内成交不属于本轮，不得据此计算本轮绩效",
        )
    elif _written is False:
        _record(
            "execution_ledger",
            "fail",
            {
                "ledger_bytes": size,
                "ledger_path": ledger,
                "ledger_written": False,
                "judged_by": "contract",
            },
            "EXECUTION 声明本轮未写账本（契约字段 ledger_written=False）",
        )
    elif ledger is None:
        _record("execution_ledger", "skip", {"reason": "未找到 ledger.jsonl（非执行类报告）"})
    elif size and size > 0:
        _record("execution_ledger", "pass", {"ledger_bytes": size, "judged_by": "file_size"})
    else:
        _record(
            "execution_ledger",
            "fail",
            {"ledger_bytes": 0, "ledger_path": ledger, "judged_by": "file_size"},
            "执行账本为空（ledger.jsonl 0 字节）——EXECUTION 未产生任何成交记录",
        )

    # ── 检查 5：报告 HTML 本身是否为降级占位页 ─────────────────────────────
    if html_path and os.path.isfile(html_path):
        try:
            with open(html_path, encoding="utf-8") as f:
                head = f.read(4096)
        except OSError:
            head = ""
        hit = next((m for m in _DEGRADED_HTML_MARKERS if m in head), None)
        if hit:
            _record(
                "html_degraded_marker",
                "fail",
                {"marker": hit},
                f"报告为降级占位页（命中特征串「{hit}」）——无真实数据可展示",
            )
        else:
            _record("html_degraded_marker", "pass", {})
    else:
        _record("html_degraded_marker", "skip", {"reason": "未提供 html_path"})

    # ── 汇总状态：任一 fail 即退化；否则有 pass 即健康；全 skip 则未知 ──────
    if any(c["status"] == "fail" for c in checks.values()):
        status = STATUS_DEGRADED
    elif any(c["status"] == "pass" for c in checks.values()):
        status = STATUS_HEALTHY
    else:
        status = STATUS_UNKNOWN

    return {
        "archive_dir": archive_dir,
        "archive_name": archive_name,
        "status": status,
        "reasons": reasons,
        "checks": checks,
    }


# ── 候选选取 ──────────────────────────────────────────────────────────────


def pick_best_candidate(candidates: List[Dict[str, Any]]) -> Tuple[Dict[str, Any] | None, List[str]]:
    """从同名报告的多个归档候选中挑选最优产物，并给出显式告警。

    选取规则（**健康优先于新鲜**）：
      1. 先按健康度分档：healthy > degraded > unknown；
      2. 同档内取归档时间戳**最新**者（稳定排序，保持最新优先）；
      3. 全部退化时仍返回最新一个，但**必须**附带退化告警——
         宁可交付带告警的真实产物，也不静默丢弃线索。

    参数:
        candidates: 每项须含 ``archive_name`` / ``status`` / ``reasons``

    返回:
        (选中的候选 或 None, 告警列表)
    """
    if not candidates:
        return None, []

    warnings: List[str] = []

    # 先按归档时间戳倒序（最新在前），再对状态做稳定排序 → 同档内最新者胜出
    ordered = sorted(candidates, key=lambda c: str(c.get("archive_name", "")), reverse=True)
    ordered.sort(key=lambda c: _STATUS_RANK.get(str(c.get("status", STATUS_UNKNOWN)), _STATUS_RANK[STATUS_UNKNOWN]))
    best = ordered[0]

    newest = max(candidates, key=lambda c: str(c.get("archive_name", "")))
    best_name = str(best.get("archive_name", ""))
    newest_name = str(newest.get("archive_name", ""))

    # 退化候选逐一告警（不论是否被选中，都留下痕迹）
    for cand in sorted(candidates, key=lambda c: str(c.get("archive_name", ""))):
        if cand.get("status") == STATUS_DEGRADED:
            why = "；".join(cand.get("reasons") or ["（未给出具体原因）"])
            warnings.append(f"退化产物 {cand.get('archive_name')}：{why}")

    if best_name != newest_name:
        if best.get("status") == STATUS_HEALTHY and newest.get("status") != STATUS_HEALTHY:
            warnings.append(
                f"⚠️ 最新归档 {newest_name} 为退化产物，已回退选用较早的健康归档 {best_name}。"
                f"注意：该健康产物非最新批次，其上游数据/代码状态与当前可能不同，"
                f"须结合上方退化原因一并复核。"
            )
        else:
            warnings.append(
                f"⚠️ 已选用归档 {best_name}（非最新 {newest_name}），"
                f"选中态 {best.get('status')} / 最新态 {newest.get('status')}。"
            )

    if best.get("status") == STATUS_UNKNOWN:
        warnings.append(f"⚠️ 归档 {best_name} 健康度未知（全部检查项均被跳过），无法判定产物是否可用，请人工复核。")

    return best, warnings


def build_health_sidecar(entries: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """构造可落盘的产物健康度台账（供 CI/人工审计消费）。

    参数:
        entries: {报告文件名: {"archive_name", "status", "reasons", "warnings"}}

    返回:
        含 ``summary`` 汇总与 ``reports`` 明细的字典（JSON 可序列化）
    """
    reports = {}
    degraded: List[str] = []
    for name in sorted(entries):
        item = dict(entries[name])
        item.setdefault("reasons", [])
        item.setdefault("warnings", [])
        reports[name] = item
        if item.get("status") == STATUS_DEGRADED:
            degraded.append(name)
    return {
        "schema_version": "1.0",
        "summary": {
            "total": len(reports),
            "degraded": len(degraded),
            "degraded_reports": degraded,
        },
        "reports": reports,
    }
