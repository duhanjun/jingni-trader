#!/usr/bin/env python3
"""历史归档元数据/产物一致性扫描（A4 判据的消费侧回放）。

为何需要本脚本（职责边界）
--------------------------
A4 判据（`scripts/artifact_integrity.py`）位于**写入侧**：产物落盘瞬间回读复核，
不符即阻断。它对**已存在的历史产物不生效**——那些产物是过去写下的，
不会再走一次写入流程。

故历史污染面需要**消费侧回放**：直接对既有归档执行同一套判据。
本脚本即用 `verify_daily_artifact` 逐个归档比对 `summary.md` 自述与
`artifacts/cleaned_data.parquet` 实际内容，判定并记录。

**判据与本脚本同源**（都调 `verify_daily_artifact`），不存在两套实现漂移。

扫描结果的三态（重要，勿合并）
------------------------------
- `fail`        元数据与产物不符 → 污染（本脚本的核心目标）
- `pass`        一致 → 干净
- `unverifiable` 缺 parquet 或 summary 未提供 rows 自述 → **无法判定**，
                 绝不可计入「干净」——它与 pass 是不同语义，混在一起
                 会让计数失真（详见报告输出的分别计数）

污染成因细分
------------
对判为 `fail` 的归档，进一步用**真实的**
`DataEngine._generate_synthetic_data()` 做溯源（调用真实实现，不复刻）：
- `synthetic`  与合成生成器逐位相同 → 合成兜底数据覆盖
- `other`      不是合成数据 → 截断 / 并发互盖 / 其它成因

该细分决定了处置方式：合成覆盖说明**当时数据源全挂了**，
截断说明**写入被中断**，二者不是一回事。

用法
----
    # 扫描默认全域（仓库内全部 step_*_DATA 归档）
    python scripts/scan_artifact_integrity.py

    # 指定根与输出
    python scripts/scan_artifact_integrity.py --root <dir> --out <report.json>

    # 跳过合成溯源（加速，适合只要计数）
    python scripts/scan_artifact_integrity.py --no-trace

零新依赖：仅标准库 + pandas（pandas 已是 data-engine 硬依赖）。
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import sys
from typing import Any, Dict, List

# 扫描全域的默认根（仓库根）。
# 本脚本位于 <repo>/core/skills/jingni-tech/jingni-trader/scripts/ 下，
# 到仓库根需上溯 5 级：scripts → jingni-trader → jingni-tech → skills → core → <repo>
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_DEFAULT_ROOT = os.path.abspath(os.path.join(_SCRIPT_DIR, "..", "..", "..", "..", ".."))
_SKILL_ROOT = os.path.abspath(os.path.join(_SCRIPT_DIR, ".."))
_A_TREE = _SKILL_ROOT  # core/skills/jingni-tech/jingni-trader
_DATA_ENGINE_DIR = os.path.join(_A_TREE, "skills", "data-engine")

# summary.md 中的元数据自述字段
_ROWS_RE = re.compile(r"\*\*rows\*\*\s*[:：]\s*(\d+)")
_SYMBOLS_RE = re.compile(r"\*\*symbols_count\*\*\s*[:：]\s*(\d+)")
_BACKEND_RE = re.compile(r"\*\*active_backend\*\*\s*[:：]\s*(\S+)")
_SYNTH_RE = re.compile(r"\*\*is_synthetic\*\*\s*[:：]\s*(\S+)")
_RANGE_RE = re.compile(r"\*\*date_range\*\*\s*[:：]\s*(\S+\s*~\s*\S+)")

# 参与合成溯源的数值列
_TRACE_COLS = ["open", "high", "low", "close", "vol"]
_TRACE_TOL = 1e-9


def _import_verify():
    """按路径加载 artifact_integrity 的判定函数（不依赖 scripts 槽位）。

    ⚠️ 必须按文件路径加载，不能 `sys.path.insert` 后直接 import：
    本脚本自身位于 `<skill_root>/scripts/`，该目录已在 sys.path 上，
    若在 data-engine/scripts 下查找会与同名模块混淆；更重要的是
    `sys.modules['scripts']` 是全局共享槽位，任何先前的注册都会影响解析。
    按路径加载可保证无论从哪个 cwd 运行都取到同一个判据实现
    （与 A4 写入侧同源，避免两套实现漂移）。
    """
    path = os.path.join(_DATA_ENGINE_DIR, "scripts", "artifact_integrity.py")
    if not os.path.isfile(path):
        raise RuntimeError(f"判据模块不存在: {path}")
    spec = importlib.util.spec_from_file_location("_scan_artifact_integrity", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"无法加载判据模块: {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_scan_artifact_integrity"] = mod
    spec.loader.exec_module(mod)
    return mod.verify_daily_artifact


def _parse_summary(path: str) -> Dict[str, Any]:
    """解析 step_*_DATA/summary.md 的自述字段。"""
    out: Dict[str, Any] = {
        "rows": None,
        "symbols_count": None,
        "active_backend": None,
        "is_synthetic": None,
        "date_range": None,
    }
    if not os.path.isfile(path):
        return out
    try:
        with open(path, encoding="utf-8") as f:
            text = f.read()
    except OSError:
        return out
    m = _ROWS_RE.search(text)
    if m:
        out["rows"] = int(m.group(1))
    m = _SYMBOLS_RE.search(text)
    if m:
        out["symbols_count"] = int(m.group(1))
    m = _BACKEND_RE.search(text)
    if m:
        out["active_backend"] = m.group(1)
    m = _SYNTH_RE.search(text)
    if m:
        out["is_synthetic"] = m.group(1).lower() in ("true", "1", "yes")
    m = _RANGE_RE.search(text)
    if m:
        out["date_range"] = m.group(1)
    return out


def _load_synthetic_generator():
    """加载真实的 _generate_synthetic_data（不重新实现）。

    失败返回 None（如依赖缺失），调用方据此跳过溯源而非误判。
    """
    engine_py = os.path.join(_DATA_ENGINE_DIR, "engine.py")
    if not os.path.isfile(engine_py):
        return None
    try:
        saved = {k: sys.modules.get(k) for k in list(sys.modules) if k == "scripts" or k.startswith("scripts.")}
        for k in list(sys.modules):
            if k == "scripts" or k.startswith("scripts."):
                sys.modules.pop(k, None)
        scripts_dir = os.path.join(_DATA_ENGINE_DIR, "scripts")
        init_py = os.path.join(scripts_dir, "__init__.py")
        if os.path.exists(init_py):
            spec = importlib.util.spec_from_file_location("scripts", init_py, submodule_search_locations=[scripts_dir])
            pkg = importlib.util.module_from_spec(spec)
            sys.modules["scripts"] = pkg
            spec.loader.exec_module(pkg)
        spec = importlib.util.spec_from_file_location("_scan_de_engine", engine_py)
        mod = importlib.util.module_from_spec(spec)
        sys.modules["_scan_de_engine"] = mod
        spec.loader.exec_module(mod)
        return mod.DataEngine.__new__(mod.DataEngine)._generate_synthetic_data
    except Exception:  # noqa: BLE001 溯源是增强能力，失败不应击穿扫描
        return None
    finally:
        for k in [k for k in sys.modules if k == "scripts" or k.startswith("scripts.")]:
            sys.modules.pop(k, None)
        for k, v in saved.items():
            if v is not None:
                sys.modules[k] = v


def _candidate_param_sets(archived, declared_range: str | None):
    """枚举合成生成器的可能入参组合（日期区间 × 标的次序）。

    为何必须枚举而非直接用 summary.md 自述值
    ----------------------------------------
    合成数据是**覆盖者**写入的，其生成参数与 summary.md 中记录的
    （真实拉取的）参数**不是同一套**。实测 run2 18:20 归档：
    自述 date_range 为 `2023-01-03 ~ 2024-12-31`（真实 baostock 拉取），
    但落盘的合成数据实际覆盖 `2024-01-01 ~ 2024-06-28`（260 行 / 2 标的）。
    若直接拿自述区间重跑会得到 1042 行，与归档 260 行对不上，
    从而**误判为「非合成数据」**——漏报比误报危险得多。

    故候选来源有两处：summary.md 自述区间、以及归档产物自身的实际日期跨度。

    标的次序为何也要枚举
    --------------------
    生成器按 symbols 传入顺序逐个标的循环，顺序不同则 np.random 抽到的
    起始价/漂移/波动都不同（实测：必须用 `['600000.SH','000001.SZ']`
    而非字典序才能逐位复现）。比对虽按 (code,date) 合并、与顺序无关，
    但**生成值**依赖顺序，故须枚举。
    """
    from itertools import permutations

    ranges: List[tuple] = []
    if declared_range and "~" in declared_range:
        try:
            s, e = [x.strip() for x in declared_range.split("~")]
            ranges.append((s, e))
        except ValueError:
            pass
    # 归档自身的实际跨度（合成数据的真实生成区间）
    if "date" in archived.columns and len(archived):
        try:
            import pandas as pd

            dmin = pd.Timestamp(archived["date"].min()).strftime("%Y-%m-%d")
            dmax = pd.Timestamp(archived["date"].max()).strftime("%Y-%m-%d")
            if (dmin, dmax) not in ranges:
                ranges.append((dmin, dmax))
        except Exception:  # noqa: BLE001
            pass

    codes = list(dict.fromkeys(archived["code"].tolist())) if "code" in archived.columns else []
    # 全排列数量随标的数阶乘增长，限制上限避免组合爆炸
    if len(codes) <= 4:
        orders = [list(p) for p in permutations(codes)]
    else:
        orders = [codes, list(reversed(codes))]

    return [(r, o) for r in ranges for o in orders]


def _trace_synthetic(archived, declared_range: str | None, gen) -> Dict[str, Any]:
    """判定归档产物是否为合成生成器输出。

    枚举可能的入参组合重跑**真实**生成器，任一组合逐位相同即判定为合成数据。
    调用真实实现而非复刻（纪律 P7 附则二）。
    """
    out: Dict[str, Any] = {"is_synthetic": False, "detail": "未溯源", "attempts": 0}
    if gen is None:
        out["detail"] = "合成生成器不可用，跳过溯源"
        return out

    cols = [c for c in _TRACE_COLS if c in archived.columns]
    if not cols:
        out["detail"] = "归档无参与比对的数值列"
        return out

    best_diff = None
    tried = 0
    for (start, end), codes in _candidate_param_sets(archived, declared_range):
        if not codes or not start or not end:
            continue
        tried += 1
        try:
            generated = gen(codes, start, end)
        except Exception:  # noqa: BLE001 某组合失败不影响其余组合
            continue
        if len(generated) != len(archived):
            continue
        gcols = [c for c in cols if c in generated.columns]
        try:
            merged = archived[["code", "date"] + gcols].merge(
                generated[["code", "date"] + gcols], on=["code", "date"], suffixes=("_a", "_g")
            )
        except Exception:  # noqa: BLE001
            continue
        if len(merged) != len(archived):
            continue
        maxdiff = max(float((merged[f"{c}_a"] - merged[f"{c}_g"]).abs().max()) for c in gcols)
        if best_diff is None or maxdiff < best_diff:
            best_diff = maxdiff
        if maxdiff <= _TRACE_TOL:
            out.update(
                {
                    "is_synthetic": True,
                    "max_abs_diff": maxdiff,
                    "compared_cols": gcols,
                    "matched_params": {"start": start, "end": end, "symbols": codes},
                    "attempts": tried,
                    "detail": (
                        f"与合成生成器逐位相同（{len(gcols)} 列 × {len(merged)} 行，"
                        f"最大差 {maxdiff:g}）；命中入参 {start}~{end} / {codes}"
                    ),
                }
            )
            return out

    out["attempts"] = tried
    if best_diff is None:
        out["detail"] = f"枚举 {tried} 组入参均无法生成同规模产物，未命中"
    else:
        out["max_abs_diff"] = best_diff
        out["detail"] = f"非合成数据（枚举 {tried} 组入参，最小最大差 {best_diff:g}）"
    return out


def _import_source_verify():
    """按路径加载 R2/R3 的来源同源校验函数（同 A4 判据的加载方式）。"""
    path = os.path.join(_DATA_ENGINE_DIR, "scripts", "synthetic_provenance.py")
    if not os.path.isfile(path):
        return None
    try:
        spec = importlib.util.spec_from_file_location("_scan_src_prov", path)
        if spec is None or spec.loader is None:
            return None
        mod = importlib.util.module_from_spec(spec)
        sys.modules["_scan_src_prov"] = mod
        spec.loader.exec_module(mod)
        return mod.verify_source_consistency
    except Exception:  # noqa: BLE001 该判据是增强能力，不可用时应降级而非击穿
        return None


def scan(
    root: str,
    do_trace: bool = True,
    schema_scan: bool = False,
) -> Dict[str, Any]:
    """扫描 root 下全部 step_*_DATA 归档。

    参数:
        do_trace:    是否对 fail 项做合成数据数值溯源
        schema_scan: 是否对**全部**可判定产物做来源同源校验（R2/R3）

        两者区别：
        - do_trace 只对已经 fail 的项做**数值级**溯源（确定性判据，逐位比对）
        - schema_scan 对**所有**项做来源校验，其中无标记产物会走
          **schema 指纹**（启发式判据）——用于发现"规模自洽但来源可疑"的产物，
          这是 A4 单独拦不住的形态（A4 管规模，R2 管来源）

    schema_scan 的结果一律记为 **suspected（疑似）**，不计入 fail_by_cause
    的确认口径——启发式判据有误报可能，是否据此行动由人决定，不由工具决定。
    """
    verify = _import_verify()
    gen = _load_synthetic_generator() if do_trace else None
    source_verify = _import_source_verify() if schema_scan else None

    archives: List[str] = []
    for dirpath, dirnames, _ in os.walk(root):
        # 跳过 node_modules / .git 等无关目录（性能 + 避免误扫第三方）
        dirnames[:] = [d for d in dirnames if d not in ("node_modules", ".git", "__pycache__")]
        for d in dirnames:
            if d.startswith("step_") and d.endswith("_DATA"):
                archives.append(os.path.join(dirpath, d))
    archives.sort()

    records: List[Dict[str, Any]] = []
    for arc in archives:
        parquet = os.path.join(arc, "artifacts", "cleaned_data.parquet")
        summary = os.path.join(arc, "summary.md")
        meta = _parse_summary(summary)

        rec: Dict[str, Any] = {
            "archive": os.path.relpath(arc, root),
            "has_parquet": os.path.isfile(parquet),
            "has_summary": os.path.isfile(summary),
            "declared_rows": meta["rows"],
            "declared_symbols": meta["symbols_count"],
            "active_backend": meta["active_backend"],
            "is_synthetic_declared": meta["is_synthetic"],
            "date_range": meta["date_range"],
        }

        if not rec["has_parquet"] or meta["rows"] is None:
            rec["status"] = "unverifiable"
            rec["reason"] = "归档缺 cleaned_data.parquet" if not rec["has_parquet"] else "summary.md 未提供 rows 自述"
            records.append(rec)
            continue

        verdict = verify(parquet, meta["rows"], meta["symbols_count"])
        rec["status"] = verdict["status"]
        rec["actual_rows"] = verdict.get("actual_rows")
        rec["actual_symbols"] = verdict.get("actual_symbols")
        rec["reason"] = verdict.get("reason", "")

        if verdict["status"] == "fail" and do_trace:
            try:
                import pandas as pd  # noqa: F401,PLC0415

                archived = pd.read_parquet(parquet)
                trace = _trace_synthetic(archived, meta["date_range"], gen)
                rec["trace"] = trace
                rec["cause"] = "synthetic" if trace.get("is_synthetic") else "other"
            except Exception as exc:  # noqa: BLE001
                rec["trace"] = {"detail": f"溯源异常：{type(exc).__name__}"}
                rec["cause"] = "unknown"

        # ── R2/R3 来源同源校验（可选，对全部可判定项执行）──────────────
        # 目的：发现「规模自洽但来源可疑」的产物——A4 只校验规模一致性，
        # 对"整份产物就是合成数据且与自身元数据自洽"的形态会放行。
        if source_verify is not None:
            try:
                declared = meta["is_synthetic"]
                src = source_verify(
                    parquet,
                    declared_synthetic=declared if isinstance(declared, bool) else None,
                )
                rec["source_provenance"] = {
                    "status": src.get("status"),
                    "marker": src.get("provenance", {}).get("synthetic_marker"),
                    "schema_suspected": bool(src.get("schema_hint", {}).get("suspected")),
                    "schema_detail": src.get("schema_hint", {}).get("detail", ""),
                }
            except Exception as exc:  # noqa: BLE001
                rec["source_provenance"] = {"status": "error", "detail": f"{type(exc).__name__}"}

        records.append(rec)

    # ── 计数（三态分别统计，绝不合并）──
    counts = {"pass": 0, "fail": 0, "unverifiable": 0}
    for r in records:
        counts[r["status"]] = counts.get(r["status"], 0) + 1

    cause_counts: Dict[str, int] = {}
    for r in records:
        if r["status"] == "fail":
            c = r.get("cause", "unknown")
            cause_counts[c] = cause_counts.get(c, 0) + 1

    # ── 疑似计数（schema 指纹，启发式——单列，不并入确认口径）──────────
    suspected: List[Dict[str, Any]] = []
    for r in records:
        sp = r.get("source_provenance") or {}
        marker = sp.get("marker")
        if marker is True or sp.get("schema_suspected"):
            suspected.append(
                {
                    "archive": r["archive"],
                    "a4_status": r["status"],
                    "marker": marker,
                    "schema_suspected": sp.get("schema_suspected"),
                    "schema_detail": sp.get("schema_detail", ""),
                    "declared_rows": r.get("declared_rows"),
                    "actual_rows": r.get("actual_rows"),
                    "active_backend": r.get("active_backend"),
                }
            )

    return {
        "schema_version": "1.1",  # 1.1 起新增 suspected（R2/R3 疑似口径）
        "root": os.path.abspath(root),
        "counts": {
            "archives_scanned": len(records),
            "pass": counts["pass"],
            "fail": counts["fail"],
            "unverifiable": counts["unverifiable"],
            "fail_by_cause": cause_counts,
            # 口径说明：verifiable = pass + fail（有产物且有 rows 自述）
            "verifiable": counts["pass"] + counts["fail"],
            "suspected_count": len(suspected),
        },
        "suspected": suspected,
        "records": records,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="历史归档元数据/产物一致性扫描（A4 消费侧回放）")
    ap.add_argument("--root", default=_DEFAULT_ROOT, help="扫描根目录（默认仓库根）")
    ap.add_argument("--out", default="", help="报告输出路径（JSON）；缺省只打印摘要")
    ap.add_argument("--no-trace", action="store_true", help="跳过合成数据溯源（加速）")
    ap.add_argument(
        "--schema-scan",
        action="store_true",
        help="对全部可判定产物做 R2/R3 来源同源校验（含 schema 指纹，结果记为「疑似」）",
    )
    args = ap.parse_args()

    report = scan(args.root, do_trace=not args.no_trace, schema_scan=args.schema_scan)
    c = report["counts"]

    print("=" * 70)
    print("历史归档 元数据/产物一致性扫描（A4 判据消费侧回放）")
    print("=" * 70)
    print(f"扫描根     : {report['root']}")
    print(f"归档总数   : {c['archives_scanned']}")
    print(f"  ✅ pass        : {c['pass']}")
    print(f"  ❌ fail        : {c['fail']}")
    print(f"  ⚠️  unverifiable: {c['unverifiable']}  （不可计入干净）")
    if c["fail_by_cause"]:
        print(f"  fail 成因细分 : {c['fail_by_cause']}")
    print()

    for r in report["records"]:
        if r["status"] == "fail":
            print(f"[FAIL] {r['archive']}")
            print(
                f"       自述 {r['declared_rows']} 行 / {r['declared_symbols']} 标的"
                f" → 实际 {r.get('actual_rows')} 行 / {r.get('actual_symbols')} 标的"
            )
            print(
                f"       backend={r['active_backend']} is_synthetic={r['is_synthetic_declared']}"
                f" 成因={r.get('cause', 'unknown')}"
            )
            if "trace" in r:
                print(f"       溯源: {r['trace'].get('detail')}")
            print()

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        print(f"报告已落盘: {args.out}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
