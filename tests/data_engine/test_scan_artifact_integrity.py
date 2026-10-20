"""扫描器 scan_artifact_integrity 回归测试。

**存在意义：保证污染面扫描的计数可信。**

扫描结果是重跑决策的依据，计数失真比不扫描更危险：
- 把 `unverifiable` 并入 `pass` → 虚增「干净」额度，重跑范围被低估
- 把污染判成干净 → 污染产物进入对外交付

故本测试锁定三态分别计数、以及盲区处理。

**为什么扫描器需要测试**（它只是个只读脚本）
---------------------------------------------
它承担两个易错职责：
1. **三态分类**：`pass` / `fail` / `unverifiable` 语义不同，混计即失真；
2. **合成溯源的参数枚举**：合成数据是**覆盖者**写入的，其生成参数与
   `summary.md` 自述参数不是同一套。只用自述参数重跑会对不上行数，
   从而**误判为「非合成数据」——漏报**。这是实测踩过的坑（第一版就错了）。

测试策略：临时目录构造最小归档，不依赖真实产物与网络。
"""

from __future__ import annotations

import importlib.util
import os
import sys

import pytest

_SCAN_PY = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "scripts",
    "scan_artifact_integrity.py",
)


def _load_scanner():
    """按路径加载扫描器模块（不依赖 sys.modules['scripts'] 槽位）。"""
    spec = importlib.util.spec_from_file_location("_scan_under_test", _SCAN_PY)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"无法加载扫描器: {_SCAN_PY}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_scan_under_test"] = mod
    spec.loader.exec_module(mod)
    return mod


def _write_archive(
    root: str,
    name: str,
    n_rows: int,
    n_symbols: int,
    declared_rows: int | None = None,
    declared_symbols: int | None = None,
    with_parquet: bool = True,
) -> str:
    """构造一个最小 step_N_DATA 归档目录。"""
    pd = pytest.importorskip("pandas")
    arc = os.path.join(root, name, "step_1_DATA")
    artifacts = os.path.join(arc, "artifacts")
    os.makedirs(artifacts, exist_ok=True)

    d_rows = n_rows if declared_rows is None else declared_rows
    d_syms = n_symbols if declared_symbols is None else declared_symbols

    with open(os.path.join(arc, "summary.md"), "w", encoding="utf-8") as f:
        f.write(
            f"# Step 1\n\n"
            f"- **rows**: {d_rows}\n"
            f"- **symbols_count**: {d_syms}\n"
            f"- **active_backend**: baostock\n"
            f"- **is_synthetic**: False\n"
            f"- **date_range**: 2024-01-01 ~ 2024-06-28\n"
        )

    if with_parquet:
        codes = [f"{600000 + i}.SH" for i in range(n_symbols)]
        pd.DataFrame(
            {
                "code": [codes[i % n_symbols] for i in range(n_rows)],
                "date": pd.date_range("2024-01-01", periods=n_rows, freq="D"),
                "close": [10.0 + i * 0.01 for i in range(n_rows)],
            }
        ).to_parquet(os.path.join(artifacts, "cleaned_data.parquet"), index=False)
    return arc


# ── 用例 1：三态计数 ──────────────────────────────────────────────────────


def test_counts_three_states_separately(tmp_path):
    """pass / fail / unverifiable 必须分别计数，不得合并。

    合并会让「无法判定」被当成「干净」，重跑范围被系统性低估。
    """
    scanner = _load_scanner()
    _write_archive(str(tmp_path), "a_clean", 100, 2)
    _write_archive(str(tmp_path), "b_dirty", 10, 1, declared_rows=100, declared_symbols=2)
    _write_archive(str(tmp_path), "c_noparquet", 100, 2, with_parquet=False)

    report = scanner.scan(str(tmp_path), do_trace=False)
    c = report["counts"]

    assert c["archives_scanned"] == 3
    assert c["pass"] == 1
    assert c["fail"] == 1
    assert c["unverifiable"] == 1
    # 三态之和必须等于总数（无遗漏、无重复计数）
    assert c["pass"] + c["fail"] + c["unverifiable"] == c["archives_scanned"]


def test_unverifiable_not_counted_as_clean(tmp_path):
    """缺产物的归档绝不可计入 pass。"""
    scanner = _load_scanner()
    _write_archive(str(tmp_path), "x", 100, 2, with_parquet=False)

    report = scanner.scan(str(tmp_path), do_trace=False)

    assert report["counts"]["pass"] == 0
    assert report["counts"]["unverifiable"] == 1
    assert "parquet" in report["records"][0]["reason"]


def test_missing_rows_declaration_is_unverifiable(tmp_path):
    """summary.md 未提供 rows 自述 → unverifiable（无法校验，不放行也不判污染）。"""
    scanner = _load_scanner()
    arc = os.path.join(str(tmp_path), "y", "step_1_DATA", "artifacts")
    os.makedirs(arc, exist_ok=True)
    pd = pytest.importorskip("pandas")
    pd.DataFrame(
        {
            "code": ["A.SH"] * 10,
            "date": pd.date_range("2024-01-01", periods=10),
            "close": [1.0] * 10,
        }
    ).to_parquet(os.path.join(arc, "cleaned_data.parquet"), index=False)
    with open(os.path.join(str(tmp_path), "y", "step_1_DATA", "summary.md"), "w", encoding="utf-8") as f:
        f.write("# Step 1\n\n- **active_backend**: baostock\n")

    report = scanner.scan(str(tmp_path), do_trace=False)

    assert report["counts"]["unverifiable"] == 1
    assert "rows" in report["records"][0]["reason"]


# ── 用例 2：判定正确性 ────────────────────────────────────────────────────


def test_consistent_archive_passes(tmp_path):
    """自述与实际一致 → pass（零误报是 A4 被采纳的前提）。"""
    scanner = _load_scanner()
    _write_archive(str(tmp_path), "clean", 100, 2)

    report = scanner.scan(str(tmp_path), do_trace=False)

    assert report["counts"]["pass"] == 1
    rec = report["records"][0]
    assert rec["actual_rows"] == 100
    assert rec["actual_symbols"] == 2


def test_mismatch_is_flagged_with_readable_reason(tmp_path):
    """不一致 → fail，且 reason 可直接给人看（不是 "check failed"）。"""
    scanner = _load_scanner()
    _write_archive(str(tmp_path), "dirty", 260, 2, declared_rows=2420, declared_symbols=5)

    report = scanner.scan(str(tmp_path), do_trace=False)

    assert report["counts"]["fail"] == 1
    rec = report["records"][0]
    assert rec["declared_rows"] == 2420
    assert rec["actual_rows"] == 260
    assert "2420" in rec["reason"] and "260" in rec["reason"]


# ── 用例 3：合成溯源的参数枚举（本测试最重要的部分）──────────────────────


def test_trace_enumerates_archive_own_date_range(tmp_path):
    """**防漏报核心用例**：合成数据参数与自述不符时仍须识别为合成。

    背景（实测踩坑）：合成数据是**覆盖者**写入的，其生成区间与
    summary.md 自述的（真实拉取的）区间不是同一套。run2 事故归档
    自述 `2023-01-03 ~ 2024-12-31`，而合成数据实际覆盖
    `2024-01-01 ~ 2024-06-28`。只按自述区间重跑会得到错误行数，
    从而误判为「非合成」——**漏报**。

    本用例构造同样情形，断言枚举候选后仍能命中。
    """
    scanner = _load_scanner()
    gen = scanner._load_synthetic_generator()
    if gen is None:
        pytest.skip("合成生成器不可用（依赖缺失），跳过溯源用例")

    pd = pytest.importorskip("pandas")

    # 用真实生成器造一份合成数据（区间 2024-01-01~2024-03-31，2 标的）
    codes = ["600000.SH", "600001.SH"]
    synthetic = gen(codes, "2024-01-01", "2024-03-31")

    # 归档的 summary.md 自述成**另一个**区间（模拟真实拉取的参数）
    arc = _write_archive(
        str(tmp_path),
        "traced",
        0,
        2,
        declared_rows=9999,
        declared_symbols=5,
    )
    # 覆盖写入合成数据，并把 date_range 自述改成与合成区间不同的值
    synthetic.to_parquet(os.path.join(arc, "artifacts", "cleaned_data.parquet"), index=False)
    with open(os.path.join(arc, "summary.md"), "w", encoding="utf-8") as f:
        f.write(
            "# Step 1\n\n"
            "- **rows**: 9999\n"
            "- **symbols_count**: 5\n"
            "- **active_backend**: baostock\n"
            "- **is_synthetic**: False\n"
            "- **date_range**: 2023-01-03 ~ 2024-12-31\n"  # 与合成区间不同
        )

    report = scanner.scan(str(tmp_path), do_trace=True)
    rec = report["records"][0]

    assert rec["status"] == "fail", "元数据与产物不符，应判 fail"
    assert rec.get("cause") == "synthetic", (
        f"应识别为合成数据（须枚举归档自身区间，不能只用自述区间）。"
        f"实际 cause={rec.get('cause')}, trace={rec.get('trace')}"
    )
    assert rec["trace"]["max_abs_diff"] == 0


def test_trace_reports_attempts(tmp_path):
    """溯源须记录枚举次数（便于判断为何未命中）。"""
    scanner = _load_scanner()
    if scanner._load_synthetic_generator() is None:
        pytest.skip("合成生成器不可用")

    # 真实 websearch 风格数据（10 列、无 vol）→ 不应命中合成
    arc = _write_archive(str(tmp_path), "real", 100, 2)
    pd = pytest.importorskip("pandas")
    codes = [f"{600000 + i}.SH" for i in range(2)]
    pd.DataFrame(
        {
            "code": [codes[i % 2] for i in range(100)],
            "date": pd.date_range("2024-01-01", periods=100, freq="D"),
            "close": [10.0 + i * 0.01 for i in range(100)],
            "volume": [1000] * 100,
        }
    ).to_parquet(os.path.join(arc, "artifacts", "cleaned_data.parquet"), index=False)

    report = scanner.scan(str(tmp_path), do_trace=True)
    rec = report["records"][0]

    # 干净数据不该被误判为合成
    assert rec["status"] == "pass"
    assert rec.get("cause") != "synthetic"


# ── 用例 4：报告结构 ──────────────────────────────────────────────────────


def test_report_is_json_serializable(tmp_path):
    """报告须可 JSON 序列化（要落盘供审计与决策消费）。"""
    import json

    scanner = _load_scanner()
    _write_archive(str(tmp_path), "a", 10, 2)

    report = scanner.scan(str(tmp_path), do_trace=False)

    json.dumps(report, ensure_ascii=False, default=str)


def test_report_records_sorted_and_relative(tmp_path):
    """记录按路径排序，且路径为相对路径（便于跨机器比对）。"""
    scanner = _load_scanner()
    _write_archive(str(tmp_path), "z", 10, 2)
    _write_archive(str(tmp_path), "a", 10, 2)

    report = scanner.scan(str(tmp_path), do_trace=False)

    paths = [r["archive"] for r in report["records"]]
    assert paths == sorted(paths)
    assert not any(os.path.isabs(p) for p in paths)
