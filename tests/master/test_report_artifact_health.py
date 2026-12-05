"""报告产物健康度评估与选取回归测试。

**存在意义：防「空跑产物静默覆盖真跑产物」事故复发。**

历史缺陷（2026-08-28 实测，非转述）
-----------------------------------
`validate_7_reports_e2e.py` 原实现为：

    for html in glob.glob(archives/**/artifacts/*.html):
        shutil.copy2(html, os.path.join(OUT_ROOT, basename(html)))

同一 run 的**多个归档批次会静默互相覆盖**，glob 返回序的最后一个胜出，
与产物质量完全无关。实测事故：

    run2 归档 20260828_103031  真跑：成交 4 笔 / 年化 -3.81% / 回撤 -35.25%
    run2 归档 20260828_182030  空跑：total_trades=0 / 130 天零持仓 / 绩效全 0
                                     DATA 自述 2420 行 5 标的，实际仅 260 行 2 标的

旧逻辑下 18:20 的**空跑产物覆盖**了 10:31 的真跑产物，交付出去的
report.html 呈「年化 0.00% / 夏普 0.000 / 回撤 0.00% / 129 交易日」——
**看似正常的错误数字，比直接报错危险得多**（与 OPEN-2026-0828-08
「静默串账」属同一类病）。

本测试锁定修复后的选取语义
--------------------------
1. 健康优先于新鲜：healthy 归档必须胜过更新的 degraded 归档；
2. 退化必须显式告警，绝不静默交付；
3. 同名报告多候选时不再按 glob 序覆盖（旧事故的直接成因）。

测试策略：**纯函数层 + 临时目录，不依赖真实 e2e 产物**（真实产物在
`_e2e_workdir/`，已被 .gitignore 且体量大，不适合作为测试固件）。
各用例手工构造最小归档结构，直接复刻事故现场。

**测试所用阈值与常量均从被测模块导入**，不在此重复硬编码——
避免模块调参后测试仍拿旧常量断言（假绿）。
"""

from __future__ import annotations

import importlib.util as _ilu
import json
import os
import sys

import pytest

# 按文件路径加载，避免 `from scripts import ...` 依赖 sys.modules["scripts"] 的归属：
# pytest 收集全部测试模块时，其他 skill 的同名 scripts 包可能已占位
# （实测 data-engine 的 scripts 抢走后本行 ImportError）。被测模块只用标准库。
_RAH_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "scripts",
    "report_artifact_health.py",
)
_rah_spec = _ilu.spec_from_file_location("_report_artifact_health", _RAH_PATH)
rah = _ilu.module_from_spec(_rah_spec)
sys.modules["_report_artifact_health"] = rah
_rah_spec.loader.exec_module(rah)


# ── 固件构造：最小归档目录 ────────────────────────────────────────────────


def _write_backtest(archive_dir: str, total_trades: int) -> None:
    """在归档内写 step_4_BACKTEST/artifacts/backtest_result.json。"""
    step = os.path.join(archive_dir, "step_4_BACKTEST", "artifacts")
    os.makedirs(step, exist_ok=True)
    payload = {"metrics": {"total_trades": total_trades, "annual_return": -0.038}}
    with open(os.path.join(step, "backtest_result.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f)


def _write_data_summary(
    archive_dir: str, rows: int, symbols: int, actual_rows: int | None = None, actual_symbols: int | None = None
) -> None:
    """写 step_1_DATA 的 summary.md（自述）与 cleaned_data.parquet（实际内容）。

    不传 actual_* 时，实际内容与自述一致（健康归档）；
    传入较小值时复刻 run2 的「元数据自述 2420 行、实际仅 260 行」矛盾现场。
    """
    # 目录布局须与真实归档一致（实测 _e2e_workdir/run2/archives/<ts>/）：
    #   summary.md        → step_1_DATA/summary.md      （**不在** artifacts/ 下）
    #   cleaned_data*.parquet → step_1_DATA/artifacts/
    data_step = os.path.join(archive_dir, "step_1_DATA")
    artifacts = os.path.join(data_step, "artifacts")
    os.makedirs(artifacts, exist_ok=True)
    with open(os.path.join(data_step, "summary.md"), "w", encoding="utf-8") as f:
        f.write(f"# Step 1\n\n- **rows**: {rows}\n- **symbols_count**: {symbols}\n")

    pd = pytest.importorskip("pandas")
    n = actual_rows if actual_rows is not None else rows
    k = actual_symbols if actual_symbols is not None else symbols
    codes = [f"{600000 + i}.SH" for i in range(k)]
    df = pd.DataFrame(
        {
            "code": [codes[i % k] for i in range(n)],
            "date": pd.date_range("2024-01-01", periods=n, freq="D"),
            "close": [10.0 + i * 0.01 for i in range(n)],
        }
    )
    df.to_parquet(os.path.join(artifacts, "cleaned_data.parquet"), index=False)


def _write_html(archive_dir: str, name: str = "report.html", degraded: bool = False) -> str:
    """在归档内写报告 HTML；degraded=True 时写入降级占位页特征串。"""
    step = os.path.join(archive_dir, "step_7_REPORT", "artifacts")
    os.makedirs(step, exist_ok=True)
    path = os.path.join(step, name)
    body = "降级报告（无交易记录）" if degraded else "正常报告内容"
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"<html><body>{body}</body></html>")
    return path


def _write_ledger(work_dir: str, size: int) -> None:
    """在 run 工作目录写 execution/ledger.jsonl（size=0 复刻 run5 空账本）。"""
    d = os.path.join(work_dir, "execution")
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "ledger.jsonl"), "wb") as f:
        f.write(b"x" * size)


# ── 用例 1：零成交归档必须判为退化（事故现场复刻）────────────────────────


def test_zero_trade_archive_is_degraded(tmp_path):
    """total_trades=0 的归档必须判 degraded，并给出可读原因。"""
    wd = str(tmp_path / "run2")
    arc = os.path.join(wd, "archives", "20260828_182030")
    _write_backtest(arc, total_trades=0)
    html = _write_html(arc)

    result = rah.assess_archive_health(arc, html_path=html, work_dir=wd)

    assert result["status"] == rah.STATUS_DEGRADED
    assert result["checks"]["backtest_trades"]["status"] == "fail"
    # 原因必须可读——只给 status 不给人话，运维无从处置
    assert any("零成交" in r for r in result["reasons"])


def test_positive_trade_archive_is_healthy(tmp_path):
    """有成交的归档判 healthy，且不产生任何退化原因。"""
    wd = str(tmp_path / "run2")
    arc = os.path.join(wd, "archives", "20260828_103031")
    _write_backtest(arc, total_trades=4)
    _write_data_summary(arc, rows=2420, symbols=5)
    html = _write_html(arc)

    result = rah.assess_archive_health(arc, html_path=html, work_dir=wd)

    assert result["status"] == rah.STATUS_HEALTHY
    assert result["reasons"] == []


# ── 用例 2：元数据自述 vs 实际落盘内容矛盾（run2 空跑的直接成因）─────────


def test_metadata_content_mismatch_is_degraded(tmp_path):
    """summary.md 自述 2420 行 / 5 标的，实际仅 260 行 / 2 标的 → 退化。

    这是 2026-08-28 run2 空跑的**直接成因**：DATA 阶段产物落到共享路径
    `./workspace/data/`（与 QUANT_WORK_DIR 脱钩），被并发任务覆盖成只有
    2 只票的陈旧内容，下游 FACTOR/MODEL/BACKTEST 全部基于污染数据计算。
    """
    wd = str(tmp_path / "run2")
    arc = os.path.join(wd, "archives", "20260828_182030")
    _write_backtest(arc, total_trades=0)
    _write_data_summary(arc, rows=2420, symbols=5, actual_rows=260, actual_symbols=2)
    html = _write_html(arc)

    result = rah.assess_archive_health(arc, html_path=html, work_dir=wd)

    assert result["checks"]["data_content_vs_metadata"]["status"] == "fail"
    detail = result["checks"]["data_content_vs_metadata"]
    assert detail["rows_declared"] == 2420
    assert detail["rows_actual"] == 260
    assert detail["symbols_actual"] == 2


def test_metadata_content_consistent_passes(tmp_path):
    """自述与实际一致时该项 pass（防误报）。"""
    wd = str(tmp_path / "run3")
    arc = os.path.join(wd, "archives", "20260828_182422")
    _write_backtest(arc, total_trades=4)
    _write_data_summary(arc, rows=2420, symbols=5)
    html = _write_html(arc)

    result = rah.assess_archive_health(arc, html_path=html, work_dir=wd)

    assert result["checks"]["data_content_vs_metadata"]["status"] == "pass"


# ── 用例 3：空账本判退化（run5 归因报告占位现场）────────────────────────


def test_empty_ledger_is_degraded(tmp_path):
    """ledger.jsonl 为 0 字节 → 退化。"""
    wd = str(tmp_path / "run5")
    arc = os.path.join(wd, "archives", "20260828_183519")
    _write_html(arc, name="attribution_report.html", degraded=True)
    _write_ledger(wd, size=0)

    result = rah.assess_archive_health(
        arc, html_path=os.path.join(arc, "step_7_REPORT", "artifacts", "attribution_report.html"), work_dir=wd
    )

    assert result["checks"]["execution_ledger"]["status"] == "fail"
    assert any("账本为空" in r for r in result["reasons"])


def test_nonempty_ledger_passes(tmp_path):
    """账本非空时该项 pass（防误报）。"""
    wd = str(tmp_path / "run4")
    arc = os.path.join(wd, "archives", "20260828_182934")
    _write_backtest(arc, total_trades=4)
    _write_ledger(wd, size=316)

    result = rah.assess_archive_health(arc, work_dir=wd)

    assert result["checks"]["execution_ledger"]["status"] == "pass"


def test_degraded_html_marker_is_detected(tmp_path):
    """降级占位页的特征串必须被识别（报告正文自称降级）。"""
    wd = str(tmp_path / "run5")
    arc = os.path.join(wd, "archives", "20260828_183519")
    html = _write_html(arc, name="attribution_report.html", degraded=True)

    result = rah.assess_archive_health(arc, html_path=html, work_dir=wd)

    assert result["checks"]["html_degraded_marker"]["status"] == "fail"


# ── 用例 4：核心语义 —— 健康优先于新鲜（旧事故的直接反例）────────────────


def test_healthy_beats_newer_degraded(tmp_path):
    """**本测试是整份文件的核心**：健康归档必须胜过更新的退化归档。

    旧实现按 glob 序逐个 copy2，退化的新归档会静默覆盖健康的旧归档；
    修复后必须回退选用健康归档，并显式告警说明「已回退」。
    """
    wd = str(tmp_path / "run2")

    old_healthy = os.path.join(wd, "archives", "20260828_103031")
    _write_backtest(old_healthy, total_trades=4)
    _write_data_summary(old_healthy, rows=2420, symbols=5)
    _write_html(old_healthy)

    new_degraded = os.path.join(wd, "archives", "20260828_182030")
    _write_backtest(new_degraded, total_trades=0)
    _write_data_summary(new_degraded, rows=2420, symbols=5, actual_rows=260, actual_symbols=2)
    _write_html(new_degraded)

    candidates = [
        rah.assess_archive_health(
            old_healthy, html_path=os.path.join(old_healthy, "step_7_REPORT", "artifacts", "report.html"), work_dir=wd
        ),
        rah.assess_archive_health(
            new_degraded, html_path=os.path.join(new_degraded, "step_7_REPORT", "artifacts", "report.html"), work_dir=wd
        ),
    ]

    best, warnings = rah.pick_best_candidate(candidates)

    # 关键断言：选中的是**健康的旧归档**，而非退化的新归档
    assert best["archive_name"] == "20260828_103031"
    assert best["status"] == rah.STATUS_HEALTHY
    # 关键断言：退化必须显式告警，绝不静默
    assert len(warnings) >= 2
    assert any("退化产物" in w for w in warnings)
    assert any("已回退选用" in w for w in warnings)
    # 告警须点名退化来源，便于运维定位
    assert any("20260828_182030" in w for w in warnings)


def test_newest_wins_when_all_healthy(tmp_path):
    """全部健康时取最新归档（不得无谓回退到旧产物）。"""
    wd = str(tmp_path / "run4")
    older = os.path.join(wd, "archives", "20260828_105551")
    newer = os.path.join(wd, "archives", "20260828_182934")
    for arc in (older, newer):
        _write_backtest(arc, total_trades=4)
        _write_html(arc)

    candidates = [rah.assess_archive_health(a, work_dir=wd) for a in (older, newer)]
    best, warnings = rah.pick_best_candidate(candidates)

    assert best["archive_name"] == "20260828_182934"
    assert warnings == []


def test_all_degraded_still_returns_one_with_warnings(tmp_path):
    """全部退化时仍返回一个（最新），但必须带告警——不静默丢弃线索。"""
    wd = str(tmp_path / "run2")
    cands = []
    for name, trades in (("20260828_103031", 0), ("20260828_182030", 0)):
        arc = os.path.join(wd, "archives", name)
        _write_backtest(arc, total_trades=trades)
        cands.append(rah.assess_archive_health(arc, work_dir=wd))

    best, warnings = rah.pick_best_candidate(cands)

    assert best is not None
    assert best["archive_name"] == "20260828_182030"  # 取最新
    assert len(warnings) >= 2  # 两份退化各一条告警


def test_empty_candidates_returns_none():
    """空候选返回 (None, [])，不抛异常。"""
    best, warnings = rah.pick_best_candidate([])
    assert best is None
    assert warnings == []


def test_unknown_status_warns(tmp_path):
    """全项 skip（健康度未知）时须告警提示人工复核。"""
    wd = str(tmp_path / "runX")
    arc = os.path.join(wd, "archives", "20260828_120000")
    os.makedirs(arc, exist_ok=True)  # 空归档：所有检查项均 skip

    result = rah.assess_archive_health(arc, work_dir=wd)
    assert result["status"] == rah.STATUS_UNKNOWN

    best, warnings = rah.pick_best_candidate([result])
    assert best["status"] == rah.STATUS_UNKNOWN
    assert any("未知" in w for w in warnings)


# ── 用例 5：健康度台账 ────────────────────────────────────────────────────


def test_health_sidecar_summary():
    """台账须汇总退化份数，且 JSON 可序列化（供 CI 消费）。"""
    entries = {
        "report.html": {
            "archive_name": "20260828_103031",
            "status": rah.STATUS_HEALTHY,
            "reasons": [],
            "warnings": [],
        },
        "attribution_report.html": {
            "archive_name": "20260828_183519",
            "status": rah.STATUS_DEGRADED,
            "reasons": ["回测零成交"],
            "warnings": ["退化产物 20260828_183519：回测零成交"],
        },
    }

    sidecar = rah.build_health_sidecar(entries)

    assert sidecar["summary"]["total"] == 2
    assert sidecar["summary"]["degraded"] == 1
    assert sidecar["summary"]["degraded_reports"] == ["attribution_report.html"]
    # 必须可 JSON 序列化，否则 CI 落盘即炸
    json.dumps(sidecar, ensure_ascii=False)


def test_health_sidecar_defaults_missing_fields():
    """缺 reasons/warnings 字段时补默认空列表，不 KeyError。"""
    sidecar = rah.build_health_sidecar({"report.html": {"status": "healthy"}})
    assert sidecar["reports"]["report.html"]["reasons"] == []
    assert sidecar["reports"]["report.html"]["warnings"] == []


# ── 用例 6：鲁棒性 —— 坏输入不击穿管线 ────────────────────────────────────


def test_missing_archive_dir_does_not_raise(tmp_path):
    """归档目录不存在时返回 unknown 而非抛异常。"""
    result = rah.assess_archive_health(str(tmp_path / "nope"))
    assert result["status"] == rah.STATUS_UNKNOWN


def test_corrupt_json_is_treated_as_missing(tmp_path):
    """backtest_result.json 损坏时该项 skip，不击穿整份评估。"""
    wd = str(tmp_path / "runY")
    arc = os.path.join(wd, "archives", "20260828_130000")
    step = os.path.join(arc, "step_4_BACKTEST", "artifacts")
    os.makedirs(step, exist_ok=True)
    with open(os.path.join(step, "backtest_result.json"), "w", encoding="utf-8") as f:
        f.write("{ this is not json")

    result = rah.assess_archive_health(arc, work_dir=wd)
    assert result["checks"]["backtest_trades"]["status"] in ("skip", "fail")


def test_thresholds_are_imported_not_hardcoded():
    """测试不得硬编码阈值——确认常量确实来自被测模块。

    防止模块调参后测试仍拿旧常量断言（假绿）。
    """
    assert rah._MIN_EQUITY_UNIQUE >= 2
    assert 0 < rah._MIN_ROW_COVERAGE <= 1
    assert 0 < rah._MIN_SYMBOL_COVERAGE <= 1
    assert rah._STATUS_RANK[rah.STATUS_HEALTHY] < rah._STATUS_RANK[rah.STATUS_DEGRADED]
    assert rah._STATUS_RANK[rah.STATUS_DEGRADED] < rah._STATUS_RANK[rah.STATUS_UNKNOWN]
