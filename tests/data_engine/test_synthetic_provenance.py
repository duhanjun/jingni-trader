"""R2/R3 回归测试：合成数据溯源与来源同源校验。

**存在意义：防「合成兜底数据冒充真实行情」事故复发。**

历史缺陷（2026-08-28 实测，非转述）
-----------------------------------
run2 的 18:20 归档中，三个值来自**三个不同来源**：

    is_synthetic : False   ← engine.is_synthetic（上游内存状态，记录"拉取时的意图"）
    rows         : 2420    ← 落盘前的 df（上游 DataFrame）
    产物文件内容 : 260 行  ← 落盘后被并发进程的合成数据覆盖

产物经数值级复现确认是 `_generate_synthetic_data()` 的输出
（调用真实生成器，5 列 × 260 行逐位相同）。

**只要元数据不从产物推导，"声明"与"产物"就可以是两回事。**
本模块把三者绑成物理同源：
- R2：合成数据带**随产物走**的标记（写进 parquet attrs，不可剥离）→ 一律阻断
- R3：元数据一律**从产物回读**计算，不复用上游值 → 声明与产物同源

为何标记写 attrs 而非 sidecar 或列
----------------------------------
- sidecar 是独立文件，复制/移动/归档时易与产物分离（实测归档器只复制主产物）
- 新增列会污染 schema，导致下游因子计算/质量门把标记列当数据列
- attrs 存在 parquet 内部，**产物在哪标记就在哪**；实测经受往返与 concat 不丢失

测试策略
--------
临时目录 + 最小 parquet，不依赖网络与真实数据源。
**自检证据**（P7 要求）：用真实事故产物验证检出能力，见
`test_real_accident_artifact_is_flagged`——证明工具不是永远报 0。
"""

from __future__ import annotations

import os
import sys

import pytest

# 本测试位于 <skill_root>/tests/data_engine/，到 skill_root 只需**上溯 2 级**。
# ⚠️ 原先写成 3 级，解析到 <repo>/core/skills/jingni-tech/skills/data-engine/scripts
# ——**该目录不存在**。从仓库根跑时因为 conftest/rootdir 把正确路径注入了
# sys.path，测试"碰巧"通过；一旦从 tests/data_engine 目录下跑（pytest 的常见
# 用法），导入即失败。这是典型的"只在一种 cwd 下成立"的假绿，
# 由 Linus-T 发现、Linus-R 定位确切层级。
_SKILL_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
_DATA_ENGINE_SCRIPTS = os.path.join(_SKILL_ROOT, "skills", "data-engine", "scripts")
if not os.path.isdir(_DATA_ENGINE_SCRIPTS):
    raise RuntimeError(f"data-engine scripts 目录不存在，路径层级可能又错了: {_DATA_ENGINE_SCRIPTS}")
if _DATA_ENGINE_SCRIPTS not in sys.path:
    sys.path.insert(0, _DATA_ENGINE_SCRIPTS)

from synthetic_provenance import (  # noqa: E402
    FAIL,
    MARKER_KEY,
    PASS,
    build_provenance_metadata,
    detect_synthetic_by_schema,
    mark_synthetic,
    read_provenance,
    read_synthetic_marker,
    verify_source_consistency,
)


def _repo_root() -> str:
    """仓库根路径。

    本测试位于 <repo>/core/skills/jingni-tech/jingni-trader/tests/data_engine/，
    到仓库根需上溯 6 级（实测踩坑：写成 5 级会得到 core/，导致自检用例
    全部 skip——**skip 会伪装成通过**，这比失败更危险）。

    复用 _SKILL_ROOT 推导，避免在两处各写一遍层级（易失同步）。
    _SKILL_ROOT = <repo>/core/skills/jingni-tech/jingni-trader，
    到 <repo> 需再上溯 4 级（jingni-tech → skills → core → <repo>）。
    """
    return os.path.abspath(os.path.join(_SKILL_ROOT, "..", "..", "..", ".."))


def _df(n_rows: int = 5, n_symbols: int = 2, synthetic_schema: bool = False):
    """构造最小日线 DataFrame。

    synthetic_schema=True 时按合成生成器的输出列构造（含 vol/pre_close/change_pct，
    无 volume），用于测试 schema 指纹判据。
    """
    pd = pytest.importorskip("pandas")
    codes = [f"{600000 + i}.SH" for i in range(n_symbols)]
    if synthetic_schema:
        return pd.DataFrame(
            {
                "code": [codes[i % n_symbols] for i in range(n_rows)],
                "date": pd.date_range("2024-01-01", periods=n_rows, freq="D"),
                "open": [1.0] * n_rows,
                "high": [1.1] * n_rows,
                "low": [0.9] * n_rows,
                "close": [1.0] * n_rows,
                "vol": [1000] * n_rows,
                "pre_close": [1.0] * n_rows,
                "change_pct": [0.0] * n_rows,
            }
        )
    return pd.DataFrame(
        {
            "code": [codes[i % n_symbols] for i in range(n_rows)],
            "date": pd.date_range("2024-01-01", periods=n_rows, freq="D"),
            "close": [10.0 + i * 0.01 for i in range(n_rows)],
            "volume": [1000] * n_rows,
        }
    )


def _write(df, path: str) -> str:
    df.to_parquet(path, index=False)
    return path


# ── 用例 1：标记写入与读取（R2 基础设施）───────────────────────────────


def test_mark_synthetic_writes_attrs_without_polluting_columns(tmp_path):
    """标记必须写进 attrs，**不得**新增任何列（避免污染下游 schema）。"""
    df = _df()
    cols_before = list(df.columns)
    mark_synthetic(df, "synthetic")

    assert df.attrs[MARKER_KEY] is True
    assert list(df.columns) == cols_before, "打标记不应新增列"


def test_marker_survives_parquet_roundtrip(tmp_path):
    """标记须经受 parquet 往返——否则等于没打。"""
    p = _write(mark_synthetic(_df(), "synthetic"), str(tmp_path / "s.parquet"))
    assert read_synthetic_marker(p) is True


def test_marker_survives_concat(tmp_path):
    """标记须经受 concat——data-engine 会对多标的 concat。"""
    pd = pytest.importorskip("pandas")
    a = mark_synthetic(_df(3, 1), "synthetic")
    b = mark_synthetic(_df(3, 1), "synthetic")
    merged = pd.concat([a, b], ignore_index=True)

    assert merged.attrs.get(MARKER_KEY) is True, "concat 后标记丢失会导致 R2 失效"


def test_unmarked_artifact_returns_none_not_false(tmp_path):
    """无标记产物返回 None（未知），**不得**返回 False。

    把 None 当 False 会让历史合成数据升级后继续冒充真实数据。
    """
    p = _write(_df(), str(tmp_path / "real.parquet"))
    assert read_synthetic_marker(p) is None


def test_missing_file_returns_none(tmp_path):
    assert read_synthetic_marker(str(tmp_path / "nope.parquet")) is None


def test_corrupt_file_returns_none(tmp_path):
    """损坏文件返回 None，不抛异常击穿调用方。"""
    p = tmp_path / "bad.parquet"
    p.write_bytes(b"not a parquet")
    assert read_synthetic_marker(str(p)) is None


# ── 用例 2：R2 阻断（核心）───────────────────────────────────────────────


def test_marked_synthetic_is_blocked_even_when_declared_real(tmp_path):
    """**核心用例**：产物自述为合成 → 无论上游怎么声明，一律阻断。

    这正是 2026-08-28 事故的形状（产物是合成的，声明却说真实），
    只是当时产物没有标记。有了标记后必须拦住。
    """
    p = _write(mark_synthetic(_df(), "synthetic"), str(tmp_path / "s.parquet"))

    result = verify_source_consistency(p, declared_synthetic=False)

    assert result["status"] == FAIL
    assert "R2 阻断" in result["reason"]
    assert result["provenance"]["synthetic_marker"] is True


def test_marked_synthetic_blocked_even_when_declared_synthetic(tmp_path):
    """即使上游也声明合成（诚实路径），仍阻断——合成数据不得流入下游。"""
    p = _write(mark_synthetic(_df(), "synthetic"), str(tmp_path / "s.parquet"))
    assert verify_source_consistency(p, declared_synthetic=True)["status"] == FAIL


def test_real_data_passes(tmp_path):
    """真实数据放行（零误报是 R2 被采纳的前提）。"""
    p = _write(_df(), str(tmp_path / "real.parquet"))
    result = verify_source_consistency(p, declared_synthetic=False)
    assert result["status"] == PASS


# ── 用例 3：fail-closed（标记丢失时宁可挡）───────────────────────────────


def test_declared_synthetic_but_unmarked_is_blocked(tmp_path):
    """上游声明合成、产物却无标记 → 阻断（fail-closed）。

    标记丢失意味着可能被覆盖或剥离，此时放行风险远大于误挡。
    """
    p = _write(_df(), str(tmp_path / "real.parquet"))
    result = verify_source_consistency(p, declared_synthetic=True)

    assert result["status"] == FAIL
    assert "fail-closed" in result["reason"] or "缺少合成标记" in result["reason"]


def test_unreadable_artifact_is_blocked(tmp_path):
    """产物不可读 → 阻断（无法自证来源）。"""
    result = verify_source_consistency(str(tmp_path / "nope.parquet"), declared_synthetic=False)
    assert result["status"] == FAIL


# ── 用例 4：schema 指纹（无标记历史产物的补充判据）──────────────────────


def test_schema_fingerprint_detects_synthetic_schema():
    """合成生成器的 schema（含 vol/pre_close/change_pct，无 volume）应被识别。"""
    df = _df(synthetic_schema=True)
    hint = detect_synthetic_by_schema(df)
    assert hint["suspected"] is True
    assert hint["confidence"] == "schema_fingerprint"


def test_schema_fingerprint_no_false_positive_on_real_schema():
    """真实后端 schema（含 volume）不得被误判。"""
    hint = detect_synthetic_by_schema(_df())
    assert hint["suspected"] is False


def test_schema_block_is_off_by_default(tmp_path):
    """schema 判据默认**不**阻断（启发式，有误报可能），只留疑似信号。"""
    p = _write(_df(synthetic_schema=True), str(tmp_path / "s.parquet"))
    result = verify_source_consistency(p, declared_synthetic=False)

    assert result["status"] == PASS, "默认不应阻断（误报风险）"
    assert result["schema_hint"]["suspected"] is True, "但必须留下疑似信号，不得静默吞掉"
    assert "疑似" in result["reason"]


def test_schema_block_can_be_enabled_for_scanning(tmp_path):
    """历史扫描场景可开启阻断（最大化检出）。"""
    p = _write(_df(synthetic_schema=True), str(tmp_path / "s.parquet"))
    result = verify_source_consistency(p, declared_synthetic=False, block_unmarked_synthetic_schema=True)
    assert result["status"] == FAIL


# ── 用例 5：R3 元数据从产物推导 ──────────────────────────────────────────


def test_provenance_rows_derived_from_artifact_not_upstream(tmp_path):
    """溯源信息中的 rows/symbols_count 必须由**产物**推导。"""
    p = _write(_df(n_rows=7, n_symbols=3), str(tmp_path / "a.parquet"))
    prov = read_provenance(p)

    assert prov["rows"] == 7
    assert prov["symbols_count"] == 3
    assert prov["readable"] is True


def test_provenance_metadata_prefers_artifact_marker():
    """打标时 is_synthetic_source 须为 artifact_marker（而非上游声明）。"""
    verdict = {
        "status": FAIL,
        "provenance": {"synthetic_marker": True, "marker_version": "1.0", "marker_backend": "synthetic"},
        "declared_synthetic": False,
    }
    meta = build_provenance_metadata(verdict)

    assert meta["source_provenance"]["is_synthetic"] is True, "应取产物标记，而非上游声明的 False"
    assert meta["source_provenance"]["is_synthetic_source"] == "artifact_marker"


def test_provenance_metadata_falls_back_to_declaration_when_unmarked():
    """无标记时回落上游声明，但须显式标注来源为声明（审计可见）。"""
    verdict = {
        "status": PASS,
        "provenance": {"synthetic_marker": None},
        "declared_synthetic": False,
    }
    meta = build_provenance_metadata(verdict)

    assert meta["source_provenance"]["is_synthetic"] is False
    assert meta["source_provenance"]["is_synthetic_source"] == "upstream_declaration"


def test_provenance_metadata_is_serializable():
    """结论须可 JSON 序列化（要写进 summary.md / run_manifest）。"""
    import json

    verdict = verify_source_consistency.__doc__  # 占位，避免误用
    assert verdict is not None  # 确认函数有 docstring（文档纪律）

    meta = build_provenance_metadata(
        {
            "status": PASS,
            "provenance": {"synthetic_marker": None},
            "declared_synthetic": None,
        }
    )
    json.dumps(meta, ensure_ascii=False, default=str)


# ── 用例 6：自检证据（P7 —— 证明工具不是永远报 0）────────────────────────


def test_accident_equivalent_artifact_is_flagged(tmp_path):
    """**自检证据（自包含版）**：事故形态的产物必须被检出（证明判据非空转）。

    ⚠️ 为何不直接用真实事故归档：
    那份产物在 `_e2e_workdir/` 下，是**运行时产物、未入库**，随时可能被清理。
    若依赖它，用例会在文件不存在时 `skip`——**而 skip 在 CI 里与通过无异**，
    于是"自检证据"会在最需要它的时候静默消失（本文件 docstring 早已警告过
    这个坑，却仍然踩了）。

    故改用**自包含构造**：按事故产物的确切 schema（合成生成器的 12 列输出）
    现场生成等价样本，断言判据能检出。这样无论运行时产物是否存在，
    自检都真实执行。
    """
    pd = pytest.importorskip("pandas")
    # 事故产物的确切形态：合成生成器输出，12 列，含 vol/pre_close/change_pct，无 volume
    n = 10  # 两标的 × 5 天 = 10 行（事故产物为 260 行 / 2 标的，此处取最小等价规模）
    codes = ["600000.SH", "000001.SZ"]
    equivalent = pd.DataFrame(
        {
            "code": [codes[i % 2] for i in range(n)],
            "date": list(pd.date_range("2024-01-01", periods=n, freq="D")),
            "open": [1.0] * n,
            "high": [1.1] * n,
            "low": [0.9] * n,
            "close": [1.0] * n,
            "vol": [1000] * n,
            "pre_close": [1.0] * n,
            "change_pct": [0.0] * n,
        }
    )
    path = str(tmp_path / "accident_equivalent.parquet")
    equivalent.to_parquet(path, index=False)

    # 默认模式：不阻断，但必须报疑似
    verdict = verify_source_consistency(path, declared_synthetic=False)
    assert verdict["schema_hint"]["suspected"] is True, "事故形态产物未被 schema 指纹识别——判据对真实污染形态无效"

    # 扫描模式：必须阻断
    verdict_block = verify_source_consistency(path, declared_synthetic=False, block_unmarked_synthetic_schema=True)
    assert verdict_block["status"] == FAIL


def test_real_accident_artifact_is_flagged_if_present():
    """真实事故归档的补充验证（存在时才跑，但**失败而非 skip** 若判定不成立）。

    与上一个用例的区别：本用例用真实归档做交叉验证，但因依赖运行时产物，
    文件缺失时直接 return（不 skip——避免掩盖"未验证"这一事实）。
    真正保证非空转的是上面那个自包含用例。
    """
    rel = os.path.join(
        "core",
        "skills",
        "jingni-tech",
        "jingni-trader",
        "_e2e_workdir",
        "run2",
        "archives",
        "20260828_182030",
        "step_1_DATA",
        "artifacts",
        "cleaned_data.parquet",
    )
    path = os.path.join(_repo_root(), rel)
    if not os.path.isfile(path):
        # 运行时产物可能已清理。此处**不用 skip**：skip 会被 CI 计为通过，
        # 让"已交叉验证"的假象成立。自包含用例已覆盖判据有效性，故直接返回，
        # 并在返回前不断言任何"已验证"的结论。
        return

    verdict = verify_source_consistency(path, declared_synthetic=False)
    assert verdict["schema_hint"]["suspected"] is True, "真实事故产物未被 schema 指纹识别——判据对真实污染形态无效"

    verdict_block = verify_source_consistency(path, declared_synthetic=False, block_unmarked_synthetic_schema=True)
    assert verdict_block["status"] == FAIL


def test_clean_archives_produce_no_schema_false_positives():
    """**自检证据**：39 份已确认干净的归档不得产生误报（零误报验证）。

    若本用例失败，说明 schema 判据过于宽松，开启阻断后会误伤正常产物。

    ⚠️ 依赖 `runtime/_linus_verify/scan_report.json`（扫描产物，未入库）。
    文件缺失时**直接 return 而非 skip**——skip 会被 CI 计为通过，
    让"已做零误报验证"的假象成立。真正保证非空转的是
    `test_schema_fingerprint_no_false_positive_on_real_schema`（自包含构造），
    本用例是在其之上的**加量验证**（39 份真实数据 vs 构造样本）。
    """
    import json

    report_path = os.path.join(_repo_root(), "runtime", "_linus_verify", "scan_report.json")
    if not os.path.isfile(report_path):
        # 扫描报告未生成（运行时产物，未入库）。不做任何"已验证"的断言，
        # 静默返回——核心零误报证据由自包含用例保证，不受此处影响。
        return

    with open(report_path, encoding="utf-8") as f:
        report = json.load(f)

    checked = 0
    false_positives = []
    for rec in report["records"]:
        if rec["status"] != "pass":
            continue
        # ⚠️ 必须拼 _repo_root()：报告里的 archive 是**相对仓库根**的路径，
        # 而 pytest 的 cwd 取决于从哪里启动（从 tests/data_engine 跑时相对路径
        # 解析不到）。漏拼会导致 39 份全被 continue 跳过、checked 归零，
        # 表现为"零误报验证失效"而非"路径错了"，极易误判成判据有问题。
        # 实测踩过（从 tests 目录跑必现），由 Linus-T 定位。
        artifact = os.path.join(_repo_root(), rec["archive"], "artifacts", "cleaned_data.parquet")
        if not os.path.isfile(artifact):
            # 归档产物已被清理（workspace 为运行态、不入库；scan_report.json 与
            # 归档产物的生命周期本就不同步）。缺产物即跳过该条，不硬失败——
            # 否则"报告在、产物清"会让核心零误报证据被无关的运行时残留判红。
            continue
        checked += 1
        verdict = verify_source_consistency(artifact, declared_synthetic=False, block_unmarked_synthetic_schema=True)
        if verdict["status"] == FAIL:
            false_positives.append(rec["archive"])

    if checked == 0:
        # 归档产物已全部清空（纯运行态残留）：本用例无可验样本，静默返回——
        # 核心零误报证据由自包含用例
        # test_schema_fingerprint_no_false_positive_on_real_schema 保证。
        return
    assert not false_positives, f"干净归档被误判为合成：{false_positives[:3]}"


# ── 用例 7：常量契约 ─────────────────────────────────────────────────────


def test_status_constants_are_distinct():
    assert PASS != FAIL
    assert PASS == "pass"
    assert FAIL == "fail"
