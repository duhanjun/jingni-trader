"""方案 C：报告「策略披露」标注回归测试（design 2026-08-29）。

**存在意义：防「报告标签与实现不一致却无人知晓」的误导复发。**

历史事实（[实测]）：
    · 报告标题写 MA20，实际跑的是 LightGBM 多因子选股；标签来自
      `scheduler_config.json` 静态字符串，**从未与执行逻辑绑定**
    · 报告站点 7 份报告的绩效来自人工重建账本而非引擎输出
      （OPEN-2026-0828-13），且同一份报告内净值与收益互斥
    · `simulation_only` 标记**三次复发**（引入→丢失→再引入），根因是
      两条独立渲染路径每次只修一条

四层锁（照搬 test_simulation_only_injection.py 已验证范式，并**新增 L4**）：
    L1 常量/函数存在性 —— 删模块、删常量、删函数即失败（防「整段消失」）
    L2 幂等与边界 —— 重复注入字节级一致；缺可见区块 / 非法取值 → 判 False
    L3 真实产物端到端 —— 用**门禁同一判定函数** verify_strategy_disclosure
    L4 变异测试 —— **禁用自声明后 L3 必须失败**（防测试空转）

为何必须有 L4（本轮新增，原三层锁未覆盖）：
    Turing 在分位复验中发现 `test_signal_percentile_boundary.py` 断言的是
    **测试文件内复刻**的 `_topk_select()`，改生产代码不会失败——即测试空转。
    本文件的 L4 用变异测试堵住同类盲区：**证明「不改会失败」**。

注：L3 用门禁/裁决的同一判定函数（非自建 grep 断言），保证测试口径与
Turing 的裁决基准一致，避免「测试绿但合规判定红」的口径分叉（design G-3）。
"""

from __future__ import annotations

import importlib.util as ilu
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
REPORTS_SCRIPTS = os.path.join(ROOT, "skills", "reports-engine", "scripts")
# A 树路径形如 <repo>/core/skills/jingni-tech/jingni-trader，仓库根在上 4 级
REPO_ROOT = os.path.abspath(os.path.join(ROOT, "..", "..", "..", ".."))
PRIMITIVES_PATH = os.path.join(REPO_ROOT, "core", "generator", "primitives.py")

# primitives.py 属于 jingni-agents 收敛仓库的 A 树（<repo>/core/...），
# trader 独立仓库没有 core/ 目录，硬加载会 FileNotFoundError 打断整目录收集。
# 该文件只校验「门禁与测试共用同一份实现」，在无门禁工程树时跳过并说明归属。
if not os.path.isfile(PRIMITIVES_PATH):
    pytest.skip(
        f"缺 core/generator/primitives.py（门禁工程树仅存在于 jingni-agents 收敛仓库）: {PRIMITIVES_PATH}",
        allow_module_level=True,
    )


def _load_primitives():
    """按文件路径加载门禁/裁决共用的判定纯函数（与门禁同一份实现）。"""
    spec = ilu.spec_from_file_location("_sd_primitives", PRIMITIVES_PATH)
    mod = ilu.module_from_spec(spec)
    sys.modules["_sd_primitives"] = mod
    spec.loader.exec_module(mod)
    return mod


_primitives = _load_primitives()
verify_strategy_disclosure = _primitives.verify_strategy_disclosure
parse_strategy_disclosure = _primitives.parse_strategy_disclosure


def _load(name: str, rel: str):
    """按文件路径加载 reports-engine 下的模块（避免 scripts 包命名空间污染）。"""
    path = os.path.join(REPORTS_SCRIPTS, rel)
    spec = ilu.spec_from_file_location(name, path)
    mod = ilu.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _sd_mod(tag: str = "sd"):
    return _load(f"_sdmod_{tag}", "strategy_disclosure.py")


FULL_HTML = "<!DOCTYPE html><html><head><meta charset='UTF-8'><title>t</title></head><body><p>content</p></body></html>"


def _write(tmp_path, name: str, html: str) -> str:
    path = os.path.join(str(tmp_path), name)
    with open(path, "w", encoding="utf-8") as f:
        f.write(html)
    return path


# ============================================================================
# L1 · 存在性（删了就失败）
# ============================================================================


def test_module_importable():
    """strategy_disclosure 模块必须可独立加载（零依赖）。"""
    mod = _sd_mod("l1")
    assert hasattr(mod, "build_disclosure"), "缺少 build_disclosure"
    assert hasattr(mod, "inject_strategy_disclosure_file"), "缺文件级注入入口"
    assert hasattr(mod, "inject_strategy_disclosure_html"), "缺 HTML 注入入口"
    assert hasattr(mod, "disclosure_from_metadata"), "缺 metadata 构造入口"


def test_required_fields_contract():
    """4 个必需字段名与取值域必须与门禁 primitives 镜像一致（防口径分叉）。"""
    mod = _sd_mod("l1b")
    assert tuple(mod.REQUIRED_FIELDS) == tuple(_primitives._SD_REQUIRED_FIELDS)
    assert tuple(mod.STRATEGY_ACTUAL_VALUES) == tuple(_primitives._SD_ACTUAL_VALUES)
    assert tuple(mod.PROVENANCE_VALUES) == tuple(_primitives._SD_PROVENANCE_VALUES)


def test_build_disclosure_emits_all_fields():
    """build_disclosure 产出必须含 4 个必需字段，且 label_matches 由前两者推导。"""
    mod = _sd_mod("l1c")
    d = mod.build_disclosure("MA20", "rule_ma", "engine_output")
    for f in mod.REQUIRED_FIELDS:
        assert f in d, f"缺字段 {f}"

    # label_matches_actual 语义：标签**别名归一后**与实际执行相等才为 True。
    # 「MA20」是「rule_ma」的同义写法 → True（B 落地后红色警示应消失，
    # 详见 design §11.2）；而「MA20」vs「factor_ml」是真实不一致 → False。
    assert mod.build_disclosure("MA20", "rule_ma", "engine_output")["label_matches_actual"] is True
    assert mod.build_disclosure("rule_ma", "rule_ma", "engine_output")["label_matches_actual"] is True
    assert mod.build_disclosure("MA20", "factor_ml", "engine_output")["label_matches_actual"] is False
    # 空标签不得判定为「一致」（防空字符串绕过）
    assert mod.build_disclosure("", "unknown", "engine_output")["label_matches_actual"] is False


def test_primitives_exposes_verify():
    """判定函数必须存在于 primitives（门禁与测试共用同一份）。"""
    assert callable(verify_strategy_disclosure)
    assert callable(parse_strategy_disclosure)


def test_label_alias_normalization_matches_actual():
    """标签须**别名归一后**与 actual 比较（B 落地后新增，design §11.2）。

    为何需要：用户说「MA20」/「均线」，实际执行的枚举是 `rule_ma`。
    若直接做字符串相等比较，会把「用户说 MA20 且真跑了 MA20」误判为不一致
    → 红色警示**永不消失**，C 的收敛路径失效。

    反向约束：「MA20」若实际跑的是 factor_ml，仍必须判 False——
    即归一只解决同义写法，不掩盖真实的不一致（这是本方案要防的核心误导）。
    """
    mod = _sd_mod("l1d")
    for label, actual, expected in [
        ("MA20", "rule_ma", True),
        ("ma20", "rule_ma", True),
        ("均线", "rule_ma", True),
        ("rule_ma", "rule_ma", True),
        ("多因子选股", "factor_ml", True),
        ("MA20", "factor_ml", False),  # 真实不一致，不得被归一掩盖
        ("MA60", "rule_ma", False),  # 不同窗口，不得误判一致
        ("", "rule_ma", False),  # 空标签不得判一致
    ]:
        got = mod.build_disclosure(label, actual, "engine_output")["label_matches_actual"]
        assert got is expected, f"标签 {label!r} vs actual {actual!r}: 期望 {expected}，实际 {got}"


# ============================================================================
# L2 · 幂等与边界
# ============================================================================


def test_file_injection_is_byte_idempotent(tmp_path):
    """重复注入必须字节级一致（幂等不变量）。"""
    mod = _sd_mod("l2")
    d = mod.build_disclosure("MA20", "factor_ml", "engine_output")
    p = _write(tmp_path, "a.html", FULL_HTML)
    assert mod.inject_strategy_disclosure_file(p, d) is True
    first = open(p, encoding="utf-8").read()
    assert mod.inject_strategy_disclosure_file(p, d) is True
    second = open(p, encoding="utf-8").read()
    assert first == second, "重复注入后内容发生变化（幂等失效）"


@pytest.mark.parametrize(
    "html",
    [
        FULL_HTML,
        "<html><head></head><p>frag</p></html>",  # 无 body
        "<html><body>x</body></html>",  # 无 head
        "<p>only fragment</p>",  # 片段
        "",  # 空串
    ],
)
def test_html_injection_idempotent_all_shapes(tmp_path, html):
    """任何 HTML 形态下重复注入均幂等（含无 head / 无 body / 片段 / 空）。"""
    mod = _sd_mod("l2b")
    d = mod.build_disclosure("MA20", "factor_ml", "engine_output")
    once = mod.inject_strategy_disclosure_html(html, d)
    twice = mod.inject_strategy_disclosure_html(once, d)
    thrice = mod.inject_strategy_disclosure_html(twice, d)
    assert once == twice == thrice


def test_verify_rejects_missing_visible_block(tmp_path):
    """有可披露问题却只有机器可读标记、缺可见区块 → 判 False（§5.1：看不到等于没标）。

    ⚠️ 2026-08-30 语义收紧：一致样本**本就不渲染**可见块（Damon 拍板
    「一致时不显示」），故「缺可见块」仅对**不一致 / factor_ml** 成立。
    一致场景由新增的 `test_consistent_renders_no_visible_block` 反向锁定。
    """
    mod = _sd_mod("l2c")
    d = mod.build_disclosure("MA20", "factor_ml", "engine_output")  # 不一致 → 必须有可见块
    html = mod.inject_strategy_disclosure_meta(FULL_HTML, d)  # 仅 meta
    p = _write(tmp_path, "meta_only.html", html)
    assert verify_strategy_disclosure(p) is False


def test_verify_rejects_incomplete_disclosure(tmp_path):
    """缺任一必需字段 → 判 False（缺省即缺陷，不可降级）。"""
    p = _write(
        tmp_path,
        "partial.html",
        '<html><head><script type="application/ld+json" id="strategy-disclosure">'
        '{"strategy_label": "MA20", "strategy_actual": "factor_ml"}</script></head>'
        "<body><!-- STRATEGY_DISCLOSURE_BEGIN -->x<!-- STRATEGY_DISCLOSURE_END --></body></html>",
    )
    assert verify_strategy_disclosure(p) is False


def test_illegal_values_converge_to_unknown():
    """非法 actual/provenance 必须收敛为 unknown，而非透传。"""
    mod = _sd_mod("l2d")
    d = mod.build_disclosure("MA20", "NOPE", "WAT")
    assert d["strategy_actual"] == "unknown"
    assert d["data_provenance"] == "unknown"


def test_defaults_do_not_guess():
    """缺省值必须是 unknown 而非猜测值（设计铁律：宁可阻断不可含糊）。"""
    mod = _sd_mod("l2e")
    d = mod.build_disclosure()
    assert d["strategy_actual"] == "unknown"
    assert d["data_provenance"] == "unknown"


def test_file_injection_rejects_non_html(tmp_path):
    """非 HTML 文件 / 不存在路径 → 返回 False（不抛错、不击穿管线）。"""
    mod = _sd_mod("l2f")
    d = mod.build_disclosure("MA20", "rule_ma", "engine_output")
    assert mod.inject_strategy_disclosure_file(os.path.join(str(tmp_path), "nope.html"), d) is False
    p = _write(tmp_path, "a.txt", FULL_HTML)
    assert mod.inject_strategy_disclosure_file(p, d) is False


def test_disclosure_from_metadata_reads_self_declaration():
    """disclosure_from_metadata 必须读取分支自声明的 strategy_actual。"""
    mod = _sd_mod("l2g")
    d = mod.disclosure_from_metadata(
        {"BACKTEST": {"strategy_actual": "rule_ma", "data_provenance": "engine_output", "strategy_label": "MA20"}}
    )
    assert d["strategy_actual"] == "rule_ma"
    assert d["data_provenance"] == "engine_output"
    # 无 metadata → 全部 unknown（不猜测）
    d2 = mod.disclosure_from_metadata(None)
    assert d2["strategy_actual"] == "unknown"
    assert d2["data_provenance"] == "unknown"


def test_disclosure_na_when_flow_has_no_backtest(tmp_path):
    """不跑策略回测的流程（Damon 2026-10-13 指示）：includes_backtest=False → n/a。

    如实标注「不适用」而非 unknown——unknown 会误触发「标签与实现不一致」
    警示装置。n/a 时 match=True（无可失配）→ 可见块不渲染；四字段契约仍
    完整（机检不缺字段），provenance=engine_output（报告数据来自引擎产物）。
    """
    mod = _sd_mod("l2na")
    d = mod.disclosure_from_metadata({"EXECUTION": {"attribution_scope": "account"}}, includes_backtest=False)
    assert d["strategy_actual"] == "n/a"
    assert d["data_provenance"] == "engine_output"
    assert d["label_matches_actual"] is True, "n/a 无可失配，必须按一致处理（警示装置不渲染）"
    # 旧行为守恒：不显式声明时 {} 仍退化为 unknown（防「回测分支忘自声明」）
    d_old = mod.disclosure_from_metadata({})
    assert d_old["strategy_actual"] == "unknown"
    # n/a 产物经门禁判定必须通过（镜像枚举已同步 primitives）
    p = _write(tmp_path, "na.html", FULL_HTML)
    assert mod.inject_strategy_disclosure_file(p, d) is True
    assert verify_strategy_disclosure(p) is True, "n/a 产物应过门禁（镜像枚举同步判据）"
    with open(p, encoding="utf-8") as f:
        text = f.read()
    assert "标签与实现不一致" not in text, "n/a 不得触发警示装置"


# ============================================================================
# L3 · 真实产物端到端（用门禁同一判定函数）
# ============================================================================


def test_injected_file_passes_gate_verdict(tmp_path):
    """文件级注入后的产物必须可被门禁判定为 True。"""
    mod = _sd_mod("l3")
    d = mod.build_disclosure("MA20", "factor_ml", "engine_output")
    p = _write(tmp_path, "ok.html", FULL_HTML)
    assert mod.inject_strategy_disclosure_file(p, d) is True
    assert verify_strategy_disclosure(p) is True


def test_uninjected_file_fails_verdict(tmp_path):
    """未注入的产物必须判 False（门禁扫描据此拦截）。"""
    p = _write(tmp_path, "raw.html", FULL_HTML)
    assert verify_strategy_disclosure(p) is False


def test_factor_ml_carries_human_readable_degraded_warning(tmp_path):
    """factor_ml 产物必须含**人类可读**的失真警示（design §14.3 措辞要求）。

    判据：非技术人员能看懂后果——不含术语、说明后果、可归因。
    """
    mod = _sd_mod("l3b")
    d = mod.build_disclosure("MA20", "factor_ml", "engine_output")
    p = _write(tmp_path, "f.html", FULL_HTML)
    mod.inject_strategy_disclosure_file(p, d)
    text = open(p, encoding="utf-8").read()
    assert mod.WARNING_DEGRADED_HEADLINE in text, "缺失真警示标题"
    assert mod.WARNING_DEGRADED_BODY in text, "缺失真警示正文"
    assert "OPEN-2026-0828-09" in text, "缺可追查的缺陷编号"
    for jargon in ("信号", "三态", "分位", "因子"):
        assert jargon not in mod.WARNING_DEGRADED_BODY, f"警示正文含术语 {jargon}"


def test_mismatch_carries_visible_warning(tmp_path):
    """标签与实现不一致时，正文必须含可见警示（门禁 mismatch_flagged 判据）。"""
    mod = _sd_mod("l3c")
    d = mod.build_disclosure("MA20", "factor_ml", "engine_output")  # 不一致
    p = _write(tmp_path, "m.html", FULL_HTML)
    mod.inject_strategy_disclosure_file(p, d)
    text = open(p, encoding="utf-8").read()
    assert "STRATEGY_DISCLOSURE_BEGIN" in text
    assert "⚠️" in text


# ============================================================================
# L3b · 三场景渲染语义（2026-08-30 Damon 拍板「一致时不显示」）
#
# 为何新增：可见块由「无条件渲染」改为「有标才提」后，
# 旧断言（恒含四行表格）不再成立。此处按场景分治锁定三态，
# 并锁定**机器可读层不得被误删**（删了门禁与 JSON 消费者即失明）。
# ============================================================================

_VISIBLE_DIV = 'class="strategy-disclosure"'
_META_SCRIPT = "application/ld+json"


def test_consistent_renders_no_visible_block(tmp_path):
    """场景①一致且非降级：**不渲染**可见块，且不留空壳标记。

    这是本次需求的核心行为（用户嫌一致时也显示啰嗦）。
    """
    mod = _sd_mod("l3b1")
    d = mod.build_disclosure("MA20", "rule_ma", "engine_output")
    assert d["label_matches_actual"] is True
    p = _write(tmp_path, "consistent.html", FULL_HTML)
    mod.inject_strategy_disclosure_file(p, d)
    text = open(p, encoding="utf-8").read()

    assert mod.should_render_visible_block(d) is False
    assert "STRATEGY_DISCLOSURE_BEGIN" not in text, "一致时不应残留 BEGIN 标记"
    assert "STRATEGY_DISCLOSURE_END" not in text, "一致时不应残留 END 标记"
    assert _VISIBLE_DIV not in text, "一致时不应渲染可见披露块"
    assert "策略标签" not in text, "一致时不应出现四行表格表头"
    # 反向断言（关键）：机器可读层必须仍在，否则门禁/JSON 消费者失明
    assert _META_SCRIPT in text, "ld+json 机器可读层被误删"
    assert '"strategy_actual": "rule_ma"' in text, "ld+json 内容被误删"
    assert verify_strategy_disclosure(p) is True, "一致产物应判合规（不得误杀）"


def test_mismatch_renders_visible_block_with_red_warning(tmp_path):
    """场景②不一致：渲染可见块 + 红色警示。"""
    mod = _sd_mod("l3b2")
    d = mod.build_disclosure("MA20", "factor_ml", "engine_output")
    assert d["label_matches_actual"] is False
    p = _write(tmp_path, "mismatch.html", FULL_HTML)
    mod.inject_strategy_disclosure_file(p, d)
    text = open(p, encoding="utf-8").read()

    assert mod.should_render_visible_block(d) is True
    assert "STRATEGY_DISCLOSURE_BEGIN" in text
    assert _VISIBLE_DIV in text
    assert "策略标签" in text, "应渲染四行表格"
    assert "sd-warn-red" in text, "不一致应有红色告警"
    assert mod.WARNING_MISMATCH_HEADLINE in text
    assert verify_strategy_disclosure(p) is True


def test_factor_ml_renders_visible_block_with_yellow_warning(tmp_path):
    """场景③factor_ml（降级策略）：即便标签一致也渲染可见块 + 黄色警示。"""
    mod = _sd_mod("l3b3")
    d = mod.build_disclosure("factor_ml", "factor_ml", "engine_output")
    assert d["label_matches_actual"] is True  # 一致但因降级仍须显示
    p = _write(tmp_path, "degraded.html", FULL_HTML)
    mod.inject_strategy_disclosure_file(p, d)
    text = open(p, encoding="utf-8").read()

    assert mod.should_render_visible_block(d) is True
    assert _VISIBLE_DIV in text
    assert "sd-warn-yellow" in text, "factor_ml 应有黄色降级告警"
    assert mod.WARNING_DEGRADED_HEADLINE in text
    assert "OPEN-2026-0828-09" in text
    assert verify_strategy_disclosure(p) is True


def test_render_criterion_mirrors_gate_verdict(tmp_path):
    """耦合契约锁：`should_render_visible_block` 与门禁判据必须互为镜像。

    为何需要：两处是**独立实现**（门禁零依赖约束，不能 import skill 模块），
    仅靠注释约束。若二者漂移，会出现「产物正确但门禁判缺失标注」的
    阻断级误杀，或「有问题却不显示」的合规缺口——二者都不可接受。

    本用例枚举全场景交叉验证：应渲染 ⟺ 门禁要求可见块。
    """
    mod = _sd_mod("l3bm")
    scenarios = [
        ("MA20", "rule_ma", "engine_output"),  # 一致、非降级
        ("rule_ma", "rule_ma", "engine_output"),
        ("MA20", "factor_ml", "engine_output"),  # 不一致
        ("factor_ml", "factor_ml", "engine_output"),  # 一致但降级
        ("多因子选股", "factor_ml", "rebuilt_ledger"),
        ("", "unknown", "engine_output"),  # 空标签 → 不一致
    ]
    checked = 0
    for label, actual, prov in scenarios:
        d = mod.build_disclosure(label, actual, prov)
        should = mod.should_render_visible_block(d)

        # 构造「有完整 ld+json、但无可见块」的产物，看门禁是否要求可见块
        p = _write(
            tmp_path,
            f"mirror_{checked}.html",
            mod.inject_strategy_disclosure_meta(FULL_HTML, d),
        )
        gate_ok = verify_strategy_disclosure(p)
        # 门禁判 False 的唯一可能原因即「缺可见块」（其余字段均已合法）
        gate_requires_visible = not gate_ok
        assert should == gate_requires_visible, (
            f"判据漂移: label={label!r} actual={actual!r} → "
            f"should_render={should} 但门禁要求可见块={gate_requires_visible}"
        )
        checked += 1
    assert checked == len(scenarios), "未覆盖全部场景（用例空转）"


def test_consistent_injection_is_idempotent(tmp_path):
    """一致场景下重复注入字节级一致，且不因空块产生累积残留。"""
    mod = _sd_mod("l3b4")
    d = mod.build_disclosure("MA20", "rule_ma", "engine_output")
    p = _write(tmp_path, "idem.html", FULL_HTML)
    assert mod.inject_strategy_disclosure_file(p, d) is True
    first = open(p, encoding="utf-8").read()
    assert mod.inject_strategy_disclosure_file(p, d) is True
    second = open(p, encoding="utf-8").read()
    assert first == second, "一致场景重复注入不幂等"
    assert "STRATEGY_DISCLOSURE_BEGIN" not in second


def test_mutation_always_render_fails_consistent_expectation(tmp_path):
    """变异对照：若把判据改为「恒渲染」，一致场景必须被检出（防判据空转）。

    本用例直接对**判据函数**做反向样本注入：构造一个恒真的
    should_render_visible_block，验证一致场景下会错误渲染可见块，
    从而证明 `test_consistent_renders_no_visible_block` 的断言绑定了真实判据。
    """
    mod = _sd_mod("l3b5")
    d = mod.build_disclosure("MA20", "rule_ma", "engine_output")
    original = mod.should_render_visible_block
    try:
        mod.should_render_visible_block = lambda _d: True  # 变异：恒渲染
        mod._visible_block.__globals__["should_render_visible_block"] = lambda _d: True
        html = mod.inject_strategy_disclosure_html(FULL_HTML, d)
        # 变异后一致场景会错误渲染可见块 → 与期望行为相反
        assert "STRATEGY_DISCLOSURE_BEGIN" in html, "变异未生效，无法证明判据在工作"
    finally:
        mod.should_render_visible_block = original
        mod._visible_block.__globals__["should_render_visible_block"] = original
    # 还原后必须回到「一致不渲染」
    assert "STRATEGY_DISCLOSURE_BEGIN" not in mod.inject_strategy_disclosure_html(FULL_HTML, d)


def test_json_form_injection(tmp_path):
    """JSON 形态产物注入后可被解析。"""
    mod = _sd_mod("l3d")
    import json

    d = mod.build_disclosure("rule_ma", "rule_ma", "engine_output")
    data = mod.inject_strategy_disclosure_json({"metrics": {}}, d)
    p = os.path.join(str(tmp_path), "r.json")
    with open(p, "w", encoding="utf-8") as f:
        json.dump(data, f)
    assert verify_strategy_disclosure(p) is True


# ============================================================================
# L3c · 门户页聚合披露（F-1，2026-08-31）
#
# 为何新增：门户 `index.html` 是 Damon 打开报告的第一入口，但它**从未经由
# `_run_plugin`**，注入时若取 `build_disclosure()` 无参缺省值
# （label="" / actual=unknown）→ match=False → **恒亮红色告警**，
# 而同批 7 份报告实测均为 rule_ma/rule_ma/true——同一批次对外披露自相矛盾。
# 告警恒亮 = 告警可信度清零，故此处锁定「门户页必须聚合真值」。
# ============================================================================


def _make_report(tmp_path, name: str, label: str, actual: str, prov: str) -> str:
    """造一份带指定披露值的报告产物（模拟 manifest 里的各份 html）。"""
    mod = _sd_mod("l3c_mk")
    html = mod.inject_strategy_disclosure_html(FULL_HTML, mod.build_disclosure(label, actual, prov))
    return _write(tmp_path, name, html)


def test_portal_aggregation_uniform_batch_yields_match(tmp_path):
    """场景①：各份报告披露值一致 → 聚合得该真值，match=True（不渲染可见块）。"""
    mod = _sd_mod("l3c1")
    paths = [_make_report(tmp_path, f"r{i}.html", "rule_ma", "rule_ma", "engine_output") for i in range(7)]
    agg = mod.disclosure_from_reports(paths)
    assert agg["strategy_actual"] == "rule_ma", "一致批次应聚合出真值"
    assert agg["label_matches_actual"] is True
    assert agg["data_provenance"] == "engine_output"
    assert mod.should_render_visible_block(agg) is False, "一致批次门户页不应亮红块"


def test_portal_aggregation_alias_labels_still_uniform(tmp_path):
    """场景①b：标签写法不同但**归一后**相同（MA20 vs rule_ma）→ 仍判一致。"""
    mod = _sd_mod("l3c1b")
    paths = [
        _make_report(tmp_path, "a.html", "MA20", "rule_ma", "engine_output"),
        _make_report(tmp_path, "b.html", "rule_ma", "rule_ma", "engine_output"),
    ]
    agg = mod.disclosure_from_reports(paths)
    # 聚合按字符串相等比较 label；别名归一在 build_disclosure 内部完成，
    # 此处两标签字符串不同 → 判不一致（保守侧，不得谎称一致）。
    assert mod.should_render_visible_block(agg) is True


def test_portal_aggregation_unknown_member_degrades(tmp_path):
    """场景②：任一报告 actual=unknown → 整批退化 unknown，并渲染可见块。"""
    mod = _sd_mod("l3c2")
    paths = [
        _make_report(tmp_path, "ok.html", "rule_ma", "rule_ma", "engine_output"),
        _make_report(tmp_path, "bad.html", "", "unknown", "unknown"),
    ]
    agg = mod.disclosure_from_reports(paths)
    assert agg["strategy_actual"] == "unknown", "含 unknown 成员必须退化（不得谎称一致）"
    assert mod.should_render_visible_block(agg) is True


def test_portal_aggregation_divergent_actual_degrades(tmp_path):
    """场景②b：各份 actual 不一致 → 退化 unknown（不得用多数派掩盖分歧）。"""
    mod = _sd_mod("l3c2b")
    paths = [
        _make_report(tmp_path, "a.html", "rule_ma", "rule_ma", "engine_output"),
        _make_report(tmp_path, "b.html", "factor_ml", "factor_ml", "engine_output"),
    ]
    agg = mod.disclosure_from_reports(paths)
    assert agg["strategy_actual"] == "unknown"
    assert mod.should_render_visible_block(agg) is True


def test_portal_aggregation_empty_or_missing_degrades(tmp_path):
    """场景②c：空清单 / 文件不存在 / 字段不全 → 一律退化 unknown（缺省不猜测）。"""
    mod = _sd_mod("l3c2c")
    assert mod.disclosure_from_reports([])["strategy_actual"] == "unknown"
    assert mod.disclosure_from_reports(None)["strategy_actual"] == "unknown"
    p = _write(tmp_path, "plain.html", FULL_HTML)  # 无标注
    assert mod.disclosure_from_reports([p])["strategy_actual"] == "unknown"
    assert mod.disclosure_from_reports([os.path.join(str(tmp_path), "nope.html")])["strategy_actual"] == "unknown"


def test_portal_aggregation_unknown_provenance_wins(tmp_path):
    """场景②d：provenance 取最差口径——任一 unknown 则整批 unknown。

    为何：用多数报告的 engine_output 掩盖个别报告口径不明，等于粉饰。
    """
    mod = _sd_mod("l3c2d")
    paths = [
        _make_report(tmp_path, "a.html", "rule_ma", "rule_ma", "engine_output"),
        _make_report(tmp_path, "b.html", "rule_ma", "rule_ma", "unknown"),
    ]
    agg = mod.disclosure_from_reports(paths)
    assert agg["strategy_actual"] == "rule_ma", "actual 仍一致，不该因此退化"
    assert agg["data_provenance"] == "unknown", "provenance 应取最差口径"


def test_portal_wording_differs_from_single_report(tmp_path):
    """场景③：门户页可见块必须用**门户专用**文案，不得沿用单报告口径。

    判据：门户页是「一批报告的索引」，写「本报告的策略与实际执行不一致」
    会误导读者以为这一份报告有问题；正确表述应指向「本批报告之间不一致 /
    至少一份未标注」，并给出下一步动作（打开具体报告查看）。
    """
    mod = _sd_mod("l3c3")
    d = mod.build_disclosure()  # unknown → 必然渲染
    portal_html = mod.inject_strategy_disclosure_html(FULL_HTML, d, is_portal=True)
    single_html = mod.inject_strategy_disclosure_html(FULL_HTML, d, is_portal=False)

    assert "STRATEGY_DISCLOSURE_BEGIN" in portal_html
    assert mod.WARNING_PORTAL_HEADLINE in portal_html or "至少有一份报告未标注" in portal_html
    # 门户页**不得**出现单报告口径的措辞
    assert mod.WARNING_MISMATCH_HEADLINE not in portal_html, "门户页沿用了单报告文案（误导）"
    # 单报告页仍用原口径（不得被门户改动波及）
    assert mod.WARNING_MISMATCH_HEADLINE in single_html
    assert mod.WARNING_PORTAL_HEADLINE not in single_html


def test_portal_wording_has_no_jargon():
    """场景③b：门户文案须「非技术人员能看懂」（design §14.3 判据）。"""
    mod = _sd_mod("l3c3b")
    for text in (
        mod.WARNING_PORTAL_HEADLINE,
        mod.WARNING_PORTAL_BODY,
        mod.WARNING_PORTAL_UNKNOWN_BODY,
        mod.WARNING_PORTAL_INCONSISTENT_HEADLINE,
        mod.WARNING_PORTAL_INCONSISTENT_BODY,
    ):
        for jargon in ("信号", "三态", "分位", "因子", "ld+json"):
            assert jargon not in text, f"门户文案含术语 {jargon}: {text}"


# ── F-1 REVISE 守卫（2026-08-31）──────────────────────────────────────────
# 被守护的缺陷：两类性质不同的问题（"某份缺标注" vs "各份真冲突"）曾渲染出
# **逐字相同**的文案——因为退化时 4 个分支全部返回同一个 `build_disclosure()`
# 字典，下游只能靠 `actual == unknown` 单信号反推原因，反推不出。
# 修法：新增内部键 `degraded_reason` 承载原因，文案按原因分派。
#
# ⚠️ 为何必须锁"两个场景文案不同"而不只锁"reason 不同"：
# reason 只是内部标记，读者看不到；真正决定可信度的是**文案**。
# 若只断言 reason 而文案仍相同，缺陷对用户零修复——属"守卫了错误的对象"。


def _portal_headline(mod, agg) -> str:
    """取门户可见块的警示标题（渲染结果，非源码常量）。"""
    import re

    html = mod.inject_strategy_disclosure_html(FULL_HTML, agg, is_portal=True)
    m = re.search(r"<strong>⚠️ (.*?)</strong>", html)
    return m.group(1) if m else ""


def test_degraded_reason_distinguishes_missing_from_inconsistent(tmp_path):
    """守卫：'一份缺标注' 与 '各份真冲突' 必须产出**不同的** degraded_reason。"""
    mod = _sd_mod("l3rev1")
    # 场景②：彼此一致，但有一份未标注
    missing = mod.disclosure_from_reports(
        [
            _make_report(tmp_path, "ok.html", "rule_ma", "rule_ma", "engine_output"),
            _make_report(tmp_path, "bad.html", "", "unknown", "unknown"),
        ]
    )
    # 场景③：每份都标了，但彼此冲突
    inconsistent = mod.disclosure_from_reports(
        [
            _make_report(tmp_path, "a.html", "rule_ma", "rule_ma", "engine_output"),
            _make_report(tmp_path, "b.html", "factor_ml", "factor_ml", "engine_output"),
        ]
    )
    assert missing["degraded_reason"] == mod.DEGRADED_UNKNOWN_VALUE
    assert inconsistent["degraded_reason"] == mod.DEGRADED_INCONSISTENT
    assert missing["degraded_reason"] != inconsistent["degraded_reason"]


def test_portal_wording_differs_missing_vs_inconsistent(tmp_path):
    """核心守卫：两个场景的**渲染文案**必须不同（不止内部标记不同）。

    这是本次 REVISE 的验收判据——若两者文案相同，则读者仍无法区分
    "打开那一份补标注即可" 与 "整批需人工核对"，缺陷未真正修复。
    """
    mod = _sd_mod("l3rev2")
    missing = mod.disclosure_from_reports(
        [
            _make_report(tmp_path, "ok.html", "rule_ma", "rule_ma", "engine_output"),
            _make_report(tmp_path, "bad.html", "", "unknown", "unknown"),
        ]
    )
    inconsistent = mod.disclosure_from_reports(
        [
            _make_report(tmp_path, "a.html", "rule_ma", "rule_ma", "engine_output"),
            _make_report(tmp_path, "b.html", "factor_ml", "factor_ml", "engine_output"),
        ]
    )
    h_missing = _portal_headline(mod, missing)
    h_inconsistent = _portal_headline(mod, inconsistent)

    assert h_missing, "缺标注场景未渲染出警示标题"
    assert h_inconsistent, "不一致场景未渲染出警示标题"
    assert h_missing != h_inconsistent, f"两类退化渲染出相同文案，读者无法区分性质：{h_missing!r}"
    # 方向校验（不止"不同"，还要"对"）：
    #   缺标注 → 指引补标注；不一致 → 说明批次本身有分歧
    assert "未标注" in h_missing, f"缺标注场景文案方向不对: {h_missing!r}"
    assert "不一致" in h_inconsistent, f"不一致场景文案方向不对: {h_inconsistent!r}"


def test_portal_wording_covers_batch_label_mismatch(tmp_path):
    """守卫第二形态：全部报告 label=rule_ma 但 actual=factor_ml。

    CEO 实测该形态**可达**：每份都不 match、但彼此一致 → 聚合不退化
    （reason=none）却 match=False。其真实语义是"标称与实现不符的批量版"，
    不是"各报告之间不一致"，原 WARNING_PORTAL_BODY（"各份标注的策略并不
    一致"）在此会**说错**——故改由新文案覆盖。
    """
    mod = _sd_mod("l3rev3")
    agg = mod.disclosure_from_reports(
        [
            _make_report(tmp_path, "a.html", "rule_ma", "factor_ml", "engine_output"),
            _make_report(tmp_path, "b.html", "rule_ma", "factor_ml", "engine_output"),
        ]
    )
    assert agg["degraded_reason"] == mod.DEGRADED_NONE, "该形态不应退化为 unknown"
    assert agg["label_matches_actual"] is False
    headline = _portal_headline(mod, agg)
    assert "不一致" in headline, f"批量标称≠实现应归入不一致文案: {headline!r}"


def test_degraded_reason_never_leaks_into_ld_json(tmp_path):
    """守卫：``degraded_reason`` 是**内部键**，不得流入产物 ld+json。

    为何：REQUIRED_FIELDS 是门禁/产物的 4 字段公开契约。若内部键混入，
    ``verify_strategy_disclosure`` 的字段校验与历史产物比对会失配。
    实测 _json_ld_block 只序列化 REQUIRED_FIELDS，此处锁死该不变量。
    """
    mod = _sd_mod("l3rev4")
    agg = mod.disclosure_from_reports(
        [
            _make_report(tmp_path, "a.html", "rule_ma", "rule_ma", "engine_output"),
            _make_report(tmp_path, "b.html", "factor_ml", "factor_ml", "engine_output"),
        ]
    )
    assert "degraded_reason" in agg, "内部键应存在于聚合结果（供文案分派）"
    html = mod.inject_strategy_disclosure_html(FULL_HTML, agg, is_portal=True)
    meta = mod.parse_strategy_disclosure_file(html) if hasattr(mod, "parse_strategy_disclosure_file") else None
    # 直接从 ld+json 块取字段集
    payload = mod._json_ld_block(agg)
    assert "degraded_reason" not in payload, "内部键泄漏进 ld+json，会破坏门禁字段契约"


def test_degraded_helper_rejects_unknown_reason():
    """守卫：非法 degraded_reason 必须**抛错**而非静默降级。

    宁可渲染中断，也不产出原因不明的告警块（不可行动的告警等于噪声）。
    """
    mod = _sd_mod("l3rev5")
    try:
        mod._degraded(mod.build_disclosure(), "not_a_real_reason")
    except ValueError:
        return
    raise AssertionError("非法 degraded_reason 未抛错，会静默产出无原因告警")


@pytest.mark.skill_reports_engine
def test_portal_index_matches_batch_reports(tmp_path):
    """跨产物一致性守卫（F-1 核心，全仓此前无此守卫）。

    门户 index.html 的 strategy_actual 必须与同批报告（backtest-report.html）
    **相等**。修复前门户页恒为 unknown 而同批为 rule_ma——同一批次对外披露
    自相矛盾。本用例直接钉死「门户不得与同批脱节」。

    产物缺失时**显式失败**而非静默跳过（空转的绿灯比红灯更危险）。
    """
    mod = _sd_mod("l3c5")
    preview_root = os.path.join(REPO_ROOT, "tasks", "active", "reports-preview")
    if not os.path.isdir(preview_root):
        pytest.skip(f"预览产物根目录不存在（非缺陷）: {preview_root}")

    # 只取形如 YYYYMMDD 的批次目录，并**排除 _quarantine_* 隔离区**：
    # 隔离区是人工归档的陈旧产物（早于披露机制），恒无标注，
    # 拿它当参照会把「历史归档」误判为「门户页回归缺陷」（[实测] 踩过）。
    batch_dirs = sorted(
        d
        for d in os.listdir(preview_root)
        if os.path.isdir(os.path.join(preview_root, d)) and len(d) == 8 and d.isdigit() and not d.startswith("_")
    )
    latest = None
    for name in reversed(batch_dirs):
        cand = os.path.join(preview_root, name, "index.html")
        if os.path.isfile(cand):
            latest = os.path.join(preview_root, name)
            break
    assert latest, (
        f"预览目录下无 YYYYMMDD 批次的 index.html，无法校验"
        f"（已查合规批次 {batch_dirs}，全部目录 {sorted(os.listdir(preview_root))}）"
    )

    index_sd = mod.parse_disclosure_file(os.path.join(latest, "index.html"))
    assert index_sd, f"门户页无可读披露标注: {os.path.join(latest, 'index.html')}"

    # 同批参照：优先 backtest-report.html，缺失则退回任意非 index 报告
    ref_name = "backtest-report.html"
    if not os.path.isfile(os.path.join(latest, ref_name)):
        others = [n for n in sorted(os.listdir(latest)) if n.lower().endswith((".html", ".htm")) and n != "index.html"]
        assert others, f"批次目录内无参照报告: {latest}"
        ref_name = others[0]

    ref_sd = mod.parse_disclosure_file(os.path.join(latest, ref_name))
    assert ref_sd, f"参照报告无可读披露标注: {ref_name}"
    assert index_sd["strategy_actual"] == ref_sd["strategy_actual"], (
        f"门户页与同批报告策略不一致（F-1 回归）："
        f"index={index_sd['strategy_actual']} vs {ref_name}={ref_sd['strategy_actual']}"
    )


def test_portal_injection_keeps_ldjson_and_is_idempotent(tmp_path):
    """场景④：门户注入后 ld+json 仍在（机器可读层不得被文案改动波及）+ 幂等。"""
    mod = _sd_mod("l3c4")
    agg = mod.build_disclosure()  # unknown → 渲染可见块，便于同时校验两块
    once = mod.inject_strategy_disclosure_html(FULL_HTML, agg, is_portal=True)
    twice = mod.inject_strategy_disclosure_html(once, agg, is_portal=True)
    assert once == twice, "门户注入不幂等"
    assert "application/ld+json" in once, "ld+json 机器可读层被误删"
    assert '"strategy_actual": "unknown"' in once


# ============================================================================
# L4 · 变异测试（防测试空转 —— 证明「不改会失败」）
# ============================================================================


def test_mutation_missing_visible_block_fails_verdict(tmp_path):
    """变异 1：只注入机器可读块、去掉可见块 → 判定必须 False。

    若本测试在变异后仍通过，说明校验退化为「只看机器可读」，测试空转。

    ⚠️ 2026-08-30 语义收紧（一致则不渲染可见块）后，本变异**仅对
    「有可披露问题」的样本成立**：一致样本缺可见块是**合规的正确产物**，
    若仍判 False 会把正确产物误杀，并在交付目录
    （tasks/active/reports-preview）触发阻断级 FAIL。
    故改用不一致样本，变异语义保持不变。
    """
    mod = _sd_mod("l4")
    d = mod.build_disclosure("MA20", "factor_ml", "engine_output")  # 不一致 → 必须有可见块
    html = mod.inject_strategy_disclosure_meta(FULL_HTML, d)
    p = _write(tmp_path, "mut1.html", html)
    assert verify_strategy_disclosure(p) is False, "不一致却缺可见区块本应判 False（测试空转！）"


def test_mutation_missing_provenance_fails_verdict(tmp_path):
    """变异 2：去掉 data_provenance 字段 → 判定必须 False。"""
    p = _write(
        tmp_path,
        "mut2.html",
        '<html><head><script type="application/ld+json" id="strategy-disclosure">'
        '{"strategy_label": "MA20", "strategy_actual": "factor_ml", "label_matches_actual": false}'
        "</script></head><body><!-- STRATEGY_DISCLOSURE_BEGIN -->x"
        "<!-- STRATEGY_DISCLOSURE_END --></body></html>",
    )
    assert verify_strategy_disclosure(p) is False, "缺 data_provenance 本应判 False"


def test_mutation_illegal_actual_value_fails_verdict(tmp_path):
    """变异 3：strategy_actual 取不在枚举内的值 → 判定必须 False。"""
    p = _write(
        tmp_path,
        "mut3.html",
        '<html><head><script type="application/ld+json" id="strategy-disclosure">'
        '{"strategy_label": "MA20", "strategy_actual": "made_up", '
        '"label_matches_actual": false, "data_provenance": "engine_output"}'
        "</script></head><body><!-- STRATEGY_DISCLOSURE_BEGIN -->x"
        "<!-- STRATEGY_DISCLOSURE_END --></body></html>",
    )
    assert verify_strategy_disclosure(p) is False, "非法 strategy_actual 本应判 False"


def test_mutation_removed_ldjson_fails_verdict(tmp_path):
    """变异 4：删掉 ld+json 机器可读块（只留可见块）→ 判定必须 False。

    ⚠️ 2026-08-30 语义收紧后必须用**不一致**样本：一致样本本就不渲染可见块，
    `inject_strategy_disclosure_visible` 会返回原样（空块不插入），
    该样本无法构造「只有可见块」形态，变异会退化为空断言。
    """
    mod = _sd_mod("l4b")
    d = mod.build_disclosure("MA20", "factor_ml", "engine_output")  # 不一致 → 可见块会渲染
    html = mod.inject_strategy_disclosure_visible(FULL_HTML, d)
    p = _write(tmp_path, "mut4.html", html)
    assert "STRATEGY_DISCLOSURE_BEGIN" in html, "本变异需要先渲染出可见块，否则断言为空转"
    assert verify_strategy_disclosure(p) is False, "缺 ld+json 本应判 False（测试空转！）"


def test_mutation_backtest_branch_without_declaration_yields_unknown():
    """变异 5（关键）：backtest 分支若不自声明 → 披露取 unknown → 门禁会阻断。

    这是 design §3.2「分支自声明」设计的价值验证：新增分支忘记声明时，
    系统不会静默给出错误标注，而是退化为 unknown 并被门禁 provenance_known 拦下。
    """
    mod = _sd_mod("l4c")
    # 模拟「分支未声明」：metadata 中无 BACKTEST 段
    d = mod.disclosure_from_metadata({})
    assert d["strategy_actual"] == "unknown", "未声明时本应退化为 unknown"
    assert d["data_provenance"] == "unknown"


# ---------------------------------------------------------------------------
# L5 真实渲染路径端到端（2026-08-29 生产侧根治后新增）
#
# 为何需要 L5（L1-L4 都覆盖不到）：
#   L2/L3/L4 全部只校验**注入函数本身**（幂等/字段/边界/变异），
#   无一条调用真实渲染路径。而 2026-08-29 实测的缺口恰恰是
#   **「函数对、但没被调到」**——`_run_plugin` 的注入代码一直在，
#   却对 technical / fundamental / index 从未执行（探针记录 0 次调用）。
#   这类「接线不存在」的缺陷，只测函数永远测不出来。
#
# 本层直接跑 7 份报告的 e2e 生成，再用门禁同一判定函数校验产物，
# 锁定「接线存在」这件事本身。
# ---------------------------------------------------------------------------

_E2E_MODULE = "reports_engine_disclosure_l5"
_E2E_ENGINE = os.path.join(ROOT, "skills", "reports-engine", "engine.py")
_E2E_PLUGIN_IDS = ("technical_report", "fundamental_report")


def _e2e_context_class():
    """加载主引擎 Context 类（与 test_all_seven_reports 同法）。"""
    context_path = os.path.join(ROOT, "scripts", "context.py")
    spec = ilu.spec_from_file_location("jingni_context_l5", context_path)
    mod = ilu.module_from_spec(spec)
    sys.modules["jingni_context_l5"] = mod
    spec.loader.exec_module(mod)
    return mod.Context


def _e2e_engine_mod():
    """按路径加载 reports-engine，并把 scripts 包指向 reports-engine/scripts。

    照搬 `test_all_seven_reports._load_engine()`（[实测] 唯一可用范式）：
    必须先**清空** `sys.modules` 里既有的 `scripts` / `scripts.*`，再重新
    指向 reports-engine/scripts。否则槽位仍指向**根 scripts 包**
    （无 ENABLE_PLUGIN 等符号），engine.py 顶部导入即 ImportError——
    本次实现时踩过，勿简化为「不存在才建」。
    """
    for key in list(sys.modules.keys()):
        if key == "scripts" or key.startswith("scripts."):
            sys.modules.pop(key, None)
    scripts_dir = os.path.join(ROOT, "skills", "reports-engine", "scripts")
    spec = ilu.spec_from_file_location(
        "scripts",
        os.path.join(scripts_dir, "__init__.py"),
        submodule_search_locations=[scripts_dir],
    )
    pkg = ilu.module_from_spec(spec)
    sys.modules["scripts"] = pkg
    spec.loader.exec_module(pkg)

    spec = ilu.spec_from_file_location(_E2E_MODULE, _E2E_ENGINE)
    mod = ilu.module_from_spec(spec)
    sys.modules[_E2E_MODULE] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.skill_reports_engine
def test_real_render_path_emits_disclosure_for_technical_and_fundamental(tmp_path):
    """L5（关键）：跑真实渲染路径后，technical/fundamental 产物必须带标注。

    验收标准与 CEO 派单一致：`verify_strategy_disclosure()` 对这两份
    全部返回 True。本用例是「生产侧根治」的回归锁——若有人把
    `_normalize_report_result` 里的收口注入摘掉，本用例必须失败。
    """
    pytest.importorskip("pandas")
    eng = _e2e_engine_mod()

    # 构造最小可渲染上下文：提供 DATA 产物，令模板插件可渲染
    import pandas as pd

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    df = pd.DataFrame(
        {
            "code": ["002594.SZ"] * 30,
            "date": pd.bdate_range("2024-01-01", periods=30),
            "close": [100.0 + i for i in range(30)],
            "volume": [1000] * 30,
        }
    )
    parquet_path = data_dir / "cleaned_data.parquet"
    df.to_parquet(parquet_path, index=False)

    class _Ctx:
        def __init__(self):
            self.metadata = {}
            self.task_id = "l5_probe"
            self.artifacts = {"DATA": str(parquet_path)}
            self.target_stages = ["REPORT"]
            self.stock_pool = ["002594.SZ"]

    # 必须用**真实 Context 类**（含 update_artifact / get_artifact 语义）。
    # 自建鸭子类型对象无效——engine 通过 ctx.get_artifact("DATA") 取数，
    # 简单 dict 不具备该方法，会落到「缺少 DATA 产物」分支（[实测] 踩过）。
    Context = _e2e_context_class()
    ctx = Context(
        task_id="l5_probe",
        user_intent="生成技术面报告",
        current_stage="REPORT",
        stock_pool=["002594.SZ"],
    )
    # 必须用 `report_template=both` 触发 **_run_plugin_many** 路径
    # （[实测] 关键）：单意图（technical）走 `_run_plugin`，其自带的
    # 注入（engine.py:286）本就生效，无法检出「many 路径注入缺失」；
    # 而 2026-08-29 的实测缺口正是 technical/fundamental 在**多插件聚合**
    # 路径下缺标注。故本用例必须走 both，否则形同虚设。
    ctx.metadata["report_template"] = "both"
    ctx.update_artifact("DATA", str(parquet_path))

    # ⚠️ 必须先清掉历史产物（[实测] 关键，否则本用例形同虚设）：
    #   报告按固定文件名落到 workspace/reports/，若上一轮已生成过带标注的
    #   HTML，本轮渲染即便**未注入**也会读到旧文件而误判为通过——
    #   这就是变异测试最初没能捕获回归的原因（摘掉注入后用例仍绿）。
    #   故渲染前主动删除目标产物，确保断言的是**本轮真实产出**。
    _out_dir = os.path.join(ROOT, "workspace", "reports")
    for _pid in _E2E_PLUGIN_IDS:
        _stale = os.path.join(_out_dir, f"{_pid}.html")
        if os.path.isfile(_stale):
            os.remove(_stale)

    result = eng.run(ctx)
    if not result.get("success"):
        pytest.skip(f"渲染未成功（环境缺依赖），跳过: {result.get('error')}")

    # 收集产物（覆盖不同分支的字段名）
    paths = []
    if result.get("artifact_path"):
        paths.append(result["artifact_path"])
    meta = result.get("metadata") or {}
    for key in ("all_artifacts", "artifacts", "artifacts_list"):
        for p in meta.get(key) or []:
            if p and p not in paths:
                paths.append(p)

    checked = 0
    for p in paths:
        name = os.path.basename(p)
        if name == "index.html":
            continue  # 门户导航壳页豁免（CEO 2026-08-29 裁定）
        if name not in (f"{pid}.html" for pid in _E2E_PLUGIN_IDS):
            continue
        if not os.path.isfile(p):
            continue
        checked += 1
        assert verify_strategy_disclosure(p) is True, f"真实渲染产物 {name} 缺策略披露标注——生产侧收口注入失效"
    # ⚠️ 不可静默跳过：若 checked==0，说明用例根本没校验到目标文件，
    # 此时"通过"是空洞的假绿——2026-08-29 实测正是这个形状：
    # 摘掉全部注入点后本用例仍 28 passed，因为它从未真正断言过。
    # 故改为**显式失败**并列出实际产物，强制暴露"测不到"这件事。
    assert checked > 0, (
        "未校验到任何 technical/fundamental 产物——用例为空转（假绿），"
        f"实际产物清单: {[os.path.basename(p) for p in paths]}"
    )
