"""缓存命中路径的策略披露三键守卫（OPEN-2026-0830-04）。

背景
----
`engine.py` 缓存命中分支（``if _cache_usable:``）早退返回，不经过正常路径的
``_merge_stage_metadata``，只写了::

    _cache_meta = {"source": "cache", "cache_hit": True}

而 ``reports-engine/scripts/strategy_disclosure.py`` 的 ``disclosure_from_metadata``
读的是 ``metadata["BACKTEST"]`` 下的 **strategy_label / strategy_actual /
data_provenance**。写入键集合与读取键集合**零交集** → 缓存命中后
``data_provenance`` 恒为 unknown、``label_matches_actual`` 恒 false →
报告恒亮红灯（Turing 六阶段逐个实测）。

⚠️ 键名口径（本次实测确认，勿按台账简写）
------------------------------------------
台账 OPEN-2026-0830-04 原文写的是 ``label`` / ``actual``，但源码实际键名是
``strategy_label`` / ``strategy_actual``（带 strategy_ 前缀）。按台账简写写入
会**再次造成零交集**——即本缺陷的原始形态。本文件锁定真实键名。

为何三键全补（Turing 隔离变量实验，本次已独立复现）
--------------------------------------------------
    | 补哪些键             | label_matches_actual | 红灯 |
    | 现状（只 source/cache_hit） | false          | 红灯 |
    | 只补 data_provenance | false                | **不灭** |
    | 三键全补             | true                 | 灭   |

故「只补 provenance」不足以修复；本文件对三键逐一断言。

覆盖度断言（防再次零交集）
--------------------------
``test_meta_keys_cover_disclosure_reader`` 解析 ``disclosure_from_metadata``
**真实源码**，提取其读取的键名，断言注入的 meta 键集合完整覆盖之。以后若读取
侧改名而写入侧未跟，该用例转红——这是本缺陷唯一能自动拦截的守卫。

变异敏感性（写完必问：缺陷版会不会红）
--------------------------------------
1. 把三键补回「只补 provenance」→ 全部产物断言转红
2. 把键名改回台账简写 label/actual → test_meta_keys_cover_disclosure_reader 红
3. 删掉 _cache_disclosure_keys 调用 → 全部产物断言转红
"""

from __future__ import annotations

import ast
import importlib.util as ilu
import os
import sys

import pytest

pytestmark = [pytest.mark.skill_master, pytest.mark.unit]

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(_HERE))
_ENGINE_PATH = os.path.join(_ROOT, "engine.py")
_DISCLOSURE_PATH = os.path.join(_ROOT, "skills", "reports-engine", "scripts", "strategy_disclosure.py")


def _load_module(name: str, path: str):
    """按文件路径加载模块为私有名，避免顶层包名（scripts/config）污染。"""
    spec = ilu.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None, f"无法加载 {path}"
    mod = ilu.module_from_spec(spec)
    sys.modules[name] = mod
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.modules.pop(name, None)
    return mod


@pytest.fixture(scope="module")
def engine_mod():
    for key in [k for k in list(sys.modules) if k == "scripts" or k.startswith("scripts.")]:
        del sys.modules[key]
    return _load_module("_jt_master_engine_cache_disc", _ENGINE_PATH)


@pytest.fixture(scope="module")
def disclosure_mod():
    return _load_module("_jt_strategy_disc", _DISCLOSURE_PATH)


# ---------------------------------------------------------------------------
# 覆盖度断言：写入键集合 ⊇ 读取键集合
# ---------------------------------------------------------------------------


def _reader_keys_from_source(source: str) -> set[str]:
    """从 disclosure_from_metadata 真实源码中提取其读取的 metadata 键名。

    用 AST 而非正则：正则会把 docstring / 注释里的同名字符串一并算进来，
    造成「假覆盖」（本仓已多次栽在声明与事实不符）。AST 只认真实的
    ``bt.get("...")`` 调用。
    """
    tree = ast.parse(source)
    keys: set[str] = set()
    for node in ast.walk(tree):
        if not (isinstance(node, ast.FunctionDef) and node.name == "disclosure_from_metadata"):
            continue
        for sub in ast.walk(node):
            # 匹配 bt.get("键名") 形态
            if not isinstance(sub, ast.Call):
                continue
            func = sub.func
            if not (isinstance(func, ast.Attribute) and func.attr == "get"):
                continue
            if not isinstance(func.value, ast.Name) or func.value.id != "bt":
                continue
            if sub.args and isinstance(sub.args[0], ast.Constant) and isinstance(sub.args[0].value, str):
                keys.add(sub.args[0].value)
    return keys


def test_meta_keys_cover_disclosure_reader(engine_mod, disclosure_mod):
    """覆盖度断言：缓存命中写入的键必须完整覆盖读取侧读取的键。

    这是防「两组键零交集」再次发生的唯一自动守卫。解析的是
    ``disclosure_from_metadata`` 的**真实源码 AST**，不是手抄的键列表——
    手抄列表会在读取侧改名后仍全绿（假绿灯）。
    """
    with open(_DISCLOSURE_PATH, encoding="utf-8") as f:
        src = f.read()
    reader_keys = _reader_keys_from_source(src)
    assert reader_keys, (
        "未能从 disclosure_from_metadata 解析出任何读取键——提取逻辑已失效，本断言将变成假绿灯，必须修复提取方式"
    )

    master = engine_mod.MasterEngine()
    master.ctx = type("_Ctx", (), {"metadata": {}, "strategy_name": "rule_ma"})()
    injected = set(master._cache_disclosure_keys("BACKTEST").keys())

    missing = reader_keys - injected
    assert not missing, (
        f"缓存命中写入的键集合未覆盖读取侧所需键 {sorted(missing)}——"
        f"读取侧读 {sorted(reader_keys)}，写入侧只写 {sorted(injected)}。"
        f"这正是 OPEN-2026-0830-04「两组键零交集」的缺陷形态"
    )


# ---------------------------------------------------------------------------
# 行为断言：缓存命中 → 三键齐全 → 无红灯
# ---------------------------------------------------------------------------


def _make_master(engine_mod, strategy_name="rule_ma", prev_meta=None):
    """构造最小可用 MasterEngine（只依赖 _cache_disclosure_keys 用到的部分）。"""
    master = engine_mod.MasterEngine()
    ctx = type(
        "_Ctx",
        (),
        {
            "metadata": {"BACKTEST": dict(prev_meta or {})},
            "strategy_name": strategy_name,
            "stock_pool": [],
            "start_date": "",
            "end_date": "",
            "benchmark": "",
            "strategy_params": {},
            "data_sources": [],
            "target_stages": [],
        },
    )()
    master.ctx = ctx
    return master


@pytest.mark.parametrize(
    "strategy_name,prev_meta,expect_actual",
    [
        # 场景 1：上一轮遗留可用声明 → 直接复用
        ("rule_ma", {"strategy_actual": "factor_ml", "strategy_label": "factor_ml"}, "factor_ml"),
        # 场景 2：无遗留 → 由 ctx.strategy_name 归一推导（别名 ma20 → rule_ma）
        ("ma20", None, "rule_ma"),
        # 场景 3：中文别名
        ("均线", None, "rule_ma"),
        # 场景 4：factor_ml 显式
        ("factor_ml", None, "factor_ml"),
    ],
)
def test_cache_hit_disclosure_no_red_light(engine_mod, disclosure_mod, strategy_name, prev_meta, expect_actual):
    """缓存命中路径：data_provenance 非 unknown、label_matches_actual 为 true。"""
    master = _make_master(engine_mod, strategy_name=strategy_name, prev_meta=prev_meta)
    keys = master._cache_disclosure_keys("BACKTEST")

    assert keys["data_provenance"] == "cached_artifact", (
        f"缓存命中 provenance 应为 cached_artifact，实际 {keys['data_provenance']!r}"
    )
    assert keys["strategy_actual"] == expect_actual, (
        f"strategy_actual 恢复错误: 期望 {expect_actual}，实际 {keys['strategy_actual']!r}"
    )

    # 用真实实现判定，不自写判据
    d = disclosure_mod.disclosure_from_metadata({"BACKTEST": dict(keys)})
    assert d["data_provenance"] != disclosure_mod.DEFAULT_PROVENANCE, (
        "缓存命中后 data_provenance 仍为 unknown——正是 OPEN-2026-0830-04 的缺陷现象"
    )
    assert d["label_matches_actual"] is True, f"缓存命中后 label_matches_actual 为 false，报告将恒亮红灯: {d}"


def test_unknown_strategy_is_not_fabricated(engine_mod):
    """恢复不到具体策略时，显式 unknown + 空标签，绝不编造策略名。"""
    master = _make_master(engine_mod, strategy_name="", prev_meta=None)
    keys = master._cache_disclosure_keys("BACKTEST")
    assert keys["strategy_actual"] == "unknown", "无法推导时必须显式 unknown，不得编造具体策略名"
    assert keys["strategy_label"] == "", "无法推导时标签应留空（空标签→不匹配，如实反映未声明）"
    assert keys["data_provenance"] == "cached_artifact"


def test_unrecognized_strategy_name_falls_back_to_unknown(engine_mod):
    """无法识别的策略名 → unknown（不得猜测为默认 rule_ma 伪装成已知）。"""
    master = _make_master(engine_mod, strategy_name="某种未登记策略", prev_meta=None)
    keys = master._cache_disclosure_keys("BACKTEST")
    assert keys["strategy_actual"] == "unknown", (
        "未登记策略名不得被猜成具体枚举——编造=把未知伪装成已知，比 unknown 更危险"
    )


# ---------------------------------------------------------------------------
# 生产接线断言：缓存命中分支真的调用了补齐函数
# ---------------------------------------------------------------------------


def test_cache_hit_branch_writes_disclosure_keys(engine_mod):
    """接线断言：缓存命中分支必须真的调用 _cache_disclosure_keys。

    纯函数全绿不等于生产接线正确——若有人删掉该调用，纯函数测试仍全绿
    而缺陷照旧（本仓已踩过「测试直接调被测函数绕开生产接线」的假绿灯）。
    """
    with open(_ENGINE_PATH, encoding="utf-8") as f:
        source = f.read()

    start = source.find("if _cache_usable:")
    assert start >= 0, "未找到缓存命中分支 `if _cache_usable:`"
    # 取到下一个顶层 def 为止
    nxt = source.find("\n    def ", start + 1)
    body = source[start:nxt] if nxt > 0 else source[start:]

    assert "_cache_disclosure_keys(" in body, (
        "缓存命中分支未调用 _cache_disclosure_keys——披露三键将再次缺失，报告在缓存命中后恒亮红灯（OPEN-2026-0830-04）"
    )

    # 三键由 _cache_disclosure_keys 返回、经 _cache_meta.update() 合入，
    # 故不在本分支内以字面量出现。此处断言的是**真实返回的键集合**而非源码
    # 字面量——断言字面量会在「键改由函数返回」时假红（本用例第一版即犯此错：
    # 把「三键在辅助函数里」误判为「三键没写」）。
    master = _make_master(engine_mod, strategy_name="rule_ma")
    injected = master._cache_disclosure_keys("BACKTEST")
    for key in ("strategy_label", "strategy_actual", "data_provenance"):
        assert key in injected, f"_cache_disclosure_keys 未返回 {key}——三键须全补，只补 provenance 时红灯不灭"
    # update 必须作用于 _cache_meta（否则三键补了也没写进 metadata）
    assert "_cache_meta.update(self._cache_disclosure_keys(stage))" in body, (
        "三键未合入 _cache_meta——补齐结果不会进入 ctx.metadata，红灯照旧"
    )


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
