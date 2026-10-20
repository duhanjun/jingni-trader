"""REQ-2026-1014-B：模型特征重要性注入策略回测报告 — 单元测试。

覆盖三层：
1. extract_feature_importance 纯函数（feature_importances_ / coef_ 二分类 /
   不支持模型 / 特征名长度不匹配四态）；
2. _render_feature_importance_section 章节（MODEL 缺失→隐藏；真模型文件→
   Top-N 表 + 超限合并行）；
3. 槽位链路结构断言（generator 属性 ↔ 模板条款 ↔ 传参三处同号，防断链）。
"""

from __future__ import annotations

import importlib.util as ilu
import os
import sys
from unittest import mock

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
REPORTS_ENGINE_DIR = os.path.join(ROOT, "skills", "reports-engine")
PLUGIN_DIR = os.path.join(REPORTS_ENGINE_DIR, "plugins", "backtest_report")
RENDER_PATH = os.path.join(PLUGIN_DIR, "render.py")
TEMPLATE_PATH = os.path.join(REPORTS_ENGINE_DIR, "scripts", "templates", "backtest.html.j2")

if REPORTS_ENGINE_DIR not in sys.path:
    sys.path.insert(0, REPORTS_ENGINE_DIR)
if PLUGIN_DIR not in sys.path:
    sys.path.insert(0, PLUGIN_DIR)


def _load_render():
    """加载 backtest_report/render.py（scripts 包指向 reports-engine/scripts）。"""
    for key in list(sys.modules.keys()):
        if key == "scripts" or key.startswith("scripts."):
            sys.modules.pop(key, None)
    scripts_dir = os.path.join(REPORTS_ENGINE_DIR, "scripts")
    spec = ilu.spec_from_file_location(
        "scripts", os.path.join(scripts_dir, "__init__.py"), submodule_search_locations=[scripts_dir]
    )
    pkg = ilu.module_from_spec(spec)
    sys.modules["scripts"] = pkg
    spec.loader.exec_module(pkg)
    for _m in ("talib", "pandas_ta"):
        if _m not in sys.modules:
            sys.modules[_m] = mock.MagicMock()
    spec = ilu.spec_from_file_location("_backtest_render_fi", RENDER_PATH)
    mod = ilu.module_from_spec(spec)
    sys.modules["_backtest_render_fi"] = mod
    spec.loader.exec_module(mod)
    return mod


class _Ctx:
    """轻量 ctx：仅承载 get_artifact（本测试不跑真实数据管线）。"""

    def __init__(self, artifacts: dict | None = None):
        self.artifacts = dict(artifacts or {})

    def get_artifact(self, key):
        return self.artifacts.get(key)


# ---------------------------------------------------------------------------
# 1. extract_feature_importance 纯函数
# ---------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.skill_reports_engine
def test_extract_from_feature_importances():
    """LightGBM/RF 形态：feature_importances_ → 排序前逐名取值。"""
    mod = _load_render()

    class _M:  # 模拟 tree 模型
        feature_importances_ = [0.5, 0.3, 0.2]

    out = mod.extract_feature_importance(_M(), ["alpha_1", "alpha_2", "alpha_3"])
    assert out == {"alpha_1": 0.5, "alpha_2": 0.3, "alpha_3": 0.2}


@pytest.mark.unit
@pytest.mark.skill_reports_engine
def test_extract_from_lr_coef_binary():
    """LR 二分类形态：coef_ 形状 (1, n) → abs(coef_[0])。"""
    import numpy as np

    mod = _load_render()

    class _M:  # 模拟 LogisticRegression 二分类
        coef_ = np.array([[-1.2, 0.4, 2.0]])

    out = mod.extract_feature_importance(_M(), ["f1", "f2", "f3"])
    # 取绝对值方向与 MLflow 落盘口径一致（abs(coef_[0])）
    assert out == {"f1": 1.2, "f2": 0.4, "f3": 2.0}


@pytest.mark.unit
@pytest.mark.skill_reports_engine
def test_extract_unsupported_and_mismatch():
    """不支持模型属性 / 特征名长度不匹配 → 空 dict（调用方隐藏章节）。"""
    mod = _load_render()

    class _NoAttr:
        pass

    assert mod.extract_feature_importance(_NoAttr(), ["a"]) == {}

    class _M:
        feature_importances_ = [0.1, 0.2]

    # 名 3 个 vs 值 2 个 → 严格匹配失败返回空，绝不静默错配
    assert mod.extract_feature_importance(_M(), ["a", "b", "c"]) == {}


# ---------------------------------------------------------------------------
# 2. _render_feature_importance_section 章节
# ---------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.skill_reports_engine
def test_section_hidden_without_model(tmp_path, monkeypatch):
    """复盘路径（无 MODEL artifact）→ 返回空串，章节隐藏，不崩。"""
    mod = _load_render()
    monkeypatch.chdir(tmp_path)
    html = mod._render_feature_importance_section(_Ctx({}))
    assert html == ""


@pytest.mark.unit
@pytest.mark.skill_reports_engine
def test_section_hidden_when_model_file_missing(tmp_path, monkeypatch):
    """MODEL artifact 指向不存在路径 → 空串（文件缺失同隐藏）。"""
    mod = _load_render()
    ctx = _Ctx({"MODEL": str(tmp_path / "no_such_model.pkl")})
    assert mod._render_feature_importance_section(ctx) == ""


@pytest.mark.unit
@pytest.mark.skill_reports_engine
def test_section_renders_top_n_and_rest_row(tmp_path, monkeypatch):
    """Top-N 表 + 「其余 N 个特征合并显示」行。

    ⚠️ 不走真 joblib.dump/load：conftest 会话的 sklearn MagicMock 污染会让
    pickle 按 sys.modules 引用找类时炸 PicklingError（jt 测试环境已知坑）。
    monkeypatch joblib.load 直接返回内存模型，绕开 pickle 依赖面。
    """
    import joblib
    import numpy as np

    mod = _load_render()

    class _M:  # 25 特征 tree 模型形态，触发 Top 20 截断
        feature_names_in_ = np.array([f"momentum_{i}d" for i in range(25)])
        feature_importances_ = np.linspace(1.0, 0.01, 25)  # 随序号衰减不重复

    model_obj = _M()
    monkeypatch.setattr(joblib, "load", lambda path: model_obj)

    model_path = tmp_path / "model_latest.pkl"
    model_path.write_bytes(b"placeholder")  # 只需存在性，内容不真读
    ctx = _Ctx({"MODEL": str(model_path)})

    html = mod._render_feature_importance_section(ctx)
    assert html != ""
    assert "momentum_0d" in html  # Top 1（贡献最大）
    assert "其余 5 个特征合并显示" in html  # 25 - Top20 = 5
    # Top-N 之外的特征名不逐行出现（最小贡献特征应被合并行覆盖）
    assert "momentum_24d" not in html


@pytest.mark.unit
@pytest.mark.skill_reports_engine
def test_section_hidden_when_no_feature_names(tmp_path, monkeypatch):
    """模型无 feature_names_in_ 且无 FACTOR 产物 → 空串（不猜特征名）。"""
    import joblib

    mod = _load_render()

    class _M:  # 有 coef_（命中提取分支）但特征名不可得
        coef_ = [0.7, 0.3]

    monkeypatch.setattr(joblib, "load", lambda path: _M())
    model_path = tmp_path / "model_latest.pkl"
    model_path.write_bytes(b"placeholder")
    ctx = _Ctx({"MODEL": str(model_path)})  # 故意不给 FACTOR
    assert mod._render_feature_importance_section(ctx) == ""


# ---------------------------------------------------------------------------
# 3. 槽位链路结构断言（generator ↔ 模板 ↔ 传参，防断链）
# ---------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.skill_reports_engine
def test_slot_chain_wired_end_to_end():
    """三处同号（源文件断言，不 import——skill 根 scripts 包与本目录 scripts
    包同名，sys.path 顺序会解析错包；不实例化 generator，其构造依赖模板环境）：
    generator 属性 / 模板条款 / 传参 / render 挂接，缺一即章节静默消失。"""
    rg_src_path = os.path.join(REPORTS_ENGINE_DIR, "scripts", "report_generator.py")
    with open(rg_src_path, encoding="utf-8") as f:
        rg_src = f.read()
    assert 'self.feature_importance_html: str = ""' in rg_src
    assert 'feature_importance_html=self.feature_importance_html or ""' in rg_src

    # 模板条款
    with open(TEMPLATE_PATH, encoding="utf-8") as f:
        tpl = f.read()
    assert "{% if feature_importance_html %}" in tpl
    assert "{{ feature_importance_html | safe }}" in tpl

    # render.py 已挂接（章节注入调用存在）
    with open(RENDER_PATH, encoding="utf-8") as f:
        src = f.read()
    assert "generator.feature_importance_html = _render_feature_importance_section(ctx)" in src


@pytest.mark.unit
@pytest.mark.skill_reports_engine
def test_template_renders_feature_importance_slot():
    """Jinja 端到端：槽位非空 → 章节标题出现在渲染产物；空 → 不出现。

    backtest.html.j2 extends base.html.j2 → 须用带 loader 的 Environment
    （字符串 Template 无 loader，extends 解析会报 no loader for this environment）。
    """
    from jinja2 import Environment, FileSystemLoader, Undefined

    env = Environment(
        loader=FileSystemLoader(os.path.dirname(TEMPLATE_PATH)),
        undefined=Undefined,  # 未传变量渲染为空串，聚焦本槽位行为
    )
    tpl = env.get_template("backtest.html.j2")

    filled = tpl.render(feature_importance_html="<p>FI-PROBE-12345</p>", charts=[])
    assert "模型特征重要性" in filled
    assert "FI-PROBE-12345" in filled

    empty = tpl.render(feature_importance_html="", charts=[])
    assert "模型特征重要性" not in empty
