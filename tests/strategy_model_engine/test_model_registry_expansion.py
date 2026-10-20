"""REQ-2026-1014 三筛批次（2026-10-14）：模型库扩容三件套测试。

覆盖：①xgboost 分支接线（真/缺两态）②xgboost 缺失降级 fail-soft ③mlp 分支
（sklearn 真类零依赖）④install.py 体检清单与 requirements 声明一致 ⑤CLI
--export-model 导出/无模型两态 ⑥README 模型表结构断言。
"""

from __future__ import annotations

import importlib.util as ilu
import os
import subprocess
import sys
from unittest import mock

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SKILL_ROOT = ROOT
STRATEGY_ENGINE_DIR = os.path.join(SKILL_ROOT, "skills", "strategy-model-engine")
STRATEGY_ENGINE_PATH = os.path.join(STRATEGY_ENGINE_DIR, "engine.py")


def _load_strategy_engine_module():
    """显式加载 strategy-model-engine/engine.py（撤销 conftest 的
    sklearn/joblib/mlflow MagicMock，使 MLP 分支可用真实 sklearn 类）。"""
    for key in list(sys.modules.keys()):
        if key == "scripts" or key.startswith("scripts."):
            sys.modules.pop(key, None)

    scripts_dir = os.path.join(STRATEGY_ENGINE_DIR, "scripts")
    spec = ilu.spec_from_file_location(
        "scripts",
        os.path.join(scripts_dir, "__init__.py"),
        submodule_search_locations=[scripts_dir],
    )
    pkg = ilu.module_from_spec(spec)
    sys.modules["scripts"] = pkg
    spec.loader.exec_module(pkg)

    # 撤销全局 conftest 对 sklearn/joblib/mlflow 的 MagicMock 替换（同
    # test_model_persistence 的解药口径：pop 后按真实模块重新 import）
    for _real in ("sklearn", "sklearn.neural_network", "sklearn.linear_model", "sklearn.ensemble", "joblib", "mlflow"):
        sys.modules.pop(_real, None)
    import importlib

    for _real in ("sklearn", "sklearn.neural_network", "sklearn.linear_model", "sklearn.ensemble", "joblib"):
        importlib.import_module(_real)

    spec = ilu.spec_from_file_location("_strategy_engine_fi", STRATEGY_ENGINE_PATH)
    mod = ilu.module_from_spec(spec)
    sys.modules["_strategy_engine_fi"] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture()
def engine_mod():
    return _load_strategy_engine_module()


def _bare_engine(engine_mod):
    """构造跳过 __init__（MLflow 侧效应）的 ModelEngine 裸实例。"""
    return engine_mod.ModelEngine.__new__(engine_mod.ModelEngine)


# ---------------------------------------------------------------------------
# ① xgboost 分支接线
# ---------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.skill_strategy_model_engine
def test_xgboost_branch_wired(engine_mod, monkeypatch):
    """HAS_XGB=True（注入假 xgb 模块）→ 分类/回归各返回 XGB* 实例。"""
    monkeypatch.setattr(engine_mod, "HAS_XGB", True)
    monkeypatch.setattr(engine_mod, "HAS_OPTUNA", False)
    fake_xgb = mock.MagicMock()
    monkeypatch.setattr(engine_mod, "xgb", fake_xgb)

    eng = _bare_engine(engine_mod)

    monkeypatch.setattr(engine_mod, "MODEL_TYPE", "xgboost")
    monkeypatch.setattr(engine_mod, "LABEL_TYPE", "classification")
    out = eng.create_model(trial=None)
    assert out is fake_xgb.XGBClassifier.return_value
    fake_xgb.XGBClassifier.assert_called_once()

    monkeypatch.setattr(engine_mod, "LABEL_TYPE", "regression")
    out = eng.create_model(trial=None)
    assert out is fake_xgb.XGBRegressor.return_value


@pytest.mark.unit
@pytest.mark.skill_strategy_model_engine
def test_xgboost_missing_degrades_to_random_forest(engine_mod, monkeypatch):
    """HAS_XGB=False → 自动降级 random_forest（fail-soft 不抛错）。"""
    import sklearn.ensemble as _ske

    monkeypatch.setattr(engine_mod, "HAS_XGB", False)
    monkeypatch.setattr(engine_mod, "HAS_OPTUNA", False)
    monkeypatch.setattr(engine_mod, "MODEL_TYPE", "xgboost")
    monkeypatch.setattr(engine_mod, "LABEL_TYPE", "regression")

    eng = _bare_engine(engine_mod)
    out = eng.create_model(trial=None)
    assert isinstance(out, _ske.RandomForestRegressor)


# ---------------------------------------------------------------------------
# ② mlp 分支（sklearn 真类，零额外依赖）
# ---------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.skill_strategy_model_engine
def test_mlp_branch_real_sklearn(engine_mod, monkeypatch):
    """MODEL_TYPE=mlp → 分类 MLPClassifier / 回归 MLPRegressor 真实例。"""
    import sklearn.neural_network as _sknn

    monkeypatch.setattr(engine_mod, "HAS_OPTUNA", False)
    monkeypatch.setattr(engine_mod, "MODEL_TYPE", "mlp")
    eng = _bare_engine(engine_mod)

    monkeypatch.setattr(engine_mod, "LABEL_TYPE", "classification")
    out = eng.create_model(trial=None)
    assert isinstance(out, _sknn.MLPClassifier)
    assert out.early_stopping is True

    monkeypatch.setattr(engine_mod, "LABEL_TYPE", "regression")
    out = eng.create_model(trial=None)
    assert isinstance(out, _sknn.MLPRegressor)


# ---------------------------------------------------------------------------
# ①b Optuna 路径参数面断言（F2 复核补强：suggest_* 调用面 + 参数传递）
# ---------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.skill_strategy_model_engine
def test_xgboost_optuna_suggest_surface(engine_mod, monkeypatch):
    """HAS_OPTUNA=True：xgb 分支 suggest_* 调用面（五超参）与参数传递。"""
    fake_trial = mock.MagicMock()
    fake_trial.suggest_int.return_value = 100
    fake_trial.suggest_float.return_value = 0.05
    monkeypatch.setattr(engine_mod, "HAS_XGB", True)
    monkeypatch.setattr(engine_mod, "HAS_OPTUNA", True)
    fake_xgb = mock.MagicMock()
    monkeypatch.setattr(engine_mod, "xgb", fake_xgb)
    monkeypatch.setattr(engine_mod, "MODEL_TYPE", "xgboost")
    monkeypatch.setattr(engine_mod, "LABEL_TYPE", "regression")

    eng = _bare_engine(engine_mod)
    eng.create_model(trial=fake_trial)

    called = {c.args[0] for c in fake_trial.suggest_int.call_args_list + fake_trial.suggest_float.call_args_list}
    assert called == {
        "n_estimators",
        "max_depth",
        "learning_rate",
        "subsample",
        "colsample_bytree",
    }
    _, kwargs = fake_xgb.XGBRegressor.call_args
    assert kwargs["n_estimators"] == 100
    assert kwargs["learning_rate"] == 0.05


@pytest.mark.unit
@pytest.mark.skill_strategy_model_engine
def test_mlp_optuna_params_surface(engine_mod, monkeypatch):
    """HAS_OPTUNA=True：MLP suggest 调用面（units_l0/l1 + alpha + lr）与参数落地。"""
    fake_trial = mock.MagicMock()
    fake_trial.suggest_int.return_value = 64
    fake_trial.suggest_float.return_value = 0.001
    monkeypatch.setattr(engine_mod, "HAS_OPTUNA", True)
    monkeypatch.setattr(engine_mod, "MODEL_TYPE", "mlp")
    monkeypatch.setattr(engine_mod, "LABEL_TYPE", "regression")

    eng = _bare_engine(engine_mod)
    out = eng.create_model(trial=fake_trial)

    # 真实 MLPRegressor：Optuna 采样值须真实落到构造参数
    assert tuple(out.hidden_layer_sizes) == (64, 64)
    assert out.alpha == 0.001
    assert out.learning_rate_init == 0.001
    assert out.early_stopping is True
    called_int = [c.args[0] for c in fake_trial.suggest_int.call_args_list]
    assert called_int == ["units_l0", "units_l1"]


@pytest.mark.unit
@pytest.mark.skill_strategy_model_engine
def test_mlp_default_params_asserted(engine_mod, monkeypatch):
    """默认分支参数面（F2 补强）：hidden (128,64)/max_iter/early_stopping/random_state。"""
    import sklearn.neural_network as _sknn

    monkeypatch.setattr(engine_mod, "HAS_OPTUNA", False)
    monkeypatch.setattr(engine_mod, "MODEL_TYPE", "mlp")
    monkeypatch.setattr(engine_mod, "LABEL_TYPE", "classification")
    eng = _bare_engine(engine_mod)
    out = eng.create_model(trial=None)
    assert isinstance(out, _sknn.MLPClassifier)
    assert tuple(out.hidden_layer_sizes) == (128, 64)
    assert out.max_iter == 500
    assert out.early_stopping is True
    assert out.random_state == 42


# ---------------------------------------------------------------------------
# ③ install.py 体检清单与 requirements 声明一致（声明面↔执行面对齐）
# ---------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.skill_strategy_model_engine
def test_xgboost_declared_in_install_and_requirements():
    """xgboost 安装体检声明（声明面↔执行面对齐）。

    REQ-2026-1014 三筛批次要求「新增依赖入库即入体检清单」；2026-10-15
    P0-1 用户反馈按其运行时软降级语义（strategy-model-engine/engine.py
    的 _create_model：xgboost 缺失自动降级 random_forest）将 xgboost
    从 CORE_IMPORTS（缺失 rc=3 阻断）调整为 DEGRADABLE_IMPORTS（缺失
    只警告+补装指引，不改变退出码）——「装完即知」语义不变，仅严重度
    与运行时行为对齐。requirements.txt 声明不变。
    """
    install_src_path = os.path.join(SKILL_ROOT, "install.py")
    with open(install_src_path, encoding="utf-8") as f:
        install_src = f.read()
    assert '"xgboost": (' in install_src, "install.py DEGRADABLE_IMPORTS 须含 xgboost 体检项（P0-1 后归可降级清单）"
    assert '("xgboost", "xgboost")' not in install_src, "xgboost 不应回到 CORE_IMPORTS（缺失会误报为致命）"

    req_path = os.path.join(SKILL_ROOT, "requirements.txt")
    with open(req_path, encoding="utf-8") as f:
        req = f.read()
    assert "xgboost>=" in req, "requirements.txt 须声明 xgboost"


# ---------------------------------------------------------------------------
# ④ CLI --export-model（模型下载出口）
# ---------------------------------------------------------------------------


def _run_cli(args, env_extra):
    env = dict(os.environ)
    env.update(env_extra)
    return subprocess.run(
        [sys.executable, os.path.join(SKILL_ROOT, "engine.py"), *args],
        capture_output=True,
        text=True,
        cwd=SKILL_ROOT,
        env=env,
        timeout=120,
    )


@pytest.mark.unit
@pytest.mark.skill_strategy_model_engine
def test_cli_export_model_copies_latest(tmp_path):
    """有 model_latest.pkl → 复制到 dest，输出 JSON 含 exported/source/dest。"""
    import json as _json

    work = tmp_path / "ws"
    model_dir = work / "models"
    model_dir.mkdir(parents=True)
    payload = b"PK-MODEL-PROBE"
    (model_dir / "model_latest.pkl").write_bytes(payload)

    dest = tmp_path / "out" / "my_model.pkl"
    r = _run_cli(["--export-model", str(dest)], {"QUANT_WORK_DIR": str(work)})
    assert r.returncode == 0, r.stderr
    assert dest.read_bytes() == payload
    out = _json.loads(r.stdout)
    assert out["exported"] is True
    assert out["dest"] == str(dest.resolve()) or out["dest"] == str(dest)
    assert out["size_bytes"] == len(payload)


@pytest.mark.unit
@pytest.mark.skill_strategy_model_engine
def test_cli_export_model_fails_loud_when_absent(tmp_path):
    """无模型产物 → 退出码 1 + stderr 明确指引（fail-loud，不静默）。"""
    work = tmp_path / "ws_empty"
    work.mkdir()
    r = _run_cli(["--export-model", str(tmp_path / "x.pkl")], {"QUANT_WORK_DIR": str(work)})
    assert r.returncode == 1
    assert "未找到已训练模型" in (r.stderr or "")


# ---------------------------------------------------------------------------
# ⑤ README 模型表结构断言
# ---------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.skill_strategy_model_engine
def test_readme_model_table_contains_new_rows():
    with open(os.path.join(SKILL_ROOT, "README.md"), encoding="utf-8") as f:
        readme = f.read()
    assert "`MODEL_TYPE=xgboost`" in readme
    assert "`MODEL_TYPE=mlp`" in readme
    assert "--export-model" in readme
