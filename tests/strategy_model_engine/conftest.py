"""strategy_model_engine 子树的局部 pytest 配置（OPEN-2026-1008-16）。

本文件存在的理由（勿删，勿"顺手简化"）
------------------------------------
``skills/strategy-model-engine/engine.py`` 的 ``ModelEngine.__init__`` 无条件调用
``mlflow.set_tracking_uri()`` + ``mlflow.set_experiment()``；而
``skills/strategy-model-engine/scripts/config.py`` 的默认 tracking URI 是
``sqlite:///{MODEL_DIR}/mlflow.db``，``MODEL_DIR`` 又随 ``QUANT_WORK_DIR`` /
``QUANT_MODEL_DIR`` 变化。本子树 4 个测试文件里几乎每条用例都执行
``monkeypatch.setenv("QUANT_MODEL_DIR", tmp_path)`` —— 于是**每条用例都新建一个
SQLite 库并重跑一次 alembic 全量迁移**。

实测（Turing，2026-10-09）：
- 全新 sqlite URI 首次初始化 60~76s（在并发负载的本机上），同一 URI 复用 0.00~0.38s；
- cProfile：单条用例 49.2s 中 ``ModelEngine.__init__`` 占 34.3s，其内部
  ``mlflow.store.db.utils._upgrade_db`` 加载 125 个 alembic 迁移文件占 30.3s；
- 每条会话还在 ``tmp/`` 下落一个 872448 B 的 mlflow.db（可被 .gitignore 覆盖）。

对策（本文件做的唯一一件事）
----------------------------
``config.py`` 的写法是 ``os.environ.get("MLFLOW_TRACKING_URI", <默认>)`` ——
**支持环境变量覆盖**。故此处在会话级把该变量钉到一个会话级 sqlite 文件，
使全会话只付一次「建库 + 迁移」成本，之后每次构造回落毫秒级。

刻意**不做**的事（都已实测过理由，勿"顺手优化"）：
- 不改 ``engine.py``：构造期惰性化有独立生产收益，但属产品代码决策，另案排期；
- 不换成 ``file://`` store：mlflow 3.15.1 已默认禁用 file store（需
  ``MLFLOW_ALLOW_FILE_STORE=true`` 才能开），且与生产（sqlite）口径相反；
- 不用 ``sys.modules["mlflow"] = None`` 逼 ``HAS_MLFLOW=False``：那会让
  ``test_mlflow_experiment_named_from_config`` 掉进 else 分支，丢掉
  「实验名须来自配置」这条断言 —— 等于拿覆盖换时间。

覆盖影响：**零**。本子树没有任何用例被排除出默认集，也不改任何被测语义。
"""

import os
import shutil
import tempfile

import pytest


@pytest.fixture(scope="session", autouse=True)
def _pin_mlflow_tracking_uri():
    """把 MLFLOW_TRACKING_URI 钉到会话级 sqlite 文件（消除逐用例重建库的成本）。

    为什么必须 session 级：被测代码把 tracking URI 当**模块级常量**在导入期快照
    （``config.py``），而各用例会在调用 ``_load_strategy_engine_module()`` 时重新导入
    该模块。只有让环境变量在整个会话期间稳定：

    - 每个用例的 ``QUANT_MODEL_DIR`` 仍然各自独立（未被本 fixture 触碰）；
    - 但所有重新导入都读到同一个 tracking URI → 只跑一次 alembic 迁移。

    临时目录位置：落在与仓库同盘符的 ``<盘符>/tmp`` 下（与 ``tests/conftest.py`` 的
    ``_isolate_quant_work_dir_session`` 同口径），避免引擎内部对仓库与工作目录做
    ``os.path.relpath`` 时跨盘符抛 ValueError。

    清理：会话结束后删除该临时目录（既有行为是把 mlflow.db 永久留在 ``tmp/`` 里，
    本 fixture 顺手改为回收，避免每个会话积累一份 852 KB 的库文件）。
    """
    repo_drive = os.path.splitdrive(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))[0] or "D:"
    backup_parent = os.path.join(repo_drive, os.sep, "tmp")
    os.makedirs(backup_parent, exist_ok=True)
    session_dir = tempfile.mkdtemp(prefix="jt_mlflow_session_", dir=backup_parent)
    db_path = os.path.join(session_dir, "mlflow.db").replace("\\", "/")

    prev = os.environ.get("MLFLOW_TRACKING_URI")
    os.environ["MLFLOW_TRACKING_URI"] = f"sqlite:///{db_path}"
    try:
        yield db_path
    finally:
        if prev is None:
            os.environ.pop("MLFLOW_TRACKING_URI", None)
        else:
            os.environ["MLFLOW_TRACKING_URI"] = prev
        shutil.rmtree(session_dir, ignore_errors=True)
