"""OPEN-2026-1008-07②：baostock 重试冷却与熔断阈值 env 可配化。

- BAOSTOCK_RETRY_COOLDOWN_SEC（float，默认 90.0）：连接失败后冷却秒数
- BAOSTOCK_MAX_RETRIES（int，默认 5）：连续失败进入熔断的阈值
- __init__ 读取 env 并 log 实际生效参数

回归钉承重：env 覆盖后 adapter 实际生效值随之变化；若把 env 读取删掉（恒默认 90/5），
env 覆盖测试将转红。
"""

from __future__ import annotations

import importlib.util as ilu
import logging
import os
import sys
from unittest import mock

import pytest


ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_ENGINE_DIR = os.path.join(ROOT, "skills", "data-engine")


@pytest.fixture
def bs_adapter():
    """隔离 data-engine scripts，返回 (BaostockAdapter, 模块)。"""
    saved = {k: sys.modules.get(k) for k in list(sys.modules) if k == "scripts" or k.startswith("scripts.")}
    for key in list(sys.modules):
        if key == "scripts" or key.startswith("scripts."):
            sys.modules.pop(key, None)

    scripts_dir = os.path.join(DATA_ENGINE_DIR, "scripts")
    spec = ilu.spec_from_file_location(
        "scripts", os.path.join(scripts_dir, "__init__.py"), submodule_search_locations=[scripts_dir]
    )
    pkg = ilu.module_from_spec(spec)
    sys.modules["scripts"] = pkg
    spec.loader.exec_module(pkg)

    for _m in ("tushare", "baostock", "akshare", "xtquant", "talib", "pandas_ta"):
        if _m not in sys.modules:
            sys.modules[_m] = mock.MagicMock()

    try:
        from scripts.adapters.baostock_adapter import BaostockAdapter

        yield BaostockAdapter
    finally:
        for key in list(sys.modules):
            if key == "scripts" or key.startswith("scripts."):
                sys.modules.pop(key, None)
        for k, v in saved.items():
            if v is not None:
                sys.modules[k] = v


def test_default_retry_params(bs_adapter):
    adapter = bs_adapter()
    assert adapter._retry_cooldown_sec == 90.0, "默认冷却 90s"
    assert adapter._max_retries == 5, "默认熔断阈值 5"
    assert adapter._cb.max_retries == 5, "熔断器阈值须与 max_retries 一致"


def test_env_override_effective(bs_adapter, monkeypatch):
    monkeypatch.setenv("BAOSTOCK_RETRY_COOLDOWN_SEC", "30.0")
    monkeypatch.setenv("BAOSTOCK_MAX_RETRIES", "7")
    adapter = bs_adapter()
    assert adapter._retry_cooldown_sec == 30.0, "env 覆盖冷却须生效"
    assert adapter._max_retries == 7, "env 覆盖熔断阈值须生效"
    assert adapter._cb.max_retries == 7, "熔断器须使用 env 覆盖后的阈值"


def test_env_override_int_parsing(bs_adapter, monkeypatch):
    monkeypatch.setenv("BAOSTOCK_MAX_RETRIES", "12")
    adapter = bs_adapter()
    assert adapter._max_retries == 12
    assert isinstance(adapter._max_retries, int)


def test_init_logs_effective_params(bs_adapter, caplog, monkeypatch):
    monkeypatch.setenv("BAOSTOCK_RETRY_COOLDOWN_SEC", "45.0")
    monkeypatch.setenv("BAOSTOCK_MAX_RETRIES", "9")
    with caplog.at_level(logging.INFO, logger="BaostockAdapter"):
        adapter = bs_adapter()
    assert any("retry_cooldown_sec" in r.message for r in caplog.records), "init 须 log 生效冷却参数"
    assert any("45.0" in r.message for r in caplog.records), "init 日志须包含生效值"
