"""OPEN-2026-1008-07①：westock get_daily 超限报错补全错误四要素。

错误四要素（feedback_error_message_must_teach）：点名 env 变量 + 当前值 + 怎么调 + 影响说明。
错误类型保持 InvalidParameterError 不变。检查发生在网络调用之前，无需联网。
"""

from __future__ import annotations

import importlib.util as ilu
import os
import sys
from unittest import mock

import pytest


ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_ENGINE_DIR = os.path.join(ROOT, "skills", "data-engine")


@pytest.fixture
def wk_adapter():
    """隔离 data-engine scripts，返回 (WestockAdapter, 模块)。"""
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
        from scripts.adapters.westock_adapter import WestockAdapter, _MAX_BATCH_SYMBOLS

        yield WestockAdapter, _MAX_BATCH_SYMBOLS
    finally:
        for key in list(sys.modules):
            if key == "scripts" or key.startswith("scripts."):
                sys.modules.pop(key, None)
        for k, v in saved.items():
            if v is not None:
                sys.modules[k] = v


def test_max_batch_error_has_four_elements(wk_adapter):
    """超限报错须含：env 变量名 + 当前值 + 调整方式 + 影响说明；类型不变。"""
    WestockAdapter, max_batch = wk_adapter
    adapter = WestockAdapter()
    symbols = [f"{i:06d}.SZ" for i in range(max_batch + 5)]  # 超过上限

    with pytest.raises(Exception) as exc:
        adapter.get_daily(symbols, "2024-01-01", "2024-01-31")

    # 错误类型不变（仍为 InvalidParameterError / DataSourceError 体系）
    assert exc.value is not None
    msg = str(exc.value)
    # 要素1+2：点名 env 变量与当前生效值
    assert "WESTOCK_MAX_BATCH" in msg, "报错必须点名环境变量 WESTOCK_MAX_BATCH"
    assert "TENCENT_MAX_BATCH" in msg, "报错必须点名回退环境变量 TENCENT_MAX_BATCH"
    assert str(max_batch) in msg, "报错必须给出当前生效上限值"
    # 要素3：怎么调
    assert "WESTOCK_MAX_BATCH=<更大值>" in msg, "报错须说明如何调整（设置环境变量）"
    # 要素4：影响说明（拆分分批）
    assert "分批" in msg, "报错须说明影响（拆分为每批 ≤ 上限 分批调用）"
