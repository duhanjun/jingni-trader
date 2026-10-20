"""data-engine L2 单元测试：errors 异常体系。

来源：data-engine/scripts/errors.py。

覆盖：
- DataSourceError 异常类的属性传递（source/message/retriable/original）

注：原 tushare_error_classifier 相关测试已随 tushare 适配器物理移除而废弃
（见 REQ-2026-08-14-data-source-verification：私有化裁剪后仅 tencent+local 两通道）。
"""

from __future__ import annotations

import os
import sys
import importlib.util as ilu
from unittest import mock

import pytest


ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_ENGINE_DIR = os.path.join(ROOT, "skills", "data-engine")


def _load_module(rel_path: str, mod_name: str):
    """显式加载 data-engine/scripts 下的子模块为独立模块。

        data-engine/scripts/tushare_error_classifier.py 用了 `from .errors import ...`
        相对导入，所以必须以 scripts.errors / scripts.tushare_error_classifier 的
    形式加载，而不是裸文件加载。

        关键：已加载的模块直接复用，避免重复加载产生不同的类对象
        （否则 isinstance 检查会失败，因为两个 errors 模块会各自创建不同的类）。
    """
    # 计算模块在 scripts 包下的相对路径
    # rel_path 如 "scripts/tushare_error_classifier.py" → 模块名 scripts.tushare_error_classifier
    sub_path = rel_path.replace("scripts/", "").replace(".py", "")
    full_mod_name = f"scripts.{sub_path}"

    # 已加载过则直接返回，确保所有测试引用同一个模块对象
    if full_mod_name in sys.modules:
        return sys.modules[full_mod_name]

    # 确保 scripts 包已加载（仅首次加载时执行）
    scripts_dir = os.path.join(DATA_ENGINE_DIR, "scripts")
    init_py = os.path.join(scripts_dir, "__init__.py")
    if "scripts" not in sys.modules:
        if os.path.exists(init_py):
            spec = ilu.spec_from_file_location(
                "scripts",
                init_py,
                submodule_search_locations=[scripts_dir],
            )
            pkg = ilu.module_from_spec(spec)
            # 显式设置 __path__，确保相对导入能找到子模块
            pkg.__path__ = [scripts_dir]
            sys.modules["scripts"] = pkg
            spec.loader.exec_module(pkg)
        else:
            # 没有 __init__.py 也要能作为命名空间包工作
            import types

            pkg = types.ModuleType("scripts")
            pkg.__path__ = [scripts_dir]
            sys.modules["scripts"] = pkg

    # mock 重型依赖（仅在首次加载时注入）
    for _m in ("tushare", "baostock", "akshare", "xtquant"):
        if _m not in sys.modules:
            sys.modules[_m] = mock.MagicMock()

    # 对于依赖 .errors 的模块，预加载 errors.py 以确保相对导入可用
    if sub_path != "errors":
        errors_mod_name = "scripts.errors"
        if errors_mod_name not in sys.modules:
            errors_path = os.path.join(scripts_dir, "errors.py")
            if os.path.exists(errors_path):
                _load_module("scripts/errors.py", "")

    target_path = os.path.join(DATA_ENGINE_DIR, rel_path)
    spec = ilu.spec_from_file_location(
        full_mod_name,
        target_path,
        submodule_search_locations=None,  # 子模块不需要再 search
    )
    mod = ilu.module_from_spec(spec)
    sys.modules[full_mod_name] = mod
    # 关键：设置 __package__ 让相对导入 from .errors 能解析
    mod.__package__ = "scripts"
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.skill_data_engine
@pytest.mark.unit
class TestDataSourceErrorHierarchy:
    """验证 DataSourceError 异常类的属性传递。"""

    def test_data_source_error_attributes(self):
        errors_mod = _load_module("scripts/errors.py", "")

        original = ValueError("原始异常")
        err = errors_mod.DataSourceError("tencent", "test msg", retriable=False, original=original)
        assert err.source == "tencent"
        assert err.message == "test msg"
        assert err.retriable is False
        assert err.original is original

    def test_quota_exceeded_inherits_data_source_error(self):
        errors_mod = _load_module("scripts/errors.py", "")
        err = errors_mod.QuotaExceededError("tencent", "积分不足")
        assert isinstance(err, errors_mod.DataSourceError)
        # QuotaExceededError 默认 retriable=False（切换源，不重试同源）
        assert err.retriable is False

    def test_rate_limit_has_retry_after(self):
        errors_mod = _load_module("scripts/errors.py", "")
        err = errors_mod.RateLimitError("tencent", "限频", retry_after=3600)
        assert err.retry_after == 3600

    def test_invalid_parameter_not_retriable(self):
        errors_mod = _load_module("scripts/errors.py", "")
        err = errors_mod.InvalidParameterError("tencent", "参数错误")
        assert err.retriable is False

    def test_network_error_is_fallback_triggering(self):
        """tencent 网络失败应属 FALLBACK_TRIGGERING_ERRORS，交由引擎降级。"""
        errors_mod = _load_module("scripts/errors.py", "")
        from scripts.errors import FALLBACK_TRIGGERING_ERRORS

        err = errors_mod.NetworkError("tencent", "不可达")
        assert isinstance(err, FALLBACK_TRIGGERING_ERRORS)


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
