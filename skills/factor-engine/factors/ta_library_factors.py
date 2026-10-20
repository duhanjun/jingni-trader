"""
TA 技术指标库因子模块（REQ-2026-1014 第二阶段 · 因子库 P1 扩容，2026-10-14）

把 scripts/adapters/talib_calculator.py 已注册的 89 个 TA 因子（含 ma_5~ma_250
均线窗口展开、MACD/STOCH/AROON 多输出、HT 周期类等）接入生产调度。

历史状态：TALIB_FUNCTION_REGISTRY 与 TalibCalculator 早已实现并被
test_talib_calculator.py 覆盖，但 engine.run() 只按 FACTOR_CATEGORIES 调度
factors/*.py 模块，calculator 从未被消费——「已注册不接线」的死代码（与
OPEN-2026-0827-05 同形态）。本模块是该库的接线层。

接线形态（factors_config.py 新增类别 "ta_library"，requires="price_data"）：
    engine.run() → mod.compute(price_data, ctx) → 本模块

命名纪律：TA 库因子统一加 ``ta_`` 前缀（ta_macd / ta_rsi / ta_stoch_k / ...），
与硬编码 12 因子（macd/rsi_14）、Alpha158 47 因子（macd_signal/rsi_6~24）等
既有同名因子隔离，防合并撞列与来源不可辨。

后端选择：FACTOR_BACKEND=talib → TalibCalculator（本机实测 0.6.4 可用）；
=pandas_ta → PandasTaCalculator；后端导入失败 → 返回空 DataFrame（类别级跳过，
非必需不阻断），与既有类别失败语义一致。
"""

from __future__ import annotations

import importlib
import importlib.util as _ilu
import logging
import os
import sys

import pandas as pd

logger = logging.getLogger("ta_library_factors")

# ta_ 前缀：与硬编码/Alpha158/alpha101 等来源的同名指标隔离
PREFIX = "ta_"

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_SCRIPTS_DIR = os.path.normpath(os.path.join(_THIS_DIR, "..", "scripts"))


def _ensure_scripts_package():
    """把 factor-engine/scripts 注册为 sys.modules['scripts']（槽位无效时重注册）。

    engine.run 调度时段该槽位已由 engine.py 注册为 factor-engine/scripts；
    测试独立加载本模块时槽位可能缺失、或被**别的 scripts 包**（如主调度器）
    占据而缺 adapters 子包——两种情况都无法解析 scripts.adapters.*。
    判据：import scripts.adapters 探测；失败则按 engine.py 同款机制重注册
    （带 submodule_search_locations），并同步清掉 scripts.* 残留键。
    """
    try:
        importlib.import_module("scripts.adapters")
        return  # 现有槽位可解析 adapters，不动
    except ImportError:
        pass
    for k in list(sys.modules):
        if k == "scripts" or k.startswith("scripts."):
            sys.modules.pop(k, None)
    init_py = os.path.join(_SCRIPTS_DIR, "__init__.py")
    if not os.path.exists(init_py):
        return
    spec = _ilu.spec_from_file_location("scripts", init_py, submodule_search_locations=[_SCRIPTS_DIR])
    pkg = _ilu.module_from_spec(spec)
    sys.modules["scripts"] = pkg
    spec.loader.exec_module(pkg)


def _select_calculator():
    """按 FACTOR_BACKEND 选择计算器；不可用返回 None（类别跳过）。"""
    _ensure_scripts_package()
    backend = os.environ.get("FACTOR_BACKEND", "pandas_ta")
    try:
        if backend == "talib":
            from scripts.adapters.talib_calculator import TalibCalculator

            calc = TalibCalculator()
            return calc, calc.get_available_factors()
        else:
            from scripts.adapters.pandas_ta_calculator import PandasTaCalculator

            calc = PandasTaCalculator()
            names = calc.get_available_factors() if hasattr(calc, "get_available_factors") else []
            return calc, names
    except ImportError as e:
        logger.warning("TA 计算后端不可用（FACTOR_BACKEND=%s），跳过 ta_library 类别: %s", backend, e)
        return None, []


def compute(price_data: pd.DataFrame, ctx=None) -> pd.DataFrame:
    """
    计算 TA 技术指标库因子（ta_ 前缀，全量注册面批量计算）。

    参数:
        price_data: OHLCV 日线数据（code, date, open/high/low/close/volume 列）
        ctx: Context（未使用；保留统一调度签名）

    返回:
        DataFrame：code, date + ta_<name> 因子列。后端不可用/数据为空时返回空表。
    """
    if price_data is None or price_data.empty:
        return pd.DataFrame()
    if not {"code", "date", "open", "high", "low", "close", "volume"}.issubset(price_data.columns):
        logger.warning("price_data 缺少 OHLCV 基础列，跳过 ta_library 类别")
        return pd.DataFrame()

    calc, factor_names = _select_calculator()
    if calc is None or not factor_names:
        return pd.DataFrame()

    try:
        raw = calc.calculate(price_data, list(factor_names))
    except Exception as e:  # noqa: BLE001  类别级失败不阻断其他类别
        logger.warning("TA 库批量计算失败，跳过 ta_library 类别: %s", e)
        return pd.DataFrame()
    if raw is None or raw.empty:
        return pd.DataFrame()

    result = raw.rename(columns={c: f"{PREFIX}{c}" for c in raw.columns if c not in ("code", "date")})
    n_factor = len(result.columns) - 2
    logger.info("TA 库因子计算完成: %d 个因子（%s 行）", n_factor, len(result))
    return result
