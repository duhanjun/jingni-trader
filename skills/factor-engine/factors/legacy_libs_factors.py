"""
存量因子库统一接线模块（REQ-2026-1014 第二阶段 · 因子库 P1 扩容，2026-10-14）

把三套「已实现但从未接入生产调度」的存量因子库接入 engine.run()：

| 前缀   | 来源                                                    | 条数 | 说明 |
|--------|---------------------------------------------------------|------|------|
| a158_  | factors/alphafactors.py::Alpha158FactorEngine            | 47   | Qlib Alpha158 风格（README 已声明的「Alpha158 扩展库」） |
| alib_  | scripts/optimizations/alpha158_lib.py::AlphaRegistry     | 44   | 标准化 Alpha 表达式库（含 PIT delay 标记） |
| v2_    | scripts/optimizations/factor_registry_v2.py::build_default_registry | 8 | 注册表 v2 默认集（依赖拓扑排序实现） |

历史状态：三套库各有实现与局部测试，但 engine.run() 的 FACTOR_CATEGORIES 调度
从未引用它们（「注册不接线」死代码，与 OPEN-2026-0827-05 同形态）；本模块是
统一接线层——经 factors_config 的 ``legacy_libs`` 类别调度。

命名纪律：三套库与硬编码 12 因子大量同名（ret_5d/reversal_5d/volatility_20d/
volume_ratio/rsi 等**同名不同实现**），统一加来源前缀（a158_/alib_/v2_）隔离，
防合并撞列与来源不可辨；硬编码 12 因子保持裸名（生产存量，下游模型特征名
依赖它们，不动）。

类别枚举统一：三套库各自私有 category 枚举经 FACTOR_CATEGORY_ENUM 映射说明见
factors_config.py（接线本身不改变库内元数据——枚举统一是消费侧口径，非回写）。

已知的库内局限（如实声明，不在本层掩盖）：
- alib_（44 套）的 volume_ratio_{n} 依赖 ``vol`` 列——jt 数据列名是 ``volume``，
  本层传入时注入 ``vol`` 别名列（最小侵入，不改库本体）。
- v2_（8 套）的 turnover_20d 在无 turnover_rate 列时返回全 NaN（库内已有处理）。
"""

from __future__ import annotations

import importlib
import importlib.util as _ilu
import logging
import os
import sys

import pandas as pd

logger = logging.getLogger("legacy_libs_factors")

PREFIX_A158 = "a158_"
PREFIX_ALIB = "alib_"
PREFIX_V2 = "v2_"

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_SCRIPTS_DIR = os.path.normpath(os.path.join(_THIS_DIR, "..", "scripts"))
_OPTIMIZATIONS_DIR = os.path.join(_SCRIPTS_DIR, "optimizations")


def _load_by_path(mod_name: str, path: str):
    """按文件路径加载模块（scripts 包槽位未被注册时的回退）。"""
    spec = _ilu.spec_from_file_location(mod_name, path)
    mod = _ilu.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _import_alpha158_engine():
    """加载 Alpha158FactorEngine（factors/ 同包内，engine.run 调度时包已可解析）。"""
    from factors.alphafactors import Alpha158FactorEngine

    return Alpha158FactorEngine()


def _import_alib_engine():
    """加载 alpha158_lib 的 AlphaEngine（scripts 包槽位缺失时按路径回退）。"""
    try:
        from scripts.optimizations.alpha158_lib import AlphaEngine

        return AlphaEngine()
    except ImportError:
        mod = _load_by_path("alpha158_lib", os.path.join(_OPTIMIZATIONS_DIR, "alpha158_lib.py"))
        return mod.AlphaEngine()


def _import_v2_registry():
    """加载 factor_registry_v2 的默认注册表（scripts 包槽位缺失时按路径回退）。"""
    try:
        from scripts.optimizations.factor_registry_v2 import build_default_registry

        return build_default_registry()
    except ImportError:
        mod = _load_by_path("factor_registry_v2", os.path.join(_OPTIMIZATIONS_DIR, "factor_registry_v2.py"))
        return mod.build_default_registry()


def _prefix_cols(df: pd.DataFrame, prefix: str) -> pd.DataFrame:
    keep = [c for c in ("code", "date") if c in df.columns]
    factor_cols = [c for c in df.columns if c not in keep]
    return df[keep + factor_cols].rename(columns={c: f"{prefix}{c}" for c in factor_cols})


def compute(price_data: pd.DataFrame, ctx=None) -> pd.DataFrame:
    """
    计算三套存量库因子（a158_ 47 条 + alib_ 44 条 + v2_ 8 条 = 99 列）。

    参数:
        price_data: OHLCV 日线（code, date, open/high/low/close/volume，
                    可选 amount/turnover_rate/lncap）
        ctx: 未使用（统一调度签名）

    返回:
        DataFrame：code, date + 前缀化因子列。单库失败不阻断其余两库（各自
        WARNING 后跳过）；三库全失败返回空 DataFrame。
    """
    if price_data is None or price_data.empty:
        return pd.DataFrame()
    if not {"code", "date", "close"}.issubset(price_data.columns):
        logger.warning("price_data 缺少 code/date/close 基础列，跳过 legacy_libs 类别")
        return pd.DataFrame()

    frames: list[pd.DataFrame] = []
    failures: list[str] = []

    # ── a158_：Alpha158FactorEngine 47 因子 ──
    try:
        engine = _import_alpha158_engine()
        raw = engine.compute(price_data.copy())
        if raw is not None and len(raw.columns) > 2:
            frames.append(_prefix_cols(raw, PREFIX_A158))
            logger.info("a158_ 因子计算完成: %d 列", len(raw.columns) - 2)
    except Exception as e:  # noqa: BLE001
        failures.append(f"a158: {type(e).__name__}: {e}"[:150])
        logger.warning("Alpha158FactorEngine 计算失败，跳过: %s", e)

    # ── alib_：alpha158_lib 44 因子（注入 vol 别名）──
    try:
        engine = _import_alib_engine()
        data = price_data.copy()
        if "vol" not in data.columns and "volume" in data.columns:
            data["vol"] = data["volume"]
        raw = engine.compute(data)
        if raw is not None and len(raw.columns) > 2:
            frames.append(_prefix_cols(raw, PREFIX_ALIB))
            logger.info("alib_ 因子计算完成: %d 列", len(raw.columns) - 2)
    except Exception as e:  # noqa: BLE001
        failures.append(f"alib: {type(e).__name__}: {e}"[:150])
        logger.warning("alpha158_lib AlphaEngine 计算失败，跳过: %s", e)

    # ── v2_：factor_registry_v2 默认 8 因子 ──
    try:
        registry = _import_v2_registry()
        raw = registry.compute(price_data.copy())
        reg_names = [m.name for m in registry.list_factors()]
        keep = [c for c in ("code", "date") if c in raw.columns]
        factor_cols = [c for c in reg_names if c in raw.columns]
        if factor_cols:
            frames.append(_prefix_cols(raw[keep + factor_cols], PREFIX_V2))
            logger.info("v2_ 因子计算完成: %d 列", len(factor_cols))
    except Exception as e:  # noqa: BLE001
        failures.append(f"v2: {type(e).__name__}: {e}"[:150])
        logger.warning("factor_registry_v2 计算失败，跳过: %s", e)

    if not frames:
        logger.warning("三套存量库全部失败: %s", failures)
        return pd.DataFrame()

    # 按 code/date 合并（与 engine.run 的合并口径一致）
    result = frames[0]
    for extra in frames[1:]:
        merge_on = [c for c in ("code", "date") if c in extra.columns]
        result = result.merge(extra, on=merge_on, how="outer")
    logger.info(
        "legacy_libs 合并完成: %d 因子列（失败库 %d/%d）",
        len(result.columns) - 2,
        len(failures),
        3,
    )
    return result
