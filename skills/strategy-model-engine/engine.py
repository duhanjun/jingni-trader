"""
策略模型引擎主逻辑
负责数据准备、模型训练、超参优化、实验管理
"""

from __future__ import annotations

import os
import sys
import json
import logging
import warnings
from typing import Dict, Any, List, Optional, Tuple

# ⚠️ 追加不置顶（OPEN-2026-1010-01）：本目录含与主调度器同名的 engine.py，置顶
# insert(0) 会让本引擎加载后的一切裸 `import engine` 命中本文件并缓存进全局共享
# 槽位 sys.modules['engine']（主调度器侧全部拿到错误模块）。追加（append-if-absent）
# 下本目录内部模块名全仓唯一（或已由 sys.modules 命中），解析不受影响。
_ENGINE_DIR = os.path.dirname(os.path.abspath(__file__))
if _ENGINE_DIR not in sys.path:
    sys.path.append(_ENGINE_DIR)
# 显式把本技能的 scripts 包登记进 sys.modules（2026-10-11，OPEN-2026-1010-01 同族收口）：
# `from scripts.config import …` 的解析优先走 sys.modules 而非 sys.path。测试加载器
# 清空 scripts* 缓存后按文件路径加载本引擎时，若仅靠追加位 sys.path 解析，会命中
# 主调度器 scripts（无本技能常量）→ ImportError（LOT_SIZE 实测）。注册后解析与
# sys.path 顺序、槽位残留彻底解耦；与主调度器 execute_stage 的
# _register_subskill_scripts 同机制，只是内置到引擎自身。
import importlib.util as _ilu

_scripts_dir = os.path.join(_ENGINE_DIR, "scripts")
_scripts_spec = _ilu.spec_from_file_location(
    "scripts", os.path.join(_scripts_dir, "__init__.py"), submodule_search_locations=[_scripts_dir]
)
_scripts_pkg = _ilu.module_from_spec(_scripts_spec)
sys.modules["scripts"] = _scripts_pkg
_scripts_spec.loader.exec_module(_scripts_pkg)

import numpy as np
import pandas as pd
from datetime import datetime, timedelta

try:
    import lightgbm as lgb

    HAS_LGB = True
except ImportError:
    HAS_LGB = False

try:
    from catboost import CatBoostRegressor, CatBoostClassifier

    HAS_CATBOOST = True
except ImportError:
    HAS_CATBOOST = False

try:
    import xgboost as xgb

    HAS_XGB = True
except ImportError:
    HAS_XGB = False

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.neural_network import MLPClassifier, MLPRegressor

try:
    import optuna

    HAS_OPTUNA = True
except ImportError:
    HAS_OPTUNA = False

try:
    import mlflow

    # 确保 mlflow.store 属性在部分加载场景下被正确挂载：
    # pytest 测试（test_model_persistence）会 pop sys.modules 中的 mlflow 主模块及子模块，
    # 重导入 mlflow 主模块时，mlflow 的 __init__ 采用懒加载（仅在属性访问时挂载子模块），
    # 因此即便 mlflow.store 已在 sys.modules 中，重导入后的 mlflow 对象上也不会自动出现
    # .store 属性，导致 ModelEngine.__init__ 调 mlflow.set_experiment 时抛
    # AttributeError: module 'mlflow' has no attribute 'store'。
    # 修复：若 mlflow 主模块缺 .store 属性但 sys.modules 中已有 mlflow.store 子包，
    # 则显式将其挂回 mlflow 主模块，使属性访问可用（mlflow 3.x 部分加载竞态的兜底）。
    import importlib

    _mlflow_store_mod = importlib.import_module("mlflow.store")
    if not hasattr(mlflow, "store"):
        try:
            mlflow.store = _mlflow_store_mod
        except (AttributeError, TypeError):
            pass
    HAS_MLFLOW = True
except ImportError:
    HAS_MLFLOW = False

try:
    import joblib

    HAS_JOBLIB = True
except ImportError:
    HAS_JOBLIB = False

from scripts.config import (
    MODEL_TYPE,
    MODEL_DIR,
    MODEL_KEEP_N,
    OPTUNA_TRIALS,
    OPTUNA_TIMEOUT,
    PURGE_GAP_DAYS,
    FORWARD_PERIOD,
    LABEL_TYPE,
    MLFLOW_TRACKING_URI,
    MLFLOW_EXPERIMENT_NAME,
)

warnings.filterwarnings("ignore")
logger = logging.getLogger("strategy-model-engine")


def _prune_timestamped_models(model_dir: str, keep_n: int) -> None:
    """回收 ``model_<ts>.pkl``，仅保留最近 keep_n 个（F7，2026-08-31）。

    严格口径：
      · 只回收 ``model_`` 前缀 + ``.pkl`` 后缀的历史文件；
      · 固定名指针 ``model_latest.pkl`` **永不回收**——master 的
        EXPECTED_ARTIFACTS["MODEL"] 缓存键依赖它，误删即缓存永不命中回归；
      · keep_n <= 0 视为停机开关，直接不回收；
      · 扫描/删除失败只告警不抛出：清理属优化项，不得击穿训练主流程。

    免同步依据：B 树镜像 EXCLUDE_EXTS 已含 .pkl
    （core/tools/sync_shared_jingni_trader.py:83），回收不产生同步噪声。
    """
    try:
        keep_n = int(keep_n)
    except (TypeError, ValueError):
        logger.warning(f"MODEL_KEEP_N 取值非法（{keep_n!r}），跳过本次回收")
        return
    if keep_n <= 0:
        return

    try:
        candidates = [
            os.path.join(model_dir, name)
            for name in os.listdir(model_dir)
            if name.startswith("model_") and name.endswith(".pkl") and name != "model_latest.pkl"
        ]
    except OSError as e:
        logger.warning(f"扫描模型目录失败，跳过本次回收: {e}")
        return

    if len(candidates) <= keep_n:
        return

    try:
        candidates.sort(key=lambda p: os.path.getmtime(p), reverse=True)
    except OSError as e:
        logger.warning(f"读取模型文件时间失败，跳过本次回收: {e}")
        return

    for stale in candidates[keep_n:]:
        try:
            os.remove(stale)
            logger.info(f"F7 回收旧模型文件（保留最近 {keep_n} 个）: {stale}")
        except OSError as e:
            logger.warning(f"F7 回收旧模型文件失败，跳过: {stale} ({e})")


# ---------------------------------------------------------------------------
# 跨 skill 复用 factor-engine 的截面 IC 计算（统一口径，避免重复实现）
# ---------------------------------------------------------------------------
# factor-engine/scripts/optimizations/ic_vectorized.py 已实现向量化逐日截面
# IC（ic_series_pearson / ic_series_spearman），本引擎训练评估阶段的 IC 计算
# 改为复用之，消除与 factor-engine 的重复实现。
#
# 加载方式：以独立包名 fe_optimizations 加载 factor-engine 的 optimizations 包
# 及其 ic_vectorized 子模块，使模块内 `from . import resolve_backend` 相对导入
# 能正确解析（避免 spec_from_file_location 单文件加载导致的 "no known parent
# package" 错误）。加载失败时降级为全局 corr（与原实现一致）。
_FACTOR_IC_CACHE: Dict[str, Any] = {"func": None, "loaded": False}


def _load_factor_ic():
    """加载 factor-engine 的 ic_series_pearson（带缓存，失败返回 None）。"""
    if _FACTOR_IC_CACHE["loaded"]:
        return _FACTOR_IC_CACHE["func"]
    _FACTOR_IC_CACHE["loaded"] = True
    try:
        import importlib.util as _ilu
        import sys as _sys

        _fe_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        _opt_dir = os.path.join(_fe_root, "skills", "factor-engine", "scripts", "optimizations")
        _init_path = os.path.join(_opt_dir, "__init__.py")
        _ic_path = os.path.join(_opt_dir, "ic_vectorized.py")
        if not os.path.exists(_ic_path):
            logger.warning("factor-engine ic_vectorized.py 不存在，IC 降级全局 corr")
            return None

        # 以 fe_optimizations 包名加载，保证 ic_vectorized 内相对导入可解析
        _init_spec = _ilu.spec_from_file_location(
            "fe_optimizations",
            _init_path,
            submodule_search_locations=[_opt_dir],
        )
        _opt_pkg = _ilu.module_from_spec(_init_spec)
        _sys.modules["fe_optimizations"] = _opt_pkg
        _init_spec.loader.exec_module(_opt_pkg)

        _ic_spec = _ilu.spec_from_file_location("fe_optimizations.ic_vectorized", _ic_path)
        _ic_mod = _ilu.module_from_spec(_ic_spec)
        _sys.modules["fe_optimizations.ic_vectorized"] = _ic_mod
        _ic_spec.loader.exec_module(_ic_mod)

        _FACTOR_IC_CACHE["func"] = getattr(_ic_mod, "ic_series_pearson", None)
    except Exception as _e:  # pragma: no cover - 加载失败兜底
        logger.warning("加载 factor-engine ic_vectorized 失败，IC 降级全局 corr: %s", _e)
    return _FACTOR_IC_CACHE["func"]


# ---------------------------------------------------------------------------
# 跨 skill 复用 factor-engine 的时序泄漏检测（T9 独立复检，REQ-20260923-jt-oos R1）
# ---------------------------------------------------------------------------
# factor-engine/scripts/optimizations/lookahead_detector.py 已实现
# detect_train_test_leakage（训练/测试集日期重叠 / 间隔不足 / 时序颠倒检测），
# OOS 切分后独立复检其无前视泄漏（AC5）。该模块无相对导入依赖（仅 pandas/re），
# 故以独立模块名 fe_lookahead_detector 加载，失败则降级「跳过复检」（切分本身由
# 构造保证干净，复检属防御纵深，不阻断主流程）。
_LOOKAHEAD_DETECTOR = None  # 缓存：None=未加载 / False=加载失败 / module=已加载


def _load_lookahead_detector():
    """加载 factor-engine 的 detect_train_test_leakage（带缓存，失败返回 None）。"""
    global _LOOKAHEAD_DETECTOR
    if _LOOKAHEAD_DETECTOR is not None:
        return _LOOKAHEAD_DETECTOR if _LOOKAHEAD_DETECTOR else None
    try:
        import importlib.util as _ilu
        import sys as _sys

        _fe_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        _det_path = os.path.join(
            _fe_root, "skills", "factor-engine", "scripts", "optimizations", "lookahead_detector.py"
        )
        if not os.path.exists(_det_path):
            logger.warning("factor-engine lookahead_detector.py 不存在，跳过 OOS 泄漏复检")
            _LOOKAHEAD_DETECTOR = False
            return None
        _spec = _ilu.spec_from_file_location("fe_lookahead_detector", _det_path)
        _mod = _ilu.module_from_spec(_spec)
        _sys.modules["fe_lookahead_detector"] = _mod
        _spec.loader.exec_module(_mod)
        _LOOKAHEAD_DETECTOR = _mod
    except Exception as _e:  # pragma: no cover - 加载失败兜底
        logger.warning("加载 factor-engine lookahead_detector 失败，跳过 OOS 泄漏复检: %s", _e)
        _LOOKAHEAD_DETECTOR = False
    return _LOOKAHEAD_DETECTOR if _LOOKAHEAD_DETECTOR else None


def _resolve_oos_config(ctx) -> Dict[str, Any]:
    """读取并归一化 OOS 配置（REQ-20260923-jt-oos R1/R4）。

    配置载体统一为 ``ctx.metadata["OOS"]``，由 master.parse_intent 填充
    ``{enabled:bool, split_ratio:float|None, split_date:str|None}``（未显式配置的字段为
    ``None``，不再预填 0.8），环境变量可覆盖默认值。
    本函数做健壮性兜底：ctx.metadata 缺失/类型异常时仍回落到默认开启 OOS，
    避免脏数据导致意外全期路径。

    归一规则：
      - ``enabled`` 强制 bool；
      - ``split_ratio`` 非数 / 越界（<=0 或 >=1）回落 0.8；
      - ``split_date`` 原样透传（字符串或 None）。

    显式性标记（AC3 修复，REQ-20260923-jt-oos）：
      - ``ratio_explicit`` / ``date_explicit``：该字段是否被**用户显式配置**——
        metadata 提供非 None 值，或环境变量显式设置，任一即算显式；
      - parse_intent 的默认填充（split_ratio=None / split_date=None）**不算**显式；
      - run() 的互斥判定以这两个标记为准，而非归一化后的值——
        旧判据 ``split_ratio is not None`` 在归一化后恒真（默认 0.8），
        导致「仅设 OOS_SPLIT_DATE」在 run() 层不可达（by_date 分支成死代码）。
    """
    cfg = getattr(ctx, "metadata", None)
    if not isinstance(cfg, dict):
        cfg = {}
    raw = cfg.get("OOS")
    if not isinstance(raw, dict):
        raw = {}
    out: Dict[str, Any] = {
        "enabled": True,
        "split_ratio": 0.8,
        "split_date": None,
        "ratio_explicit": False,
        "date_explicit": False,
    }
    if "enabled" in raw:
        out["enabled"] = bool(raw["enabled"])
    if "split_ratio" in raw:
        try:
            out["split_ratio"] = float(raw["split_ratio"])
        except (TypeError, ValueError):
            pass
    if "split_date" in raw:
        out["split_date"] = raw["split_date"]
    # 环境变量覆盖层（与 master.parse_intent 一致：仅 env 显式设置时覆盖）
    _env_ratio = os.environ.get("OOS_SPLIT_RATIO")
    if _env_ratio is not None:
        try:
            out["split_ratio"] = float(_env_ratio)
        except (TypeError, ValueError):
            pass
    _env_date = os.environ.get("OOS_SPLIT_DATE")
    if _env_date is not None:
        out["split_date"] = _env_date
    _env_enabled = os.environ.get("OOS_ENABLED")
    if _env_enabled is not None:
        out["enabled"] = _env_enabled.lower() not in ("0", "false", "no", "off")
    # 最终归一（防脏数据触发意外全期）
    out["enabled"] = bool(out["enabled"])
    if (
        out["split_ratio"] is None
        or not isinstance(out["split_ratio"], (int, float))
        or out["split_ratio"] <= 0
        or out["split_ratio"] >= 1
    ):
        out["split_ratio"] = 0.8
    # 用户显式性标记（AC3 互斥判据依据）：metadata 非 None 值或 env 显式设置 ⇒ 显式。
    # 注意 ratio 判「值非 None」而非「键存在」——parse_intent 未显式配置时写入 None。
    # 2026-10-11（OPEN-2026-0923-04① 文案对齐）：env 设了**非法值**（非数 / 越界）
    # 不算显式——与 parse_intent「非法视为未显式配置」语义对齐；否则互斥判定会报
    # 「RATIO 与 DATE 互斥」而非「RATIO 非法回落默认」，误导排障（fail-loud 不变）。
    _env_ratio_val = os.environ.get("OOS_SPLIT_RATIO")
    _env_ratio_ok = False
    if _env_ratio_val is not None:
        try:
            _env_ratio_num = float(_env_ratio_val)
            _env_ratio_ok = 0 < _env_ratio_num < 1
        except (TypeError, ValueError):
            _env_ratio_ok = False
    out["ratio_explicit"] = (raw.get("split_ratio") is not None) or _env_ratio_ok
    out["date_explicit"] = (raw.get("split_date") is not None) or (os.environ.get("OOS_SPLIT_DATE") is not None)
    return out


def _filter_sparse_features(
    factor_df: pd.DataFrame,
    feature_cols: List[str],
    max_missing_ratio: float,
) -> Tuple[List[str], List[str]]:
    """过滤全 NaN 列 + 剔除缺失率超阈值的稀疏特征列（BUG-5，2026-10-14 用户反馈）。

    只滤全 NaN 不足：准全 NaN 稀疏列（实测 wq_101_96 NaN 99.9%、
    turnover_5d/size/lncap ~99.5%）会在 prepare_data 的
    ``dropna(subset=feature_cols + [y_col])`` 行级取交集中把样本清零
    （0 样本 → sklearn 报 Input data must be 2 dimensional and non empty）。
    阈值默认 0.6（报告实测 216→209 特征后 1624 样本正常训练），可经
    环境变量 MODEL_MAX_MISSING_RATIO 覆盖；设为 >=1.0 关闭稀疏过滤
    （仅保留全 NaN 过滤）。财报类季度稀疏列的前向填充策略另行裁定，本函数不实施。

    Returns
    -------
    (filtered_cols, sparse_removed)：filtered 为过滤后特征列（保持原顺序），
    sparse_removed 仅含因缺失率超阈值被剔除的列（全 NaN 过滤不重复计入）。
    """
    cols = [c for c in feature_cols if not factor_df[c].isna().all()]
    sparse_removed: List[str] = []
    if cols and 0.0 <= max_missing_ratio < 1.0:
        miss_ratio = factor_df[cols].isna().mean()
        sparse_removed = sorted(miss_ratio[miss_ratio > max_missing_ratio].index.tolist())
        if sparse_removed:
            _sparse_set = set(sparse_removed)
            cols = [c for c in cols if c not in _sparse_set]
    return cols, sparse_removed


class _NullContext:
    """MLflow 不可用时的空上下文管理器"""

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class ModelEngine:
    """策略模型引擎"""

    def __init__(self):
        if HAS_MLFLOW:
            mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
            mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)

    def prepare_data(
        self,
        factor_df: pd.DataFrame,
        price_df: pd.DataFrame,
        feature_cols: List[str],
        label_col: str = "forward_return",
    ) -> Tuple[pd.DataFrame, pd.Series, pd.Series, pd.Series]:
        """准备训练数据

        返回 ``(X, y, dates, codes)``：X/y/dates/codes 四者**位置对齐**
        （均经 ``reset_index(drop=True)``）。codes 供 OOS 模式按位置取出测试行的
        (code, date) 以构造仅含 OOS 行的 predictions.parquet（REQ-20260923-jt-oos R1）。
        """
        logger.info("准备训练数据...")

        price_df = price_df.sort_values(["code", "date"])
        price_df["forward_return"] = price_df.groupby("code")["close"].transform(
            lambda x: x.shift(-FORWARD_PERIOD) / x - 1
        )

        data = factor_df[["code", "date"] + feature_cols].merge(
            price_df[["code", "date", "forward_return"]], on=["code", "date"], how="inner"
        )

        if LABEL_TYPE == "classification":
            threshold = data.groupby("date")["forward_return"].transform("median")
            data["label"] = (data["forward_return"] > threshold).astype(int)
            y_col = "label"
        else:
            y_col = "forward_return"

        data = data.dropna(subset=feature_cols + [y_col])

        # P1 修复（用户反馈问题5）：dropna 后 data 行索引不再连续。
        # 若下游把「索引标签」当 .iloc「位置」使用（CV 切分即如此），会越界或错选样本。
        # 统一 reset_index(drop=True)，使标签索引 ≡ 位置索引，与 purged_group_ts_split 的
        # dates[dates.isin(...).index] → X.iloc[...] 契约一致。保留下方 F-2 钳制作崩溃兜底。
        X = data[feature_cols].reset_index(drop=True)
        y = data[y_col].reset_index(drop=True)
        dates = data["date"].reset_index(drop=True)

        logger.info(f"数据准备完成: {len(X)} 样本, {len(feature_cols)} 特征")
        codes = data["code"].reset_index(drop=True)
        return X, y, dates, codes

    def purged_group_ts_split(self, dates: pd.Series, n_splits: int = 5) -> List[Tuple[np.ndarray, np.ndarray]]:
        """Purged Group Time Series Split"""
        unique_dates = sorted(dates.unique())
        n_dates = len(unique_dates)

        splits = []
        test_size = n_dates // (n_splits + 1)

        for i in range(n_splits):
            train_end_idx = n_dates - (n_splits - i) * test_size
            val_start_idx = train_end_idx + 1
            val_end_idx = min(val_start_idx + test_size, n_dates)

            if val_start_idx >= n_dates:
                break

            train_dates = unique_dates[:train_end_idx]
            val_dates = unique_dates[val_start_idx:val_end_idx]

            if PURGE_GAP_DAYS > 0:
                purge_date = unique_dates[train_end_idx] - timedelta(days=PURGE_GAP_DAYS)
                train_dates = [d for d in train_dates if d <= purge_date]

            train_idx = dates[dates.isin(train_dates)].index.values
            val_idx = dates[dates.isin(val_dates)].index.values

            # F-2 防御：确保切分索引在 [0, len(dates)) 合法范围，避免下游 iloc 越界
            train_idx = np.asarray(train_idx)
            val_idx = np.asarray(val_idx)
            n_dates_total = len(dates)
            train_idx = train_idx[(train_idx >= 0) & (train_idx < n_dates_total)]
            val_idx = val_idx[(val_idx >= 0) & (val_idx < n_dates_total)]

            if len(train_idx) > 0 and len(val_idx) > 0:
                splits.append((train_idx, val_idx))

        logger.info(f"生成 {len(splits)} 个交叉验证分割")
        return splits

    def oos_holdout_split(self, dates: pd.Series, ratio: float = 0.8) -> Tuple[np.ndarray, np.ndarray] | None:
        """单折 holdout 切分（REQ-20260923-jt-oos R1）：按唯一日期排序，前 ratio 训练、后 (1-ratio) 作 OOS 测试。

        复用 ``purged_group_ts_split`` 的 purge 计算块语义：``PURGE_GAP_DAYS>0`` 时
        剔除训练侧位于「首个测试日 - gap」之后（含）的日期，保证训练/测试时序不相邻。
        纯化：本方法只做时间切分，**不改变** ``train``/回测的任何指标计算口径。

        返回 ``(train_idx, test_idx)``（dates 中的位置索引，与 X 位置索引对齐）；
        任一侧为空（唯一日期<2 或 cutoff 落在边界）返回 ``None``，作为 AC6 降级信号。
        """
        unique_dates = sorted(dates.unique())
        n_dates = len(unique_dates)
        if n_dates < 2:
            return None
        cutoff = int(round(n_dates * ratio))
        # 保证训练、测试两侧都至少含 1 个唯一日期
        if cutoff < 1 or cutoff >= n_dates:
            return None
        train_dates = unique_dates[:cutoff]
        test_dates_list = unique_dates[cutoff:]
        if PURGE_GAP_DAYS > 0:
            # 复用 purged_group_ts_split 的 purge 块语义：首个测试日之前 gap 天的训练样本被剔除
            purge_date = unique_dates[cutoff] - timedelta(days=PURGE_GAP_DAYS)
            train_dates = [d for d in train_dates if d <= purge_date]
        train_idx = np.asarray(dates[dates.isin(train_dates)].index.values)
        test_idx = np.asarray(dates[dates.isin(test_dates_list)].index.values)
        # F-2 防御：裁剪到合法位置范围，避免下游 iloc 越界
        n = len(dates)
        train_idx = train_idx[(train_idx >= 0) & (train_idx < n)]
        test_idx = test_idx[(test_idx >= 0) & (test_idx < n)]
        if len(train_idx) == 0 or len(test_idx) == 0:
            return None
        return (train_idx, test_idx)

    def oos_holdout_split_by_date(self, dates: pd.Series, split_date: Any) -> Tuple[np.ndarray, np.ndarray] | None:
        """显式日期 holdout 切分（REQ-20260923-jt-oos R1）：split_date（含）之前训练，之后作 OOS 测试。

        ``split_date`` 支持 ``"YYYY-MM-DD"`` 字符串或 ``pd.Timestamp``/``datetime``，统一转
        ``pd.Timestamp`` 比对。显式切点由用户掌控边界，**不做** auto-purge（与
        ``oos_holdout_split`` 的 ratio 变体区分）。任一侧为空返回 ``None``（AC6 信号）。
        """
        split_ts = pd.Timestamp(split_date) if not isinstance(split_date, (pd.Timestamp, datetime)) else split_date
        unique_dates = sorted(dates.unique())
        train_dates = [d for d in unique_dates if d <= split_ts]
        test_dates_list = [d for d in unique_dates if d > split_ts]
        if not train_dates or not test_dates_list:
            return None
        train_idx = np.asarray(dates[dates.isin(train_dates)].index.values)
        test_idx = np.asarray(dates[dates.isin(test_dates_list)].index.values)
        n = len(dates)
        train_idx = train_idx[(train_idx >= 0) & (train_idx < n)]
        test_idx = test_idx[(test_idx >= 0) & (test_idx < n)]
        if len(train_idx) == 0 or len(test_idx) == 0:
            return None
        return (train_idx, test_idx)

    def _compute_ic(
        self,
        pred_series: pd.Series,
        y_series: pd.Series,
        dates_series: pd.Series | None = None,
    ) -> float:
        """计算模型预测 IC（信息系数），统一复用 factor-engine 截面 IC。

        语义（重要）：
        - 若传入真实截面日期 ``dates_series``（与 pred_series 同索引对齐），
          则按日期分组计算逐日截面 Pearson IC，取均值作为标量 IC。这是量化
          标准 IC 口径（避免跨时序混算），比全局 corr 更正确。
        - 若未传入 dates_series（如 run() 无 test_dates 的默认路径），则降级
          为全样本全局 Pearson 相关，与原实现 ``pred_series.corr(y_series)``
          数值一致，保证既有输出语义不变。
        - factor-engine 模块不可用时同样降级全局 corr。
        """
        if dates_series is not None and len(dates_series) == len(pred_series):
            try:
                ic_func = _load_factor_ic()
                if ic_func is not None:
                    ic_series = ic_func(pred_series, y_series, dates=dates_series, min_obs=1)
                    if ic_series is not None and len(ic_series) > 0:
                        return float(ic_series.mean())
            except Exception as _e:  # pragma: no cover - 计算兜底
                logger.warning("截面 IC 计算失败，降级全局 corr: %s", _e)

        # 降级：全局 Pearson 相关（与原实现一致）
        return float(pred_series.corr(y_series))

    def create_model(self, trial: optuna.Trial | None = None) -> Any:
        """根据配置创建模型

        首选 ML 库（lightgbm/catboost）未安装时自动降级到 sklearn 的
        random_forest（不抛错），保证 MODEL 阶段在缺依赖环境下稳定运行。
        """
        model_type = MODEL_TYPE
        if model_type == "lightgbm" and not HAS_LGB:
            logger.warning("LightGBM 未安装，自动降级为 random_forest")
            model_type = "random_forest"
        elif model_type == "catboost" and not HAS_CATBOOST:
            logger.warning("CatBoost 未安装，自动降级为 random_forest")
            model_type = "random_forest"
        elif model_type == "xgboost" and not HAS_XGB:
            # REQ-2026-1014 三筛批次（2026-10-14）：xgboost 入库，缺失降级口径
            # 与 lightgbm/catboost 同构（fail-soft，不阻断 MODEL 阶段）。
            logger.warning("XGBoost 未安装，自动降级为 random_forest")
            model_type = "random_forest"

        if model_type == "xgboost":
            if trial is not None and HAS_OPTUNA:
                params = {
                    "n_estimators": trial.suggest_int("n_estimators", 50, 500),
                    "max_depth": trial.suggest_int("max_depth", 3, 15),
                    "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
                    "subsample": trial.suggest_float("subsample", 0.5, 1.0),
                    "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
                    "random_state": 42,
                    "n_jobs": -1,
                    "verbosity": 0,
                }
            else:
                params = {"random_state": 42, "n_jobs": -1, "verbosity": 0}
            if LABEL_TYPE == "classification":
                return xgb.XGBClassifier(**params)
            return xgb.XGBRegressor(**params)

        if model_type == "mlp":
            # REQ-2026-1014 三筛批次（2026-10-14）：MLP 入库——sklearn 自带，
            # 零新依赖；early_stopping 防过拟合， adam 默认优化器。
            if trial is not None and HAS_OPTUNA:
                params = {
                    "hidden_layer_sizes": tuple(trial.suggest_int(f"units_l{i}", 32, 256) for i in range(2)),
                    "alpha": trial.suggest_float("alpha", 1e-5, 1e-1, log=True),
                    "learning_rate_init": trial.suggest_float("learning_rate_init", 1e-4, 1e-2, log=True),
                    "max_iter": 500,
                    "early_stopping": True,
                    "random_state": 42,
                }
            else:
                params = {
                    "hidden_layer_sizes": (128, 64),
                    "max_iter": 500,
                    "early_stopping": True,
                    "random_state": 42,
                }
            if LABEL_TYPE == "classification":
                return MLPClassifier(**params)
            return MLPRegressor(**params)

        if model_type == "lightgbm":
            if trial is not None and HAS_OPTUNA:
                params = {
                    "n_estimators": trial.suggest_int("n_estimators", 50, 500),
                    "max_depth": trial.suggest_int("max_depth", 3, 15),
                    "num_leaves": trial.suggest_int("num_leaves", 20, 300),
                    "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
                    "subsample": trial.suggest_float("subsample", 0.5, 1.0),
                    "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
                    "random_state": 42,
                    "n_jobs": -1,
                    "verbosity": -1,
                }
            else:
                params = {"random_state": 42, "n_jobs": -1, "verbosity": -1}

            if LABEL_TYPE == "classification":
                return lgb.LGBMClassifier(**params)
            else:
                return lgb.LGBMRegressor(**params)

        elif model_type == "catboost":
            if trial is not None and HAS_OPTUNA:
                params = {
                    "iterations": trial.suggest_int("iterations", 50, 500),
                    "depth": trial.suggest_int("depth", 3, 12),
                    "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
                    "random_seed": 42,
                    "verbose": False,
                }
            else:
                params = {"random_seed": 42, "verbose": False}

            if LABEL_TYPE == "classification":
                return CatBoostClassifier(**params)
            else:
                return CatBoostRegressor(**params)

        elif model_type == "logistic_regression":
            if LABEL_TYPE != "classification":
                raise ValueError("logistic_regression 仅支持分类任务，请设置 LABEL_TYPE=classification")
            if trial is not None and HAS_OPTUNA:
                params = {
                    "C": trial.suggest_float("C", 0.01, 10.0, log=True),
                    "penalty": trial.suggest_categorical("penalty", ["l1", "l2"]),
                    "solver": "saga",
                    "max_iter": 1000,
                    "random_state": 42,
                }
            else:
                params = {"max_iter": 1000, "random_state": 42}
            return LogisticRegression(**params)

        elif model_type == "random_forest":
            if trial is not None and HAS_OPTUNA:
                params = {
                    "n_estimators": trial.suggest_int("n_estimators", 50, 500),
                    "max_depth": trial.suggest_int("max_depth", 3, 20),
                    "min_samples_split": trial.suggest_int("min_samples_split", 2, 20),
                    "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
                    "random_state": 42,
                    "n_jobs": -1,
                }
            else:
                params = {"random_state": 42, "n_jobs": -1}
            if LABEL_TYPE == "classification":
                return RandomForestClassifier(**params)
            else:
                return RandomForestRegressor(**params)
        else:
            raise ValueError(f"不支持的模型类型: {MODEL_TYPE}")

    def optimize_hyperparams(
        self, X: pd.DataFrame, y: pd.Series, dates: pd.Series, n_trials: int = OPTUNA_TRIALS
    ) -> Dict[str, Any]:
        """使用 Optuna 进行超参数优化"""
        if not HAS_OPTUNA:
            logger.warning("Optuna 未安装，跳过超参数优化")
            return {}

        logger.info(f"开始超参数优化 (模型: {MODEL_TYPE}, trials: {n_trials})")

        splits = self.purged_group_ts_split(dates, n_splits=3)
        if not splits:
            logger.warning("无法生成交叉验证分割，使用默认参数")
            return {}

        def objective(trial):
            model = self.create_model(trial)
            scores = []

            for train_idx, val_idx in splits:
                # F-2 边界保护：单股/短期窗口下 purged_group_ts_split 可能产出
                # 越界索引（dates 与 X 行数不一致 / 切分端点越界）→ 裁剪到合法范围，
                # 避免 IndexError 崩管线（FSM 转 DEGRADED）。数据不足时跳过该折。
                n = len(X)
                train_idx = np.asarray(train_idx)
                val_idx = np.asarray(val_idx)
                train_idx = train_idx[(train_idx >= 0) & (train_idx < n)]
                val_idx = val_idx[(val_idx >= 0) & (val_idx < n)]
                if len(train_idx) == 0 or len(val_idx) == 0:
                    logger.warning("交叉验证折数据不足（索引越界或窗口过短），跳过该折")
                    continue

                X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
                y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

                model.fit(X_train, y_train)

                if LABEL_TYPE == "classification":
                    score = model.score(X_val, y_val)
                else:
                    from sklearn.metrics import mean_squared_error

                    pred = model.predict(X_val)
                    score = -mean_squared_error(y_val, pred)

                scores.append(score)

            return np.mean(scores)

        study = optuna.create_study(
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=42),
            pruner=optuna.pruners.MedianPruner(n_startup_trials=10),
        )
        study.optimize(objective, n_trials=n_trials, timeout=OPTUNA_TIMEOUT)

        logger.info(f"超参数优化完成，最佳分数: {study.best_value}")
        return study.best_params

    def train(
        self, X: pd.DataFrame, y: pd.Series, best_params: Dict[str, Any] = None, test_dates: pd.Series = None
    ) -> Tuple[Any, Dict[str, float], np.ndarray | None, str | None]:
        """训练模型并评估

        返回: (model, metrics, predictions, model_path)
        model_path 为模型文件落盘路径（joblib 不可用时为 None）
        """
        logger.info("训练最终模型...")

        # 整个训练+评估+记录流程包裹在单个 MLflow run 上下文中
        mlflow_ctx = mlflow.start_run() if HAS_MLFLOW else _NullContext()

        with mlflow_ctx:
            if HAS_MLFLOW:
                mlflow.log_params(
                    {
                        "model_type": MODEL_TYPE,
                        "label_type": LABEL_TYPE,
                        "forward_period": FORWARD_PERIOD,
                        "features": ", ".join(X.columns.tolist()),
                    }
                )
                if best_params:
                    mlflow.log_params(best_params)

            model = self.create_model()
            if best_params:
                model.set_params(**best_params)

            if test_dates is not None and len(test_dates) > 0:
                train_mask = ~X.index.isin(test_dates.index)
                X_train = X.loc[train_mask]
                y_train = y.loc[train_mask]
                X_test = X.loc[~train_mask]
                y_test = y.loc[~train_mask]
            else:
                X_train, y_train = X, y
                X_test, y_test = None, None

            model.fit(X_train, y_train)

            metrics = {}
            predictions = None

            if X_test is not None:
                predictions = model.predict(X_test)

                if LABEL_TYPE == "classification":
                    from sklearn.metrics import accuracy_score, f1_score

                    metrics["accuracy"] = accuracy_score(y_test, predictions)
                    metrics["f1"] = f1_score(y_test, predictions, average="weighted")
                else:
                    from sklearn.metrics import mean_squared_error, r2_score

                    metrics["mse"] = mean_squared_error(y_test, predictions)
                    metrics["rmse"] = np.sqrt(metrics["mse"])
                    metrics["r2"] = r2_score(y_test, predictions)

                pred_series = pd.Series(predictions, index=X_test.index)
                y_test_aligned = y_test.loc[X_test.index]
                # 截面 IC 需要真实日期；test_dates（测试行索引）按 X_test 对齐。
                # test_dates 为 None（run() 默认路径）或仅含测试行时，reindex 后
                # 与 X_test.index 同序；若无真实日期则降级全局 corr（语义不变）。
                ic_dates = None
                if test_dates is not None:
                    try:
                        ic_dates = test_dates.reindex(X_test.index)
                        if ic_dates.isna().all():
                            ic_dates = None
                    except Exception:
                        ic_dates = None
                metrics["ic"] = self._compute_ic(pred_series, y_test_aligned, ic_dates)
            else:
                if hasattr(model, "score"):
                    metrics["train_score"] = model.score(X_train, y_train)

            if HAS_MLFLOW:
                mlflow.log_metrics(metrics)

                if hasattr(model, "feature_importances_"):
                    importance_dict = dict(zip(X.columns, model.feature_importances_, strict=False))
                    mlflow.log_dict(importance_dict, "feature_importance.json")
                elif hasattr(model, "coef_"):
                    # REQ-2026-1014-B（2026-10-14）：LR 无 feature_importances_（只有
                    # coef_），原实现条件过滤后 LR 连 MLflow 都不落——特征重要性在
                    # 策略回测报告层不可达。回归取 coef_、二分类取 abs(coef_[0])。
                    import numpy as _np

                    _coefs = _np.asarray(model.coef_)
                    _coef_vec = _coefs.ravel() if _coefs.ndim == 1 else _np.abs(_coefs[0])
                    importance_dict = dict(zip(X.columns, [float(v) for v in _coef_vec], strict=False))
                    mlflow.log_dict(importance_dict, "feature_importance.json")

            # 模型落盘（单次保存）
            model_path = None
            os.makedirs(MODEL_DIR, exist_ok=True)
            model_path = os.path.join(MODEL_DIR, f"model_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pkl")
            if HAS_JOBLIB:
                joblib.dump(model, model_path)
            if HAS_MLFLOW and HAS_JOBLIB:
                mlflow.log_artifact(model_path)

            # F4（2026-08-31）：额外落一个固定名指针 model_latest.pkl。
            # master 的 EXPECTED_ARTIFACTS["MODEL"] 以固定名作为缓存键，而上面的
            # 时间戳名每轮都变 → 键永不命中。指针名恒定，缓存方可命中。
            # 时间戳文件保留不动（历史模型仍可溯源）；指针被覆盖时，指纹按
            # artifact_path 随任务参数重算，不影响跨任务重算语义。
            if HAS_JOBLIB:
                latest_path = os.path.join(MODEL_DIR, "model_latest.pkl")
                joblib.dump(model, latest_path)

            # F7（2026-08-31）：回收旧的 model_<ts>.pkl，只保留最近 MODEL_KEEP_N 个。
            # 只删时间戳文件，绝不碰 model_latest.pkl（MODEL 缓存键依赖它）。
            _prune_timestamped_models(MODEL_DIR, MODEL_KEEP_N)

        logger.info(f"模型训练完成，指标: {metrics}")
        return model, metrics, predictions, model_path


def run(ctx) -> Dict[str, Any]:
    """
    strategy-model-engine 的 run 函数

    参数:
        ctx: Context 对象，需包含:
            - artifacts['DATA']: 清洗后数据路径
            - artifacts['FACTOR']: 因子数据路径

    返回:
        {
            "success": bool,
            "artifact_path": str,
            "predictions_path": str,
            "metadata": {...},
            "error": str
        }
    """
    try:
        os.makedirs(MODEL_DIR, exist_ok=True)

        factor_path = ctx.get_artifact("FACTOR")
        if not factor_path or not os.path.exists(factor_path):
            return {
                "success": False,
                "artifact_path": "",
                "metadata": {},
                "error": "因子产物不存在，请先运行 a-share-factor-engine",
            }

        existing = ctx.get_artifact("MODEL")
        if existing and os.path.exists(existing):
            return {"success": True, "artifact_path": existing, "metadata": {"source": "cache"}, "error": ""}

        engine = ModelEngine()

        factor_df = pd.read_parquet(factor_path)

        data_path = ctx.get_artifact("DATA")
        if not data_path or not os.path.exists(data_path):
            return {"success": False, "artifact_path": "", "metadata": {}, "error": "行情数据不存在"}

        price_df = pd.read_parquet(data_path)

        feature_cols = [c for c in factor_df.columns if c not in ["code", "date", "industry", "alpha_score"]]
        if "alpha_score" in factor_df.columns:
            feature_cols.append("alpha_score")
        # 过滤掉全NaN的列 + 缺失率超阈值的稀疏列（BUG-5，详见 _filter_sparse_features）
        try:
            _max_missing = float(os.environ.get("MODEL_MAX_MISSING_RATIO", "0.6"))
        except (TypeError, ValueError):
            logger.warning("MODEL_MAX_MISSING_RATIO 非法（非数值），回退默认 0.6")
            _max_missing = 0.6
        _n_before_sparse = len(feature_cols)
        feature_cols, _sparse_removed = _filter_sparse_features(factor_df, feature_cols, _max_missing)
        if _sparse_removed:
            logger.warning(
                "剔除缺失率 > %.0f%% 的稀疏特征列 %d 个: %s",
                _max_missing * 100,
                len(_sparse_removed),
                _sparse_removed,
            )
            logger.info(
                "特征筛选: %d -> %d 个（全 NaN + 缺失率 > %.0f%%）",
                _n_before_sparse,
                len(feature_cols),
                _max_missing * 100,
            )

        # ── M4: 因子→策略闭环 ──
        # 可选开关 QUANT_USE_ALPHALENS_VALID=1：仅使用 alphalens verdict 为 ACCEPT/REVIEW 的因子
        # 并输出 strategy_factors.json（策略因子清单 + alphalens 有效性），供回测报告交叉引用。
        _alphalens_valid = os.environ.get("QUANT_USE_ALPHALENS_VALID", "0") == "1"
        _factor_verdict: Dict[str, str] = {}
        if _alphalens_valid:
            _work = os.environ.get("QUANT_WORK_DIR", "./workspace")
            _tid = getattr(ctx, "task_id", "") or "default"
            _a_dir = os.path.join(_work, "reports", "alphalens", _tid)
            _m = os.path.join(_a_dir, "metrics.json")
            if os.path.exists(_m):
                try:
                    with open(_m, encoding="utf-8") as _f:
                        _mm = json.load(_f)
                    _factor_verdict = {
                        x.get("factor"): x.get("suggested_verdict", "REVIEW") for x in _mm if isinstance(x, dict)
                    }
                except Exception as _e:
                    logger.warning("读取 alphalens verdict 失败: %s", _e)
            else:
                # 兼容旧的按因子拆分的 *_metrics.json
                import glob as _glob

                for _mf in sorted(_glob.glob(os.path.join(_a_dir, "*_metrics.json"))):
                    try:
                        with open(_mf, encoding="utf-8") as _f:
                            _d = json.load(_f)
                        if isinstance(_d, dict) and _d.get("factor"):
                            _factor_verdict[_d["factor"]] = _d.get("suggested_verdict", "REVIEW")
                    except Exception:
                        pass
            _keep = [f for f in feature_cols if _factor_verdict.get(f, "REVIEW") != "REJECT"]
            if _keep != feature_cols:
                logger.info("M4: 按 alphalens verdict 过滤因子 %d -> %d", len(feature_cols), len(_keep))
                feature_cols = _keep

        # 写出策略因子清单（供回测报告"因子清单"章节交叉引用）
        _strategy_factors = {
            "factors": [{"name": f, "verdict": _factor_verdict.get(f, "NA")} for f in feature_cols],
            "alphalens_filter": _alphalens_valid,
            "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }
        try:
            _sf_path = os.path.join(MODEL_DIR, "strategy_factors.json")
            with open(_sf_path, "w", encoding="utf-8") as _f:
                json.dump(_strategy_factors, _f, ensure_ascii=False, indent=2)
            logger.info("M4: 策略因子清单已生成: %s (%d 个因子)", _sf_path, len(feature_cols))
        except Exception as _e:
            logger.warning("M4: strategy_factors.json 写出失败: %s", _e)
            _sf_path = ""

        X, y, dates, codes = engine.prepare_data(factor_df, price_df, feature_cols)

        # ── OOS 时间切分（REQ-20260923-jt-oos R1）──
        # 默认 OOS 开启：计算 test_dates（OOS 窗口行索引）传入 train()，仅对 OOS 窗口预测；
        # 互斥校验失败（AC3）/ 数据不足（AC6）⇒ fail-loud（success=False + 明确 error），
        # 绝不静默降级到全期（本仓 fail-open 静默降级为红线教训）。
        oos_cfg = _resolve_oos_config(ctx)
        oos_test_dates = None  # pd.Series：索引=测试行位置，值=日期（供 train() 做 test_mask + 截面 IC）
        scope = "full"
        oos_config_out = dict(oos_cfg)
        test_date_range = None

        if oos_cfg["enabled"]:
            # AC3 互斥校验（REQ-20260923-jt-oos）：RATIO 与 DATE **均被用户显式配置** ⇒ 明确报错，
            # 不默许后者覆盖。判据基于显式性标记而非归一化后的值——旧判据
            # ``split_ratio is not None`` 在归一化后恒真（默认 0.8），导致「仅设
            # OOS_SPLIT_DATE」在 run() 层不可达（by_date 分支成死代码）。
            if oos_cfg["ratio_explicit"] and oos_cfg["date_explicit"]:
                return {
                    "success": False,
                    "artifact_path": "",
                    "metadata": {"scope": "full"},
                    "error": "OOS_SPLIT_RATIO 与 OOS_SPLIT_DATE 互斥，请仅配置其一（不要同时设置比例与显式日期）",
                }
            # 计算单折 holdout 切分：显式日期优先，否则按比例
            if oos_cfg["split_date"] is not None:
                split_result = engine.oos_holdout_split_by_date(dates, oos_cfg["split_date"])
            else:
                split_result = engine.oos_holdout_split(dates, oos_cfg["split_ratio"])
            # AC6 fail-loud：数据不足（唯一日期<2 或任一侧空）⇒ 不标 scope=oos，明确 error
            if split_result is None:
                return {
                    "success": False,
                    "artifact_path": "",
                    "metadata": {"scope": "full"},
                    "error": (
                        "OOS 模式数据不足（唯一日期<2 或训练/测试任一侧为空），无法生成样本外切分。"
                        "OOS 为默认口径、宁可失败不静默回退全期；如确认要全期口径请设 OOS_ENABLED=0 重跑"
                        "（结果将标注 scope=full），或扩大数据窗口/检查因子面板的日期覆盖"
                    ),
                }
            train_idx, test_idx = split_result
            # 构造 test_dates Series：索引对齐 X 位置（prepare_data 已 reset_index(drop=True)），
            # 值取日期；train() 据此做 train_mask 并算 OOS 截面 IC（复用既有逻辑，不另写）。
            oos_test_dates = pd.Series(dates.iloc[test_idx].values, index=test_idx)
            # T9 独立复检（AC5）：detect_train_test_leakage 校验 train/test 时序无重叠/颠倒
            _detector = _load_lookahead_detector()
            if _detector is not None:
                _leak_report = _detector.detect_train_test_leakage(
                    dates.iloc[train_idx], dates.iloc[test_idx], PURGE_GAP_DAYS
                )
                if _leak_report is not None and _leak_report.has_error:
                    _leak_desc = _leak_report.issues[0].description if _leak_report.issues else "LEAKAGE"
                    return {
                        "success": False,
                        "artifact_path": "",
                        "metadata": {"scope": "full"},
                        "error": f"OOS 切分检测到训练/测试日期泄漏: {_leak_desc}",
                    }
            else:
                logger.warning("OOS 泄漏复检跳过（factor-engine lookahead_detector 不可用）；切分由构造保证时序不重叠")
            scope = "oos"
            _test_min = dates.iloc[test_idx].min()
            _test_max = dates.iloc[test_idx].max()
            test_date_range = [str(_test_min)[:10], str(_test_max)[:10]]

        best_params = engine.optimize_hyperparams(X, y, dates)

        # train() 内部完成模型落盘，run() 不再重复保存；OOS 模式下传入 test_dates 仅对 OOS 窗口预测
        model, metrics, predictions, model_path = engine.train(X, y, best_params, oos_test_dates)

        if predictions is not None:
            if oos_test_dates is not None:
                # OOS 模式：predictions 仅对应 OOS 测试行（X_test 位置）。用 prepare_data 返回的
                # 位置对齐 codes/dates 构造**仅含 OOS 行**的 predictions.parquet（design §1.2 ⑤），
                # 供 backtest-engine 按 (code, date) 消费，杜绝「全期预测当 OOS」的静默混算。
                _test_codes = codes.iloc[list(oos_test_dates.index)].reset_index(drop=True)
                signal_df = pd.DataFrame(
                    {
                        "code": _test_codes.values,
                        "date": np.asarray(oos_test_dates.values),
                        "pred": predictions,
                    }
                )
            else:
                # 理论不可达（predictions 非空仅发生于传入 test_dates 的 OOS 路径）；兜底保留全量对齐。
                signal_df = factor_df[["code", "date"]].copy()
                signal_df["pred"] = predictions
            signal_path = os.path.join(MODEL_DIR, "predictions.parquet")
            signal_df.to_parquet(signal_path, index=False)
        else:
            signal_path = ""

        return {
            "success": True,
            "artifact_path": model_path or "",
            "predictions_path": signal_path,
            "metadata": {
                "model_type": MODEL_TYPE,
                "metrics": metrics,
                "feature_cols": feature_cols,
                "strategy_factors_path": _sf_path,  # M4
                # R1（REQ-20260923-jt-oos）：OOS 口径溯源字段，供 backtest/reports 消费
                "scope": scope,
                "oos_config": oos_config_out,
                "test_date_range": test_date_range,
            },
            "error": "",
        }

    except Exception as e:
        logger.exception("模型引擎执行失败")
        return {"success": False, "artifact_path": "", "metadata": {}, "error": str(e)}


if __name__ == "__main__":
    # R5：调试入口的工作目录解析，改用与生产链路同一的单一事实源
    # （scripts/atomic_io.resolve_work_dir）。原实现硬编码 "./workspace"，
    # 与 QUANT_WORK_DIR 脱钩——虽仅影响调试路径（非生产），但会让
    # 「本地调试正常、生产异常」这类问题难以复现。
    def _wdj(subdir: str, filename: str) -> str:

        from scripts.atomic_io import load_atomic_io

        return os.path.join(load_atomic_io().resolve_under_work_dir(subdir), filename)

    import sys

    if len(sys.argv) > 1:
        with open(sys.argv[1], encoding="utf-8") as f:
            ctx_dict = json.load(f)
        from scripts.context import Context

        ctx = Context.from_dict(ctx_dict)
    else:
        from scripts.context import Context

        ctx = Context(task_id="test_model", stock_pool=[], start_date="2024-01-01", end_date="2024-12-31")
        ctx.update_artifact("DATA", _wdj("data", "cleaned_data.parquet"))
        ctx.update_artifact("FACTOR", _wdj("factors", "factor_data.parquet"))

    result = run(ctx)
    print(json.dumps(result, indent=2, ensure_ascii=False, default=str))
