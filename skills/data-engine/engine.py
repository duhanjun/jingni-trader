"""
A股数据引擎主逻辑
负责调度适配器、数据清洗、本地存储

数据源架构（REQ-2026-08-14 实施最终版，共 11 个 backend）：
- 免费链 5 源（默认降级）：local → westock → baostock → akshare → websearch
  （local 本地缓存优先级高于 westock；见 config.DEFAULT_DATA_SOURCES）
- 按需调用组 6 源（注册可用、不进默认链）：tushare / gm / xtquant / tdxquant / wind / ifind
- neodata 不接入（离开 workbuddy 无法使用，取数路径不得出现）
- westock 为零鉴权直连腾讯公网行情（qt.gtimg.cn / web.ifzq.gtimg.cn）
- 降级条件见 config.DATA_FALLBACK_RULES；触发降级的异常类型集中在 errors.FALLBACK_TRIGGERING_ERRORS
"""

from __future__ import annotations

import os
import sys
import subprocess
import logging
import importlib
from datetime import date as _date
from typing import List, Dict, Any, Callable

# 注意：不要在这里 sys.path.insert，会破坏 from scripts.xxx 的包导入
# 由调用方负责正确设置 sys.path

# ★ P2（2026-10-19 杜哥反馈）：managed Python 偶发
#   「ImportError: DLL load failed ... 页面文件太小」（numpy/pandas 加载时，
#   沙箱虚拟内存峰值所致，瞬时性、重试即恢复）。import 失败无法在调用层兜
#   （模块加载期即崩），故在此对【一次】自动重试：等待+GC 释放峰值后再试；
#   其他 ImportError（真缺依赖）原样抛出。
try:
    import pandas as pd
    import numpy as np
except ImportError as _dll_e:  # pragma: no cover - 仅受控环境复现
    if "DLL load failed" not in str(_dll_e) and "页面文件太小" not in str(_dll_e):
        raise
    import gc as _gc
    import time as _time

    _gc.collect()
    _time.sleep(2.0)
    import pandas as pd
    import numpy as np

from scripts.config import (
    DATA_FORMAT,
    ADJUST_MODE,
    DEFAULT_DATA_SOURCES,
    SUPPORTED_BACKENDS,
    DATA_FALLBACK_RULES,
    FINANCIAL_DEMOTED_BACKENDS,
    ALLOW_SYNTHETIC_FALLBACK,
    AUTO_INSTALL_BACKENDS,
    BACKEND_PIP_PACKAGES,
    BACKEND_PIP_SPECS,
    INDEX_ALIASES,
    INDEX_CODES,
    notify_supported_backends,
)

# A4 判据（2026-08-29）：元数据/产物一致性校验。
# ⚠️ 必须在**模块顶层**导入，不可放到 run() 内部延迟导入。
# 原因：`sys.modules['scripts']` 是**全局共享槽位**，主调度器
# (`engine.py::_register_subskill_scripts`) 会为每个阶段把它指向该子技能的
# scripts 包。若在 run() 内部 `from scripts.artifact_integrity import ...`，
# 解析结果取决于**调用时刻**槽位指向谁——其它阶段/测试装置一旦改写过槽位，
# 就会 ImportError，而 run() 内若用 try/except 吞掉则静默跳过校验（形同虚设）。
# 顶层导入与本文件既有的 `from scripts.config import ...` 同时求值，
# 此时槽位必定指向 data-engine/scripts，导入稳定。
from scripts.artifact_integrity import (
    build_integrity_metadata,
    verify_daily_artifact,
)

# R2/R3 判据（2026-08-29）：合成数据溯源与来源同源校验。
# 同 A4，必须在**模块顶层**导入，不可放 run() 内延迟导入——
# `sys.modules['scripts']` 是全局共享槽位，延迟导入会取到错误的包。
from scripts.synthetic_provenance import (
    build_provenance_metadata,
    mark_synthetic,
    verify_source_consistency,
)

# P1-4（2026-10-15）：账本派生池（方案A 数据侧单一事实源）。
# 同 A4/R2/R3，必须在**模块顶层**导入——sys.modules['scripts'] 是全局共享
# 槽位，run() 内延迟导入会按调用时刻的槽位指向解析（实测取到 skill 根
# scripts 而非 data-engine/scripts → ModuleNotFoundError）。
from scripts.ledger_pool import extract_pool_from_ledger
from scripts.base.base_data_provider import BaseDataProvider
from scripts.data_types import DATA_TYPES
from scripts.errors import (
    DataSourceError,
    QuotaExceededError,
    RateLimitError,
    NetworkError,
    InvalidParameterError,
    BlacklistedError,
    DataNotFoundError,
    FALLBACK_TRIGGERING_ERRORS,
)


# 适配器注册表
# 注意：websearch 适配器需要 web_search_fn 注入，特殊处理
# REQ-2026-08-14 实施（Damon 最终拍板）：恢复 9 旧 adapter + 接入 westock，共 11 个 backend。
# 免费链 5 源：local/westock/baostock/akshare/websearch（默认链启用）；
# 按需调用组 6 源：tushare/gm/xtquant/tdxquant/wind/ifind（注册可用、不进默认链）。
# ⚠️ neodata 不接入（离开 workbuddy 无法使用）。
_ADAPTER_REGISTRY = {
    "westock": ("scripts.adapters.westock_adapter", "WestockAdapter", {}),
    "local": ("scripts.adapters.local_adapter", "LocalAdapter", {}),
    "tushare": ("scripts.adapters.tushare_adapter", "TushareAdapter", {}),
    "baostock": ("scripts.adapters.baostock_adapter", "BaostockAdapter", {}),
    "akshare": ("scripts.adapters.akshare_adapter", "AkshareAdapter", {}),
    "websearch": ("scripts.adapters.websearch_adapter", "WebSearchAdapter", {"web_search_fn": None}),
    "xtquant": ("scripts.adapters.xtquant_adapter", "XtQuantAdapter", {}),
    "gm": ("scripts.adapters.gm_adapter", "GmAdapter", {}),
    "tdxquant": ("scripts.adapters.tdxquant_adapter", "TdxQuantAdapter", {}),
    "wind": ("scripts.adapters.wind_adapter", "WindAdapter", {}),
    "ifind": ("scripts.adapters.ifind_adapter", "IfindAdapter", {}),
}


# 触发降级的异常类型集合（从 errors 导入并复述，方便在引擎内引用）
_TRIGGERING_ERRORS = FALLBACK_TRIGGERING_ERRORS


# ── 标准管线（engine.run）默认取数的补充数据类型 ──────────────
# ⚠️ 接线纪律（REQ-CITONG-RESUME 2026-09-02）：注册表里「已注册」不等于「已接线」——
#   本列表才是 engine.run 标准管线真正会去取的类型。Linus3 实测发现原列表只有
#   financial/capital_flow/dragon_tiger/shareholder 四项，导致 11 个已注册的 P0 叶子项
#   在标准管线里永远不会被取数（**只注册不接线 = 交付死代码**）。本轮把新增的 7 项
#   全部挂进列表，保证「注册即接线」，并由
#   tests/data_engine/test_westock_seven_types_wiring.py 把它落为可执行护栏。
#
#   已知遗留缺口（不在本轮范围，已作为 finding 上报）：剩余 11 个旧 P0 叶子项仍未接线，
#   原因是适配器方法签名与 engine 的传参口径不一致（例：westock
#   get_realtime_quote(symbol: str) 只收单标的，而 engine 统一传 symbols=[...]；
#   get_kline/get_dividend 等亦需逐个核对入参）。逐项打通属独立派单。
#
# 可用环境变量 DATA_ENGINE_SUPPLEMENTARY_TYPES 覆盖（逗号分隔），便于在不改代码的前提下
# 按客户场景裁剪取数面（如只保留 financial,capital_flow）。
DEFAULT_SUPPLEMENTARY_TYPES: List[str] = [
    "financial",
    "capital_flow",
    "dragon_tiger",
    "dragon_tiger_detail",  # ★ P2+ 任务 1（2026-10-19 用户反馈）：席位明细（与区间汇总两级互补）
    "shareholder",
    # ── REQ-CITONG-RESUME 新增 7 项（2026-09-02，全部经 westock 实测取数成功）──
    "market_breadth",  # P0：LittleStar S3 大盘画像（涨跌/涨跌停/两市成交额）
    "macro_yield_curve",  # P1：GY 宏观利率主线（国债收益率曲线）
    "macro_money_rate",  # P1：SHIBOR + 银行间回购
    "macro_event",  # P1：LPR / 财新 PMI / 期限利差（事件型 schema）
    "macro_economic",  # P2：GDP / CPI·PPI / PMI
    "fx_list",  # P2：外汇品种清单
    "fx_kline",  # P2：外汇 K 线
    # ── REQ-CITONG-RESUME 涨停池（2026-09-02，akshare 东财 zt_pool 五池实测取数成功）──
    # LittleStar 打板语境三要素：连板高度（连板数/涨停统计）+ 封单强度（封板资金/炸板次数/
    # 封成比）+ 板块归属（申万行业）；炸板率（炸板/(涨停+炸板)）同表可取。
    # 走 akshare：IC-031 默认免费链已内置该档位，零新依赖；westock/baostock 无此通道。
    "market_limit_up_pool",
    # ── REQ-2026-1014 数据域扩展 v1.1（2026-10-14）：D3 ETF/基金 + D4 行业概念 ──
    # 「注册≠接线」纪律：5 项新类型同步进默认补充面（接线护栏见
    # tests/data_engine/test_fund_domain_wiring.py）。缺一项即标准管线不取该数据。
    "fund_etf_list",
    "fund_etf_kline",
    "fund_etf_nav",
    "fund_open_nav",
    "industry_constituent",
]


def _year_of(date_str: str) -> int | None:
    """从 YYYY-MM-DD / YYYYMMDD 取出年份；非法或空返回 None（交由适配器取当年）。

    用于宏观序列类 data_type：westock mode=year 指标按**年份区间**（--start/--end YYYY）
    查询，故引擎只需把查询区间折算成年份边界。
    """
    s = (date_str or "").strip()
    if s.isdigit() and len(s) == 8:
        s = f"{s[:4]}-{s[4:6]}-{s[6:8]}"
    if len(s) < 4 or not s[:4].isdigit():
        return None
    return int(s[:4])


def _normalize_code(c) -> str:
    """将各种 code 格式统一为 6位数字.交易所 后缀格式。

    原 fetch_and_clean 内闭包（OPEN-2026-1008-10 提升为模块级，供
    部分返回检测与清洗链两处共用，消除重复实现漂移风险）。行为不变：
    SZ.002594 → 002594.SZ, 002594.SZ → 002594.SZ, sh600000 → 600000.SH
    """
    s = str(c).strip().upper()
    if "." in s:
        parts = s.split(".")
        if len(parts) == 2 and len(parts[0]) <= 3 and parts[0] in ("SH", "SZ", "BJ"):
            return f"{parts[1]}.{parts[0]}"
        return s
    # sh600000 → 600000.SH
    if s.startswith(("SH", "SZ", "BJ")) and len(s) > 4:
        return f"{s[2:]}.{s[:2]}"
    return s


# P0-1 字段级合并的「完备性」判据字段（2026-10-17）。
# 刻意不含 industry / name：它们是描述型元数据，当前没有任何单源能填满，
# 纳入判据会让每次财务取数都白跑整条降级链而换不来任何列。
_FINANCIAL_MERGE_TARGET_COLS = [
    "pe_ttm",
    "pb",
    "ps_ttm",
    "dv_ratio",
    "roe",
    "roa",
    "gross_margin",
    "net_margin",
    "revenue_growth",
    "profit_growth",
    "debt_ratio",
    "current_ratio",
    "quick_ratio",
    "ocf",
]


def _missing_financial_fields(
    frames: List[pd.DataFrame],
    fields: List[str] | None = None,
) -> List[str]:
    """返回累计结果里**仍然缺值**的约定字段，用于决定「是否继续往下一源补齐」。

    约定字段来自 _FINANCIAL_MERGE_TARGET_COLS；调用方传了 fields 时只管这个交集
    （估值场景只关心 pe/pb/ps/dv）。

    ⚠️ 为何是模块级纯函数而不是实例方法：既有测试会用 types.SimpleNamespace 冒充
    self 直接调用 DataEngine.fetch_by_type（见 test_report_period_fallback），
    只带 data_sources 等少数字段；依赖实例方法会在那里抛 AttributeError。
    """
    targets = list(_FINANCIAL_MERGE_TARGET_COLS)
    if fields:
        targets = [c for c in targets if c in fields]
    if not targets:
        return []
    merged = _coalesce_financial_frames(frames)
    if merged.empty:
        return list(targets)
    return [c for c in targets if c not in merged.columns or bool(merged[c].isna().any())]


def _financial_data_sources(data_sources: List[str]) -> List[str]:
    """财务取数专用降级链（P0-2，2026-10-17）：把 FINANCIAL_DEMOTED_BACKENDS 里的源挪到链尾。

    它对 9 项财务指标存在源码级缺口，排在 akshare 之前会抢占链位（取舍理由见
    config 处 ADR-2026-1017-01）。估值链路不套用本重排，仍按原 data_sources 顺序。
    """
    chain = list(data_sources)
    demoted = [b for b in chain if b in FINANCIAL_DEMOTED_BACKENDS]
    if not demoted:
        return chain
    return [b for b in chain if b not in FINANCIAL_DEMOTED_BACKENDS] + demoted


# ★ 链路可辨识性（2026-10-19 杜哥反馈分诊）：financial/dragon_tiger 的免费兜底
#   核心是 akshare（唯一能补全套财务指标与龙虎榜席位明细的免费源）。若链里没有
#   它（DATA_BACKENDS 配置遗漏 / 残留 DATA_BACKEND 单数变量改写链序），这些类型
#   大概率空手而归且用户无从判断该查什么——显式 WARNING 点名两个环境变量。
_AKSHARE_CRITICAL_TYPES = ("financial", "dragon_tiger")
_AKSHARE_WARNED_ONCE: set = set()


def _warn_akshare_missing_once(data_type: str, data_sources: List[str]) -> None:
    if "akshare" in data_sources or data_type not in _AKSHARE_CRITICAL_TYPES:
        return
    if data_type in _AKSHARE_WARNED_ONCE:
        return
    _AKSHARE_WARNED_ONCE.add(data_type)
    logger.warning(
        f"[链路提示] 当前数据源链不含 akshare（{data_type} 类型的免费兜底核心源："
        "唯一能补全套财务指标（ROE/毛利率/偿债等）与龙虎榜席位明细）。"
        "若出现数据缺失，请检查 DATA_BACKENDS 环境变量是否遗漏 akshare，"
        "或是否存在残留的 DATA_BACKEND（单数）变量改写了链序。"
    )


def _finance_cell_missing(value: Any) -> bool:
    """判定单个财务单元格是否为空（None / NaN / NaT / pd.NA）。

    非零标量以外的形态（list/dict 等）按「有值」处理，避免把非预期结构误判为
    缺失而让下游源的值被错误覆盖。
    """
    if value is None:
        return True
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def _coalesce_financial_frames(frames: List[pd.DataFrame]) -> pd.DataFrame:
    """把多个数据源返回的财务/估值帧按 code **字段级**合并。

    P0-1（2026-10-17）：旧降级链「首个非空源即 return」，于是某个源只要返回一行
    「只有估值、9 项财务指标全 None」的帧，链路就停在这一跳 —— 后面能补全指标的
    源永远到不了。本函数取「先到为准、后用补空」语义：同一 code 的每个字段保留
    **第一个非空值**，空缺由后续源的同名字段填补。

    归并键为何是 code 而不是 (code, report_date)：不同源对同一报告期的写法并不
    一致（20240930 / 2024-09-30 / 带横杠），按 report_date 归并会产生重复行，
    让下游 get_financial 的「一行一标的」契约失效。

    返回：列顺序为各帧列首次出现次序的并集，未取到值的单元格为 NaN。
    """
    usable = [f for f in frames if f is not None and not f.empty]
    if not usable:
        return pd.DataFrame()
    if len(usable) == 1:
        return usable[0].reset_index(drop=True)

    cols: List[str] = []
    for f in usable:
        for c in f.columns:
            if c not in cols:
                cols.append(c)

    order: List[str] = []
    by_code: Dict[str, Dict[str, Any]] = {}
    for f in usable:
        for rec in f.reindex(columns=cols).to_dict("records"):
            code = rec.get("code")
            key = "" if _finance_cell_missing(code) else str(code)
            bucket = by_code.get(key)
            if bucket is None:
                bucket = {}
                by_code[key] = bucket
                order.append(key)
            for c in cols:
                if not _finance_cell_missing(rec.get(c)) and _finance_cell_missing(bucket.get(c)):
                    bucket[c] = rec[c]

    merged = pd.DataFrame([by_code[k] for k in order], columns=cols)
    return merged.reset_index(drop=True)


def _load_adapter(backend: str, **extra_kwargs) -> BaseDataProvider:
    """动态加载指定数据源的适配器

    若适配器所需的第三方库未安装，且 AUTO_INSTALL_BACKENDS 开启，
    会先尝试 pip install 再加载；安装失败才判定该数据源不可用。
    """
    if backend not in _ADAPTER_REGISTRY:
        raise ValueError(f"不支持的数据源: {backend}。系统支持的数据源: {', '.join(SUPPORTED_BACKENDS)}")
    module_path, class_name, default_kwargs = _ADAPTER_REGISTRY[backend]
    # 合并默认参数和传入参数
    merged_kwargs = {**default_kwargs, **extra_kwargs}

    # 缺失依赖：先尝试自动安装，再决定是否可用
    if AUTO_INSTALL_BACKENDS and not _ensure_backend_installed(backend):
        raise DataSourceError(backend, f"数据源 {backend} 所需的依赖无法自动安装，已跳过该数据源")

    try:
        mod = importlib.import_module(module_path)
    except ImportError as e:
        raise DataSourceError(backend, f"导入适配器模块失败: {e}") from e
    cls = getattr(mod, class_name, None)
    if cls is None:
        raise DataSourceError(backend, f"适配器 {class_name} 不存在")
    return cls(**merged_kwargs)


# 已尝试过自动安装的数据源缓存，避免重复安装
_INSTALL_CACHE: Dict[str, bool] = {}


# 默认国内加速镜像（清华 TUNA）。使用 setdefault 注入 PIP_INDEX_URL，
# 保证用户在环境变量/命令行已指定的镜像不被覆盖。
_DEFAULT_PIP_INDEX_URL = "https://pypi.tuna.tsinghua.edu.cn/simple"


def _pip_install(pkg: str) -> bool:
    """通过当前解释器执行 pip install，返回是否成功。

    默认走国内加速镜像（清华 TUNA）；用户已设置 PIP_INDEX_URL 时尊重其配置。
    """
    # setdefault：仅当用户未显式指定镜像时才注入默认加速源
    os.environ.setdefault("PIP_INDEX_URL", _DEFAULT_PIP_INDEX_URL)
    try:
        logger.info(f"检测到依赖缺失，尝试自动安装: pip install {pkg}")
        proc = subprocess.run(
            [sys.executable, "-m", "pip", "install", pkg],
            capture_output=True,
            text=True,
            # 与 westock_adapter 同口径：Windows GBK locale 下默认解码会在
            # subprocess 的 reader 线程里抛 UnicodeDecodeError 且被吞掉，
            # 导致 proc.stdout/stderr 为空、失败原因无从诊断。显式 utf-8 + replace。
            encoding="utf-8",
            errors="replace",
            timeout=600,
        )
        if proc.returncode != 0:
            logger.warning(f"pip install {pkg} 失败 (returncode={proc.returncode}):\n{proc.stderr[-800:]}")
            return False
        logger.info(f"pip install {pkg} 成功")
        return True
    except Exception as e:
        logger.warning(f"pip install {pkg} 执行异常: {e}")
        return False


def _ensure_backend_installed(backend: str) -> bool:
    """确保某后端所需第三方库已安装；未安装则尝试自动 pip install。

    返回 True 表示依赖已就绪（可继续加载适配器），
    False 表示自动安装失败（该数据源应被跳过）。
    """
    if backend in _INSTALL_CACHE:
        return _INSTALL_CACHE[backend]

    pkgs = BACKEND_PIP_PACKAGES.get(backend, [])
    # 安装规格与导入名**分离**：pkgs 的条目会被 importlib.import_module() 直接用于
    # 「是否已安装」探测，塞进版本规格符（如 "akshare>=1.12,<2.0.0"）会让探测永远
    # 失败、进而把该后端误判为「安装失败」而跳过。故探测用 pkgs、安装用 specs。
    specs = BACKEND_PIP_SPECS.get(backend, pkgs)
    if not pkgs:
        # 无第三方依赖（如 websearch）
        _INSTALL_CACHE[backend] = True
        return True

    ready = True
    for idx, pkg in enumerate(pkgs):
        try:
            importlib.import_module(pkg)
            continue  # 已安装
        except Exception:
            pass
        # 未安装 -> 尝试安装（带版本规格，与 requirements.txt 同口径；
        # 否则自动安装会绕过声明的区间，装上不受控的大版本）
        spec = specs[idx] if idx < len(specs) else pkg
        if not _pip_install(spec):
            ready = False
            break
        # 安装后再次确认可导入（用**导入名**复检，不用规格符）
        try:
            importlib.import_module(pkg)
        except Exception:
            ready = False
            break

    _INSTALL_CACHE[backend] = ready
    if not ready:
        logger.warning(f"数据源 {backend} 依赖自动安装失败，将跳过该数据源")
    return ready


logger = logging.getLogger("data-engine")


# 大股票池告警阈值（2026-10-13 部署机实测：全 A 股 8995 只拉数不可行——
# westock 批量上限 20 只/批 + baostock 服务端限流，错误码 10004006）。
LARGE_POOL_WARN_THRESHOLD = 500
# westock 单批标的数上限（实测约束，用于估算批次数）
WESTOCK_BATCH_SIZE = 20


# 已通知标记（避免重复打印）
_NOTIFIED = False


class DataEngine:
    """A股数据引擎（v3：精准降级 + 模拟数据兜底）"""

    def __init__(
        self,
        provider: BaseDataProvider | None = None,
        data_sources: List[str] | None = None,
        web_search_fn: Callable[[str], str] | None = None,
    ):
        """
        参数:
            provider: 自定义适配器（覆盖整个降级链）
            data_sources: 数据源优先级链（默认取 config.DEFAULT_DATA_SOURCES）
                         默认: ["local", "westock"]（见 config.DEFAULT_DATA_SOURCES）
            web_search_fn: 注入给 websearch 适配器的搜索函数（仅历史遗留接口，
                          私有化裁剪版不再启用外网搜索）
        """
        global _NOTIFIED
        self.web_search_fn = web_search_fn
        self.data_sources = data_sources if data_sources is not None else list(DEFAULT_DATA_SOURCES)

        # 校验 data_sources 中所有项都是支持的源
        unknown = [b for b in self.data_sources if b not in SUPPORTED_BACKENDS]
        if unknown:
            raise ValueError(f"data_sources 包含未知源 {unknown}。系统支持: {', '.join(SUPPORTED_BACKENDS)}")

        # websearch 注入函数保存在实例上，加载适配器时按实例注入（不修改全局注册表）
        self.web_search_fn = web_search_fn

        self.provider = provider or self._init_provider_with_fallback()
        # 用于在 fetch_and_clean 中告知调用方本次是否走了模拟数据
        self.is_synthetic = False
        # OPEN-2026-1008-10：部分返回留痕（None=无部分返回；否则 dict 见 _record_partial_return）
        self.last_partial_return: Dict[str, Any] | None = None

        # P1（2026-10-16）：取数失败留痕（用户反馈报告 §6：「崩溃被静默吞掉」
        # ——except 只进 logger.error，result.json 的 errors 完全不可见）。
        # fetch_by_type / fetch_financial / fetch_valuation 及 run() 的补充
        # 取数循环向本列表追加结构化条目；run(ctx) 出口统一汇入
        # ctx.metadata["data_fetch_warnings"] 与返回 metadata，
        # 使失败原因在结果 JSON 可查（logger 之外的第二通道）。
        self.data_fetch_warnings: List[Dict[str, Any]] = []

        # 首次初始化时打印支持的数据源全景
        # GAP-1 修复：日志打印（含非 ASCII 字形/中文）在 GBK 控制台可能抛
        # UnicodeEncodeError；此处兜底，避免日志编码失败中断 DataEngine 初始化。
        if not _NOTIFIED:
            try:
                notify_supported_backends()
            except UnicodeEncodeError as e:
                logger.warning(f"数据源全景提示打印被跳过（日志编码异常）: {e}")
            _NOTIFIED = True

    def _record_fetch_warning(self, entry: Dict[str, Any]) -> None:
        """P1（2026-10-16）：取数留痕追加（容错装载）。

        懒初始化：DataEngine 可能被 ``__new__`` 绕过 __init__ 构造
        （测试装接的既有模式，见 test_akshare_limit_up_pool /
        test_batched_daily_fetch / test_cache_incremental），此时实例
        没有 data_fetch_warnings——此处补建而非假设存在：留痕代码本身
        不能把被测试路径打崩（2026-10-16 全量回归实测：直接 append 会在
        ``__new__`` 实例上抛 AttributeError，把 akshare 回退链用例打红）。

        ⚠️ 位置纪律：本方法必须置于 __init__ **完整结束之后**——曾误插在
        __init__ 中部，把 _NOTIFIED 区块切进本函数体，赋值语句使
        _NOTIFIED 沦为局部变量 → 调用即 UnboundLocalError（同类陷阱：
        往函数中段插新方法会静默吞并后续代码，py_compile 查不出来）。
        """
        if not hasattr(self, "data_fetch_warnings"):
            self.data_fetch_warnings = []
        self.data_fetch_warnings.append(entry)

    # ------------------------------------------------------------------
    # 多源降级（核心 v3）
    # ------------------------------------------------------------------

    def _get_stock_list(self) -> pd.DataFrame:
        """按**能力**在 data_sources 链内取全市场股票列表（OPEN-2026-0830-01 / F5）。

        为何不能直接用 ``self.provider.get_stock_list()``
        ------------------------------------------------
        ``self.provider`` 是**链首初始化成功**的那个源，与「谁有列表能力」无关。
        websearch 位于默认链末、但在 ``DATA_BACKENDS=websearch``（或前序源全部
        初始化失败）时就会成为 provider，而它**原理上**拿不到全市场标的清单
        ——其 ``get_stock_list`` 直接抛 ``DataSourceError``，上层只能返回空表
        → 全市场选股在 DATA 阶段「取不到股票池」而失败（台账实测报错原文：
        「[websearch] WebSearchAdapter 不支持 get_stock_list…，无法获取全市场数据」）。

        本方法改为**按能力挑源**：遍历 data_sources，跳过
        ``SUPPORTS_STOCK_LIST=False`` 的源，取第一个真正返回非空列表的源。
        比起「撞异常再降级」，能力声明是显式的、不依赖异常类型是否恰好命中
        ``DATA_FALLBACK_RULES``（该表按异常**类型名**匹配，类型一改即失效）。

        为何不切换 ``self.provider``
        ----------------------------
        股票列表与日线数据可以由不同源提供：列表只需「标的清单」这一低频能力，
        日线仍应走原降级链。切换 provider 会把日线也绑到列表源上，
        反而缩小了日线的降级空间。

        返回:
            非空 DataFrame = 取到列表；**空 DataFrame = 链内无源能提供**
            （调用方据此决定降级/兜底，本方法不抛异常，避免击穿主流程）。
        """
        tried: List[str] = []
        for backend in self.data_sources:
            try:
                if backend == getattr(self, "backend", None) and self.provider is not None:
                    provider = self.provider
                else:
                    provider = _load_adapter(backend, **self._websearch_extra_kwargs(backend))
                if not getattr(provider, "SUPPORTS_STOCK_LIST", True):
                    tried.append(f"{backend}:无列表能力")
                    continue
                df = provider.get_stock_list()
            except Exception as e:  # noqa: BLE001 - 取列表失败不得击穿主流程，记痕后换下一个源
                tried.append(f"{backend}:{type(e).__name__}")
                logger.warning(f"数据源 {backend} 取股票列表失败: {e}，尝试下一个源")
                continue
            if df is not None and not df.empty:
                if backend != getattr(self, "backend", None):
                    logger.info(
                        f"全市场股票列表由数据源 {backend} 提供（当前日线源为 "
                        f"{getattr(self, 'backend', None)}；列表与日线可不同源）"
                    )
                return df
            tried.append(f"{backend}:空列表")
        logger.warning(f"全市场股票列表：降级链内无源可提供（已尝试: {' / '.join(tried) or '空链'}）")
        return pd.DataFrame()

    def _websearch_extra_kwargs(self, backend: str) -> Dict[str, Any]:
        """按实例为 websearch 适配器注入搜索函数，避免修改全局注册表。"""
        if backend == "websearch" and getattr(self, "web_search_fn", None):
            return {"web_search_fn": self.web_search_fn}
        return {}

    def _init_provider_with_fallback(self) -> BaseDataProvider:
        """
        按 data_sources 顺序尝试初始化 provider；
        第一个初始化成功的源被选中（不实际拉数据）
        """
        last_err: Exception | None = None
        for backend in self.data_sources:
            try:
                logger.info(f"尝试加载数据源适配器: {backend}")
                provider = _load_adapter(backend, **self._websearch_extra_kwargs(backend))
                logger.info(f"数据源 {backend} 加载成功")
                self.backend = backend
                return provider
            except Exception as e:
                last_err = e
                logger.warning(f"数据源 {backend} 初始化失败: {e}，尝试下一个")
                continue
        raise RuntimeError(f"所有数据源都初始化失败。降级链: {self.data_sources}，最后错误: {last_err}")

    def _should_fallback(self, backend: str, exc: Exception) -> bool:
        """
        判断某个异常是否应触发【降级到下一源】

        决策依据：
        1. 异常类型在 FALLBACK_TRIGGERING_ERRORS 中
        2. 进一步核对 config.DATA_FALLBACK_RULES 中该源对应的 trigger_errors
           （防止 tushare 的限频被误判为 baostock 的限频）
        3. 对 InvalidParameterError 做特殊判断：仅 token/认证类错误才降级
        """
        # 1) 类型白名单
        if not isinstance(exc, _TRIGGERING_ERRORS):
            return False

        # 2) 对应源的降级规则
        rule = DATA_FALLBACK_RULES.get(backend, {})
        trigger_errs_str = rule.get("trigger_errors", "")
        trigger_err_names = {name.strip() for name in trigger_errs_str.split(",") if name.strip()}
        exc_type_name = type(exc).__name__
        if trigger_err_names and exc_type_name not in trigger_err_names:
            # 该异常类型不在此源允许的降级错误列表里
            # 例外：InvalidParameterError 永远允许（因为引擎已判定为 token/auth）
            if exc_type_name != "InvalidParameterError":
                return False

        # 3) InvalidParameterError 仅在 token/认证场景下才降级
        if isinstance(exc, InvalidParameterError):
            msg = exc.message.lower() if hasattr(exc, "message") else str(exc).lower()
            is_token_error = any(
                kw in msg
                for kw in (
                    "token",
                    "认证",
                    "authorization",
                    "登录",
                    "登录失败",
                    "access key",
                    "api key",
                    "您的token",
                )
            )
            return is_token_error

        return True

    def _record_partial_return(
        self,
        df: pd.DataFrame,
        backend: str,
        requested: int,
        got_set: set,
        missing: List[str],
    ) -> None:
        """部分返回留痕（OPEN-2026-1008-10，红线=不允许静默）。

        双通道留痕：
        1. self.last_partial_return —— 引擎内存态，供调用方/管道层读取；
        2. df.attrs["partial_return"] —— 随产物走（parquet attrs 往返不丢，
           与 synthetic_provenance 同一机制），下游截面 IC 等可感知数据不全。
        """
        info = {
            "source": backend,
            "requested": requested,
            "returned": len(got_set),
            "missing": list(missing),
        }
        self.last_partial_return = info
        try:
            df.attrs["partial_return"] = info
        except Exception as e:  # attrs 写入失败不阻断取数（告警已在调用侧发生）
            logger.warning(f"partial_return attrs 留痕失败（不影响告警）: {e}")

    # ── 指数→成分股展开（P1-3 方案C，2026-10-15 CEO 批准）───────────

    @staticmethod
    def _normalize_pool_code(code: str) -> str:
        """池条目归一化为指数表命中形："000300.SH"/"000300"/"hs300" → "000300"。

        取点号/斜杠前段（去交易所后缀），别名形态查 INDEX_ALIASES；
        非别名原样返回段首（后续 INDEX_CODES 判定自然落空）。
        """
        s = str(code).strip()
        if not s:
            return ""
        head = s.split(".")[0].split("/")[0]
        return INDEX_ALIASES.get(head.lower(), head)

    @staticmethod
    def _suffix_bare_code(code: str) -> str:
        """裸 6 位代码补交易所后缀（6/5/9→SH、0/3/2→SZ、4/8→BJ）。

        与主引擎 `_extract_stock_codes` 的裸码规则同口径；已带后缀或非
        6 位数字原样返回（由既有校验链路处置，不在此静默吞掉）。
        """
        if "." in code:
            return code
        if len(code) == 6 and code.isdigit():
            if code[0] in ("6", "5", "9"):
                return f"{code}.SH"
            if code[0] in ("0", "3", "2"):
                return f"{code}.SZ"
            if code[0] in ("4", "8"):
                return f"{code}.BJ"
        return code

    def _expand_index_pool(self, ctx) -> dict:
        """指数→成分股展开（P1-3 方案C）：池全部条目为已知指数代码时展开。

        判定纪律（CEO 批准口径，fail-open）：
          · 池为空 / 含任一非指数条目（混合池语义未定义）→ 不展开，返回 {}；
          · 全部命中 INDEX_CODES → 取成分股；成功 → **回写 ctx.stock_pool**
            （补交易所后缀的规范代码）并返回 index_context；
          · 任一失败 → 保留原池、返回 expanded=False 与原因——不崩管线、
            不静默装作展开成功（告警由调用方打印，用户看到原口径继续跑）。

        取数通道：① baostock 适配器 `get_index_constituent`（其内部
        baostock→akshare 双源降级，构造无联网副作用、懒登录）；② 适配器
        加载/查询失败 → 直连 akshare `index_stock_cons_csindex`（免 token，
        2026-10-15 实测 000300/000905/000852 三通道均可用）。
        成分券代码为裸 6 位（akshare 口径），按段位补后缀后入池。
        """
        pool = list(getattr(ctx, "stock_pool", None) or [])
        if not pool:
            return {}
        norm = [self._normalize_pool_code(c) for c in pool]
        if not norm or any(n not in INDEX_CODES for n in norm):
            return {}

        index_code = norm[0]
        ctx_meta: dict = {"index": index_code, "expanded": False, "reason": "", "n_constituents": 0, "source": ""}

        df = None
        source = ""
        try:
            adapter = _load_adapter("baostock")
            df = adapter.get_index_constituent(index_code)
            source = "baostock_adapter"
        except Exception as e:
            logger.warning(f"[指数展开] baostock 适配器通道失败（{type(e).__name__}: {e}），降级 akshare")
            df = None
        if df is None or getattr(df, "empty", True):
            try:
                import akshare as ak

                df = ak.index_stock_cons_csindex(symbol=index_code)
                source = "akshare"
            except Exception as e:
                ctx_meta["reason"] = f"成分股通道全部失败: {type(e).__name__}: {e}"
                logger.warning(f"[指数展开] {ctx_meta['reason']}；保留原股票池 {pool}（fail-open）")
                return ctx_meta
        if df is None or getattr(df, "empty", True):
            ctx_meta["reason"] = "成分股通道返回空"
            logger.warning(f"[指数展开] {ctx_meta['reason']}；保留原股票池 {pool}（fail-open）")
            return ctx_meta

        code_col = None
        for cand in ("成分券代码", "code", "证券代码", "stock_code"):
            if cand in df.columns:
                code_col = cand
                break
        if code_col is None:
            ctx_meta["reason"] = f"成分股结果无代码列（列: {list(df.columns)[:6]}）"
            logger.warning(f"[指数展开] {ctx_meta['reason']}；保留原股票池 {pool}（fail-open）")
            return ctx_meta

        constituents: list[str] = []
        seen: set[str] = set()
        for raw in df[code_col].dropna().tolist():
            code = self._suffix_bare_code(str(raw).strip())
            if code and code not in seen:
                seen.add(code)
                constituents.append(code)
        if not constituents:
            ctx_meta["reason"] = "成分股代码解析结果为空"
            logger.warning(f"[指数展开] {ctx_meta['reason']}；保留原股票池 {pool}（fail-open）")
            return ctx_meta

        ctx_meta.update({"expanded": True, "n_constituents": len(constituents), "source": source})
        ctx.stock_pool = constituents
        logger.info(f"[指数展开] {index_code} → {len(constituents)} 只成分股（源: {source}），已回写 ctx.stock_pool")
        return ctx_meta

    def _get_daily_in_batches(
        self,
        provider,
        symbols: List[str],
        start_date: str,
        end_date: str,
        adjust: str,
    ) -> pd.DataFrame:
        """按 WESTOCK_BATCH_SIZE 分片调用 provider.get_daily 并合并结果。

        为何需要（2026-10-15 P1-3 前置实施，CEO 批准）：
            westock 适配器对单次 >WESTOCK_BATCH_SIZE（默认 20，env
            WESTOCK_MAX_BATCH/TENCENT_MAX_BATCH 可调）只硬失败
            （InvalidParameterError，适配器内无自动分片），而调用侧历史
            上整池下发——于是 >20 只的场景（指数成分股展开 300 只、大池
            >500 只、全市场 8995 只）在 westock 主源下必然触发该防御、
            整源失败。**分批只做调用侧**：适配器的 >20 硬失败是正确的
            边界防御，不拆；分片大小与适配器同源（同一常量），改一处
            即全局生效。

        语义（如实声明，不擅自扩大容错面）：
            - 分片内单只失败由适配器自理（其单只容错/跳过行为不变）；
            - 分片级异常（整片抛错）向上传播，由 _try_fetch_with_fallback
              的既有 except 分支处理——即该数据源整体失败、走降级链，
              **无分片级部分成功语义**（与既有「一个 provider 抛错=该源
              失败」一致，不新造容错层）；
            - 全部分片返回空 → 返回空 DataFrame，由调用侧按「该源返回空」
              走下一源（与未分批时空返回语义一致）。

        合并口径与适配器多只拉取一致：pd.concat(ignore_index=True)，
        不重新排序（排序由下游清洗阶段负责）。
        """
        total = len(symbols)
        if total <= WESTOCK_BATCH_SIZE:
            return provider.get_daily(symbols, start_date, end_date, adjust=adjust)

        logger.info(
            "股票池 %d 只超过单批上限 %d，按批顺序拉取（预计 %d 批）",
            total,
            WESTOCK_BATCH_SIZE,
            -(-total // WESTOCK_BATCH_SIZE),
        )
        frames = []
        for i in range(0, total, WESTOCK_BATCH_SIZE):
            chunk = symbols[i : i + WESTOCK_BATCH_SIZE]
            try:
                df_one = provider.get_daily(chunk, start_date, end_date, adjust=adjust)
            except Exception:
                # P0-3 契约冲突化解（REQ-2026-1017）：分片中途失败 ≠ 全链零数据。
                # 已成功片的成果若随异常栈静默丢弃，「全链失败→空 DataFrame」的
                # 优雅降级会把「20 只有数据」伪装成「0 数据」（信息损失 + 击穿
                # 2026-10-15 批准的「无分片级部分成功」契约）。此处把已成功片
                # 经既有部分返回留痕机制记录后再 re-raise——兜底分支据此区分
                # 「有部分成果被丢弃（保持 RuntimeError，fail-closed）」与
                # 「真零数据（优雅降级返回空）」。
                if frames:
                    got = pd.concat(frames, ignore_index=True)
                    got_codes = {_normalize_code(c) for c in got["code"].dropna().unique()}
                    missing = [s for s in symbols if _normalize_code(s) not in got_codes]
                    self._record_partial_return(got, getattr(self, "backend", ""), total, got_codes, missing)
                    logger.error(
                        "分批拉取在第 %d/%d 批失败；已成功的前 %d 片（%d/%d 只）已按"
                        "部分返回留痕，不充当部分成功——由调用方裁定降级/失败",
                        i // WESTOCK_BATCH_SIZE + 1,
                        -(-total // WESTOCK_BATCH_SIZE),
                        len(frames),
                        len(got_codes),
                        total,
                    )
                raise
            if df_one is not None and not df_one.empty:
                frames.append(df_one)
        if not frames:
            return pd.DataFrame()
        return pd.concat(frames, ignore_index=True)

    def _try_fetch_with_fallback(
        self,
        symbols: List[str],
        start_date: str,
        end_date: str,
        adjust: str,
        exclude_st: bool,
        exclude_new: bool,
        min_listed_days: int,
        fill_suspend: bool,
    ) -> pd.DataFrame:
        """
        尝试拉取数据，按 data_sources 链切换（v3 精准降级）：
        每个源失败时，依据 DATA_FALLBACK_RULES 中该源对应的 trigger_errors
        来决定是否降级。
        走完整个降级链后仍未拿到数据 → 走模拟数据兜底。

        部分返回语义（OPEN-2026-1008-10，红线=不允许静默）：
        「请求 N 只实得 M<N」不视作成功——非链尾源继续降级链尝试补齐，
        链尾用覆盖最大的部分结果（best_partial）并显式告警缺失清单 +
        df.attrs['partial_return'] 留痕（随产物走，下游可感知）。
        """
        tried_backends: List[str] = []
        last_errors: Dict[str, str] = {}
        best_partial: tuple | None = None  # (df, n_got, backend, missing)

        for idx, backend in enumerate(self.data_sources):
            tried_backends.append(backend)
            # 切换 provider
            if idx > 0 or self.backend != backend:
                logger.info(f"切换到数据源: {backend}（链路: {' → '.join(tried_backends)}）")
                try:
                    self.provider = _load_adapter(backend, **self._websearch_extra_kwargs(backend))
                    self.backend = backend
                except Exception as e:
                    last_errors[backend] = f"初始化失败: {e}"
                    logger.warning(f"切换到 {backend} 失败: {e}，尝试下一个")
                    continue

            try:
                logger.info(f"使用数据源 {backend} 获取 {len(symbols)} 只股票的日线数据")
                df = self._get_daily_in_batches(self.provider, symbols, start_date, end_date, adjust=adjust)
                if not df.empty:
                    # OPEN-2026-1008-10：部分返回检测（请求 N 只实得 M<N 不允许静默）。
                    # 归一化后比较，适配器返回的 code 格式差异（sh600000/600000.SH）不误报。
                    got_set = {_normalize_code(c) for c in df["code"].dropna().unique()}
                    missing = [s for s in symbols if _normalize_code(s) not in got_set]
                    if missing:
                        logger.warning(
                            f"数据源 {backend} 部分返回: 请求 {len(symbols)} 只、实得 {len(got_set)} 只、"
                            f"缺失 {len(missing)} 只: {missing[:10]}{' …(截断)' if len(missing) > 10 else ''}"
                        )
                        if idx < len(self.data_sources) - 1:
                            # 非链尾：部分返回视为「该源不满足需求」，续走降级链；
                            # 保留覆盖面最大的部分结果，全链无人能全量时兜底采用。
                            last_errors[backend] = (
                                f"部分返回 {len(got_set)}/{len(symbols)}（缺 {len(missing)} 只），尝试后续源补齐"
                            )
                            if best_partial is None or len(got_set) > best_partial[1]:
                                best_partial = (df, len(got_set), backend, list(missing))
                            continue
                        # 链尾：本源部分返回。若此前某源覆盖更大，改用该结果（不退化）。
                        if best_partial is not None and best_partial[1] > len(got_set):
                            df, n_got, backend, missing = best_partial
                            logger.warning(
                                f"链尾源覆盖 ({len(got_set)} 只) 小于此前部分返回（{backend}，{n_got} 只），采用覆盖更大者"
                            )
                            got_set = {_normalize_code(c) for c in df["code"].dropna().unique()}
                        self._record_partial_return(df, backend, len(symbols), got_set, missing)
                    if idx > 0:
                        logger.info(f"✓ 数据源 {backend} 拉取成功 {len(df)} 行（链路: {' → '.join(tried_backends)}）")
                    # P1-4（REQ-2026-1017 开发者反馈）：westock 适配器 _KLINE_LIMIT≈320（≈16 个月）
                    # 且不支持起止日期，对「回测 / 多年」长区间只能给出有限窗口。若本次成功源是
                    # westock、链中另有 baostock 可服务全区间，且实取行数明显少于目标区间交易日，
                    # 给出告警，提示用 DATA_BACKENDS=baostock,westock 让长区间走 baostock。
                    if backend == "westock" and "baostock" in self.data_sources:
                        try:
                            _span_days = (pd.to_datetime(end_date) - pd.to_datetime(start_date)).days
                            _expected_td = max(float(_span_days), 1.0) / 7.0 * 5.0
                            if _expected_td > 320 and len(df) < _expected_td * 0.8:
                                _warn = (
                                    f"数据源 westock 不支持起止日期且存在条数上限，本次区间约 {int(_span_days)} 天"
                                    f"（预期约 {int(_expected_td)} 个交易日）仅取到 {len(df)} 行；"
                                    f"回测/多年意图建议 DATA_BACKENDS=baostock,westock"
                                    f"（baostock 的 query_history_k_data_plus 支持全区间）"
                                )
                                logger.warning("[P1-4] %s", _warn)
                                self._record_fetch_warning(
                                    {
                                        "data_type": "daily",
                                        "stage": "fetch",
                                        "backend": backend,
                                        "level": "warning",
                                        "kind": "insufficient_range",
                                        "message": _warn,
                                    }
                                )
                        except Exception:  # noqa: BLE001
                            pass
                    self.is_synthetic = False
                    return df
                else:
                    last_errors[backend] = "返回空数据"
                    logger.warning(f"数据源 {backend} 返回空数据，尝试下一个源")
                    continue
            except Exception as e:
                # 统一转字符串、记录
                msg = getattr(e, "message", str(e))
                last_errors[backend] = f"{type(e).__name__}: {msg}"

                if self._should_fallback(backend, e):
                    reason = DATA_FALLBACK_RULES.get(backend, {}).get("downgrade_reason", "")
                    logger.warning(f"数据源 {backend} 触发【{reason or type(e).__name__}】（{msg}），自动降级")
                    continue

                if isinstance(e, DataSourceError):
                    # 不可降级：链内仍有下游源时直接抛（业务语义错误，降级无意义）。
                    # P0-3（REQ-2026-1017 开发者反馈）：若已是**链尾源**且整链无人
                    # 能提供数据，硬抛等于把「非交易日 / 受限网络 / websearch 兜底缺位」
                    # 这类可优雅降级的场景直接打成管线失败（退出码 3）。改为记告警 +
                    # 继续，落到循环末尾的统一「全链失败」处置（记录 no_trading_data
                    # 告警 + 返回空 DataFrame，由上游决议降级/报告「暂无数据」）。
                    if idx < len(self.data_sources) - 1:
                        logger.error(f"数据源 {backend} 错误（{msg}），不切换")
                        raise
                    logger.error(f"数据源 {backend} 错误（{msg}），且为链尾源——不再硬抛，交由全链失败处置分支优雅降级")
                    self._record_fetch_warning(
                        {
                            "data_type": "daily",
                            "stage": "fetch",
                            "backend": backend,
                            "level": "warning",
                            "kind": "no_trading_data",
                            "error": msg,
                        }
                    )
                    continue
                # ── 未知异常降级（2026-10-15，P1-3 端到端实测抓出后批准修复）──
                # KeyError 等适配器实现缺陷曾被归类「未知异常不切换」直接 raise：
                # 它不代表「该源不可用」，只代表「该源本轮实现缺陷」——硬抛等于
                # 放弃降级链里其他完全正常的源（实测 akshare change_pct 缺列
                # 把整链带崩，用户拿到 0 数据）。默认改为降级尝试下一源并 ERROR
                # 留痕（与空返回/部分返回的兜底语义对齐）；如需恢复旧行为设
                # DATA_FALLBACK_ON_UNKNOWN=false。注意：这与 P0-B live fail-closed
                # 无关（那是执行侧降级拦截，取数侧降级不涉及下单安全）。
                if os.environ.get("DATA_FALLBACK_ON_UNKNOWN", "true").strip().lower() in ("1", "true", "yes", "on"):
                    logger.error(
                        f"数据源 {backend} 未知异常（{msg}），按可降级处理尝试下一源"
                        f"（适配器实现缺陷不代表整链不可用；设 DATA_FALLBACK_ON_UNKNOWN=false 恢复硬抛）"
                    )
                    continue
                logger.error(f"数据源 {backend} 未知异常（{msg}），不切换")
                raise

        # 走完整个降级链仍失败
        logger.error(
            f"data_sources {self.data_sources} 中所有数据源都失败或返回空。已尝试: {' → '.join(tried_backends)}"
        )
        for k, v in last_errors.items():
            logger.error(f"  • {k}: {v}")

        # OPEN-2026-1008-10：全链无人能提供全量 → 采用覆盖最大的部分返回结果，
        # 显式告警缺失清单 + attrs 留痕（红线=不允许静默，绝不悄悄冒充全量成功）。
        if best_partial is not None:
            df, n_got, backend, missing = best_partial
            logger.warning(
                f"降级链 {' → '.join(tried_backends)} 走完，无源能提供全部 {len(symbols)} 只标的；"
                f"采用覆盖最大的部分返回（{backend}，{n_got}/{len(symbols)} 只），"
                f"缺失 {len(missing)} 只: {missing[:10]}{' …(截断)' if len(missing) > 10 else ''}"
            )
            got_set = {_normalize_code(c) for c in df["code"].dropna().unique()}
            self._record_partial_return(df, backend, len(symbols), got_set, missing)
            self.is_synthetic = False
            return df

        # ---- 模拟数据兜底 ----
        if not ALLOW_SYNTHETIC_FALLBACK:
            # P0-3 契约冲突化解（REQ-2026-1017）：优雅降级仅限「真零数据」场景。
            # 若链路留痕过部分成果（如分批中途失败丢弃 batch-1），保持旧契约
            # RuntimeError（2026-10-15 批准的「无分片级部分成功」语义）——
            # 有数据在手时静默降级 = 把部分成果伪装成零数据，比硬失败更危险。
            if getattr(self, "last_partial_return", None) is not None:
                _last_err = "; ".join(f"{k}: {v}" for k, v in last_errors.items())
                raise RuntimeError(
                    f"所有数据源都失败（已尝试: {' → '.join(tried_backends)}，错误: {_last_err}）。"
                    f"链路存在部分返回留痕（last_partial_return={self.last_partial_return}）——"
                    f"部分成果不充当部分成功，也不静默降级为空数据"
                )
            # P0-3（REQ-2026-1017 开发者反馈）：全链失败（含非交易日 / 受限网络 /
            # websearch 兜底缺位）不再硬抛 RuntimeError 打断管线，改为记一条
            # no_trading_data 告警并**返回空 DataFrame**——上游据此优雅降级：
            # 下游报告/结果 JSON 读到 data_fetch_warnings 中的该条，向用户呈现
            # 「今日无交易数据，已回退至最近交易日 X」之类文案，而非裸「暂无数据」
            # 或退出码 3。退出码语义见 master engine（failed_stages 非空）。
            _last_err = "; ".join(f"{k}: {v}" for k, v in last_errors.items())
            self._record_fetch_warning(
                {
                    "data_type": "daily",
                    "stage": "all_sources_failed",
                    "level": "warning",
                    "kind": "no_trading_data",
                    "tried": list(tried_backends),
                    "errors": dict(last_errors),
                    "message": (
                        "所有数据源均不可用（非交易日 / 受限网络 / websearch 兜底未注入），无最近可得交易日数据可回退"
                    ),
                }
            )
            logger.error(
                "所有数据源都失败且 ALLOW_SYNTHETIC_FALLBACK=False（已尝试: %s，错误: %s）——"
                "优雅降级返回空数据，由上游决议报告「暂无数据」",
                " → ".join(tried_backends),
                _last_err,
            )
            return pd.DataFrame()

        logger.warning("=" * 60)
        logger.warning("⚠️  所有外部数据源均不可用，启用【模拟数据 fallback】")
        logger.warning("  这意味着回测结果仅供流程验证，不能用于真实交易决策。")
        logger.warning(f"  降级链: {' → '.join(tried_backends)}")
        for k, v in last_errors.items():
            logger.warning(f"    • {k}: {v}")
        logger.warning("=" * 60)

        self.is_synthetic = True
        self.backend = "synthetic"
        # R2（2026-08-29）：给合成数据打**随产物走**的标记，写入 parquet attrs
        # 而非 sidecar。理由：sidecar 是独立文件，复制/移动时易与产物分离；
        # attrs 存在 parquet 内部，产物在哪标记就在哪，无法被剥离。
        # 实测 attrs 能经受 parquet 往返与 pd.concat 而不丢失。
        try:
            from scripts.synthetic_provenance import mark_synthetic

            return mark_synthetic(self._generate_synthetic_data(symbols, start_date, end_date), self.backend)
        except ImportError:
            # 标记模块缺失不应阻断数据产出，但必须留痕——未标记的合成数据
            # 会在下游被 R2 校验拦下（fail-closed），此处 warn 便于定位。
            logger.warning("R2 标记模块不可用，合成数据将无标记落盘（下游会被 R2 阻断）")
            return self._generate_synthetic_data(symbols, start_date, end_date)

    # ------------------------------------------------------------------
    # 模拟数据生成（v3 兜底）
    # ------------------------------------------------------------------

    def _generate_synthetic_data(
        self,
        symbols: List[str],
        start_date: str,
        end_date: str,
    ) -> pd.DataFrame:
        """
        生成与真实 A 股日线统计特征近似的模拟数据。

        设计原则：
        - 仅供【流程跑通】和【集成测试】使用，不可用于真实交易
        - 满足 schema：date, code, open, high, low, close, vol, is_st, is_limit_up/down
        - 几何布朗运动 + 微小趋势，让后续回测引擎能正常推进
        - 每个标的独立一个价格序列
        """
        np.random.seed(20240101)
        s_date = pd.to_datetime(start_date)
        e_date = pd.to_datetime(end_date)
        all_dates = pd.bdate_range(start=s_date, end=e_date)
        n = len(all_dates)

        if n < 5:
            return pd.DataFrame(
                columns=[
                    "date",
                    "code",
                    "open",
                    "high",
                    "low",
                    "close",
                    "vol",
                    "is_st",
                    "is_limit_up",
                    "is_limit_down",
                    "change_pct",
                ]
            )

        rows = []
        for sym in symbols:
            # 起始价：股票 10~50 元随机，债券 ETF 100~120 元
            is_etf = sym.startswith(("5", "1", "15")) and (sym.endswith(".SH") or sym.endswith(".SZ"))
            start_price = np.random.uniform(95.0, 115.0) if is_etf else np.random.uniform(8.0, 50.0)

            daily_drift = np.random.uniform(-0.0005, 0.0015)
            daily_vol = np.random.uniform(0.008, 0.020)

            returns = np.random.normal(daily_drift, daily_vol, n)
            for i in range(1, n):
                returns[i] += 0.15 * returns[i - 1]

            prices = [start_price]
            for r in returns[1:]:
                prices.append(prices[-1] * (1 + r))
            prices = np.array(prices)

            df_one = pd.DataFrame(
                {
                    "date": all_dates,
                    "code": sym,
                    "close": prices,
                }
            )
            df_one["open"] = df_one["close"].shift(1).fillna(df_one["close"].iloc[0]) * (
                1 + np.random.normal(0, 0.003, len(df_one))
            )
            intraday_range = np.abs(np.random.normal(0, 0.005, len(df_one)))
            df_one["high"] = np.maximum(df_one["open"], df_one["close"]) * (1 + intraday_range)
            df_one["low"] = np.minimum(df_one["open"], df_one["close"]) * (1 - intraday_range)
            df_one["vol"] = np.random.lognormal(10, 0.5, len(df_one)).astype(int)

            df_one["pre_close"] = df_one["close"].shift(1).fillna(df_one["close"].iloc[0])
            df_one["change_pct"] = (df_one["close"] - df_one["pre_close"]) / df_one["pre_close"] * 100
            df_one["is_st"] = False
            df_one["is_limit_up"] = df_one["change_pct"] >= 9.9
            df_one["is_limit_down"] = df_one["change_pct"] <= -9.9

            for c in ["open", "high", "low", "close"]:
                df_one[c] = df_one[c].round(4)

            rows.append(df_one)

        if not rows:
            return pd.DataFrame(
                columns=[
                    "date",
                    "code",
                    "open",
                    "high",
                    "low",
                    "close",
                    "vol",
                    "is_st",
                    "is_limit_up",
                    "is_limit_down",
                    "change_pct",
                ]
            )

        df = pd.concat(rows, ignore_index=True)
        return df[
            [
                "date",
                "code",
                "open",
                "high",
                "low",
                "close",
                "vol",
                "pre_close",
                "change_pct",
                "is_st",
                "is_limit_up",
                "is_limit_down",
            ]
        ]

    def try_external_data(self, external_data: Dict[str, Any]) -> pd.DataFrame | None:
        """
        尝试从外部数据源获取数据（系统内置工具提供）

        返回清洗后的 DataFrame 或 None
        """
        daily = external_data.get("daily")
        if daily is None:
            return None

        if not isinstance(daily, pd.DataFrame):
            logger.info("external_data.daily 不是 DataFrame，跳过外部数据")
            return None

        if daily.empty:
            logger.info("external_data.daily 为空，跳过外部数据")
            return None

        source = external_data.get("source", "external")
        logger.info(f"使用系统内置工具提供的数据 (来源: {source})，共 {len(daily)} 行")

        required_cols = {"code", "date", "open", "high", "low", "close", "volume"}
        missing_cols = required_cols - set(daily.columns)
        if missing_cols:
            logger.error(f"外部数据缺少必需列: {missing_cols}")

        df = daily.copy()
        existing_cols = set(df.columns)

        if "code" not in existing_cols and "ts_code" in existing_cols:
            df["code"] = df["ts_code"]
        if "date" in df.columns:
            df["date"] = pd.to_datetime(df["date"])
        if "change_pct" not in existing_cols and "close" in existing_cols and "pre_close" in existing_cols:
            df["change_pct"] = (df["close"] - df["pre_close"]) / df["pre_close"] * 100
        if "is_st" not in existing_cols:
            df["is_st"] = False
        if "is_limit_up" not in existing_cols:
            if "change_pct" in existing_cols:
                df["is_limit_up"] = df["change_pct"] >= 9.9
                df["is_limit_down"] = df["change_pct"] <= -9.9
            else:
                df["is_limit_up"] = False
                df["is_limit_down"] = False

        return df

    # ------------------------------------------------------------------
    # 按数据类型粒度独立降级（v4 增强）
    # ------------------------------------------------------------------

    def _build_kwargs_for_type(
        self,
        data_type: str,
        symbols: List[str],
        start_date: str,
        end_date: str,
        report_date: str | None,
    ) -> Dict[str, Any]:
        """根据数据类型构造对应适配器方法的参数"""
        if data_type == "daily":
            return {
                "symbols": symbols,
                "start_date": start_date,
                "end_date": end_date,
                "adjust": ADJUST_MODE,
            }
        elif data_type == "financial":
            return {
                "symbols": symbols,
                "report_date": report_date or start_date,
                "fields": [],
            }
        elif data_type in ("capital_flow", "dragon_tiger"):
            return {
                "symbols": symbols,
                "start_date": start_date,
                "end_date": end_date,
            }
        elif data_type == "dragon_tiger_detail":
            # ★ P2+ 任务 1（2026-10-19 用户反馈）：席位明细单日查询——
            #   候选日反推在 adapter 内部做（日线启发式），阈值经 kwargs 透传可配
            return {
                "symbols": symbols,
                "start_date": start_date,
                "end_date": end_date,
            }
        elif data_type == "shareholder":
            return {
                "symbols": symbols,
                "report_date": report_date or "",
            }
        # ── REQ-CITONG-RESUME 新增 7 项（2026-09-02）────────────────────
        # 未在此显式登记的类型会落到下方 `return {}` —— 对无入参方法恰好可行，
        # 但宏观/外汇类型需要 year/date/period 入参，漏登记即静默少传参数。
        elif data_type in ("macro_yield_curve", "macro_money_rate", "macro_economic"):
            # 宏观序列型：westock mode=year，按**年份区间**（--start/--end YYYY）查询
            return {"start_year": _year_of(start_date), "end_year": _year_of(end_date)}
        elif data_type == "macro_event":
            # 宏观事件日历：westock mode=date，按**日期**（--date）查询，取回测截止日
            return {"date": end_date or start_date}
        elif data_type in ("market_breadth", "fx_list"):
            # 无 symbol 维度的全局型：适配器方法不需要任何入参
            return {}
        elif data_type == "market_limit_up_pool":
            # 涨停池是全市场按**交易日**取的单日截面快照：取查询/回测**截止日**所在交易日
            # （end_date 即 asof，语义与 financial 的 report_date 一致）。
            # 未显式登记会落到下方 return {} → 方法拿不到 trade_date 而默认取当日，
            # 表现为「回测 8 月的行情，涨停池却给 9 月的」。
            return {"trade_date": end_date or start_date}
        elif data_type == "fx_kline":
            # 外汇 K 线：只传 codes/period/limit —— westock 外汇通道不支持
            # --start/--end（已知坑 2），传了会被忽略并静默回退 --limit 模式。
            #
            # ⚠️ symbols 必须是**适配器最终会查的 fx* 代码**，不能原样透传股票池：
            # write_cache 按 DataFrame 的 code 列（fxCNH）分文件落盘，而 local 读缓存
            # 按入参 symbols 取文件；透传股票池会「写 fxCNH、读 600519.SH」，
            # 缓存永远 Miss、每轮都联网重取。故在此复用适配器同一套解析口径。
            try:
                from scripts.adapters.westock_adapter import resolve_forex_codes

                fx_symbols = resolve_forex_codes(symbols)
            except Exception as e:  # noqa: BLE001  解析不可用不阻断，回退原始 symbols
                logger.debug("fx_kline 代码解析不可用，回退原始 symbols: %s", e)
                fx_symbols = symbols
            return {"symbols": fx_symbols, "period": "day"}
        # ── REQ-2026-1014 数据域扩展 v1.1（2026-10-14）：D3 ETF/基金 + D4 行业概念 ──
        elif data_type in ("fund_etf_kline", "fund_etf_nav"):
            # 场内基金按标的区间取数：symbols 为 ETF 代码（5/15/159 开头），透传即可
            # （engine.write_cache 按 df 的 code 列分文件，adapter 已归一 6 位.交易所 形式，
            # 与 fx_kline 的「写读口径错位」坑不同——基金代码无需预解析）。
            kw: Dict[str, Any] = {"symbols": symbols}
            if data_type == "fund_etf_kline":
                kw["start_date"] = start_date
                kw["end_date"] = end_date
                kw["adjust"] = ADJUST_MODE
            else:  # fund_etf_nav
                kw["start_date"] = start_date
                kw["end_date"] = end_date
            return kw
        elif data_type in ("fund_etf_list", "fund_open_nav", "industry_constituent"):
            # 无 symbol 维度的全局型：默认管线不带参（industry_constituent 默认
            # board_type="industry" 由 adapter 缺省值承载；概念成分走显式调用）
            return {}
        return {}

    def fetch_by_type(
        self,
        data_type: str,
        symbols: List[str],
        start_date: str,
        end_date: str,
        report_date: str | None = None,
        override_start: str | None = None,
    ) -> tuple:
        """
        按数据类型独立降级获取数据

        遍历 self.data_sources 优先级链，逐个尝试支持该类型的适配器。
        某个源不支持该方法或返回空数据时，自动切到下一个源。

        参数:
            override_start: 增量更新时覆盖查询起始日（仅取 [override_start, end_date] 区间），
                            用于「只拉缓存截止日之后」的缺失区间；None 表示整段查询。

        返回: (DataFrame, active_backend)
        """
        meta = DATA_TYPES.get(data_type)
        if meta is None:
            raise ValueError(f"未知数据类型: {data_type}")

        # ★ 链路可辨识性（2026-10-19 杜哥反馈）：akshare 缺席时显式 WARNING
        _warn_akshare_missing_once(data_type, self.data_sources)

        # 增量场景：用 override_start 替换查询起始日（仅取缺失区间）
        eff_start = override_start or start_date
        kwargs = self._build_kwargs_for_type(data_type, symbols, eff_start, end_date, report_date)
        tried = []
        errors: Dict[str, str] = {}
        # ★ 2026-10-19（杜哥反馈 P0-2）：dragon_tiger 的「未上榜占位行」暂存位
        placeholder_df: pd.DataFrame | None = None
        placeholder_backend = ""

        # P0-1/P0-2（2026-10-17，补线）：财务类走「字段级合并 + 财务专用降尾链」，
        # 与 fetch_financial / fetch_valuation 同口径。
        # ⚠️ 必须覆盖本方法：run() 标准管线的补充财务取数（DEFAULT_SUPPLEMENTARY_TYPES
        # 含 "financial"）调用的是 **fetch_by_type**，而不是 fetch_financial —— 后者
        # 当前除测试外无调用方。只改 _try_fetch_financial_with_fallback 不会修好
        # 用户侧「基本面报告整体空壳」的症状。
        merge_financial = data_type == "financial"
        chain = _financial_data_sources(self.data_sources) if merge_financial else list(self.data_sources)
        frames: List[pd.DataFrame] = []
        contributors: List[str] = []

        for backend in chain:
            # 加载适配器
            try:
                adapter = _load_adapter(backend, **self._websearch_extra_kwargs(backend))
            except Exception as e:
                logger.debug(f"[{meta.display_name}] 加载 {backend} 失败: {e}")
                tried.append(backend)
                continue

            # 检查该适配器是否支持此数据类型
            if not adapter.supports(data_type):
                logger.info(f"[{meta.display_name}] {backend} 不支持此数据类型，跳过")
                tried.append(backend)
                continue

            # 调用适配器获取数据
            try:
                df = adapter.fetch(data_type, **kwargs)
                if df is not None and not df.empty:
                    if not merge_financial:
                        # ★ 2026-10-19（杜哥反馈 P0-2 分诊实测）：dragon_tiger 的
                        #   westock/akshare 实现对「区间内未上榜」返回 has_data=False
                        #   的**占位行**（非空 df）——旧逻辑判「取数成功」即停链，
                        #   akshare 的席位明细兜底永远到不了（本机 HEAD 复现：westock
                        #   占位行停链，akshare 未被尝试）。占位行先暂存，继续向下一源
                        #   找有效席位数据；链尾无更好结果再回退占位行（不丢既有信息）。
                        if (
                            data_type == "dragon_tiger"
                            and "has_data" in df.columns
                            and not df["has_data"].fillna(False).astype(bool).any()
                        ):
                            if placeholder_df is None:
                                logger.info(
                                    f"[{meta.display_name}] {backend} 返回无上榜占位行"
                                    "（has_data=False），暂存并继续向下一源找席位明细"
                                )
                                placeholder_df, placeholder_backend = df, backend
                            tried.append(backend)
                            continue
                        logger.info(f"[{meta.display_name}] 从 {backend} 获取成功 ({len(df)} 行)")
                        return df, backend
                    frames.append(df)
                    contributors.append(backend)
                    missing = _missing_financial_fields(frames, None)
                    if not missing:
                        logger.info(f"[{meta.display_name}] 经 {' → '.join(contributors)} 合并补齐 ({len(df)} 行)")
                        return _coalesce_financial_frames(frames), contributors[0]
                    logger.info(
                        f"[{meta.display_name}] {backend} 返回 {len(df)} 行，但字段 {missing} 仍缺值，继续向下一源补齐"
                    )
                else:
                    logger.info(f"[{meta.display_name}] {backend} 返回空数据，尝试下一个源")
            except Exception as e:
                msg = str(e)
                errors[backend] = msg
                logger.warning(f"[{meta.display_name}] {backend} 获取失败: {msg}")
                # P1（2026-10-16）：单源失败留痕（报告 §6：失败原因须进结果 JSON）
                self._record_fetch_warning({"data_type": data_type, "backend": backend, "stage": "fetch", "error": msg})

            tried.append(backend)

        # 财务：至少有一个源返回了数据（哪怕字段不全）→ 返回合并结果，
        # 不判「全链失败」（否则下游只会拿到空产物 + 一条笼统的失败留痕）。
        if frames:
            logger.warning(f"[{meta.display_name}] 降级链走完仍有字段缺值（来源: {' → '.join(contributors)}）")
            return _coalesce_financial_frames(frames), contributors[0]

        # ★ 2026-10-19（杜哥反馈 P0-2）：链尾回退——全部源都只有占位行时，
        #   返回占位行（比空 df 多保留「确认无上榜」的信息量），不再判全链失败。
        if placeholder_df is not None:
            logger.info(
                f"[{meta.display_name}] 全链均为无上榜占位行（来源: {placeholder_backend}），"
                "按「确认未上榜」返回"
            )
            return placeholder_df, placeholder_backend

        # 全部源都失败
        if meta.allow_synthetic:
            logger.warning(f"[{meta.display_name}] 所有源均失败，使用模拟数据兜底")
            # R2：同主日线路径，合成数据必须带随产物走的标记（见 engine.py:397 注释）
            try:
                from scripts.synthetic_provenance import mark_synthetic

                synth = mark_synthetic(self._generate_synthetic_data(symbols, start_date, end_date), "synthetic")
            except ImportError:
                logger.warning("R2 标记模块不可用，合成数据将无标记落盘（下游会被 R2 阻断）")
                synth = self._generate_synthetic_data(symbols, start_date, end_date)
            return synth, "synthetic"
        else:
            logger.warning(f"[{meta.display_name}] 所有源均失败或返回空 (已尝试: {' → '.join(tried)})")
            # P1（2026-10-16）：全链失败汇总留痕——下游（factor-engine 依赖
            # 产物缺失判定、reports 降级提示）据此区分「源故障」与「真无数据」
            self._record_fetch_warning(
                {
                    "data_type": data_type,
                    "stage": "all_sources_failed",
                    "tried": list(tried),
                    "errors": dict(errors),
                }
            )
            return pd.DataFrame(), ""

    def fetch_all_types(
        self,
        symbols: List[str],
        start_date: str,
        end_date: str,
        report_date: str | None = None,
    ) -> Dict[str, tuple]:
        """
        批量获取所有数据类型，每种类型独立降级

        返回: {data_type: (DataFrame, active_backend)}
        每种类型独立降级，互不影响
        """
        results = {}
        for data_type, meta in DATA_TYPES.items():
            df, backend = self.fetch_by_type(data_type, symbols, start_date, end_date, report_date)
            if df is not None and not df.empty:
                results[data_type] = (df, backend)
            elif meta.required:
                raise RuntimeError(f"必需数据类型 {meta.display_name} 获取失败")
            else:
                logger.info(f"[{meta.display_name}] 数据缺失（非必需，跳过）")
        return results

    def fetch_and_clean(
        self,
        symbols: List[str],
        start_date: str,
        end_date: str,
        adjust: str = ADJUST_MODE,
        exclude_st: bool = True,
        exclude_new: bool = True,
        min_listed_days: int = 60,
        fill_suspend: bool = False,
        external_data: Dict[str, Any] | None = None,
        override_start: str | None = None,
    ) -> pd.DataFrame:
        """
        获取并清洗日线数据

        数据源优先级（默认，见 config.DEFAULT_DATA_SOURCES）:
        1. external_data (系统内置工具提供，若传入则优先使用)
        2. westock (免费主源，零鉴权直连腾讯公网行情)
        3. local (westock 取数失败时回退本地缓存)
        4. synthetic (仅在数据源显式 allow_synthetic 时，作为最后兜底生成模拟数据)

        参数:
            symbols: 股票代码列表，为空则获取全部A股
            start_date: 开始日期 YYYY-MM-DD
            end_date: 结束日期
            adjust: 复权方式
            exclude_st: 剔除ST
            exclude_new: 剔除新股
            min_listed_days: 最少上市天数
            fill_suspend: 停牌是否前向填充
            external_data: 外部数据源提供的数据

        返回:
            清洗后的 DataFrame，包含统一列
        """
        if external_data:
            df = self.try_external_data(external_data)
            if df is not None and not df.empty:
                logger.info(f"外部数据清洗后 {len(df)} 行")
                return df.sort_values(["date", "code"]).reset_index(drop=True)
            logger.info("外部数据不可用，回退到内置适配器")

        if not symbols:
            # 按**能力**取列表，而非直接用 provider（OPEN-2026-0830-01 / F5：
            # provider 可能是 websearch —— 它原理上拿不到全市场标的清单）。
            stock_df = self._get_stock_list()
            if stock_df.empty:
                # 全市场选股取不到股票池：属**能力缺口**（链内无源具备
                # get_stock_list），不是「市场没有标的」。
                #
                # ⚠️ 为何**不**用合成股票池兜底（2026-10-03 实测推翻，勿再加）：
                #   合成数据会被 scripts/synthetic_provenance 打标，随后被 R2
                #   「合成数据不得冒充真实数据」**无条件阻断**（DATA 阶段即失败）。
                #   即 ALLOW_SYNTHETIC_FALLBACK=true 下这条路径也跑不到成功，
                #   只会多做一轮计算再失败——不如在此就把失败原因说清楚。
                logger.error(
                    "无法获取全市场股票列表：降级链 %s 中**无源具备 get_stock_list 能力**"
                    "（websearch 原理上提供不了全市场标的清单）。"
                    "请显式指定股票池，或改用具备列表能力的源（westock / baostock / akshare / local 缓存）",
                    self.data_sources,
                )
                return pd.DataFrame()
            symbols = stock_df["code"].tolist()

        logger.info(f"开始获取 {len(symbols)} 只股票的日线数据，时间 {start_date} 至 {end_date}")
        # 使用降级链拉取数据（override_start 用于增量：仅取缓存截止日之后区间）
        df = self._try_fetch_with_fallback(
            symbols=symbols,
            start_date=override_start or start_date,
            end_date=end_date,
            adjust=adjust,
            exclude_st=exclude_st,
            exclude_new=exclude_new,
            min_listed_days=min_listed_days,
            fill_suspend=fill_suspend,
        )
        if df.empty:
            logger.error("未获取到任何数据")
            return df

        logger.info("开始数据清洗...")
        len(df)

        # 模拟数据时跳过【新股剔除】和【停牌剔除】等需要真实 list_date 的清洗
        # 否则会因为没有 list_date 字段把全部数据剔光
        if not self.is_synthetic and exclude_new:
            try:
                stock_info = self._get_stock_list()
                if not stock_info.empty and "list_date" in stock_info.columns:
                    # 统一 code 格式：不同适配器返回的 code 格式可能不同
                    # (如日线数据为 002594.SZ，股票列表为 SZ.002594)
                    df["_code_norm"] = df["code"].apply(_normalize_code)
                    stock_info["_code_norm"] = stock_info["code"].apply(_normalize_code)
                    # list_date 支持多种格式（%Y%m%d / %Y-%m-%d / ISO）
                    stock_info["list_date"] = pd.to_datetime(stock_info["list_date"], format="mixed", errors="coerce")
                    # 幂等化：merge 前先清掉 df 里同名口径的列。
                    #
                    # 为什么必须清（2026-10-09 外部用户实战反馈，场景 6/7/8 DATA 阶段
                    # `to_parquet` 抛 `Duplicate column names found`）：
                    #   本段产出的 df 带有 list_date / listed_days，会被写进本地缓存；
                    #   下一轮从缓存回读时 df **已经**含 list_date（上一轮 merge 的
                    #   产出）与 list_date_stock（上一轮冲突侧的改名列）。此时再 merge：
                    #     ① df 已有的 list_date 占位 → 本轮股票列表的 list_date 被改名
                    #        为 list_date_stock，与缓存里的 list_date_stock 撞名
                    #        → **重复列** → 新版 pandas 拒绝写 parquet；
                    #     ② 更隐蔽：即便没撞名，df["list_date"] 取到的是**缓存里的
                    #        旧值**而非本轮股票列表值，下面 listed_days 随之算错——
                    #        这是比崩溃更危险的静默错结果。
                    # 故在 merge 源头（而非 to_parquet 处）保证重入一致：先 drop 再 merge，
                    # 任意次重入得到同一结果。drop 放在「确认要 merge」的分支内，
                    # 避免 stock_info 不可用时把 df 原有列删掉却补不回来。
                    df = df.drop(columns=["list_date", "list_date_stock"], errors="ignore")
                    df = df.merge(
                        stock_info[["_code_norm", "list_date"]], on="_code_norm", how="left", suffixes=("", "_stock")
                    )
                    df["listed_days"] = (df["date"] - df["list_date"]).dt.days
                    # 缺失 list_date（pd.to_datetime coerce 后为 NaT → listed_days=NaT）：
                    # 保留这些行、跳过新股过滤，避免被误删导致全表清空（OPEN-2026-1008-01）
                    nat_mask = df["listed_days"].isna()
                    n_nat = int(nat_mask.sum())
                    if n_nat > 0:
                        logger.warning(f"{n_nat} 只股票缺 list_date，已跳过新股过滤")
                    before = len(df)
                    # NaT（缺 list_date）视为「上市足够久」，不参与新股剔除比较，予以保留
                    df = df[nat_mask | (df["listed_days"] >= min_listed_days)]
                    logger.info(f"剔除新股后剩余 {len(df)} 行 (剔除 {before - len(df)} 行)")
                    if before > 0 and len(df) == 0:
                        logger.warning("剔除新股后剩余 0 行（输入非空，可能全部为新股或 list_date 普遍异常）")
                    df = df.drop(columns=["_code_norm"], errors="ignore")
            except Exception as e:
                logger.warning(f"获取股票列表失败，跳过新股剔除: {e}")

        if not self.is_synthetic and not fill_suspend:
            df = df[df["volume"] > 0] if "volume" in df.columns else df[df["vol"] > 0]
        else:
            df = df.sort_values(["code", "date"])
            df = df.set_index(["code", "date"])
            df = df.groupby("code").apply(lambda x: x.ffill()).reset_index(level=0, drop=True)
            df = df.reset_index()

        if "is_limit_up" not in df.columns or df["is_limit_up"].isna().all():
            df = self._mark_price_limits(df)
        if "is_st" not in df.columns or df["is_st"].isna().all():
            df = self._mark_st(df)

        if exclude_st and not self.is_synthetic:
            st_mask = df["is_st"].fillna(False).astype(bool)
            df = df[~st_mask]

        df = df.dropna(subset=["close"])

        logger.info(f"清洗完成，最终 {len(df)} 行数据")
        return df.sort_values(["date", "code"]).reset_index(drop=True)

    # ------------------------------------------------------------------
    # 财务数据 / 估值数据（v3 扩展：统一标准 schema + 降级链）
    # ------------------------------------------------------------------

    # 标准 schema 字段（与 base_data_provider.BaseDataProvider.get_financial 一致）
    # P0-1 PIT 契约：末尾追加 disclosure_date（披露日）
    _FINANCIAL_STANDARD_COLS = [
        "code",
        "report_date",
        "pe_ttm",
        "pb",
        "ps_ttm",
        "dv_ratio",
        "roe",
        "roa",
        "gross_margin",
        "net_margin",
        "revenue_growth",
        "profit_growth",
        "debt_ratio",
        "current_ratio",
        "quick_ratio",
        "ocf",
        "industry",
        "name",
        "disclosure_date",
    ]

    def financial_data_sources(self) -> List[str]:
        """财务取数专用降级链（P0-2，2026-10-17）→ 委托模块级 _financial_data_sources。"""
        return _financial_data_sources(self.data_sources)

    def _try_fetch_financial_with_fallback(
        self,
        symbols: List[str],
        report_date: str,
        fields: List[str] | None = None,
        purpose: str = "financial",
    ) -> pd.DataFrame:
        """
        财务数据版本的降级链拉取。复用 _should_fallback 决策逻辑，
        但调用 provider.get_financial 而非 get_daily。

        与 _try_fetch_with_fallback 的区别：
        - 不走模拟数据兜底（财务数据合成无意义）
        - 全部源都失败/为空时返回空 DataFrame

        P0-1（2026-10-17）**字段级合并**：不再「首个非空源即 return」。累计每个源的
        返回帧，最后按 code 归并、每个字段取第一个非空值（_coalesce_financial_frames）；
        只要还有约定字段缺值就继续往下一源补齐。旧逻辑下「返回了一行只有估值、9 项
        财务指标全 None 的帧」会被当成取数成功而停链——正是本次缺陷的根因形态。

        P0-2（2026-10-17）purpose：
        - "financial"：走财务专用链（baostock 降尾，见 financial_data_sources）
        - "valuation"：按 data_sources 原序（baostock 的日线衍生估值是无 Token 环境下
          的最后一道兜底，不该被降尾）
        """
        chain = _financial_data_sources(self.data_sources) if purpose == "financial" else list(self.data_sources)
        tried_backends: List[str] = []
        last_errors: Dict[str, str] = {}
        frames: List[pd.DataFrame] = []
        contributors: List[str] = []
        providers: Dict[str, Any] = {}

        for idx, backend in enumerate(chain):
            tried_backends.append(backend)
            # 切换 provider
            if idx > 0 or getattr(self, "backend", None) != backend:
                logger.info(f"切换到数据源: {backend}（财务数据链路: {' → '.join(tried_backends)}）")
                try:
                    self.provider = _load_adapter(backend, **self._websearch_extra_kwargs(backend))
                    self.backend = backend
                except Exception as e:
                    last_errors[backend] = f"初始化失败: {e}"
                    logger.warning(f"切换到 {backend} 失败: {e}，尝试下一个")
                    continue
            # 记账：合并完成后要把 provider 语义复位到首个贡献源（见函数末尾）
            providers[backend] = self.provider

            try:
                logger.info(f"使用数据源 {backend} 获取 {len(symbols)} 只股票的财务数据 (report_date={report_date})")
                df = self.provider.get_financial(symbols, report_date, fields or [])
                if df is not None and not df.empty:
                    frames.append(df)
                    contributors.append(backend)
                    self.is_synthetic = False
                    missing = _missing_financial_fields(frames, fields)
                    if not missing:
                        if len(contributors) > 1:
                            logger.info(f"✓ 财务字段经 {' → '.join(contributors)} 合并补齐，共 {len(df)} 行")
                        break
                    logger.info(
                        f"数据源 {backend} 返回 {len(df)} 行，但字段 {missing} 仍缺值，"
                        f"继续向下一源补齐（链路: {' → '.join(tried_backends)}）"
                    )
                    continue
                else:
                    last_errors[backend] = "返回空数据"
                    logger.warning(f"数据源 {backend} 财务数据返回空，尝试下一个源")
                    continue
            except Exception as e:
                msg = getattr(e, "message", str(e))
                last_errors[backend] = f"{type(e).__name__}: {msg}"

                if self._should_fallback(backend, e):
                    reason = DATA_FALLBACK_RULES.get(backend, {}).get("downgrade_reason", "")
                    logger.warning(f"数据源 {backend} 触发【{reason or type(e).__name__}】（{msg}），自动降级")
                    continue

                if isinstance(e, DataSourceError):
                    logger.error(f"数据源 {backend} 错误（{msg}），不切换")
                else:
                    logger.error(f"数据源 {backend} 未知异常（{msg}），不切换")
                raise

        if not frames:
            # 走完整个降级链仍失败：财务数据不走模拟兜底，直接返回空
            logger.error(f"财务数据降级链 {chain} 中所有数据源都失败或返回空。已尝试: {' → '.join(tried_backends)}")
            for k, v in last_errors.items():
                logger.error(f"  • {k}: {v}")
            return pd.DataFrame(columns=self._FINANCIAL_STANDARD_COLS)

        merged = _coalesce_financial_frames(frames)
        # 语义复位：合并后最后被加载的源未必是数据的主要来源，沿用会让
        # metadata.active_backend / data_source_usage 指错源（==误导排障方向）。
        # 复用循环里已构造好的 provider 回填，不再二次 _load_adapter（免重复握手）。
        self.backend = contributors[0]
        self.provider = providers[contributors[0]]
        return merged

    def fetch_financial(
        self,
        symbols: List[str],
        report_date: str,
        fields: List[str] | None = None,
    ) -> pd.DataFrame:
        """
        获取财务数据，返回统一标准 schema 的 DataFrame。

        走与 fetch_and_clean 相同的降级链（westock → local），
        每个源的 get_financial 实现负责把原始字段映射到标准 schema。

        参数:
            symbols: 股票代码列表，如 ['000001.SZ', '600000.SH']
            report_date: 报告期，如 '20240930' 或 '2024-09-30'
            fields: 可选，需要返回的字段列表（code/report_date 始终保留）；
                    为 None 时返回完整标准 schema。

        返回:
            DataFrame，每行一只股票一个报告期，标准字段:
            code, report_date, pe_ttm, pb, ps_ttm, dv_ratio,
            roe, roa, gross_margin, net_margin,
            revenue_growth, profit_growth,
            debt_ratio, current_ratio, quick_ratio, ocf,
            industry, name
            全部源都失败时返回空 DataFrame（不抛异常）。
        """
        if not symbols:
            logger.warning("fetch_financial: symbols 为空")
            return pd.DataFrame(columns=self._FINANCIAL_STANDARD_COLS)

        try:
            df = self._try_fetch_financial_with_fallback(symbols, report_date, fields)
        except Exception as e:
            logger.error(f"fetch_financial 拉取失败: {e}")
            # P1（2026-10-16）：失败原因写入留痕（CEO 指定位置）。旧行为仅
            # logger.error + 返回空表——result.json 无 errors，用户只看到
            # 「暂无数据」，分不清源故障与真无数据（报告 §4.1/§6）。
            self._record_fetch_warning({"data_type": "financial", "stage": "fetch_financial", "error": str(e)})
            return pd.DataFrame(columns=self._FINANCIAL_STANDARD_COLS)

        if df.empty:
            return df

        # 保证列顺序与标准 schema 一致（缺失列补 NaN）
        for col in self._FINANCIAL_STANDARD_COLS:
            if col not in df.columns:
                df[col] = None
        df = df[self._FINANCIAL_STANDARD_COLS]

        # 如果调用方指定了 fields，按需过滤列
        # P0-1 PIT 契约：code/report_date/disclosure_date 始终保留
        if fields:
            keep = ["code", "report_date", "disclosure_date"] + [
                f for f in fields if f in self._FINANCIAL_STANDARD_COLS
            ]
            keep = list(dict.fromkeys(keep))
            df = df[keep]

        return df.reset_index(drop=True)

    def fetch_valuation(
        self,
        symbols: List[str],
        trade_date: str,
    ) -> pd.DataFrame:
        """
        获取指定交易日的估值数据（PE/PB/PS/股息率）。

        复用各适配器的 get_financial 实现：
        - Tushare: pro.daily_basic(trade_date=...)
        - AkShare: ak.stock_a_indicator_lg() 取最近一条
        - BaoStock: 不直接提供估值，留空

        参数:
            symbols: 股票代码列表
            trade_date: 交易日期，如 '20240930' 或 '2024-09-30'

        返回:
            DataFrame，列: code, trade_date, pe_ttm, pb, ps_ttm, dv_ratio
            全部源失败时返回空 DataFrame。
        """
        val_cols = ["code", "trade_date", "pe_ttm", "pb", "ps_ttm", "dv_ratio"]

        if not symbols:
            logger.warning("fetch_valuation: symbols 为空")
            return pd.DataFrame(columns=val_cols)

        # 复用财务数据降级链，传入估值相关字段
        try:
            df = self._try_fetch_financial_with_fallback(
                symbols=symbols,
                report_date=trade_date,
                fields=["pe_ttm", "pb", "ps_ttm", "dv_ratio"],
                # 估值链不套用财务降尾：baostock 的日线衍生估值（peTTM/pbMRQ/psTTM）
                # 是无 Token 环境下的最后一道兜底。
                purpose="valuation",
            )
        except Exception as e:
            logger.error(f"fetch_valuation 拉取失败: {e}")
            # P1（2026-10-16）：同 fetch_financial，失败原因入留痕
            self._record_fetch_warning({"data_type": "valuation", "stage": "fetch_valuation", "error": str(e)})
            return pd.DataFrame(columns=val_cols)

        if df.empty:
            return pd.DataFrame(columns=val_cols)

        # 把 report_date 重命名为 trade_date，仅保留估值字段
        out = pd.DataFrame()
        out["code"] = df["code"] if "code" in df.columns else None
        out["trade_date"] = df["report_date"] if "report_date" in df.columns else trade_date.replace("-", "")
        for col in ["pe_ttm", "pb", "ps_ttm", "dv_ratio"]:
            out[col] = df[col] if col in df.columns else None

        return out[val_cols].reset_index(drop=True)

    def _mark_price_limits(self, df: pd.DataFrame) -> pd.DataFrame:
        """根据涨跌幅标记涨跌停"""
        if "change_pct" not in df.columns:
            return df
        limit_up = df["change_pct"] >= 9.9
        limit_down = df["change_pct"] <= -9.9
        df["is_limit_up"] = limit_up
        df["is_limit_down"] = limit_down
        return df

    def _mark_st(self, df: pd.DataFrame) -> pd.DataFrame:
        """标记ST股票"""
        if "is_st" in df.columns and not df["is_st"].isna().all():
            return df
        try:
            stock_list = self._get_stock_list()
            if not stock_list.empty and "is_st" in stock_list.columns:
                st_codes = stock_list[stock_list["is_st"].fillna(False).astype(bool)]["code"].tolist()
                df["is_st"] = df["code"].isin(st_codes)
            else:
                df["is_st"] = False
        except Exception:
            df["is_st"] = False
        return df

    def save_data(self, df: pd.DataFrame, path: str):
        """保存数据到文件（**原子写**，R1）。

        为何必须原子写（实测，非理论）：
            4 线程 × 30 次并发写同一路径的 parquet，非原子写下 120 次读取
            中 **105 次异常**（OSError / ArrowInvalid —— 读到半截文件）。
            改为原子写后 **0 次损坏**。

            更严重的是：DATA 产物的**半截文件本身是自洽的**（能解析、行数
            对得上），master 引擎的任务指纹**只在读缓存时校验**，
            覆盖完成后读到的文件自洽 → 指纹必然匹配 → **读到脏数据却无任何告警**。
            这正是 run2「元数据声称 2420 行 / 5 标的，产物实为 260 行 / 2 标的」
            能一路走到报告层的原因之一。

        sql 分支为何不原子化：
            `to_sql` 写入数据库表，原子性由数据库事务保证，不适用文件级
            tmp+replace；强行包装反而会破坏 append 语义。
        """
        if DATA_FORMAT == "parquet":
            # 延迟导入 + 路径解析：多个 scripts 包下包名导入不可靠
            from scripts.atomic_io import load_atomic_io

            load_atomic_io().write_atomic(path, lambda p: df.to_parquet(p, index=False))
        elif DATA_FORMAT == "csv":
            from scripts.atomic_io import load_atomic_io

            load_atomic_io().write_atomic(path, lambda p: df.to_csv(p, index=False))
        elif DATA_FORMAT == "sql":
            from sqlalchemy import create_engine

            engine = create_engine(os.environ.get("QUANT_DB_URL", "sqlite:///quant.db"))
            df.to_sql("daily", engine, if_exists="append", index=False)
        else:
            raise ValueError(f"不支持的存储格式: {DATA_FORMAT}")
        logger.info(f"数据已保存至 {path}")

    # ── local 缓存增量更新（REQ-2026-08-16 优化：增量优先 + 修正感知）────
    # 序列类数据（daily/market_kline/financial/financial_report）保留旧缓存，
    # 仅联网拉取缓存截止日之后的缺失区间并合并；快照类维持整取。
    # 修正感知：meta 记录复权口径与数据指纹，重叠窗口数值跳变则回退全量重取。
    # 逻辑集中复用 scripts.cache_incremental 的纯函数；本方法只负责编排与 IO。
    def _read_cached_series(self, data_type: str, symbol: str) -> tuple[pd.DataFrame | None, dict]:
        """读取已落盘的序列类缓存（不触发 TTL 删除，供增量合并用）。"""
        from scripts.config import CACHE_DIR, cache_meta_path

        try:
            import os

            p = os.path.join(CACHE_DIR, data_type, f"{symbol}.parquet")
            if not os.path.exists(p):
                return None, {}
            import json

            meta = {}
            mp = cache_meta_path(p)
            if os.path.exists(mp):
                try:
                    # with 关闭句柄：原写法 open(...).read() 留下的文件对象要等 GC
                    # 才回收，触发 ResourceWarning（unclosed file）。
                    with open(mp, encoding="utf-8") as _mf:
                        meta = json.load(_mf)
                except Exception:  # noqa
                    meta = {}
            df = pd.read_parquet(p)
            return df, meta
        except Exception as e:  # noqa
            logger.debug("读取旧缓存失败（忽略，走全量）: %s", e)
            return None, {}

    @staticmethod
    def _safe_max_date(df: pd.DataFrame | None) -> str:
        """取 DataFrame 的 date 列最大日期（字符串 YYYY-MM-DD），空则回 '未知'。

        用于 P0-3「回退至最近交易日 X」的用户可见文案，避免把内部日期对象
        直接拼进日志/告警造成格式不可控。
        """
        if df is None or df.empty or "date" not in getattr(df, "columns", []):
            return "未知"
        try:
            _max = pd.to_datetime(df["date"]).max()
            return _max.strftime("%Y-%m-%d") if _max is not None and not pd.isna(_max) else "未知"
        except Exception:  # noqa: BLE001
            return "未知"

    def _maybe_incremental(
        self,
        data_type: str,
        symbols: List[str],
        start_date: str,
        end_date: str,
        adjust: str = ADJUST_MODE,
        report_date: str | None = None,
    ) -> tuple[pd.DataFrame | None, bool]:
        """尝试增量取数；返回 (合并后完整 DataFrame 或 None, 是否走了增量)。

        返回 None 第一元素表示「不应走增量」（开关关/非序列/无旧缓存/口径变化/已覆盖/
        检测到修正）→ 调用方按原整取路径处理。
        """
        from scripts.config import CACHE_INCREMENTAL, CACHE_DIR
        from scripts.cache_incremental import (
            is_series_type,
            plan_incremental,
            correction_detected,
            merge_incremental,
        )

        if not CACHE_INCREMENTAL or not is_series_type(data_type):
            return None, False

        # 聚合各标的旧缓存（序列类按标的分文件）
        old_frames = []
        for sym in symbols:
            old_df, meta = self._read_cached_series(data_type, sym)
            if old_df is None or old_df.empty:
                # 任一标的有缺口 → 该 data_type 整体走全量（避免跨标的合并歧义）
                return None, False
            old_frames.append(old_df)
        if not old_frames:
            return None, False
        old_df = pd.concat(old_frames, ignore_index=True)

        meta0 = self._read_cached_series(data_type, symbols[0])[1]
        plan = plan_incremental(data_type, meta0, start_date, end_date, adjust, incremental_enabled=True)
        if plan is None:
            return None, False

        # 仅拉取 [plan, end_date] 缺失区间
        logger.info("[增量更新] %s 仅拉取 %s ~ %s 缺失区间", data_type, plan, end_date)
        if data_type == "daily":
            new_df = self.fetch_and_clean(
                symbols=symbols,
                start_date=plan,
                end_date=end_date,
                adjust=adjust,
                external_data=None,
                override_start=plan,
            )
        else:
            new_df, _ = self.fetch_by_type(
                data_type=data_type,
                symbols=symbols,
                start_date=plan,
                end_date=end_date,
                report_date=report_date,
                override_start=plan,
            )

        # P0-3（REQ-2026-1017 开发者反馈）：非交易日 / 受限网络 / websearch 兜底缺位时，
        # 缺失区间取数会返回空。此时**不能**走「修正感知 → 回退全量重取」（全量同样
        # 会失败，反而把「暂无数据」伪装成硬异常并抬到退出码 3）。正确处置：直接回退到
        # 本地已有最近可得交易日数据（old_df），并记一条用户可见告警，让下游报告/结果
        # JSON 呈现「今日无交易数据，已回退至最近交易日 X」而非裸「暂无数据」。
        if new_df is None or new_df.empty:
            _max_date = self._safe_max_date(old_df)
            _msg = f"今日无交易数据（缺失区间取数失败），已回退至最近交易日 {_max_date}"
            self._record_fetch_warning(
                {
                    "data_type": data_type,
                    "stage": "incremental_fallback",
                    "level": "warning",
                    "kind": "no_trading_data",
                    "message": _msg,
                    "fallback_date": _max_date,
                }
            )
            logger.warning("[增量更新] %s %s", data_type, _msg)
            return old_df, True

        # 修正感知：重叠窗口数值跳变 → 回退全量
        if correction_detected(old_df, new_df, data_type):
            logger.warning("[增量更新] %s 检测到上游修正，回退全量重取", data_type)
            return None, False

        merged = merge_incremental(old_df, new_df, data_type)
        logger.info(
            "[增量更新] %s 合并完成：旧 %d + 新 %d → %d 行",
            data_type,
            len(old_df),
            len(new_df) if new_df is not None else 0,
            len(merged),
        )
        return merged, True

    # ── local 缓存写回（REQ-2026-08-16：「买菜放冰箱」）────────────
    # 联网取数成功后，按数据项粒度同步写一份到 CACHE_DIR/{data_type}/{symbol}.parquet
    # （全局类型用 all.parquet），供后续查询本地命中、不再联网。
    # 受 CACHE_WRITE_BACK 开关控制；仅落数据，绝不写 token/敏感信息。
    def write_cache(self, data_type: str, symbols: List[str], df: pd.DataFrame, adjust: str | None = None) -> None:
        """把取数结果按数据项粒度写回 local 缓存目录。

        adjust: 复权口径（qfq/hfq/''），用于增量更新的修正感知比对。
        """
        from scripts.config import (
            CACHE_WRITE_BACK,
            CACHE_DIR,
            GLOBAL_CACHE_TYPES,
            write_cache_meta,
        )
        from scripts.cache_incremental import compute_data_signature, cached_end_date

        if not CACHE_WRITE_BACK or df is None or df.empty:
            return
        if data_type in GLOBAL_CACHE_TYPES:
            sym_keys = ["all"]
        else:
            # 优先用 DataFrame 内的 code 列（与落盘契约一致），无则回退入参 symbols
            if "code" in getattr(df, "columns", []):
                sym_keys = [str(c) for c in df["code"].dropna().unique().tolist()]
            else:
                sym_keys = [str(s) for s in symbols]
            if not sym_keys:
                sym_keys = ["all"]

        for sym in sym_keys:
            type_dir = os.path.join(CACHE_DIR, data_type)
            try:
                os.makedirs(type_dir, exist_ok=True)
                cpath = os.path.join(type_dir, f"{sym}.parquet")
                self.save_data(
                    df if len(sym_keys) == 1 else df[df["code"].astype(str) == sym] if "code" in df.columns else df,
                    cpath,
                )
                # 增量更新 meta：记录复权口径、缓存截止日、数据指纹（无 token/敏感信息）
                end_ts = cached_end_date(df, data_type)
                write_cache_meta(
                    cpath,
                    adjust=adjust,
                    cached_end=end_ts.strftime("%Y-%m-%d") if end_ts is not None else None,
                    data_signature=compute_data_signature(df, data_type)
                    if data_type in ("daily", "market_kline", "financial", "financial_report")
                    else None,
                )
                logger.info(f"[缓存写回] {data_type}/{sym}.parquet 已写入 ({len(df)} 行)")
            except Exception as e:  # noqa: F841  写回失败不阻断主线（异常对象仅用于日志）
                logger.warning(f"[缓存写回] {data_type}/{sym}.parquet 写入失败（忽略）: {e}")


def _latest_report_period(end_date: str) -> str:
    """返回 end_date 之前最近一个**已完结**季度末（YYYYMMDD）；空/非法输入返回 ""。

    用途（P0-2，2026-10-16）：用户意图含基本面但未显式指定报告期时
    ``ctx.metadata["report_date"]`` 为 None/空——旧行为下 financial 回落到
    ``start_date``（意图层默认 today-5y）拉到 5 年前陈旧报告期，shareholder
    更直接得空串；两者都让基本面报告失真/空壳。本函数把缺失报告期回退到
    end_date 所在最近已完结季度末，保证「截至 end_date 的最新财报期」语义。

    为何不直接回落 end_date：baostock 财务接口按 (year, quarter) 查询，
    ``_quarter_from_period("2026-10-16")`` → Q4，而 Q4 当日尚未完结、上游
    无数据可返回；2026-10-16 的最近已完结季度末是 20260930。

    映射（**季度末当日算已完结**）：取「<= end_date 的最大季度末」——
    01-01~03-30 → 上年 1231；03-31 → 当年 0331；04-01~06-29 → 当年 0331；
    06-30 → 当年 0630；07-01~09-29 → 当年 0630；09-30 → 当年 0930；
    10-01~12-30 → 当年 0930；12-31 → 当年 1231。
    容忍 ``YYYY-MM-DD`` 与 ``YYYYMMDD`` 两种形态；空串/非真实日期/月份
    越界 → ""（交由上游既有兜底，不猜日期）。
    """
    if not end_date:
        return ""
    s = str(end_date).strip().replace("-", "")
    if len(s) != 8 or not s.isdigit():
        return ""
    year, month, day = int(s[:4]), int(s[4:6]), int(s[6:8])
    # 真实性校验（拒 2026-02-30 这类不存在日期，避免静默映射到错误季度）
    try:
        _date(int(s[:4]), int(s[4:6]), int(s[6:8]))
    except ValueError:
        return ""
    target = f"{year:04d}{month:02d}{day:02d}"
    candidates = [f"{year}0331", f"{year}0630", f"{year}0930", f"{year}1231"]
    if year > 1:
        candidates.append(f"{year - 1}1231")
    valid = [c for c in candidates if c <= target]
    return max(valid) if valid else ""


def run(ctx) -> Dict[str, Any]:
    """
    data-engine 的 run 函数
    由 jingnitrader 调度

    参数:
        ctx: Context 对象，需包含:
            - stock_pool: list
            - start_date: str
            - end_date: str
            - external_data: dict (可选，系统内置工具提供的数据)
            - 可选: artifacts 已有产物路径可跳过
            - 可选: data_sources: List[str] (用户自定义降级链)
            - 可选: web_search_fn: Callable (agent 注入的搜索函数)

    返回:
        {
            "success": bool,
            "artifact_path": str,
            "metadata": dict,
            "error": str
        }
    """
    try:
        # 强制刷新感知（GAP 修复，与 master 引擎第 440 行一致）：
        # 组合优化/绩效归因定时刷新需要重拉最新行情，若这里只看
        # ctx.get_artifact("DATA") 是否存在就短路，会拿到旧数据。
        _force = os.environ.get("QUANT_FORCE_REFRESH", "").lower() in ("1", "true", "yes")
        existing = ctx.get_artifact("DATA")
        if existing and os.path.exists(existing) and not _force:
            # ── 缓存短路**必须先过 A4/R2**（2026-08-29 补，缺口 2）────────
            # 原实现直接 return success=True，绕过了下方 L1454/L1481 的
            # A4（元数据/产物一致性）与 R2（合成数据）两道阻断。
            #
            # 这正是 2026-08-28 run2 事故的**确切执行形态**：
            #   DATA 产物已存在（被并发进程的合成兜底数据覆盖）
            #   → run() 走缓存短路 → 不校验、直接放行
            #   → 下游拿到合成数据，绩效全 0 且静默渲染。
            # 即：只修写入侧的 A4/R2 **挡不住重复运行的场景**——
            # 污染产物一旦落盘，之后每一次带缓存的运行都会放行它。
            #
            # 处置：短路分支同样执行 R2（来源校验）。A4 在此处**不适用**：
            #   A4 比对的是「本次声明的 rows vs 产物实际行数」，而短路分支
            #   根本没有本次声明值（没有新算出的 df），无从比对——
            #   语义上 A4 是「写入完整性」判据，缓存路径无写入，故不套用。
            #   R2 是「产物来源」判据，不依赖任何本次计算，完全适用。
            #
            # 失败语义：一律**阻断**（return success=False），与写入侧一致。
            # 合成数据冒充真实数据是 Critical 级，缓存路径不得成为后门。
            _r2_cache = verify_source_consistency(
                artifact_path=existing,
                declared_synthetic=None,  # 无本次声明，交由产物自证
            )
            if _r2_cache["status"] != "pass":
                logger.error(f"R2 合成数据校验失败（缓存短路路径），阻断管线: {_r2_cache['reason']}")
                return {
                    "success": False,
                    "artifact_path": "",
                    "metadata": {
                        "source": "cache",
                        **build_provenance_metadata(_r2_cache),
                    },
                    "error": f"synthetic_data_blocked_cache: {_r2_cache['reason']}",
                }
            logger.info(f"R2 合成数据校验通过（缓存短路路径）: {_r2_cache['reason']}")
            return {
                "success": True,
                "artifact_path": existing,
                "metadata": {"source": "cache", **build_provenance_metadata(_r2_cache)},
                "error": "",
            }

        external = ctx.external_data if ctx.external_data else None
        if external and external.get("daily") is not None:
            logger.info(f"检测到外部数据源: {external.get('source', 'unknown')}")

        # 从 context 获取可选参数
        data_sources = getattr(ctx, "data_sources", None)
        web_search_fn = None
        if hasattr(ctx, "external_data") and isinstance(ctx.external_data, dict):
            web_search_fn = ctx.external_data.get("web_search_fn")

        engine = DataEngine(
            data_sources=data_sources,
            web_search_fn=web_search_fn,
        )

        # 产物输出目录：优先显式覆盖，否则跟随 QUANT_WORK_DIR（任务隔离）。
        #
        # 原实现 `os.environ.get("QUANT_DATA_DIR", "./workspace/data")` 的兜底值
        # 是**相对常量**，与 QUANT_WORK_DIR 完全脱钩。后果：多任务并发/串行时
        # 所有任务写入同一个 ./workspace/data/cleaned_data.parquet，相互覆盖。
        #
        # 实测事故（2026-08-28，5 组 e2e 端到端）：run2 的 DATA 阶段产物为
        # 260 行 / 2 标的 / 2024-01-01~2024-06-28，而其 summary.md 自述
        # rows=2420 / symbols_count=5 / 2023-01-03~2024-12-31 —— 元数据与实际
        # 落盘内容矛盾。根因即本行：run2 拿到的是共享路径上的陈旧内容，
        # 下游 FACTOR/MODEL/BACKTEST 全部基于该污染数据计算（因子类别退化为
        # 仅 financial+valuation，动量/技术类被跳过，回测 0 成交、绩效全 0）。
        #
        # 与同目录 CACHE_DIR 的口径保持一致（scripts/config.py:130 已用
        # `os.path.join(_WORK_DIR, "data_cache")`），此处同样纳入 QUANT_WORK_DIR。
        # 环境变量优先级不变：QUANT_DATA_DIR > QUANT_WORK_DIR/../data > ./workspace/data。
        # R4：未设 QUANT_WORK_DIR 时，兜底值经单一事实源解析，与其它引擎同口径。
        #   注意：路径统一只保证「写同一处」，**不保证写入互斥** ——
        #   R4 解决「多任务默认共写」，R1（原子写）解决「并发撕裂」，两者互补。
        from scripts.atomic_io import load_atomic_io

        output_dir = os.environ.get("QUANT_DATA_DIR") or load_atomic_io().resolve_under_work_dir("data")
        os.makedirs(output_dir, exist_ok=True)

        # ============================================================
        # 指数→成分股展开（P1-3 方案C，2026-10-15 CEO 批准）
        # 意图层只打标不取数（parse_intent 零网络纪律）；展开在此执行：
        # 池全部条目为已知指数代码 → 成分股清单回写 ctx.stock_pool。
        # 放在大池告警之前：告警与后续拉数都按展开后口径。
        # 失败 fail-open（保留原池+告警），不改变阶段成败语义。
        # ⚠️ 接线层双重防御（2026-10-15 全量测试抓出后补）：
        #   ① 展开属**增强功能**，任何意外异常不得击穿取数主链路（try/except）；
        #   ② 返回值须是 dict 才写 metadata（防 mock/异构实例返回非 dict
        #      被真值判定放进 metadata，污染下游 JSON 序列化——实测
        #      test_run_contract 以 mock DataEngine 跑 run() 抓出此面）。
        # ============================================================
        try:
            _index_ctx = engine._expand_index_pool(ctx)
        except Exception as _idx_e:  # noqa: BLE001 - 增强功能不阻断主链路
            logger.warning(f"[指数展开] 接线层意外异常（不阻断）: {type(_idx_e).__name__}: {_idx_e}")
            _index_ctx = {}
        if isinstance(_index_ctx, dict) and _index_ctx:
            ctx.metadata["index_context"] = _index_ctx

        # ============================================================
        # 账本驱动分流（P1-4 方案C：A+B，2026-10-15 CEO 批准）
        # 背景：归因/执行监控场景空池 → 退化拉全市场 ~8999 只 → westock
        # 批量上限/baostock 限流 → DATA 硬失败（主调度器对 DATA 失败
        # success=False+break）→ EXECUTION 降级与 REPORT skip 根本没机会跑。
        # 而降级契约链（EXECUTION 0 成交 → REPORT NO_FILL_IN_WINDOW）早已
        # 完备——唯一堵点是 DATA 先硬失败。分流收敛在 DATA 单点：
        #   账本驱动 + 空池 + 有账本 → 方案 A：账本派生池（历史成交标的，
        #     去重有界 ≤500），写回 ctx.stock_pool 走既有拉数链路（分批已备）；
        #   账本驱动 + 空池 + 无账本 → 方案 B：不发行情请求，产出显式
        #     ledger_only 产物（空面板 + metadata.data_skipped 声明），
        #     FACTOR 对空产物报「数据为空」→ 主调度器 DEGRADED+continue
        #     （FACTOR/PORTFOLIO 失败不中止管线，L1765-1797 实测），后续
        #     EXECUTION 0 成交降级 → REPORT W3 skip 全链既有契约接通。
        # 阴性对照（测试钉住）：非账本驱动 + 空池 = 现行为不变（全市场+告警）。
        # 显式性纪律：两个分支都留痕（metadata + 日志），不得静默放行。
        # ============================================================
        _ledger_driven = bool((getattr(ctx, "metadata", None) or {}).get("ledger_driven"))
        if _ledger_driven and not list(getattr(ctx, "stock_pool", None) or []):
            _lp = extract_pool_from_ledger()
            if _lp["codes"]:
                # ── 方案 A：账本派生池 ──
                ctx.stock_pool = list(_lp["codes"])
                ctx.metadata["pool_source"] = "ledger_derived"
                ctx.metadata["ledger_pool_info"] = {
                    "n_records": _lp["n_records"],
                    "n_codes": len(_lp["codes"]),
                    "ledger_path": _lp.get("ledger_path", ""),
                }
                logger.info(
                    "[账本派生池] 账本驱动 + 空池 → 以账本历史成交标的为股票池：%d 只（%d 条成交记录），走既有拉数链路",
                    len(_lp["codes"]),
                    _lp["n_records"],
                )
            else:
                # ── 方案 B：纯账本跳过（显式 ledger_only 形态）──
                # 为何 DATA 仍 success=True：主调度器对 DATA 失败硬停止
                # （engine.py L1798-1801，HEAD 实测）——success=False 会让
                # EXECUTION 降级与 REPORT skip 永远没机会跑，等于把既有
                # 契约链重新堵死。「跳过」的显式性由 metadata.data_skipped
                # 声明 + 产物留痕承担，不靠 success=False 表达。
                logger.warning(
                    "[账本驱动] 账本驱动 + 空池 + 无可用账本（%s）→ "
                    "跳过行情拉取，产出 ledger_only 产物（FACTOR 将按空数据"
                    "降级，EXECUTION 走 0 成交降级，REPORT 按 W3 契约 skip）",
                    _lp["reason"],
                )
                _empty_df = pd.DataFrame(
                    {c: pd.Series(dtype="float64") for c in ("open", "high", "low", "close", "volume")}
                )
                _empty_df["code"] = pd.Series(dtype="object")
                _empty_df["date"] = pd.Series(dtype="object")
                _artifact_path = os.path.join(output_dir, "cleaned_data.parquet")
                _empty_df.to_parquet(_artifact_path, index=False)
                _metadata = {
                    "rows": 0,
                    "symbols_count": 0,
                    "date_range": "",
                    "data_source": "ledger_only",
                    "active_backend": "none",
                    "is_synthetic": False,
                    "fallback_chain": [],
                    "data_source_usage": {},
                    # P1-4 显式声明：跳过行情拉取是账本驱动分流的结果，
                    # 不是静默失败。下游（REPORT/归因）据此区分
                    # 「无账本」与「有账本但窗口无成交」。
                    "data_skipped": "ledger_driven",
                    "ledger_skip_reason": _lp["reason"],
                }
                return {"success": True, "artifact_path": _artifact_path, "metadata": _metadata, "error": ""}

        # ============================================================
        # 大股票池前置提示（2026-10-13 部署机实测）。只告警不阻断。
        # ============================================================
        _pool_n = len(list(ctx.stock_pool or []))
        if _pool_n == 0:
            logger.warning(
                "未指定股票池（=全市场拉数，实测约 8995 只）：受 westock %d 只/批与 "
                "baostock 服务端限流（实测错误码 10004006）约束，全量拉数可能极慢或失败。"
                "建议改用指数成分股上下文（如沪深300/中证500，主引擎已支持 000300.SH/000905.SH 池）"
                "或用 -c 传入缩减后的股票池",
                WESTOCK_BATCH_SIZE,
            )
        elif _pool_n > LARGE_POOL_WARN_THRESHOLD:
            logger.warning(
                "股票池规模 %d 只，超过 %d 只建议阈值：按 westock %d 只/批预计 %d 批，"
                "且 baostock 服务端有限流（实测错误码 10004006），拉数可能极慢或失败。"
                "建议改用指数成分股上下文（000300.SH/000905.SH）或用 -c 传入缩减后的股票池",
                _pool_n,
                LARGE_POOL_WARN_THRESHOLD,
                WESTOCK_BATCH_SIZE,
                -(-_pool_n // WESTOCK_BATCH_SIZE),
            )

        # ============================================================
        # v4: 按数据类型粒度独立降级，批量获取所有数据类型
        # ============================================================
        # 日线数据：优先外部数据，其次降级链
        if external and external.get("daily") is not None:
            df = engine.fetch_and_clean(
                symbols=ctx.stock_pool,
                start_date=ctx.start_date,
                end_date=ctx.end_date,
                adjust=ADJUST_MODE,
                external_data=external,
            )
        else:
            # 增量更新：有旧缓存则只拉缺失区间并合并；否则走原整取路径
            inc_df, used_inc = engine._maybe_incremental(
                data_type="daily",
                symbols=ctx.stock_pool,
                start_date=ctx.start_date,
                end_date=ctx.end_date,
                adjust=ADJUST_MODE,
            )
            if used_inc and inc_df is not None and not inc_df.empty:
                df = inc_df
            else:
                df = engine.fetch_and_clean(
                    symbols=ctx.stock_pool,
                    start_date=ctx.start_date,
                    end_date=ctx.end_date,
                    adjust=ADJUST_MODE,
                    external_data=None,
                )

        if df.empty:
            return {"success": False, "artifact_path": "", "metadata": {}, "error": "未获取到任何有效数据"}

        # 保存日线数据（主产物）
        path = os.path.join(output_dir, "cleaned_data.parquet")
        engine.save_data(df, path)
        # local 缓存写回：日线按标的交由 write_cache（含全局/分标的拆分）
        engine.write_cache("daily", ctx.stock_pool, df)

        data_source = "external" if external and external.get("daily") is not None else "native"
        metadata = {
            "rows": len(df),
            "symbols_count": df["code"].nunique(),
            "date_range": f"{df['date'].min().strftime('%Y-%m-%d')} ~ {df['date'].max().strftime('%Y-%m-%d')}",
            "data_source": data_source,
            "active_backend": engine.backend,
            "is_synthetic": engine.is_synthetic,
            "fallback_chain": engine.data_sources,
            "data_source_usage": {},
        }
        # P1-3：指数展开上下文随 metadata 流出（run_manifest/归档/披露同源）。
        # 未展开时无此键——不塞空对象，避免下游把「无键」与「展开失败」混读。
        # isinstance 判定与接线层同源（防 mock/异构返回污染 metadata）。
        if isinstance(_index_ctx, dict) and _index_ctx:
            metadata["index_context"] = _index_ctx

        # ============================================================
        # R3（2026-08-29）：元数据必须反映**产物**的真实来源
        # ============================================================
        # 上面的 is_synthetic 取自 engine.is_synthetic —— 那是**上游内存状态**，
        # 记录的是"拉取时的意图"。若产物落盘后被并发进程的合成数据覆盖
        # （2026-08-28 事故的确切形态），该值就会与产物真实内容脱节：
        # 元数据说 baostock 真实数据，产物其实是合成数据。
        #
        # 处置：落盘后**回读产物**，用产物自带的标记覆盖 is_synthetic。
        # 这样元数据与产物物理同源——无论谁覆盖了文件，元数据都跟着变。
        try:
            from scripts.synthetic_provenance import read_synthetic_marker

            _marker = read_synthetic_marker(path)
            if _marker is not None:
                metadata["is_synthetic"] = _marker
                metadata["is_synthetic_source"] = "artifact_marker"
                if _marker and not engine.is_synthetic:
                    logger.error(
                        "R3 来源矛盾：上游拉取成功但产物自述为合成数据——"
                        f"产物落盘后被覆盖（{path}）。元数据已按产物实际内容修正。"
                    )
            else:
                # 无标记：历史产物或真实数据。保留上游声明值，但标注来源，
                # 让审计者知道这个值是"声明"而非"自证"。
                metadata["is_synthetic_source"] = "upstream_declaration"
        except ImportError:
            metadata["is_synthetic_source"] = "upstream_declaration"

        # ============================================================
        # A4 判据（2026-08-29）：元数据 / 产物一致性**阻断**校验
        # ============================================================
        # 背景：2026-08-28 事故中，run2 的 DATA 产物落盘后被并发进程的
        # 合成兜底数据覆盖，而 metadata 在此处已由真实 baostock 拉取结果
        # 填充完毕（rows=2420 / symbols_count=5 / is_synthetic=False）。
        # 结果：元数据与产物来自**不同执行主体**，产物内容无法被元数据反映。
        # 该缺陷会反向掩盖自身——查 summary.md 会误判数据正常。
        #
        # 处置：**落盘后立即回读复核**，不一致即 FAIL 并中止管线（阻断，
        # 非告警）。理由：告警会被忽略，阻断不会；且本判据零误报
        # （正常路径下 metadata 即由同一 df 算出，必然严格相等）。
        #
        # 与 P0-2 质量门的职责划分：质量门校验「数据本身好不好」（缺失率/
        # PIT 违规/新鲜度）；A4 校验「落盘的是不是我们刚算的那个」。
        # 前者管内容质量，后者管写入完整性，二者正交、不可互相替代。
        # 校验函数已在模块顶层导入（见文件头部说明），此处直接调用。
        # 不用 try/except 包裹：A4 是**阻断项**，校验器不可用属于部署缺陷，
        # 应让错误暴露而非静默降级——静默降级会让本判据在最需要它的时候失效。
        a4 = verify_daily_artifact(
            artifact_path=path,
            declared_rows=metadata.get("rows"),
            declared_symbols=metadata.get("symbols_count"),
        )
        metadata.update(build_integrity_metadata(a4))
        if a4["status"] != "pass":
            logger.error(f"A4 元数据/产物一致性校验失败，阻断管线: {a4['reason']}")
            return {
                "success": False,
                "artifact_path": "",
                "metadata": metadata,
                "error": f"artifact_integrity_fail: {a4['reason']}",
            }
        logger.info(f"A4 元数据/产物一致性校验通过: {a4['reason']}")

        # ============================================================
        # R2（2026-08-29）：合成数据不得冒充真实数据 —— **阻断**
        # ============================================================
        # A4 保证「元数据与产物规模一致」，但它管不到**来源真不真**：
        # 若整个产物就是合成数据且与自身元数据自洽，A4 会放行。
        # R2 补上这一层：产物自带合成标记时，无论元数据多自洽，一律阻断。
        #
        # 为何阻断而非告警：合成数据是几何布朗运动生成的随机数，
        # 与其冒充的标的毫无关系。基于它算出的年化/夏普/回撤全是噪声，
        # 但在报告上呈现为格式合规的数字——**看似正常的错误数字比报错更危险**。
        # 且此类数据一旦流入下游，排查成本极高（2026-08-28 事故即如此）。
        r2 = verify_source_consistency(
            artifact_path=path,
            declared_synthetic=engine.is_synthetic,
        )
        metadata.update(build_provenance_metadata(r2))
        if r2["status"] != "pass":
            logger.error(f"R2 合成数据校验失败，阻断管线: {r2['reason']}")
            return {
                "success": False,
                "artifact_path": "",
                "metadata": metadata,
                "error": f"synthetic_data_blocked: {r2['reason']}",
            }
        logger.info(f"R2 合成数据校验通过: {r2['reason']}")

        # 获取补充数据类型（financial/capital_flow/dragon_tiger/shareholder）
        # 每种数据类型独立降级，互不影响
        report_date = getattr(ctx, "metadata", {}).get("report_date", "")
        # P0-2（2026-10-16）：报告期缺失回退。None/空时取 end_date 所在
        # 最近已完结季度末（_latest_report_period），保证基本面意图拿到
        # 截至 end_date 的最新财报期；不再回落到 start_date（意图层默认
        # today-5y，陈旧期——「看似正常的错误数字比报错更危险」）。
        # end_date 也为空时 _latest_report_period 返回 ""，维持旧兜底语义
        # （_build_kwargs_for_type 的 `report_date or start_date` 照旧生效）。
        report_date = report_date or _latest_report_period(getattr(ctx, "end_date", ""))
        if report_date:
            logger.info(f"financial/shareholder 补充取数报告期: {report_date}")
        # P0-1 PIT 契约：asof 取回测结束日期（防止未来披露数据进入下游）
        pit_asof = ctx.end_date.replace("-", "") if ctx.end_date else ""
        pit_warnings: list = []
        # P0-2 三态数据质量门：收集实际拉到的 supplementary DataFrame，供出口 gate.check 使用
        supplementary_dfs: Dict[str, pd.DataFrame] = {}
        # 见文件头 DEFAULT_SUPPLEMENTARY_TYPES 的接线纪律说明（注册 ≠ 接线）。
        _env_supp = os.environ.get("DATA_ENGINE_SUPPLEMENTARY_TYPES")
        supplementary_types = (
            [s.strip() for s in _env_supp.split(",") if s.strip()] if _env_supp else list(DEFAULT_SUPPLEMENTARY_TYPES)
        )
        for data_type in supplementary_types:
            meta = DATA_TYPES.get(data_type)
            if meta is None:
                continue
            try:
                # 增量更新：序列类（financial）有旧缓存则只拉缺失区间并合并
                inc_df, used_inc = engine._maybe_incremental(
                    data_type=data_type,
                    symbols=ctx.stock_pool,
                    start_date=ctx.start_date,
                    end_date=ctx.end_date,
                    adjust=ADJUST_MODE,
                    report_date=report_date,
                )
                if used_inc and inc_df is not None and not inc_df.empty:
                    sdf, sbackend = inc_df, engine.backend
                else:
                    sdf, sbackend = engine.fetch_by_type(
                        data_type=data_type,
                        symbols=ctx.stock_pool,
                        start_date=ctx.start_date,
                        end_date=ctx.end_date,
                        report_date=report_date,
                    )
                if sdf is not None and not sdf.empty:
                    # P2（2026-10-16）：行业列恒空时在结果 JSON 留痕。
                    # baostock 行业映射空 + westock/akshare 无行业字段 →
                    # 下游 factor-engine 回填 "UNKNOWN"（engine.py:557）；
                    # 此处把「源没给行业」显式记入 data_fetch_warnings，
                    # 与 P1 的取数失败留痕同通道透出，便于区分「漏填」。
                    if data_type == "financial" and "industry" in sdf.columns:
                        if (sdf["industry"].astype(str).str.strip() == "").all():
                            _w = getattr(engine, "data_fetch_warnings", None)
                            if isinstance(_w, list):
                                _w.append(
                                    {
                                        "data_type": "financial",
                                        "stage": "field_annotation",
                                        "field": "industry",
                                        "error": "行业映射为空（baostock 未返回；westock/akshare 适配器无行业字段），"
                                        "报告行业显示 UNKNOWN——源未提供，非漏填",
                                    }
                                )
                    # P0-1.3 PIT 出口扫描：财务数据保存前做 PIT 校验
                    if data_type == "financial" and pit_asof:
                        try:
                            from scripts.pit import scan_pit_warnings, pit_filter

                            warnings = scan_pit_warnings(sdf, pit_asof, table_name="financial")
                            if warnings:
                                pit_warnings.extend(warnings)
                                sdf = pit_filter(sdf, pit_asof)
                                logger.info(
                                    f"PIT 出口扫描：financial 表过滤后剩余 {len(sdf)} 行"
                                    f"（asof={pit_asof}，剔除 {len(warnings)} 行未来披露数据）"
                                )
                        except ValueError as ve:
                            logger.warning(f"PIT 出口扫描跳过（缺 disclosure_date 列）: {ve}")
                        except Exception as pit_e:
                            logger.warning(f"PIT 出口扫描异常（不阻断流程）: {pit_e}")
                    spath = os.path.join(output_dir, meta.artifact_filename)
                    engine.save_data(sdf, spath)
                    # local 缓存写回：按数据项粒度同步到 CACHE_DIR
                    engine.write_cache(data_type, ctx.stock_pool, sdf)
                    ctx.update_artifact(meta.artifact_key, spath)
                    metadata["data_source_usage"][data_type] = sbackend
                    # P0-2 收集实际拉到的 supplementary DataFrame，供出口 gate.check 使用
                    supplementary_dfs[data_type] = sdf
                    logger.info(f"{meta.display_name} 已落盘: {spath} (源: {sbackend})")
                else:
                    logger.info(f"{meta.display_name} 数据缺失（非必需，跳过）")
            except Exception as e:
                logger.warning(f"获取 {meta.display_name} 失败（非必需，跳过）: {e}")
                # P1（2026-10-16）：整型取数异常也留痕（含 fetch_by_type 未内捕的
                # 意外异常），与 fetch_by_type 内部的单源/全链留痕互补
                _w = getattr(engine, "data_fetch_warnings", None)
                if isinstance(_w, list):
                    _w.append({"data_type": data_type, "stage": "supplementary", "error": str(e)})

        # P1（2026-10-16）：取数失败留痕汇入 ctx.metadata + 返回 metadata
        # （结果 JSON 透出——logger 之外的第二通道，报告 §4.1「崩溃被静默
        # 吞掉」的修复终点）。isinstance 守卫：测试以 MagicMock 替身注入
        # DataEngine 时该属性非 list，直接跳过不炸（留痕本身不阻断主线）。
        _fetch_warnings = getattr(engine, "data_fetch_warnings", None)
        if isinstance(_fetch_warnings, list) and _fetch_warnings:
            if hasattr(ctx, "metadata") and isinstance(ctx.metadata, dict):
                ctx.metadata.setdefault("data_fetch_warnings", []).extend(_fetch_warnings)
            metadata.setdefault("data_fetch_warnings", []).extend(_fetch_warnings)
            for _fw in _fetch_warnings:
                logger.warning(
                    f"取数留痕[{_fw.get('data_type', '?')}/{_fw.get('stage', '?')}]: {_fw.get('error') or _fw}"
                )

        # P0-1.3 PIT 扫描结果写入 ctx.metadata 供下游参考
        if pit_warnings:
            if hasattr(ctx, "metadata") and isinstance(ctx.metadata, dict):
                ctx.metadata["pit_warnings"] = pit_warnings
            metadata["pit_warnings"] = pit_warnings
            logger.warning(f"PIT 扫描汇总：共 {len(pit_warnings)} 条 PIT 违规记录，已写入 ctx.metadata['pit_warnings']")

        metadata["data_source_usage"]["daily"] = engine.backend

        # ============================================================
        # P0-2 三态数据质量门：出口校验（PRD P0-2.5）
        # ============================================================
        # 构造 tables 字典：daily（主产物）+ 实际拉到的 supplementary
        # 别名（cleaned_data/financial/capital_flow/...）会在 gate 内部归一为 PRD 标准名
        tables_for_gate = {"daily": df}
        tables_for_gate.update(supplementary_dfs)
        try:
            from scripts.quality_gate import DataQualityGate

            gate = DataQualityGate(core_required=["daily"])
            verdict = gate.check(
                tables=tables_for_gate,
                asof=pit_asof or "20240101",
                pit_warnings=pit_warnings,
            )
            verdict_dict = verdict.to_dict()
            if hasattr(ctx, "metadata") and isinstance(ctx.metadata, dict):
                ctx.metadata["data_quality"] = verdict_dict
            metadata["data_quality"] = verdict_dict

            if verdict.mode == "abort":
                logger.error(f"数据质量 abort: {verdict.reason}")
                return {
                    "success": False,
                    "artifact_path": "",
                    "metadata": metadata,
                    "error": f"data_quality_abort: {verdict.reason}",
                }
            if verdict.mode == "degraded":
                logger.warning(f"数据质量降级: {verdict.reason}")
            else:
                logger.info(f"数据质量 normal: {verdict.reason}")
        except Exception as qe:
            logger.warning(f"P0-2 质量门校验异常（不阻断流程）: {qe}")

        return {"success": True, "artifact_path": path, "metadata": metadata, "error": ""}
    except Exception as e:
        logger.exception("数据引擎执行失败")
        return {"success": False, "artifact_path": "", "metadata": {}, "error": str(e)}


if __name__ == "__main__":
    import sys
    import json

    if len(sys.argv) > 1:
        with open(sys.argv[1], encoding="utf-8") as f:
            ctx_dict = json.load(f)
        from scripts.context import Context

        ctx = Context.from_dict(ctx_dict)
    else:
        from scripts.context import Context

        ctx = Context(
            task_id="test", stock_pool=["000001.SZ", "600000.SH"], start_date="2024-01-01", end_date="2024-12-31"
        )
    result = run(ctx)
    print(json.dumps(result, indent=2, ensure_ascii=False))


# ---------------------------------------------------------------------------
# 优化模块入口（已整合到 scripts/optimizations/）
# 使用方式: from engine import optimizations
# ---------------------------------------------------------------------------
from scripts.optimizations.pit_adapter import (
    PITDataAdapter as _PITDataAdapter,
    PITField as _PITField,
)


class optimizations:
    """数据引擎优化模块集合"""

    PITDataAdapter = _PITDataAdapter
    PITField = _PITField

    @staticmethod
    def get_pit_modules():
        """返回所有可用的 PIT 模块"""
        return {
            "pit_data_adapter": _PITDataAdapter,
            "pit_field": _PITField,
        }
