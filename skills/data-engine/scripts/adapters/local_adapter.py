"""
本地数据适配器（私有化回退通道）

仅读取本地已落盘的 Parquet/CSV 缓存，不发起任何网络请求。
作为 westock 公网通道不可用时的最后一道本地回退；命中率优先（Damon 确认 local
优先级高于 westock）。

REQ-2026-08-16 扩展：
  - SUPPORTED_DATA_TYPES 从 {daily, financial} 扩至全 24 项（与 data_types.DATA_TYPES 对齐；2026-09-02 REQ-CITONG-RESUME 再补
  market_breadth / macro_yield_curve / macro_money_rate / macro_event / macro_economic /
  fx_list / fx_kline 共 7 项 + 涨停池 market_limit_up_pool 1 项）
  - 读取时按 TTL 做新鲜度校验（过期视为未命中，触发上层联网重取）
  - 全局型数据项（basic_stock_list / basic_trade_calendar，无 symbol 维度）统一读 all.parquet
"""

from __future__ import annotations

import os
import logging
from typing import List, Dict, Any
import pandas as pd

from scripts.base.base_data_provider import BaseDataProvider
from scripts.errors import DataNotFoundError
from scripts.config import (
    GLOBAL_CACHE_TYPES,
    cache_is_fresh,
    CACHE_WRITE_BACK,  # noqa: F401 仅引用以显式关联开关语义（写回在 engine 侧）
)
from scripts.data_types import DATA_TYPES

logger = logging.getLogger("data-engine.local_adapter")


class LocalAdapter(BaseDataProvider):
    """本地缓存数据适配器（纯本地 IO，不联网）"""

    SUPPORTED_DATA_TYPES = {
        "daily",
        "capital_flow",
        "dragon_tiger",
        "shareholder",
        "financial",
        "basic_stock_list",
        "basic_stock_info",
        "basic_trade_calendar",
        "basic_adjust_factor",
        "market_kline",
        "market_realtime",
        "financial_report",
        "ref_dividend",
        "ref_suspend_resume",
        "ref_locked_shares",
        "ref_forecast",
        # ── REQ-CITONG-RESUME 第二批迁移前置（2026-09-02）：新增 7 项 ──
        # local 是 DEFAULT_DATA_SOURCES 的第一优先级；不登记会让这些类型在
        # 缓存读路径直接「不支持」被跳过，写回的缓存永远读不到（缓存形同虚设）。
        "market_breadth",
        "macro_yield_curve",
        "macro_money_rate",
        "macro_event",
        "macro_economic",
        "fx_list",
        "fx_kline",
        # ── REQ-CITONG-RESUME 涨停池（2026-09-02）：akshare 东财 zt_pool 五池 ──
        # local 是默认链首源，不登记会导致写回的涨停池缓存永远读不到（每轮都联网重取）。
        "market_limit_up_pool",
        # ── REQ-2026-1014 数据域扩展 v1.1（2026-10-14）：D3 ETF/基金 + D4 行业概念 ──
        # 同上理：local 是默认链首源，不登记则写回的缓存永远读不到。
        "fund_etf_list",
        "fund_etf_kline",
        "fund_etf_nav",
        "fund_open_nav",
        "industry_constituent",
    }

    def __init__(self, cache_dir: str | None = None, force_refresh: bool | None = None, **kwargs):
        # P1-2（2026-10-17）强制刷新开关：
        #   None（默认）→ 每次读取时按环境变量 QUANT_FORCE_REFRESH 判定（该变量由
        #     主调度器 `--force` 在进程内注入，见根 engine.py 的 argparse 分支）。
        #     刻意放在**读取时**而非构造时判定：适配器可能在 --force 置位之前就被
        #     构造好（降级链首源），构造时快照会漏掉这一次 force。
        #   True/False → 显式覆盖（测试与程序化调用用）。
        self._force_refresh = force_refresh
        # R4：兜底值经单一事实源解析（与其它引擎同口径），不再硬编码
        # "./workspace/data_cache"。原实现与 QUANT_WORK_DIR 脱钩，导致
        # 未设环境变量时所有任务共用同一缓存目录。
        if cache_dir:
            self._cache_dir = cache_dir
        elif os.environ.get("DATA_CACHE_DIR"):
            self._cache_dir = os.environ["DATA_CACHE_DIR"]
        else:
            # 按绝对路径加载：本仓库有多个 scripts 包，包名导入会解析到错误目标。
            # 向上逐级查找而非写死 ../ 层数——调用方到主 scripts/ 的层级
            # 与直觉不符（实测为 4 级），写死易错且对目录调整不免疫。
            import importlib.util as _ilu

            _cur = os.path.dirname(os.path.abspath(__file__))
            _ai_path = None
            for _ in range(8):
                _cand = os.path.join(_cur, "scripts", "atomic_io.py")
                if os.path.isfile(_cand):
                    _ai_path = _cand
                    break
                _parent = os.path.dirname(_cur)
                if _parent == _cur:
                    break
                _cur = _parent
            if _ai_path is None:
                raise FileNotFoundError("未找到主 scripts/atomic_io.py")
            _spec = _ilu.spec_from_file_location("_atomic_io_local", _ai_path)
            _ai = _ilu.module_from_spec(_spec)
            _spec.loader.exec_module(_ai)
            self._cache_dir = _ai.resolve_under_work_dir("data_cache")

    # ── 强制刷新判定（P1-2，2026-10-17）──────────
    @staticmethod
    def _env_force_refresh() -> bool:
        return os.environ.get("QUANT_FORCE_REFRESH", "").lower() in ("1", "true", "yes")

    def _force_active(self) -> bool:
        if self._force_refresh is not None:
            return bool(self._force_refresh)
        return self._env_force_refresh()

    # ── 通用读取（带 TTL 新鲜度校验）────────────
    def _read(self, symbol: str, data_type: str) -> pd.DataFrame | None:
        path = os.path.join(self._cache_dir, data_type, f"{symbol}.parquet")
        if not os.path.exists(path):
            return None
        # P1-2（2026-10-17）：强制刷新穿透 TTL。旧行为只看 meta 新鲜度，被上游返回
        # 「只有估值」的脏数据写坏的缓存会在 7 天 TTL 内持续吐出，--force 也不生效
        # （用户反馈 §6 里基面指标全 null 的第三根因）。
        # ⚠️ 只**旁路读取**、不删除文件：缓存可再生，删掉会让后续取数失败时连
        # 最后一份数据都没有；重取成功后 write_cache 会覆盖它。
        if self._force_active():
            logger.info("本地缓存处于强制刷新模式（--force / QUANT_FORCE_REFRESH=1），按未命中处理: %s", path)
            return None
        # TTL 新鲜度校验：meta 缺失或过期 → 视为未命中（删除并触发重取）
        if not cache_is_fresh(path, data_type):
            try:
                os.remove(path)
                meta_p = path + ".meta.json"
                if os.path.exists(meta_p):
                    os.remove(meta_p)
            except OSError:
                pass
            logger.info("本地缓存过期已剔除: %s（触发联网重取）", path)
            return None
        try:
            return pd.read_parquet(path)
        except Exception as e:  # noqa
            logger.warning("本地缓存读取失败 %s: %s", path, e)
            return None

    def _read_global(self, data_type: str) -> pd.DataFrame | None:
        """读取无 symbol 维度的全局缓存（all.parquet）。"""
        return self._read("all", data_type)

    # ── 行情 market ──
    def get_daily(self, symbols: List[str], start_date: str, end_date: str, adjust: str = "qfq") -> pd.DataFrame:
        frames = []
        for sym in symbols:
            df = self._read(sym, "daily")
            if df is not None:
                frames.append(df)
        if not frames:
            # OPEN-2026-0828-05：缓存未命中是「数据未找到」而非「文件不存在」。
            # 原先抛裸 FileNotFoundError，不在 errors.FALLBACK_TRIGGERING_ERRORS 白名单内，
            # 导致引擎 _should_fallback 判定「不切换」直接 raise，默认链首源 local 一旦
            # 未命中即硬失败、永不降级到 westock/baostock。改抛 DataNotFoundError 后，
            # 语义更准且已在降级白名单内，默认链可逐级降级。
            raise DataNotFoundError("local", f"本地缓存无 {symbols} 的日线数据")
        return pd.concat(frames, ignore_index=True)

    def get_kline(
        self, symbols: List[str], start_date: str, end_date: str, period: str = "day", adjust: str = "qfq", **kwargs
    ) -> pd.DataFrame:
        frames = []
        for sym in symbols:
            df = self._read(sym, "market_kline")
            if df is not None:
                frames.append(df)
        if not frames:
            raise DataNotFoundError("local", f"本地缓存无 {symbols} 的 K 线数据")
        return pd.concat(frames, ignore_index=True)

    def get_realtime_quote(self, symbols: List[str], **kwargs) -> pd.DataFrame:
        frames = []
        for sym in symbols:
            df = self._read(sym, "market_realtime")
            if df is not None:
                frames.append(df)
        if not frames:
            raise DataNotFoundError("local", f"本地缓存无 {symbols} 的实时行情")
        return pd.concat(frames, ignore_index=True)

    # ── 财务 financial ──
    def get_financial(self, symbols: List[str], **kwargs) -> pd.DataFrame:
        frames = []
        for sym in symbols:
            df = self._read(sym, "financial")
            if df is not None:
                frames.append(df)
        if not frames:
            # 同 get_daily（OPEN-2026-0828-05）：统一改抛 DataNotFoundError 以纳入降级白名单
            raise DataNotFoundError("local", f"本地缓存无 {symbols} 的财务数据")
        return pd.concat(frames, ignore_index=True)

    def get_financial_report(self, symbols: List[str], report_date: str | None = None, **kwargs) -> pd.DataFrame:
        frames = []
        for sym in symbols:
            df = self._read(sym, "financial_report")
            if df is not None:
                frames.append(df)
        if not frames:
            raise DataNotFoundError("local", f"本地缓存无 {symbols} 的财报数据")
        return pd.concat(frames, ignore_index=True)

    # ── 参考 reference ──
    def get_capital_flow(self, symbols: List[str], start_date: str, end_date: str, **kwargs) -> pd.DataFrame:
        frames = []
        for sym in symbols:
            df = self._read(sym, "capital_flow")
            if df is not None:
                frames.append(df)
        if not frames:
            raise DataNotFoundError("local", f"本地缓存无 {symbols} 的资金面数据")
        return pd.concat(frames, ignore_index=True)

    def get_dragon_tiger(self, symbols: List[str], start_date: str, end_date: str, **kwargs) -> pd.DataFrame:
        frames = []
        for sym in symbols:
            df = self._read(sym, "dragon_tiger")
            if df is not None:
                frames.append(df)
        if not frames:
            raise DataNotFoundError("local", f"本地缓存无 {symbols} 的龙虎榜数据")
        return pd.concat(frames, ignore_index=True)

    def get_shareholder(self, symbols: List[str], report_date: str | None = None, **kwargs) -> pd.DataFrame:
        frames = []
        for sym in symbols:
            df = self._read(sym, "shareholder")
            if df is not None:
                frames.append(df)
        if not frames:
            raise DataNotFoundError("local", f"本地缓存无 {symbols} 的股东结构数据")
        return pd.concat(frames, ignore_index=True)

    def get_dividend(self, symbols: List[str], **kwargs) -> pd.DataFrame:
        frames = []
        for sym in symbols:
            df = self._read(sym, "ref_dividend")
            if df is not None:
                frames.append(df)
        if not frames:
            raise DataNotFoundError("local", f"本地缓存无 {symbols} 的分红派息数据")
        return pd.concat(frames, ignore_index=True)

    def get_suspend_resume(self, symbols: List[str], **kwargs) -> pd.DataFrame:
        frames = []
        for sym in symbols:
            df = self._read(sym, "ref_suspend_resume")
            if df is not None:
                frames.append(df)
        if not frames:
            raise DataNotFoundError("local", f"本地缓存无 {symbols} 的停复牌数据")
        return pd.concat(frames, ignore_index=True)

    def get_locked_shares(self, symbols: List[str], **kwargs) -> pd.DataFrame:
        frames = []
        for sym in symbols:
            df = self._read(sym, "ref_locked_shares")
            if df is not None:
                frames.append(df)
        if not frames:
            raise DataNotFoundError("local", f"本地缓存无 {symbols} 的限售解禁数据")
        return pd.concat(frames, ignore_index=True)

    def get_forecast(self, symbols: List[str], **kwargs) -> pd.DataFrame:
        frames = []
        for sym in symbols:
            df = self._read(sym, "ref_forecast")
            if df is not None:
                frames.append(df)
        if not frames:
            raise DataNotFoundError("local", f"本地缓存无 {symbols} 的业绩预告数据")
        return pd.concat(frames, ignore_index=True)

    # ── 基础 basic ──
    def get_stock_list(self) -> pd.DataFrame:
        # 全市场股票列表：本地缓存命中（all.parquet）则直接返回；否则显式不支持触发上层重取
        df = self._read_global("basic_stock_list")
        if df is not None and not df.empty:
            return df
        raise NotImplementedError("local 无全市场股票列表缓存；请经其他渠道获取 stock_list")

    def get_stock_info(self, symbols: List[str], **kwargs) -> pd.DataFrame:
        frames = []
        for sym in symbols:
            df = self._read(sym, "basic_stock_info")
            if df is not None:
                frames.append(df)
        if not frames:
            raise DataNotFoundError("local", f"本地缓存无 {symbols} 的股票基本信息")
        return pd.concat(frames, ignore_index=True)

    def get_trade_calendar(self, **kwargs) -> pd.DataFrame:
        # 交易日历：全局型，读 all.parquet
        df = self._read_global("basic_trade_calendar")
        if df is not None and not df.empty:
            return df
        raise DataNotFoundError("local", "本地缓存无交易日历数据")

    def get_adj_factor(self, symbols: List[str], start_date: str, end_date: str, **kwargs) -> pd.DataFrame:
        frames = []
        for sym in symbols:
            df = self._read(sym, "basic_adjust_factor")
            if df is not None:
                frames.append(df)
        if not frames:
            raise DataNotFoundError("local", f"本地缓存无 {symbols} 的复权因子数据")
        return pd.concat(frames, ignore_index=True)

    # ── 统一 dispatch（fetch_by_type 经 BaseDataProvider.fetch 调用）──
    # ── 市场宽度 / 宏观 / 外汇（REQ-CITONG-RESUME 第二批迁移前置）────────────
    # 6 项为无 symbol 维度的**全局型**（落 all.parquet，见 config.GLOBAL_CACHE_TYPES），
    # 故读方法不接 symbols；fx_kline 有 symbol 维度（fx* 品种代码），按 sym 分文件读。
    # 全部统一抛 DataNotFoundError（纳入降级白名单），使缓存未命中能降级到 westock。

    def get_market_breadth(self, **kwargs) -> pd.DataFrame:
        df = self._read_global("market_breadth")
        if df is None or df.empty:
            raise DataNotFoundError("local", "本地缓存无市场宽度数据")
        return df

    def get_macro_yield_curve(self, **kwargs) -> pd.DataFrame:
        df = self._read_global("macro_yield_curve")
        if df is None or df.empty:
            raise DataNotFoundError("local", "本地缓存无国债收益率曲线数据")
        return df

    def get_macro_money_rate(self, **kwargs) -> pd.DataFrame:
        df = self._read_global("macro_money_rate")
        if df is None or df.empty:
            raise DataNotFoundError("local", "本地缓存无货币市场利率数据")
        return df

    def get_macro_event(self, **kwargs) -> pd.DataFrame:
        df = self._read_global("macro_event")
        if df is None or df.empty:
            raise DataNotFoundError("local", "本地缓存无宏观事件数据")
        return df

    def get_macro_economic(self, **kwargs) -> pd.DataFrame:
        df = self._read_global("macro_economic")
        if df is None or df.empty:
            raise DataNotFoundError("local", "本地缓存无宏观经济指标数据")
        return df

    def get_forex_list(self, **kwargs) -> pd.DataFrame:
        df = self._read_global("fx_list")
        if df is None or df.empty:
            raise DataNotFoundError("local", "本地缓存无外汇品种清单")
        return df

    def get_limit_up_pool(self, **kwargs) -> pd.DataFrame:
        """涨停池五池快照（无 symbol 维度的全局型，读 all.parquet）。

        缓存未命中统一抛 DataNotFoundError（纳入降级白名单），使 local 未命中时能
        正常降级到 akshare 取数——不抛会让默认链首源硬失败、缓存形同虚设。
        """
        df = self._read_global("market_limit_up_pool")
        if df is None or df.empty:
            raise DataNotFoundError("local", "本地缓存无涨停池数据")
        return df

    def get_forex_kline(self, symbols: List[str] | None = None, **kwargs) -> pd.DataFrame:
        frames = []
        for sym in symbols or []:
            df = self._read(sym, "fx_kline")
            if df is not None:
                frames.append(df)
        if not frames:
            raise DataNotFoundError("local", f"本地缓存无 {symbols} 的外汇 K 线数据")
        return pd.concat(frames, ignore_index=True)

    # ── REQ-2026-1014 数据域扩展 v1.1（2026-10-14）：D3 ETF/基金 + D4 行业概念 ──
    # fund_etf_list / fund_open_nav / industry_constituent 为全局型（all.parquet），
    # fund_etf_kline / fund_etf_nav 有 symbol 维度（ETF 代码，按 sym 分文件读）。
    # 未命中统一抛 DataNotFoundError（降级白名单），防默认链首源硬失败。

    def get_fund_etf_list(self, **kwargs) -> pd.DataFrame:
        df = self._read_global("fund_etf_list")
        if df is None or df.empty:
            raise DataNotFoundError("local", "本地缓存无场内基金列表数据")
        return df

    def get_fund_etf_kline(self, symbols: List[str] | None = None, **kwargs) -> pd.DataFrame:
        frames = []
        for sym in symbols or []:
            df = self._read(sym, "fund_etf_kline")
            if df is not None:
                frames.append(df)
        if not frames:
            raise DataNotFoundError("local", f"本地缓存无 {symbols} 的场内基金 K 线数据")
        return pd.concat(frames, ignore_index=True)

    def get_fund_etf_nav(self, symbols: List[str] | None = None, **kwargs) -> pd.DataFrame:
        frames = []
        for sym in symbols or []:
            df = self._read(sym, "fund_etf_nav")
            if df is not None:
                frames.append(df)
        if not frames:
            raise DataNotFoundError("local", f"本地缓存无 {symbols} 的场内基金净值数据")
        return pd.concat(frames, ignore_index=True)

    def get_fund_open_nav(self, **kwargs) -> pd.DataFrame:
        df = self._read_global("fund_open_nav")
        if df is None or df.empty:
            raise DataNotFoundError("local", "本地缓存无开放基金净值排名数据")
        return df

    def get_industry_constituent(self, **kwargs) -> pd.DataFrame:
        df = self._read_global("industry_constituent")
        if df is None or df.empty:
            raise DataNotFoundError("local", "本地缓存无行业/概念成分股数据")
        return df

    # ── 统一 dispatch（fetch_by_type 经 BaseDataProvider.fetch 调用）──
    def fetch(self, data_type: str, **kwargs) -> pd.DataFrame:
        """按 data_type 路由到对应 get_* 方法（覆盖 DATA_TYPES 全部注册项）。"""
        method = getattr(self, DATA_TYPES[data_type].method_name, None)
        if method is None:
            raise DataNotFoundError("local", f"local 未实现 {data_type} 的读取方法")
        # 全局型数据项（无 symbols 维度）不传 symbols
        if data_type in GLOBAL_CACHE_TYPES:
            return method()
        # ⚠️ 修复（REQ-CITONG-RESUME 连带修复，2026-09-02）：
        # 原实现 `method(symbols=kwargs.get("symbols", []), **kwargs)` —— 当 kwargs 里
        # **已经**带了 symbols（engine.fetch_by_type 对非全局类型一律传 symbols）时，
        # 同一关键字被传两次 → TypeError "got multiple values for keyword argument
        # 'symbols'"，且该 TypeError 不在 FALLBACK_TRIGGERING_ERRORS 白名单内，
        # 表现为 local 对**所有**按 symbol 分文件的类型恒失败、写回的缓存永远读不到
        # （缓存形同虚设，每次都联网重取）。改为先 setdefault 再整体展开，杜绝重复传参。
        kwargs.setdefault("symbols", [])
        return method(**kwargs)
