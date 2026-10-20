"""
BaoStock 数据源适配器
免费、无需注册，适合快速验证
"""

import logging
import os
import time
import pandas as pd
import baostock as bs
from typing import List
from scripts.base.base_data_provider import BaseDataProvider
from scripts.errors import DataSourceError, DataNotFoundError


# ── BaoStock 重试 / 熔断（用户反馈问题7：连接限流 + WinError 10057 断连）──
# 用户实测：对 baostock 做「快速重试循环」会触发服务端掐断（WinError 10057 套接字未连接），
# 导致整段 DATA 拉取失败、进程异常退出。
# 策略：连接类失败 → 冷却 _BS_RETRY_COOLDOWN_SEC 后「单次」重试（绝不做循环）；再失败 →
#       记录熔断，连续 _BS_CIRCUIT_FAILURES 次后进入开启窗口（窗口内 fail-fast 拒绝重试）；
#       rs 为 None 或 error_code != "0"（被限流）同样 fail-open 抛错，绝不静默返回空。
_BS_RETRY_COOLDOWN_SEC = 90.0
_BS_CIRCUIT_OPEN_SEC = 600.0
_BS_CIRCUIT_FAILURES = 5
# WinError 10057 (WSAENOTCONN) 在 Windows 上属 OSError 子类；连接类异常统一重试。
_BS_RETRYABLE = (ConnectionError, TimeoutError, OSError)

# 指数代码 → baostock 成分股查询方法映射（含常用别名）。
_INDEX_BS_MAP = {
    "000300": "query_hs300_stocks",
    "000016": "query_sz50_stocks",
    "000905": "query_zz500_stocks",
}
_INDEX_ALIASES = {
    "hs300": "000300",
    "沪深300": "000300",
    "sz50": "000016",
    "上证50": "000016",
    "zz500": "000905",
    "中证500": "000905",
}


class _BaostockCircuitBreaker:
    """极简熔断器：连续失败达阈值后进入开启窗口，窗口内拒绝重试（fail-fast）。"""

    def __init__(self, max_retries: int = _BS_CIRCUIT_FAILURES):
        self.max_retries = int(max_retries)
        self._failures = 0
        self._opened_at = 0.0

    def _now(self):
        return time.monotonic()

    def allow(self) -> bool:
        if self._opened_at and (self._now() - self._opened_at) < _BS_CIRCUIT_OPEN_SEC:
            return False
        if self._opened_at:
            # 窗口已过，半开恢复
            self._opened_at = 0.0
            self._failures = 0
        return True

    def record_failure(self):
        self._failures += 1
        if self._failures >= self.max_retries:
            self._opened_at = self._now()

    def record_success(self):
        self._failures = 0
        self._opened_at = 0.0


class BaostockAdapter(BaseDataProvider):
    """BaoStock 适配器"""

    # 实测确认（REQ-2026-0816-source-capability-verify，锚点 600519）：
    # get_stock_list✅(8901行) / get_adj_factor 存在(返回空DF，baostock 内置复权) /
    # daily✅ / kline✅(d/w/m/5/15/30/60) / financial 方法存在(季频) /
    # get_dividend✅(query_dividend_data) / get_trade_calendar✅(query_trade_dates) /
    # get_forecast✅(query_forecast_report) 已补实装（Damon 指示，任务 #32）。
    SUPPORTED_DATA_TYPES = {
        "daily",
        "kline",
        "financial",
        "basic_stock_list",
        "basic_adjust_factor",
        "ref_dividend",
        "basic_trade_calendar",
        "ref_forecast",
        # REQ-2026-1014（2026-10-14）：D3 场内基金列表降级源——
        # query_daily_history_k_ETF(date) 语义=「某日全市场 ETF 日 K 快照」
        # （introspect 实测签名 (date='')，非单标的时序），接 fund_etf_list 降级位。
        "fund_etf_list",
    }

    def __init__(self):
        self._logged_in = False
        self._logger = logging.getLogger(self.__class__.__name__)
        # OPEN-2026-1008-07②：重试冷却与熔断阈值原硬编码，现 env 可配
        # （用户反馈 134s 级超时；此处只做可配化，不追该具体数字）。
        # BAOSTOCK_RETRY_COOLDOWN_SEC：连接失败后的冷却秒数（float，默认 90）
        # BAOSTOCK_MAX_RETRIES：连续失败进入熔断的阈值（int，默认 5）
        self._retry_cooldown_sec = float(os.environ.get("BAOSTOCK_RETRY_COOLDOWN_SEC", str(_BS_RETRY_COOLDOWN_SEC)))
        self._max_retries = int(os.environ.get("BAOSTOCK_MAX_RETRIES", str(_BS_CIRCUIT_FAILURES)))
        self._cb = _BaostockCircuitBreaker(max_retries=self._max_retries)
        self._logger.info(
            f"BaostockAdapter: 生效参数 retry_cooldown_sec={self._retry_cooldown_sec}s"
            f"(env BAOSTOCK_RETRY_COOLDOWN_SEC)，max_retries(熔断阈值)={self._max_retries}"
            f"(env BAOSTOCK_MAX_RETRIES)"
        )

    def _ensure_login(self):
        if not self._logged_in:
            # 登录与数据查询的返回形态不同，须分开处理（见 _login 注释）。
            # 登录失败（连接异常）走重试：冷却后单次重试，仍失败 fail-open。
            try:
                self._login()
            except DataSourceError:
                self._logged_in = False
                raise
            self._logged_in = True

    def _login(self):
        """执行 baostock 登录（连接异常 → 冷却后单次重试；再失败 fail-open）。

        与数据查询（query_*）不同：bs.login() 成功返回字符串 "0"（真实环境）或
        None（测试桩），失败返回 "1"；它**不返回带 error_code 的 ResultData**。
        故不能套用 `_bs_query` 的 `rs is None / error_code != "0"` 判据——那会把
        成功的 None 误判为限流而 fail-open（曾导致 test_kline_granularity 红）。
        连接类异常（WinError 10057 等）仍走冷却 + 单次重试，避免快速重试循环掐断。
        """
        if not self._cb.allow():
            raise DataSourceError(
                "baostock",
                f"熔断开启中（连续 {self._max_retries} 次连接失败），约 {int(_BS_CIRCUIT_OPEN_SEC)}s 内拒绝重试",
            )
        try:
            rs = bs.login()
        except _BS_RETRYABLE as e:
            self._logger.warning(
                f"baostock 登录连接异常 {type(e).__name__}: {e!r}；"
                f"冷却 {self._retry_cooldown_sec}s 后单次重试（不做循环，避免服务端掐断）"
            )
            time.sleep(self._retry_cooldown_sec)
            try:
                rs = bs.login()
            except _BS_RETRYABLE as e2:
                self._cb.record_failure()
                raise DataSourceError("baostock", f"冷却后重试仍连接失败：{e2!r}") from e2
        # 成功信号：None（测试桩）/ "0"（真实）。"1" = 登录被服务端拒绝 → fail-open。
        if rs is not None and str(rs) == "1":
            self._cb.record_failure()
            raise DataSourceError("baostock", "登录被服务端拒绝（login 返回 '1'）")
        self._cb.record_success()

    def _bs_query(self, fn, *args, **kwargs):
        """执行一次 baostock 网络调用（连接类失败 → 冷却后单次重试，再失败 fail-open）。

        不静默返回空：rs 为 None / error_code != "0"（被限流）/ 连接异常耗尽重试，
        一律抛 DataSourceError，交由上层 FSM 转 DEGRADED，而非伪装成成功。
        """
        if not self._cb.allow():
            raise DataSourceError(
                "baostock",
                f"熔断开启中（连续 {self._max_retries} 次连接失败），约 {int(_BS_CIRCUIT_OPEN_SEC)}s 内拒绝重试",
            )
        try:
            rs = fn(*args, **kwargs)
        except _BS_RETRYABLE as e:
            self._logger.warning(
                f"baostock 连接异常 {type(e).__name__}: {e!r}；"
                f"冷却 {self._retry_cooldown_sec}s 后单次重试（不做循环，避免服务端掐断）"
            )
            time.sleep(self._retry_cooldown_sec)
            try:
                rs = fn(*args, **kwargs)
            except _BS_RETRYABLE as e2:
                self._cb.record_failure()
                raise DataSourceError("baostock", f"冷却后重试仍连接失败：{e2!r}") from e2
        # 连接成功但被限流（返回 None 或 error_code 非 0）
        if rs is None or getattr(rs, "error_code", "0") != "0":
            self._cb.record_failure()
            raise DataSourceError(
                "baostock",
                f"查询被服务端拒绝（error_code={getattr(rs, 'error_code', None)}），疑似连接限流",
            )
        self._cb.record_success()
        return rs

    def _format_code(self, code: str) -> str:
        """将 000001.SZ 转为 sh.600000 或 sz.000001"""
        if "." in code:
            ticker, exchange = code.split(".")
            if exchange.upper() == "SH":
                return f"sh.{ticker}"
            else:
                return f"sz.{ticker}"
        return code

    def get_stock_list(self) -> pd.DataFrame:
        """
        获取全市场股票列表，并尝试附加行业分类。

        使用 bs.query_stock_basic() 获取基础信息，
        使用 bs.query_stock_industry() 获取行业（申万）。
        """
        self._ensure_login()
        # 获取全量股票数据
        rs = bs.query_stock_basic()
        if rs.error_code != "0":
            # 静默失败显式化（OPEN-2026-0923-01）：限流/未登录等真实故障被掩盖为
            # 「全市场无数据」，上层降级链据此整链误判。行为不变（仍返回空表走降级），
            # 但必须留下可检索的告警（报错四要素：点名方法/当前读数/影响/去向）。
            self._logger.warning(
                "baostock get_stock_list 查询失败（error_code=%s, error_msg=%s），"
                "返回空表并由上层降级链接管——请检查 baostock 登录状态/限流",
                rs.error_code,
                getattr(rs, "error_msg", ""),
            )
            return pd.DataFrame()
        data = []
        while rs.next():
            data.append(rs.get_row_data())
        df = pd.DataFrame(data, columns=rs.fields)
        # 映射为统一格式
        df["code"] = df["code"].apply(lambda x: x.replace("sh.", "SH.").replace("sz.", "SZ."))
        df["name"] = df["code_name"]
        df["is_st"] = df["code_name"].str.contains("ST", na=False)

        # 映射 list_date：baostock 返回的上市日期字段为 ipoDate
        if "list_date" not in df.columns:
            if "ipoDate" in df.columns:
                df["list_date"] = df["ipoDate"]
            else:
                df["list_date"] = ""

        # 尝试获取行业（申万）
        try:
            ind_rs = bs.query_stock_industry()
            if ind_rs is not None and ind_rs.error_code == "0":
                ind_data = []
                while ind_rs.next():
                    ind_data.append(ind_rs.get_row_data())
                if ind_data:
                    ind_df = pd.DataFrame(ind_data, columns=ind_rs.fields)
                    # 统一 code 格式
                    if "code" in ind_df.columns:
                        ind_df["code"] = ind_df["code"].apply(lambda x: x.replace("sh.", "SH.").replace("sz.", "SZ."))
                        # 字段重命名: industry / industryClassification
                        rename_map = {}
                        if "industry" in ind_df.columns:
                            rename_map["industry"] = "industry"
                        elif "industryClassification" in ind_df.columns:
                            rename_map["industryClassification"] = "industry"
                        # 仅保留 code 与 industry 列
                        cols_to_keep = ["code"] + (
                            ["industry"]
                            if "industry" in ind_df.columns
                            else (["industryClassification"] if "industryClassification" in ind_df.columns else [])
                        )
                        if len(cols_to_keep) > 1:
                            ind_df = ind_df[cols_to_keep].rename(columns=rename_map)
                            df = df.merge(ind_df, on="code", how="left")
        except Exception as e:
            self._logger.warning(f"获取行业数据失败: {e}")

        if "industry" not in df.columns:
            df["industry"] = ""

        return df

    def get_daily(self, symbols: List[str], start_date: str, end_date: str, adjust: str = "hfq") -> pd.DataFrame:
        self._ensure_login()
        frames = []
        for code in symbols:
            bs_code = self._format_code(code)
            # 根据复权方式选择字段
            if adjust == "hfq":
                fields = "date,open,high,low,close,preclose,volume,amount,turn,adjustflag,tradestatus,isST"
            else:
                fields = "date,open,high,low,close,preclose,volume,amount,turn,adjustflag,tradestatus,isST"
            # 修改日期格式为 YYYY-MM-DD
            start = start_date
            end = end_date
            # 连接限流 → 冷却后单次重试；重试耗尽则 fail-open 抛 DataSourceError，
            # 不再静默 `continue` 跳过该标的（旧行为会伪装成部分成功，违反 fail-open 红线）。
            rs = self._bs_query(
                bs.query_history_k_data_plus,
                bs_code,
                fields,
                start_date=start,
                end_date=end,
                frequency="d",
                adjustflag="2" if adjust == "qfq" else "1",  # 1:后复权, 2:前复权
            )
            data = []
            while rs.next():
                data.append(rs.get_row_data())
            if not data:
                continue
            df = pd.DataFrame(data, columns=rs.fields)
            # 类型转换
            # 注：isST 是字符串标志位（"1"=ST），不进入 numeric_cols。
            # 若先 pd.to_numeric 再 .astype(bool)，原始字符串 "0" 会被判为真（非空即真），
            # 导致全量股票被当 ST 剔除；且数值化后 "1"→1.0，再 .astype(str) 会变成 "1.0"≠"1"。
            # 故 isST 保持原始字符串，由下方 .astype(str)=="1" 派生 is_st（用户反馈问题3）。
            numeric_cols = ["open", "high", "low", "close", "preclose", "volume", "amount", "turn"]
            for col in numeric_cols:
                df[col] = pd.to_numeric(df[col], errors="coerce")
            df["code"] = code
            df["date"] = pd.to_datetime(df["date"])
            # isST 健壮性（用户反馈问题3）：以字符串判等派生 is_st。
            # 语义：isST == "1" → ST(True)；其余（"0"/空串/NaN）均非 ST(False)。
            # NaN → astype(str) 得 "nan" ≠ "1" → False（不被排除，符合预期）；
            # 旧路径 .astype(bool) 对字符串 "0" 亦判真（非空即真）→ 全量剔除，已废弃。
            df["is_st"] = (df["isST"].astype(str) == "1") if "isST" in df.columns else False
            # 涨跌停标记：BaoStock未直接提供，需自行计算，此处留空
            df["is_limit_up"] = False
            df["is_limit_down"] = False
            df["listed_days"] = None
            # 映射列名
            df = df.rename(columns={"preclose": "pre_close", "turn": "turnover_rate"})
            frames.append(df)

        if not frames:
            return pd.DataFrame()
        result = pd.concat(frames, ignore_index=True)
        return result.sort_values(["code", "date"]).reset_index(drop=True)

    def get_index_constituent(self, index_symbol: str) -> pd.DataFrame:
        """指数成分股（用户反馈问题7 多数据源切换）。

        首选 baostock（query_hs300_stocks / query_sz50_stocks / query_zz500_stocks），
        连接限流/断连时降级 akshare `index_stock_cons_csindex`（用户实测稳定、免 token、返回 300 只）。
        fail-open：两源皆失败则抛 DataSourceError，绝不静默返回空 DataFrame。

        index_symbol 形如 "000300.SH" / "000300" / "hs300" / "沪深300"。
        """
        sym = index_symbol.split(".")[0].lower()
        code = _INDEX_ALIASES.get(sym, sym)
        bs_method = _INDEX_BS_MAP.get(code)
        if bs_method and hasattr(bs, bs_method):
            try:
                rs = self._bs_query(getattr(bs, bs_method))
                rows = []
                while rs.next():
                    rows.append(rs.get_row_data())
                if rows:
                    return pd.DataFrame(rows, columns=rs.fields)
            except DataSourceError as e:
                self._logger.warning(f"baostock 成分股查询失败，降级 akshare：{e}")
        # 降级 akshare（懒加载，避免硬依赖 akshare）
        try:
            import akshare as ak

            df = ak.index_stock_cons_csindex(symbol=code)
            if df is not None and not df.empty:
                return df
            raise DataSourceError("akshare", f"index_stock_cons_csindex({code}) 返回空")
        except DataSourceError:
            raise
        except Exception as e:
            raise DataSourceError("baostock+akshare", f"成分股查询两源皆失败：{e!r}")

    def get_adj_factor(self, symbols, start_date, end_date):
        # BaoStock 已内置复权，无需额外因子
        return pd.DataFrame()

    # ── 全粒度 K 线（REQ-2026-08-15 行情全粒度接入）────────────
    # baostock query_history_k_data_plus 原生支持的 frequency：
    #   d=日线, w=周线, m=月线, 5/15/30/60=分钟线（无 1 分钟、无季线/年线）。
    # 实测确认（2026-08-15，锚点 600519）：week 返回 31 周线行、m5 返回 7152 条 5 分钟行。
    _KLINE_FREQ: dict = {
        "day": "d",
        "week": "w",
        "month": "m",
        "m5": "5",
        "m15": "15",
        "m30": "30",
        "m60": "60",
    }

    def get_kline(
        self,
        symbols: List[str],
        period: str = "day",
        start_date: str = "",
        end_date: str = "",
        adjust: str = "qfq",
    ) -> pd.DataFrame:
        """获取任意周期 K 线（baostock 通道，真实支持 day/week/month/m5/m15/m30/m60）。

        m1/season/year 底层库不支持 → 抛 InvalidParameterError 触发降级。
        归一化到标准化 K 线契约（code/date/open/high/low/close/volume/amount）。
        day 周期经基类映射到 get_daily（复用其完整字段），其余周期走本实现。
        """
        if period in ("day", ""):
            return self.get_daily(symbols, start_date, end_date, adjust=adjust)

        freq = self._KLINE_FREQ.get(period)
        if freq is None:
            from scripts.errors import InvalidParameterError

            raise InvalidParameterError(
                "baostock",
                f"baostock 不支持周期 {period}（仅 d/w/m/5/15/30/60）；m1/season/year 请降级至其他源。",
            )

        self._ensure_login()
        adj_flag = "2" if adjust == "qfq" else "1"  # 1:后复权 2:前复权
        frames = []
        failed: List[str] = []  # OPEN-2026-0923-01：逐标的静默失败改为计数留痕
        for code in symbols:
            bs_code = self._format_code(code)
            fields = "date,open,high,low,close,volume,amount"
            rs = bs.query_history_k_data_plus(
                bs_code,
                fields,
                start_date=start_date or "1990-01-01",
                end_date=end_date or "2030-12-31",
                frequency=freq,
                adjustflag=adj_flag,
            )
            if rs is None or rs.error_code != "0":
                failed.append(code)
                continue
            rows = []
            while rs.next():
                rows.append(rs.get_row_data())
            if not rows:
                continue
            df = pd.DataFrame(rows, columns=rs.fields)
            for col in ("open", "high", "low", "close", "volume", "amount"):
                df[col] = pd.to_numeric(df[col], errors="coerce")
            df["code"] = code
            df["date"] = pd.to_datetime(df["date"], errors="coerce")
            df = df.dropna(subset=["date"])
            # 标准化 K 线契约列（amount 缺失时留 NaN）
            df = df.rename(columns={})  # 字段名已对齐
            frames.append(df[["code", "date", "open", "high", "low", "close", "volume", "amount"]])

        if failed:
            # OPEN-2026-0923-01：失败标的不再无声消失——部分返回时上层与日志都能看到谁缺了
            self._logger.warning(
                "baostock get_kline %d/%d 只标的查询失败（rs=None 或 error_code!=0，示例: %s），"
                "这些标的在本源按缺失处理，不足时由上层降级链补齐",
                len(failed),
                len(symbols),
                failed[:5],
            )
        if not frames:
            from scripts.errors import DataNotFoundError

            raise DataNotFoundError("baostock", f"baostock 未返回 {symbols} 周期 {period} 的 K 线数据")
        result = pd.concat(frames, ignore_index=True)
        return result.sort_values(["code", "date"]).reset_index(drop=True)

    # P1-1（2026-10-17）「本源是否真的取到了财务数据」的判据字段。
    # 只列**四张财报接口能产出**的指标；roa / ocf 不在其内——本适配器对这
    # 两项是源码级显式置 None（BaoStock 不提供 ROA 与经营现金流绝对额），
    # 把它们算进判据会让本方法在任何环境都判「无数据」，等于把该源永久踢出链。
    _CORE_FINANCIAL_METRICS = (
        "roe",
        "gross_margin",
        "net_margin",
        "revenue_growth",
        "profit_growth",
        "debt_ratio",
        "current_ratio",
        "quick_ratio",
    )

    @classmethod
    def _lacks_financial_metrics(cls, df: pd.DataFrame, fields: List[str] | None) -> bool:
        """判定本批结果是否「只有估值、没有任何财务指标」（P1-1）。

        为何需要本判据：只要 symbols 非空，get_financial 就为每只股票构造一行
        **必然非空**的 DataFrame。四个财报接口在某些环境全部返回空时，该行只剩
        估值列有值、上述 9 项（含 roa/ocf 共 9 项报告口径）全 None —— 却被下游
        当作「取数成功」而不再降级，报告于是整体空壳。

        返回 True 时本方法返回空表，由引擎降级链继续向下一源补齐（或显式报错）。
        调用方只请求估值字段时（fields 为纯估值列的非空列表，如 fetch_valuation）
        不做此判定——此时「只有估值」是**预期结果**而非缺陷。
        """
        if df is None or df.empty:
            return True
        requested = list(fields or [])
        metrics = [m for m in cls._CORE_FINANCIAL_METRICS if not requested or m in requested]
        if not metrics:
            return False
        present = [m for m in metrics if m in df.columns]
        if not present:
            return True
        filled = df[present].notna().to_numpy().sum()
        return int(filled) == 0

    def get_financial(self, symbols, report_date, fields):
        """
        获取财务数据，返回统一标准 schema。

        使用:
        - bs.query_growth_data(): 成长能力（营收增速/利润增速）
        - bs.query_profit_data(): 盈利能力（ROE/ROA/毛利率/净利率）
        - bs.query_balance_data(): 偿债能力（资产负债率/流动比率/速动比率）
        - bs.query_cash_flow_data(): 现金流（经营现金流）
        - bs.query_stock_industry(): 行业
        - bs.query_stock_basic(): 股票名称

        返回 DataFrame 包含标准字段:
            code, report_date, pe_ttm, pb, ps_ttm, dv_ratio,
            roe, roa, gross_margin, net_margin,
            revenue_growth, profit_growth,
            debt_ratio, current_ratio, quick_ratio, ocf,
            industry, name, disclosure_date
        """
        self._ensure_login()

        # P0-1 PIT 契约：末尾追加 disclosure_date
        # baostock 无原生披露日接口，出口回填为 report_date（保守降级）
        standard_cols = [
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

        # P0-1（2026-10-16）：report_date 空值守卫。None/空串时下一行
        # `report_date.replace("-", "")` 抛 AttributeError——20261015 部署端
        # 实测的崩溃起点：财务拉取整条降级链失败 → FINANCIAL 产物缺失 →
        # financial/valuation 因子类别被跳过 → 基本面报告渲染空壳。
        # 处置：fail-open 返回空表 + warning。空表由上游 skipped_categories
        # 与能力降级告警透出（不伪装成有数据），也不让崩溃沿降级链传播。
        if not report_date:
            self._logger.warning(
                "baostock get_financial: report_date 为空（None/''），跳过财务拉取。"
                "基本面意图未显式指定报告期时，应由 data-engine 回退到 end_date 所在"
                "最近已完结季度末（_latest_report_period）；直接调用方请传有效报告期"
                "（如 '20240930' 或 '2024-09-30'）"
            )
            return pd.DataFrame(columns=standard_cols)

        # BaoStock 报告期格式 YYYY-mm-dd
        period = report_date.replace("-", "")
        period_std = f"{period[:4]}-{period[4:6]}-{period[6:8]}" if len(period) == 8 else report_date

        # 1) 行业映射（一次性获取）
        industry_map = {}
        try:
            ind_rs = bs.query_stock_industry()
            if ind_rs is not None and ind_rs.error_code == "0":
                while ind_rs.next():
                    row = ind_rs.get_row_data()
                    # code, industry (字段顺序依据 BaoStock)
                    code_raw = row[0] if len(row) > 0 else ""
                    ind_val = row[3] if len(row) > 3 else (row[1] if len(row) > 1 else "")
                    code_norm = code_raw.replace("sh.", "SH.").replace("sz.", "SZ.")
                    industry_map[code_norm] = ind_val
        except Exception as e:
            self._logger.warning(f"获取行业失败: {e}")

        # 2) 股票名称映射（一次性获取）
        name_map = {}
        try:
            basic_rs = bs.query_stock_basic()
            if basic_rs is not None and basic_rs.error_code == "0":
                while basic_rs.next():
                    row = basic_rs.get_row_data()
                    # fields: code, code_name, ipoDate, outDate, type, status
                    code_raw = row[0] if len(row) > 0 else ""
                    code_name = row[1] if len(row) > 1 else ""
                    code_norm = code_raw.replace("sh.", "SH.").replace("sz.", "SZ.")
                    name_map[code_norm] = code_name
        except Exception as e:
            self._logger.warning(f"获取股票名称失败: {e}")

        # P2（2026-10-16）：行业/名称映射兜底告警。20261015 部署端实测
        # query_stock_industry / query_stock_basic 对全部股票返回空串，
        # industry 列恒空 → 下游 factor-engine 回填 "UNKNOWN"
        # （skills/factor-engine/engine.py:557），报告行业显示 UNKNOWN。
        # 此处**不做跨源伪造映射**：westock 基础信息契约明确 industry 留空
        # （westock_adapter.py:1206 注释），akshare 适配器无行业字段——
        # 编一个映射比没有更危险。改为显式告警 + 由 data-engine run() 在
        # 结果 JSON 标注（data_fetch_warnings），让「源没给行业」与
        # 「漏填」可区分。真正的跨源行业兜底列为后续独立项。
        if not industry_map:
            self._logger.warning(
                "baostock 行业映射为空（query_stock_industry 无返回）：本批 industry 列将恒空，"
                "报告行业显示 UNKNOWN；westock/akshare 适配器不提供行业字段，暂无跨源兜底"
            )
        if not name_map:
            self._logger.warning("baostock 股票名称映射为空（query_stock_basic 无返回）：本批 name 列将恒空")

        rows = []
        for code in symbols:
            bs_code = self._format_code(code)
            row = dict.fromkeys(standard_cols)
            row["code"] = code
            row["report_date"] = period.replace("-", "")
            # P0-1 PIT 契约：baostock 无原生披露日，回填为 report_date（保守降级）
            row["disclosure_date"] = period.replace("-", "")
            row["industry"] = industry_map.get(code, "")
            row["name"] = name_map.get(code, "")

            # 成长能力
            try:
                rs = bs.query_growth_data(
                    code=bs_code, year=period_std[:4], quarter=self._quarter_from_period(period_std)
                )
                if rs is not None and rs.error_code == "0":
                    data = []
                    while rs.next():
                        data.append(rs.get_row_data())
                    if data:
                        g = dict(zip(rs.fields, data[-1], strict=False))
                        # YOYEquity YOYAsset YOYNI YOYEPSBasic
                        row["revenue_growth"] = self._to_num(g.get("YOYAsset"))
                        row["profit_growth"] = self._to_num(g.get("YOYNI"))
            except Exception as e:
                self._logger.debug(f"获取 {code} 成长数据失败: {e}")

            # 盈利能力
            try:
                rs = bs.query_profit_data(
                    code=bs_code, year=period_std[:4], quarter=self._quarter_from_period(period_std)
                )
                if rs is not None and rs.error_code == "0":
                    data = []
                    while rs.next():
                        data.append(rs.get_row_data())
                    if data:
                        p = dict(zip(rs.fields, data[-1], strict=False))
                        # roeAvg npMargin gpMargin netProfit isCutNetProfit
                        row["roe"] = self._to_num(p.get("roeAvg"))
                        # BaoStock 不直接返回 ROA，留空
                        row["roa"] = None
                        row["net_margin"] = self._to_num(p.get("npMargin"))
                        row["gross_margin"] = self._to_num(p.get("gpMargin"))
            except Exception as e:
                self._logger.debug(f"获取 {code} 盈利数据失败: {e}")

            # 偿债能力
            try:
                rs = bs.query_balance_data(
                    code=bs_code, year=period_std[:4], quarter=self._quarter_from_period(period_std)
                )
                if rs is not None and rs.error_code == "0":
                    data = []
                    while rs.next():
                        data.append(rs.get_row_data())
                    if data:
                        b = dict(zip(rs.fields, data[-1], strict=False))
                        # currentRatio quickRatio cashRatioYOYAsset liabilityToAsset
                        row["current_ratio"] = self._to_num(b.get("currentRatio"))
                        row["quick_ratio"] = self._to_num(b.get("quickRatio"))
                        row["debt_ratio"] = self._to_num(b.get("liabilityToAsset"))
            except Exception as e:
                self._logger.debug(f"获取 {code} 偿债数据失败: {e}")

            # 现金流
            try:
                rs = bs.query_cash_flow_data(
                    code=bs_code, year=period_std[:4], quarter=self._quarter_from_period(period_std)
                )
                if rs is not None and rs.error_code == "0":
                    data = []
                    while rs.next():
                        data.append(rs.get_row_data())
                    if data:
                        dict(zip(rs.fields, data[-1], strict=False))
                        # CAToAsset CFOToOR CFOToOR CFOToGr CFOToGr CAToAsset
                        # BaoStock 不直接返回绝对额 OCF，仅返回比率；ocf 留空
                        row["ocf"] = None
            except Exception as e:
                self._logger.debug(f"获取 {code} 现金流数据失败: {e}")

            # 估值指标：通过 query_history_k_data_plus 取最近交易日行情的 peTTM/pbMRQ/psTTM
            # BaoStock 日线接口支持 peTTM/pbMRQ/psTTM/pcfNcfTTM 字段
            # 取 period 对应报告期当日（或最近交易日）的估值
            try:
                # 取 period 当天前后 10 天的日线数据（避免非交易日）
                # 构造查询区间（前 10 天到 period 当天）
                from datetime import datetime, timedelta

                pdate = datetime.strptime(period_std, "%Y-%m-%d")
                start_d = (pdate - timedelta(days=15)).strftime("%Y-%m-%d")
                end_d = period_std
                rs = bs.query_history_k_data_plus(
                    bs_code,
                    "date,code,peTTM,pbMRQ,psTTM,pcfNcfTTM",
                    start_date=start_d,
                    end_date=end_d,
                    frequency="d",
                )
                if rs is not None and rs.error_code == "0":
                    data = []
                    while rs.next():
                        data.append(rs.get_row_data())
                    if data:
                        v = dict(zip(rs.fields, data[-1], strict=False))  # 取最近一条
                        row["pe_ttm"] = self._to_num(v.get("peTTM"))
                        row["pb"] = self._to_num(v.get("pbMRQ"))
                        row["ps_ttm"] = self._to_num(v.get("psTTM"))
                        # pcfNcfTTM 为现金流市盈率，非股息率，dv_ratio 仍留空
                        row["dv_ratio"] = None
            except Exception as e:
                self._logger.debug(f"获取 {code} 估值数据失败: {e}")
                row["pe_ttm"] = None
                row["pb"] = None
                row["ps_ttm"] = None
                row["dv_ratio"] = None
            else:
                # 若上面未赋值，确保为 None
                for k in ("pe_ttm", "pb", "ps_ttm", "dv_ratio"):
                    if row.get(k) is None:
                        row[k] = None

            rows.append(row)

        if not rows:
            return pd.DataFrame(columns=standard_cols)

        out = pd.DataFrame(rows, columns=standard_cols)

        # P1-1（2026-10-17）：财务指标全缺而只剩估值时，不得伪装成「取数成功」。
        # 返回空表 → 引擎按「本源无数据」继续降级（_FINANCIAL_STANDARD_COLS 列保持
        # 一致，下游 `if df.empty` 分支与 column-level 填充逻辑均不受影响）。
        if self._lacks_financial_metrics(out, fields):
            self._logger.warning(
                "baostock get_financial: %d 只标的的财务指标全部缺失（四个财报接口无返回，"
                "仅日线衍生估值有值），按『本源无数据』返回空表以触发降级链。"
                "若日志里长期出现本条，说明本环境 baostock 财报接口不可用，"
                "应由后续源（akshare/westock）补齐，而不是把全 None 的指标喂给报告。",
                len(out),
            )
            return pd.DataFrame(columns=standard_cols)

        # 如果调用方指定了 fields，按需过滤列
        # P0-1 PIT 契约：code/report_date/disclosure_date 始终保留
        if fields:
            keep = ["code", "report_date", "disclosure_date"] + [f for f in fields if f in standard_cols]
            keep = list(dict.fromkeys(keep))
            out = out[keep]

        return out.reset_index(drop=True)

    # ── 参考数据 reference（任务 #32：补 baostock 官方 API 三项）────────
    # 引擎 _build_kwargs_for_type 对 ref_dividend/basic_trade_calendar/ref_forecast
    # 返回 {}，故以下方法以 **kwargs 兜底，互不依赖引擎传参。
    def get_dividend(self, symbols: List[str] = None, **kwargs) -> pd.DataFrame:
        """分红派息（baostock query_dividend_data）。

        官方契约：query_dividend_data(code, year, yearType)
          - yearType: 公告年份(1)/预案公布年份(2)/分红年份(3)
          - 返回列：code,dividendPeriod,year,dividendType,cashDividendRatio,
                    surplusReserveToCapitalRatio,capitalSurplusReserveRatio
        归一化到标准分红契约：code/date(报告期)/dividend_type/cash_dividend_ratio。
        失败/无数据抛 DataNotFoundError 触发降级，不静默返回空。
        """
        from scripts.errors import DataNotFoundError

        symbols = symbols or []
        if not symbols:
            raise DataNotFoundError("baostock", "get_dividend 需要 symbols 参数")

        frames = []
        failed: set = set()  # OPEN-2026-0923-01：逐标的静默失败改为计数留痕（按标的去重）
        for code in symbols:
            bs_code = self._format_code(code)
            # 取最近 5 个自然年（yearType=1 公告年份）
            from datetime import datetime

            cur_year = datetime.now().year
            for year in range(cur_year, cur_year - 5, -1):
                try:
                    rs = bs.query_dividend_data(code=bs_code, year=year, yearType="1")
                except Exception as e:
                    self._logger.debug(f"baostock query_dividend_data {code} {year} 失败: {e}")
                    failed.add(code)
                    continue
                if rs is None or rs.error_code != "0":
                    failed.add(code)
                    continue
                rows = []
                while rs.next():
                    rows.append(rs.get_row_data())
                if not rows:
                    continue
                df = pd.DataFrame(rows, columns=rs.fields)
                df["code"] = code
                # dividendPeriod 形如 '2023年中报' → 取年份前缀作为报告期
                period_raw = df.get("dividendPeriod", pd.Series(["" for _ in range(len(df))]))
                df["date"] = period_raw.astype(str).str.extract(r"(\d{4})")[0].fillna("")
                df = df.rename(
                    columns={
                        "dividendType": "dividend_type",
                        "cashDividendRatio": "cash_dividend_ratio",
                    }
                )
                keep = ["code", "date", "dividend_type", "cash_dividend_ratio"]
                keep = [c for c in keep if c in df.columns]
                frames.append(df[keep])

        if failed:
            # OPEN-2026-0923-01：失败标的不再无声消失（异常或 error_code!=0 都计数）
            self._logger.warning(
                "baostock get_dividend %d/%d 只标的近 5 年查询失败（示例: %s），"
                "这些标的在本源按无数据处理，不足时由上层降级链补齐",
                len(failed),
                len(symbols),
                sorted(failed)[:5],
            )
        if not frames:
            raise DataNotFoundError("baostock", f"baostock 未返回 {symbols} 的分红派息数据")
        return pd.concat(frames, ignore_index=True)

    def get_trade_calendar(self, start_date: str = "", end_date: str = "", **kwargs) -> pd.DataFrame:
        """交易日历（baostock query_trade_dates）。

        官方契约：query_trade_dates(start_date, end_date)
          - 返回列：date, is_trading_day（'1'=交易日）
        归一化到标准日历契约：date/is_trading/month_end/quarter_end/year_end。
        失败/无数据抛 DataNotFoundError 触发降级。
        """
        from scripts.errors import DataNotFoundError

        if not start_date:
            start_date = "1990-01-01"
        if not end_date:
            from datetime import datetime

            end_date = datetime.now().strftime("%Y-%m-%d")

        self._ensure_login()
        try:
            rs = bs.query_trade_dates(start_date=start_date, end_date=end_date)
        except Exception as e:
            raise DataNotFoundError("baostock", f"baostock 交易日历查询失败: {e}", original=e)

        if rs is None or rs.error_code != "0":
            raise DataNotFoundError("baostock", "baostock 交易日历返回错误")

        rows = []
        while rs.next():
            rows.append(rs.get_row_data())
        if not rows:
            raise DataNotFoundError("baostock", "baostock 交易日历返回空")

        df = pd.DataFrame(rows, columns=rs.fields)
        df["date"] = df["date"].astype(str)
        df["is_trading"] = df.get("is_trading_day", pd.Series(["0"] * len(df))).astype(str) == "1"
        # baostock 仅给逐日交易标记，月末/季末/年末标记由本地推算
        dates = pd.to_datetime(df["date"], errors="coerce")
        df["month_end"] = dates.dt.is_month_end.fillna(False) & df["is_trading"]
        df["quarter_end"] = dates.dt.is_quarter_end.fillna(False) & df["is_trading"]
        df["year_end"] = dates.dt.is_year_end.fillna(False) & df["is_trading"]
        return df[["date", "is_trading", "month_end", "quarter_end", "year_end"]]

    def get_forecast(self, symbols: List[str] = None, **kwargs) -> pd.DataFrame:
        """业绩预告（baostock query_forecast_report）。

        官方契约：query_forecast_report(code, start_date, end_date)
          - 返回列：code,profitHalfYear,profitYear,profitQuarter,
                    profitMean,profitMin,profitMax, ...（业绩预告区间）
        归一化到标准预告契约：code/report_date/profit_mean/profit_min/profit_max。
        失败/无数据抛 DataNotFoundError 触发降级。
        """
        from scripts.errors import DataNotFoundError

        symbols = symbols or []
        if not symbols:
            raise DataNotFoundError("baostock", "get_forecast 需要 symbols 参数")

        # 默认查询最近两年区间
        from datetime import datetime, timedelta

        end_date = datetime.now().strftime("%Y-%m-%d")
        start_date = (datetime.now() - timedelta(days=730)).strftime("%Y-%m-%d")

        frames = []
        failed: set = set()  # OPEN-2026-0923-01：逐标的静默失败改为计数留痕（按标的去重）
        for code in symbols:
            bs_code = self._format_code(code)
            try:
                rs = bs.query_forecast_report(code=bs_code, start_date=start_date, end_date=end_date)
            except Exception as e:
                self._logger.debug(f"baostock query_forecast_report {code} 失败: {e}")
                failed.add(code)
                continue
            if rs is None or rs.error_code != "0":
                failed.add(code)
                continue
            rows = []
            while rs.next():
                rows.append(rs.get_row_data())
            if not rows:
                continue
            df = pd.DataFrame(rows, columns=rs.fields)
            df["code"] = code
            df = df.rename(
                columns={
                    "profitMean": "profit_mean",
                    "profitMin": "profit_min",
                    "profitMax": "profit_max",
                }
            )
            # 报告期：取 statDate 或 date 列，缺失则留空
            if "statDate" in df.columns:
                df["report_date"] = df["statDate"].astype(str)
            elif "date" in df.columns:
                df["report_date"] = df["date"].astype(str)
            else:
                df["report_date"] = ""
            keep = ["code", "report_date", "profit_mean", "profit_min", "profit_max"]
            keep = [c for c in keep if c in df.columns]
            frames.append(df[keep])

        if failed:
            # OPEN-2026-0923-01：失败标的不再无声消失（异常或 error_code!=0 都计数）
            self._logger.warning(
                "baostock get_forecast %d/%d 只标的近两年查询失败（示例: %s），"
                "这些标的在本源按无数据处理，不足时由上层降级链补齐",
                len(failed),
                len(symbols),
                sorted(failed)[:5],
            )
        if not frames:
            raise DataNotFoundError("baostock", f"baostock 未返回 {symbols} 的业绩预告数据")
        return pd.concat(frames, ignore_index=True)

    @staticmethod
    def _quarter_from_period(period_std: str) -> int:
        """从 'YYYY-MM-DD' 报告期推断季度: 1/2/3/4"""
        try:
            month = int(period_std[5:7])
            return (month - 1) // 3 + 1
        except Exception:
            return 1

    @staticmethod
    def _to_num(val):
        """安全转换为 float"""
        if val is None or val == "":
            return None
        try:
            return float(val)
        except Exception:
            return None

    # ── D3 场内基金列表（REQ-2026-1014 v1.1 数据批次，2026-10-14）────────
    # 活性验证：baostock 00.9.40 introspect 确认 query_daily_history_k_ETF 存在，
    # 签名 (date='')＝「获取某日所有 ETF 日 K 线数据」（全市场截面，非单标的时序）。
    # fund_etf_kline（按标的区间）不适用本接口——逐日循环 N 次不可行，K 线走 akshare
    # fund_etf_hist_em 单源；本方法只服务 fund_etf_list 的行情快照降级位。

    def get_fund_etf_list(self, trade_date: str = "", **kwargs) -> pd.DataFrame:
        """全市场 ETF 日 K 快照（fund_etf_list 降级源）。

        data_type: ``fund_etf_list``（无 symbol 维度，落 all.parquet）。

        参数:
            trade_date: 交易日 YYYY-MM-DD / YYYYMMDD；空 = 当日（盘前/非交易日
                        上游返回空 → DataNotFoundError 可降级）。

        返回:
            DataFrame：code/date/open/high/low/close/volume/amount/...（rs.fields
            为准，baostock 不提供基金名称列——名称列在 akshare 主源 fund_etf_spot_em）。

        异常:
            DataSourceError     —— 网络失败（_bs_query 内部已重试，fail-open 语义）
            DataNotFoundError   —— 该日无 ETF 数据（非交易日/上游空）
        """
        self._ensure_login()
        d = str(trade_date or "").replace("/", "")
        if len(d) == 8 and d.isdigit():
            d = f"{d[:4]}-{d[4:6]}-{d[6:]}"
        try:
            rs = (
                self._bs_query(bs.query_daily_history_k_ETF, date=d)
                if d
                else self._bs_query(bs.query_daily_history_k_ETF)
            )
        except Exception as e:  # noqa: BLE001
            raise DataSourceError("baostock", f"query_daily_history_k_ETF 失败: {e!r}") from e
        rows = []
        while rs.error_code == "0" and rs.next():
            rows.append(rs.get_row_data())
        if not rows:
            raise DataNotFoundError(
                "baostock",
                f"query_daily_history_k_ETF({d or '当日'}) 返回空（非交易日/休市日？）",
            )
        df = pd.DataFrame(rows, columns=list(rs.fields))
        # 数值列归一（baostock 返回全字符串）
        for col in ("open", "high", "low", "close", "volume", "amount", "preclose"):
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
        self._logger.info("baostock ETF 快照 %s: %d 行（fields=%s）", d or "当日", len(df), list(rs.fields))
        return df
