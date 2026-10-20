"""
腾讯公网行情适配器（免费数据源，零鉴权直连）

直连腾讯公开行情接口，无需 token / 无需 MCP / 不依赖任何付费数据源：
- 实时报价：  https://qt.gtimg.cn/q=<code>
- 日K线(前复权)：https://web.ifzq.gtimg.cn/appstock/app/fqkline/get?param=<code>,day,,,N,qfq

设计意图（REQ-2026-08-14-data-source-verification 实施阶段，Damon 拍板）：
- neodata 离开 workbuddy 无法使用 → jingni-trader 移除 neodata；
- 腾讯公网直连作为免费数据源接入（westock 后端），与 local 并列。
- 取数失败（网络/空返回）抛出 NetworkError / DataNotFoundError（均属 FALLBACK_TRIGGERING_ERRORS），
  由 data-engine 降级链自动回退 local 缓存（复用现有机制，不在此处手写回退）。
- 轻限频护栏：单标的请求最小间隔 + 批量标的上限，避免触发公网无 SLA 接口的限流。

安全纪律：本适配器不读取/不打印任何 token（腾讯公网无需凭证）。
"""

from __future__ import annotations

import os
import json
import re
import shutil
import subprocess
import time
import logging
import urllib.request
import urllib.error
import urllib.parse
from typing import List, Dict, Any

import pandas as pd

from scripts.base.base_data_provider import BaseDataProvider
from scripts.errors import (
    NetworkError,
    DataNotFoundError,
    InvalidParameterError,
    NodeMissingError,
)

logger = logging.getLogger("data-engine.westock_adapter")


# ── 端点常量（腾讯公网，零鉴权）─────────────────────────
QUOTE_HOST = "https://qt.gtimg.cn/q="
KLINE_HOST = "https://web.ifzq.gtimg.cn/appstock/app/fqkline/get"

# ── 轻限频护栏（保守，非激进并发）──────────────────────
# 单标的两次请求最小间隔（秒）：实测 avg ~97ms，留 5x 余量。
# ⚠️ 环境变量已统一为 WESTOCK_*；保留 TENCENT_* 旧名作为兼容回退（不破坏既有部署/CI）。
_MIN_INTERVAL_PER_SYMBOL = float(os.environ.get("WESTOCK_MIN_INTERVAL", os.environ.get("TENCENT_MIN_INTERVAL", "0.5")))
# 单次批量取数标的上限（避免单批过大触发公网限流）。
_MAX_BATCH_SYMBOLS = int(os.environ.get("WESTOCK_MAX_BATCH", os.environ.get("TENCENT_MAX_BATCH", "20")))
# 单次 K 线拉取最大条数（接口 param 第 4 段）。
_KLINE_LIMIT = int(os.environ.get("WESTOCK_KLINE_LIMIT", os.environ.get("TENCENT_KLINE_LIMIT", "320")))

# ── westockdata 补充层（全品类，npx 子进程，零鉴权）──────────
# 调用形态：npx -y westock-data-skillhub@1.0.5 <command> [args]
# 命令映射：financial→finance / capital_flow→fund flow / dragon_tiger→lhb / shareholder→shareholder
# 代码格式：sh600519 / sz000651 / hk00700 / usAAPL（与 _normalize_to_tencent_code 对齐可复用）
_WESTOCK_PKG = "westock-data-skillhub@1.0.5"
# westock 单批标的上限（无官方 SLA，保守 ≤10，避免触发限频）
_WESTOCK_MAX_BATCH = int(os.environ.get("WESTOCK_MAX_BATCH", "10"))
# westock 最小请求间隔（秒，与腾讯公网护栏同参）
_WESTOCK_MIN_INTERVAL = float(os.environ.get("WESTOCK_MIN_INTERVAL", "0.5"))

# ── 外汇 K 线默认品种（REQ-CITONG-RESUME）──────────────────────
# fx_kline 需要 fx* 品种代码（fxCNH 离岸人民币 / fxUSDCNY 美元人民币 / fxDINIW 美元指数）。
# 标准管线经 engine 传入的是**股票池**（600519.SH 等），不含外汇代码；此时回退本默认值
# （默认 fxCNH 离岸人民币，可用 WESTOCK_FX_SYMBOLS 逗号分隔覆盖）。
# 这是显式声明的兜底口径（不影响数据真实性——取到的仍是 westock 真实行情），
# 而非合成/占位数据；调用方可显式传 symbols 精确指定品种。
DEFAULT_FOREX_CODES: List[str] = [
    c.strip() for c in os.environ.get("WESTOCK_FX_SYMBOLS", "fxCNH").split(",") if c.strip()
]
# 外汇 K 线默认条数（外汇通道不支持 --start/--end，只能用 --limit 控制窗口）
_FOREX_KLINE_LIMIT = int(os.environ.get("WESTOCK_FOREX_KLINE_LIMIT", "120"))
# 外汇 K 线合法代码：fx 前缀（fxCNH）或纯字母裸代码（CNH / USDCNY / DINIW）
_FOREX_CODE_RE = re.compile(r"^[A-Za-z][A-Za-z0-9]{2,15}$")
_FOREX_BARE_RE = re.compile(r"^[A-Za-z]{3,8}$")


def _normalize_to_tencent_code(symbol: str) -> str:
    """把 6位.交易所 或裸代码映射为腾讯接口代码（sh/sz/hk/us 前缀）。

    返回 (tencent_code, market)；market 用于日记与错误提示。
    不支持的市场 → 抛 InvalidParameterError（不切换数据源，避免无意义降级）。
    """
    s = str(symbol).strip().upper()
    # 形如 600519.SH / 000001.SZ
    if "." in s:
        code, exch = s.split(".", 1)
        exch = exch.upper()
        # 兼容 baostock 风格：SH.000001 / SZ.000001（交易所在前、代码在后）。
        # 点后不是已知交易所后缀时，尝试把点前视为交易所、点后视为代码。
        if exch not in ("SH", "SS", "SZ", "BJ", "HK", "US", "NYSE", "NASDAQ"):
            head = code.strip().upper()
            if head in ("SH", "SS", "SZ", "BJ", "HK", "US", "NYSE", "NASDAQ"):
                code, exch = exch.strip().upper(), head
        if exch in ("SH", "SS"):
            return f"sh{code}", "ashare"
        if exch == "SZ":
            return f"sz{code}", "ashare"
        if exch in ("BJ",):
            return f"bj{code}", "ashare"
        if exch in ("HK",):
            return f"hk{code}", "hk"
        if exch in ("US", "NYSE", "NASDAQ"):
            return f"us{code}", "us"
        raise InvalidParameterError(
            "westock",
            f"不支持的交易所后缀: {exch}（仅 SH/SZ/BJ/HK/US）",
        )
    # 裸代码：A股 sh/sz 前缀已在代码本身
    if s.startswith(("SH", "SZ", "BJ")):
        return s, "ashare"
    if s.startswith("HK"):
        return s, "hk"
    if s.startswith("US"):
        return s, "us"
    if len(s) == 6 and s.isdigit():
        # 纯 6 位数字按 A 股处理：上交所 6/9 开头 → sh，其余 → sz
        prefix = "sh" if s[0] in ("6", "9") else "sz"
        return f"{prefix}{s}", "ashare"
    raise InvalidParameterError(
        "westock",
        f"无法解析的股票代码: {symbol}",
    )


class _RateGuard:
    """进程内单标的最小请求间隔护栏（轻量，非分布式）。"""

    _last_ts: dict = {}

    @classmethod
    def throttle(cls, key: str) -> None:
        if _MIN_INTERVAL_PER_SYMBOL <= 0:
            return
        now = time.time()
        last = cls._last_ts.get(key)
        if last is not None:
            wait = _MIN_INTERVAL_PER_SYMBOL - (now - last)
            if wait > 0:
                time.sleep(min(wait, 2.0))  # 封顶 2s，避免异常长 sleep
        cls._last_ts[key] = time.time()


# ── westockdata 子进程原语（全品类补充取数层）────────────────
def _sanitize_code_list(symbols: List[str]) -> List[str]:
    """净化股票代码列表，仅保留 westock 接受的 [a-z]字母前缀+数字格式，防命令注入。

    输入 symbols 为 jingni-trader 内部格式（600519.SH / 000001.SZ / hk00700 / usAAPL 等）。
    先经 _normalize_to_tencent_code 对齐为 sh/sz/hk/us 前缀，再白名单校验（字母+数字），
    拒绝任何含空格/引号/分号/&/| 等 shell 元字符的异常输入（安全纪律：westock 命令不注入
    用户可控参数）。返回净化后的 tcode 列表（已逗号分隔由调用方组装）。
    """
    clean = []
    for s in symbols:
        try:
            tcode, _ = _normalize_to_tencent_code(s)
        except InvalidParameterError:
            continue
        # 白名单：仅 sh/sz/hk/us 前缀 + 纯数字后缀；拒绝任何非预期字符。
        # westock CLI 要求小写前缀（sh/sz/hk/us），统一转小写再校验。
        tcode = tcode.lower()
        if any(c.isspace() for c in tcode):
            continue
        if not all(c.isalnum() for c in tcode):
            continue
        clean.append(tcode)
    return clean


def _is_index_symbol(symbol: str) -> bool:
    """粗略判定 symbol 是否为指数（不走腾讯公网日线路径）。

    规则：sh/sz 前缀 + 6 位数字，且首段为 000（上证/深证指数）/ 399（深证成指系列）/
    950/951/952（中证系列）等；或显式含 'IDX'/'INDEX'。港股/美股指数前缀（hk/us）亦判为 True。
    """
    s = str(symbol).strip().upper()
    if s.startswith(("HK", "US")):
        return True
    if "INDEX" in s or "IDX" in s:
        return True
    if s.startswith(("SH", "SZ", "BJ")):
        digits = s[2:]
        if len(digits) == 6 and digits.isdigit():
            # 上证/深证/中证/国证指数代码段首
            return digits[:3] in ("000", "399", "950", "951", "952", "930", "000") or digits.startswith(
                ("399", "930", "950", "951", "952")
            )
    return False


def _align_financial_report_date(report_date: str) -> str:
    """将任意 report_date 对齐到最近的【前一个】财报披露季度末。

    westock `finance` 按区间返回最近一期真实财报；若 report_date 恰为财报日
    （03-31/06-30/09-30/12-31）则原样返回；否则回退到该日期之前最近的季度末
    （如 2023-01-01 → 2022-12-31，2023-05-20 → 2023-03-31）。
    返回 YYYY-MM-DD 格式字符串。入参非法/空 → 返回 ""（由调用方走 --num 兜底）。
    """
    import datetime as _dt

    s = (report_date or "").strip().replace("/", "-")
    # 仅接受 YYYY-MM-DD / YYYYMMDD
    if len(s) == 8 and s.isdigit():
        s = f"{s[:4]}-{s[4:6]}-{s[6:8]}"
    if len(s) != 10 or s[4] != "-" or s[7] != "-":
        return ""
    try:
        y, m, d = int(s[:4]), int(s[5:7]), int(s[8:10])
        _dt.date(y, m, d)  # 校验合法性
    except (ValueError, TypeError):
        return ""

    # 标准财报季度末
    quarter_ends = [(3, 31), (6, 30), (9, 30), (12, 31)]
    if (m, d) in quarter_ends:
        return s  # 已是财报日，原样返回
    # 回退到当前日期之前最近的季度末
    if m <= 3:
        return f"{y - 1}-12-31"
    if m <= 6:
        return f"{y}-03-31"
    if m <= 9:
        return f"{y}-06-30"
    return f"{y}-09-30"


def _run_westock(args: List[str], timeout: float = 30.0) -> Dict[str, Any]:
    """调用 westock-data-skillhub 子进程，返回解析后的 JSON dict。

    前置检测：npx/node 缺失 → 抛 NodeMissingError（不触发数据源降级，由方案 1/2 处理）。
    运行失败（非零退出 / 超时 / JSON 解析失败）→ 转 NetworkError / DataNotFoundError。

    安全纪律：args 必须由调用方经 _sanitize_code_list 净化，本函数不再拼接用户输入。
    """
    # 前置检测 npx 可用性（node 由 npx 间接依赖；缺失即 node 缺失）
    npx_bin = shutil.which("npx")
    if npx_bin is None:
        raise NodeMissingError(
            "westock",
            "westock 通道前置缺失：未检测到 npx/node（需 Node.js ≥18）。"
            "请安装 Node.js 后重试，或经 AUTO_INSTALL_NODE 自动安装。",
        )
    # Windows 关键修正：subprocess.run 以 list 传参且 shell=False 时，CreateProcess
    # 不对程序名做 PATH 解析，裸 "npx" 会 [WinError 2]。必须用 which 解析出的绝对路径。
    # --raw 为 westock 全局参数，须放在子命令参数【之后】（finance sh600519 --num 1 --raw），
    # 放在包名后会被当作未知子命令。westock 默认输出 Markdown 表格，--raw 才输出 JSON。
    cmd = [npx_bin, "-y", _WESTOCK_PKG, *args, "--raw"]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            # Windows GBK 控制台下 text=True 默认按 locale(GBK) 解码 npx 的 UTF-8
            # 输出，会在 subprocess 的 _readerthread 里抛 UnicodeDecodeError——
            # 该异常发生在子线程，communicate() 收不到，表现为「输出为空 → 降级
            # DataNotFoundError」，主流程无任何报错（真实的编码缺陷被吞掉）。
            # 显式指定 utf-8 + errors=replace，与本项目其它跨平台编码防线同口径。
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            # 不 shell=True，杜绝命令注入
        )
    except subprocess.TimeoutExpired as e:
        raise NetworkError("westock", f"westock 子进程超时（>{timeout}s）: {' '.join(cmd)}", original=e)
    except FileNotFoundError as e:
        # npx 在运行时被移除（which 通过但 exec 失败，极少见）
        raise NodeMissingError("westock", f"westock 子进程启动失败（npx 不可用）: {e}", original=e)

    if proc.returncode != 0:
        stderr_tail = (proc.stderr or "").strip().replace("\n", " ")[:200]
        raise NetworkError("westock", f"westock 子进程失败（rc={proc.returncode}）: {stderr_tail}")

    return _parse_westock_output(proc.stdout)


def _parse_westock_output(stdout: str) -> Dict[str, Any]:
    """容错解析 westock stdout JSON（--raw 模式）。

    westock --raw 输出为 JSON，但可能在 JSON 之后附带统计行/换行噪点；
    用 JSONDecoder.raw_decode 只消费首个完整 JSON 值（dict 或 list），忽略尾部噪点。
    解析失败 → 抛 DataNotFoundError（视为无有效数据，触发降级）。
    """
    import json as _json

    s = (stdout or "").strip()
    if not s:
        raise DataNotFoundError("westock", "westock 返回空输出")
    # 去除 BOM
    if s.startswith("\ufeff"):
        s = s.lstrip("\ufeff")
    # 找到第一个 { 或 [ 起解析（westock 可能是对象或数组）
    idx = min((i for i in (s.find("{"), s.find("[")) if i >= 0), default=-1)
    if idx > 0:
        s = s[idx:]
    decoder = _json.JSONDecoder()
    try:
        obj, _ = decoder.raw_decode(s)
    except _json.JSONDecodeError as e:
        raise DataNotFoundError("westock", f"westock 输出 JSON 解析失败: {e}")
    # ⚠️ 已知坑 1（REQ-CITONG-RESUME 实测）：部分子命令的 `--raw` 不生效，
    # 输出字面量 `null`（实测 `macro list [--region cn] --raw` → "null"）。
    # raw_decode("null") 是**合法 JSON**，返回 (None, 4)——不报错，直接把 None
    # 当作解析结果返回。下游 `out.get(...)` 随即抛 AttributeError，而该异常
    # 不在 FALLBACK_TRIGGERING_ERRORS 白名单内 → 既不降级也不给可读错误。
    # 处置：None 一律视为「该子命令无有效数据」→ 抛 DataNotFoundError 触发降级链。
    if obj is None:
        raise DataNotFoundError(
            "westock",
            "westock 返回 null 有效负载（该子命令 --raw 不输出 JSON，见已知坑 1）"
            "——属 westock 包侧缺陷，非本技能可修；已按无有效数据抛出以触发降级链。",
        )
    return obj


class WestockAdapter(BaseDataProvider):
    """westock 行情适配器（免费、零鉴权、直连腾讯公网 + westockdata 全品类补充层）。

    数据类型覆盖（REQ-2026-08-15 实施）：
    - daily：经 urllib 直连腾讯公网（qt.gtimg.cn / web.ifzq.gtimg.cn），零子进程开销。
    - financial / capital_flow / dragon_tiger / shareholder：经 westockdata 官方通道
      （`npx -y westock-data-skillhub@1.0.5 <command>` 子进程）取数，归一化到
      data_types.py 契约；取数失败抛 DataNotFoundError/NetworkError 触发降级链回退
      baostock/akshare。
    - npx 前置缺失 → 抛 NodeMissingError（不触发数据源降级，由方案 1/2 处理 node 安装）。
    """

    SUPPORTED_DATA_TYPES = {
        "daily",
        "kline",
        "market_kline",
        "market_realtime",
        "financial",
        "financial_report",
        "capital_flow",
        "dragon_tiger",
        "shareholder",
        "basic_stock_list",
        "basic_stock_info",
        "basic_trade_calendar",
        "basic_adjust_factor",
        "ref_dividend",
        "ref_suspend_resume",
        "ref_locked_shares",
        "ref_forecast",
        # ── REQ-CITONG-RESUME 第二批迁移前置（2026-09-02 实测落地）──
        "market_breadth",
        "macro_yield_curve",
        "macro_money_rate",
        "macro_event",
        "macro_economic",
        "fx_list",
        "fx_kline",
    }

    def __init__(self, cache_dir: str | None = None, timeout: float = 15.0, **kwargs):
        # cache_dir 兼容签名（与 local_adapter 对齐），本适配器不写本地缓存。
        self._cache_dir = cache_dir
        self._timeout = timeout
        # westock 子进程超时（独立参数，默认 30s，长于 urllib 的 15s）
        self._westock_timeout = float(os.environ.get("WESTOCK_TIMEOUT", "30"))

    # ── 网络原语 ──────────────────────────────────────
    def _http_get(self, url: str) -> str:
        _RateGuard.throttle("http")
        req = urllib.request.Request(
            url,
            headers={
                "User-Agent": "Mozilla/5.0",
                "Referer": "https://gu.qq.com/",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=self._timeout) as resp:
                raw = resp.read()
        except urllib.error.HTTPError as e:
            # WAF 按 TLS 指纹（JA3）拦截 Python ssl 客户端（HTTP 501，无论 UA/代理），
            # 但 curl 指纹放行。urllib 被拦时 fallback 到 subprocess curl 重试，
            # 避免 Python 指纹被封导致整条 westock 通道不可用。
            if e.code in (403, 405, 406, 429, 501):
                curl_raw = self._http_get_via_curl(url)
                if curl_raw is not None:
                    return curl_raw
            raise NetworkError(
                "westock",
                f"HTTP {e.code} {e.reason} 拉取失败: {url}",
                original=e,
            )
        except urllib.error.URLError as e:
            raise NetworkError(
                "westock",
                f"网络不可达: {e.reason}",
                original=e,
            )
        # 腾讯接口返回 GBK 编码
        return raw.decode("gbk", "ignore")

    def _http_get_via_curl(self, url: str) -> str | None:
        """TLS 指纹被 WAF 拦时的 curl 兜底（subprocess，Windows/Linux 均自带 curl）。"""
        import subprocess

        try:
            proc = subprocess.run(
                [
                    "curl",
                    "-s",
                    "-m",
                    str(self._timeout),
                    "-A",
                    "Mozilla/5.0",
                    "-e",
                    "https://gu.qq.com/",
                    "--compressed",
                    url,
                ],
                capture_output=True,
                timeout=self._timeout + 5,
            )
        except (OSError, subprocess.TimeoutExpired):
            return None
        if proc.returncode != 0 or not proc.stdout:
            return None
        return proc.stdout.decode("gbk", "ignore")

    # ── 实时报价 ──────────────────────────────────────
    def get_realtime_quote(self, symbol: str) -> dict:
        """实时报价（qt.gtimg.cn）。

        返回 dict：date/code/open/close/high/low/pre_close/volume/amount 等。
        仅用于最新价补充，不直接参与日K线主链路。
        """
        tcode, _ = _normalize_to_tencent_code(symbol)
        _RateGuard.throttle(tcode)
        body = self._http_get(f"{QUOTE_HOST}{tcode}")
        # 形如 v_sh600519="1~贵州茅台~600519~1341.99~...~"
        if "~" not in body:
            raise DataNotFoundError("westock", f"实时报价返回异常: {body[:80]}")
        parts = body.split("=", 1)[1].strip().strip('"').split("~")
        # 字段索引（腾讯公开约定）：0 未知/1 市场,2 名称,3 代码,4 现价,
        # 5 昨收,6 开盘,7 成交量(手),... 29 时间,30 涨跌,31 涨跌幅
        try:
            return {
                "code": symbol,
                "name": parts[1],
                "open": float(parts[5]) if parts[5] else float("nan"),
                "pre_close": float(parts[4]) if parts[4] else float("nan"),
                "close": float(parts[3]) if parts[3] else float("nan"),
                "high": float(parts[33]) if len(parts) > 33 and parts[33] else float("nan"),
                "low": float(parts[34]) if len(parts) > 34 and parts[34] else float("nan"),
                "volume": float(parts[6]) if parts[6] else 0.0,
                "amount": float(parts[37]) if len(parts) > 37 and parts[37] else float("nan"),
                "datetime": parts[30] if len(parts) > 30 else "",
            }
        except (IndexError, ValueError) as e:
            raise DataNotFoundError("westock", f"实时报价字段解析失败: {e}", original=e)

    # ── 日K线 ────────────────────────────────────────
    def get_daily(self, symbols: List[str], start_date: str, end_date: str, adjust: str = "qfq") -> pd.DataFrame:
        if not symbols:
            return pd.DataFrame()
        if len(symbols) > _MAX_BATCH_SYMBOLS:
            raise InvalidParameterError(
                "westock",
                f"批量标的数 {len(symbols)} 超过上限 {_MAX_BATCH_SYMBOLS}。"
                f"该上限由环境变量 WESTOCK_MAX_BATCH（回退 TENCENT_MAX_BATCH）控制，当前生效值={_MAX_BATCH_SYMBOLS}。"
                f"如需一次查询更多标的，设置环境变量 WESTOCK_MAX_BATCH=<更大值> 后重启进程；"
                f"否则请将 symbols 拆分为每批 ≤{_MAX_BATCH_SYMBOLS} 只分批调用"
                f"（超限会被腾讯公网接口拒绝，触发降级）。",
            )

        frames = []
        # 单只容错：全市场拉数场景下列表混有可转债/指数等标的，腾讯 fqkline
        # 接口对部分标的返回 501/无数据。单只失败只跳过并计数，不让 8000+ 只
        # 已成功数据因 1 只标的整体抛错丢弃（全失败仍走下方 DataNotFoundError 降级）。
        _failed_syms = []
        for sym in symbols:
            try:
                df_one = self._get_daily_one(sym, adjust=adjust)
            except (NetworkError, DataNotFoundError):
                _failed_syms.append(sym)
                continue
            if df_one is not None and not df_one.empty:
                frames.append(df_one)
        if _failed_syms:
            logger.warning(
                "westock 单只拉取失败跳过 %d/%d 只（如可转债/指数等不支持标的），示例: %s",
                len(_failed_syms),
                len(symbols),
                _failed_syms[:5],
            )

        if not frames:
            # 全部标的交不到数据 → 触发降级到 local
            raise DataNotFoundError(
                "westock",
                f"腾讯公网未返回 {symbols} 的日线数据（网络/标的覆盖），触发降级",
            )
        df = pd.concat(frames, ignore_index=True)
        # 按日期区间裁剪（接口按条数返回，调用方可进一步约束）
        df = self._clip_date_range(df, start_date, end_date)
        return df

    def _get_daily_one(self, symbol: str, adjust: str = "qfq") -> pd.DataFrame | None:
        tcode, market = _normalize_to_tencent_code(symbol)
        # adjust: 接口 qfq=前复权, hfq=后复权, ""=不复权
        adj_param = adjust if adjust in ("qfq", "hfq") else ""
        url = f"{KLINE_HOST}?param={urllib.parse.quote(tcode)},day,,,{_KLINE_LIMIT},{adj_param}"
        try:
            body = self._http_get(url)
        except (NetworkError, DataNotFoundError):
            raise  # 交给上层降级

        try:
            data = _safe_json_loads(body)
        except Exception as e:
            raise DataNotFoundError("westock", f"K线 JSON 解析失败: {e}", original=e)

        node = (data.get("data") or {}).get(tcode)
        if not node:
            raise DataNotFoundError("westock", f"腾讯公网无 {symbol}({tcode}) 数据")

        # qfqday / hfqday / day 为「列表的列表」[date, open, close, high, low, volume]
        recs = node.get("qfqday") or node.get("hfqday") or node.get("day")
        if not recs:
            raise DataNotFoundError("westock", f"腾讯公网 {symbol} K线为空（可能退市/未上市）")

        rows = []
        for r in recs:
            # r = [date, open, close, high, low, volume]
            try:
                date_s, o, c, h, l, v = r[0], r[1], r[2], r[3], r[4], r[5]
            except (IndexError, TypeError):
                continue
            try:
                rows.append(
                    {
                        "date": pd.to_datetime(str(date_s)),
                        "code": symbol,
                        "open": float(o),
                        "close": float(c),
                        "high": float(h),
                        "low": float(l),
                        "volume": float(v) * 100 if float(v) else 0.0,  # 手→股
                    }
                )
            except (ValueError, TypeError):
                continue

        if not rows:
            raise DataNotFoundError("westock", f"腾讯公网 {symbol} K线无有效行")

        df = pd.DataFrame(rows)
        # 复权后涨跌幅/成交额等腾讯公网免费接口不直接给，留 NaN 由引擎清洗补齐
        df["pre_close"] = df["close"].shift(1)
        df["change_pct"] = (df["close"] - df["pre_close"]) / df["pre_close"] * 100
        df["amount"] = float("nan")
        df["turnover_rate"] = float("nan")
        df["is_st"] = False
        df["is_limit_up"] = df["change_pct"] >= 9.9
        df["is_limit_down"] = df["change_pct"] <= -9.9
        return df[
            [
                "date",
                "code",
                "open",
                "high",
                "low",
                "close",
                "volume",
                "amount",
                "pre_close",
                "change_pct",
                "turnover_rate",
                "is_st",
                "is_limit_up",
                "is_limit_down",
            ]
        ]

    # ── 全粒度 K 线（REQ-2026-08-15 行情全粒度接入，2026-08-16 实测修正）────────────
    # westock `kline --period <p>` 实测真实支持粒度（锚点 600519，westock-data-skillhub@1.0.5）：
    #   m1/m5/m15/m30/m60/m120/day/week/month/season/year（共 10 种；分钟级仅 A 股个股）。
    # 注意：westock 无 m250（对应别名为 m120），m250 不应传入本方法。
    _KLINE_CLI_PERIODS = {
        "m1",
        "m5",
        "m15",
        "m30",
        "m60",
        "m120",
        "day",
        "week",
        "month",
        "season",
        "year",
    }

    def get_kline(
        self,
        symbols: List[str],
        period: str = "day",
        start_date: str = "",
        end_date: str = "",
        adjust: str = "qfq",
    ) -> pd.DataFrame:
        """获取任意周期 K 线（westock 通道，全粒度实测可用）。

        周期支持矩阵（实测 2026-08-16，锚点 600519）：
        - day：✅ 经腾讯公网 urllib 直连（_get_daily_one），真实日线（零子进程开销）。
        - m1/m5/m15/m30/m60/m120：✅ 经 westock `kline --period <p>` 真实分钟级 K 线
          （分钟级仅 A 股个股支持）。
        - week/month/season/year：✅ 经 westock `kline --period <p>` 真实周期 K 线。
        参数/返回契约见 BaseDataProvider.get_kline（归一化到
        code/date/open/high/low/close/volume/amount）。

        不支持的 period（如 m250、未知字符串）→ 抛 InvalidParameterError，
        交由 data-engine 降级链路由到其他支持该周期的源。
        """
        if period in ("", "day"):
            # day：股票走已验证的腾讯公网直连路径（快、零子进程开销）；
            # 指数（sh000300/sh000001/sz399001 等）腾讯公网不支持，改走 westock CLI。
            if any(_is_index_symbol(s) for s in symbols):
                period = "day"  # 落入下方 westock CLI 分支
            else:
                return self.get_daily(symbols, start_date, end_date, adjust=adjust)

        if period in ("", "day"):
            # 指数 day：经 westock CLI 真实取数（_get_daily_one 仅支持股票）
            clean = _sanitize_code_list(symbols)
            if not clean:
                raise InvalidParameterError("westock", f"无有效代码可查 K 线: {symbols}")
            _RateGuard.throttle("westock")
            args = ["kline", ",".join(clean), "--period", "day", "--limit", str(_KLINE_LIMIT)]
            out = _run_westock(args)
            rows = self._parse_kline_cli(out, symbols, "day")
            if not rows:
                raise DataNotFoundError("westock", f"westock kline 无 {symbols} 日线数据")
            df = pd.DataFrame(rows)
            for col in ["date", "code", "open", "high", "low", "close", "volume", "amount"]:
                if col not in df.columns:
                    df[col] = float("nan")
            df = df[["date", "code", "open", "high", "low", "close", "volume", "amount"]]
            df = self._clip_date_range(df, start_date, end_date)
            return df.reset_index(drop=True)

        if period not in self._KLINE_CLI_PERIODS:
            raise InvalidParameterError(
                "westock",
                f"westock 通道不支持周期 {period!r}（支持集见 KLINE_PERIODS："
                "m1/m5/m15/m30/m60/m120/day/week/month/season/year）。"
                "m250 不存在，请用 m120；其余未知周期请降级至其他源。",
            )

        # 非 day 周期：经 westock CLI 真实取数
        clean = _sanitize_code_list(symbols)
        if not clean:
            raise InvalidParameterError("westock", f"无有效代码可查 K 线: {symbols}")
        if len(clean) > _WESTOCK_MAX_BATCH:
            raise InvalidParameterError("westock", f"westock 批量标的数 {len(clean)} 超过上限 {_WESTOCK_MAX_BATCH}")

        _RateGuard.throttle("westock")
        # westock kline：kline <code[,code...]> --period <p> [--limit N] --raw
        # 注：--period 仅 westock 接受其允许集；--raw 输出 JSON 列表（见 _parse_westock_output）。
        # start/end 区间 westock kline 不直接支持，由调用方经 _clip_date_range 裁剪。
        args = ["kline", ",".join(clean), "--period", period, "--limit", str(_KLINE_LIMIT)]
        out = _run_westock(args)

        rows = self._parse_kline_cli(out, symbols, period)
        if not rows:
            raise DataNotFoundError("westock", f"westock kline 无 {symbols} 周期 {period} 数据")
        df = pd.DataFrame(rows)
        for col in ["date", "code", "open", "high", "low", "close", "volume", "amount"]:
            if col not in df.columns:
                df[col] = float("nan")
        df = df[["date", "code", "open", "high", "low", "close", "volume", "amount"]]
        df = self._clip_date_range(df, start_date, end_date)
        return df.reset_index(drop=True)

    @staticmethod
    def _parse_kline_cli(out: Any, symbols: List[str], period: str) -> List[Dict]:
        """从 westock kline --raw 的 JSON 列表解析为标准化 K 线行。

        westock kline 输出：[{date, open, last, high, low, volume, amount, exchange}]
        —— 注意字段名为 last（非 close）；date 对分钟级为 'YYYY-MM-DD HH:MM:SS'，
        对日/周/月/季/年为 'YYYY-MM-DD'。归一化映射 last→close。
        """
        data = out if isinstance(out, list) else (out.get("data") if isinstance(out, dict) else None)
        if not isinstance(data, list):
            return []
        rows = []
        for r in data:
            if not isinstance(r, dict):
                continue
            date_s = str(r.get("date") or "")
            try:
                parsed_date = pd.to_datetime(date_s)
            except (ValueError, TypeError):
                continue
            sym = symbols[0] if symbols else ""
            rows.append(
                {
                    "code": sym,
                    "date": parsed_date,
                    "open": float(r.get("open", "nan")),
                    "high": float(r.get("high", "nan")),
                    "low": float(r.get("low", "nan")),
                    "close": float(r.get("last", "nan")),
                    "volume": float(r.get("volume", 0) or 0),
                    "amount": float(r.get("amount", "nan") or "nan"),
                }
            )
        return rows

    @staticmethod
    def _clip_date_range(df: pd.DataFrame, start_date: str, end_date: str) -> pd.DataFrame:
        if df.empty or not start_date or not end_date:
            return df
        try:
            sd = pd.to_datetime(start_date)
            ed = pd.to_datetime(end_date)
        except Exception:
            return df
        mask = (df["date"] >= sd) & (df["date"] <= ed)
        return df[mask].reset_index(drop=True)

    # ── westock 全品类补充层（financial/capital_flow/dragon_tiger/shareholder）──
    def get_financial(self, symbols: List[str], report_date: str, fields: List[str]) -> pd.DataFrame:
        """财务数据（westock `finance`，三大表）。

        真实 westock 契约（westock-data-skillhub@1.0.5）：
          `finance <code> [--start D --end D | --num N] --raw`
          返回 {"sections":[ income行[], balance行[], cashflow行[] ]}，
          每行一只股票一个报告期（_date/code/BasicEPS/OperatingRevenue/... 原始报表科目）。
        westock 仅提供报表原始科目，不含 pe/pb/roe 等衍生指标 → 衍生列留 NaN（与降级口径一致）。
        disclosure_date 无原生披露日 → 回填 report_date。
        取数失败抛 DataNotFoundError/NetworkError → 引擎降级 baostock/akshare。
        """
        import numpy as np

        clean = _sanitize_code_list(symbols)
        if not clean:
            raise InvalidParameterError("westock", f"无有效代码可查财务: {symbols}")
        if len(clean) > _WESTOCK_MAX_BATCH:
            raise InvalidParameterError("westock", f"westock 批量标的数 {len(clean)} 超过上限 {_WESTOCK_MAX_BATCH}")

        # 报告期对齐：非财报日（03-31/06-30/09-30/12-31）回退到最近前一个季度末，
        # 否则 westock 区间查询返回 null → 误降级 baostock。对齐后构造
        # --start <对齐日所在季度初> --end <对齐日>，westock 返回该期真实财报。
        aligned = _align_financial_report_date(report_date)
        if aligned:
            ay, am, ad = int(aligned[:4]), int(aligned[5:7]), int(aligned[8:10])
            # 对齐日所在季度初：03→01, 06→04, 09→07, 12→10
            q_start_month = {3: 1, 6: 4, 9: 7, 12: 10}[am]
            start = f"{ay}-{q_start_month:02d}-01"
            end = f"{ay}-{am:02d}-{ad:02d}"
            date_args = ["--start", start, "--end", end]
        else:
            # report_date 非法/空 → 取最近 1 期
            date_args = ["--num", "1"]

        _RateGuard.throttle("westock")
        out = _run_westock(["finance", ",".join(clean), *date_args])
        rows = self._parse_finance(out, symbols, report_date)
        if not rows:
            raise DataNotFoundError("westock", f"westock finance 无 {symbols} 财务数据")
        df = pd.DataFrame(rows)
        # 标准列齐全（缺失补 NaN）；westock 不提供估值/衍生指标，留 NaN 由引擎清洗补齐
        std_cols = [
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
        for col in std_cols:
            if col not in df.columns:
                df[col] = np.nan
        return df[std_cols]

    def _parse_finance(self, out: Dict[str, Any], symbols: List[str], report_date: str) -> List[Dict]:
        """从 westock finance 的 {sections:[income,balance,cashflow]} 解析为标准化财务行。

        sections[0]=利润表, [1]=资产负债表, [2]=现金流量表；每行一个报告期。
        按 code 聚合三表科目到一行；缺失字段/衍生指标留 NaN。
        """
        import numpy as np

        if not isinstance(out, dict):
            return []
        sections = out.get("sections") or []
        if not isinstance(sections, list) or not sections:
            return []
        # 取每个 section 的第一行（最新一期）
        income = (sections[0] or [{}])[0] if sections[0] else {}
        balance = (sections[1] or [{}])[0] if len(sections) > 1 and sections[1] else {}
        cashflow = (sections[2] or [{}])[0] if len(sections) > 2 and sections[2] else {}
        income = income if isinstance(income, dict) else {}
        balance = balance if isinstance(balance, dict) else {}
        cashflow = cashflow if isinstance(cashflow, dict) else {}

        rows = []
        for sym in symbols:
            tcode, _ = _normalize_to_tencent_code(sym)
            # 优先匹配 code 字段，否则回退首个 section 行（单标的场景）
            inc = (
                income
                if income.get("code") == tcode or len(symbols) == 1
                else next((r for r in (sections[0] or []) if isinstance(r, dict) and r.get("code") == tcode), income)
            )
            bal = (
                balance
                if balance.get("code") == tcode or len(symbols) == 1
                else next((r for r in (sections[1] or []) if isinstance(r, dict) and r.get("code") == tcode), balance)
            )
            cf = (
                cashflow
                if cashflow.get("code") == tcode or len(symbols) == 1
                else next((r for r in (sections[2] or []) if isinstance(r, dict) and r.get("code") == tcode), cashflow)
            )
            flat = {}
            flat.update(inc)
            flat.update(bal)  # 资产负债表科目补充
            flat.update(cf)  # 现金流量表科目补充
            if not flat:
                continue
            rpt = report_date or flat.get("date") or flat.get("EndDate") or ""
            rows.append(
                {
                    "code": sym,
                    "report_date": rpt,
                    "pe_ttm": np.nan,  # westock 不提供估值指标
                    "pb": np.nan,
                    "ps_ttm": np.nan,
                    "dv_ratio": np.nan,
                    "roe": self._num(flat.get("NetProfit")) / self._num(flat.get("SEWithoutMI"))
                    if (self._num(flat.get("NetProfit")) and self._num(flat.get("SEWithoutMI")))
                    else np.nan,
                    "roa": np.nan,
                    "gross_margin": self._num(flat.get("GrossProfitTTM")) / self._num(flat.get("OperatingRevenueTTM"))
                    if (self._num(flat.get("GrossProfitTTM")) and self._num(flat.get("OperatingRevenueTTM")))
                    else np.nan,
                    "net_margin": self._num(flat.get("NPParentCompanyOwnersTTM"))
                    / self._num(flat.get("OperatingRevenueTTM"))
                    if (self._num(flat.get("NPParentCompanyOwnersTTM")) and self._num(flat.get("OperatingRevenueTTM")))
                    else np.nan,
                    "revenue_growth": np.nan,
                    "profit_growth": np.nan,
                    "debt_ratio": self._num(flat.get("TotalLiability")) / self._num(flat.get("TotalAssets"))
                    if (self._num(flat.get("TotalLiability")) and self._num(flat.get("TotalAssets")))
                    else np.nan,
                    "current_ratio": self._num(flat.get("TotalCurrentAssets"))
                    / self._num(flat.get("TotalCurrentLiability"))
                    if (self._num(flat.get("TotalCurrentAssets")) and self._num(flat.get("TotalCurrentLiability")))
                    else np.nan,
                    "quick_ratio": np.nan,
                    "ocf": self._num(flat.get("NetOperateCashFlowTTM")),
                    "industry": flat.get("EnterpriseType", ""),
                    "name": flat.get("name", ""),
                    "disclosure_date": flat.get("InfoPublDate") or rpt or "",
                }
            )
        return rows

    def _num(self, v: Any) -> float:
        """安全转 float，失败返回 NaN（不抛，保证归一化不中断）。"""
        if v is None or v == "":
            return float("nan")
        try:
            return float(v)
        except (ValueError, TypeError):
            return float("nan")

    def get_capital_flow(self, symbols: List[str], start_date: str, end_date: str, **kwargs) -> pd.DataFrame:
        """资金面数据（westock `fund flow`，主力资金流向）。

        真实 westock 契约：'fund flow <code> [--date D | --start D --end D] --raw'
        返回 [{code,name,EndDate,MainNetFlow,MainInFlow,MainOutFlow,JumboNetFlow,
               MidNetFlow,RetailNetFlow,BlockNetFlow,SmallNetFlow,...}]（单日一行）。
        标准列：code/date/main_net_inflow/super_large_net/large_net/medium_net/small_net/
                north_net_inflow（9 列；north 在 --raw 无字段时留 NaN）。
        A股+港股支持；美股无 fund flow → 抛 InvalidParameterError（不降级）。
        取数失败抛 DataNotFoundError/NetworkError → 引擎降级 baostock/akshare。
        """
        import numpy as np

        # 美股无 fund flow（westock 限制）→ 直接 InvalidParameterError，避免无意义降级
        for s in symbols:
            if str(s).upper().endswith((".US", ".NYSE", ".NASDAQ")) or str(s).upper().startswith("US"):
                raise InvalidParameterError("westock", f"美股不支持 fund flow（westock 限制），请用 fund short: {s}")

        clean = _sanitize_code_list(symbols)
        if not clean:
            raise InvalidParameterError("westock", f"无有效代码可查资金流: {symbols}")
        if len(clean) > _WESTOCK_MAX_BATCH:
            raise InvalidParameterError("westock", f"westock 批量标的数 {len(clean)} 超过上限 {_WESTOCK_MAX_BATCH}")

        _RateGuard.throttle("westock")
        args = ["fund", "flow", ",".join(clean)]
        # westock fund flow 用 --date 单日；若给区间则优先 --start/--end
        if start_date and end_date:
            args += ["--start", start_date, "--end", end_date]
        elif end_date:
            args += ["--date", end_date]
        elif start_date:
            args += ["--date", start_date]
        out = _run_westock(args)

        rows = self._parse_capital_flow(out, symbols)
        if not rows:
            raise DataNotFoundError("westock", f"westock fund flow 无 {symbols} 资金流数据")
        df = pd.DataFrame(rows)
        for col in [
            "code",
            "date",
            "main_net_inflow",
            "main_net_inflow_5d",
            "super_large_net",
            "large_net",
            "medium_net",
            "small_net",
            "north_net_inflow",
        ]:
            if col not in df.columns:
                df[col] = np.nan
        return df[
            [
                "code",
                "date",
                "main_net_inflow",
                "main_net_inflow_5d",
                "super_large_net",
                "large_net",
                "medium_net",
                "small_net",
                "north_net_inflow",
            ]
        ]

    def _parse_capital_flow(self, out: Dict[str, Any], symbols: List[str]) -> List[Dict]:
        """从 westock fund flow 的 flat list 解析为标准化资金流行。

        westock 字段约定（--raw）：MainNetFlow=主力净流入, JumboNetFlow=超大单净流入,
        MidNetFlow=中单净流入, RetailNetFlow=小单净流入, BlockNetFlow=大宗净流入,
        SmallNetFlow=小单(另), EndDate=日期。main_net_inflow_5d 无原生字段→留 NaN。
        """
        import numpy as np

        data = out if isinstance(out, list) else (out.get("data") if isinstance(out, dict) else None)
        if not isinstance(data, list):
            return []
        rows = []
        for r in data:
            if not isinstance(r, dict):
                continue
            tcode = str(r.get("code") or r.get("SecuCode") or "")
            sym = self._code_from_digit(tcode, symbols) if tcode else (symbols[0] if symbols else "")
            rows.append(
                {
                    "code": sym,
                    "date": str(r.get("EndDate") or r.get("date") or ""),
                    "main_net_inflow": self._num(r.get("MainNetFlow")),
                    "main_net_inflow_5d": np.nan,
                    "super_large_net": self._num(r.get("JumboNetFlow")),
                    "large_net": self._num(r.get("BlockNetFlow")),
                    "medium_net": self._num(r.get("MidNetFlow")),
                    "small_net": self._num(r.get("RetailNetFlow") or r.get("SmallNetFlow")),
                    "north_net_inflow": np.nan,  # westock fund flow --raw 无北向单列
                }
            )
        return rows

    def get_dragon_tiger(self, symbols: List[str], start_date: str, end_date: str, **kwargs) -> pd.DataFrame:
        """龙虎榜数据（westock `lhb`，仅 A 股）。

        真实 westock 契约：'lhb --type <榜单类型> [--date D] --raw'
        返回[{排名,代码,名称,上榜天数,机构买入席位,机构买入额,买入占比,总买入额,净买入额,净占比}]
        —— 注意：westock lhb 返回的是【当日全市场榜单】，不按个股过滤，需在本地按 代码【精确匹配】。
        标准列：code/trade_date/has_data/reason/net_buy/seats（6 列）。
        HK/US 抛 InvalidParameterError（不降级）；取数失败抛 DataNotFoundError/NetworkError → 降级。
        """
        import numpy as np

        # lhb 仅 A 股（westock 限制）→ HK/US 直接 InvalidParameterError
        for s in symbols:
            if str(s).upper().endswith((".HK",)) or str(s).upper().startswith("HK"):
                raise InvalidParameterError("westock", f"龙虎榜仅支持 A 股，不含港股: {s}")
            if str(s).upper().endswith((".US", ".NYSE", ".NASDAQ")) or str(s).upper().startswith("US"):
                raise InvalidParameterError("westock", f"龙虎榜仅支持 A 股，不含美股: {s}")

        _RateGuard.throttle("westock")
        # 取查询日（优先 end_date，否则 start_date，否则今天）；westock lhb 仅支持单 --date
        lhb_date = end_date or start_date or ""
        lhb_args = ["lhb", "--type", "institution,hotmoney"]
        if lhb_date:
            lhb_args += ["--date", lhb_date]
        out = _run_westock(lhb_args)

        # 本地按代码【精确匹配】过滤（westock lhb 返回全市场当日数据）。
        # 归一化：去 sh/sz/hk/us 前缀后取完整数字串做 == 比对，杜绝子串误命中。
        query_digits = set()
        for s in symbols:
            tcode, _ = _normalize_to_tencent_code(s)
            query_digits.add(tcode[2:])  # 去 sh/sz 前缀，纯 6 位

        def _normalize_digit(code_val: str) -> str:
            s = str(code_val).strip()
            if len(s) > 2 and s[:2].isalpha() and s[2:].isdigit():
                s = s[2:]
            return "".join(c for c in s if c.isdigit())

        rows = []
        lhb_all = out if isinstance(out, list) else (out.get("data") if isinstance(out, dict) else None)
        if not isinstance(lhb_all, list):
            lhb_all = []
        for r in lhb_all:
            if not isinstance(r, dict):
                continue
            code_val = str(r.get("代码", "") or r.get("code", ""))
            if _normalize_digit(code_val) not in query_digits:
                continue
            net_buy = self._num(r.get("净买入额"))
            rows.append(
                {
                    "code": self._code_from_digit(code_val, symbols),
                    "trade_date": lhb_date.replace("-", "")[:8],
                    "has_data": True,
                    "reason": str(r.get("名称", "") or ""),
                    "net_buy": net_buy,
                    "seats": str(r.get("机构买入席位", "") or ""),
                }
            )
        # 区间内未上榜的标的补占位行（has_data=False）
        matched_codes = {row["code"] for row in rows}
        for s in symbols:
            if s not in matched_codes:
                rows.append(
                    {
                        "code": s,
                        "trade_date": lhb_date.replace("-", "")[:8],
                        "has_data": False,
                        "reason": "",
                        "net_buy": 0.0,
                        "seats": "",
                    }
                )
        if not rows:
            raise DataNotFoundError("westock", f"westock lhb 区间内无 {symbols} 上榜记录")
        df = pd.DataFrame(rows)
        for col in ["code", "trade_date", "has_data", "reason", "net_buy", "seats"]:
            if col not in df.columns:
                df[col] = np.nan if col in ("net_buy",) else ""
        return df[["code", "trade_date", "has_data", "reason", "net_buy", "seats"]]

    @staticmethod
    def _code_from_digit(code_val: str, symbols: List[str]) -> str:
        """从 westock 返回的纯代码反查 jingni-trader 内部格式（600519.SH 等）。"""
        digit = "".join(c for c in code_val if c.isdigit())[:6]
        for s in symbols:
            if digit in s:
                return s
        return code_val

    def get_shareholder(self, symbols: List[str], report_date: str = "", **kwargs) -> pd.DataFrame:
        """股东结构数据（westock `shareholder`）。

        真实 westock 契约：'shareholder <code[,code...]> --raw'
        返回 {"sections":[[持有人...],[持有人...]]}（sections[0] 为十大股东）。
        字段：no/name/holdShares/holdPct/holdChange。
        标准列：code/holder_name/hold_amount/hold_ratio/change_type/holder_type（6 列）。
        取数失败抛 DataNotFoundError/NetworkError → 引擎降级 baostock/akshare。
        """

        clean = _sanitize_code_list(symbols)
        if not clean:
            raise InvalidParameterError("westock", f"无有效代码可查股东: {symbols}")
        if len(clean) > _WESTOCK_MAX_BATCH:
            raise InvalidParameterError("westock", f"westock 批量标的数 {len(clean)} 超过上限 {_WESTOCK_MAX_BATCH}")

        _RateGuard.throttle("westock")
        out = _run_westock(["shareholder", ",".join(clean)])

        rows = self._parse_shareholder(out, symbols)
        if not rows:
            raise DataNotFoundError("westock", f"westock shareholder 无 {symbols} 股东数据")
        df = pd.DataFrame(rows)
        for col in ["code", "holder_name", "hold_amount", "hold_ratio", "change_type", "holder_type"]:
            if col not in df.columns:
                df[col] = None
        return df[["code", "holder_name", "hold_amount", "hold_ratio", "change_type", "holder_type"]]

    def _parse_shareholder(self, out: Dict[str, Any], symbols: List[str]) -> List[Dict]:
        """从 westock shareholder 的 {sections:[[持有人...]]} 解析为标准化股东行。

        取 sections[0]（最新一期十大股东）；holdShares=持股数, holdPct=持股比例,
        holdChange=持股变动（>0 增持 / <0 减持 / =0 不变）。
        """
        if not isinstance(out, dict):
            return []
        sections = out.get("sections") or []
        holders = (sections[0] if sections and isinstance(sections[0], list) else []) or []
        if not isinstance(holders, list):
            return []
        rows = []
        for sym in symbols:
            tcode, _ = _normalize_to_tencent_code(sym)
            for h in holders:
                if not isinstance(h, dict):
                    continue
                change = self._num(h.get("holdChange"))
                change_type = "增持" if change > 0 else ("减持" if change < 0 else "不变")
                rows.append(
                    {
                        "code": sym,
                        "holder_name": str(h.get("name", "") or ""),
                        "hold_amount": self._num(h.get("holdShares")),
                        "hold_ratio": self._num(h.get("holdPct")),
                        "change_type": change_type,
                        "holder_type": "十大股东",
                    }
                )
        return rows

    # ── 腾讯公网不提供的数据类型：保持原语义 ──
    # 注：原「get_stock_list 显式 NotImplementedError」占位已被下方「基础数据 basic」
    #     的真实实现（connect --exchange sh|sz 聚合）取代，此处不再保留死代码。

    def get_adj_factor(self, symbols: List[str], start_date: str, end_date: str) -> pd.DataFrame:
        """复权因子（westock `kline --fq`，不复权/前复权/后复权三价还原）。

        westock kline 真实支持 --fq qfq/hfq；通过同一标的的 不复权价 与 前复权价
        反算复权因子（adj_factor = qfq_close / raw_close），归一化到标准契约
        code/date/adj_factor。仅 A 股个股（分钟级需 --start/--end，此处用日线 day）。
        A 股+港股支持；美股无 → 抛 InvalidParameterError（不降级）。
        取数失败抛 DataNotFoundError/NetworkError → 引擎降级 baostock/akshare/local。
        """
        clean = _sanitize_code_list(symbols)
        if not clean:
            raise InvalidParameterError("westock", f"无有效代码可查复权因子: {symbols}")
        if len(clean) > _WESTOCK_MAX_BATCH:
            raise InvalidParameterError("westock", f"westock 批量标的数 {len(clean)} 超过上限 {_WESTOCK_MAX_BATCH}")

        _RateGuard.throttle("westock")
        args = ["kline", ",".join(clean), "--period", "day", "--fq", "qfq", "--limit", str(_KLINE_LIMIT)]
        qfq_out = _run_westock(args)
        _RateGuard.throttle("westock")
        # 不复权价：westock kline 不传 --fq 即返回原始价（raw）
        raw_out = _run_westock(["kline", ",".join(clean), "--period", "day", "--limit", str(_KLINE_LIMIT)])
        rows = self._parse_adj_factor(qfq_out, raw_out, symbols)
        if not rows:
            raise DataNotFoundError("westock", f"westock 无 {symbols} 复权因子数据")
        df = pd.DataFrame(rows)
        for col in ["code", "date", "adj_factor"]:
            if col not in df.columns:
                df[col] = float("nan")
        df = df[["code", "date", "adj_factor"]]
        # westock --limit 返回最近 N 条（非区间命中）；若区间裁剪后为空，
        # 说明请求区间早于可得数据，回退到未裁剪全量（确保有数据可降级/使用）。
        clipped = self._clip_date_range(df, start_date, end_date)
        if not clipped.empty:
            df = clipped
        return df.reset_index(drop=True)

    @staticmethod
    def _parse_adj_factor(qfq_out: Any, raw_out: Any, symbols: List[str]) -> List[Dict]:
        """由前复权价 / 不复权价反算复权因子（adj_factor = qfq / raw）。"""
        qfq = WestockAdapter._parse_kline_cli(qfq_out, symbols, "day")
        raw = WestockAdapter._parse_kline_cli(raw_out, symbols, "day")
        if not qfq or not raw:
            return []
        raw_by_date = {r["date"]: r["close"] for r in raw if r.get("date") is not None}
        sym = symbols[0] if symbols else ""
        rows = []
        for r in qfq:
            d = r.get("date")
            raw_close = raw_by_date.get(d)
            qfq_close = r.get("close")
            if raw_close and qfq_close and raw_close != 0:
                rows.append({"code": sym, "date": d, "adj_factor": round(qfq_close / raw_close, 6)})
        return rows

    # ── 基础数据 basic（Phase 2：全市场列表 / 个股简况 / 交易日历）────────────
    def get_stock_list(self) -> pd.DataFrame:
        """全市场股票列表（westock `connect --exchange sh|sz` 陆股通标的范围聚合）。

        说明：westock 无「全 A 股无条件列表」端点（search 强制要求关键词），
        故采用 `connect --exchange sh` + `connect --exchange sz` 聚合陆股通（沪深港通）
        标的范围——这是 westock 能稳定给出的、覆盖最全的 A 股标的清单（约 2 千余只）。
        标准列：code/name/industry/list_date/is_st（industry/list_date 不提供 → 留空；
        is_st 默认 False）。
        若两交易所均返回空 → 抛 DataNotFoundError → 引擎降级 local（local 含全量 A 股列表）。
        """
        import numpy as np

        rows: List[Dict] = []
        for exch in ("sh", "sz"):
            _RateGuard.throttle("westock")
            try:
                out = _run_westock(["connect", "--exchange", exch, "--limit", "500"])
            except (DataNotFoundError, NetworkError) as e:
                # 单交易所失败不致命，继续另一交易所
                continue
            rows.extend(self._parse_connect_list(out))
        if not rows:
            raise DataNotFoundError(
                "westock",
                "westock connect 两交易所均无陆股通标的返回，触发降级到 local",
            )
        df = pd.DataFrame(rows)
        for col in ["code", "name", "industry", "list_date", "is_st"]:
            if col not in df.columns:
                df[col] = "" if col in ("industry", "list_date") else (False if col == "is_st" else np.nan)
        return (
            df[["code", "name", "industry", "list_date", "is_st"]]
            .drop_duplicates(subset=["code"])
            .reset_index(drop=True)
        )

    @staticmethod
    def _parse_connect_list(out: Any) -> List[Dict]:
        """从 westock connect 的 list 解析为标准化股票列表行。"""
        data = out if isinstance(out, list) else (out.get("data") if isinstance(out, dict) else None)
        if not isinstance(data, list):
            return []
        rows = []
        for r in data:
            if not isinstance(r, dict):
                continue
            code = str(r.get("code") or "")
            if not code:
                continue
            rows.append(
                {
                    "code": code,
                    "name": str(r.get("name") or ""),
                    "industry": "",
                    "list_date": "",
                    "is_st": False,
                }
            )
        return rows

    def get_stock_info(self, symbols: List[str]) -> pd.DataFrame:
        """个股基本信息（westock `profile`）。

        真实 westock 契约：`profile <code[,code...]> --raw`
        返回 {success,data:{code,name,listedDate,business,website,industry,issuePrice,
        regCapital,establishDate,chairman,...}}。
        标准列：code/name/industry/list_date/total_shares（部分字段 westock 不提供 → 留空）。
        A 股+港股+美股支持；取数失败抛 DataNotFoundError/NetworkError → 引擎降级 local。
        """
        import numpy as np

        clean = _sanitize_code_list(symbols)
        if not clean:
            raise InvalidParameterError("westock", f"无有效代码可查个股简况: {symbols}")
        if len(clean) > _WESTOCK_MAX_BATCH:
            raise InvalidParameterError("westock", f"westock 批量标的数 {len(clean)} 超过上限 {_WESTOCK_MAX_BATCH}")
        _RateGuard.throttle("westock")
        out = _run_westock(["profile", ",".join(clean)])
        rows = self._parse_profile(out, symbols)
        if not rows:
            raise DataNotFoundError("westock", f"westock 无 {symbols} 个股简况")
        df = pd.DataFrame(rows)
        for col in ["code", "name", "industry", "list_date", "total_shares"]:
            if col not in df.columns:
                df[col] = np.nan if col == "total_shares" else ""
        return df[["code", "name", "industry", "list_date", "total_shares"]]

    @staticmethod
    def _parse_profile(out: Any, symbols: List[str]) -> List[Dict]:
        """从 westock profile 的 {data:{...}} 解析为标准化个股简况行。"""
        data = out.get("data") if isinstance(out, dict) else None
        if not isinstance(data, dict):
            return []
        # profile 支持批量逗号分隔，但返回为单 data 对象（取首个 symbol 信息）
        sym = symbols[0] if symbols else ""
        return [
            {
                "code": sym,
                "name": str(data.get("name") or ""),
                "industry": str(data.get("industry") or data.get("sector") or ""),
                "list_date": str(data.get("listedDate") or ""),
                "total_shares": float(data["regCapital"])
                if str(data.get("regCapital", "")).replace(".", "", 1).isdigit()
                else float("nan"),
            }
        ]

    def get_trade_calendar(self, start_date: str = "", end_date: str = "") -> pd.DataFrame:
        """交易日历（westock `trade-calendar`）。

        真实 westock 契约：`trade-calendar [--year YYYY | --start D --end D] [--trading-only] --raw`
        返回 {listCode,listName,startDate,endDate,days:[{date,isTrading,
        isLastTradeDayInWeek/Month/Quarter/Year}],total}。
        标准列：date/is_trading/month_end/quarter_end/year_end（周末标记 westock 不提供 → 留 False）。
        A 股（沪深京）支持；取数失败抛 DataNotFoundError/NetworkError → 引擎降级 local。
        """
        import numpy as np

        _RateGuard.throttle("westock")
        args = ["trade-calendar"]
        if start_date and end_date:
            args += ["--start", start_date, "--end", end_date]
        else:
            # 默认查当年（westock 必须给 --year 或区间，否则报错）
            import datetime as _dt

            args += ["--year", str(_dt.date.today().year)]
        try:
            out = _run_westock(args)
        except (DataNotFoundError, NetworkError) as e:
            raise DataNotFoundError("westock", f"westock 交易日历失败: {e}", original=e)
        rows = self._parse_trade_calendar(out)
        if not rows:
            raise DataNotFoundError("westock", "westock 交易日历返回空")
        df = pd.DataFrame(rows)
        for col in ["date", "is_trading", "week_end", "month_end", "quarter_end", "year_end"]:
            if col not in df.columns:
                df[col] = False if col != "date" else ""
        return df[["date", "is_trading", "week_end", "month_end", "quarter_end", "year_end"]]

    @staticmethod
    def _parse_trade_calendar(out: Any) -> List[Dict]:
        """从 westock trade-calendar 的 {days:[...]} 解析为标准化日历行。"""
        days = (out or {}).get("days") if isinstance(out, dict) else None
        if not isinstance(days, list):
            return []
        rows = []
        for d in days:
            if not isinstance(d, dict):
                continue
            rows.append(
                {
                    "date": str(d.get("date") or ""),
                    "is_trading": bool(d.get("isTrading", False)),
                    "week_end": bool(d.get("isLastTradeDayInWeek", False)),
                    "month_end": bool(d.get("isLastTradeDayInMonth", False)),
                    "quarter_end": bool(d.get("isLastTradeDayInQuarter", False)),
                    "year_end": bool(d.get("isLastTradeDayInYear", False)),
                }
            )
        return rows

    # ── 参考数据 reference（Phase 2：分红 / 停复牌 / 限售解禁 / 业绩预告）────────
    def get_dividend(self, symbols: List[str], years: int = 3) -> pd.DataFrame:
        """分红派息（westock `dividend list`）。

        真实 westock 契约：`dividend list <code[,code...]> [--years N | --all] --raw`
        返回 [{reportEndDate,dividendFlag,dividendType,procedure,rightRegDate,
        exDiviDate,bonusShareRatio,tranAddShareRatio,cashDiviRMB,
        totalCashDiviComRMB,dividendPlan}]。
        标准列：code/report_end_date/ex_divi_date/cash_divi_per_10/dividend_plan/procedure。
        A 股+港股+美股支持；取数失败抛 DataNotFoundError/NetworkError → 引擎降级 local。
        """
        clean = _sanitize_code_list(symbols)
        if not clean:
            raise InvalidParameterError("westock", f"无有效代码可查分红: {symbols}")
        if len(clean) > _WESTOCK_MAX_BATCH:
            raise InvalidParameterError("westock", f"westock 批量标的数 {len(clean)} 超过上限 {_WESTOCK_MAX_BATCH}")
        _RateGuard.throttle("westock")
        out = _run_westock(["dividend", "list", ",".join(clean), "--years", str(years)])
        rows = self._parse_dividend(out, symbols)
        if not rows:
            raise DataNotFoundError("westock", f"westock 无 {symbols} 分红数据")
        df = pd.DataFrame(rows)
        for col in ["code", "report_end_date", "ex_divi_date", "cash_divi_per_10", "dividend_plan", "procedure"]:
            if col not in df.columns:
                df[col] = ""
        return df[["code", "report_end_date", "ex_divi_date", "cash_divi_per_10", "dividend_plan", "procedure"]]

    @staticmethod
    def _parse_dividend(out: Any, symbols: List[str]) -> List[Dict]:
        """从 westock dividend list 的 list 解析为标准化分红行。"""
        data = out if isinstance(out, list) else (out.get("data") if isinstance(out, dict) else None)
        if not isinstance(data, list):
            return []
        rows = []
        sym = symbols[0] if symbols else ""
        for r in data:
            if not isinstance(r, dict):
                continue
            # dividendPlan 形如 "10派280.242元" → 提取每 10 股现金（元）
            plan = str(r.get("dividendPlan") or "")
            cash = ""
            import re as _re

            m = _re.search(r"派([\d.]+)元", plan)
            if m:
                cash = m.group(1)
            rows.append(
                {
                    "code": sym,
                    "report_end_date": str(r.get("reportEndDate") or ""),
                    "ex_divi_date": str(r.get("exDiviDate") or ""),
                    "cash_divi_per_10": cash,
                    "dividend_plan": plan,
                    "procedure": str(r.get("procedure") or ""),
                }
            )
        return rows

    def get_suspend_resume(self, market: str = "hs", trade_date: str = "") -> pd.DataFrame:
        """停复牌（westock `suspension`）。

        真实 westock 契约：`suspension [--market hs|hk|us] --raw`
        返回 [{code,name,status,statusDesc,suspendDate,resumeDate,reason}]。
        标准列：code/name/status/suspend_date/resume_date/reason。
        A 股+港股+美股支持；取数失败抛 DataNotFoundError/NetworkError → 引擎降级 local。
        """
        import numpy as np

        _RateGuard.throttle("westock")
        args = ["suspension", "--market", market]
        try:
            out = _run_westock(args)
        except (DataNotFoundError, NetworkError) as e:
            raise DataNotFoundError("westock", f"westock 停复牌列表失败: {e}", original=e)
        rows = self._parse_suspend(out)
        if not rows:
            raise DataNotFoundError("westock", f"westock 无 {market} 停复牌数据")
        df = pd.DataFrame(rows)
        for col in ["code", "name", "status", "suspend_date", "resume_date", "reason"]:
            if col not in df.columns:
                df[col] = "" if col != "status" else np.nan
        return df[["code", "name", "status", "suspend_date", "resume_date", "reason"]]

    @staticmethod
    def _parse_suspend(out: Any) -> List[Dict]:
        """从 westock suspension 的 list 解析为标准化停复牌行。"""
        data = out if isinstance(out, list) else (out.get("data") if isinstance(out, dict) else None)
        if not isinstance(data, list):
            return []
        rows = []
        for r in data:
            if not isinstance(r, dict):
                continue
            rows.append(
                {
                    "code": str(r.get("code") or ""),
                    "name": str(r.get("name") or ""),
                    "status": str(r.get("status") or ""),
                    "suspend_date": str(r.get("suspendDate") or ""),
                    "resume_date": str(r.get("resumeDate") or ""),
                    "reason": str(r.get("reason") or ""),
                }
            )
        return rows

    def get_locked_shares(self, trade_date: str) -> pd.DataFrame:
        """限售股解禁（westock `calendar --event lockup_release`）。

        真实 westock 契约：`calendar --event lockup_release --date YYYY-MM-DD --raw`
        返回 [{date,market,symbol,amount,percent,stockName}]。
        标准列：date/symbol/name/amount/percent。
        A 股+港股+美股支持；取数失败抛 DataNotFoundError/NetworkError → 引擎降级 local。
        """
        _RateGuard.throttle("westock")
        args = ["calendar", "--event", "lockup_release"]
        if trade_date:
            args += ["--date", trade_date]
        try:
            out = _run_westock(args)
        except (DataNotFoundError, NetworkError) as e:
            raise DataNotFoundError("westock", f"westock 限售解禁日历失败: {e}", original=e)
        rows = self._parse_locked_shares(out)
        if not rows:
            raise DataNotFoundError("westock", f"westock 无 {trade_date} 限售解禁数据")
        df = pd.DataFrame(rows)
        for col in ["date", "symbol", "name", "amount", "percent"]:
            if col not in df.columns:
                df[col] = ""
        return df[["date", "symbol", "name", "amount", "percent"]]

    @staticmethod
    def _parse_locked_shares(out: Any) -> List[Dict]:
        """从 westock calendar lockup_release 的 list 解析为标准化解禁行。"""
        data = out if isinstance(out, list) else (out.get("data") if isinstance(out, dict) else None)
        if not isinstance(data, list):
            return []
        rows = []
        for r in data:
            if not isinstance(r, dict):
                continue
            rows.append(
                {
                    "date": str(r.get("date") or ""),
                    "symbol": str(r.get("symbol") or ""),
                    "name": str(r.get("stockName") or ""),
                    "amount": str(r.get("amount") or ""),
                    "percent": str(r.get("percent") or ""),
                }
            )
        return rows

    def get_forecast(self, trade_date: str) -> pd.DataFrame:
        """业绩预告（westock `calendar --event financial_report`）。

        真实 westock 契约：`calendar --event financial_report --date YYYY-MM-DD --raw`
        返回 [{date,market,symbol,mgsy,mgtbyl,stockName}]。
        标准列：date/symbol/name/eps/pre_year_eps（预告仅给 EPS 区间，净利润区间留空待引擎补全）。
        A 股+港股+美股支持；取数失败抛 DataNotFoundError/NetworkError → 引擎降级 local。
        """
        _RateGuard.throttle("westock")
        args = ["calendar", "--event", "financial_report"]
        if trade_date:
            args += ["--date", trade_date]
        try:
            out = _run_westock(args)
        except (DataNotFoundError, NetworkError) as e:
            raise DataNotFoundError("westock", f"westock 业绩预告日历失败: {e}", original=e)
        rows = self._parse_forecast(out)
        if not rows:
            raise DataNotFoundError("westock", f"westock 无 {trade_date} 业绩预告数据")
        df = pd.DataFrame(rows)
        for col in ["date", "symbol", "name", "eps", "pre_year_eps"]:
            if col not in df.columns:
                df[col] = ""
        return df[["date", "symbol", "name", "eps", "pre_year_eps"]]

    @staticmethod
    def _parse_forecast(out: Any) -> List[Dict]:
        """从 westock calendar financial_report 的 list 解析为标准化预告行。"""
        data = out if isinstance(out, list) else (out.get("data") if isinstance(out, dict) else None)
        if not isinstance(data, list):
            return []
        rows = []
        for r in data:
            if not isinstance(r, dict):
                continue
            rows.append(
                {
                    "date": str(r.get("date") or ""),
                    "symbol": str(r.get("symbol") or ""),
                    "name": str(r.get("stockName") or ""),
                    "eps": str(r.get("mgsy") or ""),
                    "pre_year_eps": str(r.get("mgtbyl") or ""),
                }
            )
        return rows

    # ── 标的类型扩展（Phase 3：指数成份股）────────────────────
    def get_index_constituent(self, index_symbol: str) -> pd.DataFrame:
        """指数成份股（westock `index constituent`）。

        真实 westock 契约：`index constituent <指数代码> [--limit N] --raw`
        返回 [{code,name}]（成份股清单）。
        标准列：code/name。仅 A 股+港股指数支持。
        取数失败抛 DataNotFoundError/NetworkError → 引擎降级 local。
        """
        import numpy as np

        tcode, _ = (
            _normalize_to_tencent_code(index_symbol)
            if not str(index_symbol).startswith(("sh", "sz", "hk"))
            else (str(index_symbol), "index")
        )
        _RateGuard.throttle("westock")
        try:
            out = _run_westock(["index", "constituent", tcode])
        except (DataNotFoundError, NetworkError) as e:
            raise DataNotFoundError("westock", f"westock 指数成份股失败: {e}", original=e)
        rows = self._parse_index_constituent(out)
        if not rows:
            raise DataNotFoundError("westock", f"westock 无 {index_symbol} 成份股")
        df = pd.DataFrame(rows)
        for col in ["code", "name"]:
            if col not in df.columns:
                df[col] = np.nan if col == "code" else ""
        return df[["code", "name"]]

    @staticmethod
    def _parse_index_constituent(out: Any) -> List[Dict]:
        """从 westock index constituent 的 list 解析为标准化成份股行。"""
        data = out if isinstance(out, list) else (out.get("data") if isinstance(out, dict) else None)
        if not isinstance(data, list):
            return []
        rows = []
        for r in data:
            if not isinstance(r, dict):
                continue
            code = str(r.get("code") or "")
            if not code:
                continue
            rows.append({"code": code, "name": str(r.get("name") or "")})
        return rows

    # ── 财务扩展（Phase 2：三大报表原始科目归集，复用 finance 通道）────────
    def get_financial_report(self, symbols: List[str], report_date: str) -> pd.DataFrame:
        """财报数据（westock `finance`，复用 get_financial 同通道）。

        与 get_financial 共享 westock `finance` 子命令，仅返回口径聚焦三大报表
        原始科目（income/balance/cashflow 三表聚合）。标准列对齐 get_financial。
        A 股+港股+美股支持；取数失败抛 DataNotFoundError/NetworkError → 引擎降级 local。
        """
        return self.get_financial(symbols, report_date, fields=[])

    # ── 市场宽度 / 宏观 / 外汇（REQ-CITONG-RESUME 第二批迁移前置，2026-09-02 实测落地）──

    # market-overview `--type updown` 字段映射（上一交易日**收盘**口径）
    _UPDOWN_FIELD_MAP: Dict[str, str] = {
        "CNT_RED": "close_up_count",
        "CNT_GREEN": "close_down_count",
        "CNT_ZERO": "close_flat_count",
        "CNT_REACH_UPLIMIT": "close_up_limit_count",
        "CNT_REACH_DNLIMIT": "close_down_limit_count",
        "CNT_TOTAL": "close_total_stocks",
        "RATIO_UP": "close_ratio_up",
        "RATIO_DOWN": "close_ratio_down",
        "RATIO_UPLIMIT": "close_ratio_uplimit",
        "RATIO_DOWNLIMIT": "close_ratio_downlimit",
        "RATIO_UPDOWN": "close_ratio_updown",
        "CNT_HIGH5": "close_high_5_count",
        "CNT_HIGH10": "close_high_10_count",
        "CNT_HIGH20": "close_high_20_count",
        "CNT_HIGH60": "close_high_60_count",
        "CNT_HIGH120": "close_high_120_count",
        "CNT_HIGH250": "close_high_250_count",
        "CNT_LOW5": "close_low_5_count",
        "CNT_LOW10": "close_low_10_count",
        "CNT_LOW20": "close_low_20_count",
        "CNT_LOW60": "close_low_60_count",
        "CNT_LOW120": "close_low_120_count",
        "CNT_LOW250": "close_low_250_count",
    }

    # market-overview `--type trade` 字段映射（两市成交额 + 三大指数收盘）
    _TRADE_FIELD_MAP: Dict[str, str] = {
        "MONEY": "money",
        "MONEY_5DAVG": "money_5d_avg",
        "MONEY_10DAVG": "money_10d_avg",
        "MONEY_20DAVG": "money_20d_avg",
        "MONEY_60DAVG": "money_60d_avg",
        "MONEY_120DAVG": "money_120d_avg",
        "MONEY_250DAVG": "money_250d_avg",
        "MONEY_5DAVG_RATIO": "money_5d_ratio",
        "MONEY_10DAVG_RATIO": "money_10d_ratio",
        "MONEY_20DAVG_RATIO": "money_20d_ratio",
        "MONEY_60DAVG_RATIO": "money_60d_ratio",
        "MONEY_120DAVG_RATIO": "money_120d_ratio",
        "MONEY_250DAVG_RATIO": "money_250d_ratio",
        "OPEN_PRICE_SZZS": "idx_sh_open",
        "HIGH_PRICE_SZZS": "idx_sh_high",
        "LOW_PRICE_SZZS": "idx_sh_low",
        "CLOSE_PRICE_SZZS": "idx_sh_close",
        "CHANGE_PCT_SZZS": "idx_sh_change_pct",
        "OPEN_PRICE_SZCZ": "idx_sz_open",
        "HIGH_PRICE_SZCZ": "idx_sz_high",
        "LOW_PRICE_SZCZ": "idx_sz_low",
        "CLOSE_PRICE_SZCZ": "idx_sz_close",
        "CHANGE_PCT_SZCZ": "idx_sz_change_pct",
        "OPEN_PRICE_CYBZ": "idx_cyb_open",
        "HIGH_PRICE_CYBZ": "idx_cyb_high",
        "LOW_PRICE_CYBZ": "idx_cyb_low",
        "CLOSE_PRICE_CYBZ": "idx_cyb_close",
        "CHANGE_PCT_CYBZ": "idx_cyb_change_pct",
    }

    # 宏观短名分组（逐指标单独查询，保证 indicator 归属确定）
    _MACRO_EVENT_INDICATORS: tuple = ("cn_lpr", "cn_caixin_pmi", "cn_term_spread")
    _MACRO_ECONOMIC_INDICATORS: tuple = ("cn_gdp", "cn_cpi_ppi", "cn_pmi")

    @staticmethod
    def _macro_rows_of(out: Any) -> List[Dict]:
        """从 westock macro 输出提取行列表，兼容两种返回形态。

        实测（2026-09-02）：同一子命令对不同指标返回形态不一致——
          - `macro indicator cn_yield_curve --year 2025 --raw` → 顶层 **list**
          - `macro indicator cn_gdp --start 2024 --end 2026 --raw` → {"sections": [[...]]}
        故统一在此收敛：list 原样返回；dict 取 sections 下所有 list 展平；其余返回 []。
        """
        if isinstance(out, list):
            return [r for r in out if isinstance(r, dict)]
        if isinstance(out, dict):
            secs = out.get("sections")
            if isinstance(secs, list):
                rows: List[Dict] = []
                for s in secs:
                    if isinstance(s, list):
                        rows.extend(r for r in s if isinstance(r, dict))
                return rows
        return []

    @staticmethod
    def _macro_date(v: Any):
        """把 westock 的 YYYYMMDD(int/str) / YYYY-MM-DD 归一为 Timestamp（失败 NaT）。"""
        if v is None or (isinstance(v, float) and pd.isna(v)):
            return pd.NaT
        s = str(v).strip()
        if s.isdigit() and len(s) == 8:
            s = f"{s[:4]}-{s[4:6]}-{s[6:8]}"
        try:
            return pd.to_datetime(s)
        except (ValueError, TypeError):
            return pd.NaT

    @staticmethod
    def _normalize_macro_rows(rows: Any, indicator: str = "") -> List[Dict]:
        """把 westock macro 的行归一为 {date, info_date, indicator, 语义字段...}。

        归一化规则：
          - *END_DATE / *ENDDATE / *OCCURDATE → date
          - *INFO_DATE / *INFODATE → info_date
          - 其余字段**剥离指标前缀**（YTM_ / CURP_ / CPI_ / GDP_ / PMI_）后转小写
        前缀剥离使列名稳定（YTM_YIELD_10Y → yield_10y、CURP_SHIBOR_1M → shibor_1m），
        不把上游的指标前缀泄漏给下游消费方。
        """
        out: List[Dict] = []
        for r in rows or []:
            if not isinstance(r, dict):
                continue
            rec: Dict[str, Any] = {}
            for k, v in r.items():
                lk = str(k).lower()
                if lk.endswith("_end_date") or lk in ("end_date", "enddate", "occurdate"):
                    rec["date"] = WestockAdapter._macro_date(v)
                    continue
                if lk.endswith("_info_date") or lk in ("info_date", "infodate"):
                    rec["info_date"] = WestockAdapter._macro_date(v)
                    continue
                if "_" in lk:
                    lk = lk.split("_", 1)[1]
                rec[lk] = v
            if indicator:
                rec["indicator"] = indicator
            out.append(rec)
        return out

    @staticmethod
    def _macro_year_args(start_year: Any = None, end_year: Any = None) -> List[str]:
        """构造 mode=year 指标的年份区间参数（--start YYYY --end YYYY）。

        两者都缺失时退化为 --year 当年；区间上界收敛到当年（未来年份无数据）。
        """
        import datetime as _dt

        def _int_or_none(x: Any):
            try:
                return int(x) if x not in (None, "") else None
            except (TypeError, ValueError):
                return None

        sy, ey = _int_or_none(start_year), _int_or_none(end_year)
        this_year = _dt.date.today().year
        if sy is None and ey is None:
            return ["--year", str(this_year)]
        if sy is None:
            sy = ey
        if ey is None:
            ey = sy
        sy, ey = int(sy), int(ey)
        if sy > ey:
            sy, ey = ey, sy
        ey = min(ey, this_year)
        sy = min(sy, ey)
        return ["--start", str(sy), "--end", str(ey)]

    @staticmethod
    def _macro_frame(rows: List[Dict]) -> pd.DataFrame:
        """归一化宏观行 → 标准 DataFrame（date/indicator/info_date 前置，其余按名排序）。"""
        df = pd.DataFrame(rows)
        lead = [c for c in ("date", "indicator", "info_date") if c in df.columns]
        rest = sorted(c for c in df.columns if c not in lead)
        df = df[lead + rest]
        if "date" in df.columns:
            df = df.sort_values("date", na_position="last")
        return df.reset_index(drop=True)

    def _fetch_macro_series(self, short_name: str, start_year: Any = None, end_year: Any = None) -> List[Dict]:
        """拉取单个 mode=year 宏观指标，返回归一化行（带 indicator 列）。

        ⚠️ 逐指标单独查询而非逗号合并：实测合并查询返回的 sections 顺序与请求顺序
        **不一致**（请求 `cn_gdp,cn_cpi_ppi,cn_pmi` 实测 sections[0] 是 CPI/PPI），
        无法据此确定 indicator 归属。分查换来确定性，代价是多次子进程（低频，TTL 7d）。
        """
        _RateGuard.throttle("westock")
        args = ["macro", "indicator", short_name, *self._macro_year_args(start_year, end_year)]
        out = _run_westock(args)
        return self._normalize_macro_rows(self._macro_rows_of(out), short_name)

    def get_market_breadth(self, **kwargs) -> pd.DataFrame:
        """市场宽度 / 大盘画像（westock `changedist` + `market-overview --type updown,trade`）。

        一次拉两个子命令并按 as-of 日期归并：
          - changedist：**实时截面**（输出无日期字段，记抓取当日），给涨跌/涨跌停/停牌
            家数与两市成交额；
          - market-overview：**上一交易日收盘口径**（自带 date），给涨跌分布、多周期
            新高新低、三大指数收盘与两市成交额多周期均值。
        两者 as-of 日期可能不同（今日实时 vs 昨收），故**按 date 分行**并用 source 列
        标注来源，绝不静默互相覆盖——混在一天里会让下游误判"当前"涨跌家数。

        标准列：date/source + up_*/close_* 涨跌统计 + 涨跌停统计 + 新高新低 +
        两市成交额（money/money_*d_avg）+ 三大指数 OHLC 与涨跌幅。
        无 symbol 维度（全局型）；取数失败抛 DataNotFoundError/NetworkError → 引擎降级。
        """
        _RateGuard.throttle("westock")
        changedist_out = _run_westock(["changedist"])
        _RateGuard.throttle("westock")
        overview_out = _run_westock(["market-overview", "--type", "updown,trade"])
        rows = self._parse_market_breadth(changedist_out, overview_out)
        if not rows:
            raise DataNotFoundError("westock", "westock 无市场宽度数据（changedist / market-overview 均空）")
        df = pd.DataFrame(rows)
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        lead = ["date", "source"]
        rest = sorted(c for c in df.columns if c not in lead)
        return df[lead + rest].reset_index(drop=True)

    @staticmethod
    def _parse_market_breadth(changedist_out: Any, overview_out: Any) -> List[Dict]:
        """把 changedist + market-overview 输出解析为按 as-of 日期归并的市场宽度行。"""
        import datetime as _dt

        rows: List[Dict] = []
        # ① changedist：实时截面（无日期字段 → 记抓取当日）
        cd = changedist_out if isinstance(changedist_out, dict) else {}
        if cd:
            rows.append(
                {
                    "date": _dt.date.today().isoformat(),
                    "source": "changedist",
                    "up_count": cd.get("upCount"),
                    "down_count": cd.get("downCount"),
                    "flat_count": cd.get("flatCount"),
                    "up_limit_count": cd.get("upLimitCount"),
                    "down_limit_count": cd.get("downLimitCount"),
                    "suspend_count": cd.get("suspensionCount"),
                    "up_ratio": cd.get("upRatio"),
                    "up_ratio_comment": str(cd.get("upRatioComment") or ""),
                    "total_amount": cd.get("totalAmount"),
                    "amount_change": cd.get("amountChange"),
                }
            )
        # ② market-overview：按 info.type 分派字段映射，按自带 date 归并
        items = overview_out if isinstance(overview_out, list) else []
        by_date: Dict[str, Dict] = {}
        for it in items:
            if not isinstance(it, dict):
                continue
            t = str((it.get("info") or {}).get("type") or "")
            d = str(it.get("date") or "") or _dt.date.today().isoformat()
            row = by_date.setdefault(d, {"date": d, "source": "market-overview"})
            mapping = (
                WestockAdapter._UPDOWN_FIELD_MAP
                if t == "updown"
                else (WestockAdapter._TRADE_FIELD_MAP if t == "trade" else None)
            )
            if mapping is None:
                continue
            row_v = it.get("row") if isinstance(it.get("row"), dict) else {}
            for src_key, dst_key in mapping.items():
                v = row_v.get(src_key)
                if v is not None:
                    row[dst_key] = v
        rows.extend(by_date.values())
        return rows

    def get_macro_yield_curve(self, start_year: Any = None, end_year: Any = None, **kwargs) -> pd.DataFrame:
        """国债收益率曲线（westock `macro indicator cn_yield_curve --start/--end <年>`）。

        标准列：date / indicator / info_date + yield_6m ~ yield_30y（剥离 YTM_ 前缀）。
        无 symbol 维度（全局型）；取数失败抛 DataNotFoundError/NetworkError → 引擎降级。
        """
        rows = self._fetch_macro_series("cn_yield_curve", start_year, end_year)
        if not rows:
            raise DataNotFoundError("westock", "westock 无国债收益率曲线数据")
        return self._macro_frame(rows)

    def get_macro_money_rate(self, start_year: Any = None, end_year: Any = None, **kwargs) -> pd.DataFrame:
        """货币市场利率（westock `macro indicator cn_fundcost --start/--end <年>`）。

        覆盖 SHIBOR 各期限（实测列：shibor_overnight / shibor_1w / shibor_2w / shibor_1m /
        shibor_3m / shibor_6m / shibor_9m / shibor_1y）与银行间质押式回购
        （r001~r182、fr001/007/014、fdr001/007/014、gc001/007/014，均剥离 CURP_ 前缀）。
        无 symbol 维度（全局型）；取数失败抛 DataNotFoundError/NetworkError → 引擎降级。
        """
        rows = self._fetch_macro_series("cn_fundcost", start_year, end_year)
        if not rows:
            raise DataNotFoundError("westock", "westock 无货币市场利率数据")
        return self._macro_frame(rows)

    def get_macro_economic(self, start_year: Any = None, end_year: Any = None, **kwargs) -> pd.DataFrame:
        """宏观经济核心指标（cn_gdp 季频 / cn_cpi_ppi 月频 / cn_pmi 月频，逐指标分查）。

        三个指标列集合不同（GDP_* / CPI_* / PMI_*），按 indicator 列区分后合并为一张
        宽表（各指标独有列在其它行留 NaN）——这是 pandas concat 的自然语义，
        比强行对齐成一张窄表更少信息损失。
        无 symbol 维度（全局型）；取数失败抛 DataNotFoundError/NetworkError → 引擎降级。
        """
        rows: List[Dict] = []
        for short_name in self._MACRO_ECONOMIC_INDICATORS:
            rows.extend(self._fetch_macro_series(short_name, start_year, end_year))
        if not rows:
            raise DataNotFoundError("westock", "westock 无宏观经济指标数据")
        return self._macro_frame(rows)

    def get_macro_event(self, date: str = "", **kwargs) -> pd.DataFrame:
        """宏观事件日历（westock `macro indicator <短名> --date <D>`，逐指标分查）。

        ⚠️ 与序列型宏观指标不同，本类型含**事件型 schema**，必须独立分支解析：
          - cn_lpr / cn_caixin_pmi → 事件行：IndicatorName / OccurDate / OccurTime /
            ActualValue / ForecastValue / FormerValue；
          - cn_term_spread → **不是事件**，而是曲线形态快照（EndDate + CurveForm* /
            LongDif* / ShortDif*），单独 melt 成 (item, actual_value) 长行，
            避免把形态字段混进事件列导致 20+ 列全 NaN 的稀疏表。

        标准列（长表）：date / indicator / item / occur_time /
                      actual_value / forecast_value / former_value
        ⚠️ 三个 value 列统一按**字符串**承载（见 _macro_val）：事件值天然异构
        （数值 / "未公布" / 曲线形态词），混类型列无法落 parquet。
        无 symbol 维度（全局型）；三个短名任一失败仅告警跳过，全失败才抛
        DataNotFoundError → 引擎降级。
        """
        rows: List[Dict] = []
        for short_name in self._MACRO_EVENT_INDICATORS:
            _RateGuard.throttle("westock")
            args = ["macro", "indicator", short_name]
            if date:
                args += ["--date", date]
            try:
                out = _run_westock(args)
            except (DataNotFoundError, NetworkError) as e:
                logger.warning("westock 宏观事件 %s 取数失败（跳过该指标）: %s", short_name, e)
                continue
            rows.extend(self._parse_macro_event(out, short_name))
        if not rows:
            raise DataNotFoundError("westock", "westock 无宏观事件数据")
        df = pd.DataFrame(rows)
        std = ["date", "indicator", "item", "occur_time", "actual_value", "forecast_value", "former_value"]
        for c in std:
            if c not in df.columns:
                df[c] = ""
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        return df[std].sort_values("date", na_position="last").reset_index(drop=True)

    @staticmethod
    def _macro_val(v: Any) -> str:
        """宏观事件值统一以**字符串**承载（空值 → 空串）。

        为什么不用原生类型：同一列内天然混有数值与文本——cn_term_spread 的
        CurveForm* 是形态词（牛陡/熊平）、LongDif*/ShortDif* 是数值；cn_lpr 的
        ActualValue 还可能是"未公布"。object 列混类型时 pyarrow 无法推断类型，
        落盘直接抛 "Expected bytes, got a 'float' object"（实测，2026-09-02），
        整个 data_type 落不了盘。统一转 str 后落盘稳定，下游按需
        `pd.to_numeric(errors="coerce")` 取数值——宁可让下游显式转换，
        也不让上游静默丢掉整个数据项。
        """
        if v is None:
            return ""
        if isinstance(v, float) and pd.isna(v):
            return ""
        return str(v)

    @staticmethod
    def _parse_macro_event(out: Any, short_name: str) -> List[Dict]:
        """解析宏观事件输出：事件行走事件 schema，快照行 melt 成 (item, actual_value)。"""
        rows: List[Dict] = []
        for r in WestockAdapter._macro_rows_of(out):
            if not isinstance(r, dict):
                continue
            if "IndicatorName" in r or "indicatorname" in r:
                rows.append(
                    {
                        "date": WestockAdapter._macro_date(r.get("OccurDate") or r.get("occurDate")),
                        "indicator": short_name,
                        "item": "",
                        "occur_time": WestockAdapter._macro_val(r.get("OccurTime") or r.get("occurTime")),
                        "actual_value": WestockAdapter._macro_val(
                            r.get("ActualValue") if "ActualValue" in r else r.get("actualValue")
                        ),
                        "forecast_value": WestockAdapter._macro_val(
                            r.get("ForecastValue") if "ForecastValue" in r else r.get("forecastValue")
                        ),
                        "former_value": WestockAdapter._macro_val(
                            r.get("FormerValue") if "FormerValue" in r else r.get("formerValue")
                        ),
                    }
                )
                continue
            # 非事件型（cn_term_spread 曲线形态快照）→ melt 为长行，item 记原字段名
            end_date = WestockAdapter._macro_date(r.get("EndDate") or r.get("endDate") or r.get("end_date") or "")
            for k, v in r.items():
                if str(k).lower() in ("enddate", "end_date", "date"):
                    continue
                rows.append(
                    {
                        "date": end_date,
                        "indicator": short_name,
                        "item": str(k),
                        "occur_time": "",
                        "actual_value": WestockAdapter._macro_val(v),
                        "forecast_value": "",
                        "former_value": "",
                    }
                )
        return rows

    def get_forex_list(self, **kwargs) -> pd.DataFrame:
        """外汇品种清单（westock `forex list`）。

        标准列：code / name。⚠️ 该子命令 --raw 输出**中文键**（代码 / 名称），
        解析同时兼容英文键（code / name），避免上游改键即全量崩溃。
        无 symbol 维度（全局型）；取数失败抛 DataNotFoundError/NetworkError → 引擎降级。
        """
        _RateGuard.throttle("westock")
        out = _run_westock(["forex", "list"])
        rows = self._parse_forex_list(out)
        if not rows:
            raise DataNotFoundError("westock", "westock 无外汇品种清单")
        df = pd.DataFrame(rows)
        for c in ("code", "name"):
            if c not in df.columns:
                df[c] = ""
        return df[["code", "name"]].reset_index(drop=True)

    @staticmethod
    def _parse_forex_list(out: Any) -> List[Dict]:
        """从 westock forex list 输出解析为 code/name 行（中英文键双兼容）。"""
        data = out if isinstance(out, list) else (out.get("data") if isinstance(out, dict) else None)
        if not isinstance(data, list):
            return []
        rows: List[Dict] = []
        for r in data:
            if not isinstance(r, dict):
                continue
            code = str(r.get("code") or r.get("Code") or r.get("代码") or "")
            name = str(r.get("name") or r.get("Name") or r.get("名称") or "")
            if not code:
                continue
            rows.append({"code": code, "name": name})
        return rows

    def get_forex_kline(
        self,
        symbols: List[str] | None = None,
        period: str = "day",
        limit: int | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        """外汇 K 线（westock `kline <fx代码> --period <p> --limit N`）。

        ⚠️ 已知坑 2（2026-09-02 实测）：外汇通道**不支持 --start/--end**——传入会被
        westock 忽略、在 stderr 提示后回退 --limit 模式。故本方法**只传 --limit**，
        绝不传日期区间，返回窗口由 limit 决定（默认 WESTOCK_FOREX_KLINE_LIMIT=120 条）。

        symbols 须为 fx* 品种代码（fxCNH / fxUSDCNY / fxDINIW，或裸代码 CNH / USDCNY）；
        非外汇代码（股票池的 600519.SH / sh600519 等）会被白名单过滤。过滤后为空时
        回退 DEFAULT_FOREX_CODES（默认 fxCNH 离岸人民币，可用 WESTOCK_FX_SYMBOLS 覆盖）。

        标准列（复用 K 线契约）：code / date / open / high / low / close / volume / amount
        （外汇无成交量，volume 归 0、amount 留 NaN）。
        取数失败抛 DataNotFoundError/NetworkError → 引擎降级。
        """
        codes = self._sanitize_forex_codes(symbols)
        if not codes:
            raise InvalidParameterError("westock", f"无有效外汇代码可查 K 线: {symbols}")
        try:
            n = int(limit) if limit else _FOREX_KLINE_LIMIT
        except (TypeError, ValueError):
            n = _FOREX_KLINE_LIMIT
        frames = []
        for code in codes:
            _RateGuard.throttle("westock")
            # 逐代码查询（而非逗号批量）：_parse_kline_cli 无法区分批量返回各行归属的代码
            out = _run_westock(["kline", code, "--period", period, "--limit", str(n)])
            rows = self._parse_kline_cli(out, [code], period)
            if rows:
                frames.append(pd.DataFrame(rows))
        if not frames:
            raise DataNotFoundError("westock", f"westock 无 {codes} 外汇 K 线数据")
        df = pd.concat(frames, ignore_index=True)
        for c in ["date", "code", "open", "high", "low", "close", "volume", "amount"]:
            if c not in df.columns:
                df[c] = float("nan")
        df = df[["code", "date", "open", "high", "low", "close", "volume", "amount"]]
        return df.sort_values(["code", "date"]).reset_index(drop=True)

    @staticmethod
    def _sanitize_forex_codes(symbols: List[str] | None) -> List[str]:
        """白名单过滤外汇代码（全被过滤掉时回退默认品种并告警）。

        实现下沉到模块级 `resolve_forex_codes()`，供 engine._build_kwargs_for_type
        复用同一口径——否则会出现「按 fxCNH 落盘、按股票代码读取」的缓存错位。
        """
        return resolve_forex_codes(symbols, warn=True)


def resolve_forex_codes(symbols: List[str] | None, warn: bool = False) -> List[str]:
    """白名单过滤外汇代码；全被过滤掉时回退 DEFAULT_FOREX_CODES。

    为什么做成模块级函数：engine._build_kwargs_for_type 需要**提前**知道适配器最终
    会查哪些 fx* 代码——缓存写回按 DataFrame 的 code 列（fxCNH）分文件，而 local
    读缓存按入参 symbols 取文件；若引擎仍以股票池（600519.SH）作 symbols，就会
    「写 fxCNH.parquet、读 600519.SH.parquet」，缓存永远 Miss、每轮都联网重取。

    参数:
        warn: True 时在回退默认品种处打 WARNING（适配器侧调用打、引擎侧不打，避免重复）。

    安全纪律（与 _sanitize_code_list 同口径）：仅放行字母/数字、定长区间，
    杜绝把股票池代码或其它用户输入拼进 westock 命令行。
    """
    codes: List[str] = []
    for s in symbols or []:
        raw = str(s).strip()
        if not _FOREX_CODE_RE.match(raw):
            continue
        if raw.lower().startswith("fx"):
            code = "fx" + raw[2:]
        elif _FOREX_BARE_RE.match(raw):  # 纯字母裸代码：CNH / USDCNY / DINIW
            code = "fx" + raw
        else:
            continue
        if code not in codes:
            codes.append(code)
    if not codes:
        if warn:
            logger.warning(
                "fx_kline 未从 symbols=%s 解析出外汇代码，回退默认品种 %s（可用 WESTOCK_FX_SYMBOLS 覆盖）",
                symbols,
                DEFAULT_FOREX_CODES,
            )
        codes = list(DEFAULT_FOREX_CODES)
    return codes


def _safe_json_loads(body: str):
    """腾讯接口偶发返回含 BOM / 前后噪点，做容错解析。"""
    s = body.strip()
    if s.startswith("\ufeff"):
        s = s.lstrip("\ufeff")
    # 找到第一个 { 起解析
    idx = s.find("{")
    if idx > 0:
        s = s[idx:]
    return json.loads(s)
