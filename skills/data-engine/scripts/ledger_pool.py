"""ledger_pool.py — 账本派生股票池（P1-4 方案A 的数据侧单一事实源）。

来源：2026-10-15 jingni-trader v1.0.0 用户反馈 P1-4（账本驱动场景空池退化
拉全市场 ~8999 只 → westock 批量上限/baostock 限流 → DATA 硬失败 → 归因
管线拿不到报告）。方案 C（CEO 批准）：有账本 → 账本派生池（本模块）；
无账本 → 纯账本跳过（data-engine run() 内显式 ledger_only 形态）。

设计约束（勿破坏，均有实测背景）：
  · 零跨引擎依赖：直接 JSONL 行解析取 code 字段，不 import
    execution-monitor-engine 的 paper_ledger（pydantic 模型/跨引擎 spec
    加载在压平布局下有额外复杂性，且读取侧只需要 code 一个字段）。
    记录 schema 的事实基准是 PaperTradeRecordV1
    （execution-monitor-engine/scripts/paper_ledger.py L40-66）：
    code 为 ``^\\d{6}\\.(SH|SZ|BJ)$``、buy/sell 均留痕（已平仓标的的
    历史成交也在账本内——归因要算窗口内市值变动，需要其行情）。
  · 账本路径口径与 reports-engine/scripts/attribution_ledger_path.py 的
    get_default_ledger_path() **逐字一致**（D10 口径，2026-08-28 根治）：
    PAPER_LEDGER_PATH > EXECUTION_DIR > <QUANT_WORK_DIR>/execution/ledger.jsonl。
    一致性由 tests/data_engine/test_ledger_pool.py 的 parity 断言钉住，
    改一处忘另一处会红。
  · 只读：绝不写入/移动/截断账本（W3/F2 纪律——共享账本由 paper/live
    执行器以追加模式持有，旁路只读不触碰）。
  · fail-open：账本不存在/读取异常 → 返回空清单 + 原因，由调用方分流到
    方案 B（ledger_only），不在本模块抛错击穿管线。

零新依赖：仅标准库。
"""

from __future__ import annotations

import json
import logging
import os

logger = logging.getLogger("data-engine.ledger-pool")

# 派生池有界上限（反馈场景为数十只；超限截断+告警，防止极端长历史实盘
# 重新走回大池限流老路——与 P1-3 大池告警阈值 500 对齐）
MAX_LEDGER_POOL = 500

_CODE_SUFFIXES = (".SH", ".SZ", ".BJ")


def resolve_ledger_path() -> str:
    """账本路径：与 attribution_ledger_path.get_default_ledger_path() 同口径（D10）。

    优先级：PAPER_LEDGER_PATH > EXECUTION_DIR > <QUANT_WORK_DIR>/execution/ledger.jsonl。
    ⚠️ 本函数必须与 attribution_ledger_path 的实现保持逐字一致（含默认分支
    纳入 QUANT_WORK_DIR 的 2026-08-28 修正）——parity 测试锁定。
    """
    default_execution_dir = os.path.join(os.environ.get("QUANT_WORK_DIR", "./workspace"), "execution")
    return os.environ.get(
        "PAPER_LEDGER_PATH",
        os.path.join(os.environ.get("EXECUTION_DIR", default_execution_dir), "ledger.jsonl"),
    )


def extract_pool_from_ledger(ledger_path: str | None = None) -> dict:
    """读账本提取历史成交标的清单（去重、保序、有界）。

    返回:
        {"codes": [...], "n_records": int, "reason": str}
        codes 为空时 reason 说明原因（不存在/为空/解析失败）。

    只读语义：任何异常都不抛出（fail-open），调用方据此分流方案 B。
    坏行 skip + 计数（不中断——账本由追加模式持有，理论上有半行风险）。
    """
    path = ledger_path or resolve_ledger_path()
    out = {"codes": [], "n_records": 0, "reason": "", "ledger_path": path}
    if not path or not os.path.isfile(path):
        out["reason"] = f"账本不存在: {path}"
        return out
    codes: list[str] = []
    seen: set[str] = set()
    n_records = 0
    bad_lines = 0
    try:
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except ValueError:
                    bad_lines += 1
                    continue
                code = str(rec.get("code", "") or "").strip()
                if code[-3:].upper() not in _CODE_SUFFIXES:
                    # 非规范代码形态（schema 为 ^\d{6}\.(SH|SZ|BJ)$），skip 防脏池
                    bad_lines += 1
                    continue
                n_records += 1
                if code not in seen:
                    seen.add(code)
                    codes.append(code)
    except OSError as e:
        out["reason"] = f"账本读取失败: {type(e).__name__}: {e}"
        return out
    if bad_lines:
        logger.warning("[账本派生池] %d 行无法解析/代码形态异常，已跳过（账本: %s）", bad_lines, path)
    if not codes:
        out["reason"] = f"账本无有效成交记录: {path}"
        return out
    if len(codes) > MAX_LEDGER_POOL:
        logger.warning(
            "[账本派生池] 成交标的 %d 只超过有界上限 %d，截断（账本: %s）",
            len(codes),
            MAX_LEDGER_POOL,
            path,
        )
        codes = codes[:MAX_LEDGER_POOL]
    out["codes"] = codes
    out["n_records"] = n_records
    return out
