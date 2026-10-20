"""执行监控报告模板（F-P0-1 状态条 + F-P0-3 仪表盘 + F-P0-4 风控）。

生成执行监控引擎的可视化 HTML 报告，包含：
1. 实盘连接状态条（F-P0-1）
2. 账户概览四宫格仪表盘（F-P0-3）
3. 风控仪表盘 + 止损信号列表（F-P0-4）

数据来源：
- execution-monitor-engine run() 返回的 metadata
  - mode: paper/live
  - account_snapshot: {nav, available_cash, start_of_day_nav, positions: {code: {volume, available_volume, avg_cost}}}
  - orders_executed / orders_failed
- trade_log.jsonl（审计日志，AUDIT_LOG_PATH）
- ledger.jsonl（成交账本，PAPER_LEDGER_PATH，paper 模式）
- portfolio-risk-engine 的 stop_signals（跨引擎引用）

派生计算：
- 较昨日变化 = nav - start_of_day_nav
- 持仓市值 = Σ(volume × price)  # 需行情价格
- 当日盈亏（未实现）= 持仓市值 - 持仓成本
- 日亏损率 = (nav - start_of_day_nav) / start_of_day_nav
- 成交率 = orders_executed / (orders_executed + orders_failed)

计数真值来源（F-2，2026-08-31）
------------------------------
``orders_executed/orders_failed`` 原直接取 ``execution_metadata``。但实测该
metadata 与同页「当日委托」表长期打架——表由 ``trade_log.jsonl`` 渲染、5 单
全为 filled，卡片却显示「执行进度 0/2、成交率 0.0%」。根因是二者**作用域不同**：

  - ``metadata`` 是 **单次 run** 的成败计数（``run()`` 内 success/fail_count）；
  - ``trade_log.jsonl`` 是 **审计日志，追加写**（``AuditLogger.log_order`` 以
    ``"a"`` 打开），跨 run 累积；且断路器拒单在 ``send_order`` 中**提前 return，
    不写审计日志**（故「失败数」在审计日志里根本没有对应行）。

故本模块改为：**以 trade_log 实计数为真值**，metadata 仅在审计日志无记录时
兜底（见 ``resolve_order_counts``）。这保证卡片读数与同页委托表同源、可对照。

超限标注（F-4，2026-08-31）
--------------------------
风控卡片曾把「单笔最大 493,912（限额 100,000）」与「断路器状态：正常」并排，
读者无法区分「豁免放行」与「闸门未触发」两种截然不同的情形。本模块按审计日志
的 ``metadata.buildup_exempt`` 痕迹标注超限项（见 ``derive_breach_summary``），
**只做展示层判定与标注，不改任何风控逻辑、不改豁免判定**。

数据缺失容错：任一字段缺失时显示「数据不可用」占位，不阻塞生成。
"""

from __future__ import annotations

import json
import logging
import os
import statistics
import sys
from typing import Optional
from typing import Any, Dict, List

from scripts.simulation_only_mark import inject_simulation_only_meta as _inject_simulation_only

logger = logging.getLogger("reports-engine.execution_template")

# 执行监控风控阈值默认值（与 execution-monitor-engine config.py 一致）
DEFAULT_MAX_DAILY_LOSS_RATIO = 0.02
DEFAULT_MAX_SINGLE_ORDER_RATIO = 0.10
DEFAULT_MAX_ORDER_FREQUENCY = 2


def load_trade_log(audit_log_path: str | None) -> List[Dict[str, Any]]:
    """加载审计日志 trade_log.jsonl。

    每行一条记录：{timestamp, order_id, code, side, volume, price, status, metadata}
    """
    if not audit_log_path or not os.path.exists(audit_log_path):
        return []
    records = []
    try:
        with open(audit_log_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
    except Exception as e:
        logger.warning(f"加载审计日志失败: {e}")
    return records


def load_ledger(
    ledger_path: str | None,
    execution_metadata: Dict[str, Any] | None = None,
) -> List[Dict[str, Any]]:
    """加载成交账本 ledger.jsonl。

    F3（W3，2026-08-31）：判空改按 **EXECUTION 契约字段**优先。
    W3/F2 之后 EXECUTION 降级时不再落空账本，故「账本为空/不存在」不再等价于
    「本轮无成交」——历史账本非空而本轮 0 成交，正是本次 P0 的成因形态。
    故此处先读契约字段：EXECUTION **声明**本轮成交 0 笔 → 直接返回空列表，
    **不去读**那份可能残留历史成交的账本（否则「当日成交」会把历史成交算进来）。
    契约未声明（老调用方 / metadata 缺失）→ 维持按账本内容读取的既有行为。
    """
    if not ledger_path or not os.path.exists(ledger_path):
        return []
    _meta = execution_metadata if isinstance(execution_metadata, dict) else {}
    _raw_orders = _meta.get("orders_executed", None)
    if _raw_orders is not None:
        try:
            if int(_raw_orders) == 0:
                logger.info("EXECUTION 声明本轮成交 0 笔，按契约判空不读账本（F3）: %s", ledger_path)
                return []
        except (TypeError, ValueError):
            logger.warning(f"orders_executed 无法解析为整数，按未声明处理: {_raw_orders!r}")
    records = []
    try:
        with open(ledger_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
    except Exception as e:
        logger.warning(f"加载成交账本失败: {e}")
    return records


def count_order_outcomes(trade_log: List[Dict[str, Any]]) -> Dict[str, int]:
    """按账本实计数统计委托结果（F-2 真值来源）。

    为何以账本而非 metadata 为真值（F-2 根因，2026-08-31）
    ------------------------------------------------------
    ``orders_executed`` / ``orders_failed`` 原只从 ``execution_metadata`` 读取。
    该 metadata 是**易丢失的中间态**——它来自 EXECUTION 阶段 run() 的返回值，
    只在「本次管线真的跑了 EXECUTION」时才存在；重渲染 / 跨阶段重放 / metadata
    未落盘等场景下它会退化为 ``{}``，此时计数回落默认值 0，成交率被算成
    0/(0+0) 或沿用上一次的陈旧值，而同页「当日委托」表却按账本列出了 5 笔
    filled——**同页自相矛盾**（实测：执行进度 0/2、成交率 0.0%，但 5 单全 filled）。

    trade_log.jsonl 是不可篡改的成交事实（追加式审计日志，每笔落盘即成历史），
    故本函数**始终按账本实计数**，metadata 仅作补充（见 resolve_order_counts）。

    计数口径（与账本字段一致，勿自行发明状态名）：
      - filled   → 成交（含建仓豁免放行，放行也是成交）
      - rejected → 拒单（含风控拦截与下单失败）
      - 其余状态（cancelled 等）不计入分母，避免稀释成交率

    返回:
        {"filled": int, "rejected": int}
    """
    counts = {"filled": 0, "rejected": 0}
    for rec in trade_log or []:
        status = str(rec.get("status", "") or "").strip().lower()
        if status in counts:
            counts[status] += 1
    return counts


def resolve_order_counts(
    execution_metadata: Dict[str, Any],
    trade_log: List[Dict[str, Any]],
) -> Dict[str, int]:
    """解析成交/拒单计数：账本实计数为真值，metadata 仅作补充。

    合并规则（F-2 修复，2026-08-31）：
      1. 基准 = 账本实计数（count_order_outcomes）——不可篡改的成交事实；
      2. 仅当账本**完全没有** filled/rejected 记录（如账本缺失或全部为
         cancelled 等中间态），且 metadata 显式提供了二者之一时，才回退到
         metadata——保留旧路径的兜底能力，但**永不让它覆盖账本**；
      3. metadata 值一律 ``int()`` 归一，脏数据（None/str/负）按 0 处理。

    为何不做「取 max」或「相加」：
      · 相加会重复计数（metadata 与账本本就同源，且跨次渲染账本是累积的）；
      · 取 max 会让「账本 0 成交 + metadata 陈旧值 2」这类陈旧 metadata 反过来
        压过真实账本，正是本次缺陷的成因。故必须**账本优先、metadata 兜底**。

    参数:
        execution_metadata: EXECUTION 阶段 metadata（可能为空 dict）
        trade_log: 审计日志记录列表

    返回:
        {"filled": int, "rejected": int, "source": "ledger" | "metadata"}

        ``source`` 供渲染层与测试判定取数来源，便于审计与排障。
    """
    ledger_counts = count_order_outcomes(trade_log)

    # 账本有任一实计数 → 账本为准（规则 1）
    if ledger_counts["filled"] or ledger_counts["rejected"]:
        return {**ledger_counts, "source": "ledger"}

    # 账本无实计数 → 回退 metadata（规则 2）
    try:
        meta_filled = int(execution_metadata.get("orders_executed", 0) or 0)
    except (TypeError, ValueError):
        meta_filled = 0
    try:
        meta_rejected = int(execution_metadata.get("orders_failed", 0) or 0)
    except (TypeError, ValueError):
        meta_rejected = 0

    if meta_filled or meta_rejected:
        return {
            "filled": max(meta_filled, 0),
            "rejected": max(meta_rejected, 0),
            "source": "metadata",
        }

    return {"filled": 0, "rejected": 0, "source": "ledger"}


def _load_account_state(state_path: str | None) -> Dict[str, Any]:
    """加载 account_state.json（执行引擎落盘的账户真值快照）。

    数据缺失容错：路径为空/不存在/解析失败时返回空 dict，不抛异常。
    """
    if not state_path or not os.path.exists(state_path):
        return {}
    try:
        with open(state_path, encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except Exception as e:  # noqa: BLE001 - 读取失败按缺失处理，不阻断报告
        logger.warning(f"加载 account_state.json 失败: {e}")
        return {}


def reconcile_account_snapshot(
    account_snapshot: Dict[str, Any],
    trade_log: List[Dict[str, Any]] | None = None,
    audit_log_path: str | None = None,
    ledger_path: str | None = None,
) -> Dict[str, Any]:
    """用账本/状态文件的真实持仓与现金重算账户快照（F-3 修复，2026-08-31）。

    为何必须重算（根因）
    --------------------
    ``Account.get_current_nav()`` **本就实现了**
    ``nav = cash + Σ(volume × price)``，但执行引擎在成交后**从未把结果写回
    ``self.account.nav``**——``apply_buy`` / ``apply_sell`` 只改 ``available_cash``
    与持仓，不动 ``nav``。于是：

      · ``ledger.jsonl`` 的 ``nav_after`` 每笔都是成交前的冻结值 1,000,000.00
      · ``account_state.json`` 的 ``nav`` 同样是 1,000,000.00
      · 报告「账户净值 1,000,000.00，较昨日 +0.00」——**佣金/印花税等成本
        从未从净值里扣除**，净值曲线、日盈亏、回撤全部失真

    实测（2026-08-31，workspace/execution）：
      持仓成本 = 5000×10.01 + 6900×71.58151 + 300×1298.6974 = 933,571.64
      现金     = 66,194.97
      真实净值 ≈ 999,766.61（与宣称的 1,000,000.00 差 233.39 ≈ 未扣佣金）

    修复策略（渲染侧自愈，不依赖上游先修对）
    ----------------------------------------
    优先取 ``account_state.json``（执行引擎落盘的真值快照：现金 + 持仓），
    因为 metadata 里的 ``account_snapshot`` 是 EXECUTION 阶段的历史快照，
    重渲染时已过期（实测现金 949,937.49 / 1 只持仓 vs 真值 66,194.97 / 3 只）。
    拿到真实持仓与现金后按 ``nav = cash + Σ(volume × price)`` 重算：

      · 有行情价 → 按最新价市值法（``prices`` 由持仓明细模块从 DATA 产物加载）
      · 无行情价 → 按持仓成本法近似，并在快照上打 ``nav_basis="cost"`` 标记，
        供渲染层标注「净值为成本法近似」，不冒充市值法

    参数:
        account_snapshot: metadata 里的历史账户快照（作为兜底）
        trade_log: 审计日志（当前未参与计算，保留以备用与签名稳定）
        audit_log_path: trade_log.jsonl 路径（用于定位同目录 account_state.json）
        ledger_path: ledger.jsonl 路径（用于定位同目录 account_state.json）

    返回:
        重算后的账户快照 dict；无可用真值数据时**原样返回**输入快照。
        附加键：``nav_basis`` = "market" | "cost" | "declared"（未重算时）
    """
    snapshot = dict(account_snapshot or {})
    if not snapshot:
        snapshot["nav_basis"] = "declared"
        return snapshot

    # 定位 account_state.json：与 trade_log / ledger 同目录（execution 产物目录）
    state_path = None
    for candidate in (audit_log_path, ledger_path):
        if candidate:
            p = os.path.join(os.path.dirname(candidate), "account_state.json")
            if os.path.exists(p):
                state_path = p
                break
    if state_path is None:
        snapshot["nav_basis"] = "declared"
        return snapshot

    state = _load_account_state(state_path)
    if not state:
        snapshot["nav_basis"] = "declared"
        return snapshot

    # 真值来源：状态文件的现金与持仓（执行引擎成交后落盘，元数据可能陈旧）
    cash = state.get("available_cash")
    positions = state.get("positions") or {}

    # 脏数据防御（2026-08-31，Linus6 守卫测试抓到）：
    # ``positions`` 非 dict 时下方 ``.items()`` 会抛 ``AttributeError``，而本函数
    # 在主流程（build_execution_report）中的调用点**无 try 包裹**——异常会直接
    # 击穿整份报告渲染，而非降级。一个损坏的 account_state.json 不该让报告
    # 整个生成失败，故此处按「真值不可用」退化（与全局数据缺失容错口径一致）。
    if not isinstance(positions, dict):
        logger.warning(f"account_state.json 的 positions 字段格式异常（{type(positions).__name__}），按缺失处理")
        positions = {}
    if cash is None and not positions:
        snapshot["nav_basis"] = "declared"
        return snapshot

    snapshot["available_cash"] = float(cash if cash is not None else snapshot.get("available_cash", 0) or 0)
    if positions:
        snapshot["positions"] = positions

    # nav = cash + Σ(volume × price)；无行情价时退化为 avg_cost（成本法近似）
    prices: Dict[str, float] = {}
    if ledger_path or audit_log_path:
        prices = snapshot.get("_latest_prices") or {}
    if not prices:
        # 与持仓明细同口径：尝试从 DATA 产物加载最新收盘价
        data_path = snapshot.get("_data_path")
        if data_path:
            try:
                from scripts.templates.execution_charts_p1p2 import _load_latest_prices

                prices = _load_latest_prices(data_path) or {}
            except Exception as e:  # noqa: BLE001 - 行情缺失按成本法处理
                logger.debug(f"加载最新价失败，净值按成本法近似: {e}")
                prices = {}

    position_value = 0.0
    used_market_price = False
    for code, pos in (snapshot.get("positions") or {}).items():
        volume = float(pos.get("volume", 0) or 0)
        if code in prices and float(prices[code] or 0) > 0:
            position_value += volume * float(prices[code])
            used_market_price = True
        else:
            position_value += volume * float(pos.get("avg_cost", 0) or 0)

    recomputed_nav = float(snapshot["available_cash"]) + position_value

    # 仅在重算值与宣称值有实质差异时覆盖，避免无意义改动与浮点噪声
    declared_nav = float(snapshot.get("nav", 0) or 0)
    if abs(recomputed_nav - declared_nav) > 0.005:
        snapshot["nav"] = recomputed_nav
    snapshot["nav_basis"] = "market" if used_market_price else "cost"
    return snapshot


def derive_risk_metrics(
    account_snapshot: Dict[str, Any],
    trade_log: List[Dict[str, Any]],
    max_daily_loss_ratio: float = DEFAULT_MAX_DAILY_LOSS_RATIO,
    max_single_order_ratio: float = DEFAULT_MAX_SINGLE_ORDER_RATIO,
    max_order_frequency: int = DEFAULT_MAX_ORDER_FREQUENCY,
) -> Dict[str, Any]:
    """派生风控指标。

    返回 dict 含：
    - daily_loss_ratio: 当日亏损率
    - max_single_order_value: 当日最大单笔成交额
    - order_frequency: 当日下单频率（记录数）
    - thresholds: 阈值配置
    """
    nav = float(account_snapshot.get("nav", 0) or 0)
    start_of_day_nav = float(account_snapshot.get("start_of_day_nav", nav) or nav)

    # 日亏损率
    daily_loss_ratio = 0.0
    if start_of_day_nav > 0:
        daily_loss_ratio = (nav - start_of_day_nav) / start_of_day_nav

    # 当日最大单笔成交额
    max_single_order_value = 0.0
    for rec in trade_log:
        price = float(rec.get("price", 0) or 0)
        volume = float(rec.get("volume", 0) or 0)
        order_value = abs(price * volume)
        if order_value > max_single_order_value:
            max_single_order_value = order_value

    # 下单频率（当日记录数）
    order_frequency = len(trade_log)

    # 阈值限额（用于环形图占比）
    max_single_order_limit = nav * max_single_order_ratio if nav > 0 else 0

    return {
        "daily_loss_ratio": daily_loss_ratio,
        "max_single_order_value": max_single_order_value,
        "order_frequency": order_frequency,
        "max_single_order_limit": max_single_order_limit,
        "thresholds": {
            "MAX_DAILY_LOSS_RATIO": max_daily_loss_ratio,
            "MAX_SINGLE_ORDER_RATIO": max_single_order_ratio,
            "MAX_ORDER_FREQUENCY": max_order_frequency,
        },
    }


def derive_breach_summary(
    trade_log: List[Dict[str, Any]],
    risk_metrics: Dict[str, Any],
) -> Dict[str, Any]:
    """派生「超限项 + 建仓豁免放行」摘要（F-4，2026-08-31，纯展示层）。

    背景：报告曾把「单笔最大 493,912（限额 100,000）」与「断路器状态：正常」
    并排摆放。二者**都是对的**——超限属**建仓豁免放行**（设计内行为，已登记
    OPEN-2026-0831-01），断路器确实没触发——但并排呈现会让读者误判「风控在
    正常工作」，而实际是「闸门被豁免绕过了」。

    本函数只做**判定与标注**，判定依据完全来自审计日志中已有的
    ``metadata.buildup_exempt`` / ``exempt_reason`` 痕迹（由 ``send_order``
    落盘），**不重新实现、不改动任何风控逻辑，也不参与放行决策**。

    ⚠️ 豁免标注**只用于单笔闸**：建仓豁免（``_check_buildup_exempt``）仅作用
    于单笔金额超限。频率/日亏损超限**不得**冒用豁免标注——否则等于宣称
    「风控拦住的东西被放行了」，是比原缺陷更严重的误导。

    返回:
        {
            "items": [{"name","value","limit","exempt","reason"}, ...],  # 仅超限项
            "count": int,           # 超限项总数（动态取，不硬编码）
            "exempted_count": int,  # 其中经建仓豁免放行的项数
        }
    """
    thresholds = risk_metrics.get("thresholds", {}) or {}
    max_single = float(risk_metrics.get("max_single_order_value", 0) or 0)
    max_single_limit = float(risk_metrics.get("max_single_order_limit", 0) or 0)
    order_freq = int(risk_metrics.get("order_frequency", 0) or 0)
    max_freq = int(thresholds.get("MAX_ORDER_FREQUENCY", DEFAULT_MAX_ORDER_FREQUENCY) or 0)
    max_daily_loss = float(thresholds.get("MAX_DAILY_LOSS_RATIO", DEFAULT_MAX_DAILY_LOSS_RATIO) or 0)
    daily_loss = abs(float(risk_metrics.get("daily_loss_ratio", 0) or 0))

    exempt_records = [rec for rec in trade_log if (rec.get("metadata", {}) or {}).get("buildup_exempt") is True]
    exempt_reason = ""
    if exempt_records:
        exempt_reason = str((exempt_records[-1].get("metadata", {}) or {}).get("exempt_reason", "") or "")

    items: List[Dict[str, Any]] = []

    # 单笔最大：限额 > 0 时才可比（nav=0 时限额为 0，是「无法判定」而非「超限」）
    if max_single_limit > 0 and max_single > max_single_limit:
        items.append(
            {
                "name": "单笔最大",
                "value": f"{max_single:,.2f}",
                "limit": f"{max_single_limit:,.2f}",
                "exempt": bool(exempt_records),
                "reason": exempt_reason,
            }
        )

    if max_freq > 0 and order_freq > max_freq:
        items.append(
            {
                "name": "下单频率",
                "value": f"{order_freq}",
                "limit": f"{max_freq}",
                "exempt": False,
                "reason": "",
            }
        )

    if max_daily_loss > 0 and daily_loss > max_daily_loss:
        items.append(
            {
                "name": "日亏损",
                "value": f"{daily_loss * 100:.2f}%",
                "limit": f"{max_daily_loss * 100:.2f}%",
                "exempt": False,
                "reason": "",
            }
        )

    return {
        "items": items,
        "count": len(items),
        "exempted_count": sum(1 for it in items if it["exempt"]),
    }


def build_status_bar_html(mode: str, backend: str, available: bool, generated_at: str | None = None) -> str:
    """构建实盘连接状态条（F-P0-1）。

    借鉴 astock-workbench xtCard + renderXTStatus 的 UI。

    参数:
        generated_at: 报告生成时间戳（与页首「生成时间」同源取值）。
            传入则渲染为「最后同步: {generated_at}」；**不传或为空时渲染
            「最后同步: 见页首生成时间」，绝不回退到「刚刚」**。

    为何禁用「刚刚」（OPEN-2026-0831 修复，原 P0 缺陷）：
        本产物是**静态 HTML**——`id="last-sync"` 自 67fa7c1（08-17 重构移入）
        起就无配套 JS 消费（产物中 setInterval 计数 0）。写死的「刚刚」在
        报告打开后永远自称「刚刚」，而订单/持仓/断路器状态实为生成时刻快照。
        页脚被移走的「数据截至：—」只是「什么都不说」，这个却是「说了假话」。
    """
    from scripts.renderers.svg_components import render_status_indicator

    # 未传入生成时间时，取当前时间兜底；两者都失败则退化为页首引用文案。
    # 关键：任何路径都不得产出「刚刚」。
    sync_text = "见页首生成时间"
    ts = (generated_at or "").strip()
    if not ts:
        try:
            from datetime import datetime

            ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        except Exception:  # noqa: BLE001
            ts = ""
    if ts:
        sync_text = ts

    if mode == "live":
        status = "connected" if available else "disconnected"
        label = f"实盘交易 · {backend} · {'已连接' if available else '已断开'}"
        status_html = render_status_indicator(status=status, label=label)
    else:
        status_html = render_status_indicator(
            status="disabled",
            label="模拟交易 · 未启用实盘",
        )

    return f"""
    <div style="position:sticky;top:0;z-index:100;background:#ffffff;
                border-bottom:1px solid #e5e7eb;padding:12px 20px;
                display:flex;align-items:center;justify-content:space-between;
                box-shadow:0 1px 3px rgba(0,0,0,0.05);">
        <div>{status_html}</div>
        <div style="font-size:12px;color:#6b7280;">
            <span id="last-sync">最后同步: {sync_text}</span>
        </div>
    </div>
    """


def build_account_dashboard_html(
    account_snapshot: Dict[str, Any],
    orders_executed: int,
    orders_failed: int,
    trade_log: List[Dict[str, Any]],
) -> str:
    """构建账户概览四宫格仪表盘（F-P0-3）。

    借鉴 astock-workbench renderStats() 四宫格布局。
    """
    from scripts.renderers.svg_components import COLORS, render_metric_card, render_progress_bar

    if not account_snapshot:
        return '<div class="section"><h2>账户概览</h2><div class="placeholder">数据不可用</div></div>'

    nav = float(account_snapshot.get("nav", 0) or 0)
    available_cash = float(account_snapshot.get("available_cash", 0) or 0)
    start_of_day_nav = float(account_snapshot.get("start_of_day_nav", nav) or nav)
    positions = account_snapshot.get("positions", {}) or {}

    # 较昨日变化
    change = nav - start_of_day_nav
    change_pct = (change / start_of_day_nav * 100) if start_of_day_nav > 0 else 0
    change_color = COLORS["up"] if change >= 0 else COLORS["down"]
    change_sign = "+" if change >= 0 else ""

    # 持仓成本（从 avg_cost × volume 计算）
    holding_cost = sum(
        float(pos.get("avg_cost", 0) or 0) * float(pos.get("volume", 0) or 0) for pos in positions.values()
    )
    # 持仓市值需要行情价格，当前无价格数据源时显示持仓成本作为近似
    position_value = holding_cost  # 占位：实际需从 DATA 产物获取最新价

    # 仓位水平
    position_ratio = (position_value / nav) if nav > 0 else 0

    # 执行进度（F-2：以 trade_log 实计数为真值，与同页「当日委托」表同源）
    counts = resolve_order_counts(
        execution_metadata={"orders_executed": orders_executed, "orders_failed": orders_failed},
        trade_log=trade_log,
    )
    executed_n = counts["filled"]
    failed_n = counts["rejected"]
    total_orders = executed_n + failed_n
    fill_rate = (executed_n / total_orders) if total_orders > 0 else 0.0
    fill_rate_color = COLORS["warning"] if fill_rate < 0.8 else COLORS["success"]

    # 当日盈亏（未实现 = 持仓浮盈，简化为 0 因为无行情价格）
    unrealized_pnl = 0  # 数据缺口：需行情价格

    cards = [
        render_metric_card(
            "账户净值",
            f"{nav:,.2f}",
            f"较昨日 {change_sign}{change:,.2f} ({change_sign}{change_pct:.2f}%)",
            color=change_color,
        ),
        render_metric_card(
            "当日盈亏",
            f"{unrealized_pnl:,.2f}",
            "未实现浮盈（需行情数据）",
            color=COLORS["text_muted"],
        ),
        render_metric_card(
            "仓位水平",
            f"{position_ratio * 100:.1f}%",
            f"可用资金 {available_cash:,.2f}",
            color=COLORS["primary"],
        ),
        render_metric_card(
            "执行进度",
            f"{executed_n}/{total_orders}",
            f"成交率 {fill_rate * 100:.1f}%",
            color=fill_rate_color,
        ),
    ]

    cards_html = "".join(cards)
    progress_html = render_progress_bar(
        value=fill_rate,
        total=1.0,
        label="成交率",
        color_override=fill_rate_color,
    )

    return f"""
    <div class="section">
        <h2>账户概览</h2>
        <div class="metrics-grid">{cards_html}</div>
        <div style="margin-top:16px;">{progress_html}</div>
    </div>
    """


def build_risk_dashboard_html(
    risk_metrics: Dict[str, Any],
    stop_signals: Dict[str, Any],
    trade_log: List[Dict[str, Any]] | None = None,
) -> str:
    """构建风控仪表盘（F-P0-4）。

    包含：
    - 日亏损监控环形图
    - 单笔订单监控环形图
    - 下单频率环形图
    - 断路器状态卡
    - 超限项明細（F-4：标注建仓豁免放行）
    - 止损信号列表（来自 portfolio-risk-engine 的 stop_signals）

    参数:
        risk_metrics: derive_risk_metrics 的派生结果
        stop_signals: portfolio-risk-engine 的 stop_signals
        trade_log: 审计日志记录（F-4 用于读取 buildup_exempt 痕迹）。
            可选——不传时退化为「有超限但无法判定是否豁免」，
            **不阻塞生成**（与全局数据缺失容错口径一致）。
    """
    from scripts.renderers.svg_components import (
        COLORS,
        render_ring_chart,
        render_alert_item,
    )

    thresholds = risk_metrics.get("thresholds", {})
    daily_loss = abs(risk_metrics.get("daily_loss_ratio", 0))
    max_single = risk_metrics.get("max_single_order_value", 0)
    max_single_limit = risk_metrics.get("max_single_order_limit", 0)
    order_freq = risk_metrics.get("order_frequency", 0)
    max_freq = thresholds.get("MAX_ORDER_FREQUENCY", DEFAULT_MAX_ORDER_FREQUENCY)
    max_daily_loss = thresholds.get("MAX_DAILY_LOSS_RATIO", DEFAULT_MAX_DAILY_LOSS_RATIO)

    # 三个环形图
    daily_loss_ring = render_ring_chart(
        value=daily_loss,
        threshold=max_daily_loss,
        label=f"{daily_loss * 100:.2f}%",
        sublabel="日亏损",
    )
    single_order_ring = render_ring_chart(
        value=max_single,
        threshold=max_single_limit if max_single_limit > 0 else 1.0,
        label=f"{max_single:,.0f}",
        sublabel="单笔最大",
    )
    freq_ring = render_ring_chart(
        value=order_freq,
        threshold=max_freq,
        label=f"{order_freq}",
        sublabel="下单频率",
    )

    # ── F-4：超限项 + 建仓豁免标注（纯展示层，不改风控逻辑）──
    breach = derive_breach_summary(trade_log=trade_log or [], risk_metrics=risk_metrics)
    breach_items = breach["items"]
    breach_count = breach["count"]
    exempted_count = breach["exempted_count"]

    # 断路器状态（从 stop_signals 推断）
    any_triggered = stop_signals.get("any_triggered", False)
    if any_triggered:
        circuit_status = "触发"
    elif breach_count > 0:
        # 有超限但未触发断路器：必须说明「超限是经豁免放行的」，
        # 否则读者会误判风控在正常工作（F-4 核心诉求）。
        circuit_status = "正常"
    else:
        circuit_status = "正常"
    # 超限存在时断路器卡改用警示底色（即便未触发）——「正常」二字在此语境下
    # 容易被误读为「无异常」，用底色提示有需要展开查看的超限项。
    circuit_color = (
        COLORS["danger"] if any_triggered else (COLORS["warning"] if breach_count > 0 else COLORS["success"])
    )
    circuit_bg = "#fee2e2" if any_triggered else ("#fef3c7" if breach_count > 0 else "#d1fae5")

    # 副标题：动态取超限计数（不硬编码「2 项」），并区分「豁免放行」与「未拦截」
    if breach_count == 0:
        circuit_sub = "无超限项"
    else:
        exempt_part = f"（{exempted_count} 项经建仓豁免放行）" if exempted_count > 0 else "（非豁免放行）"
        circuit_sub = f"{breach_count} 项超限{exempt_part}"

    circuit_card = f"""
    <div style="background:{circuit_bg};padding:16px;border-radius:8px;
                border-left:3px solid {circuit_color};text-align:center;">
        <div style="font-size:12px;color:#6b7280;margin-bottom:4px;">断路器状态</div>
        <div style="font-size:20px;font-weight:700;color:{circuit_color};">{circuit_status}</div>
        <div style="font-size:11px;color:#6b7280;margin-top:4px;">{circuit_sub}</div>
    </div>
    """

    # 超限项明细卡（F-4）：把「裸数值」升级为「超限 + 是否豁免」的可读结论
    breach_html = ""
    if breach_items:
        rows = ""
        for it in breach_items:
            if it["exempt"]:
                mark = "⚠️ 超限（建仓豁免放行）"
                note = it["reason"] or "审计日志记录为建仓豁免放行"
            else:
                mark = "⚠️ 超限"
                note = "未经建仓豁免放行（请核查放行路径）"
            rows += (
                f'<tr style="border-bottom:1px solid #f3f4f6;">'
                f'<td style="padding:6px 8px;font-weight:600;color:#374151;">{it["name"]}</td>'
                f'<td style="padding:6px 8px;font-family:sans-serif;">{it["value"]}</td>'
                f'<td style="padding:6px 8px;color:#6b7280;">限额 {it["limit"]}</td>'
                f'<td style="padding:6px 8px;color:{COLORS["warning"]};font-weight:600;">{mark}</td>'
                f"</tr>"
                f'<tr style="border-bottom:1px solid #f3f4f6;">'
                f'<td colspan="4" style="padding:0 8px 8px 8px;font-size:11px;color:#6b7280;">'
                f"{note}</td>"
                f"</tr>"
            )
        breach_html = f"""
        <h3 style="margin-top:24px;font-size:15px;color:#374151;">超限项明细</h3>
        <div style="overflow-x:auto;">
        <table style="width:100%;border-collapse:collapse;font-size:12px;">
            <thead><tr style="background:#f9f9f9;">
                <th style="padding:8px;text-align:left;">指标</th>
                <th style="padding:8px;text-align:left;">当前值</th>
                <th style="padding:8px;text-align:left;">阈值</th>
                <th style="padding:8px;text-align:left;">判定</th>
            </tr></thead>
            <tbody>{rows}</tbody>
        </table>
        </div>
        """

    # 止损信号列表
    alerts_html = ""
    if stop_signals:
        portfolio_stop = stop_signals.get("portfolio_stop", {}) or {}
        individual_stops = stop_signals.get("individual_stops", {}) or {}

        if portfolio_stop and portfolio_stop.get("triggered"):
            alerts_html += render_alert_item(
                severity="od",
                title="组合日亏损止损触发",
                detail=f"当前日亏损: {portfolio_stop.get('daily_return', 0) * 100:.2f}% · "
                f"阈值: {portfolio_stop.get('threshold', 0) * 100:.2f}%",
                suggestion=portfolio_stop.get("reason") or "暂停下单",
            )

        triggered_codes = [c for c, t in individual_stops.items() if t]
        if triggered_codes:
            alerts_html += render_alert_item(
                severity="od",
                title=f"个股止损触发（{len(triggered_codes)} 只）",
                detail=", ".join(triggered_codes[:10]) + ("..." if len(triggered_codes) > 10 else ""),
                suggestion="检查持仓并执行卖出",
            )

        if not any_triggered:
            # F-4：无止损信号但有超限时，措辞不得再说「所有风控指标正常」
            # ——那与上方的超限项直接矛盾（实测 20260830 批次正是此形态）。
            detail = (
                "所有风控指标正常" if breach_count == 0 else f"无止损信号，但存在 {breach_count} 项超限（见上方明细）"
            )
            severity = "ok" if breach_count == 0 else "wr"
            alerts_html += render_alert_item(
                severity=severity,
                title="无止损信号触发",
                detail=detail,
            )
    else:
        alerts_html = '<div class="placeholder">无止损信号数据</div>'

    return f"""
    <div class="section">
        <h2>风控指标</h2>
        <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));
                    gap:16px;margin-bottom:20px;">
            <div style="text-align:center;">{daily_loss_ring}</div>
            <div style="text-align:center;">{single_order_ring}</div>
            <div style="text-align:center;">{freq_ring}</div>
            {circuit_card}
        </div>
        {breach_html}
        <h3 style="margin-top:24px;font-size:15px;color:#374151;">止损信号</h3>
        {alerts_html}
    </div>
    """


def build_execution_html(
    status_bar_html: str,
    account_dashboard_html: str,
    risk_dashboard_html: str,
    mode: str,
    backend: str,
    p1p2_html: str = "",
    nav_curve_html: str = "",
    deep_html: str = "",
    generated_at: str | None = None,
) -> str:
    """构建执行监控报告完整 HTML。

    参数:
        p1p2_html: P1/P2 扩展区块 HTML 片段（持仓明细、当日成交、订单面板），
                  为空字符串时不渲染该区块。
        nav_curve_html: 净值曲线模块 HTML 片段（F-P1-4），置于 header 与账户概览之间。
        generated_at: 报告生成时间戳，由调用方计算并贯穿「页首生成时间」与
                  状态条「最后同步」两处（同源取值，避免两处各自 now() 秒级漂移）。
    """
    from datetime import datetime
    from scripts.templates.common_components import (
        build_page_css,
        build_nav_bar_html,
        build_footer_html,
    )
    from scripts.deep_analysis_common import LLM_SECTION_CSS

    # 生成时间：与状态条「最后同步」同源（由调用方计算后传入，避免两处各自
    # 取 now() 而产生秒级不一致）。调用方未传时才在此兜底取值。
    now_str = generated_at or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    page_css = build_page_css()
    nav_html = build_nav_bar_html()
    footer_html = build_footer_html(
        disclaimer=(
            "本报告由 JingniTrader 实时/模拟交易监控系统自动生成，仅供学习研究用途，不构成任何投资建议或操作指令。"
            "报告中的账户资金、持仓、风险指标等数据可能存在传输延迟、数据源偏差或统计口径差异，"
            "不应作为实时交易决策的唯一依据。已触发的风控信号（如止损、风险预警）仅提示风险，"
            "不代表必须执行相应操作。实盘交易有风险，请结合自身情况谨慎决策。"
        )
    )

    return _inject_simulation_only(f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<meta name="simulation_only" content="true">
<title>交易监控报告</title>
<style>
    /* 统一页面布局 + 导航栏 + 底部版权栏（与其余报告一致） */
    {page_css}
    /* ── 交易监控报告特有样式 ── */
    .placeholder {{ padding: 24px; text-align: center; color: var(--text-muted);
                   background: #f9fafb; border-radius: 8px; font-size: 13px; }}
    /* ── LLM 深度解读章节（四报告统一，复用 technical/fundamental 语义）── */
    {LLM_SECTION_CSS}
</style>
</head>
<body>
{nav_html}

<div class="header">
    <h1>交易监控报告</h1>
    <p>生成时间: {now_str}</p>
</div>

{status_bar_html}

{account_dashboard_html}

{nav_curve_html}

{risk_dashboard_html}

{p1p2_html}

{deep_html}

{footer_html}
</body>
</html>""")


def build_execution_report(
    execution_metadata: Dict[str, Any],
    audit_log_path: str | None = None,
    ledger_path: str | None = None,
    stop_signals: Dict[str, Any] | None = None,
    max_daily_loss_ratio: float = DEFAULT_MAX_DAILY_LOSS_RATIO,
    max_single_order_ratio: float = DEFAULT_MAX_SINGLE_ORDER_RATIO,
    max_order_frequency: int = DEFAULT_MAX_ORDER_FREQUENCY,
    data_path: str | None = None,
    target_weights: Dict[str, float] | None = None,
    include_p1: bool = True,
    include_p2: bool = True,
    chart_theme: str = "plotly_white",
    account_state_path: str | None = None,
    enable_live_polling: bool | None = None,
    live_poll_interval: int | None = None,
    live_status_port: int | None = None,
    serve_blocking: bool = False,
    live_mode: str = "http",
    live_snapshot_file: str = "snapshot.js",
) -> str:
    """构建执行监控报告主入口。

    参数:
        execution_metadata: execution-monitor-engine run() 返回的 metadata
        audit_log_path: trade_log.jsonl 路径
        ledger_path: ledger.jsonl 路径（paper 模式）
        stop_signals: 来自 portfolio-risk-engine 的 stop_signals（跨引擎引用）
        max_daily_loss_ratio: 日亏损率阈值
        max_single_order_ratio: 单笔订单占比阈值
        max_order_frequency: 下单频率阈值
        data_path: DATA 产物路径（可选，P1 持仓明细需要最新价）
        target_weights: portfolio_weights.json 的目标权重（P1 持仓明细需要）
        include_p1: 是否包含 P1 功能（持仓明细、净值曲线）
        include_p2: 是否包含 P2 功能（当日成交、订单面板）
        chart_theme: Plotly 主题
        account_state_path: account_state.json 路径（LIVE 模式轮询需要，启用时启动 StatusServer）
        enable_live_polling: 显式启用/禁用 LIVE 轮询；None 时自动判断（mode==live 或 TRADE_MODE=live）
        live_poll_interval: 轮询间隔秒数；None 时读 QUANT_EXEC_REPORT_POLL_INTERVAL（默认 5）
        live_status_port: 状态服务端口；None 时读 QUANT_EXEC_REPORT_STATUS_PORT（0=自动探测）
        serve_blocking: LIVE 模式下是否阻塞主线程保持服务运行（用户浏览器访问 http://127.0.0.1:{port}/）
                       默认 False（仅启动后台守护线程）；True 时阻塞直到 Ctrl+C
        live_mode: LIVE 数据传输方式："http"（启动 StatusServer，fetch 轮询）或
                  "jsonp"（写 snapshot.js 文件，<script> 标签轮询，file:// 协议双击打开）
        live_snapshot_file: JSONP 模式下 snapshot.js 的相对路径（相对于 HTML 所在目录）

    返回:
        完整 HTML 字符串
    """
    import os
    from datetime import datetime

    # 本次渲染的**唯一生成时间戳**：贯穿页首「生成时间」与状态条「最后同步」，
    # 二者同源（OPEN-2026-0831：状态条原为写死的「刚刚」，属主动误导型时效信息）。
    report_generated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # 从 metadata 提取数据（数据缺失容错）
    mode = execution_metadata.get("mode", "paper")
    backend = os.environ.get("TRADE_BACKEND", "paper" if mode == "paper" else "xtquant")
    available = execution_metadata.get("backend_available", mode == "live")
    account_snapshot = execution_metadata.get("account_snapshot", {}) or {}

    # 加载审计日志
    trade_log = load_trade_log(audit_log_path)

    # F-2：成交/拒单计数以账本实计数为真值，metadata 仅作兜底。
    # 直接读 metadata 会出现「执行进度 0/2 + 同页 5 单 filled」的自相矛盾
    # （metadata 是易丢失的中间态，账本是不可篡改的成交事实）。详见
    # resolve_order_counts 文档串。
    _counts = resolve_order_counts(execution_metadata, trade_log)
    orders_executed = _counts["filled"]
    orders_failed = _counts["rejected"]

    # F-3：账户快照以账本/状态文件的持仓与现金为准重算 nav。
    # metadata 里的 account_snapshot 是 EXECUTION 阶段的历史快照，重渲染时
    # 已过期（实测：现金 949,937.49 / 仅 1 只持仓，而账本实为 66,194.97 / 3 只）。
    account_snapshot = reconcile_account_snapshot(
        account_snapshot=account_snapshot,
        trade_log=trade_log,
        audit_log_path=audit_log_path,
        ledger_path=ledger_path,
    )

    # 派生风控指标
    risk_metrics = derive_risk_metrics(
        account_snapshot=account_snapshot,
        trade_log=trade_log,
        max_daily_loss_ratio=max_daily_loss_ratio,
        max_single_order_ratio=max_single_order_ratio,
        max_order_frequency=max_order_frequency,
    )

    # 止损信号（跨引擎引用，缺失时为空 dict）
    stop_signals_data = stop_signals or {}

    # 判断是否启用 LIVE 轮询
    if enable_live_polling is None:
        env_trade_mode = os.environ.get("TRADE_MODE", "")
        enable_live = (mode == "live") or (env_trade_mode.lower() == "live")
    else:
        enable_live = bool(enable_live_polling)

    # LIVE 模式：启动状态服务 + 生成动态状态条
    status_bar_html = ""
    live_server = None
    live_port = 0
    if enable_live:
        if live_mode == "jsonp":
            # JSONP 模式：写 snapshot.js 文件，<script> 标签轮询，无需 HTTP 服务器
            try:
                from scripts.templates.live_polling_jsonp import build_jsonp_live_status_html

                if live_poll_interval is None:
                    live_poll_interval = 3

                status_bar_html = build_jsonp_live_status_html(
                    snapshot_file=live_snapshot_file,
                    poll_interval=live_poll_interval,
                    mode=mode,
                    backend=backend,
                )
                logger.info(f"LIVE JSONP 模式：snapshot_file={live_snapshot_file}")
            except Exception as e:
                logger.warning(f"LIVE JSONP 模式初始化失败，降级为静态状态条: {e}")
                status_bar_html = build_status_bar_html(
                    mode=mode,
                    backend=backend,
                    available=available,
                    generated_at=report_generated_at,
                )
        else:
            # HTTP 模式：启动 StatusServer，fetch 轮询（原方案）
            try:
                from scripts.templates.live_polling import render_live_block
                from scripts.status_server import StatusServer

                # 读取轮询配置
                if live_poll_interval is None:
                    try:
                        from scripts.config import EXEC_REPORT_POLL_INTERVAL

                        live_poll_interval = EXEC_REPORT_POLL_INTERVAL
                    except Exception:
                        live_poll_interval = 5
                if live_status_port is None:
                    try:
                        from scripts.config import EXEC_REPORT_STATUS_PORT

                        live_status_port = EXEC_REPORT_STATUS_PORT
                    except Exception:
                        live_status_port = 0

                # 推断 account_state_path（未显式传入时从 audit_log_path 同目录推断）
                state_path = account_state_path
                if not state_path and audit_log_path:
                    state_path = os.path.join(os.path.dirname(audit_log_path), "account_state.json")

                # 启动状态服务（后台守护线程）
                live_server = StatusServer(
                    account_state_path=state_path or "",
                    audit_log_path=audit_log_path or "",
                    port=live_status_port,
                    max_daily_loss_ratio=max_daily_loss_ratio,
                    max_single_order_ratio=max_single_order_ratio,
                    max_order_frequency=max_order_frequency,
                )
                live_port = live_server.start()
                logger.info(f"LIVE 状态服务监听 127.0.0.1:{live_port}")

                # 生成动态状态条 + 轮询脚本（替换静态状态条）
                status_bar_html = render_live_block(
                    port=live_port,
                    poll_interval=live_poll_interval,
                    mode=mode,
                    backend=backend,
                )
            except Exception as e:
                logger.warning(f"LIVE 状态服务启动失败，降级为静态状态条: {e}")
                status_bar_html = build_status_bar_html(
                    mode=mode,
                    backend=backend,
                    available=available,
                    generated_at=report_generated_at,
                )
                live_server = None
    else:
        # PAPER 模式：静态状态条
        status_bar_html = build_status_bar_html(
            mode=mode,
            backend=backend,
            available=available,
            generated_at=report_generated_at,
        )

    # F-2：上方已把 orders_executed/orders_failed 归一为账本实计数（见本函数
    # 开头 resolve_order_counts），此处**直接复用**，使「账户概览卡片」与下方
    # 「当日委托」表/P2 统计卡三处同源——杜绝「卡片 0/2 vs 委托表 5 单 filled」
    # 的同页互斥。不再二次解析，避免两处口径再次分叉。
    effective_executed = orders_executed
    effective_failed = orders_failed

    account_dashboard_html = build_account_dashboard_html(
        account_snapshot=account_snapshot,
        orders_executed=effective_executed,
        orders_failed=effective_failed,
        trade_log=trade_log,
    )
    risk_dashboard_html = build_risk_dashboard_html(
        risk_metrics=risk_metrics,
        stop_signals=stop_signals_data,
        trade_log=trade_log,
    )

    # P1/P2 扩展图表（数据缺失时降级为占位符）
    # F3（W3）：传入 EXECUTION metadata，判空按契约字段优先（见 load_ledger 注释）
    ledger_records = load_ledger(ledger_path, execution_metadata)
    p1p2_html = ""
    nav_curve_html = ""  # F-P1-4 净值曲线（独立模块，置于 header 与账户概览之间）
    if include_p1 or include_p2:
        target_w = target_weights or {}

        if include_p1:
            # F-P1-1: 持仓明细表
            try:
                from scripts.templates.execution_charts_p1p2 import build_holdings_table_html

                p1p2_html += build_holdings_table_html(
                    account_snapshot=account_snapshot,
                    target_weights=target_w,
                    data_path=data_path,
                    trade_log=trade_log,
                )
            except Exception as e:
                logger.warning(f"F-P1-1 持仓明细生成失败: {e}")
                p1p2_html += '<div class="section"><h2>持仓明细</h2><div class="placeholder">生成失败</div></div>'

            # F-P1-4: 净值曲线（独立模块，置于 header 与账户概览之间）
            try:
                from scripts.templates.execution_charts_p1p2 import build_nav_curve_chart

                nav_html = build_nav_curve_chart(ledger_path, chart_theme=chart_theme)
                nav_curve_html = (
                    f'<div class="section"><h2>净值曲线</h2><div class="chart-container">{nav_html}</div></div>'
                )
            except Exception as e:
                logger.warning(f"F-P1-4 净值曲线生成失败: {e}")
                nav_curve_html = '<div class="section"><h2>净值曲线</h2><div class="placeholder">生成失败</div></div>'

        if include_p2:
            # F-P2-4: 当日成交分析
            try:
                from scripts.templates.execution_charts_p1p2 import build_trade_review_html

                p1p2_html += build_trade_review_html(ledger_path, trade_log)
            except Exception as e:
                logger.warning(f"F-P2-4 当日成交生成失败: {e}")
                p1p2_html += '<div class="section"><h2>当日成交</h2><div class="placeholder">生成失败</div></div>'

            # F-P2-5: 当日委托
            try:
                from scripts.templates.execution_charts_p1p2 import build_order_panel_html

                p1p2_html += build_order_panel_html(
                    trade_log=trade_log,
                    ledger_records=ledger_records,
                    orders_executed=effective_executed,
                    orders_failed=effective_failed,
                )
            except Exception as e:
                logger.warning(f"F-P2-5 当日委托生成失败: {e}")
                p1p2_html += '<div class="section"><h2>当日委托</h2><div class="placeholder">生成失败</div></div>'

    # ── 深度解读（自包含 LLM，章节永不空白；无 Key → 规则兜底）──
    # 复用 render.py 已 load 的同源数据（account_snapshot/trade_log/stop_signals），
    # 不重复读文件。deep_html 为空字符串时不渲染该章节。
    try:
        # 确保能导入同插件目录的 execution_report_llm（自包含约定）
        _exec_plugin_dir = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "..", "..", "plugins", "execution_report"
        )
        _exec_plugin_dir = os.path.abspath(_exec_plugin_dir)
        if _exec_plugin_dir not in sys.path:
            sys.path.insert(0, _exec_plugin_dir)
        from execution_report_llm import run_execution_deep_analysis

        _nav = account_snapshot.get("nav")
        _sod = account_snapshot.get("start_of_day_nav", _nav)
        _daily_pnl = (_nav - _sod) if (_nav is not None and _sod is not None) else None
        # F-2：深度解读的成交率必须与卡片/委托表同源（此前此处另取 metadata，
        # 导致同页「成交率 0.00%」与「5 单全 filled」并存）。
        # 与卡片/委托表同源（orders_executed/failed 已在本函数开头归一为账本实计数）
        _total_orders = orders_executed + orders_failed
        _fill_rate = (orders_executed / _total_orders) if _total_orders > 0 else None
        _pos_value = sum(
            float(p.get("avg_cost", 0) or 0) * float(p.get("volume", 0) or 0)
            for p in (account_snapshot.get("positions", {}) or {}).values()
        )
        _pos_ratio = (_pos_value / _nav) if (_nav and _nav > 0) else None
        # 滑点/成本占比（ledger 成交明细派生，与「当日成交」章节同源）：
        # 滑点 bps = 单笔 slippage_cost / 成交金额 * 10000，取中位数；
        # 成本占比 = (佣金 + 印花税 + 滑点) / 成交金额 * 10000（bps）。
        _slip_rates = []
        _cost_sum = 0.0
        _amount_sum = 0.0
        for _r in ledger_records:
            _price = float(_r.get("price", 0) or 0)
            _shares = int(_r.get("shares", 0) or 0)
            _order_value = _price * _shares
            if _order_value > 0:
                _slippage = float(_r.get("slippage_cost", 0) or 0)
                _slip_rates.append(_slippage / _order_value * 10000)
                _cost_sum += float(_r.get("commission", 0) or 0) + float(_r.get("stamp_tax", 0) or 0) + _slippage
                _amount_sum += _order_value
        _slippage_bps = float(statistics.median(_slip_rates)) if _slip_rates else None
        _cost_bps = (_cost_sum / _amount_sum * 10000) if _amount_sum > 0 else None
        _exec_snapshot = {
            "mode": mode,
            "backend": backend,
            "nav": _nav,
            "available_cash": account_snapshot.get("available_cash"),
            "start_of_day_nav": _sod,
            "daily_pnl": _daily_pnl,
            "orders_executed": orders_executed,
            "orders_failed": orders_failed,
            "fill_rate": _fill_rate,
            "position_ratio": _pos_ratio,
            "slippage_bps": _slippage_bps,
            "cost_bps": _cost_bps,
        }
        _pos_dev = []
        if target_w := (target_weights or {}):
            _actual_w = (
                {
                    c: (float(p.get("volume", 0) or 0) * (float(p.get("avg_cost", 0) or 0) or 0)) / _pos_value
                    for c, p in (account_snapshot.get("positions", {}) or {}).items()
                }
                if _pos_value
                else dict.fromkeys(account_snapshot.get("positions", {}) or {}, 0.0)
            )
            for c, tw in target_w.items():
                aw = _actual_w.get(c, 0.0)
                _pos_dev.append({"code": c, "target_w": tw, "actual_w": aw, "dev": aw - tw})
        deep_html = run_execution_deep_analysis(_exec_snapshot, risk_metrics, stop_signals_data, _pos_dev)
    except Exception as e:  # noqa: BLE001
        logger.warning(f"执行监控深度解读生成失败，跳过该章节: {e}")
        deep_html = ""

    html = build_execution_html(
        status_bar_html=status_bar_html,
        account_dashboard_html=account_dashboard_html,
        risk_dashboard_html=risk_dashboard_html,
        mode=mode,
        backend=backend,
        p1p2_html=p1p2_html,
        nav_curve_html=nav_curve_html,
        deep_html=deep_html,
        generated_at=report_generated_at,
    )

    # LIVE 模式：将生成的 HTML 托管到状态服务，按需阻塞主线程
    if live_server is not None:
        live_server.set_report_html(html)
        if serve_blocking:
            print(f"\n{'=' * 60}")
            print("LIVE 实时报告已就绪，请用浏览器访问:")
            print(f"  http://127.0.0.1:{live_port}/")
            print("按 Ctrl+C 退出服务")
            print(f"{'=' * 60}\n")
            live_server.serve_forever_blocking()

    return html
