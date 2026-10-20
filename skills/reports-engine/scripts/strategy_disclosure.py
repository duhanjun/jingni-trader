# ======================================================================
# strategy_disclosure.py — 报告「策略披露」标注的单一事实源
# ----------------------------------------------------------------------
# 契约来源：knowledge/engineering/research/
#           report-strategy-disclosure-design-2026-08-29.md（方案 C）
#
# 存在意义：防「报告标签与实现不一致却无人知晓」的误导复发。
#   历史事实（[实测]）：报告标题写 MA20，实际跑的是 LightGBM 多因子选股；
#   标签来自 scheduler_config.json 静态字符串，从未与执行逻辑绑定。
#   更严重者：报告站点 7 份报告的绩效来自人工重建账本而非引擎输出
#   （OPEN-2026-0828-13），数字内部自相矛盾。
#
# 为什么独立成零依赖模块（与 simulation_only_mark.py 同构）：
#   判定函数 verify_strategy_disclosure 需同时被【门禁】与【测试】调用，
#   门禁要求零新依赖（仅标准库），故不能依赖 pandas/numpy/plotly。
#   与 simulation_only_mark.py 平级，但**不复用其代码**——
#   simulation_only 是静态布尔常量（全报告一致），
#   策略披露是动态字段（每份报告的策略/数据源不同）。
#
# 注入位置（关键设计，勿改）：
#   reports-engine/engine.py::_run_plugin() 内，plugin.render() 返回后、
#   _update_report_portal() 之前，**文件级**注入（落盘后读回→注入→写回）。
#   为何必须是文件级：[实测] 9 个插件中 5 个自行 open(output_path,"w") 写盘，
#   框架只在 render 未写文件时才代写。内存注入管不到插件自写路径，
#   且 fallback 插件是复制文件（内存与磁盘不一致）。
#   _run_plugin 是全部插件报告的唯一调度收口（[实测] 7 处调用）。
#   **新增插件自动继承，无需改动本模块或注入代码。**
#
# 四层不可绕过保障：
#   G-1 唯一收口 _run_plugin（插件自写路径全覆盖，新增插件零成本）
#   G-2 测试 L1 锁定函数存在性（删即失败）
#   G-3 测试与门禁共用 verify_strategy_disclosure（无口径分叉）
#   G-4 门禁扫真实落盘产物（非内存自检）
#
# 零新依赖：仅 Python 标准库（json/re/html/os）。
# 幂等：所有注入函数重复调用结果一致。
# ======================================================================
from __future__ import annotations

import html as _html
import json
import os
import re
from typing import Any, Dict, Optional

# ── 单一事实源：元数据键名 ──────────────────────────────────────────
# 机器可读标记（HTML <head> 内的 ld+json 块标识）
META_SCRIPT_TYPE = "application/ld+json"
META_SCRIPT_ID = "strategy-disclosure"

# 结构化字段名（4 项，与 design §3.1 一致）
FIELD_LABEL = "strategy_label"
FIELD_ACTUAL = "strategy_actual"
FIELD_MATCH = "label_matches_actual"
FIELD_PROVENANCE = "data_provenance"

REQUIRED_FIELDS = (FIELD_LABEL, FIELD_ACTUAL, FIELD_MATCH, FIELD_PROVENANCE)

# 取值域（design §3.1）
#   strategy_actual : 由信号生成分支自声明，不靠上层推断
#                     —— 让「新增分支」与「声明策略」在同一处完成，物理上无法遗漏
#   "n/a"（2026-10-13，Damon 指示）：本流程**不跑策略回测**（target_stages 不含
#                     BACKTEST，如归因/技术面/基本面报告）→ 如实标注「不适用」，
#                     不再误触发「标签与实现不一致」警示装置（机器可读四字段
#                     契约仍完整，门禁枚举已同步 core/generator/primitives.py）。
STRATEGY_ACTUAL_VALUES = ("rule_ma", "factor_ml", "unknown", "n/a")
#   data_provenance : 引擎真实输出 / 人工重建账本 / 缓存产物 / 未知
PROVENANCE_VALUES = ("engine_output", "rebuilt_ledger", "cached_artifact", "unknown")

# 缺省值：**缺省即 unknown，不猜测**（design §5.1 provenance_known 铁律）
DEFAULT_LABEL = ""
DEFAULT_ACTUAL = "unknown"
DEFAULT_PROVENANCE = "unknown"

# ── 结构化 block 标识（供报告正文渲染与门禁机检） ─────────────────────
# 两个区块均用 BEGIN/END 注释包裹：使「幂等移除」是**标记区间删除**，
# 而非脆弱的正则匹配——删除时连同其插入的换行一并去掉，保证重复注入
# 字节级一致（幂等不变量，由测试 L2 锁定）。
BLOCK_BEGIN = "<!-- STRATEGY_DISCLOSURE_BEGIN -->"
BLOCK_END = "<!-- STRATEGY_DISCLOSURE_END -->"
BLOCK_CLASS = "strategy-disclosure"
META_BLOCK_BEGIN = "<!-- STRATEGY_DISCLOSURE_META_BEGIN -->"
META_BLOCK_END = "<!-- STRATEGY_DISCLOSURE_META_END -->"

# 警示文案（design §14.3 —— 按「非技术人员能看懂后果」判据撰写）
# 要求：无术语（不出现 信号/三态/分位/因子）、有后果、有归因。
WARNING_DEGRADED_HEADLINE = "本报告的策略回测结果不完整，请勿直接采信"
WARNING_DEGRADED_BODY = (
    "该策略目前只会在看多时买入，不会在行情转差时卖出。"
    "因此回测结果是「买入后一直持有到现在」的收益，"
    "不能反映策略完整表现——真实的盈亏还取决于何时卖出，"
    "而这部分当前没有跑。"
)
WARNING_DEGRADED_ISSUE = "OPEN-2026-0828-09（修复中）"

# 标签与实现不一致时的警示（B 落地前呈现，B 落地后自然消失）
WARNING_MISMATCH_HEADLINE = "报告标注的策略与实际执行的策略不一致"

# ── 门户页（索引页）专用警示文案（F-1，2026-08-31）────────────────────────
# 为何单列一套：门户页不是某一份报告，而是**一批报告的索引**。
# 沿用单报告口径的「本报告的策略与实际执行不一致」会误导读者以为
# 「这一页/这一份报告有问题」，而实际含义是**本批报告之间不一致**，
# 需打开具体报告查看详情。
# 判据（同 design §14.3）：无术语、有后果、有下一步动作、不误导归因。
WARNING_PORTAL_HEADLINE = "本批报告中，各报告标注的策略不一致"
WARNING_PORTAL_BODY = (
    "这是一个报告列表页。列表中的各份报告标注的策略并不一致，"
    "无法用单一策略代表本批结果。请打开你关心的那份报告，"
    "查看该报告自己的策略说明。"
)
WARNING_PORTAL_UNKNOWN_BODY = (
    "这是一个报告列表页。列表中至少有一份报告未标注所执行的策略，"
    "因此无法确认本批结果由何种策略产生。请打开你关心的那份报告，"
    "查看该报告自己的策略说明；若报告内也没有说明，"
    "则该报告的业绩数字暂不可采信。"
)

# ── 退化原因细分（F-1 REVISE，2026-08-31）──────────────────────────────────
# 为何需要：``disclosure_from_reports`` 原有 **4 个** 退化分支（解析失败 /
# 空清单 / 含 unknown / actual 不一致 / label 不一致）**全部**返回
# ``build_disclosure()`` —— 即同一个「actual=unknown」字典。下游
# ``_visible_block`` 只能靠 `actual == unknown` 这一个信号反推原因，
# 而一个布尔位无法编码四种原因 → 两种性质完全不同的问题渲染出**逐字相同**
# 的文案：
#     · 场景② 各报告彼此一致、仅一份缺标注  → unknown
#     · 场景③ 各报告 actual 真不一致        → unknown
# 后果：把「各报告策略互相冲突」（严重，且打开任何单份都发现不了）
# 降级呈现为「有一份没标注」（较轻，打开那一份即可）。误导 + 不可行动。
#
# 修法：新增**内部键** ``degraded_reason`` 承载原因，替代单信号反推。
# ⚠️ 为何用内部键而不是改公开契约：REQUIRED_FIELDS 是门禁与产物的
# 4 字段契约，新增第 5 个公开字段会让 ``verify_strategy_disclosure``
# 与 history 产物全部失配；而 ``_json_ld_block`` 只序列化 REQUIRED_FIELDS
# （L185 实测），故内部键**不会**流入 ld+json，门禁零影响。
FIELD_DEGRADED_REASON = "degraded_reason"

# 退化原因取值域（勿随意增删改名——文案分支按此分派）
DEGRADED_MISSING = "missing"  # 报告无标注 / 读不到 / 文件不存在
DEGRADED_INCONSISTENT = "inconsistent"  # 各报告 actual 或 label 彼此不一致
DEGRADED_EMPTY = "empty"  # 空清单（无报告可聚合）
DEGRADED_UNKNOWN_VALUE = "unknown_value"  # 存在但取值为 unknown
# 未退化（正常聚合）。⚠️ 刻意用**非空**哨兵而非空串：空串与「键缺失」同形，
# 而 `disclosure.get(...) or ""` 会把二者折叠成同一个值——实测已因此把
# 「单报告裸字典」误判为「已聚合并一致」，改走错误文案分支。
DEGRADED_NONE = "none"

DEGRADED_REASON_VALUES = (
    DEGRADED_MISSING,
    DEGRADED_INCONSISTENT,
    DEGRADED_EMPTY,
    DEGRADED_UNKNOWN_VALUE,
    DEGRADED_NONE,
)

# 「各报告标注不一致」专用文案（原 WARNING_PORTAL_BODY 只覆盖"actual 不同"，
# 覆盖不到 CEO 实测发现的第二形态：所有报告 label=rule_ma 但 actual=factor_ml
# ——每份都不 match、但彼此一致，真实语义是"标称与实现不符的批量版"，
# 不是"各报告之间不一致"。故文案改为同时覆盖两种形态。）
WARNING_PORTAL_INCONSISTENT_HEADLINE = "本批报告的策略标注不一致"
WARNING_PORTAL_INCONSISTENT_BODY = (
    "这是一个报告列表页。列表中各份报告标注的策略彼此不一致，"
    "或标注的策略与实际执行的不符，因此无法用单一策略代表本批结果。"
    "请打开你关心的那份报告，查看该报告自己的策略说明与执行记录。"
)


def build_disclosure(
    strategy_label: str = DEFAULT_LABEL,
    strategy_actual: str = DEFAULT_ACTUAL,
    data_provenance: str = DEFAULT_PROVENANCE,
) -> Dict[str, Any]:
    """构造策略披露标注字典（4 字段齐全，缺省值不猜测）。

    参数:
        strategy_label:    策略标签（来自 ctx.strategy_name / scheduler_config）
        strategy_actual:   实际执行的策略（由信号生成分支**自声明**）
        data_provenance:   绩效数据来源口径
    返回:
        含 4 个必需字段的字典。label_matches_actual 由前两者推导。
    """
    if strategy_actual not in STRATEGY_ACTUAL_VALUES:
        strategy_actual = DEFAULT_ACTUAL
    if data_provenance not in PROVENANCE_VALUES:
        data_provenance = DEFAULT_PROVENANCE
    # n/a（不适用）：流程不含策略回测，无「标签 vs 实现」可失配——按一致处理，
    # 可见警示装置不再渲染（_visible_block 判据 match=True 且非 factor_ml）。
    match = _label_matches(strategy_label, strategy_actual)
    if strategy_actual == "n/a":
        match = True
    return {
        FIELD_LABEL: strategy_label or DEFAULT_LABEL,
        FIELD_ACTUAL: strategy_actual,
        FIELD_MATCH: match,
        FIELD_PROVENANCE: data_provenance,
    }


# 标签 → 内部策略枚举的别名表。
# 与 backtest-engine 的 `STRATEGY_ALIASES` **保持同构**（B 方案落地后新增）。
# 为何需要：用户说「MA20」「均线」，实际执行的枚举是 `rule_ma`。
# 若直接做字符串相等比较，会把「用户说 MA20 且真跑了 MA20」误判为不一致
# （design §11.2 明确规定该场景 label_matches_actual 应为 true）。
# 这会让 B 落地后红色警示**永不消失**，等于 C 的收敛路径失效。
LABEL_ALIASES = {
    "rule_ma": "rule_ma",
    "ma": "rule_ma",
    "ma20": "rule_ma",
    "ma_cross": "rule_ma",
    "均线": "rule_ma",
    "均线策略": "rule_ma",
    "factor_ml": "factor_ml",
    "factor": "factor_ml",
    "多因子": "factor_ml",
    "多因子选股": "factor_ml",
}


def normalize_label(label: str) -> str:
    """把用户侧的标签写法归一为内部策略枚举（无法归一则原样小写返回）。"""
    if not label:
        return ""
    key = str(label).strip().lower()
    return LABEL_ALIASES.get(key, LABEL_ALIASES.get(str(label).strip(), key))


def _label_matches(strategy_label: str, strategy_actual: str) -> bool:
    """标签与实现是否一致（**别名归一后**比较）。

    语义（design §11.2）：只管「标签与实现是否一致」，
    **不管策略本身是否有缺陷**——后者由 strategy_health 另行表达。
    """
    if not strategy_label:
        return False  # 空标签不得判定为一致（防空字符串绕过）
    return normalize_label(strategy_label) == strategy_actual


def _json_ld_block(disclosure: Dict[str, Any]) -> str:
    """生成机器可读的 ld+json 脚本块（供 verify 解析）。

    用 META_BLOCK_BEGIN/END 注释包裹，使幂等移除可整块删除（含换行）。
    """
    payload = {k: disclosure.get(k) for k in REQUIRED_FIELDS}
    body = json.dumps(payload, ensure_ascii=False)
    return (
        f"{META_BLOCK_BEGIN}\n"
        f'<script type="{META_SCRIPT_TYPE}" id="{META_SCRIPT_ID}">\n'
        f"{body}\n"
        f"</script>\n"
        f"{META_BLOCK_END}"
    )


def should_render_visible_block(disclosure: Dict[str, Any]) -> bool:
    """是否需要渲染人类可见披露块（**一致且非降级则不渲染**）。

    Damon 2026-08-30 拍板：一致时也显示四行表格属冗余，故整块隐藏；
    仅「标签与实现不一致」或「策略本身降级（factor_ml 只买不卖）」时渲染。

    ⚠️ 耦合契约：本判据与门禁 `primitives.verify_strategy_disclosure` 的
    可见块要求**互为镜像**（有问题 → 必须有可见块；无问题 → 可无）。
    改本函数必须同步 primitives.py，否则会出现「产物正确但门禁判缺失标注」。
    """
    match = bool(disclosure.get(FIELD_MATCH))
    return (not match) or (disclosure.get(FIELD_ACTUAL) == "factor_ml")


def _visible_block(disclosure: Dict[str, Any], is_portal: bool = False) -> str:
    """生成人类可见的披露区块（design §5.1 mismatch/flagged 要求「读者看得到」）。

    仅机器可读标记不够——读者看不到等于没标。
    但**无标可提时不渲染**（一致且非降级）→ 返回空串，由调用方跳过插入。

    参数:
        disclosure: build_disclosure() 产物
        is_portal:  True = 渲染在**门户/索引页**，改用门户专用文案。
                    门户页不代表某一份报告，而是本批报告的列表；
                    沿用单报告口径会误导读者以为「这一份报告有问题」。
    """
    if not should_render_visible_block(disclosure):
        return ""
    label = _html.escape(str(disclosure.get(FIELD_LABEL) or "—"))
    actual = _html.escape(str(disclosure.get(FIELD_ACTUAL)))
    provenance = _html.escape(str(disclosure.get(FIELD_PROVENANCE)))
    match = bool(disclosure.get(FIELD_MATCH))

    prov_text = {
        "engine_output": "引擎真实输出",
        "rebuilt_ledger": "人工重建账本（非引擎输出）",
        "cached_artifact": "缓存产物（未重算）",
        "unknown": "来源未知",
    }.get(disclosure.get(FIELD_PROVENANCE), "来源未知")

    rows = [
        f"<tr><th>策略标签</th><td>{label}</td></tr>",
        f"<tr><th>实际执行</th><td>{actual}</td></tr>",
        f"<tr><th>执行状态</th><td>{'一致' if match else '⚠️ 标签与实现不一致'}</td></tr>",
        f"<tr><th>数据口径</th><td>{prov_text}</td></tr>",
    ]

    warn = ""
    if not match:
        if is_portal:
            # 门户页：问题语义是「本批各报告之间不一致」或「至少一份未标注」，
            # 而非「这一份报告标签与实现对不上」。措辞须指向"打开具体报告"。
            #
            # F-1 REVISE（2026-08-31）：原先靠 `actual == unknown` 单信号反推
            # 原因，只能分出两类，且把「各报告真冲突」误报为「有一份没标注」。
            # 现改按 degraded_reason 分派，四类原因各有对应文案。
            # 用 `in disclosure` 判键存在，不用 `.get() or ""`——后者会把
            # 「键缺失」与「值为空串」折叠（实测已踩，见 DEGRADED_NONE 注释）。
            has_reason = FIELD_DEGRADED_REASON in disclosure
            reason = disclosure.get(FIELD_DEGRADED_REASON)
            if not has_reason:
                # 裸字典（未经 disclosure_from_reports 聚合，如手工构造或
                # 单报告路径误传 is_portal=True）→ 退回旧的单信号判据。
                # 这是**兼容分支**，不属新设计；新路径一律带 reason。
                unknown_batch = str(disclosure.get(FIELD_ACTUAL)) == DEFAULT_ACTUAL
                headline = "本批报告中，至少有一份报告未标注所执行的策略" if unknown_batch else WARNING_PORTAL_HEADLINE
                body = WARNING_PORTAL_UNKNOWN_BODY if unknown_batch else WARNING_PORTAL_BODY
            elif reason in (DEGRADED_INCONSISTENT, DEGRADED_NONE):
                # DEGRADED_NONE 却 match=False → 各报告一致地"标称≠实现"
                # （CEO 实测第二形态：全部 label=rule_ma / actual=factor_ml）。
                # 语义更接近"不一致"而非"缺标注"，故用不一致文案。
                headline = WARNING_PORTAL_INCONSISTENT_HEADLINE
                body = WARNING_PORTAL_INCONSISTENT_BODY
            else:
                # DEGRADED_MISSING / EMPTY / UNKNOWN_VALUE → 缺标注类
                headline = "本批报告中，至少有一份报告未标注所执行的策略"
                body = WARNING_PORTAL_UNKNOWN_BODY
            warn = (
                f'<div class="sd-warn sd-warn-red"><strong>⚠️ {_html.escape(headline)}</strong>'
                f"<p>{_html.escape(body)}</p>"
                f"</div>"
            )
        else:
            warn = (
                f'<div class="sd-warn sd-warn-red"><strong>⚠️ {WARNING_MISMATCH_HEADLINE}</strong>'
                f"<br>标注为 <code>{label}</code>，实际执行 <code>{actual}</code>。"
                f"</div>"
            )
    # factor_ml 恒为 degraded：策略本身有缺陷（只买不卖），需单独提示
    if disclosure.get(FIELD_ACTUAL) == "factor_ml":
        warn += (
            f'<div class="sd-warn sd-warn-yellow">'
            f"<strong>⚠️ {_html.escape(WARNING_DEGRADED_HEADLINE)}</strong>"
            f"<p>{_html.escape(WARNING_DEGRADED_BODY)}</p>"
            f'<p class="sd-issue">缺陷编号：{_html.escape(WARNING_DEGRADED_ISSUE)}</p>'
            f"</div>"
        )

    return (
        f"{BLOCK_BEGIN}\n"
        f'<div class="{BLOCK_CLASS}">\n'
        f'<table class="sd-table">{"".join(rows)}</table>\n'
        f"{warn}\n"
        f"</div>\n"
        f"{BLOCK_END}"
    )


def inject_strategy_disclosure_meta(html: str, disclosure: Dict[str, Any]) -> str:
    """在 HTML 注入机器可读的 ld+json 披露标记。

    幂等：已存在同 id 标记时先移除再注入，不产生重复块。
    容错：html 为空 / 无 </head> 时，退化为追加到文档末尾（仍可机检），
    不抛错击穿渲染流程。
    """
    if not html:
        return html
    block = _json_ld_block(disclosure)
    # 幂等：整块移除（连同插入时附带的换行），保证重复注入字节级一致
    html = _remove_block(html, META_BLOCK_BEGIN, META_BLOCK_END)
    if "</head>" in html:
        return html.replace("</head>", block + "\n</head>", 1)
    return html + "\n" + block


def _remove_block(html: str, begin: str, end: str) -> str:
    """移除 [begin, end] 标记区间，连同其**前导**换行（插入时的固定形态）。

    插入约定（三处插入点统一）：一律写作 `"\\n" + block`，不追加尾随换行。
    故移除时吃掉 begin 之前的那个 "\\n"，即可字节级还原插入前的内容。
    该约定使「移除→再插入」恒等，是幂等不变量的基础（测试 L2 锁定）。
    """
    out = html
    while True:
        i = out.find(begin)
        if i < 0:
            break
        j = out.find(end, i)
        if j < 0:
            # 有头无尾（异常产物）：从 begin 起全部截断，避免留下半截块
            out = out[:i]
            break
        # 吃掉 begin 之前的换行（插入形态的前导 \n）
        if i > 0 and out[i - 1] == "\n":
            i -= 1
        out = out[:i] + out[j + len(end) :]
    return out


def inject_strategy_disclosure_html(html: str, disclosure: Dict[str, Any], is_portal: bool = False) -> str:
    """一次性完成「机器可读 + 人类可见」两处注入（**幂等且顺序稳定**）。

    为何必须合成一个函数（而非由调用方依次调两个 inject_*）：
        分别调用时，「移除 A → 插入 A → 移除 B → 插入 B」在无 </head>/<body>
        的片段式 HTML 上会**交换两块顺序**（实测：两块的相对位置在第二次
        调用时翻转），导致字节级幂等失效。
        本函数改为「先移除两块 → 再插入两块」，顺序恒定，任何形态下均幂等。

    参数:
        is_portal: 渲染在门户/索引页时传 True，可见块改用门户专用文案
                   （不影响 ld+json 机器可读层，也不影响是否渲染的判据）。
    """
    if not html:
        return html
    html = _remove_block(html, META_BLOCK_BEGIN, META_BLOCK_END)
    html = _remove_block(html, BLOCK_BEGIN, BLOCK_END)
    # 插入顺序固定：机器可读先，人类可读后（各插入点统一 "\n" + block 形态）
    html = _insert_at(html, "</head>", _json_ld_block(disclosure), before=True)
    visible = _visible_block(disclosure, is_portal=is_portal)
    # 一致且非降级时可见块为空：必须**整段跳过**而非插入空串，
    # 否则会留下孤立的 "\n" 与注释标记壳，污染产物且破坏字节级幂等。
    if visible:
        html = _insert_at(html, "<body>", visible, before=False)
    return html


def _insert_at(html: str, anchor: str, block: str, before: bool) -> str:
    """在 anchor 内侧插入 block（统一 "\\n" + block 形态）；无 anchor 则追加末尾。"""
    piece = "\n" + block
    idx = html.find(anchor)
    if idx < 0:
        return html + piece
    if before:
        return html[:idx] + piece + html[idx:]
    return html[: idx + len(anchor)] + piece + html[idx + len(anchor) :]


def inject_strategy_disclosure_visible(html: str, disclosure: Dict[str, Any], is_portal: bool = False) -> str:
    """在 HTML 注入人类可见的披露区块（design §5.1：读者看不到等于没标）。

    幂等：已存在区块时先移除再注入。
    容错：无 <body> 时追加到末尾。

    参数:
        is_portal: 门户页传 True，使用门户专用文案（见 _visible_block）。
    """
    if not html:
        return html
    # 幂等：整块移除（与 meta 同一机制）——先清旧块，再决定是否重插
    html = _remove_block(html, BLOCK_BEGIN, BLOCK_END)
    block = _visible_block(disclosure, is_portal=is_portal)
    if not block:
        return html  # 一致且非降级：不渲染，且不留下标记/换行残留
    if "<body>" in html:
        # 放在 body 开头，确保读者第一屏可见
        return html.replace("<body>", "<body>\n" + block + "\n", 1)
    return html + "\n" + block


def inject_strategy_disclosure_file(path: str, disclosure: Dict[str, Any]) -> bool:
    """**文件级**注入：落盘后读回 → 注入 → 写回（本方案的核心入口）。

    为何必须文件级（design §2.2，[实测]）：
      插件自行 open(output_path,"w") 写盘，框架只在 render 未写文件时才代写。
      内存注入管不到插件自写路径，且 fallback 插件复制文件导致内存/磁盘不一致。
      只有落盘后回写，才能保证**磁盘上的产物一定有标记**。

    幂等：重复调用结果一致（两个 inject 函数均幂等）。

    参数:
        path:       已落盘的 HTML 文件路径
        disclosure: build_disclosure() 的产物
    返回:
        True=注入成功；False=文件不存在/非 HTML/读写失败。
        失败时**不抛错**（由调用方裁定，避免击穿报告生成流程）。
    """
    if not path or not os.path.isfile(path):
        return False
    if not path.lower().endswith((".html", ".htm")):
        return False
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            text = fh.read()
    except Exception:
        return False

    updated = inject_strategy_disclosure_html(text, disclosure)
    if updated == text:
        return True  # 幂等：内容无变化视为成功
    try:
        # 原子写：先写 tmp 再 replace，避免半截文件
        tmp = path + ".sd.tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            fh.write(updated)
        os.replace(tmp, path)
        return True
    except Exception:
        try:
            if os.path.exists(tmp):
                os.remove(tmp)
        except Exception:
            pass
        return False


def inject_strategy_disclosure_json(report_data: Dict[str, Any] | None, disclosure: Dict[str, Any]) -> Dict[str, Any]:
    """在 report_data JSON 字典注入策略披露字段（供 JSON 产物形态）。

    幂等：赋值语义，重复调用结果一致。
    """
    if report_data is None:
        report_data = {}
    report_data["strategy_disclosure"] = {k: disclosure.get(k) for k in REQUIRED_FIELDS}
    return report_data


def disclosure_from_metadata(metadata: Dict[str, Any] | None, includes_backtest: bool | None = None) -> Dict[str, Any]:
    """从 BACKTEST 阶段 metadata 构造披露字典（读取分支自声明的 strategy_actual）。

    design §3.2：strategy_actual 由**信号生成分支自声明**，不靠上层推断。
    缺省即 unknown（不猜测）——门禁 provenance_known 会因此 FAIL，有意为之。

    includes_backtest（2026-10-13，Damon 指示「不跑策略回测的报告移除披露装置」）：
        None（缺省）= 沿用旧口径：只看 metadata 自声明，无 BACKTEST 段即 unknown
                      （保守——「回测流程忘声明」仍退化为 unknown 并被门禁拦下，
                      变异测试 test_mutation_backtest_branch_without_declaration
                      _yields_unknown 锁定该行为）。
        False        = 调用方**显式声明**本流程不含 BACKTEST 阶段（判据来自
                       ctx.target_stages，非 metadata 缺失猜测）→ 如实标注
                       strategy_actual="n/a"（不适用）、provenance=engine_output
                       （报告数据来自引擎产物）→ 警示装置不渲染。
        True         = 流程含回测 → 按旧口径读自声明。
    """
    meta = metadata or {}
    bt = meta.get("BACKTEST") or {}
    if not isinstance(bt, dict):
        bt = {}
    if includes_backtest is False:
        return build_disclosure(strategy_actual="n/a", data_provenance="engine_output")
    return build_disclosure(
        strategy_label=str(bt.get("strategy_label") or DEFAULT_LABEL),
        strategy_actual=str(bt.get("strategy_actual") or DEFAULT_ACTUAL),
        data_provenance=str(bt.get("data_provenance") or DEFAULT_PROVENANCE),
    )


def parse_disclosure_file(path: str) -> Dict[str, Any] | None:
    """从**已落盘**的报告产物解析披露字典（本模块内自足，不依赖门禁）。

    为何不复用 `primitives.parse_strategy_disclosure`：
      门禁层函数位于 `core/generator/`，skill 层引用它会让**产品代码依赖门禁
      目录结构**，与「门禁零依赖 + 路径解耦」的既定约束冲突（见 primitives.py
      顶部注释「不 import 该模块…路径耦合会让门禁对目录结构敏感」的对称考量）。
      故此处做**镜像解析**，由回归测试锁定与门禁口径一致。

    参数:
        path: 报告产物路径（.html/.htm 走 ld+json；.json 走 strategy_disclosure 键）
    返回:
        含 4 必需字段的 dict；解析失败/缺失/字段不全 → None
    """
    if not path or not os.path.isfile(path):
        return None
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            text = fh.read()
    except OSError:
        return None

    data = None
    if os.path.splitext(path)[1].lower() == ".json":
        try:
            obj = json.loads(text)
        except (ValueError, TypeError):
            return None
        if isinstance(obj, dict):
            cand = obj.get("strategy_disclosure")
            data = cand if isinstance(cand, dict) else None
    else:
        # ⚠️ 改本正则前必读（2026-08-31 实测）：
        #   ① 必须 `r'...'` raw —— 非 raw 且源码只写单个反斜杠时，
        #      `\s` 会被 Python 解释成别的字符，判据静默失效（形态 A）。
        #   ② `\s` **不可**替换为 `[ \t]` —— `\s` 覆盖 `\n\r\f\v`，
        #      而 ld+json 块可跨行（本文件 `_json_ld_block` 产物即含换行），
        #      换成 `[ \t]` 会造成**跨行漏报**（实测见
        #      runtime/linus3-f1/probe_s_shorthand.py）。
        #      若须改用显式字符类，须写 `[ \t\r\n\f\v]`（行为等价，已验证：
        #      4 样本全对 + 15 份真实产物分叉数 0）。
        #   ③ 拼接的 `re.escape(...)` 会引入反斜杠，但那是**运行时计算**，
        #      不存在字面量少一层转义的风险，不必为"零反斜杠"而改。
        m = re.search(
            r'<script\s+type=["\']'
            + re.escape(META_SCRIPT_TYPE)
            + r'["\']\s+id=["\']'
            + re.escape(META_SCRIPT_ID)
            + r'["\']\s*>(.*?)</script>',
            text,
            re.IGNORECASE | re.DOTALL,
        )
        if not m:
            return None
        try:
            obj = json.loads(m.group(1).strip())
        except (ValueError, TypeError):
            return None
        data = obj if isinstance(obj, dict) else None

    if not data:
        return None
    if any(f not in data for f in REQUIRED_FIELDS):
        return None  # 字段不全视为未标注，不猜测
    return {f: data.get(f) for f in REQUIRED_FIELDS}


def disclosure_from_reports(paths) -> Dict[str, Any]:
    """从**同批多份报告**聚合出门户页（索引页）应采用的披露字典。

    背景（F-1，2026-08-31）：门户 `index.html` 是 Damon 打开报告的第一入口，
    但它**从未经由 `_run_plugin`**，注入时取的是 `build_disclosure()` 无参
    缺省值（label="" / actual=unknown / provenance=unknown）→ match=False
    → 恒渲染红色告警，而同批 7 份报告实测均为 rule_ma/rule_ma/true。
    **同一批次对外披露自相矛盾**，且告警恒亮等于告警可信度清零。

    聚合规则（CEO 2026-08-31 裁定）：
      · 全部报告的 actual 相同且 != unknown，且 label 全部相同
        → 用该真值构造，match=true → 无可见块（与「一致则不显示」语义一致）
      · 否则（任一 unknown / 解析失败 / 各份不一致）
        → 退化为 unknown，仍注入 ld+json 真值并渲染可见块，
          且文案用**门户专用**表述（不误导为「这一份报告有问题」）

    幂等：纯函数，同样输入恒得同样输出。
    零新依赖：仅 os/json/re。
    """
    actuals, labels, provs = [], [], []
    for p in paths or ():
        d = parse_disclosure_file(p)
        if not d:
            # 任一份读不到标注 → 不可声称"全部一致"（缺省即 unknown 铁律）
            return _degraded(build_disclosure(), DEGRADED_MISSING)
        actuals.append(d.get(FIELD_ACTUAL))
        labels.append(d.get(FIELD_LABEL))
        provs.append(d.get(FIELD_PROVENANCE))

    if not actuals:  # 空清单（无报告）→ 不得谎称一致
        return _degraded(build_disclosure(), DEGRADED_EMPTY)

    first_actual, first_label = actuals[0], labels[0]
    # ⚠️ 分支顺序即语义，勿调换（F-1 REVISE 实测修正）：
    #   「某份未标注（unknown）」与「各份都标了但彼此冲突」是**两类问题**，
    #   但 unknown 在字符串比较上同样"不等于 first_actual"——若先判不一致，
    #   缺标注会被吞并进 inconsistent，两类问题又退回同一文案（实测已踩）。
    #   故**先判 unknown 成员**（缺标注，可行动：打开那一份补上），
    #   再判彼此冲突（真不一致，打开单份也没用，须人工核批次）。
    if any(a == DEFAULT_ACTUAL for a in actuals):
        # 任一成员未标注 → 缺标注类
        # （同时覆盖 first_actual == DEFAULT_ACTUAL 的情形）
        return _degraded(build_disclosure(), DEGRADED_UNKNOWN_VALUE)
    if any(a != first_actual for a in actuals):
        return _degraded(build_disclosure(), DEGRADED_INCONSISTENT)
    if any(l != first_label for l in labels):
        return _degraded(build_disclosure(), DEGRADED_INCONSISTENT)

    # provenance 取"最差"口径：任一 unknown 则整批 unknown，
    # 避免用多数报告的 engine_output 掩盖个别报告口径不明。
    if any(p == DEFAULT_PROVENANCE for p in provs):
        return build_disclosure(
            strategy_label=first_label,
            strategy_actual=first_actual,
            data_provenance=DEFAULT_PROVENANCE,
        )
    prov = provs[0] if len(set(provs)) == 1 else DEFAULT_PROVENANCE
    return _degraded(
        build_disclosure(
            strategy_label=first_label,
            strategy_actual=first_actual,
            data_provenance=prov,
        ),
        DEGRADED_NONE,
    )


def _degraded(disclosure: Dict[str, Any], reason: str) -> Dict[str, Any]:
    """给披露字典打上**退化原因**标记（F-1 REVISE，2026-08-31）。

    为何单独一个函数而不是在各分支内联 ``d[FIELD_DEGRADED_REASON] = ...``：
      退化分支共 6 处（含正常路径），内联写法任漏一处即静默退回
      "无原因"——而"无原因"与 DEGRADED_NONE 同形，无法被测试发现。
      收口到一处后，「未退化」也必须显式传 ``DEGRADED_NONE``，
      漏写即 KeyError，属**失败可见**而非静默降级。

    入参校验：reason 不在取值域内即视为编码错误，就地抛错——
    宁可渲染中断，也不产出原因不明的告警块（不可行动的告警等于噪声）。

    幂等：纯函数，同输入恒得同输出。
    """
    if reason not in DEGRADED_REASON_VALUES:
        raise ValueError(f"degraded_reason 取值非法: {reason!r}（合法值: {DEGRADED_REASON_VALUES!r}）")
    disclosure[FIELD_DEGRADED_REASON] = reason
    return disclosure


# ======================================================================
# 指数展开上下文披露（P1-3 方案C §6.2，2026-10-15；呼应反馈 P2-6）
# ----------------------------------------------------------------------
# 为何进本模块：与策略披露同域（报告用户可见性披露）、同形态
#   （文件级注入：落盘后读回 → 注入 → 写回，幂等）、同注入收口
#   （reports-engine/engine.py::_run_plugin）。复用 _remove_block/_insert_at
#   既有助手，不新增依赖（零依赖纪律不变）。
# 读点契约：metadata["DATA"]["index_context"]——主引擎 _merge_stage_metadata
#   把 DATA run() 返回的 metadata 合并进 stage 键下；DATA 层展开成功/失败
#   都会写入该键（失败带 reason，成功带 n_constituents/source）。
#   无该键（非指数池）→ 不注入任何块（与「无 BACKTEST 不渲染警示」同语义）。

INDEX_NOTICE_BEGIN = "<!-- jt-index-context-notice:begin -->"
INDEX_NOTICE_END = "<!-- jt-index-context-notice:end -->"


def index_context_notice_from_metadata(metadata: Any) -> str:
    """从 ctx.metadata 提取指数展开上下文 → 人类可见提示块 HTML；无上下文返回 ""。

    expanded=True  → 「股票池由指数 <code> 成分股展开：N 只（来源 X）」；
    expanded=False → 「指数 <code> 成分股展开失败：<reason>；本报告按原池
                      口径——截面仅指数本身 1 只，截面类统计意义有限」。
    展开失败场景的提示尤其重要（反馈 P2-6 验收点）：否则用户看到的是
    单资产退化报告而无人解释为什么（场景 5/6 实测：三项指标完全一致）。

    幂等：纯函数，同输入恒得同输出。
    """
    if not isinstance(metadata, dict):
        return ""
    stage_meta = metadata.get("DATA")
    if not isinstance(stage_meta, dict):
        return ""
    idx_ctx = stage_meta.get("index_context")
    if not isinstance(idx_ctx, dict) or not idx_ctx:
        return ""
    index = _html.escape(str(idx_ctx.get("index") or ""))
    if not index:
        return ""
    if idx_ctx.get("expanded"):
        n = idx_ctx.get("n_constituents")
        source = _html.escape(str(idx_ctx.get("source") or "未知来源"))
        body = f"本报告股票池由指数 <strong>{index}</strong> 成分股展开：<strong>{n}</strong> 只（来源: {source}）。"
    else:
        reason = _html.escape(str(idx_ctx.get("reason") or "原因未知"))
        body = (
            f"指数 <strong>{index}</strong> 成分股展开<strong>失败</strong>（{reason}），"
            f"本报告按原池口径（指数代码本身）继续：截面仅 1 只标的，"
            f"截面类统计（因子分层/组合优化）意义有限。"
        )
    return (
        f"{INDEX_NOTICE_BEGIN}\n"
        f'<div style="margin:12px 0;padding:8px 12px;border:1px solid #d0d7de;'
        f'border-radius:6px;background:#f6f8fa;font-size:0.92em;color:#24292f;">'
        f"📊 指数成分股说明：{body}</div>\n"
        f"{INDEX_NOTICE_END}"
    )


def inject_index_context_notice_file(path: str, metadata: Any) -> bool:
    """文件级注入指数展开提示（复用策略披露同款：落盘后读回 → 注入 → 写回，幂等）。

    注入锚点与策略披露可见块一致（``<body>`` 内侧）；无 anchor 的片段式
    HTML 由 _insert_at 追加末尾。重复调用先移除旧块再插入，结果一致。

    返回:
        True=注入成功（含幂等无变化）；False=文件不存在/非 HTML/无上下文/读写失败。
        失败时**不抛错**（与策略披露注入同语义，避免击穿报告生成流程）。
    """
    block = index_context_notice_from_metadata(metadata)
    if not block:
        return False
    if not path or not os.path.isfile(path):
        return False
    if not path.lower().endswith((".html", ".htm")):
        return False
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            text = fh.read()
    except Exception:
        return False
    text = _remove_block(text, INDEX_NOTICE_BEGIN, INDEX_NOTICE_END)
    updated = _insert_at(text, "<body>", block, before=False)
    if updated == text:
        return True
    try:
        tmp = path + ".idx.tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            fh.write(updated)
        os.replace(tmp, path)
        return True
    except Exception:
        try:
            if os.path.exists(tmp):
                os.remove(tmp)
        except Exception:
            pass
        return False


# ── 数据新鲜度提示（P0-3 · REQ-2026-1017 开发者反馈）───────────────────────────
# 反馈：非交易日 / 受限网络 / websearch 兜底缺位时，data-engine 已优雅降级
# （回退最近可得交易日数据 + data_fetch_warnings 记 no_trading_data 告警），
# 但报告 HTML 层此前零消费——用户看到的是无解释的旧数据报告。
# 本注入器把「今日无交易数据，已回退至最近交易日 X」渲染为报告顶部提示条，
# 与策略披露 / 指数展开提示同机制（_run_plugin 唯一收口、文件级、幂等、失败不阻断）。
DATA_FRESHNESS_BEGIN = "<!-- jt-data-freshness-notice:begin -->"
DATA_FRESHNESS_END = "<!-- jt-data-freshness-notice:end -->"


def _data_freshness_notice_from_metadata(metadata: Any) -> str:
    """从 ctx.metadata 提取 no_trading_data 告警 → 人类可见提示块 HTML；无则返回 ""。

    告警来源：data-engine 写入 ctx.metadata["data_fetch_warnings"] 的两种形态——
      ① 增量回退：{"kind": "no_trading_data", "stage": "incremental_fallback",
                    "message": "今日无交易数据（…），已回退至最近交易日 X",
                    "fallback_date": "X"}
      ② 全链失败：{"kind": "no_trading_data", "stage": "all_sources_failed",
                    "message": "所有数据源均不可用（…），无最近可得交易日数据可回退"}
    纯函数，幂等；metadata 非 dict / 无告警 / 无 no_trading_data → ""。

    文案安全：message/fallback_date 经 _html.escape，防上游注入 HTML。
    """
    if not isinstance(metadata, dict):
        return ""
    warnings = metadata.get("data_fetch_warnings")
    if not isinstance(warnings, list):
        return ""
    msgs: list[str] = []
    for w in warnings:
        if not isinstance(w, dict) or w.get("kind") != "no_trading_data":
            continue
        text = str(w.get("message") or "").strip()
        if not text:
            # 缺 message 时由 fallback_date 兜底拼一句（形态①的最小字段）
            fd = str(w.get("fallback_date") or "").strip()
            text = f"今日无交易数据，已回退至最近交易日 {fd}" if fd else "今日无交易数据"
        msgs.append(text)
    if not msgs:
        return ""
    items = "".join(f'<li style="margin:2px 0;">{_html.escape(m)}</li>' for m in msgs)
    return (
        f"{DATA_FRESHNESS_BEGIN}\n"
        f'<div style="margin:12px 0;padding:8px 12px;border:1px solid #f0c36d;'
        f'border-radius:6px;background:#fff8e1;font-size:0.92em;color:#7a5c00;">'
        f'⚠️ 数据时效说明：<ul style="margin:4px 0 2px 18px;padding:0;">{items}</ul>'
        f"以下指标基于上述可得数据计算，请在解读时注意数据截止时点。</div>\n"
        f"{DATA_FRESHNESS_END}"
    )


def inject_data_freshness_notice_file(path: str, metadata: Any) -> bool:
    """文件级注入数据新鲜度提示（复用指数展开提示同款：落盘后读回 → 注入 → 写回，幂等）。

    注入锚点 ``<body>`` 内侧；无 anchor 的片段式 HTML 由 _insert_at 追加末尾。
    重复调用先移除旧块再插入，结果一致。

    返回:
        True=注入成功（含幂等无变化）；False=文件不存在/非 HTML/无告警/读写失败。
        失败时**不抛错**（与既有两个注入器同语义，避免击穿报告生成流程）。
    """
    block = _data_freshness_notice_from_metadata(metadata)
    if not block:
        return False
    if not path or not os.path.isfile(path):
        return False
    if not path.lower().endswith((".html", ".htm")):
        return False
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            text = fh.read()
    except Exception:
        return False
    text = _remove_block(text, DATA_FRESHNESS_BEGIN, DATA_FRESHNESS_END)
    updated = _insert_at(text, "<body>", block, before=False)
    if updated == text:
        return True
    try:
        tmp = path + ".df.tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            fh.write(updated)
        os.replace(tmp, path)
        return True
    except Exception:
        try:
            if os.path.exists(tmp):
                os.remove(tmp)
        except Exception:
            pass
        return False
