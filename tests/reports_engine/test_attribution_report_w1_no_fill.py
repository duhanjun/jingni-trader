"""W1（P0 止血）归因报告「本轮无成交」语义测试。

覆盖两条规则（判据单一事实源：scripts/attribution_ledger_path.inspect_execution_round）：

- **N2**：EXECUTION 声明本轮成交 0 笔（W1.5 起 `degraded` **不再是前置条件**）
  → **按 skipped 契约不产出**归因报告：success=True + 零产物 + 报告级
  `metadata.skipped=True / skip_reason="NO_FILL_THIS_ROUND"` + 人读 skip_message
  （"没有数据"好过"一份看起来正常的错数据"）。
- **F1**：其余「降级 / 本轮零成交」路径仍出报告，但**必须**显式标注
  「历史账本回溯（非本轮绩效）」+ 横幅 + N 笔成交 / 起止日期。

> **W7（2026-09-01）语义变更 —— 本文件一批用例的方向随之翻转**
> （规格源：`tasks/active/REQ-2026-0831-jingni-trader-fix/w7-semantics.md`；
> 授权翻转清单：`w7-pending-assertion-flips.md`）
>
> - **S1**「本轮」从**口径**降级为**标注**：N2 判据收窄为四选一（scope=run 且
>   本轮 0 笔 / 窗口内 0 笔 / **`degraded is True`** / 未声明且窗口不可推导），
>   `skip_reason` 由 `NO_FILL_THIS_ROUND` 改为 `NO_FILL_IN_WINDOW`；
>   **账本非空 + 本轮 0 成交不再 skip**（`TestAccountScopeEndsIdleSpin`）。
> - **S2** 红色 `.jm-backfill-notice` **降级为异常专用**：仅在「口径不一致」时
>   触发，正常路径恒不出（`TestInspectExecutionRound`）。
> - **S3** 空账本（从未交易）→ skip；账本非空 → 出报告。
>
> 翻转纪律：只翻**方向**、不降强度；无删除 / `xfail` / `skip` / `skipif`；
> 每条翻转在用例 docstring 内写明**触发条款**。

设计约束：
1. **不修改任何既有用例**——既有 test_attribution_report.py 的断言全部原样保留，
   本文件只做**增量**覆盖（既有降级用例不设 ctx.metadata["EXECUTION"]，
   判据三态为 None → 不推定降级，行为不变，故不会转红）。
2. 构造助手**复用**既有用例模块（import 而非复制），避免两处漂移；
   导入失败会直接报错（不静默转绿）。
3. 断言只锁**语义**（出不出报告 / 有没有标注 / 数据照实呈现），不锁空白与配色。
"""

from __future__ import annotations

import os
import sys

import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

# 复用既有用例的构造助手（ctx / ledger / engine 加载），不触碰其任何断言
from test_attribution_report import (  # noqa: E402
    _load_reports_engine_module,
    _make_ctx,
    _make_record,
    _write_ledger,
)


def _run(monkeypatch, tmp_path, exec_meta, records):
    """按给定的 EXECUTION metadata + 账本记录跑一次归因报告。"""
    work_dir = str(tmp_path / "workspace")
    monkeypatch.setenv("QUANT_WORK_DIR", work_dir)

    exec_dir = _write_ledger(tmp_path, records) if records else str(tmp_path / "execution")
    if not records:
        os.makedirs(exec_dir, exist_ok=True)

    reports_mod = _load_reports_engine_module()
    ctx = _make_ctx()
    ctx.update_artifact("EXECUTION", exec_dir)
    if exec_meta is not None:
        ctx.metadata["EXECUTION"] = dict(exec_meta)
    return reports_mod.run(ctx)


def _two_round_trips():
    return [
        _make_record(side="buy", price=10.0, trade_date="2024-01-15", nav_after=1000000.0, position_after=100),
        _make_record(
            side="sell",
            price=11.0,
            trade_date="2024-02-15",
            stamp_tax=5.5,
            commission=5.5,
            nav_after=1000094.5,
            position_after=0,
        ),
    ]


def _load_attribution_llm():
    """按文件路径加载归因 LLM 章节模块（避免 scripts 包命名空间污染）。"""
    import importlib.util as ilu

    path = os.path.abspath(
        os.path.join(
            os.path.dirname(_HERE),
            "..",
            "skills",
            "reports-engine",
            "plugins",
            "attribution_report",
            "attribution_llm.py",
        )
    )
    spec = ilu.spec_from_file_location("w1_attribution_llm", path)
    mod = ilu.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load_attribution_analyzer():
    """按文件路径加载 AttributionAnalyzer（避免 scripts 包命名空间污染）。

    W7/R3：用于把「渲染窗口 == 声明窗口」由**构造保证**升级为**机器可验证**的
    构造保证——只比 window_fills 与 new_fills 两个计数，挡不住 analyzer 侧
    在 load() 之外**自行再过滤一遍**的那类回归。
    """
    import importlib.util as ilu

    path = os.path.abspath(
        os.path.join(
            os.path.dirname(_HERE),
            "..",
            "skills",
            "reports-engine",
            "scripts",
            "attribution_analyzer.py",
        )
    )
    spec = ilu.spec_from_file_location("w1_attribution_analyzer", path)
    mod = ilu.module_from_spec(spec)
    sys.modules["w1_attribution_analyzer"] = mod
    spec.loader.exec_module(mod)
    return mod


_NOTICE = {
    # W7/R4（2026-09-01）：F1 通道语义已由「本轮无成交」收窄为**「口径不一致」**
    # （§3.3 / 台账 OPEN-2026-0831-35），合成 notice 的 reason 随之改为
    # `render.py::_build_backfill_notice` 的真实产出口径，避免夹具继续固化旧语义。
    "reason": "口径不一致：声明 scope=run，实际窗口内 7 笔与本轮新增 2 笔不吻合",
    "n_fills": 7,
    "start_date": "2024-01-15",
    "end_date": "2024-02-15",
}


@pytest.mark.skill_reports_engine
@pytest.mark.integration
class TestN2ZeroFillSkip:
    """N2（W7 收窄后）：判据命中 → 按 skipped 契约跳过（零产物 + skipped=True + success=True）。

    W7 把判据由「本轮零成交」收窄为**四选一**（§4 表格第 2 条 / §5.5）：
        ① `scope="run"` 且本轮新增 0 笔；
        ② 窗口内成交 0 笔（含账本全空 / 读不到）；
        ③ `degraded is True`（本轮数据不可信 → 全量口径同样不可信，§4.1）；
        ④ `scope` 未声明且无法从账本推导窗口（保留三态语义）。
    本类覆盖 ②③ 两条；① 由 `scope=run` 相关用例覆盖，④ 属三态不推定路径。
    被本类拦下的路径**一律零产物**——「没数据」远好于「一份看起来正常的错数据」。
    """

    def test_degraded_zero_fill_returns_no_report(self, monkeypatch, tmp_path):
        """账本里躺着历史成交，但本轮 0 笔 → 按 skipped 契约跳过（不得把历史账本当本轮绩效）。

        W3 断言翻转（2026-08-31）：原断言 `success is False` + error 含提示。
        W3 把 skip 从**管线级失败**改回**报告级产物**语义——
        `failed_stages` 由 execute_stage 返回 False 追加，连带 FSM 转 DEGRADED
        + CLI 非零退出；把"本轮无成交"升级成管线失败会让每日 15:00 定时刷新
        天天非零退出（告警疲劳、掩盖真故障）。
        正确的跳过 = success is True 且 artifact_path == "" 且 metadata["skipped"] is True。

        W7 断言翻转（2026-09-01，**触发条款 S1**：w7-semantics.md §4 表格第 2 条
        / §5.5「N2 判据收窄」）：N2 的判据主体由「本轮」改为「**窗口**」——
        四选一即 skip（scope=run 且本轮 0 笔 / 窗口内 0 笔 / degraded=True /
        未声明且窗口不可推导）。判据既已按窗口，`skip_reason` 常量随之由
        `NO_FILL_THIS_ROUND` 改为 `NO_FILL_IN_WINDOW`，人读 `skip_message`
        的关键词同步由「本轮无成交」改为「窗口内无成交」。
        **跳过的方向与契约三件套不变**（零产物 / skipped=True / success=True
        全部保留），只换口径常量与对应文案。
        """
        result = _run(
            monkeypatch,
            tmp_path,
            {"degraded": True, "orders_executed": 0, "orders_failed": 0},
            _two_round_trips(),
        )

        # ① 阶段没失败，只是这份报告按契约跳过
        assert result["success"] is True
        assert result["error"] == ""
        # ② 零产物
        assert result["artifact_path"] == ""
        # ③ 报告级 skip 契约三件套
        _meta = result["metadata"]
        assert _meta["skipped"] is True
        # W7 翻转（S1）：判据主体「本轮」→「窗口」，常量与文案同步
        assert _meta["skip_reason"] == "NO_FILL_IN_WINDOW"
        assert "窗口内无成交记录可归因" in _meta["skip_message"]
        # 反向：旧口径常量不得再出现（防两代常量并存导致消费方分叉）
        assert "NO_FILL_THIS_ROUND" not in _meta["skip_reason"]

    def test_degraded_zero_fill_with_dirty_ledger_still_skips(self, monkeypatch, tmp_path):
        """EXECUTION 真实降级形态（degrade_reason 齐备）同样按契约跳过。

        W7 断言翻转（**触发条款 S1**：§4 表格第 2 条 / §5.5）：`skip_reason`
        由 `NO_FILL_THIS_ROUND` 改为 `NO_FILL_IN_WINDOW`（判据主体由本轮改为窗口）。
        零产物 / `skipped=True` / `success=True` 三条断言**原样保留**。
        """
        result = _run(
            monkeypatch,
            tmp_path,
            {
                "orders_executed": 0,
                "orders_failed": 0,
                "degraded": True,
                "degrade_reason": "目标权重文件（PORTFOLIO 产物）缺失，无交易可执行",
            },
            _two_round_trips(),
        )
        assert result["success"] is True
        assert result["artifact_path"] == ""
        assert result["metadata"]["skipped"] is True
        # W7 翻转（S1）：判据主体「本轮」→「窗口」
        assert result["metadata"]["skip_reason"] == "NO_FILL_IN_WINDOW"

    def test_degraded_with_fills_is_skipped_by_ac3(self, monkeypatch, tmp_path):
        """降级且**本轮有成交** → 同样按 skipped 契约跳过（AC3，§4.1）。

        W7 断言**整体翻转**（**触发条款 S1**：w7-semantics.md §4 表格第 2 条
        判据③ / §4.1 / §5.5）。

        翻转前的语义（W1）：`{degraded: True, orders: 3}` 属 F1 **残余路径**——
        N2 只拦「本轮 0 成交」，故降级但有成交时**仍出报告**，
        只是页头加红色横幅标注「历史账本回溯（非本轮绩效）」。

        翻转后的语义（W7）：`degraded=True` 意味着本轮数据来自**降级路径**，
        账本的**位置与内容都不可信**；此时出一份「账户全量」报告，等于用可能脏的
        账本向用户声称"这就是你账户的全量表现"——**这是把 P0 从「本轮」扩散到
        「全量」，比原缺陷更糟**。故判据③ 明定：`degraded is True` 即 skip，
        **与 `orders_executed` 无关**（§4.1：不可信的口径下不许出任何带数字的报告）。

        本用例因此由「F1 出报告 + 红色横幅」翻转为「AC3 按 skipped 契约跳过」，
        并成为 AC3 在 `orders_executed > 0` 这一侧的**唯一覆盖**
        （其余 degraded 用例声明的都是 0 笔，无法证明「有成交也照拦」）。
        """
        result = _run(
            monkeypatch,
            tmp_path,
            {"degraded": True, "orders_executed": 3},
            _two_round_trips(),
        )

        assert result["success"] is True, result.get("error")
        # ① 零产物：不可信口径下不出任何带数字的报告
        assert result["artifact_path"] == "", "degraded=True 仍出报告 = 把 P0 从本轮扩散到全量口径（§4.1）"
        # ② 报告级 skip 契约三件套
        _meta = result["metadata"]
        assert _meta["skipped"] is True
        assert _meta["skip_reason"] == "NO_FILL_IN_WINDOW"
        # ③ 人读文案须点明是「degraded」触发的（判据③），便于排障
        assert "degraded" in _meta["skip_message"], (
            f"skip_message 未点明 degraded 触发（判据③）: {_meta['skip_message']}"
        )
        # ④ 反向：降级路径不得产出任何 HTML —— 零产物即无 HTML 可渲染，
        #    故此处不以打开文件的动作验证（那会 FileNotFoundError 而非失守）。
        assert "orders_executed" in _meta


@pytest.mark.skill_reports_engine
@pytest.mark.integration
class TestAccountScopeEndsIdleSpin:
    """W7：账本非空 + 本轮 0 成交 → **出报告**（定时任务空转由此终结，§2.1）。

    与 `TestN2ZeroFillSkip` 互补：N2 拦的是「窗口内无成交 / 口径不可信」，
    本类锁的是「**有历史成交但本轮没新成交**」这条**必须出报告**的路径。
    """

    def test_zero_fill_without_degrade_reports_account_scope(self, monkeypatch, tmp_path):
        """账本非空 + 本轮 0 成交 + 未降级 → **出报告**（不再 skip），且必须声明口径。

        W7 断言**整体翻转**（**触发条款 S1 + S3**：w7-semantics.md §1.3 / §2.1 /
        §2.4 行为矩阵 / §4 表格第 2 条）。

        翻转前的语义（W1.5）：本轮 0 成交 → N2 拦下 → 按 skipped 契约跳过
        （零产物 + `skip_reason=NO_FILL_THIS_ROUND`）。

        翻转后的语义（W7）：
          · 「本轮」从**口径**降级为**标注**（§1.1 判定 D）——归因主体指标
            （FIFO round-trip / 胜率 / 盈亏比 / 净值曲线 / 压力期）**全部跨时间**，
            A 股 T+1 下单 run 切片几乎不可能形成 closed round-trip，
            若按「本轮」过滤，报告主体恒为空（§1.2）；
          · P0 的错误链条是「账本非空 →（**未声明**）→ 用户默认读作本轮 → 误读」，
            **断链点在"声明"不在"数据"**，全量本身正是投顾要的（§1.3）；
          · 故 `account` 口径下「账本非空 + 本轮 0 新增」必须**出报告**，
            由首屏血缘卡声明「本轮新增 0 笔 · 账户累计 N 笔」（§2.4 第 2 行）。
            这是**终结每日 15:00 定时任务空转**的核心行为变更（`OPEN-2026-0831-31`）。

        断言只增不减：出报告之外，额外锁定「口径已声明」与「无红色告警横幅」
        ——不可信/无数据的口径下仍然不许出带数字的报告（N2 保留，本类不覆盖）。
        """
        result = _run(
            monkeypatch,
            tmp_path,
            {"degraded": False, "orders_executed": 0},
            _two_round_trips(),
        )

        assert result["success"] is True, result.get("error")
        # ① 不得走 skipped 契约（空转即失守）
        assert result["metadata"].get("skipped") is not True, (
            "账本非空 + 本轮 0 成交仍被跳过 = 定时任务空转（W7 §2.1 核心行为变更未生效）"
        )
        assert result["artifact_path"] != "", "account 口径下账本非空必须出报告，不得零产物"
        assert os.path.exists(result["artifact_path"])

        with open(result["artifact_path"], encoding="utf-8") as f:
            html = f.read()

        # ② 标题必须带口径（§3.2 规则 2：口径不能只写在正文小字里）
        assert "绩效归因报告（账户全量）" in html
        # ③ 首屏血缘卡已按 Damon 2026-10-13 指示移除渲染（口径在标题、
        #    数据源指纹在 JSON metadata）——HTML 不得再出现卡片六项文案
        assert "本轮新增 0 笔" not in html, "血缘卡应已移除（2026-10-13 Damon 指示）"
        assert "数据窗口" not in html, "血缘卡应已移除（2026-10-13 Damon 指示）"
        assert "jm-lineage" not in html
        # ④ 本轮成交明细区：N=0 时出**中性**声明，不是红色告警（§2.3 硬要求 1）
        #    措辞统一为「本轮无成交」（2026-09-01 CEO 终审翻案，规格 §2.1/§2.2/
        #    §2.3/§2.4/AC5/AC8 同步订正）：本区块数据按 run_id 匹配而非按日期切分，
        #    原文「本日」在同一日二次运行场景下会产出**假话**（报告写「本日无成交」
        #    而账户当日确有成交）。故断言锁「本轮」，并反向锁「本日」不得残留。
        assert "本轮无成交" in html
        assert "本日无成交" not in html, (
            "增量区措辞回退为「本日」——该区块按 run_id 匹配（本轮），按日期表述在同一日二次运行场景下会说假话"
        )
        assert "jm-no-fill" in html
        # ⑤ **无**红色回溯横幅：正常 account 全量路径下不得出现（§3.3）
        assert "jm-backfill-notice" not in html
        assert "历史账本回溯（非本轮绩效）" not in html
        # ⑥ 历史成交仍照实呈现（不因本轮 0 成交而被静默丢弃）
        assert "Round-Trip" in html


@pytest.mark.skill_reports_engine
@pytest.mark.integration
class TestF1BackfillNotice:
    """F1：仍出报告的路径必须显式标注「历史账本回溯（非本轮绩效）」。

    W7（§3.3）：红色 `.jm-backfill-notice` **降级为异常专用**——正常路径
    （account 全量 + 血缘卡声明）下不再出现，仅在「口径不一致」时触发。
    """

    def test_legacy_callers_without_execution_metadata_unchanged(self, monkeypatch, tmp_path):
        """回归守卫：无 EXECUTION metadata 的老调用方不得被顺带改成降级/标注口径。"""
        result = _run(monkeypatch, tmp_path, None, _two_round_trips())

        assert result["success"] is True, result.get("error")
        with open(result["artifact_path"], encoding="utf-8") as f:
            html = f.read()
        assert "绩效归因报告" in html
        assert "历史账本回溯（非本轮绩效）" not in html
        assert "jm-backfill-notice" not in html


@pytest.mark.skill_reports_engine
@pytest.mark.unit
class TestInspectExecutionRound:
    """判据真值表（N2/F1 两条规则的共同输入，锁定三态语义）。"""

    @staticmethod
    def _fn():
        import importlib.util as ilu

        path = os.path.join(
            os.path.dirname(_HERE),
            "..",
            "skills",
            "reports-engine",
            "scripts",
            "attribution_ledger_path.py",
        )
        spec = ilu.spec_from_file_location("w1_attribution_ledger_path", os.path.abspath(path))
        mod = ilu.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod.inspect_execution_round

    def test_truth_table(self):
        """判据真值表。

        W7 断言翻转（**触发条款 S2**：w7-semantics.md §3.3 / §5.6 第 17 条）：
        `show_backfill_notice`（红色横幅）由「降级 / 本轮 0 成交即出」
        **降级为异常专用**——仅在「口径不一致」（声明 `run` 却渲染了不止本轮）
        时触发；正常路径（account 全量 + 血缘卡声明）下**恒为 False**。

        翻转方向：原先 3 条输入断言 `show_backfill_notice is True`，
        现全部翻转为 `False`——0 成交是**事实陈述不是错误**，
        红色会让投顾的第一反应是"系统坏了"（§2.3 硬要求 1）。

        `no_fill_this_round` 的三态真值表**保持不动**：W7 只把它从
        「决定出不出报告」收窄为「本轮新增 = 0」的**标注/run 切片判据**
        （§4 表格第 1 条），公式本身未变，三态语义（不推定）仍须锁死。
        """
        fn = self._fn()

        # 降级 + 零成交 → N2 拦（判据③）；红色横幅不再由降级触发（S2）
        r = fn({"degraded": True, "orders_executed": 0})
        assert r["no_fill_this_round"] is True and r["show_backfill_notice"] is False
        # 降级 + 有成交 → W7 起同样由 N2 拦（判据③ §4.1），不再走 F1 出报告
        r = fn({"degraded": True, "orders_executed": 3})
        assert r["no_fill_this_round"] is False and r["show_backfill_notice"] is False
        # 未降级 + 零成交 → 不再由 N2 拦（账户全量口径下照出报告，§2.4）；
        # 但「本轮新增 = 0」的**标注**判据仍为 True（收窄后只用于标注）。
        r = fn({"degraded": False, "orders_executed": 0})
        assert r["no_fill_this_round"] is True and r["show_backfill_notice"] is False
        # 正常轮次 → 两条都不触发
        r = fn({"degraded": False, "orders_executed": 5})
        assert r["no_fill_this_round"] is False and r["show_backfill_notice"] is False
        # 无 metadata（老调用方）：不推定降级、不推定零成交
        r = fn(None)
        assert r["degraded"] is None and r["orders_executed"] is None
        assert r["no_fill_this_round"] is False and r["show_backfill_notice"] is False
        # 降级但未声明成交量 → 按零成交处理（无证据即不呈现）
        r = fn({"degraded": True})
        assert r["no_fill_this_round"] is True

    def test_backfill_notice_channel_is_archived_unreachable(self, tmp_path):
        """红色横幅通道已归档：判据 `window_fills != new_fills` **结构上不可达**。

        W7（**触发条款 S2** + **丙 归档**，台账 `OPEN-2026-0831-35`）：

        §3.3 把红色 `.jm-backfill-notice` 降级为**「口径不一致」专用**。但实现里
        「口径不一致」的判据是 `show_backfill_notice = scope=="run" and
        window_fills != new_fills`，而这两个量**由同一个谓词产出**：

            window_fills = |filter_records(all, scope="run", run_id=rid)|
            new_fills    = count_new_fills(all, rid)
            # 二者都走 paper_ledger._record_field(r, "run_id", "") == rid

        即**渲染窗口 = 声明窗口**，不是"碰巧相等"，是"结构上不可能不等"。
        故该分支在当前架构下永不成立 —— 它不是"还没触发"，是"**无法触发**"。

        本用例因此**正面锁定不可达**（而不是臆造一个 True 输入）：
          ① 穷举 7 种账本形态 × 2 口径 × 4 个 run_id × 2 degraded = **112 组**，
             `show_backfill_notice` 恒为 False；
          ② 且当 `scope=="run"` 时 `window_fills == new_fills` **恒成立**
             ——这一条就是"不可达"的**证明**：判据的两项被同一谓词绑定；
          ③ 且 `window_fills == len(AttributionAnalyzer(...).records)` **恒成立**
            ——把「渲染窗口 = 声明窗口」由**构造保证**升级为**机器可验证**的
             构造保证（W7/R3）。①②只比两个**计数**，挡不住这一类回归：若有人
             让 `AttributionAnalyzer` 在 `load()` 之外**自行再过滤一遍**（例如
             额外加 `confirmed` 过滤），声明窗口与**实际渲染窗口**就会真分歧，
             而 `window_fills == new_fills` 仍然成立、横幅仍然不响，本用例也
             会继续绿 —— 属「绿得没有道理」。③正是为此而设。

        若日后有人让本用例转红（出现 True 或窗口分歧），只有三种可能：
          · 有人换了一个**不同的计数定义**去制造差异 —— 那是换口径，不是检出
            不一致，须回退（理由见台账 `OPEN-2026-0831-35`）；
          · 有人让「渲染窗口」与「声明窗口」真正可分歧了 —— 那说明③先于①响了，须先补一条
            端到端正向用例（证明横幅确实触发），再把本用例改成二值真值表；
          · 有人在 analyzer 侧加了 `filter_records` 之外的**自行过滤** —— 那是
            **真分歧**的信号，须回到 §5.3「过滤点只此一处」重判，不是把③删掉
            了事。
        """
        import json

        fn = self._fn()
        _Analyzer = _load_attribution_analyzer().AttributionAnalyzer

        def _rec(i, date, run_id=None):
            r = {
                "execution_id": "b6_%d" % i,
                "trade_date": date,
                "code": "000001.SZ",
                "side": "buy" if i % 2 else "sell",
                "shares": 1000,
                "price": 10.0,
                "created_at": date + "T10:00:00",
            }
            if run_id is not None:
                r["run_id"] = run_id
            return r

        # 7 种账本形态：覆盖「有 run_id / 老记录缺失 / 多 run 混杂 / 退化 unknown / 空」
        LEDGERS = {
            "全 R1": [_rec(1, "2024-01-15", "R1"), _rec(2, "2024-02-15", "R1")],
            "R1+老记录(无run_id)": [_rec(1, "2024-01-15", "R1"), _rec(2, "2024-02-15")],
            "R1+R2 混": [_rec(1, "2024-01-15", "R1"), _rec(2, "2024-02-15", "R2")],
            "全老记录": [_rec(1, "2024-01-15"), _rec(2, "2024-02-15")],
            "全 unknown": [_rec(1, "2024-01-15", "unknown"), _rec(2, "2024-02-15", "unknown")],
            "R1+unknown 混": [_rec(1, "2024-01-15", "R1"), _rec(2, "2024-02-15", "unknown")],
            "空账本": [],
        }

        combos = 0
        for _lname, records in LEDGERS.items():
            ledger = tmp_path / ("ledger_%s.jsonl" % abs(hash(_lname)))
            ledger.write_text(
                "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records),
                encoding="utf-8",
            )
            lp = str(ledger)
            for _scope in ("account", "run"):
                for _rid in ("", "R1", "R2", "unknown"):
                    for _degraded in (False, True):
                        r = fn(
                            {
                                "degraded": _degraded,
                                "orders_executed": 2,
                                "attribution_scope": _scope,
                                "run_id": _rid,
                            },
                            ledger_path=lp,
                        )
                        combos += 1
                        # ① 恒不报警
                        assert r["show_backfill_notice"] is False, (
                            "红色横幅被触发（口径=%s, run_id=%r, 账本=%s）——"
                            "判据应不可达，请核对是否换了计数定义（台账 OPEN-2026-0831-35）" % (_scope, _rid, _lname)
                        )
                        # ② 判据两项被同一谓词绑定 → 恒等（这就是不可达的证明）
                        if _scope == "run":
                            assert r["window_fills"] == r["new_fills"], (
                                "scope=run 下 window_fills(%s) != new_fills(%s)"
                                " —— 二者竟可分歧，说明过滤已分叉，须重新评估归档结论"
                                % (r["window_fills"], r["new_fills"])
                            )
                        # ③ 声明窗口 == **实际渲染窗口**（W7/R3）：拿真实 analyzer
                        # 跑一遍同一账本、同一直播口径，断言渲染出来的记录数就是
                        # 判据声明的窗口笔数。①②只比计数，挡不住 analyzer 在
                        # load() 之外自行再过滤一遍那类回归；③把它钉死为机器可验证。
                        _az = _Analyzer(lp, scope=_scope, run_id=_rid)
                        _az.load()
                        assert len(_az.records) == r["window_fills"], (
                            "渲染窗口(%d 笔) 与声明窗口(%s 笔) 分歧"
                            "（口径=%s, run_id=%r, 账本=%s）——"
                            "analyzer 侧出现了 filter_records 之外的自行过滤，"
                            "横幅判据对此无感，须回到 §5.3「过滤点只此一处」重判"
                            % (
                                len(_az.records),
                                r["window_fills"],
                                _scope,
                                _rid,
                                _lname,
                            )
                        )
        assert combos == 112, "穷举组合数应为 7×2×4×2=112，实得 %d" % combos


@pytest.mark.skill_reports_engine
@pytest.mark.unit
class TestF1LlmSectionScope:
    """W1/F1 补丁：LLM 深度解读章节的口径必须与页头声明一致（CEO 裁决 d）。

    为什么必须锁这一层：页头/血缘卡声明了口径，而 LLM 章节是用户最会读的部分。
    只读解读、不看声明的用户若读到「本期交易整体盈利…」，得到的印象是**本轮绩效**
    ——报告自相矛盾，比不标注更危险。

    ⚠️ W7（丙 归档，台账 `OPEN-2026-0831-35`）：驱动本类端到端用例的
    F1 通道（`backfill_notice`）**按当前架构不可达**，故端到端侧改由
    `test_report_llm_section_declares_scope_via_lineage_card` 锁定
    「可达路径下不得出现历史回溯口径」。本类保留的三个**单元**用例仍以
    **合成 notice** 直接覆盖 `_backfill_scope_lines` / `build_fallback_attribution`
    的口径文案——函数非死代码，不可达的只是端到端触发路径。
    """

    # 反向判据：这些是把历史数据**正向断言**为本轮绩效的措辞。
    # 注意不能用 "本轮绩效" 直接做反向断言——约束文本本身就要写「非本轮绩效」，
    # 那会把禁令也算成违规（假阳性）。故只锁"断言式"表述。
    _FORBIDDEN_ASSERTIONS = (
        "本轮绩效为",
        "本轮绩效:",
        "本轮绩效：",
        "本轮交易绩效",
        "本轮业绩表现",
        "本期交易",
    )

    def test_llm_prompt_carries_backfill_scope(self):
        """有 notice → system/user prompt 均声明**口径不一致**；数据照实带入。

        W7/R4（2026-09-01，CEO 授权翻转；与实现侧 `attribution_llm.py` 的文案改动
        **同批合入**，不留红窗）：本用例锁的正是旧文案「本轮无成交 —— 以下为历史
        账本回溯，非本轮绩效」，故实现一改它**必然转红** —— 这正是取证型断言应有的
        表现。翻转方向：由「历史账本回溯 / 非本轮绩效」改为「口径不一致 / 窗口内
        全部成交」。**强度不降**：正向声明 + 数据照实带入 + 反向禁用断言式表述，
        并**新增**反向②——禁止残留旧语义措辞（它们在新语义下是**假话**：本通道
        触发时本轮必有成交，写「本轮无成交」即与事实相反）。
        """
        mod = _load_attribution_llm()
        p = mod.build_attribution_llm_prompt({}, None, {}, {}, backfill_notice=_NOTICE)
        sys_p, usr_p = p["system_prompt"], p["user_prompt"]

        # 正向①：两条 prompt 都必须声明口径（system 侧为最高优先级约束）
        assert "口径不一致" in sys_p
        assert "口径不一致" in usr_p
        # 正向②：口径按「窗口内全部成交」表述，且明示不代表纯本轮绩效
        assert "窗口内全部成交" in sys_p
        assert "不代表纯本轮绩效" in sys_p
        # 数据照实带入（不猜值）：7 笔 + 账本实际区间
        assert "共 7 笔成交" in usr_p
        assert "2024-01-15 ~ 2024-02-15" in usr_p
        # 反向①：不得把窗口数据**断言**为本轮绩效（原有禁用清单，一字未动）
        for bad in self._FORBIDDEN_ASSERTIONS:
            assert bad not in sys_p, f"LLM system prompt 把历史数据称作本轮绩效: {bad!r}"
            assert bad not in usr_p, f"LLM user prompt 把历史数据称作本轮绩效: {bad!r}"
        # 反向②：不得残留已废弃的旧语义措辞
        for stale in ("本轮无成交", "历史账本回溯", "非本轮绩效"):
            assert stale not in sys_p, f"LLM system prompt 残留已废弃的旧口径措辞: {stale!r}"
            assert stale not in usr_p, f"LLM user prompt 残留已废弃的旧口径措辞: {stale!r}"

    def test_llm_prompt_without_notice_unchanged(self):
        """回归守卫：正常轮次不得被顺带加上回溯口径（防一刀切）。"""
        mod = _load_attribution_llm()
        p = mod.build_attribution_llm_prompt({}, None, {}, {})
        assert "历史账本回溯" not in p["system_prompt"]
        assert "历史账本回溯" not in p["user_prompt"]

    def test_fallback_analysis_reframes_period(self):
        """LLM 不可用时走规则兜底——兜底文案同样不得用「本期交易」口吻。

        W7/R4（2026-09-01，CEO 授权翻转，与实现侧 `BACKFILL_SCOPE_PREFIX` 及
        `period` 的改动**同批合入**）：前缀由「【历史账本回溯 · 非本轮绩效】」
        改为「【口径不一致 · 勿按声明口径解读】」，时间指涉由「历史账本区间」
        改为「窗口内成交」。**强度不降**：前缀断言 + 禁用「本期交易」+
        风险评估带口径 + 正常轮次反向对照，并**新增**旧措辞残留的反向断言。
        """
        mod = _load_attribution_llm()
        prompt = {"user_prompt": "胜率: 55.0%\n总净盈亏: 1,234.00\n盈亏比: 1.80\n成本占比: 12.00 bps"}

        resp = mod.build_fallback_attribution(prompt, backfill_notice=_NOTICE)
        assert resp["overall_summary"].startswith("【口径不一致 · 勿按声明口径解读】")
        assert "本期交易" not in resp["overall_summary"], "兜底解读仍用「本期交易」口吻"
        assert "窗口内成交" in resp["overall_summary"]
        assert "口径不一致" in resp["risk_assessment"]
        # 反向：不得残留已废弃的旧语义措辞（新语义下它们是假话）
        assert "历史账本回溯" not in resp["overall_summary"]
        assert "本轮无成交" not in resp["risk_assessment"]

        # 反向：正常轮次保持原措辞
        base = mod.build_fallback_attribution(prompt)
        assert "本期交易" in base["overall_summary"]
        assert "口径不一致" not in base["overall_summary"]

    def test_report_llm_section_declares_scope_via_lineage_card(self, monkeypatch, tmp_path):
        """端到端：深度解读区块的口径必须与报告声明一致——W7 下**不得**出现「历史账本回溯」。

        W7 断言**整体翻转**（**触发条款 S2 + 丙 归档**：w7-semantics.md §3.3 /
        §5.6 第 17 条；归档与缺口登记见台账 `OPEN-2026-0831-35`）。

        翻转前的语义（W1/W1.5）：原用 `{degraded: False, orders_executed: 0}`、
        后改用 `{degraded: True, orders_executed: 3}` 触发 F1 的残余路径，断言
        「深度解读区块内带『历史账本回溯』口径标记」。

        翻转后的语义（W7）：
          · 报告口径改由**首屏血缘卡**声明（§3.1 / §3.2 规则 2），LLM 章节不再
            承担口径声明职责；
          · 原本驱动该标记的 `backfill_notice` 收窄为**「口径不一致」专用**
            （§3.3），而该判据在当前架构下**不可达**——`window_fills`
            （`filter_records(scope="run", run_id=...)`）与 `new_fills`
            （`count_new_fills`）共用同一个「run_id 相等」谓词，二者**结构上恒等**，
            `window_fills != new_fills` 永不成立（穷举 7 种账本形态 × 2 口径 ×
            4 个 run_id 共 56 组输入，`show_backfill_notice` 无一为真）。

        故本用例翻转为**锁定「不可达」这一事实**：
          ① 在所有**可达**路径下，深度解读区块都**不得**出现「历史账本回溯」
             ——若它冒出来，说明有人把 F1 通道重新接回了正常路径，
             或红色横幅被错误触发（与 §2.3「0 成交是事实不是错误」冲突）；
          ② 口径声明的责任已由血缘卡承担，故报告必须**真的声明了口径**
             （否则是"既不标注也不回溯"的静默失守）。

        ⚠️ 由 `test_backfill_notice_channel_is_archived_unreachable`
        正面锁定该通道按设计不可达，两条合起来才是完整覆盖。
        """
        monkeypatch.delenv("QUANT_LLM_API_KEY", raising=False)

        # ── 可达路径 ①：未声明 metadata 的老调用方（默认 account 全量）──
        legacy = _run(monkeypatch, tmp_path, None, _two_round_trips())
        assert legacy["success"] is True, legacy.get("error")
        with open(legacy["artifact_path"], encoding="utf-8") as f:
            legacy_html = f.read()
        assert '<div class="llm-analysis-body">' in legacy_html, "报告缺少 LLM 深度解读区块"
        legacy_body = legacy_html.split('<div class="llm-analysis-body">', 1)[1]
        assert "历史账本回溯" not in legacy_body
        # 口径由标题承担（2026-10-13 Damon 指示移除血缘卡渲染）：标题必须声明口径
        assert "绩效归因报告（账户全量）" in legacy_html, "标题未声明口径（声明责任落空）"
        assert "账户全量累计" not in legacy_html, "血缘卡应已移除（2026-10-13 Damon 指示）"

        # ── 可达路径 ②：显式声明 scope=account + run_id（定时任务形态）──
        scoped = _run(
            monkeypatch,
            tmp_path,
            {"degraded": False, "attribution_scope": "account", "run_id": "scheduler_20260301_150000"},
            _two_round_trips(),
        )
        assert scoped["success"] is True, scoped.get("error")
        with open(scoped["artifact_path"], encoding="utf-8") as f:
            scoped_html = f.read()
        assert '<div class="llm-analysis-body">' in scoped_html, "报告缺少 LLM 深度解读区块"
        scoped_body = scoped_html.split('<div class="llm-analysis-body">', 1)[1]
        assert "历史账本回溯" not in scoped_body
        assert "绩效归因报告（账户全量）" in scoped_html, "标题必须声明口径（血缘卡已移除）"
        assert "账户全量累计" not in scoped_html, "血缘卡应已移除（2026-10-13 Damon 指示）"

        # ── 可达路径 ③：声明 scope=run 且本轮确有成交（本轮切片）──
        sliced = _run(
            monkeypatch,
            tmp_path,
            {"degraded": False, "attribution_scope": "run", "run_id": "R7"},
            [
                dict(
                    _make_record(
                        side="buy", price=10.0, trade_date="2024-01-15", nav_after=1000000.0, position_after=100
                    ),
                    run_id="R7",
                ),
                dict(
                    _make_record(
                        side="sell",
                        price=11.0,
                        trade_date="2024-02-15",
                        stamp_tax=5.5,
                        commission=5.5,
                        nav_after=1000094.5,
                        position_after=0,
                    ),
                    run_id="R7",
                ),
            ],
        )
        assert sliced["success"] is True, sliced.get("error")
        with open(sliced["artifact_path"], encoding="utf-8") as f:
            sliced_html = f.read()
        assert '<div class="llm-analysis-body">' in sliced_html, "报告缺少 LLM 深度解读区块"
        sliced_body = sliced_html.split('<div class="llm-analysis-body">', 1)[1]
        assert "历史账本回溯" not in sliced_body, (
            "本轮切片报告的深度解读不应出现「历史账本回溯」（F1 通道仅限口径不一致）"
        )
        # 本轮切片也必须显式声明口径
        assert "本轮切片" in sliced_html, "本轮切片报告未在血缘卡声明口径"

        # ── 反向：红色横幅在以上任何可达路径下都不得出现（§3.3 异常专用）──
        for html in (legacy_html, scoped_html, sliced_html):
            assert "jm-backfill-notice" not in html, "正常路径出现红色告警横幅（§2.3 硬要求 1）"


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
