"""MasterEngine.parse_intent 意图解析测试。

来源：合并原 test_jingni_datafeed_integration.py::TestParseIntentGate（7 用例）
与原 test_system_smoke.py::TestParseIntentKeywords（11 用例），共 18 用例。

覆盖：
- factor_source gate 三态（local/auto/jingni）
- 关键词识别（中文/英文/混合/边界）
- stock_pool 与 date_range 解析
"""

from __future__ import annotations

import os

import pytest

# ⚠️ 模块级 pytestmark 已撤销（OPEN-2026-1008-17）：
#   本文件曾整体挂 `pytestmark = [heavy, requires_sklearn]`，理由是
#   「导入主调度器 engine（cvxpy/pypfopt 原生扩展）」。实测该理由不成立——
#     · `import engine` 结束后 sys.modules 内 sklearn/cvxpy/pypfopt/lightgbm/
#       polars/scipy **一个都没有**（实测读数：[]）；
#     · engine.py 内 `grep -n "import sklearn|import cvxpy|import pypfopt"` 命中 0；
#     · 本文件不调用 run_pipeline，无原生线程竞态面（OPEN-2026-0814-13 的
#       竞态来自「同进程多次 run_pipeline 遗留后台原生线程」，本文件不触及）。
#   后果：整文件被默认 addopts（`-m "not heavy and not requires_sklearn"`）整体
#   deselect，09 单因子路由回归钉（TestFactorIntentRouting）从未进默认阻断门禁。
#
#   现按用例打标：**本文件 0 条用例需要 heavy/requires_sklearn**，故不整体挂标、
#   也不逐条挂标。若将来某条用例改为真实调用 run_pipeline 或引入 sklearn，
#   须**仅对那一条**补 `@pytest.mark.heavy`（或 requires_sklearn），不得恢复模块级标记——
#   模块级标记会让新增的路由钉再次静默退出门禁。


# ============================================================================
# Part 1: factor_source gate 三态逻辑（原 TestParseIntentGate）
# ============================================================================


class TestParseIntentGate:
    """验证 MasterEngine.parse_intent 正确设置 ctx.metadata['factor_source']。"""

    def test_local_when_env_not_configured(self, monkeypatch):
        """未配置 JINGNI_URL/TOKEN → factor_source='local'"""
        monkeypatch.delenv("JINGNI_URL", raising=False)
        monkeypatch.delenv("JINGNI_TOKEN", raising=False)

        import engine

        master = engine.MasterEngine()
        ctx = master.parse_intent("用近3年 momentum 因子做回测")

        assert ctx.metadata["factor_source"] == "local"

    def test_auto_when_configured_but_not_requested(self, monkeypatch):
        """配置了凭证但用户没明确要求因子库 → factor_source='auto'"""
        monkeypatch.setenv("JINGNI_URL", "https://jingni.example.com")
        monkeypatch.setenv("JINGNI_TOKEN", "gsa_test_token")

        import engine

        master = engine.MasterEngine()
        ctx = master.parse_intent("用近3年因子做回测")

        assert ctx.metadata["factor_source"] == "auto"
        assert "FACTOR" in ctx.target_stages

    def test_jingni_when_explicitly_requested_chinese(self, monkeypatch):
        """配置了凭证 + 用户明确要求从因子库取数（中文）→ factor_source='jingni'"""
        monkeypatch.setenv("JINGNI_URL", "https://jingni.example.com")
        monkeypatch.setenv("JINGNI_TOKEN", "gsa_test_token")

        import engine

        master = engine.MasterEngine()
        ctx = master.parse_intent("用近3年因子做回测，从惊泥因子库取数")

        assert ctx.metadata["factor_source"] == "jingni"

    def test_jingni_when_explicitly_requested_english(self, monkeypatch):
        """配置了凭证 + 英文关键字 jingni → factor_source='jingni'"""
        monkeypatch.setenv("JINGNI_URL", "https://jingni.example.com")
        monkeypatch.setenv("JINGNI_TOKEN", "gsa_test_token")

        import engine

        master = engine.MasterEngine()
        ctx = master.parse_intent("use jingni factor store for backtest")

        assert ctx.metadata["factor_source"] == "jingni"

    def test_jingni_when_factor_store_keyword(self, monkeypatch):
        """factor_store 关键字也能触发"""
        monkeypatch.setenv("JINGNI_URL", "https://jingni.example.com")
        monkeypatch.setenv("JINGNI_TOKEN", "gsa_test_token")

        import engine

        master = engine.MasterEngine()
        ctx = master.parse_intent("从 factor-store 取因子做回测")

        assert ctx.metadata["factor_source"] == "jingni"

    def test_auto_when_only_url_configured(self, monkeypatch):
        """只配了 JINGNI_URL 但没配 TOKEN → 视为未配置，factor_source='local'"""
        monkeypatch.setenv("JINGNI_URL", "https://jingni.example.com")
        monkeypatch.delenv("JINGNI_TOKEN", raising=False)

        import engine

        master = engine.MasterEngine()
        ctx = master.parse_intent("用近3年因子做回测")

        assert ctx.metadata["factor_source"] == "local"


# ============================================================================
# Part 2: parse_intent 关键词识别（原 TestParseIntentKeywords）
# ============================================================================


class TestParseIntentKeywords:
    """验证 parse_intent 对不同关键词的识别能力。"""

    def _make_engine(self):
        import engine

        return engine.MasterEngine()

    def test_full_pipeline_keywords(self):
        """一句话包含全流程关键词 → 7 个阶段全识别（按 STAGE_ORDER 排序）"""
        ctx = self._make_engine().parse_intent(
            "获取近3年A股数据 做因子分析 训练模型 回测验证 组合优化 实盘执行 生成绩效报告"
        )
        assert ctx.target_stages == ["DATA", "FACTOR", "MODEL", "BACKTEST", "PORTFOLIO", "EXECUTION", "REPORT"]

    def test_english_keywords(self):
        """英文关键词也应识别"""
        ctx = self._make_engine().parse_intent("run backtest with factor data")
        # 包含 factor + backtest + data (含 data 关键字)
        assert "FACTOR" in ctx.target_stages
        assert "BACKTEST" in ctx.target_stages
        assert "DATA" in ctx.target_stages  # 'data' 命中

    def test_model_keyword_lightgbm(self):
        """lightgbm 关键词识别为 MODEL"""
        ctx = self._make_engine().parse_intent("用 lightgbm 训练模型")
        assert "MODEL" in ctx.target_stages
        assert "DATA" in ctx.target_stages  # 自动补 DATA

    def test_execution_keyword(self):
        """实盘下单关键词识别为 EXECUTION"""
        ctx = self._make_engine().parse_intent("实盘下单 买入 100 股")
        assert "EXECUTION" in ctx.target_stages

    def test_portfolio_keyword(self):
        """组合优化关键词识别为 PORTFOLIO"""
        ctx = self._make_engine().parse_intent("做组合优化和风控")
        assert "PORTFOLIO" in ctx.target_stages

    def test_no_keyword_fallback(self):
        """无任何已知关键词 → 默认走分析路径 DATA→FACTOR→REPORT

        新单一工作流模型：默认不构建策略，仅做分析。用户明确要求回测/策略/实盘
        等动作时才升级到完整 7 阶段管线。
        """
        ctx = self._make_engine().parse_intent("今天天气真好")
        assert ctx.target_stages == ["DATA", "FACTOR", "REPORT"]
        assert ctx.metadata["strategy_required"] is False

    def test_stock_pool_csi300(self):
        """'沪深300' → stock_pool 含 000300.SH"""
        ctx = self._make_engine().parse_intent("用沪深300回测")
        assert ctx.stock_pool == ["000300.SH"]

    def test_stock_pool_csi500(self):
        """'中证500' → stock_pool 含 000905.SH"""
        ctx = self._make_engine().parse_intent("用中证500回测")
        assert ctx.stock_pool == ["000905.SH"]

    def test_stock_pool_full_market(self):
        """'全A' → stock_pool 为空"""
        ctx = self._make_engine().parse_intent("全A回测")
        assert ctx.stock_pool == []

    def test_date_range_3y(self):
        """'近3年' → 时间范围为从今天起往前3年"""
        from datetime import date as _date

        ctx = self._make_engine().parse_intent("近3年回测")
        today = _date.today()
        expected_start = today.replace(year=today.year - 3).strftime("%Y-%m-%d")
        assert ctx.start_date == expected_start
        assert ctx.end_date == today.strftime("%Y-%m-%d")

    def test_date_range_5y(self):
        """'近5年' → 时间范围为从今天起往前5年"""
        from datetime import date as _date

        ctx = self._make_engine().parse_intent("近5年回测")
        today = _date.today()
        expected_start = today.replace(year=today.year - 5).strftime("%Y-%m-%d")
        assert ctx.start_date == expected_start
        assert ctx.end_date == today.strftime("%Y-%m-%d")

    def test_date_range_default_5y(self):
        """未指定时间 → 默认取最近5年"""
        from datetime import date as _date

        ctx = self._make_engine().parse_intent("回测")
        today = _date.today()
        expected_start = today.replace(year=today.year - 5).strftime("%Y-%m-%d")
        assert ctx.start_date == expected_start
        assert ctx.end_date == today.strftime("%Y-%m-%d")


# ============================================================================
# Part 3: 数据源优先级意图解析（方案 D）
# ============================================================================


class TestParseDataSourcesIntent:
    """验证 MasterEngine._parse_data_sources_intent 与 parse_intent 的数据源优先级解析。

    REQ-2026-08-14 实施（Damon 最终拍板）契约：
    - 用户明确指定数据源 → ctx.data_sources 非空（首选源按出现顺序排前），覆盖环境变量 DATA_BACKENDS
    - 9 旧源名称直接映射到自身（按需调用，用户显式指定时启用）；neodata 已移除，公开源映射为 westock 公网源
    - 用户只指定部分源 → 自动追加默认免费降级链兜底：local → westock → baostock → akshare → websearch
    - 未指定数据源 → ctx.data_sources 保持 None，由 data-engine 走环境变量 → 默认值
    """

    def _make_engine(self):
        import engine

        return engine.MasterEngine()

    def test_single_source_wind(self):
        """'用 wind 取数据' → 意图识别 wind 置顶，追加默认免费链兜底"""
        ctx = self._make_engine().parse_intent("用 wind 取数据")
        assert ctx.data_sources is not None
        assert ctx.data_sources[0] == "wind"
        assert ctx.data_sources == ["wind", "local", "westock", "baostock", "akshare", "websearch"]

    def test_single_source_ifind(self):
        """'优先用 ifind' → ifind 置顶，追加默认免费链"""
        ctx = self._make_engine().parse_intent("优先用 ifind")
        assert ctx.data_sources is not None
        assert ctx.data_sources[0] == "ifind"

    def test_chinese_name_wind(self):
        """'用万得取数据' → 万得 → wind"""
        ctx = self._make_engine().parse_intent("用万得取数据")
        assert ctx.data_sources is not None
        assert ctx.data_sources[0] == "wind"

    def test_chinese_name_ifind(self):
        """'用同花顺取数据' → 同花顺 → ifind"""
        ctx = self._make_engine().parse_intent("用同花顺取数据")
        assert ctx.data_sources is not None
        assert ctx.data_sources[0] == "ifind"

    def test_multiple_sources_in_order(self):
        """'优先用 ifind，失败用 tushare' → ifind/tushare 按序置顶，追加默认免费链（去重）"""
        ctx = self._make_engine().parse_intent("优先用 ifind，失败用 tushare")
        assert ctx.data_sources is not None
        assert ctx.data_sources[:2] == ["ifind", "tushare"]
        assert ctx.data_sources.count("ifind") == 1
        assert ctx.data_sources.count("tushare") == 1

    def test_multiple_sources_no_dup(self):
        """'用 baostock 和 akshare' → 去重后按序置顶，追加默认免费链"""
        ctx = self._make_engine().parse_intent("用 baostock 和 akshare")
        assert ctx.data_sources is not None
        assert ctx.data_sources[:2] == ["baostock", "akshare"]
        assert ctx.data_sources.count("baostock") == 1

    def test_no_verb_no_match(self):
        """'今天天气真好' → 无动作动词 → None"""
        ctx = self._make_engine().parse_intent("今天天气真好")
        assert ctx.data_sources is None

    def test_verb_but_no_source_name(self):
        """'用 momentum 因子做回测' → 有'用'但无数据源名 → None"""
        ctx = self._make_engine().parse_intent("用 momentum 因子做回测")
        assert ctx.data_sources is None

    def test_source_name_but_no_verb(self):
        """'wind 数据源说明' → 有数据源名但无动作动词 → None"""
        ctx = self._make_engine().parse_intent("wind 数据源说明")
        assert ctx.data_sources is None

    def test_default_chain_unchanged_when_no_intent(self):
        """未指定数据源 → ctx.data_sources 保持 None（由 data-engine 走环境变量/默认值）"""
        ctx = self._make_engine().parse_intent("用近3年因子做回测")
        assert ctx.data_sources is None

    def test_english_verb_use(self):
        """'use wind for data' → 英文动词 use 也能触发，wind 置顶"""
        ctx = self._make_engine().parse_intent("use wind for data")
        assert ctx.data_sources is not None
        assert ctx.data_sources[0] == "wind"

    def test_switch_verb(self):
        """'切换到 baostock' → 切换动词触发，baostock 置顶"""
        ctx = self._make_engine().parse_intent("切换到 baostock")
        assert ctx.data_sources is not None
        assert ctx.data_sources[0] == "baostock"

    def test_tushare_opt_in_explicit(self):
        """'用 tushare 取数据' → 意图识别 tushare 置顶（按需调用源，已注册可用）"""
        ctx = self._make_engine().parse_intent("用 tushare 取数据")
        assert ctx.data_sources is not None
        assert ctx.data_sources[0] == "tushare"

    def test_default_chain_is_free_five(self, monkeypatch):
        """未指定数据源时 ctx.data_sources 为 None；data-engine 默认链 = local,westock,baostock,akshare,websearch

        环境隔离（OPEN-2026-1008-17）：scripts.config 在**导入时**读环境变量，
        `DATA_BACKEND=xxx`（且 DATA_BACKENDS 未设）会把默认 5 源链覆盖成单源
        （data-engine/config.py L115-122 的兼容分支）。宿主环境若残留该变量，
        本条在未隔离时必红。此前本文件被模块级 heavy 标记挡在默认集外，
        该环境敏感性从未暴露；收窄标记后它进入默认集，故用 monkeypatch.delenv
        显式清除（monkeypatch 在用例结束后自动还原，不污染同进程后续用例）。
        """
        for var in ("DATA_BACKEND", "DATA_BACKENDS"):
            monkeypatch.delenv(var, raising=False)
        ctx = self._make_engine().parse_intent("用近3年因子做回测")
        assert ctx.data_sources is None
        # 验证 data-engine 的默认链确实为免费链 5 源（local 置顶）
        import sys
        import importlib.util as ilu

        saved_scripts = {k: v for k, v in sys.modules.items() if k == "scripts" or k.startswith("scripts.")}
        for k in list(sys.modules.keys()):
            if k == "scripts" or k.startswith("scripts."):
                sys.modules.pop(k, None)
        scripts_dir = os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
            "skills",
            "data-engine",
            "scripts",
        )
        init_py = os.path.join(scripts_dir, "__init__.py")
        try:
            spec = ilu.spec_from_file_location("scripts", init_py, submodule_search_locations=[scripts_dir])
            pkg = ilu.module_from_spec(spec)
            sys.modules["scripts"] = pkg
            spec.loader.exec_module(pkg)
            from scripts.config import DEFAULT_DATA_SOURCES, PAID_OR_SPECIAL_BACKENDS

            assert "tushare" not in DEFAULT_DATA_SOURCES, "tushare 不应在默认免费链里（属按需调用）"
            assert DEFAULT_DATA_SOURCES == ["local", "westock", "baostock", "akshare", "websearch"], (
                "默认链应为免费链 5 源（local 置顶）"
            )
            assert PAID_OR_SPECIAL_BACKENDS == ["tushare", "xtquant", "gm", "tdxquant", "wind", "ifind"], (
                "按需调用组 6 源（tushare 已移入）"
            )
        finally:
            for k in list(sys.modules.keys()):
                if k == "scripts" or k.startswith("scripts."):
                    sys.modules.pop(k, None)
            for k, v in saved_scripts.items():
                if k in sys.modules:
                    sys.modules[k] = v

    def test_does_not_break_target_stages(self):
        """数据源意图解析不影响 target_stages 的正常解析"""
        ctx = self._make_engine().parse_intent("用 wind 取数据做近3年回测")
        assert ctx.data_sources is not None
        assert ctx.data_sources[0] == "wind"
        assert "DATA" in ctx.target_stages
        assert "BACKTEST" in ctx.target_stages


class TestStrategyRequiredRouting:
    """验证单一工作流模型：根据 strategy_required 标志选择执行深度。

    契约：
    - strategy_required=False（默认）→ DATA → FACTOR → REPORT，仅出分析报告
    - strategy_required=True（用户明确要求）→ 完整 7 阶段管线，含策略回测绩效报告
    - 因子/分析/技术面/基本面等关键词不触发 strategy_required
    - 回测/策略/模型/组合/实盘/选股/风控/下单等动作关键词触发 strategy_required
    """

    def _make_engine(self):
        import engine

        return engine.MasterEngine()

    def test_default_analysis_path(self):
        """无任何关键词 → 默认分析路径"""
        ctx = self._make_engine().parse_intent("看看比亚迪")
        assert ctx.metadata["strategy_required"] is False
        assert ctx.target_stages == ["DATA", "FACTOR", "REPORT"]

    def test_analysis_keywords_not_trigger_strategy(self):
        """分析类关键词（技术面/基本面/K线/估值等）不触发策略路径"""
        for text in [
            "分析比亚迪技术面",
            "看看这只股的估值",
            "比亚迪怎么样",
            "诊股 002594",
            "查看MACD和KDJ",
        ]:
            ctx = self._make_engine().parse_intent(text)
            assert ctx.metadata["strategy_required"] is False, f"'{text}' 不应触发策略路径"
            assert ctx.target_stages == ["DATA", "FACTOR", "REPORT"]

    def test_factor_keyword_not_trigger_strategy(self):
        """'因子' 关键词本身不触发策略路径（因子计算是两条路径共用前置步骤）"""
        ctx = self._make_engine().parse_intent("计算比亚迪的因子")
        assert ctx.metadata["strategy_required"] is False
        assert ctx.target_stages == ["DATA", "FACTOR", "REPORT"]

    def test_alpha_ic_not_trigger_strategy(self):
        """alpha/ic 关键词不触发策略路径（属于因子分析范畴）"""
        ctx = self._make_engine().parse_intent("看看这只股的 alpha 和 IC")
        assert ctx.metadata["strategy_required"] is False
        assert ctx.target_stages == ["DATA", "FACTOR", "REPORT"]

    def test_backtest_trigger_full_pipeline(self):
        """'回测' 触发完整 7 阶段管线"""
        ctx = self._make_engine().parse_intent("用近3年A股数据做回测")
        assert ctx.metadata["strategy_required"] is True
        assert ctx.target_stages == ["DATA", "FACTOR", "MODEL", "BACKTEST", "PORTFOLIO", "EXECUTION", "REPORT"]

    def test_strategy_keyword_trigger_full_pipeline(self):
        """'策略' 触发完整管线"""
        ctx = self._make_engine().parse_intent("构建一个选股策略")
        assert ctx.metadata["strategy_required"] is True
        assert "MODEL" in ctx.target_stages
        assert "BACKTEST" in ctx.target_stages

    def test_model_keyword_trigger_full_pipeline(self):
        """'模型' 触发完整管线（训练模型本质上是策略构建）"""
        ctx = self._make_engine().parse_intent("用 lightgbm 训练模型")
        assert ctx.metadata["strategy_required"] is True
        assert "MODEL" in ctx.target_stages

    def test_live_trading_keyword_trigger_full_pipeline(self):
        """'实盘/下单' 触发完整管线（实盘依赖已验证策略）"""
        for text in ["实盘下单 100 股", "执行交易", "启动实盘"]:
            ctx = self._make_engine().parse_intent(text)
            assert ctx.metadata["strategy_required"] is True, f"'{text}' 应触发策略路径"
            assert "EXECUTION" in ctx.target_stages

    def test_report_template_always_set(self):
        """报告模板检测独立于 strategy_required，两条路径都应设置"""
        # 分析路径
        ctx1 = self._make_engine().parse_intent("分析比亚迪技术面")
        assert ctx1.metadata["report_template"] == "technical"
        assert ctx1.metadata["strategy_required"] is False

        # 策略路径也应设置 report_template（虽然 REPORT 阶段会走绩效报告，但字段仍存在）
        ctx2 = self._make_engine().parse_intent("回测比亚迪的技术面策略")
        assert "report_template" in ctx2.metadata
        assert ctx2.metadata["strategy_required"] is True

    def test_data_sources_intent_still_works_in_analysis_path(self):
        """数据源优先级解析在分析路径下也正常工作"""
        ctx = self._make_engine().parse_intent("用 wind 取数据分析比亚迪")
        assert ctx.metadata["strategy_required"] is False
        assert ctx.data_sources is not None
        assert ctx.data_sources[0] == "wind"
        assert ctx.target_stages == ["DATA", "FACTOR", "REPORT"]

    def test_data_sources_intent_still_works_in_strategy_path(self):
        """数据源优先级解析在策略路径下也正常工作"""
        ctx = self._make_engine().parse_intent("用 wind 取数据做回测")
        assert ctx.metadata["strategy_required"] is True
        assert ctx.data_sources is not None
        assert ctx.data_sources[0] == "wind"
        assert "BACKTEST" in ctx.target_stages


# ============================================================================
# Part 5: 绩效复盘意图解析（attribution intent routing）
# ============================================================================


class TestAttributionIntent:
    """验证 MasterEngine._is_attribution_intent 与 parse_intent 的复盘意图路由。

    契约：
    - 命中 ATTRIBUTION_KEYWORDS → ctx.metadata['report_intent'] == 'attribution'
    - target_stages 为 ['DATA', 'FACTOR', 'PORTFOLIO', 'EXECUTION', 'REPORT']（按 STAGE_ORDER 排序）
    - 优先级高于策略构建意图：即使输入含 '回测' 等 STRATEGY_KEYWORDS，仍走复盘路径
    - 跳过 MODEL/BACKTEST 阶段（复盘读既有账本，不重新回测）
    - **PORTFOLIO 不跳过**：它是 EXECUTION 的硬前置——execution-monitor-engine 读
      artifacts['PORTFOLIO']，缺失即 0 成交、不写账本，下游归因报告会因
      NO_FILL_IN_WINDOW 被跳过。跳过 PORTFOLIO = 客户问"做绩效归因"永远拿不到报告。
    """

    def _make_engine(self):
        import engine

        return engine.MasterEngine()

    def test_parse_attribution_intent(self):
        """'复盘' 触发绩效复盘意图，target_stages 按 STAGE_ORDER 排序"""
        ctx = self._make_engine().parse_intent("复盘")
        assert ctx.metadata["report_intent"] == "attribution"
        assert ctx.target_stages == ["DATA", "FACTOR", "PORTFOLIO", "EXECUTION", "REPORT"]

    def test_parse_attribution_route_contains_portfolio(self):
        """复盘路由必须含 PORTFOLIO（EXECUTION 的硬前置），且仍不走回测。

        为何钉「含 PORTFOLIO」而非只钉数组相等：PORTFOLIO 是本路由唯一一个
        「删掉不会让本测试报错、却会让客户彻底拿不到归因报告」的阶段——
        数组相等断言在漏掉它时会红，但红的原因看起来像"测试过时"，
        易被误改成适配新行为。故独立成条并写明原因，防止被顺手删掉。

        为何同时断言不等于策略管线：保住「复盘读既有账本、不重新回测」的
        原始设计意图——路由若被改成完整 7 阶段，本条即红。
        """
        import engine

        ctx = self._make_engine().parse_intent("复盘")
        assert "PORTFOLIO" in ctx.target_stages, (
            "复盘路由必须含 PORTFOLIO：EXECUTION 读 artifacts['PORTFOLIO']，"
            f"缺失即 0 成交 → 归因报告 NO_FILL_IN_WINDOW 跳过。实际={ctx.target_stages}"
        )
        # 保住「复盘不走回测」的原始设计意图
        assert "MODEL" not in ctx.target_stages
        assert "BACKTEST" not in ctx.target_stages
        # 与策略构建路由必须是**不同**的路由（防止被改成"直接复用完整管线"）
        strategy_ctx = self._make_engine().parse_intent("帮我做一个20日反转因子选股回测")
        assert ctx.target_stages != strategy_ctx.target_stages, (
            "复盘路由不得与策略构建路由相同——复盘读既有账本，不应重新回测："
            f"复盘={ctx.target_stages}，策略={strategy_ctx.target_stages}"
        )
        # 顺序仍须按 STAGE_ORDER 升序
        order = [engine.STAGE_ORDER[s] for s in ctx.target_stages]
        assert order == sorted(order)

    def test_parse_attribution_intent_variants(self):
        """多个 ATTRIBUTION_KEYWORDS 关键词均应触发复盘意图"""
        keywords = [
            "绩效归因",
            "归因分析",
            "实盘报告",
            "盈亏分析",
            "交易复盘",
            "绩效复盘",
            "attribution",
        ]
        for kw in keywords:
            ctx = self._make_engine().parse_intent(kw)
            assert ctx.metadata.get("report_intent") == "attribution", f"关键词 '{kw}' 应触发 attribution 意图"

    def test_parse_attribution_not_triggered(self):
        """普通输入不应触发复盘意图"""
        for text in ["今天天气真好", "分析比亚迪技术面"]:
            ctx = self._make_engine().parse_intent(text)
            assert ctx.metadata.get("report_intent") != "attribution", f"'{text}' 不应触发 attribution 意图"

    def test_attribution_priority_over_strategy(self):
        """'复盘回测' 同时命中复盘与策略关键词，应优先走复盘路径（不含 MODEL/BACKTEST）"""
        ctx = self._make_engine().parse_intent("复盘回测")
        assert ctx.metadata["report_intent"] == "attribution"
        assert "MODEL" not in ctx.target_stages
        assert "BACKTEST" not in ctx.target_stages

    def test_attribution_target_stages_order(self):
        """复盘路径 target_stages 严格按 STAGE_ORDER 排序"""
        import engine

        ctx = self._make_engine().parse_intent("复盘")
        assert ctx.target_stages == ["DATA", "FACTOR", "PORTFOLIO", "EXECUTION", "REPORT"]
        # 显式校验顺序与 STAGE_ORDER 一致
        order = [engine.STAGE_ORDER[s] for s in ctx.target_stages]
        assert order == sorted(order)


# ============================================================================
# Part 6: SKILL.md 意图表参数化驱动（表格驱动，覆盖 9 条用户意图场景）
# ============================================================================


class TestIntentTableParametrized:
    """以「数据驱动表格」形式覆盖 SKILL.md / README.md 中的用户意图对照表。

    每条用例对应意图表中的一行，声明：
        - user_input：与文档示例一致的自然语言
        - expected_stages：期望的 target_stages（按 STAGE_ORDER 排序）
        - report_intent：期望的 report_intent（None 表示不命中专项报告）

    新增/修改 SKILL.md 意图表时，应同步在此表追加/更新用例，防止文档-代码漂移。
    """

    # (user_input, expected_target_stages, expected_report_intent)
    INTENT_TABLE = [
        # ① 因子分析 / IC 分析（附加产物，走分析路径）
        (
            "用近3年数据做因子分析和 IC 分析",
            ["DATA", "FACTOR", "REPORT"],
            None,
        ),
        # ② 策略构建 / 回测 / 选股（完整 7 阶段管线）
        (
            "帮我用近3年A股数据做一个20日反转因子选股回测",
            ["DATA", "FACTOR", "MODEL", "BACKTEST", "PORTFOLIO", "EXECUTION", "REPORT"],
            None,
        ),
        # ③ 组合优化（parse_intent 阶段识别为完整策略管线 + 设置 report_intent=portfolio，
        #    使 REPORT 阶段 reports-engine 命中 portfolio_report 而非回退 backtest_report）
        (
            "做组合优化，最大回撤控制在15%以内",
            ["DATA", "FACTOR", "MODEL", "BACKTEST", "PORTFOLIO", "EXECUTION", "REPORT"],
            "portfolio",
        ),
        # ④ 执行监控（parse_intent 阶段识别为完整策略管线 + 设置 report_intent=execution，
        #    使 REPORT 阶段 reports-engine 命中 execution_report）
        (
            "生成当前执行监控报告，看看账户持仓和成交",
            ["DATA", "FACTOR", "MODEL", "BACKTEST", "PORTFOLIO", "EXECUTION", "REPORT"],
            "execution",
        ),
        # ⑤ 个股技术面分析
        (
            "分析 002594.SZ 比亚迪的技术面",
            ["DATA", "FACTOR", "REPORT"],
            None,
        ),
        # ⑥ 个股基本面分析
        (
            "分析 002594.SZ 比亚迪的基本面",
            ["DATA", "FACTOR", "REPORT"],
            None,
        ),
        # ⑦ 个股综合分析（默认 both）
        (
            "分析 002594.SZ 比亚迪的技术面和基本面",
            ["DATA", "FACTOR", "REPORT"],
            None,
        ),
        # ⑧ 绩效归因 / 复盘（最高优先级路径）
        #    含 PORTFOLIO：它是 EXECUTION 的硬前置，缺失即 0 成交 → 归因报告
        #    因 NO_FILL_IN_WINDOW 跳过。仍不含 MODEL/BACKTEST（不重新回测）。
        (
            "生成上个月实盘绩效归因报告",
            ["DATA", "FACTOR", "PORTFOLIO", "EXECUTION", "REPORT"],
            "attribution",
        ),
        # ⑨ 兜底：无明确意图 → 默认个股分析
        (
            "帮我看看平安银行怎么样",
            ["DATA", "FACTOR", "REPORT"],
            None,
        ),
    ]

    def _make_engine(self):
        import engine

        return engine.MasterEngine()

    @pytest.mark.parametrize(
        "user_input,expected_stages,expected_report_intent",
        [pytest.param(*case, id=f"case_{i}") for i, case in enumerate(INTENT_TABLE)],
    )
    def test_intent_table_route(self, user_input, expected_stages, expected_report_intent):
        """每条意图表用例都解析到期望的 target_stages 与 report_intent。"""
        ctx = self._make_engine().parse_intent(user_input)
        assert ctx.target_stages == expected_stages, (
            f"输入 '{user_input}' 的 target_stages 不匹配：期望 {expected_stages}，实际 {ctx.target_stages}"
        )
        if expected_report_intent is not None:
            assert ctx.metadata.get("report_intent") == expected_report_intent, (
                f"输入 '{user_input}' 的 report_intent 不匹配："
                f"期望 {expected_report_intent}，实际 {ctx.metadata.get('report_intent')}"
            )

    @pytest.mark.parametrize("idx", range(len(INTENT_TABLE)))
    def test_intent_table_stages_sorted(self, idx):
        """每条用例的期望 target_stages 都必须按 STAGE_ORDER 升序（防止用例本身写错）。"""
        import engine

        _, expected_stages, _ = self.INTENT_TABLE[idx]
        order = [engine.STAGE_ORDER[s] for s in expected_stages]
        assert order == sorted(order), f"用例 {idx} 的 expected_stages 未按 STAGE_ORDER 排序"


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])


# ============================================================================
# Part 7: report_intent 路由补齐（OPEN-2026-1008-03）
# ============================================================================


class TestReportIntentRouting:
    """验证 parse_intent 为「组合优化 / 执行监控」意图补齐 report_intent 路由。

    契约：
    - 命中 PORTFOLIO_REPORT_KEYWORDS（组合优化/组合再平衡/持仓优化）→ report_intent=portfolio
    - 命中 EXECUTION_REPORT_KEYWORDS（执行监控/交易执行监控）→ report_intent=execution
    - attribution（绩效复盘，最高优先级）优先于 portfolio/execution
    - 与 strategy_required 正交：组合优化/执行监控仍走完整策略管线（"组合"/"执行" ∈ STRATEGY_KEYWORDS）
    - 普通分析句（技术面/基本面）不设专项 report_intent
    - 单字「组合」误匹配防护：「投资组合分析」不应触发 portfolio 路由
    """

    def _make_engine(self):
        import engine

        return engine.MasterEngine()

    def test_portfolio_intent(self):
        """'组合优化' → report_intent=portfolio，且走完整策略管线。"""
        ctx = self._make_engine().parse_intent("做组合优化和风控")
        assert ctx.metadata.get("report_intent") == "portfolio"
        assert ctx.metadata["strategy_required"] is True
        assert "PORTFOLIO" in ctx.target_stages
        assert "EXECUTION" in ctx.target_stages

    def test_execution_intent(self):
        """'执行监控' → report_intent=execution，且走完整策略管线。"""
        ctx = self._make_engine().parse_intent("生成当前执行监控报告，看看账户持仓和成交")
        assert ctx.metadata.get("report_intent") == "execution"
        assert ctx.metadata["strategy_required"] is True
        assert "EXECUTION" in ctx.target_stages

    def test_portfolio_keyword_helper_direct(self):
        """_is_portfolio_report_intent 直接按完整短语判定。"""
        import engine

        eng = engine.MasterEngine()
        for kw in ("组合优化", "组合再平衡", "持仓优化"):
            assert eng._is_portfolio_report_intent(kw) is True, f"应命中短语: {kw}"
        # 单字「组合」不应触发（防止「投资组合分析」误路由）
        assert eng._is_portfolio_report_intent("投资组合分析") is False
        assert eng._is_portfolio_report_intent("今天天气真好") is False

    def test_execution_keyword_helper_direct(self):
        """_is_execution_report_intent 直接按完整短语判定。"""
        import engine

        eng = engine.MasterEngine()
        for kw in ("执行监控", "交易执行监控"):
            assert eng._is_execution_report_intent(kw) is True, f"应命中短语: {kw}"
        assert eng._is_execution_report_intent("今天天气真好") is False

    def test_attribution_priority_over_report_intent(self):
        """attribution 优先级最高：即使同时含组合优化/执行监控短语，仍走 attribution。"""
        ctx = self._make_engine().parse_intent("做绩效归因复盘，看看组合优化效果")
        assert ctx.metadata.get("report_intent") == "attribution"
        assert "MODEL" not in ctx.target_stages
        assert "BACKTEST" not in ctx.target_stages

    def test_single_char_combo_no_false_portfolio(self):
        """单字「组合」误匹配防护：'投资组合分析' 不应触发 portfolio 路由。"""
        ctx = self._make_engine().parse_intent("分析投资组合的行业分布")
        assert ctx.metadata.get("report_intent") != "portfolio"

    def test_normal_analysis_no_report_intent(self):
        """普通分析句（技术面/基本面）不设专项 report_intent。"""
        for text in ["分析比亚迪技术面", "看看这只股的估值", "今天天气真好"]:
            ctx = self._make_engine().parse_intent(text)
            assert ctx.metadata.get("report_intent") not in ("portfolio", "execution", "attribution"), (
                f"'{text}' 不应设置专项 report_intent，实际={ctx.metadata.get('report_intent')}"
            )


# ============================================================================
# Part 8: 因子/IC 分析意图路由（OPEN-2026-1008-09）
# ============================================================================


class TestFactorIntentRouting:
    """验证 parse_intent 为「因子/IC 分析」意图注入 report_intent=factor。

    契约（OPEN-2026-1008-09）：
    - 命中 FACTOR_REPORT_KEYWORDS（ic分析/的ic/因子分析/因子ic 等锚定短语）→
      report_intent=factor，且 report_template 退位为 "factor"（非三值，
      防 reports-engine 显式模板分支以 both 个股报告遮蔽因子路由——
      缺陷主体：因子报告被渲染成个股技术+基本面报告冒充）
    - 仍走分析路径 DATA → FACTOR → REPORT（不进完整策略管线）
    - 策略句（"用 X 因子做回测"）不含锚定短语 → 不误路由（BACKTEST 产物优先不变）
    - 裸 "ic" 两字母子串不触发（防 music 等英文词内误命中）
    - 批次B（OPEN-2026-1008-03）既有路由行为不回退（attribution/factor/portfolio/execution 优先级链）
    """

    def _make_engine(self):
        import engine

        return engine.MasterEngine()

    def test_user_reported_ic_intent(self):
        """用户实证例句（台账 OPEN-2026-1008-09）：'计算 20 日反转因子并做 IC 分析' → factor 路由。"""
        ctx = self._make_engine().parse_intent("计算 20 日反转因子并做 IC 分析")
        assert ctx.metadata.get("report_intent") == "factor"
        assert ctx.metadata.get("report_template") == "factor", (
            "模板须退位为非三值 'factor'，否则 reports-engine 显式模板分支以 both 个股报告遮蔽因子路由"
        )
        assert ctx.metadata["strategy_required"] is False
        assert ctx.target_stages == ["DATA", "FACTOR", "REPORT"]

    def test_factor_intent_variants(self):
        """变体短语均命中 factor 路由且模板退位。"""
        eng = self._make_engine()
        for text in ["做一下因子分析", "算一下贵州茅台的IC", "因子IC检验，看看哪些因子有效"]:
            ctx = eng.parse_intent(text)
            assert ctx.metadata.get("report_intent") == "factor", f"'{text}' 应路由 factor"
            assert ctx.metadata.get("report_template") == "factor", f"'{text}' 模板应退位为 factor"

    def test_bare_ic_substring_no_false_positive(self):
        """裸 'ic' 词内子串不触发（music 等英文词误命中防护）。"""
        ctx = self._make_engine().parse_intent("听听 music 放松一下")
        assert ctx.metadata.get("report_intent") != "factor"

    def test_strategy_intent_with_factor_word_not_misrouted(self):
        """策略句含'因子'但不命中锚定短语 → 不误路由 factor（仍走完整管线）。"""
        ctx = self._make_engine().parse_intent("用动量因子做行业轮动回测")
        assert ctx.metadata.get("report_intent") != "factor"
        assert ctx.metadata["strategy_required"] is True

    def test_batch_b_priority_chain_not_regressed(self):
        """批次B（OPEN-2026-1008-03）优先级链不回退：attribution > factor > portfolio > execution。"""
        eng = self._make_engine()
        ctx = eng.parse_intent("做组合优化，最大回撤控制在15%以内")
        assert ctx.metadata.get("report_intent") == "portfolio"
        ctx = eng.parse_intent("生成当前执行监控报告，看看账户持仓和成交")
        assert ctx.metadata.get("report_intent") == "execution"
        ctx = eng.parse_intent("做绩效归因复盘，看看组合优化效果")
        assert ctx.metadata.get("report_intent") == "attribution"


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
