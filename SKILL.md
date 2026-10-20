---
name: jingni-trader
description: 像聊天一样做研究、决策、执行、复盘的全栈 AI 投资工作台。基于大语言模型的A股投研决策与交易执行全栈工作流引擎。融合**量化投研**与**主观投研**双路径，通过自然语言交互即可驱动数据采集、因子分析、模型训练、回测验证、组合优化、模拟/实盘交易，直至生成策略回测报告、股票分析/技术面报告、基本面报告、组合优化报告、执行监控报告、绩效归因报告等多类报告。以"研究→决策→执行→复盘"为闭环，将专业级投研与风控能力转化为个人投资者可辅助使用的智能投资决策工作台。
license: MIT
compatibility: 需 Python 3.10+（2026-09-01 订正，原写 3.9+ 系过时口径——仓库 requires-python >=3.11、ruff target-version=py310，且 A 树已有 4 处无 future 导入的 PEP604 签名注解，3.9 环境实际已不可用）；入口 engine.py。数据源按需配置 TUSHARE_TOKEN / IFIND_USERNAME / IFIND_PASSWORD / JINGNI_URL / JINGNI_TOKEN / GM_TOKEN 等环境变量，默认降级链 local,westock,baostock,akshare,websearch 仅用免费源；需网络访问行情数据源。
metadata:
  jingni:
    version: "1.0.0"
    category: 技术
    author: quant-team
    created: "2026-08-14"
    updated: "2026-10-20"
    label: 惊泥投资工作台
    maturity: beta
    description_for_human: 像聊天一样做研究、决策、执行、复盘的全栈 AI 投资工作台。
    when_not_to_use: 不适用于单纯的行情查询或个股基础信息检索（应直接用数据源 skill）；不适用于非 A 股市场；不建议用于真实下单交易——本 skill 具备 live 实盘下单代码能力，live 链路已接入硬风控断路器一期（下单频率 + 单笔金额占比），但单日亏损检查默认开启，仍受日内冷启动漏损限制，不构成完整风控保障，详见「交易模式与合规口径」。
    tags:
      - quant-trading
      - A股
      - master-skill
      - workflow
      - 量化
      - 调度器
    permissions:
      external: true
    compliance:
      basis: 内部量化研究规范；仅模拟回测与研究分析，不构成投资建议。默认 paper 模式不触碰真实资金，不执行真实委托下单。
      prohibited_self_check: 未触及禁止类；不提供代客理财、不承诺收益。实盘（live）为特别监管类：需使用者本人显式配置并自担风险；live 链路已接入硬风控断路器一期（下单频率 + 单笔金额占比，账户信息不可用时拒单），单日亏损检查二期已实现且默认开启，仍受日内冷启动漏损限制，不构成完整风控保障，见「交易模式与合规口径」。
      data_source_trust: 第三方行情数据源（tushare/baostock/akshare/ifind 等），来源可信度依供应商授权口径，回测结论仅供研究参考。
    privacy: 本 skill 不采集个人身份信息；密钥一律经环境变量注入，不落盘明文。
    runtime:
      language: python
      python_version: "3.10+"
      entry_point: engine.py
      environment_variables:
        - name: TUSHARE_TOKEN
          description: Tushare Pro API Token（启用 tushare 数据源时需要；tushare 是 opt-in 源，默认不参与降级链）
          required: false
        - name: GM_TOKEN
          description: 掘金量化API Token，用于实盘交易
          required: false
        - name: IFIND_USERNAME
          description: 同花顺 iFinD 登录账号（启用 ifind 数据源时需要）
          required: false
        - name: IFIND_PASSWORD
          description: 同花顺 iFinD 登录密码（启用 ifind 数据源时需要）
          required: false
        - name: JINGNI_URL
          description: 惊泥因子库服务地址（启用 jingni-datafeed 因子库时需要）
          required: false
        - name: JINGNI_TOKEN
          description: 惊泥因子库 API Token（启用 jingni-datafeed 因子库时需要）
          required: false
        - name: DATA_BACKENDS
          description: 数据源优先级链，逗号分隔（如 "tushare,baostock,akshare,websearch"）。默认 "local,westock,baostock,akshare,websearch"（5 源免费链，local 为本地 Parquet 缓存且优先级最高）。用户对话指定时优先级高于此变量
          required: false
          default: "local,westock,baostock,akshare,websearch"
        - name: QUANT_WORK_DIR
          description: 数据和工作目录
          required: false
          default: "./workspace"
        - name: QUANT_FORCE_REFRESH
          description: 强制刷新所有阶段，忽略缓存产物（设为 "1" 启用）
          required: false
          default: "0"
        - name: FACTOR_BACKEND
          description: 因子计算后端（pandas_ta / talib），默认 pandas_ta（纯 Python，无需安装 C 依赖）
          required: false
          default: "pandas_ta"
        - name: FACTOR_HEAVY
          description: 重型因子类别开关（ta_library TA 库 89 因子 / alpha101 83 公式 / legacy_libs 存量库 99 列，三类合计全量计算 10+ 分钟；**默认关闭**保住默认路径可用性，普通因子类别不受影响。设 "1" 重开，运行时长增至 ~5 分钟。2026-10-14 用户反馈采纳）
          required: false
          default: "0"
        - name: QUANT_ALPHALENS_REPORT
          description: Alphalens 因子分析报告开关（默认开启，Damon 2026-10-14 裁定；显式设 "0" 关闭，关闭或产物缺失时因子意图产出「能力未启用说明」报告）。图集形态：Windows 走自研分层图集（方案 C，指标 JSON+HTML，无 PNG）；非 Windows 且显式设 QUANT_ALPHALENS_NATIVE=1 走 alphalens 原生全量（4 PNG + 1 HTML + 1 JSON）
          required: false
          default: "1"
        - name: BACKTEST_BACKEND
          description: 回测引擎后端，**仅支持 native**（纯 pandas/numpy 原生实现，无外部回测框架依赖）。rqalpha / backtrader / gm 为历史遗留选项名，**当前无任何实现**，设置后不生效也不报错
          required: false
          default: "native"
        - name: ALLOW_SYNTHETIC_FALLBACK
          description: 全部数据源失败时是否生成模拟数据兜底（默认 false：显式报错、绝不静默合成行情；置 true 才生成模拟数据并告知用户）
          required: false
          default: "false"
        - name: AUTO_INSTALL_BACKENDS
          description: 数据源依赖缺失时自动 pip install 后重试（默认 false，遵循私有化纪律；置 true 时启用，且自动安装默认走清华 TUNA 加速镜像，可用 PIP_INDEX_URL 覆盖）
          required: false
          default: "false"
        - name: LOG_LEVEL
          description: 日志级别
          required: false
          default: "INFO"
      python_dependencies:
        - importlib (Python 标准库)
        - logging (Python 标准库)
        - json (Python 标准库)
      allowed_sub_skills:
        - data-engine
        - factor-engine
        - strategy-model-engine
        - backtest-engine
        - portfolio-risk-engine
        - execution-monitor-engine
        - reports-engine
      included_skills:
        - skills/data-engine
        - skills/factor-engine
        - skills/strategy-model-engine
        - skills/backtest-engine
        - skills/portfolio-risk-engine
        - skills/execution-monitor-engine
        - skills/reports-engine
        - skills/jingni-datafeed
      trigger_keywords:
        - 量化
        - 回测
        - 选股
        - 因子
        - 实盘
        - 组合优化
        - A股
        - 策略开发
        - 分析
        - 技术面
        - 基本面
        - 诊股
---

# jingni-trader

## 概述

jingni-trader（中文名**惊泥投资工作台**）是量化交易 Skill 套件的**主协调中枢**，负责：

1. 解析用户自然语言意图，判断当前投研阶段
2. 管理任务状态机，按流程调度子 Skill
3. 维护会话状态和任务上下文
4. 输出结构化的量化研究报告

## 意图解析与路由

系统采用**单一工作流模型**：根据用户是否明确需要构建可回测/可交易策略，选择执行深度。因子计算/IC 分析本身是两条路径共用的前置步骤，不构成"策略构建"意图。

### 项目用户意图 — 阶段/场景/报告/引擎流程/触发规则对照表

agent 运行本 skill 时，根据下表匹配用户意图 → 调度对应引擎 → 生成对应报告：

| 投研场景 | 用户意图表述 | 意图标识 | 阶段路径 | 触发的引擎流程（按序） | 触发规则（关键词/条件） | 最终报告产物 |
|---------|------------|---------|---------|----------------------|----------------------|------------|
| **量化投研开发** | 因子分析 / IC分析 | `factor` | DATA → FACTOR → REPORT | data-engine → factor-engine → reports-engine（`factor_analysis_report`） | `report_intent=factor`（命中短语：IC 分析 / IC分析 / 因子分析 / 因子检验 / 因子评估 / 因子报告 / 因子IC / …的IC）。alphalens 产物就绪（`QUANT_ALPHALENS_REPORT` **默认开启**，显式设 0 关闭）时作为**主报告**；关闭态或产物缺失时产出「能力未启用说明」报告（内嵌真实 IC 摘要，IC 数据见 `FACTOR_DIR/ic_report.json`），**不渲染个股报告冒充因子分析** | 因子分析报告（主报告或降级说明） |
| **量化投研开发** | 策略构建 / 回测验证 / 选股 | `strategy_required=True`（隐式） | DATA → FACTOR → MODEL → BACKTEST → PORTFOLIO → EXECUTION → REPORT | data-engine → factor-engine → strategy-model-engine → backtest-engine → portfolio-risk-engine → execution-monitor-engine → reports-engine（`backtest_report`） | 含"回测/策略/模型/选股/实盘/下单"等动作关键词 | 策略回测报告（净值曲线/夏普/回撤/行业归因；OOS 全样本 vs 样本外双口径） |
| **量化投研开发** | 组合优化 | `portfolio` | 同上（策略管线完整跑，REPORT 阶段命中 `portfolio_report`） | … → portfolio-risk-engine → reports-engine（`portfolio_report`） | `report_intent=portfolio`（命中短语：组合优化 / 组合再平衡 / 持仓优化） | 组合优化报告 |
| **量化投研开发** | 执行监控 | `execution` | 同上（策略管线完整跑，REPORT 阶段命中 `execution_report`） | … → execution-monitor-engine → reports-engine（`execution_report`） | `report_intent=execution`（命中短语：执行监控 / 交易执行监控） | 执行监控报告（账户概览/持仓/成交/委托） |
| **主观投研分析** | 个股技术面分析 | `technical` | DATA → FACTOR → REPORT | data-engine → factor-engine → reports-engine（`technical_report`） | `report_intent=technical` 或 `report_template=technical` 或含"技术面/K线/形态/指标"等关键词 | 技术分析报告（K线图/指标/资金面/龙虎榜） |
| **主观投研分析** | 个股基本面分析 | `fundamental` | DATA → FACTOR → REPORT | data-engine → factor-engine → reports-engine（`fundamental_report`） | `report_intent=fundamental` 或 `report_template=fundamental` 或含"基本面/财报/估值/财务"等关键词 | 基本面分析报告（财务数据/估值/股东结构） |
| **主观投研分析** | 个股综合分析（默认） | `both`（隐式） | DATA → FACTOR → REPORT | data-engine → factor-engine → reports-engine（`technical_report` + `fundamental_report`，`_run_plugin_many` 多命中聚合） | `report_template=both` / 同时命中技术面+基本面关键词 / 无明确意图的默认路径 | 技术分析报告 + 基本面分析报告（双报告联合生成） |
| **执行复盘** | 绩效归因 / 复盘 | `attribution` | DATA → FACTOR → PORTFOLIO → EXECUTION → REPORT | data-engine → factor-engine → portfolio-risk-engine → execution-monitor-engine → reports-engine（`attribution_report`） | `report_intent=attribution` 或含"绩效归因/归因分析/复盘/实盘报告/盈亏分析/执行报告/交易复盘/绩效复盘"等关键词（**最高优先级**） | 绩效归因报告（FIFO Round-Trip 盈亏归因/按标的归因/Brinson-Fachler 三因素归因/执行质量/A股压力期表现） |

> ⚠️ 复盘路径含 `PORTFOLIO` 是**必需**而非冗余：`execution-monitor-engine` 读 `artifacts['PORTFOLIO']`（`portfolio_weights.json`）取目标权重，该文件缺失时 EXECUTION 走降级分支（本轮 0 成交、不写账本），下游归因报告会因「窗口内无成交」（`NO_FILL_IN_WINDOW`）被跳过——即客户直接问"做绩效归因"时拿不到任何报告。复盘**仍不含** `MODEL`/`BACKTEST`：读既有账本归因，不重新回测。
| **兜底** | 无明确意图 / 全部未命中 | — | DATA → FACTOR → REPORT | data-engine → factor-engine → reports-engine（`fallback_report`） | 无任何插件命中时，兜底插件 `fallback_report` 自动接管 | 默认个股报告（技术面+基本面） |

**默认走分析路径**：意图模糊或仅提及"因子/分析"时，`strategy_required=False`，因子仅用于分析，不构建策略。用户明确要求"回测/策略/实盘"等动作时才升级到完整 7 阶段管线。

### 路由实现

- `ctx.metadata["strategy_required"]`: 布尔标志，驱动 `target_stages` 选择
- `ctx.metadata["report_template"]`: 报告模板检测（technical/fundamental/both），**正交维度**，两条路径都设置
- `reports-engine` 已统一路由：根据是否存在 `BACKTEST` 产物自动选择生成绩效报告还是模板分析报告，无需上层区分

个股分析报告支持三种模板：**technical**（技术面深度分析，含A股特色：资金面、龙虎榜）/ **fundamental**（基本面深度分析，含A股特色：股东结构）/ **both**（技术面+基本面双报告，默认）。

### 报告插件机制（可扩展报告类型）

reports-engine 支持**报告插件**，新增报告 = 新增一个插件文件夹，无需改主引擎代码。

**插件位置**：`skills/reports-engine/plugins/<插件id>/`，含 3 个文件：
- `plugin.yaml`：报告声明（`trigger` 触发条件 + `requires` 所需产物 + `label`/`icon` 门户元信息）
- `render.py`：渲染器，实现 `render(data, ctx, output_path)` 生成 HTML
- `<报告id>.html.j2`：HTML 模板（继承 `base.html.j2` 复用统一骨架）

**意图识别唯一入口**：master 的 `parse_intent`（根目录 `engine.py`）；插件层**不识别意图**。
reports-engine 的 `_detect_report_template` 关键词表仅用于 REPORT 阶段的**报告模板选择**
（technical / fundamental / both），不是第二意图入口——两处关键词表语义不同源，不得混用或
让插件层新增意图识别逻辑（OPEN-2026-0831-17，CEO 裁决：留代码 + 门禁检查项 + 本声明固化）。

**触发机制**：`reports-engine.run()` 在 REPORT 阶段执行，路由已**收敛为两分支**：
- **分支 A（插件匹配）**：由 `_run_plugin_auto` 统一执行，优先级为：① `report_intent` ∈ {attribution/portfolio/execution} → 对应插件（`_run_plugin_enhanced`，含产物校验）；② BACKTEST 产物存在且回测插件命中 → 回测报告；③ `report_intent=factor` → 因子接管（alphalens 产物就绪出因子分析报告，否则「能力未启用说明」）；④ 显式 `report_template`（无 BACKTEST）→ 模板类插件（`both` 多命中 → `_run_plugin_many` 生成双报告）；⑤ 其余 `find_by_trigger` 匹配；⑥ 全部未命中 → 兜底插件 `fallback_report`
- **分支 B（内置兜底）**：`_run_builtin_fallback`（旧 `_run_template_report` 已删除，其 HTML 组装能力由插件渲染替代），仅当插件机制关闭 / 无插件命中且无兜底插件 / 匹配异常时作为终极兜底

**插件触发条件**支持三种方式（plugin.yaml 的 `trigger`）：
- 关键词识别：`{ keyword: ["资金流", "主力资金"] }` —— 用户输入含这些词即触发
- 字段精确匹配：`{ field: report_intent, equals: technical }` 或 `{ field: report_template, equals: both }`
- 产物存在性：`{ artifact: BACKTEST }`

**多命中聚合**：当多个插件同时命中（如 `report_template=both` 命中 technical+fundamental）时，
`_run_plugin_many` 联合生成多份报告，并统一注册门户、注入 LLM 深度解读、汇总 `report_data.json`。

**自定义输出文件名**：插件可在 `plugin.yaml` 声明 `output_file`（如回测插件声明 `report.html`），
生成时直接输出该文件名，无需复制改名。

**兜底插件**：声明 `fallback: true` 且无 trigger 的插件（`fallback_report`），在无任何插件命中时
承担默认个股报告（技术面+基本面）。

**示例**：内置 `technical_report` 插件通过 `report_intent=technical`（或关键词命中技术面）触发。用户说"分析 002594.SZ 的技术面"，REPORT 阶段命中该插件，生成 `technical_report.html` 技术分析报告。

**现有插件清单**（`plugins/` 目录）：
| 插件 id | 触发方式 | 说明 |
|---|---|---|
| `technical_report` | `report_intent=technical` / `report_template`∈{technical,both} | 技术分析报告 |
| `fundamental_report` | `report_intent=fundamental` / `report_template`∈{fundamental,both} | 基本面分析报告 |
| `attribution_report` | `report_intent=attribution` | 绩效归因（经 `_run_plugin_enhanced`） |
| `portfolio_report` | `report_intent=portfolio` | 组合优化（经 `_run_plugin_enhanced`） |
| `execution_report` | `report_intent=execution` | 执行监控（经 `_run_plugin_enhanced`） |
| `backtest_report` | `{ artifact: BACKTEST }`，`output_file: report.html` | 策略回测报告（直接输出 report.html） |
| `factor_analysis_report` | `{ artifact: FACTOR }`；`report_intent=factor` 时接管主报告 | 因子分析（意图接管时为主报告并进门户；`both` 联合生成时作附加产物追加，不阻断主报告） |
| `fallback_report` | 无 trigger（`fallback: true`） | 兜底插件：无任何插件命中时生成默认个股报告 |

> 其中 `attribution_report` / `portfolio_report` / `execution_report` / `backtest_report`
> 均由插件机制承载（不再有独立内置路由分支）；`backtest_report` 声明 `output_file: report.html`
> 直接输出固定文件名，兼容下游缓存/门户/归档旧约定。

**开发新报告**：复制任一插件文件夹 → 改 `plugin.yaml`（触发词/所需产物）+ `render.py` + 模板 → 放入 `plugins/` 下即可被自动扫描注册。（历史 PRD 已随源码瘦身清理，口径以本节为准。）

### LLM 动态 Prompt 生成

reports-engine 的 llm_analyst 模块根据模板配置文件（`technical.yaml` / `fundamental.yaml`）中的 `factor_groups` 动态生成 LLM 系统提示词：

- 每个因子分组（factor_group）包含因子列表、渲染方式、分析要点提示（analysis_hint）
- TechnicalAnalyst 和 FundamentalsAnalyst 根据 factor_groups 动态构建指标参考说明和分析要点
- 当 factor_groups 为空时，自动回退到硬编码的默认指标说明
- 因子名称到中文说明的映射表维护在 `_TECHNICAL_FACTOR_DESCRIPTIONS` / `_FUNDAMENTAL_FACTOR_DESCRIPTIONS` 中

## 数据源优先级策略

**数据源优先级采用"对话优先 + 配置兜底"的设计：用户通过自然语言对话即可切换数据源，无需修改环境变量。**

### 完整优先级链（从高到低）

```
1. ctx.external_data (Agent 系统内置工具/MCP) — 最高，直接跳过降级链
2. ctx.data_sources (用户对话指定) — 用户通过对话明确要求时由 agent 写入
3. 环境变量 DATA_BACKENDS — 高级用户/CI 配置
4. 代码默认值 — 兜底（仅真正免费源）

   ⚠️ **口径以代码为准**：`skills/data-engine/scripts/config.py` 的 `DEFAULT_DATA_SOURCES` 为
   `local → westock → baostock → akshare → websearch`（5 源，按优先级降级）。
   本文件 frontmatter 的 `compatibility` 字段已同步为 `local,westock,baostock,akshare,websearch`
   （其中 `tencent` 为历史旧名，**现名 `westock`**，同一腾讯公网直连免费源）。
   代码真值优先，文档与代码不一致时以 `config.py` 为准。
5. synthetic (模拟数据兜底) — 仅当 `ALLOW_SYNTHETIC_FALLBACK=true` 时启用；
   默认 `false`（`config.py:383`），外部源全部失败即显式报错、不静默合成行情
```

### 用户对话式切换数据源（推荐方式）

用户直接与 agent 对话即可指定数据源优先级，agent 会解析意图并写入 `ctx.data_sources`，覆盖环境变量：

| 用户说什么 | agent 解析结果(ctx.data_sources) |
|-----------|--------------------------------|
| "用 wind 取数据" | `["wind", "baostock", "akshare", "websearch"]` |
| "优先用 ifind" | `["ifind", "baostock", "akshare", "websearch"]` |
| "优先用 ifind，失败用 tushare" | `["ifind", "tushare", "baostock", "akshare", "websearch"]` |
| "用 tushare 取数据" | `["tushare", "baostock", "akshare", "websearch"]` |
| "用万得取数据" | `["wind", ...]`（中文别名） |
| "用同花顺取数据" | `["ifind", ...]`（中文别名） |
| "用 baostock 和 akshare" | `["baostock", "akshare", "websearch"]` |
| （未提及数据源） | `None`（走环境变量 → 默认值） |

**判定规则**（避免误触发）：
- 必须同时命中"动作动词"（用/使用/优先/首选/改用/切换/换/use/using/from）和"数据源名称"（tushare/baostock/akshare/wind/ifind/万得/同花顺/掘金/通达信/迅投）
- 用户只指定部分源时，自动追加默认免费降级链作为兜底
- 未识别到数据源意图时，`ctx.data_sources` 保持 None，由 data-engine 走环境变量/默认值

### 可选数据源（opt-in 源）

以下数据源默认不参与降级链，需要用户通过对话明确指定或通过 `DATA_BACKENDS` 环境变量启用：

| 数据源 | 中文名 | 前置条件 |
|--------|--------|---------|
| `tushare` | Tushare Pro | TUSHARE_TOKEN（商业 API，有免费额度） |
| `wind` | 万得 | Wind 金融终端 + WindPy |
| `ifind` | 同花顺 iFinD | iFinDPy + 账号密码（`IFIND_USERNAME`/`IFIND_PASSWORD`） |
| `xtquant` | 迅投 QMT/xtp | 本地券商客户端 |
| `gm` | 掘金量化 | GM_TOKEN + 付费 SDK |
| `tdxquant` | 通达信量化 | 本地通达信金融终端 TQ 策略 |

### 默认免费数据源（无需任何配置）

| 数据源 | 说明 |
|--------|------|
| `local` | 本地 Parquet 缓存（不联网，免费链中优先级最高） |
| `westock` | 腾讯公网行情直连（免费、零鉴权；旧名 `tencent`） |
| `baostock` | 老虎量化开源项目（无需 Token） |
| `akshare` | 聚合库爬虫（无需 Token） |
| `websearch` | 通过 WebSearch 工具查询（终极回退，仅 get_daily） |

> 免费链降级顺序：`local → westock → baostock → akshare → websearch`
> （与 `skills/data-engine/scripts/config.py` 的 `DEFAULT_DATA_SOURCES` 及 `DATA_FALLBACK_RULES` 一致）。

### 数据源能力对照（P1-4 · 2026-10-17 澄清）

各源对**起止日期 / 区间长度**的支持差异很大，选错源会得到「窗口过短」的静默结果。对照如下（以日线 `get_daily` 为准）：

| 数据源 | 支持起止日期 | 区间长度上限 | 备注 |
|--------|-------------|------------|------|
| `local` | 取决于缓存覆盖 | 缓存覆盖多少给多少 | 优先命中，无网也能用 |
| `westock` | ❌ 不支持（只按 `--limit` 取最近 N 条） | `_KLINE_LIMIT` 默认 **320** 条（≈16 个月，`WESTOCK_KLINE_LIMIT` 可调） | 免费主源；**多年/回测务必避开它做全量** |
| `baostock` | ✅ `query_history_k_data_plus(start_date, end_date)` | 全区间 | 多年回测/长区间**应优先** |
| `akshare` | ✅ 多数接口支持 | 视接口 | 兜底 |
| `websearch` | 仅能补当日/单点 | 不适用 | 终极回退，且需注入 `web_search_fn` |

⚠️ **回测 / 多年意图的正确用法**：朴素 `local → westock → baostock` 链下，westock 是第二源且只给 ~320 条，3 年回测会**只拿到约 16 个月数据而不报错**。

- 推荐显式指定：`DATA_BACKENDS=baostock,westock`（让长区间走 baostock 全量）。
- 或走 opt-in 源 tushare/ifind 等（见上方「可选数据源」）。
- data-engine 已在 westock 成功但**实取行数显著少于目标区间交易日**时，于 `data_fetch_warnings` 记入 `insufficient_range` 告警并提示上述 recipe（见 P0-3 同机制的 `data_fetch_warnings` 落盘路径）。

### 精准降级

降级链中某个源失败时，只在该源**特定异常类型**触发时才切换到下一源（如 tushare 的 `QuotaExceededError`/`RateLimitError`），避免普通错误误降级。详见 data-engine 的 `DATA_FALLBACK_RULES`。

### 数据源依赖自动安装

当某数据源适配器所需的第三方库尚未安装时，data-engine 不会直接跳过该数据源，而是先尝试用当前 Python 解释器自动安装依赖（`pip install`），安装成功后再加载并使用该数据源；仅当自动安装失败时才会按降级链跳到下一个数据源。

- 开关：`AUTO_INSTALL_BACKENDS`（默认 `false`，遵循私有化纪律；置 `true` 时启用运行期自动安装）
- 后端与 pip 包映射（见 `skills/data-engine/scripts/config.py` 的 `BACKEND_PIP_PACKAGES`）
- 自动安装结果会被缓存，避免在同一次运行的降级链里重复安装
- **安装镜像**：自动安装与手动安装均默认走国内加速镜像（清华 TUNA `https://pypi.tuna.tsinghua.edu.cn/simple`）。覆盖方式见下方「依赖安装镜像」。

### 依赖安装（国内加速镜像）

三方库安装默认走**清华 TUNA 国内加速镜像**。手动安装（推荐）用 skill 根目录的跨平台脚本（纯标准库、零依赖，自动锚定 skill 根，不受 cwd 影响）：

```bash
cd core/skills/jingni-tech/jingni-trader

install.bat        # Windows
bash install.sh    # Linux / macOS
python install.py  # 跨平台通用
```

常用参数与镜像覆盖：

```bash
python install.py --index-url https://mirrors.aliyun.com/pypi/simple  # 覆盖镜像
python install.py --dry-run                                          # 仅打印命令，不安装
python install.py --requirements <路径|目录>                           # 指定依赖清单
python install.py -- --upgrade --no-cache-dir                        # `--` 后原样透传 pip
```

> 镜像优先级：`--index-url` > `PIP_INDEX_URL` 环境变量 > 默认清华镜像。运行期自动安装（`AUTO_INSTALL_BACKENDS=true`）同样注入默认镜像，但用户已设 `PIP_INDEX_URL` 时不被覆盖；`requirements.txt` 内不写镜像源（pip 不支持）。安装失败时脚本打印备选镜像（阿里云/腾讯云）与排查建议，退出码与 pip 一致，便于 CI 判定。

### 高级：环境变量配置（可选）

如果用户希望通过环境变量持久化配置数据源优先级（适合 CI/服务器场景），可设置 `DATA_BACKENDS`：

```bash
# Linux/Mac
export DATA_BACKENDS=wind,tushare,baostock,akshare,websearch

# Windows PowerShell
$env:DATA_BACKENDS = "wind,tushare,baostock,akshare,websearch"
```

环境变量优先级低于 `ctx.data_sources`：用户在对话里说"用 wind"会立即覆盖环境变量配置。

**数值库线程数（默认单线程）**：主调度器启动时默认将 `OMP_NUM_THREADS` / `OPENBLAS_NUM_THREADS` / `MKL_NUM_THREADS` / `NUMEXPR_NUM_THREADS` / `VECLIB_MAXIMUM_THREADS` 设为 1（2026-10-13 部署机实测：OpenBLAS 多线程在内存受限机器上会分配失败）。内存充裕的多核机器可用环境变量显式覆盖（如 `OMP_NUM_THREADS=4`）提升计算吞吐——显式设置优先于默认值。

## 运行归档机制

每次运行自动在 `workspace/archives/` 下创建 `YYYYMMDD_HHMMSS` 归档目录，每阶段存入 `step_N_<阶段名>/`（含 `summary.md` 与 `artifacts/`），根目录生成全景汇总 `pipeline_summary.md`。目录结构示例见 [references/workflow_architecture.md](references/workflow_architecture.md)。

## 阶段状态机

单一工作流，按 `strategy_required` 标志选择执行深度：默认分析路径（`False`）为 DATA → FACTOR → REPORT；策略构建路径（`True`）为完整 7 阶段管线（DATA → FACTOR → MODEL → BACKTEST → PORTFOLIO → EXECUTION → REPORT）。

完整分支图、各阶段失败回退逻辑见 [references/workflow_architecture.md](references/workflow_architecture.md) §阶段状态机。

## LLM 内容注入

个股报告含 LLM 占位符（`<!--LLM_TECHNICAL_ANALYSIS_PLACEHOLDER-->` / `<!--LLM_FUNDAMENTAL_ANALYSIS_PLACEHOLDER-->`），调用 `run_pipeline()` 时传入 `llm_responses` 参数即自动替换：

```python
result = engine.run_pipeline(
    user_input="分析 002594.SZ 比亚迪的技术面和基本面",
    llm_responses={
        "technical": {"overall_assessment": "...", "technical_score": 75, ...},
        "fundamental": {"overall_assessment": "...", "fundamental_score": 82, ...},
    }
)
```

## Context 对象

标准化上下文对象（task_id / user_intent / current_stage / target_stages / stock_pool / start_date / end_date / artifacts / metadata / errors 等）。

完整字段表、类型与默认值见 [references/context_protocol.md](references/context_protocol.md)。

## 使用流程

### 环境准备（首次使用必读）

运行前先检查依赖完整性；若依赖缺失（如 `import pandas` / `import plotly` 报 ModuleNotFoundError），运行 skill 根目录安装脚本预装：

```bash
cd core/skills/jingni-tech/jingni-trader
python install.py      # 默认走清华 TUNA 国内加速镜像
```

更多参数（`--dry-run` / `--index-url` 等）见上文「依赖安装（国内加速镜像）」。

## 使用示例

### CLI 运行（常用）

```bash
python engine.py -i "帮我用近3年A股数据做一个20日反转因子选股回测"
python engine.py -i "分析 002594.SZ 比亚迪的技术面和基本面"
python engine.py -c ./workspace/context.json        # 用已有 Context JSON 恢复运行
python engine.py -i "生成上个月实盘绩效报告" -o ./workspace/result.json
python engine.py -i "分析比亚迪基本面" --force       # 忽略缓存，重跑所有阶段
```

> **CLI 参数集（实测口径）**：支持 `-i/--input`、`-c/--context`、`-o/--output`、`--force` 与 `--export-model`。
> 股票池、日期范围等任务参数请在 `-i` 的自然语言描述中指定（如 `"分析 002594.SZ 比亚迪"`），由意图解析自动提取。

### Python API

```python
from engine import run, MasterEngine
from scripts.context import Context

ctx = Context(
    task_id="task_001",
    user_intent="帮我用近3年A股数据做一个20日反转因子选股回测",
    current_stage="IDLE"
)
result = run(ctx)

# 个股分析（含 LLM 内容注入）
engine = MasterEngine()
result = engine.run_pipeline(
    user_input="分析 002594.SZ 比亚迪的技术面和基本面",
    llm_responses={"technical": {...}, "fundamental": {...}}
)
```

完整 API 签名、Context 构造与更多示例见 [references/api_reference.md](references/api_reference.md)。

## 子 Skill 映射

| 阶段 | 对应子 Skill | 说明 |
|------|-------------|------|
| DATA | data-engine | 多源数据采集与清洗 |
| FACTOR | factor-engine | 因子计算、IC分析、多因子融合 |
| MODEL | strategy-model-engine | 模型训练与超参优化 |
| BACKTEST | backtest-engine | 策略回测与绩效评估 |
| PORTFOLIO | portfolio-risk-engine | 组合优化与风控 |
| EXECUTION | execution-monitor-engine | 实盘执行与监控 |
| REPORT | reports-engine | 量化绩效报告 / 个股分析报告 |

## 数据源 / 交易文档索引

各子引擎 `references/` 下的技术参考文档（按职责拆分：数据获取 `_data.md` 归 data-engine，实盘交易 `_trading.md` 归 execution-monitor-engine）：

> **仓库层级说明（重要）**：本 skill 的单一权威源是 `core/skills/jingni-tech/jingni-trader/`（A 树），
> 同步链为单向（权威源 A 树 → `core/ir/_shared/skills/jingni-trader/`（B 树共享镜像）→ GitHub），禁止反向覆盖。
> `core/ir/_shared/skills/jingni-trader/` 是本文件单向镜像出的**裁剪引用版**，不独立演进——
> `execution-monitor-engine` 仅保留 `references/`，实盘运行代码按红线剔除不并入共享层。
> 因此本文档中出现的 `execution-monitor-engine` 均为**编排关系与能力声明**。
> 完整规范见 `knowledge/engineering/jingni-trader-source-of-truth.md`。

**数据引擎（data-engine，6 份数据源文档）**
- `skills/data-engine/references/westock_data.md` — weStock 数据命令参考
- `skills/data-engine/references/baostock_data.md` — 宝盛开源行情数据接口
- `skills/data-engine/references/akshare_data.md` — AKShare 开源财经数据源
- `skills/data-engine/references/xtquant_data.md` — 迅投 XtData 行情模块
- `skills/data-engine/references/tdxquant_data.md` — 通达信量化数据接口
- `skills/data-engine/references/gm_data.md` — 掘金量化数据接口

**执行监控（execution-monitor-engine，3 份交易文档）**
- `skills/execution-monitor-engine/references/xtquant_trading.md` — miniQMT 交易模块
- `skills/execution-monitor-engine/references/tdxquant_trading.md` — 通达信交易接口
- `skills/execution-monitor-engine/references/gm_trading.md` — 掘金交易函数/事件

## jingni-datafeed 自动部署

jingni-trader 可选依赖 `jingni-datafeed`（惊泥因子库 datafeed 服务），该子 skill 独立维护在 [duhanjun/jingni-datafeed](https://github.com/duhanjun/jingni-datafeed)。

**启动时自动检测**：MasterEngine 实例化时自动检查 `skills/jingni-datafeed/` 目录：
- **目录不存在** → 自动从 GitHub 克隆（`git clone --depth 1`），用户无需手动操作
- **目录已存在** → 运行正常的版本检查（只检测落后、不自动修改文件）

自动克隆失败时**不会阻断主流程**，仅输出警告日志。如需手动安装：

```bash
cd jingni-trader
git clone https://github.com/duhanjun/jingni-datafeed.git skills/jingni-datafeed
cp skills/jingni-datafeed/.env.example skills/jingni-datafeed/.env   # 编辑填入 JINGNI_URL / JINGNI_TOKEN
```

## 里程碑检查点与错误处理

每个子 Skill 完成后自动检查**产物完整性**与**基本合理性**，失败时给出清晰错误码；所有子 Skill 调用均含异常捕获、明确错误信息与优雅降级策略。**同一任务重跑时，已完成的阶段经指纹与新鲜度双闸校验后自动跳过，不重复计算。**

## 交易模式与合规口径

> 本节的对外表述由风控官负责，任何改动须经风控官复核。

**一句话结论**：默认 paper 模拟交易，不触碰真实资金；live 实盘需显式配置 `TRADE_MODE=live` + `TRADE_BACKEND` 才会真实报单。live 链路自 2026-08-27 起**已接入硬风控断路器一期**（下单频率 + 单笔金额占比，账户看不清时拒单）；**单日亏损检查二期（2026-08-28）已实现且默认开启**，仍受日内冷启动漏损限制——**启用实盘仍等同自行承担剩余风险，仍不构成完整的风控保障**。

完整风险卡片（逐条代码依据）、**合规边界（禁止类/特别监管类）**、启用实盘前强制确认清单与免责声明见
[references/compliance-trading-mode.md](references/compliance-trading-mode.md)。

> **免责声明（投资内容强制三段式）**：仅模拟、绝不下单、不构成投资建议。默认 paper 模式不触碰真实资金；live 实盘为使用者显式开启后以其自身券商账户执行，非本工具主动代客下单，风险由使用者自行承担。

## 归因口径（account / run · 默认 account）

> W7（2026-09-01）：「本轮」从**口径**降级为**标注**。归因口径由**调用方显式声明**，
> 账本每条成交记录自带 `run_id` 承担任务归属（**不做** task 维度路径隔离——那会把
> 账户拆成 N 份，account 全量就得扫描合并 N 份账本）。

| 口径 | 声明方式 | 窗口 | 典型用途 |
|------|----------|------|----------|
| **`account`**（默认） | `ctx.metadata["EXECUTION"]["attribution_scope"]="account"`（缺省即此值） | 账本全量（`trade_date` 最小 ~ 最大） | 每日交易复盘 / 投顾看"这个账户现在怎么样" |
| `run` | `...attribution_scope="run"` | `{ r \| r.run_id == 本次 run_id }` | 单次执行复盘 / 核对与调试 |
| `since`（增量） | — | — | **Backlog，v1 未实现**（调用即 `NotImplementedError`） |

三条硬规则：

1. **口径恒在标题，数据源指纹在 JSON**（2026-10-13 Damon 指示修订：首屏「数据血缘卡」**不再渲染**进 HTML——原 W7 要求每次都出，用户反馈口径块占屏且暴露本机路径）。标题仍必须带口径（§3.2 规则 2 不变）；数据源路径 + sha256 前 8 位、数据窗口、成交笔数等血缘信息仍**完整计算并写入 JSON 产物 metadata**（审计链不断，只是不上 HTML 首屏）；render.py 侧任一必填字段取不到 → 整份报告仍按 skipped 契约跳过（数据完整性门槛不变）。
2. **本轮新增照实计算**：`new_fills = |{ r | r.run_id == 本次 run_id }|`，由「本轮成交明细」区块承载（N=0 时出中性声明，禁红色告警）。
3. **不 skip 的条件**：账本非空即出报告，0 成交是**事实**不是错误（中性色，禁用红色告警样式）。仅四种情形 skip：① `scope=run` 且本轮 0 笔；② 窗口内 0 笔；③ `degraded=True`（本轮数据不可信 → 全量口径同样不可信）；④ scope 未声明且无法推导窗口。

### 跳过契约触发条件（NO_FILL_IN_WINDOW · P0-1 2026-10-17 澄清）

**常规交互路径下该契约不可达**——这是设计而非缺陷：复盘入口（`engine.py` 归因分支）恒把 `PORTFOLIO` 保留在 `target_stages`（它是 EXECUTION 的硬前置），因此常规「做绩效归因」永远拿得到报告。契约保护的是**降级/空转场景**（定时任务、缺前置、从未成交的账户），防的是「把历史账本当本轮绩效念给客户」。

真实触发条件（满足其一即按 skipped 契约跳过，success=True + 零产物，**不是**失败）：

| # | 触发条件 | 典型场景 |
|---|----------|----------|
| ① | `scope=run` 且本轮新增 0 笔 | 调用方显式声明本轮切片口径但本轮无成交 |
| ② | 窗口内 0 笔 | 全新账户 / 空账本，从未成交 |
| ③ | `degraded=True` | EXECUTION 降级（**PORTFOLIO 产物缺失** → 无目标权重 → 本轮 0 成交） |
| ④ | scope 未声明且无法推导窗口 | metadata 缺失的老路径 |

**可复现的 `-c` 配方**（测试/演示用；去掉 **PORTFOLIO**、保留 EXECUTION）：

```bash
# 1) 构造 Context JSON：复盘路径去掉 PORTFOLIO（保留 EXECUTION）
#    {"task_id": "demo-skip", "user_intent": "做绩效归因", "stock_pool": ["000001.SZ"],
#     "target_stages": ["DATA","FACTOR","EXECUTION","REPORT"],
#     "metadata": {"report_intent": "attribution"}}
# 2) 跑管线（-c 完全绕过 parse_intent，target_stages 原样生效）
python engine.py -c ctx.json -i "做绩效归因"
# 预期：EXECUTION 降级（orders_executed=0, degraded=True）→ 归因 skipped
#       （skip_reason=NO_FILL_IN_WINDOW）→ CLI 退出码 0（skip 不是失败）
# 注：DATA/FACTOR 需正常成功（能拉到行情）才能走到 EXECUTION；这正是常规路径
#     与配方的唯一差别——配方只动 target_stages，不动上游数据可得性。
```

> ⚠️ **常见错误配方（会把失败伪装成"跳过"）**：从 `target_stages` 去掉 **EXECUTION** 并不会触发跳过契约——reports-engine 产物预检会先硬失败（`未找到 EXECUTION 产物` → REPORT 阶段失败 → **CLI 退出码 3**）。跳过契约的信号来自 **EXECUTION 降级分支**（PORTFOLIO 缺失），不是 EXECUTION 缺席。
>
> ⚠️ **空账本 ≠ 无成交**：给 EXECUTION 喂一个 0 字节 ledger **不会**触发跳过——只要 PORTFOLIO 在位，EXECUTION 照常按目标权重产出成交（P1-6）。"窗口内 0 成交"只由上面的四种契约情形产生。

行为钉死：`tests/reports_engine/test_attribution_skip_contract_reachability.py`（常规入口恒含 PORTFOLIO / 去掉 EXECUTION 硬失败 / `-c` 去 PORTFOLIO 端到端触发 skip + 对照组）。

定时任务：`refresh_attribution` 已于 W7 改名 **`daily_trading_review`**（旧名保留 alias），每日 15:00 产出「当日成交明细（增量）+ 账户累计归因（全量）」两区块，**不再 100% 空转**。

> **免责声明**：仅模拟、绝不下单、不构成投资建议。

## 配置说明

详见 [references/config_guide.md](references/config_guide.md)

## API 文档

详见 [references/api_reference.md](references/api_reference.md)

## Context 协议

详见 [references/context_protocol.md](references/context_protocol.md)

## 工作流架构

详见 [references/workflow_architecture.md](references/workflow_architecture.md)

当前版本 1.0.0（Beta）。完整版本历史见 [README.md](./README.md) 版本历史节。