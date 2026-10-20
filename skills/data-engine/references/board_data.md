# D4 行业/概念成分股域数据参考（REQ-2026-1014 v1.1，2026-10-14）

> data-engine 新增 data_type `industry_constituent` 的字段清单、活性验证记录与复现命令。
> 对应实现：`scripts/adapters/akshare_adapter.py::get_industry_constituent`。
> 合规边界：**按需拉取、即取即用**；不做定时入库 / 成分历史沉淀（东财概念板块调整频繁，
> 历史成分留存须另立合规评估——同 SKILL.md 历史沉淀层冻结条款精神）。

## 1. 数据源（东财板块 4 接口 + 新浪行情兜底 1 接口）

| 用途 | 接口 | 口径 |
|---|---|---|
| 行业目录（板块清单+行情快照列） | akshare `stock_board_industry_name_em()` | 东财行业板块，约 86 个 |
| 行业成分 | akshare `stock_board_industry_cons_em(symbol=板块名)` | 逐板块 1 请求 |
| 概念目录 | akshare `stock_board_concept_name_em()` | 东财概念板块，400+ 个 |
| 概念成分 | akshare `stock_board_concept_cons_em(symbol=板块名)` | 逐板块 1 请求 |
| 板块行情兜底 | akshare `stock_sector_spot(indicator="新浪行业"/"概念")` | **新浪口径**（与东财板块集不同源） |

## 2. 调用形态

```python
adapter.get_industry_constituent(board_type="industry")                  # 全量行业成分（标准管线默认面）
adapter.get_industry_constituent(board_type="industry", board_names=["银行", "保险"])
adapter.get_industry_constituent(board_type="concept", board_names=["融资融券"])  # 概念须显式
```

- `board_type="concept"` 且未传 `board_names` → **前置拒绝**（InvalidParameterError，
  不发请求）：400+ 板块逐板块取数请求量不可接受，防误用打爆上游。
- 显式 `board_names` → 跳过目录接口，直接逐板块取成分；行情列来自**成分接口本身**
  （cons 表自带最新价/涨跌幅），目录专属列（board_code/涨跌家数）缺省 NA。

## 3. 输出契约（`INDUSTRY_CONSTITUENT_CONTRACT_COLS`）

`record_kind, board_type, board_code, board_name, code, stock_name, last_price, change_pct, turnover_rate, total_mv, asof_date, fetched_at, source, partial`

- `record_kind="constituent"`：成分明细行（code/stock_name 非空）
- `record_kind="board_quote"`：兜底行情行（code 为空）——目录接口失败走
  `stock_sector_spot` 兜底，或目录成功但成分全空时保留目录行情
- 成分具**时点性**（板块调整频繁），`asof_date` 落取数日（YYYY-MM-DD）
- 同一 artifact（industry_constituent.parquet）schema 稳定：成分行与兜底行同列集（缺失补 NA）

## 4. 活性验证记录（2026-10-14 实跑）

> 证据文件：仓库根 `tmp/lin3_d3d4_liveness_result.json`（探针 `tmp/lin3_d3d4_liveness.py`）。

| 接口 | 结果 | 读数 |
|---|---|---|
| stock_sector_spot(indicator="新浪行业") | ✅ OK | 49 行 / 0.28s；列 label/板块/公司家数/平均价格/涨跌额/涨跌幅/总成交量/总成交额/股票代码/个股-* |
| stock_sector_spot(indicator="概念") | ✅ OK | 175 行 / 0.3s；同上列集（**列名空格位置不同**：实测「平均 价格」vs「平均价格」） |
| stock_sector_spot(indicator="行业资金流") | ❌ akshare 内部 UnboundLocalError | 请求失败路径上 akshare 自身 bug（`r` 未赋值即引用），0.02s 即抛；该 indicator 不可用，与我们的映射无关 |
| stock_board_industry_name_em | ❌ RemoteDisconnected | push2.eastmoney.com 本机不可达（环境级，时变——2026-09-02 涨停池同域接口曾实测成功） |
| stock_board_concept_name_em | ❌ RemoteDisconnected | 同上（19.4s 断连） |
| stock_board_industry_cons_em / stock_board_concept_cons_em | ⏸ 未单独实跑 | 依赖目录接口先返回板块名；目录断连连带不可测，实现按 akshare 源码列契约落地，**环境恢复后随目录一并补活性读数** |

**降级语义**（本机当日即触发实测路径）：目录双挂 → `stock_sector_spot` 兜底
`board_quote` 行（partial=True，成分必缺）；兜底亦挂 → NetworkError（降级白名单）。

## 5. 陷阱与防护（变更勿删）

1. **新浪 spot 列名含不稳定空格**：同接口不同 indicator 下「平均 价格」/「平均价格」
   空格位置漂移 → 适配器先 `strip()` 每个列名再映射（有专项单测
   `test_spot_columns_with_unstable_spaces`）。
2. **部分成功不填 0**：请求 M 板块实得 K<M → `partial=True`（逐行冗余）+
   `attrs['partial_return']['missing_boards']` 告警；缺失板块不产生行情=0 的行
   （缺失≠零，涨停池先例）。
3. **概念全量前置拒绝**：防误用打爆上游（有专项单测 `test_concept_full_rejected`）。
4. **行业分类口径声明**：本域用**东财行业板块**口径；factor-engine 行业中性化若需
   申万口径，须评估口径映射（东财 vs 申万板块集不同）——对接时在中性化配置层声明，
   不在本 adapter 内强转。

## 6. 复现命令（活性锚点）

```python
import akshare as ak
# 目录（push2）
df = ak.stock_board_industry_name_em()
df = ak.stock_board_concept_name_em()
# 成分（push2，参数=板块名）
df = ak.stock_board_industry_cons_em(symbol="小金属")
df = ak.stock_board_concept_cons_em(symbol="融资融券")
# 行情兜底（新浪）
df = ak.stock_sector_spot(indicator="新浪行业")
```

缓存：TTL 1d；`GLOBAL_CACHE_TYPES`（无 symbol 维度，落 all.parquet）。
接线护栏：`tests/data_engine/test_fund_domain_wiring.py`；
方法单测：`tests/data_engine/test_industry_constituent.py`。
