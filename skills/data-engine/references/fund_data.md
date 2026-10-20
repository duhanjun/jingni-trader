# D3 ETF/基金域数据参考（REQ-2026-1014 v1.1，2026-10-14）

> data-engine 新增 4 个 data_type 的字段清单、活性验证记录与复现命令。
> 对应实现：`scripts/adapters/akshare_adapter.py`（主源）+ `scripts/adapters/baostock_adapter.py`（降级源）。
> 合规边界：**按需拉取、即取即用**；不做定时入库 / 历史沉淀 / 长期留存（SKILL.md 历史沉淀层冻结条款同样适用本域）。

## 1. 数据类型总览

| data_type | 方法 | 主源接口 | 降级源 | symbol 维度 | artifact |
|---|---|---|---|---|---|
| fund_etf_list | get_fund_etf_list | akshare `fund_etf_spot_em` | baostock `query_daily_history_k_ETF(date)` | 无 | fund_etf_list.parquet（all） |
| fund_etf_kline | get_fund_etf_kline | akshare `fund_etf_hist_em` | —（单源） | 有 | fund_etf_kline.parquet（按 code） |
| fund_etf_nav | get_fund_etf_nav | akshare `fund_etf_fund_info_em` | —（单源） | 有 | fund_etf_nav.parquet（按 code） |
| fund_open_nav | get_fund_open_nav | akshare `fund_open_fund_rank_em` | —（单源） | 无 | fund_open_nav.parquet（all） |

缓存 TTL 全部 1d（`config._CACHE_TTL_SECONDS`）；`fund_etf_list` / `fund_open_nav` 在 `GLOBAL_CACHE_TYPES`。

## 2. 契约列

### fund_etf_list（`FUND_ETF_LIST_CONTRACT_COLS`）

`code, name, last_price, iopv, discount_rate, change_pct, volume, amount, turnover_rate, circ_mv, total_mv, data_date, update_time, source`

- `iopv`：IOPV 实时估值（基金参考净值）；`discount_rate`：基金折价率（%）
- `data_date`：上游数据截至日（YYYYMMDD）；`update_time`：快照时间

### fund_etf_kline（`FUND_ETF_KLINE_CONTRACT_COLS`）

`code, date, open, high, low, close, volume, amount, amplitude, change_pct, change, turnover_rate`

- code 归一为 `510300.SH` / `159915.SZ` 形式；date 为 `YYYY-MM-DD`
- adjust 透传 `qfq`/`hfq`，其余值归一为不复权（上游三态约束）

### fund_etf_nav（`FUND_ETF_NAV_CONTRACT_COLS`）

`code, date, unit_nav, acc_nav, change_pct, subscribe_status, redeem_status`

- 上游分页 20 行/页：1 年净值 ≈ 12 页/只 → **面向指定标的查询**，勿当全市场日更面

### fund_open_nav（`FUND_OPEN_NAV_CONTRACT_COLS`）

`code, name, date, unit_nav, acc_nav, change_pct, return_1w, return_1m, return_3m, return_6m, return_1y, return_2y, return_3y, return_ytd, return_since_inception, fee, source`

- 区间收益率单位 %；T+1 更新；**不含场内 ETF**（rank 表是场外开放基金）
- 分档参数：全部（默认）/ 股票型 / 混合型 / 债券型 / 指数型 / QDII / LOF / FOF

## 3. 活性验证记录（2026-10-14 实跑）

> 证据文件：仓库根 `tmp/lin3_d3d4_liveness_result.json`（探针 `tmp/lin3_d3d4_liveness.py`）。
> akshare 版本 1.18.81 / baostock 00.9.40 / Python 3.13.8。

| 接口 | 结果 | 读数 |
|---|---|---|
| fund_open_fund_rank_em(symbol="全部") | ✅ OK | 20,547 行 / 4.28s；列序号/基金代码/基金简称/日期/单位净值/累计净值/日增长率/近1周~近3年/今年来/成立来/自定义/手续费 |
| fund_name_em() | ✅ OK | 28,043 行 / 5.53s（**本批未接**：rank 表已含场外基金宇宙，最小可用集裁量；活性证据留档备用） |
| baostock query_daily_history_k_ETF | ✅ 存在 | introspect 签名 `(date='')`＝「获取某日所有 ETF 日 K 线数据」；本机网络实跑被 push2 同源断连拖累未完成回读，签名/语义以 introspect+官方定义为准，**首用时须补活性读数** |
| fund_etf_spot_em | ❌ RemoteDisconnected | push2.eastmoney.com 本机不可达（环境级；既有 get_daily 的 ETF 分支同源同样失效，非本批回归） |
| fund_etf_hist_em | ❌ RemoteDisconnected | 同上 |
| fund_etf_fund_info_em | ❌ 空壳 JSON | api.fund.eastmoney.com 返回 TotalCount=0（akshare 内部 ValueError: No objects to concatenate；适配器已归一为 DataNotFoundError） |

**环境级限制声明**：push2 系接口的失败是本机网络环境对东财行情推送域的连接阻断
（2026-09-02 涨停池同域接口曾实测成功，属时变环境问题，非接口本身缺陷）。
接口实现按 akshare 1.18.81 源码列契约落地（`inspect.getsource` 实证列名），
**环境恢复后须补跑活性锚点**（复现命令见 §5），将本表 ❌ 项更新为实测读数。

## 4. 降级链与陷阱

- 降级链（engine 层自动调度）：local 缓存 → westock（不支持，跳过）→ **baostock**（fund_etf_list 快照）→ **akshare** → websearch（不支持，空转）
- 代码段识别：5/15 开头（沪）/ 159 开头（深）＝场内基金（复用 `_is_etf_code`）；股票代码混入 → 跳过+缺失清单，上游零调用
- 部分返回：请求 N 实得 M<N → `df.attrs['partial_return']` + WARNING；全部失败 → NetworkError（网络）/ DataNotFoundError（空）
- baostock ETF 快照是「某日全市场截面」，**不是**单标的时序 → 只接 fund_etf_list 降级位
- `fund_etf_fund_info_em` 的上游空壳 ValueError 必须归一为 DataNotFoundError（ValueError 不在 FALLBACK_TRIGGERING_ERRORS 白名单，裸抛=既不降级也不报错）

## 5. 复现命令（活性锚点）

```python
import akshare as ak
# fund_open_nav 主源
df = ak.fund_open_fund_rank_em(symbol="全部"); print(len(df), list(df.columns))
# fund_etf_list 主源（push2）
df = ak.fund_etf_spot_em()
# fund_etf_kline 主源（push2）
df = ak.fund_etf_hist_em(symbol="510300", period="daily", start_date="20260901", end_date="20261014", adjust="qfq")
# fund_etf_nav 主源（api.fund.eastmoney.com，20 行/页）
df = ak.fund_etf_fund_info_em(fund="511280", start_date="20260901", end_date="20261014")

import baostock as bs
bs.login()
rs = bs.query_daily_history_k_ETF(date="2026-10-13")  # 全市场 ETF 日 K 快照
rows = []
while rs.error_code == "0" and rs.next():
    rows.append(rs.get_row_data())
print(rs.fields, len(rows))
bs.logout()
```

接线护栏：`tests/data_engine/test_fund_domain_wiring.py`（七处必改点）；
方法单测：`tests/data_engine/test_fund_adapters.py`（mock 离线）。
