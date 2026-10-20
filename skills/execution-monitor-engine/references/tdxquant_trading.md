# 通达信 TdxQuant 交易接口（实盘交易）

> **来源**：`core/skills/jingni-tech/jingni-trader/skills/data-engine/references/tdxquant_data.md` 的 `## 十、交易接口`（10.1–10.6）+ `### 示例9：交易接口完整流程`。
>
> **用途**：本文件归集 TdxQuant（通达信/ThinkTrader）**实盘交易**相关能力——账户/报单/撤单/查询/持仓/成交，服务于 `execution-monitor-engine`（实盘交易监控）技能。
> **数据获取类内容**（行情/专业数据/板块/订阅/文件/日历/公式等）保留在 `data-engine/references/tdxquant_data.md`，不在此文件中。

---

## 十、交易接口

> **注意：** 交易接口需要先在通达信客户端登录交易账号。

### 10.1 获取资金账户句柄 `stock_account`

```python
tq.stock_account(
    account: str = '',
    account_type: str = 'stock'
) -> int
```

- `account`：资金账号（字符串）
- `account_type`：账号类型，如 `'STOCK'`
- **返回值 ≥ 0 为有效句柄，< 0 为无效句柄**

```python
from tqcenter import tq
tq.initialize(__file__)
account_id = tq.stock_account(account="1190008847", account_type="STOCK")
print(account_id)  # 0
```

---

### 10.2 查询委托信息 `query_stock_orders`

```python
tq.query_stock_orders(
    account_id: int = -1,
    stock_code: str = '',
    cancelable_only: bool = False
) -> List[Dict]
```

- `account_id < 0` 时查询当前账户
- **仅能查询当日委托**
- `cancelable_only`：是否仅查可撤委托（暂未生效）

**返回字段：**

| 字段 | 说明 |
|------|------|
| Wtbh | 委托编号 |
| Code | 股票代码 |
| Time | 时间（HHMMSS） |
| BSFlag | 买卖标志：0=买，1=卖，-1=撤单 |
| KPFlag | 开平标志：0=开仓，1=平仓，2=平今 |
| WTFS | 市价方式 |
| Status | 委托状态：0=无效单，1=未成交，2=部分成交，3=全部成交，4=部分成交部分撤单，5=全部撤单 |
| WtDate | 撤单标志：1=已撤，2=夜盘单 |
| WtPrice | 委托价 |
| CjPrice | 成交价 |
| CjVol | 成交数量（撤单时为负值） |
| WtVol | 委托数量（撤单时为负值） |

**数据样本：**
```python
[
    {'Wtbh': '48957', 'Code': '688318.SH', 'Time': '93605', 'BSFlag': -1, 'KPFlag': 0,
     'WTFS': 0, 'Status': 0, 'WtPrice': '125.000', 'CjPrice': '0.000', 'CjVol': '0', 'WtVol': '1000'},
    {'Wtbh': '58545', 'Code': '688318.SH', 'Time': '93853', 'BSFlag': -1, 'KPFlag': 0,
     'WTFS': 0, 'Status': 0, 'WtPrice': '125.000', 'CjPrice': '0.000', 'CjVol': '0', 'WtVol': '1000'}
]
```

---

### 10.3 查询持仓信息 `query_stock_positions`

```python
tq.query_stock_positions(account_id: int = -1) -> List[Dict]
```

**返回字段：**

| 字段 | 说明 |
|------|------|
| Code | 股票代码 |
| Cbj | 成本价 |
| TotalVol | 总持仓 |
| CanUseVol | 可用持仓 |

**数据样本：**
```python
[{'Code': '000001.SZ', 'Cbj': '10.693', 'TotalVol': '100', 'CanUseVol': '100'},
 {'Code': '688318.SH', 'Cbj': '117.425', 'TotalVol': '4000', 'CanUseVol': '4000'}]
```

---

### 10.4 下单 `order_stock`

```python
tq.order_stock(
    account_id: int = -1,
    stock_code: str = '',
    order_type: int = 0,
    order_volume: int = 0,
    price_type: int = 0,
    price: float = 0.0
)
```

- `account_id < 0` 时以当前账户下单
- `order_type` 支持：`STOCK_BUY`(0)买入、`STOCK_SELL`(1)卖出、`CREDIT_BUY`(0)担保品买入、`CREDIT_SELL`(1)担保品卖出、`CREDIT_FIN_BUY`(69)融资买入、`CREDIT_SLO_SELL`(70)融券卖出
- 若 `price_type` 为市价类型，具体市价规则请在客户端→系统设置→参数中配置

**返回字段：**

| 字段 | 说明 |
|------|------|
| Value | 成功标志：0=失败，1=待用户确认，2=成功 |
| Wtbh | 委托编号（仅成功时返回） |
| Msg | 返回提示信息 |

> **注意：** 实盘交易账户下单后需用户在客户端确认（Value=1）。自动下单需联系开户券商开通支持TQ的版本。

```python
from tqcenter import tq, tqconst
tq.initialize(__file__)

account_id = tq.stock_account(account="1190008847", account_type="STOCK")

# 以自填价160.0买入688318.SH 200股
result = tq.order_stock(
    account_id=account_id,
    stock_code="688318.SH",
    order_type=tqconst.STOCK_BUY,
    order_volume=200,
    price_type=tqconst.PRICE_MY,
    price=160.0
)
print(result)  # {'ErrorId': '0', 'Msg': '已发送信号至客户端，待用户确认！', 'Value': 1}
```

---

### 10.5 撤单 `cancel_order_stock`

```python
tq.cancel_order_stock(
    account_id: int = -1,
    stock_code: str = '',
    order_id: str = ''
) -> Dict
```

根据委托编号撤单。

**参数说明：**
- `account_id`：资金账户句柄（由 `stock_account` 获取，`<0` 时使用当前账户）
- `stock_code`：股票代码
- `order_id`：委托编号（由 `query_stock_orders` 返回的 `Wtbh` 字段）

**返回字段：**

| 字段 | 说明 |
|------|------|
| Value | 成功标志：0=失败，1=成功 |
| Msg | 返回提示信息 |

```python
from tqcenter import tq
tq.initialize(__file__)

account_id = tq.stock_account(account="1190008847", account_type="STOCK")
orders = tq.query_stock_orders(account_id=account_id, stock_code="")

cancel_res = tq.cancel_order_stock(
    account_id=account_id,
    stock_code=orders[0]['Code'],
    order_id=orders[0]['Wtbh']
)
print(cancel_res)  # {'Value': 1, 'ErrorId': '0', 'Msg': '提交撤单成功！'}
```

---

### 10.6 查询账户资产 `query_stock_asset`

```python
tq.query_stock_asset(account_id: int = -1) -> Dict
```

查询指定账户的总资产、余额和持仓市值。

**返回字段：**

| 字段 | 说明 |
|------|------|
| Currency | 币种 |
| Balance | 余额 |
| Cash | 可用余额 |
| Asset | 总资产 |
| MarketValue | 总持仓市值 |

**数据样本：**
```python
{'Currency': '人民币', 'Balance': '30234.070', 'Cash': '30234.070',
 'Asset': '1233041.070', 'MarketValue': '1201690.000', 'ErrorId': '0'}
```

---


### 示例9：交易接口完整流程

```python
from tqcenter import tq, tqconst
tq.initialize(__file__)

# 获取账户句柄（须先在客户端登录）
account_id = tq.stock_account(account="1190008847", account_type="STOCK")
print(f"账户句柄: {account_id}")  # ≥0 有效

# 查询持仓
positions = tq.query_stock_positions(account_id=account_id)
for pos in positions:
    print(f"{pos['Code']}: 成本价={pos['Cbj']}, 总持仓={pos['TotalVol']}")

# 查询委托
orders = tq.query_stock_orders(account_id=account_id, stock_code="")
print(f"当日委托: {orders}")

# 下单（自填价买入）
result = tq.order_stock(
    account_id=account_id,
    stock_code="688318.SH",
    order_type=tqconst.STOCK_BUY,
    order_volume=100,
    price_type=tqconst.PRICE_MY,
    price=130.0
)
print(result)  # {'ErrorId': '0', 'Msg': '已发送信号至客户端，待用户确认！', 'Value': 1}

tq.close()
```

---
