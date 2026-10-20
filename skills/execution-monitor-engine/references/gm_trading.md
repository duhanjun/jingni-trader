# 掘金量化（GM）交易接口参考（实盘交易）

> **来源**：`core/skills/jingni-tech/jingni-trader/skills/data-engine/references/gm_data.md` 的交易相关章节。
>
> **用途**：本文件归集 GM（掘金量化）**实盘交易**相关能力——账户/委托/回报/资金/持仓/绩效等交易数据结构、债券与基金交易函数、交易事件回调，服务于 `execution-monitor-engine`（实盘交易监控）技能。
> **数据获取类内容**（行情/财务/枚举/变量/动态参数/标的池/基本函数/其他函数/其他事件/错误码）保留在 `data-engine/references/gm_data.md`，不在此文件中。

---

## 目录

- [一、交易类数据结构](#一-交易类数据结构)
- [二、债券交易函数](#二-债券交易函数)
- [三、基金交易函数](#三-基金交易函数)
- [四、交易事件](#四-交易事件)



## 一、交易类数据结构
### 交易类

#### Account - 账户对象

|属性|类型|说明|
|---|---|---|
|id|str|账户 id，实盘时用于指定交易账户|
|cash|dict|[资金字典](https://www.myquant.cn/docs2/sdk/python/%E6%95%B0%E6%8D%AE%E7%BB%93%E6%9E%84.html#cash-%E8%B5%84%E9%87%91%E5%AF%B9%E8%B1%A1)|
|positions(symbol='', side=None)|list|[持仓情况](https://www.myquant.cn/docs2/sdk/python/%E6%95%B0%E6%8D%AE%E7%BB%93%E6%9E%84.html#position-%E6%8C%81%E4%BB%93%E5%AF%B9%E8%B1%A1) 列表, 默认全部持仓, 可根据单一 symbol（类型 str）, \[side\](/sdk/python/枚举常量.html#PositionSide - 持仓方向 "PositionSide - 持仓方向") 参数可缩小查询范围|
|position(symbol, side)|dict|[持仓情况](https://www.myquant.cn/docs2/sdk/python/%E6%95%B0%E6%8D%AE%E7%BB%93%E6%9E%84.html#position-%E6%8C%81%E4%BB%93%E5%AF%B9%E8%B1%A1) 查询指定单一 symbol（类型 str）及持仓方向的持仓情况|
|status|dict|[交易账户状态](https://www.myquant.cn/docs2/sdk/python/%E6%9E%9A%E4%B8%BE%E5%B8%B8%E9%87%8F.html#accountstatus%E4%BA%A4%E6%98%93%E8%B4%A6%E6%88%B7%E7%8A%B6%E6%80%81) 查询交易账户连接状态|

#### Order - 委托对象

|属性|类型|说明|
|---|---|---|
|strategy\_id|str|策略 ID|
|account\_id|str|账号 ID|
|account\_name|str|账户登录名|
|cl\_ord\_id|str|委托客户端 ID，下单生成，固定不变（掘金维护，下单唯一标识）|
|order\_id|str|委托柜台 ID（系统字段，下单不会立刻生成，委托报到柜台才会生成）|
|ex\_ord\_id|str|委托交易所 ID（系统字段，下单不会立刻生成，委托报到柜台才会生成）|
|algo\_order\_id|str|算法单 ID|
|symbol|str|标的代码|
|status|int|委托状态 取值参考 [OrderStatus](https://www.myquant.cn/docs2/sdk/python/%E6%9E%9A%E4%B8%BE%E5%B8%B8%E9%87%8F.html#orderstatus%E5%A7%94%E6%89%98%E7%8A%B6%E6%80%81)|
|side|int|买卖方向 取值参考 [OrderSide](https://www.myquant.cn/docs2/sdk/python/%E6%9E%9A%E4%B8%BE%E5%B8%B8%E9%87%8F.html#orderside%E5%A7%94%E6%89%98%E6%96%B9%E5%90%91)|
|position\_effect|int|开平标志 取值参考 [PositionEffect](https://www.myquant.cn/docs2/sdk/python/%E6%9E%9A%E4%B8%BE%E5%B8%B8%E9%87%8F.html#positioneffect%E5%BC%80%E5%B9%B3%E4%BB%93%E7%B1%BB%E5%9E%8B)|
|position\_side|int|持仓方向 取值参考 [PositionSide](https://www.myquant.cn/docs2/sdk/python/%E6%9E%9A%E4%B8%BE%E5%B8%B8%E9%87%8F.html#positionside%E6%8C%81%E4%BB%93%E6%96%B9%E5%90%91)|
|order\_type|int|委托类型 取值参考 [OrderType](https://www.myquant.cn/docs2/sdk/python/%E6%9E%9A%E4%B8%BE%E5%B8%B8%E9%87%8F.html#ordertype%E5%A7%94%E6%89%98%E7%B1%BB%E5%9E%8B)|
|order\_duration|int|委托时间属性|
|order\_qualifier|int|委托成交属性|
|order\_business|int|委托业务属性 取值参考 [OrderBusiness](https://www.myquant.cn/docs2/sdk/python/%E6%9E%9A%E4%B8%BE%E5%B8%B8%E9%87%8F.html#orderbusiness%E5%A7%94%E6%89%98%E4%B8%9A%E5%8A%A1%E7%B1%BB%E5%9E%8B)|
|order\_style|int|委托风格属性 取值参考 [OrderStyle](https://www.myquant.cn/docs2/sdk/python/%E6%9E%9A%E4%B8%BE%E5%B8%B8%E9%87%8F.html#orderstyle%E5%A7%94%E6%89%98%E9%A3%8E%E6%A0%BC)|
|ord\_rej\_reason|int|委托拒绝原因 取值参考 [OrderRejectReason](https://www.myquant.cn/docs2/sdk/python/%E6%9E%9A%E4%B8%BE%E5%B8%B8%E9%87%8F.html#orderrejectreason%E8%AE%A2%E5%8D%95%E6%8B%92%E7%BB%9D%E5%8E%9F%E5%9B%A0)|
|ord\_rej\_reason\_detail|str|委托拒绝原因描述|
|position\_src|int|头寸来源（系统字段）|
|volume|int|委托量|
|price|float|委托价格|
|value|int|委托额|
|percent|float|委托百分比|
|target\_volume|int|委托目标量|
|target\_value|int|委托目标额|
|target\_percent|float|委托目标百分比|
|filled\_volume|int|已成量 （一笔委托对应多笔成交为累计值）|
|filled\_vwap|float|已成均价，公式为`(price*(1+backtest_slippage_ratio))` （期货实盘不支持）|
|filled\_amount|float|已成金额，公式为`(filled_volume*filled_vwap)` （期货实盘不支持）|
|filled\_commission|float|已成手续费，（实盘不支持）|
|created\_at|datetime.datetime|委托创建时间|
|updated\_at|datetime.datetime|委托更新时间|
|origin\_product|str|产品编码|
|origin\_module|str|委托来源，APPUI：终端界面下单，FILE：文件单，API：策略程序化下单，ALGO：算法服务自动委托|

#### ExecRpt - 回报对象

|属性|类型|说明|
|---|---|---|
|strategy\_id|str|策略 ID|
|account\_id|str|账号 ID|
|account\_name|str|账户登录名|
|cl\_ord\_id|str|委托客户端 ID|
|order\_id|str|柜台委托 ID|
|exec\_id|str|交易所成交 ID|
|symbol|str|委托标的|
|side|int|买卖方向 取值参考 [OrderSide](https://www.myquant.cn/docs2/sdk/python/%E6%9E%9A%E4%B8%BE%E5%B8%B8%E9%87%8F.html#orderside%E5%A7%94%E6%89%98%E6%96%B9%E5%90%91)|
|position\_effect|int|开平标志 取值参考 [PositionEffect](https://www.myquant.cn/docs2/sdk/python/%E6%9E%9A%E4%B8%BE%E5%B8%B8%E9%87%8F.html#positioneffect%E5%BC%80%E5%B9%B3%E4%BB%93%E7%B1%BB%E5%9E%8B)|
|order\_business|int|委托业务属性 [OrderBusiness](https://www.myquant.cn/docs2/sdk/python/%E6%9E%9A%E4%B8%BE%E5%B8%B8%E9%87%8F.html#orderbusiness%E5%A7%94%E6%89%98%E4%B8%9A%E5%8A%A1%E5%B1%9E%E6%80%A7)|
|ord\_rej\_reason|int|委托拒绝原因 取值参考 [OrderRejectReason](https://www.myquant.cn/docs2/sdk/python/%E6%9E%9A%E4%B8%BE%E5%B8%B8%E9%87%8F.html#orderrejectreason%E8%AE%A2%E5%8D%95%E6%8B%92%E7%BB%9D%E5%8E%9F%E5%9B%A0)|
|ord\_rej\_reason\_detail|str|委托拒绝原因描述|
|exec\_type|int|执行回报类型 取值参考 [ExecType](https://www.myquant.cn/docs2/sdk/python/%E6%9E%9A%E4%B8%BE%E5%B8%B8%E9%87%8F.html#exectype%E6%89%A7%E8%A1%8C%E5%9B%9E%E6%8A%A5%E7%B1%BB%E5%9E%8B)|
|price|float|成交价格|
|volume|int|成交量|
|amount|float|成交金额|
|cost|float|成交成本金额（仅期货实盘支持，股票实盘不支持）|
|created\_at|datetime.datetime|回报创建时间|

#### Cash - 资金对象

|属性|类型|说明|
|---|---|---|
|account\_id|str|账号 ID|
|account\_name|str|账户登录名|
|currency|int|币种|
|nav|float|总资产|
|fpnl|float|浮动盈亏|
|frozen|float|持仓占用资金 （仅期货实盘支持，股票实盘不支持）|
|order\_frozen|float|冻结资金|
|available|float|可用资金|
|market\_value|float|市值|
|balance|float|资金余额|
|created\_at|datetime.datetime|资金初始时间|
|updated\_at|datetime.datetime|资金变更时间|

#### Position - 持仓对象

|属性|类型|说明|
|---|---|---|
|account\_id|str|账号 ID|
|account\_name|str|账户登录名|
|symbol|str|标的代码|
|side|int|持仓方向 取值参考 [PositionSide](https://www.myquant.cn/docs2/sdk/python/%E6%9E%9A%E4%B8%BE%E5%B8%B8%E9%87%8F.html#positionside%E6%8C%81%E4%BB%93%E6%96%B9%E5%90%91)|
|volume|int|总持仓量; 如果要得到昨持仓量，公式为 `(volume - volume_today)`|
|volume\_today|int|今日买入量|
|market\_value|float|持仓市值|
|vwap|float|持仓均价 `new_vwap=((position.vwap * position.volume)+(trade.volume*trade.price))/(position.volume+trade.volume)` （实盘时，期货跨天持仓，会自动变成昨结价，仿真是开仓均价）|
|vwap\_open|float|开仓均价（期货适用，实盘适用）|
|vwap\_diluted|float|摊薄成本（股票适用，实盘适用）|
|amount|float|持仓额 `(volume*vwap*multiplier)`|
|price|float|当前行情价格（回测时值为 0）|
|fpnl|float|持仓浮动盈亏 `((price - vwap) * volume * multiplier)` （基于效率的考虑，回测模式 fpnl 只有仓位变化时或者一天更新一次,仿真模式 3s 更新一次, 回测的 price 为当天的收盘价） （根据持仓均价计算）|
|fpnl\_open|float|浮动盈亏（期货适用， 根据开仓均价计算）|
|fpnl\_diluted|float|摊薄浮动盈亏（股票适用，实盘适用）|
|cost|float|持仓成本 `(vwap * volume * multiplier * margin_ratio)`|
|order\_frozen|int|挂单冻结仓位|
|order\_frozen\_today|int|挂单冻结今仓仓位(仅上期所和上海能源交易所标的支持)|
|available|int|非挂单冻结仓位 ，公式为`(volume - order_frozen)`; 如果要得到可平昨仓位，公式为 `(available - available_today`(仅适用于期货)|
|available\_today|int|非挂单冻结今仓位，公式为 `(volume_today - order_frozen_today)`(仅上期所和上海能源交易所标的支持)|
|available\_now|int|当前可用仓位|
|credit\_position\_sellable\_volume|int|可卖担保品数|
|created\_at|datetime.datetime|建仓时间 （实盘不支持）|
|updated\_at|datetime.datetime|仓位变更时间 （实盘不支持）|

#### Indicator - 绩效指标对象

|属性|类型|说明|
|---|---|---|
|account\_id|str|账号 ID|
|pnl\_ratio|float|累计收益率 (pnl/cum\_inout)|
|pnl\_ratio\_annual|float|年化收益率 (pnl\_ratio/自然天数\*365)|
|sharp\_ratio|float|夏普比率 （\[E(Rp)-Rf\]/δp\*sqrt(250),E(Rp) = mean(pnl\_ratio),Rf = 0,δp = std(pnl\_ratio) )|
|max\_drawdown|float|最大回撤 max\_drawdown=max（Di-Dj）/Di；D 为某一天的净值（j>i)|
|risk\_ratio|float|风险比率 （持仓市值/nav）|
|calmar\_ratio|float|卡玛比率 年化收益率/最大回撤|
|open\_count|int|开仓次数|
|close\_count|int|平仓次数|
|win\_count|int|盈利次数（平仓价格大于持仓均价 vwap 的次数）|
|lose\_count|int|亏损次数 （平仓价格小于或者等于持仓均价 vwap 的次数）|
|win\_ratio|float|胜率 (win\_count / (win\_count + lose\_count))|
|created\_at|datetime.datetime|指标创建时间|
|updated\_at|datetime.datetime|指标变更时间|

#### algoOrder - 算法委托母单对象

|属性|类型|说明|
|---|---|---|
|strategy\_id|str|策略 ID|
|account\_id|str|账号 ID|
|account\_name|str|账户登录名|
|cl\_ord\_id|str|委托客户端 ID，下单生成，固定不变（掘金维护，下单唯一标识）|
|order\_id|str|委托柜台 ID（系统字段，下单不会立刻生成，委托报到柜台才会生成）|
|ex\_ord\_id|str|委托交易所 ID（系统字段，下单不会立刻生成，委托报到柜台才会生成）|
|symbol|str|标的代码|
|status|int|委托状态 取值参考 [OrderStatus](https://www.myquant.cn/docs2/sdk/python/%E6%9E%9A%E4%B8%BE%E5%B8%B8%E9%87%8F.html#orderstatus%E5%A7%94%E6%89%98%E7%8A%B6%E6%80%81)|
|side|int|买卖方向 取值参考 [OrderSide](https://www.myquant.cn/docs2/sdk/python/%E6%9E%9A%E4%B8%BE%E5%B8%B8%E9%87%8F.html#orderside%E5%A7%94%E6%89%98%E6%96%B9%E5%90%91)|
|position\_effect|int|开平标志 取值参考 [PositionEffect](https://www.myquant.cn/docs2/sdk/python/%E6%9E%9A%E4%B8%BE%E5%B8%B8%E9%87%8F.html#positioneffect%E5%BC%80%E5%B9%B3%E4%BB%93%E7%B1%BB%E5%9E%8B)|
|position\_side|int|持仓方向 取值参考 [PositionSide](https://www.myquant.cn/docs2/sdk/python/%E6%9E%9A%E4%B8%BE%E5%B8%B8%E9%87%8F.html#positionside%E6%8C%81%E4%BB%93%E6%96%B9%E5%90%91)|
|order\_type|int|委托类型 取值参考 [OrderType](https://www.myquant.cn/docs2/sdk/python/%E6%9E%9A%E4%B8%BE%E5%B8%B8%E9%87%8F.html#ordertype%E5%A7%94%E6%89%98%E7%B1%BB%E5%9E%8B)|
|order\_duration|int|委托时间属性|
|order\_qualifier|int|委托成交属性|
|order\_business|int|委托业务属性 取值参考 [OrderBusiness](https://www.myquant.cn/docs2/sdk/python/%E6%9E%9A%E4%B8%BE%E5%B8%B8%E9%87%8F.html#orderbusiness%E5%A7%94%E6%89%98%E4%B8%9A%E5%8A%A1%E7%B1%BB%E5%9E%8B)|
|order\_style|int|委托风格属性 取值参考 [OrderStyle](https://www.myquant.cn/docs2/sdk/python/%E6%9E%9A%E4%B8%BE%E5%B8%B8%E9%87%8F.html#orderstyle%E5%A7%94%E6%89%98%E9%A3%8E%E6%A0%BC)|
|ord\_rej\_reason|int|委托拒绝原因 取值参考 [OrderRejectReason](https://www.myquant.cn/docs2/sdk/python/%E6%9E%9A%E4%B8%BE%E5%B8%B8%E9%87%8F.html#orderrejectreason%E8%AE%A2%E5%8D%95%E6%8B%92%E7%BB%9D%E5%8E%9F%E5%9B%A0)|
|ord\_rej\_reason\_detail|str|委托拒绝原因描述|
|position\_src|int|头寸来源（系统字段）|
|volume|int|委托量|
|price|float|委托价格|
|value|int|委托额|
|percent|float|委托百分比|
|target\_volume|int|委托目标量|
|target\_value|int|委托目标额|
|target\_percent|float|委托目标百分比|
|filled\_volume|int|已成量 （一笔委托对应多笔成交为累计值）|
|filled\_vwap|float|已成均价，公式为`(price*(1+backtest_slippage_ratio))` （期货实盘不支持）|
|filled\_amount|float|已成金额，公式为`(filled_volume*filled_vwap)` （期货实盘不支持）|
|filled\_commission|float|已成手续费，（实盘不支持）|
|created\_at|datetime.datetime|委托创建时间|
|updated\_at|datetime.datetime|委托更新时间|
|algo\_name|str|算法名称|
|algo\_params|dict|算法参数|
|algo\_status|int|算法单状态 取值参考 [AlgoOrderStatus](https://www.myquant.cn/docs2/sdk/python/%E6%9E%9A%E4%B8%BE%E5%B8%B8%E9%87%8F.html#algoorderstatus%E7%AE%97%E6%B3%95%E5%8D%95%E7%8A%B6%E6%80%81)|
|algo\_comment|str|算法单备注|
|origin\_product|str|产品编码|
|origin\_module|str|委托来源，APPUI：终端界面下单，FILE：文件单，API：策略程序化下单，ALGO：算法服务自动委托|

> 上次更新: 4/24/2026, 4:36:06 PM

---


## 二、债券交易函数
### 债券交易函数

> 掘金量化支持中心，提供量化学习、答疑、指引等大量文档，包括掘金量化快速入门、操作指引、Python SDK内容、C++ SDK内容、C# SDK内容、Matlab SDK内容、基础数据、行情数据、量化数据、常见问题、量化工具等文档

来源：<https://www.myquant.cn/docs2/sdk/python/API%E4%BB%8B%E7%BB%8D/%E5%80%BA%E5%88%B8%E4%BA%A4%E6%98%93%E5%87%BD%E6%95%B0.html>

#### 债券交易函数

#### `bond_reverse_repurchase_agreement` - 国债逆回购

仅在**实盘**中可以使用

**参数：**

|参数名|类型|说明|
|---|---|---|
|symbol|str|标的代码|
|volume|int|认购数量|
|price|float|价格|
|order\_type|int|委托类型|
|account\_id|str|账户 ID，不指定则使用默认账户|

返回值 `List[Dict]`

**注意：**

逆回购 1 张为 100 元。最少交易 10 张。且数量必须是 10 张的整数倍，也即一千元一个单位的买。

#### `bond_convertible_call` - 可转债转股

仅在**实盘**中可以使用

**参数：**

|参数名|类型|说明|
|---|---|---|
|symbol|str|标的代码|
|volume|int|认购数量|
|price|float|价格|
|account\_id|str|账户 ID，不指定则使用默认账户|

返回值 `List[Dict[Text, Any]]`

#### `bond_convertible_put` - 可转债回售

仅在**实盘**中可以使用

**参数：**

|参数名|类型|说明|
|---|---|---|
|symbol|str|标的代码|
|volume|int|认购数量|
|price|float|价格|
|account\_id|str|账户 ID，不指定则使用默认账户|

返回值 `List[Dict[Text, Any]]`

#### `bond_convertible_put_cancel` - 可转债回售撤销

仅在**实盘**中可以使用

**参数：**

|参数名|类型|说明|
|---|---|---|
|symbol|str|标的代码|
|volume|int|认购数量|
|account\_id|str|账户 ID，不指定则使用默认账户|

返回值 `List[Dict[Text, Any]]`

> 上次更新: 11/26/2024, 3:44:16 PM


## 三、基金交易函数
### 基金交易函数

> 掘金量化支持中心，提供量化学习、答疑、指引等大量文档，包括掘金量化快速入门、操作指引、Python SDK内容、C++ SDK内容、C# SDK内容、Matlab SDK内容、基础数据、行情数据、量化数据、常见问题、量化工具等文档

来源：<https://www.myquant.cn/docs2/sdk/python/API%E4%BB%8B%E7%BB%8D/%E5%9F%BA%E9%87%91%E4%BA%A4%E6%98%93%E5%87%BD%E6%95%B0.html>

#### 基金交易函数

#### `fund_etf_buy` - ETF 申购

仅在**实盘**中可以使用

**参数：**

|参数名|类型|说明|
|---|---|---|
|symbol|str|标的代码|
|volume|int|申购数量|
|price|float|申购价格|
|account\_id|str|账户 ID，不指定则使用默认账户|

返回值 `List[Dict]`

#### `fund_etf_redemption` - ETF 赎回

仅在**实盘**中可以使用

**参数：**

|参数名|类型|说明|
|---|---|---|
|symbol|str|标的代码|
|volume|int|赎回数量|
|price|float|赎回价格|
|account\_id|str|账户 ID，不指定则使用默认账户|

返回值 `List[Dict]`

#### `fund_subscribing` - 基金认购

仅在**实盘**中可以使用

**参数：**

|参数名|类型|说明|
|---|---|---|
|symbol|str|标的代码|
|volume|int|认购数量|
|account\_id|str|账户 ID，不指定则使用默认账户|

返回值 `List[Dict]`

#### `fund_buy` - 基金申购

仅在**实盘**中可以使用

**参数：**

|参数名|类型|说明|
|---|---|---|
|symbol|str|标的代码|
|volume|int|申购数量|
|account\_id|str|账户 ID，不指定则使用默认账户|

返回值 `List[Dict]`

#### `fund_redemption` - 基金赎回

仅在**实盘**中可以使用

**参数：**

|参数名|类型|说明|
|---|---|---|
|symbol|str|标的代码|
|volume|int|认购数量|
|account\_id|str|账户 ID，不指定则使用默认账户|

返回值 `List[Dict]`

> 上次更新: 8/19/2024, 5:06:14 PM


## 四、交易事件
### 交易事件

> 掘金量化支持中心，提供量化学习、答疑、指引等大量文档，包括掘金量化快速入门、操作指引、Python SDK内容、C++ SDK内容、C# SDK内容、Matlab SDK内容、基础数据、行情数据、量化数据、常见问题、量化工具等文档

来源：<https://www.myquant.cn/docs2/sdk/python/API%E4%BB%8B%E7%BB%8D/%E4%BA%A4%E6%98%93%E4%BA%8B%E4%BB%B6.html>

#### 交易事件

#### `on_order_status` - 委托状态更新事件

响应委托状态更新事件，下单后及委托状态更新时被触发。

**注意：**

**1.** 撤单拒绝，会推送撤单委托的最终状态。

**2.** 回测模式下，交易事件顺序与实时模式一致，委托状态 待报 和 已报 是虚拟状态，不会更新持仓和资金。已成状态后才会更新持仓和资金。

**函数原型：**

**参数：**

|参数名|类型|说明|
|---|---|---|
|context|[context](https://www.myquant.cn/docs2/sdk/python/%E5%8F%98%E9%87%8F%E7%BA%A6%E5%AE%9A.html#context-%E4%B8%8A%E4%B8%8B%E6%96%87%E5%AF%B9%E8%B1%A1)|上下文|
|order|[order 对象](https://www.myquant.cn/docs2/sdk/python/%E6%95%B0%E6%8D%AE%E7%BB%93%E6%9E%84.html#order-%E5%A7%94%E6%89%98%E5%AF%B9%E8%B1%A1)|委托|

**示例：1**

**输出：**

**示例：2**

**输出：**

#### `on_execution_report` - 委托执行回报事件

响应委托被执行事件，委托成交或者撤单拒绝后被触发。

**注意：**

**1.** 撤单拒绝后，会推送撤单拒绝执行回报，可以根据 exec\_id 区分

**函数原型：**

**参数：**

|参数名|类型|说明|
|---|---|---|
|context|[context](https://www.myquant.cn/docs2/sdk/python/%E5%8F%98%E9%87%8F%E7%BA%A6%E5%AE%9A.html#context-%E4%B8%8A%E4%B8%8B%E6%96%87%E5%AF%B9%E8%B1%A1)|上下文|
|execrpt|[execrpt](https://www.myquant.cn/docs2/sdk/python/sdk/python/%E6%95%B0%E6%8D%AE%E7%BB%93%E6%9E%84.html#execrpt-%E5%9B%9E%E6%8A%A5%E5%AF%B9%E8%B1%A1)|回报|

**示例：**

**输出：**

#### `on_account_status` - 交易账户状态更新事件

响应交易账户状态更新事件，交易账户状态变化时被触发。

**函数原型：**

**参数：**

|参数名|类型|说明|
|---|---|---|
|context|[context](https://www.myquant.cn/docs2/sdk/python/%E5%8F%98%E9%87%8F%E7%BA%A6%E5%AE%9A.html#context-%E4%B8%8A%E4%B8%8B%E6%96%87%E5%AF%B9%E8%B1%A1)|上下文|
|account|[account](https://www.myquant.cn/docs2/sdk/python/%E6%95%B0%E6%8D%AE%E7%BB%93%E6%9E%84.html#account-%E8%B4%A6%E6%88%B7%E5%AF%B9%E8%B1%A1), 包含 account\_id(账户 id), account\_name(账户名),status([账户状态](https://www.myquant.cn/docs2/sdk/python/%E6%9E%9A%E4%B8%BE%E5%B8%B8%E9%87%8F.html#AccountStatus%E4%BA%A4%E6%98%93%E8%B4%A6%E6%88%B7%E7%8A%B6%E6%80%81))|交易账户状态对象，仅响应 已连接，已登录，已断开 和 错误 事件。|

**示例：**

**输出：**

> 上次更新: 8/1/2025, 5:29:50 PM

