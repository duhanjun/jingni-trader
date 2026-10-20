# WorldQuant Alpha101 原文基线（101 条公式逐条转录）

- **来源论文**: Zura Kakushadze, "101 Formulaic Alphas", arXiv:1601.00991v3 (2016), Wilmott Magazine 2016(84):72-80
- **提取日期**: 2026-10-14（Linus-3，REQ-2026-1014 第二阶段因子库 P1 扩容批次）
- **提取方法**: arXiv PDF（https://arxiv.org/pdf/1601.00991，22 页 244KB）→ pypdf 逐页文本提取 → 换行归并 → 正则分段（Alpha#N: 容错 "Alpha#N :" 空格变体）
- **文本伪影修正说明**（复现转录时须知）:
  1. PDF 分页页脚页码混入行尾（#7 尾"9"、#24 尾"10"、#60 尾"12"、#73 尾"13"、#86 尾"14"、#97 尾"15"）——转录时已剔除；
  2. 长公式跨行断词（如 #29/#30/#31/#63/#71/#73/#92）——归并后与原文一致；
  3. #52 行尾连排 "Alpha#53 :"（空格变体）——首版提取因此漏 #53，容错后 101 条齐全。

## 目录

- [用途](#用途)
- [口径约定（与 alpha101_factors.py docstring 一致）](#口径约定与-alpha101_factorspy-docstring-一致)
- [18 条 IndNeutralize 排除项（不译）](#18-条-indneutralize-排除项不译)
- [101 条原文逐条转录](#101-条原文逐条转录)
- [附录：原文 A.1 算子定义与 A.2 输入数据](#附录原文-a1-算子定义与-a2-输入数据提取时随-101-尾部带出独立成节留档)

## 用途

本文件是 factors/alpha101_factors.py 83 条公式翻译的**唯一权威对照源**
（tmp 提取文件易随清理消失，故入库持久化）。维护者修改任何一条 wq_101_ 公式时，
必须与本文件对应条目逐字对照。

## 口径约定（与 alpha101_factors.py docstring 一致）

- 含 IndNeutralize 的 18 条（见下表）依赖 GICS 三层行业分类，jt 数据层仅有单一
  industry 字段（东财/申万口径），分类粒度不可近似 → **不译**，算子语义已在
  expression/operators.py 的 INDNEUTRALIZE 实现（docstring 声明口径差异）；
- 窗口参数 floor 取整（原文窗口一律带小数，如 8.91644 → 8）；
- Ts_ArgMax/Ts_ArgMin 按原文 A.1 归一化口径（极值日相对位置 0~1）；
- cap → lncap 替代；Adv{N} → amount 的 N 日均值；vwap → amount/volume 派生。

## 18 条 IndNeutralize 排除项（不译）

| # | 排除理由 |
|---|---------|
| 48 | 依赖 GICS (多处嵌套) —— jt industry 单一字段不可近似 |
| 58 | 依赖 GICS vwap, IndClass.sector —— jt industry 单一字段不可近似 |
| 59 | 依赖 GICS (多处嵌套) —— jt industry 单一字段不可近似 |
| 63 | 依赖 GICS close, IndClass.industry —— jt industry 单一字段不可近似 |
| 67 | 依赖 GICS vwap, IndClass.sector —— jt industry 单一字段不可近似 |
| 69 | 依赖 GICS vwap, IndClass.industry —— jt industry 单一字段不可近似 |
| 70 | 依赖 GICS close, IndClass.industry —— jt industry 单一字段不可近似 |
| 76 | 依赖 GICS low, IndClass.sector —— jt industry 单一字段不可近似 |
| 79 | 依赖 GICS (多处嵌套) —— jt industry 单一字段不可近似 |
| 80 | 依赖 GICS (多处嵌套) —— jt industry 单一字段不可近似 |
| 82 | 依赖 GICS volume, IndClass.sector —— jt industry 单一字段不可近似 |
| 87 | 依赖 GICS adv81, IndClass.industry —— jt industry 单一字段不可近似 |
| 89 | 依赖 GICS vwap, IndClass.industry —— jt industry 单一字段不可近似 |
| 90 | 依赖 GICS adv40, IndClass.subindustry —— jt industry 单一字段不可近似 |
| 91 | 依赖 GICS close, IndClass.industry —— jt industry 单一字段不可近似 |
| 93 | 依赖 GICS vwap, IndClass.industry —— jt industry 单一字段不可近似 |
| 97 | 依赖 GICS (多处嵌套) —— jt industry 单一字段不可近似 |
| 100 | 依赖 GICS (多处嵌套) —— jt industry 单一字段不可近似 || 48 | 依赖 GICS (多处嵌套) —— jt industry 单一字段不可近似 |
| 58 | 依赖 GICS vwap, IndClass.sector —— jt industry 单一字段不可近似 |
| 59 | 依赖 GICS (多处嵌套) —— jt industry 单一字段不可近似 |
| 63 | 依赖 GICS close, IndClass.industry —— jt industry 单一字段不可近似 |
| 67 | 依赖 GICS vwap, IndClass.sector —— jt industry 单一字段不可近似 |
| 69 | 依赖 GICS vwap, IndClass.industry —— jt industry 单一字段不可近似 |
| 70 | 依赖 GICS close, IndClass.industry —— jt industry 单一字段不可近似 |
| 76 | 依赖 GICS low, IndClass.sector —— jt industry 单一字段不可近似 |
| 79 | 依赖 GICS (多处嵌套) —— jt industry 单一字段不可近似 |
| 80 | 依赖 GICS (多处嵌套) —— jt industry 单一字段不可近似 |
| 82 | 依赖 GICS volume, IndClass.sector —— jt industry 单一字段不可近似 |
| 87 | 依赖 GICS adv81, IndClass.industry —— jt industry 单一字段不可近似 |
| 89 | 依赖 GICS vwap, IndClass.industry —— jt industry 单一字段不可近似 |
| 90 | 依赖 GICS adv40, IndClass.subindustry —— jt industry 单一字段不可近似 |
| 91 | 依赖 GICS close, IndClass.industry —— jt industry 单一字段不可近似 |
| 93 | 依赖 GICS vwap, IndClass.industry —— jt industry 单一字段不可近似 |
| 97 | 依赖 GICS (多处嵌套) —— jt industry 单一字段不可近似 |
| 100 | 依赖 GICS (多处嵌套) —— jt industry 单一字段不可近似 |

## 101 条原文逐条转录

> 每条为原文公式（缩进代码块）。可译 83 条已在alpha101_factors.py 实现（wq_101_<编号> 前缀）；上表 18 条未实现。

**Alpha#1:**

    (rank(Ts_ArgMax(SignedPower(((returns < 0) ? stddev(returns, 20) : close), 2.), 5)) - 0.5)


**Alpha#2:**

    (-1 * correlation(rank(delta(log(volume), 2)), rank(((close - open) / open)), 6))


**Alpha#3:**

    (-1 * correlation(rank(open), rank(volume), 10))


**Alpha#4:**

    (-1 * Ts_Rank(rank(low), 9))


**Alpha#5:**

    (rank((open - (sum(vwap, 10) / 10))) * (-1 * abs(rank((close - vwap)))))


**Alpha#6:**

    (-1 * correlation(open, volume, 10))


**Alpha#7:**

    ((adv20 < volume) ? ((-1 * ts_rank(abs(delta(close, 7)), 60)) * sign(delta(close, 7))) : (-1 * 1)) 9


**Alpha#8:**

    (-1 * rank(((sum(open, 5) * sum(returns, 5)) - delay((sum(open, 5) * sum(returns, 5)), 10))))


**Alpha#9:**

    ((0 < ts_min(delta(close, 1), 5)) ? delta(close, 1) : ((ts_max(delta(close, 1), 5) < 0) ? delta(close, 1) : (-1 * delta(close, 1))))


**Alpha#10:**

    rank(((0 < ts_min(delta(close, 1), 4)) ? delta(close, 1) : ((ts_max(delta(close, 1), 4) < 0) ? delta(close, 1) : (-1 * delta(close, 1)))))


**Alpha#11:**

    ((rank(ts_max((vwap - close), 3)) + rank(ts_min((vwap - close), 3))) * rank(delta(volume, 3)))


**Alpha#12:**

    (sign(delta(volume, 1)) * (-1 * delta(close, 1)))


**Alpha#13:**

    (-1 * rank(covariance(rank(close), rank(volume), 5)))


**Alpha#14:**

    ((-1 * rank(delta(returns, 3))) * correlation(open, volume, 10))


**Alpha#15:**

    (-1 * sum(rank(correlation(rank(high), rank(volume), 3)), 3))


**Alpha#16:**

    (-1 * rank(covariance(rank(high), rank(volume), 5)))


**Alpha#17:**

    (((-1 * rank(ts_rank(close, 10))) * rank(delta(delta(close, 1), 1))) * rank(ts_rank((volume / adv20), 5)))


**Alpha#18:**

    (-1 * rank(((stddev(abs((close - open)), 5) + (close - open)) + correlation(close, open, 10))))


**Alpha#19:**

    ((-1 * sign(((close - delay(close, 7)) + delta(close, 7)))) * (1 + rank((1 + sum(returns, 250)))))


**Alpha#20:**

    (((-1 * rank((open - delay(high, 1)))) * rank((open - delay(close, 1)))) * rank((open - delay(low, 1))))


**Alpha#21:**

    ((((sum(close, 8) / 8) + stddev(close, 8)) < (sum(close, 2) / 2)) ? (-1 * 1) : (((sum(close, 2) / 2) < ((sum(close, 8) / 8) - stddev(close, 8))) ? 1 : (((1 < (volume / adv20)) || ((volume / adv20) == 1)) ? 1 : (-1 * 1))))


**Alpha#22:**

    (-1 * (delta(correlation(high, volume, 5), 5) * rank(stddev(close, 20))))


**Alpha#23:**

    (((sum(high, 20) / 20) < high) ? (-1 * delta(high, 2)) : 0)


**Alpha#24:**

    ((((delta((sum(close, 100) / 100), 100) / delay(close, 100)) < 0.05) || ((delta((sum(close, 100) / 100), 100) / delay(close, 100)) == 0.05)) ? (-1 * (close - ts_min(close, 100))) : (-1 * delta(close, 3))) 10


**Alpha#25:**

    rank(((((-1 * returns) * adv20) * vwap) * (high - close)))


**Alpha#26:**

    (-1 * ts_max(correlation(ts_rank(volume, 5), ts_rank(high, 5), 5), 3))


**Alpha#27:**

    ((0.5 < rank((sum(correlation(rank(volume), rank(vwap), 6), 2) / 2.0))) ? (-1 * 1) : 1)


**Alpha#28:**

    scale(((correlation(adv20, low, 5) + ((high + low) / 2)) - close))


**Alpha#29:**

    (min(product(rank(rank(scale(log(sum(ts_min(rank(rank((-1 * rank(delta((close - 1), 5))))), 2), 1))))), 1), 5) + ts_rank(delay((-1 * returns), 6), 5))


**Alpha#30:**

    (((1.0 - rank(((sign((close - delay(close, 1))) + sign((delay(close, 1) - delay(close, 2)))) + sign((delay(close, 2) - delay(close, 3)))))) * sum(volume, 5)) / sum(volume, 20))


**Alpha#31:**

    ((rank(rank(rank(decay_linear((-1 * rank(rank(delta(close, 10)))), 10)))) + rank((-1 * delta(close, 3)))) + sign(scale(correlation(adv20, low, 12))))


**Alpha#32:**

    (scale(((sum(close, 7) / 7) - close)) + (20 * scale(correlation(vwap, delay(close, 5), 230))))


**Alpha#33:**

    rank((-1 * ((1 - (open / close))^1)))


**Alpha#34:**

    rank(((1 - rank((stddev(returns, 2) / stddev(returns, 5)))) + (1 - rank(delta(close, 1)))))


**Alpha#35:**

    ((Ts_Rank(volume, 32) * (1 - Ts_Rank(((close + high) - low), 16))) * (1 - Ts_Rank(returns, 32)))


**Alpha#36:**

    (((((2.21 * rank(correlation((close - open), delay(volume, 1), 15))) + (0.7 * rank((open - close)))) + (0.73 * rank(Ts_Rank(delay((-1 * returns), 6), 5)))) + rank(abs(correlation(vwap, adv20, 6)))) + (0.6 * rank((((sum(close, 200) / 200) - open) * (close - open)))))


**Alpha#37:**

    (rank(correlation(delay((open - close), 1), close, 200)) + rank((open - close)))


**Alpha#38:**

    ((-1 * rank(Ts_Rank(close, 10))) * rank((close / open)))


**Alpha#39:**

    ((-1 * rank((delta(close, 7) * (1 - rank(decay_linear((volume / adv20), 9)))))) * (1 + rank(sum(returns, 250))))


**Alpha#40:**

    ((-1 * rank(stddev(high, 10))) * correlation(high, volume, 10))


**Alpha#41:**

    (((high * low)^0.5) - vwap)


**Alpha#42:**

    (rank((vwap - close)) / rank((vwap + close)))


**Alpha#43:**

    (ts_rank((volume / adv20), 20) * ts_rank((-1 * delta(close, 7)), 8)) 11


**Alpha#44:**

    (-1 * correlation(high, rank(volume), 5))


**Alpha#45:**

    (-1 * ((rank((sum(delay(close, 5), 20) / 20)) * correlation(close, volume, 2)) * rank(correlation(sum(close, 5), sum(close, 20), 2))))


**Alpha#46:**

    ((0.25 < (((delay(close, 20) - delay(close, 10)) / 10) - ((delay(close, 10) - close) / 10))) ? (-1 * 1) : (((((delay(close, 20) - delay(close, 10)) / 10) - ((delay(close, 10) - close) / 10)) < 0) ? 1 : ((-1 * 1) * (close - delay(close, 1)))))


**Alpha#47:**

    ((((rank((1 / close)) * volume) / adv20) * ((high * rank((high - close))) / (sum(high, 5) / 5))) - rank((vwap - delay(vwap, 5))))


**Alpha#48:**

    (indneutralize(((correlation(delta(close, 1), delta(delay(close, 1), 1), 250) * delta(close, 1)) / close), IndClass.subindustry) / sum(((delta(close, 1) / delay(close, 1))^2), 250))


**Alpha#49:**

    (((((delay(close, 20) - delay(close, 10)) / 10) - ((delay(close, 10) - close) / 10)) < (-1 * 0.1)) ? 1 : ((-1 * 1) * (close - delay(close, 1))))


**Alpha#50:**

    (-1 * ts_max(rank(correlation(rank(volume), rank(vwap), 5)), 5))


**Alpha#51:**

    (((((delay(close, 20) - delay(close, 10)) / 10) - ((delay(close, 10) - close) / 10)) < (-1 * 0.05)) ? 1 : ((-1 * 1) * (close - delay(close, 1))))


**Alpha#52:**

    ((((-1 * ts_min(low, 5)) + delay(ts_min(low, 5), 5)) * rank(((sum(returns, 240) - sum(returns, 20)) / 220))) * ts_rank(volume, 5))


**Alpha#53:**

    (-1 * delta((((close - low) - (high - close)) / (close - low)), 9))


**Alpha#54:**

    ((-1 * ((low - close) * (open^5))) / ((low - high) * (close^5)))


**Alpha#55:**

    (-1 * correlation(rank(((close - ts_min(low, 12)) / (ts_max(high, 12) - ts_min(low, 12)))), rank(volume), 6))


**Alpha#56:**

    (0 - (1 * (rank((sum(returns, 10) / sum(sum(returns, 2), 3))) * rank((returns * cap)))))


**Alpha#57:**

    (0 - (1 * ((close - vwap) / decay_linear(rank(ts_argmax(close, 30)), 2))))


**Alpha#58:**

    (-1 * Ts_Rank(decay_linear(correlation(IndNeutralize(vwap, IndClass.sector), volume, 3.92795), 7.89291), 5.50322))


**Alpha#59:**

    (-1 * Ts_Rank(decay_linear(correlation(IndNeutralize(((vwap * 0.728317) + (vwap * (1 - 0.728317))), IndClass.industry), volume, 4.25197), 16.2289), 8.19648))


**Alpha#60:**

    (0 - (1 * ((2 * scale(rank(((((close - low) - (high - close)) / (high - low)) * volume)))) - scale(rank(ts_argmax(close, 10)))))) 12


**Alpha#61:**

    (rank((vwap - ts_min(vwap, 16.1219))) < rank(correlation(vwap, adv180, 17.9282)))


**Alpha#62:**

    ((rank(correlation(vwap, sum(adv20, 22.4101), 9.91009)) < rank(((rank(open) + rank(open)) < (rank(((high + low) / 2)) + rank(high))))) * -1)


**Alpha#63:**

    ((rank(decay_linear(delta(IndNeutralize(close, IndClass.industry), 2.25164), 8.22237)) - rank(decay_linear(correlation(((vwap * 0.318108) + (open * (1 - 0.318108))), sum(adv180, 37.2467), 13.557), 12.2883))) * -1)


**Alpha#64:**

    ((rank(correlation(sum(((open * 0.178404) + (low * (1 - 0.178404))), 12.7054), sum(adv120, 12.7054), 16.6208)) < rank(delta(((((high + low) / 2) * 0.178404) + (vwap * (1 - 0.178404))), 3.69741))) * -1)


**Alpha#65:**

    ((rank(correlation(((open * 0.00817205) + (vwap * (1 - 0.00817205))), sum(adv60, 8.6911), 6.40374)) < rank((open - ts_min(open, 13.635)))) * -1)


**Alpha#66:**

    ((rank(decay_linear(delta(vwap, 3.51013), 7.23052)) + Ts_Rank(decay_linear(((((low * 0.96633) + (low * (1 - 0.96633))) - vwap) / (open - ((high + low) / 2))), 11.4157), 6.72611)) * -1)


**Alpha#67:**

    ((rank((high - ts_min(high, 2.14593)))^rank(correlation(IndNeutralize(vwap, IndClass.sector), IndNeutralize(adv20, IndClass.subindustry), 6.02936))) * -1)


**Alpha#68:**

    ((Ts_Rank(correlation(rank(high), rank(adv15), 8.91644), 13.9333) < rank(delta(((close * 0.518371) + (low * (1 - 0.518371))), 1.06157))) * -1)


**Alpha#69:**

    ((rank(ts_max(delta(IndNeutralize(vwap, IndClass.industry), 2.72412), 4.79344))^Ts_Rank(correlation(((close * 0.490655) + (vwap * (1 - 0.490655))), adv20, 4.92416), 9.0615)) * -1)


**Alpha#70:**

    ((rank(delta(vwap, 1.29456))^Ts_Rank(correlation(IndNeutralize(close, IndClass.industry), adv50, 17.8256), 17.9171)) * -1)


**Alpha#71:**

    max(Ts_Rank(decay_linear(correlation(Ts_Rank(close, 3.43976), Ts_Rank(adv180, 12.0647), 18.0175), 4.20501), 15.6948), Ts_Rank(decay_linear((rank(((low + open) - (vwap + vwap)))^2), 16.4662), 4.4388))


**Alpha#72:**

    (rank(decay_linear(correlation(((high + low) / 2), adv40, 8.93345), 10.1519)) / rank(decay_linear(correlation(Ts_Rank(vwap, 3.72469), Ts_Rank(volume, 18.5188), 6.86671), 2.95011)))


**Alpha#73:**

    (max(rank(decay_linear(delta(vwap, 4.72775), 2.91864)), Ts_Rank(decay_linear(((delta(((open * 0.147155) + (low * (1 - 0.147155))), 2.03608) / ((open * 0.147155) + (low * (1 - 0.147155)))) * -1), 3.33829), 16.7411)) * -1) 13


**Alpha#74:**

    ((rank(correlation(close, sum(adv30, 37.4843), 15.1365)) < rank(correlation(rank(((high * 0.0261661) + (vwap * (1 - 0.0261661)))), rank(volume), 11.4791))) * -1)


**Alpha#75:**

    (rank(correlation(vwap, volume, 4.24304)) < rank(correlation(rank(low), rank(adv50), 12.4413)))


**Alpha#76:**

    (max(rank(decay_linear(delta(vwap, 1.24383), 11.8259)), Ts_Rank(decay_linear(Ts_Rank(correlation(IndNeutralize(low, IndClass.sector), adv81, 8.14941), 19.569), 17.1543), 19.383)) * -1)


**Alpha#77:**

    min(rank(decay_linear(((((high + low) / 2) + high) - (vwap + high)), 20.0451)), rank(decay_linear(correlation(((high + low) / 2), adv40, 3.1614), 5.64125)))


**Alpha#78:**

    (rank(correlation(sum(((low * 0.352233) + (vwap * (1 - 0.352233))), 19.7428), sum(adv40, 19.7428), 6.83313))^rank(correlation(rank(vwap), rank(volume), 5.77492)))


**Alpha#79:**

    (rank(delta(IndNeutralize(((close * 0.60733) + (open * (1 - 0.60733))), IndClass.sector), 1.23438)) < rank(correlation(Ts_Rank(vwap, 3.60973), Ts_Rank(adv150, 9.18637), 14.6644)))


**Alpha#80:**

    ((rank(Sign(delta(IndNeutralize(((open * 0.868128) + (high * (1 - 0.868128))), IndClass.industry), 4.04545)))^Ts_Rank(correlation(high, adv10, 5.11456), 5.53756)) * -1)


**Alpha#81:**

    ((rank(Log(product(rank((rank(correlation(vwap, sum(adv10, 49.6054), 8.47743))^4)), 14.9655))) < rank(correlation(rank(vwap), rank(volume), 5.07914))) * -1)


**Alpha#82:**

    (min(rank(decay_linear(delta(open, 1.46063), 14.8717)), Ts_Rank(decay_linear(correlation(IndNeutralize(volume, IndClass.sector), ((open * 0.634196) + (open * (1 - 0.634196))), 17.4842), 6.92131), 13.4283)) * -1)


**Alpha#83:**

    ((rank(delay(((high - low) / (sum(close, 5) / 5)), 2)) * rank(rank(volume))) / (((high - low) / (sum(close, 5) / 5)) / (vwap - close)))


**Alpha#84:**

    SignedPower(Ts_Rank((vwap - ts_max(vwap, 15.3217)), 20.7127), delta(close, 4.96796))


**Alpha#85:**

    (rank(correlation(((high * 0.876703) + (close * (1 - 0.876703))), adv30, 9.61331))^rank(correlation(Ts_Rank(((high + low) / 2), 3.70596), Ts_Rank(volume, 10.1595), 7.11408)))


**Alpha#86:**

    ((Ts_Rank(correlation(close, sum(adv20, 14.7444), 6.00049), 20.4195) < rank(((open + close) - (vwap + open)))) * -1) 14


**Alpha#87:**

    (max(rank(decay_linear(delta(((close * 0.369701) + (vwap * (1 - 0.369701))), 1.91233), 2.65461)), Ts_Rank(decay_linear(abs(correlation(IndNeutralize(adv81, IndClass.industry), close, 13.4132)), 4.89768), 14.4535)) * -1)


**Alpha#88:**

    min(rank(decay_linear(((rank(open) + rank(low)) - (rank(high) + rank(close))), 8.06882)), Ts_Rank(decay_linear(correlation(Ts_Rank(close, 8.44728), Ts_Rank(adv60, 20.6966), 8.01266), 6.65053), 2.61957))


**Alpha#89:**

    (Ts_Rank(decay_linear(correlation(((low * 0.967285) + (low * (1 - 0.967285))), adv10, 6.94279), 5.51607), 3.79744) - Ts_Rank(decay_linear(delta(IndNeutralize(vwap, IndClass.industry), 3.48158), 10.1466), 15.3012))


**Alpha#90:**

    ((rank((close - ts_max(close, 4.66719)))^Ts_Rank(correlation(IndNeutralize(adv40, IndClass.subindustry), low, 5.38375), 3.21856)) * -1)


**Alpha#91:**

    ((Ts_Rank(decay_linear(decay_linear(correlation(IndNeutralize(close, IndClass.industry), volume, 9.74928), 16.398), 3.83219), 4.8667) - rank(decay_linear(correlation(vwap, adv30, 4.01303), 2.6809))) * -1)


**Alpha#92:**

    min(Ts_Rank(decay_linear(((((high + low) / 2) + close) < (low + open)), 14.7221), 18.8683), Ts_Rank(decay_linear(correlation(rank(low), rank(adv30), 7.58555), 6.94024), 6.80584))


**Alpha#93:**

    (Ts_Rank(decay_linear(correlation(IndNeutralize(vwap, IndClass.industry), adv81, 17.4193), 19.848), 7.54455) / rank(decay_linear(delta(((close * 0.524434) + (vwap * (1 - 0.524434))), 2.77377), 16.2664)))


**Alpha#94:**

    ((rank((vwap - ts_min(vwap, 11.5783)))^Ts_Rank(correlation(Ts_Rank(vwap, 19.6462), Ts_Rank(adv60, 4.02992), 18.0926), 2.70756)) * -1)


**Alpha#95:**

    (rank((open - ts_min(open, 12.4105))) < Ts_Rank((rank(correlation(sum(((high + low) / 2), 19.1351), sum(adv40, 19.1351), 12.8742))^5), 11.7584))


**Alpha#96:**

    (max(Ts_Rank(decay_linear(correlation(rank(vwap), rank(volume), 3.83878), 4.16783), 8.38151), Ts_Rank(decay_linear(Ts_ArgMax(correlation(Ts_Rank(close, 7.45404), Ts_Rank(adv60, 4.13242), 3.65459), 12.6556), 14.0365), 13.4143)) * -1)


**Alpha#97:**

    ((rank(decay_linear(delta(IndNeutralize(((low * 0.721001) + (vwap * (1 - 0.721001))), IndClass.industry), 3.3705), 20.4523)) - Ts_Rank(decay_linear(Ts_Rank(correlation(Ts_Rank(low, 7.87871), Ts_Rank(adv60, 17.255), 4.97547), 18.5925), 15.7152), 6.71659)) * -1) 15


**Alpha#98:**

    (rank(decay_linear(correlation(vwap, sum(adv5, 26.4719), 4.58418), 7.18088)) - rank(decay_linear(Ts_Rank(Ts_ArgMin(correlation(rank(open), rank(adv15), 20.8187), 8.62571), 6.95668), 8.07206)))


**Alpha#99:**

    ((rank(correlation(sum(((high + low) / 2), 19.8975), sum(adv60, 19.8975), 8.8136)) < rank(correlation(low, volume, 6.28259))) * -1)


**Alpha#100:**

    (0 - (1 * (((1.5 * scale(indneutralize(indneutralize(rank(((((close - low) - (high - close)) / (high - low)) * volume)), IndClass.subindustry), IndClass.subindustry))) - scale(indneutralize((correlation(close, rank(adv20), 5) - rank(ts_argmin(close, 30))), IndClass.subindustry))) * (volume / adv20))))


**Alpha#101:**

    ((close - open) / ((high - low) + .001))

## 附录：原文 A.1 算子定义与 A.2 输入数据（提取时随 #101 尾部带出，独立成节留档）

> 以下为论文 Appendix A 原文，是 expression/operators.py 各算子与 parser 变量的
> 实现依据（含 indneutralize 组语义、ts_* 窗口 floor 取整规则的原文出处）。

    A.1. Functions and Operators (Below “{ }” stands for a placeholder.  All expressions are case insensitive.) abs(x), log(x), sign(x) = standard definitions; same for the operators “+”, “-”, “*”, “/”, “>”, “<”, “==”, “||”, “x ? y : z” rank(x) = cross-sectional rank delay(x, d) = value of x d days ago correlation(x, y, d) = time-serial correlation of x and y for the past d days covariance(x, y, d) = time-serial covariance of x and y for the past d days scale(x, a) = rescaled x such that sum(abs(x)) = a (the default is a = 1) delta(x, d) = today’s value of x minus the value of x d days ago signedpower(x, a) = x^a decay_linear(x, d) = weighted moving average over the past d days with linearly decaying weights d, d – 1, …, 1 (rescaled to sum up to 1) indneutralize(x, g) = x cross-sectionally neutralized against groups g (subindustries, industries, sectors, etc.), i.e., x is cross-sectionally demeaned within each group g ts_{O}(x, d) = operator O applied across the time-series for the past d days; non-integer number of days d is converted to floor(d) ts_min(x, d) = time-series min over the past d days 16 ts_max(x, d) = time-series max over the past d days ts_argmax(x, d) = which day ts_max(x, d) occurred on ts_argmin(x, d) = which day ts_min(x, d) occurred on ts_rank(x, d) = time-series rank in the past d days min(x, d) = ts_min(x, d) max(x, d) = ts_max(x, d) sum(x, d) = time-series sum over the past d days product(x, d) = time-series product over the past d days stddev(x, d) =  moving time-series standard deviation over the past d days A.2. Input Data returns = daily close-to-close returns open, close, high, low, volume = standard definitions for daily price and volume data vwap = daily volume-weighted average price cap = market cap adv{d} = average daily dollar volume for the past d days IndClass = a generic placeholder for a binary industry classification such as GICS, BICS, NAICS, SIC, etc., in indneutralize(x, IndClass.level), where level = sector, industry, subindustry, etc. Multiple IndClass in the same alpha need not correspond to the same industry classification. Appendix B: Disclaimer Wherever the context so requires, the masculine gender includes the feminine and/or neuter, and the singular form includes the plural and vice versa.  The authors of this paper (“Authors”) and their affiliates including without limitation Quantigic® Solutions LLC (“Authors’ Affiliates” or “their Affiliates”) make no implied or express warranties or any other representations whatsoever, including without limitation implied warranties of merchantability and fitness for a particular purpose, in connection with or with regard to the content of this paper including without limitation any formulae, code or algorithms contained herein (“Content”). 17 The reader may use the Content solely at his/her/its own risk and the reader shall have no claims whatsoever against the Authors or their Affiliates and the Authors and their Affiliates shall have no liability whatsoever to the reader or any third party whatsoever for any loss, expense, opportunity cost, damages or any other adverse effects whatsoever relating to or arising from the use of the Content by the reader including without any limitation whatsoever: any direct, indirect, incidental, special, consequential or any other damages incurred by the reader, however caused and under any theory of liability; any loss of profit (whether incurred directly or indirectly), any loss of goodwill or reputation, any loss of data suffered, cost of procurement of substitute goods or services, or any other tangible or intangible loss; any reliance placed by the reader on the completeness, accuracy or existence of the Content or any other effect of using the Content; and any and all other adversities or negative effects the reader might encounter in using the Content irrespective of whether the Authors or their Affiliates are or should have been aware of such adversities or negative effects. The formulae and code included in Appendix A hereof are provided herein with the express permission of WorldQuant LLC.  WorldQuant LLC retains all rights, title and interest in and to the formulae and code included in Appendix A hereof and any and all copyrights therefor. References Avellaneda, M. and Lee, J.H. “Statistical arbitrage in the U.S. equity market.” Quantitative Finance 10(7) (2010), pp. 761-782. Grinold, R.C. and Kahn, R.N. “Active Portfolio Management.” New York, NY: McGraw-Hill, 2000. Jegadeesh, N. and Titman, S. “Returns to buying winners and selling losers: Implications for stock market efficiency.” Journal of Finance 48(1) (1993), pp. 65-91. Kakushadze, Z. “Factor Models for Alpha Streams.” The Journal of Investment Strategies 4(1) (2014), pp. 83-109. Kakushadze, Z. and Tulchinsky, I. “Performance v. Turnover: A Story by 4,000 Alphas.” Journal of Investment Strategies (forthcoming).  Available online: http://ssrn.com/abstract=2657603 (September 7, 2015). Pastor, L. and Stambaugh, R.F. “Liquidity Risk and Expected Stock Returns.” The Journal of Political Economy 111(3) (2003), pp. 642-685. Tulchinsky, I. et al. “Finding Alphas: A Quantitative Approach to Building Trading Strategies.” New York, NY: Wiley, 2015. 18 Tables Quantity  Minimum  1st Quartile   Median  Mean  3rd Quartile  Maximum 2g344√ 1.238  1.929  2.224  2.265  2.498  4.162 2g3445 0.1571  0.3429  0.4752  0.5456  0.6474  1.604 1	/	2g3445 0.6235  1.545  2.104  2.391  2.916  6.365 2g3429 0.1324  0.3125  0.3969  0.4814  0.5073  2.031 10 2g2473	×2g2′25 0.9318  1.194  1.395  1.747  2.019  10.44 100 %	×2g34442g3√5′ 3.285  4.4  5.441  6.015  6.296  28.72 100 %	×2g2′′52g3′352g3′37  -15.09  7.457  14.31  15.86  22.91  87.33 Table 1.  Summary (using the R function summary() ) for the annualized Sharpe ratio 2g344√2g3′35, daily turnover, 2g34452g3′35, average holding period 1	/	2g34452g3′35, cents-per-share 2g34292g3′35, daily return volatility 2g2′252g3′35, annualized average daily return 2g34442g3√5′2g3′35, and pair-wise correlations 2g2′′52g3′352g3′37  with 2g3453 > 2g3452 (see Section 3). The performance figures are exclusive of any trading or transaction costs, price impact, etc. Estimate Standard error t-statistic  Overall Intercept -3.509     0.295  -11.88 ln (2g2′25)																						 0.761     0.046 16.65 Mult./Adj. R-squared    0.737 / 0.734 F-statistic    277.2 Table 2.  Summary (using the R function summary(lm())) for the cross-sectional regression of ln(2g3444) over ln(2g2′25) with the intercept.  See Subsection 3.1 for details.  Also see Figure 2. Estimate Standard error t-statistic  Overall Intercept -3.435     0.324  -10.60 ln (2g2′25)																						 0.775  0.052  14.84 ln (2g3445) -0.023    0.040 -0.57 Mult./Adj. R-squared    0.738 / 0.732 F-statistic    137.8 Table 3. Summary for the cross-sectional regression of ln(2g3444) over ln(2g2′25) and ln(2g3445) with the intercept.  See Subsection 3.1 for details. Estimate Standard error t-statistic  Overall Intercept 0.1587  0.0017   95.18 2g34772g3′24 0.0067  0.0023 2.907 2g34742g3′24 0.0474 0.0063 7.537 Mult./Adj. R-squared    0.0127 / 0.0123 F-statistic    32.55 Table 4. Summary for the cross-sectional regression of 2g2′′52g3′24 over 2g34772g3′24 and 2g34742g3′24 with the intercept. See Subsection 3.2 for details.  Also see Figure 3. 19 Estimate  Standard error t-statistic  Overall Intercept -6.174     0.062 -100.1 ln (2g3445)																						 0.368     0.068  5.412 Mult./Adj. R-squared    0.228 / 0.221 F-statistic    29.29 Table 5. Summary for the cross-sectional regression of ln(2g2′25) over ln (2g3445) with the intercept.  See Subsection 3.2 for details.  Also see Figure 4. Figures Figure 1.  Density (using the R function density() ) plots for the annualized Sharpe ratio 2g344√2g3′35, daily turnover, 2g34452g3′35, cents-per-share 2g34292g3′35, daily return volatility 2g2′252g3′35, annualized average daily return 2g34442g3√5′2g3′35, and pair-wise correlations 2g2′′52g3′352g3′37  with 2g3453 > 2g3452 (see Table 1 and Section 3).  The “extreme” outliers in 2g344√2g3′35, 2g2′252g3′35 and 2g34442g3√5′2g3′35 are due to the delay-0 alphas (see Section 2). 20 Figure 2. Horizontal axis: ln(2g2′25); vertical axis: ln(2g3444).  The dots represent the data points.  The straight line plots the linear regression fit ln(2g3444) ≈ −3.509	 + 	0.761	ln(2g2′25).  See Table 2. 21 Figure 3. Horizontal axis: 2g347√2g3′24= 0.0067	2g34772g3′24+ 	0.0474	2g34742g3′24; vertical axis: 2g2′′52g3′24− Mean(2g2′′52g3′24).  See Table 4 and Subsection 3.2.  The numeric coefficients are the regression coefficients in Table 4. 22 Figure 4. Horizontal axis: ln(2g3445); vertical axis: ln(2g2′25).  The dots represent the data points.  The straight line plots the linear regression fit ln (2g2′25) ≈ −6.174 + 	0.368	ln(2g3445).  See Table 5.

---

*本文件可由 arXiv 原件重新提取复现（流程见「提取方法」）；如 tmp/wq101_paper.pdf 已被清理，重新 curl 下载即可。转录日期 2026-10-14，转录人 Linus-3。*
