# 已知 flaky 用例登记册（jingni-trader · A 树）

> 建立：2026-08-28（OPEN-2026-0828-02）
> 位置：`tests/flaky-registry.md`（**不放 `docs/`——A 树 `.gitignore` 已忽略 `docs/`**，放那里无法入库）
> 适用树：A 树 `core/skills/jingni-tech/jingni-trader`（11-backend 权威源）

## 目的

区分「真回归」与「环境噪声」。测试失败时**先查本表**再下结论——flaky 用例的偶发失败
不是回归证据，据此回滚正确改动会造成二次事故（本次即差点误判 live 断路器改动）。

## 判定标准

同时满足才登记为 flaky：

1. **单独运行恒通过**（重复 ≥2 次）
2. **全量运行偶发失败**，且失败对象**不固定**或固定但可归因于环境
3. 失败与被测功能正确性**无引用关系**（grep 确认无代码耦合）

反之，若某用例**稳定复现失败**，则不是 flaky，是真缺陷，禁止登记规避。

## 登记要求

- 用例必须打 `@pytest.mark.known_flaky`（已在 `pytest.ini` 注册）
- 在本表登记：根因、证据、豁免范围、销项条件

## 当前登记

| # | 用例 | 登记日 | 根因 | 证据 | 销项条件 |
|---|------|--------|------|------|----------|

> **登记复核备注（2026-08-28）**：登记过程中该用例恰好复现一次失败，反而为「环境型 flaky」
> 判定提供了直接证据——**同一份代码、同一条命令，前后两次结果不同**（63.94s 失败 / 18.83s 通过）。
> 这也印证了「单独跑恒通过」不能机械理解为「永不失败」，而应理解为「失败不可稳定复现、且与代码改动无引用关系」。
>
> **复核补注（2026-08-29，Turing）**：DATA 层 A1-A6 终审全量跑中该用例再次失败
> （`1365 passed / 1 failed`）。按「排查流程」复验三条件，**结论为维持登记，非回归**：
> ① 单独连跑 2 次 → 第 1 次**复现失败**（耗时 **100.84s**）、第 2 次 **8 passed / 35.27s**，
> 耗时差 **2.9 倍**，与登记册记载的 spawn 抖动特征一致（2026-08-28 为 63.94s / 18.83s，差 3.4 倍）；
> ② marker `@pytest.mark.known_flaky` **已打**（`test_alphalens_adapter.py:455`）；
> ③ 与 DATA 层改动**零引用关系**（对 `synthetic` / `source_provenance` / `A5` grep 命中数 **0**）。
> 即：本次失败**同属环境噪声，不得据此判 DATA 层回归**。
> **销项紧迫度上调**：该用例在两轮独立复核中均当场复现失败（08-28、08-29），
> 复现率显著高于一般 flaky，建议将「提高超时窗口 / 改用连接池预热」的销项排期提前——
> 持续存在的噪声会反复消耗验收排查成本（本轮即为 DATA 层终审额外增加一轮复验）。



## 已销项（保留证据链，勿删）

| # | 用例 | 登记日 | 销项日 | 销项动作 | 销项证据 |
|---|------|--------|--------|----------|----------|
| 1 | `tests/factor_engine/test_alphalens_adapter.py::test_spawn_child_imports_adapter_via_module_path_injection` | 2026-08-28 | 2026-10-11 | 按销项条件第①选：Queue `get(timeout=30)` → `get(timeout=100)`（登记册实测 spawn 抖动峰值 100.84s，留 19s 余量；pytest.ini 全局护栏 120s 兜底），并摘除 `@pytest.mark.known_flaky` | 销项后同命令连跑 3 轮全绿（2026-10-11 本轮修复验证）；历史证据链见上表原行与登记复核备注 |

原登记行（2026-08-28 版，证据链存档）：

    | 1 | `tests/factor_engine/test_alphalens_adapter.py::test_spawn_child_imports_adapter_via_module_path_injection` | 2026-08-28 | **环境型**：`multiprocessing` **spawn** 子进程 + `Queue.get(timeout=30)`。Windows 下子进程需重建解释器并反序列化，启动耗时受系统负载影响，偶发超过 30s 超时窗口 | ① 2026-08-28 登记复核时**当场复现**：单文件跑失败（耗时 **63.94s**，超 30s 窗口），紧接重跑 **8 passed / 18.83s**——耗时差 3.4 倍，典型 spawn 启动抖动；② 全量第 1 次 `1 failed`、第 2 次 `1016 passed 0 failed`；③ 该用例对 `circuit_breaker` / `_live_risk_guard` / `execution_monitor` grep **命中数 0**，与断路器改动无引用关系 | 提高超时窗口（如 30s→120s）并改用 `multiprocessing` 连接池预热，或改为不依赖 spawn 的等价验证；销项后从本表移除并去掉 marker |

## 观察项（未达 flaky 判定标准，仅供排查参考）

> 2026-08-31 增补（REQ-2026-0831 合并收尾，Linus 登记）

**本表不是 flaky 登记**——下列条目**不打 `@pytest.mark.known_flaky`、不享任何豁免**，
仅记录「曾观察到的、尚未构成失败的现象」，供后续排查先查本表、少走弯路。

登记为 flaky 的前提是「全量运行偶发**失败**」；下列条目**零失败**，
故不具备登记事实基础（连判定标准第 2 条都未触发，更谈不上「稳定复现失败」）。

| # | 观察对象 | 记录日 | 现象 | 证据 | 排查指引 |
|---|---------|--------|------|------|----------|
| 1 | A 树全量 `python -m pytest`（885 passed / 5 skipped / 1 xfailed）的**耗时量级** | 2026-08-31 | 同一份代码、同一条命令，两次全量耗时 **418.77s vs 39.72s（10.5×）**，**零失败**，用例结果完全一致（885/5/1 两次相同） | 两次均为 `885 passed, 5 skipped, 1 xfailed`，差异**仅在墙钟耗时**，不体现在任何用例结果上 | 若有人在 CI/本地撞到 **600s 超时**先查本条：先按「耗时量级波动」归因（机器负载 / 冷启动 / 磁盘 IO），**不得据此判回归**；确认用例结果集是否仍为 885/5/1，结果一致则与代码无关，重跑或放宽超时窗口即可 |

> **为什么单独记一条**：10.5 倍耗时差意味着「同一条命令」在慢机器上可能逼近甚至越过 CI 超时窗口，
> 而失败信息（timeout）会被误读成代码缺陷。本条的作用是把「**耗时**抖 10 倍属已知现象」
> 这件事先摊在明面上，避免下一轮为它重做一轮归因。
>
> **销项/升级条件**：若后续出现「耗时波动**伴随**用例失败」，则不再适用本表，
> 改走「判定标准」三条件评估 flaky 登记；若仅耗时波动、零失败，则维持本表观察项，不升级。

## 默认集排除的 live 用例（网络依赖类）

> 2026-08-31 增补（OPEN-2026-0831-08，G-4 flaky 治理，Linus 落地）

除「登记为已知 flaky 但仍参与运行」的用例外，另有一类**直接不进默认集**：

### 已排除项

| marker | 用例数 | 位置 | 排除日 | 根因 | 跑法 |
|--------|--------|------|--------|------|------|
| `requires_westock_cli` | 9 | `tests/data_engine/test_data_classification_phase23.py::TestLiveAnchors` | 2026-08-31 | npx westock CLI **联网直连**实测，子进程超时窗口 30s，网络抖动即挂；Turing 4 轮独立复跑 **R1 单跑 FAILED / R2 整文件 13 passed / R3、R4 单跑 passed**——4 轮 1 挂 | nightly（见下） |

### 为什么是「排除」而不是「登记 flaky 继续跑」

登记 flaky 只解决**判读**问题（失败时不误判为回归），不解决**判定**问题——
默认集里它照跑，「网络可用性」就被耦合进了 CI 的「代码正确性」结论。
排除是把这两者在 CI 层解耦：**网络挂 → 只有 nightly 观测信号变红，合并门禁不受影响。**

### 本地跑法（nightly 同款）

```bash
# 关键：-o addopts="" 不可省。
# pytest.ini 的 addopts 内含 `-m "not requires_westock_cli"`，
# 与本命令的 `-m requires_westock_cli` 会叠加成永假式 → 0 收集静默失效（绿灯但什么都没跑）。
python -m pytest -q -m requires_westock_cli -o addopts="" --timeout=120 \
  core/skills/jingni-tech/jingni-trader/tests/data_engine/test_data_classification_phase23.py
```

`-o addopts=""` 缺失时的失效是**静默的**（0 collected，退出码非 0 但无醒目报错），
写脚本复用本命令时务必保留该参数。

### CI 落点

`.github/workflows/nightly.yml` 的 **Pytest (westock live anchors, requires_westock_cli)** 步骤，
`continue-on-error: true`——失败不阻断常规合并，仅作 flaky 观测信号。

### 改动点（两处 pytest.ini，缺一不可）

- 仓库根 `pytest.ini`：`addopts` 追加 `and not requires_westock_cli`
  （覆盖从仓库根发起的全量 `python -m pytest`）
- 本树 `pytest.ini`：`addopts` 追加 `and not requires_westock_cli`
  （覆盖直接对本树发起的 pytest——此时 rootdir 会判定到本树，只加载本文件）

**本树 pytest.ini 必须同步改**：`pytest core/skills/jingni-tech/jingni-trader/tests/...` 这类
带路径的调用，rootdir/configfile 会落到本树（实测 `configfile: pytest.ini`，
rootdir = jingni-trader），仓库根 addopts **完全不生效**。只改根配置会留下「单跑仍挂」的盲区。

## 排查流程

```
测试失败
  ├─ 单独重跑该用例 2 次
  │    ├─ 稳定失败 → 真缺陷，按回归处理（禁止登记 flaky）
  │    └─ 恒通过   → 查本表
  │                    ├─ 已登记 → 环境噪声，记录后继续（不回滚改动）
  │                    └─ 未登记 → 走「判定标准」三条件，符合则补登记
```

## 相关纪律

- **不得用 flaky 登记掩盖真实缺陷**：登记前必须给出「单独跑恒通过」的实测证据。
- **不得据 flaky 失败回滚代码**：2026-08-28 live 断路器修复后曾出现该用例单次失败，
  若据此回滚将误伤正确改动。
- **审计提示**：commit message 中的「全量 N passed」若发生在 flaky 用例参与的全量跑中，
  属**不可稳定复现数字**，引用时须结合本表理解（如 commit `6c87089` 记载的 1016 passed）。
