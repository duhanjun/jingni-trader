# 开发约定

面向 jingni-trader 的贡献者与维护者。用户向文档见 [README.md](./README.md)。

> **回流说明（2026-08-28）**：本文件自主目录（`d:/codebuddy/jingni-trader`）回流至 A 树
> 权威源，并按 A 树实测数据校正了测试规模数字、移除了已失效的 M 树相关口径。
> 权威源详见 `knowledge/engineering/jingni-trader-source-of-truth.md`。

---

## 1. 本地测试：必须用目录分批，禁止依赖全量 `pytest`

### 1.1 为什么

裸跑 `pytest tests`（全量单进程）**稳定复现** `Windows fatal exception: access violation`，
崩溃点约在 69% 处。这不是代码逻辑缺陷，而是**原生扩展（cvxpy / lightgbm / gm 等）
同进程加载引发的线程竞态**（见台账 OPEN-2026-0814-13）。

该崩溃具备两个特征，决定了它不能靠"再跑一次"解决：

- **非确定性**：多次二分（master+data_engine、data_engine+execution_monitor）均未能复现，
  而全量跑每次都崩 → 与执行顺序/加载时序相关，非特定用例触发
- **逐目录不崩**：8 个测试目录单独跑全部通过

### 1.2 实测对照

| 方式 | 结果 |
|------|------|
| `pytest tests`（全量） | ❌ 稳定崩溃（access violation，约 69% 处）|
| 目录分批 + 单进程 + 单线程 BLAS | ✅ 全绿、0 crash |

### 1.3 本地准入门禁命令（推荐）

与 CI 的 `heavy-regression` job 同构：

```bash
# Linux / macOS / Git Bash
for d in tests/backtest_engine tests/data_engine tests/execution_monitor_engine \
         tests/factor_engine tests/master tests/portfolio_risk_engine \
         tests/reports_engine tests/strategy_model_engine; do
  echo "===== ${d} ====="
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    python -m pytest "$d" -q -p no:cacheprovider -p no:randomly || exit 1
done
```

```powershell
# Windows PowerShell
$dirs = @('tests/backtest_engine','tests/data_engine','tests/execution_monitor_engine',
          'tests/factor_engine','tests/master','tests/portfolio_risk_engine',
          'tests/reports_engine','tests/strategy_model_engine')
foreach ($d in $dirs) {
  Write-Host "===== $d ====="
  $env:OMP_NUM_THREADS=1; $env:OPENBLAS_NUM_THREADS=1; $env:MKL_NUM_THREADS=1
  python -m pytest $d -q -p no:cacheprovider -p no:randomly
  if ($LASTEXITCODE -ne 0) { exit 1 }
}
```

三个环境变量的作用是抑制原生栈多线程竞态：

| 变量 | 作用 |
|------|------|
| `OMP_NUM_THREADS=1` | OpenMP 单线程 |
| `OPENBLAS_NUM_THREADS=1` | OpenBLAS 单线程 |
| `MKL_NUM_THREADS=1` | Intel MKL 单线程 |

`-p no:randomly` 固定用例顺序，保证原生库加载时序确定（若安装了 pytest-randomly）。

> 注：全局 `tests/conftest.py` 已用 `os.environ.setdefault` 设置上述三个变量，
> 命令行再次显式指定可覆盖局部场景。

### 1.4 默认安全子集

`pytest.ini` 的 `addopts` 已排除 `heavy` 与全部 `requires_*` 标记，裸跑 `pytest` 不会
加载原生扩展。当前状态（A 树，2026-08-28 实测）：

```
1134/1337 tests collected (203 deselected)
```

其中 203 项被 deselect 的是 heavy / 网络 / 真实凭证类用例，由 CI 的
`heavy-regression` job 按目录分批执行。

---

## 2. 提交前检查

### 2.1 pre-commit

```bash
pip install pre-commit && pre-commit install
pre-commit run --all-files     # 手动全跑
```

已配置的门禁（`.pre-commit-config.yaml`）：

| hook | 作用 |
|------|------|
| `python-syntax-check` | `compileall` 语法检查 |
| `key-test-subset` | 关键契约测试子集 |

### 2.2 工程门禁（全量）

```bash
python core/generator/quality_gate_ci.py
```

该门禁覆盖 IR 批量校验、skill frontmatter、密钥扫描、共享层同步等 23 项检查。
其中安全维度（`secret.scan`）为**一票否决项，不可降级放行**。

---

## 3. 单一权威源与同步方向

**权威源是本目录（`core/skills/jingni-tech/jingni-trader/`，A 树）。**

```
A（权威源）──①镜像──> B（core/ir/_shared/skills/jingni-trader/，裁剪引用版）
     │
     └──②发布──> G（GitHub）

⛔ 禁止：G→A、G→B、B→A 的反向覆盖
```

规范详见 `knowledge/engineering/jingni-trader-source-of-truth.md`。

### 3.1 不要在 B 树直接编辑

B 树是 A→B 单向镜像产物，**不独立演进**。直接在 B 树改文件会被门禁
`shared.jt_sync` 判为漂移并阻断提交（该机制已实战生效）。

正确做法：改 **A 树**，然后

```bash
python core/tools/sync_shared_jingni_trader.py --apply
```

### 3.2 ⚠ 避免并发写同一目录

多人/多会话并发写同一工作目录会造成中间态互相覆盖。已观察到的后果：

- 用例数在两次采集间跳变
- 文件一度 `No such file or directory`，随后又出现
- 未提交的中间态被其他会话的 `git checkout --` / `git stash` 撤走

**建议的串行归属**：改动窗口期内由单一负责人独占该工作目录，其余会话只读，
待修改完成并提交后再接手。

---

## 4. 代码风格

- 格式化：`black` 风格（A 树侧行宽 120、双引号、类型注解用 `X | None` 而非 `Optional[X]`）
- 提交信息：`<type>: <说明>`，type 取 `feat` / `fix` / `docs` / `refactor` / `chore` / `test`
- 禁止：手写或手改 `core/generator/` 生成的产物；一律从 IR 经生成器产出

---

## 5. 安全纪律

- 密钥一律环境变量注入（`${ENV}`），**禁止硬编码**（门禁 `secret.scan` 会拦截）
- 一次性调试脚本（`_gm*.py`、`_diag*.py`、`_check_env.py`、`_e2e*` 等）已在
  `.gitignore`，不得入库
- 运行时产物（`workspace/`、`mlruns/`、`audit/`、`.pt_cleanup/`、`.codebuddy/`、
  `*.log`、`*.pkl`、`*.db`）不得入库

---

*仅模拟、绝不下单、不构成投资建议*
