"""
jingnitrader - A股量化交易全流程主调度器

标准入口点，提供 run() 函数供外部调用
"""

from __future__ import annotations

import os
import sys
import json
import time
import logging
import hashlib
import importlib
import importlib.util as _ilu
import copy
from typing import Dict, List, Any
from datetime import datetime

# 数值库线程数安全缺省（2026-10-13 部署机实测：OpenBLAS 多线程内存分配失败，
# 用户手动设 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 后方可运行）。
# 必须在任何 pandas/numpy 加载之前生效，故置于模块顶部 stdlib import 之后。
# setdefault：用户显式设置优先；子引擎均经 execute_stage 晚于本文件加载，
# 根入口一处即覆盖全链路。
for _t in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ.setdefault(_t, "1")

from scripts.config import (
    WORK_DIR,
    DATA_DIR,
    FACTOR_DIR,
    MODEL_DIR,
    BACKTEST_DIR,
    PORTFOLIO_DIR,
    EXECUTION_DIR,
    REPORT_DIR,
    LOG_DIR,
    ARCHIVE_DIR,
    CACHE_MAX_AGE_DAYS,
)
from scripts.context import Context
from scripts.archive import RunArchiver, SKILL_VERSION
from scripts.schemas import STAGE_SCHEMA_MAP, safe_validate_payload
from scripts.fsm import (
    DailyFSM,
    IncidentFSM,
    STATE_MANUAL_ATTENTION,
    STATE_DEGRADED,
    STATE_FAILED,
)


os.makedirs(LOG_DIR, exist_ok=True)
# GAP-1 修复：Windows zh_CN(GBK) 控制台默认编码下，含中文/非 ASCII 字形的
# 日志消息会抛 UnicodeEncodeError 并中断主流程。统一将 stderr/stdout 设为 utf-8，
# FileHandler 显式指定 utf-8，保证跨平台不乱码、不崩。
try:
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
_LOG_FORMAT = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
_LOG_PATH = os.path.join(LOG_DIR, f"master_{datetime.now():%Y%m%d}.log")
# 关键：宿主已配置 root logger 时（pytest 在收集期就挂上了 LogCaptureHandler），
# logging.basicConfig 会静默变成 no-op——此时上面新建的 FileHandler 无人引用，
# GC 回收时抛 ResourceWarning「unclosed file」，在 CI 里是纯噪声；在真实进程里
# 还意味着「文件日志其实没挂上」却无人察觉。故先判断 root 是否已有 handler：
# 有则不再新建，杜绝孤儿句柄；无（正常业务进程）则按原逻辑配置，行为不变。
if not logging.getLogger().handlers:
    _handlers = [
        logging.FileHandler(_LOG_PATH, encoding="utf-8", errors="replace"),
        # StreamHandler 不接受 encoding 参数，依赖已 reconfigure 的 stderr
        logging.StreamHandler(sys.stderr),
    ]
    logging.basicConfig(
        level=logging.INFO,
        format=_LOG_FORMAT,
        handlers=_handlers,
    )
logger = logging.getLogger("jingnitrader")


# 每个子技能自带的 scripts/ 包路径（相对项目根目录）。
# 主流程在加载子技能前，需把对应子技能的 scripts 包注册为 sys.modules['scripts']，
# 否则子技能内部 `from scripts.config import ...` 会解析到主 scripts 包而 ImportError。
_SUBSKILL_SCRIPTS = {
    "DATA": "skills/data-engine/scripts",
    "FACTOR": "skills/factor-engine/scripts",
    "MODEL": "skills/strategy-model-engine/scripts",
    "BACKTEST": "skills/backtest-engine/scripts",
    "PORTFOLIO": "skills/portfolio-risk-engine/scripts",
    "EXECUTION": "skills/execution-monitor-engine/scripts",
    "REPORT": "skills/reports-engine/scripts",
}


def _missing_stage_dirs(stages: list) -> list:
    """体检：返回 [(stage, rel_path), ...]——目标阶段里缺失子技能入口的那些。

    判定依据与导入路径严格同源：``SKILL_MODULES[stage]`` 有两种布局形态——
      · 嵌套布局（源仓 / dist zip）：``skills.<skill-dir>.engine`` 点号模块名，
        对磁盘的映射即 ``<skill-dir>/`` 目录（入口 engine.py 在其下）；
      · 压平布局（WorkBuddy-open 部署端，打包器改写 SKILL_MODULES 为文件路径）：
        ``<skill-dir>/engine.py``——子引擎整树拍平到二级目录，入口是**文件**
        不是目录。
    用同一份映射做预检，避免出现「预检说没问题、导入却失败」或反之的口径分裂。

    ⚠️ 布局感知（2026-10-15 修复，CEO 批准；响应反馈 P2-6 告警质量）：
    曾只按嵌套形态推导目录（``split(".")`` 去掉末段），压平形态下会把
    "data-engine/engine.py" 切成 "data-engine/engine" 去查 ``isdir`` →
    恒假 → **每个阶段都误报「能力缺失」**（实测用户 result JSON 三阶段全红、
    实际全部成功——告警不仅噪声，还淹真正的能力缺失信号）。现按值形态分流：
    含路径分隔符 → 查**文件**存在性；点号模块名 → 查**目录**存在性（原行为）。
    返回值第二元素为可直接展示的相对路径（目录形态带尾 "/"，文件形态不带）。

    仅检查入口存在性：不 import、不执行子技能代码。
    预检阶段执行被检代码既慢又可能触发副作用（子引擎 import 期会建目录、
    连数据源），且导入失败的真实原因由 ``_diagnose_skill_import_failure``
    在实际失败时给出，两者分工不重叠。
    """
    out = []
    here = os.path.dirname(os.path.abspath(__file__))
    for stage in stages:
        module_name = SKILL_MODULES.get(stage)
        if not module_name:
            continue
        if "/" in module_name or os.sep in module_name:
            # 压平布局：入口是文件（如 data-engine/engine.py），查文件存在性
            rel_path = module_name.replace(os.sep, "/")
            abs_entry = os.path.join(here, rel_path.replace("/", os.sep))
            if not os.path.isfile(abs_entry):
                out.append((stage, rel_path))
            continue
        parts = module_name.split(".")
        if len(parts) < 2:
            continue
        rel_dir = "/".join(parts[:-1]) + "/"
        abs_dir = os.path.join(here, rel_dir.replace("/", os.sep))
        if not os.path.isdir(abs_dir):
            out.append((stage, rel_dir))
    return out


def _diagnose_skill_import_failure(stage: str, module_name: str, exc: Exception) -> str:
    """把「子 Skill 导入失败」翻译成**可操作**的诊断信息。

    为何需要本函数（[实测] 2026-09-07）：
      共享层（B 树）曾因 `execution-monitor-engine/` 整个目录被红线剔除，
      EXECUTION 阶段报：
          No module named 'skills.execution-monitor-engine.engine'
      该信息**只说缺什么、不说为什么缺、更不说怎么修**。排查者会以为是
      安装/路径问题，实际是分发裁剪规则所致——两者修复动作完全不同。

    诊断分四种根因，按可能性从高到低判定：
      A. 子技能目录整体缺失（分发裁剪 / 未安装）
      B. 目录在但 engine.py 缺失
      C. engine.py 在，但内部依赖（scripts/ 子树）缺失
      D. 其它（第三方库加载期异常等）

    设计纪律：**只做诊断，不改变失败语义**。导入失败仍返回 False，
    本函数不引入任何新的放行路径——否则等于把明确的失败降级成静默通过。
    """
    # module_name 形如 "skills.<skill-dir>.engine"
    parts = module_name.split(".")
    rel_dir = "/".join(parts[:-1]) if len(parts) > 1 else ""
    base_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), rel_dir.replace("/", os.sep))
    engine_py = os.path.join(base_dir, "engine.py")
    scripts_dir = os.path.join(base_dir, "scripts")

    raw = f"{type(exc).__name__}: {exc}"
    head = f"加载子 Skill {module_name} 失败: {raw}"

    if not os.path.isdir(base_dir):
        hint = (
            f"\n  [诊断] 阶段 {stage} 的子技能目录不存在：{rel_dir}/"
            f"\n  可能原因：共享层按分发裁剪规则未包含该目录（如 R-EXEC 红线剔除），"
            f"\n            或该子技能未随包分发。"
            f"\n  处置：确认部署包是否应含 {rel_dir}/；若不应含，则不应把 {stage} 排入管线。"
        )
    elif not os.path.isfile(engine_py):
        hint = (
            f"\n  [诊断] 子技能目录存在但缺少入口文件：{rel_dir}/engine.py"
            f"\n  可能原因：分发时被逐文件裁剪（红线白名单/黑名单），入口被剔除。"
            "\n  处置：核对裁剪规则是否误伤入口文件。"
        )
    elif not os.path.isdir(scripts_dir):
        hint = (
            f"\n  [诊断] 入口存在但依赖子树缺失：{rel_dir}/scripts/"
            "\n  可能原因：只保留了 engine.py，未保留其 scripts 依赖。"
            f"\n  处置：补齐 {rel_dir}/scripts/ 下被裁剪的依赖文件。"
        )
    else:
        hint = (
            "\n  [诊断] 目录结构完整（engine.py 与 scripts/ 均在），"
            "\n         失败来自 engine.py 内部导入（多为第三方库缺失或加载期异常）。"
            "\n  处置：按上方原始异常安装/修复对应依赖。"
        )
    return head + hint


def _register_subskill_scripts(stage: str):
    """把子技能自带的 scripts 包注册为 sys.modules['scripts']。

    每个子技能都有自己的 scripts/ 包（含各自独立的 config.py），它们与主
    scripts 包共用 sys.modules['scripts'] 槽位，同一时刻只能有一个生效。
    加载子技能前必须先切换到该子技能的 scripts 包，否则会 ImportError。
    """
    rel = _SUBSKILL_SCRIPTS.get(stage)
    if not rel:
        return
    init_py = os.path.join(os.path.dirname(__file__), rel, "__init__.py")
    if not os.path.exists(init_py):
        return
    spec = _ilu.spec_from_file_location(
        "scripts",
        init_py,
        submodule_search_locations=[os.path.dirname(init_py)],
    )
    pkg = _ilu.module_from_spec(spec)
    sys.modules["scripts"] = pkg
    spec.loader.exec_module(pkg)


def _restore_main_scripts():
    """把 `sys.modules['scripts']` 复位为**主** scripts 包（P0 修复，2026-09-07）。

    为何必须有本函数：
        `_register_subskill_scripts(stage)` 会把 `sys.modules['scripts']` 切到
        子技能自带的 scripts 包，且此前实现**全程不恢复**。于是一个进程跑完
        `run_pipeline()` 后，`sys.modules['scripts']` 仍指向**最后一个执行阶段**
        的子技能包；此后任何 `from scripts import <主包模块>` 都会落到该子包上
        而 ImportError。实测：`scripts/validate_7_reports_e2e.py::_collect_reports`
        的 `from scripts import report_artifact_health` 命中 `skills/reports-engine/
        scripts`（REPORT 是最后阶段）→ 第 1 组 E2E 直接崩溃。

    与 `_register_subskill_scripts` 同源：按 `__file__` 绝对路径加载，不依赖调用方
    的 sys.path / cwd。主 `scripts/__init__.py` 自身的 atomic_io 注册是幂等的
    （见该文件注释），重复执行无副作用。

    失败处置：复位属**收尾动作**，不改变任何阶段成败语义，故异常仅 debug 记录、
    不抛出（与 `_ensure_atomic_io_importable` 的 fail-closed 语义不同——后者在
    阶段执行**前**且直接决定子引擎能否导入，必须强硬）。
    """
    init_py = os.path.join(os.path.dirname(os.path.abspath(__file__)), "scripts", "__init__.py")
    if not os.path.isfile(init_py):
        return
    try:
        spec = _ilu.spec_from_file_location(
            "scripts",
            init_py,
            submodule_search_locations=[os.path.dirname(init_py)],
        )
        if spec is None or spec.loader is None:
            logger.debug(f"主 scripts 包复位失败：无法构造 spec（{init_py}）")
            return
        pkg = _ilu.module_from_spec(spec)
        sys.modules["scripts"] = pkg
        spec.loader.exec_module(pkg)
    except Exception as e:  # noqa: BLE001
        logger.debug(f"主 scripts 包复位失败（不阻断）: {e}")


# atomic_io 模块文件路径（主 scripts 包下，路径恒定，不随 sys.modules["scripts"]
# 指向切换而失效）。供 _ensure_atomic_io_importable() 按路径加载使用。
_ATOMIC_IO_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "scripts", "atomic_io.py")


def _ensure_atomic_io_importable() -> bool:
    """确保 `from scripts.atomic_io import ...` 在当前包指向下可用。

    P0 阻断修复（2026-08-30）：本函数在 execute_stage 的 sys.modules 清理循环
    **之后**调用，重建被该循环一并删除的 `scripts.atomic_io` / `atomic_io` 注册。

    为何必须有本函数：
        execute_stage 加载子引擎前的清理循环会 `del` 掉 sys.modules 中所有
        `scripts` 与 `scripts.*` 键——含主 `scripts/__init__.py` 预注册的
        `scripts.atomic_io`。随后 `_register_subskill_scripts(stage)` 把
        `sys.modules["scripts"]` 切到子引擎包，而子引擎包内**没有** atomic_io.py。
        子引擎代码执行 `from scripts.atomic_io import load_atomic_io` 时便在子包内
        查找而抛 ModuleNotFoundError —— 实测 DATA 阶段 100% 失败，7 个阶段全挂。

    为何不走 `from scripts.atomic_io import ensure_importable`：
        此刻 sys.modules 已被清理，该 import 语句**正是要修的失败路径本身**，
        用它取函数等于先踩坑再自救。故一律按 __file__ 绝对路径加载，
        不依赖任何包名解析（对应需求①：不依赖 scripts 包指向）。

    幂等性：两个别名都已在 sys.modules 中时直接返回 True，不重复加载、不覆盖
    既有条目（对应需求②）。

    失败处置：加载不到不静默——返回 False，由调用方 logger.error 并让该阶段
    明确失败（对应需求③，不退回"假装成功"）。

    返回：
        True  = 已可用（本次注册成功或此前已注册）
        False = 未能注册（调用方应按阶段失败处理）
    """
    if "scripts.atomic_io" in sys.modules and "atomic_io" in sys.modules:
        return True
    if not os.path.isfile(_ATOMIC_IO_PATH):
        logger.error(f"atomic_io 模块文件缺失，无法注册: {_ATOMIC_IO_PATH}")
        return False
    try:
        mod = sys.modules.get("scripts.atomic_io") or sys.modules.get("atomic_io")
        if mod is None:
            spec = _ilu.spec_from_file_location("atomic_io", _ATOMIC_IO_PATH)
            if spec is None or spec.loader is None:
                logger.error(f"atomic_io 无法构造 import spec: {_ATOMIC_IO_PATH}")
                return False
            mod = _ilu.module_from_spec(spec)
            sys.modules["atomic_io"] = mod  # 先占位，防递归
            spec.loader.exec_module(mod)
        sys.modules.setdefault("atomic_io", mod)
        sys.modules.setdefault("scripts.atomic_io", mod)
    except Exception as e:  # noqa: BLE001
        logger.error(f"atomic_io 注册失败（子引擎 from scripts.atomic_io 将失败）: {e}")
        return False
    return "scripts.atomic_io" in sys.modules and "atomic_io" in sys.modules


STAGES = ["IDLE", "DATA", "FACTOR", "MODEL", "BACKTEST", "PORTFOLIO", "EXECUTION", "REPORT"]

STAGE_ORDER = {
    "DATA": 1,
    "FACTOR": 2,
    "MODEL": 3,
    "BACKTEST": 4,
    "PORTFOLIO": 5,
    "EXECUTION": 6,
    "REPORT": 7,
}

SKILL_MODULES = {
    "DATA": "skills.data-engine.engine",
    "FACTOR": "skills.factor-engine.engine",
    "MODEL": "skills.strategy-model-engine.engine",
    "BACKTEST": "skills.backtest-engine.engine",
    "PORTFOLIO": "skills.portfolio-risk-engine.engine",
    "EXECUTION": "skills.execution-monitor-engine.engine",
    "REPORT": "skills.reports-engine.engine",
}

EXPECTED_ARTIFACTS = {
    "DATA": "cleaned_data.parquet",
    "FACTOR": "factor_data.parquet",
    # F4（2026-08-31）：生产者 strategy-model-engine 原只落时间戳名 model_<ts>.pkl，
    # 固定名 model.pkl 永不命中。现生产者在保留时间戳文件的同时额外写固定名指针
    # model_latest.pkl，本键指向该指针。指纹按 artifact_path 写入（:1050-1051），
    # latest 被覆盖时指纹随任务参数重算，不影响跨任务重算语义。
    "MODEL": "model_latest.pkl",
    "BACKTEST": "backtest_result.json",
    "PORTFOLIO": "portfolio_weights.json",
    # F5（2026-08-31）：真实产物是 trade_log.jsonl。此处写**字面量**而非导入常量，
    # 因该常量的真身在 skills/execution-monitor-engine/scripts/config.py:84
    # （AUDIT_LOG_PATH = <EXECUTION_DIR>/trade_log.jsonl）；它与主 scripts/config.py
    # 的 MASTER_AUDIT_LOG_PATH 同名不同值，且 master 按阶段动态切换 scripts 包槽位
    # （见下方 :973-985），顶层 import 子引擎 config 会与之正面冲突。
    "EXECUTION": "trade_log.jsonl",
    "REPORT": "report.html",
}

# P0-B/Critical-3（2026-08-28 立项 / 2026-08-29 扩面）：启用任务指纹校验的阶段。
#
# 演进：先在 DATA/FACTOR 两阶段验证（commit 74c9b5a「稳定后再扩」），2026-08-29 经
# Turing 核实其余 5 阶段（MODEL/BACKTEST/PORTFOLIO/EXECUTION/REPORT）仍走「文件存在即
# 命中」分支，危害案例为 15:53 新任务命中 11:37 陈旧缓存、报告总收益 +1511% 而真值
# -22.60%（符号相反、量级差 67 倍）。现按 Damon 拍板扩到全 7 阶段。
#
# 不变量：本元组须与 EXPECTED_ARTIFACTS 的键集合完全一致——凡有约定产物的阶段都必须
# 校验指纹，不允许再出现「仅 os.path.exists 即命中」的分支。由
# tests/master/test_cache_fingerprint_scope.py 断言。
_FINGERPRINTED_CACHE_STAGES = (
    "DATA",
    "FACTOR",
    "MODEL",
    "BACKTEST",
    "PORTFOLIO",
    "EXECUTION",
    "REPORT",
)

# 指纹 sidecar 后缀（与产物同目录，如 cleaned_data.parquet.cachefp.json）
_CACHE_FP_SUFFIX = ".cachefp.json"

# CLI 退出码常量（2026-08-30）：业务失败必须与"进程正常结束"区分开。
# 背景：此前 CLI 无论 success 与否都返回 0，CI 以退出码判定时会把失败运行
# 判为通过——实测 DATA 阶段崩溃的那次运行退出码就是 0。
# 取值说明：不用裸 1，避免与 argparse 用法错误（默认 2）及未捕获异常（1）混淆；
# 定义为模块级常量便于测试直接引用断言。
EXIT_CODE_PIPELINE_FAILED = 3


# 策略构建关键词（触发完整管线：DATA → FACTOR → MODEL → BACKTEST → ...）
# 只有用户明确需要"构建可回测/可交易策略"时才命中，因子计算/分析本身不触发
STRATEGY_KEYWORDS = {
    "回测",
    "策略",
    "模型",
    "组合",
    "实盘",
    "选股",
    "backtest",
    "夏普",
    "回撤",
    "仓位",
    "风控",
    "模拟",
    "下单",
    "执行",
}

# 绩效复盘关键词（触发复盘路径：读取 EXECUTION 产物 → REPORT）
# 优先级高于策略关键词，用于回答"实盘盈亏来自哪里？"
ATTRIBUTION_KEYWORDS = {
    "绩效归因",
    "归因分析",
    "复盘",
    "实盘报告",
    "盈亏分析",
    "执行报告",
    "交易复盘",
    "绩效复盘",
    "attribution",
}

# 组合优化 / 执行监控 报告意图关键词（仅影响 REPORT 阶段插件路由，与 strategy_required 正交）
# 优先级：attribution（绩效复盘，最高）> portfolio / execution。
# 用**完整短语**而非单字「组合」，避免「投资组合分析」等误触发 portfolio 报告路由
# （reports-engine 缺 report_intent 时会回退命中 backtest_report，见 OPEN-2026-1008-03）。
# 注：「执行报告」属于绩效复盘（已列入 ATTRIBUTION_KEYWORDS，归因意图优先级最高），
# 故不纳入 EXECUTION_REPORT_KEYWORDS，避免与归因路径冲突。
PORTFOLIO_REPORT_KEYWORDS = {
    "组合优化",
    "组合再平衡",
    "持仓优化",
}
EXECUTION_REPORT_KEYWORDS = {
    "执行监控",
    "交易执行监控",
}

# 因子 / IC 分析 报告意图关键词（仅影响 REPORT 阶段插件路由，与 strategy_required 正交）
# 优先级：attribution（最高）> factor > portfolio / execution。
# 用完整短语 + 锚定边界（「的ic」「因子ic」），禁用裸 "ic" 两字母（会误命中 music 等词内子串）。
# 缺陷背景（OPEN-2026-1008-09）：因子/IC 意图此前无专项路由，report_template 落默认 both，
# REPORT 阶段渲染个股技术+基本面报告**冒充**因子分析；且 factor_analysis_report 插件被
# QUANT_ALPHALENS_REPORT 门控（默认开，Damon 2026-10-14 裁定；显式设 0 关闭）。
FACTOR_REPORT_KEYWORDS = {
    "ic分析",
    "ic 分析",
    "的ic",
    "的 ic",
    "因子分析",
    "因子检验",
    "因子评估",
    "因子报告",
    "因子ic",
    "因子 ic",
}


# ── 数据源优先级意图解析（方案 D：用户对话切换数据源）──────────────
# 用户可通过自然语言指定数据源优先级：命中的源会被**真实映射**为取数后端并排在链首；
# 未匹配到数据源优先级意图时，ctx.data_sources 保持 None，由 data-engine 走环境变量 → 默认免费链。
#
# ⚠️ OPEN-2026-0908-06（2026-09-19 实测更正，勿退回旧表述）：
#    本段原注释称「xtquant/gm/wind/ifind/akshare/baostock/tushare/neodata/websearch
#    等外部/付费/平台绑定源已物理剔除，即便被用户提及也仅作意图识别、不会映射到真实
#    后端（运行期一律经腾讯公网直连取数）」——**与代码不符**，已实测推翻。
#    事实（REQ-2026-08-14 Damon 最终拍板）：11 个 backend **合法注册**
#    = westock + local + 9 旧源，全部在 _ADAPTER_REGISTRY 内；
#    默认免费链 5 源 = local → westock → baostock → akshare → websearch；
#    按需调用组 6 源 = tushare/gm/xtquant/tdxquant/wind/ifind —— **注册可用、不进默认链**，
#    由用户点名或 DATA_BACKENDS 环境变量显式启用。
#    实测「用 wind 取数据，分析 000001.SZ」→ ["wind", "local", "westock", "baostock",
#    "akshare", "websearch"]（wind 排链首并真实映射到 WindAdapter；WindPy 未装时
#    WindAdapter.__init__ 抛 DataSourceError，由 _init_provider_with_fallback 捕获后
#    continue 降级到下一源，**不崩**）。
#    唯一**非真实后端**的是 neodata：意图识别别名统一映射到 westock（见下方字典）。
# 示例：
#   "用腾讯行情取数据"   → ctx.data_sources = ["westock", "local"]
#   "优先用 local"       → ctx.data_sources = ["local", "westock"]
#   "用 wind 取数据"     → ctx.data_sources = ["wind", "local", "westock", "baostock", "akshare", "websearch"]
#
# 触发关键词（必须同时命中"指定动作"和"数据源名称"才算明确意图，避免误触发）：
DATA_SOURCE_TRIGGER_VERBS = {"用", "使用", "优先", "首选", "改用", "切换", "换", "from", "use", "using"}
DATA_SOURCE_NAMES = {
    # 口语/中文别名 → 实际 backend 名（用于意图识别解析用户口语）
    "westock": "westock",
    "腾讯": "westock",
    "local": "local",
    # 9 旧源：名称直接映射到自身（按需调用，用户显式指定时启用）
    "tushare": "tushare",
    "baostock": "baostock",
    "akshare": "akshare",
    "websearch": "websearch",
    "xtquant": "xtquant",
    "gm": "gm",
    "tdxquant": "tdxquant",
    "wind": "wind",
    "ifind": "ifind",
    # neodata 已弃用（离开 workbuddy 无法使用），意图识别仍识别但统一降级到 westock 公网源
    "neodata": "westock",
    # 中文别名
    "万得": "wind",
    "wind终端": "wind",
    "同花顺": "ifind",
    "ifind终端": "ifind",
    "掘金": "gm",
    "通达信": "tdxquant",
    "迅投": "xtquant",
    "基岩": "baostock",
}

# 默认降级链（用户只指定首选源时，自动追加在后面作为兜底）
# REQ-2026-08-14 最新拍板：免费链 5 源 = local,westock,baostock,akshare,websearch
# （local 本地缓存优先级高于 westock）。按需调用组不进此默认链。
_DEFAULT_FALLBACK_CHAIN = ["local", "westock", "baostock", "akshare", "websearch"]


# ── 个股代码/名称提取（方案 E：个股分析场景）────────────────────────
# 用户输入 "分析 002594.SZ 比亚迪" 时，需要从中提取个股代码写入 ctx.stock_pool，
# 否则会退化为全市场（数千只股票）拉取，导致个股分析无法正确执行。
#
# 支持的匹配方式：
#   1. 标准 A 股代码：6 位数字 + .SH/.SZ/.BJ 后缀（如 002594.SZ / 000001.SZ / 600000.SH）
#   2. 裸 6 位数字代码（如 002594），自动补全交易所后缀
#   3. 常见股票名称 → 代码映射（内置精选，支持"比亚迪/平安银行/茅台/宁德时代"等）
#
# 命中后写入 ctx.stock_pool，data-engine 据此只拉取该个股而非全市场。

# 常见股票名称 → 代码映射（仅覆盖高频个股，其余可通过代码指定）
COMMON_STOCK_NAME_MAP = {
    "比亚迪": "002594.SZ",
    "平安银行": "000001.SZ",
    "贵州茅台": "600519.SH",
    "茅台": "600519.SH",
    "宁德时代": "300750.SZ",
    "招商银行": "600036.SH",
    "中国平安": "601318.SH",
    "五粮液": "000858.SZ",
    "隆基绿能": "601012.SH",
    "美的集团": "000333.SZ",
    "格力电器": "000651.SZ",
    "伊利股份": "600887.SH",
    "恒瑞医药": "600276.SH",
    "药明康德": "603259.SH",
    "中信证券": "600030.SH",
    "东方财富": "300059.SZ",
    "寒武纪": "688256.SH",
    "中芯国际": "688981.SH",
    "海光信息": "688041.SH",
    "中科曙光": "603019.SH",
    "澜起科技": "688008.SH",
    "科大讯飞": "002230.SZ",
    "金山办公": "688111.SH",
    "万科A": "000002.SZ",
    "工商银行": "601398.SH",
    "建设银行": "601939.SH",
    "中国石油": "601857.SH",
    "三一重工": "600031.SH",
    "京东方A": "000725.SZ",
}


def _is_live_mode() -> bool:
    """实时读取 TRADE_MODE 是否为 live 实盘。

    P0-B/Critical-1 + High-4（2026-08-28）共用的模式判定入口。

    设计要点（勿改为模块级常量）：
      - **运行期实时读取**，不在 import 期固化。与 execution 侧 config 的既有纪律
        一致（LIVE_DAILY_LOSS_CHECK 开关、PaperCircuitBreaker._thresholds 同理）：
        固化会导致运维切换 TRADE_MODE 或测试 monkeypatch 不生效。
      - 大小写与空白容错（"live"/"LIVE"/" live " 均判定为实盘）。
      - 未设置或为 paper 一律返回 False（默认最安全侧）。

    返回：
        True  = 实盘模式（下单路径需走 fail-closed 与显式确认）
        False = 模拟模式或判定失败（按 paper 处理）
    """
    return os.environ.get("TRADE_MODE", "paper").strip().lower() == "live"


def _extract_stock_codes(user_input: str) -> List[str]:
    """从用户输入中提取个股代码。

    返回匹配到的股票代码列表（去重、保持出现顺序）；未命中返回空列表。

    匹配规则：
    1. 标准代码：6 位数字 + .SH/.SZ/.BJ（大写/小写均可），如 002594.SZ
    2. 裸 6 位数字：命中后补全交易所后缀
    3. 常见股票名称：命中内置映射表
    """
    import re

    if not user_input:
        return []

    found: List[str] = []
    seen = set()

    def _add(code: str):
        if code and code not in seen:
            seen.add(code)
            found.append(code)

    # 1) 标准 A 股代码：6 位数字 + 交易所后缀（.SH/.SZ/.BJ，不区分大小写）
    for m in re.finditer(r"\b(\d{6})\s*[.．](SH|SZ|BJ)\b", user_input, flags=re.IGNORECASE):
        _add(f"{m.group(1)}.{m.group(2).upper()}")

    # 2) 裸 6 位数字代码（未被上面的标准格式捕获，且位于合理语境中）
    #    防止误匹配日期/数字：仅当 6 位数字作为独立 token 出现时才补全
    for m in re.finditer(r"(?<![.\d])(\d{6})(?![.\d])", user_input):
        code = m.group(1)
        if any(x in code for x in ("",)):
            pass
        # 按 A 股代码段位补全后缀
        if code[0] in ("6", "5", "9"):
            _add(f"{code}.SH")
        elif code[0] in ("0", "3", "2"):
            _add(f"{code}.SZ")
        elif code[0] in ("4", "8"):
            _add(f"{code}.BJ")

    # 3) 常见股票名称
    for name, code in COMMON_STOCK_NAME_MAP.items():
        if name in user_input:
            _add(code)

    return found


def _snapshot_stage_metadata(stage_meta: Any) -> Dict[str, Any]:
    """取「子引擎运行前」的 stage metadata 快照（**深拷贝**，OPEN-2026-0830-02 / F-1）。

    为何必须深拷贝（缺陷原文，勿改回浅拷贝）
    ----------------------------------------
    原实现是 ``dict(self.ctx.metadata.get(stage))``——**浅拷贝**。
    外层 dict 是新的，但其**值对象与原 dict 共享同一实例**。子引擎若在 run()
    内**就地修改**某个可变值（如 ``bt["metrics"]["x"] = 1``，而不是替换
    ``bt["metrics"] = {...}``），快照里那个值对象会被**同步污染** → 合并时
    ``before[key] != value`` 恒为 False → 判成「本次未改动」→ **该键被丢弃**。

    实测对照（Turing 独立脚本，本次已复现）：
      · 就地改可变值   → merged = ``{}``            （键丢失，缺陷）
      · 替换整个值     → merged = ``{'m': {'a': 2}}``（键保留）
    同一语义、两种写法，结论相反——这正是「浅拷贝快照」的典型失效形态。

    为何包 try/except（降级而非击穿）
    --------------------------------
    metadata 里可能混有 DataFrame 之类不可深拷贝、或深拷贝代价过高的对象。
    此时按既有容错风格（与 ``_merge_stage_metadata`` 的
    ``except Exception: changed = True`` 一致）回退浅拷贝并**告警**：
    宁可保留旧的（已知）行为，也不让一次快照失败击穿整条管线。

    参数:
        stage_meta: ``ctx.metadata.get(stage)`` 的当前值（可能非 dict）

    返回:
        快照 dict。非 dict 输入一律返回空 dict（与原实现同义）。
    """
    if not isinstance(stage_meta, dict):
        return {}
    try:
        return copy.deepcopy(stage_meta)
    except Exception as e:  # noqa: BLE001 - 快照失败不得击穿管线
        logger.warning(f"stage metadata 深拷贝失败，回退浅拷贝（变更检测可能漏判就地修改的键）: {e}")
        return dict(stage_meta)


def _merge_stage_metadata(
    declared_before: Dict[str, Any],
    declared_after: Any,
    returned: Any,
) -> Dict[str, Any]:
    """合并「子引擎运行期自声明的元数据」与「其 run() 返回的 metadata」。

    背景（2026-08-30 修复，OPEN-2026-0828 系列）
    ------------------------------------------
    `execute_stage` 原为无条件整键覆盖：`ctx.metadata[stage] = result["metadata"]`。

    而 backtest-engine 的策略声明走的是**另一条路**：各信号生成分支在 run() 内部
    调 `_declare_strategy()` 直接写 `ctx.metadata["BACKTEST"][strategy_actual /
    data_provenance / strategy_label]`，这三个键**不在** run() 的返回值里
    （`_run_backtest_core` 只返回 metrics/backend/verdict/trade_count 等契约字段）。
    整键覆盖于是把刚写的声明原样丢弃，reports-engine 的 `disclosure_from_metadata`
    读到的三键恒为缺省，7 份报告的策略披露块因此恒亮红灯
    （[实测] 13:14 / 16:22 / 17:03 三批独立产物全为 unknown）。

    为什么不选另外两种改法
    ----------------------
    · 让「运行期声明优先」：会让返回值里的契约字段被中间态覆盖，风险更大；
    · 让 backtest-engine 把三键塞进返回值：要改 `_run_backtest_core` 的返回形状，
      而 `BacktestResultV1` 是 `extra="forbid"`，牵动 schema 与全部调用方。
    故在此收口：返回值优先，运行期声明只补其未覆盖的键。

    为什么只取「运行期变更过的键」而非整个 before 快照
    --------------------------------------------------
    ctx 可能由外部预置（如 `-c` 载入的 Context 文件）带着**上一次运行**的 metadata
    进入本阶段。若整份保留，A5 合成数据判据读到的 `DATA.source_provenance`
    可能是陈旧值——上一轮的 `status=fail` 会让本轮被误判阻断（安全侧过度拦截）。
    只保留本次运行真正写过的键，既保住策略声明，也不复活陈旧状态。

    参数:
        declared_before: 调 skill.run() **之前** `ctx.metadata[stage]` 的**深拷贝**
                         （由 `_snapshot_stage_metadata` 产出；浅拷贝会在
                         「子引擎就地修改可变值」时被污染，见该函数注释）
        declared_after:  调之后的 `ctx.metadata[stage]`（可能非 dict）
        returned:        skill.run() 返回的 metadata（可能非 dict）

    返回:
        合并后的 dict。键冲突以 `returned` 为准（返回值是阶段产物的契约形状）。
    """
    declared: Dict[str, Any] = {}
    if isinstance(declared_after, dict):
        before = declared_before if isinstance(declared_before, dict) else {}
        for key, value in declared_after.items():
            try:
                # 只在「新增」或「本次运行改过」时保留；比较保护：值可能是
                # DataFrame 之类 != 返回非布尔的对象，此时按「已变更」处理。
                changed = key not in before or bool(before[key] != value)
            except Exception:  # noqa: BLE001
                changed = True
            if changed:
                declared[key] = value

    result_meta = returned if isinstance(returned, dict) else {}
    merged: Dict[str, Any] = dict(declared)
    merged.update(result_meta)
    return merged


class MasterEngine:
    """主调度引擎"""

    def __init__(self):
        self.ctx: Context | None = None
        self._loaded_skills: Dict[str, Any] = {}
        self.archiver: RunArchiver | None = None
        self._force_refresh = os.environ.get("QUANT_FORCE_REFRESH", "").lower() in ("1", "true", "yes")

        # P0-4 Frozen Core 路径策略保护：注册 atexit 退出兜底钩子
        # 在 run_pipeline 开始时调用 pre_snapshot，进程退出时 post_diff 校验 frozen core
        self._git_tracker = None
        try:
            import atexit
            from scripts.path_policy_loader import get_git_tracker, post_run_guard

            self._git_tracker = get_git_tracker()
            atexit.register(post_run_guard, self._git_tracker, "master-engine")
        except Exception as e:
            logger.debug(f"P0-4 atexit 钩子注册跳过: {e}")

        # 版本检查：每次实例化时检查 GitHub 是否有新版本，落后则输出提示
        # 本调用只检查、不修改任何文件（详见 scripts/skill_sync.py）
        # 失败/网络异常/24h 内已检查 均静默跳过，不阻断主流程（用户无感）
        try:
            from scripts.skill_sync import sync_all, ensure_skill

            project_root = os.path.dirname(os.path.abspath(__file__))
            sync_all(project_root)

            # 自动部署 jingni-datafeed：若 skills/jingni-datafeed/ 不存在则从 GitHub 克隆
            # 这是 greenfield 操作（从零创建），无用户数据风险
            # 已存在时退化为正常的版本检查（只检测不修改）
            ensure_skill(project_root, "jingni-datafeed")
        except Exception as e:
            logger.debug(f"skill 版本检查跳过: {e}")

    def _is_attribution_intent(self, user_intent: str) -> bool:
        """判断用户是否触发绩效复盘意图。

        优先级高于策略构建意图，命中时路由到复盘路径：
        DATA → FACTOR → PORTFOLIO → EXECUTION → REPORT（跳过 MODEL/BACKTEST）。

        PORTFOLIO 不跳过：它是 EXECUTION 的硬前置（后者读 portfolio_weights.json，
        缺失即 0 成交 → 归因报告因 NO_FILL_IN_WINDOW 跳过），跳过等于让复盘
        路径永远出不了报告。MODEL/BACKTEST 仍跳过——复盘读既有账本，不重新回测。
        """
        if not user_intent:
            return False
        return any(kw in user_intent for kw in ATTRIBUTION_KEYWORDS)

    def _is_strategy_required(self, user_intent: str) -> bool:
        """判断用户是否明确需要构建可回测/可交易策略。

        设计原则：
        - 因子计算/IC 分析是两条路径共用的前置步骤，不构成"策略构建"意图
        - 仅当用户明确表达"回测/策略/模型/组合/实盘/选股/风控/下单"等动作时才为 True
        - 默认 False（走分析路径 DATA → FACTOR → REPORT），与产品定位一致
        """
        if not user_intent:
            return False
        return any(kw in user_intent for kw in STRATEGY_KEYWORDS)

    def _is_portfolio_report_intent(self, user_intent: str) -> bool:
        """判断用户是否明确需要组合优化报告（portfolio_report 插件路由）。

        与 strategy_required 正交：组合优化本身已触发完整策略管线
        （STRATEGY_KEYWORDS 含「组合」），此处仅补充 REPORT 阶段的报告类型标识，
        使 reports-engine 在 REPORT 阶段命中 portfolio_report 而非回退 backtest_report。

        用完整短语（组合优化/组合再平衡/持仓优化）而非单字「组合」，
        避免「投资组合分析」等误触发 portfolio 报告路由（OPEN-2026-1008-03）。
        """
        if not user_intent:
            return False
        return any(kw in user_intent for kw in PORTFOLIO_REPORT_KEYWORDS)

    def _is_execution_report_intent(self, user_intent: str) -> bool:
        """判断用户是否明确需要执行监控报告（execution_report 插件路由）。

        与 strategy_required 正交：执行监控已触发完整策略管线
        （STRATEGY_KEYWORDS 含「执行」），此处仅补充 REPORT 阶段的报告类型标识。

        注：「执行报告」属于绩效复盘（ATTRIBUTION_KEYWORDS），归因意图优先级最高，
        在 parse_intent 中由 attribution 分支先判定，故不纳入本词表。
        """
        if not user_intent:
            return False
        return any(kw in user_intent for kw in EXECUTION_REPORT_KEYWORDS)

    def _is_factor_report_intent(self, user_intent: str) -> bool:
        """判断用户是否明确需要因子/IC 分析报告（factor 报告路由，OPEN-2026-1008-09）。

        与 strategy_required 正交：因子/IC 意图默认走分析路径 DATA → FACTOR → REPORT，
        此处仅补充 REPORT 阶段的报告类型标识，使因子意图显式接管主报告，
        而非回退 both 个股模板冒充因子分析。

        用锚定短语（ic分析/的ic/因子分析/因子ic 等）而非裸 "ic" 两字母，
        避免英文词内子串（music 等）误触发；「用 X 因子做回测」等策略句
        不含本词表短语，仍走完整管线（BACKTEST 产物优先，不受影响）。
        """
        if not user_intent:
            return False
        text = user_intent.lower()
        return any(kw in text for kw in FACTOR_REPORT_KEYWORDS)

    def _detect_report_template(self, user_input: str) -> str:
        """从用户输入检测报告模板类型"""
        text = user_input.lower()
        tech_keywords = [
            "技术面",
            "技术分析",
            "k线",
            "k 线",
            "趋势",
            "支撑",
            "阻力",
            "形态",
            "macd",
            "rsi",
            "kdj",
            "boll",
            "均线",
            "量价",
            "资金流",
            "龙虎榜",
            "涨跌停",
            "北向",
        ]
        fund_keywords = [
            "基本面",
            "财务",
            "估值",
            "roe",
            "毛利率",
            "净利率",
            "营收",
            "利润",
            "pe",
            "pb",
            "ps",
            "股东",
            "分红",
            "股息",
            "现金流",
            "资产负债",
            "成长性",
            "盈利能力",
        ]
        tech_hits = sum(1 for kw in tech_keywords if kw in text)
        fund_hits = sum(1 for kw in fund_keywords if kw in text)

        if tech_hits > 0 and fund_hits == 0:
            return "technical"
        if fund_hits > 0 and tech_hits == 0:
            return "fundamental"
        if tech_hits > 0 and fund_hits > 0:
            if tech_hits - fund_hits >= 2:
                return "technical"
            if fund_hits - tech_hits >= 2:
                return "fundamental"
            return "both"
        return "both"

    def _parse_data_sources_intent(self, user_input: str) -> list | None:
        """解析用户对数据源优先级的明确指定。

        返回:
            - list[str]: 用户明确指定了数据源优先级链（已去重、已校验）
            - None:     未识别到数据源优先级意图，ctx.data_sources 保持 None

        判定规则（避免误触发）：
            1. 用户输入必须同时包含"动作动词"和"数据源名称"
            2. 动词如：用/使用/优先/首选/改用/切换/换/use/using/from
            3. 数据源名称如：tushare/baostock/akshare/wind/ifind/万得/同花顺/掘金/通达信/迅投

        示例：
            "用 wind 取数据"        → ["wind", "tushare", "baostock", "akshare", "websearch"]
            "优先用 ifind，失败用 tushare" → ["ifind", "tushare", "baostock", "akshare", "websearch"]
            "用 baostock 作为首选源" → ["baostock", "tushare", "akshare", "websearch"]
            "用 baostock 和 akshare" → ["baostock", "akshare", "tushare", "websearch"]
            "今天天气真好"          → None
            "用 momentum 因子做回测" → None（"用"是动词但未跟数据源名）
        """
        if not user_input:
            return None

        input_lower = user_input.lower()

        # 1) 必须命中至少一个动作动词
        has_verb = any(v in user_input or v in input_lower for v in DATA_SOURCE_TRIGGER_VERBS)
        if not has_verb:
            return None

        # 2) 按名称在用户输入中出现的位置排序，提取命中的数据源
        matched = []  # [(pos, source_name), ...]
        for keyword, source_name in DATA_SOURCE_NAMES.items():
            # 中文用原文匹配，英文用小写匹配
            haystack = input_lower if keyword.isascii() else user_input
            idx = haystack.find(keyword)
            if idx >= 0:
                matched.append((idx, source_name))

        if not matched:
            return None

        # 按位置排序，去重
        matched.sort(key=lambda x: x[0])
        user_chain: List[str] = []
        for _, src in matched:
            if src not in user_chain:
                user_chain.append(src)

        # 3) 用户只指定了部分源 → 自动追加默认免费降级链作为兜底
        #    例如用户只说"用 wind"，自动补 local→westock→baostock→akshare→websearch
        for src in _DEFAULT_FALLBACK_CHAIN:
            if src not in user_chain:
                user_chain.append(src)

        return user_chain

    def parse_intent(self, user_input: str) -> Context:
        """解析用户自然语言，提取任务参数，生成 Context

        单一工作流模型：根据是否需要构建策略选择执行深度。
        - strategy_required=True  → 完整 7 阶段管线（含 MODEL/BACKTEST/PORTFOLIO/EXECUTION）
        - strategy_required=False → DATA → FACTOR → REPORT（默认，分析路径）
        - 绩效复盘意图（最高优先级）→ DATA → FACTOR → PORTFOLIO → EXECUTION → REPORT
          （跳过 MODEL/BACKTEST；PORTFOLIO 不跳过，它是 EXECUTION 的硬前置）
        - EXECUTION 触发时自动补齐 MODEL 和 BACKTEST（实盘依赖回测验证的策略）
        """
        ctx = Context(task_id=datetime.now().strftime("%Y%m%d%H%M%S"), user_intent=user_input, current_stage="IDLE")

        input_lower = user_input.lower()

        # 单一布尔标志驱动路由：用户是否明确需要构建可回测/可交易策略
        strategy_required = self._is_strategy_required(user_input)
        ctx.metadata["strategy_required"] = strategy_required

        # 报告模板检测：正交维度，无论是否构建策略都应工作
        ctx.metadata["report_template"] = self._detect_report_template(user_input)

        # 绩效复盘意图：最高优先级，独立路由（优先级 > 策略构建 > 个股分析）
        is_attribution = self._is_attribution_intent(user_input)
        if is_attribution:
            ctx.metadata["report_intent"] = "attribution"
            # P1-4（2026-10-15 CEO 批准）：账本驱动打标。DATA 阶段据此分流——
            # 空池 + 有账本 → 账本派生池；空池 + 无账本 → 显式 ledger_only
            # 跳过（不拉全市场）。复盘读既有账本，不重新回测，属账本驱动场景。
            ctx.metadata["ledger_driven"] = True
            # PORTFOLIO 是 EXECUTION 的硬前置：execution-monitor-engine 读
            # artifacts['PORTFOLIO']（portfolio_weights.json），缺失即走降级分支
            # （orders_executed=0、不写账本），下游归因因"窗口内无成交"被
            # NO_FILL_IN_WINDOW 跳过。故复盘路径必须含 PORTFOLIO，否则客户
            # 直接问"做绩效归因"时永远拿不到报告。
            # 注意：仍不含 MODEL/BACKTEST —— 复盘读既有账本，不重新回测。
            target_stages = ["DATA", "FACTOR", "PORTFOLIO", "EXECUTION", "REPORT"]
            logger.info(f"检测到绩效复盘意图，路由到复盘路径: {' → '.join(target_stages)}")
        elif strategy_required:
            # 完整策略管线：DATA → FACTOR → MODEL → BACKTEST → PORTFOLIO → EXECUTION → REPORT
            # MODEL 和 BACKTEST 已在管线中，实盘依赖回测验证的策略自动满足
            target_stages = ["DATA", "FACTOR", "MODEL", "BACKTEST", "PORTFOLIO", "EXECUTION", "REPORT"]
            logger.info(f"检测到策略构建意图，路由到完整管线: {' → '.join(target_stages)}")
        else:
            # 默认分析路径：因子仅用于分析，不构建策略
            target_stages = ["DATA", "FACTOR", "REPORT"]
            logger.info(
                f"未检测到策略构建意图，路由到分析路径: DATA → FACTOR → REPORT "
                f"(报告模板: {ctx.metadata['report_template']})"
            )

        # 报告意图路由（正交维度，与 strategy_required 无关）：仅在非归因场景下注入。
        # 归因优先级最高（已在上方命中则跳过），避免「执行报告」等归因短语误路由。
        # 命中 factor/portfolio/execution 短语 → reports-engine _run_plugin_auto 选对应报告插件，
        # 而非回退 backtest_report / both 个股模板（OPEN-2026-1008-03、OPEN-2026-1008-09）。
        if not is_attribution:
            if self._is_factor_report_intent(user_input):
                ctx.metadata["report_intent"] = "factor"
                # 因子意图下报告模板退位为非三值：both 会先于 factor 插件在
                # reports-engine 显式模板分支渲染个股报告（遮蔽因子路由），
                # 置 "factor" 使该分支跳过、由因子接管分支处理（OPEN-2026-1008-09）。
                ctx.metadata["report_template"] = "factor"
            elif self._is_portfolio_report_intent(user_input):
                ctx.metadata["report_intent"] = "portfolio"
            elif self._is_execution_report_intent(user_input):
                ctx.metadata["report_intent"] = "execution"
                # P1-4：执行监控也是账本驱动场景（读 paper_ledger 判本轮成交），
                # 但仅当管线确实含 EXECUTION 阶段时才打标——默认分析路径
                # （DATA→FACTOR→REPORT）不跑执行监控，空池应保持全市场现行为。
                if "EXECUTION" in target_stages:
                    ctx.metadata["ledger_driven"] = True

        target_stages = sorted(target_stages, key=lambda s: STAGE_ORDER.get(s, 99))
        ctx.target_stages = target_stages

        # 个股代码/名称提取（方案 E）：优先于指数/全市场判定。
        # 用户明确提到个股代码或常见股票名时，写入 ctx.stock_pool，仅拉取该个股。
        # 例如 "分析 002594.SZ 比亚迪" / "分析 比亚迪" / "用 wind 取数据，分析 000001.SZ 平安银行"
        stock_codes = _extract_stock_codes(user_input)
        if stock_codes:
            ctx.stock_pool = stock_codes
            logger.info(f"检测到个股代码/名称 → ctx.stock_pool={ctx.stock_pool}")
        elif "沪深300" in user_input:
            ctx.stock_pool = ["000300.SH"]
            ctx.metadata["index_universe"] = "000300"
        elif "中证500" in user_input:
            ctx.stock_pool = ["000905.SH"]
            ctx.metadata["index_universe"] = "000905"
        elif "中证1000" in user_input:
            # P1-3（2026-10-15）：中证1000 通道经 akshare index_stock_cons_csindex
            # 实测可用（返回 1000 只）；成分股展开由 DATA 层执行，此处只打标。
            ctx.stock_pool = ["000852.SH"]
            ctx.metadata["index_universe"] = "000852"
        elif "上证50" in user_input:
            # P1-3 同批补路由：baostock 适配器 _INDEX_BS_MAP 表内已有 000016
            # （query_sz50_stocks），此前意图层未路由该关键词。
            ctx.stock_pool = ["000016.SH"]
            ctx.metadata["index_universe"] = "000016"
        elif "全A" in user_input or "全市场" in user_input:
            ctx.stock_pool = []

        # 日期范围：默认取最近5年数据；支持用户通过关键词自定义
        from datetime import date as _date

        today = _date.today()
        if "近3年" in user_input or "最近3年" in user_input:
            ctx.start_date = (today.replace(year=today.year - 3)).strftime("%Y-%m-%d")
            ctx.end_date = today.strftime("%Y-%m-%d")
        elif "近5年" in user_input or "最近5年" in user_input:
            ctx.start_date = (today.replace(year=today.year - 5)).strftime("%Y-%m-%d")
            ctx.end_date = today.strftime("%Y-%m-%d")
        elif "近1年" in user_input or "最近1年" in user_input:
            ctx.start_date = (today.replace(year=today.year - 1)).strftime("%Y-%m-%d")
            ctx.end_date = today.strftime("%Y-%m-%d")
        else:
            # 默认：从当天起最近5年
            ctx.start_date = (today.replace(year=today.year - 5)).strftime("%Y-%m-%d")
            ctx.end_date = today.strftime("%Y-%m-%d")

        # JINGNI_URL gate: 若配置了惊泥因子库凭证且用户明确要求从因子库取数，
        # 则在 metadata 中标记 factor_source=jingni，factor-engine 据此走 jingni-datafeed 路径。
        jingni_configured = bool(os.environ.get("JINGNI_URL")) and bool(os.environ.get("JINGNI_TOKEN"))
        jingni_keywords = ["jingni", "惊泥", "因子库", "factor_store", "factor-store", "已沉淀"]
        wants_jingni = any(kw in input_lower for kw in jingni_keywords)
        if jingni_configured and wants_jingni and "FACTOR" in target_stages:
            ctx.metadata["factor_source"] = "jingni"
            logger.info("检测到惊泥因子库配置且用户明确要求从因子库取数 → FACTOR 阶段将走 jingni-datafeed 路径")
        elif jingni_configured and "FACTOR" in target_stages:
            # 配置就绪但未明确要求 → 默认仍走本地计算路径，factor-engine 内部按需自行 fallback
            ctx.metadata["factor_source"] = "auto"
        else:
            ctx.metadata["factor_source"] = "local"

        # R4（REQ-20260923-jt-oos）：OOS 时间切分默认开启，写入 ctx.metadata["OOS"] 单一事实源。
        # 默认前 80% 训练 / 后 20% 作样本外（OOS）；split_ratio / split_date / enabled 可经
        # 环境变量覆盖默认值（OOS_SPLIT_RATIO / OOS_SPLIT_DATE / OOS_ENABLED）。strategy-model-engine
        # 的 run() 从同一字段取数，保证配置单一事实源、指纹同源读取。
        # AC3 修复：split_ratio 未显式配置时保留 None（不再预填 0.8）——0.8 兜底由
        # strategy-model-engine._resolve_oos_config 在比例分支处回落；None 语义 =「用户未显式配置」，
        # 使「仅设 OOS_SPLIT_DATE」能通过互斥判定走 by_date 分支（缓存指纹侧对 None 已回落 0.800，不受影响）。
        _oos_enabled = os.environ.get("OOS_ENABLED", "true").lower() not in ("0", "false", "no", "off")
        _oos_ratio_raw = os.environ.get("OOS_SPLIT_RATIO")
        _oos_ratio = None  # None = 用户未显式配置比例（显式性由 strategy-engine 侧判定）
        if _oos_ratio_raw is not None:
            try:
                _oos_ratio = float(_oos_ratio_raw)
            except (TypeError, ValueError):
                logger.warning("OOS_SPLIT_RATIO 解析失败，视为未显式配置: %r", _oos_ratio_raw)
        _oos_date = os.environ.get("OOS_SPLIT_DATE")  # "YYYY-MM-DD" 或 None
        ctx.metadata["OOS"] = {
            "enabled": _oos_enabled,
            "split_ratio": _oos_ratio,
            "split_date": _oos_date,
        }
        logger.info("OOS 配置默认填充: enabled=%s, split_ratio=%s, split_date=%s", _oos_enabled, _oos_ratio, _oos_date)

        # 数据源优先级意图解析（方案 D）：
        # 用户可通过对话明确指定数据源优先级（如"用 wind 取数据"）。
        # 匹配到 → 写入 ctx.data_sources，覆盖环境变量 DATA_BACKENDS。
        # 未匹配到 → ctx.data_sources 保持 None，由 data-engine 走环境变量 → 默认值。
        data_sources = self._parse_data_sources_intent(user_input)
        if data_sources:
            ctx.data_sources = data_sources
            logger.info(f"检测到数据源优先级意图 → ctx.data_sources={data_sources}（覆盖环境变量 DATA_BACKENDS）")

        logger.info(
            f"意图解析完成: 目标阶段={target_stages}, 股票池={ctx.stock_pool or '全市场'}, "
            f"factor_source={ctx.metadata.get('factor_source')}, "
            f"data_sources={ctx.data_sources or '(走默认链)'}, "
        )
        self.ctx = ctx
        return ctx

    def _task_fingerprint(self, stage: str) -> str:
        """计算当前任务在指定阶段的指纹（P0-B/Critical-3）。

        指纹输入 = 阶段名 + 任务语义身份（股票池/日期区间/数据源/报告模板/因子源
        /策略意图/策略名/策略参数/benchmark）+ 阶段集。任一变化即视为不同任务，
        既有产物不可复用。

        ⚠️ 关键修正（2026-08-29，OPEN-2026-0828-10 扩面时实测发现）：
        原实现把 `task_id` 计入指纹，而 task_id 由 parse_intent 生成为挂钟时间戳
        （`datetime.now():%Y%m%d%H%M%S`），每次运行必然不同 → 指纹恒定失配 →
        **缓存在真实使用路径上无法命中**（同任务重跑也一律重算）。

        实测支撑（三次调用同一意图 '回测 比亚迪 近3年'，间隔 >1s 保证秒级时间戳跳变）：
        得到三个互不相同的指纹（b614462e… / e7487ef2… / 42ae52d7…）。修正后同一
        场景三次指纹恒为 00dba51946c6…。注意：磁盘上存有 6 个历史 sidecar（由过往
        运行写入），但它们写完后即因 task_id 变化而在下次运行时失配——写入存在不等于
        命中存在，缓存的收益（跳过重算）从未真正兑现。

        副作用（需知悉，非本修复引入）：DATA/FACTOR 两阶段试点之所以「稳定」，很
        大程度是因为缓存从未被命中、每次都在重算。这意味着修复后首次进入真实的
        「命中」路径，缓存复用行为将第一次真正生效，需在运行中观察其表现。

        现改为不计入 task_id，改用**任务语义身份**字段（跨运行稳定、跨任务相异）。

        为何不用 hash(全部参数)：过细的指纹（如含运行时间戳/task_id）会让缓存永远
        失效，失去缓存意义；过粗（如原逻辑仅判 exists）则跨任务串数据。此处取这组
        字段是二者的平衡点。

        未知字段一律按空字符串/空容器处理（缺失即参与计算，保证缺失状态变化也能被
        感知）。
        """
        stock_pool = getattr(self.ctx, "stock_pool", None) or []
        # 排序后参与计算，避免同一股票池不同顺序被判为不同任务
        pool_key = ",".join(sorted(str(c) for c in stock_pool))
        metadata = getattr(self.ctx, "metadata", None) or {}
        strategy_params = getattr(self.ctx, "strategy_params", None) or {}
        # R-DEP-3（REQ-20260923-jt-oos）：OOS 配置进入缓存指纹，杜绝「旧全期模型被当 OOS」。
        # ratio 归一为定长串 "0.800"（与配置 0.8 稳定对应），date 缺省空串，保证跨运行稳定、
        # 跨配置相异。OOS 默认开启后，存量（无 OOS 字段的）sidecar 必然失配 → 自动重算。
        _oos_cfg = metadata.get("OOS") if isinstance(metadata, dict) else None
        if not isinstance(_oos_cfg, dict):
            _oos_cfg = {}
        _oos_enabled_fp = bool(_oos_cfg.get("enabled", True))
        _oos_ratio_raw = _oos_cfg.get("split_ratio")
        if _oos_ratio_raw is None:
            _oos_ratio_raw = 0.8
        try:
            _oos_ratio_fp = f"{float(_oos_ratio_raw):.3f}"
        except (TypeError, ValueError):
            _oos_ratio_fp = "0.800"
        _oos_date_fp = _oos_cfg.get("split_date") or ""
        payload = {
            "stage": stage,
            # 语义身份字段（不含 task_id —— 见上方 docstring 修正说明）
            "stock_pool": pool_key,
            "start_date": getattr(self.ctx, "start_date", "") or "",
            "end_date": getattr(self.ctx, "end_date", "") or "",
            "benchmark": getattr(self.ctx, "benchmark", "") or "",
            "strategy_name": getattr(self.ctx, "strategy_name", "") or "",
            "strategy_params": strategy_params,
            "data_sources": list(getattr(self.ctx, "data_sources", None) or []),
            "target_stages": list(getattr(self.ctx, "target_stages", None) or []),
            "factor_source": str(metadata.get("factor_source", "") or ""),
            "report_template": str(metadata.get("report_template", "") or ""),
            "strategy_required": bool(metadata.get("strategy_required", False)),
            "oos": {"enabled": _oos_enabled_fp, "split_ratio": _oos_ratio_fp, "split_date": _oos_date_fp},
        }
        canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def _cache_fp_path(self, artifact_path: str) -> str:
        """缓存指纹 sidecar 路径。"""
        return str(artifact_path) + _CACHE_FP_SUFFIX

    def _cache_fingerprint_matches(self, stage: str, artifact_path: str) -> bool:
        """既有产物是否由**同一任务**产生。

        无 sidecar 时的处置（关键取舍）：
          视为**不匹配**（重算）+ 补写 sidecar。原因是本修复上线前的存量产物
          无法确定归属任务，若按「匹配」放行则本次修复对存量无效；宁可多算一次
          （安全侧），也不让跨任务串数据的风险延续。
        """
        fp_path = self._cache_fp_path(artifact_path)
        if not os.path.exists(fp_path):
            return False
        try:
            with open(fp_path, encoding="utf-8") as f:
                saved = json.load(f)
        except (ValueError, OSError):
            return False
        return saved.get("fingerprint") == self._task_fingerprint(stage)

    def _cache_is_stale(self, stage: str, artifact_path: str) -> bool:
        """产物是否超过新鲜度阈值（OPEN-2026-0828-10 二期，2026-08-29）。

        这是缓存复用的**第二道闸**：第一道闸 `_cache_fingerprint_matches` 回答
        「是不是本任务产的」，本闸接着回答「即使是本任务产的，是否已过期」。
        两闸串联——指纹不匹配时不调用本方法（重算即可，无需再判时效）。

        判定依据：产物文件自身 mtime（非 sidecar 的 written_at）。理由：sidecar
        对存量产物可能缺失，而 mtime 恒存在；且用户手工替换产物文件时 mtime 会变，
        而 sidecar 不会变——用 mtime 更贴近「产物内容实际有多旧」。

        返回 True = 陈旧（不命中，走重算）。
        阈值 <=0 时禁用新鲜度校验（恒返回 False），保持与二期上线前一致的行为。

        异常一律按「不陈旧」处理（放行）：时效校验是优化项而非安全项，
        拿不到 mtime 时宁可复用现有产物，也不因校验失败击穿主流程。
        """
        if CACHE_MAX_AGE_DAYS <= 0:
            return False
        try:
            age_days = (time.time() - os.path.getmtime(artifact_path)) / 86400.0
        except OSError:
            return False
        if age_days <= CACHE_MAX_AGE_DAYS:
            return False
        logger.warning(
            f"P0-B/Critical-3 阶段 {stage} 缓存已陈旧（{age_days:.2f} 天 > "
            f"QUANT_CACHE_MAX_AGE_DAYS={CACHE_MAX_AGE_DAYS:g}），忽略既有产物并重算: {artifact_path}"
        )
        return True

    def _write_cache_fingerprint(self, stage: str, artifact_path: str) -> None:
        """写入/刷新缓存指纹 sidecar（阶段成功产出后调用）。"""
        fp_path = self._cache_fp_path(artifact_path)
        payload = {
            "fingerprint": self._task_fingerprint(stage),
            "stage": stage,
            "written_at": datetime.now().isoformat(timespec="seconds"),
        }
        try:
            with open(fp_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, indent=2)
        except OSError as e:
            # 指纹写失败不阻断主流程（降级为「下次重算」），但必须告警：
            # 静默失败会让缓存校验形同虚设。
            logger.warning(f"P0-B/Critical-3 写入缓存指纹失败（下次将重算）: {fp_path}: {e}")

    # ── 缓存命中时的策略披露三键恢复（OPEN-2026-0830-04）──────────────
    # 读取方：reports-engine/scripts/strategy_disclosure.py 的
    #   disclosure_from_metadata() → 读 metadata["BACKTEST"] 下的
    #   strategy_label / strategy_actual / data_provenance 三键。
    #
    # ⚠️ 键名口径：是 strategy_label / strategy_actual，**不是** label / actual。
    #   台账 OPEN-2026-0830-04 原文用简写 label/actual；按简写写入会再次造成
    #   「写入键集合 与 读取键集合 零交集」——即本次缺陷的原始形态。
    #
    # 为何三键都要补（Turing 隔离变量实验，本次已独立复现 probe_c.py）：
    #   | 补哪些键             | label_matches_actual | 红灯 |
    #   | 只补 data_provenance | false                | 不灭 |
    #   | 三键全补             | true                 | 灭   |
    #   只补 provenance 时红灯不灭，故必须三键全补。
    _CACHE_DISCLOSURE_PROVENANCE = "cached_artifact"
    _STRATEGY_ALIAS_TO_ENUM = {
        "rule_ma": "rule_ma",
        "ma": "rule_ma",
        "ma20": "rule_ma",
        "ma_cross": "rule_ma",
        "均线": "rule_ma",
        "factor_ml": "factor_ml",
        "factor": "factor_ml",
        "多因子": "factor_ml",
    }

    def _cache_disclosure_keys(self, stage: str) -> Dict[str, Any]:
        """缓存命中时，尽力恢复该阶段的策略披露三键。

        恢复顺序（能恢复多少恢复多少，恢复不到一律显式 unknown，**绝不编造**）：
          · strategy_actual / strategy_label：
              1. 复用 ctx.metadata[stage] 中**上一轮遗留**的声明（若已是具体枚举）；
              2. 否则由 ctx.strategy_name 经别名归一推导——归一化规则与
                 backtest-engine 的 resolve_strategy_name 同构；且
                 ctx.strategy_name 已参与任务指纹（_task_fingerprint），
                 指纹匹配即「本轮与产出该缓存的那轮策略名一致」，故该推导可信；
              3. 仍推导不出 → unknown（不猜测具体策略名）。
          · data_provenance：恒为 cached_artifact（本轮确未重算，这是事实）。

        ⚠️ 不编造原则：编造具体策略名 = 把「未知」伪装成「已知」，比留 unknown
           更危险——读者会据此信任一份来源不明的产物。
        """
        prev: Dict[str, Any] = {}
        try:
            cand = self.ctx.metadata.get(stage)
            if isinstance(cand, dict):
                prev = cand
        except Exception:  # noqa: BLE001
            prev = {}

        actual = str(prev.get("strategy_actual") or "")
        label = str(prev.get("strategy_label") or "")

        if actual not in ("rule_ma", "factor_ml"):
            raw_name = str(getattr(self.ctx, "strategy_name", "") or "")
            key = raw_name.strip().lower()
            derived = self._STRATEGY_ALIAS_TO_ENUM.get(key, self._STRATEGY_ALIAS_TO_ENUM.get(raw_name.strip(), ""))
            actual = derived if derived else "unknown"
            if not label:
                # 标签取推导出的枚举或用户原始写法；均无则留空串
                # （空标签会让 label_matches_actual 为 false —— 这是「确实未声明」
                #   的真实反映，不伪装成一致）
                label = derived or raw_name or ""

        return {
            "strategy_label": label,
            "strategy_actual": actual,
            "data_provenance": self._CACHE_DISCLOSURE_PROVENANCE,
        }

    def execute_stage(self, stage: str, step_num: int) -> bool:
        """执行单个阶段，调用对应子 Skill"""
        logger.info(f"=== 开始执行阶段 Step {step_num}: {stage} ===")

        # REPORT 阶段：报告真实产物直接写入归档 step 目录（report_output_dir），
        # 而非 workspace/reports/。该目录注入 ctx.metadata，reports-engine 据此直接落盘。
        report_output_dir = ""
        if stage == "REPORT" and self.archiver:
            self.archiver.create_step_dir(step_num, stage)
            report_output_dir = os.path.join(self.archiver.step_dirs.get(stage, ""), "artifacts")
            if report_output_dir:
                os.makedirs(report_output_dir, exist_ok=True)
                self.ctx.metadata["report_output_dir"] = report_output_dir

        artifact_file = EXPECTED_ARTIFACTS.get(stage)
        # 模板报告模式生成 technical_report.html + fundamental_report.html，
        # 缓存检查以 technical_report.html 为准（reports-engine 返回的第一份产物）
        if (
            stage == "REPORT"
            and getattr(self.ctx, "metadata", {}).get("report_template") in ("both", "technical", "fundamental")
            and not self.ctx.get_artifact("BACKTEST")
        ):
            artifact_file = "technical_report.html"
        if stage == "REPORT":
            # 报告产物以归档 step 目录为缓存检查位置
            stage_dir = report_output_dir or REPORT_DIR
        else:
            stage_dir = {
                "DATA": DATA_DIR,
                "FACTOR": FACTOR_DIR,
                "MODEL": MODEL_DIR,
                "BACKTEST": BACKTEST_DIR,
                "PORTFOLIO": PORTFOLIO_DIR,
                "EXECUTION": EXECUTION_DIR,
                "REPORT": REPORT_DIR,
            }.get(stage, WORK_DIR)

        artifact_path = os.path.join(stage_dir, artifact_file) if artifact_file else None

        if self.archiver and stage != "REPORT":
            self.archiver.create_step_dir(step_num, stage)

        # P0-B/Critical-3（2026-08-28 立项 / 2026-08-29 扩面到全 7 阶段）：
        # 缓存命中须校验任务指纹。
        # 原逻辑仅 os.path.exists 即跳过，产物名为全局固定常量且落在共享目录，
        # 导致「任务 A（比亚迪近 3 年）跑完 → 跑任务 B（沪深 300 近 1 年）」时
        # B 静默复用 A 的数据。属**不报错的静默错误**——回测结论建立在错误数据上，
        # 且 run_manifest 还会为错误产物生成看似合法的 sha256 血缘。
        # 处置：全 7 阶段一律校验指纹；无 sidecar 视为不匹配（安全侧重算）。
        #
        # 二期（2026-08-29）追加第二道闸：指纹匹配后再校验产物新鲜度。
        # 指纹是「身份」判据（是否本任务），时效是「新鲜度」判据（是否已过期）；
        # 只有两闸都过才复用。仅靠指纹时，同一任务一年前的产物仍会被复用。
        _cache_usable = False
        if artifact_path and os.path.exists(artifact_path) and not self._force_refresh:
            if not self._cache_fingerprint_matches(stage, artifact_path):
                logger.warning(
                    f"P0-B/Critical-3 阶段 {stage} 缓存指纹不匹配（任务参数已变），忽略既有产物并重算: {artifact_path}"
                )
            elif self._cache_is_stale(stage, artifact_path):
                # 陈旧告警已在 _cache_is_stale 内记录，此处仅阻断复用
                pass
            else:
                _cache_usable = True

        if _cache_usable:
            logger.info(f"阶段 {stage} 产物已存在，跳过: {artifact_path}")
            self.ctx.update_artifact(stage, artifact_path)
            # W1.5（P0 根治）：缓存命中也必须写 ctx.metadata[stage]。
            # 缓存命中走的是 `return True` 早退分支，**不经过**下方
            # `ctx.metadata[stage] = _merge_stage_metadata(...)`，故命中时该键
            # 保持缺失（或残留上一轮的值）。归因判据此前读到 None →
            # 既不出 skip 也不打横幅 → 每日照常产出错数字。
            # W4/F5 已让 EXECUTION 缓存从"永不命中"变为"可能命中"，此路径已变活。
            # 语义：本轮复用缓存 = **本轮一笔未执行** → orders_executed 声明为 0
            # （不推定、不猜值：本轮确实没跑），由 N2 闸门按 skipped 契约跳过。
            _cache_meta = {"source": "cache", "cache_hit": True}
            # OPEN-2026-0830-04：缓存命中也必须写策略披露三键。
            # 只写 source/cache_hit 时，与 disclosure_from_metadata 读取的
            # strategy_label / strategy_actual / data_provenance **零交集**
            # → 缓存命中后 data_provenance 恒为 unknown、label_matches_actual
            # 恒 false → 报告恒亮红灯（Turing 六阶段逐个实测）。
            # 三键须**全补**：只补 provenance 时红灯不灭（已复现验证）。
            _cache_meta.update(self._cache_disclosure_keys(stage))
            if stage == "EXECUTION":
                _cache_meta.update(
                    {
                        "degraded": None,  # 不是降级：本轮未执行，无降级与否可言
                        "orders_executed": 0,  # 本轮（缓存命中）确实一笔未成交
                        "skip_evidence": "EXECUTION 缓存命中，本轮未执行（不推定本轮有成交）",
                    }
                )
            _prev_meta = self.ctx.metadata.get(stage)
            if isinstance(_prev_meta, dict):
                # 合并而非覆盖：本轮声明优先，保留阶段自声明/上游遗留的其它键
                self.ctx.metadata[stage] = {**_prev_meta, **_cache_meta}
            else:
                self.ctx.metadata[stage] = _cache_meta
            if self.archiver:
                self.archiver.record_step_result(
                    stage, {"success": True, "artifact_path": artifact_path, "metadata": {"source": "cache"}}
                )
                # P1-3.5: 传入上游 inputs 血缘（ctx.artifacts 中除当前阶段外的产物）
                upstream_inputs = [v for k, v in self.ctx.artifacts.items() if k != stage and v]
                if stage != "REPORT":
                    self.archiver.save_artifact_copy(stage, artifact_path, inputs=upstream_inputs)
                else:
                    # 缓存命中时报告已在归档目录，仅需补充 sidecar manifest（血缘/哈希）
                    self.archiver._write_sidecar_manifest(artifact_path, upstream_inputs)
                self.archiver.record_stage_end(stage, "success")
                self.archiver.write_step_summary(stage, step_num)
            return True

        module_name = SKILL_MODULES.get(stage)
        if not module_name:
            error_msg = f"未找到阶段 {stage} 对应的 Skill 模块"
            logger.error(error_msg)
            self.ctx.add_error(error_msg)
            if self.archiver:
                self.archiver.record_step_result(stage, {"success": False, "error": error_msg})
                self.archiver.record_stage_end(stage, "failed")
                self.archiver.write_step_summary(stage, step_num)
            return False

        try:
            for key in list(sys.modules.keys()):
                if key == "scripts" or key.startswith("scripts."):
                    del sys.modules[key]
            _register_subskill_scripts(stage)
            # P0 阻断修复（2026-08-30）：上面的清理循环会一并删除主 scripts 包预注册的
            # scripts.atomic_io，而子引擎包内无该模块 → 子引擎 import 时 ModuleNotFoundError。
            # 必须在清理之后、子引擎 import 之前按路径重建注册（详见 _ensure_atomic_io_importable）。
            if not _ensure_atomic_io_importable():
                # 不静默、不降级：注册失败即让本阶段明确失败，避免带着坏导入继续跑。
                raise RuntimeError(f"atomic_io 无法注册到 sys.modules，子 Skill {module_name} 将导入失败")
            skill_module = importlib.import_module(module_name)
        except Exception as e:
            # 放宽捕获：库已安装但导入期抛非 ImportError（如 cvxpy/pypfopt
            # 加载期 AttributeError/TypeError）也应降级而非击穿 run_pipeline
            error_msg = _diagnose_skill_import_failure(stage, module_name, e)
            logger.error(error_msg)
            self.ctx.add_error(error_msg)
            if self.archiver:
                self.archiver.record_step_result(stage, {"success": False, "error": error_msg})
                self.archiver.record_stage_end(stage, "failed")
                self.archiver.write_step_summary(stage, step_num)
            return False

        try:
            # 记录运行前的 stage metadata 快照：子引擎可能在 run() 内以
            # 「自声明」方式直接往 ctx.metadata[stage] 写键（如 backtest-engine
            # 的 _declare_strategy），这些键**不在**其返回值里。下方合并时
            # 据此区分「本次运行声明的」与「上一次遗留的」，避免复活陈旧状态。
            # ⚠️ 必须深拷贝（OPEN-2026-0830-02 / F-1）：浅拷贝只复制外层 dict，
            #    值对象仍与原 dict 共享，子引擎就地修改可变值时快照被同步污染，
            #    合并函数会误判「本次未改动」而丢弃该键。详见 _snapshot_stage_metadata。
            _declared_before = _snapshot_stage_metadata(self.ctx.metadata.get(stage))

            result = skill_module.run(self.ctx)
            if self.archiver:
                self.archiver.record_step_result(stage, result)
            if result.get("success"):
                artifact = result.get("artifact_path", "")
                self.ctx.update_artifact(stage, artifact)
                # 合并而非整键覆盖（2026-08-30 修复）：保留子引擎在 run() 期间
                # 自声明、但未包含在返回值里的键。详见 _merge_stage_metadata 注释。
                stage_meta = _merge_stage_metadata(
                    _declared_before,
                    self.ctx.metadata.get(stage),
                    result.get("metadata"),
                )
                self.ctx.metadata[stage] = stage_meta
                # P1-4 阶段间 schema 校验（软校验，不阻断流程，遵循零回归）
                schema_cls = STAGE_SCHEMA_MAP.get(stage)
                if schema_cls is not None and stage_meta:
                    safe_validate_payload(stage_meta, schema_cls, stage=stage)
                if self.archiver:
                    # P1-3.5: 传入上游 inputs 血缘（ctx.artifacts 中除当前阶段外的产物）
                    upstream_inputs = [v for k, v in self.ctx.artifacts.items() if k != stage and v]
                    if stage != "REPORT":
                        # REPORT 阶段产物已直接写入归档 step 目录，无需再复制
                        self.archiver.save_artifact_copy(stage, artifact, inputs=upstream_inputs)
                    else:
                        # 报告已在归档目录，仅需补充 sidecar manifest（血缘/哈希）
                        self.archiver._write_sidecar_manifest(artifact, upstream_inputs)
                    # 处理多产物场景（如非量化 both 模式生成技术面+基本面两份报告）
                    all_artifacts = result.get("metadata", {}).get("all_artifacts", [])
                    for extra in all_artifacts:
                        if extra and extra != artifact:
                            if stage != "REPORT":
                                self.archiver.save_artifact_copy(stage, extra, inputs=upstream_inputs)
                            else:
                                self.archiver._write_sidecar_manifest(extra, upstream_inputs)
                    # T3-7: FACTOR 阶段额外归档 alphalens 报告目录（环境变量启用时存在）
                    if stage == "FACTOR":
                        alphalens_dir = result.get("metadata", {}).get("alphalens_report_dir", "")
                        if alphalens_dir and os.path.isdir(alphalens_dir):
                            self.archiver.save_artifact_copy(stage, alphalens_dir, inputs=upstream_inputs)
                logger.info(f"阶段 {stage} 执行成功, 产物: {artifact}")
                # P0-B/Critical-3：阶段成功产出后刷新任务指纹，
                # 使同参数的下次运行可安全复用缓存，跨任务则自动重算。
                if artifact and os.path.exists(artifact):
                    self._write_cache_fingerprint(stage, artifact)
                if self.archiver:
                    self.archiver.record_stage_end(stage, "success")
                    self.archiver.write_step_summary(stage, step_num)
                return True
            else:
                error_msg = result.get("error", "未知错误")
                logger.error(f"阶段 {stage} 执行失败: {error_msg}")
                self.ctx.add_error(f"{stage}: {error_msg}")
                if self.archiver:
                    self.archiver.record_stage_end(stage, "failed")
                    self.archiver.write_step_summary(stage, step_num)
                return False
        except Exception as e:
            error_msg = f"阶段 {stage} 执行异常: {str(e)}"
            logger.exception(error_msg)
            self.ctx.add_error(error_msg)
            if self.archiver:
                self.archiver.record_step_result(stage, {"success": False, "error": error_msg})
                self.archiver.record_stage_end(stage, "failed")
                self.archiver.write_step_summary(stage, step_num)
            return False
        # 注意（P0 修复 2026-09-07，勿在此加 finally 复位 scripts）：
        #   A5 判据 3 在 run_pipeline 内、DATA 阶段返回后紧接着执行
        #   `from scripts.synthetic_provenance import read_synthetic_marker`
        #   （本文件 L1569），依赖 sys.modules['scripts'] 仍指向 **data-engine**
        #   子包。若在每阶段结束时就复位为主包，A5 回读标记会 ImportError →
        #   静默降级为「未知、不阻断」→ 合成数据被放行（实测回归）。
        #   故复位只在 run_pipeline 收尾做（见 run_pipeline 末尾 _restore_main_scripts）。

    def run_pipeline(self, user_input: str = None, ctx: Context = None, llm_responses: dict = None) -> dict:
        """
        执行全流程管道

        参数:
            user_input: 用户自然语言输入（与 ctx 二选一）
            ctx: 预构建的 Context 对象（与 user_input 二选一）
            llm_responses: 可选，外部传入的 LLM 分析结果，用于覆盖 skill 内部生成的解读。
                          格式 {"technical": {...}, "fundamental": {...}}
                          注意：reports-engine 已在内部自动调用 LLM 并注入，
                          此参数仅在需要外部覆盖时使用。
        """
        if ctx:
            self.ctx = ctx
            # ── -c 空跑告警（REQ-2026-1015 用户反馈③-2）────────────────────
            # `-c` 传入 Context 会完全绕过 parse_intent：若该 Context 的
            # user_intent/target_stages 均为空，下方阶段循环零迭代，
            # 管线以 success=True、退出码 0 空跑结束（实测约 10 秒），
            # 且无任何告警——调用方容易把"空跑成功"误当"任务完成"。
            # 设计语义不变（仍空跑成功），只补可见告警。
            if not self.ctx.user_intent and not self.ctx.target_stages:
                logger.warning(
                    "-c 模式未含意图与目标阶段，管线将空跑（0 阶段执行、success=True）；"
                    "多股票需求应把代码写进 -i 文本，或确认 Context JSON 的 "
                    "user_intent/target_stages 字段已正确填充"
                )
        elif user_input:
            self.ctx = self.parse_intent(user_input)
        else:
            return {"success": False, "error": "需要提供 user_input 或 ctx"}

        self.archiver = RunArchiver(ARCHIVE_DIR)
        run_dir = self.archiver.create_run(self.ctx.task_id)
        self.ctx.run_dir = run_dir
        logger.info(f"运行归档目录: {run_dir}")

        # P0-4 Frozen Core：run_pipeline 开始时记录 git status 快照
        if self._git_tracker is not None:
            try:
                self._git_tracker.pre_snapshot()
            except Exception as e:
                logger.debug(f"P0-4 pre_snapshot 跳过: {e}")

        results = {
            "success": True,
            "completed_stages": [],
            "failed_stages": [],
            # W3：报告级 skipped 清单（[{report_type, skip_reason}, ...]）。
            # 与 failed_stages **并列而非合并**——skip 是"本轮无数据可归因"，
            # failed 是"阶段跑挂了"，两者语义与处置完全不同（详见下方读取处注释）。
            "skipped_reports": [],
            # 2026-09-07：阶段能力预检告警（缺失子技能目录 → 该阶段必然失败）。
            # 仅**告知**，不改变成败语义；缺失阶段仍照常执行并如实失败。
            "capability_warnings": [],
            "capability_degraded": False,
            "summary": "",
            "archive_dir": run_dir,
            "llm_prompts": {},
            "skill_version": SKILL_VERSION,
        }

        # 运行产物版本戳（OPEN-2026-1008-08①）：CLI 最终 JSON 与归档产物统一带 skill 版本
        # 权威源 = SKILL.md frontmatter metadata.jingni.version（本仓无 config.py VERSION 常量）
        results["skill_version"] = SKILL_VERSION
        results.setdefault("metadata", {})["skill_version"] = SKILL_VERSION

        # P1-2 显式 FSM 校验层（不替换 STAGES，只校验转移合法性）
        fsm = DailyFSM()
        fsm_current = "INITIALIZED"
        self.ctx.metadata["fsm_transitions"] = []

        # ── 阶段能力预检（2026-09-07）：缺失即**提前明确告警** ──────────────
        # 背景：共享层（B 树）曾因分发裁剪缺失 execution-monitor-engine，
        #   EXECUTION 阶段直到**跑到那一步**才 ImportError 失败。更糟的是
        #   失败后 FSM 转 DEGRADED 继续跑，最终 `success` 仍为 True（实测），
        #   调用方只看 success 会误以为全通——静默降级比报错更危险。
        #
        # 处置：管线开始前一次性体检，把「哪些阶段跑不了」**提前**说出来，
        #   并写入 results["capability_warnings"] 供调用方读取。
        #
        # ⚠️ 纪律：本检查**不改变任何阶段的成败语义**，不跳过、不 mock、
        #   不伪造产物。缺失阶段仍会照常执行并如实失败——否则等于把明确的
        #   失败降级成静默通过，与 fail-closed 原则相悖。
        #   本检查的价值是**提前告知 + 可诊断**，不是放行。
        missing = _missing_stage_dirs(self.ctx.target_stages)
        if missing:
            for stage, rel_dir in missing:
                # rel_dir 由 _missing_stage_dirs 按布局形态返回：目录形态带尾 "/"、
                # 文件形态（压平布局）不带——故此处不再追加 "/"。
                warn = f"阶段 {stage} 能力缺失：未找到 {rel_dir}。本阶段将失败（共享层分发裁剪或子技能未安装）。"
                logger.error(f"[能力预检] {warn}")
                results["capability_warnings"].append({"stage": stage, "dir": rel_dir, "message": warn})
            results["capability_degraded"] = True
            self.ctx.metadata["capability_warnings"] = results["capability_warnings"]

        for step_num, stage in enumerate(self.ctx.target_stages, 1):
            # P1-2.6: 阶段间 FSM 转移校验
            try:
                fsm_current = fsm.transition(fsm_current, stage)
                self.ctx.metadata["fsm_transitions"].append({"from": fsm_current, "to": stage})
            except ValueError as fsm_err:
                logger.error(f"P1-2 FSM 非法转移: {fsm_err}")
                self.ctx.add_error(f"FSM: {fsm_err}")
                results["success"] = False
                break

            success = self.execute_stage(stage, step_num)
            if success:
                results["completed_stages"].append(stage)
                # ── P2-6 可观测性（2026-10-16）：FACTOR 类别跳过上浮 ──
                # 背景（20261015 部署端实测）：pit_guard 路径解析失败使
                # financial/valuation 类别被静默跳过，skipped_categories 只在
                # ctx.metadata["FACTOR"] 与日志里，result JSON 顶层
                # capability_warnings 恒空、capability_degraded 恒 False，
                # 调用方（agent）无从感知基本面章节为何渲染空壳。
                # 处置：FACTOR 阶段成功后回读 skipped_categories，
                # 非空即追加能力降级告警。仅告知、不改成败语义——
                # 与上方「阶段能力预检」同纪律（提前告知 + 可诊断，不放行不放败）。
                # capability_degraded 无退出码消费方（factor-engine/engine.py
                # D-3 注释实测），置位安全。
                if stage == "FACTOR":
                    _fa_meta = self.ctx.metadata.get("FACTOR", {}) or {}
                    _skipped = _fa_meta.get("skipped_categories", []) if isinstance(_fa_meta, dict) else []
                    # P1（2026-10-16）：skipped_reasons 结构化原因随告警透出
                    # （category → source_failed/no_data/compute_failed），
                    # 调用方按 reason 分派处置；旧产物无该键时退化为纯类别清单
                    _reasons = _fa_meta.get("skipped_reasons", {}) if isinstance(_fa_meta, dict) else {}
                    _reasons = _reasons if isinstance(_reasons, dict) else {}
                    if _skipped:
                        _detail = "、".join(f"{c}({_reasons[c]})" if c in _reasons else str(c) for c in _skipped)
                        _msg = (
                            f"FACTOR 阶段因子类别 [{_detail}] "
                            f"计算失败或缺少依赖数据被跳过"
                            f"（reason: source_failed=取数链未交付 / no_data=算完为空 / "
                            f"compute_failed=计算异常）；"
                            f"依赖这些类别的报告章节（如基本面估值/财务健康）将渲染降级提示。"
                            f"详见 master 日志中 a-share-factor-engine 的 WARNING 行。"
                        )
                        logger.warning(f"[能力降级] {_msg}")
                        results["capability_warnings"].append({"stage": "FACTOR", "message": _msg})
                        results["capability_degraded"] = True
                # P1-2.7: data_quality abort → MANUAL_ATTENTION
                if stage == "DATA":
                    dq = self.ctx.metadata.get("DATA", {}).get("data_quality", {})
                    if isinstance(dq, dict) and dq.get("mode") == "abort":
                        logger.error("P1-2 数据质量 abort → 转入 MANUAL_ATTENTION")
                        try:
                            fsm.transition(fsm_current, STATE_MANUAL_ATTENTION)
                        except ValueError:
                            pass
                        results["success"] = False
                        break

                    # ── A5（2026-08-29）：合成数据进下游**阻断** ──────────
                    # DATA 阶段虽已在写入侧做 A4（规模一致性）与 R2（来源）
                    # 两道校验，但二者只在 **data-engine 内部**生效：
                    #   ① 缓存短路路径历史上可绕过（本次已一并修复）；
                    #   ② 外部注入/手工放置的产物不经过 data-engine；
                    #   ③ 下游 5 个引擎对 is_synthetic **零感知**（实测
                    #      backtest/factor/strategy-model/reports/portfolio-risk
                    #      四个 engine.py 命中数均为 0）。
                    # 任一道被绕过，合成数据都会静默流入 FACTOR→MODEL→
                    # BACKTEST→REPORT，最终渲染成格式合规的「0.00%」——
                    # 这是 2026-08-28 run2 事故的完整传导链。
                    #
                    # 处置：在**管线主干**再设一道独立关卡。此处是唯一能
                    # 拦住「任何来源的合成数据」的位置——不依赖 data-engine
                    # 是否执行、不依赖产物怎么来的，只看 DATA 阶段最终落在
                    # ctx 里的来源结论。
                    #
                    # 判据优先级（**由强到弱**，任一命中即阻断）：
                    #   1. source_provenance.status == "fail"  → 阻断（写入侧已判）
                    #   2. is_synthetic is True                → 阻断（元数据显式声明）
                    #   3. **回读产物本身**的 attrs 标记        → 阻断（见下方说明）
                    # 仅当三者都缺失/未知时放行，并在 results 中标注 unknown
                    # 以免静默。
                    #
                    # 为何必须有第 3 条（实测踩坑，本条是 A5 的关键）：
                    #   `ctx.metadata[stage] = result.get("metadata", {})`
                    #   （本文件 L873）是**整键覆盖**，DATA 阶段返回的 metadata
                    #   会完全替换掉此前 ctx 里的内容。而 data-engine 在
                    #   「产物无 attrs 标记」时（外部注入/手工放置/老版本产物），
                    #   其 metadata 的 is_synthetic 值为 **None**——
                    #   仅凭 1、2 两条会**漏放**这类产物。
                    #   故 A5 必须自己回读产物 attrs，不依赖 data-engine 的转述。
                    #   这是 A5 相对 data-engine 内部校验的**独立价值**：
                    #   后者可被 L873 的覆盖语义架空，前者直读产物、无法被绕过。
                    _dm = self.ctx.metadata.get("DATA", {}) or {}
                    _sp = _dm.get("source_provenance") or {}
                    _syn = _sp.get("is_synthetic", _dm.get("is_synthetic"))

                    # 第 3 条：直读产物（仅在 1、2 未命中时做，避免无谓 IO）
                    _artifact_syn = None
                    if not (_sp.get("status") == "fail" or _syn is True):
                        _dpath = self.ctx.get_artifact("DATA")
                        if _dpath and os.path.exists(_dpath):
                            try:
                                from scripts.synthetic_provenance import (
                                    read_synthetic_marker,
                                )

                                _artifact_syn = read_synthetic_marker(_dpath)
                            except Exception as _ae:  # noqa: BLE001
                                # 读不到标记不阻断（老版本产物无 attrs 是常态），
                                # 但留痕，避免"读失败"被误当成"已核实为真实"
                                logger.warning(f"A5 产物标记回读失败（按未知处理，不阻断）: {_ae}")
                                _artifact_syn = None

                    if _sp.get("status") == "fail" or _syn is True or _artifact_syn is True:
                        logger.error(
                            "A5 阻断：DATA 阶段产物为合成兜底数据，禁止进入下游。"
                            f"source_provenance={_sp}。合成数据是几何布朗运动生成的"
                            "随机数，与其冒充的标的毫无关系——基于它算出的年化/"
                            "夏普/回撤全是无意义噪声，但会渲染成格式合规的数字。"
                            "请修复数据源后重跑；若确需流程验证，请显式改用"
                            "真实数据或接受该结论不可用于任何投资判断。"
                        )
                        try:
                            fsm.transition(fsm_current, STATE_MANUAL_ATTENTION)
                        except ValueError:
                            pass
                        results["success"] = False
                        results["abort_reason"] = (
                            "synthetic_data_blocked: DATA 阶段产物为合成兜底数据，禁止进入 FACTOR/MODEL/BACKTEST/REPORT"
                        )
                        results["synthetic_data_blocked"] = True
                        break

                    results["data_provenance"] = _sp if _sp else {"status": "unknown", "is_synthetic": None}
            else:
                results["failed_stages"].append(stage)
                # P1-2.9: 异常时创建 IncidentFSM 重试
                if stage not in ["DATA", "BACKTEST"]:
                    # P0-B/Critical-1（2026-08-28）：降级不得把「带病状态」送进真实下单。
                    # 关键拦截点——若上游（MODEL/BACKTEST/PORTFOLIO）已失败且当前为
                    # live 实盘，后续 EXECUTION 会用未经验证的信号/权重向券商真金白银
                    # 报单。fail-closed 语义：live 下直接终止管线并转 FAILED，
                    # paper 保持既有降级行为不变（不阻断报告产出）。
                    if _is_live_mode() and "EXECUTION" in self.ctx.target_stages:
                        results["success"] = False
                        logger.error(
                            f"P0-B/Critical-1 live 实盘拒绝降级执行：阶段 {stage} 失败后 "
                            f"进入 DEGRADED，继续 EXECUTION 将以未经风控验证的信号下单。"
                            f"已终止管线（fail-closed）。如需排查，请切 TRADE_MODE=paper 复现。"
                        )
                        try:
                            fsm.transition(fsm_current, STATE_FAILED)
                        except ValueError:
                            pass
                        results.setdefault("abort_reason", "")
                        results["abort_reason"] = f"live_degraded_blocked: 阶段 {stage} 失败，实盘拒绝带病下单"
                        break

                    incident = IncidentFSM()
                    try:
                        incident.transition("DETECTED", "CLASSIFIED")
                        incident.transition("CLASSIFIED", "RETRYING")
                        incident.transition("RETRYING", "CLASSIFIED")
                        incident.transition("CLASSIFIED", "DEGRADED")
                        fsm.transition(fsm_current, STATE_DEGRADED)
                        fsm_current = STATE_DEGRADED
                        logger.warning(f"P1-2 阶段 {stage} 失败，FSM 转 DEGRADED")
                    except ValueError:
                        pass
                    continue
                if stage in ["DATA", "BACKTEST"]:
                    results["success"] = False
                    logger.error(f"关键阶段 {stage} 失败，停止管道")
                    break

        # 收集 llm_prompts 和 llm_status（从 REPORT 阶段 metadata 提取）
        if "REPORT" in results["completed_stages"]:
            report_meta = self.ctx.metadata.get("REPORT", {})
            llm_prompts = report_meta.get("llm_prompts", {})
            if llm_prompts:
                results["llm_prompts"] = llm_prompts
            results["llm_status"] = report_meta.get("llm_status", "unknown")
            # ── W3：报告级 skipped 契约——**读取而不判定** ──────────────────
            # 为什么不能并入 failed_stages：failed_stages 是**管线级**语义，
            # 由 execute_stage 返回 False 追加，连带 FSM 转 DEGRADED + CLI 非零退出。
            # 而 skip 是**报告级产物**语义（本轮无成交 → 这份报告按契约不产出），
            # 阶段本身 success=True。把 skip 升级成 failed 会让每日 15:00 的定时
            # 刷新天天转 DEGRADED、天天非零退出 → 告警疲劳、掩盖真故障。
            # 禁止用 stage_status 之类新键去重焊这两个语义——那是把问题搬回原地。
            if report_meta.get("skipped"):
                _skip = {
                    "report_type": report_meta.get("report_type", ""),
                    "skip_reason": report_meta.get("skip_reason", ""),
                }
                results["skipped_reports"].append(_skip)
                logger.info(
                    "报告按契约跳过（不计入 failed_stages）: %s / %s",
                    _skip["report_type"],
                    _skip["skip_reason"],
                )
            elif not self.ctx.get_artifact("REPORT"):
                # 契约违约：阶段成功、零产物、却没声明 skipped。记 WARN 不阻断——
                # 静默的零产物比显式的违约更危险，至少这里留了痕。
                logger.warning(
                    "报告契约违约：REPORT 阶段成功但零产物且未声明 skipped（success=True, artifact='', skipped 缺失）"
                )

        # 外部覆盖：如果传入了 llm_responses，重新注入归档 HTML
        if llm_responses and "REPORT" in results["completed_stages"]:
            self._inject_llm_to_archive(run_dir, llm_responses, results)

        results["summary"] = self._generate_summary()
        # skip 必须在摘要里**显式写出来**：用户看到的是"7 个阶段全绿"，
        # 若不说清"本次未产出归因报告"，就会被读成"归因报告也刷新好了"。
        for _skip in results["skipped_reports"]:
            results["summary"] += (
                f"\n本次未产出{_skip['report_type'] or ''}归因报告：本轮无成交（skip_reason={_skip['skip_reason']}）"
            )

        if self.archiver:
            self.archiver.write_pipeline_summary(
                completed=results["completed_stages"],
                failed=results["failed_stages"],
                target_stages=self.ctx.target_stages,
                user_intent=self.ctx.user_intent,
                task_id=self.ctx.task_id,
                errors=self.ctx.errors,
            )
            # P1-3.6: run 结束时落盘 run_manifest.json（含各阶段 sha256/latency/status）
            # 紧跟在 pipeline_summary 之后，作为血缘与可重放校验的权威记录
            try:
                manifest_path = self.archiver.write_run_manifest(inputs_sha256=self._collect_inputs_sha256())
                results["run_manifest"] = manifest_path
            except Exception as e:
                logger.warning(f"P1-3 write_run_manifest 失败（不阻断）: {e}")

        results["context"] = self.ctx.to_dict()

        # P0 修复（2026-09-07）：管道收尾时把 sys.modules['scripts'] 复位为**主**
        # scripts 包。阶段循环中每个阶段都会把该槽位切给自己（_register_subskill_scripts）
        # 且不恢复，于是 run_pipeline() 返回后同进程内的
        # `from scripts import <主包模块>`（如 E2E 校验脚本的 report_artifact_health）
        # 会命中最后一个阶段（REPORT→reports-engine）的子包而 ImportError
        # （实测 E2E 第 1 组即因此崩溃）。复位点必须在**此处**（循环外）而非每阶段
        # finally——A5 判据 3 依赖 DATA 阶段后 scripts 仍指向 data-engine（详见
        # execute_stage 末尾注释）。
        _restore_main_scripts()

        return results

    def _collect_inputs_sha256(self) -> Dict[str, str]:
        """P1-3: 收集各阶段上游输入产物的 sha256，用于 run_manifest 的 inputs_sha256 字段。

        对每个已执行的阶段，计算其产物文件的 sha256 作为下一阶段的输入指纹。
        返回 {stage: sha256} 映射（产物不存在的阶段跳过）。
        """
        try:
            from scripts.artifact_store import compute_sha256
        except ImportError:
            return {}

        inputs_sha: Dict[str, str] = {}
        for stage, path in self.ctx.artifacts.items():
            if not path or not os.path.isfile(path):
                continue
            try:
                inputs_sha[stage] = compute_sha256(path)
            except Exception:
                continue
        return inputs_sha

    def _inject_llm_to_archive(self, run_dir: str, llm_responses: dict, results: dict):
        """将 agent 传入的 LLM 分析结果注入归档 HTML 中，替换占位符"""
        inject_result = self.inject_llm(run_dir, llm_responses)
        if inject_result.get("injected_count", 0) > 0:
            results["metadata"] = results.get("metadata", {})
            results["metadata"]["llm_injected"] = True
            results["metadata"]["llm_injected_files"] = inject_result["injected_count"]

    def inject_llm(self, run_dir: str, llm_responses: dict) -> dict:
        """Agent 调用 LLM 后，将结果注入已归档的 HTML 报告

        两阶段执行流程：
        1. run_pipeline(ctx) → 生成报告(含占位符) → 返回 llm_prompts
        2. agent 调用 LLM → 拿到 llm_responses
        3. inject_llm(run_dir, llm_responses) → 替换占位符

        参数:
            run_dir: 归档目录路径（run_pipeline 返回的 archive_dir）
            llm_responses: LLM 分析结果，格式 {"technical": {...}, "fundamental": {...}}

        返回:
            {"injected_count": int, "injected_files": [str]}
        """
        import html as _html_lib

        # 找到归档目录中的 REPORT artifacts
        report_artifacts_dir = None
        for step_name in os.listdir(run_dir):
            if step_name.startswith("step_") and "REPORT" in step_name:
                report_artifacts_dir = os.path.join(run_dir, step_name, "artifacts")
                break
        if not report_artifacts_dir or not os.path.isdir(report_artifacts_dir):
            logger.warning("未找到归档 REPORT artifacts 目录，跳过 LLM 注入")
            return {"injected_count": 0, "injected_files": []}

        def _render_tech(resp: dict) -> str:
            score = float(resp.get("technical_score", 0))
            sc = "positive" if score >= 60 else ("negative" if score < 40 else "")
            opt = []
            for key, title, tag in [
                ("capital_flow_analysis", "资金面分析", True),
                ("dragon_tiger_analysis", "龙虎榜解读", True),
                ("price_limit_analysis", "涨跌停分析", False),
            ]:
                v = resp.get(key, "")
                if v:
                    t = " <span class='llm-tag-a'>A股特色</span>" if tag else ""
                    opt.append(f"<h4>{title}{t}</h4><p>{_html_lib.escape(v)}</p>")
            return (
                f'<div class="llm-analysis-header">'
                f'<span class="llm-badge llm-badge-{sc}">技术评分 {score:.0f}</span>'
                f'<span class="llm-badge">趋势：{_html_lib.escape(resp.get("trend_direction", ""))}</span>'
                f'<span class="llm-badge">置信度：{_html_lib.escape(resp.get("trend_confidence", ""))}</span>'
                f"</div>"
                f'<div class="llm-analysis-body">'
                f"<h4>整体评估</h4><p>{_html_lib.escape(resp.get('overall_assessment', ''))}</p>"
                f"<h4>多周期趋势分析</h4><p>{_html_lib.escape(resp.get('trend_analysis', ''))}</p>"
                f"<h4>技术指标信号解读</h4><p>{_html_lib.escape(resp.get('indicator_analysis', ''))}</p>"
                f"<h4>关键价位分析</h4><p>{_html_lib.escape(resp.get('key_levels', ''))}</p>"
                f"<h4>风险信号</h4><p>{_html_lib.escape(resp.get('risk_signals', ''))}</p>"
                f"<h4>短期展望</h4><p>{_html_lib.escape(resp.get('short_term_outlook', ''))}</p>"
                f"{''.join(opt)}"
                f"</div>"
            )

        def _render_fund(resp: dict) -> str:
            score = float(resp.get("fundamental_score", 0))
            sc = "positive" if score >= 60 else ("negative" if score < 40 else "")
            opt = []
            for key, title, tag in [
                ("industry_analysis", "行业分析与景气度", False),
                ("financial_statement_analysis", "财务报表分析", False),
                ("shareholder_analysis", "股东结构与资本运作", True),
            ]:
                v = resp.get(key, "")
                if v:
                    t = " <span class='llm-tag-a'>A股特色</span>" if tag else ""
                    opt.append(f"<h4>{title}{t}</h4><p>{_html_lib.escape(v)}</p>")
            return (
                f'<div class="llm-analysis-header">'
                f'<span class="llm-badge llm-badge-{sc}">基本面评分 {score:.0f}</span>'
                f'<span class="llm-badge">估值：{_html_lib.escape(resp.get("valuation_level", ""))}</span>'
                f"</div>"
                f'<div class="llm-analysis-body">'
                f"<h4>整体评估</h4><p>{_html_lib.escape(resp.get('overall_assessment', ''))}</p>"
                f"<h4>估值分析</h4><p>{_html_lib.escape(resp.get('valuation_analysis', ''))}</p>"
                f"<h4>盈利能力分析</h4><p>{_html_lib.escape(resp.get('profitability_analysis', ''))}</p>"
                f"<h4>成长性分析</h4><p>{_html_lib.escape(resp.get('growth_analysis', ''))}</p>"
                f"<h4>风险因素</h4><p>{_html_lib.escape(resp.get('risk_factors', ''))}</p>"
                f"{''.join(opt)}"
                f"</div>"
            )

        injected_count = 0
        injected_files = []
        tech_resp = llm_responses.get("technical")
        fund_resp = llm_responses.get("fundamental")

        for fname in os.listdir(report_artifacts_dir):
            if not fname.endswith(".html"):
                continue
            fpath = os.path.join(report_artifacts_dir, fname)
            with open(fpath, encoding="utf-8") as f:
                html = f.read()
            modified = False
            if tech_resp and "<!--LLM_TECHNICAL_ANALYSIS_PLACEHOLDER-->" in html:
                html = html.replace("<!--LLM_TECHNICAL_ANALYSIS_PLACEHOLDER-->", _render_tech(tech_resp))
                modified = True
            if fund_resp and "<!--LLM_FUNDAMENTAL_ANALYSIS_PLACEHOLDER-->" in html:
                html = html.replace("<!--LLM_FUNDAMENTAL_ANALYSIS_PLACEHOLDER-->", _render_fund(fund_resp))
                modified = True
            if modified:
                with open(fpath, "w", encoding="utf-8") as f:
                    f.write(html)
                injected_count += 1
                injected_files.append(fname)
                logger.info(f"LLM 内容已注入归档报告: {fname}")

        return {"injected_count": injected_count, "injected_files": injected_files}

    def _generate_summary(self) -> str:
        """生成可读的管道执行摘要"""
        if not self.ctx:
            return "无执行记录"

        lines = [
            f"任务ID: {self.ctx.task_id}",
            f"用户意图: {self.ctx.user_intent}",
            f"目标阶段: {' → '.join(self.ctx.target_stages)}",
            f"归档目录: {self.ctx.run_dir or 'N/A'}",
            "产物列表:",
        ]
        for stage, path in self.ctx.artifacts.items():
            lines.append(f"  [{stage}] {path}")

        if self.ctx.errors:
            lines.append(f"错误: {'; '.join(self.ctx.errors)}")

        return "\n".join(lines)


def run(ctx: Context = None, user_input: str = None) -> dict:
    """
    Skill 标准入口函数

    所有 Skill 都应该实现此接口

    参数:
        ctx: 上下文对象（可选）
        user_input: 用户自然语言（可选）

    返回:
        {
            "success": bool,
            "completed_stages": [...],
            "failed_stages": [...],
            "summary": str,
            "context": dict,
            "archive_dir": str
        }
    """
    engine = MasterEngine()
    return engine.run_pipeline(user_input=user_input, ctx=ctx)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="A股量化交易主调度器")
    parser.add_argument("-i", "--input", type=str, default=None, help="用户需求描述（--export-model 模式下可省略）")
    parser.add_argument("-c", "--context", type=str, default=None, help="已有的Context JSON文件路径")
    parser.add_argument("-o", "--output", type=str, default=None, help="输出结果JSON路径")
    parser.add_argument("--force", action="store_true", help="强制刷新，忽略缓存产物重新执行所有阶段")
    parser.add_argument(
        "--export-model",
        type=str,
        default=None,
        metavar="DEST",
        help="导出最近一次训练的模型（MODEL_DIR/model_latest.pkl 指针）到指定路径后退出，不跑管线。"
        "模型目录默认 <QUANT_WORK_DIR>/models，可用 MODEL_DIR 环境变量覆盖",
    )

    args = parser.parse_args()

    # ── REQ-2026-1014 三筛批次（2026-10-14）：模型下载出口 ──────────────
    # 训练产物双落点：MODEL_DIR/model_<ts>.pkl（F7 回收管理）+ model_latest.pkl
    # （F4 固定名指针，永不回收）；MLflow 侧同步 log_artifact。本命令只做
    # 「把最新可用模型拷到用户指定路径」，不重训、不跑管线。
    if args.export_model:
        import shutil

        _model_dir = os.environ.get("MODEL_DIR") or os.path.join(
            os.environ.get("QUANT_WORK_DIR", "./workspace"), "models"
        )
        _latest = os.path.join(_model_dir, "model_latest.pkl")
        if not os.path.exists(_latest):
            print(
                f"[export-model] 错误：未找到已训练模型（{_latest}）。"
                "请先完整跑一次含 MODEL 阶段的策略管线（如 MODEL_TYPE=lightgbm 的回测/选股需求）。",
                file=sys.stderr,
            )
            sys.exit(1)
        _dest_dir = os.path.dirname(os.path.abspath(args.export_model))
        os.makedirs(_dest_dir, exist_ok=True)
        shutil.copyfile(_latest, args.export_model)
        print(
            json.dumps(
                {
                    "exported": True,
                    "source": _latest,
                    "dest": os.path.abspath(args.export_model),
                    "size_bytes": os.path.getsize(args.export_model),
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        sys.exit(0)

    if not args.input:
        parser.error("需要 -i/--input 提供用户需求描述（--export-model 模式除外）")

    if args.force:
        os.environ["QUANT_FORCE_REFRESH"] = "1"

    ctx = None
    if args.context:
        with open(args.context, encoding="utf-8") as f:
            ctx = Context.from_json(f.read())

    result = run(ctx=ctx, user_input=args.input)

    output_json = json.dumps(result, ensure_ascii=False, indent=2, default=str)
    if args.output:
        out_dir = os.path.dirname(os.path.abspath(args.output))
        os.makedirs(out_dir, exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as f:
            f.write(output_json)
        print(f"结果已保存至: {args.output}")
    else:
        print(output_json)

    # 业务失败必须反映到退出码：success=False 或存在失败阶段时非零退出。
    # 否则 CI 以退出码判定会把"跑崩了但打印了 JSON"的运行误判为通过。
    if not result.get("success") or result.get("failed_stages"):
        failed = result.get("failed_stages") or []
        logger.error(f"管线未成功完成（failed_stages={failed}），以退出码 {EXIT_CODE_PIPELINE_FAILED} 退出")
        sys.exit(EXIT_CODE_PIPELINE_FAILED)
