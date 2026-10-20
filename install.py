#!/usr/bin/env python3
"""jingni-trader 三方库安装脚本（跨平台，纯标准库，零依赖）。

默认使用国内加速镜像（清华 TUNA）安装 `requirements.txt`，避免从官方 PyPI
（美国）慢速拉取；用户可通过 `--index-url` 参数或 `PIP_INDEX_URL` 环境变量覆盖。

镜像优先级（高 → 低）：
  1. `--index-url` 命令行参数
  2. `PIP_INDEX_URL` 环境变量
  3. 默认清华 TUNA 镜像

镜像回退链（2026-10-15 P0-1 用户反馈）：主镜像安装失败时，自动按序切换备选
镜像（阿里云 → 腾讯云 → 官方 PyPI）重试同一清单。覆盖「主镜像未索引某包的
兼容轮子」场景——实测清华源缺 xgboost 的 py3.13 wheel，pip 直接报
"from versions: none" 整单失败；切阿里云后一次装上。pip 对已满足的依赖
快速跳过，整单重试成本低，且无需从失败输出解析「具体哪个包失败」。

用法：
  python install.py                                        # 默认清华镜像
  python install.py --index-url https://mirrors.aliyun.com/pypi/simple
  PIP_INDEX_URL=https://my.mirror/simple python install.py # 环境变量覆盖
  python install.py --requirements skills/jingni-datafeed/requirements.txt
  python install.py --dry-run                              # 只打印命令，不执行

说明：`requirements.txt` 内不写镜像源（pip 不支持在 requirements 内指定 index），
镜像统一经本脚本 `-i` 参数或 `PIP_INDEX_URL` 环境变量注入。
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

# 默认国内加速镜像（清华 TUNA）。与 skills/data-engine/engine.py 的
# _DEFAULT_PIP_INDEX_URL 保持一致，双处同为清华镜像。
DEFAULT_INDEX_URL = "https://pypi.tuna.tsinghua.edu.cn/simple"

# 镜像回退链（P0-1 修复，2026-10-15 用户反馈）：主镜像未索引某包的兼容轮子时
# （实测：清华源缺 xgboost 的 py3.13 wheel → pip 报 "from versions: none"），
# 按序回退到备选镜像重试同一清单。主镜像（resolve_index_url 的结果）恒为链首，
# 由 resolve_mirror_chain 去重保序组装。
FALLBACK_INDEX_URLS: list[str] = [
    "https://mirrors.aliyun.com/pypi/simple",
    "https://mirrors.cloud.tencent.com/pypi/simple",
    "https://pypi.org/simple",
]

# 脚本所在目录 = jingni-trader skill 根目录
SKILL_ROOT = Path(__file__).resolve().parent

# 默认依赖清单（skill 根 requirements.txt）
DEFAULT_REQUIREMENTS = "requirements.txt"

# 核心依赖体检清单（OPEN-2026-1008-11）：(import 名, pip 包名)。
# 口径：只列 requirements.txt 中「无降级分支、缺失即功能不可用」的核心依赖；
# 可选/可降级依赖（polars 可选加速、optuna/mlflow 自动降级跳过、openai 有 requests
# 兜底、TA-Lib 可选后端、pytdx 适配器级可选、sklearn/lightgbm/catboost 引擎层有
# 降级）不列入 CORE_IMPORTS——其中 xgboost 归 DEGRADABLE_IMPORTS（缺失只警告
# 不阻断，见下），其余由运行时各自的降级分支处理，不构成安装失败。
# 注意 import 名 ≠ pip 包名：PyYAML→yaml、PyPortfolioOpt→pypfopt、
# alphalens-reloaded→alphalens（P0-2 修复 2026-10-15：alphalens-reloaded 的
# 真实导入名是 alphalens，find_spec("alphalens_reloaded") 恒 None 导致体检
# 误报缺失；运行时 alphalens_adapter.py 亦按 `import alphalens` 写）、
# pandas-ta-classic→pandas_ta_classic、scikit-learn→sklearn。
CORE_IMPORTS: list[tuple[str, str]] = [
    ("pandas", "pandas"),
    ("numpy", "numpy"),
    ("scipy", "scipy"),
    ("jinja2", "jinja2"),
    ("yaml", "PyYAML"),
    ("pyarrow", "pyarrow"),
    ("plotly", "plotly"),
    ("matplotlib", "matplotlib"),
    ("pypfopt", "PyPortfolioOpt"),
    ("cvxpy", "cvxpy"),
    ("alphalens", "alphalens-reloaded"),
    ("akshare", "akshare"),
    ("pandas_ta_classic", "pandas-ta-classic"),
]

# 可软降级依赖（P0-1 修复，2026-10-15 用户反馈）：import 名 → (pip 包名, 降级后果)。
# 与 CORE_IMPORTS 的区别：这类包缺失时**运行时有兜底分支**（不抛错、功能降级），
# 故体检缺失只打印警告与补装指引，不改变退出码；CORE_IMPORTS 缺失仍按退出码 3
# 阻断。「装完即知」语义对两者都保留（REQ-2026-1014 三筛批次初衷不变）。
DEGRADABLE_IMPORTS: dict[str, tuple[str, str]] = {
    "xgboost": (
        "xgboost",
        "MODEL 阶段将自动降级为 random_forest（strategy-model-engine/engine.py 的 _create_model 分支）",
    ),
}


# 最低 Python 版本（与 SKILL.md L5「需 Python 3.10+」、ruff target-version=py310 对齐；
# 亦参考 pyproject/metadata 的 requires-python 口径）。低于此版本时给出明确提示并退出。
MIN_PYTHON: tuple[int, int] = (3, 10)


def check_python_version() -> tuple[bool, str]:
    """校验运行环境 Python 版本是否满足 jingni-trader 的最低要求。

    返回 (是否达标, 当前版本字符串)。未达标时由 main() 打印明确缺失提示并退出，
    避免在无意义的 pip 安装阶段才因语法/特性不兼容而诡异失败。
    """
    cur = sys.version_info[:3]
    ok = (cur[0], cur[1]) >= MIN_PYTHON
    cur_str = f"{cur[0]}.{cur[1]}.{cur[2]}"
    return ok, cur_str


def check_core_imports() -> tuple[bool, list[str]]:
    """核心依赖 import 体检（OPEN-2026-1008-11）。

    背景：用户实测（quant venv 缺 jinja2）——安装流程 rc=0 正常结束，REPORT 阶段
    才因 jinja2 缺失崩溃，故障定位成本高。本体检在安装完成后立即验证核心依赖
    可导入性，缺失时给出显式清单与非零退出码，不静默通过。

    实现：importlib.util.find_spec（查模块 spec，不执行模块代码）——毫秒级、
    零副作用（不会因某包 import 时的网络/编译行为拖慢或误伤）；「装了但 import
    报错」属另一类损坏，由运行时错误定位，不在本体检范围。

    返回 (是否全部通过, 缺失清单)。清单项格式 "import名 (pip 包名: X)"，
    供 main() 直接打印为修复指引。
    """
    import importlib.util

    missing: list[str] = []
    for mod, pip_name in CORE_IMPORTS:
        try:
            if importlib.util.find_spec(mod) is None:
                missing.append(f"{mod} (pip 包名: {pip_name})")
        except (ImportError, ValueError):
            # 损坏的包（元数据异常/命名空间冲突）同样视为不可用
            missing.append(f"{mod} (pip 包名: {pip_name})")
    return (not missing, missing)


def check_tilde_orphans() -> list[str]:
    """检测 pip 首装崩溃遗留的 ~ 前缀孤儿目录（如 ~umpy/~rotobuf）。

    成因：pip 在 Windows 上处理以 ~ 开头的目标路径时的历史缺陷，崩溃时在
    用户主目录留下 `~<包名去掉首字符>` 形态的孤儿目录。环境残留而非本 skill
    缺陷，但可低成本检测提示（非致命，不影响退出码）。
    """
    home = Path.home()
    try:
        return sorted(p.name for p in home.iterdir() if p.is_dir() and p.name.startswith("~"))
    except OSError:
        return []


def resolve_requirements(target: str | None) -> Path:
    """解析要安装的 requirements.txt 路径。

    - `target` 为 None：取 skill 根目录的 `requirements.txt`
    - `target` 为目录：取该目录下的 `requirements.txt`
    - `target` 为文件：直接使用
    相对路径一律相对 skill 根目录解析（保证从任意 cwd 调用行为一致）。
    """
    rel = target or DEFAULT_REQUIREMENTS
    path = Path(rel)
    if not path.is_absolute():
        path = SKILL_ROOT / path
    if path.is_dir():
        path = path / DEFAULT_REQUIREMENTS
    if not path.is_file():
        raise FileNotFoundError(f"依赖清单不存在: {path}")
    return path


def resolve_index_url(cli_index_url: str | None, env: dict[str, str] | None = None) -> str:
    """按优先级解析最终生效的 pip 镜像源。

    `--index-url` 参数 > `PIP_INDEX_URL` 环境变量 > 默认清华镜像。
    """
    environ = os.environ if env is None else env
    if cli_index_url:
        return cli_index_url
    env_url = environ.get("PIP_INDEX_URL")
    if env_url:
        return env_url
    return DEFAULT_INDEX_URL


def build_command(
    requirements: Path,
    index_url: str,
    extra_pip_args: list[str] | None = None,
) -> list[str]:
    """构造 `pip install` 命令（使用当前解释器，避免 pip 与 python 版本错配）。"""
    cmd = [
        sys.executable,
        "-m",
        "pip",
        "install",
        "-r",
        str(requirements),
        "-i",
        index_url,
    ]
    if extra_pip_args:
        cmd += list(extra_pip_args)
    return cmd


def resolve_mirror_chain(index_url: str) -> list[str]:
    """组装完整镜像回退链：主镜像置顶，备选链去重保序拼接（P0-1）。

    用户显式指定的主镜像（--index-url / PIP_INDEX_URL / 默认清华）若恰好在
    备选链中（如显式指定阿里云），不重复入链。
    """
    return [index_url] + [m for m in FALLBACK_INDEX_URLS if m != index_url]


def check_degradable_imports() -> list[str]:
    """可降级依赖体检（P0-1）：返回缺失项的可读清单（含降级后果），缺失不致命。

    与 check_core_imports 同一机制（importlib.util.find_spec 查 spec，不执行
    模块代码——毫秒级、零副作用），但语义相反：DEGRADABLE_IMPORTS 中的包缺失
    只警告——运行时各有兜底分支（见 DEGRADABLE_IMPORTS 注释），功能降级而非
    不可用。返回空列表 = 全部就绪。

    清单项格式 "import 名 (pip 包名: X) —— 缺失后果：Y"，供 main() 直接打印
    为补装指引（Y 说明不补装时会发生什么，避免用户误判为安装失败）。
    """
    import importlib.util

    missing: list[str] = []
    for mod, (pip_name, consequence) in DEGRADABLE_IMPORTS.items():
        try:
            absent = importlib.util.find_spec(mod) is None
        except (ImportError, ValueError):
            absent = True  # 损坏的包（元数据异常/命名空间冲突）同样视为不可用
        if absent:
            missing.append(f"{mod} (pip 包名: {pip_name}) —— 缺失后果：{consequence}")
    return missing


def install_with_fallback(
    requirements: Path,
    index_url: str,
    extra_pip_args: list[str] | None = None,
) -> tuple[int, str]:
    """按镜像链执行 pip install：主镜像失败时按序回退备选镜像重试（P0-1）。

    返回 (退出码, 最终所用的镜像 URL)。任一镜像 rc=0 即成功返回；全部失败
    时返回最后一个镜像的退出码（由调用方打印排查建议）。

    设计取舍：
      · 整单重试而非「只装失败的包」——pip 无法从 -r 失败输出可靠解析失败
        包集合，而已满足依赖在备选镜像上近乎零成本跳过，整单重试更稳健；
      · pip 自身不可调用（FileNotFoundError）/ 用户中断（KeyboardInterrupt）
        不触发回退——换镜像解决不了「没有 pip」，立即原样返回。

    打印纪律：首个镜像的命令行由 main() 横幅负责，本函数只打印回退过程
    （避免同一命令打印两遍）。
    """
    chain = resolve_mirror_chain(index_url)
    last_rc = 1
    for i, mirror in enumerate(chain):
        if i > 0:
            print(f"[install] 主镜像安装失败（rc={last_rc}），回退备选镜像 {i}/{len(chain) - 1}：{mirror}")
        cmd = build_command(requirements, mirror, extra_pip_args)
        if i > 0:
            print(f"[install]   执行命令：{' '.join(cmd)}")
        try:
            proc = subprocess.run(cmd, check=False)
        except FileNotFoundError:
            print(f"[install] 失败：无法调用 pip（解释器 {sys.executable}）。", file=sys.stderr)
            return 1, mirror
        except KeyboardInterrupt:
            print("\n[install] 已被用户中断。", file=sys.stderr)
            return 130, mirror
        except Exception as exc:  # noqa: BLE001 - 兜底提示，避免裸栈直吐用户
            print(f"[install] 执行异常：{exc}", file=sys.stderr)
            return 1, mirror
        if proc.returncode == 0:
            return 0, mirror
        last_rc = proc.returncode
    return last_rc, chain[-1]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="install.py",
        description="jingni-trader 三方库安装（默认国内加速镜像：清华 TUNA）",
    )
    parser.add_argument(
        "--index-url",
        dest="index_url",
        default=None,
        help=(
            f"pip 镜像源，覆盖默认值（默认 {DEFAULT_INDEX_URL}；亦可用 PIP_INDEX_URL 环境变量）；"
            "安装失败时自动按内置回退链切换备选镜像重试"
        ),
    )
    parser.add_argument(
        "--requirements",
        dest="requirements",
        default=None,
        help=f"依赖清单路径或所在目录（默认 skill 根目录 {DEFAULT_REQUIREMENTS}）",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="仅打印将要执行的命令，不实际安装",
    )
    parser.add_argument(
        "pip_args",
        nargs=argparse.REMAINDER,
        help="`--` 之后的参数原样透传给 pip（如 --upgrade --no-cache-dir）",
    )
    return parser.parse_args(argv)


def _clean_pip_args(raw: list[str]) -> list[str]:
    """去掉 REMAINDER 首个分隔符 `--`，其余原样透传。"""
    if raw and raw[0] == "--":
        return raw[1:]
    return list(raw)


def main(argv: list[str] | None = None) -> int:
    # 版本前置校验（必须在任何 pip 行为之前）：低于最低要求时给出明确缺失提示。
    ok, cur_ver = check_python_version()
    if not ok:
        print(
            f"[install] 错误：当前 Python {cur_ver} 低于 jingni-trader 要求的最低版本 "
            f"{MIN_PYTHON[0]}.{MIN_PYTHON[1]}+。\n"
            f"[install] 请先安装 Python {MIN_PYTHON[0]}.{MIN_PYTHON[1]} 或更高版本后再运行本脚本。",
            file=sys.stderr,
        )
        return 2

    args = parse_args(argv)

    try:
        requirements = resolve_requirements(args.requirements)
    except FileNotFoundError as exc:
        print(f"[install] 错误：{exc}", file=sys.stderr)
        print(
            "[install] 请确认在 jingni-trader skill 目录下执行，或用 --requirements 指定清单路径。",
            file=sys.stderr,
        )
        return 2

    index_url = resolve_index_url(args.index_url)
    source = (
        "--index-url 参数"
        if args.index_url
        else ("PIP_INDEX_URL 环境变量" if os.environ.get("PIP_INDEX_URL") else "默认清华 TUNA 镜像")
    )
    extra_pip_args = _clean_pip_args(args.pip_args)
    cmd = build_command(requirements, index_url, extra_pip_args)

    print("[install] jingni-trader 依赖安装")
    print(f"[install]   依赖清单：{requirements}")
    print(f"[install]   镜像源  ：{index_url}（来源：{source}）")
    print(f"[install]   执行命令：{' '.join(cmd)}")

    if args.dry_run:
        print("[install] --dry-run 已启用，未实际安装。")
        return 0

    rc, used_mirror = install_with_fallback(requirements, index_url, extra_pip_args)

    if rc != 0:
        chain = resolve_mirror_chain(index_url)
        print(
            f"[install] 安装失败（已按序尝试 {len(chain)} 个镜像：{' → '.join(chain)}；最后退出码 {rc}）。\n"
            f"[install] 排查建议：\n"
            f"[install]   1. 网络不通/镜像不可用 → 换源：python install.py --index-url <其他镜像>\n"
            f"[install]   2. 个别包在主镜像缺兼容轮子（如清华源缺 xgboost 的 py3.13 wheel）时，\n"
            f"[install]      回退链会自动切换备选镜像；仍失败可手动指定："
            f"--index-url https://mirrors.aliyun.com/pypi/simple\n"
            f"[install]   3. 某些包需系统级 C 库（如 TA-Lib，本 skill 默认后端 pandas_ta 不需要）",
            file=sys.stderr,
        )
        return rc

    print("[install] 安装完成 ✅")
    if used_mirror != index_url:
        print(
            f"[install] 注：主镜像 {index_url} 安装失败，已由备选镜像 {used_mirror} 完成安装"
            f"（该镜像未索引部分包的兼容轮子，可临时指定该镜像重跑：--index-url {used_mirror}）。"
        )

    # 核心依赖 import 体检（OPEN-2026-1008-11）：安装 rc=0 ≠ 核心依赖可用
    # （多 venv 混用/网络中断部分失败均可能装了个寂寞）。缺失时显式清单退出，
    # 不静默通过。独立退出码 3，与「pip 自身失败」（1/原样）区分。
    imports_ok, missing = check_core_imports()
    if not imports_ok:
        print(
            "[install] 错误：安装流程结束，但以下核心依赖仍缺失（对应功能将不可用）：",
            file=sys.stderr,
        )
        for item in missing:
            print(f"[install]   - {item}", file=sys.stderr)
        print(
            "[install] 修复建议：\n"
            "[install]   1. 重跑本脚本：python install.py\n"
            f"[install]   2. 或手动安装缺失包：{sys.executable} -m pip install <pip 包名>\n"
            "[install]   3. 常见原因：多 venv 混用（pip 装到了另一个环境）、\n"
            "[install]      网络中断导致部分包未装上（可查 pip 输出中的 ERROR 行）。",
            file=sys.stderr,
        )
        return 3

    # 可降级依赖体检（P0-1）：缺失不致命——运行时有兜底分支（功能降级而非
    # 不可用），故只打印警告与补装指引，不改变退出码。与上面硬核心缺失的
    # 阻断语义（rc=3）严格区分，避免把「会自动降级」误报成「装失败了」。
    degraded = check_degradable_imports()
    if degraded:
        print("[install] 提示：以下可选依赖缺失，对应功能将自动降级（不影响本次安装结果）：")
        for item in degraded:
            print(f"[install]   - {item}")
        print(
            f"[install]   如需完整功能可手动补装：{sys.executable} -m pip install <pip 包名>\n"
            f"[install]   （主镜像缺兼容轮子时可加：-i https://mirrors.aliyun.com/pypi/simple）",
        )

    # ~ 前缀孤儿目录提示（非致命，不影响退出码）
    orphans = check_tilde_orphans()
    if orphans:
        print("[install] 提示：检测到 pip 历史崩溃遗留的孤儿目录（环境残留，不影响本 skill，可手动清理）：")
        for name in orphans:
            print(f"[install]   - {Path.home() / name}")

    print("[install] 核心依赖体检通过 ✅")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
