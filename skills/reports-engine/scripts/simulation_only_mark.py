# ======================================================================
# simulation_only_mark.py — 仿真标记（simulation_only）注入的单一事实源
# ----------------------------------------------------------------------
# 契约来源：tasks/active/REQ-2026-08-12-citongshuopro-phase2/design.md
#   · 强制=是；缺省即缺陷；不可关闭（无环境变量/开关）
#   · HTML 报告：<head> 内 <meta name="simulation_only" content="true">
#   · 单一事实源：所有注入点读本模块常量，禁止散落字面量 True
#
# 为什么独立成零依赖模块（而非放在 report_generator.py）：
#   需要注入该标记的 4 个 Python 字符串模板（templates/attribution_report.py、
#   templates/execution_report.py、templates/portfolio_report.py、report_portal.py）
#   本身只依赖标准库 + plotly；report_generator.py 依赖 pandas/numpy/plotly 且
#   通过 common_components 与模板层耦合。让轻量模板为一个布尔常量反向导入
#   重依赖模块，会放大循环导入与导入期开销风险。故把常量下沉到本模块，
#   report_generator 只做重新导出（保持其既有公开 API 契约不变）。
#
# 历史教训（防再次丢失，已第三次）：
#   de76558(08-12) 引入 → 9d8c4bd(08-27) 前后丢失（git log -S 计数 16 → 0）
#   → 2026-08-28 重建（Turing 裁决 R3）。
#   回归测试见 tests/reports_engine/test_simulation_only_injection.py。
#   本模块被该文件以「源码含常量定义」的方式锁定，删除即测试失败。
#
# 零新依赖：仅 Python 标准库。
# 幂等：所有注入函数重复调用结果一致。
# ======================================================================
from __future__ import annotations

from typing import Any, Dict

# ── 单一事实源 ────────────────────────────────────────────────────────
# 合规硬约束：不可被任何调用方覆写（无 setter、不接受参数、无环境变量开关）。
# 与 ALLOW_SYNTHETIC_FALLBACK 等可调开关性质不同，改动本值等同改动合规口径。
SIMULATION_ONLY: bool = True

# 机器可读标记（HTML <head> 注入形态）
META_TAG = f'<meta name="simulation_only" content="{str(SIMULATION_ONLY).lower()}">'


def inject_simulation_only(report_data: Dict[str, Any] | None) -> Dict[str, Any]:
    """在任意 report_data JSON 字典注入 simulation_only=true 结构化标记。

    调用方在所有 `json.dump(report_data, ...)` 之前调用，确保 JSON 产物携带
    「仅模拟」机器可读标记（设计 AC-1 / 产品侧 P1-5 验收闭环）。

    幂等：赋值语义，重复调用结果一致。
    """
    if report_data is None:
        report_data = {}
    report_data["simulation_only"] = SIMULATION_ONLY
    return report_data


def inject_simulation_only_meta(html: str) -> str:
    """在 HTML 的 <head> 内注入 simulation_only 元标记（机器可读）。

    幂等：已存在同标记时原样返回，不重复注入。
    容错：html 为空 / 无 <head> 标签时原样返回（片段式模板无完整 head），
    不抛错击穿渲染流程——产物完整性由调用方保证。

    参数:
        html: 完整 HTML 文档字符串
    返回:
        注入后的 HTML 字符串
    """
    if not html or "<head>" not in html or META_TAG in html:
        return html
    return html.replace("<head>", "<head>\n    " + META_TAG, 1)


def simulation_only_meta_block() -> Dict[str, Any]:
    """返回可被 verify_simulation_only 解析的伴随元数据块。

    用于 CSV / Excel / Markdown 等非 JSON 报告类型的「独立 meta.json 伴随文件」
    或内嵌 meta 区（设计 AC-3）。
    """
    return {"simulation_only": SIMULATION_ONLY}


def simulation_only_csv_meta_line() -> str:
    """返回 CSV/Excel 报告首行元数据区的仿真标记注释行。

    格式：# simulation_only: true —— verify_simulation_only() 扫首 20 行可识别。
    """
    return f"# simulation_only: {str(SIMULATION_ONLY).lower()}"
