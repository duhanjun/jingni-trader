"""Plotly 图表 HTML 自包含渲染 helper（BUG-7，2026-10-14 用户反馈）。

问题：16 处调用点原写法 ``fig.to_html(full_html=False, include_plotlyjs="cdn")``
硬依赖 cdn.plot.ly 的 plotly.min.js；离线/受限网络环境下脚本加载不到，
净值曲线、权重图、绩效图表整块空白。

方案（与用户实测验证的临时补丁同方案）：进程内第一张图
``include_plotlyjs=True`` 内联完整 plotly.min.js（plotly 包自带该文件
~4.7MB，离线可用），后续图 ``include_plotlyjs=False`` 复用浏览器已加载的
``window.Plotly``——报告完全自包含且体积受控（避免每图内联导致 5 图报告
膨胀至 18MB+）。

进程内状态语义：一个报告生成进程对应一份报告，首个调用点即报告首图；
跨进程状态自然重置，无需持久化。测试可用 ``reset_inline_state()`` 重置。
"""

from __future__ import annotations

_state = {"inlined": False}


def reset_inline_state() -> None:
    """重置内联状态（测试专用；正常报告进程内首个图自动内联，无需调用）。"""
    _state["inlined"] = False


def fig_to_html(fig, **kwargs) -> str:
    """``fig.to_html(full_html=False, ...)`` 的自包含替代。

    进程内首图内联完整 plotly.min.js（include_plotlyjs=True），
    后续图 include_plotlyjs=False 复用 window.Plotly。
    额外 kwargs 透传给 fig.to_html（如 div_id、config、class_name）。
    """
    if not _state["inlined"]:
        _state["inlined"] = True
        return fig.to_html(full_html=False, include_plotlyjs=True, **kwargs)
    return fig.to_html(full_html=False, include_plotlyjs=False, **kwargs)
