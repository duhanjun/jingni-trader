"""P1-3 REPORT 层指数展开上下文披露注入测试（2026-10-15，方案C §6.2）。

覆盖：
- index_context_notice_from_metadata 四态（expanded=True/False/无键/非 dict）；
- inject_index_context_notice_file：真实 tmp HTML 注入、幂等、无上下文不动文件。

对应反馈 P2-6 验收点：指数场景的报告必须显式提示展开口径/失败原因，
否则用户看到单资产退化报告而无人解释为什么。
"""

from __future__ import annotations

import importlib.util as ilu
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
REPORTS_SCRIPTS = os.path.join(ROOT, "skills", "reports-engine", "scripts")


def _load(name: str, rel: str):
    """按文件路径加载 reports-engine 下的模块（避免 scripts 包命名空间污染）。"""
    path = os.path.join(REPORTS_SCRIPTS, rel)
    spec = ilu.spec_from_file_location(name, path)
    mod = ilu.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


_sd = _load("_sdmod_idx_notice", "strategy_disclosure.py")
INDEX_NOTICE_BEGIN = _sd.INDEX_NOTICE_BEGIN
INDEX_NOTICE_END = _sd.INDEX_NOTICE_END
index_context_notice_from_metadata = _sd.index_context_notice_from_metadata
inject_index_context_notice_file = _sd.inject_index_context_notice_file

pytestmark = [pytest.mark.skill_reports_engine, pytest.mark.unit]


def _meta(expanded=None, index="000300", n=300, source="baostock_adapter", reason=""):
    ctx_meta = {"index": index, "expanded": bool(expanded), "n_constituents": n, "source": source, "reason": reason}
    return {"DATA": {"index_context": ctx_meta}}


class TestNoticeFromMetadata:
    """metadata → 提示块的形态判定。"""

    def test_expanded_true_contains_index_count_source(self):
        html = index_context_notice_from_metadata(_meta(expanded=True, n=300))
        assert "000300" in html
        assert "300" in html
        assert "baostock_adapter" in html
        assert INDEX_NOTICE_BEGIN in html and INDEX_NOTICE_END in html

    def test_expanded_false_contains_reason_and_limitation_warning(self):
        html = index_context_notice_from_metadata(_meta(expanded=False, reason="成分股通道全部失败: X"))
        assert "失败" in html
        assert "成分股通道全部失败: X" in html
        assert "截面" in html  # 截面局限警示（P2-6 验收点）

    def test_no_index_context_returns_empty(self):
        """非指数池（无 index_context 键）→ 空串（不注入任何块）。"""
        assert index_context_notice_from_metadata({"DATA": {}}) == ""
        assert index_context_notice_from_metadata({}) == ""
        assert index_context_notice_from_metadata(None) == ""

    def test_non_dict_metadata_returns_empty(self):
        assert index_context_notice_from_metadata("garbage") == ""
        assert index_context_notice_from_metadata(["DATA"]) == ""


class TestInjectFile:
    """文件级注入：读回 → 注入 → 写回，幂等。"""

    def _write_html(self, tmp_path):
        p = tmp_path / "report.html"
        p.write_text("<html><head></head><body><h1>报告</h1></body></html>", encoding="utf-8")
        return str(p)

    def test_inject_success(self, tmp_path):
        path = self._write_html(tmp_path)
        assert inject_index_context_notice_file(path, _meta(expanded=True, n=50)) is True
        text = open(path, encoding="utf-8").read()
        assert INDEX_NOTICE_BEGIN in text
        assert "50" in text
        assert text.index(INDEX_NOTICE_BEGIN) < text.index("</h1>")  # 注入 <body> 内侧

    def test_inject_idempotent(self, tmp_path):
        """重复注入结果一致（字节级幂等）。"""
        path = self._write_html(tmp_path)
        meta = _meta(expanded=False, reason="成分股通道全部失败: X")
        assert inject_index_context_notice_file(path, meta) is True
        first = open(path, encoding="utf-8").read()
        assert inject_index_context_notice_file(path, meta) is True
        second = open(path, encoding="utf-8").read()
        assert first == second

    def test_no_context_file_untouched(self, tmp_path):
        """无上下文 → 返回 False 且文件零改动。"""
        path = self._write_html(tmp_path)
        before = open(path, "rb").read()
        assert inject_index_context_notice_file(path, {"DATA": {}}) is False
        assert open(path, "rb").read() == before

    def test_non_html_file_rejected(self, tmp_path):
        p = tmp_path / "report.txt"
        p.write_text("plain", encoding="utf-8")
        assert inject_index_context_notice_file(str(p), _meta(expanded=True)) is False

    def test_missing_file_rejected(self, tmp_path):
        assert inject_index_context_notice_file(str(tmp_path / "nope.html"), _meta(expanded=True)) is False
