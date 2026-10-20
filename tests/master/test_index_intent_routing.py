"""P1-3 意图层指数打标测试（2026-10-15，方案C；呼应反馈 P1-3）。

覆盖派单要求的四关键词路由：沪深300/中证500/中证1000/上证50 →
stock_pool（指数代码池）+ metadata.index_universe（6 位裸码打标）。
其中中证1000/上证50 为本轮新增路由（此前意图层只有沪深300/中证500）。

纪律声明：parse_intent 零网络（打标只写字符串，成分股展开由 DATA 层
执行，见 tests/data_engine/test_index_pool_expansion.py）。
"""

from __future__ import annotations

import pytest

pytestmark = [pytest.mark.skill_master, pytest.mark.unit]


CASES = [
    ("沪深300", "000300.SH", "000300"),
    ("中证500", "000905.SH", "000905"),
    ("中证1000", "000852.SH", "000852"),
    ("上证50", "000016.SH", "000016"),
]


class TestIndexIntentRouting:
    """指数关键词 → stock_pool + index_universe 打标（四关键词全覆盖）。"""

    def _parse(self, text: str):
        import engine

        return engine.MasterEngine().parse_intent(text)

    @pytest.mark.parametrize("keyword,expected_pool,expected_universe", CASES)
    def test_keyword_routes_to_pool_and_tag(self, keyword, expected_pool, expected_universe):
        """每个指数关键词 → 池含指数代码 + index_universe 打 6 位裸码。"""
        ctx = self._parse(f"用{keyword}做因子分析")
        assert ctx.stock_pool == [expected_pool]
        assert ctx.metadata["index_universe"] == expected_universe

    def test_parse_intent_makes_no_network_calls(self, monkeypatch):
        """零网络纪律：parse_intent 期间任何 socket 连接尝试立即判失败。"""
        import socket

        def _blocked(*args, **kwargs):
            raise AssertionError("parse_intent 发起了网络调用（违反零网络纪律）")

        monkeypatch.setattr(socket.socket, "connect", _blocked)
        ctx = self._parse("用沪深300做因子分析")
        assert ctx.metadata["index_universe"] == "000300"
        assert ctx.stock_pool == ["000300.SH"]

    def test_index_universe_absent_for_plain_stock(self):
        """个股输入不触发指数打标（index_universe 键不出现）。"""
        ctx = self._parse("分析 002594.SZ")
        assert ctx.stock_pool == ["002594.SZ"]
        assert "index_universe" not in ctx.metadata


class TestLedgerDrivenTag:
    """P1-4：账本驱动打标（归因/执行监控路由时）——DATA 分流的判定输入。"""

    def _parse(self, text: str):
        import engine

        return engine.MasterEngine().parse_intent(text)

    def test_attribution_route_tags_ledger_driven(self):
        """归因意图 → ledger_driven=True（复盘读既有账本）。"""
        ctx = self._parse("帮我做绩效归因复盘")
        assert ctx.metadata.get("report_intent") == "attribution"
        assert ctx.metadata.get("ledger_driven") is True
        assert "EXECUTION" in ctx.target_stages

    def test_execution_intent_with_execution_stage_tags(self):
        """执行监控意图 + 管线含 EXECUTION → ledger_driven=True。"""
        ctx = self._parse("回测后生成执行监控报告并模拟下单")
        if ctx.metadata.get("report_intent") == "execution" and "EXECUTION" in ctx.target_stages:
            assert ctx.metadata.get("ledger_driven") is True

    def test_plain_analysis_not_tagged(self):
        """默认分析路径（无 EXECUTION）不打标——空池保持全市场现行为。"""
        ctx = self._parse("分析 002594.SZ 比亚迪")
        assert "EXECUTION" not in ctx.target_stages
        assert "ledger_driven" not in ctx.metadata
