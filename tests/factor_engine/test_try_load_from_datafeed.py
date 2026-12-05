"""factor-engine._try_load_factor_from_datafeed helper 取数与 fallback 测试。

来源：原 test_jingni_datafeed_integration.py::TestTryLoadFactorFromDatafeed（8 用例）。

覆盖：
- factor_source='local' → 直接返回 None
- 环境变量缺失 / 只配 URL → 返回 None
- 查询成功 → 返回 DataFrame 且 SQL 含股票池、时间范围、datasource UID
- 查询异常 / 空结果 → 返回 None（fallback）
- stock_pool 为空时 SQL 不含 IN 子句
- auto 路径也尝试取数

不依赖真实惊泥因子库服务，全部通过 mock 模拟。
"""

from __future__ import annotations

import importlib.util
import sys
import types
from unittest import mock

import pytest


@pytest.fixture(autouse=True)
def _stub_private_datafeed(monkeypatch):
    """jingni_client / JingniConfig 来自 jingni-datafeed 私有模块，本仓库不含。

    本文件全部用例都以 mock.patch("jingni_client.JingniClient") 替换客户端，
    只验证 SQL 组装、股票池白名单与 fallback 分支，不依赖真实远端或私有实现。
    CI 与独立仓库没有该模块时注入占位对象，使 patch 目标可解析、import 链路可走通；
    真实模块可用时不干预（保持原语义）。monkeypatch 保证用后即还原，不污染其他测试。
    """
    if "jingni_client" not in sys.modules and importlib.util.find_spec("jingni_client") is None:
        stub = types.ModuleType("jingni_client")
        stub.JingniClient = mock.MagicMock()
        monkeypatch.setitem(sys.modules, "jingni_client", stub)

    try:
        import config as _cfg
    except ModuleNotFoundError:  # 极端情况：连 config.py 都不在 sys.path
        _cfg = types.ModuleType("config")
        monkeypatch.setitem(sys.modules, "config", _cfg)
    if not hasattr(_cfg, "JingniConfig"):
        monkeypatch.setattr(_cfg, "JingniConfig", mock.MagicMock(), raising=False)


# ============================================================================
# 共用辅助函数（与原 test_jingni_datafeed_integration.py 保持一致）
# ============================================================================


def _make_ctx(factor_source="jingni", stock_pool=None, start="2024-01-01", end="2024-06-30"):
    """构造测试用 Context 对象"""
    from scripts.context import Context

    ctx = Context(
        task_id="test",
        stock_pool=stock_pool or [],
        start_date=start,
        end_date=end,
    )
    ctx.metadata["factor_source"] = factor_source
    return ctx


def _make_mock_query_result(rows):
    """构造 mock QueryResult，rows 为 list[dict]"""
    mock_result = mock.MagicMock()
    mock_result.to_table.return_value = rows
    return mock_result


# ============================================================================
# 测试用例
# ============================================================================


class TestTryLoadFactorFromDatafeed:
    """验证 factor-engine._try_load_factor_from_datafeed 的取数与 fallback。"""

    def test_returns_none_when_local(self, monkeypatch):
        """factor_source='local' → 直接返回 None，不尝试取数"""
        from factor_engine_engine import _try_load_factor_from_datafeed

        ctx = _make_ctx(factor_source="local")
        monkeypatch.setenv("JINGNI_URL", "https://jingni.example.com")
        monkeypatch.setenv("JINGNI_TOKEN", "gsa_test_token")

        assert _try_load_factor_from_datafeed(ctx) is None

    def test_returns_none_when_env_not_configured(self, monkeypatch):
        """factor_source='jingni' 但环境变量未配 → 返回 None"""
        from factor_engine_engine import _try_load_factor_from_datafeed

        ctx = _make_ctx(factor_source="jingni")
        monkeypatch.delenv("JINGNI_URL", raising=False)
        monkeypatch.delenv("JINGNI_TOKEN", raising=False)

        assert _try_load_factor_from_datafeed(ctx) is None

    def test_returns_none_when_only_url(self, monkeypatch):
        """只配了 URL 没配 TOKEN → 返回 None"""
        from factor_engine_engine import _try_load_factor_from_datafeed

        ctx = _make_ctx(factor_source="jingni")
        monkeypatch.setenv("JINGNI_URL", "https://jingni.example.com")
        monkeypatch.delenv("JINGNI_TOKEN", raising=False)

        assert _try_load_factor_from_datafeed(ctx) is None

    def test_returns_dataframe_when_query_succeeds(self, monkeypatch):
        """factor_source='jingni' + 环境变量已配 + 查询成功 → 返回 DataFrame"""
        from factor_engine_engine import _try_load_factor_from_datafeed

        ctx = _make_ctx(
            factor_source="jingni",
            stock_pool=["000001.SZ", "600000.SH"],
            start="2024-01-01",
            end="2024-06-30",
        )
        monkeypatch.setenv("JINGNI_URL", "https://jingni.example.com")
        monkeypatch.setenv("JINGNI_TOKEN", "gsa_test_token")
        monkeypatch.setenv("JINGNI_DEFAULT_DATASOURCE_UID", "factor-store")

        mock_rows = [
            {"code": "000001.SZ", "date": "20240102", "factor_name": "momentum_20d", "factor_value": 0.05},
            {"code": "600000.SH", "date": "20240102", "factor_name": "momentum_20d", "factor_value": -0.03},
        ]
        mock_result = _make_mock_query_result(mock_rows)

        mock_client_instance = mock.MagicMock()
        mock_client_instance.query_sql.return_value = mock_result

        with mock.patch("jingni_client.JingniClient", return_value=mock_client_instance):
            df = _try_load_factor_from_datafeed(ctx)

        assert df is not None
        assert len(df) == 2
        assert list(df.columns) == ["code", "date", "factor_name", "factor_value"]
        assert df["factor_value"].dtype.kind == "f"  # 已转数值

        # 验证 SQL 包含股票池和时间范围
        call_kwargs = mock_client_instance.query_sql.call_args.kwargs
        sql = call_kwargs.get("raw_sql", "")
        assert "000001.SZ" in sql
        assert "600000.SH" in sql
        assert "20240101" in sql
        assert "20240630" in sql
        assert call_kwargs.get("uid") == "factor-store"

    def test_returns_none_when_query_raises(self, monkeypatch):
        """factor_source='jingni' + 查询异常 → 返回 None（fallback）"""
        from factor_engine_engine import _try_load_factor_from_datafeed

        ctx = _make_ctx(factor_source="jingni")
        monkeypatch.setenv("JINGNI_URL", "https://jingni.example.com")
        monkeypatch.setenv("JINGNI_TOKEN", "gsa_test_token")

        mock_client_instance = mock.MagicMock()
        mock_client_instance.query_sql.side_effect = RuntimeError("connection refused")

        with mock.patch("jingni_client.JingniClient", return_value=mock_client_instance):
            df = _try_load_factor_from_datafeed(ctx)

        assert df is None

    def test_returns_none_when_empty_rows(self, monkeypatch):
        """factor_source='jingni' + 查询返回空 → 返回 None"""
        from factor_engine_engine import _try_load_factor_from_datafeed

        ctx = _make_ctx(factor_source="jingni")
        monkeypatch.setenv("JINGNI_URL", "https://jingni.example.com")
        monkeypatch.setenv("JINGNI_TOKEN", "gsa_test_token")

        mock_result = _make_mock_query_result([])

        mock_client_instance = mock.MagicMock()
        mock_client_instance.query_sql.return_value = mock_result

        with mock.patch("jingni_client.JingniClient", return_value=mock_client_instance):
            df = _try_load_factor_from_datafeed(ctx)

        assert df is None

    def test_no_stock_pool_in_sql_when_empty(self, monkeypatch):
        """stock_pool 为空时，SQL 不应包含 IN 子句"""
        from factor_engine_engine import _try_load_factor_from_datafeed

        ctx = _make_ctx(factor_source="jingni", stock_pool=[])
        monkeypatch.setenv("JINGNI_URL", "https://jingni.example.com")
        monkeypatch.setenv("JINGNI_TOKEN", "gsa_test_token")

        mock_result = _make_mock_query_result(
            [{"code": "000001.SZ", "date": "20240102", "factor_name": "f1", "factor_value": 0.1}]
        )

        mock_client_instance = mock.MagicMock()
        mock_client_instance.query_sql.return_value = mock_result

        with mock.patch("jingni_client.JingniClient", return_value=mock_client_instance):
            _try_load_factor_from_datafeed(ctx)

        sql = mock_client_instance.query_sql.call_args.kwargs.get("raw_sql", "")
        # WHERE 子句之后不应出现 IN
        where_clause = sql.split("WHERE", 1)[1] if "WHERE" in sql.upper() else ""
        assert "IN (" not in where_clause

    def test_auto_source_also_tries_datafeed(self, monkeypatch):
        """factor_source='auto' 也应尝试取数（与 'jingni' 相同路径）"""
        from factor_engine_engine import _try_load_factor_from_datafeed

        ctx = _make_ctx(factor_source="auto")
        monkeypatch.setenv("JINGNI_URL", "https://jingni.example.com")
        monkeypatch.setenv("JINGNI_TOKEN", "gsa_test_token")

        mock_result = _make_mock_query_result(
            [{"code": "000001.SZ", "date": "20240102", "factor_name": "f1", "factor_value": 0.1}]
        )

        mock_client_instance = mock.MagicMock()
        mock_client_instance.query_sql.return_value = mock_result

        with mock.patch("jingni_client.JingniClient", return_value=mock_client_instance):
            df = _try_load_factor_from_datafeed(ctx)

        assert df is not None  # auto 也应该能取到数据


# ============================================================================
# SQL 注入防护回归（bandit B608 / CWE-89，2026-09-02 修复）
#
# 背景：start_date / end_date / stock_pool 三个变量以 f-string 直拼进 raw_sql，
# 经 client.query_sql(raw_sql=...) 发往远端数据服务。query_sql 是远端
# /api/ds/query 的 rawSql 透传、**不支持参数化绑定**，因此防护手段是白名单校验。
# 本组用例锁定「非法输入被拒绝且不崩、不污染 SQL」这一安全边界。
# ============================================================================


class TestSqlInjectionGuard:
    """非法日期 / 证券代码必须被拒绝，绝不进入 SQL 字面量。"""

    def _run(self, monkeypatch, ctx):
        """执行 helper，返回 (返回值, 实际发出的 SQL 或 None)。"""
        from factor_engine_engine import _try_load_factor_from_datafeed

        monkeypatch.setenv("JINGNI_URL", "https://jingni.example.com")
        monkeypatch.setenv("JINGNI_TOKEN", "gsa_test_token")

        mock_result = _make_mock_query_result(
            [{"code": "000001.SZ", "date": "20240102", "factor_name": "f1", "factor_value": 0.1}]
        )
        client = mock.MagicMock()
        client.query_sql.return_value = mock_result

        with mock.patch("jingni_client.JingniClient", return_value=client):
            got = _try_load_factor_from_datafeed(ctx)

        if client.query_sql.call_args is None:
            return got, None
        return got, client.query_sql.call_args.kwargs.get("raw_sql", "")

    def test_injection_in_start_date_rejected(self, monkeypatch):
        """★ start_date 注入串：必须被拒绝（不发出查询），不得崩。"""
        ctx = _make_ctx(
            stock_pool=["000001.SZ"],
            start="2024-01-01'; DROP TABLE factor_daily--",
            end="2024-06-30",
        )
        got, sql = self._run(monkeypatch, ctx)
        assert got is None, f"注入型 start_date 必须被拒绝，实际返回: {got!r}"
        assert sql is None, f"拒绝时不得发出任何 SQL，实际发出: {sql!r}"

    def test_injection_in_end_date_rejected(self, monkeypatch):
        """★ end_date 注入串：必须被拒绝。"""
        ctx = _make_ctx(
            stock_pool=["000001.SZ"],
            start="2024-01-01",
            end="2024-06-30' OR '1'='1",
        )
        got, sql = self._run(monkeypatch, ctx)
        assert got is None
        assert sql is None

    def test_injection_in_stock_pool_rejected_when_all_invalid(self, monkeypatch):
        """★ stock_pool 全为注入串：不得退化成「不带 IN 子句 = 全表查询」。"""
        ctx = _make_ctx(
            stock_pool=["600000.SH'); DROP TABLE factor_daily--"],
            start="2024-01-01",
            end="2024-06-30",
        )
        got, sql = self._run(monkeypatch, ctx)
        assert got is None
        assert sql is None, "全非法时绝不能发出无 IN 子句的全表查询"

    def test_invalid_code_dropped_valid_code_kept(self, monkeypatch):
        """混合股票池：非法项被丢弃并留痕，合法项仍参与查询。"""
        ctx = _make_ctx(
            stock_pool=["000001.SZ", "BAD'); DROP TABLE--", "600000.SH"],
            start="2024-01-01",
            end="2024-06-30",
        )
        got, sql = self._run(monkeypatch, ctx)
        assert got is not None
        assert "'000001.SZ'" in sql
        assert "'600000.SH'" in sql
        assert "DROP TABLE" not in sql, f"注入片段不得进入 SQL: {sql!r}"

    def test_empty_start_date_rejected(self, monkeypatch):
        """空日期（Context 默认值为 ""）必须被拒绝，不得拼出 BETWEEN '' AND ''。"""
        ctx = _make_ctx(stock_pool=["000001.SZ"], start="", end="2024-06-30")
        got, sql = self._run(monkeypatch, ctx)
        assert got is None
        assert sql is None

    def test_valid_input_still_builds_expected_sql(self, monkeypatch):
        """回归：合法输入下 SQL 形态不变（YYYYMMDD + 代码单引号列表）。"""
        ctx = _make_ctx(
            stock_pool=["000001.SZ", "600000.SH"],
            start="2024-01-01",
            end="2024-06-30",
        )
        got, sql = self._run(monkeypatch, ctx)
        assert got is not None
        assert "BETWEEN '20240101' AND '20240630'" in sql
        assert "ts_code IN ('000001.SZ','600000.SH')" in sql


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
