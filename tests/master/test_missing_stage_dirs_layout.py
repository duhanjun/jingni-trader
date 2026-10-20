"""_missing_stage_dirs 布局感知体检测试（2026-10-15 单B，CEO 批准；响应反馈 P2-6）。

缺陷背景：
    压平布局（WorkBuddy-open 部署端）下打包器把 SKILL_MODULES 改写为文件路径
    （"data-engine/engine.py"），而 _missing_stage_dirs 曾只按嵌套布局的
    ``split(".")`` 推导目录——把 "data-engine/engine.py" 切成
    "data-engine/engine" 查 isdir 恒假 → 每个阶段都误报「能力缺失」。
    实测用户 result_1/2.json 三阶段全红但实际全部成功：告警是噪声，
    还会淹没真正的能力缺失信号。修复：按值形态分流——含路径分隔符查
    文件存在性，点号模块名查目录存在性（原行为不变）。

覆盖（派单要求：文件路径形态命中/目录形态兼容/双布局回归）：
    1. 压平形态·入口文件存在 → 不误报（本缺陷的回归钉子）；
    2. 压平形态·入口文件缺失 → 如实报缺失（真阳性不丢）；
    3. 嵌套形态·目录存在 → 不报（原行为保持）；
    4. 嵌套形态·目录缺失 → 如实报缺失（原行为保持）；
    5. 混合 stages 列表 → 逐阶段按各自形态判定；
    6. 返回值展示形态：目录带尾 "/"、文件不带（消费方消息格式不变）。
"""

from __future__ import annotations

import pytest

pytestmark = [pytest.mark.skill_master, pytest.mark.unit]


@pytest.fixture()
def engine_mod():
    import engine as engine_mod

    return engine_mod


def _set_modules(engine_mod, monkeypatch, mapping: dict):
    """替换 SKILL_MODULES 为受控映射（恢复由 monkeypatch 负责）。"""
    monkeypatch.setattr(engine_mod, "SKILL_MODULES", mapping)


class TestFlattenedLayoutForm:
    """压平布局（SKILL_MODULES 值为文件路径）。"""

    def test_existing_flat_entry_file_not_missing(self, engine_mod, monkeypatch):
        """回归钉子：入口文件存在 → 不误报（修复前恒误报）。"""
        # scripts/config.py 是源仓真实存在的文件（相对 skill 根）
        _set_modules(engine_mod, monkeypatch, {"DATA": "scripts/config.py"})
        assert engine_mod._missing_stage_dirs(["DATA"]) == []

    def test_missing_flat_entry_file_reported(self, engine_mod, monkeypatch):
        """真阳性不丢：入口文件不存在 → 如实报缺失，且展示文件路径。"""
        _set_modules(engine_mod, monkeypatch, {"DATA": "scripts/__no_such_entry__.py"})
        missing = engine_mod._missing_stage_dirs(["DATA"])
        assert missing == [("DATA", "scripts/__no_such_entry__.py")]

    def test_flat_entry_display_has_no_trailing_slash(self, engine_mod, monkeypatch):
        """文件形态返回值不带尾 "/"（与目录形态区分，消费方消息据此不再追加 "/"）。"""
        _set_modules(engine_mod, monkeypatch, {"DATA": "scripts/__no_such_entry__.py"})
        ((_stage, rel_path),) = engine_mod._missing_stage_dirs(["DATA"])
        assert not rel_path.endswith("/")


class TestNestedLayoutForm:
    """嵌套布局（SKILL_MODULES 值为点号模块名）——原行为必须保持。"""

    def test_existing_nested_dir_not_missing(self, engine_mod, monkeypatch):
        """目录存在 → 不报（skills/data-engine 是源仓真实目录）。"""
        _set_modules(engine_mod, monkeypatch, {"DATA": "skills.data-engine.engine"})
        assert engine_mod._missing_stage_dirs(["DATA"]) == []

    def test_missing_nested_dir_reported_with_trailing_slash(self, engine_mod, monkeypatch):
        """目录缺失 → 如实报缺失，且展示带尾 "/"（与修复前消息格式逐字一致）。"""
        _set_modules(engine_mod, monkeypatch, {"DATA": "skills.__no_such_engine__.engine"})
        missing = engine_mod._missing_stage_dirs(["DATA"])
        assert missing == [("DATA", "skills/__no_such_engine__/")]


class TestMixedAndEdgeCases:
    """混合列表与边界。"""

    def test_mixed_stages_judged_per_form(self, engine_mod, monkeypatch):
        """同一列表里两种形态各自判定：扁平存在不报/扁平缺失报/嵌套存在不报/嵌套缺失报。"""
        _set_modules(
            engine_mod,
            monkeypatch,
            {
                "DATA": "scripts/config.py",  # 扁平·存在
                "FACTOR": "scripts/__nope__.py",  # 扁平·缺失
                "MODEL": "skills.data-engine.engine",  # 嵌套·存在
                "REPORT": "skills.__nope__.engine",  # 嵌套·缺失
            },
        )
        missing = engine_mod._missing_stage_dirs(["DATA", "FACTOR", "MODEL", "REPORT"])
        assert missing == [
            ("FACTOR", "scripts/__nope__.py"),
            ("REPORT", "skills/__nope__/"),
        ]

    def test_stage_not_in_modules_skipped(self, engine_mod, monkeypatch):
        """SKILL_MODULES 里没有的 stage 直接跳过（不计缺失）。"""
        _set_modules(engine_mod, monkeypatch, {"DATA": "scripts/config.py"})
        assert engine_mod._missing_stage_dirs(["EXECUTION"]) == []

    def test_real_source_modules_all_exist(self, engine_mod):
        """真实 SKILL_MODULES（源仓嵌套形态）全部不报缺失——防误伤源仓自身体检。"""
        assert (
            engine_mod._missing_stage_dirs(["DATA", "FACTOR", "MODEL", "BACKTEST", "PORTFOLIO", "EXECUTION", "REPORT"])
            == []
        )
