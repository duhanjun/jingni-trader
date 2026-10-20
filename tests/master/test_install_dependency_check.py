"""install.py 核心依赖 import 体检单元测试（OPEN-2026-1008-11，不联网、不真实装包）。

背景：用户实测（quant venv 缺 jinja2）——install.py 装完 rc=0 正常结束，REPORT
阶段才因 jinja2 缺失崩溃。修复：main() 在安装成功后执行核心依赖 import 体检，
缺失时显式清单退出（独立退出码 3），不静默通过；另检测 pip 崩溃遗留的 ~ 前缀
孤儿目录（非致命提示）。

覆盖：
1. check_core_imports：全齐路径 / 缺失路径（含 pip 包名格式） / find_spec 异常
   归为缺失 / 台账点名依赖在册（防误删）/ import 名↔pip 包名映射抽查。
2. check_tilde_orphans：~ 目录检出 / 无孤儿空返回 / home 不可读静默空。
3. main() 接线：缺失→rc=3+stderr 清单与建议；全齐→rc=0+通过提示；
   pip 失败路径不体检（rc 原样）；--dry-run 不体检；孤儿目录提示不改变退出码。
4. P0-1/P0-2 回归（2026-10-15 用户反馈）：镜像回退链组装与去重 /
   install_with_fallback 回退成功·全失败·pip 不可调用不重试 / 可降级依赖
   分类（xgboost 出 CORE 入 DEGRADABLE，缺失只警告不阻断）/ alphalens
   体检名修正（真实导入名 alphalens，禁用名 alphalens_reloaded 不得回归）。

环境解耦：全齐/缺失路径均用 monkeypatch 替换 CORE_IMPORTS 假清单实现，
不依赖当前机器/CI 的真实安装态。

双树说明：共享层（core/ir/_shared/skills/jingni-trader/）install.py 的同步
归 B 树镜像收口批次（A 树为单一权威源，见 knowledge/engineering/
jingni-trader-source-of-truth.md），本文件不断言双树新常量一致。
"""

from __future__ import annotations

import importlib.util as ilu
from pathlib import Path

import pytest

# tests/master/ → tests/ → <skill 根>
SKILL_ROOT = Path(__file__).resolve().parents[2]
PRODUCT_INSTALL = SKILL_ROOT / "install.py"


def _load_install(path: Path, mod_name: str):
    """独立加载 install.py（纯标准库脚本，无副作用导入）。"""
    spec = ilu.spec_from_file_location(mod_name, str(path))
    mod = ilu.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture()
def install_mod():
    return _load_install(PRODUCT_INSTALL, "jt_install_depcheck")


@pytest.fixture()
def fake_pip_ok(install_mod, monkeypatch):
    """mock pip 子进程 rc=0（不真实安装）。"""

    class _P:
        returncode = 0

    monkeypatch.setattr(install_mod.subprocess, "run", lambda *a, **k: _P())


@pytest.mark.skill_master
@pytest.mark.unit
class TestCoreImportsCheck:
    def test_all_present_passes(self, install_mod, monkeypatch):
        """假清单全部存在（标准库）→ ok=True 且缺失清单为空。"""
        monkeypatch.setattr(install_mod, "CORE_IMPORTS", [("os", "os-fake-pkg"), ("json", "json-fake-pkg")])
        ok, missing = install_mod.check_core_imports()
        assert ok is True
        assert missing == []

    def test_missing_reported_with_pip_name(self, install_mod, monkeypatch):
        """假清单含不存在模块 → 进缺失清单，且格式含 import 名与 pip 包名。"""
        monkeypatch.setattr(
            install_mod,
            "CORE_IMPORTS",
            [("no_such_mod_xyz", "no-such-pkg"), ("os", "os-fake-pkg")],
        )
        ok, missing = install_mod.check_core_imports()
        assert ok is False
        assert missing == ["no_such_mod_xyz (pip 包名: no-such-pkg)"]

    def test_find_spec_exception_treated_as_missing(self, install_mod, monkeypatch):
        """find_spec 抛异常（损坏包）→ 同样归为缺失，不崩溃。"""
        real_find_spec = ilu.find_spec

        def _boom(name, *a, **k):
            if name == "broken_mod":
                raise ImportError("corrupted distribution")
            return real_find_spec(name)  # 其余模块走真实查询（os/json 等标准库必存在）

        monkeypatch.setattr(ilu, "find_spec", _boom)
        monkeypatch.setattr(install_mod, "CORE_IMPORTS", [("broken_mod", "broken-pkg"), ("os", "os-pkg")])
        ok, missing = install_mod.check_core_imports()
        assert ok is False
        assert missing == ["broken_mod (pip 包名: broken-pkg)"]

    def test_ledger_named_deps_covered(self, install_mod):
        """台账点名 5 项（jinja2/pandas/plotly/pypfopt/alphalens）必须在体检清单内。"""
        import_names = {mod for mod, _ in install_mod.CORE_IMPORTS}
        assert {"jinja2", "pandas", "plotly", "pypfopt", "alphalens"} <= import_names

    def test_import_pip_name_mapping(self, install_mod):
        """import 名 ≠ pip 包名的映射抽查（写错会导致修复建议无法执行）。"""
        mapping = dict(install_mod.CORE_IMPORTS)
        assert mapping["yaml"] == "PyYAML"
        assert mapping["pypfopt"] == "PyPortfolioOpt"
        assert mapping["alphalens"] == "alphalens-reloaded"
        assert mapping["pandas_ta_classic"] == "pandas-ta-classic"
        # sklearn 为可降级依赖（引擎层有 mock/降级分支），不在体检清单（见 CORE_IMPORTS 注释）
        assert "sklearn" not in mapping

    def test_alphalens_buggy_name_must_not_return(self, install_mod):
        """P0-2 回归（2026-10-15）：alphalens_reloaded 是伪导入名，不得回潮。

        背景：alphalens-reloaded 的真实导入名是 alphalens（运行时
        alphalens_adapter.py 按 `import alphalens` 写），find_spec(
        "alphalens_reloaded") 恒 None → 体检误报缺失。修正后若有人把
        旧名写回清单，本用例转红。
        """
        import_names = {mod for mod, _ in install_mod.CORE_IMPORTS}
        assert "alphalens_reloaded" not in import_names

    def test_real_core_imports_resolvable(self, install_mod):
        """真实清单的每一项至少能被 find_spec 查询而不抛异常（sanity）。"""
        # 注意：不断言"存在"（CI/本机安装态不同），只断言查询行为稳定。
        ok, missing = install_mod.check_core_imports()
        assert isinstance(ok, bool)
        assert isinstance(missing, list)
        assert all("(pip 包名:" in m for m in missing)


@pytest.mark.skill_master
@pytest.mark.unit
class TestTildeOrphans:
    def test_detects_tilde_dirs(self, install_mod, tmp_path, monkeypatch):
        """~ 前缀目录（~umpy/~rotobuf 形态）被检出并排序。"""
        (tmp_path / "~umpy").mkdir()
        (tmp_path / "~rotobuf").mkdir()
        (tmp_path / "normal_dir").mkdir()
        monkeypatch.setattr(install_mod.Path, "home", staticmethod(lambda: tmp_path))
        assert install_mod.check_tilde_orphans() == ["~rotobuf", "~umpy"]

    def test_no_tilde_dirs_returns_empty(self, install_mod, tmp_path, monkeypatch):
        (tmp_path / "normal_dir").mkdir()
        monkeypatch.setattr(install_mod.Path, "home", staticmethod(lambda: tmp_path))
        assert install_mod.check_tilde_orphans() == []

    def test_home_unreadable_returns_empty(self, install_mod, tmp_path, monkeypatch):
        """home 指向不存在路径（OSError）→ 静默空返回，不崩溃。"""
        monkeypatch.setattr(install_mod.Path, "home", staticmethod(lambda: tmp_path / "absent"))
        assert install_mod.check_tilde_orphans() == []


@pytest.mark.skill_master
@pytest.mark.unit
class TestMainWiring:
    def test_missing_deps_exit_3_with_list(self, install_mod, monkeypatch, capsys, fake_pip_ok):
        """安装 rc=0 但体检发现缺失 → rc=3 + stderr 显式清单与修复建议。"""
        monkeypatch.setattr(
            install_mod,
            "check_core_imports",
            lambda: (False, ["jinja2 (pip 包名: jinja2)", "yaml (pip 包名: PyYAML)"]),
        )
        monkeypatch.setattr(install_mod, "check_tilde_orphans", lambda: [])
        rc = install_mod.main([])
        assert rc == 3
        err = capsys.readouterr().err
        assert "核心依赖仍缺失" in err
        assert "jinja2 (pip 包名: jinja2)" in err
        assert "PyYAML" in err
        assert "pip install" in err
        assert "多 venv 混用" in err  # 常见原因指引（本次缺陷的真实成因）

    def test_all_pass_exit_0_with_message(self, install_mod, monkeypatch, capsys, fake_pip_ok):
        monkeypatch.setattr(install_mod, "check_core_imports", lambda: (True, []))
        monkeypatch.setattr(install_mod, "check_tilde_orphans", lambda: [])
        rc = install_mod.main([])
        assert rc == 0
        assert "核心依赖体检通过" in capsys.readouterr().out

    def test_pip_failure_skips_check(self, install_mod, monkeypatch, capsys):
        """pip 非零退出码 → 原样返回，体检不被执行（失败路径已有专属提示）。"""

        class _P:
            returncode = 7

        calls = {"n": 0}
        monkeypatch.setattr(install_mod.subprocess, "run", lambda *a, **k: _P())
        monkeypatch.setattr(
            install_mod,
            "check_core_imports",
            lambda: calls.__setitem__("n", calls["n"] + 1) or (True, []),
        )
        rc = install_mod.main([])
        assert rc == 7
        assert calls["n"] == 0
        assert "安装失败" in capsys.readouterr().err

    def test_dry_run_skips_check(self, install_mod, monkeypatch, capsys):
        """--dry-run 未安装任何东西 → 不体检、rc=0。"""
        calls = {"n": 0}
        monkeypatch.setattr(
            install_mod.subprocess,
            "run",
            lambda *a, **k: (_ for _ in ()).throw(AssertionError("dry-run 不应调用 subprocess")),
        )
        monkeypatch.setattr(
            install_mod,
            "check_core_imports",
            lambda: calls.__setitem__("n", calls["n"] + 1) or (True, []),
        )
        rc = install_mod.main(["--dry-run"])
        assert rc == 0
        assert calls["n"] == 0

    def test_tilde_orphans_warned_but_not_fatal(self, install_mod, monkeypatch, capsys, fake_pip_ok):
        """孤儿目录只提示不改变退出码（体检通过时 rc 仍为 0）。"""
        monkeypatch.setattr(install_mod, "check_core_imports", lambda: (True, []))
        monkeypatch.setattr(install_mod, "check_tilde_orphans", lambda: ["~umpy", "~rotobuf"])
        rc = install_mod.main([])
        assert rc == 0
        out = capsys.readouterr().out
        assert "孤儿目录" in out
        assert "~umpy" in out
        assert "核心依赖体检通过" in out


class _FakePip:
    """可编程 rc 的假 pip 子进程结果。"""

    def __init__(self, returncode: int):
        self.returncode = returncode


@pytest.mark.skill_master
@pytest.mark.unit
class TestMirrorFallbackChain:
    """P0-1（2026-10-15 用户反馈）：镜像回退链组装。"""

    def test_chain_primary_first_no_dupes(self, install_mod):
        """主镜像置顶；备选链去重保序（显式主镜像=备选之一时不重复）。"""
        chain = install_mod.resolve_mirror_chain(install_mod.DEFAULT_INDEX_URL)
        assert chain[0] == install_mod.DEFAULT_INDEX_URL
        assert "https://mirrors.aliyun.com/pypi/simple" in chain
        assert len(chain) == len(set(chain))

    def test_chain_explicit_primary_deduped(self, install_mod):
        """显式指定阿里云为主镜像 → 链首阿里云，后续腾讯云/官方，无重复。"""
        chain = install_mod.resolve_mirror_chain("https://mirrors.aliyun.com/pypi/simple")
        assert chain == [
            "https://mirrors.aliyun.com/pypi/simple",
            "https://mirrors.cloud.tencent.com/pypi/simple",
            "https://pypi.org/simple",
        ]


@pytest.mark.skill_master
@pytest.mark.unit
class TestInstallWithFallback:
    """P0-1：install_with_fallback 回退行为（不联网、mock subprocess）。"""

    def test_first_mirror_fails_second_succeeds(self, install_mod, monkeypatch):
        """主镜像 rc≠0 → 切备选镜像；备选 rc=0 → 返回 (0, 备选镜像)。"""
        tried: list[str] = []

        def fake_run(cmd, *a, **k):
            mirror = cmd[cmd.index("-i") + 1]
            tried.append(mirror)
            return _FakePip(0 if "aliyun" in mirror else 1)

        monkeypatch.setattr(install_mod.subprocess, "run", fake_run)
        rc, used = install_mod.install_with_fallback(
            install_mod.SKILL_ROOT / "requirements.txt", install_mod.DEFAULT_INDEX_URL
        )
        assert rc == 0
        assert "aliyun" in used
        assert tried == [install_mod.DEFAULT_INDEX_URL, "https://mirrors.aliyun.com/pypi/simple"]

    def test_all_mirrors_fail_returns_last_rc(self, install_mod, monkeypatch):
        """全链失败 → 返回最后一个镜像的 rc（调用方据此打印排查建议）。"""
        tried: list[str] = []

        def fake_run(cmd, *a, **k):
            tried.append(cmd[cmd.index("-i") + 1])
            return _FakePip(7)

        monkeypatch.setattr(install_mod.subprocess, "run", fake_run)
        rc, _used = install_mod.install_with_fallback(
            install_mod.SKILL_ROOT / "requirements.txt", install_mod.DEFAULT_INDEX_URL
        )
        assert rc == 7
        assert len(tried) == len(install_mod.resolve_mirror_chain(install_mod.DEFAULT_INDEX_URL))

    def test_pip_not_callable_no_retry(self, install_mod, monkeypatch):
        """pip 本身不可调用（FileNotFoundError）→ 立即返回，不换镜重试。"""
        calls = {"n": 0}

        def fake_run(cmd, *a, **k):
            calls["n"] += 1
            raise FileNotFoundError("no pip")

        monkeypatch.setattr(install_mod.subprocess, "run", fake_run)
        rc, _used = install_mod.install_with_fallback(
            install_mod.SKILL_ROOT / "requirements.txt", install_mod.DEFAULT_INDEX_URL
        )
        assert rc == 1
        assert calls["n"] == 1

    def test_main_pip_failure_reports_all_mirrors_tried(self, install_mod, monkeypatch, capsys):
        """main() 全镜失败：rc 原样 + stderr 明示已尝试的镜像链（可执行指引）。"""

        def fake_run(cmd, *a, **k):
            return _FakePip(7)

        monkeypatch.setattr(install_mod.subprocess, "run", fake_run)
        rc = install_mod.main([])
        assert rc == 7
        err = capsys.readouterr().err
        assert "安装失败" in err
        assert "aliyun" in err  # 回退链出现在排查建议里
        assert "已按序尝试" in err


@pytest.mark.skill_master
@pytest.mark.unit
class TestDegradableImports:
    """P0-1：可降级依赖分类与体检（xgboost 出 CORE 入 DEGRADABLE）。"""

    def test_xgboost_moved_out_of_core(self, install_mod):
        """xgboost 有运行时软降级（random_forest 兜底）→ 不在 CORE_IMPORTS。"""
        core_names = {mod for mod, _ in install_mod.CORE_IMPORTS}
        assert "xgboost" not in core_names
        assert "xgboost" in install_mod.DEGRADABLE_IMPORTS

    def test_degradable_missing_reports_consequence(self, install_mod, monkeypatch):
        """假清单缺失 → 清单项含 pip 包名与降级后果（可执行指引）。"""
        monkeypatch.setattr(
            install_mod,
            "DEGRADABLE_IMPORTS",
            {"no_such_mod_xyz": ("no-such-pkg", "MODEL 阶段降级为 random_forest")},
        )
        missing = install_mod.check_degradable_imports()
        assert missing == ["no_such_mod_xyz (pip 包名: no-such-pkg) —— 缺失后果：MODEL 阶段降级为 random_forest"]

    def test_main_degradable_only_missing_is_not_fatal(self, install_mod, monkeypatch, capsys, fake_pip_ok):
        """仅可降级依赖缺失 → rc=0 + 警告（运行时有兜底，不是安装失败）。"""
        monkeypatch.setattr(install_mod, "check_core_imports", lambda: (True, []))
        monkeypatch.setattr(
            install_mod,
            "check_degradable_imports",
            lambda: ["xgboost (pip 包名: xgboost) —— 缺失后果：MODEL 阶段将自动降级为 random_forest"],
        )
        monkeypatch.setattr(install_mod, "check_tilde_orphans", lambda: [])
        rc = install_mod.main([])
        assert rc == 0
        out = capsys.readouterr().out
        assert "可选依赖缺失" in out
        assert "自动降级" in out
        assert "核心依赖体检通过" in out
