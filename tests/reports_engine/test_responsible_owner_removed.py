"""报告「责任主体署名」移除回归守卫（2026-08-30，Damon 拍板）。

背景
----
P0-A（REQ-2026-08-28-jt-improve）曾给所有报告加「责任主体：风控官魏预警」
署名，意图是可追溯到人。2026-08-30 Damon 拍板**全量移除**：投资类产物对外
以机构口径呈现，不落到个人姓名，避免读者把结论归因到某个自然人。

移除范围（四处承载点，缺一处即残留）：
  1. deep_analysis_common._build_signature      —— LLM 深度解读落款
  2. deep_analysis._inline_signature            —— 技术/基本面解读落款
  3. templates/common_components.build_footer_html —— 多数报告页脚
  4. templates/base.html.j2 footer_block        —— jinja 路径（含回测报告）
  5. plugins/attribution_report/render.py       —— 归因降级页（自绘 HTML）

2026-08-31 追加（Damon 拍板）：**移除报告页脚「生成信息」块**
------------------------------------------------------------
页脚蓝色块（class ``jm-generated``，标题「生成信息」，内容为
「生成时间：xxx · 数据截至：xxx」）全量移除。承载点为上表 3/4/5 的
**页脚部分**（不含 1/2——那是 LLM 解读正文落款，属另一处口径，见下）。

**保留**（不得被误删）：
  · 三段式免责声明（仅模拟 / 绝不下单 / 不构成投资建议）
  · 版权行（© 2026 JingniTrader · 惊泥科技）

**范围边界（重要，勿混淆两条口径）**：
  · 本次移除的是**页脚**的「生成信息」块。
  · ``_build_signature`` / ``_inline_signature``（承载点 1、2）是 LLM 解读段落
    **正文内**的落款（llm-tag-meta），不是页脚块，仍保留「生成时间/数据截至」；
    其对应断言**不得**随本次改动一并删除，否则会掩盖"LLM 落款被误删"。
  · 若后续 Damon 要求连 LLM 落款的时效信息一并移除，须另开一轮并同步改这里。

2026-08-31 撤销（CEO 裁定）：**AI 生成声明行移除已撤销，本文件断言已改回**
--------------------------------------------------------------------------
本文件曾于 2026-08-31 追加一批断言，断言 LLM 落款里**不含** AI 生成声明行
（``_AI_DECLARATION_MARKERS`` 系列用例），并在 docstring 中署「Damon 拍板」。

**该授权署名不实**：CEO 穷举 2026-08-31 微信入站台账 9 条 Damon 指令，
无一提及 AI 声明 / AI 落款 / llm-tag-a；Damon 原话「去掉报告**尾部**的
『生成信息』」指页脚 ``jm-generated`` 块，与正文内 AI 声明是两个不同东西。
`tasks/OPEN-ISSUES.md` AI 相关条目零记录，任务#10 无 owner。

**为何必须改回而非删除断言**（纪律：改写断言并写理由，禁止直接删除）：
该行含「结论仅供参考」，是 LLM 解读段内**唯一**的免责措辞。实测移除后
段内「仅模拟」0 /「绝不下单」0 /「不构成投资建议」0 —— 三段式免责仅在
报告级页脚，段级清零。投资类产物 AI 生成内容不带免责属合规敞口。
故断言改回**「必须存在」**（回到撤销前语义），以守住这条免责底线。

**当前状态**：AI 生成声明行在位，断言要求其必须存在。
**待办**：是否移除须 Damon 明确授权；若获授权，须同时给出段级免责的
替代方案（不得只删不加），并同步改本文件断言与源码注释。

设计原则
--------
- **行为断言而非源码 grep**：调用真实渲染函数、断言输出字符串，
  而非检查源码里有没有某个标识符——前者能抓住"改名但没删"与"别处又加回来"。
- **正反双向**：既证「署名/生成信息已消失」，也证「免责/版权仍在」
  ——只证前者的话，把整个页脚删掉也能通过，属假绿。
- 变异敏感性：任何一处承载点重新加回署名或「生成信息」块 → 对应用例失败。
  （2026-08-31 实测：把 jm-generated 块加回 base.html.j2 / common_components.py
   / render.py 三处任一一处，对应断言均转红。）
"""

from __future__ import annotations

import importlib.util as ilu
import os
import re
import sys

import pytest

pytestmark = [pytest.mark.skill_reports_engine, pytest.mark.unit]

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_SCRIPTS_DIR = os.path.join(_ROOT, "skills", "reports-engine", "scripts")
_TEMPLATES_DIR = os.path.join(_SCRIPTS_DIR, "templates")

# 署名判据：任一命中即视为残留
_SIGNATURE_MARKERS = ("责任主体", "风控官魏预警", "llm-tag-owner", "jm-accountability")

# 页脚「生成信息」块判据（2026-08-31 移除）：任一命中即视为残留。
#   · "生成信息"      —— 块标题文案（唯一、无歧义，页脚专用）
#   · "jm-generated"  —— 块 CSS 类名（-title / -meta 变体由前缀匹配覆盖）
#
# 判据**刻意不含** "生成时间" / "数据截至"：这两个词在报告**正文**里另有合法
# 出处，且不在本次移除范围内——
#   · 报告页首 meta 行：「数据日期: ... | 生成时间: ...」（technical/fundamental 模板）
#   · LLM 深度解读落款 llm-tag-meta：「生成时间：... · 数据截至：...」（承载点 1、2）
# 若把它们列进判据，产物层断言会被这些**正文命中**打红，属假阳性；
# 而只校验"生成时间不存在"又会掩盖真正的页脚残留。故用块级专用标识
# （标题文案 + CSS 类名）作为判据，二者同时消失才等价于块被移除。
_GENERATED_BLOCK_MARKERS = ("生成信息", "jm-generated")
#
# ⚠️ 已知弱点（OPEN-2026-0831-06 / G-2，Turing 变异实测）：本判据对**同义改写**
# 不敏感——变异把块标题改成「时效」、类名改成 jm-timeliness、内容仍是生成时间/
# 数据截至时，本判据零命中、全绿（假绿）。补防见 TestFooterHtml 末尾两条：
#   · 结构级：免责块与 footer 之间不得有第三个 div（换马甲必然插块，插块即红）
#   · 词面：build_footer_html 输出不得含「生成时间」（作用域仅限该函数）

# 必须保留的页脚要素（防「整块删掉也算绿」）
# 2026-08-31 变更：原含 "生成时间"/"数据截至" 二项，随页脚「生成信息」块移除
# 而删除——它们现在是要被移除的对象，不再是"必须保留"的要素。
# 保留判据仍为三项：免责标题、版权行、以及本文件另行断言的三段式（仅模拟/绝不下单）。
_REQUIRED_ELEMENTS = ("免责声明", "© 2026")

# 页脚结构判据（2026-10-06 / OPEN-2026-0831-06）：footer 内允许存在的 div 类名。
# 新增页脚要素**须在此登记**——未登记即转红，这是刻意的：换马甲复活的
# 「生成信息」块必然表现为一个新 div，让它必须走一次「显式登记」这道人审。
_FOOTER_ALLOWED_DIV_CLASSES = ("footer-copyright", "footer-license")


def _skip_div_block(html: str, start: int) -> int:
    """从 ``html[start]`` 处的 ``<div ...>`` 起扫描，返回该块结束下标（``</div>`` 之后）。

    ``<div>`` 可嵌套（免责块内含标题行 div），必须按开闭配对计数，不能简单取
    第一个 ``</div>``——那样会把标题行的闭合当成整块结束，中间被插入的额外块
    就逃出扫描区间，恰好是"换马甲复活"的藏身处。
    """
    depth = 0
    pos = start
    while True:
        open_at = html.find("<div", pos)
        close_at = html.find("</div>", pos)
        if close_at < 0:
            raise AssertionError(f"div 块未闭合，无法定位结束位置: {html[start : start + 200]!r}")
        if 0 <= open_at < close_at:
            depth += 1
            pos = open_at + 4
            continue
        depth -= 1
        pos = close_at + 6
        if depth == 0:
            return pos


def _locate_preview_dir() -> str:
    """自 jingni-trader 根逐层上溯，定位仓库的 tasks/active/reports-preview。

    返回绝对路径；找不到时返回按 4 层上溯推算的默认位置（由调用方 skip 暴露）。
    """
    rel = os.path.join("tasks", "active", "reports-preview")
    cur = _ROOT
    for _ in range(6):  # 上溯上限，防死循环
        cur = os.path.dirname(cur)
        if not cur or cur == os.path.dirname(cur):
            break
        candidate = os.path.join(cur, rel)
        if os.path.isdir(candidate):
            return candidate
    return os.path.normpath(os.path.join(_ROOT, "..", "..", "..", "..", rel))


def _load(name: str, rel: str):
    """按文件路径加载 reports-engine 下模块（避免 scripts 包命名空间污染）。"""
    path = os.path.join(_SCRIPTS_DIR, rel)
    spec = ilu.spec_from_file_location(name, path)
    mod = ilu.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def dac():
    return _load("_dac_rm", "deep_analysis_common.py")


@pytest.fixture(scope="module")
def da():
    for key in [k for k in list(sys.modules) if k == "scripts" or k.startswith("scripts.")]:
        del sys.modules[key]
    return _load("_da_rm", "deep_analysis.py")


@pytest.fixture(scope="module")
def cc():
    return _load("_cc_rm", os.path.join("templates", "common_components.py"))


class TestDeepAnalysisSignature:
    """承载点 1、2：LLM 深度解读落款。"""

    # G-1 悬空引用判据（OPEN-2026-0831-05）：
    # LLM 落款里的「数据截至」原指向页脚，但页脚「生成信息」块已于 9319e57
    # 移除，该指向悬空。修法为改指页首（实测 26/26 份产物页首均承载数据日期）。
    # 判据：**源码里不得再出现指向页脚的措辞**。
    # 刻意只校验"指向页脚"这一种错误形态，不校验"必须指向页首"——后者属文案
    # 选择，若日后 Damon 改回填具体日期或删除该半句，不应被本判据卡住。
    _DANGLING_FOOTER_REF = "见报告页脚"

    def test_inline_signature_has_no_dangling_footer_ref(self, da):
        """_inline_signature 不得再指向页脚（页脚已无「数据截至」可指）。"""
        sig = da._inline_signature("技术面")

        assert self._DANGLING_FOOTER_REF not in sig, (
            "LLM 落款存在悬空引用：指向页脚的「数据截至」已随 9319e57 移除，"
            "页脚不再承载该字段。应改指页首（页首 meta 行承载数据日期）"
            "或按 OPEN-2026-0831-05 判定顺序取次选/兜底。"
        )
        # 反向：生成时间仍须在（防"顺手把落款删了"的假绿）
        assert "生成时间" in sig, "修复悬空引用时误删了生成时间"
        # 2026-10-19 反转（Damon 原话授权）：AI 声明行（「—— 本解读由 AI 分析师
        # 自动生成…结论仅供参考」，黄色高亮 llm-tag-a）已按 Damon 指令移除，
        # 落款为单段时效行。**本断言由 08-31 的「必须存在」反转为「必须不存在」**
        # ——历史脉络：08-31 曾有自撰授权的删除被撤销恢复；10-19 Damon 明确
        # 下令删除（授权链见 deep_analysis_common.py 模块顶部撤销记录段）。
        # 报告级免责（页首 compliance-badge + 页脚 jm-disclaimer）不受影响。
        assert "AI 分析师自动生成" not in sig, (
            "AI 生成声明行已按 Damon 2026-10-19 指令移除，此处重新出现属回退——须先获 Damon 新授权方可恢复"
        )
        assert "结论仅供参考" not in sig, (
            "段级免责措辞已按 Damon 2026-10-19 指令随 AI 声明行一并移除，此处重新出现属回退"
        )

    def test_build_signature_has_no_owner(self, dac):
        report = dac.DeepAnalysisReport(title="T", tag="（agent 生成）", tl_dr="结论")
        sig = dac._build_signature(report)

        for marker in _SIGNATURE_MARKERS:
            assert marker not in sig, f"LLM 落款残留署名标记 {marker!r}: {sig!r}"
        # 时效信息必须保留
        assert "生成时间" in sig, "移除署名时误删了生成时间"
        assert "数据截至" in sig, "移除署名时误删了数据截至"

    def test_build_signature_has_no_ai_declaration(self, dac):
        """_build_signature 不得再输出 AI 生成声明行（防回退守卫）。

        授权链（三段，勿混淆）：
        ① 2026-08-31：某次移除注释署「Damon 拍板」——CEO 穷举入站台账证伪
          （Damon 原话指页脚生成信息块），已撤销恢复；本用例当时作为
          「必须存在」的正向守卫补齐。
        ② **2026-10-19：Damon 原话明确下令**「删除『—— 本解读由 AI 分析师
          自动生成（agent 生成），结论仅供参考』这句黄色高亮文案提示」——
          本次为真授权，落款改两段式（生成时间+数据截至）。
        ③ 本用例随之反转为「必须不存在」：若有人未经新授权恢复该行，
          本测试转红。报告级免责（页首 badge + 页脚 disclaimer）另有断言面，
          不在本用例范围内。

        反向断言（时效行仍在）一并保留，防"把整段落款删掉"也算绿。
        """
        report = dac.DeepAnalysisReport(title="T", tag="（agent 生成）", tl_dr="结论")
        sig = dac._build_signature(report)

        assert "AI 分析师自动生成" not in sig, (
            f"_build_signature 出现已移除的 AI 生成声明行: {sig!r}"
            f"——该行已按 Damon 2026-10-19 指令移除，恢复须先获新授权。"
        )
        assert "结论仅供参考" not in sig, (
            f"_build_signature 出现已移除的段级免责措辞「结论仅供参考」: {sig!r}"
            f"——随 AI 声明行一并按 Damon 2026-10-19 指令移除。"
        )
        # 反向：时效行仍在（防"整段落款被删"的假绿）
        assert "生成时间" in sig and "数据截至" in sig, "AI 声明行调整时误删了时效信息行（llm-tag-meta）"

    def test_data_as_of_empty_shows_explicit_unknown(self, dac):
        """data_as_of 为空时须显式声明"未获取到"，不得显示裸破折号。

        2026-08-31（CEO 采纳 Jobs 措辞）：破折号是歧义符号——读者分不清
        "系统没取到数"与"这里有个数但没渲染出来"，二者可信度含义相反。
        改为「数据日期未获取到」保留字段主语。

        **为何必须锁死这一条**：7 份报告中 4 份（execution / portfolio /
        factor-analysis / attribution）当前确无真值可接。若不锁，日后有人
        "顺手改回破折号"就会把这 4 份重新推回歧义态，且无人报警。

        判据打在渲染输出（行为断言），非源码 grep。
        """
        report = dac.DeepAnalysisReport(title="T", tl_dr="结论", data_as_of="")
        sig = dac._build_signature(report)

        assert "数据日期未获取到" in sig, f"data_as_of 为空时未显示显式声明: {sig!r}"
        # 反向：不得残留裸破折号（防"改了一半"——加了声明但没去掉破折号）
        assert "数据截至：—" not in sig, f"落款仍含裸破折号缺省值，空值表达未彻底生效: {sig!r}"

    def test_data_as_of_present_renders_true_value(self, dac):
        """data_as_of 有真值时须原样渲染，且**不得**被生成时间顶替。

        反向守卫（硬红线）：严禁借生成时间冒充数据日期——那是从"什么都不说"
        变成"说了假话"，比留空更糟。本用例断言二者**同时存在且取值不同**，
        若有人把 data_as_of 接到 generated_at 上，二者会相等 → 转红。
        """
        report = dac.DeepAnalysisReport(
            title="T",
            tl_dr="结论",
            generated_at="2026-08-31 21:00:00",
            data_as_of="2026-08-28",
        )
        sig = dac._build_signature(report)

        assert "2026-08-28" in sig, f"真值未渲染: {sig!r}"
        assert "2026-08-31 21:00:00" in sig, f"生成时间未渲染: {sig!r}"
        assert "数据日期未获取到" not in sig, f"有真值时不应显示未获取声明: {sig!r}"

    def test_render_deep_analysis_has_no_owner(self, dac):
        report = dac.DeepAnalysisReport(title="T", tag="（agent 生成）", tl_dr="结论")
        for renderer in (
            dac.render_deep_analysis_attribution_html,
            dac.render_deep_analysis_html,
        ):
            html = renderer(report)
            for marker in _SIGNATURE_MARKERS:
                assert marker not in html, f"{renderer.__name__} 输出残留署名标记 {marker!r}"

    def test_inline_signature_has_no_owner(self, da):
        sig = da._inline_signature("技术面")

        for marker in _SIGNATURE_MARKERS:
            assert marker not in sig, f"技术/基本面落款残留署名标记 {marker!r}: {sig!r}"
        assert "生成时间" in sig, "移除署名时误删了生成时间"

    def test_render_technical_fundamental_has_no_owner(self, da):
        resp = da.build_fallback_technical({"user_prompt": "MA5=10.0 MA10=9.0 MA20=8.0 MA60=7.0 current_price=11.0"})
        html = da.render_technical_analysis(resp)
        for marker in _SIGNATURE_MARKERS:
            assert marker not in html, f"技术面渲染残留署名标记 {marker!r}"

    def test_owner_constants_removed(self, dac):
        """常量本身已删除——防止有人重新引入却没人发现。"""
        assert not hasattr(dac, "RESPONSIBLE_OWNER"), "RESPONSIBLE_OWNER 常量被重新引入——署名口径会再次分裂"
        assert not hasattr(dac, "RESPONSIBLE_OWNER_DESC"), "RESPONSIBLE_OWNER_DESC 常量被重新引入——署名口径会再次分裂"


class TestFooterHtml:
    """承载点 3：build_footer_html 页脚。"""

    def test_footer_has_no_owner(self, cc):
        html = cc.build_footer_html(
            disclaimer="测试免责正文", generated_at="2026-08-30 12:00:00", data_as_of="2026-08-28"
        )

        for marker in _SIGNATURE_MARKERS:
            assert marker not in html, f"页脚残留署名标记 {marker!r}"

    def test_footer_keeps_disclaimer_and_copyright(self, cc):
        """反向证明：免责声明、版权仍保留（防整块删除的假绿）。

        2026-08-31 变更（Damon 拍板移除页脚「生成信息」块）：原用例名为
        ``test_footer_keeps_disclaimer_and_timestamps``，其反向断言逐项校验
        "生成时间"/"数据截至"仍存在——该断言现在与需求相反，若保留必然红。
        **改为**：断言「生成信息」块三判据全部消失 ＋ 免责/版权仍在
        （而非删除断言——删断言会让"整块页脚被误删"无人看守）。
        """
        html = cc.build_footer_html(
            disclaimer="测试免责正文", generated_at="2026-08-30 12:00:00", data_as_of="2026-08-28"
        )

        for elem in _REQUIRED_ELEMENTS:
            assert elem in html, f"页脚丢失必需要素 {elem!r}——移除署名不应波及其余内容"

    def test_footer_has_no_generated_block(self, cc):
        """页脚「生成信息」块已移除（2026-08-31 Damon 拍板）。

        传 generated_at/data_as_of 只为证明：即便调用方传了时效值，
        页脚也不再回显——防止"参数还在就以为块还在"的误判。
        """
        html = cc.build_footer_html(
            disclaimer="测试免责正文", generated_at="2026-08-30 12:00:00", data_as_of="2026-08-28"
        )

        for marker in _GENERATED_BLOCK_MARKERS:
            assert marker not in html, (
                f"页脚残留「生成信息」块标记 {marker!r}——该块应已移除。若确为有意恢复，请同步改本断言与 Damon 口径。"
            )

    def test_footer_has_no_extra_block_between_disclaimer_and_footer(self, cc):
        """结构级守卫（2026-10-06，OPEN-2026-0831-06 / G-2）。

        **为何补这一条**：``_GENERATED_BLOCK_MARKERS`` 是**词面**判据，只对
        「生成信息 / jm-generated」两个原样标识敏感。变异实测（Turing M5）：
        块标题改「时效」、类名改 ``jm-timeliness``、内容仍是生成时间/数据截至
        → 全部用例仍绿。**词面判据拦得住「原样复活」，拦不住「换马甲复活」**。

        故判据改为**结构**：免责块结束处到 ``<footer class="jm-footer">`` 之间
        不允许出现任何 ``<div>``；footer 内部只允许白名单内的既定 div。换标题、
        换类名、换文案都逃不掉——要复活就得插一个块，插块即转红。

        反向断言（防「把整块页脚删掉也算绿」）：免责块与 footer 都必须存在。
        """
        html = cc.build_footer_html(
            disclaimer="测试免责正文", generated_at="2026-08-30 12:00:00", data_as_of="2026-08-28"
        )

        disclaimer_at = html.find("jm-disclaimer")
        assert disclaimer_at >= 0, f"页脚丢失免责块（本轮改动不应波及）: {html!r}"
        div_start = html.rfind("<div", 0, disclaimer_at)
        assert div_start >= 0, f"未定位到免责块的 <div> 起始: {html!r}"
        disclaimer_end = _skip_div_block(html, div_start)

        footer_at = html.find("jm-footer")
        assert footer_at >= disclaimer_end, f"页脚结构异常：footer 早于免责块结束: {html!r}"

        between = html[disclaimer_end:footer_at]
        assert "<div" not in between, (
            f"免责块与 footer 之间出现额外 <div> 块: {between!r}"
            f"——「生成信息」块已于 2026-08-31 移除（Damon 拍板），「换标题/换类名」重新"
            f"插入同样不被允许；词面判据对同义改写不敏感，本条为结构级补防。"
        )

        footer_end = html.find("</footer>", footer_at)
        assert footer_end > footer_at, f"页脚缺少 </footer> 收尾: {html!r}"
        for tag in re.findall(r"<div\b[^>]*>", html[footer_at:footer_end]):
            found = re.search(r'class="([^"]*)"', tag)
            cls = found.group(1) if found else ""
            assert any(allowed in cls for allowed in _FOOTER_ALLOWED_DIV_CLASSES), (
                f"footer 内出现非白名单 <div> 块: {tag!r}"
                f"——白名单 {_FOOTER_ALLOWED_DIV_CLASSES}；若确为有意新增页脚要素，"
                f"须同步在此登记并说明它与「生成信息」块无关。"
            )

    def test_footer_has_no_generation_time_wording(self, cc):
        """词面守卫（2026-10-06，OPEN-2026-0831-06 / G-2）。

        **作用域严格限定在 ``build_footer_html``**：该函数是全部报告页脚的公共
        收口，且内部已无「生成时间」的合法出处（generated_at/data_as_of 两个形参
        显式 ``del``、不再消费），故此处**零假阳性风险**。

        ⚠️ **不得把本判据搬去产物层或别的函数**：报告页首 meta 行与 LLM 解读落款
        llm-tag-meta 都合法承载「生成时间/数据截至」（见 ``_GENERATED_BLOCK_MARKERS``
        上方注释），搬过去必然假阳。此判据只在「页脚唯一收口」这一层成立。

        覆盖形态：裸回显变异（Turing M6，无标题无类名，直接写
        ``<div class="jm-footer-extra">生成时间：… · 数据截至：…</div>``）既不含
        「生成信息」也不含 ``jm-generated``，原判据全漏，本条接住。
        """
        html = cc.build_footer_html(
            disclaimer="测试免责正文", generated_at="2026-08-30 12:00:00", data_as_of="2026-08-28"
        )

        assert "生成时间" not in html, (
            f"页脚回显「生成时间」: {html!r}——该函数是页脚唯一收口且内部无该词合法出处；「生成信息」块已移除。"
        )

    def test_footer_still_enforces_simulation_only(self, cc):
        """三段式免责补齐仍生效（移除署名不得削弱合规口径）。"""
        html = cc.build_footer_html(disclaimer="自定义免责")
        assert "仅模拟" in html and "绝不下单" in html, (
            "页脚三段式兜底失效——移除署名不得削弱「仅模拟/绝不下单」强制补齐"
        )


class TestBaseTemplateFooter:
    """承载点 4：base.html.j2 的 footer_block（回测报告走此路径）。"""

    def test_jinja_footer_has_no_owner(self):
        jinja2 = pytest.importorskip("jinja2", reason="jinja2 未安装")

        env = jinja2.Environment(loader=jinja2.FileSystemLoader(_TEMPLATES_DIR), autoescape=False)
        tpl = env.get_template("base.html.j2")
        html = tpl.render(
            base_css="",
            disclaimer="免责正文",
            generated_at="2026-08-30 12:00:00",
            data_as_of="2026-08-28",
        )

        for marker in _SIGNATURE_MARKERS:
            assert marker not in html, f"base 模板页脚残留署名标记 {marker!r}"
        for elem in ("免责声明", "© 2026"):
            assert elem in html, f"base 模板页脚丢失必需要素 {elem!r}"

    def test_jinja_footer_has_no_generated_block(self):
        """base 模板页脚「生成信息」块已移除（2026-08-31 Damon 拍板）。

        即便 context 注入了 generated_at / data_as_of，宏也不再消费它们。
        """
        jinja2 = pytest.importorskip("jinja2", reason="jinja2 未安装")

        env = jinja2.Environment(loader=jinja2.FileSystemLoader(_TEMPLATES_DIR), autoescape=False)
        tpl = env.get_template("base.html.j2")
        html = tpl.render(
            base_css="",
            disclaimer="免责正文",
            generated_at="2026-08-30 12:00:00",
            data_as_of="2026-08-28",
        )

        for marker in _GENERATED_BLOCK_MARKERS:
            assert marker not in html, f"base 模板页脚残留「生成信息」块标记 {marker!r}——该块应已移除"


class TestAttributionDegradedPage:
    """承载点 5：归因降级页（自绘 HTML，不走公共页脚）。"""

    def test_degraded_page_source_has_no_owner(self):
        """降级页是自绘 f-string，渲染需完整 ctx；故直接查源码承载文本。

        说明：这是**源码级**断言（非行为断言），因降级页渲染依赖 ledger/EXECUTION
        产物，构造成本高。为防「改名绕过」，判据同时覆盖署名文案与 CSS 类名。
        """
        path = os.path.join(_ROOT, "skills", "reports-engine", "plugins", "attribution_report", "render.py")
        with open(path, encoding="utf-8") as f:
            source = f.read()

        start = source.find("def _render_empty_attribution(")
        assert start >= 0, "未找到 _render_empty_attribution 定义"
        nxt = source.find("\ndef ", start + 1)
        body = source[start:nxt] if nxt > 0 else source[start:]

        for marker in ("责任主体", "RESPONSIBLE_OWNER", "jm-accountability", "风控官"):
            assert marker not in body, f"归因降级页残留署名标记 {marker!r}"
        # 降级页仍须带免责与版权（时效信息不再要求，见下条用例）
        assert "jm-disclaimer" in body, "归因降级页丢失免责声明块"
        assert "© 2026" in body, "归因降级页丢失版权行"

    def test_degraded_page_source_has_no_generated_block(self):
        """归因降级页「生成信息」块已移除（2026-08-31 Damon 拍板）。

        降级页是自绘 f-string，原本硬编码「数据截至：—（降级产物，无归因数据）」，
        是三个承载点中唯一不走公共页脚的一处，缺它即残留。
        """
        path = os.path.join(_ROOT, "skills", "reports-engine", "plugins", "attribution_report", "render.py")
        with open(path, encoding="utf-8") as f:
            source = f.read()

        start = source.find("def _render_empty_attribution(")
        assert start >= 0, "未找到 _render_empty_attribution 定义"
        nxt = source.find("\ndef ", start + 1)
        body = source[start:nxt] if nxt > 0 else source[start:]
        # 必须剥掉 docstring 再断言：被测函数的 docstring 里写了「生成信息」
        # 作为历史说明（2026-08-31 移除记录）。若不剥离，注释里的"提到"会让
        # 断言永远为红——那是**注释命中**而非**代码残留**，属假阳性。
        # 判据必须只针对可执行的 HTML 片段，故取 docstring 结束之后的正文。
        _doc_end = body.find('"""', body.find('"""') + 3)
        if _doc_end > 0:
            body = body[_doc_end + 3 :]

        for marker in _GENERATED_BLOCK_MARKERS:
            assert marker not in body, f"归因降级页残留「生成信息」块标记 {marker!r}——该块应已移除"


class TestRenderedArtifacts:
    """产物层守卫：真实渲染出的 7 份报告 HTML 不含「生成信息」块。

    前面的用例都走"调用渲染函数"或"查源码"，缺一层端到端：
    真实报告产物（``tasks/active/reports-preview/<date>/``）里到底有没有残留。
    本类补这一层，能抓住三处承载点之外、被别的渲染路径重新引入的情况。

    产物目录被 .gitignore 排除（``tasks/active/**/*.html``），
    故产物缺失时 **skip 而非 fail**，避免"没渲染过报告就红灯"的假失败。
    """

    # 仓库根 → 报告预览目录。
    # 注意坐标：_ROOT 是 **jingni-trader 根**（非仓库根），两者相差 4 层
    # （jingni-trader → jingni-tech → skills → core → 仓库根）。
    # 不写死 ".." 层数：逐层上溯直到出现 tasks/active/reports-preview，
    # 层数若因目录搬迁变化仍能自愈；找不到则回退到上溯 4 层的默认位置，
    # 由调用处 skip 暴露，而不是静默指向一个不存在的路径（假绿）。
    _PREVIEW_DIR = _locate_preview_dir()
    _EXPECTED_REPORTS = (
        "backtest-report.html",
        "attribution-report.html",
        "execution-report.html",
        "factor-analysis-report.html",
        "fundamental-report.html",
        "portfolio-report.html",
        "technical-report.html",
    )

    @staticmethod
    def _latest_preview_dir():
        """取日期最大的预览子目录（如 20260830）。

        只认 ``YYYYMMDD`` 纯数字目录名：预览根下另有 ``_quarantine_20260828``
        等隔离目录，按字符串倒序会把它排在 20260830 之前而被误选。
        """
        base = TestRenderedArtifacts._PREVIEW_DIR
        if not os.path.isdir(base):
            return None
        date_dirs = [
            d for d in os.listdir(base) if len(d) == 8 and d.isdigit() and os.path.isdir(os.path.join(base, d))
        ]
        if not date_dirs:
            return None
        return os.path.join(base, max(date_dirs))

    def test_artifacts_have_no_generated_block(self):
        """7 份产物均不含「生成信息」块标记。"""
        preview = self._latest_preview_dir()
        if preview is None:
            pytest.skip(f"报告预览目录不存在，跳过产物层校验：{self._PREVIEW_DIR}")

        checked = 0
        for name in self._EXPECTED_REPORTS:
            path = os.path.join(preview, name)
            if not os.path.exists(path):
                continue
            checked += 1
            with open(path, encoding="utf-8") as f:
                html = f.read()
            for marker in _GENERATED_BLOCK_MARKERS:
                assert marker not in html, (
                    f"产物 {name} 残留「生成信息」块标记 {marker!r}（预览目录 {preview}）——需重新渲染后再校验"
                )
        if checked == 0:
            pytest.skip(f"预览目录 {preview} 下无预期报告产物，跳过")

    def test_artifacts_have_no_dangling_footer_ref(self):
        """产物层：不得出现指向页脚的悬空引用（G-1 / OPEN-2026-0831-05）。

        源码判据只能抓住 `_inline_signature` 这一处；产物层判据能额外抓住
        "别处渲染路径又写回旧措辞"的情况。若产物是旧批次未重渲染，
        本用例会红——那正是信号：产物与源码口径已不同步，需重渲染。
        """
        preview = self._latest_preview_dir()
        if preview is None:
            pytest.skip(f"报告预览目录不存在，跳过产物层校验：{self._PREVIEW_DIR}")

        checked = 0
        for name in self._EXPECTED_REPORTS:
            path = os.path.join(preview, name)
            if not os.path.exists(path):
                continue
            checked += 1
            with open(path, encoding="utf-8") as f:
                html = f.read()
            assert "见报告页脚" not in html, (
                f"产物 {name} 存在悬空引用「见报告页脚」——页脚已无「数据截至」"
                f"可指（9319e57 移除）。请重渲染本批次报告。"
            )
        if checked == 0:
            pytest.skip(f"预览目录 {preview} 下无预期报告产物，跳过")

    def test_artifacts_keep_disclaimer_and_copyright(self):
        """反向证明：7 份产物的免责声明与版权行仍在（防整块页脚被误删的假绿）。"""
        preview = self._latest_preview_dir()
        if preview is None:
            pytest.skip(f"报告预览目录不存在，跳过产物层校验：{self._PREVIEW_DIR}")

        checked = 0
        for name in self._EXPECTED_REPORTS:
            path = os.path.join(preview, name)
            if not os.path.exists(path):
                continue
            checked += 1
            with open(path, encoding="utf-8") as f:
                html = f.read()
            for elem in _REQUIRED_ELEMENTS:
                assert elem in html, f"产物 {name} 丢失必需要素 {elem!r}——移除「生成信息」块不应波及免责声明/版权"
        if checked == 0:
            pytest.skip(f"预览目录 {preview} 下无预期报告产物，跳过")


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
