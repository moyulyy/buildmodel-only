"""离线命令解析器：未配置 LLM 或 LLM 不可用时，用规则解析常见中文/英文建模指令。

返回 (response_text, handled: bool)。执行的工具与 LLM 完全相同（app.agent.tools）。
"""
from __future__ import annotations

import re
from typing import Any

from ..core import molecules
from . import tools as T

HELP_TEXT = """离线命令模式支持以下常用指令（自然语言，参数可自由组合）：
• 查看/列出：`结构信息`、`列出原子`、`列出 1-10 号原子`、`列出 H 原子`、`列出固定原子`
• 文件：`打开 workspace/xxx.vasp`、`保存`、`保存到 test.vasp`、`撤销`、`重做`、`关闭当前页面`、`关闭页面 2,3`、`关闭其他页面`、`关闭全部页面`、`截取 3D 截图`
• 切晶面：`切 Cu(111) 面`、`切 (1 1 1) 面，厚度 8，真空 15，4x4 超胞，固定底部 2 层`、`切 (1 0 0) 面 厚度10 真空15 加帽 H`
  先看终端：`枚举 (1 1 1) 终端`
• 超胞与晶格：`扩胞 2x2x1`、`修改晶格 a=3.7`、`翻转真空层`、`居中 真空 15`、`标准取向`
• 吸附：`列出 fcc 位点`、`在 fcc 第 1 个位点加 CO，高度 1.8`、`ontop 位点吸附 H2O 高度 2.2`、`加 H 原子在 0,0,10`
• 分子：`生成分子 苯`、`生成 CO2 分子 真空 12`
• 原子编辑：`固定底部 2 层`、`固定 z<5`、`固定 1-5 号原子`、`取消固定全部`、`删除 3,5 号原子`、`删除 H 原子`、`把第 3 个原子改成 N`、`选择 z>10 的原子`、`清除选择`
• 变换：`沿 z 平移 2.0`、`平移 0,0,1.5`、`绕 z 轴旋转 30 度`、`旋转 90 度 绕 x 轴 中心 晶胞`
• 切分：`切分固定原子`、`按层切分 2 份`、`按片段切分`、`按元素切分`
• 水盒子：`构建水盒子 12x12x12 密度 1.0`、`水盒子 a=15 b=15 c=15 分子数 100`、`水盒子 密度1.0 分子数50 计算c`
• 异质结：`晶格匹配 <UP路径> <DN路径>`、`用第 1 个匹配构建异质结`、`异质结 <层1> <层2> 间距 2.5 真空 15 应变 average`、`异质结 翻转 30度`（twist 可选）
• NEB：`NEB 插点 <初态> <末态> 4 张`、`插点 4 idpp`、`写出 NEB 图像到 neb_out`
• 模型审查与分析：`模型审查`（检查成键方式、键长、吸附位点、原子间距/重叠、吸附约束、真空与固定原子）、`slab 指标`（面内 a/b、厚度、真空、底部间距、分层与吸附约束）、`成键分析`、`对称性`（空间群/点群）、`距离 1 2`、`键角 1 2 3`、`二面角 1 2 3 4`
• 结构整理：`折回晶胞`、`移除吸附物`
• 格式转换：`转换格式 <输入路径> <输出路径>`（支持 CIF / POSCAR / XSD / CAR / ARC / XYZ / PDB 互转，按扩展名判断目标格式）
• COD 检索：`COD 检索 TiO2`、`COD 检索 sg:225`、`COD 导入 1010942`
• 本地补充结构库：`本地结构检索 UiO-66`、`本地结构导入 crystal:MOFs/UiO/UiO-66.cif`
• 径向分布函数 RDF：`RDF`（分析当前活动文档）、`RDF <结构文件路径>`、`RDF rmax=10`（评估非晶/无序状态，支持立方/非立方周期晶胞，输出 CSV/PNG）
• CHGNet / 非晶：请通过顶部「智能体」自然语言对话调用 `chgnet_relax` / `chgnet_bulk` / `chgnet_single_point` / `plan_amorphous_protocol` / `build_amorphous_structure`
• 吸附构型构建 / 空间拓扑：请通过顶部「智能体」自然语言对话调用 `find_inequivalent_adsorption_sites` / `enumerate_adsorption_configurations` / `analyze_structure_topology` / `deduplicate_adsorption_configurations`（如“对 COOH 遍历不等效位点的单位点/多位点吸附构型并去重”）
没有匹配到的指令会显示本帮助。配置 LLM（右上角设置 → 模型服务）后可用任意自然语言对话。"""


def _run(controller, name: str, **args: Any) -> str:
    result = T.execute_tool(controller, name, args)
    prefix = "" if result.get("ok") else "❌ "
    return prefix + str(result.get("message") or "")


def _numbers(text: str) -> list[float]:
    return [float(v) for v in re.findall(r"[+-]?\d+(?:\.\d+)?", text)]


def _parse_hkl(text: str) -> str | None:
    """从文本中提取 Miller 指数：优先括号内 3 个整数，其次 '切 111 面' 等。"""
    for match in re.finditer(r"[\(（\[]\s*([+-]?\d[\d\s,，]*)[\)）\]]", text):
        nums = re.findall(r"[+-]?\d+", match.group(1))
        if len(nums) == 3:
            return " ".join(nums)
    match = re.search(r"(?:切|cleave|表面|晶面|millers?|hkl)\D{0,6}([0-3])\s*([0-3])\s*([0-3])(?![\d.])", text, re.I)
    if match:
        return " ".join(match.groups())
    match = re.search(r"([+-]?\d+)\s+([+-]?\d+)\s+([+-]?\d+)\s*(?:面|晶面|surface|slab)", text, re.I)
    if match and sum(abs(int(v)) for v in match.groups()) <= 13:
        return " ".join(match.groups())
    return None


def _extract_sources(controller, text: str) -> list[str]:
    """提取文本中提及的层/文件来源（带引号的名称、结构文件路径、已打开文档标题），按出现顺序。"""
    found: list[tuple[int, str]] = []
    # 引号
    for match in re.finditer(r"[「『\"“'‘]([^」』\"”'’]+)[」』\"”'’]", text):
        found.append((match.start(), match.group(1).strip()))
    # 结构文件路径
    pattern = r"([A-Za-z]:[\\/][^\s，,；;\"'“”]+|(?:[\w.\-]+[\\/])*[\w.\-]*(?:POSCAR|CONTCAR|[\w.\-]+\.(?:vasp|cif|poscar|contcar|xyz|xsf|xsd)))(?![\w])"
    for match in re.finditer(pattern, text, re.I):
        token = match.group(1).rstrip("。，,；;")
        if token and not any(token == item[1] for item in found):
            found.append((match.start(), token))
    # 已打开文档标题（若该标题已被某个更长的文件路径包含，则跳过，避免同一来源重复）
    for doc in controller.docs:
        for match in re.finditer(re.escape(doc.title), text):
            idx = match.start()
            end = idx + len(doc.title)
            covered = any(pos <= idx and end <= pos + len(item) for pos, item in found)
            if not covered and not any(doc.title == item[1] for item in found):
                found.append((idx, doc.title))
            break
    # 位置排序：同一位置时长 token 优先；过滤被更长 token 覆盖的子串
    found.sort(key=lambda item: (item[0], -len(item[1])))
    result: list[str] = []
    spans: list[tuple[int, int]] = []
    for pos, item in found:
        end = pos + len(item)
        if any(s <= pos and end <= e for s, e in spans):
            continue
        if item not in result:
            result.append(item)
            spans.append((pos, end))
    return result


def _find_species(text: str) -> str | None:
    cleaned = text
    aliases = sorted(molecules.MOLECULE_ALIASES.keys(), key=len, reverse=True)
    # 先找中文/英文别名（英文别名要求两侧不是字母）
    best: tuple[int, str] | None = None
    lowered = cleaned.lower()
    for alias in aliases:
        if re.fullmatch(r"[a-z0-9]+", alias):
            for match in re.finditer(rf"(?<![a-z0-9]){re.escape(alias)}(?![a-z0-9])", lowered):
                if best is None or match.start() < best[0]:
                    best = (match.start(), alias)
                break
        else:
            idx = cleaned.find(alias)
            if idx >= 0 and (best is None or idx < best[0]):
                best = (idx, alias)
    if best is not None:
        return molecules.MOLECULE_ALIASES[best[1]]
    # 元素符号（如 Pt、Au）或常见化学式
    for match in re.finditer(r"\b([A-Z][a-z]?)\b", cleaned):
        token = match.group(1)
        if token in ("NEB", "IDPP", "POSCAR", "CONTCAR", "CIF", "A", "B", "C", "H", "N", "O", "S", "F", "P", "I", "K", "V", "W", "U", "Y"):
            if token in ("A", "B", "C", "NEB", "IDPP", "POSCAR", "CONTCAR", "CIF", "V", "W", "U", "Y", "I", "K"):
                continue
            return token
        if re.fullmatch(r"[A-Z][a-z]?", token):
            return token
    return None


def _parse_bool_flag(args: dict, key: str) -> bool:
    return bool(args.get(key))


# --------------------------------------------------------------------------- #
# 各指令解析
# --------------------------------------------------------------------------- #
def _handle_cleave(controller, text: str) -> str | None:
    if "终端" in text and ("枚举" in text or "列出" in text or "查看" in text or "哪些" in text):
        hkl = _parse_hkl(text)
        if hkl:
            args: dict[str, Any] = {"hkl": hkl}
            m = re.search(r"(?:厚度|thickness)\s*[:=]?\s*([\d.]+)", text, re.I)
            if m:
                args["thickness"] = float(m.group(1))
            m = re.search(r"(?:真空|vacuum)\s*[:=]?\s*([\d.]+)", text, re.I)
            if m:
                args["vacuum"] = float(m.group(1))
            return _run(controller, "list_surface_terminations", **args)
    if not re.search(r"切|cleave|表面|slab", text, re.I):
        return None
    if re.search(r"切分|切片|切换|贴切|关切", text):
        return None
    hkl = _parse_hkl(text)
    if not hkl:
        return None
    args = {"hkl": hkl}
    m = re.search(r"(?:厚度|thickness)\s*[:=]?\s*([\d.]+)", text, re.I) or re.search(r"([\d.]+)\s*(?:Å|A|埃)(?![a-zA-Z])", text)
    if m:
        args["thickness"] = float(m.group(1))
    m = re.search(r"(?:真空(?:层)?|vacuum)\s*[:=]?\s*([\d.]+)", text, re.I)
    if m:
        args["vacuum"] = float(m.group(1))
    m = re.search(r"(?:top|Top|TOP)\s*[:=]?\s*([+-]?[\d.]+)", text)
    if m:
        args["top"] = float(m.group(1))
    m = re.search(r"(\d+)\s*[x×X*]\s*(\d+)\s*(?:的)?\s*(?:面内)?(?:超胞|supercell)", text, re.I) or re.search(r"(?:超胞|supercell)\s*[:=]?\s*(\d+)\s*[x×X*]\s*(\d+)", text, re.I)
    if m:
        args["supercell_u"], args["supercell_v"] = int(m.group(1)), int(m.group(2))
    m = re.search(r"固定(?:底部|底|下面)?\s*(\d+)\s*层", text)
    if m:
        args["fix_layers"] = int(m.group(1))
    m = re.search(r"加帽\s*[:=]?\s*([A-Z][a-z]?)", text) or re.search(r"用\s*([A-Z][a-z]?)\s*加帽", text)
    if m and m.group(1) not in ("No",):
        args["cap_element"] = m.group(1)
        if "顶" in text and "底" not in text:
            args["cap_faces"] = "top"
        elif "底" in text and "顶" not in text:
            args["cap_faces"] = "bottom"
    m = re.search(r"(?:第\s*)?(\d+)\s*个?终端", text)
    if m:
        args["termination_index"] = int(m.group(1))
    if re.search(r"列出所有终端|枚举所有终端|全部终端", text):
        args["termination_index"] = 1  # 至少按终端列表生成（默认第 1 个）
    return _run(controller, "cleave_surface", **args)


def _handle_supercell(controller, text: str) -> str | None:
    if not re.search(r"扩胞|超胞|supercell", text, re.I):
        return None
    if re.search(r"切|cleave|表面", text) and "扩胞" not in text:
        return None
    m = re.search(r"(\d+)\s*[x×X*]\s*(\d+)(?:\s*[x×X*]\s*(\d+))?", text)
    if not m:
        return None
    a, b = int(m.group(1)), int(m.group(2))
    c = int(m.group(3)) if m.group(3) else 1
    return _run(controller, "build_supercell", a=a, b=b, c=c)


def _selector_from_text(text: str) -> dict[str, Any] | None:
    """解析选择条件：元素、序号、层、z 范围。"""
    args: dict[str, Any] = {}
    m = re.search(r"(?:第\s*)?(\d+(?:\s*[-,，]\s*\d+)*)\s*(?:号|个)?\s*原子", text) or re.search(r"原子\s*(?:序号|编号)?\s*[:：]?\s*(\d+(?:[-,，]\d+)*)", text)
    if m:
        args["indices"] = m.group(1).replace("，", ",").replace(" ", "")
    m = re.search(r"(?:底部|下面|底)\s*(\d+)\s*层|(?:从下往上|底部)\s*(?:数)?\s*(\d+)\s*层", text)
    if m:
        args["layers_from_bottom"] = int(m.group(1) or m.group(2))
    m = re.search(r"(?:顶部|上面|顶)\s*(\d+)\s*层", text)
    if m:
        args["layers_from_top"] = int(m.group(1))
    m = re.search(r"z\s*(<=|≥|>=|>|<|≤)\s*([+-]?[\d.]+)", text)
    if m:
        op, value = m.group(1), float(m.group(2))
        if op in (">", ">=", "≥"):
            args["z_min"] = value
        else:
            args["z_max"] = value
    m = re.search(r"(?:元素)?\s*(?:为|是|=)?\s*([A-Z][a-z]?)\s*(?:元素|原子)", text)
    if m:
        symbol = m.group(1)
        if symbol in ("H", "O", "N", "C", "S", "F", "P", "Cl", "Br", "I", "B", "Si", "Cu", "Pt", "Au", "Pd", "Ag", "Ni", "Fe", "Co", "Ti", "Zn", "Al", "Mg", "Mo", "W", "Ru", "Rh", "Ir", "Sn", "Bi", "Sb", "Te", "Se", "Ga", "In", "Ge", "Mn", "Cr", "V", "Nb", "Ta", "Zr", "Hf", "Re", "Os", "Cd", "Hg", "Pb", "K", "Na", "Li", "Ca", "Sr", "Ba", "La", "Ce", "Y"):
            args["elements"] = symbol
    if "固定原子" in text or "被固定" in text:
        args["fixed"] = True
    if "自由原子" in text or "未固定" in text:
        args["fixed"] = False
    return args or None


def _handle_fix(controller, text: str) -> str | None:
    if "固定" not in text and "解固" not in text and "unfix" not in text.lower():
        return None
    if "取消固定" in text or "解除固定" in text or "取消所有固定" in text or "全部取消固定" in text:
        if "全部" in text or "所有" in text:
            return _run(controller, "unfix_atoms")
        selector = _selector_from_text(text.replace("取消固定", "").replace("解除固定", ""))
        if selector:
            args: dict[str, Any] = {}
            if "indices" in selector:
                args["indices"] = selector["indices"]
            if "elements" in selector:
                args["elements"] = selector["elements"]
            if "layers_from_bottom" in selector:
                args["layers"], args["side"] = selector["layers_from_bottom"], "bottom"
            if "layers_from_top" in selector:
                args["layers"], args["side"] = selector["layers_from_top"], "top"
            return _run(controller, "unfix_atoms", **args)
        return _run(controller, "unfix_atoms")
    if "超胞" in text or "层数" in text and "固定层" not in text and "固定底部" not in text and "固定顶部" not in text:
        pass
    m = re.search(r"固定(?:住)?(?:底部|底|下面|最下)\s*(?:的)?\s*(\d+)\s*(?:个)?(?:原子)?层", text)
    if m:
        return _run(controller, "fix_atoms", layers=int(m.group(1)), side="bottom")
    m = re.search(r"固定(?:住)?(?:顶部|顶|上面|最上)\s*(?:的)?\s*(\d+)\s*(?:个)?(?:原子)?层", text)
    if m:
        return _run(controller, "fix_atoms", layers=int(m.group(1)), side="top")
    if re.search(r"取消固定|解除固定|unfix", text, re.I):
        return _run(controller, "unfix_atoms")
    selector = _selector_from_text(text)
    if not selector:
        return None
    args = {}
    if "indices" in selector:
        args["indices"] = selector["indices"]
    if "elements" in selector:
        args["elements"] = selector["elements"]
    if "z_min" in selector:
        args["z_min"] = selector["z_min"]
    if "z_max" in selector:
        args["z_max"] = selector["z_max"]
    if "layers_from_bottom" in selector:
        args["layers"], args["side"] = selector["layers_from_bottom"], "bottom"
    if "layers_from_top" in selector:
        args["layers"], args["side"] = selector["layers_from_top"], "top"
    if not args:
        return None
    return _run(controller, "fix_atoms", **args)


def _handle_select(controller, text: str) -> str | None:
    if re.search(r"清除选择|取消选择|清除高亮|deselect", text, re.I):
        return _run(controller, "clear_selection")
    if not re.search(r"选中|选择|高亮", text):
        return None
    if re.search(r"切分|固定|删除", text):
        return None
    stripped = re.sub(r"^(请)?(帮我)?(选中|选择|高亮)", "", text.strip())
    selector = _selector_from_text(stripped)
    if not selector and re.search(r"全部|所有", text):
        return _run(controller, "select_atoms")
    if not selector:
        return None
    args: dict[str, Any] = dict(selector)
    if re.search(r"其余|其他|之外|以外", text):
        args["invert"] = True
    return _run(controller, "select_atoms", **args)


def _handle_delete_add_modify(controller, text: str) -> str | None:
    if re.search(r"删除|删掉|移除", text) and "原子" in text or re.search(r"删除\s*\d", text):
        if re.search(r"吸附|分子|水盒|文档|文件", text) and "原子" not in text:
            return None
        stripped = re.sub(r"^(请)?(帮我)?(删除|删掉|移除)(掉)?", "", text.strip())
        selector = _selector_from_text(stripped + " 原子" if "原子" not in stripped else stripped)
        args: dict[str, Any] = {}
        if selector:
            for key in ("indices", "elements", "z_min", "z_max", "layers_from_bottom", "layers_from_top", "fixed"):
                if key in selector:
                    args[key] = selector[key]
        if not args:
            nums = _numbers(stripped)
            if nums and all(v == int(v) and v >= 1 for v in nums):
                args["indices"] = ",".join(str(int(v)) for v in nums)
        if not args:
            return None
        if re.search(r"其余|其他|之外", text):
            args["invert"] = True
        return _run(controller, "delete_atoms", **args)
    if re.search(r"添加|加一个|加个|新增|插入", text) and "原子" in text and not re.search(r"吸附|加吸附", text):
        # 排除「在 fcc 位点加一个 CO 分子」这类吸附表达
        if re.search(r"位点|吸附|高度|分子", text):
            return None
        m = re.search(r"([A-Z][a-z]?)\s*(?:原子|atom)", text) or re.search(r"(?:添加|新增|插入|加一个|加个)\s*([A-Z][a-z]?)", text)
        nums = _numbers(text)
        if m and len(nums) >= 3 and m.group(1) not in ("NEB",):
            vec = [nums[-3], nums[-2], nums[-1]]
            frac = bool(re.search(r"分数|frac", text, re.I))
            return _run(controller, "add_atom", symbol=m.group(1), position=vec, frac=frac)
    if re.search(r"改成|改为|替换成|替换为|变成|modify|replace", text, re.I) and "原子" in text:
        m = re.search(r"([A-Z][a-z]?)\s*(?:原子)?\s*$", text.strip()) or re.search(r"(?:改成|改为|替换成|替换为|变成)\s*([A-Z][a-z]?)", text)
        if not m:
            return None
        new_element = m.group(1)
        selector = _selector_from_text(text)
        if not selector:
            return None
        args: dict[str, Any] = {"new_element": new_element}
        for key in ("indices", "elements", "z_min", "z_max", "layers_from_bottom", "layers_from_top", "fixed"):
            if key in selector:
                args[key] = selector[key]
        return _run(controller, "modify_atoms", **args)
    return None


def _handle_adsorb(controller, text: str) -> str | None:
    species = _find_species(text)
    if re.search(r"位点|吸附位", text) and not re.search(r"吸附\s*[A-Za-z\u4e00-\u9fff]|加吸附|吸附\w*(?:分子|原子|CO|H|O|OH|Pt)|在.*位点", text):
        kind = "all"
        for key, words in (("fcc", ["fcc"]), ("hcp", ["hcp"]), ("ontop", ["ontop", "顶位", "顶位点"]), ("bridge", ["bridge", "桥位"]), ("hollow4", ["hollow4", "四重", "四配位"]), ("hollow", ["hollow", "空位", "三重"])):
            if any(word in text.lower() for word in words):
                kind = key
                break
        return _run(controller, "find_adsorption_sites", kind=kind)
    if not re.search(r"吸附|adsorb|加\s*(?:个|一个)?\s*(?:CO|H2O|OH|O|H|N|CH|NH|Pt|Au|Pd)|放置", text, re.I):
        return None
    if "水盒" in text or "水分子" in text:
        return None
    # 「添加/加一个 X 原子在 (x,y,z)」属于原子插入，不是表面吸附
    if re.search(r"(添加|新增|插入|加一?个)\s*(?:[A-Z][a-z]?\s*)?原子", text) and not re.search(r"吸附|位点|高度", text):
        return None
    # 确定吸附物：优先在 "吸附/加/放置" 后面的名称
    m = re.search(r"(?:吸附|加吸附|加|放置|放)\s*(?:一个|个)?\s*([A-Za-z0-9\u4e00-\u9fff]+?)(?:\s*(?:在|于|到|高度|第|，|,|$))", text)
    candidate = m.group(1) if m else None
    chosen = None
    if candidate:
        if candidate in molecules.MOLECULE_ALIASES:
            chosen = molecules.MOLECULE_ALIASES[candidate]
        elif candidate in ("H", "O", "N", "C", "S", "F", "P", "Cl", "Br", "I", "B", "Si", "Cu", "Pt", "Au", "Pd", "Ag", "Ni", "Fe", "Co", "Ti", "Zn", "Al", "Mg", "Mo", "W", "Ru", "Rh", "Ir", "Sn", "Bi", "Sb", "Te", "Se", "Ga", "In", "Ge", "Mn", "Cr", "V", "Nb", "Ta", "Zr", "Hf", "Re", "Os", "Cd", "Hg", "Pb", "K", "Na", "Li", "Ca", "Sr", "Ba", "La", "Ce", "Y"):
            chosen = candidate
        else:
            # 可能是 "第 1 个位点" 被误捕获；尝试在全文找已知吸附物
            chosen = molecules.resolve_name(candidate) or species
    else:
        chosen = species
    if not chosen:
        return None
    site = "ontop"
    lowered = text.lower()
    for key, words in (("fcc", ["fcc"]), ("hcp", ["hcp"]), ("hollow4", ["hollow4", "四重空位", "四重"]), ("bridge", ["bridge", "桥位", "桥"]), ("hollow", ["hollow", "空位", "三重空位"]), ("ontop", ["ontop", "顶位"])):
        if any(word in lowered for word in words):
            site = key
            break
    args: dict[str, Any] = {"species": chosen, "site": site, "site_index": 1, "height": 2.0}
    m = re.search(r"第\s*(\d+)\s*个", text) or re.search(r"#\s*(\d+)", text)
    if m:
        args["site_index"] = int(m.group(1))
    m = re.search(r"(?:高度|height)\s*[:=]?\s*([\d.]+)", text, re.I) or re.search(r"([\d.]+)\s*(?:Å|A|埃)\s*(?:高|上方)", text)
    if m:
        args["height"] = float(m.group(1))
    m = re.search(r"锚定(?:原子|元素)?\s*[:=]?\s*([A-Z][a-z]?)", text)
    if m:
        args["anchor"] = m.group(1)
    m = re.search(r"(?:旋转|欧拉角|rotation)\s*[:=]?\s*([+-]?[\d.]+)(?:\s*[,，]\s*([+-]?[\d.]+))?(?:\s*[,，]\s*([+-]?[\d.]+))?", text)
    if m:
        args["rotation"] = [float(m.group(1)), float(m.group(2) or 0), float(m.group(3) or 0)]
    if "平躺" in text or "native" in text:
        args["orient"] = "native"
    return _run(controller, "add_adsorbate", **args)


def _handle_molecule(controller, text: str) -> str | None:
    if "分子" not in text and not re.search(r"生成\s*(?:苯|水|CO|H2|O2|N2|NH3|CH4)", text, re.I):
        return None
    if re.search(r"吸附|水盒|异质结|NEB|插点|删除|切分", text):
        return None
    if not re.search(r"生成|构建|创建|画|建|来一个|给我", text):
        return None
    m = re.search(r"(?:生成|构建|创建|画|建|来一个|给我)\s*(?:一个|个)?\s*(?:分子\s*)?[：:]?\s*([A-Za-z0-9\u4e00-\u9fff]+)", text)
    query = m.group(1) if m else None
    if query in ("分子", "molecule"):
        m2 = re.search(r"分子\s*[：:]?\s*([A-Za-z0-9\u4e00-\u9fff]+)", text)
        query = m2.group(1) if m2 else None
    if not query:
        return None
    # 去掉参数词
    for stop in ("分子", "真空", "优化"):
        if stop in query and len(query) > len(stop):
            query = query.split(stop)[0]
    args: dict[str, Any] = {"query": query}
    m = re.search(r"(?:真空|vacuum)\s*[:=]?\s*([\d.]+)", text, re.I)
    if m:
        args["vacuum"] = float(m.group(1))
    return _run(controller, "build_molecule", **args)


def _handle_water(controller, text: str) -> str | None:
    if not re.search(r"水盒|水盒子|水盒模型|water\s*box|显式水|溶剂盒|溶剂化", text, re.I):
        return None
    args: dict[str, Any] = {"mode": 1, "a": 20.0, "b": 20.0, "c": 20.0, "density": 1.0}
    m = re.search(r"(\d+(?:\.\d+)?)\s*[x×X*]\s*(\d+(?:\.\d+)?)\s*[x×X*]\s*(\d+(?:\.\d+)?)", text)
    if m:
        args["a"], args["b"], args["c"] = float(m.group(1)), float(m.group(2)), float(m.group(3))
    for key in ("a", "b", "c"):
        mm = re.search(rf"\b{key}\s*[:=]\s*([\d.]+)", text) or re.search(rf"{key}\s*([\d.]+)", text)
        if mm:
            args[key] = float(mm.group(1))
        mm = re.search(rf"([\d.]+)\s*{key}\b", text)
        if mm and not (key == "a" and re.search(r"a\s*[:=]", text)):
            # 仅当明确 "10a 20b 30c" 风格时采用
            pass
    m = re.search(r"(?:密度|density)\s*[:=]?\s*([\d.]+)", text, re.I)
    if m:
        args["density"] = float(m.group(1))
    m = re.search(r"(?:分子数|水分子数|n_water)\s*[:=]?\s*(\d+)", text) or re.search(r"(\d+)\s*个水(?:分子)?", text)
    if m:
        args["n_water"] = int(m.group(1))
    if re.search(r"计算\s*c|c\s*未知|求\s*c|反推\s*c", text, re.I) and m:
        args["mode"] = 3
    elif "分子数" in text or "水分子数" in text or (m and not re.search(r"密度", text)):
        args["mode"] = 2
    if "spc" in text.lower():
        args["model"] = "SPC"
    if args["mode"] == 2 and args.get("n_water") is None:
        return "❌ 模式 2 需要提供水分子数，例如：水盒子 12x12x12 分子数 50"
    if args["mode"] == 3 and args.get("n_water") is None:
        return "❌ 模式 3 需要提供水分子数，例如：水盒子 密度 1.0 分子数 50 计算c（可加 a= b= 边长）"
    return _run(controller, "build_water_box", **args)


def _handle_split(controller, text: str) -> str | None:
    if not re.search(r"切分|拆分|split", text, re.I):
        return None
    args: dict[str, Any] = {"mode": "fixed"}
    if re.search(r"片段|fragment|分子", text, re.I):
        args["mode"] = "fragments"
    elif re.search(r"元素|species", text, re.I):
        args["mode"] = "species"
    elif re.search(r"层|layer", text, re.I):
        args["mode"] = "layers"
        m = re.search(r"(\d+)\s*(?:份|部分|个部分|块)", text)
        if m:
            args["parts"] = int(m.group(1))
    m = re.search(r"选中|选择|指定", text)
    if m and args["mode"] == "fixed" and not re.search(r"固定|T/F|自由", text, re.I):
        args["mode"] = "indices"
    if re.search(r"保存|写出|导出|save", text, re.I):
        args["save"] = True
    selector = _selector_from_text(text)
    if args["mode"] == "indices" and selector and "indices" in selector:
        args["indices"] = selector["indices"]
    return _run(controller, "split_structure", **args)


def _handle_transform(controller, text: str) -> str | None:
    if re.search(r"翻转|flip", text, re.I) and re.search(r"真空|vacuum|方向|晶胞", text, re.I):
        axes = "".join(ch for ch in "abc" if re.search(rf"\b{ch}\b|{ch}轴|沿{ch}|\b{ch}方向", text))
        return _run(controller, "flip_vacuum", axes=axes or "c")
    if re.search(r"居中|center", text, re.I) and not re.search(r"旋转", text):
        m = re.search(r"真空(?:层)?\s*[:=]?\s*([\d.]+)", text)
        args = {"vacuum": float(m.group(1))} if m else {}
        return _run(controller, "center_slab", **args)
    if re.search(r"标准取向|重新取向|orient", text, re.I):
        return _run(controller, "orient_standard")
    if re.search(r"平移|移动|translate|shift", text, re.I):
        args: dict[str, Any] = {}
        m = re.search(r"([+-]?\d+(?:\.\d+)?)\s*[,，\s]\s*([+-]?\d+(?:\.\d+)?)\s*[,，\s]\s*([+-]?\d+(?:\.\d+)?)", text)
        if m and not re.search(r"沿\s*[xyzabc]\s*(?:轴|方向)", text):
            args["vector"] = [float(m.group(1)), float(m.group(2)), float(m.group(3))]
        else:
            m = re.search(r"(?:沿|向)?\s*([xyzabc])\s*(?:轴|方向)?\s*(?:平移|移动|移|shift)?\s*(?:距离)?\s*[:=]?\s*([+-]?[\d.]+)", text, re.I)
            if not m:
                return None
            # 避免把原子序号误识别为轴：要求 x/y/z/a/b/c 前后有界
            args["axis"], args["distance"] = m.group(1).lower(), float(m.group(2))
        if re.search(r"折回|wrap|取模", text, re.I):
            args["wrap"] = True
        selector = _selector_from_text(text)
        if selector and "indices" in selector:
            args["indices"] = selector["indices"]
        if "分数" in text or "frac" in text.lower():
            args["frac"] = True
        return _run(controller, "translate_structure", **args)
    if re.search(r"旋转|rotate", text, re.I):
        m = re.search(r"([+-]?[\d.]+)\s*(?:度|°|deg)", text)
        if not m:
            return None
        angle = float(m.group(1))
        axis = "z"
        m = re.search(r"绕\s*(?:the\s*)?([xyzabc]|[+-]?[\d.]+\s+[+-]?[\d.]+\s+[+-]?[\d.]+)\s*(?:轴|axis)", text, re.I)
        if m:
            axis = m.group(1).strip()
        args: dict[str, Any] = {"angle": angle, "axis": axis}
        if re.search(r"晶胞中心|cell|中心|质心", text):
            args["center"] = "cell" if re.search(r"晶胞|cell", text, re.I) else "centroid"
        selector = _selector_from_text(text)
        if selector and "indices" in selector:
            args["indices"] = selector["indices"]
        elif re.search(r"只旋转|仅旋转", text) and selector:
            pass
        return _run(controller, "rotate_structure", **args)
    return None


def _handle_lattice(controller, text: str) -> str | None:
    if re.search(r"修改晶格|晶格参数|lattice\s*param", text, re.I):
        args: dict[str, Any] = {}
        for key, pattern in (("a", r"a\s*[:=]\s*([\d.]+)|a\s+([\d.]+)"), ("b", r"b\s*[:=]\s*([\d.]+)|b\s+([\d.]+)"), ("c", r"c\s*[:=]\s*([\d.]+)|c\s+([\d.]+)"),
                             ("alpha", r"alpha\s*[:=]?\s*([\d.]+)|α\s*[:=]?\s*([\d.]+)|阿尔法\s*[:=]?\s*([\d.]+)"), ("beta", r"beta\s*[:=]?\s*([\d.]+)|β\s*[:=]?\s*([\d.]+)"), ("gamma", r"gamma\s*[:=]?\s*([\d.]+)|γ\s*[:=]?\s*([\d.]+)")):
            m = re.search(pattern, text, re.I)
            if m:
                value = next((g for g in m.groups() if g is not None), None)
                if value is not None:
                    args[key] = float(value)
        if not args:
            return None
        if re.search(r"笛卡尔|位置不变|keep_fracs\s*=\s*false", text, re.I):
            args["keep_fracs"] = False
        return _run(controller, "modify_lattice", **args)
    if re.search(r"约化胞|Niggli|suggest", text, re.I):
        return _run(controller, "suggest_reduced_matrix")
    if re.search(r"重定义晶格|redefine\s*lattice|变换晶格", text, re.I):
        nums = _numbers(text)
        if len(nums) >= 9:
            matrix = [nums[i * 3:(i + 1) * 3] for i in range(3)]
            return _run(controller, "redefine_lattice", matrix=matrix, reorient=not bool(re.search(r"不重新取向|不取向", text)))
    return None


def _handle_hetero(controller, text: str) -> str | None:
    if re.search(r"匹配|match", text, re.I) and re.search(r"晶格|异质|layer|up|dn|旋转", text, re.I):
        if re.search(r"构建|生成|创建", text):
            m = re.search(r"第\s*(\d+)\s*(?:个|条)", text) or re.search(r"match[_ ]?index\s*[:=]?\s*(\d+)", text, re.I)
            args: dict[str, Any] = {"match_index": int(m.group(1)) if m else 1}
            m = re.search(r"应变\s*[:=]?\s*(average|substrate|overlayer|平均|基底|覆盖层)", text, re.I)
            if m:
                args["strain"] = {"平均": "average", "基底": "substrate", "覆盖层": "overlayer"}.get(m.group(1), m.group(1).lower())
            for key in ("gap", "vacuum"):
                mm = re.search(rf"(?:{'间距' if key == 'gap' else '真空(?:层)?'}|{key})\s*[:=]?\s*([\d.]+)", text, re.I)
                if mm:
                    args[key] = float(mm.group(1))
            return _run(controller, "build_hetero_from_match", **args)
        sources = _extract_sources(controller, text)
        if len(sources) >= 2:
            args = {"up": sources[0], "dn": sources[1]}
        elif len(controller.docs) >= 2 and not sources:
            args = {"up": controller.docs[-2].title, "dn": controller.docs[-1].title}
        else:
            return "❌ 晶格匹配需要 UP 与 DN 两个来源，例如：晶格匹配 UP.vasp DN.vasp（或用引号指定已打开的文档标题）"
        for key, words in (("k", r"\bk\s*[:=]?\s*(\d+)"), ("max_length", r"(?:最大长度|max_length|长度上限)\s*[:=]?\s*([\d.]+)"),
                           ("length_tol", r"(?:失配率|长度失配|length_tol|tol)\s*[:=]?\s*([\d.]+)"), ("angle_tol", r"(?:角度失配|angle_tol)\s*[:=]?\s*([\d.]+)")):
            mm = re.search(words, text, re.I)
            if mm:
                args[key] = float(mm.group(1))
        return _run(controller, "lattice_match", **args)
    if not re.search(r"异质结|hetero|堆叠|layer", text, re.I):
        return None
    if "水" in text:
        return None
    sources = _extract_sources(controller, text)
    args: dict[str, Any] = {}
    if sources:
        args["layers"] = sources
    elif len(controller.docs) < 2:
        return "❌ 构建异质结需要至少 2 个 slab 来源，例如：异质结 layer1.vasp layer2.vasp 间距 2.5 真空 15"
    m = re.search(r"(?:层间距|间距|gap)\s*[:=]?\s*([\d.]+)", text, re.I)
    if m:
        args["gap"] = float(m.group(1))
    m = re.search(r"(?:真空(?:层)?|vacuum)\s*[:=]?\s*([\d.]+)", text, re.I)
    if m:
        args["vacuum"] = float(m.group(1))
    m = re.search(r"(?:应变|strain)\s*[:=]?\s*(average|substrate|overlayer|none|平均|基底|覆盖层)", text, re.I)
    if m:
        args["strain"] = {"平均": "average", "基底": "substrate", "覆盖层": "overlayer"}.get(m.group(1), m.group(1).lower())
    m = re.search(r"固定(?:底层|底部)?\s*(\d+)\s*层", text)
    if m:
        args["fix_bottom_layers"] = int(m.group(1))
    m = re.search(r"(?:扭转|旋转|twist)\s*([+-]?[\d.]+)\s*(?:度|°|deg)?", text)
    if m:
        args["twists"] = [0.0, float(m.group(1))]
    return _run(controller, "hetero_stack", **args)


def _handle_neb(controller, text: str) -> str | None:
    if re.search(r"写出.*(?:图像|插点|帧)|write_neb", text, re.I):
        m = re.search(r"(?:到|至|目录|out_dir)\s*[:=]?\s*([\w./\\-]+)", text)
        return _run(controller, "write_neb_images", out_dir=m.group(1) if m else "NEB_images")
    if not re.search(r"\bNEB\b|插点|过渡态|interpolat", text, re.I):
        return None
    args: dict[str, Any] = {"nimages": 4, "method": "linear" if re.search(r"线性|linear", text, re.I) else "idpp"}
    m = re.search(r"(\d+)\s*(?:张|个|帧|中间态?|images?)", text, re.I)
    if m:
        args["nimages"] = int(m.group(1))
    sources = _extract_sources(controller, text)
    if len(sources) >= 2:
        args["initial"], args["final"] = sources[0], sources[1]
    if re.search(r"写出|输出|保存到|write", text, re.I):
        args["write_dir"] = "auto"
    return _run(controller, "neb_interpolate", **args)


def interpret(controller, text: str) -> str:
    """解析并执行一条离线指令；返回给用户看的文本。"""
    raw = (text or "").strip()
    if not raw:
        return "请输入建模指令，例如：切 Cu(111) 面"
    query = raw.replace("。", " ").strip()
    lowered = query.lower()
    if lowered in ("help", "帮助", "?", "？", "示例", "能做什么", "怎么用", "使用说明"):
        return HELP_TEXT
    if re.search(r"^(结构信息|查看结构|当前结构|信息|info|状态)$", lowered) or re.search(r"当前.*结构.*(信息|情况|摘要)", query):
        return _run(controller, "get_structure_info")
    if re.search(r"文档列表|打开的文档|列出文档|哪些文档", query):
        return _run(controller, "list_docs")
    if re.search(r"^(撤销|undo)", lowered):
        return _run(controller, "undo")
    if re.search(r"^(重做|redo)", lowered):
        return _run(controller, "redo")
    if re.search(r"^(保存|save)", lowered):
        m = re.search(r"(?:到|为|as|path)\s*[:=]?\s*(.+)$", query)
        path = m.group(1).strip().strip("\"'“”") if m else None
        return _run(controller, "save_structure", path=path)
    if re.search(r"^(打开|open|加载|load)\s+", lowered):
        m = re.search(r"^(?:打开|open|加载|load)\s+(.+)$", raw, re.I)
        path = m.group(1).strip().strip("\"'“”") if m else ""
        if path:
            return _run(controller, "open_structure", path=path)
    if re.search(r"模型审查|审查模型|检查模型|合理性检查|^(审查|audit)\b", lowered):
        return _run(controller, "audit_model")
    if re.search(r"slab\s*指标|吸附约束|检查吸附|slab\s*检查|几何指标|inspect_slab", query, re.I):
        return _run(controller, "inspect_slab")
    if re.search(r"成键分析|分析成键|键长统计|配位数|analyze_bonds|bond", query, re.I):
        return _run(controller, "analyze_bonds")
    if re.search(r"对称性|空间群|点群|symmetry|spglib", query, re.I):
        return _run(controller, "analyze_symmetry")
    m_geom = re.search(r"(距离|键角|二面角|distance|angle|dihedral)\s*[:：]?\s*([\d,，\s\-]+)", query, re.I)
    if m_geom:
        kind = m_geom.group(1).lower()
        nums = [int(x) for x in re.findall(r"\d+", m_geom.group(2))]
        mode = {"距离": "distance", "distance": "distance", "键角": "angle", "angle": "angle", "二面角": "dihedral", "dihedral": "dihedral"}.get(kind, "auto")
        need = {"distance": 2, "angle": 3, "dihedral": 4}.get(mode, len(nums))
        if len(nums) >= need:
            return _run(controller, "measure_geometry", indices=nums[:need], mode=mode)
    if re.search(r"折回晶胞|折回|wrap_atoms|全部折回", query, re.I):
        return _run(controller, "wrap_atoms")
    if re.search(r"移除吸附物|去除吸附物|删除吸附物|strip_adsorbates", query, re.I):
        return _run(controller, "strip_adsorbates")
    m_conv = re.search(r"^(?:转换格式|格式转换|convert)\s+(.+)$", raw, re.I)
    if m_conv:
        tokens = re.findall(r'"[^"]+"|\'[^\']+\'|\S+', m_conv.group(1).strip())
        tokens = [t.strip('"\'') for t in tokens if t.strip('"\'')]
        if len(tokens) >= 2:
            return _run(controller, "convert_structure", input=tokens[0], output=tokens[1])
        if len(tokens) == 1:
            return _run(controller, "convert_structure", input=tokens[0])
        return "用法：转换格式 <输入结构路径> <输出路径>（例如：转换格式 cod_cif/1010942.cif converted/TiO2.xsd）"
    m_cod_search = re.search(r"^(?:COD\s*检索|cod\s*search|检索\s*COD)\s*[:：]?\s*(.+)$", raw, re.I)
    if m_cod_search:
        return _run(controller, "cod_search", query=m_cod_search.group(1).strip())
    m_cod_import = re.search(r"^(?:COD\s*导入|cod\s*import|导入\s*COD)\s*[:：]?\s*(\d+)$", raw, re.I)
    if m_cod_import:
        return _run(controller, "cod_import_cif", cod_id=m_cod_import.group(1))
    m_local_search = re.search(r"^(?:本地结构检索|本地结构库检索|local\s*search)\s*[:：]?\s*(.+)$", raw, re.I)
    if m_local_search:
        return _run(controller, "local_structure_search", query=m_local_search.group(1).strip())
    m_local_import = re.search(r"^(?:本地结构导入|local\s*import)\s*[:：]?\s*(.+)$", raw, re.I)
    if m_local_import:
        return _run(controller, "local_structure_import", id=m_local_import.group(1).strip())
    if re.search(r"(^|\s)(rdf|径向分布函数|径向分布)(\s|$)", query, re.I):
        m_rdf = re.search(r"^(?:RDF|计算\s*RDF|径向分布函数?)\s*[:：]?\s*(.*)$", query, re.I)
        rest = (m_rdf.group(1).strip() if m_rdf else "")
        args_rdf: dict[str, Any] = {}
        if rest:
            m_rmax = re.search(r"rmax\s*=\s*([0-9.]+)", rest, re.I)
            if m_rmax:
                args_rdf["rmax"] = float(m_rmax.group(1))
            rest_wo = re.sub(r"rmax\s*=\s*[0-9.]+", "", rest, flags=re.I).strip()
            m_dr = re.search(r"dr\s*=\s*([0-9.]+)", rest_wo, re.I)
            if m_dr:
                args_rdf["dr"] = float(m_dr.group(1))
                rest_wo = re.sub(r"dr\s*=\s*[0-9.]+", "", rest_wo, flags=re.I).strip()
            if rest_wo:
                args_rdf["input"] = rest_wo.strip('"\'')
        return _run(controller, "calculate_rdf", **args_rdf)
    if re.search(r"截图|截屏|screenshot", query, re.I) and re.search(r"3d|视图|结构|截|view", query, re.I):
        m = re.search(r"(?:到|保存到|为|as)\s+([^\s]+\.png)", raw, re.I)
        return _run(controller, "capture_viewer_screenshot", path=(m.group(1) if m else None))
    if re.search(r"关闭|close", lowered):
        if re.search(r"关闭(?:全部|所有)|close\s+all", query, re.I):
            return _run(controller, "close_document", close_all=True)
        if re.search(r"关闭(?:其他|其它)|close\s+others?", query, re.I):
            return _run(controller, "close_document", keep_current=True)
        nums = re.findall(r"\d+", query)
        if nums and re.search(r"页面|标签|文档|tab|doc", query, re.I):
            return _run(controller, "close_document", indices=[int(x) for x in nums])
        if re.search(r"关闭(?:当前)?(?:页面|标签|文档)|close\s+(?:current|tab|doc)", query, re.I):
            return _run(controller, "close_document", close_current=True)
    if re.search(r"列出.*原子|原子列表|查看.*原子|list.*atoms", query, re.I):
        args: dict[str, Any] = {}
        selector = _selector_from_text(query)
        if selector:
            for key in ("indices", "elements", "z_min", "z_max", "layers_from_bottom", "layers_from_top", "fixed"):
                if key in selector:
                    args[key] = selector[key]
        return _run(controller, "list_atoms", **args)

    # 以下指令按优先级依次尝试；每个处理器在“不是我的指令”时返回 None
    for handler in (
        _handle_water, _handle_neb, _handle_hetero, _handle_lattice, _handle_split, _handle_transform,
        _handle_molecule, _handle_adsorb, _handle_cleave, _handle_supercell, _handle_fix, _handle_select,
        _handle_delete_add_modify,
    ):
        try:
            response = handler(controller, query)
        except Exception as exc:  # noqa: BLE001
            return f"❌ 执行失败：{type(exc).__name__}: {exc}"
        if response is not None:
            return response
    return "没有识别这条离线指令。\n\n" + HELP_TEXT
