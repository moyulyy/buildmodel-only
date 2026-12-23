"""流程图执行进度跟踪（纯 Python，无 Qt 依赖）。

悬浮「当前进度追踪」把实际建模 / 审查 / 路径工具调用映射到最新流程图的步骤上，维护每个步骤的
pending / running / done / failed / skipped 状态，并给出：
- 已完成 / 进行中 / 待执行 / 失败 / 已跳过 计数与百分比；
- 当前进行中的步骤（current）；
- 下一步待执行步骤（next）；
- 带最新状态的流程图 payload（snapshot["payload"]，可直接交给流程图卡片/查看器渲染）。

匹配规则（按优先级）：
1. 步骤 title/detail/result 中出现工具名（如 `cleave_surface`、`audit_model`、`save_structure`）→ 强匹配；
2. 步骤文本命中该工具类别的关键词（如建模/切面/吸附、保存、审查、路径/目录…）；
3. 步骤的 agent/lane 命中该类别的角色提示（如 建模工具、模型审查、路径工具、MP-CIF…）。

支持多工具步骤（步骤 detail 列出 1–2 个精确工具名时，需全部调用成功才标记完成）；
也支持从会话事件重放（加载历史会话时自动恢复进度）。
"""
from __future__ import annotations

import copy
import re
from typing import Any

STATUSES = ("pending", "running", "done", "failed", "skipped")

# 工具 -> 类别（None 表示默认仅按工具名精确匹配；"ignore" 表示完全不参与进度）
TOOL_CATEGORY: dict[str, str | None] = {
    "mp_library_info": "cif", "mp_search": "cif", "mp_import_cif": "cif",
    "cod_search": "cif", "cod_import_cif": "cif",
    "local_structure_library_info": None, "local_structure_search": "cif", "local_structure_import": "cif",
    "convert_structure": "convert",
    "chgnet_relax": "chgnet_relax", "chgnet_bulk": "chgnet_bulk", "chgnet_single_point": "chgnet_single_point",
    "plan_amorphous_protocol": None, "build_amorphous_structure": "amorphous",
    "calculate_rdf": "rdf",
    "get_directory_tree": "path", "create_directory": "path", "create_directories": "path",
    "build_calculation_paths": "path", "check_path_exists": "path",
    "save_structure": "save",
    "cleave_surface": "modeling", "list_surface_terminations": "modeling", "build_supercell": "modeling",
    "modify_lattice": "modeling", "redefine_lattice": "modeling", "flip_vacuum": "modeling",
    "center_slab": "modeling", "orient_standard": "modeling", "find_adsorption_sites": "modeling",
    "find_inequivalent_adsorption_sites": "adsorbate", "enumerate_adsorption_configurations": "adsorbate",
    "analyze_structure_topology": "topology", "deduplicate_adsorption_configurations": "topology",
    "add_adsorbate": "modeling", "add_atom": "modeling", "delete_atoms": "modeling",
    "modify_atoms": "modeling", "fix_atoms": "modeling", "unfix_atoms": "modeling",
    "build_molecule": "modeling", "hetero_stack": "modeling", "lattice_match": "modeling",
    "build_hetero_from_match": "modeling", "neb_interpolate": "modeling", "write_neb_images": "modeling",
    "build_water_box": "modeling", "translate_structure": "modeling", "rotate_structure": "modeling",
    "split_structure": "modeling", "wrap_atoms": "modeling", "strip_adsorbates": "modeling",
    "undo": "modeling", "redo": "modeling",
    "audit_model": "audit", "inspect_slab": None,
    "analyze_bonds": None, "analyze_symmetry": None, "measure_geometry": None, "compare_structures": None,
    "open_structure": "open",
    "capture_viewer_screenshot": "screenshot",
    "close_document": "ignore", "list_docs": "ignore", "list_atoms": "ignore",
    "get_structure_info": "ignore", "list_molecules": "ignore", "select_atoms": "ignore",
    "clear_selection": "ignore", "present_workflow": "ignore", "ask_user": "ignore",
}

CATEGORY_KEYWORDS: dict[str, tuple[str, ...]] = {
    "cif": ("mp-cif", "mp_search", "mp_import", "mp_import_cif", "cod", "cod_search", "cod_import", "本地", "补充", "local_structure", "晶体库", "体相", "bulk", "cif"),
    "convert": ("转换", "格式", "convert_structure", "xsd", "car", "xyz", "互转"),
    "chgnet_relax": ("弛豫", "优化", "relax", "chgnet_relax", "结构优化", "固定晶胞"),
    "chgnet_bulk": ("变胞", "bulk", "体相优化", "chgnet_bulk"),
    "chgnet_single_point": ("单点", "single_point", "singlepoint", "单点能", "chgnet_single_point"),
    "amorphous": ("非晶", "amorphous", "熔融", "淬火", "aimd", "五段", "非晶构建"),
    "rdf": ("rdf", "径向分布", "g(r)", "配位数", "非晶评估", "非晶状态"),
    "adsorbate": (
        "吸附构型", "不等效位点", "不等效吸附", "多位点", "单位点", "双齿", "构型遍历", "吸附模型",
        "enumerate_adsorption", "find_inequivalent", "吸附位点", "吸附构型构建",
    ),
    "topology": (
        "拓扑", "空间结构拓扑", "键长", "键角", "成键校验", "analyze_structure_topology",
        "去重", "近似重复", "deduplicate", "构型去重",
    ),
    "path": ("路径", "目录", "create_directory", "create_directories", "build_calculation_paths", "task-files", "文件夹"),
    "save": ("保存", "save_structure", "写入", "导出", "poscar"),
    "modeling": (
        "建模", "切面", "cleave", "slab", "吸附", "add_adsorbate", "supercell", "扩胞", "固定", "fix_atoms",
        "分子", "molecule", "气相", "水盒子", "water", "hetero", "异质结", "插点", "位点", "修饰", "调整",
        "构建", "rotate_structure", "translate_structure", "delete_atoms", "build_molecule", "lattice_match",
        "wrap_atoms", "strip_adsorbates", "折回", "移除吸附",
    ),
    "audit": ("审查", "audit_model", "合理性"),
    "open": ("open_structure", "复审", "打开"),
    "screenshot": ("截图", "screenshot"),
}

TOOL_SPECIFIC_KEYWORDS: dict[str, tuple[str, ...]] = {
    "mp_search": ("mp_search", "检索", "mp-cif", "体相", "cu 体相", "pt 体相"),
    "mp_import_cif": ("mp_import", "导入", "体相", "mp-cif", "晶体"),
    "mp_library_info": ("晶体库", "mp-cif", "体相"),
    "cod_search": ("cod", "检索", "晶体", "体相", "cif"),
    "cod_import_cif": ("cod", "导入", "下载", "cif"),
    "local_structure_search": ("本地", "补充", "检索", "结构库", "cof", "mof"),
    "local_structure_import": ("本地", "补充", "导入", "cof", "mof"),
    "convert_structure": ("转换", "格式", "convert", "xsd", "car", "xyz"),
    "chgnet_relax": ("弛豫", "relax", "优化", "结构弛豫"),
    "chgnet_bulk": ("变胞", "bulk", "体相优化", "优化"),
    "chgnet_single_point": ("单点", "single_point", "singlepoint", "能量"),
    "build_amorphous_structure": ("非晶", "amorphous", "熔融", "淬火", "aimd", "构建非晶"),
    "calculate_rdf": ("rdf", "径向分布", "g(r)", "配位数", "非晶评估", "非晶状态"),
    "find_inequivalent_adsorption_sites": ("不等效", "位点", "find_inequivalent", "吸附位点", "对称性"),
    "enumerate_adsorption_configurations": ("吸附构型", "遍历", "构型", "单/多位点", "enumerate_adsorption", "吸附模型"),
    "analyze_structure_topology": ("拓扑", "空间结构", "键长", "键角", "成键", "analyze_structure_topology", "校验"),
    "deduplicate_adsorption_configurations": ("去重", "近似重复", "归并", "deduplicate", "构型库", "候选"),
    "get_directory_tree": ("目录", "环境", "路径", "get_directory_tree"),
    "create_directory": ("目录", "路径", "create_directory", "文件夹", "mkdir"),
    "create_directories": ("目录", "路径", "批量", "create_directories", "文件夹"),
    "build_calculation_paths": ("目录", "路径", "计算路径", "build_calculation_paths", "task-files", "核验"),
    "check_path_exists": ("目录", "路径", "核验", "check_path_exists"),
    "save_structure": ("保存", "save_structure", "poscar"),
    "cleave_surface": ("切", "cleave", "slab"),
    "list_surface_terminations": ("终端", "termination", "terminal"),
    "build_supercell": ("超胞", "supercell", "扩胞"),
    "modify_lattice": ("晶格", "lattice", "真空", "c 轴", "修改"),
    "redefine_lattice": ("晶格", "重定义", "redefine"),
    "center_slab": ("居中", "center_slab", "真空"),
    "flip_vacuum": ("真空", "翻转", "flip"),
    "orient_standard": ("取向", "orient"),
    "find_adsorption_sites": ("位点", "find_adsorption", "吸附位点"),
    "add_adsorbate": ("吸附", "add_adsorbate", "adsorb", "中间体", "*co", "*cooh", "*cho", "加 "),
    "fix_atoms": ("固定", "自由化", "fix_atoms", "fix"),
    "unfix_atoms": ("固定", "自由化", "unfix"),
    "build_molecule": ("分子", "molecule", "气相"),
    "build_water_box": ("水盒子", "water"),
    "hetero_stack": ("异质结", "hetero", "堆叠"),
    "lattice_match": ("晶格匹配", "lattice_match", "匹配"),
    "build_hetero_from_match": ("异质结", "匹配", "hetero"),
    "wrap_atoms": ("折回", "wrap_atoms", "晶胞内"),
    "strip_adsorbates": ("移除吸附", "strip_adsorbates"),
    "audit_model": ("审查", "audit_model", "合理性"),
    "open_structure": ("open_structure", "复审", "打开"),
    "capture_viewer_screenshot": ("截图", "screenshot"),
}

CATEGORY_AGENT_HINTS: dict[str, tuple[str, ...]] = {
    "cif": ("mp-cif", "mp_cif", "materials", "cod", "本地", "补充"),
    "convert": ("转换", "格式", "建模"),
    "chgnet_relax": ("chgnet", "弛豫", "优化", "计算"),
    "chgnet_bulk": ("chgnet", "变胞", "优化", "计算"),
    "chgnet_single_point": ("chgnet", "单点", "计算"),
    "amorphous": ("非晶", "amorphous", "aimd", "计算"),
    "rdf": ("非晶", "amorphous", "rdf", "分析", "模型审查"),
    "adsorbate": ("吸附", "adsorbate", "建模", "表面建模", "主控"),
    "topology": ("审查", "拓扑", "模型审查", "吸附", "分析", "主控", "建模"),
    "path": ("路径", "path"),
    "save": ("路径", "path", "保存"),
    "modeling": ("建模", "表面建模", "建模工具"),
    "audit": ("审查", "模型审查"),
}

_READONLY_REQUIRED_EXCLUDE = {
    "list_atoms", "get_structure_info", "list_docs", "list_molecules", "close_document",
    "capture_viewer_screenshot", "present_workflow", "select_atoms", "clear_selection",
    "get_directory_tree", "check_path_exists", "mp_library_info",
    "inspect_slab", "analyze_bonds", "analyze_symmetry", "measure_geometry", "compare_structures",
    "cod_search", "local_structure_library_info", "local_structure_search", "plan_amorphous_protocol",
    "find_inequivalent_adsorption_sites", "analyze_structure_topology", "deduplicate_adsorption_configurations",
    "list_adsorption_candidates", "ask_user",
}


def tool_category(tool: str) -> str | None:
    name = str(tool or "").strip()
    if name in TOOL_CATEGORY:
        return TOOL_CATEGORY[name]
    return None


def _normalize_status(value: Any, default: str = "pending") -> str:
    s = str(value or "").strip().lower()
    return s if s in STATUSES else default


def _all_tool_names() -> set[str]:
    names = set(TOOL_CATEGORY)
    try:
        from . import tools as tools_mod  # noqa: PLC0415

        names.update(tools_mod.TOOLS.keys())
    except Exception:
        pass
    return {n for n in names if n and len(n) >= 4}


def extract_required_tools(step: dict[str, Any], all_tools: set[str] | None = None) -> list[str]:
    """提取步骤文本中明确写出的工具名（用于多工具步骤的完成判定）。"""
    text = " ".join(
        str(step.get(k) or "") for k in ("title", "detail", "result")
    ).lower()
    names = all_tools if all_tools is not None else _all_tool_names()
    found: list[str] = []
    for name in sorted(names):
        if name in _READONLY_REQUIRED_EXCLUDE:
            continue
        if name in ("present_workflow",):
            continue
        if re.search(rf"(?<![a-z0-9_]){re.escape(name)}(?![a-z0-9_])", text):
            found.append(name)
    return found


class WorkflowProgressTracker:
    """维护最新流程图各步骤的运行状态，随工具调用实时推进。"""

    def __init__(self, payload: dict[str, Any] | None = None) -> None:
        self.payload: dict[str, Any] = {}
        self.steps: list[dict[str, Any]] = []
        self.calls: list[dict[str, Any]] = []
        self.cursor: int = 0
        self.active_index: int | None = None
        self.active_tool: str | None = None  # 当前激活步骤对应的工具调用（防止未 start 的失败工具误伤 running 步骤）
        self._all_tools: set[str] | None = None
        if isinstance(payload, dict) and payload.get("steps"):
            self.set_workflow(payload, preserve_runtime=False)

    # ------------------------------------------------------------------ 基础
    def has_workflow(self) -> bool:
        return bool(self.steps)

    def _tools_set(self) -> set[str]:
        if self._all_tools is None:
            self._all_tools = _all_tool_names()
        return self._all_tools

    def _id_to_index(self) -> dict[str, int]:
        return {str(s.get("id") or f"s{i}"): i for i, s in enumerate(self.steps)}

    def _step_text(self, step: dict[str, Any]) -> str:
        return " ".join(str(step.get(k) or "") for k in ("title", "detail", "result", "type")).lower()

    def _agent_text(self, step: dict[str, Any]) -> str:
        return f"{step.get('agent') or ''} {step.get('lane') or ''}".lower()

    def _required_tools(self, idx: int) -> list[str]:
        if not (0 <= idx < len(self.steps)):
            return []
        found = extract_required_tools(self.steps[idx], self._tools_set())
        # 只对 1–2 个明确工具名的步骤要求全部完成；多工具综合步骤在首个成功调用后完成
        return found if 1 <= len(found) <= 2 else []

    def set_workflow(self, payload: dict[str, Any] | None, *, preserve_runtime: bool = True) -> None:
        """设置/更新流程图；preserve_runtime=True 时保留相同 id+标题步骤的已有运行状态。"""
        if not isinstance(payload, dict) or not isinstance(payload.get("steps"), list) or not payload.get("steps"):
            self.clear()
            return
        old_by_id: dict[str, dict[str, Any]] = {}
        if preserve_runtime and self.steps:
            for i, s in enumerate(self.steps):
                old_by_id[str(s.get("id") or f"s{i}")] = {
                    "title": str(s.get("title") or ""), "status": str(s.get("status") or "pending"),
                    "calls": self.calls[i] if i < len(self.calls) else {"called": set(), "ok": set(), "failed": set()},
                }
        new_payload = copy.deepcopy(payload)
        new_steps: list[dict[str, Any]] = []
        new_calls: list[dict[str, Any]] = []
        for i, raw in enumerate(new_payload.get("steps") or []):
            if not isinstance(raw, dict):
                continue
            step = copy.deepcopy(raw)
            sid = str(step.get("id") or f"s{i}")
            step["id"] = sid
            status = _normalize_status(step.get("status"))
            old = old_by_id.get(sid) if preserve_runtime else None
            if old is not None and old["title"] == str(step.get("title") or "") and status == "pending":
                status = _normalize_status(old["status"])
                calls = {
                    "called": set(old["calls"].get("called") or set()),
                    "ok": set(old["calls"].get("ok") or set()),
                    "failed": set(old["calls"].get("failed") or set()),
                }
            else:
                calls = {"called": set(), "ok": set(), "failed": set()}
            step["status"] = status
            new_steps.append(step)
            new_calls.append(calls)
        if not new_steps:
            self.clear()
            return
        new_payload["steps"] = new_steps
        self.payload = new_payload
        self.steps = new_steps
        self.calls = new_calls
        # cursor: 第一个未完成（非 done/skipped）步骤；若有 running 步骤则以 running 为准
        cursor = 0
        while cursor < len(self.steps) and self.steps[cursor]["status"] in ("done", "skipped"):
            cursor += 1
        running = [i for i, s in enumerate(self.steps) if s["status"] == "running"]
        self.active_index = running[0] if running else None
        self.active_tool = None
        self.cursor = min(cursor, len(self.steps))

    def clear(self) -> None:
        self.payload = {}
        self.steps = []
        self.calls = []
        self.cursor = 0
        self.active_index = None
        self.active_tool = None

    # ------------------------------------------------------------------ 匹配
    def _match_score(self, idx: int, tool: str, cat: str | None) -> int:
        step = self.steps[idx]
        text = self._step_text(step)
        agent = self._agent_text(step)
        tool_l = str(tool or "").lower()
        explicit = 0
        if tool_l:
            if re.search(rf"(?<![a-z0-9_]){re.escape(tool_l)}(?![a-z0-9_])", text):
                explicit = 24
        # 角色隔离：CHGNet / 非晶泳道仅由对应类别工具（或显式工具名）推进；
        # 建模工具只推进建模/表面建模类泳道（避免误匹配到审查/路径步骤）
        if explicit == 0 and agent:
            if ("非晶" in agent or "amorphous" in agent) and cat != "amorphous":
                return 0
            if "chgnet" in agent and cat not in ("chgnet_relax", "chgnet_bulk", "chgnet_single_point"):
                return 0
        if cat == "amorphous" and explicit == 0 and agent and not any(k in agent for k in ("非晶", "amorphous", "aimd")):
            return 0
        if cat == "rdf" and explicit == 0 and agent and not any(h in agent for h in CATEGORY_AGENT_HINTS.get("rdf", ())):
            return 0
        if cat == "adsorbate" and explicit == 0 and agent and not any(h in agent for h in CATEGORY_AGENT_HINTS.get("adsorbate", ())):
            return 0
        if cat == "topology" and explicit == 0 and agent and not any(h in agent for h in CATEGORY_AGENT_HINTS.get("topology", ())):
            return 0
        if cat in ("chgnet_relax", "chgnet_bulk", "chgnet_single_point") and explicit == 0 and agent and "chgnet" not in agent:
            # 放宽：步骤 agent 为计算/主控/建模也可匹配（避免用户流程未写 CHGNet 泳道）
            if not any(k in agent for k in ("chgnet", "计算", "主控")):
                return 0
        if cat == "modeling" and explicit == 0 and agent and not any(h in agent for h in CATEGORY_AGENT_HINTS["modeling"]):
            return 0
        title_l = str(step.get("title") or "").lower()
        if cat == "chgnet_relax" and explicit == 0 and ("单点" in title_l or "bulk" in title_l or "变胞" in title_l):
            return 0
        if cat == "chgnet_bulk" and explicit == 0 and ("单点" in title_l or "relax" in title_l or "弛豫" in title_l):
            return 0
        if cat == "chgnet_single_point" and explicit == 0 and ("弛豫" in title_l or "bulk" in title_l or "非晶" in title_l):
            return 0
        if cat == "audit" and explicit == 0:
            has_audit_agent = any(h in agent for h in CATEGORY_AGENT_HINTS.get("audit", ()))
            has_audit_title = any(k in title_l for k in ("审查", "通过", "audit"))
            if not (has_audit_agent or has_audit_title):
                return 0
        if cat == "path" and explicit == 0:
            has_path_agent = any(h in agent for h in CATEGORY_AGENT_HINTS.get("path", ()))
            has_path_title = any(k in title_l for k in ("路径", "目录", "task-files", "文件夹"))
            if not (has_path_agent or has_path_title):
                return 0
        score = explicit
        if cat and cat in CATEGORY_KEYWORDS:
            kws = TOOL_SPECIFIC_KEYWORDS.get(tool, CATEGORY_KEYWORDS[cat])
            hits = sum(1 for kw in kws if kw.lower() in text)
            if hits:
                score += min(12, 5 + 2 * (hits - 1))
                if any(h in agent for h in CATEGORY_AGENT_HINTS.get(cat, ())):
                    score += 3
            elif explicit:
                if any(h in agent for h in CATEGORY_AGENT_HINTS.get(cat, ())):
                    score += 3
        stype = str(step.get("type") or "process").lower()
        if stype == "loop" and explicit == 0:
            score -= 4
        return score

    @staticmethod
    def _threshold(cat: str | None) -> int:
        return 5 if cat and cat in CATEGORY_KEYWORDS else 24

    def _find_target(self, tool: str, cat: str | None) -> int | None:
        n = len(self.steps)
        if not n:
            return None
        # 1) 优先沿用当前 running 步骤（支持多工具步骤）
        if self.active_index is not None and 0 <= self.active_index < n and self.steps[self.active_index]["status"] == "running":
            if self._match_score(self.active_index, tool, cat) > 0:
                return self.active_index
        thr = self._threshold(cat)
        # 2) 全局扫描最早匹配的未完成（pending/failed）步骤：允许实际执行顺序与计划略有出入，
        #    完成一个步骤后下一次同类工具会自然匹配下一个未完成步骤
        for i in range(n):
            st = self.steps[i]["status"]
            if st in ("done", "skipped"):
                continue
            sc = self._match_score(i, tool, cat)
            if sc >= thr:
                if st == "failed":
                    return i  # 失败步骤优先重试
                return i
        return None

    def _skip_between(self, start: int, end: int) -> None:
        for i in range(max(0, start), min(end, len(self.steps))):
            if self.steps[i]["status"] == "pending":
                self.steps[i]["status"] = "skipped"

    def _advance_cursor_after(self, idx: int) -> None:
        nxt = idx + 1
        while nxt < len(self.steps) and self.steps[nxt]["status"] in ("done", "skipped"):
            nxt += 1
        self.cursor = min(nxt, len(self.steps))

    def _finalize_running(self, idx: int, ok_hint: bool = False) -> None:
        if not (0 <= idx < len(self.steps)) or self.steps[idx]["status"] != "running":
            return
        had_ok = bool(self.calls[idx]["ok"]) or ok_hint
        self.steps[idx]["status"] = "done" if had_ok else "skipped"
        if self.active_index == idx:
            self.active_index = None
            self.active_tool = None

    # ------------------------------------------------------------------ 工具事件
    def on_tool_start(self, tool: str, args: dict[str, Any] | None = None) -> dict[str, Any] | None:
        """记录工具开始；返回被激活的步骤信息（无匹配返回 None）。"""
        tool = str(tool or "").strip()
        if not self.steps or not tool:
            return None
        cat = tool_category(tool)
        if cat == "ignore":
            return None
        target = self._find_target(tool, cat)
        if target is None:
            return None
        if self.active_index is not None and self.active_index != target:
            self._finalize_running(self.active_index)
        if self.steps[target]["status"] in ("done", "skipped"):
            return None
        self.steps[target]["status"] = "running"
        self.calls[target]["called"].add(tool)
        self.calls[target]["last_tool"] = tool
        self.active_index = target
        self.active_tool = tool
        return {"index": target, "id": self.steps[target].get("id"), "title": self.steps[target].get("title")}

    def on_tool_end(self, tool: str, result: dict[str, Any] | None) -> dict[str, Any] | None:
        """记录工具结束；根据结果更新 active 步骤状态。返回受影响步骤信息。"""
        if self.active_index is None or not (0 <= self.active_index < len(self.steps)):
            return None
        # 未通过 on_tool_start 激活的工具（如参数解析失败 / 计划模式被拒绝的工具）不得误伤持续 running 的步骤
        if self.active_tool is None or str(tool or "") != self.active_tool:
            return None
        idx = self.active_index
        result = result if isinstance(result, dict) else {"ok": bool(result)}
        ok = bool(result.get("ok"))
        if ok:
            self.calls[idx]["ok"].add(tool)
            required = self._required_tools(idx)
            called_ok = self.calls[idx]["ok"]
            if required and not set(required).issubset(called_ok) and any(t in called_ok for t in required):
                # 多工具步骤还差其它明确工具：保持 running，等待后续工具
                return {"index": idx, "id": self.steps[idx].get("id"), "title": self.steps[idx].get("title"), "status": "running"}
            self.steps[idx]["status"] = "done"
            self.active_index = None
            self.active_tool = None
            # 实际推进已越过前面的步骤时：未执行的 loop 回退步骤标 skipped（未触发分支）；
            # start 启动/确认步骤在后续工作已发生时视为已完成；被越过的普通 pending 步骤保持待执行
            for j in range(0, idx):
                if self.steps[j]["status"] != "pending":
                    continue
                stype = str(self.steps[j].get("type") or "").lower()
                if stype == "loop":
                    self.steps[j]["status"] = "skipped"
                elif stype == "start":
                    self.steps[j]["status"] = "done"
            self._advance_cursor_after(idx)
            return {"index": idx, "id": self.steps[idx].get("id"), "title": self.steps[idx].get("title"), "status": "done"}
        # 失败：标记 failed，允许后续重试
        self.steps[idx]["status"] = "failed"
        self.calls[idx]["failed"].add(tool)
        self.active_index = None
        self.active_tool = None
        self.cursor = min(self.cursor, idx)
        return {"index": idx, "id": self.steps[idx].get("id"), "title": self.steps[idx].get("title"), "status": "failed"}

    def record_tool(self, tool: str, args: dict[str, Any] | None, result: dict[str, Any] | None) -> None:
        """一次性记录完整工具调用（用于会话重放/测试）。"""
        self.on_tool_start(tool, args)
        self.on_tool_end(tool, result)

    def replay_tool_events(self, events: list[dict[str, Any]]) -> None:
        for ev in events or []:
            if not isinstance(ev, dict) or ev.get("type") != "tool":
                continue
            name = str(ev.get("name") or "")
            args = ev.get("args") if isinstance(ev.get("args"), dict) else {}
            result = ev.get("result") if isinstance(ev.get("result"), dict) else {}
            self.record_tool(name, args, result)

    def finish_turn(self) -> None:
        """一轮执行正常结束时：若已有完成步骤且无 running 步骤，将未执行的 end 类型步骤标为完成（最终汇报）。"""
        if not self.steps:
            return
        if not any(s["status"] == "done" for s in self.steps):
            return
        if any(s["status"] == "running" for s in self.steps):
            return
        for s in self.steps:
            if s["status"] == "pending" and str(s.get("type") or "").lower() == "end":
                s["status"] = "done"

    # ------------------------------------------------------------------ 快照
    def snapshot(self) -> dict[str, Any]:
        steps_out: list[dict[str, Any]] = []
        counts = {"done": 0, "running": 0, "pending": 0, "failed": 0, "skipped": 0}
        current: dict[str, Any] | None = None
        next_step: dict[str, Any] | None = None
        first_pending: dict[str, Any] | None = None
        for i, s in enumerate(self.steps):
            st = _normalize_status(s.get("status"))
            out = {k: copy.deepcopy(v) for k, v in s.items() if not str(k).startswith("_")}
            out["status"] = st
            steps_out.append(out)
            counts[st] = counts.get(st, 0) + 1
            info = {"index": i, "id": out.get("id"), "title": out.get("title"), "status": st, "agent": out.get("agent") or out.get("lane") or ""}
            if st == "running" and current is None:
                current = info
            if st in ("pending", "failed"):
                if first_pending is None:
                    first_pending = info
                if next_step is None and i >= self.cursor:
                    next_step = info
        next_step = next_step or first_pending
        total = len(steps_out)
        active_total = total - counts["skipped"]
        done = counts["done"]
        percent = int(round(100.0 * done / active_total)) if active_total > 0 else (100 if total else 0)
        percent = max(0, min(100, percent))
        all_done = bool(active_total > 0 and done >= active_total)
        if counts["failed"] and all_done:
            all_done = False
        payload = copy.deepcopy(self.payload)
        payload["steps"] = steps_out
        progress = {
            "total": total,
            "active_total": active_total,
            **counts,
            "percent": percent,
            "current": current,
            "next": next_step,
            "all_done": all_done,
            "has_running": current is not None,
            "cursor": self.cursor,
        }
        return {"payload": payload, "progress": progress}


def tracker_from_events(events: list[dict[str, Any]] | None) -> WorkflowProgressTracker | None:
    """从会话事件恢复进度：以最近一次 workflow 事件为基准，重放其后的全部工具调用。"""
    evs = [e for e in (events or []) if isinstance(e, dict)]
    wf_idx = -1
    payload: dict[str, Any] | None = None
    for i in range(len(evs) - 1, -1, -1):
        ev = evs[i]
        if ev.get("type") == "workflow":
            p = ev.get("payload")
            if isinstance(p, dict) and isinstance(p.get("steps"), list) and p.get("steps"):
                wf_idx = i
                payload = p
                break
    if payload is None:
        return None
    tracker = WorkflowProgressTracker(payload)
    if wf_idx >= 0:
        tracker.replay_tool_events(evs[wf_idx + 1:])
    return tracker
