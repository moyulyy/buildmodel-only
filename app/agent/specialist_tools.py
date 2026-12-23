"""专家工具：计划模式流程图（present_workflow）、计算路径目录工具、MP-CIF 本地晶体库。

本模块由 app/agent/tools.py 在末尾导入，从而把工具注册进全局 TOOLS 注册表；
同时定义计划模式（PLAN MODE）允许的只读工具集合与执行层守卫。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from . import path_agent
from .tools import TOOLS, _bool, _float, _s, fail, ok, tool  # noqa: F401
from ..core import mp_cif

# --------------------------------------------------------------------------- #
# 计划模式只读工具集合
# --------------------------------------------------------------------------- #
READ_ONLY_TOOLS: set[str] = {
    "get_structure_info", "list_docs", "list_atoms", "find_adsorption_sites", "list_surface_terminations",
    "list_molecules", "suggest_reduced_matrix", "audit_model", "capture_viewer_screenshot",
    "inspect_slab", "analyze_bonds", "analyze_symmetry", "measure_geometry", "compare_structures", "calculate_rdf",
    "present_workflow", "ask_user", "mp_library_info", "mp_search", "get_directory_tree", "check_path_exists",
    # 新增只读能力：COD 在线检索、本地补充结构库检索/概况、非晶协议规划与校验
    "cod_search", "local_structure_library_info", "local_structure_search", "plan_amorphous_protocol",
    # 吸附构型构建智能体只读分析工具：不等效位点识别、空间拓扑校验、近似重复构型归并、候选库浏览
    "find_inequivalent_adsorption_sites", "analyze_structure_topology", "deduplicate_adsorption_configurations",
    "list_adsorption_candidates",
}
# 计划模式：只读工具 + 流程图/方案展示工具；禁止一切修改结构、写文件的操作
PLAN_MODE_ALLOWED_TOOLS: set[str] = set(READ_ONLY_TOOLS) | {"present_workflow"}


def allowed_tools_for(agent_key: str = "orchestrator", mode: str = "execute") -> set[str] | None:
    """统一主控智能体：执行模式可使用全部工具（None 表示不过滤）；计划模式只放行只读工具 + 流程图工具。"""
    plan = str(mode or "execute").strip().lower() == "plan"
    if plan:
        return set(PLAN_MODE_ALLOWED_TOOLS) & set(TOOLS.keys())
    return None


def tool_allowed(name: str, agent_key: str = "orchestrator", mode: str = "execute") -> tuple[bool, str]:
    """执行层工具守卫：计划模式拦截一切非只读工具；返回 (allowed, reason)。"""
    plan = str(mode or "execute").strip().lower() == "plan"
    if plan and name not in PLAN_MODE_ALLOWED_TOOLS:
        return False, (
            f"当前为计划模式（PLAN MODE），不允许调用 {name}：只能进行分析、调查、只读查询与流程图规划，"
            "不能修改结构/文件。请先用 present_workflow 输出方案；待用户切换到执行模式后再执行。"
        )
    return True, ""


# --------------------------------------------------------------------------- #
# 流程图（工作流）
# --------------------------------------------------------------------------- #
@tool(
    "present_workflow",
    "推送一张泳道式流程图 / 工作流卡片（**横轴 = 操作次序（步骤列 01,02,…），纵轴 = 各智能体或工具泳道**；底部为资源池与各泳道进度）。"
    "计划模式下必须用它输出建模/审查方案；执行模式下也可用于展示步骤规划与进度。"
    "请给每个步骤尽量设置 agent（负责的智能体或工具名，作为纵轴泳道名，例如 'MP-CIF'、'路径工具'、'建模工具'、'模型审查'、'主控智能体'；同一负责者请保持名称完全一致以归入同一泳道），"
    "未给 agent/lane 的步骤会归入「通用」泳道。"
    "节点字段：id、title、type（start/end/process/decision/io/loop）、detail/result（简短说明，卡片第二行显示）、agent、lane（可选，覆盖 agent 作为泳道）、"
    "status（pending/running/done/failed/skipped）、depends_on（前置节点 id 列表）、true/false（判断分支目标节点 id）、loop_back（循环回跳节点 id）、column（可选列号，0 开始；省略按依赖自动分层）。"
    "edges 可选（[from,to,label] 或 {from,to,label}）；省略时自动按 depends_on / true / false / loop_back 连线并分列。",
    {
        "type": "object",
        "properties": {
            "title": {"type": "string", "description": "流程图标题"},
            "caption": {"type": "string", "description": "简短说明（可选）"},
            "steps": {
                "type": "array",
                "description": "流程节点列表（按执行顺序给出；同一泳道同一列可放多个步骤，会上下排列）",
                "items": {
                    "type": "object",
                    "properties": {
                        "id": {"type": "string", "description": "节点唯一 id（如 s0、build）"},
                        "title": {"type": "string", "description": "节点标题（简短，建议 ≤12 字）"},
                        "detail": {"type": "string", "description": "简短说明 / 参数（可选，卡片次要行）"},
                        "result": {"type": "string", "description": "结果 / 产物摘要（可选，卡片次要行）"},
                        "type": {"type": "string", "enum": ["start", "end", "process", "decision", "io", "loop"], "description": "节点类型"},
                        "agent": {"type": "string", "description": "纵轴泳道名：负责的智能体或工具（如 MP-CIF / 路径工具 / 建模工具 / 模型审查 / 主控智能体）"},
                        "lane": {"type": "string", "description": "可选：显式泳道名（省略时使用 agent；都没有则归入「通用」）"},
                        "status": {"type": "string", "enum": ["pending", "running", "done", "failed", "skipped"], "description": "状态，计划中一般用 pending"},
                        "depends_on": {"type": "array", "items": {"type": "string"}, "description": "前置节点 id 列表"},
                        "true": {"type": "string", "description": "判断节点：条件成立（是）时的目标节点 id"},
                        "false": {"type": "string", "description": "判断节点：条件不成立（否）时的目标节点 id"},
                        "loop_back": {"type": "string", "description": "循环节点：回跳到的目标节点 id"},
                        "column": {"type": "integer", "description": "可选：操作次序列号（0 开始，横轴）；省略时按依赖自动分层"},
                    },
                    "required": ["title"],
                },
            },
            "lanes": {
                "type": "array",
                "description": "可选：显式泳道顺序（字符串或 {id,title,avatar,color,role}）；省略时按步骤中 agent/lane 首次出现顺序自动生成",
                "items": {},
            },
            "columns": {
                "type": "array",
                "description": "可选：各操作次序列的标题（字符串数组或 {title}）；省略时自动取该列第一个步骤标题",
                "items": {},
            },
            "edges": {
                "type": "array",
                "description": "可选自定义连边：[from, to] 或 [from, to, label] 或 {from, to, label}",
                "items": {},
            },
        },
        "required": ["steps"],
    },
)
def t_present_workflow(controller, args):
    raw_steps = args.get("steps")
    if isinstance(raw_steps, str):
        try:
            raw_steps = json.loads(raw_steps)
        except Exception:  # noqa: BLE001
            raw_steps = []
    if not isinstance(raw_steps, list) or not raw_steps:
        return fail("present_workflow 需要非空的 steps 节点列表，例如 [{'id':'s0','title':'开始','type':'start'}, ...]")
    steps: list[dict[str, Any]] = []
    for i, item in enumerate(raw_steps):
        if not isinstance(item, dict):
            item = {"title": str(item)}
        step = dict(item)
        step["id"] = str(step.get("id") or f"s{i}")
        step["title"] = str(step.get("title") or step["id"])
        step["type"] = str(step.get("type") or "process")
        if step.get("status") is None:
            step["status"] = "pending"
        steps.append(step)
    raw_edges = args.get("edges")
    if isinstance(raw_edges, str):
        try:
            raw_edges = json.loads(raw_edges)
        except Exception:  # noqa: BLE001
            raw_edges = []
    title = str(args.get("title") or "工作流计划")
    raw_lanes = args.get("lanes")
    if isinstance(raw_lanes, str):
        try:
            raw_lanes = json.loads(raw_lanes)
        except Exception:  # noqa: BLE001
            raw_lanes = []
    raw_columns = args.get("columns")
    if isinstance(raw_columns, str):
        try:
            raw_columns = json.loads(raw_columns)
        except Exception:  # noqa: BLE001
            raw_columns = []
    payload = {
        "kind": "workflow", "title": title, "steps": steps,
        "edges": raw_edges if isinstance(raw_edges, list) else [],
        "lanes": raw_lanes if isinstance(raw_lanes, list) else [],
        "columns": raw_columns if isinstance(raw_columns, list) else [],
        "caption": str(args.get("caption") or ""),
    }
    try:
        controller.last_workflow = payload
    except Exception:
        pass
    counts: dict[str, int] = {}
    for step in steps:
        counts[step["type"]] = counts.get(step["type"], 0) + 1
    summary = "、".join(f"{k}×{v}" for k, v in counts.items())
    return ok(
        f"已展示泳道流程图「{title}」：横轴为操作次序、纵轴为智能体/工具泳道，共 {len(steps)} 个节点（{summary}）。流程图卡片已插入对话流（可点击放大查看）。",
        workflow=payload, steps_count=len(steps),
    )


# --------------------------------------------------------------------------- #
# 工作区路径辅助
# --------------------------------------------------------------------------- #
def _workspace(controller) -> Path:
    ws = Path(getattr(controller, "workspace_dir", Path.cwd())).expanduser()
    if not ws.is_absolute():
        ws = Path.cwd() / ws
    ws.mkdir(parents=True, exist_ok=True)
    return ws.resolve()


def _rel(path: str | Path, root: Path) -> str:
    try:
        return str(Path(path).resolve().relative_to(root.resolve())).replace("\\", "/")
    except Exception:
        return str(path)


def _ws_target(controller, raw: Any, default_rel: str) -> tuple[Path, str]:
    """把输出路径解析到工作区内（不允许写到工作区外）。"""
    ws = _workspace(controller)
    text = str(raw or "").strip().strip('"').strip("'")
    path = Path(text).expanduser() if text else ws / default_rel
    if not path.is_absolute():
        path = ws / path
    path = path.resolve()
    try:
        rel = str(path.relative_to(ws)).replace("\\", "/")
    except ValueError as exc:
        raise ValueError(f"输出路径必须位于当前工作区内：{path}") from exc
    return path, rel


# --------------------------------------------------------------------------- #
# 计算路径目录工具（与「智能体 → 构建路径结构（路径智能体）」弹窗相同的目录规范；限制在当前工作区内）
# --------------------------------------------------------------------------- #
@tool(
    "get_directory_tree",
    "返回当前工作区内某个目录的树状结构（只读，不修改文件）。计算路径规划时先用它查看根目录现状，再按需调用 create_directory / build_calculation_paths。",
    {
        "type": "object",
        "properties": {"path": {"type": "string", "description": "相对工作区的目录路径，默认 '.' 表示工作区根目录"}},
    },
)
def t_get_directory_tree(controller, args):
    handlers = path_agent.make_tool_handlers(_workspace(controller))
    res = handlers["get_directory_tree"]({"path": str(_s(args, "path", ".") or ".")})
    if not res.get("success"):
        return fail(str(res.get("error") or "读取目录树失败"))
    rel = str(res.get("relative_path") or ".")
    return ok(f"目录树（工作区内 `{rel}`）：\n```text\n{res.get('tree') or ''}\n```", path=res.get("path"), relative_path=rel)


@tool(
    "create_directory",
    "在当前工作区内递归创建目录（mkdir -p 语义，已存在则跳过；只创建目录，不写/覆盖文件）。用于按计算路径规范创建 task-files/<结构>/relax、task-files/<结构>/ads_<物种>/relax 及与 relax 同级的 freq/dos 等目录（不创建 0.model/，不再使用 1.job/；旧写法 1.job 会自动改写为 task-files）；单级目录名只能用字母/数字/@/-/_（吸附物种用 ads_<species>，去掉前导 *），不能含汉字或空格。批量创建多个目录优先用 create_directories 或 build_calculation_paths。",
    {
        "type": "object",
        "properties": {"path": {"type": "string", "description": "相对工作区的目录路径，如 'task-files'、'task-files/Cu111/relax' 或 'task-files/Cu111/ads_CO/freq'"}},
        "required": ["path"],
    },
)
def t_create_directory(controller, args):
    raw = str(_s(args, "path", "") or "").strip()
    if not raw:
        return fail("请提供要创建的目录路径 path")
    handlers = path_agent.make_tool_handlers(_workspace(controller))
    res = handlers["create_directory"]({"path": raw})
    if not res.get("success"):
        return fail(str(res.get("error") or "创建目录失败"))
    rel = str(res.get("relative_path") or raw)
    created_paths = [str(p) for p in (res.get("created_paths") or [])]
    message = str(res.get("message") or "")
    if not message:
        message = f"目录{'已存在' if not res.get('created') else '创建成功'}：`{rel}/`"
    return ok(
        message, path=res.get("path"), relative_path=rel, created=bool(res.get("created")), created_paths=created_paths,
    )


@tool(
    "create_directories",
    "批量创建多个目录（mkdir -p 语义，已存在自动跳过；只创建目录，不写/覆盖文件）。path 列表中的每一项都按与 create_directory 相同的命名规范与安全校验处理；返回新建/已存在/失败汇总。",
    {
        "type": "object",
        "properties": {
            "paths": {
                "type": "array", "items": {"type": "string"},
                "description": "要创建的目录路径列表（相对工作区），如 ['task-files/Cu111/relax', 'task-files/Cu111/ads_CO/relax', 'task-files/Cu111/ads_CO/freq']",
            }
        },
        "required": ["paths"],
    },
)
def t_create_directories(controller, args):
    raw_paths = args.get("paths")
    if not isinstance(raw_paths, list) or not raw_paths:
        return fail("请提供要创建的目录路径列表 paths（非空数组）")
    handlers = path_agent.make_tool_handlers(_workspace(controller))
    res = handlers["create_directories"]({"paths": raw_paths})
    if not res.get("success") and not res.get("results"):
        return fail(str(res.get("error") or "批量创建目录失败"))
    lines = [str(res.get("message") or "批量创建目录完成")]
    for item in res.get("results") or []:
        if not isinstance(item, dict):
            continue
        if item.get("success"):
            lines.append(f"- {'新建' if item.get('created') else '已存在'}：`{item.get('relative_path')}/`")
        else:
            lines.append(f"- 失败：{item.get('error')}")
    if res.get("success"):
        return ok("\n".join(lines), **{k: res.get(k) for k in ("created", "created_paths", "existed", "errors")})
    return fail("\n".join(lines))


@tool(
    "check_path_exists",
    "检查当前工作区内某个路径是否存在、是文件还是目录（只读）。创建目录后可用它逐一核验。",
    {
        "type": "object",
        "properties": {"path": {"type": "string", "description": "相对工作区的路径，如 'task-files/Cu111/relax'"}},
        "required": ["path"],
    },
)
def t_check_path_exists(controller, args):
    raw = str(_s(args, "path", "") or "").strip()
    if not raw:
        return fail("请提供要检查的路径 path")
    handlers = path_agent.make_tool_handlers(_workspace(controller))
    res = handlers["check_path_exists"]({"path": raw})
    if not res.get("success"):
        return fail(str(res.get("error") or "路径检查失败"))
    rel = str(res.get("relative_path") or raw)
    if res.get("exists"):
        kind = "目录" if res.get("is_dir") else ("文件" if res.get("is_file") else "路径")
        return ok(f"`{rel}`：存在（{kind}）", exists=True, is_dir=bool(res.get("is_dir")), is_file=bool(res.get("is_file")), relative_path=rel)
    return ok(f"`{rel}`：不存在", exists=False, is_dir=False, is_file=False, relative_path=rel)


@tool(
    "build_calculation_paths",
    "按结构化体系列表一次性构建并核验规范化 VASP 计算路径（task-files/ 规范，限制在当前工作区内）："
    "systems 每项 {structure, adsorbates?, calculations?, clean?, root?}；自动规范目录名（*CO→ads_CO、Cu(111)→Cu111）、"
    "自动补齐 relax/、optical/band 展开为 optical/scf+optical/opt 与 band/scf+band/opt；clean 在存在吸附物时控制是否同时创建清洁表面目录（默认 false）；"
    "每个 adsorbate 生成 ads_<species>/ 子目录；返回新建/已存在/核验清单与最终目录树。dry_run=true 只规划不创建。"
    "标准计算路径优先使用本工具一次完成，再对自定义目录使用 create_directory / create_directories。",
    {
        "type": "object",
        "properties": {
            "systems": {
                "type": "array",
                "description": "计算体系列表",
                "items": {
                    "type": "object",
                    "properties": {
                        "structure": {"type": "string", "description": "结构/材料名，如 Cu111、M@Host、AB2O4"},
                        "adsorbates": {"type": "array", "items": {"type": "string"}, "description": "吸附物种列表（可带 *，自动规范为 ads_<species>）"},
                        "calculations": {"type": "array", "items": {"type": "string"}, "description": "计算类型：relax / freq / dos / chgdiff / bader / elf / work_function / cohp / optical / band 或中文名；默认 relax"},
                        "clean": {"type": "boolean", "description": "存在吸附物时是否同时创建清洁表面目录（默认 false）"},
                        "root": {"type": "string", "description": "task-files 所在子目录（可选，默认工作区根目录）"},
                    },
                    "required": ["structure"],
                },
            },
            "root": {"type": "string", "description": "可选：全部体系的 task-files 所在子目录（默认工作区根目录）"},
            "dry_run": {"type": "boolean", "description": "为 true 时只规划路径，不创建目录"},
        },
        "required": ["systems"],
    },
)
def t_build_calculation_paths(controller, args):
    systems = args.get("systems")
    if not isinstance(systems, list) or not systems:
        return fail("请提供非空的 systems 列表，例如 [{'structure': 'Cu111', 'adsorbates': ['CO'], 'calculations': ['relax', 'freq']}]")
    handlers = path_agent.make_tool_handlers(_workspace(controller))
    res = handlers["build_calculation_paths"]({
        "systems": systems, "root": _s(args, "root", "") or "", "dry_run": _bool(args, "dry_run", False),
    })
    if not res.get("success"):
        detail = str(res.get("message") or res.get("error") or "构建计算路径失败")
        errors = res.get("errors") or []
        if errors:
            detail += "\n问题：\n" + "\n".join(f"- {e}" for e in errors[:12])
        return fail(detail)
    message = str(res.get("message") or "")
    if res.get("tree"):
        message += "\n\n最终目录树（工作区）：\n```text\n" + str(res.get("tree")) + "\n```"
    data = {k: res.get(k) for k in ("paths", "planned", "created", "created_paths", "existed", "verified", "missing", "notes", "dry_run")}
    return ok(message, **data)


# --------------------------------------------------------------------------- #
# MP-CIF 本地晶体库工具
# --------------------------------------------------------------------------- #
@tool("mp_library_info", "查看本地 Materials Project 晶体库（离线 SQLite mp.db，已内置于项目 data/mp_open_data/mp.db，约 21 万条材料/结构）状态：路径、快照日期、材料/结构/稳定材料数量、元素/空间群/化学体系数量。不访问在线 API。")
def t_mp_library_info(controller, args):
    info = mp_cif.library_info()
    if not info.get("ok"):
        return fail(str(info.get("message") or "本地 MP 晶体库不可用"))
    stats = info.get("stats") or {}
    lines = [
        f"本地晶体库：`{info.get('db')}`（快照 {info.get('snapshot') or '未知'}）",
        f"- 材料总数 / 有效：{stats.get('materials')} / {stats.get('active')}；含结构：{stats.get('structures')}；稳定材料：{stats.get('stable')}",
        f"- 元素 / 空间群 / 化学体系：{stats.get('elements')} / {stats.get('spacegroups')} / {stats.get('chemsys')}",
        "- 数据完全来自本地 mp.db 快照，不访问在线 Materials Project API。",
    ]
    return ok("\n".join(lines), **stats)


@tool(
    "mp_search",
    "在本地离线 Materials Project 晶体库（项目内置 data/mp_open_data/mp.db，约 21 万条材料，不联网）中检索常见晶体结构。支持 MP-ID（如 'mp-149'、'mp-30'）、化学式（'TiO2'、'Cu'）、元素组合（'Ti O'）、化学体系（'Li-Fe-P'）、空间群（'Fm-3m'、'225'）；"
    "可按带隙/凸包能/原子数等排序，filters 支持 crystal_system、band_gap_min/band_gap_max、is_stable、exclude_elements、nsites_max 等。返回候选列表后，用 mp_import_cif 导出并打开 CIF。",
    {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "查询词：MP-ID / 化学式 / 元素组合 / 化学体系 / 空间群，如 'mp-149'、'TiO2'、'Cu'、'Ti O'、'Li-Fe-P'、'Fm-3m'"},
            "mode": {"type": "string", "enum": ["auto", "mpid", "formula", "element", "chemsys", "spacegroup"], "description": "查询类型，默认 auto"},
            "size": {"type": "integer", "description": "返回条数（1–50），默认 15"},
            "page": {"type": "integer", "description": "页码，默认 1"},
            "sort": {"type": "string", "description": "排序：default / hull / band_gap_asc / band_gap_desc / formation_energy / density / nsites / volume / stability"},
            "filters": {"type": "object", "description": "可选筛选条件，如 {crystal_system, band_gap_min, band_gap_max, is_stable, exclude_elements}"},
        },
    },
)
def t_mp_search(controller, args):
    filters = args.get("filters")
    if isinstance(filters, str) and filters.strip():
        try:
            filters = json.loads(filters)
        except Exception:
            return fail("filters 需要是 JSON 对象，例如 {\"crystal_system\": \"cubic\"}")
    size = max(1, min(50, int(_float(args, "size", 15.0) or 15)))
    try:
        result = mp_cif.search(
            str(_s(args, "query", "") or ""), mode=str(_s(args, "mode", "auto") or "auto"),
            size=size, page=max(1, int(_float(args, "page", 1.0) or 1)),
            sort=str(_s(args, "sort", "default") or "default"), filters=filters if isinstance(filters, dict) else None,
        )
    except Exception as exc:  # noqa: BLE001
        return fail(f"MP 晶体库检索失败：{exc}")
    if not result.get("ok"):
        return fail(str(result.get("message") or "检索失败"))
    results = result.get("results") or []
    total = result.get("total_count", len(results))
    pages = result.get("total_pages", 1)
    query = str(_s(args, "query", "") or "*")
    lines = [f"本地晶体库检索「{query}」：共 {total} 条匹配（第 {result.get('page')}/{pages} 页，本页 {len(results)} 条）。"]
    for i, r in enumerate(results, 1):
        gap = r.get("band_gap")
        hull = r.get("energy_above_hull")
        gap_text = f"{float(gap):.3f}" if isinstance(gap, (int, float)) else "—"
        hull_text = f"{float(hull):.3f}" if isinstance(hull, (int, float)) else "—"
        lines.append(
            f"{i}. **{r.get('material_id')}** {r.get('formula')} | 空间群 {r.get('spacegroup') or '—'} | {r.get('crystal_system') or '—'} | "
            f"带隙 {gap_text} eV | 凸包能 {hull_text} eV | {r.get('nsites')} 原子"
        )
    if results:
        lines.append("下一步：用 `mp_import_cif(material_id=\"...\", cell=\"conventional\")` 导出 CIF 并打开为结构文档。")
    compact = [
        {k: r.get(k) for k in ("material_id", "formula", "spacegroup", "crystal_system", "band_gap", "energy_above_hull", "nsites", "volume", "density")}
        for r in results
    ]
    return ok("\n".join(lines), total_count=total, page=result.get("page"), total_pages=pages, results=compact)


@tool(
    "mp_import_cif",
    "按 MP-ID 从本地 MP 晶体库（mp.db）导出 CIF 文件并（默认）立即打开为新的结构文档（可在 3D 视图查看、切面或继续建模）。"
    "cell='conventional'（惯用晶胞，默认）或 'primitive'（原胞）。不访问在线 API。",
    {
        "type": "object",
        "properties": {
            "material_id": {"type": "string", "description": "MP-ID，如 'mp-149'、'mp-30'；可用 mp_search 查询"},
            "cell": {"type": "string", "enum": ["conventional", "primitive"], "description": "晶胞类型：conventional 惯用晶胞（默认）/ primitive 原胞"},
            "output": {"type": "string", "description": "可选：CIF 输出路径（相对工作区，默认 mp_cif/<mid>_<conv|prim>.cif）"},
            "open_doc": {"type": "boolean", "description": "是否打开为新的结构文档，默认 true"},
        },
        "required": ["material_id"],
    },
)
def t_mp_import_cif(controller, args):
    mid = str(_s(args, "material_id", "") or "").strip()
    if not mid:
        return fail("请提供 material_id（如 mp-149）")
    cell = str(_s(args, "cell", "conventional") or "conventional").strip().lower()
    if cell not in ("conventional", "primitive"):
        cell = "conventional"
    data = mp_cif.get_structure(mid, cell)
    if not data.get("ok"):
        return fail(str(data.get("message") or "读取 MP 结构失败"))
    structure = data["structure"]
    kind = data["cell"]
    tag = {"conventional": "conv", "primitive": "prim"}.get(kind, "rec")
    cell_label = {"conventional": "惯用胞", "primitive": "原胞"}.get(kind, "记录胞")
    ws = _workspace(controller)
    try:
        target, rel = _ws_target(controller, _s(args, "output"), f"mp_cif/{mid}_{tag}.cif")
        if target.suffix.lower() != ".cif":
            target = target.with_suffix(".cif")
            rel = _rel(target, ws)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(mp_cif.structure_to_cif(structure), encoding="utf-8")
    except Exception as exc:  # noqa: BLE001
        return fail(f"写出 CIF 失败：{exc}")
    formula = structure.composition.reduced_formula
    material = data.get("material") or {}
    lines = [
        f"已从本地 MP 晶体库导出 **{mid}**（{formula}，{cell_label}，{len(structure)} 原子）→ `{rel}`",
        f"- 晶格：a={structure.lattice.a:.4f} Å，b={structure.lattice.b:.4f} Å，c={structure.lattice.c:.4f} Å；"
        f"α={structure.lattice.alpha:.2f}°，β={structure.lattice.beta:.2f}°，γ={structure.lattice.gamma:.2f}°；V={structure.lattice.volume:.2f} Å³",
        f"- 空间群：{material.get('spacegroup') or '—'}；晶系：{material.get('crystal_system') or '—'}；带隙：{material.get('band_gap')} eV；凸包能：{material.get('energy_above_hull')} eV",
    ]
    if kind == "database-record":
        lines.append("- ⚠ 惯用胞/原胞转换失败，已回退为数据库记录原胞。")
    opened_title = ""
    if _bool(args, "open_doc", True) and hasattr(controller, "new_document"):
        try:
            atoms = mp_cif.structure_to_atoms(structure)
            title = f"{mid} {formula}（{cell_label}）"
            doc = controller.new_document(
                atoms, title=title, path=str(target), dirty=False, kind="structure",
                meta={"mp_id": mid, "formula": formula, "cell": kind, "source": "MP-cif-data",
                      "spacegroup": material.get("spacegroup"), "crystal_system": material.get("crystal_system")},
            )
            opened_title = doc.title
            lines.append(f"- 已打开为新的结构文档「{doc.title}」（可在 3D 视图查看，或继续切面 / 扩胞 / 吸附建模）。")
        except Exception as exc:  # noqa: BLE001
            lines.append(f"- ⚠ 打开为文档失败：{exc}（CIF 文件已保存，可手动打开）")
    return ok("\n".join(lines), material_id=mid, formula=formula, cell=kind, atoms=len(structure),
              cif_path=str(target), relative_path=rel, opened=bool(opened_title), doc=opened_title,
              spacegroup=material.get("spacegroup"), band_gap=material.get("band_gap"))
