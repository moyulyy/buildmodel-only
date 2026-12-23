"""智能体工具注册表：OpenAI function calling 工具定义 + 调用分发。

所有 handler 签名: handler(controller, args: dict) -> dict
返回 dict: {'ok': bool, 'message': str, 'data': ...(可选)}；消息中给 LLM 的内容会被截断。
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from typing import Any, Callable

from ..core import molecules, neb, ops, structure
from ..core.io import fixed_mask, full_formula


@dataclass
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]
    handler: Callable[[Any, dict[str, Any]], dict[str, Any]]


TOOLS: dict[str, ToolSpec] = {}


def tool(name: str, description: str, parameters: dict[str, Any] | None = None):
    def decorator(func):
        TOOLS[name] = ToolSpec(name=name, description=description, parameters=parameters or {"type": "object", "properties": {}}, handler=func)
        return func

    return decorator


def openai_tools(allowed: set[str] | None = None) -> list[dict[str, Any]]:
    """返回 OpenAI function calling 工具定义；allowed 非空时只返回允许的工具名。"""
    return [
        {"type": "function", "function": {"name": spec.name, "description": spec.description, "parameters": spec.parameters}}
        for spec in TOOLS.values()
        if allowed is None or spec.name in allowed
    ]


def ok(message: str, **data: Any) -> dict[str, Any]:
    result: dict[str, Any] = {"ok": True, "message": message}
    if data:
        result["data"] = data
    return result


def fail(message: str) -> dict[str, Any]:
    return {"ok": False, "message": message}


def execute_tool(controller, name: str, args: dict[str, Any] | None = None) -> dict[str, Any]:
    spec = TOOLS.get(name)
    if spec is None:
        return fail(f"未知工具：{name}")
    if not isinstance(args, dict):
        args = {}
    try:
        return spec.handler(controller, args)
    except Exception as exc:  # noqa: BLE001
        return fail(f"{type(exc).__name__}: {exc}")


def tool_result_for_llm(result: dict[str, Any], max_chars: int = 5000) -> str:
    text = str(result.get("message") or "")
    if not result.get("ok", False):
        text = "ERROR: " + text
    if result.get("data") is not None:
        data = result["data"]
        if isinstance(data, dict) and ("image_data_url" in data or "image_base64" in data):
            # 多模态图片由下一轮 image 消息提供，不把 base64 塞进文本上下文
            data = {k: v for k, v in data.items() if k not in ("image_data_url", "image_base64")}
        try:
            extra = json.dumps(data, ensure_ascii=False, default=str)
        except Exception:
            extra = str(data)
        text += "\n[data] " + extra
    if len(text) > max_chars:
        text = text[:max_chars] + "…（已截断）"
    return text


# --------------------------------------------------------------------------- #
# 参数解析工具
# --------------------------------------------------------------------------- #
def _s(args: dict, key: str, default: Any = None) -> Any:
    value = args.get(key, default)
    return default if value is None else value


def _float(args: dict, key: str, default: float | None = None) -> float | None:
    value = args.get(key)
    if value is None or value == "":
        return default
    return float(value)


def _int(args: dict, key: str, default: int | None = None) -> int | None:
    value = args.get(key)
    if value is None or value == "":
        return default
    return int(float(value))


def _bool(args: dict, key: str, default: bool = False) -> bool:
    value = args.get(key, default)
    if isinstance(value, str):
        return value.strip().lower() not in ("false", "0", "no", "off", "否", "不", "")
    return bool(value)


def _vec(value: Any, length: int = 3) -> list[float]:
    if value is None:
        raise ValueError("缺少向量参数")
    if isinstance(value, str):
        parts = [p for p in re.split(r"[\s,，;]+", value.strip().strip("()[]")) if p]
        nums = [float(p) for p in parts]
    elif isinstance(value, (list, tuple)):
        nums = [float(v) for v in value]
    else:
        nums = [float(value)]
    if len(nums) < length:
        nums = nums + [0.0] * (length - len(nums))
    return nums[:length]


def _indices(args: dict, key: str = "indices", natoms: int | None = None) -> list[int] | None:
    """把 1-based 的索引描述（'1-5,8' 或 [1,2]）解析为 0-based 索引列表。"""
    value = args.get(key)
    if value is None or value == "":
        return None
    if isinstance(value, str):
        text = value.strip()
        if text.lower() in ("all", "全部", "*"):
            if natoms is None:
                raise ValueError("需要原子总数才能使用 all")
            return list(range(natoms))
        return structure.parse_index_spec(text, natoms if natoms is not None else 10 ** 6)
    return structure.parse_index_spec(value, natoms if natoms is not None else 10 ** 6)


def _criteria(args: dict, natoms: int, keys: tuple[str, ...]) -> dict[str, Any]:
    """从 args 提取选择条件（indices 转为 0-based）。"""
    spec: dict[str, Any] = {}
    for key in keys:
        value = args.get(key)
        if value is None or value == "":
            continue
        if key == "indices":
            spec["indices"] = [i + 1 for i in _indices(args, "indices", natoms) or []]
        elif key in ("z_min", "z_max"):
            spec[key] = float(value)
        elif key in ("layers_from_bottom", "layers_from_top", "layers"):
            spec[key] = int(float(value))
        elif key == "elements":
            spec["elements"] = value
        elif key in ("fixed", "invert"):
            spec[key] = _bool(args, key)
    return spec


# --------------------------------------------------------------------------- #
# 结构查询 / 文件
# --------------------------------------------------------------------------- #
@tool("get_structure_info", "查看当前活动文档的结构信息（原子数、化学式、晶格参数、固定原子数、层数、厚度、真空、选中原子等）以及所有打开的文档。")
def t_get_structure_info(controller, args):
    from ..core.structure import info_text

    lines = []
    if not controller.docs:
        lines.append("当前没有打开任何结构文档。")
    else:
        for i, doc in enumerate(controller.docs):
            mark = "（当前活动）" if doc is controller.active_doc() else ""
            flag = " [未保存]" if doc.dirty else ""
            lines.append(f"文档 {i + 1}{mark}: {doc.title}{flag}，{len(doc.atoms)} 原子")
        active = controller.active_doc()
        if active is not None:
            lines.append("")
            lines.append(info_text(active.atoms, title=active.title))
            if active.frames:
                lines.append(f"NEB 帧数：{len(active.frames)}，当前第 {active.frame_index + 1} 帧")
            if controller.selection:
                sel = controller.selection
                lines.append(f"已选原子（1-based，共 {len(sel)} 个）：" + ", ".join(str(i + 1) for i in sel[:60]) + ("…" if len(sel) > 60 else ""))
    if getattr(controller, "last_matches", None):
        lm = controller.last_matches
        lines.append(f"最近一次晶格匹配结果：{len(lm.get('matches', []))} 条（UP={lm.get('up_source')}，DN={lm.get('dn_source')}）")
    return ok("\n".join(lines))


@tool("audit_model", "对当前活动文档执行模型合理性审查并返回 Markdown 审查报告：检查原子间距/重叠、成键方式与键长统计、配位数/孤立原子、吸附物内部成键/键角与锚定接触、吸附位点是否与高对称位点一致、吸附体系约束（a/b、真空、镜像距离）、slab 厚度/底部位置与固定原子等。可用 doc 指定其它已打开文档（1-based 序号或标题前缀；默认当前活动文档）。建完模型（切面/扩胞/吸附/异质结/分子等）后必须调用本工具核查并在最终回答中报告审查结论；若报告有 ❌ 问题，应先修正并重新审查。", {
    "type": "object",
    "properties": {
        "doc": {"type": "string", "description": "可选：要审查的文档序号（1-based，对应 list_docs）或标题前缀；省略则审查当前活动文档"},
    },
})
def t_audit_model(controller, args):
    try:
        target_doc = args.get("doc") if isinstance(args, dict) else None
        explicit = target_doc is not None and str(target_doc).strip() != ""
        if not explicit:
            audit_fn = getattr(controller, "audit_current_model", None)
            if callable(audit_fn):
                report = audit_fn()
            else:
                from ..core import audit as _audit

                atoms = controller.require_atoms()
                meta = {}
                doc = controller.active_doc() if hasattr(controller, "active_doc") else None
                if doc is not None:
                    meta = dict(getattr(doc, "meta", {}) or {})
                    meta.setdefault("kind", getattr(doc, "kind", "structure"))
                report = _audit.audit_structure(atoms, meta=meta)
        else:
            from ..core import audit as _audit
            from .modeling_tools import _doc_meta, _resolve_doc

            doc = _resolve_doc(controller, target_doc)
            report = _audit.audit_structure(doc.atoms, meta=_doc_meta(doc))
            title = str(getattr(doc, "title", "") or "")
            if title:
                report = dict(report)
                report["markdown"] = str(report.get("markdown") or "").replace("## 模型审查报告", f"## 模型审查报告（{title}）", 1)
    except Exception as exc:  # noqa: BLE001
        return fail(f"模型审查失败：{exc}")
    info = report.get("info") or {}
    summary = {
        "verdict": report.get("verdict"),
        "errors": report.get("errors") or [],
        "warnings": report.get("warnings") or [],
        "formula": info.get("formula"),
        "natoms": info.get("natoms"),
        "fixed": info.get("fixed"),
        "min_distance": info.get("min_distance"),
        "bonds": info.get("bonds"),
        "adsorbates": [
            {k: a.get(k) for k in ("name", "formula", "site_label", "anchor_element", "contact_distance", "surface_bonds", "constraints") if a.get(k) is not None}
            for a in (info.get("adsorbates") or [])
        ],
    }
    return {"ok": bool(report.get("ok", True)), "message": report.get("markdown") or "", "data": summary}


@tool("list_docs", "列出当前打开的文档（标题、原子数、是否修改、文件路径）。")
def t_list_docs(controller, args):
    if not controller.docs:
        return ok("当前没有打开的文档。")
    rows = []
    data = []
    for i, doc in enumerate(controller.docs):
        rows.append(f"{i + 1}. {doc.title} — {len(doc.atoms)} 原子{('（'+doc.path+'）') if doc.path else ''}{' [未保存]' if doc.dirty else ''}{' ★当前' if doc is controller.active_doc() else ''}")
        data.append({"index": i + 1, "title": doc.title, "natoms": len(doc.atoms), "path": doc.path, "dirty": doc.dirty, "active": doc is controller.active_doc()})
    return ok("\n".join(rows), docs=data)


@tool("close_document", "关闭一个或多个已打开的结构文档标签页（用于清理过多页面；关闭未保存文档会直接丢弃修改，如需保留请先 save_structure）。可用 list_docs 查看文档序号与标题。参数：indices（1-based 文档序号列表）、titles（文档标题或唯一前缀列表）、keep_current=true（关闭除当前活动文档外的全部页面）、close_all=true（关闭全部页面）、close_current=true（关闭当前页面）；不传任何条件时默认关闭当前活动文档。", {
    "type": "object",
    "properties": {
        "indices": {"type": "array", "items": {"type": "integer"}, "description": "要关闭的文档序号列表（1-based，对应 list_docs 的顺序）"},
        "titles": {"type": "array", "items": {"type": "string"}, "description": "要关闭的文档标题列表（完整标题或唯一前缀）"},
        "keep_current": {"type": "boolean", "description": "为 true 时关闭除当前活动文档外的全部文档"},
        "close_current": {"type": "boolean", "description": "关闭当前活动文档"},
        "close_all": {"type": "boolean", "description": "关闭全部文档标签页"},
    },
})
def t_close_document(controller, args):
    try:
        message = controller.op_close_documents(
            indices=args.get("indices"), titles=args.get("titles"),
            keep_current=bool(args.get("keep_current")), close_current=bool(args.get("close_current")),
            close_all=bool(args.get("close_all")),
        )
    except Exception as exc:  # noqa: BLE001
        return fail(str(exc))
    return ok(message)


@tool("list_atoms", "列出原子坐标与固定状态（序号为 1-based）。可按元素、序号范围、z 高度、层筛选。", {
    "type": "object",
    "properties": {
        "elements": {"type": "string", "description": "筛选元素，逗号分隔，如 'H,O'；留空为全部"},
        "indices": {"type": "string", "description": "1-based 序号，如 '1-10,15'"},
        "z_min": {"type": "number", "description": "最小 z 坐标（Å）"},
        "z_max": {"type": "number", "description": "最大 z 坐标（Å）"},
        "layers_from_bottom": {"type": "integer", "description": "只列底部 N 个原子层"},
        "layers_from_top": {"type": "integer", "description": "只列顶部 N 个原子层"},
        "fixed": {"type": "boolean", "description": "true 只看固定原子，false 只看自由原子"},
        "limit": {"type": "integer", "description": "最多返回条数，默认 60"},
    },
})
def t_list_atoms(controller, args):
    atoms = controller.require_atoms()
    spec = _criteria(args, len(atoms), ("indices", "elements", "z_min", "z_max", "layers_from_bottom", "layers_from_top", "fixed"))
    idx = structure.select_indices(atoms, spec)
    limit = max(1, min(400, int(_s(args, "limit", 60))))
    mask = fixed_mask(atoms)
    symbols = atoms.get_chemical_symbols()
    positions = atoms.positions
    lines = [f"{'序号':>4} {'元素':<3} {'x':>10} {'y':>10} {'z':>10}  固定"]
    for i in idx[:limit]:
        lines.append(f"{i + 1:>4} {symbols[i]:<3} {positions[i, 0]:>10.4f} {positions[i, 1]:>10.4f} {positions[i, 2]:>10.4f}  {'F' if mask[i] else 'T'}")
    if len(idx) > limit:
        lines.append(f"…… 共 {len(idx)} 个原子，仅显示前 {limit} 个")
    elif not idx:
        lines.append("（没有满足条件的原子）")
    return ok("\n".join(lines), count=len(idx), indices=[i + 1 for i in idx[:limit]])


@tool("open_structure", "打开结构文件（CIF/POSCAR/CONTCAR/XYZ 等）为新文档。path 可以是绝对路径或相对工作区目录的路径。", {
    "type": "object", "properties": {"path": {"type": "string", "description": "结构文件路径"}}, "required": ["path"],
})
def t_open_structure(controller, args):
    path = str(_s(args, "path", "")).strip()
    if not path:
        return fail("请提供文件路径")
    doc = controller.op_open(path)
    from ..core.structure import info_text

    return ok(f"已打开 {doc.title}（{len(doc.atoms)} 原子）\n" + info_text(doc.atoms), doc=doc.title, path=doc.path)


@tool("save_structure", "保存当前活动文档到文件（.vasp/POSCAR、.cif 或 .xyz）。不传 path 时保存到原路径；没有原路径时保存到工作区。", {
    "type": "object",
    "properties": {
        "path": {"type": "string", "description": "保存路径（绝对路径或相对工作区路径）；可省略"},
        "fmt": {"type": "string", "description": "格式：vasp/cif/xyz（可省略，按扩展名判断）"},
    },
})
def t_save_structure(controller, args):
    target = controller.op_save(path=_s(args, "path"), fmt=_s(args, "fmt"))
    return ok(f"已保存：{target}", path=str(target))


@tool("capture_viewer_screenshot", "截取当前 3D 结构视图（按当前视角/投影/显示样式，包括晶胞、固定原子高亮、周期镜像等）保存为 PNG，并把截图作为图像附加到下一轮对话中供多模态 LLM 直接查看分析；若当前模型不支持图像输入，会自动降级为仅返回保存路径与文字说明。需要从视觉上检查结构外观、吸附构型、成键/位点、层结构、是否重叠/异常时调用。默认保存到工作区 screenshots/view_时间戳.png。", {
    "type": "object",
    "properties": {
        "path": {"type": "string", "description": "可选：保存路径（相对于当前工作区，如 screenshots/check.png；必须位于工作区内）"},
    },
})
def t_capture_viewer_screenshot(controller, args):
    path = args.get("path")
    if path is not None:
        path = str(path).strip() or None
    try:
        result = controller.op_capture_viewer_screenshot(path)
    except Exception as exc:  # noqa: BLE001
        return fail(f"3D 视图截图失败：{exc}")
    message = str(result.get("message") or "已截取当前 3D 视图")
    data = {k: v for k, v in result.items() if k not in ("message",)}
    return ok(message, **data)


@tool("undo", "撤销当前文档的上一步建模操作。")
def t_undo(controller, args):
    msg = controller.undo()
    return ok(msg)


@tool("redo", "重做当前文档被撤销的操作。")
def t_redo(controller, args):
    msg = controller.redo()
    return ok(msg)


# --------------------------------------------------------------------------- #
# 切晶面
# --------------------------------------------------------------------------- #
@tool("list_surface_terminations", "枚举某个体相结构在给定 Miller 指数、厚度下的不同表面终端（Top 候选），返回 top 值、上下表面组成、原子数、计量比。", {
    "type": "object",
    "properties": {
        "hkl": {"type": "string", "description": "Miller 指数，如 '1 1 1'、'111'、'1 0 0'、'1 1 0'"},
        "thickness": {"type": "number", "description": "slab 厚度（Å），默认 10"},
        "vacuum": {"type": "number", "description": "真空层厚度（Å），默认 18"},
        "cap_element": {"type": "string", "description": "加帽元素（如 H），可省略"},
        "cap_faces": {"type": "string", "enum": ["both", "top", "bottom"], "description": "加帽面，默认 both"},
        "source": {"type": "string", "description": "体相来源（文档标题/序号/文件路径），默认当前文档"},
    },
    "required": ["hkl"],
})
def t_list_surface_terminations(controller, args):
    from ..core import surface

    atoms = controller.resolve_atoms(_s(args, "source"))
    hkl = surface.parse_hkl(_s(args, "hkl", "1 1 1"))
    result = surface.surface_terminations(
        atoms, hkl, thickness=float(_s(args, "thickness", 10.0)), vacuum=float(_s(args, "vacuum", 18.0)),
        cap_element=_s(args, "cap_element") or None, cap_faces=_cap_faces(_s(args, "cap_faces", "both")),
    )
    lines = [f"晶面 ({hkl[0]} {hkl[1]} {hkl[2]})：晶面周期 H={result['period']} Å，实际厚度 {result['thickness']} Å，共 {len(result['terminations'])} 个不同终端："]
    for i, item in enumerate(result["terminations"], start=1):
        lines.append(f"  终端 {i}: top={item['top']:.4f}，{item['termination']}，{item['n_atoms']} 原子，化学计量比={'×' + str(item['stoichiometry']) if item['stoichiometry'] else '非整数倍'}")
    return ok("\n".join(lines), period=result["period"], thickness=result["thickness"], terminations=result["terminations"])


def _cap_faces(value: Any) -> tuple[str, ...]:
    text = str(value or "both").strip().lower()
    if text in ("top",):
        return ("top",)
    if text in ("bottom",):
        return ("bottom",)
    if text in ("none", "neither", "off", "不加帽"):
        return ()
    return ("top", "bottom")


def _hkl_text(hkl: Any) -> str:
    from ..core.surface import parse_hkl

    triple = parse_hkl(hkl)
    return f"({triple[0]} {triple[1]} {triple[2]})"


@tool("cleave_surface", "从体相结构按 Miller 指数切出表面 slab（新文档，原体相保留）。支持厚度、真空、Top 终端、面内 U×V 超胞、加帽（如 H）、固定底部层数。默认 thickness=10 Å, vacuum=18 Å, top=0, 1×1。切出的 slab 自动放在晶胞底部：slab 最低原子距晶胞底面（z=0）约 2 Å，真空位于 slab 上方；默认 18 Å 可保证 c 方向真空 ≥ 15 Å（吸附体系硬性要求）。", {
    "type": "object",
    "properties": {
        "hkl": {"type": "string", "description": "Miller 指数，如 '1 1 1'、'111'、'1 1 0'、'0 0 1'"},
        "thickness": {"type": "number", "description": "slab 厚度（Å），默认 10"},
        "vacuum": {"type": "number", "description": "真空层厚度（Å），默认 18"},
        "top": {"type": "number", "description": "顶部切面位置（晶面周期 H 为单位，可任意实数，等价于 mod 1），默认 0"},
        "supercell_u": {"type": "integer", "description": "面内 U 方向超胞，默认 1"},
        "supercell_v": {"type": "integer", "description": "面内 V 方向超胞，默认 1"},
        "cap_element": {"type": "string", "description": "加帽元素（如 'H'）；不加帽可省略"},
        "cap_faces": {"type": "string", "enum": ["both", "top", "bottom", "none"], "description": "加帽面，默认 both"},
        "fix_layers": {"type": "integer", "description": "固定底部原子层数（写入 Selective dynamics），默认 0"},
        "engine": {"type": "string", "enum": ["ms", "pymatgen"], "description": "表面网格引擎，默认 ms（Material Studio 规则）"},
        "termination_index": {"type": "integer", "description": "选择第几个表面终端（1-based，先用 list_surface_terminations 查看）；省略时按 top 切单个"},
        "source": {"type": "string", "description": "体相来源（文档标题/序号/文件路径），默认当前文档"},
    },
    "required": ["hkl"],
})
def t_cleave_surface(controller, args):
    hkl = _hkl_text(_s(args, "hkl", "1 1 1"))
    atoms = controller.resolve_atoms(_s(args, "source"))
    term_index = _int(args, "termination_index")
    doc, result = controller.op_cleave(
        atoms, hkl,
        thickness=float(_s(args, "thickness", 10.0)),
        vacuum=float(_s(args, "vacuum", 18.0)),
        top=float(_s(args, "top", 0.0)),
        supercell=(int(_s(args, "supercell_u", 1) or 1), int(_s(args, "supercell_v", 1) or 1)),
        cap_element=(_s(args, "cap_element") or None),
        cap_faces=_cap_faces(_s(args, "cap_faces", "both")),
        fix_layers=int(_s(args, "fix_layers", 0) or 0),
        engine=str(_s(args, "engine", "ms")),
        all_terminations=term_index is not None,
        termination_index=(term_index - 1) if term_index else 0,
    )
    slab = result["slabs"][result["chosen_index"]]
    mesh = result["mesh"]
    lines = [
        f"已切出 {doc.title}：{slab['n_atoms']} 原子，厚度 {slab['thickness']:.3f} Å，真空 {float(_s(args, 'vacuum', 18.0)):.1f} Å，"
        f"终端 {slab['termination']}，固定底层 {slab['fixed']} 个原子。",
        f"晶面 ({mesh.get('hkl', [0, 0, 0])[0]} {mesh.get('hkl', [0, 0, 0])[1]} {mesh.get('hkl', [0, 0, 0])[2]})：d={mesh.get('d', 0):.4f} Å，H={mesh.get('H', 0):.4f} Å，"
        f"Surface U=({ ' '.join(mesh.get('u_text') or []) }), V=({ ' '.join(mesh.get('v_text') or []) })，面内 {_s(args, 'supercell_u', 1)}×{_s(args, 'supercell_v', 1)}。",
    ]
    if result.get("auto_top_adjust"):
        adj = result["auto_top_adjust"]
        lines.append(f"注：为保持原胞化学计量比，Top 已自动从 {adj[0]:.4f} 微调到 {adj[1]:.4f}。")
    if term_index is not None:
        total = len(result["slabs"])
        lines.append(f"当前选用第 {term_index} 个终端（枚举得到 {total} 个不同终端）。")
    return ok("\n".join(lines), doc=doc.title, mesh=mesh, n_atoms=slab["n_atoms"], termination=slab["termination"])


# --------------------------------------------------------------------------- #
# 晶格 / 超胞
# --------------------------------------------------------------------------- #
@tool("build_supercell", "对当前文档构建超胞（a×b×c 整数倍扩胞，可撤销）。", {
    "type": "object",
    "properties": {
        "a": {"type": "integer", "description": "a 方向倍数，默认 1"},
        "b": {"type": "integer", "description": "b 方向倍数，默认 1"},
        "c": {"type": "integer", "description": "c 方向倍数，默认 1"},
    },
})
def t_build_supercell(controller, args):
    atoms = controller.require_atoms()
    a, b, c = int(_s(args, "a", 1)), int(_s(args, "b", 1)), int(_s(args, "c", 1))
    if a == 1 and b == 1 and c == 1:
        return fail("超胞倍数至少一个方向大于 1（例如 a=2, b=2, c=1）")
    msg = controller.op_supercell((a, b, c))
    return ok(msg)


@tool("modify_lattice", "修改当前文档的晶格参数（a/b/c 长度 Å，α/β/γ 角度°）。keep_fracs=true 时分数坐标不变（原子随晶格一起变形），false 时保持笛卡尔位置。", {
    "type": "object",
    "properties": {
        "a": {"type": "number"}, "b": {"type": "number"}, "c": {"type": "number"},
        "alpha": {"type": "number"}, "beta": {"type": "number"}, "gamma": {"type": "number"},
        "keep_fracs": {"type": "boolean", "description": "默认 true"},
    },
})
def t_modify_lattice(controller, args):
    params = {k: _float(args, k) for k in ("a", "b", "c", "alpha", "beta", "gamma")}
    if all(v is None for v in params.values()):
        return fail("请至少提供一个要修改的晶格参数（a/b/c/alpha/beta/gamma）")
    msg = controller.op_modify_lattice(keep_fracs=_bool(args, "keep_fracs", True), **params)
    return ok(msg)


@tool("redefine_lattice", "按 3×3 整数矩阵重定义当前文档的晶格矢量：new_cell = M × old_cell（每行是新矢量在旧 a/b/c 下的组合）。可选重新取向（a 沿 X、b 在 XY 平面）。", {
    "type": "object",
    "properties": {
        "matrix": {"type": "array", "items": {"type": "array", "items": {"type": "number"}}, "description": "3×3 整数矩阵，如 [[1,0,0],[0,1,0],[0,0,1]]"},
        "reorient": {"type": "boolean", "description": "重定义后是否重新取向，默认 true"},
    },
    "required": ["matrix"],
})
def t_redefine_lattice(controller, args):
    matrix = _s(args, "matrix")
    if matrix is None:
        return fail("需要提供 3×3 整数矩阵 matrix")
    msg = controller.op_redefine_lattice(matrix, reorient=_bool(args, "reorient", True))
    return ok(msg)


@tool("suggest_reduced_matrix", "返回当前文档对应的 Niggli 约化胞整数变换矩阵（用于 redefine_lattice 的 Suggest）。")
def t_suggest_matrix(controller, args):
    from ..core import surface

    atoms = controller.require_atoms()
    matrix = surface.suggest_reduced_matrix(atoms)
    return ok("Niggli 约化建议矩阵：\n" + "\n".join("  " + " ".join(f"{int(v):>3d}" for v in row) for row in matrix), matrix=matrix)


@tool("flip_vacuum", "翻转当前文档的真空层方向：分数坐标 x → 1−x。axes 可取 'a'、'b'、'c' 的组合，默认 'c'。", {
    "type": "object", "properties": {"axes": {"type": "string", "description": "如 'c' 或 'ab' 或 'a,b,c'，默认 c"}},
})
def t_flip_vacuum(controller, args):
    msg = controller.op_flip_vacuum(str(_s(args, "axes", "c")))
    return ok(msg)


@tool("center_slab", "沿 c 轴把 slab 居中（两端真空相等）；给定 vacuum 时同时把两端真空总和设为该值（Å）。", {
    "type": "object", "properties": {"vacuum": {"type": "number", "description": "可选：新的真空层总厚度（Å）"}},
})
def t_center_slab(controller, args):
    msg = controller.op_center_slab(_float(args, "vacuum"))
    return ok(msg)


@tool("orient_standard", "把当前 slab 刚体旋转到标准表面取向：表面法向（c 轴）沿 +Z，a 沿 +X 或 b 沿 Y。")
def t_orient_standard(controller, args):
    return ok(controller.op_orient_standard())


# --------------------------------------------------------------------------- #
# 分子 / 吸附
# --------------------------------------------------------------------------- #
@tool("list_molecules", "列出离线/吸附物模板库中可用的常见小分子与吸附物名称（如 H2O、CO、C6H6、CH3OH、NH3、C5H5N 等）；任意其它分子可用 build_molecule 由 LLM 生成。")
def t_list_molecules(controller, args):
    lib = molecules.library_names()
    aliases = sorted({k for k in molecules.MOLECULE_ALIASES if any("\u4e00" <= ch <= "\u9fff" for ch in k)})
    return ok("本地模板（离线可用）：" + ", ".join(lib) + "\n支持的中文名：" + "、".join(aliases[:80]))


@tool("build_molecule", "生成孤立分子并放入带真空的盒子（新文档）。参考 MK-MOLE：由 LLM 流式推理生成 VASP5 POSCAR（支持分子式、名称、SMILES、结构文件 molfile/SDF/MOL/XYZ/PDB、补充说明），自动解析校验、居中、必要时关闭思考重试；未配置 LLM 时回退本地常见小分子模板。也可直接给手动坐标 atoms_text。", {
    "type": "object",
    "properties": {
        "query": {"type": "string", "description": "简化输入：分子名称/化学式/元素/SMILES，如 '苯'、'C9H8O4'、'阿司匹林'、'C1=CC=CC=C1'"},
        "formula": {"type": "string", "description": "分子式（可选，如 C9H8O4、C6H6）"},
        "name": {"type": "string", "description": "分子名称（可选，如 苯、阿司匹林）"},
        "english_name": {"type": "string", "description": "英文名称（可选）"},
        "cas": {"type": "string", "description": "CAS 号（可选，如 50-78-2；仅作为建模参考信息）"},
        "smiles": {"type": "string", "description": "SMILES 结构式（可选，优先级高于名称/分子式）"},
        "description": {"type": "string", "description": "补充说明（电荷、构型、官能团要求等，可选）"},
        "molfile": {"type": "string", "description": "结构文件文本（SDF / MOL / XYZ / PDB，可选，优先级最高）"},
        "atoms_text": {"type": "string", "description": "可选：手动原子坐标，每行 '元素 x y z'（跳过 LLM，直接使用）"},
        "vacuum": {"type": "number", "description": "真空层厚度（Å），默认 10"},
    },
})
def t_build_molecule(controller, args):
    payload = {
        "formula": str(_s(args, "formula") or "").strip(),
        "name": str(_s(args, "name") or "").strip(),
        "english_name": str(_s(args, "english_name") or "").strip(),
        "cas": str(_s(args, "cas") or "").strip(),
        "description": str(_s(args, "description") or "").strip(),
        "smiles": str(_s(args, "smiles") or "").strip(),
        "molfile": str(_s(args, "molfile") or "").strip(),
    }
    query = _s(args, "query")
    if query and not any(payload.values()):
        payload = molecules.query_to_payload(str(query))
    if not query and payload.get("name"):
        query = payload["name"]
    if not query and not any(payload.values()) and not _s(args, "atoms_text"):
        return fail("请提供分子名称 query、分子式 formula、SMILES 或手动坐标 atoms_text")
    doc, meta = controller.op_build_molecule(
        query, _s(args, "atoms_text"), vacuum=float(_s(args, "vacuum", 10.0) or 10.0), payload=payload,
    )
    lines = [f"已生成分子 {doc.title}：{meta['natoms']} 原子（{meta.get('formula', '')}），盒子 {' × '.join(str(v) for v in meta['cell'])} Å。"]
    if meta.get("note"):
        lines.append(meta["note"])
    for warning in meta.get("warnings") or []:
        lines.append("⚠ " + warning)
    return ok("\n".join(lines), doc=doc.title, meta={k: v for k, v in meta.items() if k not in ("reasoning", "reply", "poscar")})


@tool("find_adsorption_sites", "识别当前 slab 表面的高对称吸附位点（ontop / bridge / fcc / hcp / hollow4 四重空位），返回序号、面内分数坐标与表面笛卡尔坐标，并给出吸附体系约束检查（a/b ≥ 10 Å，特殊 8–10 Å 可接受但不得 <8 Å；c 方向真空 ≥ 15 Å）。位点按类型（ontop → bridge → hollow）分组，同类型内**靠近晶胞中心优先**排序（默认第 1 个位点在表面中部，避免分子跨晶胞边界）；add_adsorbate 的 site_index 即对应此列表中的序号（1-based，按相同 site 类型筛选后的序号）。", {
    "type": "object",
    "properties": {
        "kind": {"type": "string", "description": "位点类型筛选：all / ontop / bridge / hollow / fcc / hcp / hollow4，默认 all"},
        "limit": {"type": "integer", "description": "最多列出多少个，默认 30"},
    },
})
def t_find_sites(controller, args):
    sites = controller.op_find_sites(str(_s(args, "kind", "all")))
    kind = str(_s(args, "kind", "all"))
    limit = max(1, min(200, int(_s(args, "limit", 30))))
    from ..core import adsorb as _adsorb

    bare_fn = getattr(controller, "bare_substrate_atoms", None)
    substrate_atoms = bare_fn() if callable(bare_fn) else controller.require_atoms()
    checks = _adsorb.surface_adsorption_checks(substrate_atoms)
    metrics = checks["metrics"]
    lines = [
        f"表面几何：a={metrics['a']:.3f} Å，b={metrics['b']:.3f} Å，γ={metrics['gamma']:.2f}°，c={metrics['c']:.3f} Å，"
        f"slab 厚度 {metrics['thickness']:.3f} Å，c 方向真空层 {metrics['vacuum']:.3f} Å。",
    ]
    if checks["ok"] and not checks["warnings"]:
        lines.append("吸附体系约束：✓ a/b ≥ 10 Å、真空 ≥ 15 Å 均满足（放置后还会检查吸附物与周期镜像距离 > 5 Å）。")
    elif checks["ok"]:
        lines.append("吸附体系约束：⚠ 可放置但存在提示：" + "；".join(checks["warnings"]))
    else:
        lines.append("吸附体系约束：✗ 当前表面不能直接放置吸附物，请先修正：" + "；".join(checks["errors"]))
    lines.append(f"当前表面共找到 {len(sites)} 个「{kind}」位点（按此列表序号作为 site_index，1-based；同类型按靠近晶胞中心优先）：")
    for i, site in enumerate(sites[:limit], start=1):
        pos = site["position"]
        lines.append(
            f"  #{i} {site['label']} (type={site['type']}, 配位 {site['coordination']}): frac=({site['frac'][0]:.4f}, {site['frac'][1]:.4f}), "
            f"pos=({pos[0]:.3f}, {pos[1]:.3f}, {pos[2]:.3f})"
        )
    if len(sites) > limit:
        lines.append(f"…… 共 {len(sites)} 个，仅列出前 {limit} 个")
    return ok("\n".join(lines), count=len(sites), sites=[{k: v for k, v in s.items() if k != "position"} | {"position": s["position"]} for s in sites[:limit]])


@tool("add_adsorbate", "在当前 slab 表面放置吸附物（分子或单原子）。先确定位点（ontop/bridge/hollow/fcc/hcp/hollow4 或直接给 position 绝对笛卡尔坐标 / frac_position 面内分数 [fx,fy]）。默认 ontop 第 1 个位点（已按靠近晶胞中心优先排序），高度 2.0 Å。常见吸附物：CO、CO2、H、O、OH、H2O、CHO（甲酰基，同 HCO）、COOH（羧基）、OCCHO（C2 中间体 O=C–C(=O)H）、CH3、CH3O、CH3OH、CH2、CH、NH2、NO 等；CO* + CHO* 共吸附请分两次调用（如先 CO 再 CHO）。同核双原子 H2/O2/N2 默认侧躺平行于表面；CH3OH 等以锚定原子（O/N/S/C）朝下竖直放置。必须满足吸附体系约束，否则工具会拒绝并说明原因：① 表面面内 a、b ≥ 10 Å（特殊情况 8–10 Å 可放行并警告，<8 Å 不允许）；② c 方向真空层 ≥ 15 Å；③ 吸附物与其周期镜像吸附物种的最近距离 > 5 Å。不满足时先 build_supercell 扩大面内超胞、center_slab(vacuum=18) 增加真空后再放置。", {
    "type": "object",
    "properties": {
        "species": {"type": "string", "description": "吸附物名称/化学式/元素符号，如 'CO'、'H'、'OH'、'H2O'、'CHO'、'COOH'、'OCCHO'、'CH3OH'、'Pt'；可带或不带前导 '*'"},
        "site": {"type": "string", "description": "位点类型：ontop / bridge / hollow / fcc / hcp / hollow4 / all（配合 site_index），默认 ontop"},
        "site_index": {"type": "integer", "description": "该类型位点的序号（1-based，find_adsorption_sites 列表中的序号；同类型靠近晶胞中心优先），默认 1"},
        "height": {"type": "number", "description": "锚定原子到顶层原子平均平面的法向高度（Å），默认 2.0；使用 position 指定绝对坐标时忽略此参数"},
        "offset": {"type": "array", "items": {"type": "number"}, "description": "可选：面内偏移 [dx, dy]（Å），沿 a 方向与 a×n 方向"},
        "rotation": {"type": "array", "items": {"type": "number"}, "description": "可选：绕锚定原子的欧拉角 [rx, ry, rz]（度）"},
        "orient": {"type": "string", "enum": ["auto", "native"], "description": "取向：auto（默认，按分子形状自动摆放）/ native（保持原始取向）"},
        "anchor": {"type": "string", "description": "可选：指定锚定元素（如 CO 用 'C'、水用 'O'）；默认自动"},
        "atoms_text": {"type": "string", "description": "可选：自定义吸附物坐标，每行 '元素 x y z'"},
        "position": {"type": "array", "items": {"type": "number"}, "description": "可选：锚定原子的绝对笛卡尔坐标 [x,y,z]（直接作为锚定原子位置，不再叠加 height；此时忽略 site/site_index）"},
        "frac_position": {"type": "array", "items": {"type": "number"}, "description": "可选：面内分数坐标 [fx, fy]，可带第三分量作为相对顶层平面的额外高度偏移（仍叠加 height）"},
    },
})
def t_add_adsorbate(controller, args):
    species = _s(args, "species")
    atoms_text = _s(args, "atoms_text")
    if not species and not atoms_text:
        return fail("请提供吸附物 species 或坐标 atoms_text")
    sites = controller.op_find_sites(str(_s(args, "site", "ontop")))
    site_kind = str(_s(args, "site", "ontop"))
    site_index = int(_s(args, "site_index", 1) or 1)
    if args.get("position") is None and args.get("frac_position") is None:
        if not sites:
            return fail(f"当前表面没有找到类型为「{site_kind}」的吸附位点")
        if not (1 <= site_index <= len(sites)):
            return fail(f"site_index={site_index} 超出范围：类型「{site_kind}」共有 {len(sites)} 个位点（1-based）")
    try:
        info = controller.op_add_adsorbate(
            species=species, site=site_kind, site_index=site_index - 1,
            height=float(_s(args, "height", 2.0)), offset=_vec(_s(args, "offset", [0.0, 0.0]), 2),
            rotation=_vec(_s(args, "rotation", [0.0, 0.0, 0.0]), 3), orient=str(_s(args, "orient", "auto")),
            anchor=_s(args, "anchor"), atoms_text=atoms_text,
            position=_s(args, "position"), frac_position=_s(args, "frac_position"),
        )
    except ValueError as exc:
        return fail(str(exc))
    site = info["site"]
    added = info["added_indices"]
    lines = [
        f"已在当前表面放置 {info['name']}（{info['formula']}，{info['n_added']} 个原子）→ 位点 {site['label']}，"
        f"锚定原子 {info['anchor_element']}，高度 {info['height']:.2f} Å。新增原子序号（1-based）："
        + ", ".join(str(i + 1) for i in added) + "。"
    ]
    if info.get("warning"):
        lines.append("提示/警告：" + info["warning"])
    check = info.get("adsorption_check") or {}
    if check:
        lines.append(
            f"吸附体系校验通过：表面 a={check['metrics']['a']:.3f} Å，b={check['metrics']['b']:.3f} Å，真空 {check['metrics']['vacuum']:.3f} Å，"
            f"吸附物与周期镜像最近距离 {check.get('image_distance', 0):.3f} Å（> 5 Å）。"
        )
    return ok("\n".join(lines), added_indices=[i + 1 for i in added], site=site, total_atoms=info["total_atoms"],
              adsorption_check={k: v for k, v in (info.get("adsorption_check") or {}).items() if k != "metrics"} | {"metrics": (info.get("adsorption_check") or {}).get("metrics")})


# --------------------------------------------------------------------------- #
# 原子编辑
# --------------------------------------------------------------------------- #
@tool("add_atom", "在当前文档中添加一个原子（可撤销）。position 为笛卡尔坐标 [x,y,z]；frac=true 时为分数坐标。", {
    "type": "object",
    "properties": {
        "symbol": {"type": "string", "description": "元素符号，如 H、O、Pt"},
        "position": {"type": "array", "items": {"type": "number"}, "description": "坐标 [x, y, z]（Å）"},
        "frac": {"type": "boolean", "description": "position 是否为分数坐标，默认 false"},
    },
    "required": ["symbol", "position"],
})
def t_add_atom(controller, args):
    index, msg = controller.op_add_atom(str(_s(args, "symbol", "")), _vec(_s(args, "position"), 3), frac=_bool(args, "frac", False))
    return ok(msg, index=index + 1)


@tool("delete_atoms", "删除当前文档中满足条件的原子（可撤销）。可用条件：indices（1-based 序号）、elements（元素）、z_min/z_max、layers_from_bottom/layers_from_top、fixed、invert。至少提供一个条件。", {
    "type": "object",
    "properties": {
        "indices": {"type": "string", "description": "1-based 序号，如 '3' 或 '1-5,8'"},
        "elements": {"type": "string", "description": "元素符号，如 'H' 或 'O,H'"},
        "z_min": {"type": "number"}, "z_max": {"type": "number"},
        "layers_from_bottom": {"type": "integer"}, "layers_from_top": {"type": "integer"},
        "fixed": {"type": "boolean", "description": "true 只删固定原子；false 只删自由原子"},
        "invert": {"type": "boolean", "description": "反选"},
    },
})
def t_delete_atoms(controller, args):
    atoms = controller.require_atoms()
    keys = ("indices", "elements", "z_min", "z_max", "layers_from_bottom", "layers_from_top", "fixed")
    if not any(args.get(k) not in (None, "") for k in keys):
        return fail("请提供删除条件（indices / elements / z_min / z_max / layers_from_bottom / layers_from_top / fixed）")
    spec = _criteria(args, len(atoms), keys)
    if _bool(args, "invert", False):
        spec["invert"] = True
    idx = structure.select_indices(atoms, spec)
    if not idx:
        return fail("没有满足条件的原子")
    if len(idx) >= len(atoms):
        return fail(f"该条件会删除全部 {len(atoms)} 个原子，已取消。如确实要清空请先明确指定空结构来源。")
    msg = controller.op_delete_atoms(idx)
    return ok(msg, deleted=len(idx))


@tool("modify_atoms", "修改当前文档中原子：替换元素（new_element）、设置坐标（position，仅单个原子；或多原子时用 delta 平移）或按 delta 向量平移选中原子（可撤销）。选择条件：indices（1-based）/ elements / z_min / z_max / layers_from_bottom / layers_from_top / fixed。", {
    "type": "object",
    "properties": {
        "indices": {"type": "string", "description": "1-based 序号，如 '3' 或 '1-5,8'"},
        "elements": {"type": "string", "description": "当前元素筛选，如 'H' 或 'Cu,O'"},
        "z_min": {"type": "number"}, "z_max": {"type": "number"},
        "layers_from_bottom": {"type": "integer"}, "layers_from_top": {"type": "integer"},
        "fixed": {"type": "boolean"},
        "new_element": {"type": "string", "description": "替换成的新元素符号，如 'N'、'Pt'"},
        "position": {"type": "array", "items": {"type": "number"}, "description": "新坐标 [x,y,z]（仅选中单个原子时）"},
        "delta": {"type": "array", "items": {"type": "number"}, "description": "相对平移向量 [dx,dy,dz]（Å）"},
        "frac": {"type": "boolean", "description": "position/delta 是否为分数坐标，默认 false"},
    },
})
def t_modify_atoms(controller, args):
    atoms = controller.require_atoms()
    keys = ("indices", "elements", "z_min", "z_max", "layers_from_bottom", "layers_from_top", "fixed")
    if not any(args.get(k) not in (None, "") for k in keys):
        return fail("请提供选择条件（indices / elements / z_min / z_max / layers / fixed）")
    spec = _criteria(args, len(atoms), keys)
    idx = structure.select_indices(atoms, spec)
    if not idx:
        return fail("没有满足条件的原子")
    if _s(args, "new_element") is None and _s(args, "position") is None and _s(args, "delta") is None:
        return fail("请提供要修改的内容（new_element / position / delta）")
    if _s(args, "position") is not None and len(idx) != 1:
        return fail(f"position 只能用于单个原子，但条件选中了 {len(idx)} 个原子；多原子请用 delta 平移")
    msg = controller.op_modify_atoms(
        idx, element=_s(args, "new_element"), position=_s(args, "position"), delta=_s(args, "delta"),
        frac=_bool(args, "frac", False),
    )
    return ok(msg, count=len(idx), indices=[i + 1 for i in idx[:40]])


@tool("fix_atoms", "固定当前文档中的原子（写入 Selective dynamics 的 F F F）。可按底部/顶部原子层数（layers + side）、高度（z_min/z_max）、序号（indices）、元素（elements）或其组合。", {
    "type": "object",
    "properties": {
        "layers": {"type": "integer", "description": "从底部或顶部数固定 N 个原子层"},
        "side": {"type": "string", "enum": ["bottom", "top"], "description": "layers 的方向，默认 bottom"},
        "z_min": {"type": "number", "description": "固定 z ≥ z_min 的原子（Å）"},
        "z_max": {"type": "number", "description": "固定 z ≤ z_max 的原子（Å）"},
        "indices": {"type": "string", "description": "1-based 序号，如 '1-10'"},
        "elements": {"type": "string", "description": "固定指定元素，如 'Cu'"},
        "tol": {"type": "number", "description": "层间距容差（Å），默认 0.35"},
    },
})
def t_fix_atoms(controller, args):
    atoms = controller.require_atoms()
    spec: dict[str, Any] = {}
    if _s(args, "layers") is not None:
        spec["layers"] = int(float(_s(args, "layers")))
        spec["side"] = str(_s(args, "side", "bottom"))
        spec["tol"] = float(_s(args, "tol", structure.DEFAULT_LAYER_TOL))
    if _s(args, "z_min") is not None:
        spec["z_min"] = float(_s(args, "z_min"))
    if _s(args, "z_max") is not None:
        spec["z_max"] = float(_s(args, "z_max"))
    if _s(args, "indices") not in (None, ""):
        idx = _indices(args, "indices", len(atoms))
        spec["indices"] = [i + 1 for i in idx or []]
    if _s(args, "elements"):
        spec["elements"] = str(_s(args, "elements"))
    if not spec:
        return fail("请指定固定条件（layers / z_min / z_max / indices / elements）")
    count = controller.op_fix(spec, fixed=True)
    return ok(f"已固定 {count} 个原子（F F F）。", fixed=count)


@tool("unfix_atoms", "取消固定当前文档中的原子（恢复 T T T）。不传条件时取消全部固定。", {
    "type": "object",
    "properties": {
        "indices": {"type": "string", "description": "1-based 序号，如 '1-10'"},
        "elements": {"type": "string", "description": "只取消该元素的固定"},
        "layers": {"type": "integer", "description": "取消底部/顶部 N 层固定，配合 side"},
        "side": {"type": "string", "enum": ["bottom", "top"]},
    },
})
def t_unfix_atoms(controller, args):
    atoms = controller.require_atoms()
    if not any(args.get(k) not in (None, "") for k in ("indices", "elements", "layers")):
        count = controller.op_unfix(None)
        return ok(f"已取消全部固定，共 {count} 个原子恢复自由（T T T）。", unfixed=count)
    spec: dict[str, Any] = {}
    if _s(args, "indices") not in (None, ""):
        idx = _indices(args, "indices", len(atoms))
        spec["indices"] = [i + 1 for i in idx or []]
    if _s(args, "elements"):
        spec["elements"] = str(_s(args, "elements"))
    if _s(args, "layers") is not None:
        spec["layers"] = int(float(_s(args, "layers")))
        spec["side"] = str(_s(args, "side", "bottom"))
    idx = ops.fixed_indices_from_spec(atoms, spec)
    count = controller.op_unfix(idx)
    return ok(f"已取消固定 {count} 个原子（恢复 T T T）。", unfixed=count)


@tool("select_atoms", "按条件高亮选中原子（3D 视图与原子表同步）。条件：indices（1-based）/ elements / z_min / z_max / layers_from_bottom / layers_from_top / fixed / invert。不带条件则选中全部。", {
    "type": "object",
    "properties": {
        "indices": {"type": "string"}, "elements": {"type": "string"},
        "z_min": {"type": "number"}, "z_max": {"type": "number"},
        "layers_from_bottom": {"type": "integer"}, "layers_from_top": {"type": "integer"},
        "fixed": {"type": "boolean"}, "invert": {"type": "boolean"},
    },
})
def t_select_atoms(controller, args):
    atoms = controller.require_atoms()
    keys = ("indices", "elements", "z_min", "z_max", "layers_from_bottom", "layers_from_top", "fixed")
    spec = _criteria(args, len(atoms), keys)
    if _bool(args, "invert", False):
        spec["invert"] = True
    idx = structure.select_indices(atoms, spec)
    controller.op_select(idx)
    if not idx:
        return ok("没有满足条件的原子")
    preview = ", ".join(str(i + 1) for i in idx[:40]) + ("…" if len(idx) > 40 else "")
    return ok(f"已选中 {len(idx)} 个原子（1-based）：{preview}", count=len(idx), indices=[i + 1 for i in idx])


@tool("clear_selection", "清除当前原子选择高亮。")
def t_clear_selection(controller, args):
    controller.op_select([])
    return ok("已清除选择。")


# --------------------------------------------------------------------------- #
# 变换 / 切分
# --------------------------------------------------------------------------- #
@tool("translate_structure", "平移当前文档：给 vector [dx,dy,dz]（笛卡尔，frac=true 时分数坐标），或用 axis('x'/'y'/'z'/'a'/'b'/'c') + distance。可选 indices（1-based）只平移选中原子；wrap=true 把平移后原子折回晶胞。", {
    "type": "object",
    "properties": {
        "vector": {"type": "array", "items": {"type": "number"}, "description": "平移向量 [dx, dy, dz]"},
        "axis": {"type": "string", "description": "平移方向 x/y/z 或 a/b/c（晶格矢量方向）"},
        "distance": {"type": "number", "description": "沿 axis 的距离（Å）"},
        "frac": {"type": "boolean", "description": "vector 是否为分数坐标（仅 vector 时有意义），默认 false"},
        "indices": {"type": "string", "description": "可选：仅平移这些原子（1-based）"},
        "wrap": {"type": "boolean", "description": "平移后是否折回晶胞，默认 false"},
    },
})
def t_translate(controller, args):
    atoms = controller.require_atoms()
    indices = _indices(args, "indices", len(atoms)) if _s(args, "indices") not in (None, "") else None
    vector = _s(args, "vector")
    axis = _s(args, "axis")
    if vector is None and not axis:
        return fail("请提供 vector 或 axis+distance")
    msg = controller.op_translate(
        vector=_vec(vector, 3) if vector is not None else None, axis=axis, distance=float(_s(args, "distance", 0.0) or 0.0),
        frac=_bool(args, "frac", False), indices=indices, wrap=_bool(args, "wrap", False),
    )
    return ok(msg)


@tool("rotate_structure", "旋转当前文档：绕 axis（'x'/'y'/'z' 或 'a'/'b'/'c' 晶格轴 或 [u,v,w] 向量）旋转 angle 度。整体旋转默认同时旋转晶胞；给定 indices（1-based）时只旋转选中原子（默认绕其质心）。", {
    "type": "object",
    "properties": {
        "angle": {"type": "number", "description": "旋转角度（度）"},
        "axis": {"type": "string", "description": "旋转轴：x / y / z / a / b / c，或 'u v w' 向量，默认 z"},
        "center": {"type": "string", "description": "旋转中心：省略（整体绕原点 / 局部绕质心）、'centroid'、'cell'（晶胞中心）、'origin' 或 'x y z' 坐标"},
        "indices": {"type": "string", "description": "可选：仅旋转选中的原子（1-based）"},
        "rotate_cell": {"type": "boolean", "description": "是否同时旋转晶格，整体旋转默认 true，局部默认 false"},
    },
    "required": ["angle"],
})
def t_rotate(controller, args):
    atoms = controller.require_atoms()
    indices = _indices(args, "indices", len(atoms)) if _s(args, "indices") not in (None, "") else None
    axis: Any = _s(args, "axis", "z") or "z"
    axis_text = str(axis).strip().lower()
    if axis_text in ("x", "y", "z", "a", "b", "c"):
        axis_value: Any = axis_text
    else:
        try:
            axis_value = _vec(axis, 3)
        except Exception as exc:  # noqa: BLE001
            return fail(f"无法识别的旋转轴：{axis}（{exc}）")
    center = _s(args, "center")
    if isinstance(center, (list, tuple)):
        center_value: Any = [float(v) for v in center]
    elif isinstance(center, str) and center.strip() and center.strip().lower() not in ("centroid", "cell", "center", "cell_center", "origin"):
        try:
            center_value = _vec(center, 3)
        except Exception as exc:  # noqa: BLE001
            return fail(f"无法识别的旋转中心：{center}（{exc}）")
    else:
        center_value = center if center else None
    rotate_cell = _bool(args, "rotate_cell") if args.get("rotate_cell") is not None else None
    msg = controller.op_rotate(float(_s(args, "angle", 0.0)), axis=axis_value, center=center_value, indices=indices, rotate_cell=rotate_cell)
    return ok(msg)


@tool("split_structure", "切分当前文档为多个新文档：fixed（按固定/自由 T/F 切成 A_fixed、B_free、AB_all）、layers（按原子层数平分 parts 份或按 cuts 高度切）、fragments（按共价键连通分量切成分子/片段）、species（按元素）、indices（选中的原子与其余）。", {
    "type": "object",
    "properties": {
        "mode": {"type": "string", "enum": ["fixed", "layers", "fragments", "species", "indices"], "description": "切分模式，默认 fixed"},
        "parts": {"type": "integer", "description": "layers 模式：分成几份（默认 2）"},
        "cuts": {"type": "array", "items": {"type": "number"}, "description": "layers 模式：z 高度分割点列表（Å）"},
        "indices": {"type": "string", "description": "indices 模式：1-based 序号，如 '1-10'"},
        "mult": {"type": "number", "description": "fragments 模式：成键判断半径倍数，默认 1.15"},
        "save": {"type": "boolean", "description": "是否同时把各片段写出到工作区 split/ 目录，默认 false"},
    },
})
def t_split(controller, args):
    atoms = controller.require_atoms()
    mode = str(_s(args, "mode", "fixed")).lower()
    params: dict[str, Any] = {}
    if _s(args, "parts") is not None:
        params["parts"] = int(float(_s(args, "parts")))
    if _s(args, "cuts"):
        cuts = _s(args, "cuts")
        params["cuts"] = [float(v) for v in (cuts if isinstance(cuts, list) else re.split(r"[,，\s]+", str(cuts).strip())) if v != ""]
    if _s(args, "indices") not in (None, ""):
        params["indices"] = _indices(args, "indices", len(atoms))
    params["mult"] = float(_s(args, "mult", 1.15))
    parts = controller.op_split(mode, params, save=_bool(args, "save", False))
    lines = [f"已按「{mode}」切分为 {len(parts)} 个新文档："]
    for p in parts:
        lines.append(f"  - {p['title']}：{p['note']}")
    return ok("\n".join(lines), docs=[p["title"] for p in parts])


# --------------------------------------------------------------------------- #
# 水盒子 / 异质结 / NEB
# --------------------------------------------------------------------------- #
@tool("build_water_box", "构建显式水盒子（新文档，TIP3P 或 SPC 水模型）。三种参数模式：mode=1 给定 a/b/c/角度/密度 → 计算水分子数；mode=2 给定 a/b/c/角度/水分子数 → 计算密度；mode=3 给定 a/b/角度/密度/水分子数 → 计算 c。", {
    "type": "object",
    "properties": {
        "mode": {"type": "integer", "enum": [1, 2, 3], "description": "参数模式，默认 1"},
        "a": {"type": "number", "description": "a 边长（Å），默认 20"},
        "b": {"type": "number", "description": "b 边长（Å），默认 20"},
        "c": {"type": "number", "description": "c 边长（Å），mode 1/2 使用，默认 20"},
        "alpha": {"type": "number"}, "beta": {"type": "number"}, "gamma": {"type": "number"},
        "density": {"type": "number", "description": "水密度（g/cm³），mode 1/3 使用，默认 1.0"},
        "n_water": {"type": "integer", "description": "水分子数，mode 2/3 使用"},
        "model": {"type": "string", "enum": ["TIP3P", "SPC"], "description": "水模型，默认 TIP3P"},
        "seed": {"type": "integer", "description": "随机种子（可选）"},
    },
})
def t_water_box(controller, args):
    params = {
        "mode": int(_s(args, "mode", 1) or 1),
        "a": float(_s(args, "a", 20.0)), "b": float(_s(args, "b", 20.0)),
        "c": _float(args, "c", 20.0), "alpha": float(_s(args, "alpha", 90.0)),
        "beta": float(_s(args, "beta", 90.0)), "gamma": float(_s(args, "gamma", 90.0)),
        "density": _float(args, "density", 1.0), "n_water": _int(args, "n_water"),
        "model": str(_s(args, "model", "TIP3P")), "seed": _int(args, "seed"),
    }
    doc, summary = controller.op_water_box(params)
    note = f" {summary['note']}" if summary.get("note") else ""
    msg = (
        f"已构建水盒子 {doc.title}：{summary['n_water']} 个水分子（{summary['atom_count']} 原子，{summary['model_used']}），"
        f"密度 {summary['density']:.4f} g/cm³，盒子 {summary['a']:.3f} × {summary['b']:.3f} × {summary['c']:.3f} Å，"
        f"体积 {summary['volume']:.1f} Å³，分子间最小原子间距 {summary['min_inter_atom']:.3f} Å。{note}"
    )
    return ok(msg, summary=summary)


@tool("hetero_stack", "把 2–4 个 slab 直接沿 c 轴堆叠成异质结（新文档）：各层原胞直接堆叠并按 strain 模式（average 平均晶格 / substrate 以第一层为准 / overlayer 以最后一层为准 / none 不变形）施加面内共格应变，可选层间距、真空、每层扭转角与分数平移、固定底层层数。", {
    "type": "object",
    "properties": {
        "layers": {"type": "array", "items": {"type": "string"}, "description": "自下而上的层来源列表（文档标题/序号/文件路径）；省略时使用当前打开的所有文档（需 ≥2 个）"},
        "vacuum": {"type": "number", "description": "两端真空总和（Å），默认 18"},
        "gap": {"type": "number", "description": "相邻层间距（Å），默认 2.5"},
        "strain": {"type": "string", "enum": ["average", "substrate", "overlayer", "none"], "description": "匹配应变模式，默认 average"},
        "twists": {"type": "array", "items": {"type": "number"}, "description": "可选：每层面内旋转角（度），如 [0, 30]"},
        "shifts": {"type": "array", "items": {"type": "array", "items": {"type": "number"}}, "description": "可选：每层分数平移 [[0,0],[0.5,0.5]]"},
        "fix_bottom_layers": {"type": "integer", "description": "固定最底层 slab 的底部 N 个原子层，默认 0"},
    },
})
def t_hetero_stack(controller, args):
    layers_arg = _s(args, "layers")
    if layers_arg:
        if isinstance(layers_arg, str):
            layers_arg = [p.strip() for p in re.split(r"[,，;；]+", layers_arg) if p.strip()]
        layers = [controller.resolve_atoms(src) for src in layers_arg]
        names = [controller.resolve_source_label(src) for src in layers_arg]
    else:
        if len(controller.docs) < 2:
            return fail("请提供 layers 列表（至少 2 个层来源），或先打开多个 slab 文档")
        layers = [doc.atoms for doc in controller.docs[:4]]
        names = [doc.title for doc in controller.docs[:4]]
    twists = _s(args, "twists")
    shifts = _s(args, "shifts")
    doc, info = controller.op_hetero_stack(
        layers, names, vacuum=float(_s(args, "vacuum", 18.0)), gap=float(_s(args, "gap", 2.5)),
        strain=str(_s(args, "strain", "average")), twists=[float(v) for v in twists] if twists else None,
        shifts=shifts, fix_bottom_layers=int(_s(args, "fix_bottom_layers", 0) or 0),
    )
    lines = [
        f"已构建异质结 {doc.title}：{info['n_atoms']} 原子，c={info['c_length']:.3f} Å，层间距 {info['gap']:.2f} Å，真空 {info['vacuum']:.1f} Å，"
        f"参考晶格 a={info['reference']['a']:.4f}, b={info['reference']['b']:.4f}, γ={info['reference']['gamma']:.2f}°（{info['strain']}）。"
    ]
    for r in info["layers"]:
        lines.append(f"  第 {r['index']} 层 {info['layer_names'][r['index'] - 1]}: a={r['a']:.4f}, b={r['b']:.4f}, γ={r['gamma']:.2f}°, εa={r['strain_a']:+.2%}, εb={r['strain_b']:+.2%}, Δγ={r['dgamma']:+.2f}°, {r['atoms']} 原子")
    for warning in info.get("warnings") or []:
        lines.append("⚠ " + warning)
    return ok("\n".join(lines), info=info, doc=doc.title)


@tool("lattice_match", "遍历 UP（下层）与 DN（上层）的晶格矢量组合并配对（Binary-heterojunction 算法），按总原子数升序返回低失配匹配候选：每项含 UP/DN 的 2×2 矢量矩阵、平均晶格参数、失配率、原子数与相对旋转角。", {
    "type": "object",
    "properties": {
        "up": {"type": "string", "description": "UP 层来源（文档标题/序号/文件路径），默认当前文档"},
        "dn": {"type": "string", "description": "DN 层来源（文档标题/序号/文件路径）"},
        "k": {"type": "integer", "description": "遍历深度：矢量系数取 range(-k, k)，默认 4（越大越全但更慢）"},
        "max_length": {"type": "number", "description": "面内晶格矢量长度上限（Å），默认 12"},
        "angle_min": {"type": "number", "description": "晶格夹角下限（°），默认 25"},
        "angle_max": {"type": "number", "description": "晶格夹角上限（°），默认 155"},
        "length_tol": {"type": "number", "description": "长度失配率上限（小数），默认 0.05"},
        "angle_tol": {"type": "number", "description": "角度失配上限（°），默认 5"},
        "max_results": {"type": "integer", "description": "最多返回条数，默认 30"},
    },
    "required": ["up", "dn"],
})
def t_lattice_match(controller, args):
    up_src = _s(args, "up")
    dn_src = _s(args, "dn")
    if not dn_src and not up_src:
        return fail("请提供 up 与 dn 两层来源")
    up_atoms = controller.resolve_atoms(up_src)
    dn_atoms = controller.resolve_atoms(dn_src if dn_src else None)
    params = {
        "k": int(_s(args, "k", 4) or 4), "max_length": float(_s(args, "max_length", 12.0) or 12.0),
        "angle_min": float(_s(args, "angle_min", 25.0) or 25.0), "angle_max": float(_s(args, "angle_max", 155.0) or 155.0),
        "length_tol": float(_s(args, "length_tol", 0.05) or 0.05), "angle_tol": float(_s(args, "angle_tol", 5.0) or 5.0),
        "max_results": int(_s(args, "max_results", 30) or 30),
    }
    result = controller.op_lattice_match(up_atoms, dn_atoms, params, up_source=controller.resolve_source_label(up_src), dn_source=controller.resolve_source_label(dn_src if dn_src else None))
    matches = result["matches"]
    if not matches:
        return ok("没有找到满足条件的晶格匹配。可放宽 length_tol / angle_tol / max_length，或增大 k。", result={"total": 0, "matches": []})
    lines = [
        f"UP ({result['up_source']})：a={result['up']['a']:.4f}, b={result['up']['b']:.4f}, γ={result['up']['gamma']:.2f}°，{result['up']['atoms']} 原子；"
        f"DN ({result['dn_source']})：a={result['dn']['a']:.4f}, b={result['dn']['b']:.4f}, γ={result['dn']['gamma']:.2f}°，{result['dn']['atoms']} 原子。",
        f"共 {result['total']} 条匹配，按总原子数升序列出前 {len(matches)} 条（match_index 从 1 开始）：",
    ]
    for m in matches[:15]:
        lines.append(
            f"  #{m['index']}: UP矩阵{m['up_matrix']} DN矩阵{m['dn_matrix']} → a={m['mean_a']:.4f}, b={m['mean_b']:.4f}, γ={m['mean_gamma']:.2f}°, "
            f"εa={m['rate_a']:.2%}, εb={m['rate_b']:.2%}, Δγ={m['delta_gamma']:.2f}°, twist={m['twist_deg']:.2f}°, N={m['n_atoms']} (UP {m['up_atoms']} + DN {m['dn_atoms']})"
        )
    if len(matches) > 15:
        lines.append(f"  …… 其余 {len(matches) - 15} 条已保存到最近匹配结果。")
    return ok("\n".join(lines), total=result["total"], matches=[{k: v for k, v in m.items() if k not in ("up_cell", "dn_cell")} for m in matches[:15]])


@tool("build_hetero_from_match", "按一组 UP/DN 晶格匹配结果构建异质结（新文档）：按 UP/DN 的 2×2 矩阵扩胞，面内旋转对齐并施加共格应变后堆叠。match_index 选择最近一次 lattice_match 的第几条结果（1-based，默认 1）；也可直接给 up_matrix / dn_matrix 并且不依赖最近匹配。", {
    "type": "object",
    "properties": {
        "up": {"type": "string", "description": "UP 层来源（默认沿用最近一次 lattice_match 的 UP）"},
        "dn": {"type": "string", "description": "DN 层来源（默认沿用最近一次 lattice_match 的 DN）"},
        "match_index": {"type": "integer", "description": "选择最近一次 lattice_match 的第几条结果（1-based），默认 1"},
        "up_matrix": {"type": "array", "items": {"type": "array", "items": {"type": "number"}}, "description": "可选：直接指定 UP 2×2 矩阵 [[a,b],[c,d]]"},
        "dn_matrix": {"type": "array", "items": {"type": "array", "items": {"type": "number"}}, "description": "可选：直接指定 DN 2×2 矩阵"},
        "strain": {"type": "string", "enum": ["average", "substrate", "overlayer"], "description": "共格应变模式，默认 average（平均晶格）"},
        "gap": {"type": "number", "description": "层间距（Å），默认 2.5"},
        "vacuum": {"type": "number", "description": "两端真空总和（Å），默认 18"},
        "shift_x": {"type": "number", "description": "DN 层相对 UP 层的面内分数平移 x，默认 0"},
        "shift_y": {"type": "number", "description": "DN 层相对 UP 层的面内分数平移 y，默认 0"},
        "fix_bottom_layers": {"type": "integer", "description": "固定底层 slab 的底部 N 个原子层，默认 0"},
        "k": {"type": "integer", "description": "若需重新搜索匹配：遍历深度 k，默认 4"},
        "max_length": {"type": "number", "description": "若需重新搜索：晶格长度上限，默认 12"},
        "length_tol": {"type": "number", "description": "若需重新搜索：长度失配上限，默认 0.05"},
        "angle_tol": {"type": "number", "description": "若需重新搜索：角度失配上限，默认 5"},
    },
})
def t_build_hetero_from_match(controller, args):
    last = getattr(controller, "last_matches", None)
    up_src = _s(args, "up")
    dn_src = _s(args, "dn")
    up_matrix = _s(args, "up_matrix")
    dn_matrix = _s(args, "dn_matrix")
    match = None
    if up_matrix is None or dn_matrix is None:
        if last and up_src is None and dn_src is None:
            up_atoms = last["up_atoms"]
            dn_atoms = last["dn_atoms"]
            up_label, dn_label = last["up_source"], last["dn_source"]
            match_index = int(_s(args, "match_index", 1) or 1)
            matches = last["matches"]
            if not (1 <= match_index <= len(matches)):
                return fail(f"match_index={match_index} 超出范围：最近一次匹配共有 {len(matches)} 条结果")
            match = matches[match_index - 1]
        else:
            if not dn_src:
                return fail("请提供 up 与 dn（或先运行 lattice_match，并只给 match_index）")
            up_atoms = controller.resolve_atoms(up_src)
            dn_atoms = controller.resolve_atoms(dn_src)
            up_label, dn_label = controller.resolve_source_label(up_src), controller.resolve_source_label(dn_src)
            match_index = int(_s(args, "match_index", 1) or 1)
            if up_matrix is not None and dn_matrix is not None:
                match = {"up_matrix": [[int(v) for v in row] for row in up_matrix], "dn_matrix": [[int(v) for v in row] for row in dn_matrix], "index": 0}
            else:
                result = controller.op_lattice_match(up_atoms, dn_atoms, {
                    "k": int(_s(args, "k", 4) or 4), "max_length": float(_s(args, "max_length", 12.0) or 12.0),
                    "length_tol": float(_s(args, "length_tol", 0.05) or 0.05), "angle_tol": float(_s(args, "angle_tol", 5.0) or 5.0),
                    "max_results": max(20, match_index + 5),
                }, up_source=up_label, dn_source=dn_label)
                if not (1 <= match_index <= len(result["matches"])):
                    return fail(f"没有第 {match_index} 条匹配（共 {len(result['matches'])} 条）")
                match = result["matches"][match_index - 1]
    else:
        if not up_src or not dn_src:
            return fail("直接指定 up_matrix / dn_matrix 时仍需提供 up 与 dn 来源")
        up_atoms = controller.resolve_atoms(up_src)
        dn_atoms = controller.resolve_atoms(dn_src)
        up_label, dn_label = controller.resolve_source_label(up_src), controller.resolve_source_label(dn_src)
        match = {"up_matrix": [[int(v) for v in row] for row in up_matrix], "dn_matrix": [[int(v) for v in row] for row in dn_matrix], "index": 0}
    doc, info = controller.op_hetero_from_match(
        up_atoms, dn_atoms, match=match, gap=float(_s(args, "gap", 2.5)), vacuum=float(_s(args, "vacuum", 18.0)),
        strain=str(_s(args, "strain", "average")), shift=(float(_s(args, "shift_x", 0.0) or 0.0), float(_s(args, "shift_y", 0.0) or 0.0)),
        fix_bottom_layers=int(_s(args, "fix_bottom_layers", 0) or 0), up_label=up_label, dn_label=dn_label,
        search={"k": int(_s(args, "k", 4) or 4), "max_length": float(_s(args, "max_length", 12.0) or 12.0),
                "length_tol": float(_s(args, "length_tol", 0.05) or 0.05), "angle_tol": float(_s(args, "angle_tol", 5.0) or 5.0)},
    )
    lines = [
        f"已按匹配构建异质结 {doc.title}：{info['n_atoms']} 原子（UP {info['up_atoms']} + DN {info['dn_atoms']}），"
        f"共格晶格 a={info['target']['a']:.4f}, b={info['target']['b']:.4f}, γ={info['target']['gamma']:.2f}°，c={info['c_length']:.3f} Å，{info['strain']} 模式。",
        f"旋转角：UP {info['up_rotation_deg']:.2f}°，DN {info['dn_rotation_deg']:.2f}°，相对 twist={info['twist_deg']:.2f}°；"
        f"共格应变：UP {info['up_strain_eps']:.2%}，DN {info['dn_strain_eps']:.2%}。",
    ]
    for warning in info.get("warnings") or []:
        lines.append("⚠ " + warning)
    return ok("\n".join(lines), info=info, doc=doc.title)


@tool("neb_interpolate", "构建 NEB 插点结构（新文档，含 nimages+2 帧，可在 3D 视图播放）：初态/末态可为文档标题/序号/当前文档或文件路径，需原子数相同、组成一致。method='idpp'（默认，pymatgen IDPPSolver，失败回退线性）或 'linear'。", {
    "type": "object",
    "properties": {
        "initial": {"type": "string", "description": "初态来源（文档标题/序号/文件路径）；省略时：若恰好打开 2 个及以上文档，取倒数第二个"},
        "final": {"type": "string", "description": "末态来源；省略时取当前文档"},
        "nimages": {"type": "integer", "description": "中间插点数，默认 4（总帧数 = nimages+2）"},
        "method": {"type": "string", "enum": ["idpp", "linear"], "description": "插值方法，默认 idpp"},
        "write_dir": {"type": "string", "description": "可选：同时写出 00/POSCAR… 的目录（相对工作区或绝对路径）；'auto' 表示写到工作区 NEB_images"},
    },
})
def t_neb(controller, args):
    initial_src = _s(args, "initial")
    final_src = _s(args, "final")
    if initial_src is None and final_src is None:
        if len(controller.docs) >= 2:
            initial_atoms = controller.docs[-2].atoms
            final_atoms = controller.docs[-1].atoms
            init_label, final_label = controller.docs[-2].title, controller.docs[-1].title
        else:
            return fail("NEB 插点需要初态和末态：请用 initial / final 指定两个文档标题或文件路径（或先打开两个原子数相同的结构文档）")
    else:
        final_atoms = controller.resolve_atoms(final_src)
        initial_atoms = controller.resolve_atoms(initial_src if initial_src is not None else (controller.docs[-2].title if len(controller.docs) >= 2 else None))
        init_label = controller.resolve_source_label(initial_src)
        final_label = controller.resolve_source_label(final_src)
    write_dir = _s(args, "write_dir")
    doc, result = controller.op_neb(
        initial_atoms, final_atoms, nimages=int(_s(args, "nimages", 4) or 4), method=str(_s(args, "method", "idpp") or "idpp"),
        write_dir=write_dir, initial_label=init_label, final_label=final_label,
    )
    lines = [
        f"已构建 NEB 插点 {doc.title}：{len(result['frames'])} 帧（{result['nimages']} 个中间态），方法 {result['method']}。",
    ]
    if result.get("note"):
        lines.append("注：" + result["note"])
    if result.get("written"):
        lines.append("已写出图像目录：\n" + "\n".join(f"  {p}" for p in result["written"][:8]) + ("\n  …" if len(result["written"]) > 8 else ""))
    lines.append("可在 3D 视图下方用「播放 / 滑块」查看各帧，或调用 write_neb_images 写出 00/POSCAR… 目录。")
    return ok("\n".join(lines), frames=len(result["frames"]), method=result["method"])


@tool("write_neb_images", "把当前 NEB 插点文档的各帧写出为 00/POSCAR、01/POSCAR … 目录结构。", {
    "type": "object",
    "properties": {"out_dir": {"type": "string", "description": "输出目录（相对工作区或绝对路径），默认 NEB_images"}},
})
def t_write_neb(controller, args):
    paths = controller.op_write_neb(str(_s(args, "out_dir", "NEB_images")))
    return ok(f"已写出 {len(paths)} 帧到 {paths[0].parent.parent if paths else ''}：\n" + "\n".join(f"  {p}" for p in paths[:8]) + ("\n  …" if len(paths) > 8 else ""), paths=[str(p) for p in paths])


# Register specialist & modeling analysis tools (workflow / path dirs / MP-CIF / geometry / audit helpers)
from . import specialist_tools  # noqa: E402,F401
from . import modeling_tools  # noqa: E402,F401
from . import chgnet_tools  # noqa: E402,F401
from . import data_tools  # noqa: E402,F401
from . import adsorbate_tools  # noqa: E402,F401
from . import interaction_tools  # noqa: E402,F401
