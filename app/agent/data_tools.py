"""数据检索与格式转换工具：COD 在线 CIF 检索、本地补充结构库（CoRE-COFs / Crystal_structures）、结构格式互转。

- COD：`cod_search`（qiserver.ugr.es/cod/result JSON 接口）→ `cod_import_cif`（下载 CIF 到工作区并打开为文档）；
- 本地补充库：`local_structure_library_info` / `local_structure_search` / `local_structure_import`；
- 格式转换：`convert_structure`（CIF / POSCAR / XSD / CAR / ARC / XYZ / PDB 互转，可转换当前活动文档或工作区文件）。
"""
from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any

from .tools import _bool, _int, _s, fail, ok, tool
from ..core import cod, format_convert, local_db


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


def _ws_existing(controller, raw: Any, what: str = "结构文件") -> Path:
    ws = _workspace(controller)
    text = str(raw or "").strip().strip('"').strip("'")
    if not text:
        raise ValueError(f"缺少 {what} 路径（相对工作区或工作区内的绝对路径）")
    path = Path(text).expanduser()
    if not path.is_absolute():
        path = ws / path
    path = path.resolve()
    try:
        path.relative_to(ws)
    except ValueError as exc:
        raise ValueError(f"{what}必须位于当前工作区内：{path}") from exc
    if not path.is_file():
        raise FileNotFoundError(f"{what}不存在：{path}")
    return path


def _ws_target(controller, raw: Any, default_rel: str) -> tuple[Path, str]:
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


def _open_doc_from_file(controller, atoms, title: str, path: Path, *, dirty: bool, kind: str = "structure", meta: dict[str, Any] | None = None):
    if not hasattr(controller, "new_document"):
        return None
    try:
        return controller.new_document(atoms, title=title, path=str(path), dirty=dirty, kind=kind, meta=dict(meta or {}))
    except Exception:
        return None


# --------------------------------------------------------------------------- #
# COD 在线检索
# --------------------------------------------------------------------------- #
@tool(
    "cod_search",
    "在 Crystallography Open Database（COD，https://qiserver.ugr.es/cod/search.html）在线检索晶体结构（当本地 MP-CIF 晶体库找不到所需 CIF 时使用）。"
    "支持 query 自动识别：COD ID（纯数字）、化学式（如 TiO2、C6H6，自动尝试 COD Hill 记法并失败回退文本检索）、元素组合（如 'Ti O'）、"
    "文本/名称（如 UiO-66、COF-1、perovskite）、'sg:225'/'spacegroup:Fm-3m'、'doi:10.xxxx'；也可显式指定 mode 与 filters（COD result 接口字段："
    "space_group_number、year、journal、doi、el1..el8、nel1..、vmin/vmax、amin..、text1/text2 等）。"
    "返回匹配列表（COD ID、化学式、名称、空间群、晶胞参数、年份/期刊/DOI/标题），随后用 cod_import_cif 下载 CIF 并打开。需要联网。",
    {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "查询词：COD ID / 化学式 / 元素组合 / 名称 / 空间群 / DOI"},
            "mode": {"type": "string", "enum": ["auto", "id", "formula", "element", "text", "spacegroup", "doi", "journal", "year"], "description": "检索模式，默认 auto"},
            "size": {"type": "integer", "description": "每页返回条数（1–50），默认 15"},
            "page": {"type": "integer", "description": "页码（从 1 开始），默认 1"},
            "sort": {"type": "string", "description": "可选排序：id_desc / id_asc / year_desc / year_asc"},
            "filters": {"type": "object", "description": "可选 COD 接口筛选条件，如 {space_group_number: 225, year: 2020, vmax: 500}"},
        },
    },
)
def t_cod_search(controller, args):
    query = str(_s(args, "query", "") or "").strip()
    mode = str(_s(args, "mode", "auto") or "auto")
    filters = args.get("filters")
    if isinstance(filters, str) and filters.strip():
        try:
            filters = json.loads(filters)
        except Exception:
            return fail("filters 需要是 JSON 对象，例如 {\"space_group_number\": 225}")
    if not query and not filters:
        return fail("请提供 query（COD ID / 化学式 / 元素组合 / 名称 / 空间群）或 filters")
    try:
        res = cod.search_cod(
            query, mode=mode, size=int(_int(args, "size", 15) or 15), page=int(_int(args, "page", 1) or 1),
            filters=filters if isinstance(filters, dict) else None, sort=str(_s(args, "sort", "") or ""),
        )
    except Exception as exc:  # noqa: BLE001
        return fail(f"COD 检索失败：{exc}")
    results = res.get("results") or []
    total = int(res.get("total_count") or 0)
    lines = [
        f"COD 在线检索「{query or json.dumps(filters, ensure_ascii=False)[:60]}」：共 **{total}** 条匹配"
        f"（第 {res.get('page')}/{res.get('total_pages')} 页，本页 {len(results)} 条）。"
    ]
    for note in res.get("notes") or []:
        lines.append(f"- ℹ {note}")
    for i, r in enumerate(results, 1):
        cell = r.get("cell") or {}
        cell_txt = ""
        if cell.get("a") is not None:
            cell_txt = f"{cell.get('a')}×{cell.get('b')}×{cell.get('c')} Å/{cell.get('alpha')}°/{cell.get('beta')}°/{cell.get('gamma')}°"
        name = r.get("name") or ""
        title = r.get("title") or ""
        sg = r.get("spacegroup") or ""
        sg_no = r.get("spacegroup_number")
        sg_txt = f"{sg}（No. {sg_no}）" if sg and sg_no else (sg or (f"No. {sg_no}" if sg_no else "—"))
        lines.append(
            f"{i}. **COD {r.get('cod_id')}** | {r.get('formula') or '—'}"
            + (f" | {name}" if name else "")
            + f" | 空间群 {sg_txt} | 晶胞 {cell_txt or '—'}"
            + (f" | {r.get('year')} {r.get('journal')}" if r.get("year") or r.get("journal") else "")
            + (f" | DOI {r.get('doi')}" if r.get("doi") else "")
        )
        if title and not name:
            lines.append(f"   - 标题：{title[:120]}")
    if results:
        lines.append('下一步：用 `cod_import_cif(cod_id="...")` 下载 CIF 到工作区 `cod_cif/` 并打开为结构文档（可再用 `convert_structure` 转为 POSCAR/XSD/CAR/XYZ 等）。')
    return ok("\n".join(lines), **res, data_source="COD")


@tool(
    "cod_import_cif",
    "按 COD ID 从 Crystallography Open Database 下载 CIF 文件（https://qiserver.ugr.es/cod/<id>.cif），保存到工作区 `cod_cif/<id>.cif`（可用 output 指定工作区内路径），"
    "并默认立即打开为新的结构文档（保留 COD ID / 化学式 / 空间群 / 来源元数据）。需要联网。",
    {
        "type": "object",
        "properties": {
            "cod_id": {"type": "string", "description": "COD 编号（数字，如 1011029、4105040；可从 cod_search 获得）"},
            "output": {"type": "string", "description": "可选：CIF 输出路径（相对工作区，默认 cod_cif/<id>.cif）"},
            "open_doc": {"type": "boolean", "description": "是否打开为新的结构文档，默认 true"},
        },
        "required": ["cod_id"],
    },
)
def t_cod_import_cif(controller, args):
    cod_id = str(_s(args, "cod_id", "") or "").strip()
    if not cod_id:
        return fail("请提供 cod_id（数字 COD 编号，如 1011029）")
    try:
        text = cod.fetch_cif(cod_id)
    except Exception as exc:  # noqa: BLE001
        return fail(f"下载 COD {cod_id} CIF 失败：{exc}")
    ws = _workspace(controller)
    try:
        target, rel = _ws_target(controller, _s(args, "output"), f"cod_cif/{cod_id}.cif")
        if target.suffix.lower() != ".cif":
            target = target.with_suffix(".cif")
            rel = _rel(target, ws)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
    except Exception as exc:  # noqa: BLE001
        return fail(f"保存 COD CIF 失败：{exc}")
    atoms = None
    formula = ""
    cell_txt = ""
    try:
        atoms, meta = format_convert.read_structure_any(target, "cif")
        formula = format_convert.core_io.full_formula(atoms.get_chemical_symbols()) if len(atoms) else ""
        lengths = atoms.cell.lengths() if atoms.cell is not None else (0, 0, 0)
        cell_txt = "/".join(f"{float(x):.4f}" for x in lengths)
    except Exception as exc:  # noqa: BLE001
        return fail(f"COD {cod_id} CIF 下载成功但解析失败：{exc}（文件已保存到 {rel}）")
    lines = [
        f"已从 COD 下载并解析 **COD {cod_id}**：{formula}，{len(atoms)} 原子 → `{rel}`",
        f"- 晶胞：a/b/c = {cell_txt} Å；来源：{cod._base()}/{cod_id}.cif",
    ]
    opened_title = ""
    if _bool(args, "open_doc", True) and hasattr(controller, "new_document"):
        try:
            doc = controller.new_document(
                atoms, title=f"COD {cod_id} {formula}", path=str(target), dirty=False, kind="structure",
                meta={"cod_id": cod_id, "formula": formula, "source": "COD", "url": f"{cod._base()}/{cod_id}.cif"},
            )
            opened_title = doc.title
            lines.append(f"- 已打开为新的结构文档「{doc.title}」（可在 3D 视图查看，或用 `convert_structure` 转成 POSCAR/XSD/CAR/XYZ 等格式）。")
        except Exception as exc:  # noqa: BLE001
            lines.append(f"- ⚠ 打开为文档失败：{exc}（CIF 已保存，可手动打开）")
    return ok("\n".join(lines), cod_id=cod_id, formula=formula, atoms=len(atoms), cif_path=str(target),
              relative_path=rel, opened=bool(opened_title), doc=opened_title, url=f"{cod._base()}/{cod_id}.cif")


# --------------------------------------------------------------------------- #
# 本地补充结构库（CoRE-COFs + Crystal_structures-master）
# --------------------------------------------------------------------------- #
@tool(
    "local_structure_library_info",
    "查看本地补充晶体结构数据库概况（只读）：data/CoRE-COFs_1242-v7.0（1242 个 COF CIF + Excel 元数据）与 "
    "data/Crystal_structures-master（按类别组织的 CIF/VASP/POSCAR/几何结构文件）；返回各来源结构数、类别、格式与索引缓存信息。",
    {"type": "object", "properties": {}},
)
def t_local_structure_library_info(controller, args):
    try:
        info = local_db.library_info()
    except Exception as exc:  # noqa: BLE001
        return fail(f"读取本地补充结构库失败：{exc}")
    lines = [f"本地补充结构库：共 **{info.get('total', 0)}** 个结构（索引缓存{'命中' if info.get('cache_hit') else '已重建'}：`{info.get('cache_path')}`）"]
    for name, src in (info.get("sources") or {}).items():
        cats = "、".join(str(c) for c in (src.get("categories") or [])[:8])
        lines.append(
            f"- **{name}**：{src.get('count', 0)} 个结构（{'目录存在' if src.get('exists') else '目录缺失'}），路径 `{src.get('path')}`；"
            f"格式：{', '.join(src.get('formats') or []) or '—'}" + (f"；类别：{cats}" if cats else "")
        )
    lines.append("- 使用 `local_structure_search(query/elements/source/category)` 检索，`local_structure_import(id=...)` 导入到工作区并打开，"
                 "可指定 target_format（cif/poscar/xsd/car/xyz/pdb）在导入时转换格式。")
    data = {k: v for k, v in info.items() if k != "message"}
    return ok("\n".join(lines), **data)


@tool(
    "local_structure_search",
    "检索本地补充晶体结构数据库（只读，离线）：CoRE-COFs_1242-v7.0（COF 名称/拓扑/文献/密度/孔径）与 Crystal_structures-master（按类别/材料名）。"
    "可按关键词 query（名称、COF 编号、拓扑、类别、化学式、文献）、元素组合 elements（如 'Cu O' 或 'C N H'，需全部包含）、"
    "化学式/名称片段 formula、来源 source、类别 category、格式 format 筛选；返回 id、名称、来源、路径、化学式、空间群、晶胞参数等，"
    "随后用 local_structure_import 导入到工作区。",
    {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "关键词（名称 / 编号 / 化学式 / 拓扑 / 类别 / 文献 / 空间群）"},
            "source": {"type": "string", "description": "可选来源：CoRE-COFs_1242-v7.0 / Crystal_structures-master（或 core-cof / crystal-structures）"},
            "elements": {"type": "string", "description": "可选元素组合（需全部包含），如 'Cu O'、'C N H'（支持元素符号）"},
            "formula": {"type": "string", "description": "可选化学式/名称片段过滤，如 TiO2、UiO"},
            "category": {"type": "string", "description": "可选类别/拓扑过滤，如 MOFs、Kesterites、sql、hcb、2D、3D"},
            "format": {"type": "string", "description": "可选格式过滤：cif / poscar / xsd / car / xyz 等"},
            "limit": {"type": "integer", "description": "返回条数（1–100），默认 20"},
            "offset": {"type": "integer", "description": "偏移量，默认 0"},
            "refresh": {"type": "boolean", "description": "是否强制重建索引缓存，默认 false"},
        },
    },
)
def t_local_structure_search(controller, args):
    try:
        res = local_db.search_local(
            str(_s(args, "query", "") or ""), source=str(_s(args, "source", "") or ""),
            elements=_s(args, "elements", ""), formula=str(_s(args, "formula", "") or ""),
            category=str(_s(args, "category", "") or ""), fmt=str(_s(args, "format", "") or ""),
            limit=int(_int(args, "limit", 20) or 20), offset=int(_int(args, "offset", 0) or 0),
            refresh=_bool(args, "refresh", False),
        )
    except Exception as exc:  # noqa: BLE001
        return fail(f"本地补充结构库检索失败：{exc}")
    results = res.get("results") or []
    total = int(res.get("total_count") or 0)
    lines = [f"本地补充结构库检索：共 **{total}** 条匹配（显示 {len(results)} 条，offset={res.get('offset')}）。"]
    for i, e in enumerate(results, 1):
        formula = e.get("formula") or "—"
        name = e.get("name") or "—"
        src = e.get("source_short") or e.get("source")
        cat = e.get("category") or ""
        sub = e.get("subcategory") or ""
        if sub:
            cat = f"{cat}/{sub}"
        sg = e.get("spacegroup") or ""
        cell = [x for x in (e.get("cell") or []) if x]
        cell_txt = "×".join(f"{float(x):.3f}" for x in cell) + " Å" if len(cell) == 3 else "—"
        extra = ""
        if e.get("topology"):
            extra += f" | 拓扑 {e.get('topology')}"
        if e.get("cof_type"):
            extra += f" | {e.get('cof_type')}"
        if e.get("density"):
            extra += f" | ρ={e.get('density')} g/cm³"
        if e.get("pld"):
            extra += f" | PLD {e.get('pld')} Å"
        lines.append(
            f"{i}. **{name}** | {formula} | 来源 {src} | 格式 {e.get('format')} | 路径 `{e.get('rel_path')}`"
            + (f" | 类别 {cat}" if cat else "") + (f" | 空间群 {sg}" if sg else "") + f" | 晶胞 {cell_txt}" + extra
        )
    if results:
        lines.append("下一步：用 `local_structure_import(id=\"...\")` 导入到工作区并打开（可指定 target_format 转换格式）。")
    return ok("\n".join(lines), **res)


@tool(
    "local_structure_import",
    "把本地补充结构库中的条目导入到当前工作区并（默认）打开为结构文档：按 local_structure_search 返回的 id / 路径 / 名称查找源文件，"
    "复制到工作区 `local_structures/<来源>/...`（可用 output 指定工作区内路径）；如指定 target_format（cif/poscar/xsd/car/arc/xyz/pdb），"
    "则在导入时自动转换为目标格式（如把 CIF 转为 POSCAR/XSD/CAR/XYZ）。",
    {
        "type": "object",
        "properties": {
            "id": {"type": "string", "description": "条目 id（如 core-cof:1、crystal:MOFs/UiO/UiO-66.cif）或来源相对路径/路径/唯一名称"},
            "output": {"type": "string", "description": "可选：工作区内输出路径（相对工作区）；省略时默认 local_structures/<来源>/<原相对路径>"},
            "target_format": {"type": "string", "enum": ["cif", "poscar", "vasp", "xsd", "car", "arc", "xyz", "pdb"], "description": "可选：导入时转换为指定格式"},
            "open_doc": {"type": "boolean", "description": "是否打开为新的结构文档，默认 true"},
        },
        "required": ["id"],
    },
)
def t_local_structure_import(controller, args):
    ident = str(_s(args, "id", "") or "").strip()
    if not ident:
        return fail("请提供本地结构 id（可用 local_structure_search 查询）")
    ws = _workspace(controller)
    try:
        res = local_db.import_local(ident, ws, output=_s(args, "output"), target_format=_s(args, "target_format"))
    except Exception as exc:  # noqa: BLE001
        return fail(f"导入本地结构失败：{exc}")
    entry = res["entry"]
    out_path = Path(res["output_path"])
    rel = str(res["relative_path"])
    fmt = str((res.get("conversion") or {}).get("output_format") or entry.get("format") or "")
    try:
        atoms, meta = format_convert.read_structure_any(out_path, fmt if fmt in format_convert.SUPPORTED_FORMATS else None)
        formula = format_convert.core_io.full_formula(atoms.get_chemical_symbols()) if len(atoms) else ""
    except Exception as exc:  # noqa: BLE001
        return fail(f"导入文件已写出（{rel}）但解析失败：{exc}")
    lines = [
        f"已导入本地补充结构 **{entry.get('name')}**（来源 {entry.get('source')}，{formula}，{len(atoms)} 原子）→ `{rel}`",
        f"- 原始文件：`{entry.get('rel_path')}`；输出格式：{fmt}" + ("（已转换）" if res.get("converted") else "（原样复制）"),
    ]
    if entry.get("topology") or entry.get("reference"):
        lines.append(f"- 元数据：拓扑 {entry.get('topology') or '—'}；文献 {entry.get('reference') or '—'}")
    opened_title = ""
    if _bool(args, "open_doc", True) and hasattr(controller, "new_document"):
        try:
            doc = controller.new_document(
                atoms, title=f"{entry.get('name')}（{entry.get('source_short')}）", path=str(out_path), dirty=False, kind="structure",
                meta={"local_id": entry.get("id"), "source": entry.get("source"), "source_path": entry.get("rel_path"),
                      "formula": formula, "category": entry.get("category"), "topology": entry.get("topology")},
            )
            opened_title = doc.title
            lines.append(f"- 已打开为新的结构文档「{doc.title}」。")
        except Exception as exc:  # noqa: BLE001
            lines.append(f"- ⚠ 打开为文档失败：{exc}（文件已保存，可手动打开）")
    return ok("\n".join(lines), id=entry.get("id"), source=entry.get("source"), local_path=str(out_path),
              relative_path=rel, output_format=fmt, converted=bool(res.get("converted")),
              opened=bool(opened_title), doc=opened_title, entry=entry)


# --------------------------------------------------------------------------- #
# 格式转换
# --------------------------------------------------------------------------- #
@tool(
    "convert_structure",
    "晶体结构格式互转工具：支持 CIF、POSCAR/VASP/CONTCAR、XSD（Materials Studio XML）、CAR/ARC（Materials Studio/DMol3）、XYZ、PDB 之间相互转换。"
    "input 可以是工作区内结构文件路径；省略 input 时转换当前活动文档（不一定已保存）。"
    "output 为工作区内输出路径（省略或为目录时自动用 <名称>.<目标扩展名>）；output_format 可显式指定格式（可省略，按输出扩展名判断）。"
    "转换后默认打开为新文档（open_doc=false 可关闭）。注意：XYZ 不保留晶胞；CIF/XSD/CAR/XYZ/PDB 不保留 Selective dynamics 固定原子标记（POSCAR 保留）。",
    {
        "type": "object",
        "properties": {
            "input": {"type": "string", "description": "可选：输入结构文件路径（相对工作区）；省略则使用当前活动文档"},
            "output": {"type": "string", "description": "输出路径（相对工作区，如 converted/Cu111.poscar.xsd 或目录）；省略则在工作区 converted/ 下自动命名"},
            "output_format": {"type": "string", "enum": ["cif", "poscar", "vasp", "xsd", "car", "arc", "xyz", "pdb"], "description": "目标格式（可省略，按输出扩展名判断）"},
            "input_format": {"type": "string", "description": "可选：显式指定输入格式（通常自动识别，支持 poscar/cif/xsd/car/arc/xyz/pdb）"},
            "open_doc": {"type": "boolean", "description": "转换后是否打开为新文档，默认 true"},
        },
    },
)
def t_convert_structure(controller, args):
    ws = _workspace(controller)
    raw_input = _s(args, "input", "")
    out_fmt_raw = _s(args, "output_format", "")
    try:
        out_fmt = format_convert.normalize_format(str(out_fmt_raw)) if out_fmt_raw else None
    except Exception as exc:  # noqa: BLE001
        return fail(str(exc))
    raw_output = str(_s(args, "output", "") or "").strip().strip('"').strip("'")
    if not raw_output:
        if not out_fmt:
            return fail("省略 output 时必须提供 output_format（cif / poscar / vasp / xsd / car / arc / xyz / pdb）")
        if raw_input:
            stem = Path(str(raw_input).strip().strip('"').strip("'")).stem or "structure"
        else:
            doc = controller.active_doc() if hasattr(controller, "active_doc") else None
            stem = re.sub(r'[\\/:*?"<>|\s]+', "_", str(getattr(doc, "title", "structure") if doc is not None else "structure")).strip("_")[:40] or "structure"
        raw_output = f"converted/{stem}{format_convert.SUPPORTED_FORMATS[out_fmt]['ext']}"
    try:
        target, rel = _ws_target(controller, raw_output, raw_output)
        looks_dir = raw_output.endswith(("/", "\\")) or target.is_dir()
        if looks_dir:
            if raw_input:
                stem = Path(str(raw_input).strip().strip('"').strip("'")).stem or "structure"
            else:
                doc = controller.active_doc() if hasattr(controller, "active_doc") else None
                stem = re.sub(r'[\\/:*?"<>|\s]+', "_", str(getattr(doc, "title", "structure") if doc is not None else "structure")).strip("_")[:40] or "structure"
            if not out_fmt:
                return fail("输出为目录时必须提供 output_format 以确定目标格式与扩展名")
            target = target / f"{stem}{format_convert.SUPPORTED_FORMATS[out_fmt]['ext']}"
            rel = _rel(target, ws)
    except Exception as exc:  # noqa: BLE001
        return fail(f"输出路径无效：{exc}")

    import_notes: list[str] = []
    if raw_input not in (None, ""):
        try:
            in_path = _ws_existing(controller, raw_input, "输入结构文件")
        except Exception as exc:  # noqa: BLE001
            return fail(str(exc))
        try:
            conv = format_convert.convert_structure_file(
                in_path, target, input_format=str(_s(args, "input_format", "") or "") or None,
                output_format=out_fmt or str(out_fmt_raw or "") or None,
            )
        except Exception as exc:  # noqa: BLE001
            return fail(f"结构格式转换失败：{exc}")
        import_notes = list(conv.get("notes") or [])
        src_label = _rel(in_path, ws)
        src_fmt = conv.get("input_format")
        dst_fmt = conv.get("output_format")
    else:
        doc = controller.active_doc() if hasattr(controller, "active_doc") else None
        if doc is None:
            return fail("缺少 input 且当前没有打开的结构文档")
        atoms = getattr(doc, "atoms", None)
        if atoms is None or len(atoms) == 0:
            return fail("当前活动文档没有原子，无法转换")
        try:
            dst_fmt = out_fmt or format_convert.detect_format(target)
            out_path = format_convert.write_structure_any(atoms, target, dst_fmt, comment=f"Converted from {getattr(doc, 'title', 'structure')}")
            conv = {
                "output": str(out_path), "output_format": dst_fmt, "natoms": len(atoms),
                "formula": format_convert.core_io.full_formula(atoms.get_chemical_symbols()),
                "cell": [round(float(x), 4) for x in atoms.cell.lengths()],
                "fixed_atoms": int(format_convert.core_io.fixed_mask(atoms).sum()),
                "notes": [],
            }
            if dst_fmt == "xyz":
                import_notes.append("XYZ 仅保存元素与笛卡尔坐标，不保留晶胞与固定原子约束")
            elif not format_convert.SUPPORTED_FORMATS.get(dst_fmt, {}).get("preserves_fixed") and conv["fixed_atoms"] > 0:
                import_notes.append(f"{dst_fmt.upper()} 格式不保留 Selective dynamics 固定原子标记")
            src_label = str(getattr(doc, "title", "当前文档"))
            src_fmt = "document"
        except Exception as exc:  # noqa: BLE001
            return fail(f"结构格式转换失败：{exc}")
    out_path = Path(conv.get("output") or target)
    rel = _rel(out_path, ws)
    lines = [
        f"结构格式转换完成：{src_label}（{src_fmt}）→ `{rel}`（{dst_fmt}）",
        f"- 结构：{conv.get('formula')}，{conv.get('natoms')} 原子；晶格 a/b/c = {' / '.join(str(x) for x in (conv.get('cell') or []))} Å；固定原子 {conv.get('fixed_atoms', 0)} 个",
    ]
    for note in import_notes:
        lines.append(f"- ⚠ {note}")
    opened_title = ""
    if _bool(args, "open_doc", True) and hasattr(controller, "new_document"):
        try:
            atoms, meta = format_convert.read_structure_any(out_path, dst_fmt)
            doc = controller.new_document(
                atoms, title=out_path.name, path=str(out_path), dirty=False, kind="structure",
                meta={"converted_from": str(src_label), "format": dst_fmt},
            )
            opened_title = doc.title
            lines.append(f"- 已打开为新文档「{doc.title}」。")
        except Exception as exc:  # noqa: BLE001
            lines.append(f"- ⚠ 打开为文档失败：{exc}（文件已保存）")
    return ok("\n".join(lines), output_path=str(out_path), relative_path=rel, output_format=dst_fmt,
              input_format=src_fmt, formula=conv.get("formula"), natoms=conv.get("natoms"),
              opened=bool(opened_title), doc=opened_title, notes=import_notes)
