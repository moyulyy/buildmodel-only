"""吸附构型构建智能体工具：不等效吸附位点识别、单/多位点构型遍历构建、空间拓扑校验与近似重复构型归并。

由 app/agent/tools.py 末尾导入并注册到全局 TOOLS；只读工具同时加入计划模式放行集合。
核心算法位于 app/core/adsorption_builder.py 与 app/core/topology.py。
"""
from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from .modeling_tools import _doc_meta, _resolve_doc
from .tools import _bool, _float, _indices, _int, _s, fail, ok, tool
from ..core import adsorption_builder, candidate_meta, format_convert, topology
from ..core.io import full_formula


# --------------------------------------------------------------------------- #
# 通用辅助
# --------------------------------------------------------------------------- #
def _workspace(controller) -> Path:
    ws = Path(getattr(controller, "workspace_dir", Path.cwd())).expanduser()
    if not ws.is_absolute():
        ws = Path.cwd() / ws
    ws.mkdir(parents=True, exist_ok=True)
    return ws.resolve()


def _rel(path: Path, ws: Path) -> str:
    try:
        return path.resolve().relative_to(ws.resolve()).as_posix()
    except Exception:
        return str(path)


def _ws_existing(controller, raw: Any, label: str = "输入文件") -> tuple[Path, str]:
    ws = _workspace(controller)
    text = str(raw or "").strip().strip('"').strip("'")
    if not text:
        raise ValueError(f"请提供{label}路径")
    path = Path(text).expanduser()
    if not path.is_absolute():
        path = ws / path
    path = path.resolve()
    try:
        path.relative_to(ws)
    except ValueError as exc:
        raise ValueError(f"{label}必须位于当前工作区内：{path}") from exc
    if not path.is_file():
        raise FileNotFoundError(f"{label}不存在：{path}")
    return path, _rel(path, ws)


def _ws_dir(controller, raw: Any, default_rel: str) -> tuple[Path, str]:
    ws = _workspace(controller)
    text = str(raw or "").strip().strip('"').strip("'")
    path = Path(text).expanduser() if text else ws / default_rel
    if not path.is_absolute():
        path = ws / path
    path = path.resolve()
    try:
        rel = path.relative_to(ws)
    except ValueError as exc:
        raise ValueError(f"输出目录必须位于当前工作区内：{path}") from exc
    return path, rel.as_posix()


def _meta_adsorbate_groups(meta: dict[str, Any] | None, natoms: int) -> list[dict[str, Any]]:
    """从文档元数据读取吸附物分组（每个吸附物条目一组，0-based 下标 + 名称/元数据）。"""
    meta = meta or {}
    entries: list[Any] = []
    raw_list = meta.get("adsorbates")
    if isinstance(raw_list, list) and raw_list:
        entries = list(raw_list)
    elif isinstance(meta.get("adsorbate"), dict):
        entries = [meta.get("adsorbate")]
    groups: list[dict[str, Any]] = []
    used: set[int] = set()
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        idxs: list[int] = []
        for value in entry.get("added_indices") or []:
            try:
                idx = int(value)
            except (TypeError, ValueError):
                continue
            if 0 <= idx < natoms and idx not in used:
                idxs.append(idx)
        if idxs:
            idxs.sort()
            used.update(idxs)
            groups.append({
                "indices": idxs,
                "name": entry.get("name") or entry.get("species") or entry.get("formula"),
                "meta": entry,
            })
    return groups


def _meta_ads_indices(meta: dict[str, Any] | None, natoms: int) -> list[int]:
    """从文档元数据读取全部吸附物原子的 0-based 下标。"""
    return sorted({i for g in _meta_adsorbate_groups(meta, natoms) for i in g["indices"]})


def _substrate_from_doc(controller, target: Any = None):
    doc = _resolve_doc(controller, target)
    atoms = doc.atoms
    idx = _meta_ads_indices(getattr(doc, "meta", None) or {}, len(atoms))
    if idx and len(idx) < len(atoms):
        excluded = set(idx)
        atoms = atoms[[i for i in range(len(atoms)) if i not in excluded]]
    return doc, atoms


def _load_json(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _load_sidecar_meta(path: Path) -> dict[str, Any]:
    """读取候选结构旁的 `.meta.json` 侧车元数据；缺失时尝试父目录 summary.json。"""
    return candidate_meta.load_candidate_meta(path)


def _sidecar_ads_indices(meta: dict[str, Any], natoms: int) -> list[int] | None:
    """从侧车/摘要元数据中解析吸附物 0-based 下标列表。"""
    if not isinstance(meta, dict):
        return None
    raw = meta.get("added_indices")
    if raw is None:
        raw = meta.get("added_indices_0based")
    if raw is not None:
        out = sorted({int(i) for i in raw if 0 <= int(i) < natoms})
        return out or None
    raw = meta.get("adsorbate_indices_1based")
    if raw is None:
        raw = meta.get("adsorbate_indices")
    if raw is not None:
        out = sorted({int(i) - 1 for i in raw if 0 <= int(i) - 1 < natoms})
        return out or None
    return None


def _format_topology_block(topo: dict[str, Any], *, max_groups: int = 14, max_contacts: int = 10) -> list[str]:
    lines: list[str] = []
    lines.append(
        f"- 成键图：**{topo.get('bond_count')}** 条键（判键阈值 {topo.get('bond_factor')}×(共价半径和)），"
        f"连通分量 {topo.get('components')} 个（大小 {topo.get('component_sizes')}），环秩 {topo.get('cycle_rank')}，"
        f"WL 拓扑哈希 `{topo.get('graph_hash')}`（WL 等价类 {topo.get('wl_classes')}），最小镜像：{'是' if topo.get('mic_used') else '否'}"
    )
    md = topo.get("min_distance")
    if isinstance(md, dict):
        lines.append(f"- 最短原子间距：{md.get('distance')} Å（#{md.get('i')} – #{md.get('j')}）")
    groups = topo.get("bond_groups") or []
    if groups:
        parts = []
        for g in groups[:max_groups]:
            rng = f"{g['min']:.3f}" if abs(float(g["max"]) - float(g["min"])) < 0.002 else f"{g['min']:.3f}–{g['max']:.3f}"
            parts.append(f"{g['pair']}×{g['count']} ({rng} Å)")
        lines.append("- 键长统计：" + "；".join(parts) + (f"；…其余 {len(groups) - max_groups} 类" if len(groups) > max_groups else ""))
    coord = topo.get("coordination") or {}
    if coord:
        lines.append("- 配位数：" + "；".join(
            f"{sym} 平均 {v['avg']:.2f}（{v['min']}–{v['max']}，{v['count']} 原子）" for sym, v in coord.items()
        ))
    angles = topo.get("angles") or {}
    if angles.get("count"):
        lines.append(
            f"- 键角：{angles.get('count')} 个，范围 {angles.get('min')}°–{angles.get('max')}°（平均 {angles.get('mean')}°）；"
            f"偏离常见范围的异常键角 {len(angles.get('abnormal') or [])} 个"
        )
        for row in (angles.get("abnormal") or [])[:6]:
            lines.append(
                f"  - ⚠ 中心 #{row.get('center')}({row.get('center_element')}) "
                f"{row.get('neighbor_elements', ['?', '?'])[0]}–{row.get('center_element')}–{row.get('neighbor_elements', ['?', '?'])[1]} = "
                f"{row.get('angle')}°（常见范围 {row.get('bounds')}）"
            )
    else:
        lines.append("- 键角：无（没有配位数 ≥2 的成键中心）")
    overlaps = topo.get("overlaps") or []
    close = topo.get("close_contacts") or []
    if overlaps:
        lines.append(f"- ❌ 严重重叠/间距过近 {len(overlaps)} 对：")
        for ov in overlaps[:max_contacts]:
            lines.append(
                f"  - #{ov['i']}({ov['elements'][0]})–#{ov['j']}({ov['elements'][1]}) = {ov['distance']:.3f} Å"
                f"（共价半径和 {ov['radius_sum']:.3f} Å）"
            )
        if len(overlaps) > max_contacts:
            lines.append(f"  - …其余 {len(overlaps) - max_contacts} 对略")
    else:
        lines.append("- 严重重叠/原子碰撞：无")
    if close:
        lines.append(f"- ⚠ 距离偏近（<0.75×共价半径和）{len(close)} 对：")
        for cc in close[:max_contacts]:
            lines.append(
                f"  - #{cc['i']}({cc['elements'][0]})–#{cc['j']}({cc['elements'][1]}) = {cc['distance']:.3f} Å"
                f"（共价半径和 {cc['radius_sum']:.3f} Å）"
            )
    isolated = topo.get("isolated") or []
    lines.append("- 孤立原子：" + ("无" if not isolated else "、".join(f"#{i}" for i in isolated[:12]) + (f" 等共 {len(isolated)} 个" if len(isolated) > 12 else "")))
    return lines


# --------------------------------------------------------------------------- #
# 1. 不等效吸附位点识别（只读）
# --------------------------------------------------------------------------- #
@tool(
    "find_inequivalent_adsorption_sites",
    "识别基底表面全部吸附位点并按对称性/局部配位环境归类为不等效位点类（只读）：区分 ontop/top（顶位，配位 1 个表面原子）、"
    "bridge（桥位，2 个）、hollow/fcc/hcp/hollow4（三重/四重空位，3/4 个），给出每类的位点倍数（对称等价位点数）、"
    "代表位点分数坐标、配位顶层原子序号（1-based）、局部环境（顶层/第二/第三层近邻元素与距离）。"
    "symprec 为 spglib 对称性容差；若基底不对称则自动回退为局部配位环境签名分组。可选 doc 指定文档（默认当前活动文档），"
    "若文档已有吸附物元数据会自动移除吸附物后识别清洁基底表面。",
    {
        "type": "object",
        "properties": {
            "doc": {"type": "string", "description": "可选：文档序号（1-based）或标题前缀，默认当前活动文档"},
            "site_type": {"type": "string", "description": "位点类型筛选：all / ontop / bridge / hollow / fcc / hcp / hollow4，默认 all"},
            "tol": {"type": "number", "description": "几何去重/分层容差（Å），默认 0.35"},
            "symprec": {"type": "number", "description": "spglib 对称性识别容差（Å），默认 0.05"},
            "limit": {"type": "integer", "description": "最多列出多少个不等效位点类，默认 60"},
        },
    },
)
def t_find_inequivalent_adsorption_sites(controller, args):
    try:
        doc, substrate = _substrate_from_doc(controller, _s(args, "doc"))
        tol = max(0.05, min(1.0, float(_float(args, "tol", 0.35) or 0.35)))
        symprec = max(1e-4, min(1.0, float(_float(args, "symprec", 0.05) or 0.05)))
        filters = adsorption_builder._normalize_site_type_filters(_s(args, "site_type", "all"))
        limit = max(1, min(500, int(_int(args, "limit", 60) or 60)))
        info = adsorption_builder.find_inequivalent_sites(substrate, tol=tol, symprec=symprec)
        classes = [s for s in info["inequivalent"] if adsorption_builder.site_matches_filters(s, filters)]
    except Exception as exc:  # noqa: BLE001
        return fail(f"不等效吸附位点识别失败：{exc}")
    title = str(getattr(doc, "title", "") or "当前文档")
    symbols = list(substrate.get_chemical_symbols())
    lines: list[str] = [
        "## 表面不等效吸附位点识别",
        f"- 基底：文档「{title}」→ 清洁基底 {full_formula(symbols)}（{len(substrate)} 原子）",
        f"- 位点总数：**{info.get('total_sites', 0)}**（按标签：{info.get('counts', {})}；按类型：{info.get('counts_by_type', {})}）；"
        f"不等效位点类共 **{len(info.get('inequivalent') or [])}** 个（当前筛选后 {len(classes)} 个）",
        f"- 对称性方法：{info.get('method')}（对称操作数 {info.get('symmetry_operations')}，symprec={info.get('symprec')} Å，tol={tol} Å）；"
        "位点类型：ontop（1 个表面原子配位）→ bridge（2 个）→ hollow/fcc/hcp/hollow4（3/4 个）",
    ]
    if info.get("method") != "spglib":
        lines.append("- 说明：spglib 未给出有效表面对称性，已按局部配位环境签名（顶层/第二/第三层近邻）进行不等效分组。")
    if classes:
        lines.append("")
        lines.append("### 不等效位点类")
        for s in classes[:limit]:
            env = s.get("environment") if isinstance(s.get("environment"), dict) else {}
            lines.append(
                f"- **{s.get('class_label')}**：{s.get('type')}/{s.get('label')} × {s.get('multiplicity')}（等价位点 {len(s.get('equivalent_site_indices') or [])} 个）；"
                f"配位顶层原子 {s.get('top_atoms_1based') or [int(i) + 1 for i in s.get('top_atoms') or []]}；"
                f"frac=({float(s['frac'][0]):.4f}, {float(s['frac'][1]):.4f})；"
                f"{env.get('summary') or ''}"
            )
        if len(classes) > limit:
            lines.append(f"- …… 其余 {len(classes) - limit} 类暂未列出（可增大 limit）")
    else:
        lines.append("")
        lines.append("- 当前筛选条件下没有找到吸附位点（请检查基底是否为有效 slab，或调整 site_type）。")
    lines.append("")
    lines.append(
        "- 下一步：将不等效位点与吸附物单/多位点模式组合，用 `enumerate_adsorption_configurations` 遍历构建构型；"
        "或先查看不等效位点类后，再用 `add_adsorbate` 手动放置。"
    )
    data_classes = []
    for s in classes:
        item = {k: v for k, v in s.items() if k != "environment"}
        env = s.get("environment") if isinstance(s.get("environment"), dict) else {}
        item["environment"] = {
            "summary": env.get("summary"), "coordinated_top_elements": env.get("coordinated_top_elements"),
            "top_nearest_distances": env.get("top_nearest_distances"),
            "second_layer_nearest": env.get("second_layer_nearest"),
            "third_layer_nearest": env.get("third_layer_nearest"),
        }
        data_classes.append(item)
    data = {
        "doc": title,
        "substrate": {"formula": full_formula(symbols), "natoms": len(substrate)},
        "method": info.get("method"), "symmetry_operations": info.get("symmetry_operations"),
        "symprec": info.get("symprec"), "tol": tol, "total_sites": info.get("total_sites", 0),
        "counts": info.get("counts"), "counts_by_type": info.get("counts_by_type"),
        "inequivalent_total": len(info.get("inequivalent") or []),
        "classes": data_classes,
    }
    return ok("\n".join(lines), **data)


# --------------------------------------------------------------------------- #
# 2. 空间结构拓扑计算与吸附合理性校验（只读）
# --------------------------------------------------------------------------- #
@tool(
    "analyze_structure_topology",
    "计算结构的空间成键拓扑并校验空间合理性（只读）：基于共价半径与最小镜像构建三维周期/非周期成键图，输出键长统计、键角、配位数、"
    "连通分量、环秩、孤立原子、原子重叠/过近接触、最短间距以及置换不变的 WL 拓扑哈希；若指定吸附物（adsorbate_indices 或文档/候选文件自带的吸附物元数据），"
    "进一步做吸附物空间拓扑校验：内部成键拓扑与孤立分子模板做带元素标签的图同构比对（含键长偏差提示）、内部键长/键角合理性、吸附物–表面成键接触与过短接触、是否穿入表面顶层等；"
    "文档带多个吸附物元数据时自动按吸附物分组联合校验（各组仅以真实基底为表面）并检查吸附物–吸附物间距离、碰撞/过近或可能成键，"
    "用于发现吸附结构/候选构型中的键长、键角、成键或碰撞 bug。输入可为当前/指定文档，或工作区内结构文件（如 enumerate_adsorption_configurations 保存的候选）。",
    {
        "type": "object",
        "properties": {
            "doc": {"type": "string", "description": "可选：文档序号（1-based）或标题前缀，默认当前活动文档"},
            "input": {"type": "string", "description": "可选：工作区内结构文件路径（.vasp/POSCAR/CIF/XYZ 等）；提供时优先于 doc"},
            "adsorbate_indices": {"type": "string", "description": "可选：吸附物原子序号（1-based，如 '65-68' 或 [65,66,67,68]）；省略时自动读取文档吸附物元数据或候选文件侧车元数据"},
            "species": {"type": "string", "description": "可选：吸附物模板名称/化学式（如 CO、COOH、CH3OH），用于与孤立分子模板比对内部成键拓扑"},
            "atoms_text": {"type": "string", "description": "可选：自定义吸附物模板坐标（每行 '元素 x y z'），与 species 二选一"},
            "bond_factor": {"type": "number", "description": "判键阈值系数（× 共价半径和），默认 1.25"},
            "surface_min_factor": {"type": "number", "description": "吸附物–表面接触合理下限系数（× 共价半径和，0.3–1.2），默认 0.85；强金属–氧/多重键体系可适当调低"},
            "internal_min_factor": {"type": "number", "description": "吸附物内部键长合理下限系数（× 共价半径和，0.3–1.2），默认 0.75"},
            "penetration_tolerance": {"type": "number", "description": "允许吸附物最低原子低于表面顶层平面的最大深度（Å，0–3），默认 0.30"},
        },
    },
)
def t_analyze_structure_topology(controller, args):
    try:
        raw_input = _s(args, "input", "")
        doc = None
        side_meta: dict[str, Any] = {}
        doc_meta: dict[str, Any] = {}
        if raw_input not in (None, ""):
            path, rel = _ws_existing(controller, raw_input, "输入结构文件")
            atoms, finfo = format_convert.read_structure_any(path)
            source_desc = f"文件 `{rel}`（{finfo.get('format')}）"
            side_meta = _load_sidecar_meta(path)
        else:
            doc = _resolve_doc(controller, _s(args, "doc"))
            atoms = doc.atoms
            doc_meta = _doc_meta(doc)
            source_desc = f"文档「{getattr(doc, 'title', '')}」"
        if len(atoms) == 0:
            raise ValueError("结构为空")
        bond_factor = max(0.9, min(1.7, float(_float(args, "bond_factor", topology.BOND_FACTOR) or topology.BOND_FACTOR)))
        surface_min_factor = max(0.3, min(1.2, float(_float(args, "surface_min_factor", topology.SURFACE_CONTACT_MIN_FACTOR) or topology.SURFACE_CONTACT_MIN_FACTOR)))
        internal_min_factor = max(0.3, min(1.2, float(_float(args, "internal_min_factor", topology.WARN_OVERLAP_FACTOR) or topology.WARN_OVERLAP_FACTOR)))
        penetration_tolerance = max(0.0, min(3.0, float(_float(args, "penetration_tolerance", 0.30) if _float(args, "penetration_tolerance", 0.30) is not None else 0.30)))
        user_species = _s(args, "species", "") or None
        atoms_text = _s(args, "atoms_text", "") or None
        ads_groups: list[dict[str, Any]] = []
        if args.get("adsorbate_indices") not in (None, ""):
            ads_idx_explicit = _indices(args, "adsorbate_indices", len(atoms))
            if ads_idx_explicit and any(i < 0 or i >= len(atoms) for i in ads_idx_explicit):
                raise ValueError(f"adsorbate_indices 超出结构原子数（{len(atoms)}，1-based 序号）")
            if ads_idx_explicit:
                ads_groups = [{"indices": sorted(ads_idx_explicit), "name": None}]
        if not ads_groups and side_meta:
            idxs = _sidecar_ads_indices(side_meta, len(atoms))
            if idxs:
                ads_groups = [{"indices": idxs, "name": side_meta.get("species_template") or side_meta.get("species")}]
        if not ads_groups and doc_meta:
            ads_groups = _meta_adsorbate_groups(doc_meta, len(atoms))
            if not ads_groups:
                idxs = _meta_ads_indices(doc_meta, len(atoms))
                if idxs:
                    ads_groups = [{"indices": idxs, "name": None}]
        side_species = side_meta.get("species_template") or side_meta.get("species") or None
        species_list: list[str | None] = []
        for g in ads_groups:
            if len(ads_groups) == 1:
                sp = user_species or g.get("name") or side_species
            else:
                sp = g.get("name") or user_species or side_species
            species_list.append(str(sp) if sp else None)
        ads_idx = sorted({i for g in ads_groups for i in g["indices"]}) if ads_groups else None
        topo = topology.compute_topology(atoms, bond_factor=bond_factor)
        compact = topology.compact_topology_summary(topo)
        ads_result: dict[str, Any] | None = None
        multi_result: dict[str, Any] | None = None
        descriptor: dict[str, Any] | None = None
        species: str | None = species_list[0] if species_list else None
        if len(ads_groups) == 1 and ads_idx:
            ads_result = topology.validate_adsorbate_topology(
                atoms, ads_idx, species=species, atoms_text=atoms_text, topo=topo,
                surface_min_factor=surface_min_factor, internal_min_factor=internal_min_factor,
                penetration_tolerance=penetration_tolerance,
            )
            descriptor = topology.adsorption_descriptor(atoms, ads_idx, topo=topo)
            valid_ok = bool(ads_result.get("ok"))
            errors = list(ads_result.get("errors") or [])
            warnings = list(ads_result.get("warnings") or [])
        elif len(ads_groups) > 1 and ads_idx:
            multi_result = topology.validate_adsorbate_groups_topology(
                atoms, [g["indices"] for g in ads_groups], species_list=species_list,
                fallback_atoms_text=atoms_text, topo=topo,
                surface_min_factor=surface_min_factor, internal_min_factor=internal_min_factor,
                penetration_tolerance=penetration_tolerance,
            )
            descriptor = topology.adsorption_descriptor(atoms, ads_idx, topo=topo)
            valid_ok = bool(multi_result.get("ok"))
            errors = list(multi_result.get("errors") or [])
            warnings = list(multi_result.get("warnings") or [])
        else:
            spatial = topology.validate_spatial_topology(atoms, bond_factor=bond_factor, topo=topo)
            valid_ok = bool(spatial.get("ok"))
            errors = list(spatial.get("errors") or [])
            warnings = list(spatial.get("warnings") or [])
    except Exception as exc:  # noqa: BLE001
        return fail(f"空间结构拓扑分析失败：{exc}")

    symbols = list(atoms.get_chemical_symbols())
    lines: list[str] = [
        "## 空间结构拓扑分析",
        f"- 来源：{source_desc}；化学式 {full_formula(symbols)}，{len(atoms)} 原子；判键系数 {bond_factor:g}；"
        f"校验阈值：表面接触 ≥{surface_min_factor:g}×半径和、内部键 ≥{internal_min_factor:g}×半径和、穿入允差 {penetration_tolerance:g} Å",
        "",
        "### 成键拓扑与空间几何",
    ]
    lines.extend(_format_topology_block(compact, max_groups=14, max_contacts=10))
    if ads_result is not None and ads_idx:
        metrics = ads_result.get("metrics") or {}
        tpl = metrics.get("template")
        lines.append("")
        lines.append("### 吸附物空间拓扑校验")
        lines.append(
            f"- 吸附物原子：#{', #'.join(str(i + 1) for i in ads_idx)}（{metrics.get('adsorbate_formula')}，{metrics.get('n_ads_atoms')} 原子）；"
            f"内部连通分量 {metrics.get('internal_components')} 个（大小 {metrics.get('internal_component_sizes')}）"
        )
        if isinstance(tpl, dict) and tpl:
            lines.append(
                f"- 孤立分子模板：{tpl.get('name')}（{tpl.get('formula')}，{tpl.get('natoms')} 原子）；"
                f"模板内部键 {tpl.get('pair_counts')}；实际内部键 {tpl.get('actual_pair_counts')}（共 {tpl.get('actual_bond_count')} 条）"
            )
        elif species or atoms_text:
            lines.append(f"- 模板比对：指定了 {species or '自定义坐标'}，但未能读取模板（见警告）。")
        else:
            lines.append("- 模板比对：未指定 species/atoms_text（跳过与孤立分子模板的成键比对）。")
        lens = metrics.get("internal_bond_lengths") or []
        if lens:
            lines.append("- 吸附物内部键长（Å）：" + ", ".join(f"{x:.3f}" for x in lens[:20]))
        contacts = metrics.get("surface_contacts") or []
        lines.append(
            f"- 吸附物–表面成键接触：**{metrics.get('surface_contact_count', 0)}** 条，表面成键原子（1-based）{metrics.get('surface_bonded_atoms') or []}"
        )
        for c in contacts[:12]:
            lines.append(
                f"  - #{c['ads_index']}–#{c['surface_index']}（{c['pair']}）：{c['distance']:.3f} Å"
                f"（判键上限 {c['threshold']} Å，合理下限 {c.get('min_reasonable', '—')} Å，距离/半径和={c['overlap_ratio']}）"
            )
        if len(contacts) > 12:
            lines.append(f"  - …其余 {len(contacts) - 12} 条略")
        if metrics.get("min_adsorbate_surface_distance") is not None:
            pair = metrics.get("min_adsorbate_surface_pair") or ("?", "?")
            lines.append(
                f"- 吸附物与表面最近距离：{float(metrics['min_adsorbate_surface_distance']):.3f} Å（#{pair[0]}–#{pair[1]}）"
            )
        if metrics.get("lowest_adsorbate_height_above_top") is not None:
            lines.append(
                f"- 吸附物相对表面顶层平面的高度：最低 {float(metrics['lowest_adsorbate_height_above_top']):.3f} Å，"
                f"最高 {float(metrics.get('highest_adsorbate_height_above_top') or 0):.3f} Å"
            )
        if descriptor is not None:
            lines.append(
                f"- 空间描述符：吸附物近邻基底距离（按元素排序前 3 近邻）{descriptor.get('nearest_substrate_distances')}；"
                f"高度 {descriptor.get('ads_heights')}；内部原子对距离 {descriptor.get('internal_pair_distances')}"
            )
    elif multi_result is not None and ads_groups:
        lines.append("")
        lines.append("### 吸附物空间拓扑校验（多吸附物联合）")
        for gi, (g, gres) in enumerate(zip(ads_groups, multi_result.get("groups") or [])):
            gm = gres.get("metrics") or {}
            gtpl = gm.get("template")
            idxs = g.get("indices") or []
            lines.append(
                f"- **吸附物 #{gi + 1}** 原子 #{', #'.join(str(i + 1) for i in idxs)}（{gm.get('adsorbate_formula')}，{gm.get('n_ads_atoms')} 原子）："
                f"模板图同构 {gtpl.get('graph_isomorphic') if isinstance(gtpl, dict) else '—'}；"
                f"内部键 {gm.get('internal_bond_count')} 条；表面接触 {gm.get('surface_contact_count', 0)} 条；"
                f"最低高度 {gm.get('lowest_adsorbate_height_above_top')}；状态 {'✅' if gres.get('ok') else '❌'}"
            )
        for d in (multi_result.get("metrics") or {}).get("inter_group_distances") or []:
            lines.append(
                f"- 吸附物 #{d['groups'][0]} 与 #{d['groups'][1]} 最近距离：{float(d['min_distance']):.3f} Å"
                f"（#{d['pair'][0]}({d['elements'][0]})–#{d['pair'][1]}({d['elements'][1]})，半径和 {d['radius_sum']}）"
                + (" ❌ 过近/碰撞" if d.get("too_close") else "")
            )
    lines.append("")
    lines.append("### 空间合理性结论")
    if errors:
        lines.append(f"- ❌ 未通过（{len(errors)} 项问题" + (f"，{len(warnings)} 项提示" if warnings else "") + "）：")
        for e in errors:
            lines.append(f"  - ❌ {e}")
    elif warnings:
        lines.append(f"- ⚠ 基本合理（{len(warnings)} 项提示）：")
    else:
        lines.append("- ✅ 通过：未发现明显键长、键角、成键或碰撞问题。")
    for w in warnings:
        lines.append(f"  - ⚠ {w}")

    data: dict[str, Any] = {
        "ok": valid_ok, "source": source_desc, "formula": full_formula(symbols), "natoms": len(atoms),
        "bond_factor": bond_factor, "thresholds": {
            "surface_min_factor": surface_min_factor, "internal_min_factor": internal_min_factor,
            "penetration_tolerance": penetration_tolerance,
        },
        "topology": compact, "errors": errors, "warnings": warnings,
        "adsorbate_indices": [i + 1 for i in ads_idx] if ads_idx else [],
    }
    if len(ads_groups) > 1:
        data["adsorbate_groups"] = [[i + 1 for i in g["indices"]] for g in ads_groups]
    if descriptor is not None:
        data["descriptor"] = descriptor
    if ads_result is not None:
        data["adsorption"] = ads_result
    if multi_result is not None:
        data["adsorption_groups"] = multi_result.get("groups") or []
        data["multi_adsorption"] = multi_result
        data["inter_group_distances"] = (multi_result.get("metrics") or {}).get("inter_group_distances") or []
    return {"ok": valid_ok, "message": "\n".join(lines), "data": data}


# --------------------------------------------------------------------------- #
# 3. 吸附构型遍历构建（写入文件 + 可选打开文档）
# --------------------------------------------------------------------------- #
def _safe_name(text: str, max_len: int = 36) -> str:
    cleaned = re.sub(r'[\\/:*?"<>|\s]+', "_", str(text or "").strip()).strip("._")
    return (cleaned[:max_len] or "structure")


def _write_candidate(
    atoms, out_dir: Path, file_name: str, fmt: str, comment: str,
) -> Path:
    return format_convert.write_structure_any(atoms, out_dir / file_name, fmt, comment=comment)


@tool(
    "enumerate_adsorption_configurations",
    "吸附构型遍历构建（吸附构型构建智能体核心工具）：先按 spglib 对称性/局部配位环境识别表面全部不等效吸附位点"
    "（ontop 顶位、bridge 桥位、fcc/hcp/hollow4 空位），再把不等效位点与吸附物单/多位点结合模式组合，刚体放置生成多样化吸附模型："
    "① 单位点模式：吸附物候选锚定原子（默认遍历全部非等价重原子环境，或由 anchor_elements 指定）依次放到每个不等效位点（top/bridge/hollow 分别与 1/2/3/4 个表面原子成键）；"
    "② 多位点/双齿模式：遍历吸附物内两个锚定原子对（默认重原子对，或 multi_pairs 指定）与对称不等效表面位点对（ontop/bridge/hollow 任意组合、双向位点分配），"
    "按 roll_angles 绕锚定轴采样取向，保持分子内部键长键角不变；单位点模式可选按 azimuth_angles 绕表面法向采样方位角（默认非线形多原子分子 0/90/180/270°）。"
    "所有候选依次经过吸附体系约束（a/b≥10 Å、真空≥15 Å、镜像距离>5 Å）与空间拓扑校验"
    "（内部成键与模板图同构一致、键长/键角合理、无重叠/过短键、有合理吸附接触、不穿入表面顶层），再按 WL 拓扑哈希+局部几何描述符快速筛选 + "
    "基底对称性允许的空间匹配确认去除近似重复构型，并按位点类型/模式/锚定原子/位点对分组轮询选取保证多样性；同时给出 chemistry_score 与 recommended/extended 优先级标注"
    "（不丢弃扩展构型）。默认把选中的模型逐个保存为工作区 POSCAR（含固定原子 Selective dynamics）及 sidecar 元数据与 summary.json/summary.md，并可打开首个候选文档。"
    "基底文档若已带吸附物元数据会自动先移除吸附物。",
    {
        "type": "object",
        "properties": {
            "species": {"type": "string", "description": "吸附物名称/化学式/元素符号（如 CO、COOH、CH3OH、NH2、O、H）；可带前导 *"},
            "atoms_text": {"type": "string", "description": "可选：自定义吸附物坐标，每行 '元素 x y z'（与 species 二选一）"},
            "doc": {"type": "string", "description": "可选：基底/清洁表面文档序号（1-based）或标题前缀，默认当前活动文档"},
            "site_types": {"type": "string", "description": "表面位点类型筛选：all 或逗号分隔 ontop/bridge/hollow/fcc/hcp/hollow4，默认 all"},
            "modes": {"type": "string", "description": "吸附模式：single（单位点）、multi（多位点/双齿）或 single,multi，默认 single,multi"},
            "height": {"type": "number", "description": "吸附锚定原子到表面顶层平面的最小高度（Å），默认 2.0；多位点模式较高锚定原子为 height+垂直错位量"},
            "max_models": {"type": "integer", "description": "最终最多保存/返回的去重后构型数（1–200），默认 24"},
            "anchor_elements": {"type": "string", "description": "单位点模式锚定原子：默认 auto=遍历全部非等价重原子环境；也可指定元素如 'C,O' 或 1-based 模板原子序号如 '1,3'"},
            "multi_pairs": {"type": "string", "description": "可选：多位点模式吸附物内锚定原子对（1-based，如 '1-2,1-3'）；默认自动遍历重原子对"},
            "roll_angles": {"type": "string", "description": "可选：多位点模式绕锚定轴的取向角列表（度，如 '0,90,180,270'）；默认 ≥3 原子用 0/90/180/270，双原子用 0"},
            "azimuth_angles": {"type": "string", "description": "可选：单位点模式绕表面法向的方位角列表（度，如 '0,90,180,270'）；默认 auto=非线形多原子分子采样 0/90/180/270，双原子/线形分子用 0"},
            "symprec": {"type": "number", "description": "spglib 对称性识别容差（Å），默认 0.05"},
            "tol": {"type": "number", "description": "位点去重/分层容差（Å），默认 0.35"},
            "dedupe_tolerance": {"type": "number", "description": "近似重复判定的距离/高度容差（Å，0.05–1.0），默认 0.25"},
            "max_tilt": {"type": "number", "description": "多位点模式两锚定原子允许的最大垂直错位（Å），默认 1.2"},
            "max_pairs_per_anchor": {"type": "integer", "description": "每个吸附物锚定原子对最多选取多少个表面位点对代表，默认 12"},
            "max_pairs_per_label_combo": {"type": "integer", "description": "每类位点标签组合最多选取多少个代表配对，默认 3"},
            "output_dir": {"type": "string", "description": "可选：工作区内输出目录（默认 adsorbates/<基底>_<吸附物>_<时间戳>/）"},
            "output_format": {"type": "string", "enum": ["poscar", "cif", "xyz"], "description": "候选结构输出格式，默认 poscar（保留 Selective dynamics 固定原子标记）；每个文件同时写 .meta.json 侧车元数据"},
            "save": {"type": "boolean", "description": "是否写出模型文件与 summary，默认 true"},
            "open_count": {"type": "integer", "description": "写完/返回后打开多少个候选文档标签页：默认 1；0 不打开；-1 打开全部"},
        },
    },
)
def t_enumerate_adsorption_configurations(controller, args):
    try:
        species = _s(args, "species", "")
        atoms_text = _s(args, "atoms_text", "")
        if not species and not atoms_text:
            return fail("请提供吸附物 species 或坐标 atoms_text")
        doc, substrate = _substrate_from_doc(controller, _s(args, "doc"))
        raw_anchor = _s(args, "anchor_elements", "")
        anchor_arg = None if raw_anchor in (None, "", "auto", "all", "any", "*", "全部", "所有") else raw_anchor
        fmt_raw = str(_s(args, "output_format", "poscar") or "poscar")
        fmt = format_convert.normalize_format(fmt_raw)
        if fmt not in ("poscar", "cif", "xyz"):
            return fail("output_format 仅支持 poscar / cif / xyz")
        result = adsorption_builder.enumerate_adsorption_configurations(
            substrate, species=species or None, atoms_text=atoms_text or None,
            site_types=_s(args, "site_types", "all"),
            modes=_s(args, "modes", "single,multi"),
            height=float(_float(args, "height", 2.0) or 2.0),
            max_models=int(_int(args, "max_models", 24) or 24),
            anchor_elements=anchor_arg,
            multi_pairs=_s(args, "multi_pairs", None),
            roll_angles=_s(args, "roll_angles", None),
            azimuth_angles=_s(args, "azimuth_angles", None),
            dedupe_tolerance=float(_float(args, "dedupe_tolerance", 0.25) or 0.25),
            symprec=float(_float(args, "symprec", 0.05) or 0.05),
            tol=float(_float(args, "tol", 0.35) or 0.35),
            max_tilt=float(_float(args, "max_tilt", 1.2) or 1.2),
            max_pairs_per_anchor=int(_int(args, "max_pairs_per_anchor", 12) or 12),
            max_pairs_per_label_combo=int(_int(args, "max_pairs_per_label_combo", 3) or 3),
        )
    except Exception as exc:  # noqa: BLE001
        return fail(f"吸附构型遍历构建失败：{exc}")

    ws = _workspace(controller)
    do_save = _bool(args, "save", True)
    ads = result.get("adsorbate") or {}
    sub = result.get("substrate") or {}
    ads_name = str(ads.get("name") or species or "adsorbate")
    sub_formula = str(sub.get("formula") or "substrate")
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir_rel = ""
    out_dir: Path | None = None
    save_errors: list[str] = []
    if do_save:
        try:
            out_dir, output_dir_rel = _ws_dir(
                controller, _s(args, "output_dir", ""),
                f"adsorbates/{_safe_name(sub_formula, 24)}_{_safe_name(ads_name, 24)}_{stamp}",
            )
            out_dir.mkdir(parents=True, exist_ok=True)
        except Exception as exc:  # noqa: BLE001
            return fail(f"输出目录无效：{exc}")

    structures = list(result.get("structures") or [])
    candidates_out: list[dict[str, Any]] = []
    ext = format_convert.SUPPORTED_FORMATS[fmt]["ext"]
    for i, cand in enumerate(result.get("candidates") or []):
        atoms = structures[i] if i < len(structures) else None
        ads_idx0 = [int(x) for x in cand.get("adsorbate_indices") or []]
        public = {k: v for k, v in cand.items() if k not in ("atoms", "descriptor", "topology_metrics", "add_info", "adsorbate_indices")}
        public["adsorbate_indices"] = [x + 1 for x in ads_idx0]
        public["added_indices_0based"] = ads_idx0
        cid = str(public.get("id") or f"M{i + 1:03d}")
        public["id"] = cid
        mode = str(public.get("mode") or "single")
        labels = [str(x) for x in (public.get("site_labels") or [])]
        anchors = [str(x) for x in (public.get("anchor_elements") or [])]
        if out_dir is not None and atoms is not None:
            file_stem = _safe_name(f"{cid}_{mode}_{'-'.join(labels) or 'site'}_{'-'.join(anchors) or 'ads'}", 64)
            file_path = out_dir / f"{file_stem}{ext}"
            meta_path = file_path.with_name(file_path.name + ".meta.json")
            site_desc = "+".join(labels) or "site"
            comment = f"{ads_name} on {sub_formula} | {cid} | {mode} | sites={site_desc} | Generated by 建模助手"
            try:
                _write_candidate(atoms, out_dir, file_path.name, fmt, comment)
                public["file"] = str(file_path)
                public["file_name"] = file_path.name
                public["relative_file"] = _rel(file_path, ws)
                sidecar = {
                    "candidate_id": cid, "species": ads_name, "species_template": species or ads_name,
                    "adsorbate_formula": ads.get("formula"), "substrate_formula": sub_formula,
                    "adsorbate_indices_1based": [x + 1 for x in ads_idx0], "added_indices": ads_idx0,
                    "mode": mode, "site_labels": labels, "site_class_ids": public.get("site_class_ids"),
                    "site_fracs": public.get("site_fracs"), "anchor_atoms": public.get("anchor_atoms"),
                    "anchor_elements": public.get("anchor_elements"),
                    "anchor_structure_indices": public.get("anchor_structure_indices"),
                    "height": public.get("height"),
                    "roll_deg": public.get("roll_deg"), "azimuth_deg": public.get("azimuth_deg"),
                    "chemistry_score": public.get("chemistry_score"), "priority": public.get("priority"),
                    "score_notes": public.get("score_notes"),
                    "vertical_offset": public.get("vertical_offset"),
                    "anchor_heights": public.get("anchor_heights"),
                    "n_surface_bonds": public.get("n_surface_bonds"),
                    "surface_bonded_atoms": public.get("surface_bonded_atoms"),
                    "min_adsorbate_surface_distance": public.get("min_adsorbate_surface_distance"),
                    "lowest_adsorbate_height_above_top": public.get("lowest_adsorbate_height_above_top"),
                    "constraints_ok": public.get("constraints_ok"), "topology_ok": public.get("topology_ok"),
                    "topology_graph_hash": public.get("topology_graph_hash"),
                    "output_format": fmt, "file": file_path.name,
                }
                meta_path.write_text(json.dumps(sidecar, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
            except Exception as exc:  # noqa: BLE001
                save_errors.append(f"{cid}: {exc}")
                public["relative_file"] = ""
        candidates_out.append(public)

    # 更新结果中的候选（对外 1-based 下标 + 文件路径），并生成 Markdown 报告
    result_view = dict(result)
    result_view.pop("structures", None)
    result_view["candidates"] = candidates_out
    markdown = adsorption_builder.summarize_enumeration_markdown(result_view, max_rows=60)
    if output_dir_rel:
        markdown += f"\n\n- 输出目录：`{output_dir_rel}`（每个候选结构附同名 `.meta.json` 侧车元数据；目录含 `summary.json` / `summary.md`）"
    elif not do_save:
        markdown += "\n\n- 未写出文件（save=false）。"
    if save_errors:
        markdown += "\n- ⚠ 部分候选写出失败：" + "；".join(save_errors[:5])

    opened_titles: list[str] = []
    open_count_raw = _int(args, "open_count", 1)
    open_count = 1 if open_count_raw is None else int(open_count_raw)
    if do_save and out_dir is not None and open_count != 0 and candidates_out:
        n_open = len(candidates_out) if open_count < 0 else min(open_count, len(candidates_out))
        new_doc_fn = getattr(controller, "new_document", None)
        if callable(new_doc_fn):
            for i in range(n_open):
                cand = candidates_out[i]
                atoms = structures[i] if i < len(structures) else None
                rel_file = cand.get("relative_file") or ""
                if atoms is None or not rel_file:
                    continue
                ads_idx0 = list(cand.get("added_indices_0based") or [])
                labels = list(cand.get("site_labels") or [])
                anchors = list(cand.get("anchor_elements") or [])
                site_fracs = cand.get("site_fracs") or []
                entry = {
                    "name": ads_name, "formula": ads.get("formula"),
                    "added_indices": ads_idx0, "n_added": len(ads_idx0),
                    "site_label": labels[0] if labels else None,
                    "site_frac": site_fracs[0] if site_fracs else None,
                    "height": cand.get("height"), "anchor_element": anchors[0] if anchors else None,
                    "binding_mode": cand.get("mode"), "site_labels": labels,
                    "anchor_atoms": cand.get("anchor_atoms"), "anchor_elements": anchors,
                    "candidate_id": cand.get("id"), "constraints": {"ok": bool(cand.get("constraints_ok", True))},
                }
                title_base = f"{sub_formula}+{ads_name}_{cand.get('id')}_{cand.get('mode')}_{'-'.join(labels)}"
                try:
                    doc_new = new_doc_fn(
                        atoms, title=_safe_name(title_base, 48), path=str(cand.get("file") or ""), dirty=False,
                        kind="adsorption",
                        meta={"kind": "adsorption", "adsorbates": [entry], "adsorbate": entry,
                              "candidate_id": cand.get("id"), "binding_mode": cand.get("mode")},
                    )
                    opened_titles.append(str(getattr(doc_new, "title", title_base)))
                except Exception as exc:  # noqa: BLE001
                    save_errors.append(f"打开候选 {cand.get('id')} 失败：{exc}")

    if output_dir_rel and out_dir is not None and do_save:
        summary_payload: dict[str, Any] = {}
        for key, value in result.items():
            if key in ("structures", "candidates"):
                continue
            summary_payload[key] = value
        summary_payload["candidates"] = candidates_out
        summary_payload["output_dir"] = output_dir_rel
        summary_payload["output_format"] = fmt
        summary_payload["opened_docs"] = opened_titles
        try:
            (out_dir / "summary.json").write_text(
                json.dumps(summary_payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
            )
            (out_dir / "summary.md").write_text(markdown, encoding="utf-8")
        except Exception as exc:  # noqa: BLE001
            save_errors.append(f"写出 summary 失败：{exc}")
            markdown += f"\n- ⚠ 写出 summary 失败：{exc}"

    if opened_titles:
        markdown += "\n- 已打开候选文档：" + "、".join(f"「{t}」" for t in opened_titles)
    elif do_save and candidates_out:
        markdown += "\n- 未打开候选文档（open_count=0）；可用 open_structure 打开工作区中的候选文件。"
    data = {
        "doc": str(getattr(doc, "title", "") or "当前文档"),
        "substrate": sub, "adsorbate": ads, "site_info": result.get("site_info"),
        "binding_modes": result.get("binding_modes"),
        "candidates": candidates_out,
        "total_generated": result.get("total_generated"),
        "total_valid_before_dedupe": result.get("total_valid_before_dedupe"),
        "total_deduped": result.get("total_deduped"),
        "duplicates_removed": result.get("duplicates_removed"),
        "duplicates": result.get("duplicates"),
        "rejected_count": result.get("rejected_count"), "rejection_counts": result.get("rejection_counts"),
        "rejected_examples": result.get("rejected_examples"),
        "truncated_by_max_models": result.get("truncated_by_max_models"),
        "discarded_not_selected_count": result.get("discarded_not_selected_count"),
        "selection_summary": result.get("selection_summary"),
        "dedupe_tolerance": result.get("dedupe_tolerance"), "height": result.get("height"),
        "output_dir": output_dir_rel, "output_format": fmt,
        "opened_docs": opened_titles, "save_errors": save_errors,
    }
    return ok(markdown, **data)


# --------------------------------------------------------------------------- #
# 3b. 候选库浏览/筛选（只读，不触发任何计算）
# --------------------------------------------------------------------------- #
@tool(
    "list_adsorption_candidates",
    "浏览并筛选已生成的吸附构型候选库（只读，仅列出模型，不启动 CHGNet 或任何计算）：读取 "
    "enumerate_adsorption_configurations 输出目录的 summary.json，按模式（single/multi）、优先级（recommended/extended）、"
    "位点标签、有效性筛选并返回候选表（ID、位点、锚定原子、高度、方位/roll、化学评分/优先级、接触数、文件路径）；"
    "可随后用 open_structure 打开候选文件（自动恢复侧车吸附物元数据）。省略 input_dir 时自动选择工作区 adsorbates/ 下最近生成的候选库。",
    {
        "type": "object",
        "properties": {
            "input_dir": {"type": "string", "description": "可选：候选库目录（相对工作区，如 adsorbates/Cu64_CO_20261223_120000）；省略则自动选最近生成的 adsorbates/*/summary.json"},
            "mode": {"type": "string", "description": "可选：按模式筛选 single / multi"},
            "priority": {"type": "string", "description": "可选：按优先级筛选 recommended / extended"},
            "site_label": {"type": "string", "description": "可选：按位点标签筛选（子串匹配，如 ontop / bridge / fcc / hcp / hollow4）"},
            "only_valid": {"type": "boolean", "description": "为 true 时仅列出 constraints_ok 与 topology_ok 为真的候选，默认 false"},
            "limit": {"type": "integer", "description": "最多列出条数，默认 60"},
        },
    },
)
def t_list_adsorption_candidates(controller, args):
    try:
        ws = _workspace(controller)
        raw_dir = _s(args, "input_dir", "")
        summary_path: Path | None = None
        rel_dir = ""
        if raw_dir not in (None, ""):
            base = Path(str(raw_dir).strip().strip('"').strip("'")).expanduser()
            if not base.is_absolute():
                base = ws / base
            base = base.resolve()
            try:
                base.relative_to(ws)
            except ValueError as exc:
                raise ValueError(f"候选库目录必须位于当前工作区内：{base}") from exc
            summary_path = base / "summary.json" if base.is_dir() else base
            if not summary_path.is_file():
                raise FileNotFoundError(f"候选库 summary.json 不存在：{summary_path}")
            rel_dir = _rel(base if base.is_dir() else base.parent, ws)
        else:
            roots = [ws / "adsorbates", ws]
            found: list[Path] = []
            for root in roots:
                if root.is_dir():
                    found.extend(p for p in root.glob("*/summary.json") if p.is_file())
            if (ws / "summary.json").is_file():
                found.append(ws / "summary.json")
            if not found:
                raise FileNotFoundError("工作区内没有找到候选库 summary.json（请先用 enumerate_adsorption_configurations 生成并保存候选）")
            summary_path = max(found, key=lambda p: p.stat().st_mtime)
            rel_dir = _rel(summary_path.parent, ws)
        try:
            raw = json.loads(summary_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise ValueError(f"读取候选库 summary.json 失败：{exc}") from exc
        candidates = [c for c in (raw.get("candidates") or []) if isinstance(c, dict)]
    except Exception as exc:  # noqa: BLE001
        return fail(f"读取吸附构型候选库失败：{exc}")

    mode_filter = str(_s(args, "mode", "") or "").strip().lower()
    prio_filter = str(_s(args, "priority", "") or "").strip().lower()
    label_filter = str(_s(args, "site_label", "") or "").strip().lower()
    only_valid = _bool(args, "only_valid", False)
    limit = max(1, min(500, int(_int(args, "limit", 60) or 60)))

    def _match(c: dict[str, Any]) -> bool:
        if mode_filter and str(c.get("mode") or "").lower() != mode_filter:
            return False
        if prio_filter and str(c.get("priority") or "").lower() != prio_filter:
            return False
        if label_filter and not any(label_filter in str(lbl).lower() for lbl in (c.get("site_labels") or [])):
            return False
        if only_valid and not (bool(c.get("constraints_ok", True)) and bool(c.get("topology_ok", True))):
            return False
        return True

    filtered = [c for c in candidates if _match(c)]
    shown = filtered[:limit]
    ads = raw.get("adsorbate") or {}
    sub = raw.get("substrate") or {}
    counts_mode: dict[str, int] = {}
    counts_prio: dict[str, int] = {}
    for c in filtered:
        m = str(c.get("mode") or "?")
        p = str(c.get("priority") or "extended")
        counts_mode[m] = counts_mode.get(m, 0) + 1
        counts_prio[p] = counts_prio.get(p, 0) + 1
    lines: list[str] = [
        "## 吸附构型候选库（仅列出已生成模型，不启动计算）",
        f"- 目录：`{rel_dir or '.'}`（summary: `{_rel(summary_path, ws)}`）",
        f"- 体系：{ads.get('name') or ads.get('formula') or '—'}（{ads.get('formula') or '—'}）on {sub.get('formula') or '—'}；"
        f"候选库共 **{len(candidates)}** 个候选（当前筛选 {len(filtered)} 个；显示 {len(shown)} 个）",
        f"- 筛选统计：按模式 {counts_mode}；按优先级 {counts_prio}",
    ]
    if raw.get("total_generated") is not None or raw.get("duplicates_removed") is not None:
        lines.append(
            f"- 生成/校验/去重摘要：生成 {raw.get('total_generated')} → 有效 {raw.get('total_valid_before_dedupe')} → "
            f"去重后 {raw.get('total_deduped')}（去除近似重复 {raw.get('duplicates_removed')}）"
        )
    if shown:
        lines.append("")
        lines.append("| # | 模式 | 位点 | 锚定原子 | 高度(Å) | 方位/roll(°) | 优先级/评分 | 接触 | 审计/拓扑 | 文件 |")
        lines.append("| --- | --- | --- | --- | ---: | --- | --- | ---: | --- | --- |")
        for c in shown:
            cid = str(c.get("id") or "")
            anchors = c.get("anchor_atoms") or []
            anchor_els = c.get("anchor_elements") or []
            anchor_text = " / ".join(f"#{a}({e})" for a, e in zip(anchors, anchor_els)) or "—"
            labels_text = "+".join(str(x) for x in (c.get("site_labels") or [])) or "—"
            az = c.get("azimuth_deg")
            az_text = "—" if az is None else f"{float(az):g}"
            roll_text = f"{float(c.get('roll_deg') or 0):g}"
            prio_raw = str(c.get("priority") or "extended")
            prio_text = ("推荐" if prio_raw == "recommended" else "扩展") + f" / {float(c.get('chemistry_score') or 0):g}"
            ok_text = ("✓" if bool(c.get("constraints_ok", True)) else "✗") + "/" + ("✓" if bool(c.get("topology_ok", True)) else "✗")
            height = c.get("height")
            lines.append(
                f"| {cid} | {c.get('mode') or ''} | {labels_text} | {anchor_text} | "
                f"{('—' if height is None else f'{float(height):.2f}')} | {az_text}/{roll_text} | {prio_text} | "
                f"{c.get('n_surface_bonds', '—')} | {ok_text} | `{c.get('relative_file') or c.get('file_name') or '—'}` |"
            )
        if len(filtered) > len(shown):
            lines.append(f"\n…… 其余 {len(filtered) - len(shown)} 个候选可按条件或增大 limit 查看。")
    else:
        lines.append("\n- 当前筛选条件下没有候选。")
    lines.append("")
    lines.append(
        "- 提示：可用 `open_structure(path=...)` 打开候选用 3D 查看（会自动读取同名 `.meta.json` 恢复吸附物元数据，"
        "再用 `audit_model` / `analyze_structure_topology` 静态检查）；本工具与候选构建流程只生成/检查模型，"
        "不会自动启动 CHGNet 计算。"
    )
    public = []
    for c in shown:
        public.append({
            k: c.get(k) for k in (
                "id", "mode", "site_labels", "site_class_ids", "anchor_atoms", "anchor_elements", "height",
                "azimuth_deg", "roll_deg", "priority", "chemistry_score", "n_surface_bonds",
                "min_adsorbate_surface_distance", "lowest_adsorbate_height_above_top",
                "constraints_ok", "topology_ok", "relative_file", "file_name",
            ) if c.get(k) is not None
        })
    return ok(
        "\n".join(lines),
        input_dir=rel_dir, summary_path=_rel(summary_path, ws), total_candidates=len(candidates),
        filtered_count=len(filtered), shown=len(shown), counts_by_mode=counts_mode, counts_by_priority=counts_prio,
        candidates=public,
    )


# --------------------------------------------------------------------------- #
# 4. 近似重复吸附构型归并（只读）
# --------------------------------------------------------------------------- #
@tool(
    "deduplicate_adsorption_configurations",
    "基于空间拓扑+局部几何描述符对一组吸附构型候选进行近似重复归并/去重（只读）：读取工作区内候选结构文件（可直接指向 "
    "enumerate_adsorption_configurations 的输出目录或具体文件列表），从同名 .meta.json 侧车（或 summary.json）读取吸附物原子序号，"
    "计算每个构型的 WL 拓扑哈希、吸附物–表面接触模式、各吸附原子最近基底距离、相对表面顶层高度、内部原子对距离，"
    "先用描述符按容差 tol 快速筛选，再用基底 spglib 对称操作允许的元素匹配空间距离确认真实重复（避免同距离分布但取向不同的构型被误合并），"
    "分组列出代表构型与重复成员；用于验证候选库多样性、剔除近似重复模型。",
    {
        "type": "object",
        "properties": {
            "input_dir": {"type": "string", "description": "可选：工作区内候选目录（如 enumerate 的输出目录）；与 files 至少提供一个"},
            "files": {"type": "array", "items": {"type": "string"}, "description": "可选：工作区内候选结构文件路径列表（相对工作区）"},
            "adsorbate_indices": {"type": "string", "description": "可选：所有文件通用的吸附物原子序号（1-based，如 '65-68'）；省略时从 .meta.json / summary.json 读取"},
            "tol": {"type": "number", "description": "近似重复判定的距离/高度容差（Å，0.05–1.0），默认 0.25"},
        },
    },
)
def t_deduplicate_adsorption_configurations(controller, args):
    try:
        ws = _workspace(controller)
        tol = max(0.05, min(1.0, float(_float(args, "tol", 0.25) or 0.25)))
        paths: list[Path] = []
        raw_files = args.get("files")
        if isinstance(raw_files, str):
            raw_files = [x.strip() for x in raw_files.replace(";", ",").split(",") if x.strip()]
        if isinstance(raw_files, list) and raw_files:
            for raw in raw_files:
                p, _relpath = _ws_existing(controller, raw, "候选结构文件")
                if p not in paths:
                    paths.append(p)
        raw_dir = _s(args, "input_dir", "")
        if raw_dir not in (None, ""):
            text = str(raw_dir).strip().strip('"').strip("'")
            base = Path(text).expanduser()
            if not base.is_absolute():
                base = ws / base
            base = base.resolve()
            try:
                base.relative_to(ws)
            except ValueError as exc:
                raise ValueError(f"输入目录必须位于当前工作区内：{base}") from exc
            if not base.is_dir():
                raise FileNotFoundError(f"输入目录不存在：{base}")
            skip_suffixes = {".json", ".md", ".png", ".csv", ".txt"}
            for p in sorted(base.iterdir()):
                if not p.is_file() or p.name.startswith("."):
                    continue
                if p.suffix.lower() in skip_suffixes or p.name.endswith(".meta.json"):
                    continue
                if p not in paths:
                    paths.append(p)
        if not paths:
            return fail("请提供 input_dir 或 files（enumerate_adsorption_configurations 输出的候选结构文件）")
        explicit_idx = _indices(args, "adsorbate_indices", None) if args.get("adsorbate_indices") not in (None, "") else None
        records: list[dict[str, Any]] = []
        sym_cache: dict[tuple, list[tuple[Any, Any]]] = {}
        for p in paths:
            atoms, finfo = format_convert.read_structure_any(p)
            if len(atoms) == 0:
                raise ValueError(f"结构文件为空：{_rel(p, ws)}")
            side = _load_sidecar_meta(p)
            ads_idx = explicit_idx
            if ads_idx and any(i < 0 or i >= len(atoms) for i in ads_idx):
                raise ValueError(f"adsorbate_indices 超出结构原子数（{len(atoms)}，1-based 序号）")
            if not ads_idx:
                ads_idx = _sidecar_ads_indices(side, len(atoms))
            if not ads_idx:
                raise ValueError(
                    f"无法确定候选 {_rel(p, ws)} 的吸附物原子序号：缺少同名 .meta.json/summary.json 且未提供 adsorbate_indices；"
                    "请使用 enumerate_adsorption_configurations 生成的文件或显式提供 1-based adsorbate_indices"
                )
            desc = topology.adsorption_descriptor(atoms, ads_idx)
            sym_ops: list[tuple[Any, Any]] = []
            try:
                ads_set = set(ads_idx)
                sub = atoms[[i for i in range(len(atoms)) if i not in ads_set]]
                cell_key = tuple(round(float(v), 4) for v in np.asarray(atoms.cell.array, dtype=float).ravel())
                key = (len(atoms), len(ads_idx), tuple(atoms.get_chemical_symbols()), cell_key)
                if key not in sym_cache:
                    ops, _method = topology.surface_symmetry_ops(sub)
                    sym_cache[key] = ops
                sym_ops = sym_cache[key]
            except Exception:
                sym_ops = []
            records.append({
                "path": p, "relative_file": _rel(p, ws), "atoms": atoms, "ads_indices": ads_idx,
                "descriptor": desc, "format": finfo.get("format"), "meta": side, "sym_ops": sym_ops,
            })
    except Exception as exc:  # noqa: BLE001
        return fail(f"吸附构型去重分析失败：{exc}")

    clusters: list[dict[str, Any]] = []
    for rec in records:
        matched = None
        for cluster in clusters:
            rep = cluster["_rep"]
            try:
                is_dup = topology.structures_are_duplicates(
                    rec["atoms"], rec["ads_indices"], rep["atoms"], rep["ads_indices"],
                    desc_a=rec["descriptor"], desc_b=rep["descriptor"], tol=tol,
                    sym_ops=rep.get("sym_ops") or None,
                )
            except Exception:
                try:
                    is_dup = topology.configs_are_duplicates(rec["descriptor"], rep["descriptor"], tol=tol)
                except Exception:
                    is_dup = False
            if is_dup:
                matched = cluster
                break
        if matched is None:
            matched = {"id": f"U{len(clusters) + 1:03d}", "representative": rec, "members": [rec], "_rep": rec}
            clusters.append(matched)
        else:
            matched["members"].append(rec)

    duplicate_count = sum(len(c["members"]) - 1 for c in clusters)
    lines: list[str] = [
        "## 吸附构型近似重复归并（空间拓扑 + 局部几何描述符）",
        f"- 输入候选文件 **{len(records)}** 个；容差 tol={tol} Å；归并为 **{len(clusters)}** 个唯一构型，"
        f"标记近似重复 **{duplicate_count}** 个",
        "- 判据：WL 成键拓扑哈希一致 + 吸附物–表面接触元素对/数量/距离一致（±tol）+ 各吸附原子最近 3 个基底距离一致（±tol）+ "
        "相对表面顶层高度一致（±tol）+ 内部原子对距离基本一致（±0.05 Å）；并通过基底 spglib 对称操作允许的空间元素匹配确认（max 匹配距离 ≤ tol），"
        "避免同距离分布但取向/位置不同的构型被误合并",
        "",
        "### 唯一构型分组",
    ]
    clusters_out: list[dict[str, Any]] = []
    for cl in clusters:
        rep = cl["representative"]
        desc = rep["descriptor"]
        side = rep.get("meta") or {}
        cid = side.get("candidate_id") or side.get("id") or ""
        mode = side.get("mode") or ""
        labels = side.get("site_labels") or []
        lines.append(
            f"- **{cl['id']}** 代表：`{rep['relative_file']}`"
            + (f"（{cid} {mode} sites={labels}）" if cid else "")
            + f"；成员 {len(cl['members'])} 个；吸附物原子 #{', #'.join(str(i + 1) for i in rep['ads_indices'])}；"
            f"图哈希 `{desc.get('graph_hash')}`；表面接触 {len(desc.get('contacts') or [])} 条"
        )
        dups = [m for m in cl["members"] if m is not rep]
        for m in dups:
            mcid = (m.get("meta") or {}).get("candidate_id") or ""
            lines.append(
                f"  - 近似重复：`{m['relative_file']}`"
                + (f"（{mcid}）" if mcid else "")
                + f"；高度 {m['descriptor'].get('ads_heights')}；接触 {m['descriptor'].get('contacts')}"
            )
        clusters_out.append({
            "id": cl["id"],
            "representative": rep["relative_file"],
            "representative_candidate_id": cid or None,
            "duplicates": [
                {"file": m["relative_file"], "candidate_id": (m.get("meta") or {}).get("candidate_id")}
                for m in dups
            ],
            "members": [m["relative_file"] for m in cl["members"]],
            "descriptor": desc,
        })
    data = {
        "input_count": len(records), "unique_count": len(clusters), "duplicate_count": duplicate_count,
        "tolerance": tol, "clusters": clusters_out,
    }
    return ok("\n".join(lines), **data)
