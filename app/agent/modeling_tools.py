"""建模与审查扩展工具：几何测量、Slab 指标、成键分析、对称性、结构对比、折叠晶胞、移除吸附物。

由 app/agent/tools.py 在末尾导入并注册到全局 TOOLS；只读工具同时加入计划模式放行集合。
"""
from __future__ import annotations

import base64
import csv
import re
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from .tools import _bool, _float, _indices, _int, _s, fail, ok, tool
from ..core import format_convert, modeling, ops, rdf, structure
from ..core.io import full_formula, read_structure


def _resolve_doc(controller, target: Any = None):
    """按序号 / 标题（前缀）/ 当前活动文档解析文档对象。"""
    docs = list(getattr(controller, "docs", []) or [])
    active = controller.active_doc() if hasattr(controller, "active_doc") else (docs[0] if docs else None)
    if target is None or str(target).strip() == "":
        if active is None:
            raise ValueError("当前没有打开的结构文档，请先 open_structure / mp_import_cif / 建模生成结构")
        return active
    if isinstance(target, int) and not isinstance(target, bool):
        idx = int(target) - 1
        if 0 <= idx < len(docs):
            return docs[idx]
        raise ValueError(f"文档序号 {target} 超出范围（当前共 {len(docs)} 个文档）")
    text = str(target).strip().lstrip("#")
    if text.isdigit():
        idx = int(text) - 1
        if 0 <= idx < len(docs):
            return docs[idx]
        raise ValueError(f"文档序号 {target} 超出范围（当前共 {len(docs)} 个文档）")
    for d in docs:
        if d.title == text:
            return d
    matches = [d for d in docs if d.title.lower().startswith(text.lower())]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise ValueError(f"文档标题前缀「{text}」匹配到多个文档：" + "、".join(d.title for d in matches[:5]))
    titles = "、".join(f"「{d.title}」" for d in docs) or "（无）"
    raise ValueError(f"找不到文档「{text}」（已打开：{titles}）；可先用 list_docs 查看")


def _doc_meta(doc) -> dict[str, Any]:
    meta = dict(getattr(doc, "meta", None) or {})
    meta.setdefault("kind", getattr(doc, "kind", "structure"))
    return meta


# --------------------------------------------------------------------------- #
# 几何测量
# --------------------------------------------------------------------------- #
@tool(
    "measure_geometry",
    "测量结构中原子间距离 / 键角 / 二面角（1-based 原子序号，周期结构自动使用最小镜像）。"
    "可用 indices 传 2 个原子测距离、3 个测键角（第 2 个为顶点）、4 个测二面角；"
    "也可用 queries=[{indices:[...], mode:'auto|distance|angle|dihedral'}, ...] 一次测多组。可选 doc 指定文档序号或标题前缀（默认当前活动文档）。",
    {
        "type": "object",
        "properties": {
            "indices": {"type": "array", "items": {"type": "integer"}, "description": "2/3/4 个原子序号（1-based）；2→距离，3→键角（第 2 个为顶点），4→二面角"},
            "mode": {"type": "string", "enum": ["auto", "distance", "angle", "dihedral"], "description": "测量类型，默认 auto 按原子个数判断"},
            "queries": {
                "type": "array",
                "items": {"type": "object"},
                "description": "可选：多组测量 [{indices:[...], mode:'auto'}]；提供时忽略顶层 indices/mode",
            },
            "doc": {"type": "string", "description": "可选：文档序号（1-based）或标题前缀，默认当前活动文档"},
        },
    },
)
def t_measure_geometry(controller, args):
    try:
        doc = _resolve_doc(controller, _s(args, "doc"))
        atoms = doc.atoms
        raw_queries = args.get("queries")
        if isinstance(raw_queries, list) and raw_queries:
            queries = [q if isinstance(q, dict) else {"indices": q} for q in raw_queries]
        else:
            queries = [{"indices": args.get("indices"), "mode": args.get("mode", "auto")}]
        results: list[dict[str, Any]] = []
        for i, q in enumerate(queries):
            raw_idx = q.get("indices")
            if raw_idx is None:
                raise ValueError(f"第 {i + 1} 组测量缺少 indices")
            idx_list = _indices({"indices": raw_idx}, "indices", len(atoms))
            if not idx_list:
                raise ValueError(f"第 {i + 1} 组测量 indices 为空或格式不正确")
            r = modeling.measure_geometry(atoms, idx_list, mode=str(q.get("mode") or "auto"))
            results.append(r)
        title = str(getattr(doc, "title", "") or "当前文档")
        lines = [f"几何测量（文档「{title}」，共 {len(atoms)} 原子）："]
        lines.extend(f"- {r['text']}" for r in results)
        return ok("\n".join(lines), results=results, doc=title)
    except Exception as exc:  # noqa: BLE001
        return fail(f"几何测量失败：{exc}")


# --------------------------------------------------------------------------- #
# Slab / 吸附体系指标
# --------------------------------------------------------------------------- #
@tool(
    "inspect_slab",
    "检查当前 slab / 吸附体系的几何指标并核对吸附体系约束（只读）：面内 a/b/γ、c 长度、slab 厚度、底部距晶胞底高度、顶部真空、"
    "c 方向真空（c−厚度）、原子层数与每层原子/固定数、固定原子数与 z 范围、吸附物镜像距离；"
    "校验 a/b ≥ 10 Å（特殊 8–10 Å 允许）、真空 ≥ 15 Å、吸附物与周期镜像距离 > 5 Å。可选 doc 指定文档（1-based 序号或标题前缀）。",
    {
        "type": "object",
        "properties": {"doc": {"type": "string", "description": "可选：文档序号（1-based）或标题前缀，默认当前活动文档"}},
    },
)
def t_inspect_slab(controller, args):
    try:
        doc = _resolve_doc(controller, _s(args, "doc"))
        info = modeling.slab_metrics(doc.atoms, _doc_meta(doc))
    except Exception as exc:  # noqa: BLE001
        return fail(f"Slab 指标分析失败：{exc}")
    m = info["surface"]
    lines = [
        "## Slab / 吸附体系指标",
        f"- 文档：**{getattr(doc, 'title', '')}**（{info['formula']}，{info['natoms']} 原子；固定 {info['fixed_atoms']}）",
        f"- 晶格：a={m['a']:.3f} Å，b={m['b']:.3f} Å，c={m['c']:.3f} Å，γ={m['gamma']:.2f}°",
        f"- slab 几何：厚度 {m['thickness']:.3f} Å，底部距晶胞底 {info['bottom_gap']:.3f} Å，顶部真空 {info['top_vacuum']:.3f} Å，"
        f"c 方向真空（c−厚度）{m['vacuum']:.3f} Å",
        f"- 原子层：{info['layers']} 层（基底 {info['substrate_layers']} 层）"
        + ("；固定原子 z 范围 {:.2f}–{:.2f} Å".format(*info["fixed_z_range"]) if info.get("fixed_z_range") else ""),
    ]
    if info["adsorbates"]:
        ads = info["adsorbates"][0]
        lines.append(
            f"- 吸附物：{ads['formula']}（{ads['count']} 原子，序号 #{', #'.join(str(i) for i in ads['indices'][:12])}）；"
            f"与周期镜像吸附物种最近距离 {ads['image_distance']:.3f} Å"
        )
    chk = info["checks"]
    if m["thickness"] >= 3.0:
        lines.append(
            "- 吸附体系约束："
            f"a/b ≥ 10 Å {'✓' if chk['ab_recommended'] else ('⚠ 8–10 Å 可放行' if chk['ab_hard_ok'] else '✗ <8 Å 不允许')}；"
            f"真空 ≥ 15 Å {'✓' if chk['vacuum_ok'] else '✗'}；"
            + (f"镜像距离 > 5 Å {'✓' if (chk.get('image_distance') or 0) > 5 else '✗'}" if "image_distance" in chk else "（未检测到吸附物）")
        )
    if info.get("layer_info"):
        lines.append("- 分层（自底向上）：" + "；".join(
            f"L{it['layer']} z={it['z_mean']:.2f} Å（{it['n_atoms']} 原子" + (f"，固定 {it['n_fixed']}" if it["n_fixed"] else "") + "）"
            for it in info["layer_info"][:16]
        ) + ("…" if len(info["layer_info"]) > 16 else ""))
    for w in info.get("warnings") or []:
        lines.append(f"- ⚠ {w}")
    for e in info.get("errors") or []:
        lines.append(f"- ❌ {e}")
    if not info.get("warnings") and not info.get("errors"):
        lines.append("- 未发现几何约束问题。")
    return {"ok": bool(info.get("ok", True)), "message": "\n".join(lines), "data": info}


# --------------------------------------------------------------------------- #
# 成键分析
# --------------------------------------------------------------------------- #
@tool(
    "analyze_bonds",
    "分析当前结构的成键情况（只读）：化学键数量、按元素对的键长统计（数量/最短/最长/平均）、各元素配位数（平均/最小/最大）、"
    "孤立原子、原子重叠与过近接触列表、最短原子间距。可选 doc 指定文档（1-based 序号或标题前缀）。",
    {
        "type": "object",
        "properties": {
            "doc": {"type": "string", "description": "可选：文档序号（1-based）或标题前缀，默认当前活动文档"},
            "max_short": {"type": "integer", "description": "重叠/过近接触最多列出条数，默认 12"},
        },
    },
)
def t_analyze_bonds(controller, args):
    try:
        doc = _resolve_doc(controller, _s(args, "doc"))
        info = modeling.bond_analysis(doc.atoms, max_short=max(1, min(60, int(_int(args, "max_short", 12) or 12))))
    except Exception as exc:  # noqa: BLE001
        return fail(f"成键分析失败：{exc}")
    lines = [
        "## 成键分析",
        f"- 文档：**{getattr(doc, 'title', '')}**（{info['formula']}，{info['natoms']} 原子）",
    ]
    md = info.get("min_distance")
    if md:
        lines.append(f"- 最短原子间距：{md['distance']:.4f} Å（#{md['i']} {md['symbols'][0]} – #{md['j']} {md['symbols'][1]}）")
    lines.append(f"- 共识别 {info['bonds']} 个化学键（判键阈值 1.25 × 共价半径和）")
    if info["bond_groups"]:
        lines.append("- 键长统计：")
        for g in info["bond_groups"]:
            rng = f"{g['min']:.3f} Å" if abs(g["max"] - g["min"]) < 0.001 else f"{g['min']:.3f}–{g['max']:.3f} Å"
            lines.append(f"  - {g['pair']} × {g['count']}：{rng}（平均 {g['mean']:.3f} Å）")
    if info["coordination"]:
        lines.append("- 配位数：" + "；".join(
            f"{sym} 平均 {v['avg']:.1f}（{v['min']}–{v['max']}，{v['count']} 个原子）"
            for sym, v in info["coordination"].items()
        ))
    if info["isolated_detail"]:
        lines.append("- ⚠ 孤立原子（无成键）：" + "、".join(f"#{it['index']}({it['element']})" for it in info["isolated_detail"])
                     + (f" 等共 {len(info['isolated'])} 个" if len(info["isolated"]) > len(info["isolated_detail"]) else ""))
    else:
        lines.append("- 孤立原子：无")
    if info["overlaps"]:
        lines.append("- ❌ 原子重叠/间距过近：")
        for it in info["overlaps"]:
            lines.append(f"  - #{it['i']}({it['pair'].split('–')[0]}) – #{it['j']}({it['pair'].split('–')[-1]})：{it['distance']:.3f} Å（共价半径和 {it['radius_sum']:.3f} Å）")
    if info["close_contacts"]:
        lines.append("- ⚠ 距离较近的原子对：")
        for it in info["close_contacts"][:8]:
            lines.append(f"  - #{it['i']} – #{it['j']}（{it['pair']}）：{it['distance']:.3f} Å（共价半径和 {it['radius_sum']:.3f} Å）")
    if not info["overlaps"] and not info["close_contacts"]:
        lines.append("- 未发现原子重叠或过近接触。")
    return ok("\n".join(lines), **info)


# --------------------------------------------------------------------------- #
# 对称性分析
# --------------------------------------------------------------------------- #
@tool(
    "analyze_symmetry",
    "使用 spglib 分析当前结构的晶体对称性（只读，要求有有效晶胞）：空间群符号与编号、点群、Hall 符号、对称操作数、"
    "Wyckoff 位置、独立原子位点数与晶系判断。可选 doc 指定文档（1-based 序号或标题前缀）；symprec 为对称性容差（Å，默认 0.01）。",
    {
        "type": "object",
        "properties": {
            "doc": {"type": "string", "description": "可选：文档序号（1-based）或标题前缀，默认当前活动文档"},
            "symprec": {"type": "number", "description": "对称性识别容差（Å），默认 0.01"},
        },
    },
)
def t_analyze_symmetry(controller, args):
    try:
        doc = _resolve_doc(controller, _s(args, "doc"))
        symprec = max(1e-5, min(1.0, float(_float(args, "symprec", 0.01) or 0.01)))
        info = modeling.symmetry_analysis(doc.atoms, symprec=symprec)
    except Exception as exc:  # noqa: BLE001
        return fail(f"对称性分析失败：{exc}")
    lines = [
        "## 对称性分析（spglib）",
        f"- 文档：**{getattr(doc, 'title', '')}**（{full_formula(doc.atoms.get_chemical_symbols())}，{len(doc.atoms)} 原子；symprec={info['symprec']} Å）",
        f"- 空间群：**{info['spacegroup'] or '—'}**（No. {info['number'] or '—'}）；点群：{info['pointgroup'] or '—'}；Hall：{info['hall'] or '—'}"
        + (f"（choice {info['choice']}）" if info.get("choice") else ""),
        f"- 对称操作数：{info['operations']}；独立原子位点：{info['independent_sites']}；晶系（按晶胞参数）：{info['lattice_system']}",
    ]
    if info.get("wyckoffs"):
        lines.append("- 各原子 Wyckoff 位置：" + " ".join(str(w) for w in info["wyckoffs"][:40]) + (" …" if len(info["wyckoffs"]) > 40 else ""))
    return ok("\n".join(lines), **info)


# --------------------------------------------------------------------------- #
# 结构对比
# --------------------------------------------------------------------------- #
@tool(
    "compare_structures",
    "对比两个结构（只读）：原子数、化学式、组成/元素顺序是否一致、晶格参数差异、同序号原子位移（RMSD / 平均 / 最大位移 / 移动原子数，周期结构使用最小镜像）。"
    "默认以当前活动文档为参考 reference，other 可以是另一个文档（1-based 序号 / 标题前缀）或工作区内结构文件路径。",
    {
        "type": "object",
        "properties": {
            "reference": {"type": "string", "description": "可选：参考结构（文档序号或标题前缀），默认当前活动文档"},
            "other": {"type": "string", "description": "对比结构：文档序号 / 标题前缀，或工作区内的结构文件路径（如保存前后的 POSCAR）"},
        },
        "required": ["other"],
    },
)
def t_compare_structures(controller, args):
    other_raw = _s(args, "other", "")
    if other_raw in (None, "") or str(other_raw).strip() == "":
        return fail("请提供要对比的结构 other（文档序号 / 标题前缀或工作区内结构文件路径）")
    try:
        doc_a = _resolve_doc(controller, _s(args, "reference"))
        a_atoms = doc_a.atoms
        label_a = str(getattr(doc_a, "title", "") or "参考结构")
    except Exception as exc:  # noqa: BLE001
        return fail(f"解析参考结构失败：{exc}")
    try:
        b_atoms = None
        label_b = str(other_raw)
        docs = list(getattr(controller, "docs", []) or [])
        # 先尝试按文档解析
        try:
            doc_b = _resolve_doc(controller, other_raw)
            b_atoms = doc_b.atoms
            label_b = str(getattr(doc_b, "title", "") or label_b)
        except Exception:
            b_atoms = None
        if b_atoms is None:
            if hasattr(controller, "resolve_atoms"):
                b_atoms = controller.resolve_atoms(other_raw, default_current=False)
            else:
                text = str(other_raw).strip()
                ws = getattr(controller, "workspace_dir", None)
                from pathlib import Path

                path = Path(text).expanduser()
                if not path.is_absolute() and ws is not None:
                    path = Path(ws) / path
                if not path.is_file():
                    raise FileNotFoundError(f"结构文件不存在：{path}")
                b_atoms, _ = read_structure(path)
            label_b = str(other_raw)
    except Exception as exc:  # noqa: BLE001
        return fail(f"解析对比结构失败：{exc}")
    info = modeling.compare_structures(a_atoms, b_atoms)
    lines = [
        "## 结构对比",
        f"- 参考结构：**{label_a}**（{info['formula_a']}，{info['natoms_a']} 原子）",
        f"- 对比结构：**{label_b}**（{info['formula_b']}，{info['natoms_b']} 原子）",
        f"- 原子数一致：{'✓' if info['same_natoms'] else '✗'}；组成一致：{'✓' if info['same_composition'] else '✗'}；"
        f"元素顺序一致：{'✓' if info['same_element_order'] else '✗'}",
    ]
    la, lb, ld = info.get("lattice_a"), info.get("lattice_b"), info.get("lattice_diff")
    if la and lb and ld:
        lines.append(
            f"- 晶格参数（参考 → 对比）：a {la['a']:.3f} → {lb['a']:.3f} Å（Δ {ld['a']:+.3f}）；"
            f"b {la['b']:.3f} → {lb['b']:.3f}（Δ {ld['b']:+.3f}）；c {la['c']:.3f} → {lb['c']:.3f}（Δ {ld['c']:+.3f}）；"
            f"α {la['alpha']:.2f} → {lb['alpha']:.2f}°；β {la['beta']:.2f} → {lb['beta']:.2f}°；γ {la['gamma']:.2f} → {lb['gamma']:.2f}°"
        )
    elif la is None or lb is None:
        lines.append("- ⚠ 至少一个结构没有有效晶胞，无法对比晶格参数")
    if info["comparable_positions"]:
        lines.append(
            f"- 原子位移（同序号映射{'，最小镜像' if info['pbc_used'] else ''}）：RMSD **{info['rmsd']:.4f} Å**，"
            f"平均 {info['mean_displacement']:.4f} Å，最大 {info['max_displacement']:.4f} Å"
            f"（#{info['max_atom']['index']} {info['max_atom']['element']}）；位移 >0.05 Å 的原子 {info['moved_atoms']} 个"
        )
    elif info["same_natoms"]:
        lines.append("- 原子数相同但元素顺序不同，无法按序号直接计算位移（可先调整元素顺序/元素分组）")
    else:
        lines.append("- 原子数不同，不计算逐原子位移")
    return ok("\n".join(lines), **info)


# --------------------------------------------------------------------------- #
# 折叠原子到晶胞 / 移除吸附物
# --------------------------------------------------------------------------- #
@tool(
    "wrap_atoms",
    "把当前活动文档的原子坐标折回晶胞（分数坐标取 [0,1)，可撤销；周期结构常用整理操作）。可用 indices（1-based 序号/范围）只折叠部分原子，省略则折叠全部原子。",
    {
        "type": "object",
        "properties": {"indices": {"type": "string", "description": "可选：1-based 原子序号或范围（如 '1-10,15'），省略为全部原子"}},
    },
)
def t_wrap_atoms(controller, args):
    doc = controller.active_doc() if hasattr(controller, "active_doc") else (controller.docs[0] if getattr(controller, "docs", None) else None)
    if doc is None:
        return fail("当前没有打开的结构文档")
    atoms = doc.atoms
    if not structure.has_valid_cell(atoms):
        return fail("当前结构没有有效晶胞，无法折回晶胞")
    idx = _indices(args, "indices", len(atoms)) if args.get("indices") not in (None, "") else None
    if idx is not None and len(idx) == 0:
        return fail("未选中任何原子")
    before = np.asarray(atoms.get_scaled_positions(wrap=False), dtype=float)
    out = ops.wrap_atoms(atoms, idx)
    after = np.asarray(out.get_scaled_positions(wrap=False), dtype=float)
    target = list(range(len(atoms))) if idx is None else idx
    moved = int(sum(1 for i in target if not np.allclose(before[i], after[i], atol=1e-6)))
    if moved == 0:
        return ok("全部原子已在晶胞内，无需折叠。", moved=0)
    try:
        controller.replace_active_atoms(out, "原子折回晶胞", keep_adsorbate_meta=True)
    except Exception:
        doc.atoms = out
        try:
            controller.refresh_all(keep_view=True)
        except Exception:
            pass
    return ok(f"已将 {moved} 个原子折回晶胞（分数坐标 [0,1)）。", moved=moved, indices=[i + 1 for i in target])


@tool(
    "strip_adsorbates",
    "移除当前活动文档中已记录的吸附物原子（根据 add_adsorbate 写入的吸附物元数据，可撤销），恢复为清洁表面基底；没有吸附物记录时返回说明。",
    {"type": "object", "properties": {}},
)
def t_strip_adsorbates(controller, args):
    doc = controller.active_doc() if hasattr(controller, "active_doc") else (controller.docs[0] if getattr(controller, "docs", None) else None)
    if doc is None:
        return fail("当前没有打开的结构文档")
    atoms = doc.atoms
    meta = dict(getattr(doc, "meta", None) or {})
    entries: list[Any] = []
    if isinstance(meta.get("adsorbates"), list):
        entries = list(meta.get("adsorbates") or [])
    elif isinstance(meta.get("adsorbate"), dict):
        entries = [meta.get("adsorbate")]
    indices: set[int] = set()
    names: list[str] = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        if entry.get("name"):
            names.append(str(entry.get("name")))
        for raw in entry.get("added_indices") or []:
            try:
                idx = int(raw)
            except (TypeError, ValueError):
                continue
            if 0 <= idx < len(atoms):
                indices.add(idx)
    if not indices:
        return fail("当前活动文档没有已记录的吸附物（add_adsorbate 元数据为空）；如需删除原子请用 delete_atoms 指定 indices / elements 等条件")
    if len(indices) >= len(atoms):
        return fail("吸附物元数据覆盖了全部原子，无法移除（请检查是否已不是基底+吸附物结构）")
    ordered = sorted(indices)
    out = ops.delete_atoms(atoms, ordered)
    try:
        controller.replace_active_atoms(out, "移除吸附物", clear_selection=True)
    except Exception:
        doc.atoms = out
        meta.pop("adsorbate", None)
        meta.pop("adsorbates", None)
        try:
            controller.refresh_all(keep_view=True)
        except Exception:
            pass
    label = "、".join(dict.fromkeys(names)) or "吸附物"
    return ok(f"已移除吸附物 {label}（共 {len(ordered)} 个原子），剩余 {len(out)} 个基底原子。", removed_atoms=len(ordered), remaining=len(out), adsorbates=list(dict.fromkeys(names)))


# --------------------------------------------------------------------------- #
# 径向分布函数 RDF（评估非晶/无序状态；支持任意周期晶胞）
# --------------------------------------------------------------------------- #
def _rdf_workspace(controller) -> Path:
    ws = Path(getattr(controller, "workspace_dir", Path.cwd())).expanduser()
    if not ws.is_absolute():
        ws = Path.cwd() / ws
    ws.mkdir(parents=True, exist_ok=True)
    return ws.resolve()


@tool(
    "calculate_rdf",
    "计算径向分布函数 g(r) 与配位数（只读结构分析，输出 CSV 与可选曲线图 PNG），用于评估非晶/无序结构状态。"
    "三维周期性边界条件对**立方晶胞与非立方晶胞（正交、六方、单斜、三斜等任意晶胞）均适用**："
    "按晶胞矢量进行周期性平移近邻枚举（不只依赖最小镜像近似），适合非立方格子/大截断半径。"
    "支持总 RDF 与偏 RDF（按元素对，如 pairs='Cu-O'、['Cu-Cu','Cu-O'] 或 partial=true 输出全部元素对）；"
    "返回第一峰位置/高度、第一谷位置、第一壳层配位数、长程尾部 g(r) 均值/标准差与无序/晶态诊断提示，并保存 CSV/PNG。"
    "input 可为工作区内结构文件（如非晶 CONTCAR_amorphous）；省略则分析当前活动文档（可用 doc 指定其它已打开文档）。",
    {
        "type": "object",
        "properties": {
            "input": {"type": "string", "description": "可选：工作区内结构文件路径（如 task-files/.../CONTCAR_amorphous 或 POSCAR/CIF/XSD/CAR/XYZ 等）"},
            "doc": {"type": "string", "description": "可选：已打开文档序号（1-based）或标题前缀；省略且无 input 时使用当前活动文档"},
            "rmax": {"type": "number", "description": "截断半径 r_max（Å，0.5–60），默认 8.0"},
            "dr": {"type": "number", "description": "直方图 bin 宽度 dr（Å，0.005–1.0），默认 0.05"},
            "pairs": {"type": "string", "description": "可选：偏 RDF 元素对，如 'Cu-O'、'Cu-Cu,Cu-O' 或 'all'（列出全部元素对的偏 RDF）"},
            "partial": {"type": "boolean", "description": "为 true 且未给 pairs 时计算全部不重复元素对的偏 RDF，默认 false"},
            "output": {"type": "string", "description": "可选：输出基准路径（相对工作区，可省略扩展名；默认 rdf/rdf_<名称>_<时间>.csv 与同名 .png）"},
            "plot": {"type": "boolean", "description": "是否用 matplotlib 绘制 RDF 曲线 PNG（默认 true；无 matplotlib 时自动跳过）"},
        },
    },
)
def t_calculate_rdf(controller, args):
    try:
        raw_input = _s(args, "input", "")
        if raw_input not in (None, ""):
            ws = _rdf_workspace(controller)
            text = str(raw_input).strip().strip('"').strip("'")
            path = Path(text).expanduser()
            if not path.is_absolute():
                path = ws / path
            path = path.resolve()
            try:
                path.relative_to(ws)
            except ValueError as exc:
                raise ValueError(f"输入结构文件必须位于当前工作区内：{path}") from exc
            if not path.is_file():
                raise FileNotFoundError(f"输入结构文件不存在：{path}")
            atoms, meta = format_convert.read_structure_any(path)
            label = str(path.name)
            base_name = path.stem or "structure"
            source_desc = f"文件 `{path.relative_to(ws).as_posix()}`（格式 {meta.get('format')}）"
        else:
            doc = _resolve_doc(controller, _s(args, "doc"))
            atoms = doc.atoms
            label = str(getattr(doc, "title", "") or "当前文档")
            base_name = re.sub(r'[\\/:*?"<>|\s]+', "_", label).strip("_")[:40] or "structure"
            source_desc = f"文档「{label}」"
        r_max = float(_float(args, "rmax", 8.0))
        dr = float(_float(args, "dr", 0.05))
        pairs = args.get("pairs")
        pairs = None if pairs in (None, "") else pairs
        partial = _bool(args, "partial", False)
        res = rdf.compute_rdf(atoms, r_max=r_max, dr=dr, pairs=pairs, partial=partial)
    except Exception as exc:  # noqa: BLE001
        return fail(f"RDF 计算失败：{exc}")

    ws = _rdf_workspace(controller)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    raw_output = str(_s(args, "output", "") or "").strip().strip('"').strip("'")
    if raw_output:
        base = Path(raw_output).expanduser()
        if not base.is_absolute():
            base = ws / base
        if base.suffix.lower() in (".csv", ".png"):
            base = base.with_suffix("")
        elif raw_output.endswith(("/", "\\")) or base.is_dir():
            base = base / f"rdf_{base_name}_{stamp}"
        else:
            # 无扩展名视为输出基准前缀：<output>.csv / <output>.png
            pass
        base = base.resolve()
        try:
            base.relative_to(ws)
        except ValueError as exc:
            raise ValueError(f"RDF 输出路径必须位于当前工作区内：{base}") from exc
    else:
        base = (ws / "rdf" / f"rdf_{base_name}_{stamp}").resolve()
    csv_path = base.with_suffix(".csv")
    png_path = base.with_suffix(".png")
    lines: list[str] = []
    try:
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        partial_keys = list(res.get("partials", {}).keys())
        with open(csv_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            header = ["r_A", "g_total", "coord_total"]
            for key in partial_keys:
                header += [f"g_{key}", f"coord_{key}"]
            writer.writerow(header)
            for i, r_val in enumerate(res["r"]):
                row = [f"{r_val:.6f}", f"{res['g_r'][i]:.6f}", f"{res['coordination'][i]:.6f}"]
                for key in partial_keys:
                    p = res["partials"][key]
                    row += [f"{p['g_r'][i]:.6f}", f"{p['coordination'][i]:.6f}"]
                writer.writerow(row)
    except Exception as exc:  # noqa: BLE001
        return fail(f"RDF 计算完成但写出 CSV 失败：{exc}")

    image_data: dict[str, Any] = {}
    plot_notes: list[str] = []
    if _bool(args, "plot", True):
        try:
            import matplotlib  # noqa: PLC0415

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt  # noqa: PLC0415

            fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=180)
            r_arr = np.asarray(res["r"], dtype=float)
            ax.plot(r_arr, res["g_r"], color="#1F5A94", lw=1.8, label="Total RDF")
            palette = ["#C8553D", "#3D8B6E", "#D08A2E", "#7A5EA7", "#4C8CBF", "#B5527A"]
            for idx, key in enumerate(partial_keys):
                ax.plot(r_arr, res["partials"][key]["g_r"], lw=1.25, alpha=0.9, color=palette[idx % len(palette)], label=f"g({key})")
            ax.axhline(1.0, color="#999999", lw=0.8, ls="--", alpha=0.7)
            ax.set_xlabel("r (Å)")
            ax.set_ylabel("g(r)")
            ax.set_xlim(0.0, max(1.0, float(res["r_max"])))
            ax.set_title(f"Radial Distribution Function — {label}", fontsize=10)
            ax.grid(alpha=0.25, lw=0.6)
            ax.legend(frameon=False, fontsize=8)
            fig.tight_layout()
            png_path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(png_path, dpi=180)
            plt.close(fig)
            if png_path.is_file():
                raw_png = png_path.read_bytes()
                image_data = {
                    "image_path": str(png_path),
                    "relative_image_path": png_path.relative_to(ws).as_posix(),
                    "image_data_url": "data:image/png;base64," + base64.b64encode(raw_png).decode("ascii"),
                    "width": 1296, "height": 792,
                }
        except Exception as exc:  # noqa: BLE001
            plot_notes.append(f"未生成曲线图（matplotlib 不可用或绘图失败：{exc}）；CSV 已保存")

    m = res["metrics"]
    cell = res["cell"]
    is_cubic = abs(cell["a"] - cell["b"]) < 1e-2 and abs(cell["b"] - cell["c"]) < 1e-2 and all(abs(cell[k] - 90.0) < 1e-1 for k in ("alpha", "beta", "gamma"))
    lines.append(f"## 径向分布函数 RDF — {source_desc}")
    lines.append(
        f"- 结构：{res['formula']}，{res['n_atoms']} 原子；体积 {cell['volume']:.3f} Å³；数密度 {res['density_atoms_per_A3']:.5f} atoms/Å³"
    )
    lines.append(
        f"- 晶胞：a={cell['a']:.4f} Å，b={cell['b']:.4f} Å，c={cell['c']:.4f} Å；"
        f"α={cell['alpha']:.2f}°，β={cell['beta']:.2f}°，γ={cell['gamma']:.2f}°（{'立方晶胞' if is_cubic else '非立方晶胞'}）"
    )
    lines.append(f"- 周期性边界条件：{res['method']}")
    lines.append(f"- 计算参数：r_max={res['r_max']:g} Å，dr={res['dr']:g} Å，共 {res['n_bins']} 个 bin；近邻对数 {res['pair_count']}")
    lines.append("")
    lines.append("### 总 RDF 特征")
    if m.get("first_peak_r") is not None:
        lines.append(
            f"- 第一峰：r = **{m['first_peak_r']:.3f} Å**，g(r) = **{m['first_peak_g']:.3f}**（峰值越宽/越低通常越无序）"
        )
    if m.get("first_minimum_r") is not None:
        lines.append(
            f"- 第一谷：r = {m['first_minimum_r']:.3f} Å（g={m.get('first_minimum_g', 0):.3f}）；"
            f"第一壳层平均配位数 **{m.get('coordination_number_first_shell', 0):.3f}**"
        )
    if m.get("tail_mean_g") is not None:
        lines.append(
            f"- 长程尾部（r ≥ {0.8 * res['r_max']:.2f} Å）：g(r) 均值 {m['tail_mean_g']:.3f}，标准差 {m['tail_std_g']:.3f}（理想均匀/非晶应趋于 1 且波动小）"
        )
    if res.get("partials"):
        lines.append("")
        lines.append("### 偏 RDF（元素对）")
        for key, p in res["partials"].items():
            pm = p["metrics"]
            peak = f"第一峰 {pm['first_peak_r']:.3f} Å / g={pm['first_peak_g']:.2f}" if pm.get("first_peak_r") is not None else "未找到明显第一峰"
            cn = f"{pm['coordination_number_first_shell']:.3f}" if pm.get("coordination_number_first_shell") is not None else "—"
            lines.append(f"- {key}：{peak}；第一壳层配位数 {cn}（按中心元素平均）")
    lines.append("")
    lines.append("### 非晶状态评估参考")
    for item in res.get("diagnostics") or []:
        lines.append(f"- {item}")
    lines.append(
        "- 判读提示：非晶/玻璃态通常表现为第一峰明显但较宽、第二峰起迅速宽化衰减、长程 g(r) → 1（尾部标准差小）；"
        "晶态则通常出现尖锐的分裂峰（如 fcc/bcc 特征峰）并在长程保持周期性振荡。RDF 需结合密度、能量、键角/配位数与实验/衍射对照综合判断。"
    )
    if plot_notes:
        for note in plot_notes:
            lines.append(f"- ⚠ {note}")
    lines.append(f"- 输出文件：CSV `{csv_path.relative_to(ws).as_posix()}`" + (f"；PNG `{png_path.relative_to(ws).as_posix()}`" if image_data else ""))
    data: dict[str, Any] = {
        **res,
        "source": source_desc,
        "csv_path": str(csv_path),
        "relative_csv_path": csv_path.relative_to(ws).as_posix(),
        "image_path": str(png_path) if image_data else "",
        "relative_image_path": png_path.relative_to(ws).as_posix() if image_data else "",
        "cubic_cell": is_cubic,
    }
    data.update(image_data)
    return ok("\n".join(lines), **data)
