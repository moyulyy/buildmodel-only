"""模型合理性审查：检查成键方式、间距/重叠、吸附位点、吸附体系约束、真空层与固定原子等基础建模信息。"""
from __future__ import annotations

from typing import Any

import numpy as np
from ase import Atoms
from ase.data import covalent_radii

from . import adsorb, structure
from .io import fixed_mask, full_formula, short_formula

# 常见金属元素（用于在缺少吸附物元数据时，从金属表面上的非金属连通片段推断吸附物）
METAL_SYMBOLS = {
    "Li", "Be", "Na", "Mg", "Al", "K", "Ca", "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
    "Ga", "Rb", "Sr", "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn", "Cs", "Ba",
    "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu", "Hf", "Ta",
    "W", "Re", "Os", "Ir", "Pt", "Au", "Hg", "Tl", "Pb", "Bi", "Fr", "Ra", "Ac", "Th", "Pa", "U", "Np",
    "Pu", "Am", "Cm", "Bk", "Cf", "Es", "Fm", "Md", "No", "Lr",
}

BOND_FACTOR = 1.25          # 成键距离上限 = 1.25 × (共价半径之和)，与 3D 查看器一致（H–H 0.74 Å 略高于 1.15×0.62）
STRONG_OVERLAP_FACTOR = 0.55
WARN_OVERLAP_FACTOR = 0.75


def _f(value: float, digits: int = 3) -> str:
    return f"{float(value):.{digits}f}"


def _distance_matrix(atoms: Atoms) -> tuple[np.ndarray, bool]:
    n = len(atoms)
    pbc = bool(np.any(atoms.pbc)) and structure.has_valid_cell(atoms)
    try:
        d = np.asarray(atoms.get_all_distances(mic=pbc), dtype=float)
        return d, pbc
    except Exception:
        pos = np.asarray(atoms.positions, dtype=float)
        if not pbc:
            diff = pos[:, None, :] - pos[None, :, :]
            return np.linalg.norm(diff, axis=-1), False
        cell = np.asarray(atoms.cell.array, dtype=float)
        try:
            inv = np.linalg.inv(cell)
            frac = pos @ inv
            df = frac[:, None, :] - frac[None, :, :]
            df -= np.round(df)
            diff = df @ cell
            return np.linalg.norm(diff, axis=-1), True
        except Exception:
            diff = pos[:, None, :] - pos[None, :, :]
            return np.linalg.norm(diff, axis=-1), False


def _canonical_pair(a: str, b: str) -> str:
    return f"{a}–{b}" if a <= b else f"{b}–{a}"


# 吸附物内部键角的合理范围（度）：(中心元素, 配位数) → (下限, 上限)
ANGLE_RANGES: dict[tuple[str, int], tuple[float, float]] = {
    ("C", 4): (95.0, 125.0),   # sp3 碳（四面体 ~109.5°）
    ("C", 3): (100.0, 140.0),  # sp2 碳（~120°）或张力较小的三元环
    ("N", 4): (95.0, 125.0),   # 铵/四配位氮
    ("N", 3): (95.0, 130.0),   # 胺/氨（~107°）或 sp2 氮（~120°）
    ("N", 2): (95.0, 180.0),   # 氨基/硝基（NH2 ~103°，NO2 ~134°）或线性 N2O（180°）
    ("O", 2): (88.0, 130.0),   # 水/醇/醚/羧基羟基（~104–116°）
    ("S", 2): (85.0, 130.0),   # 硫化氢/硫醇/SO2（~92–119°）
    ("B", 3): (105.0, 135.0),
    ("P", 3): (90.0, 125.0),
    ("P", 4): (95.0, 125.0),
}


def _angle_range(symbol: str, degree: int) -> tuple[float, float] | None:
    return ANGLE_RANGES.get((symbol, int(degree)))


def _internal_angles(
    atoms: Atoms, idx: list[int], symbols: list[str], internal_adj: dict[int, list[int]], mic: bool = False,
) -> list[dict[str, Any]]:
    """计算吸附物内部所有成键夹角（中心原子—两邻居），附带是否超出合理范围。"""
    rows: list[dict[str, Any]] = []
    positions = np.asarray(atoms.positions, dtype=float)

    def _vector(center: int, other: int) -> np.ndarray:
        if mic:
            try:
                return np.asarray(atoms.get_distance(center, other, mic=True, vector=True), dtype=float)
            except Exception:
                pass
        return positions[other] - positions[center]

    for center in idx:
        neighbors = internal_adj.get(center) or []
        if len(neighbors) < 2:
            continue
        degree = len(neighbors)
        bounds = _angle_range(symbols[center], degree)
        for a_pos in range(degree):
            for b_pos in range(a_pos + 1, degree):
                i, j = neighbors[a_pos], neighbors[b_pos]
                v1 = _vector(center, i)
                v2 = _vector(center, j)
                n1, n2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
                if n1 < 1e-9 or n2 < 1e-9:
                    continue
                cosv = float(np.clip(float(v1 @ v2) / (n1 * n2), -1.0, 1.0))
                angle = float(np.degrees(np.arccos(cosv)))
                abnormal = bool(bounds is not None and not (bounds[0] - 0.5 <= angle <= bounds[1] + 0.5))
                left, right = (symbols[i], symbols[j]) if symbols[i] <= symbols[j] else (symbols[j], symbols[i])
                rows.append({
                    "center": int(center), "center_symbol": symbols[center], "degree": degree,
                    "i": int(i), "j": int(j), "i_symbol": symbols[i], "j_symbol": symbols[j],
                    "label": f"{left}–{symbols[center]}–{right}",
                    "center_label": f"#{center + 1} {symbols[center]}",
                    "angle": angle, "bounds": bounds, "abnormal": abnormal,
                })
    return rows


def _format_angle_groups(rows: list[dict[str, Any]]) -> tuple[str, list[str]]:
    """把键角按标签汇总为可读文本，并按 (中心原子, 键角标签) 汇总异常说明。"""
    display_groups: dict[str, list[float]] = {}
    anomaly_groups: dict[tuple[int, str], list[dict[str, Any]]] = {}
    for row in rows:
        display_groups.setdefault(row["label"], []).append(float(row["angle"]))
        if row["abnormal"]:
            anomaly_groups.setdefault((row["center"], row["label"]), []).append(row)
    parts: list[str] = []
    for label, angles in sorted(display_groups.items()):
        lo_v, hi_v = min(angles), max(angles)
        angle_text = f"{_f(lo_v, 1)}°" if hi_v - lo_v <= 0.15 else f"{_f(lo_v, 1)}–{_f(hi_v, 1)}°"
        count_text = f"（{len(angles)} 个）" if len(angles) > 1 else ""
        parts.append(f"{label} {angle_text}{count_text}")
    anomalies: list[str] = []
    for (center, label), items in sorted(anomaly_groups.items()):
        angles = [float(it["angle"]) for it in items]
        lo_v, hi_v = min(angles), max(angles)
        angle_text = f"{_f(lo_v, 1)}°" if hi_v - lo_v <= 0.15 else f"{_f(lo_v, 1)}–{_f(hi_v, 1)}°"
        bounds = items[0].get("bounds")
        bound_text = f"（允许范围约 {bounds[0]:g}–{bounds[1]:g}°）" if bounds else ""
        anomalies.append(
            f"中心原子 #{center + 1} {items[0]['center_symbol']} 的 {label} = {angle_text}{bound_text}"
        )
    return "；".join(parts) if parts else "—", anomalies


def _bond_threshold(symbols: list[str], i: int, j: int) -> float:
    from ase.data import atomic_numbers

    ri = float(covalent_radii[atomic_numbers[symbols[i]]])
    rj = float(covalent_radii[atomic_numbers[symbols[j]]])
    return (ri + rj) * BOND_FACTOR


def _components(n: int, adjacency: list[list[int]]) -> list[list[int]]:
    seen = [False] * n
    comps: list[list[int]] = []
    for start in range(n):
        if seen[start]:
            continue
        stack = [start]
        seen[start] = True
        comp: list[int] = []
        while stack:
            cur = stack.pop()
            comp.append(cur)
            for nxt in adjacency[cur]:
                if not seen[nxt]:
                    seen[nxt] = True
                    stack.append(nxt)
        comps.append(sorted(comp))
    comps.sort(key=lambda c: (-len(c), c[0]))
    return comps


def _detect_adsorbates(
    atoms: Atoms, meta: dict[str, Any] | None, adjacency: list[list[int]],
) -> list[dict[str, Any]]:
    n = len(atoms)
    meta = meta or {}
    entries: list[dict[str, Any]] = []
    if isinstance(meta.get("adsorbates"), list) and meta.get("adsorbates"):
        entries = [dict(item) for item in meta.get("adsorbates") if isinstance(item, dict)]
    elif isinstance(meta.get("adsorbate"), dict):
        entries = [dict(meta.get("adsorbate"))]
    descriptors: list[dict[str, Any]] = []
    used: set[int] = set()
    for ads_meta in entries:
        raw = ads_meta.get("added_indices") or []
        idxs: list[int] = []
        for value in raw:
            try:
                i = int(value)
            except (TypeError, ValueError):
                continue
            if 0 <= i < n and i not in idxs and i not in used:
                idxs.append(i)
        if idxs and len(used) + len(idxs) < n:
            used.update(idxs)
            descriptors.append({"indices": sorted(idxs), "meta": ads_meta, "source": "meta"})
    if descriptors:
        return descriptors

    symbols = atoms.get_chemical_symbols()
    metal_flags = [s in METAL_SYMBOLS for s in symbols]
    metal_count = sum(1 for flag in metal_flags if flag)
    nonmetal = [i for i in range(n) if not metal_flags[i]]
    # 仅在「金属基底 + 少量非金属」时尝试推断吸附物，避免对氧化物 slab / 水盒子误判
    if n < 4 or not nonmetal or metal_count / n < 0.75 or len(nonmetal) > 0.40 * n:
        return []
    nonmetal_set = set(nonmetal)
    sub_adj: dict[int, list[int]] = {i: [] for i in nonmetal}
    for i in nonmetal:
        for j in adjacency[i]:
            if j in nonmetal_set and j > i:
                sub_adj[i].append(j)
                sub_adj[j].append(i)
    seen: set[int] = set()
    comps: list[list[int]] = []
    for start in nonmetal:
        if start in seen:
            continue
        stack = [start]
        seen.add(start)
        comp: list[int] = []
        while stack:
            cur = stack.pop()
            comp.append(cur)
            for nxt in sub_adj.get(cur, []):
                if nxt not in seen:
                    seen.add(nxt)
                    stack.append(nxt)
        comps.append(sorted(comp))
    comps.sort(key=lambda c: c[0])
    out: list[dict[str, Any]] = []
    for comp in comps:
        if 0 < len(comp) <= 40:
            out.append({"indices": comp, "meta": {}, "source": "heuristic"})
    return out


def _format_bond_groups(groups: dict[str, dict[str, Any]]) -> str:
    if not groups:
        return "无"
    parts: list[str] = []
    ordered = sorted(groups.items(), key=lambda kv: (-kv[1]["count"], kv[0]))
    for name, info in ordered[:14]:
        if info["max"] - info["min"] <= 0.005:
            parts.append(f"{name} × {info['count']}（{_f(info['mean'])} Å）")
        else:
            parts.append(f"{name} × {info['count']}（{_f(info['min'])}–{_f(info['max'])} Å，平均 {_f(info['mean'])} Å）")
    if len(ordered) > 14:
        parts.append(f"…其余 {len(ordered) - 14} 类略")
    return "；".join(parts)


def audit_structure(atoms: Atoms, meta: dict[str, Any] | None = None) -> dict[str, Any]:
    """审查结构合理性，返回包含 errors / warnings / info / markdown 的字典。"""
    meta = dict(meta or {})
    errors: list[str] = []
    warnings: list[str] = []
    n = len(atoms)
    symbols = atoms.get_chemical_symbols()
    if n == 0:
        empty = {
            "errors": ["结构中没有任何原子"], "warnings": [], "verdict": "fail",
            "info": {"natoms": 0}, "markdown": "## 模型审查报告\n\n**结论：** ❌ 未通过\n\n- 结构中没有任何原子。",
        }
        return empty

    has_cell = structure.has_valid_cell(atoms)
    pbc = bool(np.any(atoms.pbc))
    fixed = fixed_mask(atoms)
    n_fixed = int(fixed.sum())
    n_free = n - n_fixed
    kind = str(meta.get("kind") or "")
    dmat, mic_used = _distance_matrix(atoms)

    # ---------------- 基础间距 / 重叠检查
    overlaps_error: list[tuple[int, int, float, float]] = []
    overlaps_warn: list[tuple[int, int, float, float]] = []
    min_pair: tuple[int, int, float] | None = None
    for i in range(n):
        for j in range(i + 1, n):
            d = float(dmat[i, j])
            if min_pair is None or d < min_pair[2]:
                min_pair = (i, j, d)
            threshold = _bond_threshold(symbols, i, j)
            if d < 0.6 or d < STRONG_OVERLAP_FACTOR * threshold / BOND_FACTOR:
                overlaps_error.append((i, j, d, threshold / BOND_FACTOR))
            elif d < WARN_OVERLAP_FACTOR * threshold / BOND_FACTOR:
                overlaps_warn.append((i, j, d, threshold / BOND_FACTOR))
    for i, j, d, rsum in overlaps_error[:6]:
        errors.append(f"原子 #{i + 1}({symbols[i]}) 与 #{j + 1}({symbols[j]}) 距离仅 {_f(d)} Å（共价半径和 {_f(rsum)} Å），存在严重重叠")
    if len(overlaps_error) > 6:
        errors.append(f"另有 {len(overlaps_error) - 6} 对原子距离过近/重叠")
    for i, j, d, rsum in overlaps_warn[:5]:
        warnings.append(f"原子 #{i + 1}({symbols[i]}) 与 #{j + 1}({symbols[j]}) 距离较近：{_f(d)} Å（共价半径和 {_f(rsum)} Å），请确认是否为合理成键")

    # ---------------- 成键统计 / 配位数 / 连通分量
    bonds: list[tuple[int, int, float]] = []
    adjacency: list[list[int]] = [[] for _ in range(n)]
    bond_groups: dict[str, dict[str, Any]] = {}
    for i in range(n):
        for j in range(i + 1, n):
            d = float(dmat[i, j])
            threshold = _bond_threshold(symbols, i, j)
            if 0.35 < d <= threshold:
                bonds.append((i, j, d))
                adjacency[i].append(j)
                adjacency[j].append(i)
                key = _canonical_pair(symbols[i], symbols[j])
                group = bond_groups.setdefault(key, {"count": 0, "min": d, "max": d, "sum": 0.0})
                group["count"] += 1
                group["min"] = min(group["min"], d)
                group["max"] = max(group["max"], d)
                group["sum"] += d
    for group in bond_groups.values():
        group["mean"] = group["sum"] / group["count"]

    coordination = [len(adjacency[i]) for i in range(n)]
    isolated = [i for i in range(n) if coordination[i] == 0]
    if n > 1 and isolated:
        shown = "、".join(f"#{i + 1}({symbols[i]})" for i in isolated[:8])
        more = f" 等 {len(isolated)} 个" if len(isolated) > 8 else ""
        warnings.append(f"存在未与其他原子成键的孤立原子：{shown}{more}（可能间距过大或分子断裂）")
    comp_coord: dict[str, list[int]] = {}
    for i, sym in enumerate(symbols):
        comp_coord.setdefault(sym, []).append(coordination[i])
    coord_parts = []
    for sym in sorted(comp_coord, key=lambda s: (-len(comp_coord[s]), s)):
        vals = comp_coord[sym]
        if len(vals) >= 2:
            coord_parts.append(f"{sym} 平均 {sum(vals) / len(vals):.1f}（{min(vals)}–{max(vals)}）")
        else:
            coord_parts.append(f"{sym} {vals[0]}")

    # ---------------- 晶格 / slab 指标
    lat: dict[str, Any] | None = None
    if has_cell:
        try:
            lat = structure.lattice_parameters(atoms)
        except Exception:
            lat = None
    adsorbates = _detect_adsorbates(atoms, meta, adjacency)
    ads_index_set = {i for desc in adsorbates for i in desc["indices"]}
    sub_indices = [i for i in range(n) if i not in ads_index_set]
    substrate_atoms = atoms[sub_indices] if sub_indices else atoms

    surface: dict[str, Any] | None = None
    slab_like = False
    if has_cell and pbc and len(substrate_atoms) > 0:
        try:
            metrics = adsorb.surface_metrics(substrate_atoms)
            surface = metrics
            frac = np.asarray(substrate_atoms.get_scaled_positions(wrap=False), dtype=float)
            span_x = float(frac[:, 0].max() - frac[:, 0].min()) if len(frac) else 0.0
            span_y = float(frac[:, 1].max() - frac[:, 1].min()) if len(frac) else 0.0
            compact_xy = span_x < 0.72 and span_y < 0.72
            if kind == "slab":
                slab_like = True
            elif kind not in ("molecule", "water_box", "heterostructure", "fragment", "neb"):
                slab_like = bool(metrics["vacuum"] > 3.0 and len(substrate_atoms) >= 6 and not compact_xy)
        except Exception:
            surface = None
            slab_like = False

    # ---------------- 吸附物 / 位点 / 吸附约束
    ads_reports: list[dict[str, Any]] = []
    for desc in adsorbates:
        idx = desc["indices"]
        data = desc["meta"]
        site_label = data.get("site_label") or ((data.get("site") or {}).get("label") if isinstance(data.get("site"), dict) else None)
        site_frac = data.get("site_frac") or ((data.get("site") or {}).get("frac") if isinstance(data.get("site"), dict) else None)
        info: dict[str, Any] = {
            "indices": [i + 1 for i in idx],
            "source": desc["source"],
            "name": data.get("name") or short_formula([symbols[i] for i in idx]),
            "formula": data.get("formula") or short_formula([symbols[i] for i in idx]),
            "n_atoms": len(idx),
        }
        internal_bonds: list[tuple[int, int, float]] = []
        internal_adj: dict[int, list[int]] = {i: [] for i in idx}
        for a_pos, i in enumerate(idx):
            for j in idx[a_pos + 1:]:
                d = float(dmat[i, j])
                if 0.35 < d <= _bond_threshold(symbols, i, j):
                    internal_bonds.append((i, j, d))
                    internal_adj[i].append(j)
                    internal_adj[j].append(i)
        internal_groups: dict[str, list[float]] = {}
        for i, j, d in internal_bonds:
            internal_groups.setdefault(_canonical_pair(symbols[i], symbols[j]), []).append(d)
        info["internal_bonds"] = len(internal_bonds)
        info["internal_bond_text"] = "；".join(
            f"{key} " + (
                f"{_f(min(vals))}–{_f(max(vals))} Å（{len(vals)} 个）"
                if max(vals) - min(vals) > 0.005 else f"{_f(vals[0])} Å（{len(vals)} 个）"
            )
            for key, vals in internal_groups.items()
        ) or "无"
        info["internal_isolated"] = [i + 1 for i in idx if len(internal_adj[i]) == 0] if len(idx) > 1 else []
        if info["internal_isolated"]:
            shown = "、".join(f"#{k}" for k in info["internal_isolated"][:8])
            errors.append(f"吸附物 {info['name']} 内部存在未成键原子 #{shown}，可能分子断裂或几何异常")

        # 吸附物内部键角检查（捕获原子取向反转 / 几何畸变，如 CH3OH 甲基 H 朝向错误）
        angle_rows = _internal_angles(atoms, idx, symbols, internal_adj, mic=mic_used)
        angle_text, angle_anomalies = _format_angle_groups(angle_rows)
        info["internal_angle_text"] = angle_text
        info["angle_anomalies"] = angle_anomalies
        if angle_anomalies:
            errors.append(
                f"吸附物 {info['name']} 内部键角异常：" + "；".join(angle_anomalies[:4])
                + ("…" if len(angle_anomalies) > 4 else "") + "，可能分子取向/几何有误，请核对其内部坐标"
            )
        info["internal_angles"] = [
            {"center": int(r["center"]) + 1, "label": r["label"], "angle": round(float(r["angle"]), 2), "abnormal": bool(r["abnormal"])}
            for r in angle_rows
        ]

        sub_other = [i for i in range(n) if i not in ads_index_set]
        anchor: int | None = None
        if sub_other:
            contact = dmat[np.ix_(idx, sub_other)]
            flat = int(np.argmin(contact))
            c_ai, c_si = divmod(flat, len(sub_other))
            contact_atom = idx[c_ai]       # 与表面距离最近的吸附物原子（接触/重叠检查用）
            contact_surf = sub_other[c_si]
            contact_dmin = float(contact[c_ai, c_si])

            # 锚定原子选择：优先按元数据记录的 anchor_element（并在多个同元素原子中优先匹配记录位点），
            # 避免把朝向表面更近的取代基/H 误当作锚定原子（如 CH3OH 的羟基 H、CH4 的 H）
            recorded_anchor = str(data.get("anchor_element") or "").strip()
            candidates = [i for i in idx if recorded_anchor and symbols[i] == recorded_anchor]
            if candidates:
                if isinstance(site_frac, (list, tuple)) and len(site_frac) >= 2 and has_cell:
                    cell_now = np.asarray(atoms.cell.array, dtype=float)
                    target_frac = np.array([float(site_frac[0]), float(site_frac[1]), 0.0], dtype=float)

                    def _site_dist(candidate: int) -> float:
                        try:
                            cf = np.asarray(atoms.positions[candidate], dtype=float) @ np.linalg.inv(cell_now)
                            df = np.array([cf[0] - target_frac[0], cf[1] - target_frac[1], 0.0], dtype=float)
                            df[:2] -= np.round(df[:2])
                            return float(np.linalg.norm(df @ cell_now))
                        except Exception:
                            return float("inf")

                    anchor = min(candidates, key=_site_dist)
                else:
                    anchor = min(candidates, key=lambda i: float(contact[idx.index(i)].min()))
            else:
                anchor = contact_atom
            local_anchor = idx.index(anchor)
            surf_local = int(np.argmin(contact[local_anchor]))
            surf = sub_other[surf_local]
            dmin = float(contact[local_anchor, surf_local])
            info["anchor_index"] = anchor + 1
            info["anchor_element"] = symbols[anchor]
            info["nearest_surface_index"] = surf + 1
            info["nearest_surface_element"] = symbols[surf]
            info["contact_distance"] = dmin
            info["closest_index"] = contact_atom + 1
            info["closest_element"] = symbols[contact_atom]
            info["closest_surface_index"] = contact_surf + 1
            info["closest_surface_element"] = symbols[contact_surf]
            info["closest_distance"] = contact_dmin
            surface_bonds = 0
            surface_neighbors: list[int] = []
            for a_idx in idx:
                for s_idx in sub_other:
                    d = float(dmat[a_idx, s_idx])
                    if 0.35 < d <= _bond_threshold(symbols, a_idx, s_idx):
                        surface_bonds += 1
                        if s_idx not in surface_neighbors:
                            surface_neighbors.append(s_idx)
            info["surface_bonds"] = surface_bonds
            info["surface_neighbor_count"] = len(surface_neighbors)
            # 重叠/过近检查针对最近的吸附物–表面原子对（覆盖整个吸附物，而不仅是锚定原子）
            threshold_closest = _bond_threshold(symbols, contact_atom, contact_surf)
            if contact_dmin < 0.6 or contact_dmin < STRONG_OVERLAP_FACTOR * threshold_closest / BOND_FACTOR:
                errors.append(
                    f"吸附物 {info['name']} 原子 #{contact_atom + 1}({symbols[contact_atom]}) 与表面 "
                    f"#{contact_surf + 1}({symbols[contact_surf]}) 距离仅 {_f(contact_dmin)} Å，间距过近"
                )
            elif surface_bonds == 0:
                if contact_dmin > 3.5:
                    warnings.append(f"吸附物 {info['name']} 距表面最近 {_f(contact_dmin)} Å（>{_f(3.5, 1)} Å），可能未成键或悬空，请检查吸附高度")
                else:
                    warnings.append(
                        f"吸附物 {info['name']} 与表面最近距离 {_f(contact_dmin)} Å"
                        f"（{symbols[contact_atom]}–{symbols[contact_surf]}），未检测到明显化学键（可能为物理吸附或间距偏大）"
                    )
            # 表面顶层高度
            try:
                sub_pos = atoms.positions[sub_other]
                sub_z = float(np.max(sub_pos[:, 2]))
                info["anchor_height_above_top"] = float(atoms.positions[anchor][2] - sub_z)
                info["lowest_height_above_top"] = float(np.min(atoms.positions[idx][:, 2]) - sub_z)
            except Exception:
                pass
        else:
            info["contact_distance"] = None

        # 吸附位点识别与核对
        if site_label:
            info["site_label"] = str(site_label)
        if anchor is not None and len(sub_other) >= 2 and has_cell:
            try:
                sub_atoms = atoms[sub_other]
                sites = adsorb.find_adsorption_sites(sub_atoms)
                cell = np.asarray(sub_atoms.cell.array, dtype=float)
                a_vec, b_vec = cell[0], cell[1]
                anchor_pos = np.asarray(atoms.positions[anchor], dtype=float)
                best_any: tuple[float, str] | None = None
                best_same: float | None = None
                for s in sites:
                    df = np.array(s["frac"][:2], dtype=float) - np.array(
                        anchor_pos @ np.linalg.inv(cell), dtype=float
                    )[:2]
                    df -= np.round(df)
                    delta = df[0] * a_vec + df[1] * b_vec
                    dist = float(np.linalg.norm(delta))
                    label = str(s.get("label") or "")
                    if best_any is None or dist < best_any[0]:
                        best_any = (dist, label)
                    if site_label and label.lower() == str(site_label).lower():
                        if best_same is None or dist < best_same:
                            best_same = dist
                if best_any is not None:
                    info["nearest_site_label"] = best_any[1]
                    info["nearest_site_distance"] = best_any[0]
                    if site_label:
                        tol = 0.45
                        if best_same is None or best_same > tol:
                            warnings.append(
                                f"吸附物 {info['name']} 记录的位点为「{site_label}」，但当前几何最接近「{best_any[1]}」位点（偏差 {_f(best_any[0])} Å），请核对位点/坐标"
                            )
                        else:
                            info["site_consistent"] = True
                    elif best_any[0] <= 0.45:
                        info["site_label"] = best_any[1]
                        info["site_consistent"] = True
            except Exception:
                pass

        # 吸附体系约束（a/b、真空、镜像距离）
        try:
            checks = adsorb.validate_adsorption_result(substrate_atoms, atoms, idx)
            info["constraints"] = {
                "ok": bool(checks.get("ok")),
                "a": checks["metrics"]["a"], "b": checks["metrics"]["b"],
                "vacuum": checks["metrics"]["vacuum"],
                "image_distance": checks.get("image_distance"),
                "errors": list(checks.get("errors") or []),
                "warnings": list(checks.get("warnings") or []),
            }
            for err in checks.get("errors") or []:
                if err not in errors:
                    errors.append(err)
            for warn in checks.get("warnings") or []:
                if warn not in warnings:
                    warnings.append(warn)
        except Exception:
            info["constraints"] = None
        ads_reports.append(info)

    # ---------------- 吸附物集合对表面指标的汇总检查（无吸附物时仅提示）
    if surface is not None and slab_like:
        if not ads_reports:
            if surface["min_ab"] < adsorb.SURFACE_AB_RECOMMENDED - 1e-6:
                if surface["min_ab"] < adsorb.SURFACE_AB_HARD_MIN - 1e-6:
                    warnings.append(f"slab 面内 a={_f(surface['a'])} Å、b={_f(surface['b'])} Å 小于 8 Å；若用于吸附需先扩胞（≥10 Å）")
                else:
                    warnings.append(f"slab 面内 a={_f(surface['a'])} Å、b={_f(surface['b'])} Å 小于推荐值 10 Å（特殊情况 8–10 Å 仅可放行，建议扩胞）")
            if surface["vacuum"] < adsorb.VACUUM_MIN - 1e-6:
                warnings.append(f"slab c 方向真空层 {_f(surface['vacuum'])} Å 小于 15 Å；若用于吸附请先增大真空层")
        # 晶胞底部位置
        try:
            z_min = float(np.min(atoms.positions[:, 2]))
            if z_min < -0.25:
                warnings.append(f"slab 底部 z={_f(z_min)} Å 低于晶胞底面（z=0），请检查是否应平移/居中")
        except Exception:
            pass

    # 固定原子检查
    fixed_indices = np.flatnonzero(fixed)
    if ads_reports and len(fixed_indices):
        fixed_set = set(int(i) for i in fixed_indices)
        for rep in ads_reports:
            overlap_fixed = [k for k in rep["indices"] if (k - 1) in fixed_set]
            if overlap_fixed:
                warnings.append(f"吸附物 {rep['name']} 包含被固定的原子（F F F）：#{ '、#'.join(str(k) for k in overlap_fixed[:6]) }，若后续优化请确认")
    if n > 1 and n_fixed == n:
        warnings.append("所有原子均被固定（F F F）；若用于结构优化/吸附分析请确认")

    # ---------------- 生成 Markdown 报告
    if errors:
        verdict = "fail"
        verdict_line = f"❌ 未通过：发现 {len(errors)} 项问题" + (f"、{len(warnings)} 项提示" if warnings else "")
    elif warnings:
        verdict = "warn"
        verdict_line = f"⚠️ 基本合理：{len(warnings)} 项提示"
    else:
        verdict = "ok"
        verdict_line = "✅ 通过：未发现明显问题"

    md: list[str] = ["## 模型审查报告", "", f"**结论：** {verdict_line}", ""]
    md.append("### 基础信息")
    md.append(f"- 化学式：**{full_formula(symbols)}**，原子数 **{n}**（固定 {n_fixed}，自由 {n_free}）")
    if lat:
        md.append(f"- 晶胞：a={_f(lat['a'])} Å，b={_f(lat['b'])} Å，c={_f(lat['c'])} Å；α={lat['alpha']:.2f}°，β={lat['beta']:.2f}°，γ={lat['gamma']:.2f}°")
    else:
        md.append("- 晶胞：无有效晶胞（非周期结构）")
    if surface is not None and slab_like:
        z_min = float(np.min(substrate_atoms.positions[:, 2])) if len(substrate_atoms) else 0.0
        z_max = float(np.max(substrate_atoms.positions[:, 2])) if len(substrate_atoms) else 0.0
        c_len = surface["c"]
        top_vac = max(0.0, c_len - z_max)
        md.append(
            f"- slab 几何：厚度 {_f(surface['thickness'])} Å，底部距晶胞底 {_f(z_min)} Å，顶部真空 {_f(top_vac)} Å，"
            f"c 方向真空（c−厚度）{_f(surface['vacuum'])} Å"
        )
        md.append(
            f"- 面内：a={_f(surface['a'])} Å，b={_f(surface['b'])} Å，γ={surface['gamma']:.2f}°；"
            f"吸附体系要求 a/b ≥ 10 Å（特殊 8–10 Å）、真空 ≥ 15 Å"
        )
    if len(fixed_indices):
        try:
            fz = atoms.positions[fixed_indices][:, 2]
            md.append(f"- 固定原子：{n_fixed} 个（F F F），z 范围 {_f(float(fz.min()))}–{_f(float(fz.max()))} Å")
        except Exception:
            md.append(f"- 固定原子：{n_fixed} 个（F F F）")

    md.append("")
    md.append("### 间距与成键")
    if min_pair is not None:
        i, j, d = min_pair
        md.append(f"- 最短原子间距：**{_f(d)} Å**（#{i + 1} {symbols[i]} – #{j + 1} {symbols[j]}）")
    else:
        md.append("- 最短原子间距：—（仅 1 个原子）")
    md.append(f"- 共识别 {len(bonds)} 个化学键；成键统计：{_format_bond_groups(bond_groups)}")
    md.append(f"- 配位数：" + ("；".join(coord_parts) if coord_parts else "—"))
    if isolated and n > 1:
        shown = "、".join(f"#{i + 1}({symbols[i]})" for i in isolated[:10])
        md.append(f"- ⚠ 孤立原子（无成键）：{shown}" + (" …" if len(isolated) > 10 else ""))
    else:
        md.append("- 孤立原子：无")

    if ads_reports:
        md.append("")
        md.append("### 吸附物与位点")
        for rep in ads_reports:
            idx_text = "、".join(f"#{k}" for k in rep["indices"][:8]) + (" …" if len(rep["indices"]) > 8 else "")
            source_note = "（元数据）" if rep["source"] == "meta" else "（按金属表面非金属连通片段推断）"
            md.append(f"- 吸附物：**{rep['name']}**（{rep['formula']}，{rep['n_atoms']} 原子：{idx_text}）{source_note}")
            if rep.get("anchor_element"):
                contact_line = (
                    f"- 锚定与接触：锚定原子 #{rep['anchor_index']} {rep['anchor_element']}，距表面最近原子 "
                    f"#{rep['nearest_surface_index']} {rep['nearest_surface_element']} **{_f(rep['contact_distance'])} Å**；"
                    f"与表面成键接触 {rep['surface_bonds']} 个（涉及 {rep.get('surface_neighbor_count', 0)} 个表面原子）"
                )
                if rep.get("closest_index") and rep.get("closest_index") != rep.get("anchor_index"):
                    contact_line += (
                        f"；吸附物最近接触原子 #{rep['closest_index']} {rep.get('closest_element', '')} 距表面 "
                        f"#{rep.get('closest_surface_index', '')} {rep.get('closest_surface_element', '')} "
                        f"{_f(rep.get('closest_distance', 0.0))} Å"
                    )
                md.append(contact_line)
            if rep.get("anchor_height_above_top") is not None:
                md.append(f"- 吸附高度：锚定原子高于表面顶层 {_f(rep['anchor_height_above_top'])} Å，吸附物最低原子高于顶层 {_f(rep.get('lowest_height_above_top', 0.0))} Å")
            bond_text = rep.get("internal_bond_text") or "无"
            md.append(f"- 吸附物内成键：{bond_text}" + ("；⚠ 存在未成键原子" if rep.get("internal_isolated") else "；连通性正常"))
            md.append(
                f"- 吸附物内键角：{rep.get('internal_angle_text') or '—'}"
                + ("；⚠ 存在异常键角（见问题列表）" if rep.get("angle_anomalies") else "")
            )
            if rep.get("site_label"):
                site_line = f"- 位点：**{rep['site_label']}**"
                if rep.get("nearest_site_label"):
                    site_line += f"；高对称位点识别最接近 {rep['nearest_site_label']}（偏差 {_f(rep['nearest_site_distance'])} Å）"
                    if rep.get("site_consistent"):
                        site_line += " ✓ 一致"
                md.append(site_line)
            elif rep.get("nearest_site_label"):
                md.append(f"- 位点：最接近 **{rep['nearest_site_label']}**（偏差 {_f(rep['nearest_site_distance'])} Å）")
            cons = rep.get("constraints")
            if cons:
                ok_mark = "✓" if cons["ok"] else "✗"
                parts = [
                    f"a/b ≥ 10 Å（{_f(cons['a'])}/{_f(cons['b'])} Å{' ✓' if cons['a'] >= 10 - 1e-6 and cons['b'] >= 10 - 1e-6 else ' ⚠'}）",
                    f"真空 ≥ 15 Å（{_f(cons['vacuum'])} Å{' ✓' if cons['vacuum'] >= 15 - 1e-6 else ' ✗'}）",
                    f"镜像吸附物距离 > 5 Å（{_f(cons.get('image_distance') or 0.0)} Å{' ✓' if (cons.get('image_distance') or 0.0) > 5 + 1e-9 else ' ✗'}）",
                ]
                md.append(f"- 吸附体系约束 {ok_mark}：" + "；".join(parts))
    else:
        md.append("")
        md.append("### 吸附物与位点")
        md.append("- 未检测到吸附物（当前结构不含已放置的吸附物或未记录吸附物元数据）")

    md.append("")
    md.append("### 问题与建议")
    if errors:
        for i, item in enumerate(errors, 1):
            md.append(f"- ❌ {i}. {item}")
    if warnings:
        for i, item in enumerate(warnings, 1):
            md.append(f"- ⚠ {i}. {item}")
    if not errors and not warnings:
        md.append("- 未发现需要修正的问题；成键、间距、位点与吸附约束均满足当前检查规则。")

    info_out: dict[str, Any] = {
        "natoms": n,
        "formula": full_formula(symbols),
        "fixed": n_fixed,
        "free": n_free,
        "has_cell": has_cell,
        "pbc": pbc,
        "lattice": lat,
        "surface": surface,
        "slab_like": slab_like,
        "min_distance": (None if min_pair is None else {"i": min_pair[0] + 1, "j": min_pair[1] + 1, "distance": min_pair[2]}),
        "bonds": len(bonds),
        "bond_groups": [
            {"pair": k, "count": v["count"], "min": v["min"], "max": v["max"], "mean": v["mean"]}
            for k, v in sorted(bond_groups.items(), key=lambda kv: (-kv[1]["count"], kv[0]))
        ],
        "coordination": {sym: {"avg": sum(v) / len(v), "min": min(v), "max": max(v), "count": len(v)} for sym, v in comp_coord.items()},
        "isolated": [i + 1 for i in isolated],
        "adsorbates": ads_reports,
        "errors": errors,
        "warnings": warnings,
        "verdict": verdict,
    }
    return {
        "ok": not errors,
        "errors": errors,
        "warnings": warnings,
        "verdict": verdict,
        "info": info_out,
        "markdown": "\n".join(md),
    }
