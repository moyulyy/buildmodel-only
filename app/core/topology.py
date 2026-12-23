"""空间结构拓扑计算与吸附构型合理性校验 / 去重。

- `compute_topology(atoms)`：基于共价半径判键构建三维（周期/非周期）成键图，统计键长、键角、配位数、
  连通分量、环秩、孤立原子、重叠/过近接触，并计算 Weisfeiler-Lehman 图拓扑哈希（元素+连接性，置换不变）。
- `validate_adsorbate_topology(atoms, adsorbate_indices, ...)`：校验吸附结构空间合理性：
  吸附物内部成键是否与模板一致、内部键长/键角是否异常、是否存在原子重叠/过短键、吸附物与表面是否无成键接触（悬空）等。
- `adsorption_descriptor(atoms, adsorbate_indices)` + `configs_are_duplicates(...)`：基于空间拓扑哈希与
  局部几何特征（吸附物相对表面高度/取向、吸附物–表面接触模式、近邻距离分布）判断两个吸附构型是否接近/重复。
"""
from __future__ import annotations

import hashlib
import math
from typing import Any, Sequence

import numpy as np
from ase import Atoms
from ase.data import atomic_numbers, covalent_radii
from ase.neighborlist import neighbor_list  # noqa: F401  (保留给 _bond_pairs 兼容/回退)
from scipy.optimize import linear_sum_assignment

from . import audit, structure
from .io import fixed_mask, full_formula

BOND_FACTOR = audit.BOND_FACTOR
STRONG_OVERLAP_FACTOR = audit.STRONG_OVERLAP_FACTOR
WARN_OVERLAP_FACTOR = audit.WARN_OVERLAP_FACTOR
# 金属–吸附物成键通常接近共价半径和（~0.9–1.05×）；< 0.85×半径和视为明显压缩/过短接触
SURFACE_CONTACT_MIN_FACTOR = 0.85


def surface_symmetry_ops(atoms: Atoms, symprec: float = 0.05) -> tuple[list[tuple[np.ndarray, np.ndarray]], str]:
    """返回周期结构（如 slab 基底）的 spglib 对称操作 [(R(3,3), t(3)), ...]；失败时回退恒等操作。"""
    try:
        import spglib  # noqa: PLC0415

        cell = np.asarray(atoms.cell.array, dtype=float)
        frac = np.asarray(atoms.get_scaled_positions(wrap=True), dtype=float)
        numbers = [int(z) for z in atoms.get_atomic_numbers()]
        try:
            dataset = spglib.get_symmetry_dataset((cell, frac, numbers), symprec=float(symprec))
        except Exception:
            dataset = spglib.get_symmetry_dataset(cell=(cell, frac, numbers), symprec=float(symprec))
        if dataset is None:
            raise RuntimeError("spglib 未返回对称性数据")
        rotations = dataset.get("rotations") if isinstance(dataset, dict) else getattr(dataset, "rotations", None)
        translations = dataset.get("translations") if isinstance(dataset, dict) else getattr(dataset, "translations", None)
        if rotations is None or translations is None:
            raise RuntimeError("对称性数据缺少 rotations/translations")
        ops: list[tuple[np.ndarray, np.ndarray]] = []
        for R, t in zip(np.asarray(rotations, dtype=float), np.asarray(translations, dtype=float)):
            ops.append((np.asarray(R, dtype=float), np.asarray(t, dtype=float)))
        if not ops:
            raise RuntimeError("无对称操作")
        return ops, "spglib"
    except Exception:
        return [(np.eye(3, dtype=float), np.zeros(3, dtype=float))], "identity-fallback"


def _radii(symbol: str) -> float:
    return float(covalent_radii[int(atomic_numbers.get(symbol, 6))])


def bond_threshold(sym_a: str, sym_b: str, factor: float = BOND_FACTOR) -> float:
    return float(factor * (_radii(sym_a) + _radii(sym_b)))


def _distance_matrix_mic(atoms: Atoms) -> tuple[np.ndarray, bool]:
    n = len(atoms)
    pbc = bool(np.any(atoms.pbc)) and structure.has_valid_cell(atoms)
    if n == 0:
        return np.zeros((0, 0)), pbc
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
            frac = pos @ np.linalg.inv(cell)
            df = frac[:, None, :] - frac[None, :, :]
            df -= np.round(df)
            diff = df @ cell
            return np.linalg.norm(diff, axis=-1), True
        except Exception:
            diff = pos[:, None, :] - pos[None, :, :]
            return np.linalg.norm(diff, axis=-1), False


def _bond_pairs(atoms: Atoms, symbols: Sequence[str], factor: float = BOND_FACTOR) -> list[dict[str, Any]]:
    """返回成键边列表（i<j，含最小镜像/晶胞平移后的键矢量 i→j 与键长）。"""
    n = len(atoms)
    if n < 2:
        return []
    present = sorted(set(symbols))
    max_thr = max(bond_threshold(a, b, factor) for a in present for b in present)
    pbc = bool(np.any(atoms.pbc)) and structure.has_valid_cell(atoms)
    bonds: dict[tuple[int, int], dict[str, Any]] = {}
    if pbc:
        atoms_p = atoms.copy()
        atoms_p.set_pbc(True)
        try:
            idx_i, idx_j, shifts, dists = neighbor_list("ijSd", atoms_p, max_thr)
            cell = np.asarray(atoms.cell.array, dtype=float)
            pos = np.asarray(atoms.positions, dtype=float)
            for i, j, S, d in zip(idx_i, idx_j, shifts, dists):
                i, j = int(i), int(j)
                if i == j or i > j:
                    continue
                d = float(d)
                if d <= 0.35 or d > bond_threshold(symbols[i], symbols[j], factor):
                    continue
                key = (i, j)
                if key in bonds and bonds[key]["distance"] <= d:
                    continue
                vec = pos[j] + (np.asarray(S, dtype=float) @ cell) - pos[i]
                bonds[key] = {"i": i, "j": j, "distance": d, "vector": vec}
        except Exception:
            bonds = {}
    if not bonds:
        # 非周期或 neighbor_list 回退：距离矩阵
        dmat, _ = _distance_matrix_mic(atoms)
        pos = np.asarray(atoms.positions, dtype=float)
        cell = np.asarray(atoms.cell.array, dtype=float) if structure.has_valid_cell(atoms) else np.eye(3)
        for i in range(n):
            for j in range(i + 1, n):
                d = float(dmat[i, j])
                if d <= 0.35 or d > bond_threshold(symbols[i], symbols[j], factor):
                    continue
                vec = pos[j] - pos[i]
                if pbc:
                    try:
                        df = vec @ np.linalg.inv(cell)
                        df -= np.round(df)
                        vec = df @ cell
                    except Exception:
                        pass
                bonds[(i, j)] = {"i": i, "j": j, "distance": d, "vector": vec}
    out: list[dict[str, Any]] = []
    for (i, j), item in sorted(bonds.items()):
        a, b = symbols[i], symbols[j]
        pair = f"{a}–{b}" if a <= b else f"{b}–{a}"
        out.append({"i": i, "j": j, "pair": pair, "distance": float(item["distance"]), "vector": np.asarray(item["vector"], dtype=float)})
    return out


def _wl_graph_hash(symbols: Sequence[str], adjacency: Sequence[Sequence[int]], rounds: int = 4) -> tuple[str, int]:
    """Weisfeiler-Lehman 图拓扑哈希（元素 + 连接性，对原子编号置换不变）。"""
    colors: list[str] = []
    cache: dict[str, str] = {}

    def _color(key: str) -> str:
        if key not in cache:
            cache[key] = hashlib.md5(key.encode("utf-8")).hexdigest()[:12]
        return cache[key]

    for sym in symbols:
        colors.append(_color(f"el:{sym}"))
    for _ in range(max(1, rounds)):
        new_colors: list[str] = []
        for i in range(len(symbols)):
            neigh = sorted(colors[j] for j in adjacency[i])
            new_colors.append(_color(f"wl:{colors[i]}|{','.join(neigh)}"))
        colors = new_colors
    distinct = len(set(colors))
    digest = hashlib.md5("|".join(sorted(colors)).encode("utf-8")).hexdigest()[:16]
    return digest, distinct


def graph_isomorphic(
    symbols_a: Sequence[str], adj_a: Sequence[Sequence[int]],
    symbols_b: Sequence[str], adj_b: Sequence[Sequence[int]],
) -> tuple[bool, dict[int, int] | None]:
    """带元素标签的图同构（WL 颜色细化 + 回溯），返回 (是否同构, A→B 节点映射)。"""
    n = len(symbols_a)
    if n != len(symbols_b):
        return False, None
    if sorted(symbols_a) != sorted(symbols_b):
        return False, None
    adj_sets_a = [set(int(j) for j in adj_a[i]) for i in range(n)]
    adj_sets_b = [set(int(j) for j in adj_b[i]) for i in range(n)]
    if sum(len(s) for s in adj_sets_a) != sum(len(s) for s in adj_sets_b):
        return False, None
    colors_a: list[Any] = [f"{symbols_a[i]}:{len(adj_sets_a[i])}" for i in range(n)]
    colors_b: list[Any] = [f"{symbols_b[i]}:{len(adj_sets_b[i])}" for i in range(n)]
    if sorted(colors_a) != sorted(colors_b):
        return False, None
    rounds = max(2, min(8, n))
    for _ in range(rounds):
        sig_a = [
            (symbols_a[i], colors_a[i], tuple(sorted(colors_a[j] for j in adj_sets_a[i])))
            for i in range(n)
        ]
        sig_b = [
            (symbols_b[i], colors_b[i], tuple(sorted(colors_b[j] for j in adj_sets_b[i])))
            for i in range(n)
        ]
        vocab: dict[Any, int] = {}

        def _encode(sigs: Sequence[Any]) -> list[int]:
            encoded: list[int] = []
            for sig in sigs:
                if sig not in vocab:
                    vocab[sig] = len(vocab)
                encoded.append(vocab[sig])
            return encoded

        new_a = _encode(sig_a)
        new_b = _encode(sig_b)
        if sorted(new_a) != sorted(new_b):
            return False, None
        if new_a == colors_a and new_b == colors_b:
            break
        colors_a, colors_b = new_a, new_b
    freq_b: dict[Any, int] = {}
    for c in colors_b:
        freq_b[c] = freq_b.get(c, 0) + 1
    order = sorted(range(n), key=lambda i: (freq_b.get(colors_a[i], 0), -len(adj_sets_a[i]), i))
    candidates_b: dict[int, list[int]] = {
        i: [j for j in range(n) if colors_b[j] == colors_a[i] and len(adj_sets_b[j]) == len(adj_sets_a[i])]
        for i in range(n)
    }
    mapping: dict[int, int] = {}
    used: set[int] = set()

    def _backtrack(pos: int) -> bool:
        if pos == n:
            return True
        a = order[pos]
        for b in candidates_b[a]:
            if b in used:
                continue
            ok = True
            for am, bm in mapping.items():
                if (am in adj_sets_a[a]) != (bm in adj_sets_b[b]):
                    ok = False
                    break
            if not ok:
                continue
            mapping[a] = b
            used.add(b)
            if _backtrack(pos + 1):
                return True
            del mapping[a]
            used.remove(b)
        return False

    if not _backtrack(0):
        return False, None
    return True, dict(mapping)


def compute_topology(atoms: Atoms, bond_factor: float = BOND_FACTOR) -> dict[str, Any]:
    """计算空间结构拓扑（成键图、键长/键角统计、连通性、环秩、重叠、WL 哈希）。"""
    n = len(atoms)
    symbols = list(atoms.get_chemical_symbols())
    result: dict[str, Any] = {
        "natoms": n, "formula": full_formula(symbols), "elements": list(dict.fromkeys(symbols)),
        "bond_factor": float(bond_factor), "bonds": [], "bond_count": 0, "bond_groups": [],
        "coordination": {}, "coordination_by_element": {},
        "components": 0, "component_sizes": [], "cycle_rank": 0,
        "isolated": [], "overlaps": [], "close_contacts": [],
        "angles": {"count": 0, "min": None, "max": None, "mean": None, "abnormal": [], "by_center": {}},
        "graph_hash": "", "wl_classes": 0, "min_distance": None,
    }
    if n == 0:
        return result
    # 距离矩阵只计算一次（最小镜像/周期）：同时用于成键判定、最短间距与重叠检查
    dmat, mic_used = _distance_matrix_mic(atoms)
    pos_all = np.asarray(atoms.positions, dtype=float)
    cell_all = np.asarray(atoms.cell.array, dtype=float) if structure.has_valid_cell(atoms) else None
    inv_cell_all = None
    if mic_used and cell_all is not None:
        try:
            inv_cell_all = np.linalg.inv(cell_all)
        except Exception:
            inv_cell_all = None
    bonds: list[dict[str, Any]] = []
    for i in range(n):
        for j in range(i + 1, n):
            d = float(dmat[i, j])
            if d <= 0.35 or d > bond_threshold(symbols[i], symbols[j], bond_factor):
                continue
            vec = pos_all[j] - pos_all[i]
            if inv_cell_all is not None:
                try:
                    df = vec @ inv_cell_all
                    df -= np.round(df)
                    vec = df @ cell_all
                except Exception:
                    pass
            a, b = symbols[i], symbols[j]
            pair = f"{a}–{b}" if a <= b else f"{b}–{a}"
            bonds.append({"i": i, "j": j, "pair": pair, "distance": d, "vector": np.asarray(vec, dtype=float)})
    adjacency: list[list[int]] = [[] for _ in range(n)]
    adj_vectors: list[dict[int, np.ndarray]] = [dict() for _ in range(n)]
    bond_groups: dict[str, dict[str, Any]] = {}
    # 邻接（每个无序原子对保留最近镜像键，保持分子图简单）
    for b in bonds:
        i, j, d = b["i"], b["j"], b["distance"]
        vec = b["vector"]
        adjacency[i].append(j)
        adjacency[j].append(i)
        adj_vectors[i][j] = vec
        adj_vectors[j][i] = -vec
        g = bond_groups.setdefault(b["pair"].replace("–", "-"), {"pair": b["pair"], "count": 0, "min": d, "max": d, "sum": 0.0})
        g["count"] += 1
        g["min"] = min(g["min"], d)
        g["max"] = max(g["max"], d)
        g["sum"] += d

    # 重叠/过近接触与最短间距（复用已计算的最小镜像距离矩阵）
    min_pair: tuple[int, int, float] | None = None
    overlaps: list[dict[str, Any]] = []
    close_contacts: list[dict[str, Any]] = []
    for i in range(n):
        for j in range(i + 1, n):
            d = float(dmat[i, j])
            if min_pair is None or d < min_pair[2]:
                min_pair = (i, j, d)
            rsum = _radii(symbols[i]) + _radii(symbols[j])
            if d < 0.6 or d < STRONG_OVERLAP_FACTOR * rsum:
                overlaps.append({"i": i + 1, "j": j + 1, "elements": [symbols[i], symbols[j]], "distance": round(d, 4),
                                 "radius_sum": round(rsum, 4), "severity": "error"})
            elif d < WARN_OVERLAP_FACTOR * rsum:
                close_contacts.append({"i": i + 1, "j": j + 1, "elements": [symbols[i], symbols[j]], "distance": round(d, 4),
                                       "radius_sum": round(rsum, 4), "severity": "warning"})
    # 连通分量
    visited = [False] * n
    components: list[list[int]] = []
    for start in range(n):
        if visited[start]:
            continue
        stack = [start]
        visited[start] = True
        comp: list[int] = []
        while stack:
            u = stack.pop()
            comp.append(u)
            for v in adjacency[u]:
                if not visited[v]:
                    visited[v] = True
                    stack.append(v)
        components.append(sorted(comp))
    components.sort(key=lambda c: (-len(c), c[0]))
    isolated = [i + 1 for i in range(n) if not adjacency[i]]
    coord = [len(adjacency[i]) for i in range(n)]
    by_el: dict[str, list[int]] = {}
    for i, sym in enumerate(symbols):
        by_el.setdefault(sym, []).append(coord[i])
    coordination = {
        sym: {"avg": sum(v) / len(v), "min": min(v), "max": max(v), "count": len(v)}
        for sym, v in sorted(by_el.items())
    }

    # 键角统计（按中心原子向量化计算，避免逐键角 Python 循环）
    angle_count = 0
    angle_sum = 0.0
    angle_min: float | None = None
    angle_max: float | None = None
    abnormal_angles_all: list[dict[str, Any]] = []
    by_center: dict[str, dict[str, Any]] = {}
    for center in range(n):
        neigh_all = sorted(adj_vectors[center].keys())
        if len(neigh_all) < 2:
            continue
        vecs_all = np.asarray([adj_vectors[center][j] for j in neigh_all], dtype=float)
        norms_all = np.linalg.norm(vecs_all, axis=1)
        valid = norms_all > 1e-9
        if int(valid.sum()) < 2:
            continue
        if not bool(valid.all()):
            neigh = [j for j, ok in zip(neigh_all, valid) if ok]
            vecs = vecs_all[valid]
            norms = norms_all[valid]
        else:
            neigh = neigh_all
            vecs = vecs_all
            norms = norms_all
        deg = len(neigh)
        unit = vecs / norms[:, None]
        cos_mat = unit @ unit.T
        iu = np.triu_indices(deg, k=1)
        angles_arr = np.degrees(np.arccos(np.clip(cos_mat[iu], -1.0, 1.0)))
        if angles_arr.size == 0:
            continue
        bounds = audit._angle_range(symbols[center], deg) if symbols[center] in ("C", "N", "O", "S", "B", "P") else None
        csym = symbols[center]
        stats = by_center.setdefault(csym, {"count": 0, "min": None, "max": None, "sum": 0.0})
        local_count = int(angles_arr.size)
        local_sum = float(angles_arr.sum())
        local_min = float(angles_arr.min())
        local_max = float(angles_arr.max())
        angle_count += local_count
        angle_sum += local_sum
        angle_min = local_min if angle_min is None else min(angle_min, local_min)
        angle_max = local_max if angle_max is None else max(angle_max, local_max)
        stats["count"] += local_count
        stats["sum"] += local_sum
        stats["min"] = local_min if stats["min"] is None else min(stats["min"], local_min)
        stats["max"] = local_max if stats["max"] is None else max(stats["max"], local_max)
        if bounds is not None:
            bad_mask = (angles_arr < bounds[0] - 0.5) | (angles_arr > bounds[1] + 0.5)
            bad_positions = np.flatnonzero(bad_mask)
            for k in bad_positions:
                a_pos, b_pos = int(iu[0][k]), int(iu[1][k])
                i, j = neigh[a_pos], neigh[b_pos]
                abnormal_angles_all.append({
                    "center": center + 1, "center_element": csym, "degree": deg,
                    "neighbors": [i + 1, j + 1], "neighbor_elements": [symbols[i], symbols[j]],
                    "angle": round(float(angles_arr[k]), 2), "bounds": list(bounds),
                })

    # 键长统计
    bond_groups_out: list[dict[str, Any]] = []
    for g in sorted(bond_groups.values(), key=lambda x: (-x["count"], x["pair"])):
        bond_groups_out.append({
            "pair": g["pair"], "count": g["count"], "min": round(g["min"], 4),
            "max": round(g["max"], 4), "mean": round(g["sum"] / g["count"], 4),
        })
    hash_val, wl_classes = _wl_graph_hash(symbols, adjacency, rounds=4)
    angles_summary = {
        "count": angle_count,
        "min": round(angle_min, 2) if angle_min is not None else None,
        "max": round(angle_max, 2) if angle_max is not None else None,
        "mean": round(angle_sum / angle_count, 2) if angle_count else None,
        "abnormal": abnormal_angles_all[:40],
        "by_center": {
            sym: {"count": s["count"], "min": round(s["min"], 2), "max": round(s["max"], 2), "mean": round(s["sum"] / s["count"], 2)}
            for sym, s in sorted(by_center.items())
        },
    }
    result.update({
        "bonds": [{"i": b["i"] + 1, "j": b["j"] + 1, "pair": b["pair"], "distance": round(b["distance"], 4)} for b in bonds],
        "bond_count": len(bonds),
        "bond_groups": bond_groups_out,
        "coordination": coordination,
        "coordination_by_element": coordination,
        "components": len(components),
        "component_sizes": [len(c) for c in components],
        "component_atom_lists": [[x + 1 for x in c] for c in components[:20]],
        "cycle_rank": int(len(bonds) - n + len(components)),
        "isolated": isolated,
        "overlaps": overlaps[:40],
        "close_contacts": close_contacts[:40],
        "angles": angles_summary,
        "graph_hash": hash_val,
        "wl_classes": int(wl_classes),
        "min_distance": {"i": min_pair[0] + 1, "j": min_pair[1] + 1, "distance": round(min_pair[2], 4)} if min_pair else None,
        "mic_used": bool(mic_used),
    })
    # 内部辅助：边表（含矢量）与全部异常键角供校验/描述符复用（摘要中 abnormal 仅保留前 40 条）
    result["_bonds_raw"] = bonds
    result["_adjacency"] = adjacency
    result["_angles_abnormal_all"] = abnormal_angles_all
    return result


def compact_topology_summary(topo: dict[str, Any], max_bonds: int = 12) -> dict[str, Any]:
    """提取用于工具/会话的紧凑拓扑摘要（不含原始矢量与过长列表）。"""
    return {
        "natoms": topo.get("natoms"),
        "formula": topo.get("formula"),
        "bond_factor": topo.get("bond_factor"),
        "bond_count": topo.get("bond_count"),
        "bond_groups": (topo.get("bond_groups") or [])[:max_bonds],
        "coordination": topo.get("coordination"),
        "components": topo.get("components"),
        "component_sizes": topo.get("component_sizes"),
        "cycle_rank": topo.get("cycle_rank"),
        "isolated": topo.get("isolated"),
        "overlaps": topo.get("overlaps"),
        "close_contacts": topo.get("close_contacts"),
        "angles": topo.get("angles"),
        "graph_hash": topo.get("graph_hash"),
        "wl_classes": topo.get("wl_classes"),
        "min_distance": topo.get("min_distance"),
        "mic_used": topo.get("mic_used"),
    }


def validate_adsorbate_topology(
    atoms: Atoms,
    adsorbate_indices: Sequence[int],
    *,
    species: str | None = None,
    atoms_text: str | None = None,
    substrate_indices: Sequence[int] | None = None,
    topo: dict[str, Any] | None = None,
    surface_min_factor: float = SURFACE_CONTACT_MIN_FACTOR,
    internal_min_factor: float = WARN_OVERLAP_FACTOR,
    penetration_tolerance: float = 0.30,
) -> dict[str, Any]:
    """校验吸附结构空间拓扑合理性（内部成键/键长/键角、重叠、吸附接触、穿入基底等）。

    topo 可传入已计算的 `compute_topology(atoms)` 结果以避免重复计算。
    surface_min_factor / internal_min_factor / penetration_tolerance 可按体系调参
    （默认 0.85 / 0.75 / 0.30 Å）。
    """
    n = len(atoms)
    ads_idx = sorted({int(i) for i in adsorbate_indices if 0 <= int(i) < n})
    errors: list[str] = []
    warnings: list[str] = []
    if not ads_idx:
        return {"ok": False, "errors": ["未指定吸附物原子序号"], "warnings": [], "metrics": {}, "topology": {}}
    surface_min_factor = max(0.3, min(1.2, float(surface_min_factor)))
    internal_min_factor = max(0.3, min(1.2, float(internal_min_factor)))
    penetration_tolerance = max(0.0, min(3.0, float(penetration_tolerance)))
    ads_set = set(ads_idx)
    sub_idx = sorted([i for i in range(n) if i not in ads_set]) if substrate_indices is None else sorted({int(i) for i in substrate_indices if 0 <= int(i) < n and int(i) not in ads_set})
    sub_set = set(sub_idx)
    symbols = list(atoms.get_chemical_symbols())
    topo = topo if isinstance(topo, dict) and "_bonds_raw" in topo else compute_topology(atoms)
    bonds_raw: list[dict[str, Any]] = topo.get("_bonds_raw") or []
    # 内部与表面成键（多吸附物场景下 substrate_indices 排除其它吸附物，避免把其它吸附物误当作表面）
    internal_bonds = [b for b in bonds_raw if b["i"] in ads_set and b["j"] in ads_set]
    surface_bonds = [b for b in bonds_raw if (b["i"] in ads_set and b["j"] in sub_set) or (b["j"] in ads_set and b["i"] in sub_set)]
    internal_adj: dict[int, list[int]] = {i: [] for i in ads_idx}
    for b in internal_bonds:
        internal_adj[b["i"]].append(b["j"])
        internal_adj[b["j"]].append(b["i"])
    # 1) 内部连通性 / 孤立原子
    seen: set[int] = set()
    comps: list[list[int]] = []
    for start in ads_idx:
        if start in seen:
            continue
        stack = [start]
        seen.add(start)
        comp: list[int] = []
        while stack:
            u = stack.pop()
            comp.append(u)
            for v in internal_adj.get(u, []):
                if v not in seen:
                    seen.add(v)
                    stack.append(v)
        comps.append(comp)
    if len(ads_idx) > 1:
        if len(comps) > 1:
            errors.append(f"吸附物内部成键断裂：吸附物分裂为 {len(comps)} 个连通片段（片段大小 {[len(c) for c in comps]}）")
        isolated_ads = [i + 1 for i in ads_idx if not internal_adj.get(i)]
        if isolated_ads and len(ads_idx) > 1 and len(comps) == 1:
            errors.append(f"吸附物内部存在未成键孤立原子：{isolated_ads[:8]}")
    # 2) 与孤立分子模板的内部拓扑比对
    template_info: dict[str, Any] | None = None
    if species or atoms_text:
        try:
            from . import molecules  # noqa: PLC0415

            mol, name = molecules.raw_molecule(species, atoms_text)
            mol_plain = mol.copy()
            mol_plain.set_pbc(False)
            mol_plain.set_cell([0, 0, 0])
            t_symbols = list(mol_plain.get_chemical_symbols())
            t_bonds = _bond_pairs(mol_plain, t_symbols, BOND_FACTOR)
            t_pair_counts: dict[str, int] = {}
            t_adj: list[list[int]] = [[] for _ in range(len(t_symbols))]
            t_bond_lengths: dict[tuple[int, int], float] = {}
            for b in t_bonds:
                key = b["pair"]
                t_pair_counts[key] = t_pair_counts.get(key, 0) + 1
                t_adj[b["i"]].append(b["j"])
                t_adj[b["j"]].append(b["i"])
                t_bond_lengths[(min(b["i"], b["j"]), max(b["i"], b["j"]))] = float(b["distance"])
            a_pair_counts: dict[str, int] = {}
            for b in internal_bonds:
                key = b["pair"]
                a_pair_counts[key] = a_pair_counts.get(key, 0) + 1
            a_adj: list[list[int]] = [[] for _ in range(len(ads_idx))]
            local_of = {atom_i: local_i for local_i, atom_i in enumerate(ads_idx)}
            for b in internal_bonds:
                li, lj = local_of[b["i"]], local_of[b["j"]]
                a_adj[li].append(lj)
                a_adj[lj].append(li)
            a_symbols = [symbols[i] for i in ads_idx]
            iso_ok, mapping = graph_isomorphic(t_symbols, t_adj, a_symbols, a_adj)
            max_bond_dev: float | None = None
            if iso_ok and mapping:
                devs: list[float] = []
                for b in internal_bonds:
                    li, lj = local_of[b["i"]], local_of[b["j"]]
                    ti, tj = mapping[li], mapping[lj]
                    tkey = (min(ti, tj), max(ti, tj))
                    if tkey in t_bond_lengths:
                        devs.append(abs(float(b["distance"]) - t_bond_lengths[tkey]))
                if devs:
                    max_bond_dev = max(devs)
                    if max_bond_dev > 0.40:
                        warnings.append(
                            f"吸附物内部键长相对模板 {name} 最大偏差 {max_bond_dev:.2f} Å（可能发生明显键长畸变）"
                        )
            template_info = {
                "name": name, "formula": full_formula(t_symbols), "natoms": len(mol_plain),
                "bond_count": len(t_bonds), "pair_counts": t_pair_counts,
                "actual_bond_count": len(internal_bonds), "actual_pair_counts": a_pair_counts,
                "graph_isomorphic": bool(iso_ok), "max_bond_length_deviation": round(max_bond_dev, 4) if max_bond_dev is not None else None,
            }
            t_formula = full_formula(t_symbols)
            a_formula = full_formula(a_symbols)
            if len(mol_plain) != len(ads_idx):
                errors.append(f"吸附物原子数（{len(ads_idx)}）与模板 {name}（{len(mol_plain)}）不一致")
            elif t_formula != a_formula:
                errors.append(f"吸附物元素组成（{a_formula}）与模板 {name}（{t_formula}）不一致")
            elif not iso_ok:
                if t_pair_counts != a_pair_counts:
                    errors.append(f"吸附物内部成键拓扑与模板 {name} 不一致：期望 {t_pair_counts}，实际 {a_pair_counts}")
                else:
                    errors.append(f"吸附物内部成键连接关系与模板 {name} 不一致（键对数量相同但图同构校验失败）")
        except Exception as exc:  # noqa: BLE001
            warnings.append(f"未能读取吸附物模板进行内部拓扑比对：{exc}")
    # 3) 内部键长（与模板/合理范围）与内部键角（压缩键 < 0.75×共价半径和视为不合理）
    internal_lengths = [float(b["distance"]) for b in internal_bonds]
    if internal_lengths:
        too_short = [b for b in internal_bonds if b["distance"] < internal_min_factor * (_radii(symbols[b["i"]]) + _radii(symbols[b["j"]]))]
        if too_short:
            for b in too_short[:5]:
                errors.append(
                    f"吸附物内部键长异常偏短：#{b['i'] + 1}({symbols[b['i']]})–#{b['j'] + 1}({symbols[b['j']]}) = "
                    f"{b['distance']:.3f} Å（{b['pair']}，共价半径和 {_radii(symbols[b['i']]) + _radii(symbols[b['j']]):.3f} Å，"
                    f"< {internal_min_factor:g}×半径和）"
                )
    angles_abnormal = []
    abnormal_source = topo.get("_angles_abnormal_all")
    if abnormal_source is None:
        abnormal_source = (topo.get("angles") or {}).get("abnormal") or []
    for row in abnormal_source:
        center = int(row.get("center", 1)) - 1
        neigh = row.get("neighbors") or []
        if center in ads_set and all((int(x) - 1) in ads_set for x in neigh):
            angles_abnormal.append(row)
    if angles_abnormal:
        for row in angles_abnormal[:5]:
            errors.append(
                f"吸附物内部键角异常：中心 #{row.get('center')}({row.get('center_element')}) "
                f"键角 {row.get('angle')}°（合理范围 {row.get('bounds')}）"
            )
    # 4) 重叠/过近接触（吸附物涉及的；多吸附物时只统计与自身或真实基底相关的对）
    def _pair_involves_ads(a_idx0: int, b_idx0: int) -> bool:
        if a_idx0 in ads_set and (b_idx0 in ads_set or b_idx0 in sub_set):
            return True
        if b_idx0 in ads_set and (a_idx0 in ads_set or a_idx0 in sub_set):
            return True
        return False

    ads_overlaps = []
    for ov in topo.get("overlaps") or []:
        if _pair_involves_ads(int(ov["i"]) - 1, int(ov["j"]) - 1):
            ads_overlaps.append(ov)
    for ov in ads_overlaps[:6]:
        errors.append(f"吸附物与其它原子存在严重重叠：#{ov['i']}({ov['elements'][0]})–#{ov['j']}({ov['elements'][1]}) = {ov['distance']:.3f} Å")
    ads_close = []
    for cc in topo.get("close_contacts") or []:
        if _pair_involves_ads(int(cc["i"]) - 1, int(cc["j"]) - 1):
            ads_close.append(cc)
    # 4b) close_contacts 中若属于吸附物-表面或吸附物内部成键，已在键长检查中报错；
    # 仍未覆盖的过近接触也作为错误（吸附模型中 <0.75×共价半径和属于明显过近）
    reported_pairs = {(int(ov["i"]), int(ov["j"])) for ov in ads_overlaps}
    reported_pairs |= {(min(b["i"], b["j"]) + 1, max(b["i"], b["j"]) + 1) for b in internal_bonds
                       if b["distance"] < internal_min_factor * (_radii(symbols[b["i"]]) + _radii(symbols[b["j"]]))}
    # 5) 吸附物–表面接触
    contact_bonds = []
    compressed_surface_pairs: set[tuple[int, int]] = set()
    for b in surface_bonds:
        ai, si = (b["i"], b["j"]) if b["i"] in ads_set else (b["j"], b["i"])
        thr = bond_threshold(symbols[ai], symbols[si])
        rsum = _radii(symbols[ai]) + _radii(symbols[si])
        contact_bonds.append({"ads_index": ai + 1, "surface_index": si + 1, "pair": b["pair"], "distance": round(float(b["distance"]), 4),
                              "threshold": round(thr, 4), "min_reasonable": round(surface_min_factor * rsum, 4),
                              "overlap_ratio": round(float(b["distance"]) / max(rsum, 1e-9), 3)})
        if b["distance"] < surface_min_factor * rsum:
            compressed_surface_pairs.add((min(b["i"], b["j"]) + 1, max(b["i"], b["j"]) + 1))
            errors.append(
                f"吸附物–表面键长异常偏短：#{ai + 1}({symbols[ai]})–#{si + 1}({symbols[si]}) = {b['distance']:.3f} Å"
                f"（{b['pair']}，共价半径和 {rsum:.3f} Å，< {surface_min_factor:g}×半径和）"
            )
    reported_pairs |= compressed_surface_pairs
    for cc in ads_close[:6]:
        pair = (int(cc["i"]), int(cc["j"]))
        if pair in reported_pairs:
            continue
        errors.append(
            f"吸附物与其它原子间距过近：#{cc['i']}({cc['elements'][0]})–#{cc['j']}({cc['elements'][1]}) = "
            f"{cc['distance']:.3f} Å（共价半径和 {cc['radius_sum']:.3f} Å）"
        )
    min_ads_sub = None
    min_pair_idx = None
    if sub_idx:
        try:
            dists = _pair_distances(atoms, ads_idx, sub_idx)
            if dists.size:
                flat = int(np.argmin(dists))
                a_local, s_local = divmod(flat, dists.shape[1])
                min_ads_sub = float(dists[a_local, s_local])
                min_pair_idx = (ads_idx[a_local] + 1, sub_idx[s_local] + 1)
        except Exception:
            pass
    if not contact_bonds:
        errors.append("吸附物与表面之间未检测到成键接触（结构悬空或距离过大，不符合成键吸附模型）")
    ads_surface_atoms = sorted({c["surface_index"] for c in contact_bonds})
    lowest_height = None
    highest_height = None
    if sub_idx:
        # 检查吸附物是否塌陷/穿入表面顶层平面（按表面法向而非固定 z 轴，兼容任意取向 slab）
        try:
            from . import adsorb as _adsorb  # noqa: PLC0415

            sub = atoms[sub_idx]
            a_vec, b_vec, n_hat = _adsorb._inplane_basis(sub)
            s_top = float((np.asarray(sub.positions, dtype=float) @ n_hat).max())
            ads_heights = np.asarray(atoms.positions[ads_idx], dtype=float) @ n_hat - s_top
            lowest_height = float(ads_heights.min())
            highest_height = float(ads_heights.max())
            if lowest_height < -penetration_tolerance:
                errors.append(
                    f"吸附物最低原子位于表面顶层平面以下 {abs(lowest_height):.2f} Å"
                    f"（超过穿入允差 {penetration_tolerance:.2f} Å，穿入基底/表面层，构型不合理）"
                )
            elif lowest_height < 0.0:
                warnings.append(f"吸附物最低原子略低于表面顶层平面（{lowest_height:.2f} Å），请确认未穿入表面")
        except Exception:
            pass
    metrics = {
        "adsorbate_indices": [i + 1 for i in ads_idx],
        "adsorbate_formula": full_formula([symbols[i] for i in ads_idx]),
        "n_ads_atoms": len(ads_idx),
        "internal_bond_count": len(internal_bonds),
        "internal_bond_lengths": [round(x, 4) for x in internal_lengths],
        "internal_components": len(comps),
        "internal_component_sizes": [len(c) for c in comps],
        "surface_contact_count": len(contact_bonds),
        "surface_bonded_atoms": ads_surface_atoms,
        "surface_contacts": contact_bonds,
        "min_adsorbate_surface_distance": min_ads_sub,
        "min_adsorbate_surface_pair": min_pair_idx,
        "lowest_adsorbate_height_above_top": lowest_height,
        "highest_adsorbate_height_above_top": highest_height,
        "overlaps_count": len(ads_overlaps),
        "close_contacts_count": len(ads_close),
        "template": template_info,
        "thresholds": {
            "surface_min_factor": surface_min_factor,
            "internal_min_factor": internal_min_factor,
            "penetration_tolerance": penetration_tolerance,
        },
    }
    return {
        "ok": not errors, "errors": errors, "warnings": warnings,
        "metrics": metrics, "topology": compact_topology_summary(topo),
    }


def validate_spatial_topology(
    atoms: Atoms, *, bond_factor: float = BOND_FACTOR, topo: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """通用空间拓扑合理性检查（不针对特定吸附物）：重叠、过短键、孤立原子、异常键角、断片等。"""
    topo = topo if isinstance(topo, dict) and "_bonds_raw" in topo else compute_topology(atoms, bond_factor=bond_factor)
    errors: list[str] = []
    warnings: list[str] = []
    for ov in topo.get("overlaps") or []:
        errors.append(f"严重重叠/间距过近：#{ov['i']}({ov['elements'][0]})–#{ov['j']}({ov['elements'][1]}) = {ov['distance']:.3f} Å（共价半径和 {ov['radius_sum']:.3f} Å）")
    for cc in topo.get("close_contacts") or []:
        errors.append(f"间距过近/键长偏短：#{cc['i']}({cc['elements'][0]})–#{cc['j']}({cc['elements'][1]}) = {cc['distance']:.3f} Å（共价半径和 {cc['radius_sum']:.3f} Å，< 0.75×半径和）")
    abnormal = (topo.get("angles") or {}).get("abnormal") or []
    for row in abnormal[:10]:
        warnings.append(
            f"键角偏离常见范围：中心 #{row['center']}({row['center_element']}) {row['neighbor_elements'][0]}–{row['center_element']}–{row['neighbor_elements'][1]} = "
            f"{row['angle']}°（常见 {row['bounds']}）"
        )
    isolated = topo.get("isolated") or []
    if isolated and len(atoms) > 1:
        warnings.append("存在未成键孤立原子：" + "、".join(f"#{i}" for i in isolated[:10]))
    if (topo.get("components") or 0) > 1:
        warnings.append(f"成键图包含 {topo['components']} 个连通分量（可能为分子/吸附物/基底多片段）")
    return {
        "ok": not errors, "errors": errors, "warnings": warnings,
        "topology": compact_topology_summary(topo),
    }


# --------------------------------------------------------------------------- #
# 吸附构型描述符与近似重复判定
# --------------------------------------------------------------------------- #
def _pair_distances(atoms: Atoms, idx_a: Sequence[int], idx_b: Sequence[int]) -> np.ndarray:
    if not idx_a or not idx_b:
        return np.zeros((0, 0))
    pbc = bool(np.any(atoms.pbc)) and structure.has_valid_cell(atoms)
    try:
        dmat = np.asarray(atoms.get_all_distances(mic=pbc), dtype=float)
        return dmat[np.ix_(list(idx_a), list(idx_b))]
    except Exception:
        pa = np.asarray(atoms.positions[list(idx_a)], dtype=float)
        pb = np.asarray(atoms.positions[list(idx_b)], dtype=float)
        return np.linalg.norm(pa[:, None, :] - pb[None, :, :], axis=-1)


def adsorption_descriptor(
    atoms: Atoms, adsorbate_indices: Sequence[int], *, substrate_indices: Sequence[int] | None = None,
    topo: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """计算吸附构型的拓扑 + 局部几何描述符（用于判断近似重复构型）。"""
    n = len(atoms)
    ads_idx = sorted({int(i) for i in adsorbate_indices if 0 <= int(i) < n})
    ads_set = set(ads_idx)
    sub_idx = [i for i in range(n) if i not in ads_set] if substrate_indices is None else [int(i) for i in substrate_indices if 0 <= int(i) < n and int(i) not in ads_set]
    symbols = list(atoms.get_chemical_symbols())
    topo = topo if isinstance(topo, dict) and "_bonds_raw" in topo else compute_topology(atoms)
    bonds_raw = topo.get("_bonds_raw") or []
    # 吸附物–表面接触模式
    contacts: list[tuple[str, str, float]] = []
    for b in bonds_raw:
        if (b["i"] in ads_set) != (b["j"] in ads_set):
            ai, si = (b["i"], b["j"]) if b["i"] in ads_set else (b["j"], b["i"])
            contacts.append((symbols[ai], symbols[si], round(float(b["distance"]), 3)))
    contacts.sort()
    # 全结构距离矩阵只计算一次（最小镜像）；用于最近基底距离与内部原子对距离
    pbc = bool(np.any(atoms.pbc)) and structure.has_valid_cell(atoms)
    try:
        dmat_all = np.asarray(atoms.get_all_distances(mic=pbc), dtype=float)
    except Exception:
        pos = np.asarray(atoms.positions, dtype=float)
        dmat_all = np.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=-1)
    # 每个吸附物原子的最近 3 个基底原子距离（按元素分组排序，消除原子编号差异）
    dist_mat = dmat_all[np.ix_(ads_idx, sub_idx)] if sub_idx else np.zeros((len(ads_idx), 0))
    nearest_by_atom: list[tuple[str, tuple[float, ...]]] = []
    for row_i, ai in enumerate(ads_idx):
        if dist_mat.shape[1]:
            ds = np.sort(dist_mat[row_i])[:3]
            nearest_by_atom.append((symbols[ai], tuple(round(float(x), 3) for x in ds)))
        else:
            nearest_by_atom.append((symbols[ai], ()))
    nearest_by_atom.sort()
    # 朝向：相对表面顶层平面的投影高度（按元素分组，消除编号与整体平移影响）
    heights: list[tuple[str, float]] = []
    try:
        from . import adsorb as _adsorb  # noqa: PLC0415

        if sub_idx and structure.has_valid_cell(atoms):
            sub_atoms = atoms[sub_idx]
            _a, _b, n_hat = _adsorb._inplane_basis(sub_atoms)
            sub_s = np.asarray(sub_atoms.positions, dtype=float) @ n_hat
            s_top = float(sub_s.max())
            for ai in ads_idx:
                heights.append((symbols[ai], round(float(np.asarray(atoms.positions[ai], dtype=float) @ n_hat - s_top), 3)))
    except Exception:
        pass
    heights.sort()
    internal_pair_d: list[float] = []
    for a in range(len(ads_idx)):
        for b in range(a + 1, len(ads_idx)):
            i, j = ads_idx[a], ads_idx[b]
            try:
                d = float(dmat_all[i, j])
            except Exception:
                d = float(np.linalg.norm(np.asarray(atoms.positions[i], dtype=float) - np.asarray(atoms.positions[j], dtype=float)))
            internal_pair_d.append(round(d, 3))
    internal_pair_d.sort()
    return {
        "n_ads": len(ads_idx),
        "ads_symbols": sorted(symbols[i] for i in ads_idx),
        "graph_hash": topo.get("graph_hash"),
        "contacts": contacts,
        "nearest_substrate_distances": nearest_by_atom,
        "ads_heights": heights,
        "internal_pair_distances": internal_pair_d,
        "bond_count": topo.get("bond_count"),
        "component_count": topo.get("components"),
    }


def configs_are_duplicates(a: dict[str, Any], b: dict[str, Any], tol: float = 0.25) -> bool:
    """基于拓扑哈希与局部几何特征判断两个吸附构型是否接近/重复。"""
    if not isinstance(a, dict) or not isinstance(b, dict):
        return False
    if a.get("n_ads") != b.get("n_ads") or a.get("ads_symbols") != b.get("ads_symbols"):
        return False
    if a.get("graph_hash") != b.get("graph_hash"):
        return False
    ca, cb = a.get("contacts") or [], b.get("contacts") or []
    if len(ca) != len(cb):
        return False
    if any(x[0] != y[0] or x[1] != y[1] for x, y in zip(ca, cb)):
        return False
    if any(abs(float(x[2]) - float(y[2])) > tol for x, y in zip(ca, cb)):
        return False
    na, nb = a.get("nearest_substrate_distances") or [], b.get("nearest_substrate_distances") or []
    if len(na) != len(nb):
        return False
    for (ea, da), (eb, db) in zip(na, nb):
        if ea != eb or len(da) != len(db):
            return False
        if any(abs(float(x) - float(y)) > tol for x, y in zip(da, db)):
            return False
    ha, hb = a.get("ads_heights") or [], b.get("ads_heights") or []
    if ha and hb:
        if len(ha) != len(hb):
            return False
        for (ea, va), (eb, vb) in zip(ha, hb):
            if ea != eb or abs(float(va) - float(vb)) > tol:
                return False
    ia, ib = a.get("internal_pair_distances") or [], b.get("internal_pair_distances") or []
    if len(ia) == len(ib) and any(abs(float(x) - float(y)) > 0.05 for x, y in zip(ia, ib)):
        return False
    return True


# --------------------------------------------------------------------------- #
# 多吸附物联合校验
# --------------------------------------------------------------------------- #
def validate_adsorbate_groups_topology(
    atoms: Atoms,
    groups: Sequence[Sequence[int]],
    *,
    species_list: Sequence[str | None] | None = None,
    atoms_text_list: Sequence[str | None] | None = None,
    fallback_species: str | None = None,
    fallback_atoms_text: str | None = None,
    topo: dict[str, Any] | None = None,
    surface_min_factor: float = SURFACE_CONTACT_MIN_FACTOR,
    internal_min_factor: float = WARN_OVERLAP_FACTOR,
    penetration_tolerance: float = 0.30,
) -> dict[str, Any]:
    """校验多个吸附物基团：各组分别做空间拓扑校验 + 检查吸附物之间的过近/成键冲突。"""
    n = len(atoms)
    clean_groups: list[list[int]] = []
    for g in groups:
        idxs = sorted({int(i) for i in g if 0 <= int(i) < n})
        if idxs:
            clean_groups.append(idxs)
    if not clean_groups:
        return {"ok": False, "errors": ["未指定吸附物原子序号"], "warnings": [], "groups": [], "metrics": {}}
    topo = topo if isinstance(topo, dict) and "_bonds_raw" in topo else compute_topology(atoms)
    union_ads = {i for g in clean_groups for i in g}
    substrate_indices = [i for i in range(n) if i not in union_ads]
    symbols = list(atoms.get_chemical_symbols())
    errors: list[str] = []
    warnings: list[str] = []
    group_results: list[dict[str, Any]] = []
    for gi, idxs in enumerate(clean_groups):
        sp = None
        if species_list is not None and gi < len(species_list):
            sp = species_list[gi]
        if not sp:
            sp = fallback_species
        txt = None
        if atoms_text_list is not None and gi < len(atoms_text_list):
            txt = atoms_text_list[gi]
        if not txt:
            txt = fallback_atoms_text
        res = validate_adsorbate_topology(
            atoms, idxs, species=sp, atoms_text=txt, substrate_indices=substrate_indices, topo=topo,
            surface_min_factor=surface_min_factor, internal_min_factor=internal_min_factor,
            penetration_tolerance=penetration_tolerance,
        )
        group_results.append(res)
        label = f"吸附物#{gi + 1}(#{idxs[0] + 1}–#{idxs[-1] + 1})"
        for e in res.get("errors") or []:
            errors.append(f"{label}：{e}")
        for w in res.get("warnings") or []:
            warnings.append(f"{label}：{w}")
    # 吸附物–吸附物之间的相互作用 / 碰撞
    group_of: dict[int, int] = {}
    for gi, idxs in enumerate(clean_groups):
        for i in idxs:
            group_of[i] = gi
    overlap_pairs: set[tuple[int, int]] = set()
    for b in topo.get("_bonds_raw") or []:
        i, j = b["i"], b["j"]
        gi, gj = group_of.get(i), group_of.get(j)
        if gi is None or gj is None or gi == gj:
            continue
        rsum = _radii(symbols[i]) + _radii(symbols[j])
        d = float(b["distance"])
        if d < WARN_OVERLAP_FACTOR * rsum:
            overlap_pairs.add((gi, gj))
            errors.append(
                f"不同吸附物原子过近/碰撞：吸附物#{gi + 1} #{i + 1}({symbols[i]}) – 吸附物#{gj + 1} #{j + 1}({symbols[j]}) = "
                f"{d:.3f} Å（共价半径和 {rsum:.3f} Å，< 0.75×半径和）"
            )
        else:
            warnings.append(
                f"不同吸附物之间存在较近接触/可能成键：吸附物#{gi + 1} #{i + 1}({symbols[i]}) – "
                f"吸附物#{gj + 1} #{j + 1}({symbols[j]}) = {d:.3f} Å（判键阈值内）"
            )
    inter_distances: list[dict[str, Any]] = []
    for gi in range(len(clean_groups)):
        for gj in range(gi + 1, len(clean_groups)):
            try:
                dmat = _pair_distances(atoms, clean_groups[gi], clean_groups[gj])
                if dmat.size == 0:
                    continue
                flat = int(np.argmin(dmat))
                li, lj = divmod(flat, dmat.shape[1])
                ai, aj = clean_groups[gi][li], clean_groups[gj][lj]
                dmin = float(dmat[li, lj])
                rsum = _radii(symbols[ai]) + _radii(symbols[aj])
                inter_distances.append({
                    "groups": [gi + 1, gj + 1],
                    "min_distance": round(dmin, 4),
                    "pair": [ai + 1, aj + 1],
                    "elements": [symbols[ai], symbols[aj]],
                    "radius_sum": round(rsum, 4),
                    "too_close": bool(dmin < WARN_OVERLAP_FACTOR * rsum),
                })
                # 若无成键边记录但已非常接近（例如 < 0.35 Å 被排除成键），补充碰撞错误
                if dmin < 0.6 and (gi, gj) not in overlap_pairs and (gj, gi) not in overlap_pairs:
                    errors.append(
                        f"不同吸附物间距过近：吸附物#{gi + 1} #{ai + 1}({symbols[ai]}) – 吸附物#{gj + 1} #{aj + 1}({symbols[aj]}) = {dmin:.3f} Å"
                    )
            except Exception:
                continue
    return {
        "ok": not errors,
        "errors": errors,
        "warnings": warnings,
        "groups": group_results,
        "metrics": {
            "n_adsorbates": len(clean_groups),
            "adsorbate_indices": [[i + 1 for i in g] for g in clean_groups],
            "inter_group_distances": inter_distances,
        },
    }


# --------------------------------------------------------------------------- #
# 对称性/空间位置敏感的精确重复判定
# --------------------------------------------------------------------------- #
def _symbol_matched_max_distance(
    frac_a: np.ndarray, symbols_a: Sequence[str],
    frac_b: np.ndarray, symbols_b: Sequence[str], cell: np.ndarray,
) -> float:
    """按元素分组用匈牙利算法匹配两组分数坐标，返回最大匹配距离（最小镜像）。"""
    if len(symbols_a) != len(symbols_b):
        return float("inf")
    if sorted(symbols_a) != sorted(symbols_b):
        return float("inf")
    max_d = 0.0
    for el in sorted(set(symbols_a)):
        ia = [i for i, s in enumerate(symbols_a) if s == el]
        ib = [j for j, s in enumerate(symbols_b) if s == el]
        if len(ia) != len(ib):
            return float("inf")
        diff = frac_a[ia][:, None, :] - frac_b[ib][None, :, :]
        diff -= np.round(diff)
        dists = np.linalg.norm(diff @ cell, axis=-1)
        rows, cols = linear_sum_assignment(dists)
        if rows.size:
            max_d = max(max_d, float(dists[rows, cols].max()))
    return max_d


def adsorbate_spatial_rmsd(
    atoms_a: Atoms, adsorbate_indices_a: Sequence[int],
    atoms_b: Atoms, adsorbate_indices_b: Sequence[int],
    *,
    sym_ops: Sequence[tuple[np.ndarray, np.ndarray]] | None = None,
    symprec: float = 0.05,
) -> float:
    """对称性允许的吸附物空间匹配最大距离（Å）。

    - 要求两结构原子数/晶胞一致、基底框架基本一致（允许同素异形原子顺序不同，通过元素匹配）；
    - 若提供基底对称操作 sym_ops（否则对基底 A 现算），把 A 的吸附物分数坐标按对称操作变换后
      与 B 的吸附物按元素做最小距离匹配（匈牙利算法 + 周期最小镜像）；
    - 返回所有对称操作中的最小“最大匹配距离”；框架/晶胞不一致时返回 inf。
    """
    n = len(atoms_a)
    if n != len(atoms_b) or n == 0:
        return float("inf")
    if not (structure.has_valid_cell(atoms_a) and structure.has_valid_cell(atoms_b)):
        return float("inf")
    cell = np.asarray(atoms_a.cell.array, dtype=float)
    cell_b = np.asarray(atoms_b.cell.array, dtype=float)
    if cell.shape != (3, 3) or cell_b.shape != (3, 3) or not np.allclose(cell, cell_b, atol=2e-3):
        return float("inf")
    try:
        inv_cell = np.linalg.inv(cell)
    except Exception:
        return float("inf")
    ads_a = sorted({int(i) for i in adsorbate_indices_a if 0 <= int(i) < n})
    ads_b = sorted({int(i) for i in adsorbate_indices_b if 0 <= int(i) < n})
    if not ads_a or len(ads_a) != len(ads_b):
        return float("inf")
    syms = list(atoms_a.get_chemical_symbols())
    syms_b = list(atoms_b.get_chemical_symbols())
    if sorted(syms[i] for i in ads_a) != sorted(syms_b[i] for i in ads_b):
        return float("inf")
    if sorted(syms) != sorted(syms_b):
        return float("inf")
    sub_a = [i for i in range(n) if i not in set(ads_a)]
    sub_b = [i for i in range(n) if i not in set(ads_b)]
    frac_a_all = np.asarray(atoms_a.positions, dtype=float) @ inv_cell
    cell_b_inv = np.linalg.inv(cell_b)
    frac_b_all = np.asarray(atoms_b.positions, dtype=float) @ cell_b_inv
    # 基底必须处于同一框架（直接匹配，不允许旋转/平移）；否则视为不同晶胞/框架构型
    sub_syms_a = [syms[i] for i in sub_a]
    sub_syms_b = [syms_b[i] for i in sub_b]
    if sorted(sub_syms_a) != sorted(sub_syms_b):
        return float("inf")
    sub_max = _symbol_matched_max_distance(frac_a_all[sub_a], sub_syms_a, frac_b_all[sub_b], sub_syms_b, cell)
    if not math.isfinite(sub_max) or sub_max > 0.15:
        return float("inf")
    frac_ads_a = frac_a_all[ads_a]
    frac_ads_b = frac_b_all[ads_b]
    syms_ads_a = [syms[i] for i in ads_a]
    syms_ads_b = [syms_b[i] for i in ads_b]
    if sym_ops is None:
        ops, _method = surface_symmetry_ops(atoms_a[sub_a], symprec=symprec)
    else:
        ops = list(sym_ops)
    if not ops:
        ops = [(np.eye(3), np.zeros(3))]
    best = float("inf")
    for R, t in ops:
        R = np.asarray(R, dtype=float)
        t = np.asarray(t, dtype=float).reshape(3)
        frac_t = frac_ads_a @ R.T + t[None, :]
        dmax = _symbol_matched_max_distance(frac_t, syms_ads_a, frac_ads_b, syms_ads_b, cell)
        if math.isfinite(dmax) and dmax < best:
            best = dmax
            if best <= 1e-4:
                break
    return best


def structures_are_duplicates(
    atoms_a: Atoms, adsorbate_indices_a: Sequence[int],
    atoms_b: Atoms, adsorbate_indices_b: Sequence[int],
    *,
    desc_a: dict[str, Any] | None = None,
    desc_b: dict[str, Any] | None = None,
    tol: float = 0.25,
    symprec: float = 0.05,
    sym_ops: Sequence[tuple[np.ndarray, np.ndarray]] | None = None,
) -> bool:
    """精确重复判定：先用拓扑/几何描述符快速筛选，再用对称性允许的空间匹配确认真实重复。

    - 描述符不一致 → 直接判定不重复；
    - 描述符一致时，用 `adsorbate_spatial_rmsd` 在基底对称操作下做元素匹配：
      * 对称等价构型或吸附物位置几乎一致（max 匹配距离 ≤ tol）→ 重复；
      * 距离分布相同但空间取向/位置明显不同（max 匹配距离 > tol）→ 不重复，避免误合并；
      * 若因晶胞/框架无法空间比较（返回 inf）→ 保守回退为描述符结论。
    """
    if desc_a is None:
        desc_a = adsorption_descriptor(atoms_a, adsorbate_indices_a)
    if desc_b is None:
        desc_b = adsorption_descriptor(atoms_b, adsorbate_indices_b)
    if not configs_are_duplicates(desc_a, desc_b, tol=tol):
        return False
    try:
        rmsd = adsorbate_spatial_rmsd(
            atoms_a, adsorbate_indices_a, atoms_b, adsorbate_indices_b, sym_ops=sym_ops, symprec=symprec,
        )
    except Exception:
        return True
    if not math.isfinite(rmsd):
        return True
    return bool(rmsd <= float(tol) + 1e-6)
