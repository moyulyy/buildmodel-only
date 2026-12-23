"""吸附构型枚举构建（吸附物构建智能体核心）：
考虑表面不等效位点（对称性/配位环境）与吸附物单/多位点吸附模式，遍历生成多样化吸附构型，
并用空间拓扑校验过滤不合理构型、用拓扑+局部几何描述符去除近似重复构型。

- 位点类型：ontop/top（顶位，1 个表面原子）、bridge（桥位，2 个）、hollow/fcc/hcp/hollow4（空位，3/4 个）；
- 不等效位点：基于 spglib 识别 slab 对称操作，把位点按对称轨道分组（每类保留靠近晶胞中心的代表），
  并结合局部配位环境（顶层原子元素/距离、第二/第三层近邻）给出环境签名；对称性缺失时回退到环境签名分组；
- 单一位点吸附（single）：吸附物锚定原子放在不等效位点的代表位置（top/bridge/hollow 分别对应与 1/2/3/4 个表面原子成键）；
- 多位点吸附（multi / bidentate）：选择吸附物内两个锚定原子对（默认重原子对，按元素对+距离去重），
  选择一对（对称不等效的）表面位点（可以是 ontop/bridge/hollow 任意组合），
  刚体对齐使两锚定原子分别位于两个位点上方并保持分子内部键长键角不变；可绕锚定轴按多个 roll 角采样取向；
- 所有候选经过吸附约束（a/b、真空、镜像距离）、空间拓扑合理性校验（模板内部成键/键长/键角、重叠/过短键、
  吸附物–表面成键接触、是否穿入基底等），再基于拓扑哈希+局部几何描述符去重（可选按多样性分组截断 max_models）。
"""
from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np
from ase import Atoms

from . import adsorb, molecules, topology
from .io import fixed_mask, full_formula, set_fixed_mask
from .ops import normalize_atoms
from .structure import layer_groups


# --------------------------------------------------------------------------- #
# 对称性 / 不等效位点
# --------------------------------------------------------------------------- #
def _get_symmetry_ops(atoms: Atoms, symprec: float = 0.05) -> tuple[list[tuple[np.ndarray, np.ndarray]], str]:
    """返回 slab 的 spglib 对称操作列表 [(R(3,3), t(3)), ...]；失败时返回恒等操作。"""
    return topology.surface_symmetry_ops(atoms, symprec=symprec)


def _site_full_frac(atoms: Atoms, site: dict[str, Any]) -> np.ndarray:
    cell = np.asarray(atoms.cell.array, dtype=float)
    try:
        return np.asarray(site["position"], dtype=float) @ np.linalg.inv(cell)
    except Exception:
        fx, fy = site.get("frac", [0.0, 0.0])[:2]
        return np.array([float(fx), float(fy), 0.0], dtype=float)


def _frac_periodic_distance(fa: np.ndarray, fb: np.ndarray, cell: np.ndarray) -> float:
    df = np.asarray(fb, dtype=float) - np.asarray(fa, dtype=float)
    df = df - np.round(df)
    return float(np.linalg.norm(df @ cell))


def _site_env_signature(
    atoms: Atoms, site: dict[str, Any], groups: list[list[int]], top_s: float, n_hat: np.ndarray,
    a_vec: np.ndarray, b_vec: np.ndarray,
) -> dict[str, Any]:
    """局部配位环境签名：配位顶层原子元素/距离、第二/第三层近邻元素与水平/垂直距离。"""
    symbols = list(atoms.get_chemical_symbols())
    top_idx = groups[-1] if groups else []
    second_idx = groups[-2] if len(groups) >= 2 else []
    third_idx = groups[-3] if len(groups) >= 3 else []
    frac_all = np.asarray(atoms.get_scaled_positions(wrap=True), dtype=float)
    f2 = np.asarray(site.get("frac", [0.0, 0.0])[:2], dtype=float)
    top_frac = frac_all[top_idx][:, :2] if top_idx else np.zeros((0, 2))
    top_d = np.asarray(adsorb._pbc_dist2(f2, top_frac, a_vec, b_vec)[0], dtype=float) if len(top_frac) else np.zeros(0)
    coord_idx = list(site.get("top_atoms") or [])
    coord_symbols = sorted(symbols[i] for i in coord_idx if 0 <= int(i) < len(symbols))
    # 顶层最近邻距离列表
    top_ds = sorted(round(float(x), 2) for x in top_d[: min(6, len(top_d))])

    def _layer_near(layer_idx: list[int]) -> list[dict[str, Any]]:
        if not layer_idx:
            return []
        lf = frac_all[layer_idx][:, :2]
        dh = np.asarray(adsorb._pbc_dist2(f2, lf, a_vec, b_vec)[0], dtype=float)
        order = np.argsort(dh)[: min(3, len(dh))]
        out = []
        for k in order:
            ai = layer_idx[int(k)]
            s_atom = float(np.asarray(atoms.positions[ai], dtype=float) @ n_hat)
            out.append({"element": symbols[ai], "horizontal_distance": round(float(dh[k]), 2), "depth": round(top_s - s_atom, 2)})
        return out

    second = _layer_near(second_idx)
    third = _layer_near(third_idx)
    coord_el_tuple = tuple(coord_symbols)
    sig_key = (
        str(site.get("type")), str(site.get("label")), coord_el_tuple,
        tuple(top_ds[:4]),
        tuple((x["element"], x["horizontal_distance"]) for x in second[:2]),
        tuple((x["element"], x["horizontal_distance"]) for x in third[:2]),
    )
    return {
        "coordinated_top_elements": list(coord_el_tuple),
        "top_nearest_distances": top_ds[:4],
        "second_layer_nearest": second[:2],
        "third_layer_nearest": third[:2],
        "signature_key": sig_key,
        "summary": (
            f"顶层配位 {len(coord_symbols)} 原子[{','.join(coord_symbols)}]；"
            f"顶层距离 {top_ds[:3]}；"
            + (f"第二层最近 {second[0]['element']}@{second[0]['horizontal_distance']}Å(depth {second[0]['depth']}Å)" if second else "无第二层")
            + (f"；第三层最近 {third[0]['element']}@{third[0]['horizontal_distance']}Å(depth {third[0]['depth']}Å)" if third else "")
        ),
    }


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def _normalize_site_type_filters(site_types: Any) -> list[str]:
    if site_types is None or site_types == "":
        return []
    if isinstance(site_types, str):
        raw = [x.strip().lower() for x in site_types.replace(";", ",").replace("，", ",").split(",") if x.strip()]
    elif isinstance(site_types, (list, tuple, set)):
        raw = [str(x).strip().lower() for x in site_types if str(x).strip()]
    else:
        raw = [str(site_types).strip().lower()]
    aliases = {"top": "ontop", "顶位": "ontop", "ontop": "ontop", "bridge": "bridge", "桥位": "bridge", "桥": "bridge",
               "hollow": "hollow", "空位": "hollow", "三重空位": "hollow", "hollow3": "hollow",
               "fcc": "fcc", "hcp": "hcp", "hollow4": "hollow4", "四重空位": "hollow4", "四面空位": "hollow4", "all": "all", "any": "all"}
    out = []
    for item in raw:
        val = aliases.get(item, item)
        if val not in out:
            out.append(val)
    if "all" in out:
        return []
    return out


def site_matches_filters(site: dict[str, Any], filters: Sequence[str]) -> bool:
    if not filters:
        return True
    st = str(site.get("type") or "").lower()
    label = str(site.get("label") or "").lower()
    for f in filters:
        if f == "hollow" and st == "hollow":
            return True
        if f in ("fcc", "hcp", "hollow4") and label == f:
            return True
        if f == st or f == label:
            return True
    return False


def find_inequivalent_sites(
    atoms: Atoms, *, tol: float = 0.35, symprec: float = 0.05, sites: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """识别表面位点并按对称性/配位环境划分为不等效位点类。"""
    if sites is None:
        sites = adsorb.find_adsorption_sites(atoms, tol=tol)
    sites = [dict(s) for s in sites]
    for i, s in enumerate(sites):
        s["site_index"] = i + 1
    n_sites = len(sites)
    if n_sites == 0:
        return {"sites": [], "total_sites": 0, "inequivalent": [], "classes": [], "symmetry_operations": 0,
                "method": "none", "counts": {}, "counts_by_type": {}, "environment_groups": 0,
                "_site_maps": [], "symprec": symprec}

    cell = np.asarray(atoms.cell.array, dtype=float)
    a_vec, b_vec, n_hat = adsorb._inplane_basis(atoms)
    groups = layer_groups(atoms, tol=tol, axis="c")
    top_s = float((np.asarray(atoms.positions, dtype=float) @ n_hat)[groups[-1]].mean()) if groups else 0.0
    site_fracs = [_site_full_frac(atoms, s) for s in sites]
    envs = [_site_env_signature(atoms, s, groups, top_s, n_hat, a_vec, b_vec) for s in sites]
    ops, method = _get_symmetry_ops(atoms, symprec=symprec)

    # 对每个对称操作求 site → site 映射（同类型/标签、周期距离 < tol；按类型/标签分组向量化）
    site_maps: list[list[int]] = []
    match_tol = max(0.25, float(tol))
    groups_idx: dict[tuple[str, str], list[int]] = {}
    for i, s in enumerate(sites):
        groups_idx.setdefault((str(s.get("type")), str(s.get("label"))), []).append(i)
    frac_arr = np.asarray(site_fracs, dtype=float)
    for R, t in ops:
        transformed = (frac_arr @ R.T) + t[None, :]
        mapping = [-1] * n_sites
        for _key, idxs in groups_idx.items():
            if not idxs:
                continue
            transformed_g = transformed[idxs]
            target_g = frac_arr[idxs]
            diff = transformed_g[:, None, :] - target_g[None, :, :]
            diff -= np.round(diff)
            dists = np.linalg.norm(diff @ cell, axis=-1)
            best_local = np.argmin(dists, axis=1)
            best_dist = dists[np.arange(len(idxs)), best_local]
            for k, i in enumerate(idxs):
                if float(best_dist[k]) <= match_tol:
                    mapping[i] = idxs[int(best_local[k])]
        site_maps.append(mapping)

    # 并查集按对称操作合并轨道；若 spglib 退化（仅恒等操作），再用配位环境签名兜底分组
    uf = _UnionFind(n_sites)
    for mapping in site_maps:
        for i, j in enumerate(mapping):
            if j >= 0:
                uf.union(i, j)
    env_groups_used = 0
    if method != "spglib":
        buckets: dict[Any, int] = {}
        for i in range(n_sites):
            key = envs[i]["signature_key"]
            if key in buckets:
                uf.union(buckets[key], i)
            else:
                buckets[key] = i
        env_groups_used = len(buckets)
    roots: dict[int, list[int]] = {}
    for i in range(n_sites):
        roots.setdefault(uf.find(i), []).append(i)

    # 类别排序：ontop → bridge → hollow；同类按靠近晶胞中心优先；原 sites 顺序本身已按优先级排序
    order_type = {"ontop": 0, "bridge": 1, "hollow": 2}
    class_list: list[dict[str, Any]] = []
    for members in roots.values():
        members_sorted = sorted(members)
        rep = members_sorted[0]
        rep_site = sites[rep]
        class_list.append({
            "members": members_sorted, "rep": rep, "type": rep_site["type"], "label": rep_site["label"],
            "members_key": (order_type.get(rep_site["type"], 3), rep),
        })
    class_list.sort(key=lambda c: c["members_key"])
    classes_out: list[dict[str, Any]] = []
    for cid, cl in enumerate(class_list, start=1):
        rep = cl["rep"]
        rep_site = dict(sites[rep])
        env = envs[rep]
        multiplicity = len(cl["members"])
        for m in cl["members"]:
            s = sites[m]
            s["class_id"] = cid
            s["class_label"] = f"C{cid}"
            s["multiplicity"] = multiplicity
            s["is_representative"] = (m == rep)
            s["environment"] = envs[m]
        rep_site["class_id"] = cid
        rep_site["class_label"] = f"C{cid}"
        rep_site["multiplicity"] = multiplicity
        rep_site["is_representative"] = True
        rep_site["environment"] = env
        # 代表性站点保留 0-based top_atoms；同时给出 1-based 便于展示
        rep_site["top_atoms_1based"] = [int(i) + 1 for i in rep_site.get("top_atoms") or []]
        rep_site["equivalent_site_indices"] = [int(sites[m].get("site_index", m + 1)) for m in cl["members"]]
        classes_out.append(rep_site)

    counts: dict[str, int] = {}
    counts_type: dict[str, int] = {}
    for s in sites:
        counts[str(s.get("label"))] = counts.get(str(s.get("label")), 0) + 1
        counts_type[str(s.get("type"))] = counts_type.get(str(s.get("type")), 0) + 1
    # 等价类按类型/标签统计
    class_counts: dict[str, int] = {}
    for c in classes_out:
        key = f"{c['type']}/{c['label']}"
        class_counts[key] = class_counts.get(key, 0) + 1
    return {
        "sites": sites,
        "total_sites": len(sites),
        "inequivalent": classes_out,
        "classes": classes_out,
        "symmetry_operations": len(ops),
        "method": method if method == "spglib" else "environment-signature-fallback",
        "symprec": float(symprec),
        "counts": counts,
        "counts_by_type": counts_type,
        "class_counts": class_counts,
        "environment_groups": env_groups_used,
        "_site_maps": site_maps,
        "_symmetry_ops": ops,
    }


def _site_pair_orbit_key(site_maps: list[list[int]], i: int, j: int) -> tuple[int, int]:
    best: tuple[int, int] | None = None
    for mapping in site_maps:
        if i >= len(mapping) or j >= len(mapping):
            continue
        mi, mj = mapping[i], mapping[j]
        if mi < 0 or mj < 0:
            continue
        key = (mi, mj) if mi <= mj else (mj, mi)
        if best is None or key < best:
            best = key
    if best is not None:
        return best
    return (i, j) if i <= j else (j, i)


# --------------------------------------------------------------------------- #
# 吸附物结合模式选择
# --------------------------------------------------------------------------- #
def _atom_environment_key(mol: Atoms, idx: int) -> tuple:
    """孤立分子内原子的局部环境签名（元素、邻居元素、内部键长），用于合并等价锚定原子。"""
    symbols = list(mol.get_chemical_symbols())
    n = len(mol)
    if n <= 1:
        return (symbols[int(idx)], (), ())
    try:
        dmat = np.asarray(mol.get_all_distances(mic=False), dtype=float)
    except Exception:
        pos = np.asarray(mol.positions, dtype=float)
        dmat = np.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=-1)
    neigh: list[tuple[str, float]] = []
    s_i = symbols[int(idx)]
    for j in range(n):
        if j == int(idx):
            continue
        d = float(dmat[int(idx), j])
        if 0.35 < d <= topology.bond_threshold(s_i, symbols[j]):
            neigh.append((symbols[j], d))
    neigh.sort()
    return (
        s_i,
        tuple(x[0] for x in neigh),
        tuple(round(x[1], 1) for x in neigh),
    )


def _dedupe_anchors_by_env(mol: Atoms, indices: Sequence[int]) -> list[int]:
    out: list[int] = []
    seen: set[tuple] = set()
    for idx in indices:
        key = _atom_environment_key(mol, int(idx))
        if key in seen:
            continue
        seen.add(key)
        out.append(int(idx))
    return out


def _parse_anchor_elements(mol: Atoms, anchor_elements: Any, canonical: int) -> list[int]:
    if anchor_elements is None or anchor_elements == "":
        return [int(canonical)]
    text = str(anchor_elements).strip().lower() if isinstance(anchor_elements, str) else ""
    if text in ("auto", "all", "any", "*", "全部", "所有"):
        symbols = list(mol.get_chemical_symbols())
        heavy = [i for i, s in enumerate(symbols) if s != "H"]
        pool = heavy if heavy else list(range(len(mol)))
        ordered = [int(canonical)] + [i for i in pool if int(i) != int(canonical)]
        # 保证 canonical 在首位，其余按环境去重
        return [int(canonical)] + [i for i in _dedupe_anchors_by_env(mol, ordered) if i != int(canonical)]
    symbols = list(mol.get_chemical_symbols())
    if isinstance(anchor_elements, str):
        raw = [x.strip() for x in anchor_elements.replace(";", ",").replace("，", ",").split(",") if x.strip()]
    elif isinstance(anchor_elements, (list, tuple, set)):
        raw = [str(x).strip() for x in anchor_elements if str(x).strip()]
    else:
        raw = [str(anchor_elements).strip()]
    out: list[int] = []
    for item in raw:
        if item.isdigit():
            idx = int(item) - 1
            if 0 <= idx < len(mol) and idx not in out:
                out.append(idx)
            continue
        el = item[0].upper() + item[1:].lower() if len(item) > 1 else item.upper()
        matches = [i for i, s in enumerate(symbols) if s == el]
        if not matches:
            raise ValueError(f"吸附物 {full_formula(symbols)} 中不存在锚定元素 {item}")
        for idx in matches:
            if idx not in out:
                out.append(idx)
    out = _dedupe_anchors_by_env(mol, out) if out else []
    return out or [int(canonical)]


def _select_single_anchors(mol: Atoms, anchor_elements: Any, canonical: int) -> list[int]:
    """单位点吸附的候选锚定原子：默认遍历吸附物中全部非等价重原子环境（含默认锚定原子）。

    显式指定 anchor_elements（元素/1-based 序号列表）时只使用指定原子；'all'/'auto' 等同默认。
    """
    if anchor_elements is None or anchor_elements == "":
        return _parse_anchor_elements(mol, "all", canonical)
    return _parse_anchor_elements(mol, anchor_elements, canonical)


def _select_multi_anchor_pairs(mol: Atoms, multi_pairs: Any = None) -> list[dict[str, Any]]:
    """选择多位点吸附时吸附物内的两个锚定原子对（默认重原子对，按（元素对,距离,环境）去重）。"""
    symbols = list(mol.get_chemical_symbols())
    positions = np.asarray(mol.positions, dtype=float)
    n = len(mol)
    if n < 2:
        return []
    pairs: list[tuple[int, int]] = []
    if multi_pairs:
        raw = multi_pairs
        if isinstance(raw, str):
            raw = [x for x in raw.replace(";", ",").split(",") if x.strip()]
        for item in raw:
            if isinstance(item, str) and "-" in item:
                parts = [int(x) for x in item.replace(":", "-").split("-") if x.strip()]
            else:
                parts = [int(x) for x in item] if isinstance(item, (list, tuple)) else [int(item)]
            if len(parts) != 2:
                raise ValueError(f"无法解析多位点锚定原子对：{item!r}（示例：[[1,2]] 或 '1-2'，模板内 1-based 序号）")
            a, b = parts[0] - 1, parts[1] - 1
            if not (0 <= a < n and 0 <= b < n) or a == b:
                raise ValueError(f"多位点锚定原子对超出吸附物原子范围或相同：{item!r}（吸附物共 {n} 原子，1-based）")
            key = (a, b) if a <= b else (b, a)
            if key not in pairs:
                pairs.append(key)
        return [{"a": a, "b": b, "distance": float(np.linalg.norm(positions[a] - positions[b])),
                 "elements": [symbols[a], symbols[b]]} for a, b in pairs]

    heavy = [i for i, s in enumerate(symbols) if s != "H"]
    pool = heavy if len(heavy) >= 2 else list(range(n))
    if len(pool) < 2:
        return []
    seen: set[tuple] = set()
    for ai in range(len(pool)):
        for bi in range(ai + 1, len(pool)):
            a, b = pool[ai], pool[bi]
            d = float(np.linalg.norm(positions[a] - positions[b]))
            if not (0.7 <= d <= 3.4):
                continue
            el_key = tuple(sorted((symbols[a], symbols[b])))
            env_key = tuple(sorted((_atom_environment_key(mol, a), _atom_environment_key(mol, b))))
            key = (el_key, round(d, 1), env_key)
            if key not in seen:
                seen.add(key)
                pairs.append((a, b) if a <= b else (b, a))
            if len(pairs) >= 10:
                break
        if len(pairs) >= 10:
            break
    return [{"a": a, "b": b, "distance": float(np.linalg.norm(positions[a] - positions[b])),
             "elements": [symbols[a], symbols[b]]} for a, b in pairs]


# --------------------------------------------------------------------------- #
# 多位点刚体放置
# --------------------------------------------------------------------------- #
def _rotation_between_frames(a1: np.ndarray, a2: np.ndarray, b1: np.ndarray, b2: np.ndarray) -> np.ndarray:
    """构造把右手正交基 (a1,a2,a1×a2) 映射到 (b1,b2,b1×b2) 的旋转矩阵。"""
    a1 = a1 / max(float(np.linalg.norm(a1)), 1e-12)
    a2 = a2 - float(a2 @ a1) * a1
    a2n = float(np.linalg.norm(a2))
    if a2n < 1e-8:
        # 退化：任取与 a1 正交方向
        trial = np.array([1.0, 0.0, 0.0]) if abs(a1[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        a2 = trial - float(trial @ a1) * a1
        a2n = float(np.linalg.norm(a2))
    a2 = a2 / max(a2n, 1e-12)
    a3 = np.cross(a1, a2)
    b1 = b1 / max(float(np.linalg.norm(b1)), 1e-12)
    b2 = b2 - float(b2 @ b1) * b1
    b2n = float(np.linalg.norm(b2))
    if b2n < 1e-8:
        trial = np.array([1.0, 0.0, 0.0]) if abs(b1[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        b2 = trial - float(trial @ b1) * b1
        b2n = float(np.linalg.norm(b2))
    b2 = b2 / max(b2n, 1e-12)
    b3 = np.cross(b1, b2)
    U = np.column_stack([a1, a2, a3])
    V = np.column_stack([b1, b2, b3])
    return V @ U.T


def _place_multidentate(
    substrate: Atoms, mol: Atoms, a1: int, a2: int,
    site1: dict[str, Any], site2: dict[str, Any], *,
    height: float, roll_deg: float = 0.0, max_tilt: float = 1.2,
) -> tuple[Atoms, dict[str, Any]]:
    """把分子两锚定原子 (a1,a2) 刚体对齐到两个表面位点上方，保持分子内部几何不变。"""
    a_vec, b_vec, n_hat = adsorb._inplane_basis(substrate)
    f1 = np.asarray(site1["frac"][:2], dtype=float)
    f2 = np.asarray(site2["frac"][:2], dtype=float)
    df = f2 - f1
    df = df - np.round(df)
    l_vec = df[0] * a_vec + df[1] * b_vec
    d_s = float(np.linalg.norm(l_vec))
    if d_s < 0.35:
        raise ValueError("两个吸附位点在表面重合，无法进行多位点吸附")
    P1 = np.asarray(site1["position"], dtype=float)
    P2 = P1 + l_vec
    pos_mol = np.asarray(mol.positions, dtype=float)
    pm = 0.5 * (pos_mol[a1] + pos_mol[a2])
    rel = pos_mol - pm
    v_mol = pos_mol[a2] - pos_mol[a1]
    d_mol = float(np.linalg.norm(v_mol))
    if d_mol < 0.4:
        raise ValueError("吸附物两锚定原子重合")
    if d_s > d_mol + 0.12:
        raise ValueError(f"锚定原子间距 {d_mol:.3f} Å 小于两个表面位点间距 {d_s:.3f} Å，无法无畸变多位点吸附")
    dz_sq = d_mol * d_mol - d_s * d_s
    dz = float(math.sqrt(max(0.0, dz_sq)))
    if dz > max_tilt:
        raise ValueError(f"两锚定原子需垂直错位 {dz:.2f} Å 才能匹配位点间距（>{max_tilt} Å），构型过于拉伸")
    # 两个锚定原子目标位置：位于位点正上方（沿表面法向），较低锚定原子高度 = height，
    # 较高锚定原子高度 = height + dz，避免任一位点吸附原子低于指定高度造成过短接触。
    T1 = P1 + float(height) * n_hat
    T2 = P2 + (float(height) + dz) * n_hat
    Tm = 0.5 * (T1 + T2)
    v_t = (T2 - T1) / max(float(np.linalg.norm(T2 - T1)), 1e-12)
    # 分子参考方向：质心相对两锚定中点方向（垂直于分子锚定轴的分量）
    c_vec = rel.mean(axis=0)
    a_ref = c_vec - float(c_vec @ (v_mol / d_mol)) * (v_mol / d_mol)
    if float(np.linalg.norm(a_ref)) < 0.05:
        # 线性/对称分子：取离轴最远的原子相对方向
        best_i = max(range(len(mol)), key=lambda i: float(np.linalg.norm(rel[i] - float(rel[i] @ (v_mol / d_mol)) * (v_mol / d_mol))))
        a_ref = rel[best_i] - float(rel[best_i] @ (v_mol / d_mol)) * (v_mol / d_mol)
    # 目标参考方向：表面法向在垂直于锚定轴平面上的投影；退化时用面内晶格方向
    b_ref = n_hat - float(n_hat @ v_t) * v_t
    if float(np.linalg.norm(b_ref)) < 0.08:
        b_ref = a_vec - float(a_vec @ v_t) * v_t
        if float(np.linalg.norm(b_ref)) < 0.08:
            b_ref = b_vec - float(b_vec @ v_t) * v_t
    # 绕锚定轴 roll：先旋转分子参考基（在垂直于 v_mol 的平面内旋转）
    u1 = v_mol / d_mol
    au2 = a_ref / max(float(np.linalg.norm(a_ref)), 1e-12)
    au3 = np.cross(u1, au2)
    phi = math.radians(float(roll_deg))
    au2_rot = math.cos(phi) * au2 + math.sin(phi) * au3
    au3_rot = -math.sin(phi) * au2 + math.cos(phi) * au3
    R = _rotation_between_frames(u1, au2_rot, v_t, b_ref)
    new_pos = rel @ R.T + Tm
    symbols = list(substrate.get_chemical_symbols()) + list(mol.get_chemical_symbols())
    positions = np.vstack([np.asarray(substrate.positions, dtype=float), new_pos])
    out = Atoms(symbols=symbols, positions=positions, cell=np.asarray(substrate.cell.array, dtype=float), pbc=substrate.pbc)
    out.info = dict(substrate.info)
    mask = np.concatenate([fixed_mask(substrate), np.zeros(len(mol), dtype=bool)])
    set_fixed_mask(out, mask)
    normalized, inverse = normalize_atoms(out)
    added_indices = sorted(int(inverse[len(substrate) + i]) for i in range(len(mol)))
    mol_to_structure = [int(inverse[len(substrate) + i]) for i in range(len(mol))]
    meta = {
        "anchor_targets": [[float(x) for x in T1], [float(x) for x in T2]],
        "site_distance": round(d_s, 4), "anchor_distance": round(d_mol, 4),
        "vertical_offset": round(dz, 4), "height": float(height), "roll_deg": float(roll_deg),
        "anchor_heights": [float(height), float(height + dz)],
        "added_indices": added_indices,
        "mol_to_structure_indices": mol_to_structure,
    }
    return normalized, meta


# --------------------------------------------------------------------------- #
# 主枚举函数
# --------------------------------------------------------------------------- #
def _height_attempts(height: float, *, step: float = 0.25, max_drop: float = 1.25, min_height: float = 0.9) -> list[float]:
    """锚定高度尝试序列：优先用户给定 height，若无法形成合理锚定接触则逐步降低（不低于 0.9 Å）。"""
    h = float(height)
    out = [h]
    k = 1
    while step * k <= max_drop + 1e-9:
        value = round(h - step * k, 3)
        if value < min_height - 1e-9:
            break
        if all(abs(value - x) > 1e-6 for x in out):
            out.append(value)
        k += 1
    return out


def _surface_contact_ads_atoms(tmetrics: dict[str, Any]) -> set[int]:
    out: set[int] = set()
    for c in tmetrics.get("surface_contacts") or []:
        try:
            out.add(int(c.get("ads_index")) - 1)
        except Exception:
            continue
    return out


def _only_no_contact_errors(errors: Sequence[str]) -> bool:
    items = [str(e) for e in (errors or []) if str(e).strip()]
    return bool(items) and all("未检测到成键接触" in e for e in items)


def _parse_azimuth_angles(mol: Atoms, raw: Any) -> list[float]:
    """解析单位点吸附绕表面法向的方位角采样。默认 auto：非平面/多原子分子采样 0/90/180/270°。"""
    if raw is not None and str(raw).strip().lower() not in ("", "auto", "all"):
        if isinstance(raw, str):
            try:
                vals = [float(x) for x in raw.replace(";", ",").split(",") if str(x).strip()]
            except Exception:
                vals = [0.0]
        elif isinstance(raw, (list, tuple)):
            try:
                vals = [float(x) for x in raw]
            except Exception:
                vals = [0.0]
        else:
            try:
                vals = [float(raw)]
            except Exception:
                vals = [0.0]
        out: list[float] = []
        for v in vals:
            v2 = round(float(v) % 360.0, 4)
            if all(abs(v2 - x) > 1e-6 for x in out):
                out.append(v2)
        return out or [0.0]
    # auto：双原子/线性分子绕吸附轴的旋转不改变构型；多原子非线形分子采样 4 个方位角
    if len(mol) < 3:
        return [0.0]
    try:
        pos = np.asarray(mol.positions, dtype=float)
        rel = pos - pos.mean(axis=0)
        sv = np.linalg.svd(rel, compute_uv=False)
        nonlinear = len(sv) >= 2 and float(sv[1]) > 0.25
    except Exception:
        nonlinear = True
    return [0.0, 90.0, 180.0, 270.0] if nonlinear else [0.0]


def _rotate_adsorbate_about_normal(
    atoms: Atoms, ads_indices: Sequence[int], anchor_index: int, normal: np.ndarray, angle_deg: float,
) -> Atoms:
    """绕通过锚定原子、沿表面法向的轴旋转吸附物（保持基底与固定原子标记不变）。"""
    out = atoms.copy()
    if abs(float(angle_deg)) < 1e-9 or not ads_indices:
        return out
    n = np.asarray(normal, dtype=float)
    n_norm = float(np.linalg.norm(n))
    if n_norm < 1e-12:
        return out
    n = n / n_norm
    origin = np.asarray(out.positions[int(anchor_index)], dtype=float).copy()
    theta = math.radians(float(angle_deg))
    cos_t, sin_t = math.cos(theta), math.sin(theta)
    positions = np.asarray(out.positions, dtype=float).copy()
    for idx in ads_indices:
        v = positions[int(idx)] - origin
        v_rot = v * cos_t + np.cross(n, v) * sin_t + n * float(v @ n) * (1.0 - cos_t)
        positions[int(idx)] = origin + v_rot
    out.set_positions(positions)
    return out


def _chemistry_score(
    mol_symbols: Sequence[str], canonical_anchor: int, mode: str,
    anchor_atoms_1based: Sequence[int], anchor_elements: Sequence[str],
    height: float, tmetrics: dict[str, Any], warnings_count: int,
) -> tuple[float, str, list[str]]:
    """化学合理性优先级评分（仅用于候选排序/标注，不丢弃扩展构型）。"""
    score = 0.0
    notes: list[str] = []
    anchor_idx0 = [int(a) - 1 for a in anchor_atoms_1based if int(a) >= 1]
    if int(canonical_anchor) in anchor_idx0:
        score += 3.0
        notes.append("包含默认锚定原子")
    molecule_heavy = sum(1 for s in mol_symbols if s != "H")
    h_anchors = sum(1 for s in anchor_elements if s == "H")
    if h_anchors and molecule_heavy > h_anchors:
        score -= 2.5 * h_anchors
        notes.append("使用 H 作为锚定原子（对多原子分子通常非优先）")
    if mode == "multi":
        score += 0.5
        n_contacts = int(tmetrics.get("surface_contact_count") or 0)
        if n_contacts >= 2:
            score += 1.0
            notes.append("多位点双锚定接触")
        if anchor_elements and len(set(anchor_elements)) == 1 and anchor_elements[0] == "H":
            score -= 1.5
    else:
        n_contacts = int(tmetrics.get("surface_contact_count") or 0)
        if n_contacts >= 1:
            score += 1.0
    low = tmetrics.get("lowest_adsorbate_height_above_top")
    if low is not None:
        low_f = float(low)
        if 0.9 <= low_f <= 3.0:
            score += 0.5
        if low_f < 0.8:
            score -= 0.8
            notes.append("吸附物最低原子偏低")
    if 1.0 <= float(height) <= 2.8:
        score += 0.5
    if warnings_count:
        score -= min(2.0, 0.5 * warnings_count)
        notes.append(f"拓扑提示 {warnings_count} 项")
    priority = "recommended" if score >= 4.0 and warnings_count == 0 else "extended"
    return round(score, 2), priority, notes


def _candidate_summary(c: dict[str, Any]) -> dict[str, Any]:
    """供工具返回/保存摘要（不含 Atoms 与 descriptor 大对象中的冗余数组）。"""
    keys = (
        "id", "mode", "site_types", "site_labels", "site_class_ids", "site_fracs",
        "anchor_atoms", "anchor_elements", "anchor_structure_indices", "roll_deg", "azimuth_deg", "height", "vertical_offset",
        "chemistry_score", "priority", "score_notes",
        "anchor_heights", "site_distance", "n_surface_bonds", "surface_bonded_atoms",
        "min_adsorbate_surface_distance", "lowest_adsorbate_height_above_top",
        "constraints_ok", "topology_ok", "topology_errors", "topology_warnings",
        "topology_graph_hash", "file", "relative_file", "opened_doc",
    )
    out = {k: c.get(k) for k in keys if c.get(k) is not None}
    if isinstance(out.get("topology_errors"), list):
        out["topology_errors"] = out["topology_errors"][:5]
    if isinstance(out.get("topology_warnings"), list):
        out["topology_warnings"] = out["topology_warnings"][:5]
    return out


def enumerate_adsorption_configurations(
    substrate_atoms: Atoms,
    species: str | None = None,
    atoms_text: str | None = None,
    *,
    site_types: Any = None,
    modes: Any = None,
    height: float = 2.0,
    max_models: int = 24,
    anchor_elements: Any = None,
    multi_pairs: Any = None,
    roll_angles: Any = None,
    azimuth_angles: Any = None,
    dedupe_tolerance: float = 0.25,
    symprec: float = 0.05,
    tol: float = 0.35,
    max_tilt: float = 1.2,
    max_pairs_per_anchor: int = 12,
    max_pairs_per_label_combo: int = 3,
    max_candidates: int = 500,
    validate_constraints: bool = True,
    keep_structures: bool = True,
    **_: Any,
) -> dict[str, Any]:
    """遍历不等效位点 × 单/多位点吸附模式，生成并校验、去重吸附构型。"""
    if len(substrate_atoms) == 0:
        raise ValueError("基底结构为空")
    height = float(height)
    if not (height > 0.3):
        raise ValueError("吸附高度 height 必须大于 0.3 Å")
    max_models = max(1, min(100, int(max_models)))
    max_candidates = max(10, min(2000, int(max_candidates)))
    dedupe_tolerance = max(0.05, min(1.0, float(dedupe_tolerance)))
    if validate_constraints:
        checks = adsorb.surface_adsorption_checks(substrate_atoms)
        if not checks.get("ok"):
            raise ValueError(adsorb.format_adsorption_errors(checks))
    mol, name = molecules.raw_molecule(species, atoms_text)
    if len(mol) == 0:
        raise ValueError("吸附物为空")
    mol_symbols = list(mol.get_chemical_symbols())
    canonical_anchor = molecules.anchor_index(mol, name, None)
    single_anchors = _select_single_anchors(mol, anchor_elements, canonical_anchor)
    anchor_pair_defs = _select_multi_anchor_pairs(mol, multi_pairs)
    if modes is None or modes == "":
        mode_list = ["single", "multi"]
    elif isinstance(modes, str):
        mode_list = [x.strip().lower() for x in modes.replace(";", ",").split(",") if x.strip()]
    else:
        mode_list = [str(x).strip().lower() for x in modes if str(x).strip()]
    mode_aliases = {"single": "single", "mono": "single", "单": "single", "单位点": "single", "single-site": "single",
                    "multi": "multi", "bi": "multi", "多": "multi", "多位点": "multi", "multi-site": "multi", "bidentate": "multi"}
    modes_norm: list[str] = []
    for m in mode_list:
        val = mode_aliases.get(m, m)
        if val not in ("single", "multi"):
            raise ValueError(f"不支持的模式：{m}（可用 single / multi）")
        if val not in modes_norm:
            modes_norm.append(val)
    if not modes_norm:
        modes_norm = ["single", "multi"]
    filters = _normalize_site_type_filters(site_types)

    site_info = find_inequivalent_sites(substrate_atoms, tol=tol, symprec=symprec)
    all_sites = site_info["sites"]
    allowed_sites = [s for s in all_sites if site_matches_filters(s, filters)]
    reps = [s for s in site_info["inequivalent"] if site_matches_filters(s, filters)]
    single_azimuths = _parse_azimuth_angles(mol, azimuth_angles) if "single" in modes_norm else [0.0]
    _sub_a_vec, _sub_b_vec, sub_n_hat = adsorb._inplane_basis(substrate_atoms)

    def _site_public(s: dict[str, Any]) -> dict[str, Any]:
        return {
            "site_index": s.get("site_index"), "type": s.get("type"), "label": s.get("label"),
            "class_id": s.get("class_id"), "class_label": s.get("class_label"),
            "multiplicity": s.get("multiplicity"), "frac": s.get("frac"),
            "top_atoms": [int(i) + 1 for i in s.get("top_atoms") or []],
            "coordination": s.get("coordination"),
            "environment": s.get("environment", {}).get("summary") if isinstance(s.get("environment"), dict) else "",
        }

    # 记录吸附物选择信息
    summary_site_info = {
        "total_sites": len(all_sites),
        "filtered_sites": len(allowed_sites),
        "inequivalent_sites_total": len(site_info["inequivalent"]),
        "inequivalent_sites_filtered": [_site_public(s) for s in reps],
        "inequivalent_sites_filtered_count": len(reps),
        "counts_by_type": site_info["counts_by_type"],
        "counts_by_label": site_info["counts"],
        "class_counts": site_info.get("class_counts"),
        "symmetry_operations": site_info["symmetry_operations"],
        "method": site_info["method"],
        "symprec": site_info["symprec"],
    }
    candidates: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    rejection_counts: dict[str, int] = {}
    generated_count = 0

    def _reject(mode: str, site_desc: str, reason: str, extra: dict[str, Any] | None = None) -> None:
        key = reason.split("：")[0][:40]
        rejection_counts[key] = rejection_counts.get(key, 0) + 1
        if len(rejected) < 120:
            item = {"mode": mode, "site": site_desc, "reason": reason}
            if extra:
                item.update(extra)
            rejected.append(item)

    def _accept(cand: dict[str, Any]) -> None:
        cand["id"] = f"M{len(candidates) + 1:03d}"
        candidates.append(cand)

    # ---------------- 单位点吸附 ----------------
    height_trials = _height_attempts(height)
    if "single" in modes_norm:
        for anchor_idx in single_anchors:
            if len(candidates) >= max_candidates:
                break
            for rep in reps:
                if len(candidates) >= max_candidates:
                    break
                for az in single_azimuths:
                    if len(candidates) >= max_candidates:
                        break
                    site_desc = f"{rep.get('type')}/{rep.get('label')}@{rep.get('class_label')}"
                    first_reason: str | None = None
                    tried_heights: list[float] = []
                    accepted = False
                    for h_try in height_trials:
                        tried_heights.append(float(h_try))
                        try:
                            fx, fy = rep["frac"][0], rep["frac"][1]
                            new_atoms, add_info = adsorb.add_adsorbate(
                                substrate_atoms, species=species, atoms_text=atoms_text,
                                frac_position=[fx, fy], height=float(h_try), orient="auto", anchor=int(anchor_idx), validate=False,
                            )
                        except Exception as exc:  # noqa: BLE001
                            generated_count += 1
                            if first_reason is None:
                                first_reason = f"放置失败：{exc}"
                            break
                        generated_count += 1
                        ads_indices = [int(i) for i in add_info.get("added_indices") or []]
                        anchor_struct0 = int(ads_indices[anchor_idx]) if 0 <= anchor_idx < len(ads_indices) else -1
                        rotated = False
                        if abs(float(az)) > 1e-9 and anchor_struct0 >= 0:
                            new_atoms = _rotate_adsorbate_about_normal(
                                new_atoms, ads_indices, anchor_struct0, sub_n_hat, float(az),
                            )
                            add_info = dict(add_info)
                            add_info["azimuth_deg"] = float(az)
                            rotated = True
                        ads_check = (
                            adsorb.validate_adsorption_result(substrate_atoms, new_atoms, ads_indices)
                            if rotated else (add_info.get("adsorption_check") or {})
                        )
                        reason: str | None = None
                        retryable = False
                        if validate_constraints and not ads_check.get("ok", True):
                            reason = "约束不满足：" + "；".join(ads_check.get("errors") or ["未知"])
                        topo_res: dict[str, Any] | None = None
                        topo_full: dict[str, Any] | None = None
                        tmetrics: dict[str, Any] = {}
                        if reason is None:
                            topo_full = topology.compute_topology(new_atoms)
                            topo_res = topology.validate_adsorbate_topology(
                                new_atoms, ads_indices, species=species, atoms_text=atoms_text, topo=topo_full,
                            )
                            if not topo_res["ok"]:
                                reason = "拓扑校验未通过：" + "；".join(topo_res["errors"][:3])
                                retryable = _only_no_contact_errors(topo_res.get("errors") or [])
                            else:
                                tmetrics = topo_res.get("metrics") or {}
                                contact_ads = _surface_contact_ads_atoms(tmetrics)
                                if anchor_struct0 < 0 or anchor_struct0 not in contact_ads:
                                    reason = (
                                        f"锚定原子未与表面成键：锚定原子 #{anchor_idx + 1}({mol_symbols[anchor_idx]}) "
                                        f"在高度 {float(h_try):.2f} Å 未检测到吸附物–表面成键接触"
                                    )
                                    retryable = True
                        if reason is not None:
                            if first_reason is None:
                                first_reason = reason
                            if not retryable:
                                break
                            continue
                        assert topo_res is not None and topo_full is not None
                        desc = topology.adsorption_descriptor(new_atoms, ads_indices, topo=topo_full)
                        score, priority, score_notes = _chemistry_score(
                            mol_symbols, canonical_anchor, "single", [int(anchor_idx) + 1], [mol_symbols[anchor_idx]],
                            float(h_try), tmetrics, len(topo_res.get("warnings") or []),
                        )
                        cand = {
                            "mode": "single", "site_types": [rep["type"]], "site_labels": [rep["label"]],
                            "site_class_ids": [rep.get("class_id")],
                            "site_fracs": [[float(fx), float(fy)]],
                            "sites": [_site_public(rep)],
                            "anchor_atoms": [int(anchor_idx) + 1], "anchor_elements": [mol_symbols[anchor_idx]],
                            "anchor_structure_indices": [anchor_struct0 + 1],
                            "roll_deg": 0.0, "azimuth_deg": float(az), "height": float(h_try), "vertical_offset": 0.0,
                            "chemistry_score": score, "priority": priority, "score_notes": score_notes,
                            "n_surface_bonds": int(tmetrics.get("surface_contact_count") or 0),
                            "surface_bonded_atoms": tmetrics.get("surface_bonded_atoms") or [],
                            "min_adsorbate_surface_distance": tmetrics.get("min_adsorbate_surface_distance"),
                            "lowest_adsorbate_height_above_top": tmetrics.get("lowest_adsorbate_height_above_top"),
                            "constraints_ok": bool(ads_check.get("ok", True)),
                            "topology_ok": True,
                            "topology_errors": [], "topology_warnings": topo_res.get("warnings") or [],
                            "topology_graph_hash": (topo_res.get("topology") or {}).get("graph_hash"),
                            "topology_metrics": tmetrics,
                            "descriptor": desc,
                            "adsorbate_indices": ads_indices,
                            "add_info": add_info,
                            "atoms": new_atoms if keep_structures else None,
                        }
                        _accept(cand)
                        accepted = True
                        break
                    if not accepted:
                        extra = {"anchor_element": mol_symbols[anchor_idx]}
                        if len(single_azimuths) > 1:
                            extra["azimuth_deg"] = float(az)
                        if len(tried_heights) > 1:
                            extra["heights_tried"] = tried_heights
                        _reject("single", site_desc, first_reason or "放置失败：未知原因", extra)

    # ---------------- 多位点（双齿/双位点）吸附 ----------------
    if "multi" in modes_norm and anchor_pair_defs and len(allowed_sites) >= 2:
        if roll_angles is None or roll_angles == "":
            rolls = [0.0, 90.0, 180.0, 270.0] if len(mol) >= 3 else [0.0]
        elif isinstance(roll_angles, str):
            try:
                rolls = [float(x) for x in roll_angles.replace(";", ",").split(",") if x.strip()]
            except Exception:
                rolls = [0.0]
        else:
            rolls = [float(x) for x in roll_angles]
        if not rolls:
            rolls = [0.0]
        site_maps = site_info.get("_site_maps") or []
        a_vec, b_vec, _n_hat = adsorb._inplane_basis(substrate_atoms)
        cell_center_frac = np.array([0.5, 0.5], dtype=float)

        def _center_dist2(site: dict[str, Any]) -> float:
            df = np.asarray(site["frac"][:2], dtype=float) - cell_center_frac
            df -= np.round(df)
            return float(np.linalg.norm(df[0] * a_vec + df[1] * b_vec))

        for pair_def in anchor_pair_defs:
            if len(candidates) >= max_candidates:
                break
            a1, a2 = int(pair_def["a"]), int(pair_def["b"])
            d_mol = float(pair_def["distance"])
            lower = math.sqrt(max(0.0, d_mol * d_mol - float(max_tilt) * float(max_tilt)))
            lower = max(0.45, lower)
            orbit_best: dict[tuple[int, int], dict[str, Any]] = {}
            for ii in range(len(allowed_sites)):
                s1 = allowed_sites[ii]
                for jj in range(ii + 1, len(allowed_sites)):
                    s2 = allowed_sites[jj]
                    df = np.asarray(s2["frac"][:2], dtype=float) - np.asarray(s1["frac"][:2], dtype=float)
                    df = df - np.round(df)
                    d_s = float(np.linalg.norm(df[0] * a_vec + df[1] * b_vec))
                    if not (lower <= d_s <= d_mol + 0.12):
                        continue
                    dz = math.sqrt(max(0.0, d_mol * d_mol - d_s * d_s))
                    if dz > max_tilt + 1e-6:
                        continue
                    # 对称等价配对去重（用全部 site 索引映射；allowed_sites 中保存原始 site_index-1）
                    orig_i = int(s1.get("site_index", ii + 1)) - 1
                    orig_j = int(s2.get("site_index", jj + 1)) - 1
                    key = _site_pair_orbit_key(site_maps, orig_i, orig_j)
                    score = (round(dz, 3), round(_center_dist2(s1) + _center_dist2(s2), 3))
                    if key not in orbit_best or score < orbit_best[key]["score"]:
                        orbit_best[key] = {"i": ii, "j": jj, "d_s": d_s, "dz": dz, "score": score,
                                           "label_combo": tuple(sorted((str(s1.get("label")), str(s2.get("label")))))}
            # 按标签组合多样性选取少量代表配对
            by_combo: dict[tuple[str, str], list[dict[str, Any]]] = {}
            for item in orbit_best.values():
                by_combo.setdefault(item["label_combo"], []).append(item)
            selected_pairs: list[dict[str, Any]] = []
            for combo, items in sorted(by_combo.items()):
                items.sort(key=lambda x: x["score"])
                selected_pairs.extend(items[: max(1, int(max_pairs_per_label_combo))])
            selected_pairs.sort(key=lambda x: x["score"])
            selected_pairs = selected_pairs[: max(1, int(max_pairs_per_anchor))]
            for item in selected_pairs:
                if len(candidates) >= max_candidates:
                    break
                s1 = allowed_sites[item["i"]]
                s2 = allowed_sites[item["j"]]
                # 两个锚定原子分别对应两个表面位点；交换吸附物锚定原子与位点的对应关系可得到不同取向/位点分配
                assignments = [(a1, a2, s1, s2), (a2, a1, s2, s1)]
                for aa1, aa2, ss1, ss2 in assignments:
                    if len(candidates) >= max_candidates:
                        break
                    site_desc = (
                        f"{ss1.get('type')}/{ss1.get('label')}+{ss2.get('type')}/{ss2.get('label')}"
                        f"@{ss1.get('class_label')}+{ss2.get('class_label')}"
                    )
                    for roll in rolls:
                        if len(candidates) >= max_candidates:
                            break
                        first_reason: str | None = None
                        tried_heights: list[float] = []
                        accepted = False
                        for h_try in height_trials:
                            tried_heights.append(float(h_try))
                            try:
                                new_atoms, place_meta = _place_multidentate(
                                    substrate_atoms, mol, aa1, aa2, ss1, ss2,
                                    height=float(h_try), roll_deg=float(roll), max_tilt=max_tilt,
                                )
                            except Exception as exc:  # noqa: BLE001
                                generated_count += 1
                                if first_reason is None:
                                    first_reason = f"放置失败：{exc}"
                                break
                            generated_count += 1
                            ads_indices = list(place_meta["added_indices"])
                            mapping = [int(x) for x in (place_meta.get("mol_to_structure_indices") or [])]
                            anchor_struct_indices = [mapping[aa1], mapping[aa2]] if max(aa1, aa2) < len(mapping) else []
                            ads_check = adsorb.validate_adsorption_result(substrate_atoms, new_atoms, ads_indices)
                            reason: str | None = None
                            retryable = False
                            if validate_constraints and not ads_check.get("ok"):
                                reason = "约束不满足：" + "；".join(ads_check.get("errors") or ["未知"])
                            topo_res: dict[str, Any] | None = None
                            topo_full: dict[str, Any] | None = None
                            tmetrics: dict[str, Any] = {}
                            if reason is None:
                                topo_full = topology.compute_topology(new_atoms)
                                topo_res = topology.validate_adsorbate_topology(
                                    new_atoms, ads_indices, species=species, atoms_text=atoms_text, topo=topo_full,
                                )
                                if not topo_res["ok"]:
                                    reason = "拓扑校验未通过：" + "；".join(topo_res["errors"][:3])
                                    retryable = _only_no_contact_errors(topo_res.get("errors") or [])
                                else:
                                    tmetrics = topo_res.get("metrics") or {}
                                    contact_ads = _surface_contact_ads_atoms(tmetrics)
                                    missing = [idx for idx in anchor_struct_indices if idx not in contact_ads]
                                    if not anchor_struct_indices or missing:
                                        reason = (
                                            "多位点校验未通过：两个锚定原子未同时与表面成键"
                                            f"（未成键吸附物原子序号 {[idx + 1 for idx in missing] or '未知'}）"
                                        )
                                        retryable = True
                            if reason is not None:
                                if first_reason is None:
                                    first_reason = reason
                                if not retryable:
                                    break
                                continue
                            assert topo_res is not None and topo_full is not None
                            desc = topology.adsorption_descriptor(new_atoms, ads_indices, topo=topo_full)
                            score, priority, score_notes = _chemistry_score(
                                mol_symbols, canonical_anchor, "multi", [aa1 + 1, aa2 + 1],
                                [mol_symbols[aa1], mol_symbols[aa2]], float(h_try), tmetrics,
                                len(topo_res.get("warnings") or []),
                            )
                            cand = {
                                "mode": "multi",
                                "site_types": [ss1["type"], ss2["type"]],
                                "site_labels": [ss1["label"], ss2["label"]],
                                "site_class_ids": [ss1.get("class_id"), ss2.get("class_id")],
                                "site_fracs": [[float(ss1["frac"][0]), float(ss1["frac"][1])], [float(ss2["frac"][0]), float(ss2["frac"][1])]],
                                "sites": [_site_public(ss1), _site_public(ss2)],
                                "anchor_atoms": [aa1 + 1, aa2 + 1],
                                "anchor_elements": [mol_symbols[aa1], mol_symbols[aa2]],
                                "anchor_structure_indices": [idx + 1 for idx in anchor_struct_indices],
                                "roll_deg": float(roll), "height": float(h_try),
                                "chemistry_score": score, "priority": priority, "score_notes": score_notes,
                                "vertical_offset": float(place_meta.get("vertical_offset") or 0.0),
                                "anchor_heights": place_meta.get("anchor_heights"),
                                "site_distance": float(place_meta.get("site_distance") or 0.0),
                                "n_surface_bonds": int(tmetrics.get("surface_contact_count") or 0),
                                "surface_bonded_atoms": tmetrics.get("surface_bonded_atoms") or [],
                                "min_adsorbate_surface_distance": tmetrics.get("min_adsorbate_surface_distance"),
                                "lowest_adsorbate_height_above_top": tmetrics.get("lowest_adsorbate_height_above_top"),
                                "constraints_ok": True,
                                "topology_ok": True,
                                "topology_errors": [], "topology_warnings": topo_res.get("warnings") or [],
                                "topology_graph_hash": (topo_res.get("topology") or {}).get("graph_hash"),
                                "topology_metrics": tmetrics,
                                "descriptor": desc,
                                "adsorbate_indices": ads_indices,
                                "atoms": new_atoms if keep_structures else None,
                            }
                            _accept(cand)
                            accepted = True
                            break
                        if not accepted:
                            extra = {"anchor_pair": [aa1 + 1, aa2 + 1], "roll_deg": float(roll)}
                            if len(tried_heights) > 1:
                                extra["heights_tried"] = tried_heights
                            _reject("multi", site_desc, first_reason or "放置失败：未知原因", extra)

    # ---------------- 基于空间拓扑 + 局部几何描述符 + 对称性空间匹配去重 ----------------
    deduped: list[dict[str, Any]] = []
    duplicates: list[dict[str, Any]] = []
    site_sym_ops = site_info.get("_symmetry_ops") or []
    for cand in candidates:
        dup_of = None
        for prev in deduped:
            try:
                if (
                    keep_structures and cand.get("atoms") is not None and prev.get("atoms") is not None
                ):
                    is_dup = topology.structures_are_duplicates(
                        cand["atoms"], cand["adsorbate_indices"], prev["atoms"], prev["adsorbate_indices"],
                        desc_a=cand["descriptor"], desc_b=prev["descriptor"],
                        tol=dedupe_tolerance, symprec=symprec, sym_ops=site_sym_ops,
                    )
                else:
                    is_dup = topology.configs_are_duplicates(cand["descriptor"], prev["descriptor"], tol=dedupe_tolerance)
            except Exception:
                try:
                    is_dup = topology.configs_are_duplicates(cand["descriptor"], prev["descriptor"], tol=dedupe_tolerance)
                except Exception:
                    is_dup = False
            if is_dup:
                dup_of = prev
                break
        if dup_of is not None:
            duplicates.append({
                "mode": cand["mode"], "site_types": cand["site_types"], "anchor_atoms": cand["anchor_atoms"],
                "roll_deg": cand["roll_deg"], "azimuth_deg": cand.get("azimuth_deg"),
                "duplicate_of_id": dup_of["id"],
            })
            continue
        cand["id"] = f"M{len(deduped) + 1:03d}"
        deduped.append(cand)

    # ---------------- 分组轮询选取保证位点类型/模式多样性 ----------------
    def _group_key(cand: dict[str, Any]) -> tuple:
        if cand["mode"] == "single":
            return ("single", tuple(cand["site_labels"]), tuple(cand["anchor_elements"]), tuple(cand["anchor_atoms"]))
        return (
            "multi", tuple(sorted(cand["site_labels"])), tuple(sorted(cand["anchor_elements"])),
            tuple(cand["anchor_atoms"]),
        )

    groups: dict[tuple, list[dict[str, Any]]] = {}
    for c in deduped:
        groups.setdefault(_group_key(c), []).append(c)
    # 组内按化学合理性评分 / 贴近请求高度排序；组间轮询时 single 与 multi 真交错，确保两种模式都有机会
    for k in groups:
        groups[k].sort(key=lambda c: (
            -float(c.get("chemistry_score") or 0.0),
            abs(float(c.get("height") or height) - height),
            float(c.get("roll_deg") or 0.0),
            float(c.get("azimuth_deg") or 0.0),
        ))
    selected: list[dict[str, Any]] = []
    group_keys = list(groups.keys())
    single_keys = [k for k in group_keys if k[0] == "single"]
    multi_keys = [k for k in group_keys if k[0] == "multi"]
    ordered_keys: list[tuple] = []
    for i in range(max(len(single_keys), len(multi_keys))):
        if i < len(single_keys):
            ordered_keys.append(single_keys[i])
        if i < len(multi_keys):
            ordered_keys.append(multi_keys[i])
    while len(selected) < max_models and ordered_keys:
        progressed = False
        for k in list(ordered_keys):
            lst = groups.get(k) or []
            if not lst:
                ordered_keys.remove(k)
                continue
            selected.append(lst.pop(0))
            progressed = True
            if len(selected) >= max_models:
                break
        if not progressed:
            break
    truncated = max(0, len(deduped) - len(selected))
    selected_ids = {id(c) for c in selected}
    for idx, c in enumerate(selected, start=1):
        c["id"] = f"M{idx:03d}"
    discarded = [c for c in deduped if id(c) not in selected_ids]

    # 候选结构（Atoms）与摘要分离
    results: list[dict[str, Any]] = []
    structures: list[Atoms] = []
    for c in selected:
        results.append({_k: v for _k, v in c.items() if _k not in ("atoms", "descriptor", "topology_metrics")})
        if keep_structures:
            structures.append(c["atoms"])

    def _count_by_mode(items: list[dict[str, Any]]) -> dict[str, int]:
        out: dict[str, int] = {}
        for it in items:
            m = it.get("mode", "?")
            out[m] = out.get(m, 0) + 1
        return out

    mode_summary = {
        "height_attempts": height_trials,
        "single_anchor_atoms": [{"index": i + 1, "element": mol_symbols[i]} for i in single_anchors],
        "multi_anchor_pairs": [{"a": p["a"] + 1, "b": p["b"] + 1, "elements": p["elements"], "distance": round(p["distance"], 3)} for p in anchor_pair_defs],
        "modes_requested": modes_norm,
        "single_azimuth_angles": (single_azimuths if "single" in modes_norm else []),
        "roll_angles": (rolls if "multi" in modes_norm and anchor_pair_defs else []),
        "modes_considered": {
            "single": [
                {"site_type": rep["type"], "site_label": rep["label"], "class_id": rep.get("class_id"), "multiplicity": rep.get("multiplicity"),
                 "anchor_index": anchor_idx + 1, "anchor_element": mol_symbols[anchor_idx]}
                for anchor_idx in single_anchors for rep in reps
            ] if "single" in modes_norm else [],
            "multi": [
                {"anchor_pair": [p["a"] + 1, p["b"] + 1], "site_pair_classes": "遍历不等效位点对（ontop/bridge/hollow 任意组合）"}
                for p in anchor_pair_defs
            ] if "multi" in modes_norm and anchor_pair_defs else [],
        },
    }
    return {
        "ok": True,
        "substrate": {
            "natoms": len(substrate_atoms), "formula": full_formula(substrate_atoms.get_chemical_symbols()),
            "metrics": adsorb.surface_metrics(substrate_atoms),
        },
        "adsorbate": {
            "name": name, "formula": full_formula(mol_symbols), "natoms": len(mol),
            "canonical_anchor_index": canonical_anchor + 1, "canonical_anchor_element": mol_symbols[canonical_anchor],
            "symbols": mol_symbols,
        },
        "site_info": summary_site_info,
        "binding_modes": mode_summary,
        "candidates": results,
        "structures": structures,
        "total_generated": generated_count,
        "total_valid_before_dedupe": len(candidates) + 0,
        "total_deduped": len(deduped),
        "duplicates_removed": len(duplicates),
        "duplicates": duplicates[:40],
        "rejected_count": sum(rejection_counts.values()),
        "rejection_counts": rejection_counts,
        "rejected_examples": rejected[:30],
        "truncated_by_max_models": truncated,
        "discarded_not_selected_count": len(discarded),
        "selection_summary": {
            "requested_max_models": max_models, "accepted": len(results), "by_mode": _count_by_mode(results),
            "by_priority": {
                p: sum(1 for c in results if c.get("priority") == p) for p in ("recommended", "extended")
            },
        },
        "dedupe_tolerance": dedupe_tolerance,
        "height": height,
        "site_filter": filters,
    }


def summarize_enumeration_markdown(result: dict[str, Any], *, max_rows: int = 40) -> str:
    """把枚举结果格式化为易读 Markdown 报告（供工具与智能体输出）。"""
    ads = result.get("adsorbate") or {}
    sub = result.get("substrate") or {}
    si = result.get("site_info") or {}
    modes = result.get("binding_modes") or {}
    lines: list[str] = [
        f"## 吸附构型遍历构建 — {ads.get('name')}（{ads.get('formula')}）on {sub.get('formula')}",
        f"- 吸附物：{ads.get('formula')}（{ads.get('natoms')} 原子；默认锚定原子 #{ads.get('canonical_anchor_index')} {ads.get('canonical_anchor_element')}；"
        "默认遍历全部非等价重原子环境作为候选锚定原子）",
        f"- 基底：{sub.get('formula')}（{sub.get('natoms')} 原子）；面内 a/b、真空等吸附约束已检查",
        "",
        "### 表面位点与不等效配位环境",
        f"- 全部位点 {si.get('total_sites')} 个（类型统计：{si.get('counts_by_type')}；标签统计：{si.get('counts_by_label')}）；"
        f"共 {si.get('inequivalent_sites_total')} 个不等效位点类（筛选后 {si.get('inequivalent_sites_filtered_count', len(si.get('inequivalent_sites_filtered') or []))} 个）；"
        f"对称性方法：{si.get('method')}（{si.get('symmetry_operations')} 个对称操作，symprec={si.get('symprec')} Å）",
    ]
    for s in si.get("inequivalent_sites_filtered") or []:
        lines.append(
            f"  - 类 {s.get('class_label')}：{s.get('type')}/{s.get('label')}，倍数 {s.get('multiplicity')}，"
            f"配位顶层原子 {s.get('top_atoms')}，frac=({float(s.get('frac', [0, 0])[0]):.3f}, {float(s.get('frac', [0, 0])[1]):.3f})；{s.get('environment')}"
        )
    lines.append("")
    lines.append("### 吸附物单/多位点吸附模式")
    lines.append(
        "- 单位点吸附锚定原子：" + "、".join(f"#{a['index']} {a['element']}" for a in (modes.get("single_anchor_atoms") or []) or [])
        + "（分别遍历 top(1 原子)、bridge(2 原子)、hollow fcc/hcp/hollow4(3/4 原子) 不等效位点；"
        + f"绕表面法向方位角采样 {modes.get('single_azimuth_angles')}°）"
    )
    pairs = modes.get("multi_anchor_pairs") or []
    if pairs:
        lines.append(
            "- 多位点（双位点/双齿）吸附锚定原子对："
            + "；".join(f"#{p['a']}-#{p['b']} {p['elements'][0]}-{p['elements'][1]}（间距 {p['distance']} Å）" for p in pairs)
            + f"；roll 取向角 {modes.get('roll_angles')}；遍历两个锚定原子与表面位点的双向对应；"
            "表面位点对覆盖 ontop/bridge/hollow 任意组合（经对称性不等效配对去重）；"
            "两锚定原子目标高度分别为 height 与 height+垂直错位量（保持分子内部键长键角不变）"
        )
    else:
        lines.append("- 多位点吸附：吸附物可用重原子对不足（或未提供），仅生成单位点吸附（bridge/hollow 仍体现锚定原子与 2/3/4 个表面原子成键）")
    lines.append("")
    lines.append("### 空间拓扑校验与去重")
    lines.append(
        f"- 共生成候选 {result.get('total_generated')} 个；拓扑/约束校验通过 {result.get('total_valid_before_dedupe')} 个；"
        f"按拓扑哈希+局部几何描述符去除近似重复 {result.get('duplicates_removed')} 个；去重后 {result.get('total_deduped')} 个；"
        f"最终按位点/模式多样性选取 **{len(result.get('candidates') or [])}** 个（max_models={result.get('selection_summary', {}).get('requested_max_models')}）"
    )
    lines.append(
        "- 锚定高度策略：优先使用给定 height；若该高度下锚定原子未与表面形成成键接触（如四重空位/空位配位较远），"
        "自动按 0.25 Å 步长降低高度重试（最低 0.9 Å）直至锚定原子成键且不发生重叠/过短接触；候选中的 height 为实际采用高度。"
        "多位点模式要求两个锚定原子都与表面成键。"
    )
    if result.get("truncated_by_max_models"):
        lines.append(f"- 因 max_models 限制未输出的去重后有效构型：{result.get('truncated_by_max_models')} 个（可增大 max_models 获取更多）")
    if result.get("rejection_counts"):
        lines.append(f"- 未通过校验统计：{result['rejection_counts']}")
    lines.append(
        "- 校验内容：吸附物内部成键与模板图同构一致、键长/键角合理、无原子重叠/过短键、吸附物–表面有合理成键接触且不穿入基底、"
        "吸附约束（a/b ≥10 Å 等）满足；去重先用 WL 拓扑哈希 + 接触模式/近邻距离/高度几何差异快速筛选，"
        "再用基底对称性允许的空间匹配（元素匹配 + 最小镜像）确认是否真实重复，避免同距离分布但取向不同的构型被误合并。"
    )
    lines.append(
        "- 优先级标注：按是否包含默认锚定原子、锚定元素是否 H、是否多位点双锚定、接触数、吸附高度与拓扑提示计算 "
        "`chemistry_score`，并标注 `priority=recommended`（优先推荐，组内优先排序）或 `extended`（扩展构型，仍保留以保持完备性）。"
    )
    cands = result.get("candidates") or []
    if cands:
        lines.append("")
        lines.append("### 已构建的多样化吸附构型（遍历不等效位点 × 单/多位点）")
        lines.append("| # | 模式 | 位点 | 类 | 锚定原子 | 接触 | 最低高度(Å) | 取向(方位/roll)° | 优先级/评分 | 文件 |")
        lines.append("| --- | --- | --- | --- | --- | ---: | ---: | --- | --- | --- |")
        for c in cands[:max_rows]:
            anchors = c.get("anchor_atoms") or []
            anchor_els = c.get("anchor_elements") or []
            anchor_text = " / ".join(f"#{a}({e})" for a, e in zip(anchors, anchor_els))
            labels_text = "+".join(c.get("site_labels") or [])
            classes_text = "+".join(str(x) for x in (c.get("site_class_ids") or []))
            low_h = c.get("lowest_adsorbate_height_above_top")
            if low_h is None:
                low_h = c.get("min_adsorbate_surface_distance")
            az_text = "—" if c.get("azimuth_deg") is None else f"{float(c.get('azimuth_deg') or 0):g}"
            roll_text = f"{float(c.get('roll_deg') or 0):g}"
            prio = str(c.get("priority") or "extended")
            prio_text = ("推荐" if prio == "recommended" else "扩展") + f"/{float(c.get('chemistry_score') or 0):g}"
            lines.append(
                f"| {c.get('id')} | {c.get('mode')} | {labels_text} | {classes_text} | {anchor_text} | "
                f"{c.get('n_surface_bonds')} | {float(low_h or 0):.3f} | {az_text}/{roll_text} | {prio_text} | "
                f"{c.get('relative_file') or '（未写文件）'} |"
            )
        if len(cands) > max_rows:
            lines.append(f"| … | 其余 {len(cands) - max_rows} 个构型见 summary.json / 工具数据 | | | | | | | |")
    else:
        lines.append("")
        lines.append("未生成通过校验的吸附构型（请查看未通过原因、调整高度/位点类型/锚定元素或检查基底/吸附物模板）。")
    return "\n".join(lines)
