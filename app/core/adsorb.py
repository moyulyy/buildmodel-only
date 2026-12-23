"""吸附位点识别与吸附物放置（ontop / bridge / hollow-fcc / hollow-hcp / 四重空位）。"""
from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np
from ase import Atoms
from scipy.spatial import Voronoi

from .io import copy_atoms, fixed_mask, normalize_symbol, set_fixed_mask
from .molecules import (
    anchor_index as resolve_anchor,
    euler_matrix,
    orient_adsorbate,
    raw_molecule,
)
from .ops import normalize_atoms
from .structure import layer_groups, surface_normal


# 吸附体系硬性约束（表面催化建模规范）
ADSORBATE_IMAGE_MIN_DISTANCE = 5.0   # 吸附物与其周期镜像吸附物种的最近距离必须 > 5 Å
SURFACE_AB_RECOMMENDED = 10.0        # 表面 a / b 长度推荐 ≥ 10 Å
SURFACE_AB_HARD_MIN = 8.0            # 特殊情况（8–10 Å）可接受，但不得小于 8 Å
VACUUM_MIN = 15.0                    # c 方向真空层不得小于 15 Å


def surface_metrics(atoms: Atoms) -> dict[str, float]:
    """表面几何指标：面内 a/b 长度与夹角、c 长度、slab 厚度、c 方向真空层。"""
    a_vec, b_vec, n_hat = _inplane_basis(atoms)
    a_len = float(np.linalg.norm(a_vec))
    b_len = float(np.linalg.norm(b_vec))
    cell = np.asarray(atoms.cell.array, dtype=float)
    c_len = float(np.linalg.norm(cell[2]))
    gamma = 90.0
    if a_len > 1e-12 and b_len > 1e-12:
        cosv = float(a_vec @ b_vec / (a_len * b_len))
        gamma = float(np.degrees(np.arccos(max(-1.0, min(1.0, cosv)))))
    if len(atoms):
        s = np.asarray(atoms.positions, dtype=float) @ n_hat
        thickness = float(s.max() - s.min())
    else:
        thickness = 0.0
    vacuum = max(0.0, c_len - thickness)
    return {
        "a": a_len, "b": b_len, "min_ab": min(a_len, b_len), "gamma": gamma,
        "c": c_len, "thickness": thickness, "vacuum": float(vacuum),
    }


def surface_adsorption_checks(substrate: Atoms) -> dict[str, Any]:
    """检查表面面内尺寸（a/b）与 c 方向真空层是否满足吸附体系要求。"""
    metrics = surface_metrics(substrate)
    errors: list[str] = []
    warnings: list[str] = []
    min_ab = metrics["min_ab"]
    if min_ab < SURFACE_AB_HARD_MIN - 1e-6:
        errors.append(
            f"表面面内长度 a={metrics['a']:.3f} Å、b={metrics['b']:.3f} Å，小于允许下限 {SURFACE_AB_HARD_MIN:g} Å"
            "（要求 ≥ 10 Å，特殊情况 8–10 Å，不得更小）；请先扩大面内超胞使 a、b ≥ 10 Å（例如 Cu(111) 约需 4×4）"
        )
    elif min_ab < SURFACE_AB_RECOMMENDED - 1e-6:
        warnings.append(
            f"表面面内长度 a={metrics['a']:.3f} Å、b={metrics['b']:.3f} Å 小于推荐值 {SURFACE_AB_RECOMMENDED:g} Å"
            "（按特殊情况 8–10 Å 放行；建议扩胞至 ≥ 10 Å 以减小镜像吸附物相互作用）"
        )
    if metrics["vacuum"] < VACUUM_MIN - 1e-6:
        errors.append(
            f"c 方向真空层为 {metrics['vacuum']:.3f} Å，小于 {VACUUM_MIN:g} Å；请先调整真空层"
            "（例如 center_slab(vacuum=18)，或重新切面并设置默认 vacuum=18）"
        )
    return {"ok": not errors, "errors": errors, "warnings": warnings, "metrics": metrics}


def min_adsorbate_image_distance(atoms: Atoms, indices: Sequence[int], max_shift: int = 2) -> float:
    """吸附物与其周期镜像吸附物种之间的最小距离（Å）。

    对吸附物原子集合 S，计算 min |r_i − (r_j + n·cell)|，其中 i, j ∈ S，n ∈ Z³ 且 n ≠ 0。
    """
    idx = [int(i) for i in indices if 0 <= int(i) < len(atoms)]
    if not idx:
        return float("inf")
    cell = np.asarray(atoms.cell.array, dtype=float)
    pos = np.asarray(atoms.positions, dtype=float)[idx]
    shift_int = [
        (i, j, k)
        for i in range(-max_shift, max_shift + 1)
        for j in range(-max_shift, max_shift + 1)
        for k in range(-max_shift, max_shift + 1)
        if not (i == 0 and j == 0 and k == 0)
    ]
    shifts = np.asarray(shift_int, dtype=float) @ cell  # (T, 3)
    best = float("inf")
    count = len(pos)
    # 逐原子 i 计算，避免一次性构造 S×S×T×3 的大数组
    for i in range(count):
        diff = pos[i][None, None, :] - (pos[None, :, :] + shifts[:, None, :])  # (T, S, 3)
        dist = np.linalg.norm(diff, axis=-1)
        local = float(dist.min()) if dist.size else float("inf")
        if local < best:
            best = local
    return float(best)


def validate_adsorption_result(substrate: Atoms, result: Atoms, added_indices: Sequence[int]) -> dict[str, Any]:
    """吸附体系完整校验：a/b 长度、真空层、吸附物与周期镜像最小距离。"""
    checks = surface_adsorption_checks(substrate)
    distance = min_adsorbate_image_distance(result, added_indices)
    checks["image_distance"] = distance
    if distance <= ADSORBATE_IMAGE_MIN_DISTANCE + 1e-9:
        checks["errors"].append(
            f"吸附物与其周期镜像吸附物种的最近距离为 {distance:.3f} Å，未大于 {ADSORBATE_IMAGE_MIN_DISTANCE:g} Å；"
            "请扩大面内超胞或调整吸附位点/分子取向，使吸附物与镜像距离 > 5 Å"
        )
    checks["ok"] = not checks["errors"]
    return checks


def format_adsorption_errors(checks: dict[str, Any]) -> str:
    return "吸附体系不满足建模约束：\n- " + "\n- ".join(checks.get("errors") or ["未知错误"])


def _inplane_basis(atoms: Atoms) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """返回 (a_vec, b_vec, normal)：c 轴为表面法向，a/b 为面内晶格矢量。"""
    cell = np.asarray(atoms.cell.array, dtype=float)
    n_hat = surface_normal(atoms)
    a_vec = cell[0] - (cell[0] @ n_hat) * n_hat
    b_vec = cell[1] - (cell[1] @ n_hat) * n_hat
    return a_vec, b_vec, n_hat


def _frac_to_plane(frac2: np.ndarray, a_vec: np.ndarray, b_vec: np.ndarray) -> np.ndarray:
    return frac2[..., 0:1] * a_vec + frac2[..., 1:2] * b_vec


def _plane_to_frac(xy: np.ndarray, a_vec: np.ndarray, b_vec: np.ndarray) -> np.ndarray:
    basis = np.vstack([a_vec, b_vec])  # (2,3)
    gram = basis @ basis.T
    return np.linalg.solve(gram, basis @ xy.T).T


def _pbc_dist2(frac_a: np.ndarray, frac_b: np.ndarray, a_vec: np.ndarray, b_vec: np.ndarray) -> np.ndarray:
    """二维周期距离（Å）。frac_a: (2,) 或 (N,2)，frac_b: (M,2)。"""
    a = np.atleast_2d(np.asarray(frac_a, dtype=float))
    b = np.atleast_2d(np.asarray(frac_b, dtype=float))
    delta = a[:, None, :] - b[None, :, :]
    delta -= np.round(delta)
    cart = delta[..., 0:1] * a_vec + delta[..., 1:2] * b_vec
    return np.linalg.norm(cart, axis=-1)


def _dedupe_frac(points: list[tuple[np.ndarray, dict[str, Any]]], a_vec, b_vec, tol: float = 0.35):
    kept: list[tuple[np.ndarray, dict[str, Any]]] = []
    for frac, payload in points:
        duplicate = False
        for existing, _ in kept:
            if float(_pbc_dist2(frac, existing, a_vec, b_vec)[0, 0]) < tol:
                duplicate = True
                break
        if not duplicate:
            kept.append((frac, payload))
    return kept


def find_adsorption_sites(atoms: Atoms, tol: float = 0.35) -> list[dict[str, Any]]:
    """识别顶层表面的高对称吸附位点。

    返回列表（0-based site 顺序），每项包含：
      type: 'ontop' / 'bridge' / 'hollow'
      label: 'ontop' / 'bridge' / 'fcc' / 'hcp' / 'hollow4' / 'hollow'
      frac: [fx, fy] 面内分数坐标；position: 表面平面上的笛卡尔坐标
      top_atoms: 0-based 顶层原子索引；coordination: 配位数
    """
    if len(atoms) < 1:
        return []
    a_vec, b_vec, n_hat = _inplane_basis(atoms)
    area = float(np.linalg.norm(np.cross(a_vec, b_vec)))
    if area < 1e-8:
        raise ValueError("面内晶格退化，无法识别吸附位点")
    groups = layer_groups(atoms, tol=tol, axis="c")
    top_idx = groups[-1]
    second_idx = groups[-2] if len(groups) >= 2 else []
    third_idx = groups[-3] if len(groups) >= 3 else []
    positions = np.asarray(atoms.positions, dtype=float)
    frac = np.asarray(atoms.get_scaled_positions(wrap=True), dtype=float)
    s_all = positions @ n_hat
    s_top = float(s_all[top_idx].mean())
    top_frac = frac[top_idx][:, :2]
    top_frac = top_frac - np.floor(top_frac)

    # 顶层原子最近邻距离（周期）
    n_top = len(top_idx)
    if n_top >= 2:
        dmat = _pbc_dist2(top_frac, top_frac, a_vec, b_vec)
        np.fill_diagonal(dmat, np.inf)
        nn = dmat.min(axis=1)
        d_nn = float(np.median(nn))
    else:
        d_nn = 2.5

    def site_position(frac2: np.ndarray) -> list[float]:
        xy = _frac_to_plane(np.asarray(frac2, dtype=float), a_vec, b_vec)
        cart = xy + s_top * n_hat
        return [float(v) for v in cart]

    sites: list[dict[str, Any]] = []
    # ---- ontop
    for k, atom_index in enumerate(top_idx):
        f = top_frac[k] % 1.0
        sites.append({
            "type": "ontop", "label": "ontop", "frac": [float(f[0]), float(f[1])],
            "position": site_position(f), "top_atoms": [int(atom_index)], "coordination": 1,
        })
    # ---- bridge
    bridges: list[tuple[np.ndarray, dict[str, Any]]] = []
    if n_top >= 2:
        for i in range(n_top):
            for j in range(i + 1, n_top):
                d = float(dmat[i, j])
                if d <= 1.15 * d_nn:
                    # 用最小镜像位移求中点，避免跨周期边界的原子对取到错误中点
                    delta = top_frac[j] - top_frac[i]
                    delta = delta - np.round(delta)
                    mid = top_frac[i] + 0.5 * delta
                    mid = mid - np.floor(mid)
                    bridges.append((mid, {"top_atoms": [int(top_idx[i]), int(top_idx[j])], "d": d}))
        for frac2, payload in _dedupe_frac(bridges, a_vec, b_vec, tol=0.35):
            sites.append({
                "type": "bridge", "label": "bridge", "frac": [float(frac2[0]), float(frac2[1])],
                "position": site_position(frac2), "top_atoms": payload["top_atoms"], "coordination": 2,
            })
    # ---- hollow（Voronoi 顶点 + 周期镜像）
    hollows: list[tuple[np.ndarray, dict[str, Any]]] = []
    if n_top >= 3:
        # 在表面平面内建正交二维坐标系 (e1, e2) 做 Voronoi
        e1 = a_vec / max(float(np.linalg.norm(a_vec)), 1e-12)
        e2 = np.cross(n_hat, e1)
        e2 = e2 / max(float(np.linalg.norm(e2)), 1e-12)
        top_xy3 = _frac_to_plane(top_frac, a_vec, b_vec)
        base_xy = np.column_stack([top_xy3 @ e1, top_xy3 @ e2])
        shifts = np.array([[i, j] for i in (-1, 0, 1) for j in (-1, 0, 1)], dtype=float)
        points = []
        for shift in shifts:
            shift3 = _frac_to_plane(shift, a_vec, b_vec)
            points.append(base_xy + np.array([shift3 @ e1, shift3 @ e2]))
        points = np.vstack(points)
        try:
            vor = Voronoi(points)
        except Exception:
            vor = None
        if vor is not None:
            second_frac = frac[second_idx][:, :2] if second_idx else np.empty((0, 2))
            third_frac = frac[third_idx][:, :2] if third_idx else np.empty((0, 2))
            for vertex in vor.vertices:
                vertex = np.asarray(vertex, dtype=float)
                if not np.all(np.isfinite(vertex)):
                    continue
                vertex3 = vertex[0] * e1 + vertex[1] * e2
                f2 = _plane_to_frac(vertex3, a_vec, b_vec)
                f2 = f2 - np.floor(f2 + 1e-9)
                dists = _pbc_dist2(f2, top_frac, a_vec, b_vec)[0]
                dmin = float(dists.min())
                if dmin < 0.2 * d_nn:
                    continue  # 退化顶点（几乎落在原子顶上）
                coord = int(np.sum(dists <= dmin + 0.35))
                if coord < 3:
                    continue
                # 与已有空位去重（保留第一个）
                if any(float(_pbc_dist2(f2, existing[0], a_vec, b_vec)[0, 0]) < 0.35 for existing in hollows):
                    continue
                label = "hollow4" if coord >= 4 else "hollow"
                if coord == 3:
                    below2 = second_frac.size > 0 and float(_pbc_dist2(f2, second_frac, a_vec, b_vec)[0].min()) < 0.55
                    below3 = third_frac.size > 0 and float(_pbc_dist2(f2, third_frac, a_vec, b_vec)[0].min()) < 0.55
                    if below2:
                        label = "hcp"
                    elif below3:
                        label = "fcc"
                hollows.append((f2, {"coordination": coord, "label": label, "dmin": dmin,
                                      "top_atoms": [int(top_idx[i]) for i in np.argsort(dists)[:coord]]}))
    # 空位按到最近顶层原子距离从大到小（越"空"越优先）排序
    hollows.sort(key=lambda item: -item[1]["dmin"])
    for frac2, payload in hollows:
        sites.append({
            "type": "hollow", "label": payload["label"], "frac": [float(frac2[0]), float(frac2[1])],
            "position": site_position(frac2), "top_atoms": payload["top_atoms"], "coordination": payload["coordination"],
        })
    # 排序：ontop → bridge → hollow；同类型内按靠近晶胞中心优先
    # （默认第 1 个位点位于表面中部，避免吸附物落在晶胞角/边界附近导致跨界显示或与周期镜像过近）
    order = {"ontop": 0, "bridge": 1, "hollow": 2}
    center_frac = np.array([0.5, 0.5], dtype=float)

    def _center_distance(site: dict[str, Any]) -> float:
        delta = np.asarray(site["frac"][:2], dtype=float) - center_frac
        delta -= np.round(delta)
        return float(np.linalg.norm(delta[0] * a_vec + delta[1] * b_vec))

    sites.sort(key=lambda s: (order.get(s["type"], 3), round(_center_distance(s), 6), s["frac"][0], s["frac"][1]))
    return sites


def filter_sites(sites: list[dict[str, Any]], kind: str = "all") -> list[dict[str, Any]]:
    key = (kind or "all").strip().lower()
    if key in ("", "all", "any"):
        return list(sites)
    if key in ("hollow", "空位", "三重空位", "hollow3"):
        return [s for s in sites if s["type"] == "hollow"]
    if key in ("ontop", "top", "顶位"):
        return [s for s in sites if s["type"] == "ontop"]
    if key in ("bridge", "桥位", "桥"):
        return [s for s in sites if s["type"] == "bridge"]
    if key in ("fcc", "hcp", "hollow4", "四面空位", "四重空位"):
        target = "hollow4" if key in ("四面空位", "四重空位") else key
        return [s for s in sites if s["label"] == target]
    return [s for s in sites if s["type"] == key or s["label"] == key]


def remap_adsorbate_indices(entries: Sequence[dict[str, Any]], index_map: Sequence[int]) -> None:
    """按旧索引→新索引映射（normalize_atoms 的 inverse）就地更新吸附物元数据中的原子下标。"""
    mapping = [int(v) for v in (index_map or [])]
    if not mapping:
        return
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        remapped: list[int] = []
        for value in entry.get("added_indices") or []:
            try:
                old_index = int(value)
            except (TypeError, ValueError):
                continue
            if 0 <= old_index < len(mapping):
                new_index = mapping[old_index]
                if new_index not in remapped:
                    remapped.append(new_index)
        entry["added_indices"] = sorted(remapped)


def add_adsorbate(
    atoms: Atoms,
    species: str | None = None,
    site: str = "ontop",
    site_index: int = 0,
    height: float = 2.0,
    offset: Sequence[float] = (0.0, 0.0),
    rotation: Sequence[float] = (0.0, 0.0, 0.0),
    orient: str = "auto",
    anchor: str | int | None = None,
    atoms_text: str | None = None,
    position: Sequence[float] | None = None,
    frac_position: Sequence[float] | None = None,
    validate: bool = True,
    exclude_indices: Sequence[int] | None = None,
) -> tuple[Atoms, dict[str, Any]]:
    """在 slab 表面放置吸附物（分子或单原子）。

    构建吸附体系前会强制校验（可通过 validate=False 跳过，仅用于底层测试）：
      * 表面面内 a、b 长度 ≥ 10 Å（特殊情况允许 8–10 Å，小于 8 Å 直接拒绝）；
      * c 方向真空层 ≥ 15 Å；
      * 吸附物与其周期镜像吸附物种的最近距离 > 5 Å。

    site: 'ontop' / 'bridge' / 'hollow' / 'fcc' / 'hcp' / 'hollow4' / 'all'（配合 site_index；
        位点列表按「靠近晶胞中心优先」排序，默认第 1 个位点位于表面中部）。
    也可用 position（锚定原子的绝对笛卡尔坐标 [x, y, z]，**不再叠加 height**，height 被忽略）
    或 frac_position（面内分数 [fx, fy]，可带第三分量作为相对顶层平面的额外高度偏移，仍叠加 height）直接指定。
    height: 锚定原子到顶层原子平均平面的法向距离（Å）；使用 position 指定绝对坐标时忽略。
    offset: 在表面平面内沿 (a方向, a×n方向) 的平移（Å）。
    rotation: 绕锚定原子的欧拉角 (rx, ry, rz)（度，X→Y→Z）。
    exclude_indices: 已存在的吸附物原子下标；找吸附位点 / 表面顶层 / 吸附体系约束检查时
        会把它们从基底中排除（多点共吸附时避免把已有吸附物误当作表面顶层原子）。
    """
    if len(atoms) == 0:
        raise ValueError("当前结构为空")
    n_total = len(atoms)
    excluded = sorted({int(i) for i in (exclude_indices or []) if 0 <= int(i) < n_total}) if exclude_indices else []
    if excluded and len(excluded) < n_total:
        excluded_set = set(excluded)
        substrate = atoms[[i for i in range(n_total) if i not in excluded_set]]
    else:
        substrate = copy_atoms(atoms)
    a_vec, b_vec, n_hat = _inplane_basis(substrate)
    groups = layer_groups(substrate, tol=0.35, axis="c")
    top_idx = groups[-1]
    positions = np.asarray(substrate.positions, dtype=float)
    s_top = float((positions @ n_hat)[top_idx].mean())
    site_info: dict[str, Any]
    if position is not None or frac_position is not None:
        if frac_position is not None:
            fx, fy = float(frac_position[0]), float(frac_position[1])
            extra_h = float(frac_position[2]) if len(frac_position) > 2 else 0.0
            xy = fx * a_vec + fy * b_vec
            target = xy + (s_top + extra_h) * n_hat
            site_info = {"type": "custom", "label": "custom", "frac": [fx, fy], "position": [float(v) for v in target],
                         "top_atoms": [], "coordination": 0}
        else:
            target = np.asarray(position, dtype=float).reshape(3)
            site_info = {"type": "custom", "label": "custom", "frac": [0.0, 0.0], "position": [float(v) for v in target],
                         "top_atoms": [], "coordination": 0}
    else:
        sites = filter_sites(find_adsorption_sites(substrate), site)
        if not sites:
            raise ValueError(f"当前表面没有找到类型为「{site}」的吸附位点")
        index = int(site_index)
        if not (0 <= index < len(sites)):
            raise ValueError(f"位点序号 {index} 超出范围（该类型共 {len(sites)} 个）")
        site_info = sites[index]
        target = np.asarray(site_info["position"], dtype=float)
    if species is None and atoms_text is None:
        raise ValueError("请指定吸附物（分子名称/化学式/元素符号）或坐标文本")
    mol, name = raw_molecule(species, atoms_text)
    anchor_idx = resolve_anchor(mol, name, anchor)
    oriented = orient_adsorbate(mol, anchor_idx, n_hat, mode=orient)
    rx, ry, rz = [float(v) for v in (list(rotation) + [0.0, 0.0, 0.0])[:3]]
    rot = euler_matrix(rx, ry, rz)
    mol_positions = np.asarray(oriented.positions, dtype=float) @ rot.T
    ox, oy = [float(v) for v in (list(offset) + [0.0, 0.0])[:2]]
    e1 = a_vec / max(float(np.linalg.norm(a_vec)), 1e-12)
    e2 = np.cross(n_hat, e1)
    # position 为锚定原子的绝对笛卡尔坐标（已包含高度），不再叠加 height；
    # site / frac_position 模式下才叠加 height（frac_position 第三分量也作为额外高度偏移）
    height_term = 0.0 if (position is not None and frac_position is None) else float(height)
    anchor_target = target + height_term * n_hat + ox * e1 + oy * e2
    placed_height = float(anchor_target @ n_hat - s_top)
    mol_positions = mol_positions + anchor_target

    slab = copy_atoms(atoms)
    symbols = slab.get_chemical_symbols() + oriented.get_chemical_symbols()
    all_positions = np.vstack([np.asarray(slab.positions, dtype=float), mol_positions])
    new_atoms = Atoms(symbols=symbols, positions=all_positions, cell=np.asarray(slab.cell.array, dtype=float), pbc=slab.pbc)
    new_atoms.info = dict(slab.info)
    mask = np.concatenate([fixed_mask(slab), np.zeros(len(oriented), dtype=bool)])
    set_fixed_mask(new_atoms, mask)
    normalized, inverse = normalize_atoms(new_atoms)
    added_indices = [inverse[len(slab) + i] for i in range(len(oriented))]

    # 最小原子间距检查（提示用）
    all_pos = np.asarray(normalized.positions, dtype=float)
    warning = ""
    if len(normalized) > len(mol) and len(atoms) > 0:
        deltas = all_pos[added_indices][:, None, :] - all_pos[: len(slab)][None, :, :]
        frac_d = deltas @ np.linalg.inv(np.asarray(normalized.cell.array, dtype=float))
        frac_d -= np.round(frac_d)
        dists = np.linalg.norm(frac_d @ np.asarray(normalized.cell.array, dtype=float), axis=-1)
        if float(dists.min()) < 0.8:
            warning = f"吸附物与表面最近原子距离仅 {float(dists.min()):.2f} Å，可能过近，请检查高度/位点"

    # ---- 吸附体系约束校验（a/b 长度、真空层、吸附物与周期镜像距离；基底排除已有吸附物）
    checks = validate_adsorption_result(substrate, normalized, added_indices)
    if validate and not checks["ok"]:
        raise ValueError(format_adsorption_errors(checks))
    check_warnings = list(checks.get("warnings") or [])
    if check_warnings:
        extra = "；".join(check_warnings)
        warning = f"{warning}；{extra}" if warning else extra
    info = {
        "name": name,
        "formula": mol.get_chemical_formula(),
        "anchor_index": anchor_idx,
        "anchor_element": mol.get_chemical_symbols()[anchor_idx],
        "site": site_info,
        "height": placed_height,
        "offset": [ox, oy],
        "rotation": [rx, ry, rz],
        "added_indices": added_indices,
        # 归一化（按元素分组重排）前后的旧索引 → 新索引映射，用于同步更新已有吸附物的元数据下标
        "index_map": [int(v) for v in inverse],
        "n_added": len(added_indices),
        "warning": warning,
        "warnings": ([warning] if warning else []),
        "adsorption_check": checks,
        "total_atoms": len(normalized),
    }
    return normalized, info
