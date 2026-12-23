"""异质结：多层直接堆叠（含面内失配核验）+ UP/DN 晶格矢量匹配 + 按匹配结果构建异质结。

- 直接堆叠：参考 Sci-Circle api/lattice_hetero.py 的流程（2/3 层、层间距、真空、匹配应变模式）；
- 晶格匹配：核心算法来自 Binary-heterojunction/heterojunction/engine.py
  （``app/core/lattice_match.py``，MIT），遍历 UP/DN 各自面内晶格矢量组合并配对；
- 按匹配结果构建：展开 UP/DN 超胞 → 面内 Procrustes 求旋转角使两组超胞矢量对齐 →
  施加共格应变（average/substrate/overlayer）→ 沿 c 堆叠。
"""
from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np
from ase import Atoms

from . import lattice_match
from .io import copy_atoms, fixed_mask, set_fixed_mask, sorted_for_vasp
from .ops import align_normal_to_z, apply_lattice_matrix, center_slab
from .structure import layer_groups, lattice_parameters

DEFAULT_MATCH_PARAMS = dict(lattice_match.DEFAULT_PARAMS)


# --------------------------------------------------------------------------- #
# 面内几何工具
# --------------------------------------------------------------------------- #
def _inplane_vectors(atoms: Atoms) -> tuple[np.ndarray, np.ndarray]:
    cell = np.asarray(atoms.cell.array, dtype=float)
    return cell[0].copy(), cell[1].copy()


def _describe_ab(a_vec: np.ndarray, b_vec: np.ndarray) -> dict[str, float]:
    a = float(np.linalg.norm(a_vec))
    b = float(np.linalg.norm(b_vec))
    cosv = float(a_vec @ b_vec / (a * b)) if a * b > 0 else 0.0
    gamma = math.degrees(math.acos(max(-1.0, min(1.0, cosv))))
    return {"a": a, "b": b, "gamma": gamma, "area": float(np.linalg.norm(np.cross(a_vec, b_vec)))}


def _rotate_z(atoms: Atoms, degrees: float, pivot_xy: tuple[float, float] = (0.0, 0.0)) -> Atoms:
    """绕 z 轴旋转（晶胞 a/b 矢量与原子坐标一起转）。"""
    if abs(degrees) < 1e-12:
        return copy_atoms(atoms)
    theta = math.radians(degrees)
    c, s = math.cos(theta), math.sin(theta)
    rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    result = copy_atoms(atoms)
    cell = np.asarray(result.cell.array, dtype=float)
    result.set_cell(cell @ rot.T, scale_atoms=False)
    positions = np.asarray(result.positions, dtype=float)
    pivot = np.array([pivot_xy[0], pivot_xy[1], 0.0])
    positions = (positions - pivot) @ rot.T + pivot
    result.set_positions(positions, apply_constraint=False)
    return result


def canonical_layer(atoms: Atoms) -> Atoms:
    """把 slab 转到统一表面取向：c 沿 +Z，a 沿 +X，b 在 XY 平面内（b_y > 0），并沿 z 居中。"""
    layer = align_normal_to_z(atoms)
    cell = np.asarray(layer.cell.array, dtype=float)
    a = cell[0]
    if float(np.linalg.norm(a)) < 1e-12:
        raise ValueError("slab 的 a 矢量长度为零")
    angle = math.degrees(math.atan2(float(a[1]), float(a[0])))
    layer = _rotate_z(layer, -angle)
    # 保证 c 指向 +Z（右手系下 a×b 沿 +Z）
    cell = np.asarray(layer.cell.array, dtype=float)
    if cell[2, 2] < 0:
        layer = _rotate_z(layer, 180.0)
    layer = copy_atoms(layer)
    layer = center_slab(layer)
    return layer


def _layer_thickness_z(atoms: Atoms) -> tuple[float, float]:
    z = np.asarray(atoms.positions, dtype=float)[:, 2]
    return float(z.max() - z.min()), float(z.min())


def _frac_uv(atoms: Atoms) -> np.ndarray:
    frac = np.asarray(atoms.get_scaled_positions(wrap=False), dtype=float)
    uv = frac[:, :2].copy()
    uv = uv - np.floor(uv)
    return uv


# --------------------------------------------------------------------------- #
# 1) 直接堆叠 + 失配核验
# --------------------------------------------------------------------------- #
def analyze_stack(
    layers: Sequence[Atoms],
    strain: str = "average",
    twists: Sequence[float] | None = None,
) -> list[dict[str, Any]]:
    """计算各层面内参数以及相对参考晶格（按 strain 模式）的失配。"""
    if len(layers) < 2:
        raise ValueError("异质结至少需要 2 层")
    strain = (strain or "average").lower()
    if strain not in ("substrate", "overlayer", "average", "none"):
        raise ValueError("strain 模式只能是 substrate / overlayer / average / none")
    twist_list = list(twists or [])
    reports: list[dict[str, Any]] = []
    a_list: list[np.ndarray] = []
    b_list: list[np.ndarray] = []
    for i, raw in enumerate(layers):
        layer = canonical_layer(raw)
        twist = float(twist_list[i]) if i < len(twist_list) else 0.0
        if abs(twist) > 1e-12:
            layer = _rotate_z(layer, twist, pivot_xy=(0.0, 0.0))
        a_vec, b_vec = _inplane_vectors(layer)
        a_list.append(a_vec)
        b_list.append(b_vec)
        info = _describe_ab(a_vec, b_vec)
        thickness, _ = _layer_thickness_z(layer)
        info.update({"index": i + 1, "atoms": len(layer), "thickness": thickness, "twist": twist,
                     "a_vec": a_vec, "b_vec": b_vec})
        reports.append(info)
    if strain == "substrate":
        a_ref, b_ref = a_list[0].copy(), b_list[0].copy()
    elif strain == "overlayer":
        a_ref, b_ref = a_list[-1].copy(), b_list[-1].copy()
    elif strain == "average":
        a_ref = np.mean(np.vstack(a_list), axis=0)
        b_ref = np.mean(np.vstack(b_list), axis=0)
    else:  # none
        a_ref, b_ref = a_list[0].copy(), b_list[0].copy()
    ref = _describe_ab(a_ref, b_ref)
    for item in reports:
        d = _describe_ab(item["a_vec"], item["b_vec"])
        item["strain_a"] = (d["a"] - ref["a"]) / ref["a"]
        item["strain_b"] = (d["b"] - ref["b"]) / ref["b"]
        item["dgamma"] = d["gamma"] - ref["gamma"]
        item["eps_max"] = max(abs(item["strain_a"]), abs(item["strain_b"]))
        item.pop("a_vec", None)
        item.pop("b_vec", None)
    return reports, {"a": ref["a"], "b": ref["b"], "gamma": ref["gamma"], "area": ref["area"],
                     "a_vec": a_ref, "b_vec": b_ref, "strain": strain}


def stack_layers(
    layers: Sequence[Atoms],
    vacuum: float = 18.0,
    gap: float = 2.5,
    strain: str = "average",
    twists: Sequence[float] | None = None,
    shifts: Sequence[Sequence[float]] | None = None,
    fix_bottom_layers: int = 0,
    layer_names: Sequence[str] | None = None,
) -> tuple[Atoms, dict[str, Any]]:
    """把 2 或 3 个 slab 直接沿 z 堆叠成异质结。

    layers: slab 列表（自下而上），允许 c 轴不沿 z（内部会转到标准取向）
    vacuum: 堆叠体两端真空总和（Å）
    gap: 相邻层间距（Å，按各层原子最高/最低 z 计算）
    strain: 'average'（平均晶格）/ 'substrate'（以第一层为准）/ 'overlayer'（以最后一层为准）/ 'none'
    twists: 每层面内旋转角（度）；shifts: 每层在参考晶胞中的分数平移 (sx, sy)（第一层默认 (0,0)）
    fix_bottom_layers: 固定最底层 slab 的底部 N 个原子层
    """
    if len(layers) < 2 or len(layers) > 4:
        raise ValueError("异质结层数需为 2–4 层")
    vacuum = float(vacuum)
    gap = float(gap)
    if vacuum < 0:
        raise ValueError("真空层不能为负")
    if gap < 0:
        raise ValueError("层间距不能为负")
    strain = (strain or "average").lower()
    reports, ref = analyze_stack(layers, strain=strain, twists=twists)
    if strain == "none":
        max_eps = max(r["eps_max"] for r in reports)
        max_dg = max(abs(r["dgamma"]) for r in reports)
        if max_eps > 1e-3 or max_dg > 0.05:
            raise ValueError(f"strain='none' 要求各层面内晶格一致，当前最大失配 {max_eps:.2%}, Δγ={max_dg:.2f}°")
    a_ref, b_ref = ref["a_vec"], ref["b_vec"]
    twist_list = list(twists or [])
    shift_list = list(shifts or [])
    symbols_out: list[str] = []
    pos_out: list[np.ndarray] = []
    mask_out: list[bool] = []
    cursor = vacuum / 2.0
    thicknesses = []
    for i, raw in enumerate(layers):
        layer = canonical_layer(raw)
        twist = float(twist_list[i]) if i < len(twist_list) else 0.0
        if abs(twist) > 1e-12:
            layer = _rotate_z(layer, twist)
        uv = _frac_uv(layer)
        sx, sy = (0.0, 0.0)
        if i < len(shift_list) and shift_list[i] is not None:
            sx, sy = float(shift_list[i][0]), float(shift_list[i][1])
        uv = np.column_stack([(uv[:, 0] + sx) % 1.0, (uv[:, 1] + sy) % 1.0])
        xy = uv[:, 0:1] * a_ref[:2] + uv[:, 1:2] * b_ref[:2]
        z = np.asarray(layer.positions, dtype=float)[:, 2]
        thickness, z_min = _layer_thickness_z(layer)
        thicknesses.append(thickness)
        z_new = z - z_min + cursor
        cursor += thickness
        if i < len(layers) - 1:
            cursor += gap
        symbols_out.extend(layer.get_chemical_symbols())
        pos_out.append(np.column_stack([xy, z_new]))
        mask_out.extend(fixed_mask(layer).tolist())
    total = vacuum + sum(thicknesses) + gap * (len(layers) - 1)
    cell = np.vstack([a_ref, b_ref, [0.0, 0.0, total]])
    positions = np.vstack(pos_out)
    mask = np.asarray(mask_out, dtype=bool)
    # 固定最底层 slab 的底部 N 个原子层（第 1 层原子位于结果数组最前面）
    if int(fix_bottom_layers) > 0:
        first_layer = canonical_layer(layers[0])
        groups = layer_groups(first_layer, axis="c")
        n = int(fix_bottom_layers)
        for group in groups[:n]:
            mask[group] = True
    result = Atoms(symbols=symbols_out, positions=positions, cell=cell, pbc=True)
    set_fixed_mask(result, mask)
    result.info["kind"] = "heterostructure"
    result, _ = sorted_for_vasp(result)
    info = {
        "layers": reports,
        "reference": {
            "a": float(ref["a"]), "b": float(ref["b"]), "gamma": float(ref["gamma"]),
            "area": float(ref["area"]), "strain": str(ref["strain"]),
        },
        "total_thickness": float(sum(thicknesses) + gap * (len(layers) - 1)),
        "c_length": float(total),
        "vacuum": vacuum,
        "gap": gap,
        "n_atoms": len(result),
        "strain": strain,
        "layer_names": list(layer_names or [f"layer{i + 1}" for i in range(len(layers))]),
        "warnings": [
            f"第 {r['index']} 层面内失配较大：εa={r['strain_a']:+.2%}, εb={r['strain_b']:+.2%}, Δγ={r['dgamma']:+.2f}°"
            for r in reports if r["eps_max"] > 0.05 or abs(r["dgamma"]) > 5.0
        ],
    }
    return result, info


# --------------------------------------------------------------------------- #
# 2) UP / DN 晶格矢量匹配（遍历旋转矩阵）
# --------------------------------------------------------------------------- #
def _serialize_match(item: "lattice_match.MatchResult", index: int, twist_deg: float) -> dict[str, Any]:
    return {
        "index": index,
        "up_matrix": [[int(item.up_matrix[0][0]), int(item.up_matrix[0][1])],
                      [int(item.up_matrix[1][0]), int(item.up_matrix[1][1])]],
        "dn_matrix": [[int(item.dn_matrix[0][0]), int(item.dn_matrix[0][1])],
                      [int(item.dn_matrix[1][0]), int(item.dn_matrix[1][1])]],
        "up_cell": np.asarray(item.up_cell, dtype=float).round(6).tolist(),
        "dn_cell": np.asarray(item.dn_cell, dtype=float).round(6).tolist(),
        "up_a": float(item.up_a), "up_b": float(item.up_b), "up_gamma": float(item.up_gamma),
        "dn_a": float(item.dn_a), "dn_b": float(item.dn_b), "dn_gamma": float(item.dn_gamma),
        "mean_a": float(item.mean_a), "mean_b": float(item.mean_b), "mean_gamma": float(item.mean_gamma),
        "rate_a": float(item.rate_a), "rate_b": float(item.rate_b), "delta_gamma": float(item.delta_gamma),
        "up_cells": int(item.up_cells), "dn_cells": int(item.dn_cells),
        "up_atoms": int(item.up_atoms), "dn_atoms": int(item.dn_atoms), "n_atoms": int(item.n_atoms),
        "twist_deg": float(twist_deg),
    }


def _procrustes_angle(source: Sequence[np.ndarray], target: Sequence[np.ndarray]) -> float:
    """求平面旋转角 θ（弧度）使 R(θ)·source ≈ target（最小二乘）。"""
    num = 0.0
    den = 0.0
    for v, w in zip(source, target):
        vx, vy = float(v[0]), float(v[1])
        wx, wy = float(w[0]), float(w[1])
        num += vx * wy - vy * wx
        den += vx * wx + vy * wy
    return math.atan2(num, den)


def _twist_between(up_cell: np.ndarray, dn_cell: np.ndarray) -> float:
    """DN 超胞相对 UP 超胞的最优对齐旋转角（度，(-180, 180]）。"""
    targets = [np.asarray(up_cell[0], dtype=float), np.asarray(up_cell[1], dtype=float)]
    sources = [np.asarray(dn_cell[0], dtype=float), np.asarray(dn_cell[1], dtype=float)]
    angle = math.degrees(_procrustes_angle(sources, targets))
    while angle <= -180:
        angle += 360
    while angle > 180:
        angle -= 360
    return angle


def find_lattice_matches(
    up_atoms: Atoms,
    dn_atoms: Atoms,
    k: int = 4,
    max_length: float = 12.0,
    angle_min: float = 25.0,
    angle_max: float = 155.0,
    length_tol: float = 0.05,
    angle_tol: float = 5.0,
    max_results: int = 200,
    up_matrix: Sequence[Sequence[float]] | None = None,
    dn_matrix: Sequence[Sequence[float]] | None = None,
    progress=None,
) -> dict[str, Any]:
    """遍历 UP/DN 的面内晶格矢量组合并配对，返回按总原子数升序排列的匹配候选。"""
    up = canonical_layer(up_atoms)
    dn = canonical_layer(dn_atoms)
    params = lattice_match.MatchingParams(
        length_tol=float(length_tol), angle_tol=float(angle_tol), max_length=float(max_length),
        angle_min=float(angle_min), angle_max=float(angle_max), k=max(1, int(k)),
    )
    if max_results:
        lattice_match.MAX_RESULTS = int(max_results)
    outcome = lattice_match.run_matching(
        up, dn, params,
        up_matrix=up_matrix or lattice_match.IDENTITY3,
        dn_matrix=dn_matrix or lattice_match.IDENTITY3,
        up_name="UP", dn_name="DN", progress=progress,
    )
    matches = []
    for i, item in enumerate(outcome.results):
        twist = _twist_between(item.up_cell, item.dn_cell)
        matches.append(_serialize_match(item, i + 1, twist))
    return {
        "matches": matches,
        "params": outcome.params,
        "total": int(outcome.total),
        "truncated": bool(outcome.truncated),
        "elapsed": float(outcome.elapsed),
        "up": {"a": outcome.up_summary["a"], "b": outcome.up_summary["b"], "gamma": outcome.up_summary["gamma"],
               "atoms": outcome.up_summary["atoms"]},
        "dn": {"a": outcome.dn_summary["a"], "b": outcome.dn_summary["b"], "gamma": outcome.dn_summary["gamma"],
               "atoms": outcome.dn_summary["atoms"]},
        "report": lattice_match.render_report(outcome),
    }


# --------------------------------------------------------------------------- #
# 3) 按匹配结果构建异质结（超胞 + 旋转对齐 + 共格应变 + 堆叠）
# --------------------------------------------------------------------------- #
def _supercell_matrix2(matrix2: Any) -> list[list[int]]:
    m = np.asarray(matrix2, dtype=int)
    if m.shape != (2, 2):
        raise ValueError("UP/DN 旋转矩阵需为 2×2 整数矩阵")
    return [[int(m[0, 0]), int(m[0, 1]), 0], [int(m[1, 0]), int(m[1, 1]), 0], [0, 0, 1]]


def build_from_match(
    up_atoms: Atoms,
    dn_atoms: Atoms,
    match: dict[str, Any] | None = None,
    match_index: int = 1,
    k: int = 4,
    max_length: float = 12.0,
    angle_min: float = 25.0,
    angle_max: float = 155.0,
    length_tol: float = 0.05,
    angle_tol: float = 5.0,
    gap: float = 2.5,
    vacuum: float = 18.0,
    strain: str = "average",
    shift: Sequence[float] = (0.0, 0.0),
    fix_bottom_layers: int = 0,
    up_matrix: Sequence[Sequence[float]] | None = None,
    dn_matrix: Sequence[Sequence[float]] | None = None,
    max_atoms: int = 20000,
) -> tuple[Atoms, dict[str, Any]]:
    """按一组晶格匹配结果构建异质结。

    match 为空时按参数重新搜索并取第 match_index 个（1-based）。UP 在下、DN 在上。
    strain: 'average' 两层共格应变到平均晶格；'substrate' 以旋转后的 UP 超胞为准；
            'overlayer' 以旋转后的 DN 超胞为准。
    shift: DN 层相对 UP 层在参考晶胞中的分数平移 (sx, sy)。
    """
    strain = (strain or "average").lower()
    if strain not in ("average", "substrate", "overlayer"):
        raise ValueError("strain 模式只能是 average / substrate / overlayer")
    if match is None:
        found = find_lattice_matches(
            up_atoms, dn_atoms, k=k, max_length=max_length, angle_min=angle_min, angle_max=angle_max,
            length_tol=length_tol, angle_tol=angle_tol, max_results=max(30, int(match_index) + 5),
            up_matrix=up_matrix, dn_matrix=dn_matrix,
        )
        matches = found["matches"]
        if not matches:
            raise ValueError("没有找到满足条件的晶格匹配，请放宽失配率 / 角度上限或增大 k")
        if not (1 <= int(match_index) <= len(matches)):
            raise ValueError(f"匹配序号 {match_index} 超出范围（共 {len(matches)} 个）")
        match = matches[int(match_index) - 1]
    up_layer = canonical_layer(up_atoms)
    dn_layer = canonical_layer(dn_atoms)
    m_up = _supercell_matrix2(match["up_matrix"])
    m_dn = _supercell_matrix2(match["dn_matrix"])

    def _expand(layer: Atoms, matrix2: list[list[int]]) -> Atoms:
        # 用 2×2 面内矩阵扩胞（c 方向不变），并转到统一取向
        expanded = apply_lattice_matrix(layer, matrix2, max_atoms=max_atoms)
        expanded = copy_atoms(expanded)
        return expanded

    up_sc = _expand(up_layer, m_up)
    dn_sc = _expand(dn_layer, m_dn)
    # 展开后保持 c 沿 z（apply_lattice_matrix 不混合 c，所以仍沿 z），并居中
    up_sc = center_slab(up_sc)
    dn_sc = center_slab(dn_sc)
    up_a_vec, up_b_vec = _inplane_vectors(up_sc)
    dn_a_vec, dn_b_vec = _inplane_vectors(dn_sc)
    # 目标参考晶格
    mean_a = float(match.get("mean_a") or 0.5 * (np.linalg.norm(up_a_vec) + np.linalg.norm(dn_a_vec)))
    mean_b = float(match.get("mean_b") or 0.5 * (np.linalg.norm(up_b_vec) + np.linalg.norm(dn_b_vec)))
    mean_gamma = float(match.get("mean_gamma") or 0.5 * (_describe_ab(up_a_vec, up_b_vec)["gamma"] + _describe_ab(dn_a_vec, dn_b_vec)["gamma"]))
    gamma_rad = math.radians(mean_gamma)
    target_a = np.array([mean_a, 0.0, 0.0])
    target_b = np.array([mean_b * math.cos(gamma_rad), mean_b * math.sin(gamma_rad), 0.0])

    def _canonical_pair(a_vec: np.ndarray, b_vec: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        theta = -math.atan2(float(a_vec[1]), float(a_vec[0]))
        c, s = math.cos(theta), math.sin(theta)
        rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        return rot @ a_vec, rot @ b_vec

    if strain == "substrate":
        target_a, target_b = _canonical_pair(up_a_vec, up_b_vec)
        target_a, target_b = target_a.copy(), target_b.copy()
    elif strain == "overlayer":
        target_a, target_b = _canonical_pair(dn_a_vec, dn_b_vec)
        target_a, target_b = target_a.copy(), target_b.copy()
    target_desc = _describe_ab(target_a, target_b)

    def _align_and_strain(layer: Atoms) -> tuple[Atoms, float, float]:
        a_vec, b_vec = _inplane_vectors(layer)
        theta = _procrustes_angle([a_vec, b_vec], [target_a, target_b])
        rotated = _rotate_z(layer, math.degrees(theta))
        a_rot, b_rot = _inplane_vectors(rotated)
        old_basis = np.vstack([a_rot[:2], b_rot[:2]])
        new_basis = np.vstack([target_a[:2], target_b[:2]])
        old_inv = np.linalg.inv(old_basis)
        positions = np.asarray(rotated.positions, dtype=float).copy()
        uv = positions[:, :2] @ old_inv  # 行向量：xy = uv @ basis → uv = xy @ basis^{-1}
        positions[:, :2] = uv @ new_basis
        result = copy_atoms(rotated)
        cell = np.asarray(result.cell.array, dtype=float)
        cell[0] = target_a
        cell[1] = target_b
        result.set_cell(cell, scale_atoms=False)
        result.set_positions(positions, apply_constraint=False)
        eps = max(abs(target_desc["a"] - float(np.linalg.norm(a_vec))) / float(np.linalg.norm(a_vec)),
                  abs(target_desc["b"] - float(np.linalg.norm(b_vec))) / float(np.linalg.norm(b_vec)))
        return result, math.degrees(theta), eps

    up_fit, up_rot, up_eps = _align_and_strain(up_sc)
    dn_fit, dn_rot, dn_eps = _align_and_strain(dn_sc)
    # 分数坐标取模，保证在共同晶胞内
    for layer in (up_fit, dn_fit):
        frac = np.asarray(layer.get_scaled_positions(wrap=False), dtype=float)
        frac[:, :2] = frac[:, :2] - np.floor(frac[:, :2])
        layer.set_positions(frac @ np.asarray(layer.cell.array, dtype=float), apply_constraint=False)
    # DN 层平移
    sx, sy = [float(v) for v in (list(shift) + [0.0, 0.0])[:2]]
    if abs(sx) > 1e-12 or abs(sy) > 1e-12:
        frac = np.asarray(dn_fit.get_scaled_positions(wrap=False), dtype=float)
        frac[:, 0] = (frac[:, 0] + sx) % 1.0
        frac[:, 1] = (frac[:, 1] + sy) % 1.0
        dn_fit.set_positions(frac @ np.asarray(dn_fit.cell.array, dtype=float), apply_constraint=False)

    up_thick, up_zmin = _layer_thickness_z(up_fit)
    dn_thick, dn_zmin = _layer_thickness_z(dn_fit)
    vacuum = float(vacuum)
    gap = float(gap)
    if vacuum < 0 or gap < 0:
        raise ValueError("真空层与层间距不能为负")
    total_c = vacuum + up_thick + gap + dn_thick
    up_pos = np.asarray(up_fit.positions, dtype=float).copy()
    dn_pos = np.asarray(dn_fit.positions, dtype=float).copy()
    up_pos[:, 2] = up_pos[:, 2] - up_zmin + vacuum / 2.0
    dn_pos[:, 2] = dn_pos[:, 2] - dn_zmin + vacuum / 2.0 + up_thick + gap
    cell = np.vstack([target_a, target_b, [0.0, 0.0, total_c]])
    symbols = list(up_fit.get_chemical_symbols()) + list(dn_fit.get_chemical_symbols())
    positions = np.vstack([up_pos, dn_pos])
    mask = np.concatenate([fixed_mask(up_fit), fixed_mask(dn_fit)])
    if int(fix_bottom_layers) > 0:
        groups = layer_groups(up_fit, axis="c")
        for group in groups[: int(fix_bottom_layers)]:
            mask[group] = True
    result = Atoms(symbols=symbols, positions=positions, cell=cell, pbc=True)
    set_fixed_mask(result, mask)
    result.info["kind"] = "heterostructure"
    result, _ = sorted_for_vasp(result)
    rel_twist = dn_rot - up_rot
    while rel_twist <= -180:
        rel_twist += 360
    while rel_twist > 180:
        rel_twist -= 360
    info = {
        "match_index": int(match.get("index", match_index)),
        "up_matrix": match["up_matrix"],
        "dn_matrix": match["dn_matrix"],
        "n_atoms": len(result),
        "up_atoms": len(up_fit),
        "dn_atoms": len(dn_fit),
        "up_cells": int(match.get("up_cells", abs(int(round(np.linalg.det(np.asarray(match["up_matrix"], dtype=float))))))),
        "dn_cells": int(match.get("dn_cells", abs(int(round(np.linalg.det(np.asarray(match["dn_matrix"], dtype=float))))))),
        "up_rotation_deg": up_rot,
        "dn_rotation_deg": dn_rot,
        "twist_deg": rel_twist,
        "strain": strain,
        "up_strain_eps": up_eps,
        "dn_strain_eps": dn_eps,
        "rate_a": float(match.get("rate_a", 0.0)),
        "rate_b": float(match.get("rate_b", 0.0)),
        "delta_gamma": float(match.get("delta_gamma", 0.0)),
        "target": {"a": target_desc["a"], "b": target_desc["b"], "gamma": target_desc["gamma"]},
        "c_length": float(total_c),
        "total_thickness": float(up_thick + gap + dn_thick),
        "vacuum": vacuum,
        "gap": gap,
        "shift": [sx, sy],
        "warnings": [w for w in [
            f"UP 超胞共格应变 {up_eps:.2%} 较大" if up_eps > 0.05 else "",
            f"DN 超胞共格应变 {dn_eps:.2%} 较大" if dn_eps > 0.05 else "",
        ] if w],
    }
    return result, info
