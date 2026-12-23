"""过渡态插点（NEB images）：线性插值与 IDPP（pymatgen IDPPSolver）。"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from ase import Atoms
from scipy.optimize import linear_sum_assignment

from .io import atoms_to_poscar, atoms_to_structure, copy_atoms, fixed_mask, set_fixed_mask, structure_to_atoms


def _pbc_disp_matrix(initial: Atoms, final_positions: np.ndarray) -> np.ndarray:
    """initial 与 final 原子两两之间的最小镜像距离矩阵 (N, N)。"""
    cell = np.asarray(initial.cell.array, dtype=float)
    frac_i = np.asarray(initial.get_scaled_positions(wrap=False), dtype=float)
    frac_f = np.linalg.solve(cell.T, np.asarray(final_positions, dtype=float).T).T
    pbc = np.asarray(initial.pbc, dtype=bool)
    delta = frac_f[None, :, :] - frac_i[:, None, :]
    if pbc.any():
        delta[:, :, pbc] -= np.round(delta[:, :, pbc])
    cart = delta @ cell
    return np.linalg.norm(cart, axis=-1)


def match_atom_order(initial: Atoms, final: Atoms) -> Atoms:
    """在相同元素内重排 final 的原子顺序，使其与 initial 的原子顺序最小位移匹配。"""
    if len(initial) != len(final):
        raise ValueError(f"初态与末态原子数不同（{len(initial)} vs {len(final)}），无法插点")
    sym_i = initial.get_chemical_symbols()
    sym_f = final.get_chemical_symbols()
    if sorted(sym_i) != sorted(sym_f):
        raise ValueError("初态与末态的化学组成不同，无法插点")
    dist = _pbc_disp_matrix(initial, np.asarray(final.positions, dtype=float))
    permutation = list(range(len(final)))
    for element in dict.fromkeys(sym_i):
        idx_i = [i for i, s in enumerate(sym_i) if s == element]
        idx_f = [j for j, s in enumerate(sym_f) if s == element]
        cost = dist[np.ix_(idx_i, idx_f)]
        rows, cols = linear_sum_assignment(cost)
        for r, c in zip(rows, cols):
            permutation[idx_i[int(r)]] = idx_f[int(c)]
    reordered = final[permutation]
    reordered.set_cell(final.cell, scale_atoms=False)
    reordered.set_pbc(final.pbc)
    return reordered


def _mic_displacement(from_positions: np.ndarray, to_positions: np.ndarray, cell: np.ndarray, pbc: np.ndarray) -> np.ndarray:
    """从 from 到 to 的逐原子最小镜像位移（笛卡尔向量）。"""
    inv_cell = np.linalg.inv(cell)
    frac_a = np.asarray(from_positions, dtype=float) @ inv_cell
    frac_b = np.asarray(to_positions, dtype=float) @ inv_cell
    delta = frac_b - frac_a
    for axis in range(3):
        if pbc[axis]:
            delta[:, axis] -= np.round(delta[:, axis])
    return delta @ cell


def _make_continuous(frames: list[Atoms], initial: Atoms, final_matched: Atoms) -> list[Atoms]:
    """让插点轨迹在周期边界下保持连续：首末帧取与相邻帧连续的最小镜像（与输入结构仅差晶格平移）。"""
    if len(frames) < 2:
        return frames
    cell = np.asarray(initial.cell.array, dtype=float)
    pbc = np.asarray(initial.pbc, dtype=bool)
    first = copy_atoms(initial)
    first.info = {"kind": "neb_image", "image_index": 0}
    frames = list(frames)
    frames[0] = first
    prev = np.asarray(frames[-2].positions, dtype=float)
    delta = _mic_displacement(prev, np.asarray(final_matched.positions, dtype=float), cell, pbc)
    last = copy_atoms(final_matched)
    last.set_positions(prev + delta, apply_constraint=False)
    last.info = {"kind": "neb_image", "image_index": len(frames) - 1}
    frames[-1] = last
    for k, frame in enumerate(frames):
        frame.info = {"kind": "neb_image", "image_index": k}
    return frames


def linear_interpolate(initial: Atoms, final: Atoms, nimages: int = 4) -> list[Atoms]:
    """最小镜像线性插值：返回 nimages+2 帧（含初末态）。"""
    final_matched = match_atom_order(initial, final)
    cell = np.asarray(initial.cell.array, dtype=float)
    frac_i = np.asarray(initial.get_scaled_positions(wrap=False), dtype=float)
    frac_f = np.asarray(final_matched.get_scaled_positions(wrap=False), dtype=float)
    pbc = np.asarray(initial.pbc, dtype=bool)
    delta = frac_f - frac_i
    for axis in range(3):
        if pbc[axis]:
            delta[:, axis] -= np.round(delta[:, axis])
    frames: list[Atoms] = []
    nimages = int(nimages)
    for k in range(nimages + 2):
        t = k / (nimages + 1)
        frac = frac_i + t * delta
        positions = frac @ cell
        frame = Atoms(symbols=initial.get_chemical_symbols(), positions=positions, cell=cell, pbc=initial.pbc)
        frame.info = {"kind": "neb_image", "image_index": k}
        frames.append(frame)
    return _make_continuous(frames, initial, final_matched)


def idpp_interpolate(
    initial: Atoms,
    final: Atoms,
    nimages: int = 4,
    sort_tol: float = 1.0,
    maxiter: int = 5000,
    tol: float = 1e-5,
    gtol: float = 1e-3,
) -> list[Atoms]:
    """pymatgen IDPPSolver 的 IDPP 插值（保持初末态原子顺序一致后调用）。"""
    from pymatgen.analysis.diffusion.neb.pathfinder import IDPPSolver

    final_matched = match_atom_order(initial, final)
    init_struct = atoms_to_structure(initial)
    final_struct = atoms_to_structure(final_matched)
    solver = IDPPSolver.from_endpoints(
        endpoints=[init_struct, final_struct], nimages=int(nimages), sort_tol=float(sort_tol)
    )
    new_path = solver.run(maxiter=int(maxiter), tol=float(tol), gtol=float(gtol), step_size=0.05, max_disp=0.05, spring_const=5.0)
    frames: list[Atoms] = []
    for k, structure in enumerate(new_path):
        frame = structure_to_atoms(structure)
        frame.pbc = True
        frames.append(frame)
    return _make_continuous(frames, initial, final_matched)


def interpolate_neb(
    initial: Atoms,
    final: Atoms,
    nimages: int = 4,
    method: str = "idpp",
    sort_tol: float = 1.0,
) -> dict[str, Any]:
    """构建 NEB 插点结构，返回 {'frames': [...], 'nimages': n, 'method': ..., 'note': ...}。"""
    nimages = max(1, min(64, int(nimages)))
    method = (method or "idpp").strip().lower()
    if method not in ("idpp", "linear", "linear_interpolate", "idpp_interpolate"):
        raise ValueError("插点方法只能是 idpp 或 linear")
    note = ""
    if method.startswith("idpp"):
        try:
            frames = idpp_interpolate(initial, final, nimages=nimages, sort_tol=sort_tol)
            used = "idpp"
        except Exception as exc:  # noqa: BLE001
            frames = linear_interpolate(initial, final, nimages=nimages)
            used = "linear"
            note = f"IDPP 不可用或失败，已回退线性插值：{exc}"
    else:
        frames = linear_interpolate(initial, final, nimages=nimages)
        used = "linear"
    if len(frames) != nimages + 2:
        # 某些求解器可能少/多一帧，统一保证帧数
        note = (note + f"；求解器返回 {len(frames)} 帧（期望 {nimages + 2}）").strip("；")
    # 所有插点帧沿用初态的固定原子标记（Selective dynamics），方便直接用于 VASP NEB 计算
    initial_mask = fixed_mask(initial)
    if initial_mask.any():
        for frame in frames:
            if len(frame) == len(initial_mask):
                set_fixed_mask(frame, initial_mask)
    return {
        "frames": frames,
        "nimages": nimages,
        "image_count": len(frames),
        "method": used,
        "note": note,
    }


def write_neb_images(frames: list[Atoms], out_dir: str | Path, comment_prefix: str = "NEB image") -> list[Path]:
    """写出 00/POSCAR … NN/POSCAR 目录结构，返回写出的文件路径列表。"""
    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    width = max(2, len(str(len(frames) - 1)))
    for k, frame in enumerate(frames):
        image_dir = target_dir / f"{k:0{width}d}"
        image_dir.mkdir(parents=True, exist_ok=True)
        path = image_dir / "POSCAR"
        path.write_text(atoms_to_poscar(frame, comment=f"{comment_prefix} {k:0{width}d}"), encoding="utf-8")
        written.append(path)
    return written
