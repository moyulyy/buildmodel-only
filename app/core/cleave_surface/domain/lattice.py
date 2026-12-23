"""Lattice operations shared by the GUI and CLI.

Everything here follows the Material Studio semantics:

* **Redefine Lattice** — new vectors are integer linear combinations of the old
  ones.  For a surface this is a 2×2 matrix acting on U/V; for a crystal it is
  a 3×3 matrix acting on A/B/C.
* **Supercell** — independent U/V (surface) or A/B/C (crystal) ranges, i.e. a
  diagonal integer matrix.
* **Rotate Lattice** — a rigid rotation of the lattice vectors (and the atoms)
  around a chosen axis.  Lattice parameters are unchanged; only the
  orientation in Cartesian space changes.

The module deliberately has no Qt dependency.
"""
from __future__ import annotations

import math

import numpy as np
from ase import Atoms
from ase.build import make_supercell

from .errors import LatticeError




def as_int_triple(values, name: str = "Miller 指数 (h k l)") -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    if arr.shape != (3,) or not np.isfinite(arr).all():
        raise LatticeError(f"{name} 必须是三个有限整数。")
    rounded = np.rint(arr)
    if not np.allclose(arr, rounded, atol=1e-9):
        raise LatticeError(f"{name} 必须是整数。")
    return rounded.astype(int)


def as_int_matrix(matrix, name: str = "晶格变换矩阵", shape=(3, 3)) -> np.ndarray:
    arr = np.asarray(matrix, dtype=float)
    rows, columns = shape
    if arr.shape != shape or not np.isfinite(arr).all():
        raise LatticeError(f"{name} 必须是 {rows}×{columns} 的整数矩阵。")
    rounded = np.rint(arr)
    if not np.allclose(arr, rounded, atol=1e-9):
        raise LatticeError(f"{name} 必须是整数（新矢量只能是旧格矢的整数线性组合）。")
    result = rounded.astype(int)
    if abs(int(round(float(np.linalg.det(result))))) == 0:
        raise LatticeError("晶格变换矩阵的行列式不能为 0。")
    return result


def _require_cell(atoms: Atoms) -> np.ndarray:
    cell = np.asarray(atoms.cell.array, dtype=float)
    if cell.shape != (3, 3) or abs(float(np.linalg.det(cell))) < 1e-8:
        raise LatticeError("结构需要三个线性无关的晶胞矢量。")
    return cell


def lattice_parameters(source) -> dict:
    """Return ``a, b, c, alpha, beta, gamma`` and the cell volume."""
    cell = np.asarray(source.cell.array if isinstance(source, Atoms) else source, dtype=float)
    if cell.shape != (3, 3) or abs(float(np.linalg.det(cell))) < 1e-8:
        raise LatticeError("晶胞必须是三个线性无关的矢量。")
    a, b, c = cell[0], cell[1], cell[2]

    def length(vector) -> float:
        return float(np.linalg.norm(vector))

    def angle(u, v) -> float:
        cosine = float(u @ v) / (length(u) * length(v))
        return math.degrees(math.acos(max(-1.0, min(1.0, cosine))))

    return {
        "a": length(a), "b": length(b), "c": length(c),
        "alpha": angle(b, c), "beta": angle(a, c), "gamma": angle(a, b),
        "volume": abs(float(np.linalg.det(cell))),
    }


def reduced_lattice_matrix(source) -> np.ndarray:
    """Integer matrix that maps the input cell to its Niggli-reduced cell."""
    from pymatgen.core import Lattice

    cell = np.asarray(source.cell.array if isinstance(source, Atoms) else source, dtype=float)
    if cell.shape != (3, 3) or abs(float(np.linalg.det(cell))) < 1e-8:
        raise LatticeError("晶胞必须是三个线性无关的矢量。")
    try:
        reduced = np.asarray(Lattice(cell).get_niggli_reduced_lattice().matrix, dtype=float)
    except Exception as error:                            # noqa: BLE001
        raise LatticeError(f"无法约化该晶胞：{error}") from error
    matrix = np.rint(reduced @ np.linalg.inv(cell)).astype(int)
    if not np.allclose(matrix @ cell, reduced, atol=1e-6):
        raise LatticeError("约化胞不是原晶格的整数变换，已中止。")
    return matrix


def _apply_supercell(atoms: Atoms, matrix: np.ndarray) -> Atoms:
    try:
        result = make_supercell(atoms, matrix)
    except Exception as error:                            # noqa: BLE001
        raise LatticeError(f"无法应用晶格变换：{error}") from error
    result.info.update(atoms.info)
    return result


def transform_lattice(atoms: Atoms, matrix) -> Atoms:
    """``new_cell = M @ old_cell`` (integer 3×3 matrix)."""
    if not isinstance(atoms, Atoms) or len(atoms) == 0:
        raise LatticeError("需要非空的体相结构。")
    _require_cell(atoms)
    matrix = as_int_matrix(matrix)
    result = _apply_supercell(atoms, matrix)
    result.info["lattice_transform"] = matrix.tolist()
    return result


def supercell_crystal(atoms: Atoms, ranges) -> Atoms:
    """Create an A/B/C supercell (MS *Supercell* for a crystal)."""
    ranges = as_int_triple(ranges, "Supercell range")
    if np.any(ranges < 1):
        raise LatticeError("Supercell range 必须是正整数。")
    return transform_lattice(atoms, np.diag(ranges))


def surface_cell_matrix(matrix) -> np.ndarray:
    """Pad a 2×2 U/V matrix with ``[0, 0, 1]`` (the normal W is unchanged)."""
    matrix = as_int_matrix(matrix, "表面网格变换矩阵", shape=(2, 2))
    full = np.zeros((3, 3), dtype=int)
    full[:2, :2] = matrix
    full[2, 2] = 1
    return full


def transform_surface(slab: Atoms, matrix) -> Atoms:
    """Redefine the surface U/V basis; W, thickness and vacuum are unchanged."""
    if not isinstance(slab, Atoms) or len(slab) == 0:
        raise LatticeError("需要非空的表面结构。")
    _require_cell(slab)
    full = surface_cell_matrix(matrix)
    result = _apply_supercell(slab, full)
    result.info["surface_redefine"] = full[:2, :2].tolist()
    return result


def supercell_surface(slab: Atoms, u: int, v: int) -> Atoms:
    """Repeat the surface cell ``u`` times along U and ``v`` times along V."""
    u, v = int(u), int(v)
    if u < 1 or v < 1:
        raise LatticeError("Supercell range 必须是正整数。")
    return transform_surface(slab, [[u, 0], [0, v]])


def redefine_surface_preview(slab: Atoms, matrix) -> dict:
    """MS-style preview for a 2×2 U/V Redefine Lattice operation."""
    matrix = as_int_matrix(matrix, "表面变换矩阵", shape=(2, 2))
    cell = np.asarray(slab.cell.array, dtype=float)
    old = cell[:2]
    new = matrix @ old
    length_u, length_v = float(np.linalg.norm(new[0])), float(np.linalg.norm(new[1]))
    cosine = float(new[0] @ new[1]) / (length_u * length_v)
    return {
        "matrix": matrix.tolist(),
        "u": length_u,
        "v": length_v,
        "gamma": math.degrees(math.acos(max(-1.0, min(1.0, cosine)))),
        "factor": abs(int(round(float(np.linalg.det(matrix))))),
        "old_u": float(np.linalg.norm(old[0])),
        "old_v": float(np.linalg.norm(old[1])),
    }


def redefine_crystal_preview(atoms: Atoms, matrix) -> dict:
    """MS-style preview for a 3×3 A/B/C Redefine Lattice operation."""
    matrix = as_int_matrix(matrix)
    cell = np.asarray(atoms.cell.array, dtype=float)
    new_cell = matrix @ cell
    params = lattice_parameters(new_cell)
    old_volume = abs(float(np.linalg.det(cell)))
    return {
        "matrix": matrix.tolist(),
        "parameters": params,
        "factor": abs(int(round(float(np.linalg.det(matrix))))),
        "old_volume": old_volume,
    }


def _rotation_matrix(axis, angle_deg: float) -> np.ndarray:
    angle = math.radians(float(angle_deg))
    if not math.isfinite(angle):
        raise LatticeError("旋转角必须是有限数值。")
    axis = np.asarray(axis, dtype=float)
    if axis.shape != (3,) or not np.isfinite(axis).all():
        raise LatticeError("旋转轴必须是三维矢量。")
    norm = float(np.linalg.norm(axis))
    if norm < 1e-12:
        raise LatticeError("旋转轴不能为零。")
    x, y, z = axis / norm
    c, s = math.cos(angle), math.sin(angle)
    return np.array([
        [c + x * x * (1 - c), x * y * (1 - c) - z * s, x * z * (1 - c) + y * s],
        [y * x * (1 - c) + z * s, c + y * y * (1 - c), y * z * (1 - c) - x * s],
        [z * x * (1 - c) - y * s, z * y * (1 - c) + x * s, c + z * z * (1 - c)],
    ])


def resolve_axis(atoms: Atoms, axis) -> np.ndarray:
    """Resolve ``a/b/c/X/Y/Z/normal`` (or a 3-vector) to a unit axis."""
    if isinstance(axis, str):
        key = axis.strip().lower()
        cell = np.asarray(atoms.cell.array, dtype=float)
        if key in ("x", "y", "z"):
            return {"x": np.array([1.0, 0, 0]), "y": np.array([0, 1.0, 0]),
                    "z": np.array([0, 0, 1.0])}[key]
        if key in ("a", "b", "c"):
            return cell["abc".index(key)]
        if key in ("normal", "surface", "surface_normal", "n"):
            normal = np.cross(cell[0], cell[1])
            return normal if np.linalg.norm(normal) > 1e-12 else cell[2]
        raise LatticeError(f"未知的旋转轴：{axis}")
    return np.asarray(axis, dtype=float)


def rotate_lattice(atoms: Atoms, axis="c", angle_deg: float = 0.0, center: bool = True) -> Atoms:
    """Rotate lattice vectors and coordinates rigidly around ``axis``.

    The lattice parameters (lengths/angles/volume) are invariant; only the
    orientation changes.  For a slab, rotating around the surface normal changes
    the U/V direction in Cartesian space while keeping the periodic cell.
    """
    if not isinstance(atoms, Atoms) or len(atoms) == 0:
        raise LatticeError("需要非空的结构。")
    _require_cell(atoms)
    rotation = _rotation_matrix(resolve_axis(atoms, axis), angle_deg)
    cell = np.asarray(atoms.cell.array, dtype=float)
    positions = np.asarray(atoms.positions, dtype=float)
    pivot = positions.mean(axis=0) if center else np.zeros(3)
    result = atoms.copy()
    result.set_cell(cell @ rotation.T, scale_atoms=False)
    result.set_positions((positions - pivot) @ rotation.T + pivot, apply_constraint=False)
    result.info["rotation"] = {
        "axis": np.asarray(resolve_axis(atoms, axis), dtype=float).tolist(),
        "angle": float(angle_deg),
        "center": bool(center),
    }
    return result


def orient_atoms(atoms: Atoms, mode: str = "v_along_y") -> Atoms:
    """Rotate to a standard Cartesian orientation without changing the cell.

    ``v_along_y``  : V (b) along +Y, U (a) in the XY plane.
    ``a_along_x``  : A along +X, B in the XY plane.
    ``none``       : unchanged.
    """
    if mode == "none":
        return atoms.copy()
    if mode not in ("v_along_y", "a_along_x"):
        raise LatticeError(f"未知的取向标准：{mode}")
    if len(atoms) == 0:
        raise LatticeError("结构为空，无法调整取向。")
    cell = np.asarray(atoms.cell.array, dtype=float)
    a, b = cell[0], cell[1]
    if mode == "v_along_y":
        e_y = b / np.linalg.norm(b)
        normal = np.cross(a, b)
        e_z = normal / np.linalg.norm(normal)
        e_x = np.cross(e_y, e_z)
        e_x /= np.linalg.norm(e_x)
    else:
        e_x = a / np.linalg.norm(a)
        e_y = b - (b @ e_x) * e_x
        e_y /= np.linalg.norm(e_y)
        e_z = np.cross(e_x, e_y)
    rotation = np.array([e_x, e_y, e_z])
    result = atoms.copy()
    result.set_positions(np.asarray(atoms.positions, dtype=float) @ rotation.T, apply_constraint=False)
    result.set_cell(cell @ rotation.T, scale_atoms=False)
    return result


def rotation_preview(atoms: Atoms, axis="c", angle_deg: float = 0.0) -> dict:
    """Return before/after parameters; they must be invariant."""
    before = lattice_parameters(atoms)
    after = lattice_parameters(rotate_lattice(atoms, axis, angle_deg))
    return {"before": before, "after": after}
