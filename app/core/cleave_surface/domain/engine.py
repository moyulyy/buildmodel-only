"""Slab generation backed by **pymatgen** (`pymatgen.core.surface.SlabGenerator`).

这一层把“选胞 + 定向 + 切出 slab”完全交给第三方库 pymatgen，不再自己实现表面矢量的
选取约定。项目其余部分（可视化、加帽、导出、界面）保持独立。

参数语义（与 Material Studio 的 Cleave Surface 对应）::

    (h k l)     切面指数
    thickness   slab 厚度（Å）。传给 pymatgen 的 ``min_slab_size``。
                实际厚度为整数个表面周期：ceil(thickness / H) * H（H 为一个周期沿法向的高）
    top         顶部切面的分数坐标（0..1）。传给 pymatgen 的 ``get_slab(shift=...)``，
                控制**表面终端**（暴露哪一层原子）
    vacuum      真空层厚度（Å）。传给 ``min_vacuum_size``

参考：Ong et al., *Computational Materials Science* 68 (2013) 314–319;
pymatgen ``SlabGenerator`` 文档。
"""
from __future__ import annotations

import math

import numpy as np
from ase import Atoms

from pymatgen.core import Structure
from pymatgen.core.surface import SlabGenerator

from .errors import SlabError




def _as_int_triple(values, name="Miller 指数 (h k l)") -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    if arr.shape != (3,) or not np.isfinite(arr).all():
        raise SlabError(f"{name} 必须是三个有限整数。")
    rounded = np.rint(arr)
    if not np.allclose(arr, rounded, atol=1e-9):
        raise SlabError(f"{name} 必须是整数。")
    return rounded.astype(int)


def _to_structure(atoms: Atoms) -> Structure:
    cell = np.asarray(atoms.cell.array, dtype=float)
    if cell.shape != (3, 3) or abs(float(np.linalg.det(cell))) < 1e-8:
        raise SlabError("体相结构需要三个线性无关的晶胞矢量。")
    return Structure(
        lattice=cell,
        species=list(atoms.get_chemical_symbols()),
        coords=np.asarray(atoms.get_scaled_positions(), dtype=float),
        coords_are_cartesian=False,
    )


def _make_generator(atoms, indices, thickness, vacuum) -> SlabGenerator:
    structure = _to_structure(atoms)
    return SlabGenerator(
        structure,
        tuple(int(v) for v in _as_int_triple(indices)),
        min_slab_size=float(thickness),
        min_vacuum_size=float(vacuum),
        primitive=False,          # 保留输入的（通常是惯用）晶胞，与 VASP 惯例一致
        center_slab=True,
        # Keep the slab in the input lattice orientation: the MS mesh is
        # expressed in bulk fractional coordinates, so rebasing is exact.
        reorient_lattice=False,
    )


def _slab_to_ase(slab) -> Atoms:
    result = Atoms(
        symbols=[site.species_string for site in slab],
        positions=np.asarray(slab.cart_coords, dtype=float),
        cell=np.asarray(slab.lattice.matrix, dtype=float),
        pbc=(True, True, True),
    )
    return result


def orthogonal_slab_cell(atoms: Atoms, vacuum: float) -> tuple[Atoms, float]:
    """把 slab 晶胞正交化：保持面内 (a, b)，令 ``c`` 沿表面法向 ⟂ ab。

    pymatgen 生成的 slab 晶胞可能是个斜胞（``c`` 沿笛卡尔 z，但 ``ab`` 面倾斜），
    这会让真空层沿法向不均匀。这里重新构造一个正交胞
    ``cell = [a, b, (thickness + vacuum) · n̂]``，其中 ``n̂ = a×b``，
    并把原子按 (面内分数坐标, 法向坐标) 重新摆放、沿法向居中。

    返回 ``(slab, thickness)``；``thickness`` 为 slab 沿法向的实际厚度（Å）。
    """
    a = np.asarray(atoms.cell[0], dtype=float)
    b = np.asarray(atoms.cell[1], dtype=float)
    normal = np.cross(a, b)
    norm = float(np.linalg.norm(normal))
    if norm < 1e-12:
        return atoms.copy(), 0.0
    n_hat = normal / norm

    gram = np.array([[a @ a, a @ b], [a @ b, b @ b]])
    gram_inv = np.linalg.inv(gram)
    positions = np.asarray(atoms.positions, dtype=float)
    uv = (positions @ np.array([a, b]).T) @ gram_inv.T
    s = positions @ n_hat

    # 自检 1：正交基展开必须精确复原原坐标（a,b,n̂ 两两正交且张满 R³）
    residual = float(np.max(np.linalg.norm(
        (uv[:, 0:1] * a + uv[:, 1:2] * b + s[:, None] * n_hat) - positions, axis=1)))
    if residual > 1e-6:
        raise SlabError(f"slab 正交化重构误差过大（{residual:.3e} Å），已中止。")

    uv %= 1.0
    s_min, s_max = float(s.min()), float(s.max())
    thickness = s_max - s_min
    height = thickness + vacuum
    if height <= 1e-6:
        height = max(float(np.linalg.norm(atoms.cell[2])), 1e-6)

    # 自检 2：面内取模后不得产生重复原子（同一位置被统计两次）
    keys = np.round(np.column_stack([uv, s - s_min]), 5)
    if len(np.unique(keys, axis=0)) != len(keys):
        raise SlabError("slab 正交化后出现重复原子，已中止。")

    cell = np.array([a, b, height * n_hat], dtype=float)
    new_positions = (uv[:, 0:1] * a + uv[:, 1:2] * b
                     + (s - s_min + vacuum / 2.0)[:, None] * n_hat)
    result = atoms.copy()
    result.set_cell(cell, scale_atoms=False)
    result.set_positions(new_positions)
    # slab 沿真空方向（c）不周期：面内 (a, b) 周期，法向非周期。
    result.set_pbc((True, True, False))
    return result, thickness


def generate_slab(atoms: Atoms, indices, thickness: float,
                  top: float = 0.0, vacuum: float = 0.0) -> Atoms:
    """用 pymatgen 从体相结构切出 slab，返回 ASE :class:`Atoms`。"""
    if not isinstance(atoms, Atoms) or len(atoms) == 0:
        raise SlabError("需要非空的体相结构。")
    if not math.isfinite(thickness) or thickness <= 0:
        raise SlabError("厚度必须为正数。")
    if not math.isfinite(vacuum) or vacuum < 0:
        raise SlabError("真空层厚度不能为负。")
    if not math.isfinite(top):
        raise SlabError("Top 必须是有限数值。")

    try:
        generator = _make_generator(atoms, indices, thickness, vacuum)
        slab = generator.get_slab(shift=float(top))
    except SlabError:
        raise
    except Exception as error:                        # noqa: BLE001
        raise SlabError(f"pymatgen 无法生成该晶面的 slab：{error}") from error

    result = _slab_to_ase(slab)
    result, thickness_actual = orthogonal_slab_cell(result, vacuum)
    info = surface_mesh(atoms, indices)
    result.info["cleave"] = {
        "hkl": [int(v) for v in _as_int_triple(indices)],
        "thickness": float(thickness),
        "actual_thickness": float(thickness_actual),
        "top": float(top),
        "vacuum": float(vacuum),
        "u": info["u"], "v": info["v"], "w": info["w"],
        "d": info["d"], "H": info["H"],
        "n_layers": int(math.ceil(thickness / info["H"])) if info["H"] else 1,
        "engine": "pymatgen.SlabGenerator",
    }
    return result


def surface_mesh(atoms: Atoms, indices) -> dict:
    """返回表面网格信息（用于界面显示），取自 pymatgen 的 oriented unit cell。"""
    indices = _as_int_triple(indices)
    if not indices.any():
        raise SlabError("Miller 指数 (h k l) 不能全为 0。")
    cell = np.asarray(atoms.cell.array, dtype=float)

    try:
        generator = _make_generator(atoms, indices, thickness=1.0, vacuum=0.0)
        ouc = np.asarray(generator.oriented_unit_cell.lattice.matrix, dtype=float)
    except SlabError:
        raise
    except Exception as error:                        # noqa: BLE001
        raise SlabError(f"无法确定 (h k l) 表面网格：{error}") from error

    U, V, W = ouc[0], ouc[1], ouc[2]
    reciprocal = np.linalg.inv(cell).T
    normal = indices.astype(float) @ reciprocal
    norm = float(np.linalg.norm(normal))
    if norm < 1e-12:
        raise SlabError("无法确定晶面法向。")
    n_hat = normal / norm
    d = 1.0 / norm
    H = abs(float(W @ n_hat))

    length_u = float(np.linalg.norm(U))
    length_v = float(np.linalg.norm(V))
    angle = math.degrees(math.acos(np.clip(float(U @ V) / (length_u * length_v), -1.0, 1.0)))
    scale = np.asarray(generator.slab_scale_factor, dtype=float)
    det = float(abs(np.linalg.det(scale)))

    return {
        "u": [int(round(x)) for x in scale[0]],
        "v": [int(round(x)) for x in scale[1]],
        "w": [int(round(x)) for x in scale[2]],
        "U": U.tolist(), "V": V.tolist(), "W": W.tolist(),
        "normal": normal.tolist(), "n_hat": n_hat.tolist(),
        "length_u": length_u, "length_v": length_v, "angle": angle,
        "d": d, "H": H,
        "repeat": int(round(H / d)) if d else 1,
        "det": det,
        "cell_volume": abs(float(np.linalg.det(cell))),
        "mesh_area": float(np.linalg.norm(np.cross(U, V))),
    }
