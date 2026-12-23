"""Cleave Surface 核心接口（无 GUI 依赖）。

**表面网格按 Material Studio 规则生成（见 :mod:`cleave_surface.domain.mesh`），
切割使用第三方库 pymatgen 的 `SlabGenerator`（见 :mod:`cleave_surface.domain.engine`）**，
不再自行实现“选哪个表面原胞”的约定。本模块只保留：几何法向、加帽、取向标准化、
读写与 3D 载荷等与平台/可视化相关的功能。

参数语义（与 Material Studio 的 Cleave Surface 对应）：

============  ==============================================================
``indices``   Miller 指数 (h k l)
``thickness`` slab 厚度（Å）→ pymatgen ``min_slab_size``
``top``       顶部切面分数坐标（0..1）→ pymatgen ``get_slab(shift=...)``，
              控制**表面终端**（暴露哪一层原子）
``vacuum``    真空层厚度（Å）→ pymatgen ``min_vacuum_size``
============  ==============================================================

用法::

    from cleave_surface.domain.core import load_bulk, cleave, mesh_info
    bulk = load_bulk("Cu.cif")
    info = mesh_info(bulk.cell.array, (1, 1, 1))
    slab = cleave(bulk, (1, 1, 1), thickness=8.0, top=0.0, vacuum=12.0)
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.data import atomic_numbers, covalent_radii, vdw_radii
from ase.io import read, write
from ase.neighborlist import neighbor_list

from .engine import SlabError, generate_slab as _generate_slab, surface_mesh as _surface_mesh
from .errors import CleaveError
from .lattice import (
    LatticeError, lattice_parameters, orient_atoms, reduced_lattice_matrix,
    rotate_lattice, supercell_crystal, supercell_surface, surface_cell_matrix,
    transform_lattice, transform_surface,
)
from .mesh import (
    MeshError, fraction_float, ms_translations, rational_matrix, select_mesh,
)




# --------------------------------------------------------------------------- #
# 基础工具
# --------------------------------------------------------------------------- #
def _as_int_triple(values, name: str) -> np.ndarray:
    """把输入转换为长度为 3 的整数向量，否则抛出 CleaveError。"""
    arr = np.asarray(values, dtype=float)
    if arr.shape != (3,) or not np.isfinite(arr).all():
        raise CleaveError(f"{name} 必须是三个有限整数。")
    rounded = np.rint(arr)
    if not np.allclose(arr, rounded, atol=1e-9):
        raise CleaveError(f"{name} 必须是整数。")
    return rounded.astype(int)


def has_valid_cell(atoms: Atoms) -> bool:
    """体相结构是否具有三个线性无关的晶胞矢量。"""
    if atoms is None or len(atoms) == 0:
        return False
    cell = np.asarray(atoms.cell.array, dtype=float)
    return bool(
        cell.shape == (3, 3)
        and np.isfinite(cell).all()
        and abs(float(np.linalg.det(cell))) > 1e-8
    )


def surface_normal(cell, indices):
    """返回 ``(normal, n_hat, d)``：面法向、单位法向与晶面间距（Å）。

    面法向用倒格矢 ``n = h a* + k b* + l c*`` 计算，晶面间距 ``d = 1/|n|``。
    """
    cell = np.asarray(cell, dtype=float)
    if cell.shape != (3, 3) or abs(float(np.linalg.det(cell))) < 1e-8:
        raise CleaveError("晶胞必须是三个线性无关的矢量。")
    indices = _as_int_triple(indices, "Miller 指数 (h k l)")
    if not indices.any():
        raise CleaveError("Miller 指数 (h k l) 不能全为 0。")
    normal = indices @ np.linalg.inv(cell).T          # h a* + k b* + l c*
    norm = float(np.linalg.norm(normal))
    if norm < 1e-12:
        raise CleaveError("无法确定晶面法向。")
    return normal, normal / norm, 1.0 / norm


# --------------------------------------------------------------------------- #
# 表面网格与切面（Material Studio 网格 + pymatgen 切割）
# --------------------------------------------------------------------------- #
def _dummy(cell):
    return Atoms("Xe", positions=[[0.0, 0.0, 0.0]], cell=cell, pbc=True)


def _pymatgen_mesh(source, indices, cell) -> dict:
    """pymatgen oriented unit cell 的网格（兼容旧接口，也用于重定基）。"""
    atoms = source if isinstance(source, Atoms) else _dummy(cell)
    try:
        return _surface_mesh(atoms, indices)
    except SlabError as error:
        raise CleaveError(str(error)) from error


def mesh_info(source, indices, engine: str = "ms") -> dict:
    """返回表面网格几何信息（供 Surface Mesh 面板显示）。

    ``source`` 可以是 ASE :class:`Atoms` 或 3×3 晶胞矩阵。``engine``：

    * ``"ms"``（默认）—— Material Studio 规则：在完整格点（含 R 心平移）中
      选面积最小、最短、最接近正交的 U/V。对应 MS 的 *Surface Mesh* 选项卡，
      U/V 可以是分数（如 ``0.333, 0.667, -0.333``）。
    * ``"pymatgen"`` —— pymatgen ``SlabGenerator`` 的 oriented unit cell 网格
      （本项目 1.0 的旧行为）。

    ``source`` 为 :class:`Atoms` 时才能检测 R 心平移；仅给晶胞矩阵时按 P 晶格处理。
    """
    if isinstance(source, Atoms):
        cell = np.asarray(source.cell.array, dtype=float)
        atoms = source
    else:
        cell = np.asarray(source, dtype=float)
        atoms = None
    if cell.shape != (3, 3) or abs(float(np.linalg.det(cell))) < 1e-8:
        raise CleaveError("晶胞必须是三个线性无关的矢量。")

    pymatgen = _pymatgen_mesh(atoms, indices, cell)
    if engine == "pymatgen":
        result = dict(pymatgen)
        result["engine"] = "pymatgen"
        return result
    if engine != "ms":
        raise CleaveError(f"未知的网格引擎：{engine}")

    try:
        ms = select_mesh(cell, indices, ms_translations(atoms))
    except MeshError:
        # 极少数退化晶面无法构造 MS 网格：回退到 pymatgen 网格，切面仍可进行。
        result = dict(pymatgen)
        result["engine"] = "pymatgen-fallback"
        return result

    # 两套网格张成同一个面内格子，求 2×2 有理换基矩阵：
    #   [U_ms, V_ms] = M @ [U_pmg, V_pmg]（分数坐标）
    old_fraction = np.asarray([pymatgen["U"], pymatgen["V"]], dtype=float) @ np.linalg.inv(cell)
    new_fraction = np.asarray([ms["u"], ms["v"]], dtype=float)
    matrix = new_fraction @ np.linalg.pinv(old_fraction)
    candidates = fraction_float(rational_matrix(matrix))
    if not np.allclose(candidates @ old_fraction, new_fraction, atol=1e-6):
        candidates = matrix                       # 非有理时保留浮点（仍可重定基）
    ms = dict(ms)
    ms.update({
        "rebase": candidates.tolist(),
        "rebase_det": float(np.linalg.det(candidates)),
        "pymatgen_u": pymatgen.get("u"),
        "pymatgen_v": pymatgen.get("v"),
        "pymatgen_U": pymatgen.get("U"),
        "pymatgen_V": pymatgen.get("V"),
        "pymatgen_length_u": pymatgen.get("length_u"),
        "pymatgen_length_v": pymatgen.get("length_v"),
        "pymatgen_angle": pymatgen.get("angle"),
        "pymatgen_H": pymatgen.get("H"),
        "pymatgen_d": pymatgen.get("d"),
    })
    return ms


def rebase_surface(slab: Atoms, target_u, target_v, bulk_cell) -> Atoms:
    """把 slab 的面内晶胞重定基到目标 U/V（MS 网格）。

    ``target_u`` / ``target_v`` 是相对 ``bulk_cell`` 的分数坐标。目标网格必须
    与 slab 当前网格张成同一个二维格子；换基矩阵 ``M`` 可以是分数（R 心子胞，
    ``|det M| = 1/3``）、整数（换基）或超胞。原子按新周期取模并去重，法向
    ``W``、厚度与真空保持不变。
    """
    if not isinstance(slab, Atoms) or len(slab) == 0:
        raise CleaveError("需要非空的表面结构。")
    cell = np.asarray(slab.cell.array, dtype=float)
    bulk_cell = np.asarray(bulk_cell, dtype=float)
    if cell.shape != (3, 3) or bulk_cell.shape != (3, 3):
        raise CleaveError("晶胞必须是 3×3 矩阵。")
    old = cell[:2]
    target = np.asarray([target_u, target_v], dtype=float) @ bulk_cell
    # pymatgen reorients the slab, so the old in-plane vectors are a rotated
    # version of the bulk mesh.  Work in Cartesian space: ``target = M @ old``
    # also removes that rotation, which is exactly the MS (bulk) orientation.
    matrix = target @ np.linalg.pinv(old)
    if not np.allclose(matrix @ old, target, atol=1e-6):
        raise CleaveError("目标表面网格与当前 slab 网格不匹配，无法重定基。")
    if abs(float(np.linalg.det(matrix))) < 1e-9:
        raise CleaveError("表面重定基矩阵退化。")

    new_a = matrix[0] @ old
    new_b = matrix[1] @ old
    if float(np.cross(new_a, new_b) @ cell[2]) < 0:
        # 保持右手系，同时保留 U 作为新 a、V 作为新 b（只翻转 V）。
        matrix[1] *= -1
        new_b = -new_b

    fractional = np.asarray(slab.get_scaled_positions(), dtype=float)
    uv = fractional[:, :2] @ np.linalg.inv(matrix)
    z = fractional[:, 2]
    uv %= 1.0
    uv[np.isclose(uv, 1.0, atol=1e-9)] = 0.0

    symbols = slab.get_chemical_symbols()
    seen = {}
    order = []
    for index, symbol in enumerate(symbols):
        key = (symbol, round(float(uv[index, 0]), 5),
               round(float(uv[index, 1]), 5), round(float(z[index]), 6))
        if key not in seen:
            seen[key] = index
            order.append(index)
    expected = int(round(len(slab) * abs(float(np.linalg.det(matrix)))))
    determinant = abs(float(np.linalg.det(matrix)))
    if determinant >= 1.0 - 1e-6 and len(order) != expected:
        raise CleaveError(
            f"表面重定基后原子数异常（{len(order)} != {expected}），已中止。")
    if determinant < 1.0 - 1e-6 and len(order) == 0:
        # 子胞折叠：终端可能不完整（缺少部分原子），允许少于面积比对应的原子数。
        raise CleaveError("表面重定基后没有剩余原子，已中止。")

    positions = uv[order] @ np.asarray([new_a, new_b]) + z[order, None] * cell[2]
    result = Atoms(
        symbols=[symbols[index] for index in order],
        positions=positions,
        cell=np.asarray([new_a, new_b, cell[2]], dtype=float),
        pbc=slab.pbc,
    )
    if len(slab.get_tags()) == len(slab):
        result.set_tags(np.asarray(slab.get_tags())[order])
    result.info.update(slab.info)
    result.info["surface_rebase"] = matrix.tolist()
    return result


def cleave(atoms: Atoms, indices, thickness: float, top: float = 0.0,
           vacuum: float = 0.0, engine: str = "ms") -> Atoms:
    """从体相结构切出表面 slab（MS 网格 + pymatgen 切割）。

    参数
    ----
    atoms : Atoms
        体相结构（任意元素、任意晶胞）。
    indices : (h, k, l)
        Miller 指数，非全零整数。
    thickness : float
        slab 厚度（Å）。实际厚度为整数个表面周期（MS 网格的 ``H``）。
    top : float
        顶部切面的分数坐标（0..1），控制表面终端（暴露哪一层原子）。
    vacuum : float
        真空层厚度（Å）。
    engine : {"ms", "pymatgen"}
        表面网格引擎。``"ms"``（默认）使用 Material Studio 的 U/V；切面后用
        有理换基把 pymatgen 的 slab 重定基到 MS 网格。``"pymatgen"`` 保持
        1.0 的旧行为。

    返回
    ----
    Atoms
        切出的 slab，``info['cleave']`` 记录参数、网格引擎与 U/V。
    """
    if not isinstance(atoms, Atoms) or len(atoms) == 0:
        raise CleaveError("需要非空的体相结构。")
    if not has_valid_cell(atoms):
        raise CleaveError("体相结构需要三个线性无关的晶胞矢量。")
    if not np.isfinite(atoms.positions).all():
        raise CleaveError("原子坐标包含无效数值。")
    if not math.isfinite(thickness) or thickness <= 0:
        raise CleaveError("厚度必须为正数。")
    if not math.isfinite(top):
        raise CleaveError("Top 必须是有限数值。")
    if not math.isfinite(vacuum) or vacuum < 0:
        raise CleaveError("真空层厚度不能为负。")

    info = mesh_info(atoms, indices, engine=engine)
    effective, shift = float(thickness), float(top)
    rebased = False
    if engine == "ms" and info.get("engine") == "material-studio":
        period = float(info["H"])
        pymatgen_h = info.get("pymatgen_H") or period
        if period > 1e-9 and float(pymatgen_h) > 1e-9:
            layers = max(1, int(math.ceil(thickness / period - 1e-9)))
            effective = layers * period
            shift = (float(top) * period / float(pymatgen_h)) % 1.0

    try:
        slab = _generate_slab(atoms, indices, effective, top=shift, vacuum=vacuum)
    except SlabError as error:
        raise CleaveError(str(error)) from error

    if engine == "ms" and info.get("engine") == "material-studio":
        try:
            slab = rebase_surface(slab, info["u"], info["v"],
                                  np.asarray(atoms.cell.array, dtype=float))
            rebased = True
        except CleaveError:
            rebased = False

    cleave_info = dict(slab.info.get("cleave", {}))
    cleave_info.update({
        "hkl": [int(v) for v in _as_int_triple(indices, "Miller 指数 (h k l)")],
        "thickness": float(effective),
        "requested_thickness": float(thickness),
        "top": float(top),
        "vacuum": float(vacuum),
        "u": info.get("u"), "v": info.get("v"),
        "u_text": info.get("u_text"), "v_text": info.get("v_text"),
        "H": info.get("H"), "pymatgen_H": info.get("pymatgen_H"),
        "mesh_engine": info.get("engine"), "mesh_rebased": rebased,
        "engine": "pymatgen.SlabGenerator + material-studio mesh",
    })
    slab.info["cleave"] = cleave_info
    return slab


# --------------------------------------------------------------------------- #
# 取向标准化（V 沿 Y，U 在 XY 平面，法向沿 Z）
# --------------------------------------------------------------------------- #
def orient_slab(slab: Atoms, mode: str = "v_along_y") -> Atoms:
    """在不改变键长与夹角的前提下，把 slab 旋转到标准取向。

    ``mode='v_along_y'``：V 沿 +Y，U 在 XY 平面内，表面法向沿 +Z（与
    Material Studio 的 “V along Y, U in XY plane” 一致）。
    ``mode='none'``：保持原取向。
    """
    try:
        return orient_atoms(slab, mode)
    except LatticeError as error:
        raise CleaveError(str(error)) from error


# --------------------------------------------------------------------------- #
# 悬空键加帽（可选，heuristic）
# --------------------------------------------------------------------------- #
def cap_surface(slab: Atoms, element: str = "H", faces=(),
                cutoff_scale: float = 1.25) -> Atoms:
    """在指定表面给欠配位原子补加帽子原子（如 H）。

    启发式终止处理：以共价半径之和乘以 ``cutoff_scale`` 判定成键，用 slab 内部
    原子的最大配位数作为体相配位参考，对欠配位的表层原子沿“已有键方向的相反方向”
    补键。返回新的 :class:`Atoms`，不修改输入。``faces`` 取 ``{'top','bottom'}``。
    """
    faces = set(faces) & {"top", "bottom"}
    if not faces:
        return slab.copy()
    if element not in atomic_numbers or element == "X":
        raise CleaveError(f"未知的加帽元素：{element}")
    if len(slab) == 0:
        return slab.copy()

    cell = np.asarray(slab.cell.array, dtype=float)
    normal = np.cross(cell[0], cell[1])
    norm = float(np.linalg.norm(normal))
    if norm < 1e-12:
        raise CleaveError("slab 晶胞退化，无法加帽。")
    n_hat = normal / norm
    s = slab.positions @ n_hat
    s_min, s_max = float(s.min()), float(s.max())
    span = s_max - s_min
    layer_tol = max(1e-6, 0.05 * span if span > 0 else 1e-6)

    surface_atoms = set()
    if "top" in faces:
        surface_atoms.update(np.flatnonzero(s >= s_max - layer_tol).tolist())
    if "bottom" in faces:
        surface_atoms.update(np.flatnonzero(s <= s_min + layer_tol).tolist())
    if not surface_atoms:
        return slab.copy()

    numbers = slab.numbers
    cell = np.asarray(slab.cell.array, dtype=float)
    positions = np.asarray(slab.positions, dtype=float)
    radii = np.asarray([float(covalent_radii[int(number)]) for number in numbers], dtype=float)
    cutoff = float(cutoff_scale * 2.0 * np.max(radii))
    # 使用含周期平移矢量的邻居列表：跨边界键必须按 image 位移后的真实键矢量计算，
    # 否则跨边界邻居的方向会被错误地放大为「晶胞矢量」长度，导致加帽位置散乱。
    neighbors: dict[int, list[tuple[int, np.ndarray]]] = {i: [] for i in range(len(slab))}
    try:
        left, right, shifts = neighbor_list("ijS", slab, cutoff)
    except Exception:
        left, right, shifts = [], [], []
    for i, j, shift in zip(left, right, shifts):
        i, j = int(i), int(j)
        vector = positions[j] + np.asarray(shift, dtype=float) @ cell - positions[i]
        distance = float(np.linalg.norm(vector))
        if distance < 1e-6:
            continue
        limit = cutoff_scale * float(radii[i] + radii[j])
        if 0.35 < distance <= limit:
            neighbors[i].append((j, vector / distance))

    coordination = {i: len(neighbors[i]) for i in range(len(slab))}
    interior = [i for i in range(len(slab)) if i not in surface_atoms]
    bulk_reference: dict[str, int] = {}
    for i in range(len(slab)):
        symbol = slab[i].symbol
        value = coordination[i]
        if i in interior:
            bulk_reference[symbol] = max(bulk_reference.get(symbol, 0), value)
    for i in range(len(slab)):
        symbol = slab[i].symbol
        bulk_reference[symbol] = max(bulk_reference.get(symbol, 0), coordination[i])

    cap_positions = []
    for i in sorted(surface_atoms):
        target = bulk_reference.get(slab[i].symbol, 0)
        missing = target - coordination[i]
        if missing <= 0:
            continue
        directions = [unit for _, unit in neighbors[i]]
        if directions:
            dangling = -np.sum(directions, axis=0)
            length = float(np.linalg.norm(dangling))
            if length > 1e-6:
                dangling /= length
            else:
                dangling = n_hat if s[i] >= (s_min + s_max) / 2 else -n_hat
        else:
            dangling = n_hat if s[i] >= (s_min + s_max) / 2 else -n_hat

        helper = np.array([1.0, 0.0, 0.0])
        if abs(float(np.dot(helper, dangling))) > 0.9:
            helper = np.array([0.0, 1.0, 0.0])
        p = np.cross(dangling, helper)
        p /= float(np.linalg.norm(p))
        q = np.cross(dangling, p)
        bond_length = float(covalent_radii[numbers[i]]) + float(covalent_radii[atomic_numbers[element]])
        if missing == 1:
            offsets = [dangling * bond_length]
        else:
            # 按四面体键角分配多个缺失键方向：2 个缺失键约 109.5° 间隔，3 个约 109.5° 间隔
            spread_deg = 54.7356 if missing == 2 else 70.5288
            spread = math.radians(spread_deg)
            offsets = []
            for m in range(missing):
                phi = 2.0 * math.pi * m / missing
                direction = (math.cos(spread) * dangling
                             + math.sin(spread) * (math.cos(phi) * p + math.sin(phi) * q))
                direction /= float(np.linalg.norm(direction))
                offsets.append(direction * bond_length)
        for offset in offsets:
            cap_positions.append((slab[i].position + offset, element))

    if not cap_positions:
        return slab.copy()

    result = slab.copy()
    cap = Atoms(symbols=[symbol for _, symbol in cap_positions],
                positions=[position for position, _ in cap_positions])
    result.extend(cap)
    result.set_cell(slab.cell, scale_atoms=False)
    result.set_pbc(slab.pbc)
    return result


# --------------------------------------------------------------------------- #
# 读取与导出
# --------------------------------------------------------------------------- #
def _detect_format(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix == ".cif":
        return "cif"
    if suffix == ".xsd":
        return "xsd"
    if suffix in (".vasp", ".poscar") or path.name.upper().startswith(("POSCAR", "CONTCAR")):
        return "vasp"
    if suffix in (".xyz", ".xsf", ".pdb"):
        return suffix[1:]
    return "cif"


def load_bulk(path) -> Atoms:
    """读取体相结构（CIF / POSCAR / XSD / XYZ / XSF / PDB）。"""
    path = Path(path)
    if not path.is_file():
        raise CleaveError(f"找不到文件：{path}")
    try:
        atoms = read(str(path), format=_detect_format(path), index=0)
    except Exception as error:                       # noqa: BLE001 - 转为友好提示
        raise CleaveError(f"无法读取结构文件：{error}") from error
    if atoms is None or len(atoms) == 0:
        raise CleaveError("结构文件为空。")
    if not np.isfinite(atoms.positions).all() or not np.isfinite(atoms.cell.array).all():
        raise CleaveError("结构坐标或晶胞包含无效数值。")
    if not has_valid_cell(atoms):
        raise CleaveError("该文件没有完整的晶胞，无法执行 Cleave Surface。")
    return atoms


def _format_for_path(path: Path) -> str:
    return _detect_format(path)


def export_structure(path, atoms: Atoms) -> None:
    """按扩展名导出结构（POSCAR / CIF / XSF / XYZ）。"""
    path = Path(path)
    if atoms is None or len(atoms) == 0:
        raise CleaveError("没有可导出的结构。")
    fmt = _format_for_path(path)
    try:
        if fmt == "vasp":
            write(str(path), atoms, format="vasp", direct=True, sort=True, vasp5=True)
        elif fmt in ("cif", "xsf", "xyz"):
            write(str(path), atoms, format=fmt)
        else:
            raise CleaveError(f"不支持的导出格式：{path.suffix}")
    except CleaveError:
        raise
    except Exception as error:                       # noqa: BLE001
        raise CleaveError(f"导出失败：{error}") from error


# --------------------------------------------------------------------------- #
# 3D 显示数据
# --------------------------------------------------------------------------- #
def _xyz(vector) -> dict:
    """把长度为 3 的坐标转为 3Dmol 需要的 ``{x, y, z}``。"""
    return {"x": float(vector[0]), "y": float(vector[1]), "z": float(vector[2])}


def viewer_payload(atoms: Atoms) -> dict:
    """生成 3Dmol 所需的原子、键与晶胞数据（不使用有损的 PDB 文本）。

    成键按**周期性边界**计算：面内跨边界的键会作为 ``links`` 段返回（起点在胞内、
    终点在相邻周期镜像），供 3D 视图画出跨边界的键连接。
    """
    if atoms is None or len(atoms) == 0:
        return {"atoms": [], "cell": [[0, 0, 0]] * 3, "validCell": False, "links": []}

    numbers = atoms.numbers
    position = np.asarray(atoms.positions, dtype=float)
    cell = np.asarray(atoms.cell.array, dtype=float)
    symbols = atoms.get_chemical_symbols()
    cutoff = 1.15 * covalent_radii[numbers]

    bonds: list[list[int]] = [[] for _ in range(len(atoms))]
    links: list[dict] = []
    try:
        left, right, offset = neighbor_list("ijS", atoms, cutoff)
    except Exception:                                # noqa: BLE001 - 极端结构退化为无键
        left, right, offset = [], [], []
    for i, j, shift in zip(left, right, offset):
        i, j = int(i), int(j)
        shift = np.asarray(shift, dtype=int)
        if not shift.any():
            bonds[i].append(j)
        else:
            links.append({
                "start": _xyz(position[i]),
                "end": _xyz(position[j] + shift @ cell),
                "elem1": symbols[i],
                "elem2": symbols[j],
            })

    records = []
    for i, (symbol, xyz, number) in enumerate(zip(symbols, position, numbers)):
        radius = float(vdw_radii[number]) if number < len(vdw_radii) else float("nan")
        if not math.isfinite(radius):
            radius = max(1.0, float(covalent_radii[number]) * 1.5)
        records.append({
            "index": i, "serial": i, "elem": symbol,
            "x": float(xyz[0]), "y": float(xyz[1]), "z": float(xyz[2]),
            "bonds": bonds[i], "bondOrder": [1] * len(bonds[i]), "vdw": radius,
            "tag": int(atoms.get_tags()[i]) if len(atoms.get_tags()) else 0,
        })

    return {
        "atoms": records,
        "cell": np.asarray(atoms.cell.array, dtype=float).tolist(),
        "validCell": has_valid_cell(atoms),
        "formula": atoms.get_chemical_formula(),
        "nAtoms": len(atoms),
        "links": links,
    }


def demo_bulk() -> Atoms:
    """内置示例：面心立方 Cu 体相。"""
    from ase.build import bulk

    return bulk("Cu", "fcc", a=3.615, cubic=True)
