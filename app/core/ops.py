"""结构变换与原子编辑：超胞、晶格、平移、旋转、增删改查原子、固定、切分。"""
from __future__ import annotations

import itertools
import math
from typing import Any, Iterable, Sequence

import numpy as np
from ase import Atoms
from ase.data import atomic_numbers
from ase.neighborlist import natural_cutoffs, neighbor_list

from .io import copy_atoms, fixed_mask, full_formula, normalize_symbol, set_fixed_mask, sorted_for_vasp
from .structure import (
    DEFAULT_LAYER_TOL,
    cell_center_cart,
    has_valid_cell,
    lattice_from_parameters,
    lattice_parameters,
    layer_groups,
    parse_index_spec,
    surface_normal,
)


# --------------------------------------------------------------------------- #
# 排序 / 包装
# --------------------------------------------------------------------------- #
def normalize_atoms(atoms: Atoms) -> tuple[Atoms, list[int]]:
    """按元素首次出现顺序分组（稳定），返回 (新结构, 旧索引→新索引列表)。"""
    ordered, permutation = sorted_for_vasp(atoms)
    inverse = [0] * len(permutation)
    for new_index, old_index in enumerate(permutation):
        inverse[old_index] = new_index
    return ordered, inverse


def wrap_atoms(atoms: Atoms, indices: Sequence[int] | None = None, digits: int = 8) -> Atoms:
    result = copy_atoms(atoms)
    frac = np.asarray(result.get_scaled_positions(wrap=False), dtype=float)
    idx = list(range(len(result))) if indices is None else list(indices)
    frac[idx] = frac[idx] - np.floor(frac[idx])
    frac[np.isclose(frac, 1.0, atol=10 ** (-digits))] = 0.0
    result.set_positions(frac @ np.asarray(result.cell.array, dtype=float), apply_constraint=False)
    return result


# --------------------------------------------------------------------------- #
# 晶格矩阵 / 超胞
# --------------------------------------------------------------------------- #
def _as_int_matrix3(matrix: Any) -> np.ndarray:
    array = np.asarray(matrix, dtype=float)
    if array.shape != (3, 3):
        raise ValueError("晶格矩阵必须是 3×3")
    rounded = np.rint(array)
    if not np.allclose(rounded, array, atol=1e-9):
        raise ValueError("晶格矩阵的每个元素必须是整数")
    matrix_int = rounded.astype(int)
    if abs(int(round(float(np.linalg.det(matrix_int))))) < 1:
        raise ValueError("晶格矩阵行列式为 0，无法变换")
    return matrix_int


def apply_lattice_matrix(atoms: Atoms, matrix: Any, max_atoms: int = 20000) -> Atoms:
    """按整数矩阵变换晶格：new_cell = M @ old_cell（new_a = 行向量组合旧 a/b/c）。

    原子按新周期完整复制（原子数 × |det M|）；固定标记保留。
    """
    if not has_valid_cell(atoms):
        raise ValueError("当前结构没有有效晶胞")
    M = _as_int_matrix3(matrix)
    det = int(round(float(np.linalg.det(M))))
    factor = abs(det)
    if len(atoms) * factor > max_atoms:
        raise ValueError(f"变换后原子数 {len(atoms) * factor} 超过上限 {max_atoms}")
    old_cell = np.asarray(atoms.cell.array, dtype=float)
    new_cell = M @ old_cell
    inv_m = np.linalg.inv(M)
    # 枚举新晶胞内旧格子的全部等价平移（coset 代表），数量应为 |det M|
    bound = int(math.ceil(3.0 * float(np.max(np.abs(inv_m))) * float(np.max(np.sum(np.abs(inv_m), axis=0))) + 2))
    bound = max(bound, 2)
    deltas: dict[tuple[float, float, float], np.ndarray] = {}
    for t in itertools.product(range(-bound, bound + 1), repeat=3):
        if t == (0, 0, 0) and not deltas:
            delta = np.zeros(3)
        else:
            delta = np.asarray(t, dtype=float) @ inv_m
            delta = delta - np.floor(delta + 1e-10)
            delta[np.isclose(delta, 1.0, atol=1e-8)] = 0.0
        key = tuple(np.round(delta, 6).tolist())
        if key not in deltas:
            deltas[key] = delta
        if len(deltas) >= factor and len(deltas) == factor and t != (0, 0, 0):
            # 继续一小段以保证覆盖完整；数量达到 |det M| 后 coset 已齐全
            break
    if len(deltas) < factor:
        # 扩大范围再试（理论上上面的 bound 已足够）
        for t in itertools.product(range(-bound * 2, bound * 2 + 1), repeat=3):
            delta = np.asarray(t, dtype=float) @ inv_m
            delta = delta - np.floor(delta + 1e-10)
            delta[np.isclose(delta, 1.0, atol=1e-8)] = 0.0
            key = tuple(np.round(delta, 6).tolist())
            if key not in deltas:
                deltas[key] = delta
            if len(deltas) >= factor:
                break
    if len(deltas) != factor:
        raise ValueError(f"无法枚举晶格平移（得到 {len(deltas)}，期望 {factor}）")
    delta_list = list(deltas.values())
    old_frac = np.asarray(atoms.get_scaled_positions(wrap=True), dtype=float)
    symbols = atoms.get_chemical_symbols()
    mask = fixed_mask(atoms)
    new_symbols: list[str] = []
    new_fracs: list[np.ndarray] = []
    new_mask: list[bool] = []
    for i, frac in enumerate(old_frac):
        base = frac @ inv_m
        for delta in delta_list:
            value = base + delta
            value = value - np.floor(value + 1e-10)
            value[np.isclose(value, 1.0, atol=1e-8)] = 0.0
            new_fracs.append(value)
            new_symbols.append(symbols[i])
            new_mask.append(bool(mask[i]))
    result = Atoms(
        symbols=new_symbols,
        scaled_positions=np.asarray(new_fracs, dtype=float),
        cell=new_cell,
        pbc=True,
    )
    result.info = dict(atoms.info)
    set_fixed_mask(result, np.asarray(new_mask, dtype=bool))
    return result


def make_supercell(atoms: Atoms, repeats: Sequence[int] = (2, 2, 1), max_atoms: int = 20000) -> Atoms:
    """按 a/b/c 三个方向整数倍扩胞（等价于对角矩阵）。"""
    values = [int(v) for v in repeats]
    if len(values) != 3:
        raise ValueError("扩胞倍数需要三个整数（A B C）")
    if any(v < 1 for v in values):
        raise ValueError("扩胞倍数必须是正整数")
    if any(v > 30 for v in values):
        raise ValueError("单个方向扩胞倍数不能超过 30")
    matrix = np.diag(values)
    result = apply_lattice_matrix(atoms, matrix, max_atoms=max_atoms)
    result.info["supercell"] = values
    return result


# --------------------------------------------------------------------------- #
# 晶格修改 / 翻转 / 取向 / 居中
# --------------------------------------------------------------------------- #
def _orientation_preserving_cell(old_cell: np.ndarray, old_params: dict[str, float], target: dict[str, float]) -> np.ndarray:
    """按目标晶格参数构造新晶胞，同时保持旧晶胞在笛卡尔空间中的取向（不旋转 a/b 基矢）。

    取旧晶胞与标准取向晶胞间的旋转 R，使 ``old_cell ≈ R @ C_old``，再返回
    ``R @ C_target``。这样仅修改 c 时（例如增加真空层）a、b 方向与 slab 法向保持不变，
    不会像直接调用 ``lattice_from_parameters`` 那样把六方/斜胞整体旋转 30°/任意角度。
    """
    keys = ("a", "b", "c", "alpha", "beta", "gamma")
    c_old = lattice_from_parameters(**{k: float(old_params[k]) for k in keys})
    c_new = lattice_from_parameters(**{k: float(target[k]) for k in keys})
    old = np.asarray(old_cell, dtype=float)
    if abs(float(np.linalg.det(old))) < 1e-12:
        return c_new
    # 目标参数与当前一致时直接返回原晶胞，保证数值精确不变
    if all(abs(float(target[k]) - float(old_params[k])) <= 1e-10 * max(1.0, abs(float(old_params[k]))) for k in keys):
        return old.copy()
    h = old.T @ c_old
    try:
        u, _s, vt = np.linalg.svd(h)
        rot = u @ vt
        if float(np.linalg.det(rot)) < 0:
            u[:, -1] *= -1.0
            rot = u @ vt
        candidate = c_new @ rot.T
        if abs(float(np.linalg.det(candidate))) > 1e-8 and np.all(np.isfinite(candidate)):
            return candidate
    except Exception:
        pass
    return c_new


def modify_lattice(
    atoms: Atoms,
    a: float | None = None,
    b: float | None = None,
    c: float | None = None,
    alpha: float | None = None,
    beta: float | None = None,
    gamma: float | None = None,
    keep_fracs: bool = True,
) -> Atoms:
    """修改晶格参数。

    keep_fracs=True 时分数坐标不变（原子随晶格一起变形）；
    keep_fracs=False 时保持原子的笛卡尔坐标完全不变（不旋转晶胞、不折回晶胞）。
    新晶胞始终沿用旧晶胞在笛卡尔空间中的取向（例如仅增大 c 不会旋转面内基矢）。
    """
    current = lattice_parameters(atoms)
    values = {
        "a": current["a"] if a is None else float(a),
        "b": current["b"] if b is None else float(b),
        "c": current["c"] if c is None else float(c),
        "alpha": current["alpha"] if alpha is None else float(alpha),
        "beta": current["beta"] if beta is None else float(beta),
        "gamma": current["gamma"] if gamma is None else float(gamma),
    }
    new_cell = _orientation_preserving_cell(np.asarray(atoms.cell.array, dtype=float), current, values)
    result = copy_atoms(atoms)
    frac = np.asarray(result.get_scaled_positions(wrap=False), dtype=float)
    positions = np.asarray(result.positions, dtype=float)
    result.set_cell(new_cell, scale_atoms=False)
    if keep_fracs:
        result.set_positions(frac @ new_cell, apply_constraint=False)
    else:
        # 笛卡尔位置严格不变；不折回晶胞，避免跨边界原子被平移后与相邻原子重叠
        result.set_positions(positions, apply_constraint=False)
    result.info["lattice_modified"] = True
    return result


def flip_vacuum(atoms: Atoms, axes: Iterable[str] = ("c",)) -> Atoms:
    """翻转指定方向的坐标（分数坐标 x → 1 − x），用于把真空层/表面翻到另一侧。"""
    keys = {str(axis).strip().lower() for axis in axes}
    valid = {"a", "b", "c"}
    if not keys or not keys <= valid:
        raise ValueError("翻转方向只能是 a / b / c 的组合")
    result = copy_atoms(atoms)
    frac = np.asarray(result.get_scaled_positions(wrap=False), dtype=float)
    for axis in keys:
        index = "abc".index(axis)
        frac[:, index] = 1.0 - frac[:, index]
    frac = frac - np.floor(frac + 1e-10)
    frac[np.isclose(frac, 1.0, atol=1e-8)] = 0.0
    result.set_positions(frac @ np.asarray(result.cell.array, dtype=float), apply_constraint=False)
    return result


def orient_standard(atoms: Atoms, mode: str = "a_along_x") -> Atoms:
    """刚体旋转到标准取向（a 沿 X、b 在 XY 平面 / V 沿 Y、U 在 XY 平面），不改变键长。"""
    from .cleave_surface.domain.lattice import orient_atoms

    result = orient_atoms(atoms, mode)
    mask = fixed_mask(atoms)
    result = copy_atoms(result)
    set_fixed_mask(result, mask)
    return result


def align_normal_to_z(atoms: Atoms) -> Atoms:
    """把 slab 旋转到标准表面取向：表面法向（c 轴）沿 +Z，a 沿 +X。

    对 cleave-surface 生成的 slab，等价于 V 沿 Y、U 在 XY 平面。
    """
    result = orient_standard(atoms, "v_along_y")
    cell = np.asarray(result.cell.array, dtype=float)
    # 若 c 指向 -Z，翻转 b 使 c 朝 +Z（右手系）
    if cell[2, 2] < 0:
        result.set_cell(np.array([cell[0], -cell[1], -cell[2]]), scale_atoms=False)
        frac = np.asarray(result.get_scaled_positions(wrap=False), dtype=float)
        frac[:, 1] = -frac[:, 1]
        frac[:, 2] = -frac[:, 2]
        result.set_positions(frac @ np.asarray(result.cell.array, dtype=float), apply_constraint=False)
    result = copy_atoms(result)
    return result


def center_slab(atoms: Atoms, vacuum: float | None = None) -> Atoms:
    """沿 c 轴方向把 slab 居中（两端真空相等）；给定 vacuum 时同时修改 c 长度。"""
    if len(atoms) == 0:
        return copy_atoms(atoms)
    result = copy_atoms(atoms)
    cell = np.asarray(result.cell.array, dtype=float)
    c_len = float(np.linalg.norm(cell[2]))
    n_hat = surface_normal(result)
    positions = np.asarray(result.positions, dtype=float)
    a_vec, b_vec = cell[0], cell[1]
    # 判断 a,b 是否与 c 垂直（正交 slab）
    orthogonal = abs(float(a_vec @ n_hat)) < 1e-6 and abs(float(b_vec @ n_hat)) < 1e-6
    if orthogonal and c_len > 1e-9:
        gram = np.array([[a_vec @ a_vec, a_vec @ b_vec], [a_vec @ b_vec, b_vec @ b_vec]])
        # 求 (u,v) 使 u*a + v*b 为原子坐标的面内投影
        coeff = np.linalg.solve(gram, np.vstack([a_vec, b_vec]) @ positions.T).T  # (N,2): u,v
        s = positions @ n_hat
        s_min, s_max = float(s.min()), float(s.max())
        thickness = s_max - s_min
        new_c_len = float(vacuum) + thickness if vacuum is not None else c_len
        if new_c_len <= thickness - 1e-6:
            raise ValueError("真空层不能为负")
        left = (new_c_len - thickness) / 2.0
        new_positions = coeff[:, 0:1] * a_vec + coeff[:, 1:2] * b_vec + (s - s_min + left)[:, None] * n_hat
        result.set_cell(np.array([a_vec, b_vec, n_hat * new_c_len]), scale_atoms=False)
        result.set_positions(new_positions, apply_constraint=False)
        return result
    # 非正交兜底：按分数 c 居中
    frac = np.asarray(result.get_scaled_positions(wrap=False), dtype=float)
    frac_c = frac[:, 2] - np.floor(frac[:, 2])
    if vacuum is not None:
        thickness = float(frac_c.max() - frac_c.min()) * c_len
        new_c_len = thickness + float(vacuum)
        if new_c_len <= thickness - 1e-6:
            raise ValueError("真空层不能为负")
        result.set_cell(np.array([cell[0], cell[1], n_hat * new_c_len]), scale_atoms=False)
        c_len = new_c_len
    span = float(frac_c.max() - frac_c.min())
    shift = (1.0 - span) / 2.0 - float(frac_c.min())
    frac[:, 2] = frac_c + shift
    result.set_positions(frac @ np.asarray(result.cell.array, dtype=float), apply_constraint=False)
    return result


def place_slab_bottom(atoms: Atoms, bottom_gap: float = 2.0) -> Atoms:
    """沿表面法向（标准取向下的 +Z / c 轴）平移 slab，使 slab 最低点距晶胞底面约 bottom_gap Å。

    不改变晶胞参数、面内坐标、键长与固定原子约束；真空层全部留在 slab 上方。
    """
    result = copy_atoms(atoms)
    if len(result) == 0:
        return result
    n_hat = surface_normal(result)
    positions = np.asarray(result.positions, dtype=float)
    s = positions @ n_hat
    shift = float(bottom_gap) - float(s.min())
    result.set_positions(positions + shift * n_hat, apply_constraint=False)
    result.info["slab_bottom_gap"] = float(bottom_gap)
    return result


def set_vacuum(atoms: Atoms, vacuum: float) -> Atoms:
    """设置 slab 两端真空总和为 vacuum 并居中。"""
    return center_slab(atoms, vacuum=vacuum)


# --------------------------------------------------------------------------- #
# 平移 / 旋转
# --------------------------------------------------------------------------- #
def translate_atoms(
    atoms: Atoms,
    vector: Sequence[float] | None = None,
    axis: str | None = None,
    distance: float = 0.0,
    frac: bool = False,
    indices: Sequence[int] | None = None,
    wrap: bool = False,
) -> Atoms:
    """平移全部或选中原子。vector 为笛卡尔向量（frac=True 时为分数向量）；也可用 axis+distance。"""
    result = copy_atoms(atoms)
    cell = np.asarray(result.cell.array, dtype=float)
    if axis is not None:
        key = str(axis).strip().lower()
        if key in ("a", "b", "c") and frac:
            delta_frac = np.zeros(3)
            delta_frac["abc".index(key)] = float(distance)
            delta_cart = delta_frac @ cell
        elif key in ("x", "y", "z"):
            delta_cart = np.zeros(3)
            delta_cart["xyz".index(key)] = float(distance)
        elif key in ("a", "b", "c"):
            vec = cell["abc".index(key)]
            norm = float(np.linalg.norm(vec))
            delta_cart = vec / norm * float(distance) if norm > 1e-12 else np.zeros(3)
        else:
            raise ValueError(f"未知的平移方向：{axis}")
        delta_frac = delta_cart @ np.linalg.inv(cell) if frac else None
    else:
        vec = np.asarray(vector if vector is not None else [0.0, 0.0, 0.0], dtype=float).reshape(3)
        if frac:
            delta_frac = vec
            delta_cart = vec @ cell
        else:
            delta_cart = vec
            delta_frac = None
    positions = np.asarray(result.positions, dtype=float)
    idx = list(range(len(result))) if indices is None else list(indices)
    if not idx:
        return result
    if wrap:
        frac_all = np.asarray(result.get_scaled_positions(wrap=False), dtype=float)
        d_frac = delta_frac if delta_frac is not None else delta_cart @ np.linalg.inv(cell)
        frac_all[idx] += d_frac
        frac_all[idx] = frac_all[idx] - np.floor(frac_all[idx] + 1e-10)
        frac_all[np.isclose(frac_all, 1.0, atol=1e-8)] = 0.0
        result.set_positions(frac_all @ cell, apply_constraint=False)
    else:
        positions[idx] += delta_cart
        result.set_positions(positions, apply_constraint=False)
    return result


def _rotation_matrix(axis: Sequence[float] | str, angle_deg: float) -> np.ndarray:
    if isinstance(axis, str):
        key = axis.strip().lower()
        mapping = {
            "x": [1, 0, 0], "y": [0, 1, 0], "z": [0, 0, 1],
            "a": [1, 0, 0], "b": [0, 1, 0], "c": [0, 0, 1],
        }
        if key not in mapping:
            raise ValueError(f"未知旋转轴：{axis}")
        vec = np.asarray(mapping[key], dtype=float)
    else:
        vec = np.asarray(axis, dtype=float).reshape(3)
    norm = float(np.linalg.norm(vec))
    if norm < 1e-12:
        raise ValueError("旋转轴不能为零向量")
    vec = vec / norm
    theta = math.radians(float(angle_deg))
    x, y, z = vec
    c, s, t = math.cos(theta), math.sin(theta), 1.0 - math.cos(theta)
    return np.array([
        [t * x * x + c, t * x * y - s * z, t * x * z + s * y],
        [t * x * y + s * z, t * y * y + c, t * y * z - s * x],
        [t * x * z - s * y, t * y * z + s * x, t * z * z + c],
    ])


def rotate_atoms(
    atoms: Atoms,
    angle: float,
    axis: Any = "z",
    center: Any = None,
    indices: Sequence[int] | None = None,
    rotate_cell: bool | None = None,
) -> Atoms:
    """绕轴旋转结构或选中原子。

    axis: 'x'/'y'/'z'、'a'/'b'/'c'（晶格矢量）或三维向量。
    center: None（整体旋转时绕原点及晶胞矢量一起转；局部旋转时绕所选原子质心）、
            'centroid'、'cell'（晶胞中心）、或 [x, y, z] 笛卡尔坐标。
    整体旋转（indices=None）默认同时旋转晶胞；局部旋转（给定 indices）只转原子。
    """
    result = copy_atoms(atoms)
    cell = np.asarray(result.cell.array, dtype=float)
    if isinstance(axis, str) and axis.strip().lower() in ("a", "b", "c"):
        vector = cell["abc".index(axis.strip().lower())]
    else:
        vector = axis
    rot = _rotation_matrix(vector, angle)
    positions = np.asarray(result.positions, dtype=float)
    whole = indices is None
    if rotate_cell is None:
        rotate_cell = whole
    idx = list(range(len(result))) if whole else list(indices)
    if isinstance(center, str):
        key = center.strip().lower()
        if key == "origin":
            pivot = np.zeros(3)
        elif key in ("cell", "center", "cell_center"):
            pivot = 0.5 * np.sum(cell, axis=0)
        elif key == "centroid":
            pivot = positions[idx].mean(axis=0) if idx else np.zeros(3)
        else:
            raise ValueError(f"未知旋转中心：{center}")
    elif center is not None:
        pivot = np.asarray(center, dtype=float).reshape(3)
    else:
        pivot = np.zeros(3) if whole else (positions[idx].mean(axis=0) if idx else np.zeros(3))
    if rotate_cell:
        new_cell = cell @ rot.T  # 行向量右乘 R^T = R @ v
        result.set_cell(new_cell, scale_atoms=False)
    if idx:
        positions[idx] = (positions[idx] - pivot) @ rot.T + pivot
        result.set_positions(positions, apply_constraint=False)
    return result


# --------------------------------------------------------------------------- #
# 原子增删改
# --------------------------------------------------------------------------- #
def add_atom(
    atoms: Atoms,
    symbol: str,
    position: Sequence[float],
    frac: bool = False,
) -> tuple[Atoms, int]:
    """添加一个原子，返回 (新结构, 新原子在新结构中的 0-based 索引)。"""
    symbol = normalize_symbol(symbol)
    cell = np.asarray(atoms.cell.array, dtype=float)
    pos = np.asarray(position, dtype=float).reshape(3)
    cart = pos @ cell if frac else pos
    result = copy_atoms(atoms)
    symbols = result.get_chemical_symbols() + [symbol]
    positions = np.vstack([np.asarray(result.positions, dtype=float), cart[None, :]])
    mask = np.concatenate([fixed_mask(result), [False]])
    new_atoms = Atoms(symbols=symbols, positions=positions, cell=cell, pbc=result.pbc)
    new_atoms.info = dict(result.info)
    set_fixed_mask(new_atoms, mask)
    normalized, inverse = normalize_atoms(new_atoms)
    return normalized, inverse[len(symbols) - 1]


def delete_atoms(atoms: Atoms, indices: Any) -> Atoms:
    """删除给定原子（支持 '1-5,8' 或 0-based 索引列表）。"""
    idx = _resolve_indices(atoms, indices)
    keep = [i for i in range(len(atoms)) if i not in set(idx)]
    if not keep:
        raise ValueError("不能删除全部原子")
    result = copy_atoms(atoms)[keep]
    result.set_cell(atoms.cell, scale_atoms=False)
    result.info = dict(atoms.info)
    mask = fixed_mask(atoms)[keep]
    set_fixed_mask(result, mask)
    return result


def modify_atoms(
    atoms: Atoms,
    indices: Any,
    element: str | None = None,
    position: Sequence[float] | None = None,
    frac: bool = False,
    delta: Sequence[float] | None = None,
    delta_frac: bool = False,
    scale: float | None = None,
) -> Atoms:
    """修改选中原子的元素 / 坐标（绝对或相对）/ 相对质心缩放。"""
    idx = _resolve_indices(atoms, indices)
    if not idx:
        raise ValueError("没有选中任何原子")
    result = copy_atoms(atoms)
    cell = np.asarray(result.cell.array, dtype=float)
    positions = np.asarray(result.positions, dtype=float)
    symbols = result.get_chemical_symbols()
    if element is not None:
        new_symbol = normalize_symbol(element)
        for i in idx:
            symbols[i] = new_symbol
    if position is not None:
        pos = np.asarray(position, dtype=float)
        if pos.ndim == 1:
            if len(idx) != 1:
                raise ValueError("多个原子同时修改坐标时请提供 positions 列表或使用 delta 平移")
            cart = pos @ cell if frac else pos
            positions[idx[0]] = cart
        else:
            if len(pos) != len(idx):
                raise ValueError("positions 数量与选中原子数不一致")
            positions[idx] = pos @ cell if frac else pos
    if delta is not None:
        vec = np.asarray(delta, dtype=float).reshape(3)
        positions[idx] += vec @ cell if delta_frac else vec
    if scale is not None:
        factor = float(scale)
        if factor <= 0:
            raise ValueError("缩放系数必须为正")
        centroid = positions[idx].mean(axis=0)
        positions[idx] = centroid + (positions[idx] - centroid) * factor
    mask = fixed_mask(atoms)
    new_atoms = Atoms(symbols=symbols, positions=positions, cell=cell, pbc=result.pbc)
    new_atoms.info = dict(result.info)
    set_fixed_mask(new_atoms, mask)
    if element is not None:
        new_atoms, _ = normalize_atoms(new_atoms)
    return new_atoms


def _resolve_indices(atoms: Atoms, indices: Any) -> list[int]:
    """兼容 0-based 索引列表与 1-based 字符串（'1-5,8'）。"""
    if isinstance(indices, str):
        return parse_index_spec(indices, len(atoms))
    if isinstance(indices, (list, tuple, set, np.ndarray)):
        values = [int(v) for v in indices]
        # 传入的整数列表一律视为 0-based 索引（工具层已把 1-based 转成 0-based）
        return [i for i in values if 0 <= i < len(atoms)]
    value = int(indices)
    return [value] if 0 <= value < len(atoms) else []


# --------------------------------------------------------------------------- #
# 固定 / 取消固定
# --------------------------------------------------------------------------- #
def set_fixed(atoms: Atoms, indices: Any, fixed: bool = True) -> Atoms:
    idx = _resolve_indices(atoms, indices)
    mask = fixed_mask(atoms).copy()
    mask[idx] = bool(fixed)
    result = copy_atoms(atoms)
    set_fixed_mask(result, mask)
    return result


def fixed_indices_from_spec(atoms: Atoms, spec: dict[str, Any]) -> list[int]:
    """按层 / 高度 / 条件解析固定对象。spec 支持：
    layers(底部层数, side=bottom/top) / z_min,z_max / frac_c_min,frac_c_max / indices / elements
    """
    natoms = len(atoms)
    selected = set(range(natoms))
    used = False
    layers = spec.get("layers")
    if layers is not None:
        groups = layer_groups(atoms, tol=float(spec.get("tol", DEFAULT_LAYER_TOL)))
        n = max(0, int(layers))
        side = str(spec.get("side", "bottom")).lower()
        pick: set[int] = set()
        if side == "top":
            for group in (groups[len(groups) - n:] if n > 0 else []):
                pick.update(group)
        else:
            for group in groups[:n]:
                pick.update(group)
        selected &= pick
        used = True
    for key in ("z_min", "z_max", "frac_c_min", "frac_c_max", "indices"):
        if spec.get(key) not in (None, ""):
            used = True
    if spec.get("elements") or spec.get("element"):
        used = True
    if not used:
        raise ValueError("请指定固定的条件（layers / z_min / z_max / indices / elements）")
    # 复用结构选择器
    from .structure import select_indices

    query = {k: v for k, v in spec.items() if k not in ("layers", "side", "tol")}
    if layers is not None:
        # layers 结果已经算好：与其余条件求交
        rest = {k: v for k, v in query.items()}
        if rest:
            return sorted(selected & set(select_indices(atoms, rest)))
        return sorted(selected)
    return sorted(select_indices(atoms, query))


# --------------------------------------------------------------------------- #
# 切分
# --------------------------------------------------------------------------- #
def _subset(atoms: Atoms, idx: Sequence[int], all_fixed: bool | None = None, all_free: bool = False) -> Atoms:
    idx = list(idx)
    if not idx:
        raise ValueError("子结构为空")
    result = copy_atoms(atoms)[idx]
    result.set_cell(atoms.cell, scale_atoms=False)
    result.info = dict(atoms.info)
    mask = fixed_mask(atoms)[idx]
    if all_fixed is True:
        mask = np.ones(len(idx), dtype=bool)
    elif all_free:
        mask = np.zeros(len(idx), dtype=bool)
    set_fixed_mask(result, mask)
    return result


def split_atoms(atoms: Atoms, mode: str = "fixed", **params: Any) -> list[dict[str, Any]]:
    """切分结构为若干子结构。

    mode:
      fixed     -> A_fixed（固定原子，全 F）、B_free（其余原子）、AB_all
      layers    -> parts=n 或 cuts=[z1, z2...]（笛卡尔 z 分割点），按高度切
      fragments -> 按共价键连通分量切分成分子/片段
      species   -> 按元素切分
      indices   -> indices 选中的原子与其余原子
    """
    mode = (mode or "fixed").strip().lower()
    natoms = len(atoms)
    if mode == "fixed":
        mask = fixed_mask(atoms)
        fixed_idx = np.flatnonzero(mask).tolist()
        free_idx = np.flatnonzero(~mask).tolist()
        if not fixed_idx:
            raise ValueError("当前结构没有固定原子（无 F F F 标记），无法按固定/自由切分")
        parts = []
        parts.append({"name": "A_fixed", "atoms": _subset(atoms, fixed_idx, all_fixed=True), "note": f"固定原子 {len(fixed_idx)} 个（全 F）"})
        if free_idx:
            parts.append({"name": "B_free", "atoms": _subset(atoms, free_idx, all_free=True), "note": f"自由原子 {len(free_idx)} 个（全部可弛豫）"})
        parts.append({"name": "AB_all", "atoms": copy_atoms(atoms), "note": f"完整结构 {natoms} 个（保留原 T/F）"})
        return parts
    if mode == "layers":
        parts_atoms: list[tuple[str, Atoms]] = []
        if params.get("cuts"):
            cuts = sorted(float(v) for v in params["cuts"])
            z = np.asarray(atoms.positions, dtype=float)[:, 2]
            edges = [-np.inf] + cuts + [np.inf]
            for i in range(len(edges) - 1):
                idx = np.flatnonzero((z >= edges[i]) & (z < edges[i + 1])).tolist()
                if idx:
                    label = f"part{i + 1}"
                    parts_atoms.append((label, _subset(atoms, idx)))
        else:
            n_parts = max(2, int(params.get("parts", 2)))
            groups = layer_groups(atoms, tol=float(params.get("tol", DEFAULT_LAYER_TOL)))
            if len(groups) < n_parts:
                raise ValueError(f"检测到 {len(groups)} 个原子层，不足以切成 {n_parts} 份")
            chunks: list[list[int]] = []
            base = len(groups) // n_parts
            extra = len(groups) % n_parts
            start = 0
            for i in range(n_parts):
                size = base + (1 if i < extra else 0)
                idx: list[int] = []
                for group in groups[start:start + size]:
                    idx.extend(group)
                chunks.append(idx)
                start += size
            for i, idx in enumerate(chunks):
                parts_atoms.append((f"part{i + 1}", _subset(atoms, idx)))
        result = []
        for label, sub in parts_atoms:
            layers = len(layer_groups(sub)) if len(sub) else 0
            result.append({"name": label, "atoms": sub, "note": f"{len(sub)} 个原子，{layers} 层"})
        return result
    if mode == "fragments":
        if natoms == 1:
            return [{"name": "frag1", "atoms": copy_atoms(atoms), "note": "1 个原子"}]
        cutoffs = natural_cutoffs(atoms, mult=float(params.get("mult", 1.15)))
        try:
            i_idx, j_idx = neighbor_list("ij", atoms, cutoffs)
        except Exception:
            i_idx, j_idx = np.array([], dtype=int), np.array([], dtype=int)
        parent = list(range(natoms))

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for a, b in zip(i_idx.tolist(), j_idx.tolist()):
            if a == b:
                continue
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[rb] = ra
        comps: dict[int, list[int]] = {}
        for i in range(natoms):
            comps.setdefault(find(i), []).append(i)
        ordered = sorted(comps.values(), key=lambda c: (-len(c), c[0]))
        result = []
        for n, idx in enumerate(ordered, start=1):
            sub = _subset(atoms, idx)
            formula = full_formula(sub.get_chemical_symbols())
            result.append({"name": f"frag{n}_{formula}", "atoms": sub, "note": f"{len(idx)} 个原子（{formula}）"})
        return result
    if mode == "species":
        symbols = atoms.get_chemical_symbols()
        order: list[str] = []
        for s in symbols:
            if s not in order:
                order.append(s)
        result = []
        for s in order:
            idx = [i for i, v in enumerate(symbols) if v == s]
            result.append({"name": f"{s}_part", "atoms": _subset(atoms, idx), "note": f"{s} 原子 {len(idx)} 个"})
        return result
    if mode == "indices":
        idx = _resolve_indices(atoms, params.get("indices"))
        if not idx:
            raise ValueError("未选中原子")
        rest = [i for i in range(natoms) if i not in set(idx)]
        result = [{"name": "selected", "atoms": _subset(atoms, idx), "note": f"选中 {len(idx)} 个原子"}]
        if rest:
            result.append({"name": "rest", "atoms": _subset(atoms, rest), "note": f"其余 {len(rest)} 个原子"})
        return result
    raise ValueError(f"未知的切分模式：{mode}")
