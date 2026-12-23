# -*- coding: utf-8 -*-
"""二元异质结晶格匹配引擎（GUI 后端）。

这是 ``Binary-heterojunction.py`` 遍历过程的逐条对应实现：

1. 读取结构，直接取 cell 的 **a、b** 矢量（第一、二行；GUI 不再额外乘变换矩阵，
   引擎 API 仍保留可选的 M 参数，默认单位阵）；
2. 对每层用整数矩阵 N 遍历 ``range(-k, k)`` 的四个分量：

   ``rotated = N · [a, b]``，即
   ``new_a = n11·a + n12·b``、``new_b = n21·a + n22·b``（第 1 行 ↔ a，第 2 行 ↔ b）；

3. 每个超胞算出 (a, b, γ)，保留
   ``0 < a < 长度上限``、``0 < b < 长度上限``、``角度下限 < γ < 角度上限`` 的候选
   （与原脚本 ``get_lst`` 的过滤条件一致，**不对候选去重、不翻转矩阵符号**）；
4. 两层候选**全部两两配对**，计算

   ``失配a = |a_up − a_dn| / ((a_up + a_dn)/2)``（b 同理）、``Δγ = |γ_up − γ_dn|``；

   同时满足 ``失配a < 长度上限``、``失配b < 长度上限``、``Δγ < 角度上限`` 的组合就是结果，
   并按原脚本的 ``label_`` 规则去掉完全相同的重复项（保留第一次出现的那条）；
5. 结果按 ``N(atom) = 倍数(UP)·原子数(UP) + 倍数(DN)·原子数(DN)`` 升序给出，
   其中倍数 = ``|det M| · |det N|``（相对文件里的原始 cell；GUI 中 M = I）。

与原脚本唯一的差别：面内长度/夹角按**三维矢量**计算（``a = |a_vec|``、
``γ = angle(a_vec, b_vec)``），因此 c 轴不在 z 上的 slab 也正确；
当 c 轴沿 z 时与二维投影完全等价。
"""

from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass
from typing import Callable, Optional, Sequence

import numpy as np
from ase import Atoms
from ase.io import read as ase_read

__all__ = [
    "DEFAULT_PARAMS",
    "IDENTITY",
    "IDENTITY3",
    "MatchingParams",
    "MatchResult",
    "MatchOutcome",
    "read_structure",
    "as_matrix3",
    "cell_matrix",
    "supercell_cell",
    "describe",
    "layer_summary",
    "generate_candidates",
    "run_matching",
    "render_report",
    "MAX_RESULTS",
]

DEFAULT_PARAMS = {
    "length_tol": 0.05,      # 长度失配率上限（相对共同平均值）
    "angle_tol": 5.0,        # 角度失配上限（度）
    "max_length": 12.0,      # 超胞 a、b 长度上限（Å）
    "angle_min": 25.0,       # 超胞夹角下限（度）
    "angle_max": 155.0,      # 超胞夹角上限（度）
    "k": 7,                  # 整数矩阵元素范围 range(-k, k)
}

IDENTITY = ((1, 0), (0, 1))
IDENTITY3 = ((1, 0, 0), (0, 1, 0), (0, 0, 1))
MAX_RESULTS = 4000

# 去重键（mean_a, mean_b, rate_a, rate_b, γ_up, γ_dn）的 1D structured 视图，
# 用于对配对结果批量去重；比 np.unique(axis=0) 快很多。
_KEY_DTYPE = np.dtype([(f"f{index}", np.float64) for index in range(6)])
# 候选超胞的 (a, b, γ) 去重键：同一组 (a,b,γ) 的矩阵在匹配中完全等价，
# 只保留原遍历顺序里的第一条即可。
_TRIPLE_DTYPE = np.dtype([(f"f{index}", np.float64) for index in range(3)])


# --------------------------------------------------------------------------- #
# 结构读取
# --------------------------------------------------------------------------- #
def _looks_like_symbol(token: str) -> bool:
    from ase.data import atomic_numbers

    return bool(token) and token.capitalize() in atomic_numbers


def _read_castep_cell(path: str) -> Atoms:
    """解析 CASTEP ``.cell``（LATTICE_CART + POSITIONS_FRAC）。"""
    with open(path, "r", encoding="utf-8", errors="ignore") as handle:
        text = handle.read()
    lattice = re.findall(
        r"%BLOCK\s+LATTICE_CART\s*\n(.*?)%ENDBLOCK\s+LATTICE_CART", text, re.S | re.I
    )
    positions = re.findall(
        r"%BLOCK\s+POSITIONS_FRAC\s*\n(.*?)%ENDBLOCK\s+POSITIONS_FRAC", text, re.S | re.I
    )
    if not lattice or not positions:
        raise ValueError("未找到 LATTICE_CART / POSITIONS_FRAC 区块，不是有效的 CASTEP .cell 文件")
    numbers = [float(value) for value in lattice[0].split()[:9]]
    if len(numbers) != 9:
        raise ValueError("LATTICE_CART 区块中的晶格矩阵不完整")
    symbols: list[str] = []
    fractions: list[list[float]] = []
    for line in positions[0].splitlines():
        tokens = line.split()
        if len(tokens) < 4 or not _looks_like_symbol(tokens[0]):
            continue
        symbols.append(tokens[0].capitalize())
        fractions.append([float(value) for value in tokens[1:4]])
    if not symbols:
        raise ValueError("POSITIONS_FRAC 区块中没有可识别的原子")
    return Atoms(
        symbols=symbols,
        scaled_positions=fractions,
        cell=np.array(numbers, dtype=float).reshape(3, 3),
        pbc=True,
    )


def read_structure(path: str) -> Atoms:
    """读取 .cif / .xsd / .cell / POSCAR 结构文件。"""
    import os

    name = os.path.basename(path).upper()
    ext = os.path.splitext(path)[1].lower()
    if ext == ".cell":
        atoms = _read_castep_cell(path)
    elif ext == ".xsd":
        atoms = ase_read(path, format="xsd")
    elif ext in (".cif", ".mcif"):
        atoms = ase_read(path, format="cif")
    elif ext in (".vasp", ".poscar", ".contcar", ".pvcar") or name.startswith(
        ("POSCAR", "CONTCAR")
    ):
        atoms = ase_read(path, format="vasp")
    else:
        try:
            atoms = ase_read(path)
        except Exception:
            atoms = ase_read(path, format="vasp")
    if atoms is None or len(atoms) == 0:
        raise ValueError("结构文件中没有原子")
    atoms.pbc = True
    return atoms


# --------------------------------------------------------------------------- #
# 晶格矢量矩阵（界面输入的 3×3）
# --------------------------------------------------------------------------- #
def cell_matrix(atoms: Atoms) -> np.ndarray:
    """文件里的 3×3 晶格矢量（行 = a、b、c）。"""
    return np.asarray(atoms.cell.array, dtype=float).copy()


def as_matrix3(matrix: Sequence[Sequence[float]] = IDENTITY3) -> np.ndarray:
    """校验并返回 3×3 整数矩阵。"""
    array = np.asarray(matrix, dtype=float)
    if array.shape != (3, 3):
        raise ValueError("晶格矢量矩阵需要 3×3 整数")
    rounded = np.rint(array)
    if not np.allclose(rounded, array, atol=1e-9):
        raise ValueError("晶格矢量矩阵的分量必须是整数")
    if abs(float(np.linalg.det(rounded))) < 1e-9:
        raise ValueError("晶格矢量矩阵的行列式为 0，无法使用")
    return rounded.astype(int)


def supercell_cell(atoms: Atoms, matrix: Sequence[Sequence[float]] = IDENTITY3) -> np.ndarray:
    """``new = M × old``：返回作用矩阵后的 3×3 晶格矢量。"""
    return as_matrix3(matrix) @ cell_matrix(atoms)


def describe(a_vec: np.ndarray, b_vec: np.ndarray) -> dict:
    """由两条晶格矢量给出 a / b / γ / 面积。"""
    a_vec = np.asarray(a_vec, dtype=float)
    b_vec = np.asarray(b_vec, dtype=float)
    a = float(np.linalg.norm(a_vec))
    b = float(np.linalg.norm(b_vec))
    area = float(np.linalg.norm(np.cross(a_vec, b_vec)))
    cos = float(np.dot(a_vec, b_vec) / (a * b)) if a * b > 0 else 1.0
    return {
        "a": a,
        "b": b,
        "gamma": float(math.degrees(math.acos(max(-1.0, min(1.0, cos))))),
        "area": area,
    }


def layer_summary(atoms: Atoms, matrix: Sequence[Sequence[float]] = IDENTITY3) -> dict:
    """某层在给定 3×3 矩阵下的面内参数、c 长度与原子数。"""
    cell = supercell_cell(atoms, matrix)
    info = describe(cell[0], cell[1])
    factor = int(round(abs(float(np.linalg.det(as_matrix3(matrix))))))
    c_length = float(np.linalg.norm(cell[2]))
    info.update(
        {
            "c": c_length,
            "atoms": len(atoms),
            "factor": max(1, factor),
            "super_atoms": max(1, factor) * len(atoms),
            "cell": cell,
        }
    )
    return info


# --------------------------------------------------------------------------- #
# 遍历参数
# --------------------------------------------------------------------------- #
@dataclass
class MatchingParams:
    length_tol: float = 0.05
    angle_tol: float = 5.0
    max_length: float = 12.0
    angle_min: float = 25.0
    angle_max: float = 155.0
    k: int = 7

    def as_dict(self) -> dict:
        return {
            "length_tol": self.length_tol,
            "angle_tol": self.angle_tol,
            "max_length": self.max_length,
            "angle_min": self.angle_min,
            "angle_max": self.angle_max,
            "k": self.k,
        }


@dataclass
class CandidateSet:
    """一层的候选超胞：矩阵按遍历顺序排列，与 a、b、γ 一一对应。"""

    matrices: np.ndarray  # (n, 2, 2) 遍历矩阵 N（不排序、不缺省）
    a: np.ndarray
    b: np.ndarray
    gamma: np.ndarray
    area: np.ndarray
    cells: np.ndarray      # |det N|，即面积扩大倍数
    base_area: float

    def __len__(self) -> int:
        return len(self.a)


def generate_candidates(
    a_vec: np.ndarray,
    b_vec: np.ndarray,
    params: MatchingParams,
) -> CandidateSet:
    """遍历 ``range(-k, k)`` 的四个分量，返回满足长度/角度约束的候选。

    与 ``Binary-heterojunction.py`` 相同：``N = [[n11, n12], [n21, n22]]``，
    ``new_a = n11·a + n12·b``、``new_b = n21·a + n22·b``；候选**不去重、不翻转符号**，
    顺序就是四重循环的字典序。

    a、b、γ 与命令行脚本 ``get_ab_theata`` 一样先保留 6 位小数再参与过滤，
    这样 ``30°`` / ``150°`` 这类正好落在边界上的候选不会被多算或少算。
    """
    a_vec = np.asarray(a_vec, dtype=float)
    b_vec = np.asarray(b_vec, dtype=float)
    base_area = float(np.linalg.norm(np.cross(a_vec, b_vec)))
    if base_area < 1e-10:
        raise ValueError("cell 的 a、b 矢量共线，无法确定面内晶格")

    limit = float(params.max_length)
    angle_min = float(params.angle_min)
    angle_max = float(params.angle_max)

    def empty() -> CandidateSet:
        return CandidateSet(
            matrices=np.empty((0, 2, 2), dtype=int),
            a=np.empty(0),
            b=np.empty(0),
            gamma=np.empty(0),
            area=np.empty(0),
            cells=np.empty(0, dtype=int),
            base_area=base_area,
        )

    k = max(1, int(params.k))
    grid = np.arange(-k, k, dtype=np.int16)
    g1, g2 = np.meshgrid(grid, grid, indexing="ij")
    rows = np.stack([g1.ravel(), g2.ravel()], axis=1).astype(np.int16)  # (m, 2)
    vectors = rows @ np.vstack([a_vec, b_vec])                          # (m, 3)
    raw_lengths = np.linalg.norm(vectors, axis=1)
    lengths = np.round(raw_lengths, 6)

    # 先按单条矢量的长度过滤，后面的角度矩阵只对有效行计算。
    # 原脚本要求两个方向都满足 0 < a,b < 长度上限。
    valid = (lengths > 1e-9) & (lengths < limit)
    if not valid.any():
        return empty()
    rows = rows[valid]
    vectors = vectors[valid]
    raw_lengths = raw_lengths[valid]
    lengths = lengths[valid]

    # angle_min < γ < angle_max 等价于 cos(angle_max) < cosγ < cos(angle_min)。
    # 先按 cos 过滤，避免对全部 (2k)^4 个候选做 arccos；再用 6 位小数后的角度复核。
    dots = vectors @ vectors.T
    denominator = np.outer(raw_lengths, raw_lengths)
    cos = np.zeros_like(denominator)
    np.divide(dots, denominator, out=cos, where=denominator > 1e-12)
    np.clip(cos, -1.0, 1.0, out=cos)
    low_cos = math.cos(math.radians(angle_max))
    high_cos = math.cos(math.radians(angle_min))
    eps = 1e-6  # 覆盖 6 位小数取整带来的 cos 边界误差
    mask = (cos > low_cos - eps) & (cos < high_cos + eps)
    i1, i2 = np.nonzero(mask)
    if len(i1) == 0:
        return empty()

    angles = np.round(np.degrees(np.arccos(cos[i1, i2])), 6)
    keep = (angles > angle_min) & (angles < angle_max)
    i1 = i1[keep]
    i2 = i2[keep]
    angles = angles[keep]
    if len(i1) == 0:
        return empty()

    matrices = np.stack([rows[i1], rows[i2]], axis=1).astype(int)
    # 面积与面积倍数只在最终候选上计算（匹配阶段用 cells，不再用 area）。
    area = raw_lengths[i1] * raw_lengths[i2] * np.sin(np.radians(angles))
    determinant = (
        matrices[:, 0, 0] * matrices[:, 1, 1]
        - matrices[:, 0, 1] * matrices[:, 1, 0]
    )
    return CandidateSet(
        matrices=matrices,
        a=lengths[i1],
        b=lengths[i2],
        gamma=angles,
        area=area,
        cells=np.abs(determinant).astype(int),
        base_area=base_area,
    )


def _dedupe_candidates(candidates: CandidateSet) -> CandidateSet:
    """按 (a, b, γ) 去掉等价候选，只保留遍历顺序里的第一条。

    同一组 (a,b,γ) 的矩阵面积、倍数、失配完全相同；原脚本的 ``label_``
    本来也只保留第一次出现的结果，所以提前去重不会改变最终输出。
    """
    count = len(candidates)
    if count <= 1:
        return candidates
    keys = np.column_stack((candidates.a, candidates.b, candidates.gamma))
    view = np.ascontiguousarray(keys).view(_TRIPLE_DTYPE).ravel()
    _, first = np.unique(view, return_index=True)
    if len(first) == count:
        return candidates
    first.sort()
    return CandidateSet(
        matrices=candidates.matrices[first],
        a=candidates.a[first],
        b=candidates.b[first],
        gamma=candidates.gamma[first],
        area=candidates.area[first],
        cells=candidates.cells[first],
        base_area=candidates.base_area,
    )


# --------------------------------------------------------------------------- #
# 配对
# --------------------------------------------------------------------------- #
@dataclass
class MatchResult:
    up_matrix: np.ndarray      # 遍历矩阵 N（2×2，原脚本的「矢量旋转矩阵」）
    dn_matrix: np.ndarray
    up_cell: np.ndarray        # 合成后的 3×3 晶格矢量（展示用）
    dn_cell: np.ndarray
    up_a: float
    up_b: float
    up_gamma: float
    dn_a: float
    dn_b: float
    dn_gamma: float
    mean_a: float
    mean_b: float
    mean_gamma: float
    rate_a: float
    rate_b: float
    delta_gamma: float
    up_cells: int              # 相对文件原始 cell 的总面积倍数 |det M|·|det N|
    dn_cells: int
    up_atoms: int              # up_cells × 文件中的原子数
    dn_atoms: int

    @property
    def n_atoms(self) -> int:
        return self.up_atoms + self.dn_atoms

    @property
    def rate_max(self) -> float:
        return max(self.rate_a, self.rate_b)

    @property
    def score(self) -> float:
        return self.rate_max + self.delta_gamma / 90.0


@dataclass
class MatchOutcome:
    results: list[MatchResult]
    params: dict
    up_name: str
    dn_name: str
    up_candidates: int
    dn_candidates: int
    up_summary: dict
    dn_summary: dict
    elapsed: float
    total: int
    truncated: bool = False


Progress = Optional[Callable[..., None]]


def _report(progress: Progress, message: str, fraction: float) -> None:
    if progress is None:
        return
    try:
        progress(message, fraction)
    except TypeError:  # 兼容只接收一个参数的回调
        progress(message)  # type: ignore[call-arg]


def _apply_matrix2(matrix2: np.ndarray, cell: np.ndarray) -> np.ndarray:
    """把 2×2 的超胞矩阵作用到 cell 的 a、b 两行，c 保持不变。"""
    matrix2 = np.asarray(matrix2, dtype=float)
    cell = np.asarray(cell, dtype=float)
    out = cell.copy()
    out[0] = matrix2[0, 0] * cell[0] + matrix2[0, 1] * cell[1]
    out[1] = matrix2[1, 0] * cell[0] + matrix2[1, 1] * cell[1]
    return out


def run_matching(
    up_atoms: Atoms,
    dn_atoms: Atoms,
    params: MatchingParams | dict,
    up_matrix: Sequence[Sequence[float]] = IDENTITY3,
    dn_matrix: Sequence[Sequence[float]] = IDENTITY3,
    up_name: str = "",
    dn_name: str = "",
    progress: Progress = None,
) -> MatchOutcome:
    """两层候选两两配对，按 N(atom) 升序返回（与原脚本一致）。"""
    if not isinstance(params, MatchingParams):
        params = MatchingParams(**params)
    started = time.perf_counter()

    up_cell = supercell_cell(up_atoms, up_matrix)
    dn_cell = supercell_cell(dn_atoms, dn_matrix)
    up_summary = layer_summary(up_atoms, up_matrix)
    dn_summary = layer_summary(dn_atoms, dn_matrix)
    # 用真实的 |a × b| 判断共线；不能用 xy 投影的行列式，否则 c 轴倾斜的
    # slab（如 (10-10) 面）会被误判，面积倍数也会算错。
    up_base_area = float(np.linalg.norm(np.cross(up_cell[0], up_cell[1])))
    dn_base_area = float(np.linalg.norm(np.cross(dn_cell[0], dn_cell[1])))
    if up_base_area < 1e-10 or dn_base_area < 1e-10:
        raise ValueError("cell 的 a、b 矢量共线，无法确定面内晶格")

    _report(progress, "遍历 UP 超胞…", 0.02)
    up = generate_candidates(up_cell[0], up_cell[1], params)
    _report(progress, "遍历 DN 超胞…", 0.20)
    dn = generate_candidates(dn_cell[0], dn_cell[1], params)
    if len(up) == 0 or len(dn) == 0:
        raise ValueError(
            "没有满足长度 / 夹角上限的超胞候选：请放宽「晶格长度上限」「晶格角度区间」或增大 k"
        )
    # 界面/报告里的候选数保持和原脚本一致（去重前的数量）
    up_candidates = len(up)
    dn_candidates = len(dn)
    # 同一 (a,b,γ) 的候选在配对时完全等价，提前去掉可大幅减少配对量
    up = _dedupe_candidates(up)
    dn = _dedupe_candidates(dn)

    tol = float(params.length_tol)
    gtol = float(params.angle_tol)
    up_m3 = as_matrix3(up_matrix)
    dn_m3 = as_matrix3(dn_matrix)
    # 界面上的 3×3 矩阵 M 已经扩大了 cell：最终倍数要把它一起算进去，
    # 否则 N(atom) 会比真实超胞少 |det M| 倍。
    up_factor = abs(int(round(float(np.linalg.det(up_m3)))))
    dn_factor = abs(int(round(float(np.linalg.det(dn_m3)))))

    max_results = max(0, int(MAX_RESULTS))
    total_up = len(up)
    step = max(1, total_up // 25)
    up_cell_counts = np.maximum(1, up_factor * up.cells)
    dn_cell_counts = np.maximum(1, dn_factor * dn.cells)
    up_atoms_of = up_cell_counts * len(up_atoms)
    dn_atoms_of = dn_cell_counts * len(dn_atoms)

    # 去重键缓冲：把 (mean_a, mean_b, rate_a, rate_b, γ_up, γ_dn) 和
    # (UP 索引, DN 索引) 分块收集，块内用 1D structured unique 去重，
    # 最后再合并一次。避免对百万级重复项逐条做 Python set / heap 操作。
    key_parts: list[np.ndarray] = []
    up_parts: list[np.ndarray] = []
    dn_parts: list[np.ndarray] = []
    unique_keys: list[np.ndarray] = []
    unique_up: list[np.ndarray] = []
    unique_dn: list[np.ndarray] = []
    buffered = 0
    flush_at = 300_000

    def flush() -> None:
        nonlocal buffered
        if not key_parts:
            return
        keys = np.concatenate(key_parts)
        ups = np.concatenate(up_parts)
        dns = np.concatenate(dn_parts)
        # 先按原脚本的生成顺序 (UP 索引, DN 索引) 排好；
        # 这样 unique 保留的就是每个键第一次出现的那条矩阵。
        gen_order = np.lexsort((dns, ups))
        keys = keys[gen_order]
        ups = ups[gen_order]
        dns = dns[gen_order]
        key_view = np.ascontiguousarray(keys).view(_KEY_DTYPE).ravel()
        _, first = np.unique(key_view, return_index=True)
        first.sort()
        unique_keys.append(keys[first])
        unique_up.append(ups[first])
        unique_dn.append(dns[first])
        key_parts.clear()
        up_parts.clear()
        dn_parts.clear()
        buffered = 0

    # 失配率 < tol 等价于 da/db 落在各自相对均值 ±tol 的窄窗口里；
    # |γ_up − γ_dn| < tol 同理。先按 a、b、γ 三个轴分别排序，每个 UP 候选
    # 取三个窗口中最小的两个求交集，再对交集做精确判据。
    order_a = np.argsort(dn.a, kind="stable")
    sorted_a = dn.a[order_a]
    order_b = np.argsort(dn.b, kind="stable")
    sorted_b = dn.b[order_b]
    order_g = np.argsort(dn.gamma, kind="stable")
    sorted_g = dn.gamma[order_g]
    hit_mask = np.zeros(len(dn), dtype=bool)
    gamma_eps = 1e-6  # 覆盖 6 位小数取整带来的边界误差

    for index in range(total_up):
        if index % step == 0:
            _report(progress, "面内失配配对…", 0.22 + 0.70 * index / max(1, total_up))
        ua, ub, ug = float(up.a[index]), float(up.b[index]), float(up.gamma[index])

        # 失配率、角度差都是严格小于，阈值 <= 0 时不可能有结果
        if tol <= 0.0 or gtol <= 0.0:
            continue

        windows = []
        if 0.0 < tol < 1.0:
            low = ua * (1.0 - tol) / (1.0 + tol)
            high = ua * (1.0 + tol) / (1.0 - tol)
            start = int(np.searchsorted(sorted_a, low, side="left"))
            end = int(np.searchsorted(sorted_a, high, side="right"))
            if end > start:
                windows.append(order_a[start:end])
            low = ub * (1.0 - tol) / (1.0 + tol)
            high = ub * (1.0 + tol) / (1.0 - tol)
            start = int(np.searchsorted(sorted_b, low, side="left"))
            end = int(np.searchsorted(sorted_b, high, side="right"))
            if end > start:
                windows.append(order_b[start:end])

        start = int(np.searchsorted(sorted_g, ug - gtol - gamma_eps, side="left"))
        end = int(np.searchsorted(sorted_g, ug + gtol + gamma_eps, side="right"))
        if end > start:
            windows.append(order_g[start:end])

        if not windows:
            continue
        if len(windows) == 1:
            cand = windows[0]
        else:
            windows.sort(key=len)
            first, second = windows[0], windows[1]
            hit_mask[first] = True
            cand = second[hit_mask[second]]
            hit_mask[first] = False
        if cand.size == 0:
            continue

        da = dn.a[cand]
        db = dn.b[cand]
        dg = dn.gamma[cand]

        # 与原脚本一致：失配率 = |a1 − a2| / (a1 + a2)（对共同平均值偏差的一半）
        rate_a = np.abs(ua - da) / (ua + da)
        rate_b = np.abs(ub - db) / (ub + db)
        # 原脚本对角度差再做一次 6 位小数取整
        delta = np.round(np.abs(ug - dg), 6)
        ok = (rate_a < tol) & (rate_b < tol) & (delta < gtol)
        positions = np.nonzero(ok)[0]
        if positions.size == 0:
            continue

        mean_a = 0.5 * (ua + da)
        mean_b = 0.5 * (ub + db)
        j_values = cand[positions]

        key_parts.append(
            np.column_stack(
                (
                    mean_a[positions],
                    mean_b[positions],
                    rate_a[positions],
                    rate_b[positions],
                    np.full(positions.shape, ug, dtype=float),
                    dg[positions],
                )
            )
        )
        up_parts.append(np.full(positions.shape, index, dtype=np.int32))
        dn_parts.append(j_values.astype(np.int32, copy=False))
        buffered += positions.size
        if buffered >= flush_at:
            flush()

    flush()
    _report(progress, "整理结果…", 0.94)
    if unique_keys:
        merged_keys = np.concatenate(unique_keys)
        key_view = np.ascontiguousarray(merged_keys).view(_KEY_DTYPE).ravel()
        _, first = np.unique(key_view, return_index=True)
        first.sort()
        up_index = np.concatenate(unique_up)[first]
        dn_index = np.concatenate(unique_dn)[first]
    else:
        up_index = np.empty(0, dtype=np.int32)
        dn_index = np.empty(0, dtype=np.int32)

    total = int(up_index.size)
    if max_results > 0 and total > 0:
        n_atoms = up_atoms_of[up_index] + dn_atoms_of[dn_index]
        # 按 (N(atom), UP 索引, DN 索引) 排序，等价于完整结果的稳定排序
        order = np.lexsort((dn_index, up_index, n_atoms))
        chosen = order[:max_results]
    else:
        chosen = np.empty(0, dtype=int)

    results: list[MatchResult] = []
    for pos in chosen.tolist():
        index = int(up_index[pos])
        j = int(dn_index[pos])
        ua, ub, ug = float(up.a[index]), float(up.b[index]), float(up.gamma[index])
        da, db, dg = float(dn.a[j]), float(dn.b[j]), float(dn.gamma[j])
        up_cells = int(up_cell_counts[index])
        dn_cells = int(dn_cell_counts[j])
        results.append(
            MatchResult(
                up_matrix=up.matrices[index].copy(),
                dn_matrix=dn.matrices[j].copy(),
                up_cell=_apply_matrix2(up.matrices[index], up_cell),
                dn_cell=_apply_matrix2(dn.matrices[j], dn_cell),
                up_a=ua,
                up_b=ub,
                up_gamma=ug,
                dn_a=da,
                dn_b=db,
                dn_gamma=dg,
                mean_a=0.5 * (ua + da),
                mean_b=0.5 * (ub + db),
                mean_gamma=0.5 * (ug + dg),
                rate_a=abs(ua - da) / (ua + da),
                rate_b=abs(ub - db) / (ub + db),
                delta_gamma=round(abs(ug - dg), 6),
                up_cells=up_cells,
                dn_cells=dn_cells,
                up_atoms=up_cells * len(up_atoms),
                dn_atoms=dn_cells * len(dn_atoms),
            )
        )

    elapsed = time.perf_counter() - started
    _report(progress, "完成", 1.0)
    return MatchOutcome(
        results=results,
        params=params.as_dict(),
        up_name=up_name,
        dn_name=dn_name,
        up_candidates=up_candidates,
        dn_candidates=dn_candidates,
        up_summary=up_summary,
        dn_summary=dn_summary,
        elapsed=elapsed,
        total=total,
        truncated=total > max_results,
    )


# --------------------------------------------------------------------------- #
# 文本报告
# --------------------------------------------------------------------------- #
def _matrix_text(matrix) -> str:
    return "[[{}, {}], [{}, {}]]".format(
        int(matrix[0][0]), int(matrix[0][1]), int(matrix[1][0]), int(matrix[1][1])
    )


def _cell_text(cell) -> str:
    return "[[{:.6f}, {:.6f}, {:.6f}], [{:.6f}, {:.6f}, {:.6f}], [{:.6f}, {:.6f}, {:.6f}]]".format(
        *np.asarray(cell, dtype=float).ravel()
    )


def render_report(outcome: MatchOutcome) -> str:
    import datetime

    params = outcome.params
    lines = ["=" * 84]
    lines.append(f"长度失配率上限: {params['length_tol']}")
    lines.append(f"角度失配上限:   {params['angle_tol']}")
    lines.append(f"晶格长度上限:   {params['max_length']}")
    lines.append(f"晶格角度下限:   {params['angle_min']}")
    lines.append(f"晶格角度上限:   {params['angle_max']}")
    lines.append(f"遍历深度系数k:  {params['k']}")
    lines.append("")
    lines.append(f"UP.文件:   {outcome.up_name}")
    lines.append(f"DN.文件:   {outcome.dn_name}")
    lines.append(f"UP.输入的晶格矩阵: {_cell_text(outcome.up_summary['cell'])}")
    lines.append(
        "UP.晶格参数: a = {:.6f}, b = {:.6f}, angle = {:.6f}".format(
            outcome.up_summary["a"], outcome.up_summary["b"], outcome.up_summary["gamma"]
        )
    )
    lines.append(f"UP.原子数目: {outcome.up_summary['atoms']}")
    lines.append(f"DN.输入的晶格矩阵: {_cell_text(outcome.dn_summary['cell'])}")
    lines.append(
        "DN.晶格参数: a = {:.6f}, b = {:.6f}, angle = {:.6f}".format(
            outcome.dn_summary["a"], outcome.dn_summary["b"], outcome.dn_summary["gamma"]
        )
    )
    lines.append(f"DN.原子数目: {outcome.dn_summary['atoms']}")
    if outcome.truncated:
        lines.append("")
        lines.append(
            f"注意：共 {outcome.total} 条结果，超过 {MAX_RESULTS} 条上限，"
            f"本报告只保留前 {len(outcome.results)} 条。"
        )
    lines.append("")
    lines.append("Run. [BG Time]:  " + datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    lines.append("")

    for index, item in enumerate(outcome.results, start=1):
        lines.append("=" * 84)
        lines.append("")
        lines.append(f"Item. {index:>5}")
        lines.append(f"UP.晶格矢量旋转矩阵: {_matrix_text(item.up_matrix)}")
        lines.append(f"UP.输出的晶格矩阵: {_cell_text(item.up_cell)}")
        lines.append(
            f"UP.输出的晶格参数: a={item.up_a:<10.6f}, b={item.up_b:<10.6f}, angle={item.up_gamma:<10.6f}"
        )
        lines.append(f"DN.晶格矢量旋转矩阵: {_matrix_text(item.dn_matrix)}")
        lines.append(f"DN.输出的晶格矩阵: {_cell_text(item.dn_cell)}")
        lines.append(
            f"DN.输出的晶格参数: a={item.dn_a:<10.6f}, b={item.dn_b:<10.6f}, angle={item.dn_gamma:<10.6f}"
        )
        lines.append(".." * 30)
        lines.append(f"UP_a : DN_a 失配= {item.rate_a:.4f}  => [average_a = {item.mean_a:.4f} ]")
        lines.append(f"UP_b : DN_b 失配= {item.rate_b:.4f}  => [average_b = {item.mean_b:.4f} ]")
        lines.append(
            f"UP_o : DN_o 角度= {item.delta_gamma:.4f}  => [average_o = {item.mean_gamma:.4f} ]"
        )
        lines.append(".." * 30)
        lines.append(f"UP.格子面积扩大倍数 {item.up_cells}")
        lines.append(f"DN.格子面积扩大倍数 {item.dn_cells}")
        lines.append(
            f"UP.初始格子原子数目= {outcome.up_summary['atoms']:<4}   [ Total = {item.up_atoms:<5} ]"
        )
        lines.append(
            f"DN.初始格子原子数目= {outcome.dn_summary['atoms']:<4}   [ Total = {item.dn_atoms:<5} ]"
        )
        lines.append("")
        lines.append(
            "计算资源: N(atom)= {}  计算结果: average_a = {:.4f}  average_b = {:.4f}  "
            "average_o = {:.4f} ".format(item.n_atoms, item.mean_a, item.mean_b, item.mean_gamma)
        )
        lines.append("")

    lines.append("=" * 84)
    lines.append("")
    if outcome.truncated:
        lines.append(
            f"共计{outcome.total:>5}个结果，本报告列出前 {len(outcome.results)} 条，"
            "按 [ N(atom) ] 排序:"
        )
    else:
        lines.append(f"共计{len(outcome.results):>5}个结果，按 [ N(atom) ] 排序:")
    for index, item in enumerate(outcome.results, start=1):
        lines.append(
            "Item. {:>5}  计算资源: N(atom)={:<6}   average_a = {:.4f}  "
            "average_b = {:.4f}  average_o = {:.4f} ".format(
                index, item.n_atoms, item.mean_a, item.mean_b, item.mean_gamma
            )
        )
    lines.append("=" * 84)
    lines.append("")
    lines.append("Run. [ED Time]:  " + datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    return "\n".join(lines) + "\n"
