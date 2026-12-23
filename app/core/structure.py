"""结构信息、原子层分析、原子选择器与常见几何工具。"""
from __future__ import annotations

import math
import re
from typing import Any, Iterable

import numpy as np
from ase import Atoms
from ase.data import atomic_masses, atomic_numbers, covalent_radii
from ase.geometry import cellpar_to_cell, cell_to_cellpar

from .io import fixed_mask, full_formula, short_formula

DEFAULT_LAYER_TOL = 0.35


# --------------------------------------------------------------------------- #
# 晶格参数
# --------------------------------------------------------------------------- #
def lattice_parameters(atoms: Atoms) -> dict[str, float]:
    cell = np.asarray(atoms.cell.array, dtype=float)
    a, b, c, alpha, beta, gamma = cell_to_cellpar(cell)
    return {
        "a": float(a),
        "b": float(b),
        "c": float(c),
        "alpha": float(alpha),
        "beta": float(beta),
        "gamma": float(gamma),
        "volume": float(abs(np.linalg.det(cell))),
    }


def lattice_from_parameters(a: float, b: float, c: float, alpha: float, beta: float, gamma: float) -> np.ndarray:
    for name, value in (("a", a), ("b", b), ("c", c)):
        if value <= 0:
            raise ValueError(f"晶格长度 {name} 必须为正数")
    for name, value in (("alpha", alpha), ("beta", beta), ("gamma", gamma)):
        if not (0.0 < value < 180.0):
            raise ValueError(f"晶格角度 {name} 必须在 0–180° 之间")
    cell = np.asarray(
        cellpar_to_cell([float(a), float(b), float(c), float(alpha), float(beta), float(gamma)]),
        dtype=float,
    )
    if not np.all(np.isfinite(cell)) or abs(float(np.linalg.det(cell))) < 1e-8:
        raise ValueError("给定的晶格参数无法构成有效晶胞")
    return cell


def has_valid_cell(atoms: Atoms) -> bool:
    if atoms is None or len(atoms) == 0:
        return False
    cell = np.asarray(atoms.cell.array, dtype=float)
    return cell.shape == (3, 3) and bool(np.all(np.isfinite(cell))) and abs(float(np.linalg.det(cell))) > 1e-8


def surface_normal(atoms: Atoms) -> np.ndarray:
    """slab 表面法向：c 轴单位矢量（cleave-surface 生成的 slab 中 c 沿表面法向）。"""
    cell = np.asarray(atoms.cell.array, dtype=float)
    c = cell[2]
    norm = float(np.linalg.norm(c))
    if norm < 1e-12:
        return np.array([0.0, 0.0, 1.0])
    return c / norm


# --------------------------------------------------------------------------- #
# 原子层
# --------------------------------------------------------------------------- #
def _height_coordinate(atoms: Atoms, axis: Any = "c") -> np.ndarray:
    positions = np.asarray(atoms.positions, dtype=float)
    cell = np.asarray(atoms.cell.array, dtype=float)
    if isinstance(axis, str):
        key = axis.strip().lower()
        if key in ("a", "b", "c"):
            index = "abc".index(key)
            vec = cell[index]
            norm = float(np.linalg.norm(vec))
            if norm < 1e-12:
                raise ValueError(f"晶格矢量 {key} 长度为 0")
            return positions @ (vec / norm)
        if key in ("x", "y", "z"):
            axis = "xyz".index(key)
        else:
            raise ValueError(f"未知的层方向：{axis}")
    index = int(axis)
    if index not in (0, 1, 2):
        raise ValueError("层方向必须是 a/b/c 或 0/1/2")
    return positions[:, index]


def layer_groups(atoms: Atoms, tol: float = DEFAULT_LAYER_TOL, axis: Any = "c") -> list[list[int]]:
    """按沿法向的坐标把原子聚成原子层，返回自下而上排序的索引列表。"""
    if len(atoms) == 0:
        return []
    coords = _height_coordinate(atoms, axis)
    order = np.argsort(coords, kind="stable")
    groups: list[list[int]] = [[int(order[0])]]
    last = float(coords[order[0]])
    for raw in order[1:]:
        index = int(raw)
        value = float(coords[index])
        if value - last <= tol:
            groups[-1].append(index)
        else:
            groups.append([index])
        last = value
    return groups


def layer_count(atoms: Atoms, tol: float = DEFAULT_LAYER_TOL, axis: Any = "c") -> int:
    return len(layer_groups(atoms, tol=tol, axis=axis))


def slab_thickness(atoms: Atoms) -> float:
    if len(atoms) == 0:
        return 0.0
    s = _height_coordinate(atoms, "c")
    return float(s.max() - s.min())


def vacuum_thickness(atoms: Atoms) -> float:
    """slab 沿 c 方向两端真空厚度之和。"""
    if len(atoms) == 0:
        return 0.0
    c_len = float(np.linalg.norm(atoms.cell[2]))
    frac_c = np.asarray(atoms.get_scaled_positions(wrap=True), dtype=float)[:, 2]
    frac_c = frac_c - np.floor(frac_c)
    span = float(frac_c.max() - frac_c.min())
    return max(0.0, (1.0 - span) * c_len)


# --------------------------------------------------------------------------- #
# 结构摘要
# --------------------------------------------------------------------------- #
def structure_info(atoms: Atoms, include_layers: bool = True) -> dict[str, Any]:
    params = lattice_parameters(atoms) if abs(float(np.linalg.det(atoms.cell.array))) > 1e-8 else None
    mask = fixed_mask(atoms)
    symbols = atoms.get_chemical_symbols()
    info: dict[str, Any] = {
        "natoms": len(atoms),
        "formula": full_formula(symbols),
        "reduced_formula": short_formula(symbols),
        "counts": {s: symbols.count(s) for s in dict.fromkeys(symbols)},
        "fixed": int(mask.sum()),
        "free": int(len(atoms) - mask.sum()),
        "pbc": [bool(v) for v in atoms.pbc],
    }
    if params:
        info["lattice"] = {k: round(v, 6) for k, v in params.items()}
    if include_layers and len(atoms) > 0:
        try:
            groups = layer_groups(atoms)
            info["layers"] = len(groups)
            info["layer_sizes"] = [len(g) for g in groups]
            info["thickness"] = round(slab_thickness(atoms), 4)
            info["vacuum"] = round(vacuum_thickness(atoms), 4)
        except Exception:
            pass
    if len(atoms) > 0:
        positions = np.asarray(atoms.positions, dtype=float)
        info["z_range"] = [round(float(positions[:, 2].min()), 4), round(float(positions[:, 2].max()), 4)]
    return info


def info_text(atoms: Atoms, title: str = "") -> str:
    info = structure_info(atoms)
    lines = []
    if title:
        lines.append(f"文档：{title}")
    lines.append(f"原子数：{info['natoms']}（{info['formula']}，约简 {info['reduced_formula']}），固定 {info['fixed']} / 自由 {info['free']}")
    if "lattice" in info:
        lat = info["lattice"]
        lines.append(
            f"晶格：a={lat['a']:.4f} Å, b={lat['b']:.4f} Å, c={lat['c']:.4f} Å; "
            f"α={lat['alpha']:.3f}°, β={lat['beta']:.3f}°, γ={lat['gamma']:.3f}°; V={lat['volume']:.3f} Å³"
        )
    if "layers" in info:
        lines.append(f"原子层：{info['layers']} 层 {info['layer_sizes']}；厚度 {info['thickness']:.3f} Å，两端真空合计 {info['vacuum']:.3f} Å")
    lines.append(f"元素计数：" + " ".join(f"{k}{v}" for k, v in info["counts"].items()))
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# 原子选择器（1-based 索引输入）
# --------------------------------------------------------------------------- #
def parse_index_spec(spec: Any, natoms: int) -> list[int]:
    """解析 '1-5,8' / [1, 2] / 'all' 等索引描述，返回 0-based 索引列表。"""
    if spec is None:
        return list(range(natoms))
    if isinstance(spec, str):
        text = spec.strip().lower()
        if text in ("", "all", "*", "全部"):
            return list(range(natoms))
        indices: list[int] = []
        for part in re.split(r"[,，;；\s]+", text):
            if not part:
                continue
            if "-" in part and not part.startswith("-"):
                left, right = part.split("-", 1)
                start, end = int(left), int(right)
                step = 1 if end >= start else -1
                indices.extend(range(start, end + step, step))
            else:
                indices.append(int(part))
    elif isinstance(spec, (list, tuple, set, np.ndarray)):
        indices = [int(v) for v in spec]
    else:
        indices = [int(spec)]
    result = []
    for value in indices:
        index = value - 1
        if index < 0 or index >= natoms:
            raise ValueError(f"原子序号 {value} 超出范围（1–{natoms}）")
        if index not in result:
            result.append(index)
    return result


def _as_element_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        parts = re.split(r"[,，;；\s]+", value.strip())
    else:
        parts = [str(v) for v in value]
    return [p.strip().capitalize() for p in parts if p.strip()]


def select_indices(atoms: Atoms, spec: dict[str, Any] | None = None) -> list[int]:
    """按条件选择原子，返回 0-based 索引。

    支持条件（全部满足）：
      indices / elements / fixed / z_min / z_max / frac_c_min / frac_c_max /
      layers_from_bottom / layers_from_top / sphere [x,y,z,r] / box [[..],[..]] / invert
    """
    spec = dict(spec or {})
    natoms = len(atoms)
    selected = set(range(natoms))
    if spec.get("indices") not in (None, ""):
        selected &= set(parse_index_spec(spec["indices"], natoms))
    positions = np.asarray(atoms.positions, dtype=float)
    frac = np.asarray(atoms.get_scaled_positions(wrap=False), dtype=float)
    symbols = atoms.get_chemical_symbols()

    elements = _as_element_list(spec.get("elements") or spec.get("element"))
    if elements:
        selected &= {i for i, s in enumerate(symbols) if s in elements}
    if spec.get("fixed") is not None:
        mask = fixed_mask(atoms)
        if bool(spec["fixed"]):
            selected &= set(np.flatnonzero(mask).tolist())
        else:
            selected &= set(np.flatnonzero(~mask).tolist())
    if spec.get("z_min") is not None:
        selected &= set(np.flatnonzero(positions[:, 2] >= float(spec["z_min"])).tolist())
    if spec.get("z_max") is not None:
        selected &= set(np.flatnonzero(positions[:, 2] <= float(spec["z_max"])).tolist())
    if spec.get("frac_c_min") is not None:
        fc = frac[:, 2] - np.floor(frac[:, 2])
        selected &= set(np.flatnonzero(fc >= float(spec["frac_c_min"])).tolist())
    if spec.get("frac_c_max") is not None:
        fc = frac[:, 2] - np.floor(frac[:, 2])
        selected &= set(np.flatnonzero(fc <= float(spec["frac_c_max"])).tolist())
    if spec.get("layers_from_bottom") is not None or spec.get("layers_from_top") is not None:
        groups = layer_groups(atoms)
        bottom = spec.get("layers_from_bottom")
        top = spec.get("layers_from_top")
        bottom_pick: set[int] = set()
        top_pick: set[int] = set()
        if bottom is not None:
            for group in groups[: max(0, int(bottom))]:
                bottom_pick.update(group)
        if top is not None:
            n = max(0, int(top))
            for group in (groups[len(groups) - n:] if n > 0 else []):
                top_pick.update(group)
        if bottom is not None and top is not None:
            pick = bottom_pick & top_pick
        elif bottom is not None:
            pick = bottom_pick
        else:
            pick = top_pick
        selected &= pick
    if spec.get("sphere") is not None:
        cx, cy, cz, radius = [float(v) for v in spec["sphere"]]
        d = np.linalg.norm(positions - np.array([cx, cy, cz]), axis=1)
        selected &= set(np.flatnonzero(d <= radius).tolist())
    if spec.get("box") is not None:
        box = spec["box"]
        low = np.asarray(box[0], dtype=float)
        high = np.asarray(box[1], dtype=float)
        low, high = np.minimum(low, high), np.maximum(low, high)
        mask = np.all((positions >= low - 1e-9) & (positions <= high + 1e-9), axis=1)
        selected &= set(np.flatnonzero(mask).tolist())
    if spec.get("invert"):
        selected = set(range(natoms)) - selected
    return sorted(int(i) for i in selected)


# --------------------------------------------------------------------------- #
# 其他小工具
# --------------------------------------------------------------------------- #
def atomic_mass_sum(symbols: Iterable[str]) -> float:
    return float(sum(atomic_masses[atomic_numbers[s]] for s in symbols))


def element_options() -> list[str]:
    return [s for s in atomic_numbers.keys() if isinstance(s, str)]


def covalent_radius(symbol: str) -> float:
    return float(covalent_radii[atomic_numbers[symbol]])


def cell_center_cart(atoms: Atoms) -> np.ndarray:
    return 0.5 * np.sum(np.asarray(atoms.cell.array, dtype=float), axis=0)


def round_list(values: Iterable[float], digits: int = 4) -> list[float]:
    return [round(float(v), digits) for v in values]
