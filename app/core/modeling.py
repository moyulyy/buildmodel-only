"""建模辅助分析工具（无 GUI 依赖）：几何测量、成键分析、对称性、结构对比、slab 指标。

供主控智能体的模型建立 / 审查工具调用，也便于脚本与单元测试直接使用。
"""
from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np
from ase import Atoms
from ase.data import covalent_radii

from . import adsorb, structure
from .audit import BOND_FACTOR, STRONG_OVERLAP_FACTOR, WARN_OVERLAP_FACTOR
from .io import fixed_mask, full_formula, short_formula

_METAL_SYMBOLS = {
    "Li", "Be", "Na", "Mg", "Al", "K", "Ca", "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
    "Ga", "Rb", "Sr", "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn", "Cs", "Ba",
    "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu", "Hf", "Ta",
    "W", "Re", "Os", "Ir", "Pt", "Au", "Hg", "Tl", "Pb", "Bi", "Fr", "Ra", "Ac", "Th", "Pa", "U", "Np",
    "Pu", "Am", "Cm", "Bk", "Cf", "Es", "Fm", "Md", "No", "Lr",
}


# --------------------------------------------------------------------------- #
# 几何测量：距离 / 键角 / 二面角（支持最小镜像）
# --------------------------------------------------------------------------- #
def _use_mic(atoms: Atoms) -> bool:
    return bool(np.any(atoms.pbc)) and structure.has_valid_cell(atoms)


def _mic_vector(atoms: Atoms, i: int, j: int, mic: bool) -> np.ndarray:
    """返回原子 i → j 的位移矢量（尽可能使用最小镜像）。"""
    if mic:
        try:
            return np.asarray(atoms.get_distance(i, j, mic=True, vector=True), dtype=float)
        except Exception:
            pass
    return np.asarray(atoms.positions[j], dtype=float) - np.asarray(atoms.positions[i], dtype=float)


def measure_geometry(atoms: Atoms, indices: Sequence[int], mode: str = "auto") -> dict[str, Any]:
    """测量 2/3/4 个原子（0-based 序号）之间的距离、键角或二面角。

    mode: auto | distance | angle | dihedral；auto 按原子个数自动判断（2→distance，3→angle，4→dihedral）。
    返回 {'kind', 'indices'(1-based), 'value', 'unit', 'mic', 'text'}。
    """
    idx = [int(i) for i in indices]
    n = len(atoms)
    for i in idx:
        if i < 0 or i >= n:
            raise ValueError(f"原子序号超出范围：{i + 1}（当前结构共 {n} 个原子，序号从 1 开始）")
    kind = str(mode or "auto").strip().lower()
    if kind == "auto":
        kind = {2: "distance", 3: "angle", 4: "dihedral"}.get(len(idx), "")
    if kind == "distance":
        if len(idx) != 2:
            raise ValueError("距离测量需要恰好 2 个原子序号")
        mic = _use_mic(atoms)
        d = float(np.linalg.norm(_mic_vector(atoms, idx[0], idx[1], mic)))
        symbols = atoms.get_chemical_symbols()
        text = (
            f"距离 #{idx[0] + 1}({symbols[idx[0]]})–#{idx[1] + 1}({symbols[idx[1]]}) = "
            f"**{d:.4f} Å**" + ("（最小镜像）" if mic else "")
        )
        return {"kind": "distance", "indices": [i + 1 for i in idx], "value": d, "unit": "Å", "mic": mic, "text": text}
    if kind == "angle":
        if len(idx) != 3:
            raise ValueError("键角测量需要恰好 3 个原子序号（第二个为顶点原子）")
        i, j, k = idx
        mic = _use_mic(atoms)
        v1 = _mic_vector(atoms, j, i, mic)
        v2 = _mic_vector(atoms, j, k, mic)
        n1, n2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
        if n1 < 1e-9 or n2 < 1e-9:
            raise ValueError("键角测量失败：两个原子与顶点原子重合")
        cosv = float(np.clip(float(v1 @ v2) / (n1 * n2), -1.0, 1.0))
        angle = float(math.degrees(math.acos(cosv)))
        symbols = atoms.get_chemical_symbols()
        text = (
            f"键角 #{i + 1}({symbols[i]})–#{j + 1}({symbols[j]})–#{k + 1}({symbols[k]}) = "
            f"**{angle:.2f}°**" + ("（最小镜像）" if mic else "")
        )
        return {"kind": "angle", "indices": [x + 1 for x in idx], "value": angle, "unit": "°", "mic": mic, "text": text}
    if kind == "dihedral":
        if len(idx) != 4:
            raise ValueError("二面角测量需要恰好 4 个原子序号")
        i, j, k, l = idx
        mic = _use_mic(atoms)
        b0 = -_mic_vector(atoms, i, j, mic)
        b1 = _mic_vector(atoms, j, k, mic)
        b2 = _mic_vector(atoms, k, l, mic)
        nb1 = float(np.linalg.norm(b1))
        if nb1 < 1e-9:
            raise ValueError("二面角测量失败：中间两个原子重合")
        b1u = b1 / nb1
        v = b0 - float(b0 @ b1u) * b1u
        w = b2 - float(b2 @ b1u) * b1u
        x = float(v @ w)
        y = float(np.cross(b1u, v) @ w)
        angle = float(math.degrees(math.atan2(y, x)))
        symbols = atoms.get_chemical_symbols()
        labels = "–".join(f"#{x + 1}({symbols[x]})" for x in idx)
        text = f"二面角 {labels} = **{angle:.2f}°**" + ("（最小镜像）" if mic else "")
        return {"kind": "dihedral", "indices": [x + 1 for x in idx], "value": angle, "unit": "°", "mic": mic, "text": text}
    raise ValueError("mode 只能是 auto / distance / angle / dihedral，且 indices 分别需要 2 / 3 / 4 个原子")


# --------------------------------------------------------------------------- #
# 成键分析
# --------------------------------------------------------------------------- #
def bond_threshold(symbols: Sequence[str], i: int, j: int) -> float:
    return float(BOND_FACTOR * (covalent_radii[_atomic_number(symbols[i])] + covalent_radii[_atomic_number(symbols[j])]))


def _atomic_number(symbol: str) -> int:
    from ase.data import atomic_numbers

    return int(atomic_numbers.get(symbol, 6))


def _distance_matrix(atoms: Atoms) -> np.ndarray:
    n = len(atoms)
    mic = _use_mic(atoms)
    try:
        return np.asarray(atoms.get_all_distances(mic=mic), dtype=float)
    except Exception:
        diff = atoms.positions[:, None, :] - atoms.positions[None, :, :]
        return np.linalg.norm(diff, axis=-1)


def bond_analysis(atoms: Atoms, max_short: int = 12) -> dict[str, Any]:
    """成键方式与键长统计、配位数、孤立原子、重叠/过近接触列表。"""
    n = len(atoms)
    symbols = atoms.get_chemical_symbols()
    result: dict[str, Any] = {
        "natoms": n, "formula": full_formula(symbols), "bonds": 0, "bond_groups": [],
        "coordination": {}, "isolated": [], "overlaps": [], "close_contacts": [],
        "min_distance": None, "max_coordination": 0,
    }
    if n < 2:
        return result
    dmat = _distance_matrix(atoms)
    bonds: list[dict[str, Any]] = []
    adjacency: list[list[int]] = [[] for _ in range(n)]
    groups: dict[str, dict[str, Any]] = {}
    overlaps: list[dict[str, Any]] = []
    close_contacts: list[dict[str, Any]] = []
    min_pair: tuple[int, int, float] | None = None
    for i in range(n):
        for j in range(i + 1, n):
            d = float(dmat[i, j])
            if min_pair is None or d < min_pair[2]:
                min_pair = (i, j, d)
            thr = bond_threshold(symbols, i, j)
            rsum = thr / BOND_FACTOR
            if d < 0.6 or d < STRONG_OVERLAP_FACTOR * rsum:
                overlaps.append({"i": i + 1, "j": j + 1, "pair": f"{symbols[i]}–{symbols[j]}", "distance": round(d, 4), "radius_sum": round(rsum, 4), "severity": "error"})
            elif d < WARN_OVERLAP_FACTOR * rsum:
                close_contacts.append({"i": i + 1, "j": j + 1, "pair": f"{symbols[i]}–{symbols[j]}", "distance": round(d, 4), "radius_sum": round(rsum, 4), "severity": "warning"})
            if 0.35 < d <= thr:
                bonds.append({"i": i + 1, "j": j + 1, "pair": f"{symbols[i]}–{symbols[j]}", "distance": round(d, 4)})
                adjacency[i].append(j)
                adjacency[j].append(i)
                key = "–".join(sorted((symbols[i], symbols[j])))
                g = groups.setdefault(key, {"pair": key, "count": 0, "min": d, "max": d, "sum": 0.0})
                g["count"] += 1
                g["min"] = min(g["min"], d)
                g["max"] = max(g["max"], d)
                g["sum"] += d
    for g in groups.values():
        g["mean"] = g["sum"] / g["count"]
    bonds_sorted = sorted(bonds, key=lambda b: (-b["distance"], b["i"], b["j"]))
    coord = [len(adjacency[i]) for i in range(n)]
    by_element: dict[str, list[int]] = {}
    for i, sym in enumerate(symbols):
        by_element.setdefault(sym, []).append(coord[i])
    coordination = {
        sym: {"avg": sum(v) / len(v), "min": min(v), "max": max(v), "count": len(v)}
        for sym, v in sorted(by_element.items())
    }
    isolated = [i + 1 for i in range(n) if coord[i] == 0]
    result.update({
        "bonds": len(bonds),
        "bond_groups": [
            {"pair": g["pair"], "count": g["count"], "min": round(g["min"], 4), "max": round(g["max"], 4), "mean": round(g["mean"], 4)}
            for g in sorted(groups.values(), key=lambda x: (-x["count"], x["pair"]))
        ],
        "coordination": coordination,
        "isolated": isolated,
        "isolated_detail": [{"index": i + 1, "element": symbols[i]} for i in range(n) if coord[i] == 0][:max_short],
        "overlaps": overlaps[:max_short],
        "close_contacts": close_contacts[:max_short],
        "min_distance": {"i": min_pair[0] + 1, "j": min_pair[1] + 1, "symbols": [symbols[min_pair[0]], symbols[min_pair[1]]], "distance": round(min_pair[2], 4)} if min_pair else None,
        "max_coordination": max(coord) if coord else 0,
    })
    return result


# --------------------------------------------------------------------------- #
# 对称性分析（spglib）
# --------------------------------------------------------------------------- #
def symmetry_analysis(atoms: Atoms, symprec: float = 0.01) -> dict[str, Any]:
    """使用 spglib 分析空间群 / 点群 / 对称操作数（要求有有效周期晶胞）。"""
    if len(atoms) == 0 or not structure.has_valid_cell(atoms):
        raise ValueError("当前结构没有有效晶胞，无法进行晶体对称性分析")
    try:
        import spglib
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"spglib 不可用：{exc}") from exc
    from ase.data import atomic_numbers

    cell = np.asarray(atoms.cell.array, dtype=float)
    frac = np.asarray(atoms.get_scaled_positions(wrap=True), dtype=float)
    numbers = [atomic_numbers[s] for s in atoms.get_chemical_symbols()]
    tol = float(max(1e-5, symprec))
    try:
        dataset = spglib.get_symmetry_dataset((cell, frac, numbers), symprec=tol)
    except Exception:
        dataset = spglib.get_symmetry_dataset(cell=(cell, frac, numbers), symprec=tol)
    if dataset is None:
        raise RuntimeError("spglib 未能识别该结构的对称性（可能因原子重叠或晶胞异常）")
    def _field(obj: Any, name: str, default: Any = None) -> Any:
        if isinstance(obj, dict):
            return obj.get(name, default)
        return getattr(obj, name, default)

    def _len(value: Any) -> int:
        try:
            return len(value) if value is not None else 0
        except Exception:
            return 0

    sg_symbol = str(_field(dataset, "international") or _field(dataset, "international_short") or "")
    sg_number = int(_field(dataset, "number", 0) or 0)
    pointgroup = str(_field(dataset, "pointgroup") or "")
    hall = str(_field(dataset, "hall") or "")
    n_ops = _len(_field(dataset, "rotations"))
    wyckoffs_raw = _field(dataset, "wyckoffs")
    wyckoffs = list(wyckoffs_raw) if wyckoffs_raw is not None else []
    eq_raw = _field(dataset, "equivalent_atoms")
    equivalent = [int(x) for x in (list(eq_raw) if eq_raw is not None else [])]
    choice = str(_field(dataset, "choice") or "")
    if not sg_symbol:
        try:
            sg_symbol = str(spglib.get_spacegroup((cell, frac, numbers), symprec=tol) or "")
        except Exception:
            sg_symbol = ""
    independent = sorted(set(equivalent)) if equivalent else []
    return {
        "spacegroup": sg_symbol, "number": sg_number, "pointgroup": pointgroup, "hall": hall,
        "choice": choice, "operations": n_ops, "symprec": tol,
        "wyckoffs": wyckoffs, "equivalent_atoms": equivalent, "independent_sites": len(independent),
        "lattice_system": _crystal_system(cell),
    }


def _crystal_system(cell: np.ndarray) -> str:
    try:
        lengths = np.linalg.norm(cell, axis=1)
        a, b, c = sorted(float(x) for x in lengths)
        angles = []
        for i, j in ((1, 2), (0, 2), (0, 1)):
            u, v = cell[i], cell[j]
            cosv = float(np.clip(u @ v / (np.linalg.norm(u) * np.linalg.norm(v)), -1.0, 1.0))
            angles.append(math.degrees(math.acos(cosv)))
        tol = 1e-3
        equal_len = abs(a - b) < tol and abs(b - c) < tol
        equal_two = abs(a - b) < tol
        all_90 = all(abs(ang - 90.0) < 0.1 for ang in angles)
        all_eq = all(abs(ang - angles[0]) < 0.1 for ang in angles)
        if equal_len and all_90:
            return "cubic"
        if equal_two and all_90:
            return "tetragonal"
        if all_eq and all(ang < 120.1 for ang in angles):
            return "trigonal/hexagonal"
        if equal_len and all_eq:
            return "trigonal/hexagonal"
        if all_90:
            return "orthorhombic"
        if sum(abs(ang - 90.0) < 0.1 for ang in angles) == 1:
            return "monoclinic"
        return "triclinic"
    except Exception:
        return "unknown"


# --------------------------------------------------------------------------- #
# 结构对比
# --------------------------------------------------------------------------- #
def compare_structures(a_atoms: Atoms, b_atoms: Atoms) -> dict[str, Any]:
    """对比两个结构：化学式/原子数/晶格参数/同序号元素与位移（最小镜像）。"""
    sa = a_atoms.get_chemical_symbols()
    sb = b_atoms.get_chemical_symbols()
    la = structure.lattice_parameters(a_atoms) if structure.has_valid_cell(a_atoms) else None
    lb = structure.lattice_parameters(b_atoms) if structure.has_valid_cell(b_atoms) else None
    same_n = len(a_atoms) == len(b_atoms)
    same_symbols_order = same_n and sa == sb
    same_composition = sorted(sa) == sorted(sb)
    result: dict[str, Any] = {
        "natoms_a": len(a_atoms), "natoms_b": len(b_atoms),
        "formula_a": full_formula(sa), "formula_b": full_formula(sb),
        "same_natoms": same_n, "same_composition": same_composition, "same_element_order": same_symbols_order,
        "lattice_a": la, "lattice_b": lb, "lattice_diff": None,
        "rmsd": None, "max_displacement": None, "mean_displacement": None, "moved_atoms": 0,
        "pbc_used": False, "comparable_positions": False,
    }
    if la and lb:
        result["lattice_diff"] = {
            k: round(float(lb[k]) - float(la[k]), 4)
            for k in ("a", "b", "c", "alpha", "beta", "gamma")
        }
    if same_symbols_order and len(a_atoms) > 0:
        mic = _use_mic(a_atoms) and _use_mic(b_atoms)
        result["pbc_used"] = mic
        disps: list[float] = []
        max_disp, max_idx = 0.0, -1
        for i in range(len(a_atoms)):
            vec = np.asarray(b_atoms.positions[i], dtype=float) - np.asarray(a_atoms.positions[i], dtype=float)
            if mic:
                try:
                    cell = np.asarray(a_atoms.cell.array, dtype=float)
                    frac_diff = vec @ np.linalg.inv(cell)
                    frac_diff -= np.round(frac_diff)
                    vec = frac_diff @ cell
                except Exception:
                    pass
            d = float(np.linalg.norm(vec))
            disps.append(d)
            if d > max_disp:
                max_disp, max_idx = d, i
        if disps:
            rms = float(math.sqrt(sum(d * d for d in disps) / len(disps)))
            result.update({
                "comparable_positions": True,
                "rmsd": rms,
                "mean_displacement": sum(disps) / len(disps),
                "max_displacement": max_disp,
                "max_atom": {"index": max_idx + 1, "element": sa[max_idx]},
                "moved_atoms": sum(1 for d in disps if d > 0.05),
            })
    return result


# --------------------------------------------------------------------------- #
# slab / 吸附体系指标
# --------------------------------------------------------------------------- #
def _detect_adsorbate_indices(atoms: Atoms, meta: dict[str, Any] | None) -> list[int]:
    """从元数据读取吸附物原子序号（0-based）；缺元数据时按「金属基底 + 非金属连通片段」推断。"""
    meta = dict(meta or {})
    n = len(atoms)
    entries: list[dict[str, Any]] = []
    if isinstance(meta.get("adsorbates"), list):
        for item in meta.get("adsorbates") or []:
            if isinstance(item, dict):
                entries.append(item)
    if isinstance(meta.get("adsorbate"), dict):
        entries.append(meta["adsorbate"])
    indices: set[int] = set()
    for entry in entries:
        for raw in entry.get("indices") or []:
            try:
                idx = int(raw)
            except (TypeError, ValueError):
                continue
            if 0 <= idx < n:
                indices.add(idx)
    if indices:
        return sorted(indices)
    symbols = atoms.get_chemical_symbols()
    n_metal = sum(1 for s in symbols if s in _METAL_SYMBOLS)
    if n_metal < max(1, int(0.5 * n)) or n_metal == n:
        return []
    non_metal = [i for i, s in enumerate(symbols) if s not in _METAL_SYMBOLS]
    if not non_metal or len(non_metal) > max(16, int(0.35 * n)):
        return []
    # 仅把靠近表面的少数非金属原子视为吸附物，避免把氧化物等体相非金属全部算进去
    if len(non_metal) > 16:
        return []
    try:
        from .audit import _detect_adsorbates  # noqa: PLC0415

        descs = _detect_adsorbates(atoms, meta, [[] for _ in range(n)])
        out: set[int] = set()
        for d in descs:
            out.update(int(i) for i in d.get("indices") or [])
        return sorted(out)
    except Exception:
        return []


def slab_metrics(atoms: Atoms, meta: dict[str, Any] | None = None) -> dict[str, Any]:
    """返回 slab / 吸附体系的几何指标与是否满足吸附约束。"""
    meta = dict(meta or {})
    n = len(atoms)
    if n == 0:
        raise ValueError("结构中没有任何原子")
    has_cell = structure.has_valid_cell(atoms)
    if not has_cell:
        raise ValueError("当前结构没有有效晶胞，无法分析 slab 几何")
    ads_idx = _detect_adsorbate_indices(atoms, meta)
    ads_set = set(ads_idx)
    sub_indices = [i for i in range(n) if i not in ads_set]
    substrate = atoms[sub_indices] if sub_indices else atoms
    metrics = adsorb.surface_metrics(substrate)
    symbols = atoms.get_chemical_symbols()
    z_all = atoms.positions[:, 2]
    z_sub = substrate.positions[:, 2] if len(substrate) else z_all
    c_len = float(metrics["c"])
    thickness = float(metrics["thickness"])
    bottom_gap = float(np.min(z_sub))
    top_vacuum = max(0.0, c_len - float(np.max(z_sub)))
    layers_sub = structure.layer_groups(substrate)
    layers_all = structure.layer_groups(atoms)
    fixed = fixed_mask(atoms)
    fixed_idx = np.flatnonzero(fixed)
    layer_info: list[dict[str, Any]] = []
    for li, group in enumerate(layers_sub):
        zs = substrate.positions[group][:, 2]
        nfix = int(sum(1 for gi in group if fixed[gi]))
        layer_info.append({
            "layer": li + 1,
            "z_mean": float(np.mean(zs)),
            "n_atoms": len(group),
            "n_fixed": nfix,
        })
    checks: dict[str, Any] = {
        "ab_recommended": bool(metrics["a"] >= adsorb.SURFACE_AB_RECOMMENDED - 1e-6 and metrics["b"] >= adsorb.SURFACE_AB_RECOMMENDED - 1e-6),
        "ab_hard_ok": bool(metrics["min_ab"] >= adsorb.SURFACE_AB_HARD_MIN - 1e-6),
        "vacuum_ok": bool(thickness < 3.0 or metrics["vacuum"] >= adsorb.VACUUM_MIN - 1e-6),
        "a": float(metrics["a"]), "b": float(metrics["b"]),
        "vacuum": float(metrics["vacuum"]),
        "min_ab": float(metrics["min_ab"]),
        "recommended_ab": float(adsorb.SURFACE_AB_RECOMMENDED),
        "hard_min_ab": float(adsorb.SURFACE_AB_HARD_MIN),
        "min_vacuum": float(adsorb.VACUUM_MIN),
    }
    warnings: list[str] = []
    errors: list[str] = []
    if thickness >= 3.0:
        if not checks["ab_hard_ok"]:
            errors.append(f"面内 a={checks['a']:.2f} Å、b={checks['b']:.2f} Å 小于硬性下限 {adsorb.SURFACE_AB_HARD_MIN:.1f} Å，放置吸附物前必须扩胞")
        elif not checks["ab_recommended"]:
            warnings.append(f"面内 a={checks['a']:.2f} Å、b={checks['b']:.2f} Å 小于推荐值 {adsorb.SURFACE_AB_RECOMMENDED:.1f} Å（特殊 8–10 Å 仅可放行，建议扩胞到 ≥10 Å）")
        if not checks["vacuum_ok"]:
            errors.append(f"c 方向真空层 {checks['vacuum']:.2f} Å 小于 {adsorb.VACUUM_MIN:.1f} Å，放置吸附物前需增大真空（如 center_slab(vacuum=18) 或重新切面）")
    if bottom_gap < -0.25:
        warnings.append(f"slab 底部 z={bottom_gap:.2f} Å 低于晶胞底面（z=0），请检查是否应平移或居中")
    ads_info: list[dict[str, Any]] = []
    if ads_idx:
        image_dist = adsorb.min_adsorbate_image_distance(atoms, ads_idx)
        checks["image_distance"] = float(image_dist)
        if image_dist <= 5.0 + 1e-9:
            errors.append(f"吸附物与周期镜像吸附物种的最近距离为 {image_dist:.2f} Å（需 > 5 Å），请扩胞或调整吸附位点")
        try:
            val = adsorb.validate_adsorption_result(substrate, atoms, ads_idx)
            for err in val.get("errors") or []:
                if err not in errors:
                    errors.append(err)
            for warn in val.get("warnings") or []:
                if warn not in warnings:
                    warnings.append(warn)
        except Exception:
            pass
        ads_info.append({
            "indices": [i + 1 for i in ads_idx],
            "count": len(ads_idx),
            "formula": short_formula([symbols[i] for i in ads_idx]),
            "image_distance": float(image_dist),
            "z_range": [float(np.min(atoms.positions[ads_idx][:, 2])), float(np.max(atoms.positions[ads_idx][:, 2]))],
        })
    return {
        "natoms": n,
        "formula": full_formula(symbols),
        "surface": metrics,
        "bottom_gap": bottom_gap,
        "top_vacuum": top_vacuum,
        "z_min": float(np.min(z_all)), "z_max": float(np.max(z_all)),
        "layers": len(layers_all),
        "substrate_layers": len(layers_sub),
        "layer_info": layer_info,
        "fixed_atoms": int(len(fixed_idx)),
        "fixed_z_range": [float(np.min(atoms.positions[fixed_idx][:, 2])), float(np.max(atoms.positions[fixed_idx][:, 2]))] if len(fixed_idx) else None,
        "adsorbates": ads_info,
        "checks": checks,
        "warnings": warnings,
        "errors": errors,
        "ok": not errors,
    }
