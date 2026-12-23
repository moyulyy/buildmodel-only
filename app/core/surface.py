"""切晶面（Cleave Surface）封装。

核心算法来自 Sci-Circle 内置的 cleave-surface（Material Studio 表面网格 + pymatgen
SlabGenerator 切割），源码位于 ``app/core/cleave_surface``（MIT 项目 cleave-surface 的
vendored 版本），本文件把它整理为直接面向 ASE Atoms 的接口。
"""
from __future__ import annotations

import uuid
import warnings
from pathlib import Path
from typing import Any, Sequence

# spglib 2.7 与 pymatgen 的兼容性弃用提示（不影响功能）
warnings.filterwarnings("ignore", message="Set OLD_ERROR_HANDLING.*")

import numpy as np
from ase import Atoms

from ..paths import TMP_DIR, ensure_dirs
from .cleave_surface import service as _service
from .cleave_surface.domain.errors import CleaveError
from .io import atoms_to_poscar, copy_atoms, fixed_mask, set_fixed_mask

__all__ = [
    "CleaveError",
    "parse_hkl",
    "primitive_bulk",
    "mesh_info",
    "cleave",
    "surface_terminations",
    "suggest_reduced_matrix",
]


def _primitive_info(atoms: Atoms) -> tuple[Atoms, np.ndarray | None]:
    """返回 (原胞原子, 变换矩阵 T)，满足 prim_cell = T @ input_cell；失败时返回 (原结构, None)。

    pymatgen SlabGenerator 对含多个格点的惯用胞（如 fcc/bcc 立方胞）直接切面会得到
    非化学计量 / 层不完整的 slab；先约化为原胞并把 Miller 指数变换到原胞基矢下。
    """
    try:
        from pymatgen.io.ase import AseAtomsAdaptor
        from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

        structure = AseAtomsAdaptor.get_structure(atoms)
        sga = SpacegroupAnalyzer(structure, symprec=0.01)
        primitive = sga.get_primitive_standard_structure()
        if primitive is None or len(primitive) == 0:
            return copy_atoms(atoms), None
        result = AseAtomsAdaptor.get_atoms(primitive)
        result.set_pbc((True, True, True))
        T = np.asarray(primitive.lattice.matrix, dtype=float) @ np.linalg.inv(
            np.asarray(atoms.cell.array, dtype=float)
        )
        # 体积自检：det(T) 应等于原胞/输入胞的体积比
        vol_ratio = abs(float(np.linalg.det(primitive.lattice.matrix))) / abs(
            float(np.linalg.det(np.asarray(atoms.cell.array, dtype=float)))
        )
        if abs(abs(float(np.linalg.det(T))) - vol_ratio) > 1e-6 or vol_ratio > 1.001:
            return copy_atoms(atoms), None
        result = copy_atoms(result)
        result.info = dict(atoms.info)
        return result, T
    except Exception:
        return copy_atoms(atoms), None


def primitive_bulk(atoms: Atoms) -> Atoms:
    """约化为原胞后的体相结构（失败时原样返回）。"""
    prim, _ = _primitive_info(atoms)
    return prim


def _map_hkl_to_primitive(hkl: tuple[int, int, int], T: np.ndarray | None) -> tuple[int, int, int]:
    """把输入晶胞基矢下的 Miller 指数换算到原胞基矢：(h'k'l') = (hkl) @ T^T（缩放到互质整数）。"""
    if T is None:
        return hkl
    m = np.asarray(hkl, dtype=float) @ np.asarray(T, dtype=float).T
    if float(np.linalg.norm(m)) < 1e-9:
        return hkl
    best = None
    for k in range(1, 49):
        scaled = m * k
        if np.allclose(scaled, np.rint(scaled), atol=1e-6):
            ints = np.rint(scaled).astype(int)
            from math import gcd

            g = 0
            for v in ints:
                g = gcd(g, abs(int(v)))
            g = g or 1
            ints = ints // g
            best = ints
            break
    if best is None:
        return hkl
    # 规范符号：第一个非零分量为正
    for v in best:
        if v != 0:
            if v < 0:
                best = -best
            break
    return int(best[0]), int(best[1]), int(best[2])


def _prepare_bulk(atoms: Atoms, hkl: tuple[int, int, int], engine: str) -> tuple[Atoms, tuple[int, int, int]]:
    if engine != "ms":
        return atoms, hkl
    prim, T = _primitive_info(atoms)
    if T is None:
        return atoms, hkl
    return prim, _map_hkl_to_primitive(hkl, T)


def parse_hkl(hkl: Any) -> tuple[int, int, int]:
    """解析 Miller 指数：'(1 1 1)' / '111' / [1, 1, 1] / '1,0,-1' 等。"""
    if isinstance(hkl, str):
        text = hkl.strip().strip("()[]{}").replace(",", " ").replace("，", " ")
        parts = text.split()
        if len(parts) == 1 and len(parts[0]) in (3, 4) and parts[0].lstrip("-").isdigit():
            token = parts[0]
            if token.startswith("-"):
                raise ValueError("请用空格分隔 Miller 指数，例如 -1 1 0")
            values = [int(ch) for ch in token[:3]]
        else:
            values = [int(round(float(v))) for v in parts]
    else:
        values = [int(round(float(v))) for v in hkl]
    if len(values) != 3:
        raise ValueError("Miller 指数需要 3 个整数，例如 1 1 1")
    if all(v == 0 for v in values):
        raise ValueError("Miller 指数不能全为 0")
    return int(values[0]), int(values[1]), int(values[2])


def _tmp_poscar(atoms: Atoms, tag: str = "surface") -> Path:
    ensure_dirs()
    path = TMP_DIR / f"{tag}_{uuid.uuid4().hex[:10]}.vasp"
    path.write_text(atoms_to_poscar(atoms), encoding="utf-8")
    return path


def mesh_info(atoms: Atoms, hkl: Any, engine: str = "ms") -> dict[str, Any]:
    triple = parse_hkl(hkl)
    bulk, prim_triple = _prepare_bulk(atoms, triple, engine)
    info = _service.mesh_info(bulk, prim_triple, engine=engine)
    return {
        "hkl": list(triple),
        "hkl_primitive": list(prim_triple),
        "u": info.get("u"),
        "v": info.get("v"),
        "u_text": info.get("u_text") or [],
        "v_text": info.get("v_text") or [],
        "H": float(info.get("H") or 0.0),
        "d": float(info.get("d") or 0.0),
        "length_u": float(info.get("length_u") or 0.0),
        "length_v": float(info.get("length_v") or 0.0),
        "angle": float(info.get("angle") or 0.0),
        "engine": info.get("engine") or engine,
    }


def surface_terminations(
    atoms: Atoms,
    hkl: Any,
    thickness: float = 10.0,
    vacuum: float = 18.0,
    engine: str = "ms",
    cap_element: str | None = None,
    cap_faces: Sequence[str] = ("top", "bottom"),
    steps: int = 36,
) -> dict[str, Any]:
    """枚举表面终端（Top 候选）。

    直接复用 ``cleave(all_terminations=True)`` 的扫描、去重与排序结果，保证
    「枚举终端」列表中的序号 / 顺序与随后 ``cleave(..., termination_index=i)``
    实际切出的 slab 完全一致（原先两套独立的分组规则会导致选错终端）。
    """
    triple = parse_hkl(hkl)
    result = cleave(
        atoms, triple, thickness=thickness, vacuum=vacuum, top=0.0, supercell=(1, 1),
        cap_element=cap_element, cap_faces=cap_faces, fix_layers=0, engine=engine,
        all_terminations=True, termination_index=None,
    )
    mesh = result.get("mesh") or {}
    period = float(mesh.get("H") or 0.0)
    terms: list[dict[str, Any]] = []
    for item in result.get("slabs") or []:
        terms.append({
            "top": float(item.get("top") or 0.0),
            "top_sample": float(item.get("top") or 0.0),
            "top_face": item.get("top_face"),
            "bottom_face": item.get("bottom"),
            "termination": item.get("termination"),
            "n_atoms": int(item.get("n_atoms") or 0),
            "thickness": float(item.get("thickness") or 0.0),
            "counts": dict(item.get("counts") or {}),
            "stoichiometry": item.get("stoichiometry"),
            "fixed": int(item.get("fixed") or 0),
        })
    effective = mesh.get("effective_thickness")
    return {
        "period": round(period, 6),
        "thickness": round(float(effective if effective is not None else thickness), 6),
        "requested_thickness": round(float(thickness), 6),
        "steps": int(getattr(_service, "_TERMINATION_STEPS", 24)),
        "hkl": list(triple),
        "hkl_primitive": list(mesh.get("hkl_primitive") or []),
        "terminations": terms,
    }


def cleave(
    atoms: Atoms,
    hkl: Any,
    thickness: float = 10.0,
    vacuum: float = 18.0,
    top: float = 0.0,
    supercell: tuple[int, int] = (1, 1),
    cap_element: str | None = None,
    cap_faces: Sequence[str] = ("top", "bottom"),
    fix_layers: int = 0,
    engine: str = "ms",
    all_terminations: bool = False,
    termination_index: int | None = None,
) -> dict[str, Any]:
    """切出表面 slab。

    参数
    ----
    hkl: Miller 指数 (h k l)
    thickness: slab 厚度（Å，实际取整数个表面周期 H）
    vacuum: 真空层厚度（Å）
    top: 顶部切面位置（单位：晶面周期 H；超出 0–1 按周期等价）
    supercell: 面内 (U, V) 超胞
    cap_element: 加帽元素（如 'H'）；None 表示不加帽
    cap_faces: 加帽面 ('top',) / ('bottom',) / ('top','bottom')
    fix_layers: 固定底部原子层数（写入 Selective dynamics）
    all_terminations: 是否枚举全部终端
    termination_index: all_terminations=True 时选择第几个终端（默认 0）

    返回 {'slabs': [...], 'mesh': {...}, 'auto_top_adjust': ..., 'chosen_index': int}
    每个 slab 项含 atoms / thickness / top / top_face / bottom / termination / stoichiometry 等。
    """
    triple = parse_hkl(hkl)
    if not isinstance(supercell, (tuple, list)) or len(supercell) != 2:
        raise CleaveError("面内超胞需为 (U, V)，例如 (2, 2)")
    cap = (cap_element or "").strip() or None
    if cap and cap.lower() in ("none", "no", "不加帽", "-"):
        cap = None
    faces = tuple(f for f in (cap_faces or ("top", "bottom")) if f in ("top", "bottom")) or ("top", "bottom")
    bulk, prim_triple = _prepare_bulk(atoms, triple, engine)
    path = _tmp_poscar(bulk, "bulk")
    try:
        result = _service.build_slabs(
            str(path),
            prim_triple,
            thickness=float(thickness),
            vacuum=float(vacuum),
            top=float(top),
            supercell=(int(supercell[0]), int(supercell[1])),
            cap_element=cap,
            cap_faces=faces,
            all_terminations=bool(all_terminations),
            fix_layers=int(fix_layers),
            engine=engine,
        )
    finally:
        try:
            path.unlink()
        except OSError:
            pass

    slabs_out: list[dict[str, Any]] = []
    for item in result["slabs"]:
        slab_atoms = copy_atoms(item["atoms"])
        fixed_idx = list(item.get("fixed") or [])
        mask = fixed_mask(slab_atoms).copy()
        if fixed_idx:
            mask[fixed_idx] = True
        set_fixed_mask(slab_atoms, mask)
        slab_atoms.info["kind"] = "slab"
        slab_atoms.info["cleave"] = dict(slab_atoms.info.get("cleave", {}))
        slab_atoms.info["cleave"].update(
            {"hkl": list(triple), "thickness": item["thickness"], "top": item["top"], "vacuum": float(vacuum)}
        )
        slabs_out.append(
            {
                "atoms": slab_atoms,
                "thickness": float(item["thickness"]),
                "top": float(item["top"]),
                "n_atoms": int(item["n_atoms"]),
                "bottom": item.get("bottom"),
                "top_face": item.get("top_face"),
                "termination": item.get("termination"),
                "counts": item.get("counts") or {},
                "stoichiometry": item.get("stoichiometry"),
                "fixed": int(len(fixed_idx)),
            }
        )
    chosen = 0
    if termination_index is not None:
        if not (0 <= int(termination_index) < len(slabs_out)):
            raise CleaveError(f"终端序号 {termination_index} 超出范围（共 {len(slabs_out)} 个）")
        chosen = int(termination_index)
    mesh = dict(result.get("mesh") or {})
    mesh["hkl"] = list(triple)
    mesh["hkl_primitive"] = list(prim_triple)
    return {
        "slabs": slabs_out,
        "chosen_index": chosen,
        "mesh": mesh,
        "auto_top_adjust": result.get("auto_top_adjust"),
    }


def suggest_reduced_matrix(atoms: Atoms) -> list[list[int]]:
    """返回 Niggli 约化胞对应的 3×3 整数变换矩阵。"""
    path = _tmp_poscar(atoms, "bulk")
    try:
        return _service.suggest_reduced_matrix(str(path))
    finally:
        try:
            path.unlink()
        except OSError:
            pass
