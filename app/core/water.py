"""显式水盒子封装（核心算法来自 Sci-Circle scripts/build_water.py）。"""
from __future__ import annotations

from typing import Any

from ase import Atoms

from . import water_box as _wb
from .io import structure_to_atoms


def build_water(
    mode: int = 1,
    a: float = 20.0,
    b: float = 20.0,
    c: float | None = 20.0,
    alpha: float = 90.0,
    beta: float = 90.0,
    gamma: float = 90.0,
    density: float | None = 1.0,
    n_water: int | None = None,
    model: str = "TIP3P",
    seed: int | None = None,
) -> tuple[Atoms, dict[str, Any]]:
    """构建显式水盒子。

    mode 1: 给定 a/b/c/角度/密度 → 计算水分子数
    mode 2: 给定 a/b/c/角度/水分子数 → 计算密度
    mode 3: 给定 a/b/角度/密度/水分子数 → 计算 c
    """
    mode = int(mode)
    if mode not in (1, 2, 3):
        raise ValueError("水盒子参数模式仅支持 1（密度→分子数）、2（分子数→密度）、3（密度+分子数→c）")
    comp = _wb.compute_unknown(
        mode, float(a), float(b), None if c is None else float(c),
        float(alpha), float(beta), float(gamma), density, n_water,
    )
    structure, actual_n, min_inter, n_fallback = _wb.build_water_box(
        comp["a"], comp["b"], comp["c"], comp["alpha"], comp["beta"], comp["gamma"],
        int(comp["n_water"]), seed=seed, model=model,
    )
    atoms = structure_to_atoms(structure)
    note = "部分水分子间距偏紧（兜底取向）" if n_fallback else ""
    summary = _wb.water_box_summary(mode, comp, model, len(atoms), min_inter, note)
    summary["model_used"] = model
    summary["fallback_count"] = int(n_fallback)
    atoms.info["kind"] = "water_box"
    return atoms, summary
