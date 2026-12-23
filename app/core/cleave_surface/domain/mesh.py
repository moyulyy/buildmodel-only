"""Material Studio compatible surface-mesh selection.

Materials Studio's *Cleave Surface* does not simply use the primitive in-plane
cell returned by pymatgen.  For centred lattices it is allowed to use the
centring translations themselves as mesh vectors, so the displayed U/V
coefficients can be fractional (``0.333``, ``0.667`` ...).  The resulting mesh
is the shortest, most orthogonal pair of lattice vectors that spans the
smallest possible cell in the plane.

This module implements that rule:

1. collect the lattice translations that Materials Studio uses for the mesh
   (the ``R`` centring translations ``(1/3, 2/3, 2/3)`` and
   ``(2/3, 1/3, 1/3)``; conventional ``F``/``I``/``C`` cells keep integer mesh
   vectors, matching the MS Co3O4 (111) reference in the README);
2. enumerate short lattice vectors ``f`` with ``f · (h k l) = 0``;
3. keep pairs with the smallest in-plane area, then the smallest
   ``|U| + |V|``, then the angle closest to (and preferentially above) 90°.

The selected mesh is returned as **fractional** coefficients of the input
lattice (exactly what the MS *Surface Mesh* tab shows) together with the
Cartesian vectors, lengths, angle, area, interplanar spacing ``d`` and the
stacking period ``H``.
"""
from __future__ import annotations

import itertools
import math
from fractions import Fraction

import numpy as np
from ase import Atoms

from .errors import MeshError

ZERO = np.zeros(3, dtype=float)




_TRANSLATION_CACHE: dict = {}
_MESH_CACHE: dict = {}
_CACHE_LIMIT = 64


def _as_int_triple(values, name="Miller 指数 (h k l)") -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    if arr.shape != (3,) or not np.isfinite(arr).all():
        raise MeshError(f"{name} 必须是三个有限整数。")
    rounded = np.rint(arr)
    if not np.allclose(arr, rounded, atol=1e-9):
        raise MeshError(f"{name} 必须是整数。")
    if not rounded.any():
        raise MeshError(f"{name} 不能全为 0。")
    return rounded.astype(int)


def _is_r_centring(vector: np.ndarray) -> bool:
    """True for a non-zero translation whose components are multiples of 1/3."""
    if np.allclose(vector, 0.0, atol=1e-8):
        return False
    scaled = np.asarray(vector, dtype=float) * 3.0
    if not np.allclose(scaled, np.rint(scaled), atol=1e-6):
        return False
    return True


def ms_translations(atoms: Atoms | None) -> np.ndarray:
    """Return the translations Materials Studio uses for the surface mesh.

    Only ``R`` centring translations are kept.  ``F``/``I``/``C`` centrings are
    deliberately ignored: MS keeps the conventional integer mesh for those
    lattices (verified with the Co3O4 (111) reference).
    """
    translations = [ZERO]
    if atoms is None or len(atoms) == 0:
        return np.asarray(translations)
    cache_key = (
        np.asarray(atoms.cell.array, dtype=float).tobytes(),
        tuple(atoms.get_chemical_symbols()),
        np.round(np.asarray(atoms.get_scaled_positions(), dtype=float), 8).tobytes(),
    )
    cached = _TRANSLATION_CACHE.get(cache_key)
    if cached is not None:
        return cached
    try:
        from pymatgen.core import Structure
        from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

        structure = Structure(
            lattice=np.asarray(atoms.cell.array, dtype=float),
            species=list(atoms.get_chemical_symbols()),
            coords=np.asarray(atoms.get_scaled_positions(), dtype=float),
            coords_are_cartesian=False,
        )
        analyzer = SpacegroupAnalyzer(structure, symprec=1e-3)
        for operation in analyzer.get_symmetry_operations():
            rotation = np.asarray(operation.rotation_matrix, dtype=float)
            if not np.allclose(rotation, np.eye(3), atol=1e-6):
                continue
            vector = np.asarray(operation.translation_vector, dtype=float) % 1.0
            if _is_r_centring(vector):
                if not any(np.allclose(vector, known, atol=1e-6) for known in translations):
                    translations.append(vector)
    except Exception:                                    # noqa: BLE001 - fall back to P cell
        pass
    result = np.asarray(translations, dtype=float)
    if len(_TRANSLATION_CACHE) >= _CACHE_LIMIT:
        _TRANSLATION_CACHE.clear()
    _TRANSLATION_CACHE[cache_key] = result
    return result


def _candidates(cell: np.ndarray, hkl: np.ndarray, translations: np.ndarray,
                limit: int = 6, keep: int = 180):
    """Short lattice-vector candidates perpendicular to ``hkl``."""
    grid = np.asarray(list(itertools.product(range(-limit, limit + 1), repeat=3)),
                      dtype=float)
    fractions = (grid[:, None, :] + translations[None, :, :]).reshape(-1, 3)
    fractions = np.unique(np.round(fractions, 10), axis=0)
    fractions = fractions[np.abs(fractions @ hkl) < 1e-8]
    if len(fractions) < 2:
        raise MeshError(f"晶面 {tuple(int(v) for v in hkl)} 没有足够的格点构造表面网格。")
    cartesian = fractions @ cell
    lengths = np.linalg.norm(cartesian, axis=1)
    nonzero = lengths > 1e-8
    fractions, cartesian, lengths = fractions[nonzero], cartesian[nonzero], lengths[nonzero]
    order = np.argsort(lengths)
    fractions, cartesian, lengths = fractions[order][:keep], cartesian[order][:keep], lengths[order][:keep]
    return fractions, cartesian, lengths


def _normalise_sign(fraction: np.ndarray) -> np.ndarray:
    """Make the first non-zero coefficient positive (the MS display convention)."""
    for value in fraction:
        if abs(value) > 1e-9:
            return fraction if value > 0 else -fraction
    return fraction


def _rationalise(matrix: np.ndarray, max_denominator: int = 12) -> np.ndarray:
    """Convert a float matrix to the nearest rational one (Fractions)."""
    return np.array([[Fraction(float(value)).limit_denominator(max_denominator)
                     for value in row] for row in matrix], dtype=object)


def _format_fraction(value: float) -> str:
    """MS-style display: integers without decimals, fractions as 0.333 / 0.667."""
    closest = Fraction(value).limit_denominator(24)
    if abs(float(closest) - value) < 1e-6:
        if closest.denominator == 1:
            return str(closest.numerator)
        return f"{float(closest):.3f}".rstrip("0").rstrip(".")
    return f"{value:.3f}"


def format_vector(vector) -> list[str]:
    """Format a fractional vector for the Surface Mesh tab."""
    return [_format_fraction(float(value)) for value in vector]


def _normal(cell: np.ndarray, hkl: np.ndarray):
    reciprocal = np.linalg.inv(cell).T
    normal = hkl.astype(float) @ reciprocal
    norm = float(np.linalg.norm(normal))
    if norm < 1e-12:
        raise MeshError("无法确定晶面法向。")
    return normal, normal / norm, 1.0 / norm


def select_mesh(cell, hkl, translations=None, *, limit: int = 6, keep: int = 180) -> dict:
    """Select the MS-style surface mesh for ``(h k l)``.

    ``cell`` is a 3x3 Cartesian lattice matrix.  ``translations`` are fractional
    translations to include in addition to the integer lattice (see
    :func:`ms_translations`).  Returns a dictionary with fractional ``u``/``v``,
    Cartesian ``U``/``V``, lengths, angle, area, ``d``, ``H`` and display text.
    """
    cell = np.asarray(cell, dtype=float)
    if cell.shape != (3, 3) or abs(float(np.linalg.det(cell))) < 1e-8:
        raise MeshError("晶胞必须是三个线性无关的矢量。")
    hkl = _as_int_triple(hkl)
    if translations is None:
        translations = np.asarray([ZERO])
    translations = np.asarray(translations, dtype=float)
    # High-index planes need a larger integer search range.
    limit = max(int(limit), min(12, int(np.max(np.abs(hkl))) + 2))
    cache_key = (cell.tobytes(), hkl.tobytes(), translations.tobytes(), int(limit), int(keep))
    cached = _MESH_CACHE.get(cache_key)
    if cached is not None:
        return dict(cached)

    normal, n_hat, d = _normal(cell, hkl)
    fractions, cartesian, lengths = _candidates(cell, hkl, translations, limit, keep)

    pairs = []
    for i in range(len(fractions)):
        for j in range(i + 1, len(fractions)):
            if lengths[i] < 1e-8 or lengths[j] < 1e-8:
                continue
            area = float(np.linalg.norm(np.cross(cartesian[i], cartesian[j])))
            if area < 1e-7 * lengths[i] * lengths[j]:
                continue
            cosine = float(cartesian[i] @ cartesian[j]) / (lengths[i] * lengths[j])
            angle = math.degrees(math.acos(max(-1.0, min(1.0, cosine))))
            pairs.append((area, float(lengths[i] + lengths[j]), angle, i, j))
    if not pairs:
        raise MeshError(f"晶面 {tuple(hkl)} 无法构造表面网格。")

    area_min = min(pair[0] for pair in pairs)
    selected = [pair for pair in pairs if pair[0] <= area_min * (1 + 1e-6) + 1e-9]
    length_min = min(pair[1] for pair in selected)
    selected = [pair for pair in selected if pair[1] <= length_min * (1 + 1e-6) + 1e-9]
    # Prefer the obtuse (>90°) equivalent basis (MS uses 120° rather than 60°
    # for hexagonal surfaces), then the larger angle, then a stable order.
    selected.sort(key=lambda pair: (
        pair[2] < 89.999,
        -pair[2],
        tuple(np.round(_normalise_sign(fractions[pair[3]]), 8)),
        tuple(np.round(_normalise_sign(fractions[pair[4]]), 8)),
    ))
    area, _, angle, i, j = selected[0]

    u_frac = _normalise_sign(fractions[i])
    v_frac = _normalise_sign(fractions[j])
    U, V = u_frac @ cell, v_frac @ cell

    # Keep U × V pointing along the positive normal (right-handed mesh).
    if float(np.cross(U, V) @ n_hat) < 0:
        u_frac, v_frac = v_frac, u_frac
        U, V = V, U

    length_u, length_v = float(np.linalg.norm(U)), float(np.linalg.norm(V))
    angle = math.degrees(math.acos(max(-1.0, min(1.0,
        float(U @ V) / (length_u * length_v)))))
    mesh_area = float(np.linalg.norm(np.cross(U, V)))
    volume = abs(float(np.linalg.det(cell)))
    # A primitive in-plane mesh repeats along the normal with H = V / area.
    H = volume / mesh_area if mesh_area > 1e-12 else d

    result = {
        "u": [float(value) for value in u_frac],
        "v": [float(value) for value in v_frac],
        "u_text": format_vector(u_frac),
        "v_text": format_vector(v_frac),
        "U": U.tolist(), "V": V.tolist(),
        "normal": normal.tolist(), "n_hat": n_hat.tolist(),
        "length_u": length_u, "length_v": length_v, "angle": angle,
        "area": mesh_area, "cell_volume": volume,
        "d": d, "H": H,
        "det": mesh_area / max(volume / d, 1e-12),
        "repeat": H / d if d else 1.0,
        "engine": "material-studio",
        "translations": translations.tolist(),
    }
    if len(_MESH_CACHE) >= _CACHE_LIMIT:
        _MESH_CACHE.clear()
    _MESH_CACHE[cache_key] = result
    return dict(result)


def surface_mesh(atoms: Atoms | None, cell, hkl, *, limit: int = 6, keep: int = 180) -> dict:
    """Convenience wrapper: include MS centring translations when ``atoms`` is given."""
    translations = ms_translations(atoms)
    return select_mesh(cell, hkl, translations, limit=limit, keep=keep)


def rational_matrix(matrix, max_denominator: int = 12):
    """Return a rational (Fraction) 2x2 matrix for rebasing a surface cell."""
    return _rationalise(np.asarray(matrix, dtype=float), max_denominator)


def fraction_float(matrix) -> np.ndarray:
    """Convert a Fraction matrix back to floats."""
    return np.asarray([[float(value) for value in row] for row in matrix], dtype=float)
