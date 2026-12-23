"""Pure-Python domain layer (no Qt).

Geometry, lattice operations, Material Studio surface meshes and file IO.
"""
from __future__ import annotations

from .errors import CleaveError, LatticeError, MeshError, SlabError
from .core import (
    cap_surface, cleave, demo_bulk, export_structure, has_valid_cell,
    load_bulk, mesh_info, orient_slab, rebase_surface, surface_normal, viewer_payload,
)
from .lattice import (
    as_int_matrix, as_int_triple, lattice_parameters, orient_atoms,
    redefine_crystal_preview, redefine_surface_preview, reduced_lattice_matrix,
    resolve_axis, rotate_lattice, rotation_preview, supercell_crystal,
    supercell_surface, surface_cell_matrix, transform_lattice, transform_surface,
)
from .mesh import format_vector, ms_translations, select_mesh, surface_mesh

__all__ = [
    "CleaveError", "LatticeError", "MeshError", "SlabError",
    "cap_surface", "cleave", "demo_bulk", "export_structure", "has_valid_cell",
    "load_bulk", "mesh_info", "orient_slab", "rebase_surface", "surface_normal",
    "viewer_payload", "as_int_matrix", "as_int_triple", "lattice_parameters",
    "orient_atoms", "redefine_crystal_preview", "redefine_surface_preview",
    "reduced_lattice_matrix", "resolve_axis", "rotate_lattice", "rotation_preview",
    "supercell_crystal", "supercell_surface", "surface_cell_matrix",
    "transform_lattice", "transform_surface", "format_vector", "ms_translations",
    "select_mesh", "surface_mesh",
]
