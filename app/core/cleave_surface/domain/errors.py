"""Shared exception hierarchy for the domain layer."""
from __future__ import annotations


class CleaveError(ValueError):
    """Base class for user-facing domain errors."""


class LatticeError(CleaveError):
    """Lattice transform / rotation error."""


class MeshError(CleaveError):
    """Surface mesh error."""


class SlabError(CleaveError):
    """Slab generation error."""
