"""Core matrix-free equivariant algebra engine (zero domain logic)."""

from planar_eq.core.diagrams import (
    Factorization,
    PlanarDiagram,
    generate_basis,
    generate_brauer_basis,
    normalize_group,
    prune_dependent_basis,
)
from planar_eq.core.geometry import compute_pairwise_geometry
from planar_eq.core.layers import MatrixFreePlanarLinear, PlanarQuadraticBlock
from planar_eq.core.ops import (
    apply_factorization,
    decompose_stf_rank2,
    decompose_stf_rank4,
    project_stf_rank2,
    project_stf_rank4,
    symmetrize_minor_rank4,
    symmetrize_rank2,
    symmetrize_total_rank4,
    symmetrize_voigt,
    symplectic_form,
    unit_vector_stf2,
    unit_vector_stf4,
    voigt_psd_square,
)

__all__ = [
    "Factorization",
    "MatrixFreePlanarLinear",
    "PlanarDiagram",
    "PlanarQuadraticBlock",
    "apply_factorization",
    "compute_pairwise_geometry",
    "decompose_stf_rank2",
    "decompose_stf_rank4",
    "generate_basis",
    "generate_brauer_basis",
    "normalize_group",
    "project_stf_rank2",
    "project_stf_rank4",
    "prune_dependent_basis",
    "symmetrize_minor_rank4",
    "symmetrize_rank2",
    "symmetrize_total_rank4",
    "symmetrize_voigt",
    "symplectic_form",
    "unit_vector_stf2",
    "unit_vector_stf4",
    "voigt_psd_square",
]
