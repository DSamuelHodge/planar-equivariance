"""planar-equivariance: Matrix-free equivariant tensor engine for PyTorch."""

from planar_eq.diagrams import (
    Factorization,
    PlanarDiagram,
    generate_basis,
    generate_brauer_basis,
    normalize_group,
    prune_dependent_basis,
)
from planar_eq.layers import MatrixFreePlanarLinear, PlanarQuadraticBlock
from planar_eq.molecular import (
    BesselRadialBasis,
    CartesianACEElasticityMPNN,
    CartesianACEPolarizabilityNet,
    CartesianElasticityMPNN,
    CartesianPolarizabilityNet,
    GaussianRadialBasis,
    PlanarACEBlock,
    PlanarMACEPotential,
)
from planar_eq.ops import (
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
from planar_eq.symplectic import SymplecticPlanarFlow

__all__ = [
    "BesselRadialBasis",
    "CartesianACEElasticityMPNN",
    "CartesianACEPolarizabilityNet",
    "CartesianElasticityMPNN",
    "CartesianPolarizabilityNet",
    "Factorization",
    "GaussianRadialBasis",
    "MatrixFreePlanarLinear",
    "PlanarACEBlock",
    "PlanarDiagram",
    "PlanarMACEPotential",
    "PlanarQuadraticBlock",
    "SymplecticPlanarFlow",
    "apply_factorization",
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

__version__ = "0.2.0"
