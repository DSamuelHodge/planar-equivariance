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
from planar_eq.molecular import CartesianElasticityMPNN, CartesianPolarizabilityNet
from planar_eq.ops import apply_factorization, symplectic_form
from planar_eq.symplectic import SymplecticPlanarFlow

__all__ = [
    "CartesianElasticityMPNN",
    "CartesianPolarizabilityNet",
    "Factorization",
    "MatrixFreePlanarLinear",
    "PlanarDiagram",
    "PlanarQuadraticBlock",
    "SymplecticPlanarFlow",
    "apply_factorization",
    "generate_basis",
    "generate_brauer_basis",
    "normalize_group",
    "prune_dependent_basis",
    "symplectic_form",
]

__version__ = "0.1.0"
