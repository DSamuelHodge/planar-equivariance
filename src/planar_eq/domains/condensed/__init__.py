"""Quantum many-body physics: XXZ chains and planar MPS VQE."""

from planar_eq.domains.condensed.xxz import (
    MPSQuantumPlanarVQE,
    QuantumPlanarXXZ,
    SafeSVD,
    apply_xxz_matrix_free,
    build_pauli_xxz_bond,
    build_xxz_mpo_tensors,
    compute_biorthogonal_expectation,
    compute_eigenvalue_residual,
    compute_energy_and_variance,
    compute_mps_eigenvalue_residual,
    safe_svd,
)

__all__ = [
    "MPSQuantumPlanarVQE",
    "QuantumPlanarXXZ",
    "SafeSVD",
    "apply_xxz_matrix_free",
    "build_pauli_xxz_bond",
    "build_xxz_mpo_tensors",
    "compute_biorthogonal_expectation",
    "compute_eigenvalue_residual",
    "compute_energy_and_variance",
    "compute_mps_eigenvalue_residual",
    "safe_svd",
]
