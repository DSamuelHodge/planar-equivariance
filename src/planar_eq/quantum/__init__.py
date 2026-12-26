"""Track 2: Complex-q differentiable symmetry discovery & U_q(sl_2) braided-planar layers."""

from planar_eq.quantum.layers import (
    BASIS_2_TO_2,
    BASIS_4_TO_2,
    CATALAN_2_TO_2,
    CATALAN_4_TO_2,
    QuantumPlanarLinear,
    QuantumPlanarNet,
    QuantumScalarGate,
)
from planar_eq.quantum.primitives import (
    BraidedFactorization,
    QuantumPlanarDiagram,
    apply_braid,
    apply_braided_factorization,
    build_uq_sl2_coproducts,
    build_uq_sl2_primitives,
    quantum_planar_mult,
)
from planar_eq.quantum.xxz import (
    MPSQuantumPlanarVQE,
    QuantumPlanarXXZ,
    SafeSVD,
    apply_xxz_matrix_free,
    build_pauli_xxz_bond,
    compute_energy_and_variance,
    safe_svd,
)

__all__ = [
    "BASIS_2_TO_2",
    "BASIS_4_TO_2",
    "CATALAN_2_TO_2",
    "CATALAN_4_TO_2",
    "BraidedFactorization",
    "MPSQuantumPlanarVQE",
    "QuantumPlanarDiagram",
    "QuantumPlanarLinear",
    "QuantumPlanarNet",
    "QuantumScalarGate",
    "QuantumPlanarXXZ",
    "SafeSVD",
    "apply_braid",
    "apply_braided_factorization",
    "apply_xxz_matrix_free",
    "build_pauli_xxz_bond",
    "build_uq_sl2_coproducts",
    "build_uq_sl2_primitives",
    "compute_energy_and_variance",
    "quantum_planar_mult",
    "safe_svd",
]
