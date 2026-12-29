"""Tests for Sp(2d)-equivariant Hamiltonian phase-space flow."""

import pytest
import torch

from planar_eq.core.ops import symplectic_form
from planar_eq.domains.symplectic import (
    SymplecticPlanarFlow,
    anharmonic_symplectic_rhs,
    rk4_step,
    sample_random_symplectic,
    symplectic_inner_product,
)


@pytest.mark.parametrize("n", [4, 6])
def test_symplectic_planar_flow_exact_spn_equivariance(n):
    torch.manual_seed(0)
    S = sample_random_symplectic(n, squeeze_scale=2.0, seed=7, dtype=torch.float64)
    J = symplectic_form(n, dtype=torch.float64)
    # Confirm S is genuinely symplectic AND non-orthogonal
    assert torch.allclose(S.T @ J @ S, J, atol=1e-12)
    assert (S.T @ S - torch.eye(n, dtype=torch.float64)).abs().max() > 0.5

    model = SymplecticPlanarFlow(dim_n=n).double()
    z1 = torch.randn(16, n, dtype=torch.float64)
    z2 = torch.randn(16, n, dtype=torch.float64)

    with torch.no_grad():
        dz1, dz2 = model(z1, z2)
        dz1_s, dz2_s = model(z1 @ S.T, z2 @ S.T)
        assert torch.allclose(dz1_s, dz1 @ S.T, atol=1e-11)
        assert torch.allclose(dz2_s, dz2 @ S.T, atol=1e-11)


def test_anharmonic_symplectic_rhs_conserves_two_form():
    torch.manual_seed(1)
    z1 = torch.randn(32, 4, dtype=torch.float64)
    z2 = torch.randn(32, 4, dtype=torch.float64)
    w0 = symplectic_inner_product(z1, z2)
    for _ in range(50):
        z1, z2 = rk4_step(anharmonic_symplectic_rhs, z1, z2, dt=0.02)
    w1 = symplectic_inner_product(z1, z2)
    assert torch.allclose(w1, w0, atol=1e-6)
