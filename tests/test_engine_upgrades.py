"""Tests for experimental engine math upgrades (bottleneck CSE, Born PSD, unitary gate, hybrid MPS scan)."""

import pytest
import torch

from planar_eq.layers import MatrixFreePlanarLinear
from planar_eq.ops import voigt_psd_square
from planar_eq.quantum.primitives import build_uq_sl2_coproducts, build_uq_sl2_primitives
from planar_eq.quantum.xxz import (
    MPSQuantumPlanarVQE,
    build_pauli_xxz_bond,
    compute_energy_and_variance,
)


@pytest.mark.parametrize(
    "group,in_order,out_order,dim_n",
    [
        ("O(n)", 2, 2, 3),
        ("O(n)", 4, 2, 3),
        ("O(n)", 4, 4, 3),
        ("O(n)", 4, 2, 4),
        ("SO(n)", 3, 2, 3),
        ("Sp(n)", 2, 2, 4),
        ("Sp(n)", 4, 2, 4),
    ],
)
def test_bottleneck_cse_exact_parity_with_naive(group, in_order, out_order, dim_n):
    torch.manual_seed(0)
    layer_cse = MatrixFreePlanarLinear(
        in_order, out_order, 4, 3, dim_n=dim_n, group=group, prune_syzygies=True, use_bottleneck_cse=True
    ).double()
    layer_naive = MatrixFreePlanarLinear(
        in_order, out_order, 4, 3, dim_n=dim_n, group=group, prune_syzygies=True, use_bottleneck_cse=False
    ).double()
    layer_naive.weight.data.copy_(layer_cse.weight.data)

    x = torch.randn((5, 4) + (dim_n,) * in_order, dtype=torch.float64, requires_grad=True)
    x_ref = x.detach().clone().requires_grad_(True)

    y_cse = layer_cse(x)
    y_naive = layer_naive(x_ref)
    assert torch.allclose(y_cse, y_naive, atol=1e-12, rtol=1e-12)

    y_cse.pow(2).mean().backward()
    y_naive.pow(2).mean().backward()
    assert torch.allclose(x.grad, x_ref.grad, atol=1e-12, rtol=1e-12)
    assert torch.allclose(layer_cse.weight.grad, layer_naive.weight.grad, atol=1e-12, rtol=1e-12)


def test_voigt_psd_square_o3_equivariance_and_born_stability():
    torch.manual_seed(1)
    M = torch.randn(6, 3, 3, 3, 3, dtype=torch.float64)
    C = voigt_psd_square(M, eps=1e-3)

    # 1. Exact O(3) reflection equivariance
    Q, _ = torch.linalg.qr(torch.randn(3, 3, dtype=torch.float64))
    if torch.det(Q) > 0:
        Q[:, 0] *= -1
    M_rot = torch.einsum("ia,jb,kc,ld,nabcd->nijkl", Q, Q, Q, Q, M)
    C_rot = voigt_psd_square(M_rot, eps=1e-3)
    C_exp = torch.einsum("ia,jb,kc,ld,nabcd->nijkl", Q, Q, Q, Q, C)
    assert torch.allclose(C_rot, C_exp, atol=1e-12)

    # 2. Exact Voigt minor & major symmetries
    assert torch.allclose(C, C.permute(0, 2, 1, 3, 4), atol=1e-12)
    assert torch.allclose(C, C.permute(0, 1, 2, 4, 3), atol=1e-12)
    assert torch.allclose(C, C.permute(0, 3, 4, 1, 2), atol=1e-12)

    # 3. Strict Born mechanical stability: 6x6 Voigt matrix is positive definite (lambda_min > 0)
    voigt_pairs = [(0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)]
    C6 = torch.zeros(6, 6, 6, dtype=torch.float64)
    for I, (i, j) in enumerate(voigt_pairs):
        for J, (k, l) in enumerate(voigt_pairs):
            C6[:, I, J] = C[:, i, j, k, l]
    eigvals = torch.linalg.eigvalsh(C6)
    assert (eigvals > 0.0).all()


def test_unitary_uq_su2_projector_gate_unitarity_and_equivariance():
    log_r = torch.tensor(0.45, dtype=torch.float64)
    gamma = torch.tensor(0.0, dtype=torch.float64)
    q, cap, cup, _, _ = build_uq_sl2_primitives(log_r, gamma, use_complex=False)
    U_tl = torch.einsum("ij,kl->ijkl", cup, cap).reshape(4, 4)
    d = -(q + 1.0 / q)
    P0 = (U_tl / d).to(torch.complex128)

    # Exact Hermitian orthogonal projector: P0^2 = P0 = P0^\dagger
    assert torch.allclose(P0 @ P0, P0, atol=1e-13)
    assert torch.allclose(P0, P0.mH, atol=1e-13)

    # Strictly unitary gate U(theta) = I + (exp(-i*theta) - 1) * P0
    theta = torch.tensor(1.23, dtype=torch.float64)
    I4 = torch.eye(4, dtype=torch.complex128)
    U_gate = I4 + (torch.exp(-1j * theta) - 1.0) * P0
    assert torch.allclose(U_gate @ U_gate.mH, I4, atol=1e-14)

    # Exact U_q(su(2)) Hopf commutation with Delta(E), Delta(F), Delta(K)
    cop = build_uq_sl2_coproducts(q.to(torch.complex128), order=2)
    for op in cop.values():
        assert torch.allclose(U_gate @ op, op @ U_gate, atol=1e-13)

    # End-to-end MPSQuantumPlanarVQE with gate_mode="unitary" + autograd
    vqe = MPSQuantumPlanarVQE(
        L=8, depth=2, max_bond_dim=4, q_init_r=1.5, q_mode="real", gate_mode="unitary", dtype=torch.float64
    )
    e, var = vqe.energy()
    e.backward()
    assert torch.isfinite(e) and torch.isfinite(var)
    assert vqe.theta.grad is not None and torch.isfinite(vqe.theta.grad).all()
    assert vqe.log_r.grad is not None and torch.isfinite(vqe.log_r.grad).all()


@pytest.mark.parametrize("L", [10, 20, 32])
def test_hybrid_blocked_mps_scan_exact_parity(L):
    torch.manual_seed(7)
    vqe = MPSQuantumPlanarVQE(L=L, depth=2, max_bond_dim=4, q_init_gamma=0.6, q_mode="unit_circle", dtype=torch.float64)
    cores = vqe.forward_cores()
    h_bond = build_pauli_xxz_bond(vqe.q, J=1.0, dtype=torch.complex128)

    e_hyb, v_hyb = compute_energy_and_variance(cores, h_bond, exact_variance_max_L=0, env_mode="hybrid", block_size=8)
    e_ks, v_ks = compute_energy_and_variance(cores, h_bond, exact_variance_max_L=0, env_mode="kogge_stone")
    e_seq, v_seq = compute_energy_and_variance(cores, h_bond, exact_variance_max_L=0, env_mode="sequential")

    assert torch.allclose(e_hyb, e_ks, atol=1e-10)
    assert torch.allclose(e_hyb, e_seq, atol=1e-10)
    assert torch.allclose(v_hyb, v_ks, atol=1e-10)
    assert torch.allclose(v_hyb, v_seq, atol=1e-10)

    # Verify autograd through hybrid scan
    e_hyb.backward()
    assert vqe.gamma.grad is not None and torch.isfinite(vqe.gamma.grad).all()
