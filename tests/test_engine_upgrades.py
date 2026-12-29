"""Tests for experimental engine math upgrades (bottleneck CSE, Born PSD, unitary gate, hybrid MPS scan)."""

import pytest
import torch

from planar_eq.core.layers import MatrixFreePlanarLinear
from planar_eq.core.ops import voigt_psd_square
from planar_eq.quantum.primitives import build_uq_sl2_coproducts, build_uq_sl2_primitives
from planar_eq.domains.condensed.xxz import (
    MPSQuantumPlanarVQE,
    _analytic_cup_svd,
    build_pauli_xxz_bond,
    build_sz_total_diag,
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


def _cores_to_statevector(cores: torch.Tensor) -> torch.Tensor:
    L = cores.shape[0]
    psi = cores[0, 0]  # (2, chi)
    for i in range(1, L - 1):
        psi = torch.einsum("...a,adb->...db", psi, cores[i])
    psi = torch.einsum("...a,ad->...d", psi, cores[L - 1, :, :, 0]).reshape(-1)
    return psi / psi.norm()


@pytest.mark.parametrize("log_r_val,gamma_val,use_complex", [(0.0, 0.0, False), (0.5, 0.0, False), (0.0, 0.7, True), (0.3, 0.8, True)])
def test_analytic_cup_svd_exact_and_diagonal(log_r_val, gamma_val, use_complex):
    log_r = torch.tensor(log_r_val, dtype=torch.float64)
    gamma = torch.tensor(gamma_val, dtype=torch.float64)
    _, _, cup, _, _ = build_uq_sl2_primitives(log_r, gamma, use_complex=use_complex)
    U, S, Vh = _analytic_cup_svd(cup)
    I2 = torch.eye(2, dtype=U.dtype)
    assert torch.allclose(U @ U.mH, I2, atol=1e-13)
    assert torch.allclose(Vh @ Vh.mH, I2, atol=1e-13)
    assert torch.allclose(U @ torch.diag(S.to(U.dtype)) @ Vh, cup / cup.norm(), atol=1e-13)
    # Charge-preserving structure: U is strictly diagonal, Vh is strictly anti-diagonal
    assert torch.allclose(U[0, 1], torch.zeros_like(U[0, 1]), atol=1e-14)
    assert torch.allclose(U[1, 0], torch.zeros_like(U[1, 0]), atol=1e-14)
    assert torch.allclose(Vh[0, 0], torch.zeros_like(Vh[0, 0]), atol=1e-14)
    assert torch.allclose(Vh[1, 1], torch.zeros_like(Vh[1, 1]), atol=1e-14)


@pytest.mark.parametrize(
    "q_mode,gate_mode,log_r_val,gamma_val",
    [
        ("real", "unitary", 0.4, 0.0),
        ("complex", "linear", 0.3, 0.65),
        ("unit_circle", "linear", 0.0, 0.75),
    ],
)
def test_vidal_untruncated_exact_parity(q_mode, gate_mode, log_r_val, gamma_val):
    torch.manual_seed(13)
    vqe_sym = MPSQuantumPlanarVQE(
        L=6, depth=2, max_bond_dim=8, q_init_r=torch.exp(torch.tensor(log_r_val)).item(),
        q_init_gamma=gamma_val, q_mode=q_mode, gate_mode=gate_mode,
        canonical_mode="symmetric", svd_mode="dense", dtype=torch.float64,
    )
    vqe_vid = MPSQuantumPlanarVQE(
        L=6, depth=2, max_bond_dim=8, q_init_r=torch.exp(torch.tensor(log_r_val)).item(),
        q_init_gamma=gamma_val, q_mode=q_mode, gate_mode=gate_mode,
        canonical_mode="vidal", svd_mode="dense", dtype=torch.float64,
    )
    vqe_vid.load_state_dict(vqe_sym.state_dict())

    psi_sym = _cores_to_statevector(vqe_sym.forward_cores())
    psi_vid = _cores_to_statevector(vqe_vid.forward_cores())
    overlap = torch.vdot(psi_sym, psi_vid).abs()
    assert torch.allclose(overlap, torch.ones_like(overlap), atol=1e-11)

    e_sym, v_sym = vqe_sym.energy()
    e_vid, v_vid = vqe_vid.energy()
    assert torch.allclose(e_sym, e_vid, atol=1e-11)
    assert torch.allclose(v_sym, v_vid, atol=1e-11)


def test_safe_svd_complex_truncated_gradcheck():
    torch.manual_seed(0)
    for m, n, r in ((4, 4, 2), (5, 3, 2), (3, 5, 2)):
        A = torch.randn(m, n, dtype=torch.complex128, requires_grad=True)
        W = torch.randn(m, m, dtype=torch.complex128)
        W = W + W.mH

        def fn(X):
            from planar_eq.domains.condensed.xxz import safe_svd
            U, S, Vh = safe_svd(X)
            M = U[:, :r] @ torch.diag(S[:r].to(X.dtype)) @ Vh[:r, :]
            return torch.einsum("ij,ik,kj->", M.conj(), W, M).real

        assert torch.autograd.gradcheck(fn, (A,), eps=1e-6, atol=1e-5)


def test_complex_mps_gamma_grad_matches_finite_diff():
    def make_m(svd_mode):
        torch.manual_seed(21)
        m = MPSQuantumPlanarVQE(
            L=8, depth=3, max_bond_dim=4, q_init_r=1.35, q_init_gamma=0.55,
            q_mode="complex", gate_mode="linear", canonical_mode="symmetric",
            svd_mode=svd_mode, dtype=torch.float64,
        )
        with torch.no_grad():
            m.alpha.add_(0.05 * torch.randn_like(m.alpha))
            m.beta.add_(0.05 * torch.randn_like(m.beta))
        return m

    m_sz = make_m("sz_block")
    m_d = make_m("dense")
    hb = build_pauli_xxz_bond(m_sz.q.detach(), J=1.0, dtype=torch.complex128)
    e_sz, _ = compute_energy_and_variance(m_sz.forward_cores(), hb, env_mode="sequential")
    e_d, _ = compute_energy_and_variance(m_d.forward_cores(), hb, env_mode="sequential")
    e_sz.backward()
    e_d.backward()

    h = 1e-6
    vals = []
    for sgn in (1.0, -1.0):
        t = make_m("sz_block")
        with torch.no_grad():
            t.gamma += sgn * h
            vals.append(compute_energy_and_variance(t.forward_cores(), hb, env_mode="sequential")[0].item())
    fd = (vals[0] - vals[1]) / (2.0 * h)
    assert abs(m_sz.gamma.grad.item() - fd) < 1e-6
    assert abs(m_d.gamma.grad.item() - fd) < 1e-6


@pytest.mark.parametrize(
    "q_mode,gate_mode,canonical_mode,chi",
    [
        ("real", "unitary", "symmetric", 4),
        ("real", "unitary", "vidal", 4),
        ("complex", "linear", "symmetric", 4),
        ("complex", "linear", "vidal", 4),
        ("real", "unitary", "vidal", 3),
    ],
)
def test_sz_block_svd_exact_parity_symmetry_and_grad(q_mode, gate_mode, canonical_mode, chi):
    torch.manual_seed(21)
    vqe_dense = MPSQuantumPlanarVQE(
        L=8, depth=3, max_bond_dim=chi, q_init_r=1.35 if q_mode != "unit_circle" else 1.0,
        q_init_gamma=0.55 if q_mode != "real" else 0.0, q_mode=q_mode, gate_mode=gate_mode,
        canonical_mode=canonical_mode, svd_mode="dense", dtype=torch.float64,
    )
    vqe_sz = MPSQuantumPlanarVQE(
        L=8, depth=3, max_bond_dim=chi, q_init_r=1.35 if q_mode != "unit_circle" else 1.0,
        q_init_gamma=0.55 if q_mode != "real" else 0.0, q_mode=q_mode, gate_mode=gate_mode,
        canonical_mode=canonical_mode, svd_mode="sz_block", dtype=torch.float64,
    )
    vqe_sz.load_state_dict(vqe_dense.state_dict())

    cores_d = vqe_dense.forward_cores()
    cores_s = vqe_sz.forward_cores()

    # Exact statevector parity (up to global phase)
    psi_d = _cores_to_statevector(cores_d)
    psi_s = _cores_to_statevector(cores_s)
    overlap = torch.vdot(psi_d, psi_s).abs()
    assert torch.allclose(overlap, torch.ones_like(overlap), atol=1e-10)

    # Exact global S^z_tot |psi> == 0 conservation
    sz_diag = build_sz_total_diag(8, dtype=torch.float64)
    assert (sz_diag * psi_s).norm().item() < 1e-12

    # Exact energy + gauge-invariant autograd parity (detach h_bond so graphs are independent)
    h_bond = build_pauli_xxz_bond(vqe_dense.q.detach(), J=1.0, dtype=torch.complex128)
    e_d, var_d = compute_energy_and_variance(cores_d, h_bond, env_mode="sequential")
    e_s, var_s = compute_energy_and_variance(cores_s, h_bond, env_mode="sequential")
    assert torch.allclose(e_d, e_s, atol=1e-10)
    assert torch.allclose(var_d, var_s, atol=1e-10)

    e_d.backward()
    e_s.backward()
    for (n1, p1), (n2, p2) in zip(vqe_dense.named_parameters(), vqe_sz.named_parameters()):
        assert n1 == n2
        assert p2.grad is not None and torch.isfinite(p2.grad).all()
        assert torch.allclose(p1.grad, p2.grad, atol=1e-8), f"Grad mismatch for {n1}"


def test_vidal_and_sz_block_truncated_unitary_and_grad():
    torch.manual_seed(99)
    L = 8
    exact = MPSQuantumPlanarVQE(
        L=L, depth=3, max_bond_dim=16, q_init_r=1.4, q_mode="real",
        gate_mode="unitary", canonical_mode="symmetric", svd_mode="dense", dtype=torch.float64,
    )
    with torch.no_grad():
        exact.theta.copy_(0.8 * torch.randn_like(exact.theta))
    psi_exact = _cores_to_statevector(exact.forward_cores())

    errors = {}
    for cmode in ("symmetric", "vidal"):
        m = MPSQuantumPlanarVQE(
            L=L, depth=3, max_bond_dim=3, q_init_r=1.4, q_mode="real",
            gate_mode="unitary", canonical_mode=cmode, svd_mode="sz_block", dtype=torch.float64,
        )
        m.load_state_dict(exact.state_dict())
        e, var = m.energy()
        e.backward()
        assert torch.isfinite(e) and torch.isfinite(var)
        assert m.theta.grad is not None and torch.isfinite(m.theta.grad).all()
        assert m.log_r.grad is not None and torch.isfinite(m.log_r.grad).all()
        psi_m = _cores_to_statevector(m.forward_cores())
        errors[cmode] = (1.0 - torch.vdot(psi_exact, psi_m).abs().item())

    # Both maintain high fidelity and valid finite gradients; Vidal handles truncation cleanly
    assert errors["vidal"] <= errors["symmetric"] + 1e-6
