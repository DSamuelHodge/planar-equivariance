"""Tests for Track 2: complex-q U_q(sl_2) algebra, Hopf equivariance, and symmetry discovery."""

import cmath
import math

import pytest
import torch
import torch.nn as nn

from planar_eq.quantum import (
    BASIS_2_TO_2,
    MPSQuantumPlanarVQE,
    QuantumPlanarLinear,
    QuantumPlanarNet,
    QuantumPlanarXXZ,
    apply_braid,
    apply_xxz_matrix_free,
    build_pauli_xxz_bond,
    build_uq_sl2_coproducts,
    build_uq_sl2_primitives,
    compute_energy_and_variance,
    safe_svd,
)


@pytest.mark.parametrize(
    "log_r_val,gamma_val",
    [
        (math.log(1.7), 0.0),          # real gapped regime
        (0.0, math.pi / 3.0),          # unit-circle critical regime (Delta = 0.5)
        (math.log(1.4), 0.6),          # general complex q
    ],
)
def test_uq_sl2_algebraic_identities(log_r_val, gamma_val):
    log_r = torch.tensor(log_r_val, dtype=torch.float64)
    gamma = torch.tensor(gamma_val, dtype=torch.float64)
    q, cap, cup, R, R_inv = build_uq_sl2_primitives(log_r, gamma)

    # Loop value == -(q + q^-1)
    loop_val = torch.einsum("ij,ij->", cap, cup)
    expected_loop = -(q + 1.0 / q)
    assert torch.allclose(loop_val, expected_loop, atol=1e-12)

    # Snake identity == I_2
    snake = torch.einsum("ij,jk->ik", cup, cap)
    eye2 = torch.eye(2, dtype=snake.dtype)
    assert torch.allclose(snake, eye2, atol=1e-12)

    # Yang-Baxter (braid) relation on 3 strands: R1 R2 R1 == R2 R1 R2
    torch.manual_seed(0)
    v3 = torch.randn(4, 2, 2, 2, dtype=R.dtype)
    lhs = apply_braid(v3, ((0, 1), (1, 1), (0, 1)), R, R_inv)
    rhs = apply_braid(v3, ((1, 1), (0, 1), (1, 1)), R, R_inv)
    assert torch.allclose(lhs, rhs, atol=1e-12)

    # Inverse check: R @ R_inv == I
    inv_lhs = apply_braid(v3, ((0, 1), (0, -1)), R, R_inv)
    assert torch.allclose(inv_lhs, v3, atol=1e-12)


def test_complex_q_hopf_equivariance():
    torch.manual_seed(1)
    layer = QuantumPlanarLinear(
        BASIS_2_TO_2,
        in_channels=2,
        out_channels=3,
        q_init_r=1.4,
        q_init_gamma=0.6,
        q_mode="complex",
        dtype=torch.float64,
    )
    coproducts = build_uq_sl2_coproducts(layer.q, order=2)
    x = torch.randn(8, 2, 2, 2, dtype=torch.complex128)

    with torch.no_grad():
        for name, dX in coproducts.items():
            dX_4 = dX.reshape(2, 2, 2, 2)
            x_act = torch.einsum("ijkl,bckl->bcij", dX_4, x)
            lhs = layer(x_act)
            rhs = torch.einsum("ijkl,bckl->bcij", dX_4, layer(x))
            assert torch.allclose(lhs, rhs, atol=1e-12), f"Hopf equivariance failed for {name}"


def test_discover_hidden_complex_q():
    torch.manual_seed(42)
    target_r, target_gamma = 1.6, 0.7
    teacher = QuantumPlanarLinear(
        BASIS_2_TO_2, 1, 1, q_init_r=target_r, q_init_gamma=target_gamma, q_mode="complex"
    )
    with torch.no_grad():
        teacher.weight.copy_(torch.tensor([[[1.2]], [[-0.8]]]))

    student = QuantumPlanarLinear(
        BASIS_2_TO_2, 1, 1, q_init_r=1.0, q_init_gamma=0.0, q_mode="complex"
    )
    opt = torch.optim.Adam(student.parameters(), lr=0.05)

    x = torch.randn(256, 1, 2, 2)
    with torch.no_grad():
        y = teacher(x)

    for _ in range(350):
        opt.zero_grad()
        pred = student(x)
        loss = (pred - y).abs().pow(2).mean()
        loss.backward()
        opt.step()

    q_target = target_r * cmath.exp(1j * target_gamma)
    assert abs(student.q.item() - q_target) < 1e-3
    assert loss.item() < 1e-6


def test_discover_critical_unit_circle_xxz():
    torch.manual_seed(0)
    L = 4
    true_gamma = math.pi / 3.0  # Delta = cos(pi/3) = 0.5 (gapless critical phase!)
    true_q = cmath.exp(1j * true_gamma)
    true_J = 1.5

    h_bond = build_pauli_xxz_bond(q=true_q, J=true_J, dtype=torch.complex64)
    psi = torch.randn(256, 2 ** L, dtype=torch.complex64)
    psi = psi / psi.norm(dim=-1, keepdim=True)
    y = torch.stack([apply_xxz_matrix_free(p, L, h_bond) for p in psi], dim=0)

    # Start at isotropic Heisenberg XXX limit (gamma = 0 -> Delta = 1.0)
    model = QuantumPlanarXXZ(L=L, q_init_gamma=0.1, q_mode="unit_circle")
    opt = torch.optim.Adam(model.parameters(), lr=0.05)

    for _ in range(350):
        opt.zero_grad()
        pred = model(psi)
        loss = (pred - y).abs().pow(2).mean()
        loss.backward()
        opt.step()

    delta_learned = math.cos(model.gamma.item())
    assert abs(delta_learned - 0.5) < 1e-3
    assert torch.allclose(model.bond_couplings.detach(), torch.full((L - 1,), true_J), atol=1e-2)


@pytest.mark.parametrize("dtype", [torch.float64, torch.complex128])
def test_safe_svd_degenerate_autograd(dtype):
    torch.manual_seed(0)
    # Matrix with repeated singular values (exact degeneracy!)
    M = torch.eye(4, dtype=dtype, requires_grad=True)
    U, S, Vh = safe_svd(M)
    loss = (U.abs().sum() + S.sum() + Vh.abs().sum())
    loss.backward()
    assert M.grad is not None and torch.isfinite(M.grad).all()


def test_quantum_planar_net_hopf_equivariance():
    torch.manual_seed(7)
    net = QuantumPlanarNet(
        in_channels=2,
        hidden_channels=3,
        out_channels=2,
        num_layers=2,
        q_init_r=1.35,
        q_init_gamma=0.55,
        q_mode="complex",
        dtype=torch.float64,
    )
    cop_in = build_uq_sl2_coproducts(net.q, order=4)
    cop_out = build_uq_sl2_coproducts(net.q, order=2)
    x = torch.randn(4, 2, 2, 2, 2, 2, dtype=torch.complex128)

    with torch.no_grad():
        y = net(x)
        for name in ("E", "F", "K"):
            dX_in = cop_in[name].reshape(2, 2, 2, 2, 2, 2, 2, 2)
            dX_out = cop_out[name].reshape(2, 2, 2, 2)
            x_act = torch.einsum("ijklabcd,mnabcd->mnijkl", dX_in, x)
            lhs = net(x_act)
            rhs = torch.einsum("ijkl,bckl->bcij", dX_out, y)
            assert torch.allclose(lhs, rhs, atol=1e-11), f"QuantumPlanarNet equivariance failed for {name}"


def test_quantum_planar_net_autograd_q():
    torch.manual_seed(3)
    net = QuantumPlanarNet(
        in_channels=1,
        hidden_channels=2,
        out_channels=1,
        num_layers=2,
        q_init_r=1.1,
        q_init_gamma=0.3,
        q_mode="complex",
    )
    x = torch.randn(8, 1, 2, 2, 2, 2)
    out = net(x)
    loss = out.abs().pow(2).mean()
    loss.backward()
    assert net.log_r.grad is not None and torch.isfinite(net.log_r.grad)
    assert net.gamma.grad is not None and torch.isfinite(net.gamma.grad)


def test_mps_vqe_energy_and_grad_small_chain():
    torch.manual_seed(11)
    L = 6
    true_q = cmath.exp(1j * (math.pi / 3.0))  # critical Delta = 0.5
    h_bond = build_pauli_xxz_bond(q=true_q, J=1.0, dtype=torch.complex64)

    vqe = MPSQuantumPlanarVQE(
        L=L,
        depth=2,
        max_bond_dim=6,
        q_init_gamma=0.4,
        q_mode="unit_circle",
    )
    e0, var0 = vqe.energy(h_bond)
    assert torch.isfinite(e0) and torch.isfinite(var0)
    assert var0.item() >= 0.0

    # Verify MPS energy matches exact statevector energy
    cores = vqe.forward_cores()
    e_check, _ = compute_energy_and_variance(cores, h_bond)
    assert torch.allclose(e0, e_check, atol=1e-5)

    # Optimize energy for a few steps and verify finite grads into gamma
    opt = torch.optim.Adam(vqe.parameters(), lr=0.05)
    for _ in range(15):
        opt.zero_grad()
        e, _ = vqe.energy(h_bond)
        e.backward()
        assert vqe.gamma.grad is not None and torch.isfinite(vqe.gamma.grad)
        opt.step()

    e1, _ = vqe.energy(h_bond)
    assert e1.item() <= e0.item() + 1e-4


@pytest.mark.parametrize("L", [12, 50, 100])
def test_mps_vqe_scales_to_large_L(L):
    torch.manual_seed(0)
    vqe = MPSQuantumPlanarVQE(
        L=L,
        depth=1,
        max_bond_dim=4,
        q_init_gamma=math.pi / 4.0,
        q_mode="unit_circle",
    )
    h_bond = build_pauli_xxz_bond(q=cmath.exp(1j * math.pi / 4.0), J=1.0, dtype=torch.complex64)
    e, var = vqe.energy(h_bond)
    e.backward()
    assert torch.isfinite(e) and torch.isfinite(var)
    assert vqe.gamma.grad is not None and torch.isfinite(vqe.gamma.grad)


@pytest.mark.parametrize("dtype", [torch.float64, torch.complex128])
def test_batched_safe_svd_degenerate_autograd(dtype):
    eye = torch.eye(4, dtype=dtype).unsqueeze(0).repeat(5, 1, 1)
    M = eye.clone().detach().requires_grad_(True)
    U, S, Vh = safe_svd(M)
    loss = (U.abs().pow(2) * S.unsqueeze(1)).sum() + Vh.abs().pow(2).sum()
    loss.backward()
    assert M.grad is not None and torch.isfinite(M.grad).all()


def test_joint_xxz_discovery_with_longitudinal_field():
    torch.manual_seed(5)
    L = 4
    true_gamma = math.pi / 3.0
    true_q = cmath.exp(1j * true_gamma)
    true_J = 1.6
    true_hz = 0.55

    psi = torch.randn(128, 1 << L, dtype=torch.complex64)
    psi = psi / psi.norm(dim=-1, keepdim=True)
    h_bond = build_pauli_xxz_bond(q=true_q, J=true_J, dtype=torch.complex64)
    with torch.no_grad():
        y = apply_xxz_matrix_free(psi, L, h_bond, h_z=true_hz)

    model = QuantumPlanarXXZ(
        L=L, q_init_gamma=0.15, q_mode="unit_circle", uniform_J=True, learn_hz=True
    )
    opt = torch.optim.Adam(model.parameters(), lr=0.06)
    for _ in range(300):
        opt.zero_grad()
        loss = (model(psi) - y).abs().pow(2).mean()
        loss.backward()
        opt.step()

    delta_learn = (0.5 * (model.q + 1.0 / model.q)).real.item()
    J_learn = model.bond_couplings.item()
    hz_learn = model.h_z.item()
    assert abs(delta_learn - 0.5) < 1e-3
    assert abs(J_learn - true_J) < 1e-2
    assert abs(hz_learn - true_hz) < 1e-2
