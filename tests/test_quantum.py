"""Tests for Track 2: complex-q U_q(sl_2) algebra, Hopf equivariance, and symmetry discovery."""

import cmath
import math

import pytest
import torch
import torch.nn as nn

from planar_eq.quantum import (
    BASIS_2_TO_2,
    CATALAN_2_TO_2,
    CATALAN_4_TO_2,
    BraidedFactorization,
    MPSQuantumPlanarVQE,
    QuantumPlanarDiagram,
    QuantumPlanarLinear,
    QuantumPlanarNet,
    QuantumPlanarXXZ,
    QuantumScalarGate,
    apply_braid,
    apply_braided_factorization,
    apply_xxz_matrix_free,
    build_pauli_xxz_bond,
    build_uq_sl2_coproducts,
    build_uq_sl2_primitives,
    compute_energy_and_variance,
    quantum_planar_mult,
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


@pytest.mark.parametrize(
    "log_r_val,gamma_val,use_complex",
    [
        (math.log(1.5), 0.0, False),
        (0.0, math.pi / 3.0, True),
        (math.log(1.4), 0.6, True),
        (0.0, math.pi / 2.0, True),  # non-semisimple d = 0
    ],
)
def test_catalan_bases_full_rank_and_hopf_equivariant(log_r_val, gamma_val, use_complex):
    lr = torch.tensor(log_r_val, dtype=torch.float64)
    gm = torch.tensor(gamma_val, dtype=torch.float64)
    q, cap, cup, R, R_inv = build_uq_sl2_primitives(lr, gm, use_complex=use_complex)

    for basis, in_ord, out_ord, exp_rank in (
        (CATALAN_2_TO_2, 2, 2, 2),
        (CATALAN_4_TO_2, 4, 2, 5),
    ):
        n_in = 1 << in_ord
        eye = torch.eye(n_in, dtype=cap.dtype).reshape((n_in, 1) + (2,) * in_ord)
        rows = [
            apply_braided_factorization(fac, eye, cap, cup, R, R_inv).reshape(-1)
            for fac in basis
        ]
        svals = torch.linalg.svdvals(torch.stack(rows))
        assert int((svals > 1e-10).sum().item()) == exp_rank

        cop_in = build_uq_sl2_coproducts(q, order=in_ord)
        cop_out = build_uq_sl2_coproducts(q, order=out_ord)
        torch.manual_seed(0)
        x = torch.randn((3, 1) + (2,) * in_ord, dtype=cap.dtype)
        for fac in basis:
            y = apply_braided_factorization(fac, x, cap, cup, R, R_inv)
            for op_name in ("E", "F", "K"):
                d_in = cop_in[op_name].reshape((2,) * in_ord + (2,) * in_ord)
                d_out = cop_out[op_name].reshape((2,) * out_ord + (2,) * out_ord)
                if in_ord == 2:
                    x_act = torch.einsum("ijpq,bnpq->bnij", d_in, x)
                else:
                    x_act = torch.einsum("ijklabcd,mnabcd->mnijkl", d_in, x)
                lhs = apply_braided_factorization(fac, x_act, cap, cup, R, R_inv)
                rhs = torch.einsum("ijpq,bnpq->bnij", d_out, y)
                assert torch.allclose(lhs, rhs, atol=1e-12), f"{op_name} failed"


def test_apply_braid_order0_cup_insertion_and_writhe_branch_free():
    lr = torch.tensor(math.log(1.4), dtype=torch.float64)
    gm = torch.tensor(0.65, dtype=torch.float64)
    _, cap, cup, R, R_inv = build_uq_sl2_primitives(lr, gm, use_complex=True)
    A = torch.exp(0.5 * torch.complex(lr, gm))

    # Regression: order-0 input (B, C) with empty braid word must not crash
    fac_cup = BraidedFactorization((), QuantumPlanarDiagram(0, 1, writhe=1), ())
    x0 = torch.ones((2, 3), dtype=torch.complex128)
    out0 = apply_braided_factorization(fac_cup, x0, cap, cup, R, R_inv, A=A)
    assert out0.shape == (2, 3, 2, 2)
    assert torch.allclose(out0[0, 0], (-A ** 3) * cup, atol=1e-12)

    # Reidemeister-I curl sign convention check
    assert torch.allclose(torch.einsum("ijkl,kl->ij", R_inv, cup), (-A ** 3) * cup, atol=1e-12)
    assert torch.allclose(torch.einsum("ijkl,kl->ij", R, cup), (-A ** -3) * cup, atol=1e-12)

    # Regression: QuantumPlanarLinear(writhe=1) must be continuous across gamma = pi (no sqrt branch cut)
    fac_w = BraidedFactorization((), QuantumPlanarDiagram(0, 0, writhe=1), ())
    layer = QuantumPlanarLinear(
        [fac_w], 1, 1, q_init_r=1.4, q_init_gamma=math.pi - 1e-4, q_mode="complex", dtype=torch.float64
    )
    x2 = torch.ones((1, 1, 2, 2), dtype=torch.complex128)
    y_before = layer(x2)
    with torch.no_grad():
        layer.gamma.fill_(math.pi + 1e-4)
    y_after = layer(x2)
    assert (y_after - y_before).abs().max().item() < 1e-2


@pytest.mark.parametrize("gate_mode", ["bilinear", "tanh"])
def test_quantum_scalar_gate_and_net_hopf_equivariance_complex_q(gate_mode):
    torch.manual_seed(17)
    lr = torch.tensor(math.log(1.4), dtype=torch.float64)
    gm = torch.tensor(0.6, dtype=torch.float64)
    q, cap, _, _, _ = build_uq_sl2_primitives(lr, gm, use_complex=True)
    cop2 = build_uq_sl2_coproducts(q, order=2)
    cop4 = build_uq_sl2_coproducts(q, order=4)

    # Regression: default use_quadratic=False is strictly U_q(sl_2)-equivariant for all q != 1
    gate = QuantumScalarGate(3, gate_mode=gate_mode, dtype=torch.float64)
    assert gate.use_quadratic is False
    h = torch.randn(4, 3, 2, 2, dtype=torch.complex128)
    eps = 1e-6
    for op_name in ("E", "F", "K"):
        d2 = cop2[op_name].reshape(2, 2, 2, 2)
        h_act = torch.einsum("ijpq,bnpq->bnij", d2, h)
        if op_name == "K":
            lhs = gate(h_act, cap)
            rhs = torch.einsum("ijpq,bnpq->bnij", d2, gate(h, cap))
            assert torch.allclose(lhs, rhs, atol=1e-12)
        else:
            lhs = (gate(h + eps * h_act, cap) - gate(h - eps * h_act, cap)) / (2.0 * eps)
            rhs = torch.einsum("ijpq,bnpq->bnij", d2, gate(h, cap))
            assert torch.allclose(lhs, rhs, atol=1e-7)

    net = QuantumPlanarNet(
        in_channels=2,
        hidden_channels=3,
        out_channels=2,
        num_layers=2,
        q_init_r=1.4,
        q_init_gamma=0.6,
        q_mode="complex",
        gate_mode=gate_mode,
        use_catalan_2_to_2=True,
        dtype=torch.float64,
    )
    x4 = torch.randn(3, 2, 2, 2, 2, 2, dtype=torch.complex128)
    with torch.no_grad():
        y0 = net(x4)
        for op_name in ("E", "F", "K"):
            d4 = cop4[op_name].reshape(2, 2, 2, 2, 2, 2, 2, 2)
            d2 = cop2[op_name].reshape(2, 2, 2, 2)
            x_act = torch.einsum("ijklabcd,mnabcd->mnijkl", d4, x4)
            if op_name == "K":
                lhs = net(x_act)
            else:
                lhs = (net(x4 + eps * x_act) - net(x4 - eps * x_act)) / (2.0 * eps)
            rhs = torch.einsum("ijpq,bnpq->bnij", d2, y0)
            assert torch.allclose(lhs, rhs, atol=1e-6), f"Net({gate_mode}) failed for {op_name}"


def test_primitives_and_layers_validation_guards():
    with pytest.raises(ValueError):
        QuantumPlanarDiagram(-1, 0)
    with pytest.raises(TypeError):
        QuantumPlanarDiagram(0, 0, writhe=True)
    with pytest.raises(ValueError):
        QuantumPlanarDiagram(num_bottom_pairs=2, bottom_pair_slots=(0,))
    with pytest.raises(ValueError):
        BraidedFactorization(((0, 1, 2),), QuantumPlanarDiagram(), ())
    with pytest.raises(ValueError):
        build_uq_sl2_primitives(torch.tensor(0.1 + 0.2j), torch.tensor(0.0), use_complex=False)
    with pytest.raises(ValueError):
        build_uq_sl2_primitives(torch.tensor(float("nan")), torch.tensor(0.0), validate_finite=True)
    with pytest.raises(ValueError):
        build_uq_sl2_coproducts(torch.tensor(0.0), validate_finite=True)
    with pytest.raises(ValueError):
        build_uq_sl2_coproducts(torch.tensor(1.5), order=0)
    _, cap, cup, R, R_inv = build_uq_sl2_primitives(torch.tensor(0.2), torch.tensor(0.3), use_complex=True)
    with pytest.raises(ValueError):
        quantum_planar_mult(QuantumPlanarDiagram(0, 1, writhe=1), torch.ones(1), cap, cup)
    with pytest.raises(IndexError):
        apply_braid(torch.ones(2, 2, 2), ((1, 1),), R, R_inv)
    with pytest.raises(ValueError):
        QuantumPlanarLinear(BASIS_2_TO_2, 1, 1, owns_q=False)(torch.randn(2, 1, 2, 2))
    with pytest.raises(ValueError):
        QuantumPlanarNet(2, 3, 2)(torch.randn(2, 2, 2, 2))
