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
    QuantumPlanarDiagram,
    QuantumPlanarLinear,
    QuantumPlanarNet,
    QuantumScalarGate,
    apply_braid,
    apply_braided_factorization,
    build_uq_sl2_coproducts,
    build_uq_sl2_primitives,
    quantum_planar_mult,
)
from planar_eq.domains.condensed import (
    MPSQuantumPlanarVQE,
    QuantumPlanarXXZ,
    apply_xxz_matrix_free,
    build_pauli_xxz_bond,
    build_xxz_mpo_tensors,
    compute_biorthogonal_expectation,
    compute_eigenvalue_residual,
    compute_energy_and_variance,
    compute_mps_eigenvalue_residual,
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
    with pytest.raises(ValueError):
        QuantumScalarGate(2, gate_mode="mlp_tanh", complex_weights=True)


def test_quantum_scalar_gate_mlp_tanh_real_equivariance():
    torch.manual_seed(19)
    lr = torch.tensor(math.log(1.5), dtype=torch.float64)
    gm = torch.tensor(0.0, dtype=torch.float64)
    q, cap, _, _, _ = build_uq_sl2_primitives(lr, gm, use_complex=False)
    cop2 = build_uq_sl2_coproducts(q, order=2)

    gate = QuantumScalarGate(3, gate_mode="mlp_tanh", dtype=torch.float64)
    h = torch.randn(4, 3, 2, 2, dtype=torch.float64)
    eps = 1e-6
    for op_name in ("E", "F", "K"):
        d2 = cop2[op_name].reshape(2, 2, 2, 2).real
        h_act = torch.einsum("ijpq,bnpq->bnij", d2, h)
        if op_name == "K":
            lhs = gate(h_act, cap)
        else:
            lhs = (gate(h + eps * h_act, cap) - gate(h - eps * h_act, cap)) / (2.0 * eps)
        rhs = torch.einsum("ijpq,bnpq->bnij", d2, gate(h, cap))
        assert torch.allclose(lhs, rhs, atol=1e-7), f"mlp_tanh failed for {op_name}"

    # Complex input must raise ValueError cleanly
    with pytest.raises(ValueError):
        gate(h.to(torch.complex128), cap.to(torch.complex128))


@pytest.mark.parametrize("q_mode", ["real", "unit_circle", "complex"])
def test_quantum_planar_net_autograd_all_q_modes(q_mode):
    torch.manual_seed(23)
    net = QuantumPlanarNet(
        in_channels=2,
        hidden_channels=3,
        out_channels=2,
        num_layers=2,
        q_init_r=1.25 if q_mode != "unit_circle" else 1.0,
        q_init_gamma=0.45 if q_mode != "real" else 0.0,
        q_mode=q_mode,
        gate_mode="mlp_tanh" if q_mode == "real" else "bilinear",
        use_catalan_2_to_2=True,
        dtype=torch.float64,
    )
    x = torch.randn(4, 2, 2, 2, 2, 2, dtype=torch.float64)
    out = net(x)
    loss = out.abs().pow(2).mean()
    loss.backward()

    if q_mode in ("real", "complex"):
        assert net.log_r.grad is not None and torch.isfinite(net.log_r.grad)
        assert net.log_r.grad.abs().item() > 0.0
    if q_mode in ("unit_circle", "complex"):
        assert net.gamma.grad is not None and torch.isfinite(net.gamma.grad)
        assert net.gamma.grad.abs().item() > 0.0
    for name, p in net.named_parameters():
        if "weight" in name:
            assert p.grad is not None and torch.isfinite(p.grad).all()
            assert p.grad.abs().max().item() > 0.0


@pytest.mark.parametrize("q_mode,use_complex", [("real", False), ("unit_circle", True), ("complex", True)])
def test_torch_compile_no_graph_breaks_quantum_primitives_and_net(q_mode, use_complex):
    torch._dynamo.reset()

    def prim_fn(lr, gm):
        q, cap, cup, R, R_inv = build_uq_sl2_primitives(lr, gm, use_complex=use_complex)
        return q, cap, cup, R, R_inv

    lr = torch.tensor(math.log(1.3), dtype=torch.float64, requires_grad=(q_mode != "unit_circle"))
    gm = torch.tensor(0.5 if use_complex else 0.0, dtype=torch.float64, requires_grad=(q_mode != "real"))
    expl_prim = torch._dynamo.explain(prim_fn)(lr, gm)
    assert expl_prim.graph_break_count == 0, f"Primitive graph breaks: {expl_prim.break_reasons}"

    compiled_prim = torch.compile(prim_fn, backend="eager", fullgraph=True)
    _, cap, cup, _, _ = compiled_prim(lr, gm)
    assert torch.isfinite(cap.abs()).all() and torch.isfinite(cup.abs()).all()

    net = QuantumPlanarNet(
        in_channels=1,
        hidden_channels=2,
        out_channels=1,
        num_layers=2,
        q_init_r=1.2 if q_mode != "unit_circle" else 1.0,
        q_init_gamma=0.4 if use_complex else 0.0,
        q_mode=q_mode,
        gate_mode="bilinear",
        use_catalan_2_to_2=True,
        dtype=torch.float64,
    )
    x = torch.randn(2, 1, 2, 2, 2, 2, dtype=torch.float64)
    expl_net = torch._dynamo.explain(net)(x)
    assert expl_net.graph_break_count == 0, f"Net graph breaks: {expl_net.break_reasons}"

    compiled_net = torch.compile(net, backend="eager", fullgraph=True)
    loss = compiled_net(x).abs().pow(2).mean()
    loss.backward()
    if q_mode in ("real", "complex"):
        assert net.log_r.grad is not None and torch.isfinite(net.log_r.grad)
    if q_mode in ("unit_circle", "complex"):
        assert net.gamma.grad is not None and torch.isfinite(net.gamma.grad)


@pytest.mark.parametrize(
    "q_val,h_z",
    [
        (1.8, 0.0),
        (1.8, 0.35),
        (cmath.exp(1j * math.pi / 3.0), 0.0),
        (cmath.exp(1j * math.pi / 3.0), 0.25),
        (1.4 * cmath.exp(1j * 0.55), -0.3),
    ],
)
def test_xxz_mpo_and_eigenvalue_residual_exact_parity(q_val, h_z):
    torch.manual_seed(31)
    L = 4
    chi = 3
    J = 1.3
    E_shift = -1.7
    is_c = isinstance(q_val, complex)
    dtype = torch.complex128 if is_c else torch.float64

    # Random open-boundary MPS cores
    cores = torch.randn(L, chi, 2, chi, dtype=dtype) * 0.4
    cores.requires_grad_(True)
    q_t = torch.tensor(q_val, dtype=dtype, requires_grad=True)

    # Contract MPS to exact statevector
    psi = cores[0, 0]
    for s in range(1, L - 1):
        psi = torch.einsum("...a,adb->...db", psi, cores[s])
    psi = torch.einsum("...a,ad->...d", psi, cores[L - 1, :, :, 0]).reshape(-1)

    # 1. Verify MPO matrix equals dense H(q) - E_shift * I
    W = build_xxz_mpo_tensors(q_t.detach(), L, energy=E_shift, J=J, h_z=h_z, dtype=dtype)
    H_mpo = W[0, 0]  # (2, 2, 5)
    for s in range(1, L - 1):
        H_mpo = torch.einsum("...v,vpqw->...pqw", H_mpo, W[s])
    H_mpo = torch.einsum("...v,vpq->...pq", H_mpo, W[L - 1, :, :, :, 4])
    # Permute interleaved (o0,i0,o1,i1,...) -> (o0,o1,...,i0,i1,...)
    out_axes = list(range(0, 2 * L, 2))
    in_axes = list(range(1, 2 * L, 2))
    H_mpo = H_mpo.permute(out_axes + in_axes).reshape(1 << L, 1 << L)

    h_bond = build_pauli_xxz_bond(q_t.detach(), J=J, dtype=dtype)
    eye = torch.eye(1 << L, dtype=dtype)
    H_ref = torch.stack([apply_xxz_matrix_free(eye[k], L, h_bond, h_z=h_z) for k in range(1 << L)], dim=1)
    H_ref = H_ref - E_shift * eye
    assert torch.allclose(H_mpo, H_ref, atol=1e-12)

    # 2. Verify MPS residual matches exact statevector residual & has finite grads
    res_mps, E_mps = compute_mps_eigenvalue_residual(cores, q_t, energy=None, J=J, h_z=h_z)
    res_sv, E_sv = compute_eigenvalue_residual(psi.detach(), q_t.detach(), energy=None, J=J, h_z=h_z)
    assert torch.allclose(E_mps, E_sv, atol=1e-10)
    assert torch.allclose(res_mps, res_sv, atol=1e-10)

    res_mps.backward()
    assert cores.grad is not None and torch.isfinite(cores.grad).all()
    assert q_t.grad is not None and torch.isfinite(q_t.grad)


def test_biorthogonal_expectation_exact_and_non_hermitian_vqe():
    torch.manual_seed(41)
    L = 4
    gamma = math.pi / 3.0  # critical PT-symmetric non-Hermitian regime
    q_val = cmath.exp(1j * gamma)
    h_bond = build_pauli_xxz_bond(q=q_val, J=1.0, dtype=torch.complex128)

    # Build exact H(q) and confirm non-Hermitian but complex-symmetric
    eye = torch.eye(1 << L, dtype=torch.complex128)
    H = torch.stack([apply_xxz_matrix_free(eye[k], L, h_bond) for k in range(1 << L)], dim=1)
    assert not torch.allclose(H, H.mH, atol=1e-3)
    assert torch.allclose(H, H.T, atol=1e-12)

    # Exact MPS biorthogonal Rayleigh quotient matches statevector formula
    chi = 3
    c_L = torch.randn(L, chi, 2, chi, dtype=torch.complex128) * 0.4
    c_R = torch.randn(L, chi, 2, chi, dtype=torch.complex128) * 0.4
    for mode in ("kogge_stone", "sequential"):
        e_bio, ov = compute_biorthogonal_expectation(c_L, c_R, h_bond, env_mode=mode)
        def _to_sv(cs):
            p = cs[0, 0]
            for s in range(1, L - 1):
                p = torch.einsum("...a,adb->...db", p, cs[s])
            return torch.einsum("...a,ad->...d", p, cs[L - 1, :, :, 0]).reshape(-1)
        pL, pR = _to_sv(c_L), _to_sv(c_R)
        e_ref = torch.vdot(pL, H @ pR) / torch.vdot(pL, pR)
        ov_ref = (torch.vdot(pL, pR).abs() ** 2) / (torch.vdot(pL, pL).real * torch.vdot(pR, pR).real)
        assert torch.allclose(e_bio, e_ref, atol=1e-10)
        assert torch.allclose(ov, ov_ref, atol=1e-10)

    # Test MPSQuantumPlanarVQE biorthogonal_energy API & finite gradients
    vqe_R = MPSQuantumPlanarVQE(L=4, depth=1, max_bond_dim=4, q_init_gamma=gamma, q_mode="unit_circle", dtype=torch.float64)
    vqe_L = MPSQuantumPlanarVQE(L=4, depth=1, max_bond_dim=4, q_init_gamma=gamma, q_mode="unit_circle", dtype=torch.float64)
    e_b, ov_b = vqe_R.biorthogonal_energy(vqe_L, h_bond=h_bond)
    assert torch.isfinite(e_b.abs()) and torch.isfinite(ov_b)
    e_b.real.backward()
    assert vqe_R.gamma.grad is not None and torch.isfinite(vqe_R.gamma.grad)


@pytest.mark.parametrize(
    "label,mode,r_true,g_true,r_init,g_init",
    [
        ("gapped", "real", 2.0, 0.0, 1.1, 0.0),
        ("isotropic", "complex", 1.0, 0.0, 1.35, 0.35),
        ("critical", "unit_circle", 1.0, math.pi / 3.0, 1.0, 0.15),
    ],
)
def test_inverse_q_recovery_from_single_ground_state(label, mode, r_true, g_true, r_init, g_init):
    """Recover true (log_r, gamma) to < 1e-3 purely from ONE ground state |psi_0> (no H*psi labels)."""
    L = 4
    q_true = r_true * cmath.exp(1j * g_true)
    h_bond = build_pauli_xxz_bond(q=q_true, J=1.0, dtype=torch.complex128)
    eye = torch.eye(1 << L, dtype=torch.complex128)
    H = torch.stack([apply_xxz_matrix_free(eye[k], L, h_bond) for k in range(1 << L)], dim=1)
    evals, evecs = torch.linalg.eig(H)
    gs_idx = int(torch.argmin(evals.real).item())
    psi_0 = evecs[:, gs_idx]
    psi_0 = psi_0 / psi_0.norm()

    log_r = torch.tensor(math.log(r_init), dtype=torch.float64, requires_grad=(mode != "unit_circle"))
    gamma = torch.tensor(g_init, dtype=torch.float64, requires_grad=(mode != "real"))
    params = [p for p in (log_r, gamma) if p.requires_grad]
    opt = torch.optim.Adam(params, lr=0.05)

    for _ in range(300):
        opt.zero_grad()
        q = torch.exp(log_r) if mode == "real" else torch.exp(torch.complex(log_r, gamma))
        res, _ = compute_eigenvalue_residual(psi_0, q, energy=None, J=1.0)
        res.backward()
        opt.step()

    assert abs(log_r.item() - math.log(r_true)) < 1e-3, f"{label}: log_r err"
    assert abs(gamma.item() - g_true) < 1e-3, f"{label}: gamma err"


def test_mps_vqe_L128_and_q_to_1_finite_grads():
    torch.manual_seed(0)
    # Test L = 128 forward + backward + exact MPO residual
    vqe = MPSQuantumPlanarVQE(
        L=128, depth=1, max_bond_dim=4, q_init_gamma=math.pi / 4.0, q_mode="unit_circle"
    )
    h_bond = build_pauli_xxz_bond(q=cmath.exp(1j * math.pi / 4.0), J=1.0, dtype=torch.complex64)
    e, var = vqe.energy(h_bond)
    e.backward()
    assert torch.isfinite(e) and torch.isfinite(var)
    assert vqe.gamma.grad is not None and torch.isfinite(vqe.gamma.grad)

    # Exact MPO residual at L = 128 (zero statevector allocation!)
    vqe.zero_grad()
    res, E_res = vqe.residual_energy(q=cmath.exp(1j * math.pi / 4.0))
    res.backward()
    assert torch.isfinite(res) and res.item() >= 0.0 and torch.isfinite(E_res.abs())
    assert vqe.gamma.grad is not None and torch.isfinite(vqe.gamma.grad)

    # q -> 1 limit (SU(2) multiplet degeneracy) must have zero NaN gradients
    for g in (1e-2, 1e-3, 1e-4, 0.0):
        v = MPSQuantumPlanarVQE(L=8, depth=2, max_bond_dim=4, q_init_gamma=g, q_mode="unit_circle", dtype=torch.float64)
        hb = build_pauli_xxz_bond(q=cmath.exp(1j * g), J=1.0, dtype=torch.complex128)
        en, _ = v.energy(hb)
        en.backward()
        assert torch.isfinite(en)
        assert v.gamma.grad is not None and torch.isfinite(v.gamma.grad)


def test_biorthogonal_self_ref_exact_parity():
    torch.manual_seed(21)
    q_c = cmath.exp(1j * 0.6)
    hb = build_pauli_xxz_bond(q=q_c, J=1.0, dtype=torch.complex128)
    cores = torch.randn(10, 4, 2, 4, dtype=torch.complex128) * 0.3
    e_self, ov_self = compute_biorthogonal_expectation(cores, cores, hb)
    e_sep, ov_sep = compute_biorthogonal_expectation(cores, cores.clone(), hb)
    assert torch.allclose(e_self, e_sep, atol=1e-13, rtol=1e-13)
    assert torch.allclose(ov_self, ov_sep, atol=1e-13, rtol=1e-13)
