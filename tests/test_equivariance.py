"""Exact numerical equivariance and autograd tests for O(n), SO(n), Sp(n), S_n."""

import pytest
import torch

from planar_eq import MatrixFreePlanarLinear, PlanarQuadraticBlock, symplectic_form


def _apply_group_action(x: torch.Tensor, g: torch.Tensor, order: int) -> torch.Tensor:
    """Apply matrix `g` (n, n) to every spatial axis of `x` (B, C, *spatial)."""
    h = x
    for ax in range(order):
        # Contract g[out, in] with axis (ax + 2) of h
        h = torch.tensordot(h, g, dims=([ax + 2], [1]))
        # Move newly appended axis from tail back to (ax + 2)
        ndim = h.ndim
        perm = list(range(ax + 2)) + [ndim - 1] + list(range(ax + 2, ndim - 1))
        h = h.permute(*perm).contiguous()
    return h


def _random_orthogonal(n: int, det_sign: int, seed: int = 0) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    Q, _ = torch.linalg.qr(torch.randn(n, n, generator=gen, dtype=torch.float64))
    if (torch.det(Q).item() > 0) != (det_sign > 0):
        Q[:, 0] *= -1
    return Q


def _random_symplectic(n: int, seed: int = 0) -> torch.Tensor:
    """Sample a random matrix S in Sp(n, R) satisfying S^T J S = J via matrix exp."""
    gen = torch.Generator().manual_seed(seed)
    J = symplectic_form(n, dtype=torch.float64)
    A = torch.randn(n, n, generator=gen, dtype=torch.float64) * 0.25
    sym = 0.5 * (A + A.T)
    # Hamiltonian generator H = J @ sym satisfies H^T J + J H = 0 => exp(H) in Sp(n)
    H = J @ sym
    return torch.linalg.matrix_exp(H)


@pytest.mark.parametrize("in_order,out_order,dim_n", [(2, 2, 3), (4, 2, 3), (4, 0, 3), (2, 2, 4)])
def test_on_equivariance_with_reflection(in_order, out_order, dim_n):
    torch.manual_seed(1)
    layer = MatrixFreePlanarLinear(
        in_order, out_order, in_channels=2, out_channels=3, dim_n=dim_n, group="O(n)"
    ).double()
    Q = _random_orthogonal(dim_n, det_sign=-1, seed=7)
    assert torch.det(Q).item() < 0

    x = torch.randn((4, 2) + (dim_n,) * in_order, dtype=torch.float64)
    lhs = layer(_apply_group_action(x, Q, in_order))
    rhs = _apply_group_action(layer(x), Q, out_order)
    assert torch.allclose(lhs, rhs, atol=1e-10, rtol=1e-10)


@pytest.mark.parametrize("in_order,out_order,dim_n", [(2, 1, 3), (3, 0, 3), (3, 2, 3), (2, 2, 3)])
def test_son_equivariance_and_reflection_distinction(in_order, out_order, dim_n):
    torch.manual_seed(2)
    layer = MatrixFreePlanarLinear(
        in_order, out_order, in_channels=2, out_channels=2, dim_n=dim_n, group="SO(n)"
    ).double()
    R = _random_orthogonal(dim_n, det_sign=+1, seed=11)
    assert torch.det(R).item() > 0

    x = torch.randn((4, 2) + (dim_n,) * in_order, dtype=torch.float64)
    lhs = layer(_apply_group_action(x, R, in_order))
    rhs = _apply_group_action(layer(x), R, out_order)
    assert torch.allclose(lhs, rhs, atol=1e-10, rtol=1e-10)

    # For pseudo-scalar (3 -> 0) and cross product (2 -> 1), a reflection flips the sign!
    if (in_order, out_order) in ((3, 0), (2, 1)):
        Q_ref = _random_orthogonal(dim_n, det_sign=-1, seed=13)
        lhs_ref = layer(_apply_group_action(x, Q_ref, in_order))
        rhs_ref = _apply_group_action(layer(x), Q_ref, out_order)
        assert torch.allclose(lhs_ref, -rhs_ref, atol=1e-10, rtol=1e-10)


@pytest.mark.parametrize("in_order,out_order,dim_n", [(2, 2, 4), (4, 2, 4), (2, 0, 4), (0, 2, 4)])
def test_spn_equivariance(in_order, out_order, dim_n):
    torch.manual_seed(3)
    layer = MatrixFreePlanarLinear(
        in_order, out_order, in_channels=2, out_channels=2, dim_n=dim_n, group="Sp(n)"
    ).double()
    S = _random_symplectic(dim_n, seed=19)
    J = symplectic_form(dim_n, dtype=torch.float64)
    assert torch.allclose(S.T @ J @ S, J, atol=1e-10)

    # Sp(n) acts on covariant indices by S (and we verify invariance/equivariance under S)
    x = torch.randn((4, 2) + (dim_n,) * in_order, dtype=torch.float64)
    lhs = layer(_apply_group_action(x, S, in_order))
    rhs = _apply_group_action(layer(x), S, out_order)
    assert torch.allclose(lhs, rhs, atol=1e-9, rtol=1e-9)


@pytest.mark.parametrize("in_order,out_order,dim_n", [(1, 1, 4), (2, 1, 4), (2, 2, 4), (2, 0, 4)])
def test_sn_equivariance(in_order, out_order, dim_n):
    torch.manual_seed(4)
    layer = MatrixFreePlanarLinear(
        in_order, out_order, in_channels=2, out_channels=3, dim_n=dim_n, group="S_n", bias=True
    ).double()
    perm = torch.tensor([2, 0, 3, 1])
    P = torch.eye(dim_n, dtype=torch.float64)[perm]

    x = torch.randn((4, 2) + (dim_n,) * in_order, dtype=torch.float64)
    lhs = layer(_apply_group_action(x, P, in_order))
    rhs = _apply_group_action(layer(x), P, out_order)
    assert torch.allclose(lhs, rhs, atol=1e-10, rtol=1e-10)


def test_autograd_flows_all_groups():
    for group, dim_n, in_o, out_o in [
        ("O(n)", 3, 4, 2),
        ("SO(n)", 3, 2, 1),
        ("Sp(n)", 4, 2, 2),
        ("S_n", 4, 2, 2),
    ]:
        layer = MatrixFreePlanarLinear(in_o, out_o, 2, 2, dim_n=dim_n, group=group)
        x = torch.randn((3, 2) + (dim_n,) * in_o, requires_grad=True)
        y = layer(x)
        loss = y.pow(2).sum()
        loss.backward()
        assert x.grad is not None and torch.isfinite(x.grad).all()
        assert layer.weight.grad is not None and torch.isfinite(layer.weight.grad).all()


def test_quadratic_block_o3_equivariant():
    block = PlanarQuadraticBlock(channels=2, dim_n=3, group="O(n)").double()
    Q = _random_orthogonal(3, det_sign=-1, seed=29)
    x = torch.randn(4, 2, 3, 3, dtype=torch.float64) * 0.5
    lhs = block(_apply_group_action(x, Q, 2))
    rhs = _apply_group_action(block(x), Q, 2)
    assert torch.allclose(lhs, rhs, atol=1e-10, rtol=1e-10)
