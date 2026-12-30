"""Comprehensive tests for:
1. Arbitrary-n (n > 8) 4->4 stride-based plan & parity (removing the n <= 8 cap).
2. Rank-batched CSE & fused 4->2 / 2->4 plans (closing the 4->2 dispatch overhead gap).
3. Factorized Hodge Star SO(n) Levi-Civita contractions for arbitrary n (n >= 8).
4. Compact orthonormal packed symmetric storage (sym2, stf2, voigt, stf4) & PackedSymmetricPlanarLinear.
"""

from itertools import permutations

import pytest
import torch

from planar_eq import (
    MatrixFreePlanarLinear,
    PackedSymmetricPlanarLinear,
    mandel_to_packed_voigt,
    pack_symmetric,
    packed_dim,
    packed_voigt_psd_square,
    packed_voigt_to_mandel,
    project_stf_rank2,
    project_stf_rank4,
    symmetric_orthonormal_basis,
    symmetrize_rank2,
    symmetrize_voigt,
    unpack_symmetric,
    voigt_psd_square,
)
from planar_eq.core.ops import _apply_levi_civita_sparse


def _apply_group_action(x: torch.Tensor, g: torch.Tensor, order: int) -> torch.Tensor:
    h = x
    for ax in range(order):
        h = torch.tensordot(h, g, dims=([ax + 2], [1]))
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


# ---------------------------------------------------------------------------
# Issue 1: Arbitrary-n (n > 8) 4->4 stride plan without n^4 <= 4096 cap
# ---------------------------------------------------------------------------


def test_4_to_4_no_n8_cap_and_zero_table_strides():
    layer9 = MatrixFreePlanarLinear(4, 4, 2, 2, dim_n=9, group="O(n)")
    assert layer9._fused_44_plan is not None
    # Verify stride buffer is tiny (24, 4) and no giant (24, 9^4) gather table was allocated
    p2 = layer9._fused_44_plan[2]
    assert p2[0] == "full_perm_gather_4"
    sf_name, si_name, g_name = p2[5], p2[6], p2[7]
    assert getattr(layer9, sf_name).shape == (24, 4)
    assert getattr(layer9, si_name).shape == (24, 4)
    assert g_name is None

    # Exact O(9) reflection equivariance + autograd on n=9 (n^4 = 6561 > 4096)
    torch.manual_seed(11)
    layer9_d = layer9.double()
    Q = _random_orthogonal(9, det_sign=-1, seed=3)
    x = torch.randn(1, 2, 9, 9, 9, 9, dtype=torch.float64, requires_grad=True)
    y = layer9_d(x)
    y_rot = layer9_d(_apply_group_action(x.detach(), Q, 4))
    y_exp = _apply_group_action(y.detach(), Q, 4)
    assert torch.allclose(y_rot, y_exp, atol=1e-9, rtol=1e-9)

    y.pow(2).sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert layer9_d.weight.grad is not None and torch.isfinite(layer9_d.weight.grad).all()


@pytest.mark.parametrize("dim_n", [3, 4])
def test_4_to_4_cse_vs_naive_exact_parity(dim_n: int):
    torch.manual_seed(5)
    l_cse = MatrixFreePlanarLinear(4, 4, 2, 3, dim_n=dim_n, group="O(n)", use_bottleneck_cse=True).double()
    l_ref = MatrixFreePlanarLinear(4, 4, 2, 3, dim_n=dim_n, group="O(n)", use_bottleneck_cse=False).double()
    with torch.no_grad():
        l_ref.weight.copy_(l_cse.weight)

    x1 = torch.randn(2, 2, dim_n, dim_n, dim_n, dim_n, dtype=torch.float64, requires_grad=True)
    x2 = x1.detach().clone().requires_grad_(True)
    y1 = l_cse(x1)
    y2 = l_ref(x2)
    assert torch.allclose(y1, y2, atol=1e-11, rtol=1e-11)

    g = torch.randn_like(y1)
    (y1 * g).sum().backward()
    (y2 * g).sum().backward()
    assert torch.allclose(x1.grad, x2.grad, atol=1e-11, rtol=1e-11)
    assert torch.allclose(l_cse.weight.grad, l_ref.weight.grad, atol=1e-11, rtol=1e-11)


# ---------------------------------------------------------------------------
# Issue 2: Rank-batched CSE & fused 4->2 / 2->4 plans
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "group,in_o,out_o,dim_n",
    [
        ("O(n)", 4, 2, 3),
        ("O(n)", 4, 2, 4),
        ("O(n)", 2, 4, 3),
        ("O(n)", 3, 3, 3),
        ("O(n)", 4, 0, 3),
        ("O(n)", 0, 4, 3),
        ("Sp(n)", 4, 2, 4),
        ("Sp(n)", 2, 2, 4),
    ],
)
def test_rank_batched_cse_auto_enabled_and_exact_parity(group, in_o, out_o, dim_n):
    torch.manual_seed(17)
    l_cse = MatrixFreePlanarLinear(in_o, out_o, 2, 3, dim_n=dim_n, group=group).double()
    l_ref = MatrixFreePlanarLinear(in_o, out_o, 2, 3, dim_n=dim_n, group=group, use_bottleneck_cse=False).double()
    assert len(l_cse._rank_plans) > 0
    if group == "O(n)" and (in_o, out_o) == (4, 2):
        assert l_cse._fused_42_plan is not None
    if group == "O(n)" and (in_o, out_o) == (2, 4):
        assert l_cse._fused_24_plan is not None

    with torch.no_grad():
        l_ref.weight.copy_(l_cse.weight)

    x1 = torch.randn((3, 2) + (dim_n,) * in_o, dtype=torch.float64, requires_grad=True)
    x2 = x1.detach().clone().requires_grad_(True)
    y1 = l_cse(x1)
    y2 = l_ref(x2)
    assert torch.allclose(y1, y2, atol=1e-11, rtol=1e-11)

    g = torch.randn_like(y1)
    (y1 * g).sum().backward()
    (y2 * g).sum().backward()
    assert torch.allclose(x1.grad, x2.grad, atol=1e-11, rtol=1e-11)
    assert torch.allclose(l_cse.weight.grad, l_ref.weight.grad, atol=1e-11, rtol=1e-11)


# ---------------------------------------------------------------------------
# Issue 3: Factorized Hodge Star SO(n) Levi-Civita for arbitrary n (n >= 8)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dim_n,f_b,f_t", [(4, 4, 0), (4, 3, 1), (4, 2, 2), (4, 1, 3), (4, 0, 4), (5, 3, 2), (5, 2, 3)])
def test_hodge_levi_civita_matches_explicit_epsilon(dim_n: int, f_b: int, f_t: int):
    torch.manual_seed(23)
    x = torch.randn((2, 2) + (dim_n,) * f_b, dtype=torch.float64)
    y = _apply_levi_civita_sparse(x, dim_n=dim_n, f_b=f_b, f_t=f_t)

    # Brute-force reference via explicit dense Levi-Civita tensor
    eps = torch.zeros((dim_n,) * dim_n, dtype=torch.float64)
    for perm in permutations(range(dim_n)):
        inv = sum(1 for i in range(dim_n) for j in range(i + 1, dim_n) if perm[i] > perm[j])
        eps[perm] = -1.0 if (inv % 2) else 1.0

    if f_b == 0:
        y_ref = x.reshape(*x.shape, *((1,) * f_t)) * eps
    else:
        b_axes = list(range(2, 2 + f_b))
        e_axes = list(range(f_t, dim_n))
        y_ref = torch.tensordot(x, eps, dims=(b_axes, e_axes))
    assert torch.allclose(y, y_ref, atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize("dim_n,in_o,out_o", [(8, 4, 4), (8, 5, 3), (8, 3, 5), (9, 5, 4)])
def test_son_high_n_above_7_equivariance_and_chirality(dim_n: int, in_o: int, out_o: int):
    """SO(n) for n >= 8 previously raised ValueError; verify exact rotation equivariance and chirality."""
    torch.manual_seed(31)
    layer = MatrixFreePlanarLinear(in_o, out_o, 1, 1, dim_n=dim_n, group="SO(n)").double()
    # Verify at least one Levi-Civita free-vertex diagram is present
    assert any(fac.planar.free_bottom_count + fac.planar.free_top_count == dim_n for fac in layer.basis)

    R = _random_orthogonal(dim_n, det_sign=+1, seed=41)
    x = torch.randn((1, 1) + (dim_n,) * in_o, dtype=torch.float64, requires_grad=True)
    y = layer(x)
    y_rot = layer(_apply_group_action(x.detach(), R, in_o))
    y_exp = _apply_group_action(y.detach(), R, out_o)
    assert torch.allclose(y_rot, y_exp, atol=1e-9, rtol=1e-9)

    # For odd dim_n=9 (5->4), basis is purely Levi-Civita so reflection MUST flip sign!
    if dim_n == 9 and (in_o, out_o) == (5, 4):
        Q_ref = _random_orthogonal(dim_n, det_sign=-1, seed=43)
        y_ref = layer(_apply_group_action(x.detach(), Q_ref, in_o))
        y_ref_exp = _apply_group_action(y.detach(), Q_ref, out_o)
        assert torch.allclose(y_ref, -y_ref_exp, atol=1e-9, rtol=1e-9)

    # Verify autograd flows cleanly through Factorized Hodge Star
    y.pow(2).sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert layer.weight.grad is not None and torch.isfinite(layer.weight.grad).all()


def test_hodge_levi_civita_gradcheck():
    x = torch.randn(1, 1, 4, 4, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda t: _apply_levi_civita_sparse(t, 4, 2, 2), (x,))
    x5 = torch.randn(1, 1, 5, 5, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda t: _apply_levi_civita_sparse(t, 5, 2, 3), (x5,))


# ---------------------------------------------------------------------------
# Issue 4: Compact symmetric activations (packed codecs & PackedSymmetricPlanarLinear)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dim_n", [2, 3, 4, 6])
@pytest.mark.parametrize("subspace", ["sym2", "stf2", "voigt", "stf4"])
def test_packed_orthonormal_basis_and_isometry(subspace: str, dim_n: int):
    torch.manual_seed(53)
    Q = symmetric_orthonormal_basis(subspace, dim_n, dtype=torch.float64)
    D = packed_dim(subspace, dim_n)
    assert Q.shape[0] == D
    # Exact orthonormality Q Q^T = I_D
    assert torch.allclose(Q @ Q.t(), torch.eye(D, dtype=torch.float64), atol=1e-13)

    proj_fn = {
        "sym2": symmetrize_rank2,
        "stf2": project_stf_rank2,
        "voigt": symmetrize_voigt,
        "stf4": project_stf_rank4,
    }[subspace]
    order = 2 if subspace in ("sym2", "stf2") else 4
    x = torch.randn((3, 2) + (dim_n,) * order, dtype=torch.float64)
    x_proj = proj_fn(x)
    v = pack_symmetric(x, subspace)
    assert v.shape == (3, 2, D)
    # Exact round-trip unpack(pack(x)) == P(x)
    assert torch.allclose(unpack_symmetric(v, subspace, dim_n), x_proj, atol=1e-12)
    # Exact Frobenius isometry ||v||_2 == ||P(x)||_F
    assert torch.allclose(v.norm(dim=-1), x_proj.reshape(3, 2, -1).norm(dim=-1), atol=1e-12)


def test_packed_dimensions_high_n():
    assert packed_dim("sym2", 3) == 6
    assert packed_dim("stf2", 3) == 5
    assert packed_dim("voigt", 3) == 21
    assert packed_dim("stf4", 3) == 9
    assert packed_dim("voigt", 8) == 666
    assert packed_dim("stf4", 8) == 294


@pytest.mark.parametrize("dim_n", [3, 4])
def test_packed_voigt_psd_square_matches_ambient_and_born_stable(dim_n: int):
    torch.manual_seed(61)
    M = torch.randn(4, 2, dim_n, dim_n, dim_n, dim_n, dtype=torch.float64)
    v = pack_symmetric(M, "voigt")

    c_amb = voigt_psd_square(M, eps=1e-3)
    c_pack = packed_voigt_psd_square(v, dim_n=dim_n, eps=1e-3)
    assert torch.allclose(unpack_symmetric(c_pack, "voigt", dim_n), c_amb, atol=1e-12)

    # Born stability: eigenvalues of symmetric Mandel matrix >= 1e-3 > 0
    C_mandel = packed_voigt_to_mandel(c_pack, dim_n)
    assert torch.allclose(mandel_to_packed_voigt(C_mandel, dim_n), c_pack, atol=1e-13)
    eigs = torch.linalg.eigvalsh(C_mandel)
    assert float(eigs.min().item()) >= 1e-3 - 1e-12

    # Exact autograd gradcheck
    v_small = torch.randn(2, packed_dim("voigt", dim_n), dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda t: packed_voigt_psd_square(t, dim_n=dim_n, eps=1e-2), (v_small,))


def test_packed_linear_schur_dimensions():
    assert PackedSymmetricPlanarLinear("sym2", "sym2", 4, 4, dim_n=3).num_basis == 2
    l_stf2 = PackedSymmetricPlanarLinear("stf2", "stf2", 4, 4, dim_n=3)
    assert l_stf2.num_basis == 1 and l_stf2._is_scalar_id
    l_stf4 = PackedSymmetricPlanarLinear("stf4", "stf4", 4, 4, dim_n=3)
    assert l_stf4.num_basis == 1 and l_stf4._is_scalar_id
    assert PackedSymmetricPlanarLinear("voigt", "voigt", 4, 4, dim_n=3).num_basis == 9
    assert PackedSymmetricPlanarLinear("sym2", "voigt", 4, 4, dim_n=3).num_basis == 4
    assert PackedSymmetricPlanarLinear("stf2", "voigt", 4, 4, dim_n=3).num_basis == 2
    assert PackedSymmetricPlanarLinear("stf4", "voigt", 4, 4, dim_n=3).num_basis == 1
    assert PackedSymmetricPlanarLinear("stf4", "stf2", 4, 4, dim_n=3).num_basis == 0


@pytest.mark.parametrize("dim_n", [3, 4])
@pytest.mark.parametrize(
    "in_sub,out_sub",
    [
        ("voigt", "voigt"),
        ("voigt", "sym2"),
        ("voigt", "scalar"),
        ("sym2", "voigt"),
        ("sym2", "sym2"),
        ("stf2", "stf2"),
        ("stf4", "stf4"),
        ("stf4", "voigt"),
    ],
)
def test_packed_linear_exact_on_equivariance_and_autograd(in_sub: str, out_sub: str, dim_n: int):
    torch.manual_seed(71)
    layer = PackedSymmetricPlanarLinear(
        in_sub, out_sub, in_channels=3, out_channels=4, dim_n=dim_n, group="O(n)",
        bias=(out_sub == "scalar"),
    ).double()
    Q = _random_orthogonal(dim_n, det_sign=-1, seed=79)

    in_o = layer.in_order
    out_o = layer.out_order
    x_amb = torch.randn((3, 3) + (dim_n,) * in_o, dtype=torch.float64)
    x_pack = pack_symmetric(x_amb, in_sub).requires_grad_(True)
    x_rot_pack = pack_symmetric(_apply_group_action(x_amb, Q, in_o), in_sub)

    y_pack = layer(x_pack)
    y_rot_pack = layer(x_rot_pack)

    y_amb = unpack_symmetric(y_pack.detach(), out_sub, dim_n)
    y_rot_amb = unpack_symmetric(y_rot_pack.detach(), out_sub, dim_n)
    y_exp_amb = _apply_group_action(y_amb, Q, out_o)
    assert torch.allclose(y_rot_amb, y_exp_amb, atol=1e-10, rtol=1e-10)

    # Autograd flows cleanly in packed space
    y_pack.pow(2).sum().backward()
    assert x_pack.grad is not None and torch.isfinite(x_pack.grad).all()
    if layer.num_basis > 0:
        assert layer.weight.grad is not None and torch.isfinite(layer.weight.grad).all()


def test_packed_linear_custom_op_gradcheck():
    torch.manual_seed(83)
    for in_sub, out_sub in [("sym2", "sym2"), ("sym2", "voigt"), ("voigt", "sym2")]:
        layer = PackedSymmetricPlanarLinear(in_sub, out_sub, 2, 3, dim_n=3, group="O(n)").double()
        x = torch.randn(2, 2, layer.in_dim, dtype=torch.float64, requires_grad=True)
        assert torch.autograd.gradcheck(lambda inp, w: _call_with_weight(layer, inp, w), (x, layer.weight))


def _call_with_weight(layer: PackedSymmetricPlanarLinear, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    from planar_eq.core.packed import _packed_sym_linear_op
    return _packed_sym_linear_op(x, w, layer._ops_T)


# ---------------------------------------------------------------------------
# 5. S_n Rank-Batched Double-CSE (sn_plan.py): exact coverage, parity, gradcheck
# ---------------------------------------------------------------------------


def _apply_perm_tensor(x: torch.Tensor, perm: torch.Tensor, order: int) -> torch.Tensor:
    """Apply node permutation `perm` simultaneously to all trailing `order` spatial axes."""
    h = x
    for ax in range(2, 2 + order):
        h = h.index_select(ax, perm)
    return h


@pytest.mark.parametrize(
    "k,l,n,prune,expected_by_rank",
    [
        (2, 2, 5, False, {0: 4, 1: 9, 2: 2}),
        (3, 3, 6, False, {0: 25, 1: 100, 2: 72, 3: 6}),
        (3, 2, 5, False, None),
        (2, 3, 5, False, None),
        (3, 1, 5, False, None),
        (3, 0, 5, False, None),
        (3, 3, 4, True, None),  # finite-n syzygy pruning (n=4 < k+l=6)
    ],
)
def test_sn_rank_batched_exact_coverage(k, l, n, prune, expected_by_rank):
    """Verify every S_n set-partition diagram contributes exactly once to its rank group."""
    from planar_eq.core.sn_plan import audit_sn_plan_coverage

    torch.manual_seed(91)
    layer = MatrixFreePlanarLinear(
        k, l, 4, 3, dim_n=n, group="S_n", prune_syzygies=prune, use_bottleneck_cse=True
    )
    assert len(layer._sn_plans) > 0
    audit = audit_sn_plan_coverage(layer, layer._sn_plans, layer.num_basis)
    assert audit["exact_once"] is True, f"Coverage audit failed: {audit}"
    assert audit["total_assigned"] == layer.num_basis
    assert audit["missing"] == []
    assert audit["duplicates"] == []
    if expected_by_rank is not None:
        assert audit["by_rank"] == expected_by_rank


@pytest.mark.parametrize(
    "k,l,n,prune,bias",
    [
        (2, 2, 5, False, True),
        (3, 3, 5, False, True),
        (3, 2, 4, False, False),
        (2, 3, 4, False, False),
        (3, 1, 5, False, True),
        (3, 0, 5, False, True),
        (3, 3, 4, True, True),
    ],
)
def test_sn_rank_batched_fwd_bwd_parity(k, l, n, prune, bias):
    """Verify exact forward, grad_x, and grad_W parity against naive reference oracle."""
    torch.manual_seed(92)
    ref = MatrixFreePlanarLinear(
        k, l, 3, 4, dim_n=n, group="S_n", prune_syzygies=prune, bias=bias, use_bottleneck_cse=False
    ).double()
    opt = MatrixFreePlanarLinear(
        k, l, 3, 4, dim_n=n, group="S_n", prune_syzygies=prune, bias=bias, use_bottleneck_cse=True
    ).double()
    assert len(ref._sn_plans) == 0 and len(opt._sn_plans) > 0
    assert ref.basis == opt.basis
    with torch.no_grad():
        opt.weight.copy_(ref.weight)
        if bias:
            opt.bias.copy_(ref.bias)

    x_base = torch.randn(2, 3, *([n] * k), dtype=torch.float64)
    g_out = torch.randn(2, 4, *([n] * l), dtype=torch.float64)

    x_ref = x_base.clone().requires_grad_(True)
    x_opt = x_base.clone().requires_grad_(True)
    y_ref = ref(x_ref)
    y_opt = opt(x_opt)
    (y_ref * g_out).sum().backward()
    (y_opt * g_out).sum().backward()

    assert (y_opt - y_ref).abs().max().item() < 1e-11
    assert (x_opt.grad - x_ref.grad).abs().max().item() < 1e-11
    assert (opt.weight.grad - ref.weight.grad).abs().max().item() < 1e-11
    if bias:
        assert (opt.bias.grad - ref.bias.grad).abs().max().item() < 1e-11


@pytest.mark.parametrize(
    "k,l,n,prune",
    [
        (3, 3, 6, False),
        (3, 3, 4, True),
        (3, 2, 5, False),
        (3, 1, 5, False),
        (3, 0, 5, False),
    ],
)
def test_sn_rank_batched_equivariance(k, l, n, prune):
    """Verify exact S_n permutation equivariance across random permutations and finite-n."""
    torch.manual_seed(93)
    layer = MatrixFreePlanarLinear(
        k, l, 4, 3, dim_n=n, group="S_n", prune_syzygies=prune, bias=True, use_bottleneck_cse=True
    ).double()
    x = torch.randn(2, 4, *([n] * k), dtype=torch.float64)
    y = layer(x)

    for _ in range(5):
        perm = torch.randperm(n)
        x_p = _apply_perm_tensor(x, perm, k)
        y_p_expected = _apply_perm_tensor(y, perm, l)
        y_p_actual = layer(x_p)
        assert (y_p_actual - y_p_expected).abs().max().item() < 1e-11


def test_sn_rank_batched_gradcheck():
    """Verify exact analytical gradients via torch.autograd.gradcheck in float64."""
    torch.manual_seed(94)
    for k, l, n in [(2, 2, 3), (3, 3, 3)]:
        layer = MatrixFreePlanarLinear(
            k, l, 2, 2, dim_n=n, group="S_n", use_bottleneck_cse=True
        ).double()
        x = torch.randn(1, 2, *([n] * k), dtype=torch.float64, requires_grad=True)
        assert torch.autograd.gradcheck(layer, (x,), fast_mode=True)


def test_sn_rank_batched_compile_fullgraph():
    """Verify S_n 3->3 rank-batched path compiles cleanly with torch.compile(fullgraph=True)."""
    torch.manual_seed(95)
    layer = MatrixFreePlanarLinear(3, 3, 4, 4, dim_n=5, group="S_n", bias=True)
    x = torch.randn(2, 4, 5, 5, 5, requires_grad=True)
    y_eager = layer(x).detach()
    compiled = torch.compile(layer, fullgraph=True, backend="eager")
    y_comp = compiled(x)
    y_comp.sum().backward()
    assert (y_comp.detach() - y_eager).abs().max().item() < 1e-5
    assert x.grad is not None and torch.isfinite(x.grad).all()

