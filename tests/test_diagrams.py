"""Tests for diagrammatic basis generation, canonicalization, and syzygy pruning."""

from itertools import permutations

import pytest
import torch

from planar_eq import (
    MatrixFreePlanarLinear,
    decompose_stf_rank2,
    decompose_stf_rank4,
    generate_basis,
    project_stf_rank2,
    project_stf_rank4,
    prune_dependent_basis,
    symmetrize_minor_rank4,
    symmetrize_rank2,
    symmetrize_total_rank4,
    symmetrize_voigt,
    unit_vector_stf2,
    unit_vector_stf4,
)


def test_brauer_basis_counts():
    assert len(generate_basis(2, 0, group="O(n)")) == 1
    assert len(generate_basis(2, 2, group="O(n)")) == 3
    assert len(generate_basis(4, 0, group="O(n)")) == 3
    assert len(generate_basis(4, 2, group="O(n)")) == 15
    assert len(generate_basis(3, 1, group="O(n)")) == 3


def test_brauer_odd_sum_raises():
    with pytest.raises(ValueError, match="even"):
        generate_basis(2, 1, group="O(n)")


def test_son_basis_includes_levi_civita():
    # For SO(3): 2 -> 1 has no Brauer diagrams, only C(3, 3)=1 Levi-Civita diagram
    b_2_1 = generate_basis(2, 1, group="SO(n)", dim_n=3)
    assert len(b_2_1) == 1
    assert b_2_1[0].planar.free_bottom_count == 2
    assert b_2_1[0].planar.free_top_count == 1

    # For SO(3): 3 -> 0 has 1 Levi-Civita diagram (determinant / scalar triple product)
    b_3_0 = generate_basis(3, 0, group="SO(n)", dim_n=3)
    assert len(b_3_0) == 1
    assert b_3_0[0].planar.free_bottom_count == 3
    assert b_3_0[0].planar.free_top_count == 0

    # For SO(3): 2 -> 2 has 3 Brauer diagrams (since 2+2-3=1 is odd, no H_alpha)
    b_2_2 = generate_basis(2, 2, group="SO(n)", dim_n=3)
    assert len(b_2_2) == 3


def test_sn_bell_number_counts():
    # Bell numbers: B_2=2, B_3=5, B_4=15
    assert len(generate_basis(1, 1, group="S_n")) == 2
    assert len(generate_basis(2, 1, group="S_n")) == 5
    assert len(generate_basis(2, 2, group="S_n")) == 15


def test_spn_odd_dim_raises():
    with pytest.raises(ValueError, match="even"):
        generate_basis(2, 2, group="Sp(n)", dim_n=3)


def test_syzygy_pruning_finite_n():
    # For O(2), order 4 -> 2 has 15 Brauer diagrams, but finite-n relations (syzygies)
    # make the spanning set strictly smaller than 15!
    full = generate_basis(4, 2, group="O(n)", dim_n=2)
    assert len(full) == 15
    pruned = prune_dependent_basis(full, in_order=4, out_order=2, dim_n=2, group="O(n)")
    assert 0 < len(pruned) < len(full)

    # For O(3), order 2 -> 2 all 3 diagrams (I, T, tr*I) are independent
    full_22 = generate_basis(2, 2, group="O(n)", dim_n=3)
    pruned_22 = prune_dependent_basis(full_22, in_order=2, out_order=2, dim_n=3, group="O(n)")
    assert len(pruned_22) == 3


def test_symmetry_restricted_brauer_quotient_dimensions():
    """Verify exact Schur's lemma dimensions for O(3) symmetry-restricted Brauer quotients."""
    # Sym^2 -> Sym^2: (0 + 2) -> (0 + 2) => 1*1 + 1*1 = 2
    l_22 = MatrixFreePlanarLinear(
        2, 2, 1, 1, dim_n=3, group="O(n)",
        in_symmetrizer=symmetrize_rank2, out_symmetrizer=symmetrize_rank2,
    )
    assert l_22.num_basis == 2

    # STF^2 (2e) -> STF^2 (2e): 1*1 = 1
    l_stf2 = MatrixFreePlanarLinear(
        2, 2, 1, 1, dim_n=3, group="O(n)",
        in_symmetrizer=project_stf_rank2, out_symmetrizer=project_stf_rank2,
    )
    assert l_stf2.num_basis == 1

    # Sym^2 -> Voigt^4: (0 + 2) -> (2*0 + 2*2 + 4) => 1*2 + 1*2 = 4
    l_24 = MatrixFreePlanarLinear(
        2, 4, 1, 1, dim_n=3, group="O(n)",
        in_symmetrizer=symmetrize_rank2, out_symmetrizer=symmetrize_voigt,
    )
    assert l_24.num_basis == 4

    # STF^2 (2e) -> Voigt^4: 1*2 = 2
    l_24_stf = MatrixFreePlanarLinear(
        2, 4, 1, 1, dim_n=3, group="O(n)",
        in_symmetrizer=project_stf_rank2, out_symmetrizer=symmetrize_voigt,
    )
    assert l_24_stf.num_basis == 2

    # STF^4 (4e) -> Voigt^4: 1*1 = 1
    l_44_stf = MatrixFreePlanarLinear(
        4, 4, 1, 1, dim_n=3, group="O(n)",
        in_symmetrizer=project_stf_rank4, out_symmetrizer=symmetrize_voigt,
    )
    assert l_44_stf.num_basis == 1

    # TotalSym^4 -> Voigt^4: (0 + 2 + 4) -> (2*0 + 2*2 + 4) => 2 + 2 + 1 = 5
    l_44_tot = MatrixFreePlanarLinear(
        4, 4, 1, 1, dim_n=3, group="O(n)",
        in_symmetrizer=symmetrize_total_rank4, out_symmetrizer=symmetrize_voigt,
    )
    assert l_44_tot.num_basis == 5

    # Voigt^4 -> Voigt^4: (2*0 + 2*2 + 4) -> (2*0 + 2*2 + 4) => 4 + 4 + 1 = 9
    l_44_voigt = MatrixFreePlanarLinear(
        4, 4, 1, 1, dim_n=3, group="O(n)",
        in_symmetrizer=symmetrize_voigt, out_symmetrizer=symmetrize_voigt,
    )
    assert l_44_voigt.num_basis == 9

    # MinorSym^4 -> Voigt^4: (2*0 + 1 + 3*2 + 3 + 4) -> (2*0 + 2*2 + 4) => 4 + 6 + 1 = 11
    l_44_minor = MatrixFreePlanarLinear(
        4, 4, 1, 1, dim_n=3, group="O(n)",
        in_symmetrizer=symmetrize_minor_rank4, out_symmetrizer=symmetrize_voigt,
    )
    assert l_44_minor.num_basis == 11

    # Verify exact O(3) reflection equivariance and Voigt output symmetry on MinorSym^4 -> Voigt^4
    torch.manual_seed(42)
    layer = MatrixFreePlanarLinear(
        4, 4, 2, 2, dim_n=3, group="O(n)",
        in_symmetrizer=symmetrize_minor_rank4, out_symmetrizer=symmetrize_voigt,
    ).double()
    Q, _ = torch.linalg.qr(torch.randn(3, 3, dtype=torch.float64))
    if torch.det(Q) > 0:
        Q[:, 0] *= -1
    x = torch.randn(3, 2, 3, 3, 3, 3, dtype=torch.float64)
    x_rot = torch.einsum("ia,jb,kc,ld,nmabcd->nmijkl", Q, Q, Q, Q, x)
    with torch.no_grad():
        y = layer(x)
        y_rot = layer(x_rot)
        y_exp = torch.einsum("ia,jb,kc,ld,nmabcd->nmijkl", Q, Q, Q, Q, y)
        assert torch.allclose(y_rot, y_exp, atol=1e-11)
        assert torch.allclose(y, symmetrize_voigt(y), atol=1e-12)


@pytest.mark.parametrize("dim_n", [3, 4])
def test_cartesian_stf_brauer_idempotents_orthogonality_and_equivariance(dim_n: int):
    """Verify exact reconstruction, trace-freeness, pairwise orthogonality, and O(n) equivariance."""
    torch.manual_seed(7)

    # 1. Total rank-4 symmetrization matches explicit 24-permutation average
    t4 = torch.randn(2, dim_n, dim_n, dim_n, dim_n, dtype=torch.float64)
    explicit_sym = sum(t4.permute(0, *(p + 1 for p in perm)) for perm in permutations(range(4))) / 24.0
    assert torch.allclose(symmetrize_total_rank4(t4), explicit_sym, atol=1e-13)

    # 2. Rank-2 STF decomposition: T_sym = T_0 + T_2, tr(T_2) = 0, <T_0, T_2> = 0
    t2 = torch.randn(4, dim_n, dim_n, dtype=torch.float64)
    t0, t2_stf = decompose_stf_rank2(t2)
    assert torch.allclose(t0 + t2_stf, symmetrize_rank2(t2), atol=1e-13)
    assert torch.allclose(t2_stf.diagonal(dim1=-2, dim2=-1).sum(dim=-1), torch.zeros(4, dtype=torch.float64), atol=1e-13)
    assert torch.allclose((t0 * t2_stf).sum(dim=(-2, -1)), torch.zeros(4, dtype=torch.float64), atol=1e-13)

    # 3. Rank-4 STF decomposition: S = S_0 + S_2 + S_4, trace-free S_4, pairwise orthogonal
    s0, s2, s4 = decompose_stf_rank4(t4)
    assert torch.allclose(s0 + s2 + s4, explicit_sym, atol=1e-13)
    # Single trace of S_4 vanishes on any pair of indices
    tr_s4 = s4.diagonal(dim1=-2, dim2=-1).sum(dim=-1)
    assert torch.allclose(tr_s4, torch.zeros_like(tr_s4), atol=1e-13)
    # Pairwise Frobenius orthogonality
    assert torch.allclose((s0 * s2).sum(dim=(-4, -3, -2, -1)), torch.zeros(2, dtype=torch.float64), atol=1e-12)
    assert torch.allclose((s0 * s4).sum(dim=(-4, -3, -2, -1)), torch.zeros(2, dtype=torch.float64), atol=1e-12)
    assert torch.allclose((s2 * s4).sum(dim=(-4, -3, -2, -1)), torch.zeros(2, dtype=torch.float64), atol=1e-12)

    # 4. Closed-form unit_vector_stf2 / unit_vector_stf4 match general projectors
    u = torch.randn(5, dim_n, dtype=torch.float64)
    uu = torch.einsum("bi,bj->bij", u, u)
    uuuu = torch.einsum("bij,bkl->bijkl", uu, uu)
    assert torch.allclose(unit_vector_stf2(u), project_stf_rank2(uu), atol=1e-13)
    assert torch.allclose(unit_vector_stf4(u), project_stf_rank4(uuuu), atol=1e-13)

    # 5. Exact O(n) reflection equivariance of project_stf_rank4
    Q, _ = torch.linalg.qr(torch.randn(dim_n, dim_n, dtype=torch.float64))
    if torch.det(Q) > 0:
        Q[:, 0] *= -1
    t4_rot = torch.einsum("ia,jb,kc,ld,mabcd->mijkl", Q, Q, Q, Q, t4)
    s4_rot = project_stf_rank4(t4_rot)
    s4_exp = torch.einsum("ia,jb,kc,ld,mabcd->mijkl", Q, Q, Q, Q, s4)
    assert torch.allclose(s4_rot, s4_exp, atol=1e-12)
