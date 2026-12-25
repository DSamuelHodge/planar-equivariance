"""Tests for diagrammatic basis generation, canonicalization, and syzygy pruning."""

import pytest
import torch

from planar_eq import generate_basis, prune_dependent_basis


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
