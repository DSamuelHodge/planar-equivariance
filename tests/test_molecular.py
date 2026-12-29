"""Tests for O(3)-equivariant molecular polarizability and materials elasticity MPNNs."""

import torch

from planar_eq.domains.molecular import (
    CartesianACEElasticityMPNN,
    CartesianACEPolarizabilityNet,
    CartesianElasticityMPNN,
    CartesianPolarizabilityNet,
    PlanarMACEPotential,
)


def _random_o3_reflection(seed: int = 0) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    Q, _ = torch.linalg.qr(torch.randn(3, 3, generator=gen, dtype=torch.float64))
    if torch.det(Q) > 0:
        Q[:, 0] *= -1
    return Q


def test_cartesian_polarizability_o3_equivariance_and_permutation_invariance():
    torch.manual_seed(0)
    model = CartesianPolarizabilityNet(num_species=4, tensor_channels=3).double()
    pos = torch.randn(4, 7, 3, dtype=torch.float64) * 1.5
    species = torch.randint(0, 4, (4, 7))
    Q = _random_o3_reflection(seed=11)

    with torch.no_grad():
        alpha, beta = model(pos, species)
        # O(3) reflection equivariance (det = -1)
        pos_rot = torch.einsum("ij,bnj->bni", Q, pos)
        alpha_r, beta_r = model(pos_rot, species)

        alpha_expected = torch.einsum("ia,jb,nab->nij", Q, Q, alpha)
        beta_expected = torch.einsum("ia,jb,kc,nabc->nijk", Q, Q, Q, beta)
        assert torch.allclose(alpha_r, alpha_expected, atol=1e-11)
        assert torch.allclose(beta_r, beta_expected, atol=1e-11)

        # Symmetry checks
        assert torch.allclose(alpha, alpha.transpose(-2, -1), atol=1e-12)
        assert torch.allclose(beta, beta.permute(0, 2, 1, 3), atol=1e-12)
        assert torch.allclose(beta, beta.permute(0, 1, 3, 2), atol=1e-12)

        # Atom permutation invariance
        perm = torch.randperm(7)
        alpha_p, beta_p = model(pos[:, perm], species[:, perm])
        assert torch.allclose(alpha_p, alpha, atol=1e-11)
        assert torch.allclose(beta_p, beta, atol=1e-11)


def test_cartesian_elasticity_mpnn_o3_equivariance_and_voigt_symmetry():
    torch.manual_seed(1)
    model = CartesianElasticityMPNN(num_species=3, tensor_channels=2).double()

    # Verify symmetry-restricted Brauer-quotient basis counts (zero collinearity)
    assert model.mp1_node_t2.num_basis == 1
    assert model.mp2_node_t2.num_basis == 1
    assert model.readout_stiff_2.num_basis == 2
    assert model.readout_stiff_4_bond.num_basis == 1
    assert model.readout_stiff_4_mb.num_basis == 11

    pos = torch.randn(3, 8, 3, dtype=torch.float64) * 1.6
    species = torch.randint(0, 3, (3, 8))
    Q = _random_o3_reflection(seed=22)

    with torch.no_grad():
        stress, stiff = model(pos, species)
        pos_rot = torch.einsum("ij,bnj->bni", Q, pos)
        stress_r, stiff_r = model(pos_rot, species)

        stress_exp = torch.einsum("ia,jb,nab->nij", Q, Q, stress)
        stiff_exp = torch.einsum("ia,jb,kc,ld,nabcd->nijkl", Q, Q, Q, Q, stiff)
        assert torch.allclose(stress_r, stress_exp, atol=1e-11)
        assert torch.allclose(stiff_r, stiff_exp, atol=1e-11)

        # Voigt minor & major symmetries
        assert torch.allclose(stiff, stiff.permute(0, 2, 1, 3, 4), atol=1e-12)
        assert torch.allclose(stiff, stiff.permute(0, 1, 2, 4, 3), atol=1e-12)
        assert torch.allclose(stiff, stiff.permute(0, 3, 4, 1, 2), atol=1e-12)


def test_molecular_models_autograd():
    torch.manual_seed(2)
    pos = (torch.randn(2, 6, 3) * 1.5).requires_grad_(True)
    species = torch.randint(0, 3, (2, 6))

    m1 = CartesianPolarizabilityNet(num_species=3, tensor_channels=2)
    a, b = m1(pos, species)
    (a.pow(2).mean() + b.pow(2).mean()).backward()
    assert pos.grad is not None and torch.isfinite(pos.grad).all()

    pos2 = (torch.randn(2, 6, 3) * 1.5).requires_grad_(True)
    m2 = CartesianElasticityMPNN(num_species=3, tensor_channels=2)
    s, c = m2(pos2, species)
    (s.pow(2).mean() + c.pow(2).mean()).backward()
    assert pos2.grad is not None and torch.isfinite(pos2.grad).all()


def test_cartesian_elasticity_periodic_volume_o3_and_supercell_invariance():
    """Verify O(3) equivariance and exact supercell (2N, 2V) intensive invariance of 1/V pooling."""
    torch.manual_seed(3)
    model = CartesianElasticityMPNN(num_species=4, tensor_channels=2).double()

    B, N, K = 2, 4, 6
    species = torch.randint(0, 4, (B, N))
    atom_mask = torch.ones((B, N), dtype=torch.float64)
    rel_pos = torch.randn(B, N, K, 3, dtype=torch.float64) * 1.8
    nbr_idx = torch.randint(0, N, (B, N, K))
    edge_mask = torch.ones((B, N, K), dtype=torch.float64)
    cell_vol = torch.tensor([72.5, 115.0], dtype=torch.float64)
    Q = _random_o3_reflection(seed=33)

    with torch.no_grad():
        s, c = model.forward_periodic(species, atom_mask, rel_pos, nbr_idx, edge_mask, cell_volume=cell_vol)

        # 1. O(3) reflection equivariance (|det(Q * L)| == |det(L)| == cell_vol)
        rel_rot = torch.einsum("ij,bnkj->bnki", Q, rel_pos)
        s_r, c_r = model.forward_periodic(species, atom_mask, rel_rot, nbr_idx, edge_mask, cell_volume=cell_vol)
        assert torch.allclose(s_r, torch.einsum("ia,jb,nab->nij", Q, Q, s), atol=1e-11)
        assert torch.allclose(c_r, torch.einsum("ia,jb,kc,ld,nabcd->nijkl", Q, Q, Q, Q, c), atol=1e-11)

        # 2. Exact supercell intensive invariance: 2x atoms + 2x volume => identical stress & C_ijkl
        sp_2 = torch.cat([species, species], dim=1)
        am_2 = torch.cat([atom_mask, atom_mask], dim=1)
        rp_2 = torch.cat([rel_pos, rel_pos], dim=1)
        ni_2 = torch.cat([nbr_idx, nbr_idx + N], dim=1)
        em_2 = torch.cat([edge_mask, edge_mask], dim=1)
        s_2, c_2 = model.forward_periodic(sp_2, am_2, rp_2, ni_2, em_2, cell_volume=2.0 * cell_vol)
        assert torch.allclose(s_2, s, atol=1e-12)
        assert torch.allclose(c_2, c, atol=1e-12)


def test_cartesian_ace_polarizability_o3_and_permutation():
    torch.manual_seed(4)
    model = CartesianACEPolarizabilityNet(num_species=4, tensor_channels=3).double()
    pos = torch.randn(3, 6, 3, dtype=torch.float64) * 1.5
    species = torch.randint(0, 4, (3, 6))
    Q = _random_o3_reflection(seed=44)

    with torch.no_grad():
        alpha = model(pos, species)
        pos_rot = torch.einsum("ij,bnj->bni", Q, pos)
        alpha_r = model(pos_rot, species)
        assert torch.allclose(alpha_r, torch.einsum("ia,jb,nab->nij", Q, Q, alpha), atol=1e-11)
        assert torch.allclose(alpha, alpha.transpose(-2, -1), atol=1e-12)

        perm = torch.randperm(6)
        assert torch.allclose(model(pos[:, perm], species[:, perm]), alpha, atol=1e-11)


def test_cartesian_ace_elasticity_o3_voigt_and_supercell():
    torch.manual_seed(5)
    model = CartesianACEElasticityMPNN(num_species=4, tensor_channels=2).double()
    B, N, K = 2, 4, 6
    species = torch.randint(0, 4, (B, N))
    atom_mask = torch.ones((B, N), dtype=torch.float64)
    rel_pos = torch.randn(B, N, K, 3, dtype=torch.float64) * 1.8
    nbr_idx = torch.randint(0, N, (B, N, K))
    edge_mask = torch.ones((B, N, K), dtype=torch.float64)
    cell_vol = torch.tensor([80.0, 120.0], dtype=torch.float64)
    Q = _random_o3_reflection(seed=55)

    with torch.no_grad():
        s, c = model.forward_periodic(species, atom_mask, rel_pos, nbr_idx, edge_mask, cell_volume=cell_vol)
        rel_rot = torch.einsum("ij,bnkj->bnki", Q, rel_pos)
        s_r, c_r = model.forward_periodic(species, atom_mask, rel_rot, nbr_idx, edge_mask, cell_volume=cell_vol)
        assert torch.allclose(s_r, torch.einsum("ia,jb,nab->nij", Q, Q, s), atol=1e-11)
        assert torch.allclose(c_r, torch.einsum("ia,jb,kc,ld,nabcd->nijkl", Q, Q, Q, Q, c), atol=1e-11)
        assert torch.allclose(c, c.permute(0, 3, 4, 1, 2), atol=1e-12)

        sp_2 = torch.cat([species, species], dim=1)
        am_2 = torch.cat([atom_mask, atom_mask], dim=1)
        rp_2 = torch.cat([rel_pos, rel_pos], dim=1)
        ni_2 = torch.cat([nbr_idx, nbr_idx + N], dim=1)
        em_2 = torch.cat([edge_mask, edge_mask], dim=1)
        s_2, c_2 = model.forward_periodic(sp_2, am_2, rp_2, ni_2, em_2, cell_volume=2.0 * cell_vol)
        assert torch.allclose(s_2, s, atol=1e-12)
        assert torch.allclose(c_2, c, atol=1e-12)


def test_planar_mace_potential_conservation_equivariance_and_double_backprop():
    torch.manual_seed(6)
    model = PlanarMACEPotential(num_species=3, emb_dim=12, tensor_channels=4, hidden=24).double()
    pos = (torch.randn(3, 7, 3, dtype=torch.float64) * 1.4).requires_grad_(True)
    species = torch.randint(0, 3, (3, 7))
    Q = _random_o3_reflection(seed=66)

    # 1. Exact O(3) reflection invariance of E and equivariance of F = -dE/dr
    model.eval()
    e, f = model(pos, species, create_graph=False)
    pos_rot = torch.einsum("ij,bnj->bni", Q, pos.detach()).requires_grad_(True)
    e_r, f_r = model(pos_rot, species, create_graph=False)
    assert torch.allclose(e_r, e, atol=1e-11)
    assert torch.allclose(f_r, torch.einsum("ij,bnj->bni", Q, f), atol=1e-11)

    # 2. Exact translational momentum conservation: sum_i F_i == 0
    assert torch.allclose(f.sum(dim=1), torch.zeros(3, 3, dtype=torch.float64), atol=1e-11)

    # 3. Finite double-backprop gradients through force loss (train mode)
    model.train()
    pos_tr = (torch.randn(2, 6, 3, dtype=torch.float64) * 1.4).requires_grad_(True)
    sp_tr = torch.randint(0, 3, (2, 6))
    e_tr, f_tr = model(pos_tr, sp_tr, create_graph=True)
    loss = e_tr.pow(2).mean() + 10.0 * f_tr.pow(2).mean()
    loss.backward()
    for p in model.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all()


def test_bessel_radial_basis_equivariance_and_double_backprop():
    torch.manual_seed(7)
    model = PlanarMACEPotential(
        num_species=3, emb_dim=12, tensor_channels=3, hidden=24, radial_basis="bessel"
    ).double()
    Q = _random_o3_reflection(seed=77)
    pos = (torch.randn(2, 6, 3, dtype=torch.float64) * 1.4).requires_grad_(True)
    sp = torch.randint(0, 3, (2, 6))

    model.eval()
    e, f = model(pos, sp, create_graph=False)
    pos_r = torch.einsum("ij,bnj->bni", Q, pos.detach()).requires_grad_(True)
    e_r, f_r = model(pos_r, sp, create_graph=False)
    assert torch.allclose(e_r, e, atol=1e-11)
    assert torch.allclose(f_r, torch.einsum("ij,bnj->bni", Q, f), atol=1e-11)
    assert torch.allclose(f.sum(dim=1), torch.zeros(2, 3, dtype=torch.float64), atol=1e-11)

    model.train()
    e_t, f_t = model(pos, sp, create_graph=True)
    (e_t.pow(2).mean() + f_t.pow(2).mean()).backward()
    for p in model.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all()
