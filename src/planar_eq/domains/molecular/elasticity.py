"""O(3)-equivariant stress & 4th-order elasticity tensor MPNNs."""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn

from planar_eq.core.geometry import compute_pairwise_geometry
from planar_eq.core.layers import MatrixFreePlanarLinear
from planar_eq.core.ops import (
    project_stf_rank2,
    project_stf_rank4,
    symmetrize_minor_rank4,
    symmetrize_rank2,
    symmetrize_voigt,
)
from planar_eq.domains.molecular.basis import _build_radial_basis
from planar_eq.domains.molecular.mace import PlanarACEBlock


class CartesianElasticityMPNN(nn.Module):
    """2-layer Cartesian message-passing model predicting stress `sigma_ij` & stiffness `C_ijkl`.

    Combines:
      - 2-layer equivariant scalar (`h`) + rank-2 (`H2`) message passing with LayerNorm
      - Direct scalar isotropic Lamé head `(lambda, mu)` from pooled node invariants
      - Matrix-free `2->4` anisotropic readout from pooled `H2`
      - Direct 2-body rank-4 Cauchy-Born bond pooling + channel-bottlenecked `4->4` readout
        for compact parameters (~5k), low VRAM, and strong small-data generalization.

    Supports both:
      - Dense molecular/cluster mode: `forward(pos, species, atom_mask=None)`
      - Exact periodic crystal neighbor-graph mode:
        `forward_periodic(species, atom_mask, rel_pos, nbr_idx, edge_mask)`
    """

    def __init__(
        self,
        num_species: int = 4,
        emb_dim: int = 16,
        num_rbf: int = 20,
        r_max: float = 5.0,
        tensor_channels: int = 3,
        hidden: int = 32,
        rank4_bottleneck: int = 4,
        radial_basis: str = "gaussian",
    ) -> None:
        super().__init__()
        self.c = tensor_channels
        eye3 = torch.eye(3)
        self.register_buffer("eye3", eye3)
        self.register_buffer("iso_bulk", torch.einsum("ij,kl->ijkl", eye3, eye3).unsqueeze(0), persistent=False)
        self.register_buffer(
            "iso_shear",
            (torch.einsum("ik,jl->ijkl", eye3, eye3) + torch.einsum("il,jk->ijkl", eye3, eye3)).unsqueeze(0),
            persistent=False,
        )
        self.rbf = _build_radial_basis(radial_basis, num_rbf=num_rbf, r_max=r_max)
        self.species_emb = nn.Embedding(num_species, emb_dim)
        self.norm1 = nn.LayerNorm(emb_dim)
        self.norm2 = nn.LayerNorm(emb_dim)

        self.mp1_edge = nn.Sequential(
            nn.Linear(num_rbf + 2 * emb_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, emb_dim + 2 * tensor_channels),
        )
        # Pure 2e -> 2e STF rank-2 update (prunes to 1 exact Brauer diagram)
        self.mp1_node_t2 = MatrixFreePlanarLinear(
            2,
            2,
            tensor_channels,
            tensor_channels,
            dim_n=3,
            group="O(n)",
            prune_syzygies=True,
            in_symmetrizer=project_stf_rank2,
            out_symmetrizer=project_stf_rank2,
        )

        # Layer 2 updates BOTH scalar h (0e) and STF rank-2 H2 (2e)
        self.mp2_edge = nn.Sequential(
            nn.Linear(num_rbf + 2 * emb_dim + tensor_channels, hidden),
            nn.SiLU(),
            nn.Linear(hidden, emb_dim + 2 * tensor_channels),
        )
        self.mp2_node_t2 = MatrixFreePlanarLinear(
            2,
            2,
            tensor_channels,
            tensor_channels,
            dim_n=3,
            group="O(n)",
            prune_syzygies=True,
            in_symmetrizer=project_stf_rank2,
            out_symmetrizer=project_stf_rank2,
        )

        # Per-atom invariant MLP using tr(H2^2), tr(H2^3), and log atomic packing volume log(V/(20*N))
        self.gate_mlp = nn.Sequential(
            nn.Linear(emb_dim + 2 * tensor_channels + 1, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 3 + tensor_channels + tensor_channels * tensor_channels),
        )

        # Equivariant channel bottleneck for many-body H2 ⊗ H2 (MinorSym4)
        in_mb = tensor_channels * tensor_channels
        self.rank4_mb_mix = nn.Parameter(
            torch.randn(rank4_bottleneck, in_mb) * (1.0 / math.sqrt(in_mb))
        )

        # Symmetry-restricted Brauer-quotient readouts (zero collinearity, ~8x fewer diagrams)
        self.readout_stress_2 = MatrixFreePlanarLinear(
            2,
            2,
            tensor_channels,
            1,
            dim_n=3,
            group="O(n)",
            prune_syzygies=True,
            in_symmetrizer=project_stf_rank2,
            out_symmetrizer=symmetrize_rank2,
        )
        self.readout_stress_4 = MatrixFreePlanarLinear(
            4,
            2,
            rank4_bottleneck,
            1,
            dim_n=3,
            group="O(n)",
            prune_syzygies=True,
            in_symmetrizer=symmetrize_minor_rank4,
            out_symmetrizer=symmetrize_rank2,
        )
        # 2e -> Voigt4: prunes 15 -> 2 exact orthogonal quadrupolar elasticity diagrams
        self.readout_stiff_2 = MatrixFreePlanarLinear(
            2,
            4,
            tensor_channels,
            1,
            dim_n=3,
            group="O(n)",
            prune_syzygies=True,
            in_symmetrizer=project_stf_rank2,
            out_symmetrizer=symmetrize_voigt,
        )
        # 4e STF bond pool -> Voigt4: prunes 91 -> 1 exact hexadecapolar/cubic elasticity diagram
        self.readout_stiff_4_bond = MatrixFreePlanarLinear(
            4,
            4,
            tensor_channels,
            1,
            dim_n=3,
            group="O(n)",
            prune_syzygies=True,
            in_symmetrizer=project_stf_rank4,
            out_symmetrizer=symmetrize_voigt,
        )
        # MinorSym4 (H2 ⊗ H2) -> Voigt4: prunes 91 -> 11 exact Voigt-equivariant diagrams
        self.readout_stiff_4_mb = MatrixFreePlanarLinear(
            4,
            4,
            rank4_bottleneck,
            1,
            dim_n=3,
            group="O(n)",
            prune_syzygies=True,
            in_symmetrizer=symmetrize_minor_rank4,
            out_symmetrizer=symmetrize_voigt,
        )

    def _run_graph(
        self,
        species: torch.Tensor,
        atom_mask: torch.Tensor,
        dist: torch.Tensor,
        unit: torch.Tensor,
        nbr_idx: Optional[torch.Tensor],
        edge_mask: torch.Tensor,
        cell_volume: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, N = species.shape
        K = dist.shape[2]
        C = self.c
        CC = C * C
        m = atom_mask.to(dist.dtype)  # (B, N)
        n_valid = m.sum(dim=1).clamp(min=1.0)  # (B,)
        # Intensive continuum scaling: stress & stiffness scale as 1/V (normalized by 20 A^3/atom)
        if cell_volume is not None:
            v_norm = (cell_volume.to(dist.dtype) / 20.0).clamp(min=1e-3)  # (B,)
            pool_denom = v_norm
            log_v_atom = torch.log((v_norm / n_valid).clamp(min=1e-3))  # (B,)
        else:
            pool_denom = n_valid
            log_v_atom = torch.zeros_like(n_valid)

        rbf, cutoff = self.rbf(dist)  # (B, N, K, num_rbf), (B, N, K)
        cutoff = cutoff * edge_mask
        rbf = rbf * edge_mask.unsqueeze(-1)

        h = self.species_emb(species)  # (B, N, emb_dim)
        hi = h.unsqueeze(2).expand(B, N, K, -1)
        batch_ar = torch.arange(B, device=species.device)[:, None, None] if nbr_idx is not None else None
        if nbr_idx is None:
            hj = h.unsqueeze(1).expand(B, N, K, -1)
        else:
            hj = h[batch_ar, nbr_idx]

        I3 = self.eye3.to(device=dist.device, dtype=dist.dtype)

        # Layer 1: scalar h (0e), STF rank-2 H2 (2e), and pooled STF rank-4 bond tensor (4e)
        m1 = self.mp1_edge(torch.cat([rbf, hi, hj], dim=-1)) * cutoff.unsqueeze(-1)
        dh1 = m1[..., : -2 * C]
        w_t2_1 = m1[..., -2 * C : -C]
        w_t4_1 = m1[..., -C:]

        h = self.norm1(h + dh1.sum(dim=2)) * m.unsqueeze(-1)
        H2_raw = torch.einsum("nakc,naki,nakj->nacij", w_t2_1, unit, unit)
        H2 = (
            self.mp1_node_t2(H2_raw.reshape(B * N, C, 3, 3)).reshape(B, N, C, 3, 3)
            * m[:, :, None, None, None]
        )

        # Pool-before-STF: linearity of project_stf_rank4 avoids (B, N, K, 3, 3, 3, 3) allocation
        B4_raw = (
            torch.einsum("nakc,naki,nakj,nakp,nakq->ncijpq", w_t4_1, unit, unit, unit, unit)
            / pool_denom[:, None, None, None, None, None]
        )
        B4_stf = project_stf_rank4(B4_raw, eye=I3)

        # Layer 2 (updates BOTH scalar h (0e) and STF rank-2 H2 (2e))
        if nbr_idx is None:
            H2_nbr = H2.unsqueeze(1).expand(B, N, K, C, 3, 3)
            hj2 = h.unsqueeze(1).expand(B, N, K, -1)
        else:
            H2_nbr = H2[batch_ar, nbr_idx]
            hj2 = h[batch_ar, nbr_idx]

        u_H2_u = torch.einsum("naki,nakcij,nakj->nakc", unit, H2_nbr, unit)
        hi2 = h.unsqueeze(2).expand(B, N, K, -1)
        m2 = self.mp2_edge(torch.cat([rbf, hi2, hj2, u_H2_u], dim=-1)) * cutoff.unsqueeze(-1)
        dh2 = m2[..., : -2 * C]
        w_geo = m2[..., -2 * C : -C]
        w_msg = m2[..., -C:]

        h = self.norm2(h + dh2.sum(dim=2)) * m.unsqueeze(-1)
        H2_upd = torch.einsum("nakc,naki,nakj->nacij", w_geo, unit, unit) + torch.einsum(
            "nakc,nakcij->nacij", w_msg, H2_nbr
        )
        H2 = (
            H2 + self.mp2_node_t2(H2_upd.reshape(B * N, C, 3, 3)).reshape(B, N, C, 3, 3)
        ) * m[:, :, None, None, None]

        # Complete O(3) polynomial invariants of 2e STF matrix H2: tr(H2^2), tr(H2^3) + log(V/(20*N))
        inv2 = (H2 * H2).sum(dim=(-2, -1))
        inv3 = torch.einsum("...ij,...jk,...ki->...", H2, H2, H2)
        invs = torch.cat([inv2, inv3], dim=-1)
        invs = torch.sign(invs) * torch.log1p(invs.abs())
        v_feat = log_v_atom.view(B, 1, 1).expand(B, N, 1)

        gates = self.gate_mlp(torch.cat([h, invs, v_feat], dim=-1))
        g_iso = gates[..., 0:1] * m.unsqueeze(-1)
        lam_atom = gates[..., 1:2] * m.unsqueeze(-1)
        mu_atom = gates[..., 2:3] * m.unsqueeze(-1)
        g_h2 = (1.0 + gates[..., 3 : 3 + C]) * m.unsqueeze(-1)
        g_h4 = ((1.0 + gates[..., 3 + C :]) * m.unsqueeze(-1)).reshape(B, N, C, C)

        H2_pool = (g_h2[:, :, :, None, None] * H2).sum(dim=1) / pool_denom[:, None, None, None]
        H4_mb_pool = (
            torch.einsum("nacd,nacij,nadpq->ncdijpq", g_h4, H2, H2).reshape(B, CC, 3, 3, 3, 3)
            / pool_denom[:, None, None, None, None, None]
        )
        H4_mb_compact = torch.matmul(
            self.rank4_mb_mix, H4_mb_pool.reshape(B, CC, 81)
        ).reshape(B, self.rank4_mb_mix.shape[0], 3, 3, 3, 3)

        stress = (
            (g_iso.sum(dim=1) / pool_denom.unsqueeze(-1)).unsqueeze(-1) * I3.unsqueeze(0)
            + self.readout_stress_2(H2_pool).squeeze(1)
            + self.readout_stress_4(H4_mb_compact).squeeze(1)
        )
        stress = symmetrize_rank2(stress)

        # Orthogonal O(3) elasticity decomposition:
        #   0e: Lamé (lam * I_ij I_kl + mu * (I_ik I_jl + I_il I_jk))
        #   2e: readout_stiff_2(H2_pool)          (2 exact Voigt diagrams)
        #   4e: readout_stiff_4_bond(B4_stf)      (1 exact Voigt diagram)
        #   many-body (0e+2e+4e): readout_stiff_4_mb(H4_mb_compact) (11 exact Voigt diagrams)
        lam = (lam_atom.sum(dim=1) / pool_denom.unsqueeze(-1)).view(B, 1, 1, 1, 1)
        mu = (mu_atom.sum(dim=1) / pool_denom.unsqueeze(-1)).view(B, 1, 1, 1, 1)
        iso_bulk = self.iso_bulk.to(device=dist.device, dtype=dist.dtype)
        iso_shear = self.iso_shear.to(device=dist.device, dtype=dist.dtype)

        stiff = (
            lam * iso_bulk
            + mu * iso_shear
            + self.readout_stiff_2(H2_pool).squeeze(1)
            + self.readout_stiff_4_bond(B4_stf).squeeze(1)
            + self.readout_stiff_4_mb(H4_mb_compact).squeeze(1)
        )
        stiff = symmetrize_voigt(stiff)
        return stress, stiff

    def forward(
        self,
        pos: torch.Tensor,
        species: torch.Tensor,
        atom_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, N, _ = pos.shape
        _, dist, unit = compute_pairwise_geometry(pos)
        if atom_mask is None:
            atom_mask = torch.ones((B, N), device=pos.device, dtype=pos.dtype)
        m = atom_mask.to(pos.dtype)
        edge_mask = m.unsqueeze(2) * m.unsqueeze(1)
        return self._run_graph(species, m, dist, unit, nbr_idx=None, edge_mask=edge_mask)

    def forward_periodic(
        self,
        species: torch.Tensor,
        atom_mask: torch.Tensor,
        rel_pos: torch.Tensor,
        nbr_idx: torch.Tensor,
        edge_mask: torch.Tensor,
        cell_volume: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Exact periodic crystal forward pass on precomputed `(B, N, K, 3)` neighbor displacements.

        Args:
            cell_volume: Optional `(B,)` exact O(3)-invariant unit-cell volume `|det(lattice)|` (A^3)
                         for continuum-exact `1/V` intensive stress/stiffness pooling.
        """
        dist = torch.linalg.norm(rel_pos, dim=-1)
        unit = rel_pos / dist.unsqueeze(-1).clamp(min=1e-6)
        return self._run_graph(
            species, atom_mask, dist, unit, nbr_idx=nbr_idx, edge_mask=edge_mask, cell_volume=cell_volume
        )


class CartesianACEElasticityMPNN(nn.Module):
    """2-layer nu=3 Cartesian Brauer-ACE MPNN for periodic crystal elasticity `C_ijkl` & stress."""

    def __init__(
        self,
        num_species: int = 63,
        emb_dim: int = 16,
        num_rbf: int = 20,
        r_max: float = 5.0,
        tensor_channels: int = 3,
        hidden: int = 32,
        rank4_bottleneck: int = 4,
        radial_basis: str = "gaussian",
    ) -> None:
        super().__init__()
        self.c = tensor_channels
        eye3 = torch.eye(3)
        self.register_buffer("eye3", eye3)
        self.register_buffer("iso_bulk", torch.einsum("ij,kl->ijkl", eye3, eye3).unsqueeze(0), persistent=False)
        self.register_buffer(
            "iso_shear",
            (torch.einsum("ik,jl->ijkl", eye3, eye3) + torch.einsum("il,jk->ijkl", eye3, eye3)).unsqueeze(0),
            persistent=False,
        )
        self.rbf = _build_radial_basis(radial_basis, num_rbf=num_rbf, r_max=r_max)
        self.species_emb = nn.Embedding(num_species, emb_dim)

        self.ace1 = PlanarACEBlock(
            emb_dim=emb_dim, num_rbf=num_rbf, tensor_channels=tensor_channels, hidden=hidden, has_prev_tensors=False
        )
        self.ace2 = PlanarACEBlock(
            emb_dim=emb_dim, num_rbf=num_rbf, tensor_channels=tensor_channels, hidden=hidden, has_prev_tensors=True
        )
        # Direct 2-body 4e bond weight head for Cauchy-Born cubic/hexadecapolar anisotropy
        self.bond4_mlp = nn.Sequential(
            nn.Linear(num_rbf + 2 * emb_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, tensor_channels),
        )
        self.gate_mlp = nn.Sequential(
            nn.Linear(emb_dim + 8 * tensor_channels + 1, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 3 + tensor_channels + tensor_channels * tensor_channels),
        )
        in_mb = tensor_channels * tensor_channels
        self.rank4_mb_mix = nn.Parameter(torch.randn(rank4_bottleneck, in_mb) * (1.0 / math.sqrt(in_mb)))

        self.readout_stress_2 = MatrixFreePlanarLinear(
            2, 2, tensor_channels, 1, dim_n=3, group="O(n)", prune_syzygies=True,
            in_symmetrizer=project_stf_rank2, out_symmetrizer=symmetrize_rank2,
        )
        self.readout_stiff_2 = MatrixFreePlanarLinear(
            2, 4, tensor_channels, 1, dim_n=3, group="O(n)", prune_syzygies=True,
            in_symmetrizer=project_stf_rank2, out_symmetrizer=symmetrize_voigt,
        )
        self.readout_stiff_4_bond = MatrixFreePlanarLinear(
            4, 4, tensor_channels, 1, dim_n=3, group="O(n)", prune_syzygies=True,
            in_symmetrizer=project_stf_rank4, out_symmetrizer=symmetrize_voigt,
        )
        self.readout_stiff_4_mb = MatrixFreePlanarLinear(
            4, 4, rank4_bottleneck, 1, dim_n=3, group="O(n)", prune_syzygies=True,
            in_symmetrizer=symmetrize_minor_rank4, out_symmetrizer=symmetrize_voigt,
        )

    def forward_periodic(
        self,
        species: torch.Tensor,
        atom_mask: torch.Tensor,
        rel_pos: torch.Tensor,
        nbr_idx: torch.Tensor,
        edge_mask: torch.Tensor,
        cell_volume: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, N, K, _ = rel_pos.shape
        C = self.c
        CC = C * C
        m = atom_mask.to(rel_pos.dtype)
        n_valid = m.sum(dim=1).clamp(min=1.0)
        if cell_volume is not None:
            v_norm = (cell_volume.to(rel_pos.dtype) / 20.0).clamp(min=1e-3)
            pool_denom = v_norm
            log_v_atom = torch.log((v_norm / n_valid).clamp(min=1e-3))
        else:
            pool_denom = n_valid
            log_v_atom = torch.zeros_like(n_valid)

        dist = torch.sqrt((rel_pos * rel_pos).sum(dim=-1) + 1e-12)
        unit = rel_pos / dist.unsqueeze(-1).clamp(min=1e-6)
        rbf, cutoff = self.rbf(dist)
        cutoff = cutoff * edge_mask
        rbf = rbf * edge_mask.unsqueeze(-1)

        I3 = self.eye3.to(device=rel_pos.device, dtype=rel_pos.dtype)
        h = self.species_emb(species) * m.unsqueeze(-1)
        h, V1, T2, _ = self.ace1(h, None, None, rbf, cutoff, unit, m, nbr_idx=nbr_idx)
        h, V1, T2, B_s = self.ace2(h, V1, T2, rbf, cutoff, unit, m, nbr_idx=nbr_idx)

        batch_ar = torch.arange(B, device=species.device)[:, None, None]
        hi = h.unsqueeze(2).expand(B, N, K, -1)
        hj = h[batch_ar, nbr_idx]
        w_b4 = self.bond4_mlp(torch.cat([rbf, hi, hj], dim=-1)) * cutoff.unsqueeze(-1)
        B4_raw = (
            torch.einsum("nakc,naki,nakj,nakp,nakq->ncijpq", w_b4, unit, unit, unit, unit)
            / pool_denom[:, None, None, None, None, None]
        )
        B4_stf = project_stf_rank4(B4_raw, eye=I3)

        v_feat = log_v_atom.view(B, 1, 1).expand(B, N, 1)
        gates = self.gate_mlp(torch.cat([h, B_s, v_feat], dim=-1))
        g_iso = gates[..., 0:1] * m.unsqueeze(-1)
        lam_atom = gates[..., 1:2] * m.unsqueeze(-1)
        mu_atom = gates[..., 2:3] * m.unsqueeze(-1)
        g_h2 = (1.0 + gates[..., 3 : 3 + C]) * m.unsqueeze(-1)
        g_h4 = ((1.0 + gates[..., 3 + C :]) * m.unsqueeze(-1)).reshape(B, N, C, C)

        H2_pool = (g_h2[:, :, :, None, None] * T2).sum(dim=1) / pool_denom[:, None, None, None]
        H4_mb_pool = (
            torch.einsum("nacd,nacij,nadpq->ncdijpq", g_h4, T2, T2).reshape(B, CC, 3, 3, 3, 3)
            / pool_denom[:, None, None, None, None, None]
        )
        H4_mb_compact = torch.matmul(
            self.rank4_mb_mix, H4_mb_pool.reshape(B, CC, 81)
        ).reshape(B, self.rank4_mb_mix.shape[0], 3, 3, 3, 3)

        stress = symmetrize_rank2(
            (g_iso.sum(dim=1) / pool_denom.unsqueeze(-1)).unsqueeze(-1) * I3.unsqueeze(0)
            + self.readout_stress_2(H2_pool).squeeze(1)
        )

        lam = (lam_atom.sum(dim=1) / pool_denom.unsqueeze(-1)).view(B, 1, 1, 1, 1)
        mu = (mu_atom.sum(dim=1) / pool_denom.unsqueeze(-1)).view(B, 1, 1, 1, 1)
        iso_bulk = self.iso_bulk.to(device=rel_pos.device, dtype=rel_pos.dtype)
        iso_shear = self.iso_shear.to(device=rel_pos.device, dtype=rel_pos.dtype)
        stiff = symmetrize_voigt(
            lam * iso_bulk
            + mu * iso_shear
            + self.readout_stiff_2(H2_pool).squeeze(1)
            + self.readout_stiff_4_bond(B4_stf).squeeze(1)
            + self.readout_stiff_4_mb(H4_mb_compact).squeeze(1)
        )
        return stress, stiff
