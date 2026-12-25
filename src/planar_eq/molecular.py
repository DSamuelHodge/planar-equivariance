"""Matrix-free Cartesian equivariant modules for molecular & materials tensor properties.

Implements:
  - `GaussianRadialBasis`: smooth radial basis + cosine cutoff (GPU/TPU vectorized)
  - `CartesianPolarizabilityNet`: predicts molecular polarizability `alpha_ij` (rank-2)
    and hyperpolarizability `beta_ijk` (rank-3) from variable-size 3D atomic clouds + species.
  - `CartesianElasticityMPNN`: 2-layer Cartesian message-passing network predicting
    materials stress `sigma_ij` (rank-2) and 4th-order elasticity tensor `C_ijkl` (rank-4),
    supporting both dense molecular clouds and exact periodic crystal neighbor graphs.

Key GPU/VRAM optimization: per-atom nonlinear invariant gating is applied BEFORE pooling
over atoms, so high-order `MatrixFreePlanarLinear` readouts (`4->2`, `3->3`, `4->4`) execute
on `(B, ...)` molecule/crystal tensors rather than `(B*N, ...)` per-atom tensors (an `N`x
reduction in activation VRAM and FLOPs with identical equivariant expressivity).
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn

from planar_eq.layers import MatrixFreePlanarLinear
from planar_eq.ops import (
    project_stf_rank2,
    project_stf_rank4,
    symmetrize_minor_rank4,
    symmetrize_rank2,
    symmetrize_voigt,
)


class GaussianRadialBasis(nn.Module):
    """Vectorized Gaussian radial basis with smooth cosine cutoff."""

    def __init__(self, num_rbf: int = 20, r_min: float = 0.2, r_max: float = 5.0) -> None:
        super().__init__()
        self.num_rbf = num_rbf
        self.r_max = r_max
        # Quadratic spacing puts finer resolution at short range where 1/r^2, 1/r^3 vary fastest
        u = torch.linspace(0.0, 1.0, num_rbf)
        centers = r_min + (r_max - r_min) * (u * u)
        widths = torch.diff(centers, prepend=centers[:1] - (centers[1] - centers[0])).clamp(min=0.12)
        self.register_buffer("centers", centers)
        self.register_buffer("gamma", 0.5 / (widths * widths))

    def forward(self, dist: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return `(rbf, cutoff)` for pairwise distances `dist: (*shape)`."""
        cutoff = 0.5 * (torch.cos(math.pi * (dist / self.r_max).clamp(max=1.0)) + 1.0)
        cutoff = cutoff * (dist < self.r_max).to(dist.dtype) * (dist > 1e-6).to(dist.dtype)
        diff = dist.unsqueeze(-1) - self.centers
        rbf = torch.exp(-self.gamma * diff * diff) * cutoff.unsqueeze(-1)
        return rbf, cutoff


def compute_pairwise_geometry(
    pos: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute pairwise displacements `(B, N, N, 3)`, distances `(B, N, N)`, and unit vectors `(B, N, N, 3)`."""
    diff = pos.unsqueeze(2) - pos.unsqueeze(1)  # r_ab = x_a - x_b
    dist = torch.linalg.norm(diff, dim=-1)
    unit = diff / dist.unsqueeze(-1).clamp(min=1e-6)
    return diff, dist, unit


class CartesianPolarizabilityNet(nn.Module):
    """O(3)-equivariant molecular polarizability (`alpha_ij`) & hyperpolarizability (`beta_ijk`) model.

    Supports variable-size padded batches via optional `atom_mask: (B, N)` (`1` = real atom, `0` = pad).
    """

    def __init__(
        self,
        num_species: int = 5,
        emb_dim: int = 16,
        num_rbf: int = 20,
        r_max: float = 5.0,
        tensor_channels: int = 3,
        hidden: int = 32,
        predict_beta: bool = True,
    ) -> None:
        super().__init__()
        self.c = tensor_channels
        self.predict_beta = predict_beta
        self.rbf = GaussianRadialBasis(num_rbf=num_rbf, r_max=r_max)
        self.species_emb = nn.Embedding(num_species, emb_dim)
        self.species_iso = nn.Embedding(num_species, 1)

        in_edge = num_rbf + 2 * emb_dim
        self.edge_mlp = nn.Sequential(
            nn.Linear(in_edge, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 4 * tensor_channels),
        )

        n_inv = 3 * tensor_channels
        self.gate_mlp = nn.Sequential(
            nn.Linear(n_inv + tensor_channels + emb_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 1 + 2 * tensor_channels + 2 * (tensor_channels * tensor_channels)),
        )

        self.alpha_2_to_2 = MatrixFreePlanarLinear(
            2, 2, tensor_channels, 1, dim_n=3, group="O(n)", prune_syzygies=True
        )
        self.alpha_4_to_2 = MatrixFreePlanarLinear(
            4, 2, tensor_channels * tensor_channels, 1, dim_n=3, group="O(n)", prune_syzygies=True
        )
        if predict_beta:
            self.beta_3_to_3 = MatrixFreePlanarLinear(
                3, 3, tensor_channels, 1, dim_n=3, group="O(n)", prune_syzygies=True
            )
            self.beta_12_to_3 = MatrixFreePlanarLinear(
                3, 3, tensor_channels * tensor_channels, 1, dim_n=3, group="O(n)", prune_syzygies=True
            )

    def forward(
        self,
        pos: torch.Tensor,
        species: torch.Tensor,
        atom_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor] | torch.Tensor:
        """Map `(pos: (B, N, 3), species: (B, N), atom_mask)` -> `(alpha, beta)` (or `alpha` if `predict_beta=False`)."""
        B, N, _ = pos.shape
        C = self.c
        CC = C * C
        _, dist, unit = compute_pairwise_geometry(pos)
        rbf, cutoff = self.rbf(dist)

        if atom_mask is not None:
            m = atom_mask.to(pos.dtype)  # (B, N)
            pair_mask = m.unsqueeze(2) * m.unsqueeze(1)
            cutoff = cutoff * pair_mask
            rbf = rbf * pair_mask.unsqueeze(-1)
        else:
            m = torch.ones((B, N), device=pos.device, dtype=pos.dtype)

        z = self.species_emb(species)
        zi = z.unsqueeze(2).expand(B, N, N, -1)
        zj = z.unsqueeze(1).expand(B, N, N, -1)
        w_all = self.edge_mlp(torch.cat([rbf, zi, zj], dim=-1)) * cutoff.unsqueeze(-1)
        w0, w1, w2, w3 = w_all.chunk(4, dim=-1)

        T0 = w0.sum(dim=2)
        T1 = torch.einsum("nabc,nabi->naci", w1, unit)
        T2 = torch.einsum("nabc,nabi,nabj->nacij", w2, unit, unit)

        inv_t1 = (T1 * T1).sum(dim=-1)
        inv_tr = T2.diagonal(dim1=-2, dim2=-1).sum(dim=-1)
        inv_t2sq = (T2 * T2).sum(dim=(-2, -1))
        invs = torch.cat([inv_t1, inv_tr, inv_t2sq], dim=-1)
        invs = torch.sign(invs) * torch.log1p(invs.abs())

        gates = self.gate_mlp(torch.cat([invs, T0, z], dim=-1))
        idx = 0
        g_iso = (gates[..., idx : idx + 1] + self.species_iso(species)) * m.unsqueeze(-1)
        idx += 1
        g_a2 = (1.0 + gates[..., idx : idx + C]) * m.unsqueeze(-1)
        idx += C
        g_b3 = (1.0 + gates[..., idx : idx + C]) * m.unsqueeze(-1)
        idx += C
        g_a4 = (gates[..., idx : idx + CC] * m.unsqueeze(-1)).reshape(B, N, C, C)
        idx += CC
        g_b12 = (gates[..., idx : idx + CC] * m.unsqueeze(-1)).reshape(B, N, C, C)

        T2_pool = torch.einsum("nac,nacij->ncij", g_a2, T2)
        T22_pool = torch.einsum("nacd,nacij,nadkl->ncdijkl", g_a4, T2, T2).reshape(
            B, CC, 3, 3, 3, 3
        )

        I3 = torch.eye(3, device=pos.device, dtype=pos.dtype).unsqueeze(0)
        alpha = (
            g_iso.sum(dim=1).unsqueeze(-1) * I3
            + self.alpha_2_to_2(T2_pool).squeeze(1)
            + self.alpha_4_to_2(T22_pool).squeeze(1)
        )
        alpha = 0.5 * (alpha + alpha.transpose(-2, -1))
        if not self.predict_beta:
            return alpha

        T3 = torch.einsum("nabc,nabi,nabj,nabk->nacijk", w3, unit, unit, unit)
        T3_pool = torch.einsum("nac,nacijk->ncijk", g_b3, T3)
        T12_pool = torch.einsum("nacd,naci,nadjk->ncdijk", g_b12, T1, T2).reshape(
            B, CC, 3, 3, 3
        )
        beta = self.beta_3_to_3(T3_pool).squeeze(1) + self.beta_12_to_3(T12_pool).squeeze(1)
        beta = (
            beta
            + beta.permute(0, 1, 3, 2)
            + beta.permute(0, 2, 1, 3)
            + beta.permute(0, 2, 3, 1)
            + beta.permute(0, 3, 1, 2)
            + beta.permute(0, 3, 2, 1)
        ) / 6.0
        return alpha, beta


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
    ) -> None:
        super().__init__()
        self.c = tensor_channels
        self.register_buffer("eye3", torch.eye(3))
        self.rbf = GaussianRadialBasis(num_rbf=num_rbf, r_max=r_max)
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
        if nbr_idx is None:
            hj = h.unsqueeze(1).expand(B, N, K, -1)
        else:
            batch_ar = torch.arange(B, device=species.device)[:, None, None]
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
            batch_ar = torch.arange(B, device=species.device)[:, None, None]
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

        H2_pool = torch.einsum("nac,nacij->ncij", g_h2, H2) / pool_denom[:, None, None, None]
        H4_mb_pool = (
            torch.einsum("nacd,nacij,nadpq->ncdijpq", g_h4, H2, H2).reshape(B, CC, 3, 3, 3, 3)
            / pool_denom[:, None, None, None, None, None]
        )
        H4_mb_compact = torch.einsum("oc,bcijkl->boijkl", self.rank4_mb_mix, H4_mb_pool)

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
        iso_bulk = torch.einsum("ij,kl->ijkl", I3, I3).unsqueeze(0)
        iso_shear = (
            torch.einsum("ik,jl->ijkl", I3, I3) + torch.einsum("il,jk->ijkl", I3, I3)
        ).unsqueeze(0)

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
