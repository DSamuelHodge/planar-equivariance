"""Matrix-free Cartesian equivariant modules for molecular & materials tensor properties.

Implements:
  - `GaussianRadialBasis`: smooth radial basis + cosine cutoff (GPU/TPU vectorized)
  - `CartesianPolarizabilityNet`: predicts molecular polarizability `alpha_ij` (rank-2)
    and hyperpolarizability `beta_ijk` (rank-3) from 3D atomic clouds + species.
  - `CartesianElasticityMPNN`: 2-layer Cartesian message-passing network predicting
    materials stress `sigma_ij` (rank-2) and 4th-order elasticity tensor `C_ijkl` (rank-4).

Key GPU/VRAM optimization: per-atom nonlinear invariant gating is applied BEFORE pooling
over atoms, so high-order `MatrixFreePlanarLinear` readouts (`4->2`, `3->3`, `4->4`) execute
on `(B, ...)` molecule/crystal tensors rather than `(B*N, ...)` per-atom tensors (an `N`x
reduction in activation VRAM and FLOPs with identical equivariant expressivity).
"""

from __future__ import annotations

import math
from typing import Tuple

import torch
import torch.nn as nn

from planar_eq.layers import MatrixFreePlanarLinear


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

    Combines short-range radial basis functions, species embeddings, smooth cutoffs,
    per-atom invariant gating, and pooled `MatrixFreePlanarLinear` (`2->2`, `4->2`, `3->3`)
    readouts without spherical-harmonic transforms.
    """

    def __init__(
        self,
        num_species: int = 5,
        emb_dim: int = 16,
        num_rbf: int = 20,
        r_max: float = 5.0,
        tensor_channels: int = 3,
        hidden: int = 32,
    ) -> None:
        super().__init__()
        self.c = tensor_channels
        self.rbf = GaussianRadialBasis(num_rbf=num_rbf, r_max=r_max)
        self.species_emb = nn.Embedding(num_species, emb_dim)
        # Direct species-wise isotropic baseline polarizability
        self.species_iso = nn.Embedding(num_species, 1)

        in_edge = num_rbf + 2 * emb_dim
        self.edge_mlp = nn.Sequential(
            nn.Linear(in_edge, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 4 * tensor_channels),
        )

        # Lightweight per-atom scalar invariants from T1, T2: ||T1||^2, tr(T2), tr(T2^2)
        n_inv = 3 * tensor_channels
        self.gate_mlp = nn.Sequential(
            nn.Linear(n_inv + tensor_channels + emb_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 1 + 2 * tensor_channels + 2 * (tensor_channels * tensor_channels)),
        )

        # Pooled molecule-level equivariant readouts: execute on (B, ...) not (B*N, ...)
        self.alpha_2_to_2 = MatrixFreePlanarLinear(
            2, 2, tensor_channels, 1, dim_n=3, group="O(n)", prune_syzygies=True
        )
        self.alpha_4_to_2 = MatrixFreePlanarLinear(
            4, 2, tensor_channels * tensor_channels, 1, dim_n=3, group="O(n)", prune_syzygies=True
        )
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
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Map `(pos: (B, N, 3), species: (B, N))` -> `(alpha: (B, 3, 3), beta: (B, 3, 3, 3))`."""
        B, N, _ = pos.shape
        C = self.c
        CC = C * C
        _, dist, unit = compute_pairwise_geometry(pos)
        rbf, cutoff = self.rbf(dist)

        z = self.species_emb(species)  # (B, N, emb_dim)
        zi = z.unsqueeze(2).expand(B, N, N, -1)
        zj = z.unsqueeze(1).expand(B, N, N, -1)
        w_all = self.edge_mlp(torch.cat([rbf, zi, zj], dim=-1)) * cutoff.unsqueeze(-1)
        w0, w1, w2, w3 = w_all.chunk(4, dim=-1)

        # Vectorized local Cartesian multipole aggregation per atom
        T0 = w0.sum(dim=2)  # (B, N, C)
        T1 = torch.einsum("nabc,nabi->naci", w1, unit)  # (B, N, C, 3)
        T2 = torch.einsum("nabc,nabi,nabj->nacij", w2, unit, unit)  # (B, N, C, 3, 3)
        T3 = torch.einsum("nabc,nabi,nabj,nabk->nacijk", w3, unit, unit, unit)  # (B, N, C, 3, 3, 3)

        # Exact O(3) scalar invariants per atom
        inv_t1 = (T1 * T1).sum(dim=-1)  # (B, N, C)
        inv_tr = T2.diagonal(dim1=-2, dim2=-1).sum(dim=-1)  # (B, N, C)
        inv_t2sq = (T2 * T2).sum(dim=(-2, -1))  # (B, N, C)
        invs = torch.cat([inv_t1, inv_tr, inv_t2sq], dim=-1)
        invs = torch.sign(invs) * torch.log1p(invs.abs())

        gates = self.gate_mlp(torch.cat([invs, T0, z], dim=-1))  # (B, N, 1 + 2*C + 2*CC)
        idx = 0
        g_iso = gates[..., idx : idx + 1] + self.species_iso(species)
        idx += 1
        g_a2 = 1.0 + gates[..., idx : idx + C]
        idx += C
        g_b3 = 1.0 + gates[..., idx : idx + C]
        idx += C
        g_a4 = gates[..., idx : idx + CC].reshape(B, N, C, C)
        idx += CC
        g_b12 = gates[..., idx : idx + CC].reshape(B, N, C, C)

        # Gate per atom and pool over atoms BEFORE matrix-free planar readouts (N-x less VRAM!)
        T2_pool = torch.einsum("nac,nacij->ncij", g_a2, T2)  # (B, C, 3, 3)
        T22_pool = torch.einsum("nacd,nacij,nadkl->ncdijkl", g_a4, T2, T2).reshape(
            B, CC, 3, 3, 3, 3
        )
        T3_pool = torch.einsum("nac,nacijk->ncijk", g_b3, T3)  # (B, C, 3, 3, 3)
        T12_pool = torch.einsum("nacd,naci,nadjk->ncdijk", g_b12, T1, T2).reshape(
            B, CC, 3, 3, 3
        )

        I3 = torch.eye(3, device=pos.device, dtype=pos.dtype).unsqueeze(0)
        alpha = (
            g_iso.sum(dim=1).unsqueeze(-1) * I3
            + self.alpha_2_to_2(T2_pool).squeeze(1)
            + self.alpha_4_to_2(T22_pool).squeeze(1)
        )
        alpha = 0.5 * (alpha + alpha.transpose(-2, -1))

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
      - Direct 2-body rank-4 Cauchy-Born bond pooling `sum_{a,b} w_ab u_ab^{⊗4}`
      - 2-layer equivariant rank-2 message passing (`H2`) + invariant per-atom gating
      - Pooled molecule/crystal-level `MatrixFreePlanarLinear(2->2, 4->2, 4->4)` readouts
        so 4th-order activations stay compact (~30-50 MB instead of 600 MB).
    """

    def __init__(
        self,
        num_species: int = 4,
        emb_dim: int = 16,
        num_rbf: int = 20,
        r_max: float = 5.0,
        tensor_channels: int = 3,
        hidden: int = 32,
    ) -> None:
        super().__init__()
        self.c = tensor_channels
        self.rbf = GaussianRadialBasis(num_rbf=num_rbf, r_max=r_max)
        self.species_emb = nn.Embedding(num_species, emb_dim)

        # Layer 1: geometric edge -> initial scalar, rank-2, and direct rank-4 bond weights
        self.mp1_edge = nn.Sequential(
            nn.Linear(num_rbf + 2 * emb_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, emb_dim + 2 * tensor_channels),
        )
        self.mp1_node_t2 = MatrixFreePlanarLinear(
            2, 2, tensor_channels, tensor_channels, dim_n=3, group="O(n)", prune_syzygies=True
        )

        # Layer 2: scalar + rank-2 invariant contraction -> updated rank-2 node tensors
        self.mp2_edge = nn.Sequential(
            nn.Linear(num_rbf + 2 * emb_dim + tensor_channels, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 2 * tensor_channels),
        )
        self.mp2_node_t2 = MatrixFreePlanarLinear(
            2, 2, tensor_channels, tensor_channels, dim_n=3, group="O(n)", prune_syzygies=True
        )

        # Per-atom invariant gating before pooling
        self.gate_mlp = nn.Sequential(
            nn.Linear(emb_dim + 2 * tensor_channels, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 1 + tensor_channels + tensor_channels * tensor_channels),
        )

        # Pooled crystal-level readouts (execute on (B, ...) not (B*N, ...)!)
        in_4 = tensor_channels + tensor_channels * tensor_channels
        self.readout_stress_2 = MatrixFreePlanarLinear(
            2, 2, tensor_channels, 1, dim_n=3, group="O(n)", prune_syzygies=True
        )
        self.readout_stress_4 = MatrixFreePlanarLinear(
            4, 2, in_4, 1, dim_n=3, group="O(n)", prune_syzygies=True
        )
        self.readout_stiffness = MatrixFreePlanarLinear(
            4, 4, in_4, 1, dim_n=3, group="O(n)", prune_syzygies=True
        )

    def forward(
        self,
        pos: torch.Tensor,
        species: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Map `(pos: (B, N, 3), species: (B, N))` -> `(stress: (B, 3, 3), C_ijkl: (B, 3, 3, 3, 3))`."""
        B, N, _ = pos.shape
        C = self.c
        CC = C * C
        _, dist, unit = compute_pairwise_geometry(pos)
        rbf, cutoff = self.rbf(dist)

        h = self.species_emb(species)  # (B, N, emb_dim)
        hi = h.unsqueeze(2).expand(B, N, N, -1)
        hj = h.unsqueeze(1).expand(B, N, N, -1)

        # Message-passing layer 1 + direct 2-body rank-4 bond pool (pooled directly over a,b!)
        m1 = self.mp1_edge(torch.cat([rbf, hi, hj], dim=-1)) * cutoff.unsqueeze(-1)
        dh1 = m1[..., : -2 * C]
        w_t2_1 = m1[..., -2 * C : -C]
        w_t4_1 = m1[..., -C:]

        h = h + dh1.sum(dim=2)
        H2 = torch.einsum("nabc,nabi,nabj->nacij", w_t2_1, unit, unit)
        H2 = self.mp1_node_t2(H2.reshape(B * N, C, 3, 3)).reshape(B, N, C, 3, 3)

        # Direct 2-body rank-4 Cauchy-Born bond tensor pooled over unit cell: (B, C, 3, 3, 3, 3)
        B4_pool = (
            torch.einsum("nabc,nabi,nabj,nabk,nabl->ncijkl", w_t4_1, unit, unit, unit, unit) / N
        )

        # Message-passing layer 2 (couples neighbor rank-2 tensor via invariant u^T H2_j u)
        u_H2_u = torch.einsum("nabi,nbcij,nabj->nabc", unit, H2, unit)
        hi2 = h.unsqueeze(2).expand(B, N, N, -1)
        hj2 = h.unsqueeze(1).expand(B, N, N, -1)
        m2 = self.mp2_edge(torch.cat([rbf, hi2, hj2, u_H2_u], dim=-1)) * cutoff.unsqueeze(-1)
        w_geo, w_msg = m2.chunk(2, dim=-1)

        H2_upd = torch.einsum("nabc,nabi,nabj->nacij", w_geo, unit, unit) + torch.einsum(
            "nabc,nbcij->nacij", w_msg, H2
        )
        H2 = H2 + self.mp2_node_t2(H2_upd.reshape(B * N, C, 3, 3)).reshape(B, N, C, 3, 3)

        # Per-atom invariant gating before pooling
        inv_tr = H2.diagonal(dim1=-2, dim2=-1).sum(dim=-1)
        inv_sq = (H2 * H2).sum(dim=(-2, -1))
        invs = torch.cat([inv_tr, inv_sq], dim=-1)
        invs = torch.sign(invs) * torch.log1p(invs.abs())

        gates = self.gate_mlp(torch.cat([h, invs], dim=-1))
        g_iso = gates[..., :1]
        g_h2 = 1.0 + gates[..., 1 : 1 + C]
        g_h4 = (1.0 + gates[..., 1 + C :]).reshape(B, N, C, C)

        # Pool rank-2 and many-body rank-4 tensors over unit cell BEFORE 4->4 readout!
        H2_pool = torch.einsum("nac,nacij->ncij", g_h2, H2) / N  # (B, C, 3, 3)
        H4_mb_pool = (
            torch.einsum("nacd,nacij,nadkl->ncdijkl", g_h4, H2, H2).reshape(B, CC, 3, 3, 3, 3) / N
        )
        H4_all = torch.cat([B4_pool, H4_mb_pool], dim=1)  # (B, C + C^2, 3, 3, 3, 3)

        I3 = torch.eye(3, device=pos.device, dtype=pos.dtype).unsqueeze(0)
        stress = (
            g_iso.mean(dim=1).unsqueeze(-1) * I3
            + self.readout_stress_2(H2_pool).squeeze(1)
            + self.readout_stress_4(H4_all).squeeze(1)
        )
        stress = 0.5 * (stress + stress.transpose(-2, -1))

        stiff = self.readout_stiffness(H4_all).squeeze(1)
        stiff = 0.5 * (stiff + stiff.permute(0, 2, 1, 3, 4))
        stiff = 0.5 * (stiff + stiff.permute(0, 1, 2, 4, 3))
        stiff = 0.5 * (stiff + stiff.permute(0, 3, 4, 1, 2))
        return stress, stiff
