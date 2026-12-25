"""Matrix-free Cartesian equivariant modules for molecular & materials tensor properties.

Implements:
  - `GaussianRadialBasis`: smooth radial basis + cosine cutoff (GPU/TPU vectorized)
  - `CartesianPolarizabilityNet`: predicts molecular polarizability `alpha_ij` (rank-2)
    and hyperpolarizability `beta_ijk` (rank-3) from 3D atomic clouds + species.
  - `CartesianElasticityMPNN`: 2-layer Cartesian message-passing network predicting
    materials stress `sigma_ij` (rank-2) and 4th-order elasticity tensor `C_ijkl` (rank-4).
"""

from __future__ import annotations

import math
from typing import Tuple

import torch
import torch.nn as nn

from planar_eq.layers import MatrixFreePlanarLinear


class GaussianRadialBasis(nn.Module):
    """Vectorized Gaussian radial basis with smooth cosine cutoff."""

    def __init__(self, num_rbf: int = 16, r_max: float = 5.0) -> None:
        super().__init__()
        self.num_rbf = num_rbf
        self.r_max = r_max
        centers = torch.linspace(0.5, r_max, num_rbf)
        width = (r_max - 0.5) / max(num_rbf - 1, 1)
        self.register_buffer("centers", centers)
        self.gamma = 0.5 / (width * width)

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

    Combines radial basis functions, species embeddings, smooth cutoffs, and local
    Cartesian multipole pooling with matrix-free `MatrixFreePlanarLinear` (`2->2`, `4->0`,
    `4->2`, and `3->3`) for many-body correlations without spherical-harmonic transforms.
    """

    def __init__(
        self,
        num_species: int = 5,
        emb_dim: int = 16,
        num_rbf: int = 16,
        r_max: float = 5.0,
        tensor_channels: int = 4,
        hidden: int = 32,
    ) -> None:
        super().__init__()
        self.c = tensor_channels
        self.rbf = GaussianRadialBasis(num_rbf=num_rbf, r_max=r_max)
        self.species_emb = nn.Embedding(num_species, emb_dim)

        in_edge = num_rbf + 2 * emb_dim
        self.edge_mlp = nn.Sequential(
            nn.Linear(in_edge, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 4 * tensor_channels),
        )

        # Invariant extraction from many-body rank-4 local tensor T^(2) ⊗ T^(2)
        self.inv_4_to_0 = MatrixFreePlanarLinear(
            4, 0, tensor_channels * tensor_channels, 8, dim_n=3, group="O(n)", prune_syzygies=True
        )
        self.gate_mlp = nn.Sequential(
            nn.Linear(8 + tensor_channels + emb_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 1 + 2 * tensor_channels + 2 * tensor_channels),
        )

        # Rank-2 polarizability heads (2->2 and many-body 4->2)
        self.alpha_2_to_2 = MatrixFreePlanarLinear(
            2, 2, tensor_channels, tensor_channels, dim_n=3, group="O(n)", prune_syzygies=True
        )
        self.alpha_4_to_2 = MatrixFreePlanarLinear(
            4, 2, tensor_channels * tensor_channels, tensor_channels, dim_n=3, group="O(n)", prune_syzygies=True
        )

        # Rank-3 hyperpolarizability heads (3->3 on T^(3) and T^(1) ⊗ T^(2))
        self.beta_3_to_3 = MatrixFreePlanarLinear(
            3, 3, tensor_channels, tensor_channels, dim_n=3, group="O(n)", prune_syzygies=True
        )
        self.beta_12_to_3 = MatrixFreePlanarLinear(
            3, 3, tensor_channels * tensor_channels, tensor_channels, dim_n=3, group="O(n)", prune_syzygies=True
        )

    def forward(
        self,
        pos: torch.Tensor,
        species: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Map `(pos: (B, N, 3), species: (B, N))` -> `(alpha: (B, 3, 3), beta: (B, 3, 3, 3))`."""
        B, N, _ = pos.shape
        C = self.c
        _, dist, unit = compute_pairwise_geometry(pos)
        rbf, cutoff = self.rbf(dist)  # (B, N, N, num_rbf), (B, N, N)

        z = self.species_emb(species)  # (B, N, emb_dim)
        zi = z.unsqueeze(2).expand(B, N, N, -1)
        zj = z.unsqueeze(1).expand(B, N, N, -1)
        edge_feat = torch.cat([rbf, zi, zj], dim=-1)
        w_all = self.edge_mlp(edge_feat) * cutoff.unsqueeze(-1)  # (B, N, N, 4*C)
        w0, w1, w2, w3 = w_all.chunk(4, dim=-1)

        # Vectorized local Cartesian multipole aggregation per atom
        T0 = w0.sum(dim=2)  # (B, N, C)
        T1 = torch.einsum("nabc,nabi->naci", w1, unit)  # (B, N, C, 3)
        T2 = torch.einsum("nabc,nabi,nabj->nacij", w2, unit, unit)  # (B, N, C, 3, 3)
        T3 = torch.einsum("nabc,nabi,nabj,nabk->nacijk", w3, unit, unit, unit)  # (B, N, C, 3, 3, 3)

        BN = B * N
        T1_f = T1.reshape(BN, C, 3)
        T2_f = T2.reshape(BN, C, 3, 3)
        T3_f = T3.reshape(BN, C, 3, 3, 3)

        # Many-body outer products: T2 ⊗ T2 (rank 4) and T1 ⊗ T2 (rank 3)
        T22 = torch.einsum("nci,ndj->ncdij", T2_f.reshape(BN, C, 9), T2_f.reshape(BN, C, 9)).reshape(
            BN, C * C, 3, 3, 3, 3
        )
        T12 = torch.einsum("nci,ndjk->ncdijk", T1_f, T2_f).reshape(BN, C * C, 3, 3, 3)

        inv4 = self.inv_4_to_0(T22)
        inv_scaled = torch.sign(inv4) * torch.log1p(inv4.abs())
        gate_in = torch.cat([inv_scaled, T0.reshape(BN, C), z.reshape(BN, -1)], dim=-1)
        gates = self.gate_mlp(gate_in)

        g_iso = gates[:, :1]  # (BN, 1)
        g_a2 = gates[:, 1 : 1 + C]
        g_a4 = gates[:, 1 + C : 1 + 2 * C]
        g_b3 = gates[:, 1 + 2 * C : 1 + 3 * C]
        g_b12 = gates[:, 1 + 3 * C :]

        # Polarizability alpha_ij (symmetric rank-2)
        I3 = torch.eye(3, device=pos.device, dtype=pos.dtype).unsqueeze(0)
        a_lin = self.alpha_2_to_2(T2_f)
        a_mb = self.alpha_4_to_2(T22)
        alpha_atom = (
            g_iso.unsqueeze(-1) * I3
            + torch.einsum("nc,ncij->nij", g_a2, a_lin)
            + torch.einsum("nc,ncij->nij", g_a4, a_mb)
        )
        alpha = alpha_atom.reshape(B, N, 3, 3).sum(dim=1)
        alpha = 0.5 * (alpha + alpha.transpose(-2, -1))

        # Hyperpolarizability beta_ijk (totally symmetric rank-3)
        b_lin = self.beta_3_to_3(T3_f)
        b_mb = self.beta_12_to_3(T12)
        beta_atom = torch.einsum("nc,ncijk->nijk", g_b3, b_lin) + torch.einsum(
            "nc,ncijk->nijk", g_b12, b_mb
        )
        beta = beta_atom.reshape(B, N, 3, 3, 3).sum(dim=1)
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

    Demonstrates wrapping `MatrixFreePlanarLinear(2->2, 4->2, 4->4)` inside a learned
    message-passing architecture over local 3D atomic environments.
    """

    def __init__(
        self,
        num_species: int = 4,
        emb_dim: int = 16,
        num_rbf: int = 16,
        r_max: float = 5.0,
        tensor_channels: int = 4,
        hidden: int = 32,
    ) -> None:
        super().__init__()
        self.c = tensor_channels
        self.rbf = GaussianRadialBasis(num_rbf=num_rbf, r_max=r_max)
        self.species_emb = nn.Embedding(num_species, emb_dim)

        # Layer 1: geometric edge -> initial scalar & rank-2 node tensors
        self.mp1_edge = nn.Sequential(
            nn.Linear(num_rbf + 2 * emb_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, emb_dim + tensor_channels),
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

        # Readout: rank-4 many-body tensor -> stress (4->2) & elasticity stiffness (4->4)
        self.readout_stress = MatrixFreePlanarLinear(
            4, 2, tensor_channels * tensor_channels, 1, dim_n=3, group="O(n)", prune_syzygies=True
        )
        self.readout_stiffness = MatrixFreePlanarLinear(
            4, 4, tensor_channels * tensor_channels, 1, dim_n=3, group="O(n)", prune_syzygies=True
        )

    def forward(
        self,
        pos: torch.Tensor,
        species: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Map `(pos: (B, N, 3), species: (B, N))` -> `(stress: (B, 3, 3), C_ijkl: (B, 3, 3, 3, 3))`."""
        B, N, _ = pos.shape
        C = self.c
        _, dist, unit = compute_pairwise_geometry(pos)
        rbf, cutoff = self.rbf(dist)

        h = self.species_emb(species)  # (B, N, emb_dim)
        hi = h.unsqueeze(2).expand(B, N, N, -1)
        hj = h.unsqueeze(1).expand(B, N, N, -1)

        # Message-passing layer 1
        m1 = self.mp1_edge(torch.cat([rbf, hi, hj], dim=-1)) * cutoff.unsqueeze(-1)
        dh1, w_t2_1 = m1[:, :, :, :-C], m1[:, :, :, -C:]
        h = h + dh1.sum(dim=2)
        H2 = torch.einsum("nabc,nabi,nabj->nacij", w_t2_1, unit, unit)
        H2 = self.mp1_node_t2(H2.reshape(B * N, C, 3, 3)).reshape(B, N, C, 3, 3)

        # Message-passing layer 2 (couples neighbor rank-2 tensor via invariant u^T H2_j u)
        u_H2_u = torch.einsum("nabi,nbcij,nabj->nabc", unit, H2, unit)  # (B, N, N, C)
        hi2 = h.unsqueeze(2).expand(B, N, N, -1)
        hj2 = h.unsqueeze(1).expand(B, N, N, -1)
        m2 = self.mp2_edge(torch.cat([rbf, hi2, hj2, u_H2_u], dim=-1)) * cutoff.unsqueeze(-1)
        w_geo, w_msg = m2.chunk(2, dim=-1)

        H2_upd = torch.einsum("nabc,nabi,nabj->nacij", w_geo, unit, unit) + torch.einsum(
            "nabc,nbcij->nacij", w_msg, H2
        )
        H2 = H2 + self.mp2_node_t2(H2_upd.reshape(B * N, C, 3, 3)).reshape(B, N, C, 3, 3)

        # Rank-4 environment tensor H2 ⊗ H2 -> stress & 4th-order elasticity tensor
        BN = B * N
        H2_f = H2.reshape(BN, C, 9)
        H4 = torch.einsum("nci,ndj->ncdij", H2_f, H2_f).reshape(BN, C * C, 3, 3, 3, 3)

        stress = self.readout_stress(H4).reshape(B, N, 3, 3).mean(dim=1)
        stress = 0.5 * (stress + stress.transpose(-2, -1))

        stiff = self.readout_stiffness(H4).reshape(B, N, 3, 3, 3, 3).mean(dim=1)
        # Enforce Voigt minor & major elasticity symmetries: C_ijkl = C_jikl = C_ijlk = C_klij
        stiff = 0.5 * (stiff + stiff.permute(0, 2, 1, 3, 4))
        stiff = 0.5 * (stiff + stiff.permute(0, 1, 2, 4, 3))
        stiff = 0.5 * (stiff + stiff.permute(0, 3, 4, 1, 2))
        return stress, stiff
