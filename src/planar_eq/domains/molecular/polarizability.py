"""O(3)-equivariant molecular polarizability & hyperpolarizability networks."""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn

from planar_eq.core.geometry import compute_pairwise_geometry
from planar_eq.core.layers import MatrixFreePlanarLinear
from planar_eq.core.ops import project_stf_rank2, symmetrize_rank2
from planar_eq.domains.molecular.basis import GaussianRadialBasis, _build_radial_basis
from planar_eq.domains.molecular.mace import PlanarACEBlock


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
        self.register_buffer("eye3", torch.eye(3), persistent=False)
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

        I3 = self.eye3.to(device=pos.device, dtype=pos.dtype).unsqueeze(0)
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


class CartesianACEPolarizabilityNet(nn.Module):
    """2-layer nu=3 Cartesian Brauer-ACE network for molecular polarizability `alpha_ij`."""

    def __init__(
        self,
        num_species: int = 6,
        emb_dim: int = 16,
        num_rbf: int = 20,
        r_max: float = 5.0,
        tensor_channels: int = 4,
        hidden: int = 32,
        radial_basis: str = "gaussian",
    ) -> None:
        super().__init__()
        self.c = tensor_channels
        self.register_buffer("eye3", torch.eye(3))
        self.rbf = _build_radial_basis(radial_basis, num_rbf=num_rbf, r_max=r_max)
        self.species_emb = nn.Embedding(num_species, emb_dim)
        self.species_iso = nn.Embedding(num_species, 1)

        self.ace1 = PlanarACEBlock(
            emb_dim=emb_dim, num_rbf=num_rbf, tensor_channels=tensor_channels, hidden=hidden, has_prev_tensors=False
        )
        self.ace2 = PlanarACEBlock(
            emb_dim=emb_dim, num_rbf=num_rbf, tensor_channels=tensor_channels, hidden=hidden, has_prev_tensors=True
        )

        self.gate_mlp = nn.Sequential(
            nn.Linear(emb_dim + 8 * tensor_channels, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 1 + tensor_channels),
        )
        self.alpha_2_to_2 = MatrixFreePlanarLinear(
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

    def forward(
        self,
        pos: torch.Tensor,
        species: torch.Tensor,
        atom_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, N, _ = pos.shape
        _, dist, unit = compute_pairwise_geometry(pos)
        rbf, cutoff = self.rbf(dist)
        if atom_mask is None:
            m = torch.ones((B, N), device=pos.device, dtype=pos.dtype)
        else:
            m = atom_mask.to(pos.dtype)
        pair_mask = m.unsqueeze(2) * m.unsqueeze(1)
        cutoff = cutoff * pair_mask
        rbf = rbf * pair_mask.unsqueeze(-1)

        h = self.species_emb(species) * m.unsqueeze(-1)
        h, V1, T2, _ = self.ace1(h, None, None, rbf, cutoff, unit, m, nbr_idx=None)
        h, V1, T2, B_s = self.ace2(h, V1, T2, rbf, cutoff, unit, m, nbr_idx=None)

        gates = self.gate_mlp(torch.cat([h, B_s], dim=-1))
        g_iso = (gates[..., 0:1] + self.species_iso(species)) * m.unsqueeze(-1)
        g_t2 = (1.0 + gates[..., 1:]) * m.unsqueeze(-1)

        T2_pool = torch.einsum("nac,nacij->ncij", g_t2, T2)
        I3 = self.eye3.to(device=pos.device, dtype=pos.dtype).unsqueeze(0)
        alpha = g_iso.sum(dim=1).unsqueeze(-1) * I3 + self.alpha_2_to_2(T2_pool).squeeze(1)
        return symmetrize_rank2(alpha)
