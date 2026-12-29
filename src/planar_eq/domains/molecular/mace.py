"""Higher-order Cartesian Brauer-ACE (nu=3) block & conservative interatomic potential."""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn

from planar_eq.core.geometry import compute_pairwise_geometry
from planar_eq.core.ops import project_stf_rank2
from planar_eq.domains.molecular.basis import _build_radial_basis


class PlanarACEBlock(nn.Module):
    """Cartesian Brauer-ACE message-passing block with nu=1, 2, 3 (4-body) symmetric contractions.

    Replaces Clebsch-Gordan trees with exact native-Cartesian Brauer-trace contractions of
    STF atomic-cluster tensors A_i^(0) (0e), A_i^(1) (1o), A_i^(2) (2e):
      - nu=2 invariants: (A0)^2, <A1, A1>, tr(A2^2)
      - nu=3 invariants (true 4-body angular correlations):
        A1^T A2 A1, tr(A2^3), A0*<A1, A1>, A0*tr(A2^2)
      - nu=2 equivariant updates: (0e x 1o -> 1o), (2e x 1o -> 1o),
        (0e x 2e -> 2e), STF2(1o x 1o -> 2e), STF2(2e x 2e -> 2e)

    Zero Python loops; C^infty-smooth (asinh + SiLU) for exact second-order autograd forces.
    """

    def __init__(
        self,
        emb_dim: int = 16,
        num_rbf: int = 20,
        tensor_channels: int = 4,
        hidden: int = 32,
        has_prev_tensors: bool = False,
        update_tensors: bool = True,
        avg_neighbors: float = 6.0,
    ) -> None:
        super().__init__()
        self.c = tensor_channels
        self.has_prev_tensors = has_prev_tensors
        self.update_tensors = update_tensors
        self.inv_norm = 1.0 / math.sqrt(max(avg_neighbors, 1.0))
        self.register_buffer("eye3", torch.eye(3))

        in_edge = num_rbf + 2 * emb_dim + (2 * tensor_channels if has_prev_tensors else 0)
        out_edge = (5 if has_prev_tensors else 3) * tensor_channels
        self.edge_mlp = nn.Sequential(
            nn.Linear(in_edge, hidden),
            nn.SiLU(),
            nn.Linear(hidden, out_edge),
        )

        # Equivariant channel-mixing partners for multi-channel nu=2, 3 contractions
        # (Exact 1-diagram O(3) linear maps on 0e, 1o, and STF 2e)
        s = 1.0 / math.sqrt(tensor_channels)
        self.mix_a1_b = nn.Parameter(torch.randn(tensor_channels, tensor_channels) * s)
        self.mix_a2_b = nn.Parameter(torch.randn(tensor_channels, tensor_channels) * s)
        self.mix_a2_c = nn.Parameter(torch.randn(tensor_channels, tensor_channels) * s)

        # Equivariant linear combinations for residual 1o and 2e updates (omitted on scalar-only last layer)
        if update_tensors:
            self.out_v1 = nn.Parameter(
                torch.randn(tensor_channels, 3 * tensor_channels) * (1.0 / math.sqrt(3 * tensor_channels))
            )
            self.out_t2 = nn.Parameter(
                torch.randn(tensor_channels, 4 * tensor_channels) * (1.0 / math.sqrt(4 * tensor_channels))
            )
        else:
            self.register_parameter("out_v1", None)
            self.register_parameter("out_t2", None)

        # Scalar node update from nu=1, 2, 3 Brauer-ACE invariants (8*C total invariants)
        self.node_mlp = nn.Sequential(
            nn.Linear(emb_dim + 8 * tensor_channels, hidden),
            nn.SiLU(),
            nn.Linear(hidden, emb_dim),
        )

    def forward(
        self,
        h: torch.Tensor,
        V1: Optional[torch.Tensor],
        T2: Optional[torch.Tensor],
        rbf: torch.Tensor,
        cutoff: torch.Tensor,
        unit: torch.Tensor,
        atom_mask: torch.Tensor,
        nbr_idx: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run one nu=3 Cartesian Brauer-ACE layer.

        Returns `(h_new, V1_new, T2_new, B_scalars)` where `B_scalars: (B, N, 8*C)`.
        """
        B, N, K, _ = rbf.shape
        C = self.c
        m = atom_mask.to(h.dtype)
        I3 = self.eye3.to(device=h.device, dtype=h.dtype)

        hi = h.unsqueeze(2).expand(B, N, K, -1)
        if nbr_idx is None:
            hj = h.unsqueeze(1).expand(B, N, K, -1)
        else:
            batch_ar = torch.arange(B, device=h.device)[:, None, None]
            hj = h[batch_ar, nbr_idx]

        if self.has_prev_tensors:
            assert V1 is not None and T2 is not None
            if nbr_idx is None:
                V1_nbr = V1.unsqueeze(1).expand(B, N, K, C, 3)
                T2_nbr = T2.unsqueeze(1).expand(B, N, K, C, 3, 3)
            else:
                batch_ar = torch.arange(B, device=h.device)[:, None, None]
                V1_nbr = V1[batch_ar, nbr_idx]
                T2_nbr = T2[batch_ar, nbr_idx]
            u_dot_v1 = torch.einsum("naki,nakci->nakc", unit, V1_nbr)
            u_t2_u = torch.einsum("naki,nakcij,nakj->nakc", unit, T2_nbr, unit)
            edge_in = torch.cat([rbf, hi, hj, u_dot_v1, u_t2_u], dim=-1)
            w_all = self.edge_mlp(edge_in) * cutoff.unsqueeze(-1)
            w0, w1, w2, m1, m2 = w_all.chunk(5, dim=-1)

            A0 = w0.sum(dim=2) * self.inv_norm
            A1 = (
                torch.einsum("nakc,naki->naci", w1, unit)
                + torch.einsum("nakc,nakci->naci", m1, V1_nbr)
            ) * self.inv_norm
            A2_raw = (
                torch.einsum("nakc,naki,nakj->nacij", w2, unit, unit)
                + torch.einsum("nakc,nakcij->nacij", m2, T2_nbr)
            ) * self.inv_norm
        else:
            w_all = self.edge_mlp(torch.cat([rbf, hi, hj], dim=-1)) * cutoff.unsqueeze(-1)
            w0, w1, w2 = w_all.chunk(3, dim=-1)
            A0 = w0.sum(dim=2) * self.inv_norm
            A1 = torch.einsum("nakc,naki->naci", w1, unit) * self.inv_norm
            A2_raw = torch.einsum("nakc,naki,nakj->nacij", w2, unit, unit) * self.inv_norm

        A2 = project_stf_rank2(A2_raw, eye=I3)

        # Equivariant channel-mixed partners for cross-channel nu=2, 3 contractions
        A1_b = torch.matmul(self.mix_a1_b, A1.reshape(B, N, C, 3)).reshape(B, N, C, 3)
        A2_flat = A2.reshape(B, N, C, 9)
        A2_b = torch.matmul(self.mix_a2_b, A2_flat).reshape(B, N, C, 3, 3)
        A2_c = torch.matmul(self.mix_a2_c, A2_flat).reshape(B, N, C, 3, 3)

        # Shared intermediate contractions reused for BOTH nu=3 invariants and equivariant updates
        v1_t2v1 = torch.matmul(A2, A1_b.unsqueeze(-1)).squeeze(-1)  # (B, N, C, 3)
        t2_prod = torch.matmul(A2, A2_b)  # (B, N, C, 3, 3)

        # nu=1, 2, 3 Brauer-trace scalar invariants (strictly O(3) reflection-invariant)
        nu1_s0 = A0
        nu2_s00 = A0 * A0
        nu2_v1v1 = (A1 * A1_b).sum(dim=-1)
        nu2_t2t2 = (A2 * A2_b).sum(dim=(-2, -1))
        nu3_v1t2v1 = (A1 * v1_t2v1).sum(dim=-1)
        nu3_t2cube = (t2_prod * A2_c.transpose(-2, -1)).sum(dim=(-2, -1))
        nu3_s0v1v1 = A0 * (A1 * A1).sum(dim=-1)
        nu3_s0t2t2 = A0 * (A2 * A2).sum(dim=(-2, -1))

        B_scalars = torch.asinh(
            torch.cat(
                [nu1_s0, nu2_s00, nu2_v1v1, nu2_t2t2, nu3_v1t2v1, nu3_t2cube, nu3_s0v1v1, nu3_s0t2t2],
                dim=-1,
            )
        )

        h_new = (h + self.node_mlp(torch.cat([h, B_scalars], dim=-1))) * m.unsqueeze(-1)
        if not self.update_tensors:
            return h_new, V1, T2, B_scalars * m.unsqueeze(-1)

        # nu=1, 2 equivariant vector (1o) update
        v1_s0v1 = A0.unsqueeze(-1) * A1_b
        v1_cat = torch.cat([A1, v1_s0v1, v1_t2v1], dim=2)  # (B, N, 3C, 3)
        dV1 = torch.matmul(self.out_v1, v1_cat)

        # nu=1, 2 equivariant STF rank-2 (2e) update
        t2_s0t2 = A0[..., None, None] * A2_b
        t2_v1v1 = project_stf_rank2(A1.unsqueeze(-1) * A1_b.unsqueeze(-2), eye=I3)
        t2_t2t2 = project_stf_rank2(t2_prod, eye=I3)
        t2_cat = torch.cat([A2, t2_s0t2, t2_v1v1, t2_t2t2], dim=2)  # (B, N, 4C, 3, 3)
        dT2 = torch.matmul(self.out_t2, t2_cat.reshape(B, N, 4 * C, 9)).reshape(B, N, C, 3, 3)

        V1_new = (dV1 if V1 is None else (V1 + dV1)) * m[:, :, None, None]
        T2_new = (dT2 if T2 is None else (T2 + dT2)) * m[:, :, None, None, None]
        return h_new, V1_new, T2_new, B_scalars * m.unsqueeze(-1)


class PlanarMACEPotential(nn.Module):
    """Conservative O(3)-invariant / E(3)-invariant Cartesian Brauer-ACE interatomic potential.

    Predicts total potential energy `E: (B,)` via 2 stacked `PlanarACEBlock` layers (nu=3, 4-body
    per layer, 7-body receptive field across 2 layers) with C^2-smooth polynomial cutoff, and
    exact conservative forces `F = -grad_pos E: (B, N, 3)` via autograd.
    """

    def __init__(
        self,
        num_species: int = 5,
        emb_dim: int = 24,
        num_rbf: int = 20,
        r_max: float = 5.0,
        tensor_channels: int = 6,
        hidden: int = 48,
        radial_basis: str = "gaussian",
    ) -> None:
        super().__init__()
        self.rbf = _build_radial_basis(radial_basis, num_rbf=num_rbf, r_max=r_max, smooth_envelope=True)
        self.species_emb = nn.Embedding(num_species, emb_dim)
        self.species_e0 = nn.Embedding(num_species, 1)

        self.ace1 = PlanarACEBlock(
            emb_dim=emb_dim, num_rbf=num_rbf, tensor_channels=tensor_channels, hidden=hidden, has_prev_tensors=False
        )
        self.ace2 = PlanarACEBlock(
            emb_dim=emb_dim,
            num_rbf=num_rbf,
            tensor_channels=tensor_channels,
            hidden=hidden,
            has_prev_tensors=True,
            update_tensors=False,
        )
        self.readout_1 = nn.Linear(emb_dim + 8 * tensor_channels, 1)
        self.readout_2 = nn.Sequential(
            nn.Linear(emb_dim + 8 * tensor_channels, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 1),
        )

    def energy(
        self,
        pos: torch.Tensor,
        species: torch.Tensor,
        atom_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute total potential energy `E: (B,)`."""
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
        h1, V1, T2, B1 = self.ace1(h, None, None, rbf, cutoff, unit, m, nbr_idx=None)
        h2, _, _, B2 = self.ace2(h1, V1, T2, rbf, cutoff, unit, m, nbr_idx=None)

        e_atom = (
            self.species_e0(species)
            + self.readout_1(torch.cat([h1, B1], dim=-1))
            + self.readout_2(torch.cat([h2, B2], dim=-1))
        ).squeeze(-1) * m
        return e_atom.sum(dim=1)

    def forward(
        self,
        pos: torch.Tensor,
        species: torch.Tensor,
        atom_mask: Optional[torch.Tensor] = None,
        compute_forces: bool = True,
        create_graph: Optional[bool] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Return `(energy: (B,), forces: (B, N, 3))` with exact conservative `F = -dE/dpos`."""
        if not compute_forces:
            return self.energy(pos, species, atom_mask), None
        if create_graph is None:
            create_graph = self.training
        pos_req = pos if pos.requires_grad else pos.detach().requires_grad_(True)
        e = self.energy(pos_req, species, atom_mask)
        (grad_pos,) = torch.autograd.grad(
            e.sum(),
            pos_req,
            create_graph=create_graph,
            retain_graph=create_graph,
        )
        forces = -grad_pos
        if atom_mask is not None:
            forces = forces * atom_mask.to(pos.dtype).unsqueeze(-1)
        return e, forces
