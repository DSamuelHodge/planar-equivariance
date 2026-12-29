"""Matrix-free Tensor Basis Neural Network (TBNN) for 3D RANS/LES turbulence closure."""

from __future__ import annotations

import torch
import torch.nn as nn

from planar_eq.domains.cfd.realizability import project_realizable, project_symmetric_traceless
from planar_eq.core.layers import MatrixFreePlanarLinear


class InvariantGatedPlanarClosure(nn.Module):
    """Matrix-free O(3)-equivariant turbulence closure mapping `(S, Omega) -> b_ij`.

    Architecture:
      1. `MatrixFreePlanarLinear(4 -> 0)` extracts O(3)-invariant scalars
         (spanning `tr(S^2)`, `tr(Omega^2)`, etc.) without hand-coding invariants.
      2. Soft `log1p` compression stabilizes extreme near-wall strain rates.
      3. An MLP maps invariant scalars -> nonlinear channel gates `g_lin, g_quad`.
      4. `MatrixFreePlanarLinear(2 -> 2)` and `(4 -> 2)` produce equivariant tensor
         basis channels automatically spanning Pope's quadratic integrity basis.
      5. Output is projected onto symmetric, traceless, and (optionally) realizable
         tensors inside the Lumley triangle.
    """

    def __init__(
        self,
        in_channels: int = 2,
        n_invariants: int = 8,
        tensor_channels: int = 4,
        mlp_hidden: int = 32,
        realizable: bool = True,
        realizability_mode: str = "soft_clip",
        prune_syzygies: bool = False,
    ) -> None:
        super().__init__()
        self.tensor_channels = tensor_channels
        self.realizable = realizable
        self.realizability_mode = realizability_mode

        self.invariant_branch = MatrixFreePlanarLinear(
            4,
            0,
            in_channels * in_channels,
            n_invariants,
            dim_n=3,
            group="O(n)",
            prune_syzygies=prune_syzygies,
        )

        self.gate_mlp = nn.Sequential(
            nn.Linear(n_invariants, mlp_hidden),
            nn.SiLU(),
            nn.Linear(mlp_hidden, mlp_hidden),
            nn.SiLU(),
            nn.Linear(mlp_hidden, 2 * tensor_channels),
        )

        self.linear_tensors = MatrixFreePlanarLinear(
            2,
            2,
            in_channels,
            tensor_channels,
            dim_n=3,
            group="O(n)",
            prune_syzygies=prune_syzygies,
        )
        self.quad_tensors = MatrixFreePlanarLinear(
            4,
            2,
            in_channels * in_channels,
            tensor_channels,
            dim_n=3,
            group="O(n)",
            prune_syzygies=prune_syzygies,
        )

    def forward(self, S: torch.Tensor, Omega: torch.Tensor) -> torch.Tensor:
        x = torch.stack([S, Omega], dim=1)  # (B, 2, 3, 3)
        B, C = x.shape[:2]
        # Outer product X ⊗ X: (B, C*C, 3, 3, 3, 3) via flat matmul-free broadcast
        x_flat = x.reshape(B, C, 9)
        x_quad = (x_flat.unsqueeze(2).unsqueeze(-1) * x_flat.unsqueeze(1).unsqueeze(-2)).reshape(
            B, C * C, 3, 3, 3, 3
        )

        inv = self.invariant_branch(x_quad)  # (B, n_invariants)
        inv_scaled = torch.sign(inv) * torch.log1p(inv.abs())
        gates = self.gate_mlp(inv_scaled)
        g_lin, g_quad = gates.chunk(2, dim=-1)

        t_lin = self.linear_tensors(x)
        t_quad = self.quad_tensors(x_quad)

        b_raw = (
            g_lin[:, :, None, None] * t_lin + g_quad[:, :, None, None] * t_quad
        ).sum(dim=1)
        if self.realizable:
            return project_realizable(b_raw, mode=self.realizability_mode)
        return project_symmetric_traceless(b_raw)
