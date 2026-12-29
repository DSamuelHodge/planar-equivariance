"""Shared 3D Cartesian geometry primitives (domain-agnostic)."""

from __future__ import annotations

from typing import Tuple

import torch


def compute_pairwise_geometry(
    pos: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute pairwise displacements `(B, N, N, 3)`, distances `(B, N, N)`, and unit vectors `(B, N, N, 3)`.

    Uses `sqrt(sq_dist + 1e-12)` so first and second derivatives remain finite on diagonal `a == b`.
    """
    diff = pos.unsqueeze(2) - pos.unsqueeze(1)  # r_ab = x_a - x_b
    sq_dist = (diff * diff).sum(dim=-1)
    dist = torch.sqrt(sq_dist + 1e-12)
    unit = diff / dist.unsqueeze(-1).clamp(min=1e-6)
    return diff, dist, unit
