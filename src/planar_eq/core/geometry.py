"""Shared Cartesian geometry primitives (domain-agnostic)."""

from __future__ import annotations

from typing import Tuple

import torch


def compute_pairwise_geometry(
    pos: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute pairwise displacements `(B, N, N, D)`, distances `(B, N, N)`, and unit vectors `(B, N, N, D)`.

    Uses `rsqrt(sq_dist + 1e-12)` so first and second derivatives remain finite on diagonal
    `a == b` without a redundant `clamp` or division kernel.
    """
    diff = pos.unsqueeze(2) - pos.unsqueeze(1)  # r_ab = x_a - x_b
    sq_dist_eps = (diff * diff).sum(dim=-1) + 1e-12
    inv_dist = torch.rsqrt(sq_dist_eps)
    dist = sq_dist_eps * inv_dist
    unit = diff * inv_dist.unsqueeze(-1)
    return diff, dist, unit
