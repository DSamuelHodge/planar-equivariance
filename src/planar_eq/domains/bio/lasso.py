"""Vectorized lasso-peptide geometric steric-clash energy helpers (e.g., Microcin J25 / 1Q71)."""

from __future__ import annotations

from functools import lru_cache
from typing import Optional, Tuple

import torch
import torch.nn.functional as F


@lru_cache(maxsize=32)
def _nonadj_pair_indices_cached(
    n_total: int,
    n_ring: int,
    device_type: str,
    device_index: Optional[int],
) -> Tuple[torch.Tensor, torch.Tensor]:
    dev = torch.device(device_type, device_index) if device_index is not None else torch.device(device_type)
    ii, jj = torch.triu_indices(n_total, n_total, offset=2, device=dev)
    keep = ~(((ii == 0) & (jj == n_ring - 1)) | ((ii == n_ring - 1) & (jj == n_ring)))
    return ii[keep], jj[keep]


def seg_seg_dist_batch(
    p1: torch.Tensor,
    p2: torch.Tensor,
    q1: torch.Tensor,
    q2: torch.Tensor,
    eps: float = 1e-12,
) -> torch.Tensor:
    """Exact vectorized minimum Euclidean distance between 3D segments `(p1, p2)` and `(q1, q2)`.

    Matches branch-for-branch Ericson's segment-segment closest-point algorithm across
    arbitrary broadcastable shapes `(..., 3)` with zero Python loops.
    """
    d1 = p2 - p1
    d2 = q2 - q1
    r = p1 - q1
    a = (d1 * d1).sum(dim=-1)
    e = (d2 * d2).sum(dim=-1)
    f = (d2 * r).sum(dim=-1)
    c = (d1 * r).sum(dim=-1)
    b = (d1 * d2).sum(dim=-1)

    a_small = a <= eps
    e_small = e <= eps
    a_safe = torch.where(a_small, torch.ones_like(a), a)
    e_safe = torch.where(e_small, torch.ones_like(e), e)

    denom = a * e - b * b
    denom_pos = denom > eps
    denom_safe = torch.where(denom_pos, denom, torch.ones_like(denom))

    s_gen = torch.where(denom_pos, ((b * f - c * e) / denom_safe).clamp(0.0, 1.0), torch.zeros_like(a))
    t_raw = (b * s_gen + f) / e_safe
    t_lt0 = t_raw < 0.0
    t_gt1 = t_raw > 1.0
    s_gen = torch.where(t_lt0, (-c / a_safe).clamp(0.0, 1.0), s_gen)
    s_gen = torch.where(t_gt1, ((b - c) / a_safe).clamp(0.0, 1.0), s_gen)
    t_gen = t_raw.clamp(0.0, 1.0)

    s = torch.where(a_small, torch.zeros_like(a), torch.where(e_small, (-c / a_safe).clamp(0.0, 1.0), s_gen))
    t = torch.where(
        a_small & e_small,
        torch.zeros_like(e),
        torch.where(
            a_small,
            (f / e_safe).clamp(0.0, 1.0),
            torch.where(e_small, torch.zeros_like(e), t_gen),
        ),
    )
    diff = (p1 + s.unsqueeze(-1) * d1) - (q1 + t.unsqueeze(-1) * d2)
    return torch.linalg.norm(diff, dim=-1)


def steric_energy_batch_ang(
    coords_ang: torch.Tensor,
    *,
    n_ring: int = 8,
    d_safe: float = 2.45,
    d_node_safe: float = 2.25,
    ring_gap_soft: float = 6.8,
    compute_dtype: torch.dtype = torch.float64,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Vectorized `(E_steric, E_node, E_ring)` continuous penalties for lasso peptides `(K, N, 3)` in Å.

    Exact vectorized match to `benchmarks/exp_1q71_smc_ablation.py::_steric_energy_batch_ang`,
    running on CPU or CUDA with zero Python loops.
    """
    if coords_ang.ndim != 3 or coords_ang.shape[-1] != 3:
        raise ValueError(f"Expected coords_ang of shape (K, N, 3), got {tuple(coords_ang.shape)}.")
    out_dtype = coords_ang.dtype
    pts = coords_ang.to(dtype=compute_dtype)
    n_total = pts.shape[1]
    ring = pts[:, :n_ring]
    tail = pts[:, n_ring:]

    # Ring closure soft penalty
    rg = torch.linalg.norm(ring[:, -1] - ring[:, 0], dim=-1)
    e_ring = F.relu((rg - ring_gap_soft) / 1.5).pow(2)

    # Tail-edge (k=1..n_tail-2) vs ring-edge (i=0..n_ring-1) continuous steric barrier
    if tail.shape[1] >= 3 and n_ring >= 2:
        q1 = tail[:, 1:-1].unsqueeze(2)  # (K, Nt, 1, 3)
        q2 = tail[:, 2:].unsqueeze(2)    # (K, Nt, 1, 3)
        p1 = ring.unsqueeze(1)           # (K, 1, Nr, 3)
        p2 = torch.roll(ring, -1, dims=1).unsqueeze(1)  # (K, 1, Nr, 3)
        d_tr = seg_seg_dist_batch(p1, p2, q1, q2)
        e_steric = F.relu((d_safe - d_tr) / d_safe).pow(2).sum(dim=(-2, -1))
    else:
        e_steric = torch.zeros(pts.shape[0], device=pts.device, dtype=compute_dtype)

    # Non-adjacent node-node soft repulsion (excludes ring closure (0, n_ring-1) and junction (n_ring-1, n_ring))
    ii, jj = _nonadj_pair_indices_cached(n_total, n_ring, pts.device.type, pts.device.index)
    d_nn = torch.linalg.norm(pts[:, ii] - pts[:, jj], dim=-1)
    e_node = F.relu((d_node_safe - d_nn) / d_node_safe).pow(2).sum(dim=-1)

    return e_steric.to(out_dtype), e_node.to(out_dtype), e_ring.to(out_dtype)
