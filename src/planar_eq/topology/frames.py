"""Viewing grids and SO(3)/O(3)-canonical right-handed frames for braid projection."""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

import torch


def _fallback_perp_unit(axis: torch.Tensor) -> torch.Tensor:
    """Return a deterministic unit vector perpendicular to unit vector `axis`."""
    fallback = torch.tensor([1.0, 0.0, 0.0], device=axis.device, dtype=axis.dtype)
    if abs(float(torch.dot(axis, fallback).item())) > 0.9:
        fallback = torch.tensor([0.0, 1.0, 0.0], device=axis.device, dtype=axis.dtype)
    perp = fallback - torch.dot(fallback, axis) * axis
    return perp / perp.norm().clamp(min=1e-12)


def fibonacci_sphere(
    num_dirs: int = 16,
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float64,
) -> torch.Tensor:
    """Return `num_dirs` near-uniform unit vectors on S^2 of shape `(num_dirs, 3)`.

    When `num_dirs` is even, pairs antipodal directions `(d, -d)` so the spherical
    grid is strictly closed under central inversion `r -> -r`.
    """
    if num_dirs < 1:
        raise ValueError(f"num_dirs must be >= 1, got {num_dirs}.")
    golden = math.pi * (3.0 - math.sqrt(5.0))
    if num_dirs % 2 == 0:
        half = num_dirs // 2
        idx = torch.arange(half, device=device, dtype=dtype)
        y = 1.0 - (idx + 0.5) / float(half)
        radius = torch.sqrt((1.0 - y * y).clamp(min=0.0))
        theta = golden * idx
        d_pos = torch.stack([torch.cos(theta) * radius, y, torch.sin(theta) * radius], dim=-1)
        dirs = torch.cat([d_pos, -d_pos], dim=0)
    else:
        idx = torch.arange(num_dirs, device=device, dtype=dtype)
        y = 1.0 - 2.0 * (idx + 0.5) / float(num_dirs)
        radius = torch.sqrt((1.0 - y * y).clamp(min=0.0))
        theta = golden * idx
        dirs = torch.stack([torch.cos(theta) * radius, y, torch.sin(theta) * radius], dim=-1)
    return dirs / dirs.norm(dim=-1, keepdim=True).clamp(min=1e-12)


def right_handed_frame(direction: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Construct a deterministic right-handed orthonormal basis `(u, v, d)` with `u x v = d`."""
    d = direction / direction.norm().clamp(min=1e-12)
    ref = torch.tensor([0.0, 0.0, 1.0], device=d.device, dtype=d.dtype)
    if abs(float(torch.dot(d, ref).item())) > 0.9:
        ref = torch.tensor([1.0, 0.0, 0.0], device=d.device, dtype=d.dtype)
    u = torch.linalg.cross(ref, d)
    u = u / u.norm().clamp(min=1e-12)
    v = torch.linalg.cross(d, u)
    v = v / v.norm().clamp(min=1e-12)
    return u, v, d


def precompute_right_handed_frames(
    directions: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Vectorized right-handed orthonormal frames ``(U, V, D)`` for ``directions: (M, 3)``.

    Zero host-device ``.item()`` syncs; matches ``right_handed_frame`` identically for every row.
    """
    d = directions / directions.norm(dim=-1, keepdim=True).clamp(min=1e-12)
    z_ref = torch.zeros_like(d)
    z_ref[:, 2] = 1.0
    x_ref = torch.zeros_like(d)
    x_ref[:, 0] = 1.0
    use_x = (d[:, 2].abs() > 0.9).unsqueeze(-1)
    ref = torch.where(use_x, x_ref, z_ref)
    u = torch.linalg.cross(ref, d, dim=-1)
    u = u / u.norm(dim=-1, keepdim=True).clamp(min=1e-12)
    v = torch.linalg.cross(d, u, dim=-1)
    v = v / v.norm(dim=-1, keepdim=True).clamp(min=1e-12)
    return u, v, d


def canonical_bundle_frame(curves: torch.Tensor) -> torch.Tensor:
    """Right-handed orthonormal frame `R = [e1, e2, e3]` `(3, 3)` for an open bundle `(S, N, 3)`."""
    if curves.ndim != 3 or curves.shape[-1] != 3:
        raise ValueError(f"Expected curves of shape (S, N, 3), got {tuple(curves.shape)}.")
    pts = curves.detach().to(dtype=torch.float64)
    cent = pts.mean(dim=(0, 1))
    e3 = pts[:, -1, :].mean(dim=0) - pts[:, 0, :].mean(dim=0)
    if float(e3.norm().item()) < 1e-8:
        _, _, vh = torch.linalg.svd(pts.reshape(-1, 3) - cent, full_matrices=False)
        e3 = vh[0]
    e3 = e3 / e3.norm().clamp(min=1e-12)

    r0 = pts[0, 0, :] - cent
    e1 = r0 - torch.dot(r0, e3) * e3
    if float(e1.norm().item()) < 1e-6:
        rm = pts[0].mean(dim=0) - cent
        e1 = rm - torch.dot(rm, e3) * e3
    e1 = _fallback_perp_unit(e3) if float(e1.norm().item()) < 1e-8 else e1 / e1.norm().clamp(min=1e-12)
    e2 = torch.linalg.cross(e3, e1)
    e2 = e2 / e2.norm().clamp(min=1e-12)
    return torch.stack([e1, e2, e3], dim=1)


def canonical_curve_frame(points: torch.Tensor) -> torch.Tensor:
    """Right-handed orthonormal frame `R = [e1, e2, e3]` `(3, 3)` for an open 3D curve `(N, 3)`."""
    if points.ndim != 2 or points.shape[-1] != 3:
        raise ValueError(f"Expected points of shape (N, 3), got {tuple(points.shape)}.")
    pts = points.detach().to(dtype=torch.float64)
    cent = pts.mean(dim=0)
    pc = pts - cent
    e3 = pts[-1] - pts[0]
    if float(e3.norm().item()) < 1e-8:
        _, _, vh = torch.linalg.svd(pc, full_matrices=False)
        e3 = vh[0]
    e3 = e3 / e3.norm().clamp(min=1e-12)

    r0 = pc[0] - torch.dot(pc[0], e3) * e3
    if float(r0.norm().item()) < 1e-6:
        perp = pc - torch.outer(pc @ e3, e3)
        r0 = perp[int(torch.argmax(perp.norm(dim=-1)).item())]
    e1 = _fallback_perp_unit(e3) if float(r0.norm().item()) < 1e-8 else r0 / r0.norm().clamp(min=1e-12)
    e2 = torch.linalg.cross(e3, e1)
    e2 = e2 / e2.norm().clamp(min=1e-12)
    return torch.stack([e1, e2, e3], dim=1)


def equatorial_ring_local(
    n_views: int = 16,
    device=None,
    dtype: torch.dtype = torch.float64,
) -> torch.Tensor:
    """Return `n_views` unit directions evenly spaced in the canonical `(e1, e2)` plane perp to `e3`."""
    ang = torch.arange(n_views, device=device, dtype=dtype) * (2.0 * math.pi / float(n_views))
    return torch.stack([torch.cos(ang), torch.sin(ang), torch.zeros_like(ang)], dim=-1)


def mirror_paired_sphere_local(
    n_half: int = 8,
    device=None,
    dtype: torch.dtype = torch.float64,
) -> torch.Tensor:
    """Return `2 * n_half` local unit directions symmetric under `(x, y, z) -> (x, -y, z)`."""
    base = fibonacci_sphere(n_half).to(device=device, dtype=dtype)
    mir = base.clone()
    mir[:, 1] = -mir[:, 1]
    return torch.cat([base, mir], dim=0)


def canonical_mirror_paired_frames(
    basis: torch.Tensor,
    dirs_local: torch.Tensor,
) -> List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Build `2 * len(dirs_local)` right-handed `(u, v, d)` triples in canonical frame `basis`.

    Fully vectorized via `precompute_right_handed_frames` + batched matmuls (zero per-view sync).
    """
    R = basis.detach().to(dtype=torch.float64)
    dl = dirs_local.detach().to(device=R.device, dtype=torch.float64)
    ul, vl, d_l = precompute_right_handed_frames(dl)
    mirror_vec = torch.tensor([1.0, -1.0, 1.0], device=R.device, dtype=torch.float64)
    u0 = ul @ R.T
    v0 = vl @ R.T
    d0 = d_l @ R.T
    u1 = (ul * mirror_vec) @ R.T
    v1 = (vl * mirror_vec) @ R.T
    d1 = (-(d_l * mirror_vec)) @ R.T
    frames: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    for k in range(dl.shape[0]):
        frames.append((u0[k], v0[k], d0[k]))
        frames.append((u1[k], v1[k], d1[k]))
    return frames
