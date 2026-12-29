"""Phase 2: 3D-curve-to-braid projection encoder & differentiable Kauffman-bracket readout.

Positions `planar_eq.quantum` strictly as a **chiral topological ML** readout:
  - Projects 3D curves / multi-strand bundles onto a deterministic Fibonacci sphere
    of right-handed viewing frames `(u, v, d)`.
  - Extracts exact transverse 2D segment crossings with right-hand-rule depth signs
    and writhe (which flip identically under any orientation-reversing mirror reflection).
  - Evaluates the exact categorical quantum trace `Tr_q(B) = Tr((-K)^{x m} B)` and
    writhe-normalized Jones polynomial `V_K(q)` using `build_uq_sl2_primitives(log_r, gamma)`
    and `apply_braid`.
  - Under mirror reflection `r -> -r`, every crossing sign flips (`+1 <-> -1`), which
    is algebraically equivalent to `q <-> q^{-1}` (`gamma <-> -gamma`, `log_r <-> -log_r`).
  - At `q = 1`, `R_check == R_check_inv`, collapsing the braid action to the symmetric
    group and rendering left- vs. right-handed knots indistinguishable.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Literal, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from planar_eq.quantum.layers import _compute_A_branch_free, _compute_q, _init_q_params
from planar_eq.quantum.primitives import apply_braid, build_uq_sl2_primitives

TopoQMode = Literal["real", "unit_circle", "complex", "fixed_1", "fixed_pi3"]


@dataclass(frozen=True)
class ProjectedBraid:
    """Result of projecting a 3D curve or multi-strand bundle onto a 2D viewing frame."""

    crossings: Tuple[Tuple[int, int], ...]
    writhe: int
    num_strands: int
    num_crossings: int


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
        # Positive hemisphere y in (0, 1]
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


def _segment_intersection_2d(
    ax0: float,
    ay0: float,
    ax1: float,
    ay1: float,
    bx0: float,
    by0: float,
    bx1: float,
    by1: float,
    eps: float = 1e-10,
) -> Optional[Tuple[float, float, float]]:
    """Return `(t, s, orient)` if open segments `A` and `B` cross transversely, else `None`."""
    dax = ax1 - ax0
    day = ay1 - ay0
    dbx = bx1 - bx0
    dby = by1 - by0
    denom = dax * dby - day * dbx
    if abs(denom) < eps:
        return None
    dx = bx0 - ax0
    dy = by0 - ay0
    t = (dx * dby - dy * dbx) / denom
    s = (dx * day - dy * dax) / denom
    if eps < t < 1.0 - eps and eps < s < 1.0 - eps:
        return t, s, denom
    return None


def project_bundle_to_braid(
    curves: torch.Tensor,
    direction: torch.Tensor,
    eps: float = 1e-9,
) -> ProjectedBraid:
    """Project an open multi-strand bundle `(S, N, 3)` onto `direction` and extract an exact Artin braid word.

    Strands are ordered initially by their mean lateral `u`-coordinate at the start of the
    bundle and tracked across every pairwise transverse crossing sorted along the sweep axis `v`.
    Under central inversion `curves -> -curves`, every crossing sign and the writhe flip sign.
    """
    if curves.ndim != 3 or curves.shape[-1] != 3:
        raise ValueError(f"Expected curves of shape (S, N, 3), got {tuple(curves.shape)}.")
    S, N, _ = curves.shape
    if S < 2 or N < 2:
        return ProjectedBraid(crossings=(), writhe=0, num_strands=S, num_crossings=0)

    pts = curves.detach().to(dtype=torch.float64)
    u, v, d = right_handed_frame(direction.detach().to(dtype=torch.float64, device=pts.device))
    # Align sweep axis v with mean bundle direction so strands run monotonically forward
    bundle_axis = (pts[:, -1, :] - pts[:, 0, :]).mean(dim=0)
    proj_axis = torch.stack([torch.dot(bundle_axis, u), torch.dot(bundle_axis, v)], dim=0)
    if float(proj_axis.norm().item()) > 1e-8:
        ang = math.atan2(float(proj_axis[0].item()), float(proj_axis[1].item()))
        ca, sa = math.cos(ang), math.sin(ang)
        u_rot = ca * u - sa * v
        v_rot = sa * u + ca * v
        u, v = u_rot, v_rot

    x = (pts * u).sum(dim=-1).cpu().tolist()
    y = (pts * v).sum(dim=-1).cpu().tolist()
    z = (pts * d).sum(dim=-1).cpu().tolist()

    # Find all pairwise transverse crossings between distinct strands
    events: List[Tuple[float, int, int, int]] = []
    for a in range(S):
        for b in range(a + 1, S):
            for i in range(N - 1):
                ax0, ay0, ax1, ay1 = x[a][i], y[a][i], x[a][i + 1], y[a][i + 1]
                amax_x, amin_x = (ax0, ax1) if ax0 > ax1 else (ax1, ax0)
                amax_y, amin_y = (ay0, ay1) if ay0 > ay1 else (ay1, ay0)
                for j in range(N - 1):
                    bx0, by0, bx1, by1 = x[b][j], y[b][j], x[b][j + 1], y[b][j + 1]
                    if bx0 > amax_x and bx1 > amax_x:
                        continue
                    if bx0 < amin_x and bx1 < amin_x:
                        continue
                    if by0 > amax_y and by1 > amax_y:
                        continue
                    if by0 < amin_y and by1 < amin_y:
                        continue
                    hit = _segment_intersection_2d(ax0, ay0, ax1, ay1, bx0, by0, bx1, by1, eps=eps)
                    if hit is None:
                        continue
                    t, s, orient = hit
                    za = z[a][i] + t * (z[a][i + 1] - z[a][i])
                    zb = z[b][j] + s * (z[b][j + 1] - z[b][j])
                    dz = za - zb
                    sign = 1 if (orient * dz) > 0.0 else -1
                    yc = ay0 + t * (ay1 - ay0)
                    events.append((yc, a, b, sign))

    events.sort(key=lambda e: e[0])
    # Track live strand ordering from initial u-positions
    order = sorted(range(S), key=lambda s_idx: x[s_idx][0])
    pos = {s_idx: k for k, s_idx in enumerate(order)}
    crossings: List[Tuple[int, int]] = []
    writhe = 0
    for _, a, b, sign in events:
        pa, pb = pos[a], pos[b]
        # Map crossing to adjacent generator slot (exact when |pa - pb| == 1)
        slot = min(pa, pb)
        if slot >= S - 1:
            slot = S - 2
        crossings.append((slot, sign))
        writhe += sign
        order[pa], order[pb] = order[pb], order[pa]
        pos[a], pos[b] = pb, pa

    return ProjectedBraid(
        crossings=tuple(crossings),
        writhe=writhe,
        num_strands=S,
        num_crossings=len(crossings),
    )


def project_curve_to_braid(
    points: torch.Tensor,
    direction: torch.Tensor,
    closed: bool = True,
    max_strands: int = 3,
    eps: float = 1e-9,
) -> ProjectedBraid:
    """Project a single 3D curve `(N, 3)` onto `direction` and extract signed crossings + writhe.

    Computes all exact transverse 2D self-intersections with right-hand-rule crossing signs
    (preserving chirality and flipping identically under mirror reflection `r -> -r`).
    Maps consecutive crossing events onto a `max_strands`-strand Kauffman braid word
    ordered by curve intersection parameter.
    """
    if points.ndim != 2 or points.shape[-1] != 3:
        raise ValueError(f"Expected points of shape (N, 3), got {tuple(points.shape)}.")
    N = points.shape[0]
    if N < 4:
        return ProjectedBraid(crossings=(), writhe=0, num_strands=max(2, max_strands), num_crossings=0)
    m_strands = max(2, int(max_strands))

    pts = points.detach().to(dtype=torch.float64)
    u, v, d = right_handed_frame(direction.detach().to(dtype=torch.float64, device=pts.device))
    x = (pts * u).sum(dim=-1).cpu().tolist()
    y = (pts * v).sum(dim=-1).cpu().tolist()
    z = (pts * d).sum(dim=-1).cpu().tolist()

    num_seg = N if closed else (N - 1)
    events: List[Tuple[float, float, int]] = []
    for i in range(num_seg):
        i1 = (i + 1) % N
        ax0, ay0, ax1, ay1 = x[i], y[i], x[i1], y[i1]
        amax_x, amin_x = (ax0, ax1) if ax0 > ax1 else (ax1, ax0)
        amax_y, amin_y = (ay0, ay1) if ay0 > ay1 else (ay1, ay0)
        for j in range(i + 2, num_seg):
            if closed and i == 0 and j == num_seg - 1:
                continue
            j1 = (j + 1) % N
            bx0, by0, bx1, by1 = x[j], y[j], x[j1], y[j1]
            if bx0 > amax_x and bx1 > amax_x:
                continue
            if bx0 < amin_x and bx1 < amin_x:
                continue
            if by0 > amax_y and by1 > amax_y:
                continue
            if by0 < amin_y and by1 < amin_y:
                continue
            hit = _segment_intersection_2d(ax0, ay0, ax1, ay1, bx0, by0, bx1, by1, eps=eps)
            if hit is None:
                continue
            t, s, orient = hit
            za = z[i] + t * (z[i1] - z[i])
            zb = z[j] + s * (z[j1] - z[j])
            dz = za - zb
            sign = 1 if (orient * dz) > 0.0 else -1
            xc = ax0 + t * (ax1 - ax0)
            yc = ay0 + t * (ay1 - ay0)
            events.append((yc, xc, sign))

    # Order crossing events by sweep coordinate y (tie-break by x)
    events.sort(key=lambda e: (e[0], e[1]))
    writhe = sum(sign for _, _, sign in events)
    crossings: List[Tuple[int, int]] = []
    if events and m_strands == 2:
        crossings = [(0, sign) for _, _, sign in events]
    elif events:
        # Quantize lateral crossing coordinate xc into adjacent strand slots 0..m_strands-2
        xs = [e[1] for e in events]
        xmin, xmax = min(xs), max(xs)
        span = max(xmax - xmin, 1e-12)
        for _, xc, sign in events:
            slot = int(math.floor(((xc - xmin) / span) * (m_strands - 1)))
            slot = min(max(slot, 0), m_strands - 2)
            crossings.append((slot, sign))

    return ProjectedBraid(
        crossings=tuple(crossings),
        writhe=writhe,
        num_strands=m_strands,
        num_crossings=len(crossings),
    )


def kauffman_quantum_trace(
    word: Sequence[Tuple[int, int]],
    num_strands: int,
    q: torch.Tensor,
    A: torch.Tensor,
    R: torch.Tensor,
    R_inv: torch.Tensor,
    normalize_writhe: bool = True,
) -> torch.Tensor:
    """Compute the exact categorical quantum trace `Tr((-K)^{x m} B)` of a braid word.

    With `normalize_writhe=True`, multiplies by `(-A^3)^{-w} / d` where `w = sum(power)`
    and `d = -(q + q^{-1})`, yielding the exact **Jones polynomial** `V_K(q)` satisfying:
      - `V(unknot) == 1` (for arbitrary Reidemeister-I stabilization)
      - `V(K_mirror, q) == V(K, q^{-1})`
      - At `q = 1`: `R == R_inv`, so `Tr_q(K) == Tr_q(K_mirror)` (chiral collapse).
    """
    if num_strands < 2:
        raise ValueError(f"num_strands must be >= 2, got {num_strands}.")
    dim = 1 << num_strands
    eye = torch.eye(dim, device=R.device, dtype=R.dtype).reshape((dim,) + (2,) * num_strands)
    out = apply_braid(eye, word, R, R_inv).reshape(dim, dim)

    k1 = torch.stack([-q, -1.0 / q]).to(dtype=R.dtype)
    weights = k1
    for _ in range(num_strands - 1):
        weights = torch.kron(weights, k1)
    raw = (weights * out.diagonal()).sum()

    if not normalize_writhe:
        return raw
    writhe = sum(int(p) for _, p in word)
    d = -(q + 1.0 / q).to(dtype=R.dtype)
    # Guard d = 0 (e.g. non-semisimple q = i)
    d_safe = d + torch.where(d.abs() < 1e-8, torch.full_like(d, 1e-8), torch.zeros_like(d))
    twist = (-A ** 3) ** (-writhe)
    return (raw * twist) / d_safe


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


def encode_curves_2strand_writhe_batch(
    curves: torch.Tensor,
    directions: torch.Tensor,
    closed: bool = False,
    eps: float = 1e-9,
    frames: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fully vectorized 2D crossing/writhe projection across ``(B, M)`` curves x directions.

    Args:
        curves:     ``(B, N, 3)`` 3D curves on CPU or CUDA.
        directions: ``(M, 3)`` viewing directions.
        closed:     If True, closes the loop from node ``N-1`` to node ``0``.
        eps:        Transverse intersection tolerance.
        frames:     Optional precomputed ``(U, V, D)`` from ``precompute_right_handed_frames``.

    Returns:
        ``(writhes, crossings)`` integer tensors of shape ``(B, M)`` on ``curves.device``.
    """
    if curves.ndim != 3 or curves.shape[-1] != 3:
        raise ValueError(f"Expected curves of shape (B, N, 3), got {tuple(curves.shape)}.")
    B, N, _ = curves.shape
    M = directions.shape[0]
    if N < 4:
        z = torch.zeros((B, M), device=curves.device, dtype=torch.long)
        return z, z.clone()

    if frames is None:
        U, V, D = precompute_right_handed_frames(
            directions.to(device=curves.device, dtype=curves.dtype)
        )
    else:
        U, V, D = (
            frames[0].to(device=curves.device, dtype=curves.dtype),
            frames[1].to(device=curves.device, dtype=curves.dtype),
            frames[2].to(device=curves.device, dtype=curves.dtype),
        )

    # Project all curves onto all M frames in 3 BLAS matmuls: (B, M, N)
    x = torch.einsum("bni,mi->bmn", curves, U)
    y = torch.einsum("bni,mi->bmn", curves, V)
    z = torch.einsum("bni,mi->bmn", curves, D)

    if closed:
        x0, x1 = x, torch.roll(x, -1, dims=-1)
        y0, y1 = y, torch.roll(y, -1, dims=-1)
        z0, z1 = z, torch.roll(z, -1, dims=-1)
        num_seg = N
    else:
        x0, x1 = x[:, :, :-1], x[:, :, 1:]
        y0, y1 = y[:, :, :-1], y[:, :, 1:]
        z0, z1 = z[:, :, :-1], z[:, :, 1:]
        num_seg = N - 1

    # Segment pair indices (i, j) with j >= i + 2 (excluding wrap-adjacent (0, N-1) when closed)
    ii, jj = torch.triu_indices(num_seg, num_seg, offset=2, device=curves.device)
    if closed:
        keep = ~((ii == 0) & (jj == num_seg - 1))
        ii, jj = ii[keep], jj[keep]

    ax0, ax1 = x0[:, :, ii], x1[:, :, ii]
    ay0, ay1 = y0[:, :, ii], y1[:, :, ii]
    az0, az1 = z0[:, :, ii], z1[:, :, ii]
    bx0, bx1 = x0[:, :, jj], x1[:, :, jj]
    by0, by1 = y0[:, :, jj], y1[:, :, jj]
    bz0, bz1 = z0[:, :, jj], z1[:, :, jj]

    dax, day = ax1 - ax0, ay1 - ay0
    dbx, dby = bx1 - bx0, by1 - by0
    denom = dax * dby - day * dbx
    dx, dy = bx0 - ax0, by0 - ay0
    valid_d = denom.abs() >= eps
    denom_s = torch.where(valid_d, denom, torch.ones_like(denom))
    t = (dx * dby - dy * dbx) / denom_s
    s = (dx * day - dy * dax) / denom_s
    hit = valid_d & (t > eps) & (t < 1.0 - eps) & (s > eps) & (s < 1.0 - eps)

    za = az0 + t * (az1 - az0)
    zb = bz0 + s * (bz1 - bz0)
    sign = torch.where((denom * (za - zb)) > 0.0, 1, -1)
    writhe = (sign * hit.to(sign.dtype)).sum(dim=-1).to(torch.long)
    crossings = hit.sum(dim=-1).to(torch.long)
    return writhe, crossings


def encode_curve_pool_braids(
    points: torch.Tensor,
    directions: torch.Tensor,
    closed: bool = True,
    max_strands: int = 2,
) -> List[ProjectedBraid]:
    """Project a single 3D curve `(N, 3)` onto every direction in `directions: (M, 3)`."""
    return [
        project_curve_to_braid(points, directions[m], closed=closed, max_strands=max_strands)
        for m in range(directions.shape[0])
    ]


def encode_bundle_pool_braids(
    curves: torch.Tensor,
    directions: torch.Tensor,
) -> List[ProjectedBraid]:
    """Project a multi-strand bundle `(S, N, 3)` onto every direction in `directions: (M, 3)`."""
    return [project_bundle_to_braid(curves, directions[m]) for m in range(directions.shape[0])]


class KauffmanBraidReadout(nn.Module):
    """Differentiable Kauffman-bracket / Jones-polynomial readout over projected braids.

    Aggregates per-direction quantum traces `(raw, normalized, writhe-weighted)` across
    a Fibonacci-sphere projection pool, producing a rotation-averaged, chirality-sensitive
    topological feature vector fed to a small classification or regression head.

    Supports `q_mode` in `("real", "unit_circle", "complex", "fixed_1", "fixed_pi3")`:
      - `"fixed_1"`: frozen `q = 1` classical non-chiral ablation baseline.
      - `"fixed_pi3"`: frozen `q = exp(i * pi / 3)` non-adaptive quantum baseline.
      - `"real"`, `"unit_circle"`, `"complex"`: trainable `q = exp(log_r + i * gamma)`.
    """

    def __init__(
        self,
        out_dim: int,
        num_strands: int = 2,
        q_mode: TopoQMode = "unit_circle",
        q_init_r: float = 1.0,
        q_init_gamma: float = 0.7,
        hidden_dim: int = 32,
        include_writhe_feature: bool = False,
        include_head: bool = True,
        dtype: torch.dtype = torch.float64,
    ) -> None:
        super().__init__()
        if q_mode == "fixed_1":
            _init_q_params(self, 1.0, 0.0, "complex", learn_q=False, dtype=dtype)
        elif q_mode == "fixed_pi3":
            _init_q_params(self, 1.0, math.pi / 3.0, "unit_circle", learn_q=False, dtype=dtype)
        else:
            _init_q_params(self, q_init_r, q_init_gamma, q_mode, learn_q=True, dtype=dtype)

        self.q_mode = q_mode
        self.num_strands = num_strands
        self.include_writhe_feature = include_writhe_feature
        # Default 5 features isolate the pure quantum-braid signal (zero explicit writhe leak into q=1):
        # [Re(raw), Im(raw), Re(V), Im(V), mean_crossings] (+ optional mean_writhe).
        self.in_features = 6 if include_writhe_feature else 5
        self.head: Optional[nn.Module] = (
            nn.Sequential(
                nn.Linear(self.in_features, hidden_dim, dtype=dtype),
                nn.SiLU(),
                nn.Linear(hidden_dim, out_dim, dtype=dtype),
            )
            if include_head
            else None
        )
        self._base_q_mode = "complex" if q_mode in ("fixed_1", "complex") else q_mode

    @property
    def q(self) -> torch.Tensor:
        return _compute_q(self.log_r, self.gamma, self._base_q_mode)

    def forward_features(self, projected_batch: Sequence[Sequence[ProjectedBraid]]) -> torch.Tensor:
        """Compute pooled topological feature vectors `(B, 5 or 6)` for a batch of multi-view braids.

        Deduplicates unique braid words across the entire batch (cancelling adjacent
        inverses and combining powers on the same slot while preserving exact writhe),
        evaluates each unique quantum trace once, and aggregates via a single matmul.
        """
        use_complex = self._base_q_mode != "real"
        q, _, _, R, R_inv = build_uq_sl2_primitives(self.log_r, self.gamma, use_complex=use_complex)
        A = _compute_A_branch_free(self.log_r, self.gamma, use_complex=use_complex)
        d = -(q + 1.0 / q).to(dtype=R.dtype)
        d_safe = d + torch.where(d.abs() < 1e-8, torch.full_like(d, 1e-8), torch.zeros_like(d))

        def _simplify(word: Sequence[Tuple[int, int]]) -> Tuple[Tuple[int, int], ...]:
            stack: List[Tuple[int, int]] = []
            for slot, pwr in word:
                p = int(pwr)
                if p == 0:
                    continue
                if stack and stack[-1][0] == slot:
                    np = stack[-1][1] + p
                    if np == 0:
                        stack.pop()
                    else:
                        stack[-1] = (slot, np)
                else:
                    stack.append((slot, p))
            return tuple(stack)

        # Build multiplicity matrix M: (B, U) over unique simplified words
        word_to_idx: dict[Tuple[Tuple[int, int], ...], int] = {}
        unique_words: List[Tuple[Tuple[int, int], ...]] = []
        B = len(projected_batch)
        row_counts: List[dict[int, float]] = []
        w_means = torch.zeros(B, device=R.device, dtype=self.log_r.dtype)
        c_means = torch.zeros(B, device=R.device, dtype=self.log_r.dtype)

        for b_idx, views in enumerate(projected_batch):
            n_v = float(max(1, len(views)))
            counts: dict[int, float] = {}
            w_acc = 0.0
            c_acc = 0.0
            for pb in views:
                simp = _simplify(pb.crossings)
                u_idx = word_to_idx.get(simp)
                if u_idx is None:
                    u_idx = len(unique_words)
                    word_to_idx[simp] = u_idx
                    unique_words.append(simp)
                counts[u_idx] = counts.get(u_idx, 0.0) + (1.0 / n_v)
                w_acc += float(pb.writhe)
                c_acc += float(pb.num_crossings)
            row_counts.append(counts)
            w_means[b_idx] = w_acc / n_v
            c_means[b_idx] = c_acc / n_v

        U = len(unique_words)
        if U == 0:
            raw_m = torch.zeros(B, device=R.device, dtype=R.dtype)
            norm_m = torch.zeros(B, device=R.device, dtype=R.dtype)
        else:
            M = torch.zeros((B, U), device=R.device, dtype=R.dtype)
            for b_idx, counts in enumerate(row_counts):
                for u_idx, val in counts.items():
                    M[b_idx, u_idx] = val

            raw_list = []
            norm_list = []
            # For 2-strand braids, reuse incremental R powers instead of re-applying from scratch
            if self.num_strands == 2:
                # Every simplified word is either () or ((0, k),)
                tr_map: dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
                max_abs = max((abs(w[0][1]) for w in unique_words if w), default=0)
                k1 = torch.stack([-q, -1.0 / q]).to(dtype=R.dtype)
                wq = torch.kron(k1, k1)
                R_mat = R.reshape(4, 4)
                Ri_mat = R_inv.reshape(4, 4)
                eye4 = torch.eye(4, device=R.device, dtype=R.dtype)
                tr_map[0] = ((wq * eye4.diagonal()).sum(), (wq * eye4.diagonal()).sum() / d_safe)
                cur_p = eye4
                cur_n = eye4
                for step in range(1, max_abs + 1):
                    cur_p = R_mat @ cur_p
                    rp = (wq * cur_p.diagonal()).sum()
                    tr_map[step] = (rp, (rp * ((-A ** 3) ** (-step))) / d_safe)
                    cur_n = Ri_mat @ cur_n
                    rn = (wq * cur_n.diagonal()).sum()
                    tr_map[-step] = (rn, (rn * ((-A ** 3) ** step)) / d_safe)
                for simp in unique_words:
                    k_pow = simp[0][1] if simp else 0
                    r_t, n_t = tr_map[k_pow]
                    raw_list.append(r_t)
                    norm_list.append(n_t)
            else:
                for simp in unique_words:
                    raw_t = kauffman_quantum_trace(
                        simp, self.num_strands, q, A, R, R_inv, normalize_writhe=False
                    )
                    writhe = sum(int(p) for _, p in simp)
                    norm_t = (raw_t * ((-A ** 3) ** (-writhe))) / d_safe
                    raw_list.append(raw_t)
                    norm_list.append(norm_t)

            raw_vec = torch.stack(raw_list, dim=0)
            norm_vec = torch.stack(norm_list, dim=0)
            raw_m = M @ raw_vec
            norm_m = M @ norm_vec

        if torch.is_complex(raw_m):
            cols = [raw_m.real, raw_m.imag, norm_m.real, norm_m.imag, c_means]
        else:
            z0 = torch.zeros_like(raw_m)
            cols = [raw_m, z0, norm_m, z0, c_means]
        if self.include_writhe_feature:
            cols.append(w_means)
        return torch.stack(cols, dim=-1)

    def forward_features_from_writhe(
        self,
        writhes: torch.Tensor,
        crossings: torch.Tensor,
    ) -> torch.Tensor:
        """Vectorized 2-strand Kauffman readout directly from ``(writhes, crossings): (B, M)``.

        Since ``B_2 ≅ Z`` is abelian, every simplified 2-strand braid word is uniquely
        determined by its integer writhe. Zero Python dicts or per-curve loops; preserves
        exact autograd into ``log_r`` and ``gamma``.
        """
        if self.num_strands != 2:
            raise ValueError(
                f"forward_features_from_writhe requires num_strands=2, got {self.num_strands}."
            )
        use_complex = self._base_q_mode != "real"
        q, _, _, R, R_inv = build_uq_sl2_primitives(self.log_r, self.gamma, use_complex=use_complex)
        A = _compute_A_branch_free(self.log_r, self.gamma, use_complex=use_complex)
        d = -(q + 1.0 / q).to(dtype=R.dtype)
        d_safe = d + torch.where(d.abs() < 1e-8, torch.full_like(d, 1e-8), torch.zeros_like(d))

        w_long = writhes.to(device=R.device, dtype=torch.long)
        max_abs = int(w_long.abs().max().item()) if w_long.numel() > 0 else 0

        k1 = torch.stack([-q, -1.0 / q]).to(dtype=R.dtype)
        wq = torch.kron(k1, k1)
        R_mat = R.reshape(4, 4)
        Ri_mat = R_inv.reshape(4, 4)
        eye4 = torch.eye(4, device=R.device, dtype=R.dtype)

        tr0 = (wq * eye4.diagonal()).sum()
        pos_raw = [tr0]
        pos_nrm = [tr0 / d_safe]
        neg_raw: List[torch.Tensor] = []
        neg_nrm: List[torch.Tensor] = []
        cur_p = eye4
        cur_n = eye4
        tw_p = (-A ** 3) ** (-1)
        tw_n = (-A ** 3)
        acc_tw_p = torch.ones_like(tw_p)
        acc_tw_n = torch.ones_like(tw_n)
        for _ in range(1, max_abs + 1):
            cur_p = R_mat @ cur_p
            acc_tw_p = acc_tw_p * tw_p
            rp = (wq * cur_p.diagonal()).sum()
            pos_raw.append(rp)
            pos_nrm.append((rp * acc_tw_p) / d_safe)

            cur_n = Ri_mat @ cur_n
            acc_tw_n = acc_tw_n * tw_n
            rn = (wq * cur_n.diagonal()).sum()
            neg_raw.append(rn)
            neg_nrm.append((rn * acc_tw_n) / d_safe)

        raw_tbl = torch.stack(list(reversed(neg_raw)) + pos_raw, dim=0)
        nrm_tbl = torch.stack(list(reversed(neg_nrm)) + pos_nrm, dim=0)
        idx = w_long + max_abs
        raw_m = raw_tbl[idx].mean(dim=-1)
        norm_m = nrm_tbl[idx].mean(dim=-1)

        c_means = crossings.to(device=R.device, dtype=self.log_r.dtype).mean(dim=-1)
        w_means = w_long.to(dtype=self.log_r.dtype).mean(dim=-1)
        if torch.is_complex(raw_m):
            cols = [raw_m.real, raw_m.imag, norm_m.real, norm_m.imag, c_means]
        else:
            z0 = torch.zeros_like(raw_m)
            cols = [raw_m, z0, norm_m, z0, c_means]
        if self.include_writhe_feature:
            cols.append(w_means)
        return torch.stack(cols, dim=-1)

    def forward_curves_2strand(
        self,
        curves: torch.Tensor,
        directions: torch.Tensor,
        closed: bool = False,
        eps: float = 1e-9,
        frames: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    ) -> torch.Tensor:
        """End-to-end vectorized 2-strand curve projection + Kauffman feature readout."""
        writhes, crossings = encode_curves_2strand_writhe_batch(
            curves, directions, closed=closed, eps=eps, frames=frames
        )
        return self.forward_features_from_writhe(writhes, crossings)

    def forward(self, projected_batch: Sequence[Sequence[ProjectedBraid]]) -> torch.Tensor:
        return self.head(self.forward_features(projected_batch))
