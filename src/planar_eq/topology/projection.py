"""Vectorized & native-accelerated (CUDA/C++) 3D-curve and bundle braid projection."""

from __future__ import annotations

import ctypes
import math
from dataclasses import dataclass
from functools import lru_cache
from typing import List, Optional, Tuple

import numpy as np
import torch

from planar_eq.topology.cpp_kernels import load_cpp_topology_lib
from planar_eq.topology.cuda_projection import load_kauffman_lib
from planar_eq.topology.frames import precompute_right_handed_frames, right_handed_frame


@dataclass(frozen=True)
class ProjectedBraid:
    """Result of projecting a 3D curve or multi-strand bundle onto a 2D viewing frame."""

    crossings: Tuple[Tuple[int, int], ...]
    writhe: int
    num_strands: int
    num_crossings: int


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


@lru_cache(maxsize=64)
def _curve_pair_indices(num_seg: int, closed: bool) -> Tuple[np.ndarray, np.ndarray]:
    """Cached non-adjacent segment-pair indices `(ii, jj)` for a single curve."""
    ii, jj = np.triu_indices(num_seg, k=2)
    if closed and num_seg >= 3:
        keep = ~((ii == 0) & (jj == num_seg - 1))
        ii = ii[keep]
        jj = jj[keep]
    return ii, jj


@lru_cache(maxsize=64)
def _bundle_pair_indices(
    num_strands: int,
    num_seg: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Cached cross-strand segment-pair indices `(sa, sb, si, sj)` for a bundle."""
    pa, pb = np.triu_indices(num_strands, k=1)
    n_pairs = len(pa)
    seg_i = np.repeat(np.arange(num_seg, dtype=np.int64), num_seg)
    seg_j = np.tile(np.arange(num_seg, dtype=np.int64), num_seg)
    m = len(seg_i)
    return (
        np.repeat(pa, m),
        np.repeat(pb, m),
        np.tile(seg_i, n_pairs),
        np.tile(seg_j, n_pairs),
    )


def _batched_curve_braids_from_coords(
    X: np.ndarray,
    Y: np.ndarray,
    Z: np.ndarray,
    closed: bool,
    m_strands: int,
    eps: float,
) -> List[ProjectedBraid]:
    """Project `(Q, N)` float64 arrays via C++ `-O3` when available, else zero-fancy-index NumPy."""
    Q, N = X.shape
    empty = ProjectedBraid(crossings=(), writhe=0, num_strands=m_strands, num_crossings=0)
    if N < 4 or Q == 0:
        return [empty] * Q

    # Fast native C++ -O3 path when g++/clang++ is available
    cpp_lib = load_cpp_topology_lib()
    if cpp_lib is not None:
        Xc = np.ascontiguousarray(X, dtype=np.float64)
        Yc = np.ascontiguousarray(Y, dtype=np.float64)
        Zc = np.ascontiguousarray(Z, dtype=np.float64)
        counts = np.empty(Q, dtype=np.int32)
        writhes = np.empty(Q, dtype=np.int32)
        max_tot = max(64, Q * max(16, N))
        for _ in range(3):
            slots_buf = np.empty(max_tot, dtype=np.int32)
            signs_buf = np.empty(max_tot, dtype=np.int32)
            written = cpp_lib.cpp_project_curves_braids_f64(
                Xc.ctypes.data, Yc.ctypes.data, Zc.ctypes.data,
                int(Q), int(N), int(closed), int(m_strands), float(eps),
                counts.ctypes.data, writhes.ctypes.data,
                slots_buf.ctypes.data, signs_buf.ctypes.data, int(max_tot),
            )
            if written >= 0:
                cl = counts.tolist()
                wl = writhes.tolist()
                sl = slots_buf[:written].tolist()
                sgl = signs_buf[:written].tolist()
                out: List[ProjectedBraid] = []
                pos = 0
                for q in range(Q):
                    nc = cl[q]
                    if nc == 0:
                        out.append(empty)
                    else:
                        out.append(
                            ProjectedBraid(
                                crossings=tuple(zip(sl[pos : pos + nc], sgl[pos : pos + nc])),
                                writhe=wl[q],
                                num_strands=m_strands,
                                num_crossings=nc,
                            )
                        )
                        pos += nc
                return out
            max_tot *= 4

    # Vectorized zero-fancy-index NumPy float64 fallback
    if closed:
        X0, X1 = X, np.roll(X, -1, axis=1)
        Y0, Y1 = Y, np.roll(Y, -1, axis=1)
        Z0, Z1 = Z, np.roll(Z, -1, axis=1)
        num_seg = N
    else:
        X0, X1 = X[:, :-1], X[:, 1:]
        Y0, Y1 = Y[:, :-1], Y[:, 1:]
        Z0, Z1 = Z[:, :-1], Z[:, 1:]
        num_seg = N - 1

    ii, jj = _curve_pair_indices(num_seg, closed)
    ax0, ay0 = X0[:, ii], Y0[:, ii]
    dax, day = X1[:, ii] - ax0, Y1[:, ii] - ay0
    bx0, by0 = X0[:, jj], Y0[:, jj]
    dbx, dby = X1[:, jj] - bx0, Y1[:, jj] - by0

    denom = dax * dby - day * dbx
    safe = np.abs(denom) >= eps
    dx, dy = bx0 - ax0, by0 - ay0
    with np.errstate(divide="ignore", invalid="ignore"):
        inv = np.where(safe, 1.0 / denom, 0.0)
        t_v = (dx * dby - dy * dbx) * inv
        s_v = (dx * day - dy * dax) * inv
    hit = safe & (t_v > eps) & (t_v < 1.0 - eps) & (s_v > eps) & (s_v < 1.0 - eps)
    q_idx, p_idx = np.nonzero(hit)
    if q_idx.size == 0:
        return [empty] * Q

    hi, hj = ii[p_idx], jj[p_idx]
    t_h = t_v[q_idx, p_idx]
    s_h = s_v[q_idx, p_idx]
    den_h = denom[q_idx, p_idx]
    za = Z0[q_idx, hi] + t_h * (Z1[q_idx, hi] - Z0[q_idx, hi])
    zb = Z0[q_idx, hj] + s_h * (Z1[q_idx, hj] - Z0[q_idx, hj])
    signs = np.where((den_h * (za - zb)) > 0.0, 1, -1)
    xc = ax0[q_idx, p_idx] + t_h * dax[q_idx, p_idx]
    yc = ay0[q_idx, p_idx] + t_h * day[q_idx, p_idx]

    order = np.lexsort((xc, yc, q_idx))
    q_idx = q_idx[order]
    signs = signs[order]

    H = q_idx.size
    if m_strands == 2:
        slots_l = [0] * H
    else:
        yc = yc[order]
        xc = xc[order]
        hi = hi[order]
        hj = hj[order]
        seg_row = np.arange(num_seg)[None, :]
        max_slot = m_strands - 2
        slots = np.empty(H, dtype=np.int64)
        chunk = 4096
        for start in range(0, H, chunk):
            end = min(H, start + chunk)
            qc = q_idx[start:end]
            ycc = yc[start:end]
            xcc = xc[start:end]
            yk0, yk1 = Y0[qc], Y1[qc]
            y_col = ycc[:, None]
            straddle = ((yk0 <= y_col) & (y_col < yk1)) | ((yk1 <= y_col) & (y_col < yk0))
            straddle &= (seg_row != hi[start:end, None]) & (seg_row != hj[start:end, None])
            if np.any(straddle):
                r_i, k_i = np.nonzero(straddle)
                xk0, xk1 = X0[qc], X1[qc]
                xk = xk0[r_i, k_i] + (
                    (ycc[r_i] - yk0[r_i, k_i]) / (yk1[r_i, k_i] - yk0[r_i, k_i])
                ) * (xk1[r_i, k_i] - xk0[r_i, k_i])
                left_counts = np.bincount(r_i[xk < (xcc[r_i] - eps)], minlength=end - start)
            else:
                left_counts = np.zeros(end - start, dtype=np.int64)
            slots[start:end] = np.minimum(left_counts, max_slot)
        slots_l = slots.tolist()

    signs_l = signs.tolist()
    counts_np = np.bincount(q_idx, minlength=Q)
    offsets = np.zeros(Q + 1, dtype=np.int64)
    np.cumsum(counts_np, out=offsets[1:])
    offs_l = offsets.tolist()

    out = []
    for q in range(Q):
        s0, s1 = offs_l[q], offs_l[q + 1]
        if s0 == s1:
            out.append(empty)
        else:
            out.append(
                ProjectedBraid(
                    crossings=tuple(zip(slots_l[s0:s1], signs_l[s0:s1])),
                    writhe=sum(signs_l[s0:s1]),
                    num_strands=m_strands,
                    num_crossings=s1 - s0,
                )
            )
    return out


def _project_bundle_coords_to_braid(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    eps: float,
) -> ProjectedBraid:
    """Project `(S, N)` float64 bundle arrays via C++ `-O3` when available, else NumPy."""
    S, N = x.shape
    cpp_lib = load_cpp_topology_lib()
    if cpp_lib is not None:
        xc = np.ascontiguousarray(x, dtype=np.float64)
        yc = np.ascontiguousarray(y, dtype=np.float64)
        zc = np.ascontiguousarray(z, dtype=np.float64)
        writhe_c = ctypes.c_int32(0)
        max_cr = max(64, S * N * 2)
        for _ in range(3):
            slots_b = np.empty(max_cr, dtype=np.int32)
            signs_b = np.empty(max_cr, dtype=np.int32)
            nc = cpp_lib.cpp_project_bundle_braid_f64(
                xc.ctypes.data, yc.ctypes.data, zc.ctypes.data,
                int(S), int(N), float(eps),
                ctypes.byref(writhe_c), slots_b.ctypes.data, signs_b.ctypes.data, int(max_cr),
            )
            if nc >= 0:
                if nc == 0:
                    return ProjectedBraid((), 0, S, 0)
                return ProjectedBraid(
                    crossings=tuple(zip(slots_b[:nc].tolist(), signs_b[:nc].tolist())),
                    writhe=int(writhe_c.value),
                    num_strands=S,
                    num_crossings=int(nc),
                )
            max_cr *= 4

    sa, sb, si, sj = _bundle_pair_indices(S, N - 1)
    ax0, ay0 = x[sa, si], y[sa, si]
    dax, day = x[sa, si + 1] - ax0, y[sa, si + 1] - ay0
    bx0, by0 = x[sb, sj], y[sb, sj]
    dbx, dby = x[sb, sj + 1] - bx0, y[sb, sj + 1] - by0

    denom = dax * dby - day * dbx
    safe = np.abs(denom) >= eps
    dx, dy = bx0 - ax0, by0 - ay0
    with np.errstate(divide="ignore", invalid="ignore"):
        inv = np.where(safe, 1.0 / denom, 0.0)
        t_v = (dx * dby - dy * dbx) * inv
        s_v = (dx * day - dy * dax) * inv
    hit = safe & (t_v > eps) & (t_v < 1.0 - eps) & (s_v > eps) & (s_v < 1.0 - eps)
    idx = np.flatnonzero(hit)
    if idx.size == 0:
        return ProjectedBraid(crossings=(), writhe=0, num_strands=S, num_crossings=0)

    ha, hb = sa[idx], sb[idx]
    hi, hj = si[idx], sj[idx]
    t_h, s_h = t_v[idx], s_v[idx]
    za = z[ha, hi] + t_h * (z[ha, hi + 1] - z[ha, hi])
    zb = z[hb, hj] + s_h * (z[hb, hj + 1] - z[hb, hj])
    signs = np.where((denom[idx] * (za - zb)) > 0.0, 1, -1)
    yc = ay0[idx] + t_h * day[idx]

    order_ev = np.argsort(yc, kind="mergesort")
    ha_l = ha[order_ev].tolist()
    hb_l = hb[order_ev].tolist()
    signs_l = signs[order_ev].tolist()

    order = sorted(range(S), key=lambda s_idx: float(x[s_idx, 0]))
    pos = [0] * S
    for k, s_idx in enumerate(order):
        pos[s_idx] = k

    crossings: List[Tuple[int, int]] = []
    writhe = 0
    max_slot = S - 2
    for a, b, sign in zip(ha_l, hb_l, signs_l):
        pa, pb = pos[a], pos[b]
        slot = pa if pa < pb else pb
        if slot > max_slot:
            slot = max_slot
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


def _extract_frame_np(
    direction: torch.Tensor,
    frame: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if frame is None:
        u, v, d = right_handed_frame(direction.detach().to(dtype=torch.float64))
    else:
        u = frame[0].detach().to(dtype=torch.float64)
        v = frame[1].detach().to(dtype=torch.float64)
        d = frame[2].detach().to(dtype=torch.float64)
    return u.cpu().numpy(), v.cpu().numpy(), d.cpu().numpy()


def project_bundle_to_braid(
    curves: torch.Tensor,
    direction: torch.Tensor,
    eps: float = 1e-9,
    frame: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
) -> ProjectedBraid:
    """Project an open multi-strand bundle `(S, N, 3)` onto `direction` (or explicit `(u, v, d)` frame)."""
    if curves.ndim != 3 or curves.shape[-1] != 3:
        raise ValueError(f"Expected curves of shape (S, N, 3), got {tuple(curves.shape)}.")
    S, N, _ = curves.shape
    if S < 2 or N < 2:
        return ProjectedBraid(crossings=(), writhe=0, num_strands=S, num_crossings=0)

    pts = curves.detach().to(dtype=torch.float64, device="cpu").numpy()
    u, v, d = _extract_frame_np(direction, frame)
    bundle_axis = (pts[:, -1, :] - pts[:, 0, :]).mean(axis=0)
    px_ax = float(np.dot(bundle_axis, u))
    py_ax = float(np.dot(bundle_axis, v))
    if math.hypot(px_ax, py_ax) > 1e-8:
        ang = math.atan2(px_ax, py_ax)
        ca, sa = math.cos(ang), math.sin(ang)
        u, v = ca * u - sa * v, sa * u + ca * v
    return _project_bundle_coords_to_braid(pts @ u, pts @ v, pts @ d, eps=eps)


def project_curve_to_braid(
    points: torch.Tensor,
    direction: torch.Tensor,
    closed: bool = True,
    max_strands: int = 3,
    eps: float = 1e-9,
    frame: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
) -> ProjectedBraid:
    """Project a single 3D curve `(N, 3)` onto `direction` (or explicit `(u, v, d)` frame)."""
    if points.ndim != 2 or points.shape[-1] != 3:
        raise ValueError(f"Expected points of shape (N, 3), got {tuple(points.shape)}.")
    m_strands = max(2, int(max_strands))
    if points.shape[0] < 4:
        return ProjectedBraid(crossings=(), writhe=0, num_strands=m_strands, num_crossings=0)

    pts = points.detach().to(dtype=torch.float64, device="cpu").numpy()
    u, v, d = _extract_frame_np(direction, frame)
    return _batched_curve_braids_from_coords(
        (pts @ u)[None, :], (pts @ v)[None, :], (pts @ d)[None, :],
        closed=closed, m_strands=m_strands, eps=eps,
    )[0]


def encode_curve_pool_braids(
    points: torch.Tensor,
    directions: torch.Tensor,
    closed: bool = True,
    max_strands: int = 2,
    eps: float = 1e-9,
    frames: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
) -> List[ProjectedBraid]:
    """Project a single 3D curve `(N, 3)` onto every direction in `directions: (M, 3)`."""
    if points.ndim != 2 or points.shape[-1] != 3:
        raise ValueError(f"Expected points of shape (N, 3), got {tuple(points.shape)}.")
    m_strands = max(2, int(max_strands))
    M = directions.shape[0]
    if points.shape[0] < 4:
        return [ProjectedBraid((), 0, m_strands, 0)] * M
    return encode_curves_pool_braids_batch(
        points.unsqueeze(0), directions, closed=closed, max_strands=m_strands, eps=eps, frames=frames
    )[0]


def encode_curves_pool_braids_batch(
    curves: torch.Tensor,
    directions: torch.Tensor,
    closed: bool = True,
    max_strands: int = 3,
    eps: float = 1e-9,
    frames: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    max_crossings_per_view: int = 64,
) -> List[List[ProjectedBraid]]:
    """Fully batched projection of `(B, N, 3)` curves across `(M, 3)` views (CUDA -> C++ -> NumPy)."""
    if curves.ndim != 3 or curves.shape[-1] != 3:
        raise ValueError(f"Expected curves of shape (B, N, 3), got {tuple(curves.shape)}.")
    B, N, _ = curves.shape
    M = directions.shape[0]
    m_strands = max(2, int(max_strands))
    if B == 0:
        return []
    empty = ProjectedBraid((), 0, m_strands, 0)
    if N < 4:
        return [[empty] * M for _ in range(B)]

    if frames is None:
        U, V, D = precompute_right_handed_frames(
            directions.detach().to(device=curves.device, dtype=torch.float64)
        )
    else:
        U, V, D = (f.detach().to(device=curves.device, dtype=torch.float64) for f in frames)

    # Fast native CUDA m-strand kernel when curves are on GPU (auto-upcasts float32 -> float64)
    if (
        curves.is_cuda
        and curves.dtype in (torch.float32, torch.float64)
        and N <= 256
        and max_crossings_per_view <= 256
        and not (hasattr(torch, "compiler") and torch.compiler.is_compiling())
    ):
        lib = load_kauffman_lib(curves.device)
        if lib is not None:
            Q = B * M
            cv_c = curves.detach().to(dtype=torch.float64).contiguous()
            Uc, Vc, Dc = U.contiguous(), V.contiguous(), D.contiguous()
            st = ctypes.c_void_p(torch.cuda.current_stream(curves.device).cuda_stream)
            cap = int(max_crossings_per_view)
            counts = torch.empty((Q,), device=curves.device, dtype=torch.int32)
            writhes = torch.empty((Q,), device=curves.device, dtype=torch.int32)
            while True:
                slots_t = torch.empty((Q, cap), device=curves.device, dtype=torch.int32)
                signs_t = torch.empty((Q, cap), device=curves.device, dtype=torch.int32)
                lib.l_kauffman_mstrand_f64(
                    cv_c.data_ptr(), Uc.data_ptr(), Vc.data_ptr(), Dc.data_ptr(),
                    counts.data_ptr(), writhes.data_ptr(), slots_t.data_ptr(), signs_t.data_ptr(),
                    B, M, N, int(closed), m_strands, cap, float(eps), st,
                )
                # Pack only the live crossings into contiguous CSR before D2H transfer
                offsets = torch.empty((Q + 1,), device=curves.device, dtype=torch.int32)
                offsets[0] = 0
                torch.cumsum(counts.clamp_min(0), dim=0, out=offsets[1:])
                meta = torch.stack([counts, writhes, offsets[1:]], dim=0).cpu().tolist()
                cl, wl, ends = meta[0], meta[1], meta[2]
                if all(c >= 0 for c in cl):
                    total = ends[-1] if ends else 0
                    if total == 0:
                        return [[empty] * M for _ in range(B)]
                    slots_csr = torch.empty((total,), device=curves.device, dtype=torch.int32)
                    signs_csr = torch.empty((total,), device=curves.device, dtype=torch.int32)
                    lib.l_pack_mstrand_csr_i32(
                        counts.data_ptr(), offsets.data_ptr(),
                        slots_t.data_ptr(), signs_t.data_ptr(),
                        slots_csr.data_ptr(), signs_csr.data_ptr(),
                        Q, cap, st,
                    )
                    csr_host = torch.stack([slots_csr, signs_csr], dim=0).cpu().numpy()
                    sl = csr_host[0].tolist()
                    sg = csr_host[1].tolist()
                    res: List[List[ProjectedBraid]] = []
                    pos = 0
                    for b in range(B):
                        row: List[ProjectedBraid] = []
                        base = b * M
                        for m in range(M):
                            bm = base + m
                            nc = cl[bm]
                            if nc == 0:
                                row.append(empty)
                            else:
                                nxt = pos + nc
                                row.append(
                                    ProjectedBraid(
                                        crossings=tuple(zip(sl[pos:nxt], sg[pos:nxt])),
                                        writhe=wl[bm],
                                        num_strands=m_strands,
                                        num_crossings=nc,
                                    )
                                )
                                pos = nxt
                        res.append(row)
                    return res
                if cap >= 256:
                    break
                cap = min(256, cap * 2)

    c_np = curves.detach().to(dtype=torch.float64, device="cpu").numpy()
    X = np.ascontiguousarray((c_np @ U.cpu().numpy().T).transpose(0, 2, 1).reshape(B * M, N))
    Y = np.ascontiguousarray((c_np @ V.cpu().numpy().T).transpose(0, 2, 1).reshape(B * M, N))
    Z = np.ascontiguousarray((c_np @ D.cpu().numpy().T).transpose(0, 2, 1).reshape(B * M, N))
    flat = _batched_curve_braids_from_coords(X, Y, Z, closed=closed, m_strands=m_strands, eps=eps)
    return [flat[b * M : (b + 1) * M] for b in range(B)]


def encode_bundle_pool_braids(
    curves: torch.Tensor,
    directions: torch.Tensor,
    eps: float = 1e-9,
) -> List[ProjectedBraid]:
    """Project a multi-strand bundle `(S, N, 3)` onto every direction in `directions: (M, 3)`."""
    if curves.ndim != 3 or curves.shape[-1] != 3:
        raise ValueError(f"Expected curves of shape (S, N, 3), got {tuple(curves.shape)}.")
    S, N, _ = curves.shape
    M = directions.shape[0]
    if S < 2 or N < 2:
        return [ProjectedBraid((), 0, S, 0)] * M

    pts = curves.detach().to(dtype=torch.float64, device="cpu").numpy()
    U, V, D = precompute_right_handed_frames(directions.detach().to(dtype=torch.float64))
    U_np = np.ascontiguousarray(U.cpu().numpy(), dtype=np.float64)
    V_np = np.ascontiguousarray(V.cpu().numpy(), dtype=np.float64)
    D_np = np.ascontiguousarray(D.cpu().numpy(), dtype=np.float64)

    # Single batched C++ -O3 call across all M views (zero per-view Python/NumPy loop)
    cpp_lib = load_cpp_topology_lib()
    if cpp_lib is not None:
        pts_c = np.ascontiguousarray(pts, dtype=np.float64)
        counts = np.empty(M, dtype=np.int32)
        writhes = np.empty(M, dtype=np.int32)
        max_tot = max(64, M * S * N)
        empty = ProjectedBraid((), 0, S, 0)
        for _ in range(3):
            slots_buf = np.empty(max_tot, dtype=np.int32)
            signs_buf = np.empty(max_tot, dtype=np.int32)
            written = cpp_lib.cpp_project_bundle_pool_f64(
                pts_c.ctypes.data, U_np.ctypes.data, V_np.ctypes.data, D_np.ctypes.data,
                int(S), int(N), int(M), float(eps),
                counts.ctypes.data, writhes.ctypes.data,
                slots_buf.ctypes.data, signs_buf.ctypes.data, int(max_tot),
            )
            if written >= 0:
                cl = counts.tolist()
                wl = writhes.tolist()
                sl = slots_buf[:written].tolist()
                sg = signs_buf[:written].tolist()
                out_cpp: List[ProjectedBraid] = []
                pos = 0
                for m in range(M):
                    nc = cl[m]
                    if nc == 0:
                        out_cpp.append(empty)
                    else:
                        nxt = pos + nc
                        out_cpp.append(
                            ProjectedBraid(
                                crossings=tuple(zip(sl[pos:nxt], sg[pos:nxt])),
                                writhe=wl[m],
                                num_strands=S,
                                num_crossings=nc,
                            )
                        )
                        pos = nxt
                return out_cpp
            max_tot *= 4

    bundle_axis = (pts[:, -1, :] - pts[:, 0, :]).mean(axis=0)
    out: List[ProjectedBraid] = []
    for m in range(M):
        u, v, d = U_np[m], V_np[m], D_np[m]
        px_ax = float(np.dot(bundle_axis, u))
        py_ax = float(np.dot(bundle_axis, v))
        if math.hypot(px_ax, py_ax) > 1e-8:
            ang = math.atan2(px_ax, py_ax)
            ca, sa = math.cos(ang), math.sin(ang)
            u, v = ca * u - sa * v, sa * u + ca * v
        out.append(_project_bundle_coords_to_braid(pts @ u, pts @ v, pts @ d, eps=eps))
    return out


def encode_bundles_pool_braids_batch(
    bundles: torch.Tensor,
    directions: torch.Tensor,
    eps: float = 1e-9,
    max_crossings_per_view: int = 64,
) -> List[List[ProjectedBraid]]:
    """Fully batched projection of `(B, S, N, 3)` bundles across `(M, 3)` views (CUDA -> C++ -> NumPy)."""
    if bundles.ndim != 4 or bundles.shape[-1] != 3:
        raise ValueError(f"Expected bundles of shape (B, S, N, 3), got {tuple(bundles.shape)}.")
    B, S, N, _ = bundles.shape
    M = directions.shape[0]
    if B == 0:
        return []
    empty = ProjectedBraid((), 0, S, 0)
    if S < 2 or N < 2:
        return [[empty] * M for _ in range(B)]

    U, V, D = precompute_right_handed_frames(
        directions.detach().to(device=bundles.device, dtype=torch.float64)
    )

    # Fast native CUDA batched bundle kernel (auto-upcasts float32 -> float64, CSR D2H transfer)
    if (
        bundles.is_cuda
        and bundles.dtype in (torch.float32, torch.float64)
        and S <= 32
        and S * N <= 512
        and max_crossings_per_view <= 256
        and not (hasattr(torch, "compiler") and torch.compiler.is_compiling())
    ):
        lib = load_kauffman_lib(bundles.device)
        if lib is not None:
            Q = B * M
            b_c = bundles.detach().to(dtype=torch.float64).contiguous()
            Uc, Vc, Dc = U.contiguous(), V.contiguous(), D.contiguous()
            st = ctypes.c_void_p(torch.cuda.current_stream(bundles.device).cuda_stream)
            cap = int(max_crossings_per_view)
            counts = torch.empty((Q,), device=bundles.device, dtype=torch.int32)
            writhes = torch.empty((Q,), device=bundles.device, dtype=torch.int32)
            while True:
                slots_t = torch.empty((Q, cap), device=bundles.device, dtype=torch.int32)
                signs_t = torch.empty((Q, cap), device=bundles.device, dtype=torch.int32)
                lib.l_kauffman_bundle_pool_f64(
                    b_c.data_ptr(), Uc.data_ptr(), Vc.data_ptr(), Dc.data_ptr(),
                    counts.data_ptr(), writhes.data_ptr(), slots_t.data_ptr(), signs_t.data_ptr(),
                    B, S, N, M, cap, float(eps), st,
                )
                offsets = torch.empty((Q + 1,), device=bundles.device, dtype=torch.int32)
                offsets[0] = 0
                torch.cumsum(counts.clamp_min(0), dim=0, out=offsets[1:])
                meta = torch.stack([counts, writhes, offsets[1:]], dim=0).cpu().tolist()
                cl, wl, ends = meta[0], meta[1], meta[2]
                if all(c >= 0 for c in cl):
                    total = ends[-1] if ends else 0
                    if total == 0:
                        return [[empty] * M for _ in range(B)]
                    slots_csr = torch.empty((total,), device=bundles.device, dtype=torch.int32)
                    signs_csr = torch.empty((total,), device=bundles.device, dtype=torch.int32)
                    lib.l_pack_mstrand_csr_i32(
                        counts.data_ptr(), offsets.data_ptr(),
                        slots_t.data_ptr(), signs_t.data_ptr(),
                        slots_csr.data_ptr(), signs_csr.data_ptr(),
                        Q, cap, st,
                    )
                    csr_host = torch.stack([slots_csr, signs_csr], dim=0).cpu().numpy()
                    sl = csr_host[0].tolist()
                    sg = csr_host[1].tolist()
                    res: List[List[ProjectedBraid]] = []
                    pos = 0
                    for b in range(B):
                        row: List[ProjectedBraid] = []
                        base = b * M
                        for m in range(M):
                            bm = base + m
                            nc = cl[bm]
                            if nc == 0:
                                row.append(empty)
                            else:
                                nxt = pos + nc
                                row.append(
                                    ProjectedBraid(
                                        crossings=tuple(zip(sl[pos:nxt], sg[pos:nxt])),
                                        writhe=wl[bm],
                                        num_strands=S,
                                        num_crossings=nc,
                                    )
                                )
                                pos = nxt
                        res.append(row)
                    return res
                if cap >= 256:
                    break
                cap = min(256, cap * 2)

    # Single batched C++ -O3 call across all (B, M) bundles x views
    cpp_lib = load_cpp_topology_lib()
    if cpp_lib is not None:
        pts_c = np.ascontiguousarray(
            bundles.detach().to(dtype=torch.float64, device="cpu").numpy(), dtype=np.float64
        )
        U_np = np.ascontiguousarray(U.cpu().numpy(), dtype=np.float64)
        V_np = np.ascontiguousarray(V.cpu().numpy(), dtype=np.float64)
        D_np = np.ascontiguousarray(D.cpu().numpy(), dtype=np.float64)
        Q = B * M
        counts = np.empty(Q, dtype=np.int32)
        writhes = np.empty(Q, dtype=np.int32)
        max_tot = max(64, Q * S * N)
        for _ in range(3):
            slots_buf = np.empty(max_tot, dtype=np.int32)
            signs_buf = np.empty(max_tot, dtype=np.int32)
            written = cpp_lib.cpp_project_bundles_batch_f64(
                pts_c.ctypes.data, U_np.ctypes.data, V_np.ctypes.data, D_np.ctypes.data,
                int(B), int(S), int(N), int(M), float(eps),
                counts.ctypes.data, writhes.ctypes.data,
                slots_buf.ctypes.data, signs_buf.ctypes.data, int(max_tot),
            )
            if written >= 0:
                cl = counts.tolist()
                wl = writhes.tolist()
                sl = slots_buf[:written].tolist()
                sg = signs_buf[:written].tolist()
                res_cpp: List[List[ProjectedBraid]] = []
                pos = 0
                for b in range(B):
                    row_c: List[ProjectedBraid] = []
                    base = b * M
                    for m in range(M):
                        bm = base + m
                        nc = cl[bm]
                        if nc == 0:
                            row_c.append(empty)
                        else:
                            nxt = pos + nc
                            row_c.append(
                                ProjectedBraid(
                                    crossings=tuple(zip(sl[pos:nxt], sg[pos:nxt])),
                                    writhe=wl[bm],
                                    num_strands=S,
                                    num_crossings=nc,
                                )
                            )
                            pos = nxt
                    res_cpp.append(row_c)
                return res_cpp
            max_tot *= 4

    return [encode_bundle_pool_braids(bundles[b], directions, eps=eps) for b in range(B)]


def encode_curves_2strand_writhe_batch(
    curves: torch.Tensor,
    directions: torch.Tensor,
    closed: bool = False,
    eps: float = 1e-9,
    frames: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fully vectorized 2D crossing/writhe projection across `(B, M)` curves x directions."""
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

    if (
        curves.is_cuda
        and curves.dtype in (torch.float32, torch.float64)
        and N <= 256
        and not (hasattr(torch, "compiler") and torch.compiler.is_compiling())
    ):
        lib = load_kauffman_lib(curves.device)
        if lib is not None:
            cv_c = curves.detach().to(dtype=torch.float64).contiguous()
            Uc = U.detach().to(dtype=torch.float64).contiguous()
            Vc = V.detach().to(dtype=torch.float64).contiguous()
            Dc = D.detach().to(dtype=torch.float64).contiguous()
            w_out = torch.empty((B, M), device=curves.device, dtype=torch.int64)
            c_out = torch.empty((B, M), device=curves.device, dtype=torch.int64)
            st = ctypes.c_void_p(torch.cuda.current_stream(curves.device).cuda_stream)
            lib.l_kauffman_f64(
                cv_c.data_ptr(), Uc.data_ptr(), Vc.data_ptr(), Dc.data_ptr(),
                w_out.data_ptr(), c_out.data_ptr(), B, M, N, int(closed), float(eps), st,
            )
            return w_out, c_out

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
