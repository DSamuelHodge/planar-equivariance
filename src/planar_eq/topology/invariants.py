"""Exact classical & quantum topological invariants for closed curves and links."""

from __future__ import annotations

import ctypes
import math
from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch

from planar_eq.quantum.primitives import apply_braid
from planar_eq.topology.cpp_kernels import load_cpp_topology_lib
from planar_eq.topology.frames import right_handed_frame


def exact_closed_gauss_linking(curve_a: torch.Tensor, curve_b: torch.Tensor) -> float:
    """Vectorized exact Klenin-Langowski / Levitt solid-angle Gauss linking number.

    Zero midpoint discretization error and zero Python segment loops: computes all
    `(Na, Nb)` quadrilateral solid angles in one batched tensor pass (chunked over
    `Na` only when `Na * Nb > 65536` to bound peak memory).
    """
    a = curve_a.detach().to(dtype=torch.float64)
    b = curve_b.detach().to(dtype=torch.float64)
    if a.ndim != 2 or a.shape[-1] != 3 or b.ndim != 2 or b.shape[-1] != 3:
        raise ValueError("Expected closed polygons of shape (Na, 3) and (Nb, 3).")
    a1, a2 = a, torch.roll(a, -1, dims=0)
    b1, b2 = b, torch.roll(b, -1, dims=0)
    da = a2 - a1
    db = b2 - b1
    na, nb = a.shape[0], b.shape[0]
    chunk = max(1, min(na, 65536 // max(1, nb)))
    total = 0.0
    for s0 in range(0, na, chunk):
        s1 = min(na, s0 + chunk)
        a1c = a1[s0:s1, None, :]
        a2c = a2[s0:s1, None, :]
        r1 = b1[None, :, :] - a1c
        r2 = b2[None, :, :] - a1c
        r3 = b2[None, :, :] - a2c
        r4 = b1[None, :, :] - a2c
        n1 = torch.linalg.cross(r1, r2, dim=-1)
        n2 = torch.linalg.cross(r2, r3, dim=-1)
        n3 = torch.linalg.cross(r3, r4, dim=-1)
        n4 = torch.linalg.cross(r4, r1, dim=-1)
        n1 = n1 / n1.norm(dim=-1, keepdim=True).clamp(min=1e-15)
        n2 = n2 / n2.norm(dim=-1, keepdim=True).clamp(min=1e-15)
        n3 = n3 / n3.norm(dim=-1, keepdim=True).clamp(min=1e-15)
        n4 = n4 / n4.norm(dim=-1, keepdim=True).clamp(min=1e-15)
        ang = (
            torch.asin((n1 * n2).sum(dim=-1).clamp(-1.0, 1.0))
            + torch.asin((n2 * n3).sum(dim=-1).clamp(-1.0, 1.0))
            + torch.asin((n3 * n4).sum(dim=-1).clamp(-1.0, 1.0))
            + torch.asin((n4 * n1).sum(dim=-1).clamp(-1.0, 1.0))
        )
        cross_ba = torch.linalg.cross(db[None, :, :], da[s0:s1, None, :], dim=-1)
        sgn = torch.sign((cross_ba * r1).sum(dim=-1))
        total += float((ang * sgn).sum().item())
    return total / (4.0 * math.pi)


def exact_closed_gauss_linking_batch(curves_a: torch.Tensor, curves_b: torch.Tensor) -> torch.Tensor:
    """Fully vectorized batched solid-angle Gauss linking number `(K, Na, 3), (K, Nb, 3) -> (K,)`.

    Runs on CPU or CUDA with zero Python loops over particles or segments.
    """
    a = curves_a.detach().to(dtype=torch.float64)
    b = curves_b.detach().to(dtype=torch.float64)
    if a.ndim != 3 or a.shape[-1] != 3 or b.ndim != 3 or b.shape[-1] != 3:
        raise ValueError("Expected batched closed polygons of shape (K, Na, 3) and (K, Nb, 3).")
    if a.shape[0] != b.shape[0]:
        raise ValueError(f"Batch mismatch: {a.shape[0]} vs {b.shape[0]}.")
    a1, a2 = a, torch.roll(a, -1, dims=1)
    b1, b2 = b, torch.roll(b, -1, dims=1)
    da = a2 - a1
    db = b2 - b1
    K, na, nb = a.shape[0], a.shape[1], b.shape[1]
    chunk = max(1, min(na, max(1, 262144 // max(1, K * nb))))
    total = torch.zeros(K, device=a.device, dtype=torch.float64)
    for s0 in range(0, na, chunk):
        s1 = min(na, s0 + chunk)
        a1c = a1[:, s0:s1, None, :]
        a2c = a2[:, s0:s1, None, :]
        r1 = b1[:, None, :, :] - a1c
        r2 = b2[:, None, :, :] - a1c
        r3 = b2[:, None, :, :] - a2c
        r4 = b1[:, None, :, :] - a2c
        n1 = torch.linalg.cross(r1, r2, dim=-1)
        n2 = torch.linalg.cross(r2, r3, dim=-1)
        n3 = torch.linalg.cross(r3, r4, dim=-1)
        n4 = torch.linalg.cross(r4, r1, dim=-1)
        n1 = n1 / n1.norm(dim=-1, keepdim=True).clamp(min=1e-15)
        n2 = n2 / n2.norm(dim=-1, keepdim=True).clamp(min=1e-15)
        n3 = n3 / n3.norm(dim=-1, keepdim=True).clamp(min=1e-15)
        n4 = n4 / n4.norm(dim=-1, keepdim=True).clamp(min=1e-15)
        ang = (
            torch.asin((n1 * n2).sum(dim=-1).clamp(-1.0, 1.0))
            + torch.asin((n2 * n3).sum(dim=-1).clamp(-1.0, 1.0))
            + torch.asin((n3 * n4).sum(dim=-1).clamp(-1.0, 1.0))
            + torch.asin((n4 * n1).sum(dim=-1).clamp(-1.0, 1.0))
        )
        cross_ba = torch.linalg.cross(db[:, None, :, :], da[:, s0:s1, None, :], dim=-1)
        sgn = torch.sign((cross_ba * r1).sum(dim=-1))
        total = total + (ang * sgn).sum(dim=(-2, -1))
    return total / (4.0 * math.pi)


def _kauffman_bracket_jones_from_crossings(
    signs: Sequence[int],
    info: Sequence[dict[str, int]],
    base_pairs: Sequence[Tuple[int, int]],
    n_nodes: int,
    free_loops: int,
    A: complex,
) -> complex:
    """Shared exact Kauffman-bracket state-sum engine for closed knots and multi-component links.

    Uses the compiled `-O3` C++ Union-Find engine when `g++`/`clang++` is available,
    otherwise falls back to a precomputed-table pure-Python engine with flat int tuples
    (zero dict lookups in the `2^c` inner loop).
    """
    A_c = complex(A)
    loop_d = -(A_c * A_c + A_c ** -2)
    n_cr = len(signs)
    if n_cr == 0:
        return loop_d ** max(0, free_loops - 1)

    parent = list(range(n_nodes))

    def _find(qid: int) -> int:
        while parent[qid] != qid:
            parent[qid] = parent[parent[qid]]
            qid = parent[qid]
        return qid

    def _union(x0: int, y0: int) -> None:
        rx, ry = _find(x0), _find(y0)
        if rx != ry:
            parent[rx] = ry

    for a, b in base_pairs:
        _union(a, b)

    # Fast native C++ -O3 path when standard 4*cid layout is used
    cpp_lib = load_cpp_topology_lib()
    if cpp_lib is not None and n_nodes == 4 * n_cr and all(
        info[c]["o_in"] == 4 * c
        and info[c]["o_out"] == 4 * c + 1
        and info[c]["u_in"] == 4 * c + 2
        and info[c]["u_out"] == 4 * c + 3
        for c in range(n_cr)
    ):
        signs_arr = np.asarray(signs, dtype=np.int32)
        bp_arr = np.asarray(parent, dtype=np.int32)
        out_re = ctypes.c_double(0.0)
        out_im = ctypes.c_double(0.0)
        cpp_lib.cpp_kauffman_state_sum_f64(
            signs_arr.ctypes.data, bp_arr.ctypes.data,
            int(n_cr), int(n_nodes), int(free_loops),
            float(A_c.real), float(A_c.imag),
            ctypes.byref(out_re), ctypes.byref(out_im),
        )
        return complex(out_re.value, out_im.value)

    # Pure-Python fallback: precompute power tables + flat integer smoothing tuples
    base_parent = parent[:]
    writhe = sum(signs)
    a_pows = [A_c ** (2 * na - n_cr) for na in range(n_cr + 1)]
    d_pows = [loop_d ** k for k in range(n_nodes + free_loops + 2)]
    cr_ops = [
        (
            signs[cid] < 0,
            info[cid]["o_in"],
            info[cid]["o_out"],
            info[cid]["u_in"],
            info[cid]["u_out"],
        )
        for cid in range(n_cr)
    ]

    total = 0.0 + 0.0j
    for mask in range(1 << n_cr):
        parent[:] = base_parent
        n_a = 0
        for cid, (is_neg, o_in, o_out, u_in, u_out) in enumerate(cr_ops):
            use_a = ((mask >> cid) & 1) == 0
            if use_a:
                n_a += 1
            if is_neg == use_a:
                _union(o_out, u_out)
                _union(o_in, u_in)
            else:
                _union(o_out, u_in)
                _union(o_in, u_out)
        n_loops = free_loops
        for i in range(n_nodes):
            if parent[i] == i:
                n_loops += 1
        total += a_pows[n_a] * d_pows[n_loops - 1]

    return ((-A_c ** 3) ** (-writhe)) * total


def exact_link_jones_state_sum(
    curves: Sequence[torch.Tensor],
    direction: torch.Tensor,
    A: complex,
    eps: float = 1e-9,
    max_crossings: int = 12,
    frame: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
) -> complex:
    """Exact Kauffman-bracket state-sum Jones polynomial `V_L(t)` (`t = A^{-4}`) for closed 3D link(s).

    Vectorizes all 2D segment-pair intersections in `float64` NumPy and evaluates the exact
    state sum via `_kauffman_bracket_jones_from_crossings` (C++ `-O3` when available).
    """
    if len(curves) == 0:
        raise ValueError("Expected at least one closed curve.")
    ref_pts = curves[0].detach().to(dtype=torch.float64)
    if frame is None:
        u, v, d = right_handed_frame(direction.detach().to(dtype=torch.float64, device=ref_pts.device))
    else:
        u = frame[0].detach().to(dtype=torch.float64, device=ref_pts.device)
        v = frame[1].detach().to(dtype=torch.float64, device=ref_pts.device)
        d = frame[2].detach().to(dtype=torch.float64, device=ref_pts.device)
    u_np, v_np, d_np = u.cpu().numpy(), v.cpu().numpy(), d.cpu().numpy()

    comp_ids: List[np.ndarray] = []
    seg_ids: List[np.ndarray] = []
    comp_ns: List[np.ndarray] = []
    comp_segs: List[List[int]] = []
    x0_l, y0_l, z0_l, x1_l, y1_l, z1_l = [], [], [], [], [], []
    offset = 0
    for ci, c_raw in enumerate(curves):
        pts = c_raw.detach().to(dtype=torch.float64, device="cpu")
        if pts.ndim != 2 or pts.shape[-1] != 3:
            raise ValueError(f"Expected closed polygon of shape (N, 3), got {tuple(pts.shape)}.")
        p_np = pts.numpy()
        n = p_np.shape[0]
        px, py, pz = p_np @ u_np, p_np @ v_np, p_np @ d_np
        comp_segs.append(list(range(offset, offset + n)))
        offset += n
        comp_ids.append(np.full(n, ci, dtype=np.int32))
        seg_ids.append(np.arange(n, dtype=np.int32))
        comp_ns.append(np.full(n, n, dtype=np.int32))
        x0_l.append(px)
        y0_l.append(py)
        z0_l.append(pz)
        x1_l.append(np.roll(px, -1))
        y1_l.append(np.roll(py, -1))
        z1_l.append(np.roll(pz, -1))

    ci_a = np.concatenate(comp_ids)
    si_a = np.concatenate(seg_ids)
    ni_a = np.concatenate(comp_ns)
    x0, y0, z0 = np.concatenate(x0_l), np.concatenate(y0_l), np.concatenate(z0_l)
    x1, y1, z1 = np.concatenate(x1_l), np.concatenate(y1_l), np.concatenate(z1_l)
    m = x0.shape[0]

    ii, jj = np.triu_indices(m, k=1)
    same = ci_a[ii] == ci_a[jj]
    diff = np.abs(si_a[ii] - si_a[jj])
    adj = same & ((diff <= 1) | (diff == ni_a[ii] - 1))
    keep = ~adj
    ii, jj = ii[keep], jj[keep]

    ax0, ay0, az0 = x0[ii], y0[ii], z0[ii]
    ax1, ay1, az1 = x1[ii], y1[ii], z1[ii]
    bx0, by0, bz0 = x0[jj], y0[jj], z0[jj]
    bx1, by1, bz1 = x1[jj], y1[jj], z1[jj]
    dax, day = ax1 - ax0, ay1 - ay0
    dbx, dby = bx1 - bx0, by1 - by0
    denom = dax * dby - day * dbx
    safe = np.abs(denom) >= eps
    dx, dy = bx0 - ax0, by0 - ay0
    with np.errstate(divide="ignore", invalid="ignore"):
        inv = np.where(safe, 1.0 / denom, 0.0)
        t_v = (dx * dby - dy * dbx) * inv
        s_v = (dx * day - dy * dax) * inv
    hit = safe & (t_v > eps) & (t_v < 1.0 - eps) & (s_v > eps) & (s_v < 1.0 - eps)
    hidx = np.flatnonzero(hit)

    signs: List[int] = []
    events_by_seg: List[List[Tuple[float, int, str]]] = [[] for _ in range(m)]
    comp_has_cr = [False] * len(curves)

    for k in hidx.tolist():
        i, j = int(ii[k]), int(jj[k])
        t_val, s_val = float(t_v[k]), float(s_v[k])
        za = float(az0[k] + t_val * (az1[k] - az0[k]))
        zb = float(bz0[k] + s_val * (bz1[k] - bz0[k]))
        if abs(za - zb) < 1e-10:
            continue
        orient = float(denom[k])
        cid = len(signs)
        comp_has_cr[int(ci_a[i])] = True
        comp_has_cr[int(ci_a[j])] = True
        if za > zb:
            signs.append(1 if orient > 0.0 else -1)
            events_by_seg[i].append((t_val, cid, "o"))
            events_by_seg[j].append((s_val, cid, "u"))
        else:
            signs.append(1 if (-orient) > 0.0 else -1)
            events_by_seg[j].append((s_val, cid, "o"))
            events_by_seg[i].append((t_val, cid, "u"))
        if len(signs) > max_crossings:
            return complex(float("nan"), float("nan"))

    n_cr = len(signs)
    free_loops = sum(1 for h in comp_has_cr if not h)
    info: List[dict[str, int]] = [
        {"o_in": 4 * c, "o_out": 4 * c + 1, "u_in": 4 * c + 2, "u_out": 4 * c + 3}
        for c in range(n_cr)
    ]
    base_pairs: List[Tuple[int, int]] = []
    for ci, s_list in enumerate(comp_segs):
        if not comp_has_cr[ci]:
            continue
        ev_list: List[Tuple[int, str]] = []
        for s_idx in s_list:
            for _, cid, role in sorted(events_by_seg[s_idx]):
                ev_list.append((cid, role))
        k = len(ev_list)
        for p in range(k):
            c_a, r_a = ev_list[p]
            c_b, r_b = ev_list[(p + 1) % k]
            base_pairs.append((info[c_a][f"{r_a}_out"], info[c_b][f"{r_b}_in"]))

    return _kauffman_bracket_jones_from_crossings(
        signs=signs,
        info=info,
        base_pairs=base_pairs,
        n_nodes=4 * n_cr,
        free_loops=free_loops,
        A=A,
    )


def exact_jones_state_sum(
    points: torch.Tensor,
    direction: torch.Tensor,
    A: complex,
    eps: float = 1e-9,
    max_crossings: int = 12,
    frame: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
) -> complex:
    """Exact Kauffman-bracket state-sum Jones polynomial `V_K(t)` (`t = A^{-4}`) for a closed 3D polygon."""
    return exact_link_jones_state_sum(
        [points],
        direction,
        A,
        eps=eps,
        max_crossings=max_crossings,
        frame=frame,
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
    """Compute the exact categorical quantum trace `Tr((-K)^{x m} B)` of a braid word."""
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
    d_safe = d + torch.where(d.abs() < 1e-8, torch.full_like(d, 1e-8), torch.zeros_like(d))
    twist = (-A ** 3) ** (-writhe)
    return (raw * twist) / d_safe
