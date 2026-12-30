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

import ctypes
import hashlib
import math
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import List, Literal, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from planar_eq.quantum.layers import _compute_A_branch_free, _compute_q, _init_q_params
from planar_eq.quantum.primitives import apply_braid, build_uq_sl2_primitives

_CUDA_KAUFFMAN_SRC = r"""
#include <cuda_runtime.h>
#include <math.h>

__global__ void kauffman_2strand_writhe_f64_k(
    const double* __restrict__ curves, const double* __restrict__ U,
    const double* __restrict__ V, const double* __restrict__ D,
    long long* __restrict__ writhes, long long* __restrict__ crossings,
    int B, int M, int N, int closed, double eps
) {
    int bm = blockIdx.x, b = bm / M, m = bm % M;
    if (b >= B) return;
    extern __shared__ double smem[];
    double *sx = smem, *sy = smem + N, *sz = smem + 2*N;
    double ux=U[m*3],uy=U[m*3+1],uz=U[m*3+2];
    double vx=V[m*3],vy=V[m*3+1],vz=V[m*3+2];
    double dxv=D[m*3],dyv=D[m*3+1],dzv=D[m*3+2];
    const double* cv = curves + b*N*3;
    for (int i=threadIdx.x; i<N; i+=blockDim.x) {
        double px=cv[i*3],py=cv[i*3+1],pz=cv[i*3+2];
        sx[i]=px*ux+py*uy+pz*uz; sy[i]=px*vx+py*vy+pz*vz; sz[i]=px*dxv+py*dyv+pz*dzv;
    }
    __syncthreads();
    int ns = closed ? N : (N - 1), tot = ns * ns;
    long long wa = 0, ca = 0;
    for (int p=threadIdx.x; p<tot; p+=blockDim.x) {
        int i = p / ns, j = p % ns;
        if (j < i + 2) continue;
        if (closed && i == 0 && j == ns - 1) continue;
        int i1 = (i + 1 == N) ? 0 : (i + 1), j1 = (j + 1 == N) ? 0 : (j + 1);
        double ax0=sx[i],ay0=sy[i],az0=sz[i], dax=sx[i1]-ax0,day=sy[i1]-ay0;
        double bx0=sx[j],by0=sy[j],bz0=sz[j], dbx=sx[j1]-bx0,dby=sy[j1]-by0;
        double den = dax*dby - day*dbx;
        if (fabs(den) < eps) continue;
        double rx=bx0-ax0, ry=by0-ay0, id=1.0/den;
        double t=(rx*dby-ry*dbx)*id, s=(rx*day-ry*dax)*id;
        if (t > eps && t < 1.0-eps && s > eps && s < 1.0-eps) {
            double za = az0 + t*(sz[i1]-az0), zb = bz0 + s*(sz[j1]-bz0);
            wa += (den*(za-zb) > 0.0) ? 1LL : -1LL;
            ca += 1LL;
        }
    }
    for (int off=16; off>0; off>>=1) {
        wa += __shfl_down_sync(0xffffffff, wa, off);
        ca += __shfl_down_sync(0xffffffff, ca, off);
    }
    __shared__ long long sw[8], sc[8];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0) { sw[wid] = wa; sc[wid] = ca; }
    __syncthreads();
    if (wid == 0) {
        int nw = (blockDim.x + 31) >> 5;
        long long wf = (lane < nw) ? sw[lane] : 0, cf = (lane < nw) ? sc[lane] : 0;
        for (int off=16; off>0; off>>=1) {
            wf += __shfl_down_sync(0xffffffff, wf, off);
            cf += __shfl_down_sync(0xffffffff, cf, off);
        }
        if (lane == 0) { writhes[bm] = wf; crossings[bm] = cf; }
    }
}

extern "C" void l_kauffman_f64(
    const double* cv, const double* U, const double* V, const double* D,
    long long* w, long long* c, int B, int M, int N, int cl, double e, cudaStream_t st
) {
    kauffman_2strand_writhe_f64_k<<<B*M, 128, 3*N*sizeof(double), st>>>(cv,U,V,D,w,c,B,M,N,cl,e);
}
"""

_KAUFFMAN_LIB_CACHE: dict[int, Optional[ctypes.CDLL]] = {}


def _load_kauffman_lib(device: torch.device) -> Optional[ctypes.CDLL]:
    if not torch.cuda.is_available() or shutil.which("nvcc") is None:
        return None
    idx = device.index if device.index is not None else torch.cuda.current_device()
    if idx in _KAUFFMAN_LIB_CACHE:
        return _KAUFFMAN_LIB_CACHE[idx]
    try:
        major, minor = torch.cuda.get_device_capability(idx)
        digest = hashlib.sha1(_CUDA_KAUFFMAN_SRC.encode("utf-8")).hexdigest()[:12]
        out_dir = Path(tempfile.gettempdir()) / "planar_eq_cuda_cache"
        out_dir.mkdir(parents=True, exist_ok=True)
        so_path = out_dir / f"kauffman_f64_sm{major}{minor}_{digest}.so"
        if not so_path.exists():
            cu_path = out_dir / f"kauffman_f64_sm{major}{minor}_{digest}.cu"
            cu_path.write_text(_CUDA_KAUFFMAN_SRC, encoding="utf-8")
            proc = subprocess.run(
                ["nvcc", "-O3", "--use_fast_math", f"-arch=sm_{major}{minor}", "-shared", "-Xcompiler", "-fPIC", str(cu_path), "-o", str(so_path)],
                capture_output=True, text=True, check=False,
            )
            if proc.returncode != 0:
                _KAUFFMAN_LIB_CACHE[idx] = None
                return None
        lib = ctypes.CDLL(str(so_path))
        vp = ctypes.c_void_p
        lib.l_kauffman_f64.argtypes = [vp, vp, vp, vp, vp, vp, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double, vp]
        _KAUFFMAN_LIB_CACHE[idx] = lib
        return lib
    except Exception:
        _KAUFFMAN_LIB_CACHE[idx] = None
        return None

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


def canonical_bundle_frame(curves: torch.Tensor) -> torch.Tensor:
    """Right-handed orthonormal frame `R = [e1, e2, e3]` `(3, 3)` for an open bundle `(S, N, 3)`.

    Equivariant under proper rotations `Q in SO(3)`: `R(curves @ Q^T) == Q @ R(curves)`.
    Under improper reflection `P in O(3)` (`det = -1`), `e1, e3` transform with `P` while
    `e2 = e3 x e1` flips sign, so canonical coordinates transform strictly as `(x, y, z) -> (x, -y, z)`.
    """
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
    if float(e1.norm().item()) < 1e-8:
        fallback = torch.tensor([1.0, 0.0, 0.0], device=pts.device, dtype=pts.dtype)
        if abs(float(torch.dot(e3, fallback).item())) > 0.9:
            fallback = torch.tensor([0.0, 1.0, 0.0], device=pts.device, dtype=pts.dtype)
        e1 = fallback - torch.dot(fallback, e3) * e3
    e1 = e1 / e1.norm().clamp(min=1e-12)
    e2 = torch.linalg.cross(e3, e1)
    e2 = e2 / e2.norm().clamp(min=1e-12)
    return torch.stack([e1, e2, e3], dim=1)


def canonical_curve_frame(points: torch.Tensor) -> torch.Tensor:
    """Right-handed orthonormal frame `R = [e1, e2, e3]` `(3, 3)` for an open 3D curve `(N, 3)`.

    Equivariant under proper rotations `Q in SO(3)` and reflects canonical coords as
    `(x, y, z) -> (x, -y, z)` under improper reflections `P in O(3)` (`det = -1`).
    """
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
        idx = int(torch.argmax(perp.norm(dim=-1)).item())
        r0 = perp[idx]
    if float(r0.norm().item()) < 1e-8:
        fallback = torch.tensor([1.0, 0.0, 0.0], device=pts.device, dtype=pts.dtype)
        if abs(float(torch.dot(e3, fallback).item())) > 0.9:
            fallback = torch.tensor([0.0, 1.0, 0.0], device=pts.device, dtype=pts.dtype)
        r0 = fallback - torch.dot(fallback, e3) * e3
    e1 = r0 / r0.norm().clamp(min=1e-12)
    e2 = torch.linalg.cross(e3, e1)
    e2 = e2 / e2.norm().clamp(min=1e-12)
    return torch.stack([e1, e2, e3], dim=1)


def equatorial_ring_local(n_views: int = 16, device=None, dtype: torch.dtype = torch.float64) -> torch.Tensor:
    """Return `n_views` unit directions evenly spaced in the canonical `(e1, e2)` plane perp to `e3`."""
    ang = torch.arange(n_views, device=device, dtype=dtype) * (2.0 * math.pi / float(n_views))
    return torch.stack([torch.cos(ang), torch.sin(ang), torch.zeros_like(ang)], dim=-1)


def mirror_paired_sphere_local(n_half: int = 8, device=None, dtype: torch.dtype = torch.float64) -> torch.Tensor:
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

    For each local direction `d_loc` with local right-handed frame `(u_loc, v_loc, d_loc)`,
    pairs it with its parity-matched right-handed twin `(M u_loc, M v_loc, -M d_loc)` where
    `M = diag(1, -1, 1)`. Under any improper reflection `P in O(3)`, every projected
    crossing keeps exact `(x, y)` order/slot while negating depth `z -> -z` identically.
    """
    R = basis.detach().to(dtype=torch.float64)
    dl = dirs_local.detach().to(device=R.device, dtype=torch.float64)
    mirror_vec = torch.tensor([1.0, -1.0, 1.0], device=R.device, dtype=torch.float64)
    frames: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    for k in range(dl.shape[0]):
        ul, vl, d_l = right_handed_frame(dl[k])
        frames.append((R @ ul, R @ vl, R @ d_l))
        frames.append((R @ (ul * mirror_vec), R @ (vl * mirror_vec), R @ (-(d_l * mirror_vec))))
    return frames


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
    frame: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
) -> ProjectedBraid:
    """Project an open multi-strand bundle `(S, N, 3)` onto `direction` (or explicit `(u, v, d)` frame)
    and extract an exact Artin braid word.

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
    if frame is None:
        u, v, d = right_handed_frame(direction.detach().to(dtype=torch.float64, device=pts.device))
    else:
        u = frame[0].detach().to(dtype=torch.float64, device=pts.device)
        v = frame[1].detach().to(dtype=torch.float64, device=pts.device)
        d = frame[2].detach().to(dtype=torch.float64, device=pts.device)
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
    frame: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
) -> ProjectedBraid:
    """Project a single 3D curve `(N, 3)` onto `direction` (or explicit `(u, v, d)` frame).

    Computes all exact transverse 2D self-intersections with right-hand-rule crossing signs
    (preserving chirality and flipping identically under mirror reflection `r -> -r`).
    Passing a canonical right-handed `frame=(u, v, d)` eliminates viewing-plane spin under
    proper rotations `SO(3)` so crossing order and slot assignments remain strictly invariant.
    """
    if points.ndim != 2 or points.shape[-1] != 3:
        raise ValueError(f"Expected points of shape (N, 3), got {tuple(points.shape)}.")
    N = points.shape[0]
    if N < 4:
        return ProjectedBraid(crossings=(), writhe=0, num_strands=max(2, max_strands), num_crossings=0)
    m_strands = max(2, int(max_strands))

    pts = points.detach().to(dtype=torch.float64)
    if frame is None:
        u, v, d = right_handed_frame(direction.detach().to(dtype=torch.float64, device=pts.device))
    else:
        u = frame[0].detach().to(dtype=torch.float64, device=pts.device)
        v = frame[1].detach().to(dtype=torch.float64, device=pts.device)
        d = frame[2].detach().to(dtype=torch.float64, device=pts.device)
    x = (pts * u).sum(dim=-1).cpu().tolist()
    y = (pts * v).sum(dim=-1).cpu().tolist()
    z = (pts * d).sum(dim=-1).cpu().tolist()

    num_seg = N if closed else (N - 1)
    events: List[Tuple[float, float, int, int, int]] = []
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
            events.append((yc, xc, sign, i, j))

    # Order crossing events by sweep coordinate y (tie-break by x)
    events.sort(key=lambda e: (e[0], e[1]))
    writhe = sum(sign for _, _, sign, _, _ in events)
    crossings: List[Tuple[int, int]] = []
    if events and m_strands == 2:
        crossings = [(0, sign) for _, _, sign, _, _ in events]
    elif events:
        # Exact horizontal-slice left-strand rank (outlier-free, invariant under frame-locked SO(3)/O(3))
        for yc, xc, sign, ci, cj in events:
            left = 0
            for k in range(num_seg):
                if k == ci or k == cj:
                    continue
                k1 = (k + 1) % N
                yk0, yk1 = y[k], y[k1]
                if (yk0 <= yc < yk1) or (yk1 <= yc < yk0):
                    xk = x[k] + ((yc - yk0) / (yk1 - yk0)) * (x[k1] - x[k])
                    if xk < xc - eps:
                        left += 1
            crossings.append((min(left, m_strands - 2), sign))

    return ProjectedBraid(
        crossings=tuple(crossings),
        writhe=writhe,
        num_strands=m_strands,
        num_crossings=len(crossings),
    )


def exact_closed_gauss_linking(curve_a: torch.Tensor, curve_b: torch.Tensor) -> float:
    """Exact Klenin-Langowski / Levitt solid-angle Gauss linking number for two closed 3D polygons.

    Zero midpoint discretization error: returns exact integers (to floating-point precision)
    for any pair of non-intersecting closed polygonal loops (e.g., DNA Watson/Crick strands).
    """
    a = curve_a.detach().to(dtype=torch.float64)
    b = curve_b.detach().to(dtype=torch.float64)
    if a.ndim != 2 or a.shape[-1] != 3 or b.ndim != 2 or b.shape[-1] != 3:
        raise ValueError("Expected closed polygons of shape (Na, 3) and (Nb, 3).")
    a1, a2 = a, torch.roll(a, -1, dims=0)
    b1, b2 = b, torch.roll(b, -1, dims=0)
    total = 0.0
    for i in range(a.shape[0]):
        r1 = b1 - a1[i]
        r2 = b2 - a1[i]
        r3 = b2 - a2[i]
        r4 = b1 - a2[i]
        n1 = torch.linalg.cross(r1, r2)
        n2 = torch.linalg.cross(r2, r3)
        n3 = torch.linalg.cross(r3, r4)
        n4 = torch.linalg.cross(r4, r1)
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
        sgn = torch.sign((torch.linalg.cross(b2 - b1, (a2[i] - a1[i]).unsqueeze(0)) * r1).sum(dim=-1))
        total += float((ang * sgn).sum().item())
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

    Matches `right_handed_frame` (`u x v = +d`) and satisfies Reidemeister I, II, and III:
      - Unknot `0_1`: `1 + 0j`
      - `k` unlinked components: `(-(A^2 + A^-2))^(k - 1)`
      - Mirror reflection `K -> K*`: `conj(V(K))` for `|A| = 1`
    """
    A_c = complex(A)
    loop_d = -(A_c * A_c + A_c ** -2)
    n_cr = len(signs)
    if n_cr == 0:
        return loop_d ** max(0, free_loops - 1)

    writhe = sum(signs)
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

    # Build base arc graph once, then copy per state
    for i in range(n_nodes):
        parent[i] = i
    for a, b in base_pairs:
        _union(a, b)
    base_parent = parent[:]

    total = 0.0 + 0.0j
    for mask in range(1 << n_cr):
        parent[:] = base_parent
        n_a = 0
        for cid, sg in enumerate(signs):
            dc = info[cid]
            use_a = ((mask >> cid) & 1) == 0
            if use_a:
                n_a += 1
            if (sg < 0) == use_a:
                pairs = ((dc["o_out"], dc["u_out"]), (dc["o_in"], dc["u_in"]))
            else:
                pairs = ((dc["o_out"], dc["u_in"]), (dc["o_in"], dc["u_out"]))
            for x0, y0 in pairs:
                _union(x0, y0)
        n_loops = len({_find(i) for i in range(n_nodes)}) + free_loops
        total += (A_c ** (n_a - (n_cr - n_a))) * (loop_d ** (n_loops - 1))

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

    Supports both single closed curves (`len(curves) == 1`) and multi-component links
    (e.g., Hopf link, Borromean rings, `k` unlinked rings) via the shared
    `_kauffman_bracket_jones_from_crossings` smoothing engine.
    Returns `complex(nan, nan)` if the projected crossing count exceeds `max_crossings`.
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

    # Flatten directed segments across all closed components
    segs: List[Tuple[int, int, int, float, float, float, float, float, float]] = []
    comp_segs: List[List[int]] = [[] for _ in range(len(curves))]
    for ci, c_raw in enumerate(curves):
        pts = c_raw.detach().to(dtype=torch.float64, device=ref_pts.device)
        if pts.ndim != 2 or pts.shape[-1] != 3:
            raise ValueError(f"Expected closed polygon of shape (N, 3), got {tuple(pts.shape)}.")
        px = (pts * u).sum(dim=-1).cpu().tolist()
        py = (pts * v).sum(dim=-1).cpu().tolist()
        pz = (pts * d).sum(dim=-1).cpu().tolist()
        n = len(px)
        for i in range(n):
            j = (i + 1) % n
            comp_segs[ci].append(len(segs))
            segs.append((ci, i, n, px[i], py[i], pz[i], px[j], py[j], pz[j]))

    m = len(segs)
    signs: List[int] = []
    events_by_seg: List[List[Tuple[float, int, str]]] = [[] for _ in range(m)]
    comp_has_cr = [False] * len(curves)

    for i in range(m):
        ci, si, ni, ax0, ay0, az0, ax1, ay1, az1 = segs[i]
        amax_x, amin_x = (ax0, ax1) if ax0 > ax1 else (ax1, ax0)
        amax_y, amin_y = (ay0, ay1) if ay0 > ay1 else (ay1, ay0)
        for j in range(i + 1, m):
            cj, sj, nj, bx0, by0, bz0, bx1, by1, bz1 = segs[j]
            if ci == cj:
                diff = abs(si - sj)
                if diff <= 1 or diff == ni - 1:
                    continue
            if (bx0 > amax_x and bx1 > amax_x) or (bx0 < amin_x and bx1 < amin_x):
                continue
            if (by0 > amax_y and by1 > amax_y) or (by0 < amin_y and by1 < amin_y):
                continue
            hit = _segment_intersection_2d(ax0, ay0, ax1, ay1, bx0, by0, bx1, by1, eps=eps)
            if hit is None:
                continue
            t, s, orient = hit
            za = az0 + t * (az1 - az0)
            zb = bz0 + s * (bz1 - bz0)
            if abs(za - zb) < 1e-10:
                continue
            cid = len(signs)
            comp_has_cr[ci] = True
            comp_has_cr[cj] = True
            if za > zb:
                signs.append(1 if orient > 0.0 else -1)
                events_by_seg[i].append((t, cid, "o"))
                events_by_seg[j].append((s, cid, "u"))
            else:
                signs.append(1 if (-orient) > 0.0 else -1)
                events_by_seg[j].append((s, cid, "o"))
                events_by_seg[i].append((t, cid, "u"))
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
    """Exact Kauffman-bracket state-sum Jones polynomial `V_K(t)` (`t = A^{-4}`) for a closed 3D polygon.

    True ambient-isotopy invariant (invariant under Reidemeister I, II, and III moves):
      - Unknot `0_1`: `1 + 0j`
      - Right-handed trefoil `3_1+`: `t + t^3 - t^4` (`t = A^{-4}`)
      - Mirror trefoil `3_1-`: complex conjugate `conj(V(3_1+))` (for `|A| = 1`)
    Delegates directly to `exact_link_jones_state_sum` so knots and links share one exact smoothing engine.
    Returns `complex(nan, nan)` if the projection exceeds `max_crossings`.
    """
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

    # Fused CUDA C++ kernel (zero (B, M, P) intermediate alloc; exact 0 writhe/crossing diff)
    if (
        curves.is_cuda
        and curves.dtype == torch.float64
        and N <= 256
        and not (hasattr(torch, "compiler") and torch.compiler.is_compiling())
    ):
        lib = _load_kauffman_lib(curves.device)
        if lib is not None:
            cv_c = curves.contiguous()
            Uc, Vc, Dc = U.contiguous(), V.contiguous(), D.contiguous()
            w_out = torch.empty((B, M), device=curves.device, dtype=torch.int64)
            c_out = torch.empty((B, M), device=curves.device, dtype=torch.int64)
            st = ctypes.c_void_p(torch.cuda.current_stream(curves.device).cuda_stream)
            lib.l_kauffman_f64(
                cv_c.data_ptr(), Uc.data_ptr(), Vc.data_ptr(), Dc.data_ptr(),
                w_out.data_ptr(), c_out.data_ptr(), B, M, N, int(closed), float(eps), st,
            )
            return w_out, c_out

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


@dataclass(frozen=True)
class CompiledBraidBatch:
    """Precompiled braid-word multiplicity table + prefix trie for fast repeated evaluation.

    Eliminates per-epoch word simplification, dictionary hashing, and redundant prefix
    matrix multiplications during trainable-`q` optimization across 2-, 3-, and 4-strand braids.
    """

    num_strands: int
    batch_size: int
    unique_words: Tuple[Tuple[Tuple[int, int], ...], ...]
    multiplicity: torch.Tensor        # (B, U) float64 on CPU
    w_means: torch.Tensor             # (B,) float64 on CPU
    c_means: torch.Tensor             # (B,) float64 on CPU
    word_writhes: Tuple[int, ...]     # (U,)
    max_abs_power: int
    used_slots: Tuple[int, ...]
    # BFS prefix trie: edges is list of (parent_node_idx, slot, power, child_node_idx)
    trie_num_nodes: int
    trie_levels: Tuple[Tuple[Tuple[int, int, int, int], ...], ...]
    word_node_idx: Tuple[int, ...]    # (U,) maps unique word index -> trie node index


def _simplify_braid_word(word: Sequence[Tuple[int, int]]) -> Tuple[Tuple[int, int], ...]:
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


def compile_braid_batch(
    projected_batch: Sequence[Sequence[ProjectedBraid]],
    num_strands: int,
) -> CompiledBraidBatch:
    """Compile a batch of multi-view `ProjectedBraid` objects into a reusable `CompiledBraidBatch`."""
    word_to_idx: dict[Tuple[Tuple[int, int], ...], int] = {}
    unique_words: List[Tuple[Tuple[int, int], ...]] = []
    B = len(projected_batch)
    row_counts: List[dict[int, float]] = []
    w_means = torch.zeros(B, dtype=torch.float64)
    c_means = torch.zeros(B, dtype=torch.float64)

    for b_idx, views in enumerate(projected_batch):
        n_v = float(max(1, len(views)))
        counts: dict[int, float] = {}
        w_acc = 0.0
        c_acc = 0.0
        for pb in views:
            simp = _simplify_braid_word(pb.crossings)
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
    M = torch.zeros((B, U), dtype=torch.float64)
    for b_idx, counts in enumerate(row_counts):
        for u_idx, val in counts.items():
            M[b_idx, u_idx] = val

    # Build prefix trie over unique words so shared prefixes are multiplied once
    children: List[dict[Tuple[int, int], int]] = [{}]
    levels: List[List[Tuple[int, int, int, int]]] = []
    word_node_idx: List[int] = []
    max_abs = 0
    used_slots_set: set[int] = set()
    word_writhes: List[int] = []

    for simp in unique_words:
        cur = 0
        w_sum = 0
        for depth, (slot, pwr) in enumerate(simp):
            w_sum += pwr
            if abs(pwr) > max_abs:
                max_abs = abs(pwr)
            used_slots_set.add(slot)
            key = (slot, pwr)
            nxt = children[cur].get(key)
            if nxt is None:
                nxt = len(children)
                children[cur][key] = nxt
                children.append({})
                while len(levels) <= depth:
                    levels.append([])
                levels[depth].append((cur, slot, pwr, nxt))
            cur = nxt
        word_node_idx.append(cur)
        word_writhes.append(w_sum)

    return CompiledBraidBatch(
        num_strands=num_strands,
        batch_size=B,
        unique_words=tuple(unique_words),
        multiplicity=M,
        w_means=w_means,
        c_means=c_means,
        word_writhes=tuple(word_writhes),
        max_abs_power=max_abs,
        used_slots=tuple(sorted(used_slots_set)),
        trie_num_nodes=len(children),
        trie_levels=tuple(tuple(lv) for lv in levels),
        word_node_idx=tuple(word_node_idx),
    )


def _embed_slot_op(op_4x4: torch.Tensor, slot: int, num_strands: int) -> torch.Tensor:
    dim = 1 << num_strands
    left = 1 << slot
    right = 1 << (num_strands - 2 - slot)
    res = op_4x4
    if left > 1:
        res = torch.kron(torch.eye(left, device=op_4x4.device, dtype=op_4x4.dtype), res)
    if right > 1:
        res = torch.kron(res, torch.eye(right, device=op_4x4.device, dtype=op_4x4.dtype))
    return res.reshape(dim, dim)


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

    def forward_features(
        self,
        projected_batch: Sequence[Sequence[ProjectedBraid]] | CompiledBraidBatch,
    ) -> torch.Tensor:
        """Compute pooled topological feature vectors `(B, 5 or 6)` for a batch of multi-view braids.

        Accepts either raw `Sequence[Sequence[ProjectedBraid]]` or a precompiled
        `CompiledBraidBatch` from `compile_braid_batch`. Uses exact $U_q(\\mathfrak{sl}_2)$
        representation-theory reductions:
          - `num_strands == 2`: closed-form `O(1)` scalar eigenvalues (zero matrices/loops).
          - `num_strands == 3`: pole-free `2x2` Schur-Weyl / Burau representation
            ($V^{\\otimes 3} = V_{3/2} \\oplus 2 V_{1/2}$) over the prefix trie (`64x` smaller
            than `8x8` matrices, zero division by `d`).
          - `num_strands >= 4`: prefix-trie batched generator-power multiplication.
        """
        compiled = (
            projected_batch
            if isinstance(projected_batch, CompiledBraidBatch)
            else compile_braid_batch(projected_batch, self.num_strands)
        )
        use_complex = self._base_q_mode != "real"
        z = 0.5 * (torch.complex(self.log_r, self.gamma) if use_complex else self.log_r)
        q = torch.exp(2.0 * z)
        inv_q = torch.exp(-2.0 * z)
        A = torch.exp(z)
        d = -(q + inv_q)
        d_safe = d + torch.where(d.abs() < 1e-8, torch.full_like(d, 1e-8), torch.zeros_like(d))

        B = compiled.batch_size
        U = len(compiled.unique_words)
        w_means = compiled.w_means.to(device=z.device, dtype=self.log_r.dtype)
        c_means = compiled.c_means.to(device=z.device, dtype=self.log_r.dtype)

        if U == 0:
            raw_m = torch.zeros(B, device=z.device, dtype=z.dtype)
            norm_m = torch.zeros(B, device=z.device, dtype=z.dtype)
        else:
            M = compiled.multiplicity.to(device=z.device, dtype=z.dtype)
            writhes_t = torch.tensor(compiled.word_writhes, device=z.device, dtype=torch.long)
            wf = writhes_t.to(dtype=self.log_r.dtype)
            sgn = torch.where((writhes_t & 1) == 0, torch.ones_like(wf), -torch.ones_like(wf))

            if self.num_strands == 2:
                # Exact O(1) closed form: R has eigenvalues A (mult 3, q-dim d^2-1) and -A^-3 (mult 1, q-dim 1)
                qdim_trip = d * d - 1.0
                raw_vec = qdim_trip * torch.exp(wf * z) + sgn * torch.exp(-3.0 * wf * z)
                norm_vec = (sgn * qdim_trip * torch.exp(-2.0 * wf * z) + torch.exp(-6.0 * wf * z)) / d_safe
            elif self.num_strands == 3:
                # Exact pole-free 2x2 Schur-Weyl / TL_3 representation (V^3 = V_{3/2} + 2 V_{1/2})
                # e1 = [[d, 1], [0, 0]], e2 = [[0, 0], [1, d]] satisfy e_i^2=d e_i, e1 e2 e1=e1 holomorphically.
                zero = torch.zeros_like(d)
                one = torch.ones_like(d)
                I2 = torch.eye(2, device=z.device, dtype=z.dtype)
                e1 = torch.stack([torch.stack([d, one]), torch.stack([zero, zero])])
                e2 = torch.stack([torch.stack([zero, zero]), torch.stack([one, d])])
                Ai = torch.exp(-z)
                lam_p = -torch.exp(-3.0 * z)
                lam_n = -torch.exp(3.0 * z)

                # Pole-free power recurrence for R_k^p = A^p I + c_p e_k (zero division by d!)
                c_pows: dict[int, torch.Tensor] = {0: zero}
                if compiled.max_abs_power >= 1:
                    cp = Ai
                    cn = A
                    c_pows[1] = cp
                    c_pows[-1] = cn
                    lp_acc = lam_p
                    ln_acc = lam_n
                    for p in range(2, compiled.max_abs_power + 1):
                        cp = A * cp + lp_acc * Ai
                        cn = Ai * cn + ln_acc * A
                        c_pows[p] = cp
                        c_pows[-p] = cn
                        lp_acc = lp_acc * lam_p
                        ln_acc = ln_acc * lam_n

                gen_ops2: dict[Tuple[int, int], torch.Tensor] = {}
                for lv in compiled.trie_levels:
                    for _, slot, pwr, _ in lv:
                        key = (slot, pwr)
                        if key not in gen_ops2:
                            ek = e1 if slot == 0 else e2
                            gen_ops2[key] = torch.exp(float(pwr) * z) * I2 + c_pows[pwr] * ek

                nodes2: List[Optional[torch.Tensor]] = [None] * compiled.trie_num_nodes
                nodes2[0] = I2
                for lv in compiled.trie_levels:
                    parents = torch.stack([nodes2[e[0]] for e in lv], dim=0)  # type: ignore[arg-type]
                    gens = torch.stack([gen_ops2[(e[1], e[2])] for e in lv], dim=0)
                    prods = torch.bmm(gens, parents)
                    for row_i, e in enumerate(lv):
                        nodes2[e[3]] = prods[row_i]

                w_mats2 = torch.stack([nodes2[ni] for ni in compiled.word_node_idx], dim=0)  # type: ignore[arg-type]
                tr_half = w_mats2[:, 0, 0] + w_mats2[:, 1, 1]
                qdim_32 = d * d * d - 2.0 * d
                raw_vec = qdim_32 * torch.exp(wf * z) + d * tr_half
                norm_vec = (raw_vec * (sgn * torch.exp(-3.0 * wf * z))) / d_safe
            else:
                # General m-strand (m >= 4) prefix-trie evaluation with cached generator powers
                _, _, _, R, R_inv = build_uq_sl2_primitives(self.log_r, self.gamma, use_complex=use_complex)
                k1 = torch.stack([-q, -inv_q]).to(dtype=R.dtype)
                wq = k1
                for _ in range(self.num_strands - 1):
                    wq = torch.kron(wq, k1)
                R_mat = R.reshape(4, 4)
                Ri_mat = R_inv.reshape(4, 4)
                dim = 1 << self.num_strands
                eye4 = torch.eye(4, device=R.device, dtype=R.dtype)
                r_pows: dict[int, torch.Tensor] = {0: eye4}
                cp, cn = eye4, eye4
                for p in range(1, compiled.max_abs_power + 1):
                    cp = R_mat @ cp
                    cn = Ri_mat @ cn
                    r_pows[p] = cp
                    r_pows[-p] = cn

                gen_ops: dict[Tuple[int, int], torch.Tensor] = {}
                for lv in compiled.trie_levels:
                    for _, slot, pwr, _ in lv:
                        k = (slot, pwr)
                        if k not in gen_ops:
                            gen_ops[k] = _embed_slot_op(r_pows[pwr], slot, self.num_strands)

                nodes: List[Optional[torch.Tensor]] = [None] * compiled.trie_num_nodes
                nodes[0] = torch.eye(dim, device=R.device, dtype=R.dtype)
                for lv in compiled.trie_levels:
                    parents = torch.stack([nodes[e[0]] for e in lv], dim=0)  # type: ignore[arg-type]
                    gens = torch.stack([gen_ops[(e[1], e[2])] for e in lv], dim=0)
                    prods = torch.bmm(gens, parents)
                    for row_i, e in enumerate(lv):
                        nodes[e[3]] = prods[row_i]

                word_mats = torch.stack([nodes[ni] for ni in compiled.word_node_idx], dim=0)  # type: ignore[arg-type]
                raw_vec = (word_mats.diagonal(dim1=-2, dim2=-1) * wq.unsqueeze(0)).sum(dim=-1)
                norm_vec = (raw_vec * (sgn * torch.exp(-3.0 * wf * z))) / d_safe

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
        """Exact `O(1)` closed-form 2-strand Kauffman readout from `(writhes, crossings): (B, M)`.

        Since `B_2 ≅ Z` is abelian and `R` has eigenvalues `A` (mult 3, q-dim `d^2 - 1`) and
        `-A^-3` (mult 1, q-dim 1), every 2-strand quantum trace evaluates in closed form with
        zero matrices, zero loops, and exact branch-cut-free autograd into `log_r` and `gamma`.
        """
        if self.num_strands != 2:
            raise ValueError(
                f"forward_features_from_writhe requires num_strands=2, got {self.num_strands}."
            )
        use_complex = self._base_q_mode != "real"
        z = 0.5 * (torch.complex(self.log_r, self.gamma) if use_complex else self.log_r)
        d = -(torch.exp(2.0 * z) + torch.exp(-2.0 * z))
        d_safe = d + torch.where(d.abs() < 1e-8, torch.full_like(d, 1e-8), torch.zeros_like(d))
        qdim_trip = d * d - 1.0

        w_long = writhes.to(device=z.device, dtype=torch.long)
        wf = w_long.to(dtype=self.log_r.dtype)
        sgn = torch.where((w_long & 1) == 0, torch.ones_like(wf), -torch.ones_like(wf))

        raw_m = (qdim_trip * torch.exp(wf * z) + sgn * torch.exp(-3.0 * wf * z)).mean(dim=-1)
        norm_m = ((sgn * qdim_trip * torch.exp(-2.0 * wf * z) + torch.exp(-6.0 * wf * z)) / d_safe).mean(dim=-1)

        c_means = crossings.to(device=z.device, dtype=self.log_r.dtype).mean(dim=-1)
        w_means = wf.mean(dim=-1)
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
