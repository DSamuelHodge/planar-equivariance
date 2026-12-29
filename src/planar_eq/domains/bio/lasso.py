"""Vectorized lasso-peptide geometric steric-clash energy helpers (e.g., Microcin J25 / 1Q71)."""

from __future__ import annotations

import ctypes
import hashlib
import shutil
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path
from typing import Optional, Tuple

import torch
import torch.nn.functional as F

_CUDA_STERIC_SRC = r"""
#include <cuda_runtime.h>
#include <math.h>

__device__ __forceinline__ float seg_seg_dist_f32(
    float p1x,float p1y,float p1z,float p2x,float p2y,float p2z,
    float q1x,float q1y,float q1z,float q2x,float q2y,float q2z
) {
    float d1x=p2x-p1x,d1y=p2y-p1y,d1z=p2z-p1z;
    float d2x=q2x-q1x,d2y=q2y-q1y,d2z=q2z-q1z;
    float rx=p1x-q1x,ry=p1y-q1y,rz=p1z-q1z;
    float a=d1x*d1x+d1y*d1y+d1z*d1z, e=d2x*d2x+d2y*d2y+d2z*d2z, f=d2x*rx+d2y*ry+d2z*rz;
    float s=0.f, t=0.f;
    if (a<=1e-12f && e<=1e-12f) { s=0.f; t=0.f; }
    else if (a<=1e-12f) { t=fminf(1.f, fmaxf(0.f, f/e)); }
    else {
        float c=d1x*rx+d1y*ry+d1z*rz;
        if (e<=1e-12f) { s=fminf(1.f, fmaxf(0.f, -c/a)); }
        else {
            float b=d1x*d2x+d1y*d2y+d1z*d2z, den=a*e-b*b;
            s = (den>1e-12f) ? fminf(1.f, fmaxf(0.f, (b*f-c*e)/den)) : 0.f;
            t = (b*s + f)/e;
            if (t<0.f) { t=0.f; s=fminf(1.f, fmaxf(0.f, -c/a)); }
            else if (t>1.f) { t=1.f; s=fminf(1.f, fmaxf(0.f, (b-c)/a)); }
        }
    }
    float dx=(p1x+s*d1x)-(q1x+t*d2x), dy=(p1y+s*d1y)-(q1y+t*d2y), dz=(p1z+s*d1z)-(q1z+t*d2z);
    return sqrtf(dx*dx+dy*dy+dz*dz);
}

__global__ void steric_1q71_k(
    const float* __restrict__ coords, float* __restrict__ es_o, float* __restrict__ en_o, float* __restrict__ er_o,
    int K, float d_safe, float d_node_safe, float ring_gap_soft
) {
    int k = blockIdx.x*blockDim.x + threadIdx.x;
    if (k >= K) return;
    float x[21][3];
    const float* src = coords + k*63;
    #pragma unroll
    for (int i=0; i<21; ++i) { x[i][0]=src[i*3]; x[i][1]=src[i*3+1]; x[i][2]=src[i*3+2]; }
    float rx=x[7][0]-x[0][0], ry=x[7][1]-x[0][1], rz=x[7][2]-x[0][2];
    float rg=sqrtf(rx*rx+ry*ry+rz*rz);
    float dr=(rg>ring_gap_soft) ? (rg-ring_gap_soft)*(1.f/1.5f) : 0.f;
    er_o[k] = dr*dr;
    float inv_ds=1.f/d_safe, es=0.f;
    for (int t=9; t<20; ++t) for (int i=0; i<8; ++i) {
        int j=(i+1)&7;
        float d=seg_seg_dist_f32(x[i][0],x[i][1],x[i][2],x[j][0],x[j][1],x[j][2],x[t][0],x[t][1],x[t][2],x[t+1][0],x[t+1][1],x[t+1][2]);
        if (d<d_safe) { float u=(d_safe-d)*inv_ds; es += u*u; }
    }
    es_o[k] = es;
    float inv_dn=1.f/d_node_safe, en=0.f;
    for (int i=0; i<21; ++i) for (int j=i+2; j<21; ++j) {
        if ((i==0&&j==7)||(i==7&&j==8)) continue;
        float dx=x[i][0]-x[j][0], dy=x[i][1]-x[j][1], dz=x[i][2]-x[j][2];
        float d=sqrtf(dx*dx+dy*dy+dz*dz);
        if (d<d_node_safe) { float u=(d_node_safe-d)*inv_dn; en += u*u; }
    }
    en_o[k] = en;
}

extern "C" void l_steric_1q71(
    const float* c, float* es, float* en, float* er, int K, float ds, float dn, float rg, cudaStream_t st
) {
    steric_1q71_k<<<(K+63)/64,64,0,st>>>(c,es,en,er,K,ds,dn,rg);
}
"""

_STERIC_LIB_CACHE: dict[int, Optional[ctypes.CDLL]] = {}


def _load_steric_lib(device: torch.device) -> Optional[ctypes.CDLL]:
    if not torch.cuda.is_available() or shutil.which("nvcc") is None:
        return None
    idx = device.index if device.index is not None else torch.cuda.current_device()
    if idx in _STERIC_LIB_CACHE:
        return _STERIC_LIB_CACHE[idx]
    try:
        major, minor = torch.cuda.get_device_capability(idx)
        digest = hashlib.sha1(_CUDA_STERIC_SRC.encode("utf-8")).hexdigest()[:12]
        out_dir = Path(tempfile.gettempdir()) / "planar_eq_cuda_cache"
        out_dir.mkdir(parents=True, exist_ok=True)
        so_path = out_dir / f"steric_1q71_sm{major}{minor}_{digest}.so"
        if not so_path.exists():
            cu_path = out_dir / f"steric_1q71_sm{major}{minor}_{digest}.cu"
            cu_path.write_text(_CUDA_STERIC_SRC, encoding="utf-8")
            proc = subprocess.run(
                ["nvcc", "-O3", "--use_fast_math", f"-arch=sm_{major}{minor}", "-shared", "-Xcompiler", "-fPIC", str(cu_path), "-o", str(so_path)],
                capture_output=True, text=True, check=False,
            )
            if proc.returncode != 0:
                _STERIC_LIB_CACHE[idx] = None
                return None
        lib = ctypes.CDLL(str(so_path))
        vp = ctypes.c_void_p
        lib.l_steric_1q71.argtypes = [vp, vp, vp, vp, ctypes.c_int, ctypes.c_float, ctypes.c_float, ctypes.c_float, vp]
        _STERIC_LIB_CACHE[idx] = lib
        return lib
    except Exception:
        _STERIC_LIB_CACHE[idx] = None
        return None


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
    if (
        coords_ang.is_cuda
        and coords_ang.dtype == torch.float32
        and coords_ang.shape[1] == 21
        and n_ring == 8
        and not (torch.is_grad_enabled() and coords_ang.requires_grad)
        and not (hasattr(torch, "compiler") and torch.compiler.is_compiling())
    ):
        lib = _load_steric_lib(coords_ang.device)
        if lib is not None:
            cc = coords_ang.contiguous()
            K = cc.shape[0]
            es = torch.empty(K, device=cc.device, dtype=torch.float32)
            en = torch.empty(K, device=cc.device, dtype=torch.float32)
            er = torch.empty(K, device=cc.device, dtype=torch.float32)
            st = ctypes.c_void_p(torch.cuda.current_stream(cc.device).cuda_stream)
            lib.l_steric_1q71(cc.data_ptr(), es.data_ptr(), en.data_ptr(), er.data_ptr(), K, d_safe, d_node_safe, ring_gap_soft, st)
            return es, en, er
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
