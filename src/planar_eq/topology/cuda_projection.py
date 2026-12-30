"""Optional JIT-compiled CUDA kernels for 2-strand and general m-strand braid projection."""

from __future__ import annotations

import ctypes
import hashlib
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Optional

import torch

_CUDA_KAUFFMAN_SRC = r"""
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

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

// General m-strand braid projection kernel: one block per (curve b, view m).
// Computes exact intersections, right-hand-rule signs, (y, x) sort, and horizontal-slice rank.
__global__ void kauffman_mstrand_braid_f64_k(
    const double* __restrict__ curves, const double* __restrict__ U,
    const double* __restrict__ V, const double* __restrict__ D,
    int32_t* __restrict__ counts, int32_t* __restrict__ writhes,
    int32_t* __restrict__ slots_out, int32_t* __restrict__ signs_out,
    int B, int M, int N, int closed, int m_strands, int max_per_view, double eps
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

    __shared__ int ev_count;
    __shared__ int ev_overflow;
    __shared__ double ev_yc[256];
    __shared__ double ev_xc[256];
    __shared__ int32_t ev_i[256];
    __shared__ int32_t ev_j[256];
    __shared__ int32_t ev_sign[256];
    if (threadIdx.x == 0) { ev_count = 0; ev_overflow = 0; }
    __syncthreads();

    int cap = max_per_view < 256 ? max_per_view : 256;
    int ns = closed ? N : (N - 1), tot = ns * ns;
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
            int pos = atomicAdd(&ev_count, 1);
            if (pos < cap) {
                double za = az0 + t*(sz[i1]-az0), zb = bz0 + s*(sz[j1]-bz0);
                ev_yc[pos] = ay0 + t*day;
                ev_xc[pos] = ax0 + t*dax;
                ev_i[pos] = i;
                ev_j[pos] = j;
                ev_sign[pos] = (den*(za-zb) > 0.0) ? 1 : -1;
            } else {
                ev_overflow = 1;
            }
        }
    }
    __syncthreads();

    if (ev_overflow) {
        if (threadIdx.x == 0) { counts[bm] = -1; writhes[bm] = 0; }
        return;
    }

    int nc = ev_count;
    int32_t* s_out = slots_out + (int64_t)bm * max_per_view;
    int32_t* sg_out = signs_out + (int64_t)bm * max_per_view;

    // Each thread computes the exact sorted rank + horizontal-slice slot for its crossing(s)
    int max_slot = m_strands - 2;
    for (int c = threadIdx.x; c < nc; c += blockDim.x) {
        double yc = ev_yc[c], xc = ev_xc[c];
        int ci = ev_i[c], cj = ev_j[c];
        int rnk = 0;
        for (int o = 0; o < nc; ++o) {
            if (ev_yc[o] < yc || (ev_yc[o] == yc && ev_xc[o] < xc) || (ev_yc[o] == yc && ev_xc[o] == xc && o < c)) {
                ++rnk;
            }
        }
        int slot = 0;
        if (m_strands > 2) {
            int left = 0;
            for (int k = 0; k < ns; ++k) {
                if (k == ci || k == cj) continue;
                int k1 = (k + 1 == N) ? 0 : (k + 1);
                double yk0 = sy[k], yk1 = sy[k1];
                if ((yk0 <= yc && yc < yk1) || (yk1 <= yc && yc < yk0)) {
                    double xk = sx[k] + ((yc - yk0) / (yk1 - yk0)) * (sx[k1] - sx[k]);
                    if (xk < xc - eps) ++left;
                }
            }
            slot = left < max_slot ? left : max_slot;
        }
        s_out[rnk] = slot;
        sg_out[rnk] = ev_sign[c];
    }

    if (threadIdx.x == 0) {
        int32_t wsum = 0;
        for (int c = 0; c < nc; ++c) wsum += ev_sign[c];
        counts[bm] = nc;
        writhes[bm] = wsum;
    }
}

extern "C" void l_kauffman_f64(
    const double* cv, const double* U, const double* V, const double* D,
    long long* w, long long* c, int B, int M, int N, int cl, double e, cudaStream_t st
) {
    kauffman_2strand_writhe_f64_k<<<B*M, 128, 3*N*sizeof(double), st>>>(cv,U,V,D,w,c,B,M,N,cl,e);
}

extern "C" void l_kauffman_mstrand_f64(
    const double* cv, const double* U, const double* V, const double* D,
    int32_t* counts, int32_t* writhes, int32_t* slots_out, int32_t* signs_out,
    int B, int M, int N, int cl, int m_strands, int max_per_view, double e, cudaStream_t st
) {
    kauffman_mstrand_braid_f64_k<<<B*M, 128, 3*N*sizeof(double), st>>>(
        cv, U, V, D, counts, writhes, slots_out, signs_out,
        B, M, N, cl, m_strands, max_per_view, e
    );
}

__global__ void pack_mstrand_csr_i32_k(
    const int32_t* __restrict__ counts,
    const int32_t* __restrict__ offsets,
    const int32_t* __restrict__ slots_in,
    const int32_t* __restrict__ signs_in,
    int32_t* __restrict__ slots_csr,
    int32_t* __restrict__ signs_csr,
    int Q, int max_per_view
) {
    int q = blockIdx.x;
    if (q >= Q) return;
    int nc = counts[q];
    if (nc <= 0) return;
    int64_t src = (int64_t)q * max_per_view;
    int64_t dst = (int64_t)offsets[q];
    for (int i = threadIdx.x; i < nc; i += blockDim.x) {
        slots_csr[dst + i] = slots_in[src + i];
        signs_csr[dst + i] = signs_in[src + i];
    }
}

extern "C" void l_pack_mstrand_csr_i32(
    const int32_t* counts, const int32_t* offsets,
    const int32_t* slots_in, const int32_t* signs_in,
    int32_t* slots_csr, int32_t* signs_csr,
    int Q, int max_per_view, cudaStream_t st
) {
    if (Q <= 0) return;
    pack_mstrand_csr_i32_k<<<Q, 64, 0, st>>>(
        counts, offsets, slots_in, signs_in, slots_csr, signs_csr, Q, max_per_view
    );
}

// Batched multi-strand bundle braid projection kernel: one block per (bundle b, view m).
// Matches `cpp_project_bundle_pool_f64` axis alignment, intersection signs, stable (yc) order, and swaps.
__global__ void kauffman_bundle_pool_f64_k(
    const double* __restrict__ bundles, const double* __restrict__ U,
    const double* __restrict__ V, const double* __restrict__ D,
    int32_t* __restrict__ counts, int32_t* __restrict__ writhes,
    int32_t* __restrict__ slots_out, int32_t* __restrict__ signs_out,
    int B, int S, int N, int M, int max_per_view, double eps
) {
    int bm = blockIdx.x, b = bm / M, m = bm % M;
    if (b >= B) return;
    int SN = S * N;
    extern __shared__ double smem[];
    double *sx = smem, *sy = smem + SN, *sz = smem + 2 * SN;

    const double* pts = bundles + (int64_t)b * SN * 3;
    __shared__ double s_ux, s_uy, s_uz, s_vx, s_vy, s_vz;
    if (threadIdx.x == 0) {
        double ax = 0.0, ay = 0.0, az = 0.0;
        double inv_s = 1.0 / (double)S;
        for (int s = 0; s < S; ++s) {
            int64_t i0 = (int64_t)s * N * 3;
            int64_t i1 = ((int64_t)s * N + (N - 1)) * 3;
            ax += pts[i1] - pts[i0];
            ay += pts[i1 + 1] - pts[i0 + 1];
            az += pts[i1 + 2] - pts[i0 + 2];
        }
        ax *= inv_s; ay *= inv_s; az *= inv_s;
        double ux=U[m*3], uy=U[m*3+1], uz=U[m*3+2];
        double vx=V[m*3], vy=V[m*3+1], vz=V[m*3+2];
        double px_ax = ax*ux + ay*uy + az*uz;
        double py_ax = ax*vx + ay*vy + az*vz;
        if (hypot(px_ax, py_ax) > 1e-8) {
            double ang = atan2(px_ax, py_ax);
            double ca = cos(ang), sa = sin(ang);
            double nux=ca*ux-sa*vx, nuy=ca*uy-sa*vy, nuz=ca*uz-sa*vz;
            double nvx=sa*ux+ca*vx, nvy=sa*uy+ca*vy, nvz=sa*uz+ca*vz;
            ux=nux; uy=nuy; uz=nuz; vx=nvx; vy=nvy; vz=nvz;
        }
        s_ux=ux; s_uy=uy; s_uz=uz; s_vx=vx; s_vy=vy; s_vz=vz;
    }
    __syncthreads();

    double ux=s_ux, uy=s_uy, uz=s_uz, vx=s_vx, vy=s_vy, vz=s_vz;
    double dxv=D[m*3], dyv=D[m*3+1], dzv=D[m*3+2];
    for (int p = threadIdx.x; p < SN; p += blockDim.x) {
        double qx=pts[p*3], qy=pts[p*3+1], qz=pts[p*3+2];
        sx[p] = qx*ux + qy*uy + qz*uz;
        sy[p] = qx*vx + qy*vy + qz*vz;
        sz[p] = qx*dxv + qy*dyv + qz*dzv;
    }

    __shared__ int ev_count, ev_overflow;
    __shared__ double ev_yc[256];
    __shared__ int32_t ev_a[256], ev_b[256], ev_sign[256], ev_ord[256];
    if (threadIdx.x == 0) { ev_count = 0; ev_overflow = 0; }
    __syncthreads();

    int cap = max_per_view < 256 ? max_per_view : 256;
    int ns = N - 1;
    int n_pairs = S * (S - 1) / 2;
    int tot = n_pairs * ns * ns;
    for (int idx = threadIdx.x; idx < tot; idx += blockDim.x) {
        int pair_id = idx / (ns * ns);
        int rem = idx % (ns * ns);
        int i = rem / ns, j = rem % ns;
        // Decode upper-triangular (a, b) with 0 <= a < b < S
        int a = 0, rem_p = pair_id;
        while (rem_p >= (S - 1 - a)) { rem_p -= (S - 1 - a); ++a; }
        int b_s = a + 1 + rem_p;
        int ia = a * N + i, ib = b_s * N + j;
        double ax0=sx[ia], ay0=sy[ia], az0=sz[ia], dax=sx[ia+1]-ax0, day=sy[ia+1]-ay0;
        double bx0=sx[ib], by0=sy[ib], bz0=sz[ib], dbx=sx[ib+1]-bx0, dby=sy[ib+1]-by0;
        double den = dax*dby - day*dbx;
        if (fabs(den) < eps) continue;
        double rx=bx0-ax0, ry=by0-ay0, id=1.0/den;
        double t=(rx*dby-ry*dbx)*id, s=(rx*day-ry*dax)*id;
        if (t > eps && t < 1.0 - eps && s > eps && s < 1.0 - eps) {
            int pos = atomicAdd(&ev_count, 1);
            if (pos < cap) {
                double za = az0 + t*(sz[ia+1]-az0), zb = bz0 + s*(sz[ib+1]-bz0);
                ev_yc[pos] = ay0 + t*day;
                ev_a[pos] = a;
                ev_b[pos] = b_s;
                ev_sign[pos] = (den*(za-zb) > 0.0) ? 1 : -1;
            } else {
                ev_overflow = 1;
            }
        }
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        if (ev_overflow) { counts[bm] = -1; writhes[bm] = 0; return; }
        int nc = ev_count;
        int32_t* s_out = slots_out + (int64_t)bm * max_per_view;
        int32_t* sg_out = signs_out + (int64_t)bm * max_per_view;
        for (int c = 0; c < nc; ++c) ev_ord[c] = c;
        // Stable sort by (yc, a, b) to match CPU stable_sort
        for (int c = 1; c < nc; ++c) {
            int key = ev_ord[c];
            double ky = ev_yc[key];
            int ka = ev_a[key], kb = ev_b[key];
            int p = c - 1;
            while (p >= 0) {
                int q = ev_ord[p];
                bool gt = (ev_yc[q] > ky) || (ev_yc[q] == ky && (ev_a[q] > ka || (ev_a[q] == ka && ev_b[q] > kb)));
                if (!gt) break;
                ev_ord[p + 1] = q;
                --p;
            }
            ev_ord[p + 1] = key;
        }
        int32_t order[32], pos_s[32];
        if (S > 32) { counts[bm] = -1; writhes[bm] = 0; return; }
        for (int k = 0; k < S; ++k) order[k] = k;
        for (int c = 1; c < S; ++c) {
            int key = order[c];
            double kx = sx[key * N];
            int p = c - 1;
            while (p >= 0 && sx[order[p] * N] > kx) { order[p + 1] = order[p]; --p; }
            order[p + 1] = key;
        }
        for (int k = 0; k < S; ++k) pos_s[order[k]] = k;
        int32_t wsum = 0, max_slot = S - 2;
        for (int c = 0; c < nc; ++c) {
            int e = ev_ord[c];
            int a = ev_a[e], b_s = ev_b[e], sgn = ev_sign[e];
            int pa = pos_s[a], pb = pos_s[b_s];
            int slot = pa < pb ? pa : pb;
            if (slot > max_slot) slot = max_slot;
            s_out[c] = slot;
            sg_out[c] = sgn;
            wsum += sgn;
            order[pa] = b_s; order[pb] = a;
            pos_s[a] = pb; pos_s[b_s] = pa;
        }
        counts[bm] = nc;
        writhes[bm] = wsum;
    }
}

extern "C" void l_kauffman_bundle_pool_f64(
    const double* bundles, const double* U, const double* V, const double* D,
    int32_t* counts, int32_t* writhes, int32_t* slots_out, int32_t* signs_out,
    int B, int S, int N, int M, int max_per_view, double e, cudaStream_t st
) {
    if (B <= 0 || M <= 0) return;
    kauffman_bundle_pool_f64_k<<<B * M, 128, 3 * S * N * sizeof(double), st>>>(
        bundles, U, V, D, counts, writhes, slots_out, signs_out,
        B, S, N, M, max_per_view, e
    );
}
"""

_KAUFFMAN_LIB_CACHE: dict[int, Optional[ctypes.CDLL]] = {}


def load_kauffman_lib(device: torch.device) -> Optional[ctypes.CDLL]:
    """Compile (once, cached in temp dir) and load the CUDA projection kernels."""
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
                [
                    "nvcc", "-O3", f"-arch=sm_{major}{minor}",
                    "-shared", "-Xcompiler", "-fPIC", str(cu_path), "-o", str(so_path),
                ],
                capture_output=True, text=True, check=False,
            )
            if proc.returncode != 0:
                _KAUFFMAN_LIB_CACHE[idx] = None
                return None
        lib = ctypes.CDLL(str(so_path))
        vp, ci, cd = ctypes.c_void_p, ctypes.c_int, ctypes.c_double
        lib.l_kauffman_f64.argtypes = [vp, vp, vp, vp, vp, vp, ci, ci, ci, ci, cd, vp]
        lib.l_kauffman_mstrand_f64.argtypes = [vp, vp, vp, vp, vp, vp, vp, vp, ci, ci, ci, ci, ci, ci, cd, vp]
        lib.l_pack_mstrand_csr_i32.argtypes = [vp, vp, vp, vp, vp, vp, ci, ci, vp]
        lib.l_kauffman_bundle_pool_f64.argtypes = [vp, vp, vp, vp, vp, vp, vp, vp, ci, ci, ci, ci, ci, cd, vp]
        _KAUFFMAN_LIB_CACHE[idx] = lib
        return lib
    except Exception:
        _KAUFFMAN_LIB_CACHE[idx] = None
        return None
