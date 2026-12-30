"""Optional JIT-compiled C++ (-O3) CPU kernels for braid projection & exact state sums."""

from __future__ import annotations

import ctypes
import hashlib
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Optional

_CPP_TOPOLOGY_SRC = r"""
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

struct CrossEvent {
    double yc;
    double xc;
    int32_t i;
    int32_t j;
    int32_t sign;
};

struct BundleEvent {
    double yc;
    int32_t a;
    int32_t b;
    int32_t sign;
};

extern "C" int32_t cpp_project_curves_braids_f64(
    const double* X, const double* Y, const double* Z,
    int32_t Q, int32_t N, int32_t closed, int32_t m_strands, double eps,
    int32_t* counts_out, int32_t* writhes_out,
    int32_t* slots_out, int32_t* signs_out, int32_t max_total_crossings
) {
    const int32_t num_seg = closed ? N : (N - 1);
    const int32_t max_slot = m_strands - 2;
    int32_t write_pos = 0;
    std::vector<CrossEvent> ev;
    ev.reserve(64);

    for (int32_t q = 0; q < Q; ++q) {
        const double* x = X + static_cast<int64_t>(q) * N;
        const double* y = Y + static_cast<int64_t>(q) * N;
        const double* z = Z + static_cast<int64_t>(q) * N;
        ev.clear();
        int32_t wsum = 0;

        for (int32_t i = 0; i < num_seg; ++i) {
            const int32_t i1 = (i + 1 == N) ? 0 : (i + 1);
            const double ax0 = x[i], ay0 = y[i], ax1 = x[i1], ay1 = y[i1];
            const double amax_x = ax0 > ax1 ? ax0 : ax1;
            const double amin_x = ax0 < ax1 ? ax0 : ax1;
            const double amax_y = ay0 > ay1 ? ay0 : ay1;
            const double amin_y = ay0 < ay1 ? ay0 : ay1;
            const double dax = ax1 - ax0, day = ay1 - ay0;
            const double az0 = z[i], daz = z[i1] - az0;

            for (int32_t j = i + 2; j < num_seg; ++j) {
                if (closed && i == 0 && j == num_seg - 1) continue;
                const int32_t j1 = (j + 1 == N) ? 0 : (j + 1);
                const double bx0 = x[j], by0 = y[j], bx1 = x[j1], by1 = y[j1];
                if (bx0 > amax_x && bx1 > amax_x) continue;
                if (bx0 < amin_x && bx1 < amin_x) continue;
                if (by0 > amax_y && by1 > amax_y) continue;
                if (by0 < amin_y && by1 < amin_y) continue;

                const double dbx = bx1 - bx0, dby = by1 - by0;
                const double denom = dax * dby - day * dbx;
                if (std::fabs(denom) < eps) continue;
                const double dx = bx0 - ax0, dy = by0 - ay0;
                const double inv = 1.0 / denom;
                const double t = (dx * dby - dy * dbx) * inv;
                if (t <= eps || t >= 1.0 - eps) continue;
                const double s = (dx * day - dy * dax) * inv;
                if (s <= eps || s >= 1.0 - eps) continue;

                const double za = az0 + t * daz;
                const double zb = z[j] + s * (z[j1] - z[j]);
                const int32_t sgn = (denom * (za - zb) > 0.0) ? 1 : -1;
                ev.push_back({ay0 + t * day, ax0 + t * dax, i, j, sgn});
                wsum += sgn;
            }
        }

        const int32_t nc = static_cast<int32_t>(ev.size());
        counts_out[q] = nc;
        writhes_out[q] = wsum;
        if (write_pos + nc > max_total_crossings) return -1;
        if (nc == 0) continue;

        std::sort(ev.begin(), ev.end(), [](const CrossEvent& a, const CrossEvent& b) {
            if (a.yc != b.yc) return a.yc < b.yc;
            return a.xc < b.xc;
        });

        if (m_strands == 2) {
            for (int32_t c = 0; c < nc; ++c) {
                slots_out[write_pos + c] = 0;
                signs_out[write_pos + c] = ev[c].sign;
            }
        } else {
            for (int32_t c = 0; c < nc; ++c) {
                const double yc = ev[c].yc, xc = ev[c].xc;
                const int32_t ci = ev[c].i, cj = ev[c].j;
                int32_t left = 0;
                for (int32_t k = 0; k < num_seg; ++k) {
                    if (k == ci || k == cj) continue;
                    const int32_t k1 = (k + 1 == N) ? 0 : (k + 1);
                    const double yk0 = y[k], yk1 = y[k1];
                    if ((yk0 <= yc && yc < yk1) || (yk1 <= yc && yc < yk0)) {
                        const double xk = x[k] + ((yc - yk0) / (yk1 - yk0)) * (x[k1] - x[k]);
                        if (xk < xc - eps) ++left;
                    }
                }
                slots_out[write_pos + c] = (left < max_slot) ? left : max_slot;
                signs_out[write_pos + c] = ev[c].sign;
            }
        }
        write_pos += nc;
    }
    return write_pos;
}

extern "C" int32_t cpp_project_bundle_braid_f64(
    const double* x, const double* y, const double* z,
    int32_t S, int32_t N, double eps,
    int32_t* writhe_out, int32_t* slots_out, int32_t* signs_out, int32_t max_crossings
) {
    const int32_t num_seg = N - 1;
    std::vector<BundleEvent> ev;
    ev.reserve(64);
    int32_t wsum = 0;

    for (int32_t a = 0; a < S; ++a) {
        const double* xa = x + static_cast<int64_t>(a) * N;
        const double* ya = y + static_cast<int64_t>(a) * N;
        const double* za = z + static_cast<int64_t>(a) * N;
        for (int32_t b = a + 1; b < S; ++b) {
            const double* xb = x + static_cast<int64_t>(b) * N;
            const double* yb = y + static_cast<int64_t>(b) * N;
            const double* zb = z + static_cast<int64_t>(b) * N;
            for (int32_t i = 0; i < num_seg; ++i) {
                const double ax0 = xa[i], ay0 = ya[i], ax1 = xa[i + 1], ay1 = ya[i + 1];
                const double amax_x = ax0 > ax1 ? ax0 : ax1;
                const double amin_x = ax0 < ax1 ? ax0 : ax1;
                const double amax_y = ay0 > ay1 ? ay0 : ay1;
                const double amin_y = ay0 < ay1 ? ay0 : ay1;
                const double dax = ax1 - ax0, day = ay1 - ay0;
                const double az0 = za[i], daz = za[i + 1] - az0;
                for (int32_t j = 0; j < num_seg; ++j) {
                    const double bx0 = xb[j], by0 = yb[j], bx1 = xb[j + 1], by1 = yb[j + 1];
                    if (bx0 > amax_x && bx1 > amax_x) continue;
                    if (bx0 < amin_x && bx1 < amin_x) continue;
                    if (by0 > amax_y && by1 > amax_y) continue;
                    if (by0 < amin_y && by1 < amin_y) continue;
                    const double dbx = bx1 - bx0, dby = by1 - by0;
                    const double denom = dax * dby - day * dbx;
                    if (std::fabs(denom) < eps) continue;
                    const double dx = bx0 - ax0, dy = by0 - ay0;
                    const double inv = 1.0 / denom;
                    const double t = (dx * dby - dy * dbx) * inv;
                    if (t <= eps || t >= 1.0 - eps) continue;
                    const double s = (dx * day - dy * dax) * inv;
                    if (s <= eps || s >= 1.0 - eps) continue;
                    const double z_a = az0 + t * daz;
                    const double z_b = zb[j] + s * (zb[j + 1] - zb[j]);
                    const int32_t sgn = (denom * (z_a - z_b) > 0.0) ? 1 : -1;
                    ev.push_back({ay0 + t * day, a, b, sgn});
                    wsum += sgn;
                }
            }
        }
    }

    const int32_t nc = static_cast<int32_t>(ev.size());
    *writhe_out = wsum;
    if (nc > max_crossings) return -1;
    if (nc == 0) return 0;

    std::stable_sort(ev.begin(), ev.end(), [](const BundleEvent& p, const BundleEvent& q) {
        return p.yc < q.yc;
    });

    std::vector<int32_t> order(S), pos(S);
    for (int32_t k = 0; k < S; ++k) order[k] = k;
    std::sort(order.begin(), order.end(), [&](int32_t p, int32_t q) {
        return x[static_cast<int64_t>(p) * N] < x[static_cast<int64_t>(q) * N];
    });
    for (int32_t k = 0; k < S; ++k) pos[order[k]] = k;

    const int32_t max_slot = S - 2;
    for (int32_t c = 0; c < nc; ++c) {
        const int32_t a = ev[c].a, b = ev[c].b;
        const int32_t pa = pos[a], pb = pos[b];
        int32_t slot = pa < pb ? pa : pb;
        if (slot > max_slot) slot = max_slot;
        slots_out[c] = slot;
        signs_out[c] = ev[c].sign;
        std::swap(order[pa], order[pb]);
        pos[a] = pb;
        pos[b] = pa;
    }
    return nc;
}

extern "C" int32_t cpp_project_bundle_pool_f64(
    const double* pts, const double* U, const double* V, const double* D,
    int32_t S, int32_t N, int32_t M, double eps,
    int32_t* counts_out, int32_t* writhes_out,
    int32_t* slots_out, int32_t* signs_out, int32_t max_total_crossings
) {
    if (S < 2 || N < 2 || M <= 0) return 0;
    double ax = 0.0, ay = 0.0, az = 0.0;
    const double inv_s = 1.0 / static_cast<double>(S);
    for (int32_t s = 0; s < S; ++s) {
        const int64_t i0 = static_cast<int64_t>(s) * N * 3;
        const int64_t i1 = (static_cast<int64_t>(s) * N + (N - 1)) * 3;
        ax += pts[i1] - pts[i0];
        ay += pts[i1 + 1] - pts[i0 + 1];
        az += pts[i1 + 2] - pts[i0 + 2];
    }
    ax *= inv_s; ay *= inv_s; az *= inv_s;

    std::vector<double> x(static_cast<size_t>(S) * N);
    std::vector<double> y(static_cast<size_t>(S) * N);
    std::vector<double> z(static_cast<size_t>(S) * N);
    int32_t write_pos = 0;

    for (int32_t m = 0; m < M; ++m) {
        double ux = U[m * 3], uy = U[m * 3 + 1], uz = U[m * 3 + 2];
        double vx = V[m * 3], vy = V[m * 3 + 1], vz = V[m * 3 + 2];
        const double dx = D[m * 3], dy = D[m * 3 + 1], dz = D[m * 3 + 2];
        const double px_ax = ax * ux + ay * uy + az * uz;
        const double py_ax = ax * vx + ay * vy + az * vz;
        if (std::hypot(px_ax, py_ax) > 1e-8) {
            const double ang = std::atan2(px_ax, py_ax);
            const double ca = std::cos(ang), sa = std::sin(ang);
            const double nux = ca * ux - sa * vx, nuy = ca * uy - sa * vy, nuz = ca * uz - sa * vz;
            const double nvx = sa * ux + ca * vx, nvy = sa * uy + ca * vy, nvz = sa * uz + ca * vz;
            ux = nux; uy = nuy; uz = nuz;
            vx = nvx; vy = nvy; vz = nvz;
        }
        const int64_t total_pts = static_cast<int64_t>(S) * N;
        for (int64_t p = 0; p < total_pts; ++p) {
            const double qx = pts[p * 3], qy = pts[p * 3 + 1], qz = pts[p * 3 + 2];
            x[p] = qx * ux + qy * uy + qz * uz;
            y[p] = qx * vx + qy * vy + qz * vz;
            z[p] = qx * dx + qy * dy + qz * dz;
        }
        int32_t wr = 0;
        const int32_t rem = max_total_crossings - write_pos;
        const int32_t nc = cpp_project_bundle_braid_f64(
            x.data(), y.data(), z.data(), S, N, eps,
            &wr, slots_out + write_pos, signs_out + write_pos, rem
        );
        if (nc < 0) return -1;
        counts_out[m] = nc;
        writhes_out[m] = wr;
        write_pos += nc;
    }
    return write_pos;
}

extern "C" int32_t cpp_project_bundles_batch_f64(
    const double* pts_batch, const double* U, const double* V, const double* D,
    int32_t B, int32_t S, int32_t N, int32_t M, double eps,
    int32_t* counts_out, int32_t* writhes_out,
    int32_t* slots_out, int32_t* signs_out, int32_t max_total_crossings
) {
    if (B <= 0 || S < 2 || N < 2 || M <= 0) return 0;
    const int64_t stride_b = static_cast<int64_t>(S) * N * 3;
    int32_t write_pos = 0;
    for (int32_t b = 0; b < B; ++b) {
        const int32_t rem = max_total_crossings - write_pos;
        const int32_t written = cpp_project_bundle_pool_f64(
            pts_batch + static_cast<int64_t>(b) * stride_b,
            U, V, D, S, N, M, eps,
            counts_out + static_cast<int64_t>(b) * M,
            writhes_out + static_cast<int64_t>(b) * M,
            slots_out + write_pos,
            signs_out + write_pos,
            rem
        );
        if (written < 0) return -1;
        write_pos += written;
    }
    return write_pos;
}

static inline int uf_find(int* p, int x) {
    while (p[x] != x) {
        p[x] = p[p[x]];
        x = p[x];
    }
    return x;
}

static inline void uf_union(int* p, int x, int y) {
    int rx = uf_find(p, x), ry = uf_find(p, y);
    if (rx != ry) p[rx] = ry;
}

extern "C" void cpp_kauffman_state_sum_f64(
    const int32_t* signs, const int32_t* base_parent,
    int32_t n_cr, int32_t n_nodes, int32_t free_loops,
    double a_re, double a_im, double* out_re, double* out_im
) {
    // Precompute A^p for p in [-n_cr, n_cr] and d^k for k in [0, n_nodes]
    const int32_t n_states = 1 << n_cr;
    double a2_re = a_re * a_re - a_im * a_im;
    double a2_im = 2.0 * a_re * a_im;
    double a_inv_sq = 1.0 / (a2_re * a2_re + a2_im * a2_im);
    double am2_re = a2_re * a_inv_sq;
    double am2_im = -a2_im * a_inv_sq;
    double d_re = -(a2_re + am2_re);
    double d_im = -(a2_im + am2_im);

    double a_norm_inv = 1.0 / (a_re * a_re + a_im * a_im);
    double ainv_re = a_re * a_norm_inv;
    double ainv_im = -a_im * a_norm_inv;

    std::vector<double> ap_re(n_cr + 1, 1.0), ap_im(n_cr + 1, 0.0);
    for (int32_t na = 0; na <= n_cr; ++na) {
        int32_t p = 2 * na - n_cr;
        double rr = 1.0, ri = 0.0;
        double br = p >= 0 ? a_re : ainv_re;
        double bi = p >= 0 ? a_im : ainv_im;
        int32_t ap = p >= 0 ? p : -p;
        for (int32_t k = 0; k < ap; ++k) {
            double nr = rr * br - ri * bi;
            ri = rr * bi + ri * br;
            rr = nr;
        }
        ap_re[na] = rr;
        ap_im[na] = ri;
    }

    const int32_t max_d_pow = n_nodes + free_loops + 2;
    std::vector<double> dp_re(max_d_pow, 1.0), dp_im(max_d_pow, 0.0);
    for (int32_t k = 1; k < max_d_pow; ++k) {
        dp_re[k] = dp_re[k - 1] * d_re - dp_im[k - 1] * d_im;
        dp_im[k] = dp_re[k - 1] * d_im + dp_im[k - 1] * d_re;
    }

    // Stack-allocated parent array when n_nodes <= 128 (covers c <= 32)
    int parent_stack[128];
    std::vector<int> parent_heap;
    int* parent = (n_nodes <= 128) ? parent_stack : (parent_heap.resize(n_nodes), parent_heap.data());

    double tot_re = 0.0, tot_im = 0.0;
    int32_t writhe = 0;
    for (int32_t c = 0; c < n_cr; ++c) writhe += signs[c];

    for (int32_t mask = 0; mask < n_states; ++mask) {
        for (int32_t i = 0; i < n_nodes; ++i) parent[i] = base_parent[i];
        int32_t n_a = 0;
        for (int32_t cid = 0; cid < n_cr; ++cid) {
            const int32_t use_a = ((mask >> cid) & 1) == 0;
            n_a += use_a;
            const int32_t b = cid << 2;
            const int32_t o_in = b, o_out = b + 1, u_in = b + 2, u_out = b + 3;
            if ((signs[cid] < 0) == (use_a != 0)) {
                uf_union(parent, o_out, u_out);
                uf_union(parent, o_in, u_in);
            } else {
                uf_union(parent, o_out, u_in);
                uf_union(parent, o_in, u_out);
            }
        }
        int32_t n_loops = free_loops;
        for (int32_t i = 0; i < n_nodes; ++i) {
            if (parent[i] == i) ++n_loops;
        }
        const double w1r = ap_re[n_a], w1i = ap_im[n_a];
        const double w2r = dp_re[n_loops - 1], w2i = dp_im[n_loops - 1];
        tot_re += w1r * w2r - w1i * w2i;
        tot_im += w1r * w2i + w1i * w2r;
    }

    // Multiply by (-A^3)^(-writhe)
    double a3_re = -(a2_re * a_re - a2_im * a_im);
    double a3_im = -(a2_re * a_im + a2_im * a_re);
    double a3_inv_sq = 1.0 / (a3_re * a3_re + a3_im * a3_im);
    double br = (writhe >= 0) ? (a3_re * a3_inv_sq) : a3_re;
    double bi = (writhe >= 0) ? (-a3_im * a3_inv_sq) : a3_im;
    int32_t wp = (writhe >= 0) ? writhe : -writhe;
    double pr = 1.0, pi = 0.0;
    for (int32_t k = 0; k < wp; ++k) {
        double nr = pr * br - pi * bi;
        pi = pr * bi + pi * br;
        pr = nr;
    }
    *out_re = pr * tot_re - pi * tot_im;
    *out_im = pr * tot_im + pi * tot_re;
}
"""

_CPP_LIB_CACHE: dict[str, Optional[ctypes.CDLL]] = {}


def load_cpp_topology_lib() -> Optional[ctypes.CDLL]:
    """Compile (once, cached) and load the `-O3` C++ topology acceleration library."""
    cxx = shutil.which("g++") or shutil.which("clang++")
    if cxx is None:
        return None
    if cxx in _CPP_LIB_CACHE:
        return _CPP_LIB_CACHE[cxx]
    try:
        digest = hashlib.sha1(_CPP_TOPOLOGY_SRC.encode("utf-8")).hexdigest()[:12]
        out_dir = Path(tempfile.gettempdir()) / "planar_eq_cpp_cache"
        out_dir.mkdir(parents=True, exist_ok=True)
        so_path = out_dir / f"topology_cpp_{digest}.so"
        if not so_path.exists():
            cpp_path = out_dir / f"topology_cpp_{digest}.cpp"
            cpp_path.write_text(_CPP_TOPOLOGY_SRC, encoding="utf-8")
            proc = subprocess.run(
                [cxx, "-O3", "-std=c++17", "-shared", "-fPIC", str(cpp_path), "-o", str(so_path)],
                capture_output=True, text=True, check=False,
            )
            if proc.returncode != 0:
                _CPP_LIB_CACHE[cxx] = None
                return None
        lib = ctypes.CDLL(str(so_path))
        vp, i32, f64 = ctypes.c_void_p, ctypes.c_int32, ctypes.c_double
        lib.cpp_project_curves_braids_f64.argtypes = [vp, vp, vp, i32, i32, i32, i32, f64, vp, vp, vp, vp, i32]
        lib.cpp_project_curves_braids_f64.restype = i32
        lib.cpp_project_bundle_braid_f64.argtypes = [vp, vp, vp, i32, i32, f64, vp, vp, vp, i32]
        lib.cpp_project_bundle_braid_f64.restype = i32
        lib.cpp_project_bundle_pool_f64.argtypes = [vp, vp, vp, vp, i32, i32, i32, f64, vp, vp, vp, vp, i32]
        lib.cpp_project_bundle_pool_f64.restype = i32
        lib.cpp_project_bundles_batch_f64.argtypes = [vp, vp, vp, vp, i32, i32, i32, i32, f64, vp, vp, vp, vp, i32]
        lib.cpp_project_bundles_batch_f64.restype = i32
        lib.cpp_kauffman_state_sum_f64.argtypes = [vp, vp, i32, i32, i32, f64, f64, vp, vp]
        lib.cpp_kauffman_state_sum_f64.restype = None
        _CPP_LIB_CACHE[cxx] = lib
        return lib
    except Exception:
        _CPP_LIB_CACHE[cxx] = None
        return None
