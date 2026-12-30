"""Compact orthonormal packed storage and equivariant layers for symmetric tensors.

Eliminates the ambient `n^k` activation memory tax when operating on symmetric O(n)/SO(n)
subspaces by storing activations directly in isometric (Frobenius-norm-preserving) packed
coordinates `(B, C, D)`:

  - `"scalar"` (order 0): `D = 1`
  - `"vector"` (order 1): `D = n`
  - `"sym2"`   (order 2): `D = n(n+1)/2`                 (`6` vs `9` in 3D, `36` vs `64` in 8D)
  - `"stf2"`   (order 2): `D = n(n+1)/2 - 1`             (`5` vs `9` in 3D, `35` vs `64` in 8D)
  - `"voigt"`  (order 4): `D = m(m+1)/2`, `m = n(n+1)/2` (`21` vs `81` in 3D, `666` vs `4096` in 8D)
  - `"stf4"`   (order 4): `D = C(n+3, 4) - C(n+1, 2)`    (`9` vs `81` in 3D, `294` vs `4096` in 8D)

All basis matrices `Q: (D, n^k)` satisfy exact orthonormality `Q Q^T = I_D` and
`Q^T Q = P_subspace`, so packing/unpacking is strictly isometric (`||pack(T)||_2 = ||P(T)||_F`).
`PackedSymmetricPlanarLinear` maps `(B, C_in, D_in) -> (B, C_out, D_out)` directly in packed
coordinates using 1-2 compact BLAS GEMMs with zero ambient `n^k` runtime allocations.
"""

from __future__ import annotations

import math
from functools import lru_cache
from itertools import combinations_with_replacement, permutations
from typing import Literal, Optional, Tuple

import torch
import torch.nn as nn

from planar_eq.core.diagrams import generate_basis, normalize_group
from planar_eq.core.ops import _get_eye, apply_factorization

SubspaceName = Literal["scalar", "vector", "sym2", "stf2", "voigt", "stf4"]

_SUBSPACE_ORDER = {
    "scalar": 0,
    "vector": 1,
    "sym2": 2,
    "stf2": 2,
    "voigt": 4,
    "stf4": 4,
}


def _is_compiling() -> bool:
    return hasattr(torch, "compiler") and torch.compiler.is_compiling()


def _make_device(device_type: str, device_index: Optional[int]) -> torch.device:
    return torch.device(device_type, device_index) if device_index is not None else torch.device(device_type)


def normalize_subspace(subspace: str) -> str:
    """Normalize subspace name to one of: 'scalar', 'vector', 'sym2', 'stf2', 'voigt', 'stf4'."""
    s = subspace.lower().replace("_", "").replace("-", "").replace(" ", "")
    if s in ("scalar", "0", "0e"):
        return "scalar"
    if s in ("vector", "vec", "1", "1o"):
        return "vector"
    if s in ("sym2", "symmetric2", "mandel2"):
        return "sym2"
    if s in ("stf2", "2e", "traceless2"):
        return "stf2"
    if s in ("voigt", "voigt4", "elasticity", "mandel4"):
        return "voigt"
    if s in ("stf4", "4e", "harmonic4"):
        return "stf4"
    raise ValueError(
        f"Unsupported subspace {subspace!r}. "
        f"Expected one of: 'scalar', 'vector', 'sym2', 'stf2', 'voigt', 'stf4'."
    )


def subspace_order(subspace: str) -> int:
    """Return the ambient tensor order `k` for the given symmetric subspace."""
    return _SUBSPACE_ORDER[normalize_subspace(subspace)]


def packed_dim(subspace: str, dim_n: int) -> int:
    """Return the compact packed dimension `D` for the given subspace in `R^{dim_n}`."""
    if dim_n < 1:
        raise ValueError(f"dim_n must be >= 1, got {dim_n}.")
    s = normalize_subspace(subspace)
    if s == "scalar":
        return 1
    if s == "vector":
        return dim_n
    m = dim_n * (dim_n + 1) // 2
    if s == "sym2":
        return m
    if s == "stf2":
        if dim_n < 2:
            raise ValueError("stf2 requires dim_n >= 2.")
        return m - 1
    if s == "voigt":
        return m * (m + 1) // 2
    if s == "stf4":
        if dim_n < 2:
            raise ValueError("stf4 requires dim_n >= 2.")
        return math.comb(dim_n + 3, 4) - m
    raise AssertionError(f"Unhandled subspace: {s}")


# ---------------------------------------------------------------------------
# Exact orthonormal basis builders (float64 on CPU, cached per device/dtype)
# ---------------------------------------------------------------------------


@lru_cache(maxsize=64)
def _build_basis_cpu_f64(subspace: str, dim_n: int) -> torch.Tensor:
    """Construct exact orthonormal basis `Q: (D, n^k)` in float64 satisfying `Q Q^T = I_D`."""
    s = normalize_subspace(subspace)
    n = dim_n
    inv_sqrt2 = 1.0 / math.sqrt(2.0)

    if s == "scalar":
        return torch.ones((1, 1), dtype=torch.float64)

    if s == "vector":
        return torch.eye(n, dtype=torch.float64)

    if s == "sym2":
        m = n * (n + 1) // 2
        Q = torch.zeros((m, n * n), dtype=torch.float64)
        row = 0
        for i in range(n):
            Q[row, i * n + i] = 1.0
            row += 1
        for i in range(n):
            for j in range(i + 1, n):
                Q[row, i * n + j] = inv_sqrt2
                Q[row, j * n + i] = inv_sqrt2
                row += 1
        return Q

    if s == "stf2":
        if n < 2:
            raise ValueError("stf2 requires dim_n >= 2.")
        d = n * (n + 1) // 2 - 1
        Q = torch.zeros((d, n * n), dtype=torch.float64)
        row = 0
        # Exact closed-form Helmert orthonormal basis for trace-free diagonals
        for k in range(1, n):
            scale = 1.0 / math.sqrt(float(k * (k + 1)))
            for i in range(k):
                Q[row, i * n + i] = scale
            Q[row, k * n + k] = -float(k) * scale
            row += 1
        # Off-diagonal Mandel basis vectors
        for i in range(n):
            for j in range(i + 1, n):
                Q[row, i * n + j] = inv_sqrt2
                Q[row, j * n + i] = inv_sqrt2
                row += 1
        return Q

    if s == "voigt":
        E = _build_basis_cpu_f64("sym2", n)  # (m, n^2)
        m = E.shape[0]
        d = m * (m + 1) // 2
        Q = torch.zeros((d, n ** 4), dtype=torch.float64)
        row = 0
        for a in range(m):
            Q[row] = torch.outer(E[a], E[a]).reshape(-1)
            row += 1
        for a in range(m):
            for b in range(a + 1, m):
                Q[row] = inv_sqrt2 * (
                    torch.outer(E[a], E[b]) + torch.outer(E[b], E[a])
                ).reshape(-1)
                row += 1
        return Q

    if s == "stf4":
        if n < 2:
            raise ValueError("stf4 requires dim_n >= 2.")
        # 1. Exact orthonormal basis of totally symmetric rank-4 tensors S_4(R^n)
        combos = list(combinations_with_replacement(range(n), 4))
        k_sym4 = len(combos)
        n2 = n * n
        n3 = n2 * n
        Q_sym4 = torch.zeros((k_sym4, n ** 4), dtype=torch.float64)
        for row, tup in enumerate(combos):
            orbit = set(permutations(tup))
            val = 1.0 / math.sqrt(float(len(orbit)))
            for i, j, k, l in orbit:
                Q_sym4[row, i * n3 + j * n2 + k * n + l] = val

        # 2. Trace operator T: S_4(R^n) -> Sym_2(R^n) expressed in orthonormal bases
        Q_sym2 = _build_basis_cpu_f64("sym2", n)  # (m, n^2)
        traces = (
            Q_sym4.reshape(k_sym4, n, n, n, n)
            .diagonal(dim1=-2, dim2=-1)
            .sum(dim=-1)
            .reshape(k_sym4, n2)
        )  # (k_sym4, n^2)
        T_mat = Q_sym2 @ traces.t()  # (m, k_sym4)

        # 3. Exact orthonormal nullspace of T_mat -> STF_4 basis
        _, _, Vh = torch.linalg.svd(T_mat, full_matrices=True)
        m = Q_sym2.shape[0]
        U_null = Vh[m:]  # (k_sym4 - m, k_sym4)
        return (U_null @ Q_sym4).contiguous()

    raise AssertionError(f"Unhandled subspace: {s}")


@lru_cache(maxsize=64)
def _basis_cached(
    subspace: str,
    dim_n: int,
    device_type: str,
    device_index: Optional[int],
    dtype: torch.dtype,
) -> torch.Tensor:
    return _build_basis_cpu_f64(subspace, dim_n).to(
        device=_make_device(device_type, device_index), dtype=dtype
    ).contiguous()


def symmetric_orthonormal_basis(
    subspace: str,
    dim_n: int,
    device: Optional[torch.device] = None,
    dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    """Return the exact orthonormal basis `Q: (D, n^k)` for `subspace` in `R^{dim_n}`."""
    s = normalize_subspace(subspace)
    dev = torch.device(device) if device is not None else torch.device("cpu")
    dt = dtype if dtype is not None else torch.get_default_dtype()
    if _is_compiling():
        return _build_basis_cpu_f64(s, dim_n).to(device=dev, dtype=dt).contiguous()
    return _basis_cached(s, dim_n, dev.type, dev.index, dt)


def pack_symmetric(x: torch.Tensor, subspace: str) -> torch.Tensor:
    """Project and pack an ambient Cartesian tensor `(..., n, ..., n)` into compact `(..., D)`.

    Preserves Frobenius norm on the subspace: `||pack_symmetric(T, s)||_2 == ||P_s(T)||_F`.
    """
    s = normalize_subspace(subspace)
    k = _SUBSPACE_ORDER[s]
    if k == 0:
        return x.unsqueeze(-1)
    if k == 1:
        return x
    if x.ndim < k:
        raise ValueError(f"Subspace {s!r} requires at least {k} trailing axes, got shape {tuple(x.shape)}.")
    n = x.shape[-1]
    if any(dim != n for dim in x.shape[-k:]):
        raise ValueError(f"Expected equal trailing spatial dimensions for {s!r}, got {tuple(x.shape[-k:])}.")
    Q = symmetric_orthonormal_basis(s, n, device=x.device, dtype=x.dtype)  # (D, n^k)
    x_flat = x.reshape(*x.shape[:-k], n ** k)
    return torch.matmul(x_flat, Q.t())


def unpack_symmetric(v: torch.Tensor, subspace: str, dim_n: int) -> torch.Tensor:
    """Unpack compact symmetric coordinates `(..., D)` back to ambient `(..., n, ..., n)`."""
    s = normalize_subspace(subspace)
    k = _SUBSPACE_ORDER[s]
    expected_d = packed_dim(s, dim_n)
    if v.shape[-1] != expected_d:
        raise ValueError(
            f"Expected last dimension {expected_d} for subspace {s!r} at dim_n={dim_n}, got {v.shape[-1]}."
        )
    if k == 0:
        return v.squeeze(-1)
    if k == 1:
        return v
    Q = symmetric_orthonormal_basis(s, dim_n, device=v.device, dtype=v.dtype)  # (D, n^k)
    return torch.matmul(v, Q).reshape(*v.shape[:-1], *((dim_n,) * k))


# ---------------------------------------------------------------------------
# Direct Mandel-Voigt packed elasticity ops (zero n^4 allocations)
# ---------------------------------------------------------------------------


@lru_cache(maxsize=32)
def _voigt_mandel_maps_cpu(dim_n: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Static index/scale maps between packed Voigt (D,) and symmetric Mandel (m, m)."""
    m = dim_n * (dim_n + 1) // 2
    d = m * (m + 1) // 2
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    sqrt2 = math.sqrt(2.0)

    # Unpack map: mandel_flat[a*m + b] = v[unpack_idx[a*m + b]] * unpack_scale[a*m + b]
    unpack_idx = torch.empty((m, m), dtype=torch.long)
    unpack_scale = torch.empty((m, m), dtype=torch.float64)
    # Pack map: v[r] = 0.5 * (M[a, b] + M[b, a]) * pack_scale[r]
    pack_a = torch.empty(d, dtype=torch.long)
    pack_b = torch.empty(d, dtype=torch.long)
    pack_scale = torch.empty(d, dtype=torch.float64)

    row = 0
    for a in range(m):
        unpack_idx[a, a] = row
        unpack_scale[a, a] = 1.0
        pack_a[row] = a * m + a
        pack_b[row] = a * m + a
        pack_scale[row] = 0.5
        row += 1
    for a in range(m):
        for b in range(a + 1, m):
            unpack_idx[a, b] = row
            unpack_idx[b, a] = row
            unpack_scale[a, b] = inv_sqrt2
            unpack_scale[b, a] = inv_sqrt2
            pack_a[row] = a * m + b
            pack_b[row] = b * m + a
            pack_scale[row] = 0.5 * sqrt2
            row += 1

    return (
        unpack_idx.reshape(-1),
        unpack_scale.reshape(-1),
        pack_a,
        pack_b,
        pack_scale,
    )


@lru_cache(maxsize=32)
def _voigt_mandel_maps_cached(
    dim_n: int,
    device_type: str,
    device_index: Optional[int],
    dtype: torch.dtype,
):
    u_idx, u_scl, p_a, p_b, p_scl = _voigt_mandel_maps_cpu(dim_n)
    dev = _make_device(device_type, device_index)
    return (
        u_idx.to(device=dev),
        u_scl.to(device=dev, dtype=dtype),
        p_a.to(device=dev),
        p_b.to(device=dev),
        p_scl.to(device=dev, dtype=dtype),
    )


def _get_voigt_mandel_maps(dim_n: int, device: torch.device, dtype: torch.dtype):
    if _is_compiling():
        u_idx, u_scl, p_a, p_b, p_scl = _voigt_mandel_maps_cpu(dim_n)
        return (
            u_idx.to(device=device),
            u_scl.to(device=device, dtype=dtype),
            p_a.to(device=device),
            p_b.to(device=device),
            p_scl.to(device=device, dtype=dtype),
        )
    return _voigt_mandel_maps_cached(dim_n, device.type, device.index, dtype)


def packed_voigt_to_mandel(v: torch.Tensor, dim_n: int) -> torch.Tensor:
    """Convert packed Voigt coordinates `(..., D_voigt)` to symmetric `(..., m, m)` Mandel matrix."""
    m = dim_n * (dim_n + 1) // 2
    expected_d = m * (m + 1) // 2
    if v.shape[-1] != expected_d:
        raise ValueError(f"Expected packed Voigt dim {expected_d} for dim_n={dim_n}, got {v.shape[-1]}.")
    u_idx, u_scl, _, _, _ = _get_voigt_mandel_maps(dim_n, v.device, v.dtype)
    return (v.index_select(-1, u_idx) * u_scl).reshape(*v.shape[:-1], m, m)


def mandel_to_packed_voigt(M: torch.Tensor, dim_n: int) -> torch.Tensor:
    """Symmetrize and pack a `(..., m, m)` Mandel matrix into `(..., D_voigt)` Voigt coordinates."""
    m = dim_n * (dim_n + 1) // 2
    if M.ndim < 2 or M.shape[-2:] != (m, m):
        raise ValueError(f"Expected trailing Mandel shape ({m}, {m}) for dim_n={dim_n}, got {tuple(M.shape[-2:])}.")
    _, _, p_a, p_b, p_scl = _get_voigt_mandel_maps(dim_n, M.device, M.dtype)
    M_flat = M.reshape(*M.shape[:-2], m * m)
    return (M_flat.index_select(-1, p_a) + M_flat.index_select(-1, p_b)) * p_scl


def packed_voigt_psd_square(
    v: torch.Tensor,
    dim_n: int,
    eps: float = 0.0,
) -> torch.Tensor:
    """Born-stable O(n)-equivariant PSD elasticity map `C = M : M + eps * I_sym` in packed space.

    Operates strictly on `(..., m, m)` Mandel matrices (`6x6` in 3D, `21` packed floats)
    without ever allocating an `n^4` tensor (`81` floats in 3D, `4096` in 8D). Exact match
    to `pack_symmetric(voigt_psd_square(unpack_symmetric(v, "voigt", dim_n), eps), "voigt")`.
    """
    M = packed_voigt_to_mandel(v, dim_n)  # (..., m, m), symmetric
    C = torch.matmul(M, M)
    if eps != 0.0:
        m = M.shape[-1]
        C = C + eps * _get_eye(m, v.device, v.dtype)
    return mandel_to_packed_voigt(C, dim_n)


# ---------------------------------------------------------------------------
# Matrix-free packed equivariant operator induction & PackedSymmetricPlanarLinear
# ---------------------------------------------------------------------------


@lru_cache(maxsize=128)
def _induced_packed_operators_f64(
    in_subspace: str,
    out_subspace: str,
    dim_n: int,
    group_key: str,
    tol: float = 1e-10,
) -> Tuple[torch.Tensor, bool, float]:
    """Compute a maximal linearly independent basis of packed operators `D_d^T: (R, D_in, D_out)`.

    Evaluates each diagram matrix-free on the orthonormal basis vectors `Q_in` (never
    forming an `(n^l, n^k)` matrix) and prunes dependent operators via two-pass DGKS
    orthogonalization in float64.
    """
    in_s = normalize_subspace(in_subspace)
    out_s = normalize_subspace(out_subspace)
    k = _SUBSPACE_ORDER[in_s]
    l = _SUBSPACE_ORDER[out_s]
    d_in = packed_dim(in_s, dim_n)
    d_out = packed_dim(out_s, dim_n)

    try:
        raw_basis = generate_basis(in_order=k, out_order=l, group=group_key, dim_n=dim_n)
    except ValueError:
        return torch.empty((0, d_in, d_out), dtype=torch.float64), False, 0.0

    Q_in = _build_basis_cpu_f64(in_s, dim_n)  # (d_in, n^k)
    Q_out = _build_basis_cpu_f64(out_s, dim_n)  # (d_out, n^l)
    Q_in_t = Q_in.reshape(1, d_in, *((dim_n,) * k))
    eye = torch.eye(dim_n, dtype=torch.float64)

    ops_list = []
    with torch.no_grad():
        for fac in raw_basis:
            y = apply_factorization(fac, Q_in_t, dim_n=dim_n, group=group_key, eye=eye)
            y_flat = y.reshape(d_in, dim_n ** l)
            # Induced transpose operator: (d_in, d_out) = (Q_out @ D_d @ Q_in^T)^T
            op_t = y_flat @ Q_out.t()
            ops_list.append(op_t)

    if not ops_list:
        return torch.empty((0, d_in, d_out), dtype=torch.float64), False, 0.0

    # Two-pass DGKS Gram-Schmidt to keep a maximal linearly independent subset
    M = torch.stack([op.reshape(-1) for op in ops_list], dim=1)  # (d_in * d_out, num_raw)
    num_rows, num_cols = M.shape
    Q_orth = torch.empty((num_rows, num_cols), dtype=torch.float64)
    kept_ops = []
    rank = 0
    for j in range(num_cols):
        v = M[:, j]
        orig_norm = float(v.norm().item())
        if orig_norm < tol:
            continue
        if rank > 0:
            Qk = Q_orth[:, :rank]
            v = v - Qk @ (Qk.t() @ v)
            v = v - Qk @ (Qk.t() @ v)
        else:
            v = v.clone()
        v_norm = float(v.norm().item())
        if v_norm > tol * orig_norm:
            Q_orth[:, rank] = v / v_norm
            rank += 1
            kept_ops.append(ops_list[j])

    if not kept_ops:
        return torch.empty((0, d_in, d_out), dtype=torch.float64), False, 0.0

    stacked = torch.stack(kept_ops, dim=0).contiguous()  # (R, d_in, d_out)

    # Detect exact scalar-identity fast path (e.g. stf4->stf4, stf2->stf2, vector->vector, scalar->scalar)
    is_scalar_id = False
    id_scale = 1.0
    if len(kept_ops) == 1 and d_in == d_out:
        eye_d = torch.eye(d_in, dtype=torch.float64)
        c = float(stacked[0].diagonal().mean().item())
        if abs(c) > tol and float((stacked[0] - c * eye_d).abs().max().item()) < 1e-11 * max(1.0, abs(c)):
            is_scalar_id = True
            id_scale = c

    return stacked, is_scalar_id, id_scale


def _choose_chunk_r(B: int, C: int, R: int, D: int, elem_bytes: int) -> int:
    """Choose operator chunk size balancing batched-GEMM throughput against bounded scratch VRAM."""
    per_r = max(1, B * C * D * elem_bytes)
    # Keep transient scratch <= ~2 MB (and at most 3 ops/chunk) so peak VRAM stays strictly below ambient
    budget = 2 * 1024 * 1024
    return max(1, min(R, 3, budget // per_r))


@torch.library.custom_op("planar_eq::packed_sym_linear", mutates_args=())
def _packed_sym_linear_op(
    x: torch.Tensor,
    weight: torch.Tensor,
    ops_t: torch.Tensor,
) -> torch.Tensor:
    """Memory-efficient chunked-GEMM packed symmetric linear op: Y = sum_r (W_r @ X) @ D_r.

    Batches `chunk_r` operators per BLAS GEMM for high throughput while never saving the
    R-expanded `(B, C_in, R, D_out)` intermediate for backward, delivering both multi-fold
    speedup and multi-fold VRAM reduction. 100% `torch.compile(fullgraph=True)`-safe.
    """
    R, C_out, C_in = weight.shape
    B, _, D_in = x.shape
    D_out = ops_t.shape[2]
    chunk_r = _choose_chunk_r(B, C_in, R, D_out, x.element_size())

    out = x.new_zeros((B, C_out, D_out))
    for r0 in range(0, R, chunk_r):
        r1 = min(r0 + chunk_r, R)
        cr = r1 - r0
        ops_c = ops_t[r0:r1].permute(1, 0, 2).reshape(D_in, cr * D_out)
        h = torch.matmul(x, ops_c).reshape(B, C_in, cr, D_out).transpose(1, 2).reshape(B, cr * C_in, D_out)
        w_c = weight[r0:r1].permute(1, 0, 2).reshape(C_out, cr * C_in)
        out.add_(torch.matmul(w_c, h))
    return out


@_packed_sym_linear_op.register_fake
def _packed_sym_linear_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    ops_t: torch.Tensor,
) -> torch.Tensor:
    return torch.empty((x.shape[0], weight.shape[1], ops_t.shape[2]), device=x.device, dtype=x.dtype)


def _packed_sym_linear_setup(ctx, inputs, output):
    x, weight, ops_t = inputs
    ctx.save_for_backward(x, weight, ops_t)


@torch.library.custom_op("planar_eq::packed_sym_linear_bwd", mutates_args=())
def _packed_sym_linear_bwd_op(
    grad_out: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    ops_t: torch.Tensor,
    need_x: bool,
    need_w: bool,
) -> Tuple[torch.Tensor, torch.Tensor]:
    R, C_out, C_in = weight.shape
    B, _, D_in = x.shape
    D_out = ops_t.shape[2]
    chunk_r = _choose_chunk_r(B, max(C_in, C_out), R, max(D_in, D_out), x.element_size())

    dx = x.new_zeros((B, C_in, D_in)) if need_x else x.new_empty((0,))
    dw = torch.empty((R, C_out, C_in), device=weight.device, dtype=weight.dtype) if need_w else weight.new_empty((0,))

    if need_w:
        go_2d = grad_out.transpose(0, 1).reshape(C_out, B * D_out)

    for r0 in range(0, R, chunk_r):
        r1 = min(r0 + chunk_r, R)
        cr = r1 - r0
        if need_x:
            # gt: (B, cr * C_in, D_out) = (cr * C_in, C_out) @ (B, C_out, D_out)
            wt_c = weight[r0:r1].permute(0, 2, 1).reshape(cr * C_in, C_out)
            gt = torch.matmul(wt_c, grad_out).reshape(B, cr, C_in, D_out).transpose(1, 2).reshape(B, C_in, cr * D_out)
            ops_t_c = ops_t[r0:r1].permute(0, 2, 1).reshape(cr * D_out, D_in)
            dx.add_(torch.matmul(gt, ops_t_c))
        if need_w:
            ops_c = ops_t[r0:r1].permute(1, 0, 2).reshape(D_in, cr * D_out)
            h = torch.matmul(x, ops_c).reshape(B, C_in, cr, D_out)
            # (C_out, B*D_out) @ (B*D_out, cr*C_in) -> (C_out, cr, C_in) -> (cr, C_out, C_in)
            h_2d = h.permute(2, 1, 0, 3).reshape(cr * C_in, B * D_out)
            dw[r0:r1] = torch.matmul(go_2d, h_2d.t()).reshape(C_out, cr, C_in).permute(1, 0, 2).to(weight.dtype)
    return dx, dw


@_packed_sym_linear_bwd_op.register_fake
def _packed_sym_linear_bwd_fake(
    grad_out: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    ops_t: torch.Tensor,
    need_x: bool,
    need_w: bool,
) -> Tuple[torch.Tensor, torch.Tensor]:
    dx = torch.empty_like(x) if need_x else torch.empty((0,), device=x.device, dtype=x.dtype)
    dw = torch.empty_like(weight) if need_w else torch.empty((0,), device=weight.device, dtype=weight.dtype)
    return dx, dw


def _packed_sym_linear_bwd(ctx, grad_out: torch.Tensor):
    x, weight, ops_t = ctx.saved_tensors
    need_x = bool(ctx.needs_input_grad[0])
    need_w = bool(ctx.needs_input_grad[1])
    dx, dw = _packed_sym_linear_bwd_op(grad_out, x, weight, ops_t, need_x, need_w)
    return (dx if need_x else None), (dw if need_w else None), None


_packed_sym_linear_op.register_autograd(_packed_sym_linear_bwd, setup_context=_packed_sym_linear_setup)


class PackedSymmetricPlanarLinear(nn.Module):
    """Equivariant linear layer operating directly on compact packed symmetric tensors.

    Maps `(B, C_in, D_in) -> (B, C_out, D_out)` for any pair of symmetric subspaces
    (`'scalar'`, `'vector'`, `'sym2'`, `'stf2'`, `'voigt'`, `'stf4'`) under `O(n)` or `SO(n)`,
    with **zero** ambient `n^k` or `n^l` activation allocations at runtime.

    Examples:
      - `Voigt -> Voigt` in 3D: `(B, C, 21) -> (B, C, 21)` (`9` basis ops, **3.86x smaller** than `3^4 = 81`)
      - `STF_4 -> STF_4` in 3D: `(B, C, 9)  -> (B, C, 9)`  (`1` scalar-identity GEMM, **9.0x smaller**)
      - `STF_4 -> STF_4` in 8D: `(B, C, 294)-> (B, C, 294)` (**13.9x smaller** than `8^4 = 4096`)
    """

    def __init__(
        self,
        in_subspace: SubspaceName,
        out_subspace: SubspaceName,
        in_channels: int,
        out_channels: int,
        dim_n: int,
        group: str = "O(n)",
        bias: bool = False,
    ) -> None:
        super().__init__()
        self.in_subspace = normalize_subspace(in_subspace)
        self.out_subspace = normalize_subspace(out_subspace)
        self.in_order = subspace_order(self.in_subspace)
        self.out_order = subspace_order(self.out_subspace)
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.dim_n = dim_n
        self.group = normalize_group(group)
        if self.group not in ("on", "son"):
            raise ValueError(
                f"PackedSymmetricPlanarLinear supports 'O(n)' and 'SO(n)', got {group!r}."
            )

        self.in_dim = packed_dim(self.in_subspace, dim_n)
        self.out_dim = packed_dim(self.out_subspace, dim_n)

        ops_t, is_scalar_id, id_scale = _induced_packed_operators_f64(
            self.in_subspace, self.out_subspace, dim_n, self.group
        )
        self._num_basis = int(ops_t.shape[0])
        self._is_scalar_id = is_scalar_id
        self._id_scale = id_scale

        if self._num_basis > 0 and not is_scalar_id:
            # Store compact (R, D_in, D_out) projection table for low-VRAM packed contraction
            ops_buf = ops_t.to(dtype=torch.get_default_dtype()).contiguous()
            self.register_buffer("_ops_T", ops_buf, persistent=False)
        else:
            self.register_buffer("_ops_T", None, persistent=False)

        self.weight = nn.Parameter(
            torch.empty(self._num_basis, out_channels, in_channels)
        )
        if self._num_basis > 0:
            nn.init.normal_(
                self.weight,
                mean=0.0,
                std=(1.0 / max(self._num_basis * in_channels, 1)) ** 0.5,
            )

        if bias:
            if self.out_subspace != "scalar":
                raise ValueError(
                    f"Scalar bias is only equivariant for out_subspace='scalar', got {out_subspace!r}."
                )
            self.bias = nn.Parameter(torch.zeros(out_channels))
        else:
            self.register_parameter("bias", None)

    def _apply(self, fn, recurse=True):
        res = super()._apply(fn, recurse=recurse)
        # Preserve full float64 precision when converting a default-fp32 layer via .double()
        if self._ops_T is not None and self._ops_T.dtype == torch.float64:
            ops_t, _, _ = _induced_packed_operators_f64(
                self.in_subspace, self.out_subspace, self.dim_n, self.group
            )
            self._ops_T.copy_(ops_t.to(device=self._ops_T.device, dtype=torch.float64))
        return res

    @property
    def num_basis(self) -> int:
        return self._num_basis

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3 or x.shape[1] != self.in_channels or x.shape[2] != self.in_dim:
            raise ValueError(
                f"Expected packed input of shape (B, {self.in_channels}, {self.in_dim}), "
                f"got {tuple(x.shape)}."
            )
        B = x.shape[0]
        if self._num_basis == 0:
            out = x.new_zeros((B, self.out_channels, self.out_dim))
        elif self._is_scalar_id:
            w = self.weight[0]
            if w.dtype != x.dtype:
                w = w.to(dtype=x.dtype)
            if self._id_scale != 1.0:
                w = w * self._id_scale
            out = torch.matmul(w, x)
        else:
            ops_t = self._ops_T
            if ops_t.dtype != x.dtype:
                ops_t = ops_t.to(dtype=x.dtype)
            w = self.weight if self.weight.dtype == x.dtype else self.weight.to(dtype=x.dtype)
            out = _packed_sym_linear_op(x, w, ops_t)
        if self.bias is not None:
            out = out + self.bias.view(1, self.out_channels, 1)
        return out

    def extra_repr(self) -> str:
        return (
            f"in_subspace={self.in_subspace!r} (D={self.in_dim}), "
            f"out_subspace={self.out_subspace!r} (D={self.out_dim}), "
            f"in_channels={self.in_channels}, out_channels={self.out_channels}, "
            f"dim_n={self.dim_n}, group={self.group!r}, num_basis={self._num_basis}"
        )
