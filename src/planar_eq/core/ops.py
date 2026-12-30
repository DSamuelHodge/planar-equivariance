"""Matrix-free execution kernels for O(n), SO(n), Sp(n), and S_n planar diagrams.

Every kernel operates on tensors of shape `(B, C, *spatial_axes)` without ever
materializing dense `(n^l, n^k)` basis operator matrices or `n^n` Levi-Civita tensors.
"""

from __future__ import annotations

from functools import lru_cache
from itertools import combinations, permutations
from typing import List, Optional, Tuple

import torch

from planar_eq.core.diagrams import Factorization, normalize_group


def _is_compiling() -> bool:
    return hasattr(torch, "compiler") and torch.compiler.is_compiling()


def _is_identity_perm(perm: Tuple[int, ...]) -> bool:
    return all(p == i for i, p in enumerate(perm))


# ---------------------------------------------------------------------------
# Cached immutable algebraic constants (bypassed during compile/export tracing)
# ---------------------------------------------------------------------------


def _make_device(device_type: str, device_index: Optional[int]) -> torch.device:
    return torch.device(device_type, device_index) if device_index is not None else torch.device(device_type)


@lru_cache(maxsize=32)
def _eye_cached(
    n: int,
    device_type: str,
    device_index: Optional[int],
    dtype: torch.dtype,
) -> torch.Tensor:
    return torch.eye(n, device=_make_device(device_type, device_index), dtype=dtype)


def _get_eye(
    n: int,
    device: torch.device,
    dtype: torch.dtype,
    eye: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if eye is not None:
        return eye
    if _is_compiling():
        return torch.eye(n, device=device, dtype=dtype)
    return _eye_cached(n, device.type, device.index, dtype)


def _build_symplectic_form(n: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    m = n // 2
    I = torch.eye(m, device=device, dtype=dtype)
    Z = torch.zeros((m, m), device=device, dtype=dtype)
    return torch.cat([torch.cat([Z, I], dim=1), torch.cat([-I, Z], dim=1)], dim=0)


@lru_cache(maxsize=32)
def _symplectic_form_cached(
    n: int,
    device_type: str,
    device_index: Optional[int],
    dtype: torch.dtype,
) -> torch.Tensor:
    return _build_symplectic_form(n, _make_device(device_type, device_index), dtype)


def symplectic_form(
    n: int,
    device: Optional[torch.device] = None,
    dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    """Return the standard skew-symmetric symplectic form J = [[0, I], [-I, 0]]."""
    if n % 2 != 0:
        raise ValueError(f"Sp(n) requires even dimension n, got {n}.")
    dev = torch.device(device) if device is not None else torch.device("cpu")
    dt = dtype if dtype is not None else torch.get_default_dtype()
    if _is_compiling():
        return _build_symplectic_form(n, dev, dt)
    return _symplectic_form_cached(n, dev.type, dev.index, dt)


@lru_cache(maxsize=32)
def _kronecker_delta_cached(
    n: int,
    rank: int,
    device_type: str,
    device_index: Optional[int],
    dtype: torch.dtype,
) -> torch.Tensor:
    dev = _make_device(device_type, device_index)
    delta = torch.ones(n, device=dev, dtype=dtype)
    for _ in range(rank - 1):
        delta = torch.diag_embed(delta)
    return delta


def _get_kronecker_delta(n: int, rank: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    if _is_compiling():
        delta = torch.ones(n, device=device, dtype=dtype)
        for _ in range(rank - 1):
            delta = torch.diag_embed(delta)
        return delta
    return _kronecker_delta_cached(n, rank, device.type, device.index, dtype)


@lru_cache(maxsize=32)
def _levi_civita_dense_3_cached(
    device_type: str,
    device_index: Optional[int],
    dtype: torch.dtype,
) -> torch.Tensor:
    eps = torch.zeros((3, 3, 3), device=_make_device(device_type, device_index), dtype=dtype)
    eps[0, 1, 2] = eps[1, 2, 0] = eps[2, 0, 1] = 1.0
    eps[0, 2, 1] = eps[2, 1, 0] = eps[1, 0, 2] = -1.0
    return eps


@lru_cache(maxsize=16)
def _levi_civita_sparse_cpu(n: int) -> Tuple[Tuple[Tuple[int, ...], ...], Tuple[float, ...]]:
    """Precompute the n! nonzero indices and signs of the rank-n Levi-Civita tensor."""
    if n > 7:
        raise ValueError(
            f"Explicit Levi-Civita contraction has n!={n}! terms; supported for n <= 7."
        )
    indices: List[Tuple[int, ...]] = []
    signs: List[float] = []
    for perm in permutations(range(n)):
        inversions = sum(
            1 for i in range(n) for j in range(i + 1, n) if perm[i] > perm[j]
        )
        indices.append(perm)
        signs.append(-1.0 if (inversions % 2) else 1.0)
    return tuple(indices), tuple(signs)


@lru_cache(maxsize=32)
def _levi_civita_flat_cached(
    n: int,
    device_type: str,
    device_index: Optional[int],
    dtype: torch.dtype,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Precompute flat gather indices (n!,) and signs (n!,) for full-contraction epsilon."""
    perms, signs = _levi_civita_sparse_cpu(n)
    flat: List[int] = []
    for perm in perms:
        idx = 0
        for v in perm:
            idx = idx * n + v
        flat.append(idx)
    dev = _make_device(device_type, device_index)
    return (
        torch.tensor(flat, device=dev, dtype=torch.long),
        torch.tensor(signs, device=dev, dtype=dtype),
    )


def _build_hodge_complement_cpu(
    dim_n: int,
    f_b: int,
    f_t: int,
) -> Tuple[Tuple[int, ...], Tuple[int, ...], Tuple[float, ...]]:
    """Build sorted complement pairs (I, J) of size C(n, f_t) and parity sgn(I, J).

    Avoids O(n!) enumeration completely: for SO(8) 4->4 this has only C(8,4)=70 entries
    instead of 8!=40,320; for SO(10) 5->5 only C(10,5)=252 instead of 10!=3,628,800.
    """
    i_flats: List[int] = []
    j_flats: List[int] = []
    signs: List[float] = []
    all_idx = tuple(range(dim_n))
    for top_combo in combinations(all_idx, f_t):
        top_set = set(top_combo)
        bot_combo = tuple(v for v in all_idx if v not in top_set)

        i_flat = 0
        for v in top_combo:
            i_flat = i_flat * dim_n + v
        j_flat = 0
        for v in bot_combo:
            j_flat = j_flat * dim_n + v

        # Both top_combo and bot_combo are strictly increasing, so inversions occur only across (top, bot)
        inv = 0
        for a in top_combo:
            for b in bot_combo:
                if a > b:
                    inv += 1

        i_flats.append(i_flat)
        j_flats.append(j_flat)
        signs.append(-1.0 if (inv % 2) else 1.0)
    return tuple(i_flats), tuple(j_flats), tuple(signs)


@lru_cache(maxsize=64)
def _hodge_complement_cpu(
    dim_n: int,
    f_b: int,
    f_t: int,
) -> Tuple[Tuple[int, ...], Tuple[int, ...], Tuple[float, ...]]:
    return _build_hodge_complement_cpu(dim_n, f_b, f_t)


@lru_cache(maxsize=64)
def _hodge_complement_cached(
    dim_n: int,
    f_b: int,
    f_t: int,
    device_type: str,
    device_index: Optional[int],
    dtype: torch.dtype,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    i_flats, j_flats, signs = _hodge_complement_cpu(dim_n, f_b, f_t)
    dev = _make_device(device_type, device_index)
    return (
        torch.tensor(i_flats, device=dev, dtype=torch.long),
        torch.tensor(j_flats, device=dev, dtype=torch.long),
        torch.tensor(signs, device=dev, dtype=dtype),
    )


def _alternating_sum(x: torch.Tensor, m: int) -> torch.Tensor:
    """Exact alternating sum over all m! permutations of the trailing `m` axes in O(m^2) ops.

    Uses the nested coset chain S_1 < S_2 < ... < S_m: at step r, sums the r signed
    coset shifts moving each axis into the leading position of the trailing r axes.
    """
    if m <= 1:
        return x
    ndim = x.ndim
    h = x
    for r in range(2, m + 1):
        start = ndim - r
        prefix = list(range(start))
        tail = list(range(start, ndim))
        acc = h
        for s in range(1, r):
            # Move input axis s to the front of tail (inverse perm puts tail[0] at pos s)
            perm = prefix + tail[1 : s + 1] + [tail[0]] + tail[s + 1 :]
            term = h.permute(*perm)
            acc = (acc - term) if (s % 2 == 1) else (acc + term)
        h = acc
    return h


def _apply_levi_civita_sparse(
    x: torch.Tensor,
    dim_n: int,
    f_b: int,
    f_t: int,
) -> torch.Tensor:
    """Contract the trailing `f_b` spatial axes of `x` with epsilon_{i_1..i_n}.

    Works for arbitrary `dim_n >= 1` with zero `n^n` dense tensor materialization and
    zero `n!` explosion:
      - `dim_n == 3`: exact zero-loop specializations.
      - `f_t == 0` and `dim_n <= 7`: single cached flat-gather + dot-product matmul.
      - General `(dim_n, f_b, f_t)` (including `dim_n >= 8`, e.g. `SO(8) 4->4`, `SO(10) 5->5`):
        Factorized Hodge Star `Alt_{f_t} o Scatter_{C(n, f_t)} o Sign o Gather_{C(n, f_b)} o Alt_{f_b}`
        running in O(f_b^2 n^{f_b} + f_t^2 n^{f_t}) with exact autograd and `torch.compile` safety.

    Input shape:  `(B, C, *rest, *free_bottom)`  where `len(free_bottom) == f_b`
    Output shape: `(B, C, *rest, *free_top)`     where `len(free_top) == f_t`
    """
    if f_b + f_t != dim_n:
        raise ValueError(
            f"SO({dim_n}) free-vertex block requires f_b + f_t == {dim_n}, got {f_b} + {f_t}."
        )

    # Exact zero-loop specializations for all four dim_n == 3 cases
    if dim_n == 3:
        if f_b == 2 and f_t == 1:
            return torch.stack(
                [
                    x[..., 1, 2] - x[..., 2, 1],
                    x[..., 2, 0] - x[..., 0, 2],
                    x[..., 0, 1] - x[..., 1, 0],
                ],
                dim=-1,
            )
        if f_b == 3 and f_t == 0:
            return (
                x[..., 0, 1, 2]
                - x[..., 0, 2, 1]
                + x[..., 1, 2, 0]
                - x[..., 1, 0, 2]
                + x[..., 2, 0, 1]
                - x[..., 2, 1, 0]
            )
        if f_b == 1 and f_t == 2:
            v0, v1, v2 = x[..., 0], x[..., 1], x[..., 2]
            zero = torch.zeros_like(v0)
            row0 = torch.stack([zero, v2, -v1], dim=-1)
            row1 = torch.stack([-v2, zero, v0], dim=-1)
            row2 = torch.stack([v1, -v0, zero], dim=-1)
            return torch.stack([row0, row1, row2], dim=-2)
        if f_b == 0 and f_t == 3:
            eps3 = (
                _levi_civita_dense_3_cached(x.device.type, x.device.index, x.dtype)
                if not _is_compiling()
                else torch.tensor(
                    [
                        [[0, 0, 0], [0, 0, 1], [0, -1, 0]],
                        [[0, 0, -1], [0, 0, 0], [1, 0, 0]],
                        [[0, 1, 0], [-1, 0, 0], [0, 0, 0]],
                    ],
                    device=x.device,
                    dtype=x.dtype,
                )
            )
            return x.reshape(*x.shape, 1, 1, 1) * eps3

    base_shape = x.shape[: x.ndim - f_b]
    out_shape = base_shape + (dim_n,) * f_t

    # Fast single-matmul contraction when all n indices are contracted (f_t == 0) and n <= 7
    if f_t == 0 and dim_n <= 7:
        if not _is_compiling():
            flat_idx, sgn_vec = _levi_civita_flat_cached(dim_n, x.device.type, x.device.index, x.dtype)
        else:
            perms, signs = _levi_civita_sparse_cpu(dim_n)
            flat = []
            for perm in perms:
                idx = 0
                for v in perm:
                    idx = idx * dim_n + v
                flat.append(idx)
            flat_idx = torch.tensor(flat, device=x.device, dtype=torch.long)
            sgn_vec = torch.tensor(signs, device=x.device, dtype=x.dtype)
        x_flat = x.reshape(*base_shape, dim_n ** f_b)
        return torch.matmul(x_flat.index_select(-1, flat_idx), sgn_vec)

    # Factorized Hodge Star: works for arbitrary dim_n (no n <= 7 cap)
    if not _is_compiling():
        i_flat, j_flat, pair_signs = _hodge_complement_cached(
            dim_n, f_b, f_t, x.device.type, x.device.index, x.dtype
        )
    else:
        i_f, j_f, sgns = _build_hodge_complement_cpu(dim_n, f_b, f_t)
        i_flat = torch.tensor(i_f, device=x.device, dtype=torch.long)
        j_flat = torch.tensor(j_f, device=x.device, dtype=torch.long)
        pair_signs = torch.tensor(sgns, device=x.device, dtype=x.dtype)

    if f_b > 0:
        x_alt = _alternating_sum(x, f_b)
        vals = x_alt.reshape(*base_shape, dim_n ** f_b).index_select(-1, j_flat)
    else:
        vals = x.unsqueeze(-1)

    if f_t == 0:
        return vals.squeeze(-1)

    vals = vals * pair_signs
    z = x.new_zeros(*base_shape, dim_n ** f_t).index_copy(-1, i_flat, vals)
    return _alternating_sum(z.reshape(out_shape), f_t)


def _apply_classical_matrix_free(
    fac: Factorization,
    x: torch.Tensor,
    dim_n: int,
    group_key: str,
    eye: Optional[torch.Tensor] = None,
    symp_j: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Execute O(n), SO(n), or Sp(n) diagram matrix-free on `(B, C, *spatial)`."""
    h = x
    if fac.sigma_in and not _is_identity_perm(fac.sigma_in):
        h = h.permute(0, 1, *(p + 2 for p in fac.sigma_in))

    p = fac.planar
    f_b = p.free_bottom_count
    f_t = p.free_top_count

    # Block 4 (SO(n) only): Free-vertex Levi-Civita block on trailing f_b axes
    if f_b > 0 or f_t > 0:
        if group_key != "son":
            raise ValueError(f"Free-vertex block is only valid for SO(n), got {group_key}.")
        h = _apply_levi_civita_sparse(h, dim_n=dim_n, f_b=f_b, f_t=f_t)
        # Temporarily move f_t free output axes right after (B, C) so bottom_pairs remain at tail
        if f_t > 0:
            n_rest = (h.ndim - 2) - f_t
            if n_rest > 0:
                perm_front = [0, 1] + list(range(2 + n_rest, h.ndim)) + list(range(2, 2 + n_rest))
                h = h.permute(*perm_front)

    # Block 3: Contract bottom_pairs (right-most 2r spatial axes)
    if p.num_bottom_pairs > 0:
        if group_key == "spn":
            J = symp_j if symp_j is not None else symplectic_form(dim_n, device=h.device, dtype=h.dtype)
            J_flat = J.reshape(-1)
            n2 = dim_n * dim_n
            for _ in range(p.num_bottom_pairs):
                h = torch.matmul(h.reshape(*h.shape[:-2], n2), J_flat)
        else:
            # O(n)/SO(n): zero-copy strided diagonal trace (no matmul, no .contiguous())
            for _ in range(p.num_bottom_pairs):
                h = h.diagonal(dim1=-2, dim2=-1).sum(dim=-1)

    # Block 2: Through-strings (identity on surviving spatial axes)

    # Block 1: Insert top_pairs (each cup inserts 2 axes)
    if p.num_top_pairs > 0:
        if group_key == "spn":
            form = symp_j if symp_j is not None else symplectic_form(dim_n, device=h.device, dtype=h.dtype)
        else:
            form = _get_eye(dim_n, h.device, h.dtype, eye=eye)
        for _ in range(p.num_top_pairs):
            h = h.unsqueeze(-1).unsqueeze(-1) * form

    # Reconstruct canonical planar output layout: [ top_pairs (2p) | through (q) | free_top (f_t) ]
    spatial_ndim = h.ndim - 2
    n_top_axes = 2 * p.num_top_pairs
    n_through = spatial_ndim - n_top_axes - f_t

    if n_top_axes > 0 or f_t > 0:
        # Currently after (B, C): [ free_top (f_t) | through (q) | top_pairs (2p) ]
        canonical = (
            list(range(f_t + n_through, spatial_ndim))
            + list(range(f_t, f_t + n_through))
            + list(range(0, f_t))
        )
        out_perm = tuple(canonical[idx] for idx in fac.sigma_out) if fac.sigma_out else tuple(canonical)
        if not _is_identity_perm(out_perm):
            h = h.permute(0, 1, *(idx + 2 for idx in out_perm))
    elif fac.sigma_out and not _is_identity_perm(fac.sigma_out):
        h = h.permute(0, 1, *(idx + 2 for idx in fac.sigma_out))

    if p.sign != 1.0:
        h = h * p.sign
    return h


def _collapse_sn_axes(
    t: torch.Tensor,
    axes: Tuple[int, ...],
    current_pos: List[int],
) -> Tuple[torch.Tensor, int]:
    """Tie the given original bottom axes equal via diagonal extraction; keep one axis at tail."""
    k = len(current_pos)
    cur = sorted((current_pos[a], a) for a in axes)
    lead_orig = cur[0][1]
    for _, rem_orig in reversed(cur[1:]):
        pos_a = current_pos[lead_orig]
        pos_b = current_pos[rem_orig]
        t = t.diagonal(dim1=pos_a + 2, dim2=pos_b + 2)
        lo, hi = (pos_a, pos_b) if pos_a < pos_b else (pos_b, pos_a)
        for idx_orig in range(k):
            cp = current_pos[idx_orig]
            if cp < 0 or cp == lo or cp == hi:
                current_pos[idx_orig] = -1
            else:
                current_pos[idx_orig] = cp - (1 if cp > lo else 0) - (1 if cp > hi else 0)
        current_pos[lead_orig] = t.ndim - 3
    return t, current_pos[lead_orig]


def _apply_sn_matrix_free(
    fac: Factorization,
    x: torch.Tensor,
    dim_n: int,
) -> torch.Tensor:
    """Execute an S_n set-partition diagram on `(B, C, *spatial)` matrix-free.

    For a set partition `pi` of bottom axes {0..k-1} U top axes {0..l-1}:
      - A bottom-only block `{b_1, ..., b_m}` ties those indices equal and sums over 0..n-1.
      - A cross block `({b_1, ..., b_m}, {t_1, ..., t_r})` ties all those bottom AND top
        indices equal (via diagonal extraction on bottom + diag_embed onto top).
      - A top-only block `{t_1, ..., t_r}` introduces a new axis expanded as a Kronecker
        delta `delta_{t_1, ..., t_r}`.
    """
    p = fac.planar
    h = x
    k = h.ndim - 2
    current_pos = list(range(k))  # current_pos[orig_b] -> spatial axis index in h

    # 1. Bottom-only blocks: collapse to 1 axis (if |block| > 1) and sum over it
    for block in p.bottom_blocks:
        if len(block) == 1:
            pos = current_pos[block[0]]
        else:
            h, pos = _collapse_sn_axes(h, block, current_pos)
        h = h.sum(dim=pos + 2)
        for idx_orig in range(k):
            cp = current_pos[idx_orig]
            if cp == pos:
                current_pos[idx_orig] = -1
            elif cp > pos:
                current_pos[idx_orig] = cp - 1

    # 2. Cross blocks: collapse bottom indices to 1 axis, then expand via diag_embed to len(top) axes
    cross_lead_origs: List[Tuple[int, Tuple[int, ...]]] = []
    for b_block, t_block in p.cross_blocks:
        if len(b_block) > 1:
            h, _ = _collapse_sn_axes(h, b_block, current_pos)
        cross_lead_origs.append((b_block[0], t_block))

    top_to_temp_pos = {}
    for lead_b, t_block in cross_lead_origs:
        pos = current_pos[lead_b]
        tail_sp = h.ndim - 3
        if pos != tail_sp:
            perm = [i for i in range(h.ndim) if i != pos + 2] + [pos + 2]
            h = h.permute(*perm)
            for idx_orig in range(k):
                cp = current_pos[idx_orig]
                if cp == pos:
                    current_pos[idx_orig] = tail_sp
                elif cp > pos:
                    current_pos[idx_orig] = cp - 1
            for t_key in top_to_temp_pos:
                if top_to_temp_pos[t_key] > pos:
                    top_to_temp_pos[t_key] -= 1

        for _ in range(len(t_block) - 1):
            h = torch.diag_embed(h)

        n_sp = h.ndim - 2
        for j, t_slot in enumerate(t_block):
            top_to_temp_pos[t_slot] = n_sp - len(t_block) + j

    # 3. Top-only blocks: introduce delta_{t_1, ..., t_r}
    for t_block in p.top_blocks:
        r = len(t_block)
        if r == 1:
            h = h.unsqueeze(-1).expand(*h.shape, dim_n)
        else:
            delta = _get_kronecker_delta(dim_n, r, h.device, h.dtype)
            h = h.reshape(*h.shape, *((1,) * r)) * delta.reshape(
                1, 1, *((1,) * (h.ndim - 2)), *delta.shape
            )
        n_sp = h.ndim - 2
        for j, t_slot in enumerate(t_block):
            top_to_temp_pos[t_slot] = n_sp - r + j

    # 4. Permute all top slots into order 0..l-1 (skip if already in order)
    l = len(top_to_temp_pos)
    if l > 0:
        out_perm = tuple(top_to_temp_pos[j] for j in range(l))
        if not _is_identity_perm(out_perm):
            h = h.permute(0, 1, *(idx + 2 for idx in out_perm))
    return h


def apply_factorization(
    fac: Factorization,
    x: torch.Tensor,
    dim_n: int,
    group: str = "O(n)",
    eye: Optional[torch.Tensor] = None,
    symp_j: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Unified matrix-free executor for O(n), SO(n), Sp(n), and S_n factorizations.

    Args:
        fac:    Factorization produced by `planar_eq.diagrams.generate_basis`.
        x:      Input tensor of shape `(B, C, *spatial_axes)`.
        dim_n:  Vector space dimension n.
        group:  One of 'O(n)', 'SO(n)', 'Sp(n)', 'S_n'.
        eye:    Optional pre-allocated identity buffer of shape `(n, n)`.
        symp_j: Optional pre-allocated symplectic form buffer of shape `(n, n)`.
    """
    g = normalize_group(group)
    if g == "sn":
        return _apply_sn_matrix_free(fac, x, dim_n=dim_n)
    return _apply_classical_matrix_free(fac, x, dim_n=dim_n, group_key=g, eye=eye, symp_j=symp_j)


# ---------------------------------------------------------------------------
# O(n)-equivariant index symmetrizers & Brauer-trace STF idempotents
# ---------------------------------------------------------------------------


def symmetrize_rank2(t: torch.Tensor) -> torch.Tensor:
    """Project trailing 2 spatial axes `(..., i, j)` onto symmetric rank-2 tensors."""
    return 0.5 * (t + t.transpose(-2, -1))


def symmetrize_minor_rank4(t: torch.Tensor) -> torch.Tensor:
    """Project trailing 4 spatial axes `(..., i, j, k, l)` onto minor-symmetric tensors.

    Enforces `T_{ijkl} = T_{jikl} = T_{ijlk}` (e.g., outer products of symmetric rank-2 tensors).
    """
    t = 0.5 * (t + t.transpose(-4, -3))
    t = 0.5 * (t + t.transpose(-2, -1))
    return t


def symmetrize_voigt(t: torch.Tensor) -> torch.Tensor:
    """Project trailing 4 spatial axes `(..., i, j, k, l)` onto Voigt elasticity symmetry.

    Enforces minor symmetries `C_{ijkl} = C_{jikl} = C_{ijlk}` and major symmetry `C_{ijkl} = C_{klij}`.
    """
    t = symmetrize_minor_rank4(t)
    return 0.5 * (t + t.transpose(-4, -2).transpose(-3, -1))


def symmetrize_total_rank4(t: torch.Tensor) -> torch.Tensor:
    """Project trailing 4 spatial axes `(..., i, j, k, l)` onto totally symmetric rank-4 tensors.

    Uses the 3 cosets of the 8-element Voigt subgroup D_4 inside S_4 (exact average over all 24
    index permutations in 5 tensor operations).
    """
    v = symmetrize_voigt(t)
    return (v + v.transpose(-3, -2) + v.transpose(-3, -1)) / 3.0


def decompose_stf_rank2(
    t: torch.Tensor,
    eye: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Decompose a rank-2 tensor `(..., n, n)` into orthogonal O(n) Brauer-trace strata.

    Returns:
        `(t_iso, t_stf)` where:
          - `t_iso = (tr(T) / n) * I`  (pure `0e` isotropic part)
          - `t_stf = sym(T) - t_iso`   (pure `2e` symmetric trace-free part)
    """
    n = t.shape[-1]
    t_sym = symmetrize_rank2(t)
    I = _get_eye(n, t.device, t.dtype, eye=eye)
    tr_n = t_sym.diagonal(dim1=-2, dim2=-1).sum(dim=-1) / float(n)
    t_iso = tr_n.unsqueeze(-1).unsqueeze(-1) * I
    t_stf = t_sym - t_iso
    return t_iso, t_stf


def project_stf_rank2(
    t: torch.Tensor,
    eye: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Project a rank-2 tensor `(..., n, n)` onto its symmetric trace-free (`2e`) component."""
    _, t_stf = decompose_stf_rank2(t, eye=eye)
    return t_stf


def _build_sym3_dd(n: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    I = torch.eye(n, device=device, dtype=dtype)
    d = I.view(n, n, 1, 1) * I.view(1, 1, n, n)
    return d + d.permute(0, 2, 1, 3) + d.permute(0, 3, 2, 1)


@lru_cache(maxsize=32)
def _sym3_dd_cached(
    n: int,
    device_type: str,
    device_index: Optional[int],
    dtype: torch.dtype,
) -> torch.Tensor:
    return _build_sym3_dd(n, _make_device(device_type, device_index), dtype)


def _get_sym3_dd(n: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    if _is_compiling():
        return _build_sym3_dd(n, device, dtype)
    return _sym3_dd_cached(n, device.type, device.index, dtype)


def _build_voigt_eye_sym(n: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    I = torch.eye(n, device=device, dtype=dtype)
    return 0.5 * (
        I.view(n, 1, n, 1) * I.view(1, n, 1, n)
        + I.view(n, 1, 1, n) * I.view(1, n, n, 1)
    )


@lru_cache(maxsize=32)
def _voigt_eye_sym_cached(
    n: int,
    device_type: str,
    device_index: Optional[int],
    dtype: torch.dtype,
) -> torch.Tensor:
    return _build_voigt_eye_sym(n, _make_device(device_type, device_index), dtype)


@torch.library.custom_op("planar_eq::sym6_delta_tensor", mutates_args=())
def _sym6_delta_tensor_op(A: torch.Tensor) -> torch.Tensor:
    """Single-allocation O(n^3) scatter of sym_6(delta ⊗ A)_{ijkl} (zero 6x n^4 intermediates)."""
    n = A.shape[-1]
    out = torch.zeros(*A.shape[:-2], n, n, n, n, device=A.device, dtype=A.dtype)
    Au = A.unsqueeze(-1)
    out.diagonal(dim1=-4, dim2=-3).add_(Au)
    out.diagonal(dim1=-4, dim2=-2).add_(Au)
    out.diagonal(dim1=-4, dim2=-1).add_(Au)
    out.diagonal(dim1=-3, dim2=-2).add_(Au)
    out.diagonal(dim1=-3, dim2=-1).add_(Au)
    out.diagonal(dim1=-2, dim2=-1).add_(Au)
    return out


@_sym6_delta_tensor_op.register_fake
def _sym6_delta_tensor_fake(A: torch.Tensor) -> torch.Tensor:
    n = A.shape[-1]
    return torch.empty(*A.shape[:-2], n, n, n, n, device=A.device, dtype=A.dtype)


def _sym6_delta_tensor_bwd(ctx, grad_out: torch.Tensor) -> torch.Tensor:
    """Exact 6-trace adjoint of sym_6(delta ⊗ A)."""
    return (
        grad_out.diagonal(dim1=-4, dim2=-3).sum(dim=-1)
        + grad_out.diagonal(dim1=-4, dim2=-2).sum(dim=-1)
        + grad_out.diagonal(dim1=-4, dim2=-1).sum(dim=-1)
        + grad_out.diagonal(dim1=-3, dim2=-2).sum(dim=-1)
        + grad_out.diagonal(dim1=-3, dim2=-1).sum(dim=-1)
        + grad_out.diagonal(dim1=-2, dim2=-1).sum(dim=-1)
    )


_sym6_delta_tensor_op.register_autograd(_sym6_delta_tensor_bwd)


def _sym6_delta_tensor(A: torch.Tensor) -> torch.Tensor:
    """Compute sym_6(delta ⊗ A)_{ijkl} via single-allocation diagonal scatter (exact adjoint bwd)."""
    return _sym6_delta_tensor_op(A)


def decompose_stf_rank4(
    t: torch.Tensor,
    eye: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Decompose a rank-4 tensor `(..., n, n, n, n)` (after total symmetrization) into
    mutually orthogonal O(n) Brauer-trace strata `(S_0, S_2, S_4)` (`0e ⊕ 2e ⊕ 4e`).

    For any totally symmetric `S = S_0 + S_2 + S_4` in R^n:
      - `S_0 = [s / (n(n+2))] * sym_3(delta ⊗ delta)`
      - `S_2 = [1 / (n+4)] * sym_6(delta ⊗ A_stf)` where `A_{ij} = sum_k S_{ijkk}`
      - `S_4 = S - S_2 - S_0` (exact symmetric trace-free `4e` component)
    """
    n = t.shape[-1]
    S = symmetrize_total_rank4(t)
    I = _get_eye(n, t.device, t.dtype, eye=eye)

    # Single trace A_{ij} = sum_k S_{ijkk} and double trace s = tr(A)
    A = S.diagonal(dim1=-2, dim2=-1).sum(dim=-1)  # (..., n, n)
    s = A.diagonal(dim1=-2, dim2=-1).sum(dim=-1)  # (...)
    A_stf = A - (s / float(n)).unsqueeze(-1).unsqueeze(-1) * I

    sym3_dd = _get_sym3_dd(n, t.device, t.dtype)
    S_0 = (s / float(n * (n + 2))).reshape(*s.shape, 1, 1, 1, 1) * sym3_dd

    S_2 = _sym6_delta_tensor(A_stf) / float(n + 4)
    S_4 = S - S_2 - S_0
    return S_0, S_2, S_4


def project_stf_rank4(
    t: torch.Tensor,
    eye: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Project a rank-4 tensor `(..., n, n, n, n)` onto its symmetric trace-free (`4e`) component."""
    _, _, S_4 = decompose_stf_rank4(t, eye=eye)
    return S_4


def unit_vector_stf2(
    u: torch.Tensor,
    eye: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Compute exact symmetric trace-free rank-2 tensor `u_i u_j - (||u||^2 / n) delta_{ij}`."""
    n = u.shape[-1]
    I = _get_eye(n, u.device, u.dtype, eye=eye)
    r2 = (u * u).sum(dim=-1)
    return u.unsqueeze(-1) * u.unsqueeze(-2) - (r2 / float(n)).unsqueeze(-1).unsqueeze(-1) * I


def unit_vector_stf4(
    u: torch.Tensor,
    eye: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Compute exact symmetric trace-free rank-4 (`4e`) harmonic tensor from vector `u: (..., n)`.

    Uses the closed-form Brauer-trace idempotent:
        STF_4(u) = u^{⊗4} - [||u||^2 / (n+4)] sym_6(delta ⊗ u^{⊗2})
                   + [||u||^4 / ((n+2)(n+4))] sym_3(delta ⊗ delta)
    For n=3 and ||u||=1 this reduces to:
        u_i u_j u_k u_l - (1/7) sym_6(delta_{ij} u_k u_l) + (1/35) sym_3(delta_{ij} delta_{kl}).
    """
    n = u.shape[-1]
    r2 = (u * u).sum(dim=-1)  # (...)
    uu = u.unsqueeze(-1) * u.unsqueeze(-2)
    uuuu = uu.unsqueeze(-1).unsqueeze(-1) * uu.unsqueeze(-3).unsqueeze(-3)

    sym6_duu = _sym6_delta_tensor(uu)
    sym3_dd = _get_sym3_dd(n, u.device, u.dtype)

    c2 = (r2 / float(n + 4)).reshape(*r2.shape, 1, 1, 1, 1)
    c0 = ((r2 * r2) / float((n + 2) * (n + 4))).reshape(*r2.shape, 1, 1, 1, 1)
    return uuuu - c2 * sym6_duu + c0 * sym3_dd


def voigt_psd_square(
    M: torch.Tensor,
    eps: float = 0.0,
    eye: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Strictly O(n)-equivariant, Born-mechanically-stable PSD elasticity map C = M : M.

    Given any rank-4 tensor `M: (..., n, n, n, n)`, symmetrizes `M` into Voigt space `V_4`
    and computes `C_{ijkl} = sum_{p,q} M_{ijpq} M_{pqkl} + eps * I_sym_{ijkl}`.

    For every nonzero symmetric strain `e_{ij} = e_{ji}`, the elastic energy density satisfies:
        e : C : e = ||M : e||_F^2 + eps * ||e||_F^2 >= 0,
    guaranteeing a positive semi-definite Voigt stiffness matrix (Born stability) under
    arbitrary O(n) rotations and reflections.
    """
    n = M.shape[-1]
    M_v = symmetrize_voigt(M)
    M_mat = M_v.reshape(*M_v.shape[:-4], n * n, n * n)
    C = torch.matmul(M_mat, M_mat).reshape_as(M_v)
    if eps != 0.0:
        if eye is not None:
            I_sym = 0.5 * (
                eye.view(n, 1, n, 1) * eye.view(1, n, 1, n)
                + eye.view(n, 1, 1, n) * eye.view(1, n, n, 1)
            )
        elif _is_compiling():
            I_sym = _build_voigt_eye_sym(n, M.device, M.dtype)
        else:
            I_sym = _voigt_eye_sym_cached(n, M.device.type, M.device.index, M.dtype)
        C = C + eps * I_sym
    return symmetrize_voigt(C)
