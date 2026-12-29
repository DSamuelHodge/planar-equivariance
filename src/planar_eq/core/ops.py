"""Matrix-free execution kernels for O(n), SO(n), Sp(n), and S_n planar diagrams.

Every kernel operates on tensors of shape `(B, C, *spatial_axes)` without ever
materializing dense `(n^l, n^k)` basis operator matrices or `n^n` Levi-Civita tensors.
"""

from __future__ import annotations

from functools import lru_cache
from itertools import permutations
from typing import List, Optional, Tuple

import torch

from planar_eq.core.diagrams import Factorization, normalize_group


@lru_cache(maxsize=32)
def _symplectic_form_cached(
    n: int,
    device_type: str,
    device_index: Optional[int],
    dtype: torch.dtype,
) -> torch.Tensor:
    m = n // 2
    device = torch.device(device_type, device_index) if device_index is not None else torch.device(device_type)
    I = torch.eye(m, device=device, dtype=dtype)
    Z = torch.zeros((m, m), device=device, dtype=dtype)
    return torch.cat([torch.cat([Z, I], dim=1), torch.cat([-I, Z], dim=1)], dim=0)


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
    return _symplectic_form_cached(n, dev.type, dev.index, dt)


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
        inversions = 0
        for i in range(n):
            pi = perm[i]
            for j in range(i + 1, n):
                if pi > perm[j]:
                    inversions += 1
        indices.append(perm)
        signs.append(-1.0 if (inversions % 2) else 1.0)
    return tuple(indices), tuple(signs)


def _apply_levi_civita_sparse(
    x: torch.Tensor,
    dim_n: int,
    f_b: int,
    f_t: int,
) -> torch.Tensor:
    """Contract the trailing `f_b` spatial axes of `x` with epsilon_{i_1..i_n}.

    Never materializes the dense `(n,)*n` tensor. Instead iterates over the `n!`
    nonzero permutation entries (for n=3, only 6 terms!) using direct indexing.

    Input shape:  `(B, C, *rest, *free_bottom)`  where `len(free_bottom) == f_b`
    Output shape: `(B, C, *rest, *free_top)`     where `len(free_top) == f_t`
    """
    if f_b + f_t != dim_n:
        raise ValueError(f"SO({dim_n}) free-vertex block requires f_b + f_t == {dim_n}, got {f_b} + {f_t}.")

    # Fast exact specializations for dim_n == 3 (zero Python dict/stack loops)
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

    perms, signs = _levi_civita_sparse_cpu(dim_n)
    base_shape = x.shape[: x.ndim - f_b]
    out_shape = base_shape + (dim_n,) * f_t

    # Group contributions by the free_top index tuple to avoid repeated scatter adds
    if f_t == 0:
        acc = torch.zeros(base_shape, device=x.device, dtype=x.dtype)
        for perm, sgn in zip(perms, signs):
            idx = (slice(None),) * (x.ndim - f_b) + perm
            acc = acc + sgn * x[idx]
        return acc

    out_terms = {}
    for perm, sgn in zip(perms, signs):
        top_idx = perm[:f_t]
        bot_idx = perm[f_t:]
        if f_b > 0:
            src_idx = (slice(None),) * (x.ndim - f_b) + bot_idx
            term = sgn * x[src_idx]
        else:
            term = x.new_full(base_shape, sgn)
        if top_idx in out_terms:
            out_terms[top_idx] = out_terms[top_idx] + term
        else:
            out_terms[top_idx] = term

    # Build output by stacking along free_top axes (autograd-safe, no in-place writes!)
    def _build_nested(depth: int, prefix: Tuple[int, ...]) -> torch.Tensor:
        if depth == f_t:
            val = out_terms.get(prefix)
            if val is None:
                return torch.zeros(base_shape, device=x.device, dtype=x.dtype)
            return val
        return torch.stack([_build_nested(depth + 1, prefix + (i,)) for i in range(dim_n)], dim=-1)

    # _build_nested places free_top axes in reverse order (innermost first), so fix order
    if f_t == 1:
        return torch.stack(
            [
                out_terms.get((i,), torch.zeros(base_shape, device=x.device, dtype=x.dtype))
                for i in range(dim_n)
            ],
            dim=-1,
        )

    # Build flat list in row-major order and stack/reshape cleanly
    def _iter_tuples(depth: int):
        if depth == 0:
            yield ()
            return
        for i in range(dim_n):
            for rest in _iter_tuples(depth - 1):
                yield (i,) + rest

    zero = torch.zeros(base_shape, device=x.device, dtype=x.dtype)
    stacked = torch.stack([out_terms.get(t, zero) for t in _iter_tuples(f_t)], dim=-1)
    return stacked.reshape(out_shape)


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
    if fac.sigma_in:
        h = h.permute(0, 1, *(p + 2 for p in fac.sigma_in))

    p = fac.planar
    f_b = p.free_bottom_count
    f_t = p.free_top_count
    has_free = (f_b > 0 or f_t > 0)

    # Block 4 (SO(n) only): Free-vertex Levi-Civita block on trailing f_b axes
    if has_free:
        if group_key != "son":
            raise ValueError(f"Free-vertex block is only valid for SO(n), got {group_key}.")
        h = _apply_levi_civita_sparse(h, dim_n=dim_n, f_b=f_b, f_t=f_t)
        # Temporarily move f_t free output axes right after (B, C) so bottom_pairs remain at tail
        if f_t > 0:
            spatial_ndim = h.ndim - 2
            n_rest = spatial_ndim - f_t
            perm_front = [0, 1] + list(range(2 + n_rest, h.ndim)) + list(range(2, 2 + n_rest))
            h = h.permute(*perm_front)

    # Block 3: Contract bottom_pairs (right-most 2r spatial axes)
    if p.num_bottom_pairs > 0:
        if group_key == "spn":
            J = symp_j if symp_j is not None else symplectic_form(dim_n, device=h.device, dtype=h.dtype)
            # Contract last two axes with skew-symmetric J: sum_{i,j} h[..., i, j] * J[i, j]
            for _ in range(p.num_bottom_pairs):
                h = torch.einsum("...ij,ij->...", h, J)
        else:
            # O(n)/SO(n): zero-copy strided diagonal trace (no matmul, no .contiguous())
            for _ in range(p.num_bottom_pairs):
                h = h.diagonal(dim1=-2, dim2=-1).sum(dim=-1)

    # Block 2: Through-strings (identity on surviving spatial axes)

    # Block 1: Insert top_pairs (each cup inserts 2 axes)
    if p.num_top_pairs > 0:
        form = (
            (symp_j if symp_j is not None else symplectic_form(dim_n, device=h.device, dtype=h.dtype))
            if group_key == "spn"
            else (eye if eye is not None else torch.eye(dim_n, device=h.device, dtype=h.dtype))
        )
        for _ in range(p.num_top_pairs):
            h = h.unsqueeze(-1).unsqueeze(-1) * form

    # Reconstruct canonical planar output layout: [ top_pairs (2p) | through (q) | free_top (f_t) ]
    spatial_ndim = h.ndim - 2
    n_top_axes = 2 * p.num_top_pairs
    n_through = spatial_ndim - n_top_axes - f_t

    if n_top_axes > 0 or f_t > 0:
        # Currently after (B, C): [ free_top (f_t) | through (q) | top_pairs (2p) ]
        free_axes = list(range(0, f_t))
        through_axes = list(range(f_t, f_t + n_through))
        top_axes = list(range(f_t + n_through, spatial_ndim))
        canonical = top_axes + through_axes + free_axes
        if fac.sigma_out:
            perm = [canonical[idx] + 2 for idx in fac.sigma_out]
        else:
            perm = [idx + 2 for idx in canonical]
        h = h.permute(0, 1, *perm)
    elif fac.sigma_out:
        h = h.permute(0, 1, *(idx + 2 for idx in fac.sigma_out))

    if p.sign != 1.0:
        h = h * p.sign
    return h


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
      - A top-only block `{t_1, ..., t_r}` introduces a new axis summed/expanded as a
        Kronecker delta delta_{t_1, ..., t_r}.
    """
    p = fac.planar
    B, C = x.shape[:2]

    # Map each bottom index to its block representative (diagonal extraction reduces dims)
    # Process bottom-only blocks (tie equal & sum) and cross blocks (tie equal & keep 1 axis)
    h = x
    k = h.ndim - 2

    # Build a list of surviving axes from cross blocks and track which bottom axes were consumed
    # We track current position of each original bottom axis (0..k-1).
    current_pos = list(range(k))  # current_pos[orig_b] -> spatial axis index in h

    def _collapse_indices_to_first(t: torch.Tensor, axes: Tuple[int, ...]) -> Tuple[torch.Tensor, int]:
        """Tie the given original bottom axes equal via diagonal extraction; keep one axis at end."""
        # Sort by current spatial position descending so pops don't shift earlier axes
        cur = sorted((current_pos[a], a) for a in axes)
        # Iteratively extract diagonal of the last two axes in this block
        lead_orig = cur[0][1]
        for _, rem_orig in reversed(cur[1:]):
            pos_a = current_pos[lead_orig]
            pos_b = current_pos[rem_orig]
            # Extract diagonal of (pos_a+2, pos_b+2); PyTorch appends the diagonal dim at -1
            t = t.diagonal(dim1=pos_a + 2, dim2=pos_b + 2)
            # Update current_pos for all surviving axes
            removed = sorted((pos_a, pos_b))
            for idx_orig in range(k):
                cp = current_pos[idx_orig]
                if cp < 0 or cp in removed:
                    current_pos[idx_orig] = -1
                else:
                    shift = (1 if cp > removed[0] else 0) + (1 if cp > removed[1] else 0)
                    current_pos[idx_orig] = cp - shift
            current_pos[lead_orig] = t.ndim - 3  # appended spatial dim
        return t, current_pos[lead_orig]

    # 1. Bottom-only blocks: collapse to 1 axis and sum over it
    for block in p.bottom_blocks:
        if len(block) == 1:
            pos = current_pos[block[0]]
            h = h.sum(dim=pos + 2)
            for idx_orig in range(k):
                if current_pos[idx_orig] == pos:
                    current_pos[idx_orig] = -1
                elif current_pos[idx_orig] > pos:
                    current_pos[idx_orig] -= 1
        else:
            h, lead_pos = _collapse_indices_to_first(h, block)
            h = h.sum(dim=lead_pos + 2)
            for idx_orig in range(k):
                if current_pos[idx_orig] == lead_pos:
                    current_pos[idx_orig] = -1
                elif current_pos[idx_orig] > lead_pos:
                    current_pos[idx_orig] -= 1

    # 2. Cross blocks: collapse bottom indices to 1 axis, then expand via diag_embed to len(top) axes
    produced_top_axes: List[Tuple[int, int]] = []  # (orig_top_slot, current_spatial_pos)
    cross_lead_origs: List[Tuple[int, Tuple[int, ...]]] = []
    for b_block, t_block in p.cross_blocks:
        if len(b_block) > 1:
            h, _ = _collapse_indices_to_first(h, b_block)
        cross_lead_origs.append((b_block[0], t_block))

    # For each cross block, move its surviving axis to tail, diag_embed for multiplicity r-1
    top_to_temp_pos = {}
    for lead_b, t_block in cross_lead_origs:
        pos = current_pos[lead_b]
        # Move pos+2 to tail
        ndim = h.ndim
        perm = [i for i in range(ndim) if i != pos + 2] + [pos + 2]
        h = h.permute(*perm)
        for idx_orig in range(k):
            if current_pos[idx_orig] == pos:
                current_pos[idx_orig] = ndim - 3
            elif current_pos[idx_orig] > pos:
                current_pos[idx_orig] -= 1
        # Keep previously recorded top axis positions in sync with the permute shift
        for t_key in list(top_to_temp_pos.keys()):
            if top_to_temp_pos[t_key] > pos:
                top_to_temp_pos[t_key] -= 1

        # Tie top indices equal to this bottom index using repeated diag_embed
        for _ in range(len(t_block) - 1):
            h = torch.diag_embed(h)

        # Record positions of the newly created top axes (last len(t_block) spatial dims)
        n_sp = h.ndim - 2
        for j, t_slot in enumerate(t_block):
            top_to_temp_pos[t_slot] = n_sp - len(t_block) + j

    # 3. Top-only blocks: introduce delta_{t_1, ..., t_r}
    for t_block in p.top_blocks:
        r = len(t_block)
        if r == 1:
            h = h.unsqueeze(-1).expand(*h.shape, dim_n)
        else:
            delta = torch.ones(dim_n, device=h.device, dtype=h.dtype)
            for _ in range(r - 1):
                delta = torch.diag_embed(delta)
            # Outer product of h with delta
            h = h.reshape(*h.shape, *((1,) * r)) * delta.reshape(1, 1, *((1,) * (h.ndim - 2)), *delta.shape)
        n_sp = h.ndim - 2
        for j, t_slot in enumerate(t_block):
            top_to_temp_pos[t_slot] = n_sp - r + j

    # 4. Permute all top slots into order 0..l-1
    l = len(top_to_temp_pos)
    if l > 0:
        perm = [0, 1] + [top_to_temp_pos[j] + 2 for j in range(l)]
        h = h.permute(*perm)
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
    t = 0.5 * (t + t.transpose(-4, -3))
    t = 0.5 * (t + t.transpose(-2, -1))
    t = 0.5 * (t + t.transpose(-4, -2).transpose(-3, -1))
    return t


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
    I = eye if eye is not None else torch.eye(n, device=t.device, dtype=t.dtype)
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
    I = eye if eye is not None else torch.eye(n, device=t.device, dtype=t.dtype)

    # Single trace A_{ij} = sum_k S_{ijkk} and double trace s = tr(A)
    A = S.diagonal(dim1=-2, dim2=-1).sum(dim=-1)  # (..., n, n)
    s = A.diagonal(dim1=-2, dim2=-1).sum(dim=-1)  # (...)
    A_stf = A - (s / float(n)).unsqueeze(-1).unsqueeze(-1) * I

    # sym_3(delta ⊗ delta)_{ijkl}
    sym3_dd = (
        torch.einsum("ij,kl->ijkl", I, I)
        + torch.einsum("ik,jl->ijkl", I, I)
        + torch.einsum("il,jk->ijkl", I, I)
    )
    S_0 = (s / float(n * (n + 2))).reshape(*s.shape, 1, 1, 1, 1) * sym3_dd

    # sym_6(delta ⊗ A_stf)_{ijkl}
    sym6_dA = (
        torch.einsum("ij,...kl->...ijkl", I, A_stf)
        + torch.einsum("ik,...jl->...ijkl", I, A_stf)
        + torch.einsum("il,...jk->...ijkl", I, A_stf)
        + torch.einsum("jk,...il->...ijkl", I, A_stf)
        + torch.einsum("jl,...ik->...ijkl", I, A_stf)
        + torch.einsum("kl,...ij->...ijkl", I, A_stf)
    )
    S_2 = sym6_dA / float(n + 4)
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
    I = eye if eye is not None else torch.eye(n, device=u.device, dtype=u.dtype)
    r2 = (u * u).sum(dim=-1)
    return torch.einsum("...i,...j->...ij", u, u) - (r2 / float(n)).unsqueeze(-1).unsqueeze(-1) * I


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
    I = eye if eye is not None else torch.eye(n, device=u.device, dtype=u.dtype)
    r2 = (u * u).sum(dim=-1)  # (...)
    uu = torch.einsum("...i,...j->...ij", u, u)
    uuuu = torch.einsum("...ij,...kl->...ijkl", uu, uu)

    sym6_duu = (
        torch.einsum("ij,...kl->...ijkl", I, uu)
        + torch.einsum("ik,...jl->...ijkl", I, uu)
        + torch.einsum("il,...jk->...ijkl", I, uu)
        + torch.einsum("jk,...il->...ijkl", I, uu)
        + torch.einsum("jl,...ik->...ijkl", I, uu)
        + torch.einsum("kl,...ij->...ijkl", I, uu)
    )
    sym3_dd = (
        torch.einsum("ij,kl->ijkl", I, I)
        + torch.einsum("ik,jl->ijkl", I, I)
        + torch.einsum("il,jk->ijkl", I, I)
    )

    c2 = (r2 / float(n + 4)).reshape(*r2.shape, 1, 1, 1, 1)
    c0 = ((r2 * r2) / float((n + 2) * (n + 4))).reshape(*r2.shape, 1, 1, 1, 1)
    return uuuu - c2 * sym6_duu + c0 * sym3_dd


def voigt_psd_square(
    M: torch.Tensor,
    eps: float = 0.0,
    eye: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Strictly O(3)-equivariant, Born-mechanically-stable PSD elasticity map C = M : M.

    Given any rank-4 tensor `M: (..., n, n, n, n)`, symmetrizes `M` into Voigt space `V_4`
    and computes `C_{ijkl} = sum_{p,q} M_{ijpq} M_{pqkl} + eps * I_sym_{ijkl}`.

    For every nonzero symmetric strain `e_{ij} = e_{ji}`, the elastic energy density satisfies:
        e : C : e = ||M : e||_F^2 + eps * ||e||_F^2 >= 0,
    guaranteeing a positive semi-definite 6x6 Voigt stiffness matrix (Born stability) under
    arbitrary O(n) rotations and reflections.
    """
    M_v = symmetrize_voigt(M)
    C = torch.einsum("...ijpq,...pqkl->...ijkl", M_v, M_v)
    if eps != 0.0:
        n = M.shape[-1]
        I = eye if eye is not None else torch.eye(n, device=M.device, dtype=M.dtype)
        I_sym = 0.5 * (torch.einsum("ik,jl->ijkl", I, I) + torch.einsum("il,jk->ijkl", I, I))
        C = C + eps * I_sym
    return symmetrize_voigt(C)
