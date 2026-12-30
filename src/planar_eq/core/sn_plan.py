"""Rank-batched Double-CSE execution planner for S_n set-partition diagrams.

Logically separated from the classical Brauer / Levi-Civita planner (O(n), SO(n), Sp(n))
because S_n set-partition diagrams use multi-index diagonalizations, axis summations,
and Kronecker-delta expansions rather than pairwise metric contractions.

Every S_n diagram mapping order `k -> l` with `r = |cross_blocks|` through-blocks
factors uniquely into:
    1. Canonical input extraction  in_key  = (bottom_blocks, sorted_cross_b) -> (B, C_in, n^r)
    2. Through-axis permutation    pre_perm_0 on the r bottleneck axes
    3. Rank-batched channel mixing (fused Triton full_perm_gather for pure r = k = l
       permutations, or a single BLAS GEMM per bottleneck rank r)
    4. Canonical output expansion  out_key = (sorted_cross_t, top_blocks) -> (B, C_out, n^l)
       accumulated directly into the output tensor (never materializing a
       `(Bell(k+l), B, C, n^l)` stack).

For S_n 3 -> 3 (Bell_6 = 203 diagrams), this organizes execution into 4 rank-batched
execution groups: r=3 (6 perms), r=2 (72), r=1 (100), r=0 (25); 6 + 72 + 100 + 25 = 203.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from planar_eq.core.diagrams import Factorization
from planar_eq.core.ops import _collapse_sn_axes, _get_kronecker_delta
from planar_eq.core.triton_kernels import can_use_triton_fpg, triton_full_perm_gather


# ---------------------------------------------------------------------------
# Custom op for zero-overhead sparse diagonal accumulation in S_n 3 -> 3
# ---------------------------------------------------------------------------


@torch.library.custom_op("planar_eq::sn3_diag_scatter_add", mutates_args=())
def _sn3_diag_scatter_add_op(
    base: torch.Tensor,
    d_ij: torch.Tensor,
    d_ik: torch.Tensor,
    d_jk: torch.Tensor,
    d_ijk: torch.Tensor,
) -> torch.Tensor:
    """Add folded 2D/1D diagonal buckets directly into `(B, C, n, n, n)` (zero zero-filled n^3 buffers)."""
    out = base.clone()
    out.diagonal(dim1=-3, dim2=-2).add_(d_ij.transpose(-2, -1))
    out.diagonal(dim1=-3, dim2=-1).add_(d_ik.transpose(-2, -1))
    out.diagonal(dim1=-2, dim2=-1).add_(d_jk)
    out.diagonal(dim1=-3, dim2=-2).diagonal(dim1=-2, dim2=-1).add_(d_ijk)
    return out


@_sn3_diag_scatter_add_op.register_fake
def _sn3_diag_scatter_add_fake(
    base: torch.Tensor,
    d_ij: torch.Tensor,
    d_ik: torch.Tensor,
    d_jk: torch.Tensor,
    d_ijk: torch.Tensor,
) -> torch.Tensor:
    return torch.empty_like(base)


def _sn3_diag_scatter_add_bwd(ctx, grad_out: torch.Tensor):
    """Exact zero-copy diagonal-view adjoint of sparse diagonal scatter-add."""
    g_ij = grad_out.diagonal(dim1=-3, dim2=-2).transpose(-2, -1)
    g_ik = grad_out.diagonal(dim1=-3, dim2=-1).transpose(-2, -1)
    g_jk = grad_out.diagonal(dim1=-2, dim2=-1)
    g_ijk = grad_out.diagonal(dim1=-3, dim2=-2).diagonal(dim1=-2, dim2=-1)
    return grad_out, g_ij, g_ik, g_jk, g_ijk


_sn3_diag_scatter_add_op.register_autograd(_sn3_diag_scatter_add_bwd)


# Canonical 21 input / output keys for S_n 3 -> 3 hierarchical tree extraction & folded expansion
_SN3_IN_R2 = {
    (((2,),), ((0,), (1,))): 0,
    (((1,),), ((0,), (2,))): 1,
    (((0,),), ((1,), (2,))): 2,
    ((), ((0, 1), (2,))): 3,
    ((), ((0, 2), (1,))): 4,
    ((), ((0,), (1, 2))): 5,
}
_SN3_IN_R1 = {
    (((1,), (2,)), ((0,),)): 0,
    (((0,), (2,)), ((1,),)): 1,
    (((0,), (1,)), ((2,),)): 2,
    (((1, 2),), ((0,),)): 3,
    (((0, 2),), ((1,),)): 4,
    (((0, 1),), ((2,),)): 5,
    (((2,),), ((0, 1),)): 6,
    (((1,),), ((0, 2),)): 7,
    (((0,),), ((1, 2),)): 8,
    ((), ((0, 1, 2),)): 9,
}
_SN3_IN_R0 = {
    (((0,), (1,), (2,)), ()): 0,
    (((0, 1), (2,)), ()): 1,
    (((0, 2), (1,)), ()): 2,
    (((0,), (1, 2)), ()): 3,
    (((0, 1, 2),), ()): 4,
}
_SN3_OUT_R2 = {
    (((0,), (1,)), ((2,),)): 0,
    (((0,), (2,)), ((1,),)): 1,
    (((1,), (2,)), ((0,),)): 2,
    (((0, 1), (2,)), ()): 3,
    (((0, 2), (1,)), ()): 4,
    (((0,), (1, 2)), ()): 5,
}
_SN3_OUT_R1 = {
    (((0,),), ((1,), (2,))): 0,
    (((1,),), ((0,), (2,))): 1,
    (((2,),), ((0,), (1,))): 2,
    (((0,),), ((1, 2),)): 3,
    (((1,),), ((0, 2),)): 4,
    (((2,),), ((0, 1),)): 5,
    (((0, 1),), ((2,),)): 6,
    (((0, 2),), ((1,),)): 7,
    (((1, 2),), ((0,),)): 8,
    (((0, 1, 2),), ()): 9,
}
_SN3_OUT_R0 = {
    ((), ((0,), (1,), (2,))): 0,
    ((), ((0, 1), (2,))): 1,
    ((), ((0, 2), (1,))): 2,
    ((), ((0,), (1, 2))): 3,
    ((), ((0, 1, 2),)): 4,
}
_SN3_IN_MAPS = {2: _SN3_IN_R2, 1: _SN3_IN_R1, 0: _SN3_IN_R0}
_SN3_OUT_MAPS = {2: _SN3_OUT_R2, 1: _SN3_OUT_R1, 0: _SN3_OUT_R0}


@dataclass(frozen=True)
class SnInputSpec:
    """Precomputed canonical input contraction for a unique S_n in_key."""

    bottom_blocks: Tuple[Tuple[int, ...], ...]
    canon_cross_b: Tuple[Tuple[int, ...], ...]


@dataclass(frozen=True)
class SnOutputSpec:
    """Precomputed canonical output expansion for a unique S_n out_key."""

    # Ordered sequence of (axis_pos_to_move_to_tail, num_diag_embeds) for len(t_block) > 1
    diag_steps: Tuple[Tuple[int, int], ...]
    # Ranks of top-only Kronecker delta blocks (1 => broadcast view, >=2 => delta_q)
    top_block_ranks: Tuple[int, ...]
    # Final spatial permutation (including +2 offset for B, C) and identity flag
    post_perm: Tuple[int, ...]
    post_is_id: bool


def _compile_sn_output_spec(
    canon_cross_t: Tuple[Tuple[int, ...], ...],
    top_blocks: Tuple[Tuple[int, ...], ...],
    out_order: int,
) -> SnOutputSpec:
    """Compile the expansion of a rank-r tensor into a flat, dict-free step sequence."""
    r = len(canon_cross_t)
    cur_pos: List[int] = list(range(r))
    top_to_temp_pos: Dict[int, int] = {}
    diag_steps: List[Tuple[int, int]] = []
    cur_ndim_sp = r

    # 1. Singleton cross top-blocks keep their existing axis in place
    for m, t_block in enumerate(canon_cross_t):
        if len(t_block) == 1:
            top_to_temp_pos[t_block[0]] = cur_pos[m]

    # 2. Multi-index cross top-blocks move their axis to tail and apply diag_embed
    for m, t_block in enumerate(canon_cross_t):
        if len(t_block) > 1:
            pos = cur_pos[m]
            tail_sp = cur_ndim_sp - 1
            diag_steps.append((pos, len(t_block) - 1))
            if pos != tail_sp:
                for idx_m in range(r):
                    if cur_pos[idx_m] == pos:
                        cur_pos[idx_m] = tail_sp
                    elif cur_pos[idx_m] > pos:
                        cur_pos[idx_m] -= 1
                for t_key in top_to_temp_pos:
                    if top_to_temp_pos[t_key] > pos:
                        top_to_temp_pos[t_key] -= 1
            cur_ndim_sp += len(t_block) - 1
            for j, t_slot in enumerate(t_block):
                top_to_temp_pos[t_slot] = cur_ndim_sp - len(t_block) + j
            cur_pos[m] = -1

    # 3. Top-only blocks append 1-D broadcast axes or rank-q Kronecker deltas
    top_block_ranks: List[int] = []
    for t_block in top_blocks:
        q = len(t_block)
        top_block_ranks.append(q)
        cur_ndim_sp += q
        for j, t_slot in enumerate(t_block):
            top_to_temp_pos[t_slot] = cur_ndim_sp - q + j

    if out_order > 0:
        post_perm = tuple(top_to_temp_pos[j] + 2 for j in range(out_order))
        post_is_id = post_perm == tuple(range(2, 2 + out_order))
    else:
        post_perm = ()
        post_is_id = True

    return SnOutputSpec(
        diag_steps=tuple(diag_steps),
        top_block_ranks=tuple(top_block_ranks),
        post_perm=post_perm,
        post_is_id=post_is_id,
    )


def _extract_sn_input(
    x: torch.Tensor,
    spec: SnInputSpec,
    in_order: int,
) -> torch.Tensor:
    """Execute one unique S_n bottom contraction -> `(B, C_in, n^r)`."""
    h = x
    B, C_in = x.shape[0], x.shape[1]
    current_pos = list(range(in_order))

    # 1. Bottom-only blocks: diagonalize (if |block| > 1) and sum out
    for block in spec.bottom_blocks:
        if len(block) == 1:
            pos = current_pos[block[0]]
        else:
            h, pos = _collapse_sn_axes(h, block, current_pos)
        h = h.sum(dim=pos + 2)
        for idx_orig in range(in_order):
            cp = current_pos[idx_orig]
            if cp == pos:
                current_pos[idx_orig] = -1
            elif cp > pos:
                current_pos[idx_orig] = cp - 1

    # 2. Cross-block bottom contractions: diagonalize multi-index blocks to 1 surviving axis
    for b_block in spec.canon_cross_b:
        if len(b_block) > 1:
            h, _ = _collapse_sn_axes(h, b_block, current_pos)

    # 3. Canonicalize surviving spatial axes into canon_cross_b order
    r = len(spec.canon_cross_b)
    if r > 1:
        order = [current_pos[b[0]] for b in spec.canon_cross_b]
        if order != list(range(r)):
            h = h.permute(0, 1, *(o + 2 for o in order))

    return h.reshape(B, C_in, -1)


def _expand_sn_output(
    y: torch.Tensor,
    spec: SnOutputSpec,
    dim_n: int,
) -> torch.Tensor:
    """Expand one unique rank-r output bucket `(B, C_out, *([n]*r))` to `(B, C_out, *([n]*l))`."""
    h = y

    for pos, num_diag in spec.diag_steps:
        tail_sp = h.ndim - 3
        if pos != tail_sp:
            perm = [i for i in range(h.ndim) if i != pos + 2] + [pos + 2]
            h = h.permute(*perm)
        for _ in range(num_diag):
            h = torch.diag_embed(h)

    for q in spec.top_block_ranks:
        if q == 1:
            h = h.unsqueeze(-1).expand(*h.shape, dim_n)
        else:
            delta = _get_kronecker_delta(dim_n, q, h.device, h.dtype)
            h = h.reshape(*h.shape, *((1,) * q)) * delta.reshape(
                1, 1, *((1,) * (h.ndim - 2)), *delta.shape
            )

    if not spec.post_is_id:
        h = h.permute(0, 1, *spec.post_perm)
    return h


def build_sn_rank_batched_plan(
    module: nn.Module,
    basis: Tuple[Factorization, ...],
    in_order: int,
    out_order: int,
    dim_n: int,
) -> List[tuple]:
    """Compile S_n set-partition diagrams into rank-batched execution groups.

    Registers static index/sign/gather buffers on `module` (non-persistent) and
    returns an ordered list of execution group descriptors. Every diagram in `basis`
    maps injectively to exactly one slot across the returned groups.
    """
    if len(basis) == 0:
        return []

    by_rank: Dict[int, list] = {}
    for idx, fac in enumerate(basis):
        p = fac.planar
        r_d = len(p.cross_blocks)
        canon_cross_b = tuple(sorted(b for b, _ in p.cross_blocks))
        canon_cross_t = tuple(sorted(t for _, t in p.cross_blocks))
        t_to_b = {t_blk: b_blk for b_blk, t_blk in p.cross_blocks}
        pre_perm_0 = tuple(canon_cross_b.index(t_to_b[t_blk]) for t_blk in canon_cross_t)

        in_key = (p.bottom_blocks, canon_cross_b)
        out_key = (canon_cross_t, p.top_blocks)
        by_rank.setdefault(r_d, []).append(
            (idx, in_key, out_key, pre_perm_0, float(p.sign))
        )

    plans: List[tuple] = []
    buf_id = 0
    for r_d in sorted(by_rank.keys()):
        items = by_rank[r_d]
        n_sp = dim_n ** r_d

        # Pure permutation fast group: r == k == l, no bottom/top blocks, singleton cross-blocks
        is_pure_perm = (
            r_d == in_order
            and r_d == out_order
            and r_d > 0
            and all(
                len(it[1][0]) == 0
                and len(it[2][1]) == 0
                and all(len(b) == 1 for b in it[1][1])
                and all(len(t) == 1 for t in it[2][0])
                for it in items
            )
        )
        if is_pure_perm:
            w_idx = torch.tensor([it[0] for it in items], dtype=torch.long)
            w_sign = torch.tensor([it[4] for it in items], dtype=torch.float32)
            perms = tuple(it[3] for it in items)

            w_name = f"_sn_widx_{buf_id}"
            s_name = f"_sn_wsgn_{buf_id}"
            g_name: Optional[str] = None
            gi_name: Optional[str] = None
            if n_sp <= 4096:
                base_grid = torch.arange(n_sp, dtype=torch.long).reshape((dim_n,) * r_d)
                gather_tbl = torch.stack(
                    [base_grid.permute(*perm).reshape(-1) for perm in perms], dim=0
                )
                gather_inv = torch.argsort(gather_tbl, dim=-1).contiguous()
                g_name = f"_sn_gath_{buf_id}"
                gi_name = f"_sn_ginv_{buf_id}"
                module.register_buffer(g_name, gather_tbl, persistent=False)
                module.register_buffer(gi_name, gather_inv, persistent=False)

            buf_id += 1
            module.register_buffer(w_name, w_idx, persistent=False)
            module.register_buffer(s_name, w_sign, persistent=False)
            plans.append(("sn_full_perm", r_d, w_name, s_name, g_name, gi_name, perms))
            continue

        # General S_n rank-r execution group
        in_keys: List[tuple] = []
        in_key_to_u: Dict[tuple, int] = {}
        in_specs: List[SnInputSpec] = []
        col_keys: List[Tuple[int, Tuple[int, ...]]] = []
        col_to_j: Dict[Tuple[int, Tuple[int, ...]], int] = {}
        out_keys: List[tuple] = []
        out_to_v: Dict[tuple, int] = {}
        out_specs: List[SnOutputSpec] = []

        for idx, in_key, out_key, pre_perm_0, _ in items:
            if in_key not in in_key_to_u:
                in_key_to_u[in_key] = len(in_keys)
                in_keys.append(in_key)
                in_specs.append(SnInputSpec(bottom_blocks=in_key[0], canon_cross_b=in_key[1]))
            u = in_key_to_u[in_key]
            ck = (u, pre_perm_0)
            if ck not in col_to_j:
                col_to_j[ck] = len(col_keys)
                col_keys.append(ck)
            if out_key not in out_to_v:
                out_to_v[out_key] = len(out_keys)
                out_keys.append(out_key)
                out_specs.append(_compile_sn_output_spec(out_key[0], out_key[1], out_order))

        V_r = len(out_keys)
        M_in = len(col_keys)
        cell_idx = torch.zeros((V_r, M_in), dtype=torch.long)
        cell_sign = torch.zeros((V_r, M_in), dtype=torch.float32)
        for idx, in_key, out_key, pre_perm_0, sgn in items:
            v = out_to_v[out_key]
            j = col_to_j[(in_key_to_u[in_key], pre_perm_0)]
            if cell_sign[v, j].item() != 0.0:
                raise RuntimeError(
                    f"Duplicate S_n diagram mapping detected at rank={r_d}, cell=({v}, {j})."
                )
            cell_idx[v, j] = idx
            cell_sign[v, j] = sgn

        u_sel = torch.tensor([ck[0] for ck in col_keys], dtype=torch.long)
        if r_d > 0 and n_sp <= 4096:
            base_grid = torch.arange(n_sp, dtype=torch.long).reshape((dim_n,) * r_d)
            col_gather: Optional[torch.Tensor] = torch.stack(
                [base_grid.permute(*ck[1]).reshape(-1) for ck in col_keys], dim=0
            )
        else:
            col_gather = None

        ci_name = f"_sn_cidx_{buf_id}"
        cs_name = f"_sn_csgn_{buf_id}"
        us_name = f"_sn_usel_{buf_id}"
        cg_name = f"_sn_cgath_{buf_id}" if col_gather is not None else None
        buf_id += 1
        module.register_buffer(ci_name, cell_idx, persistent=False)
        module.register_buffer(cs_name, cell_sign, persistent=False)
        module.register_buffer(us_name, u_sel, persistent=False)
        if col_gather is not None:
            module.register_buffer(cg_name, col_gather, persistent=False)

        plans.append(
            (
                "sn_rank_gemm",
                r_d,
                tuple(in_specs),
                tuple(out_specs),
                ci_name,
                cs_name,
                us_name,
                cg_name,
                tuple(col_keys),
            )
        )

    # Precompute canonical 3->3 hierarchical tree-extract & folded-expand tables (zero dict overhead in forward)
    if in_order == 3 and out_order == 3:
        fast_meta: Dict[int, tuple] = {}
        ok = True
        for p_idx, plan in enumerate(plans):
            kind = plan[0]
            r_d = plan[1]
            if kind == "sn_full_perm":
                fast_meta[3] = (p_idx,)
            elif r_d in _SN3_IN_MAPS:
                in_specs_p = plan[2]
                # Reconstruct exact in_keys & out_keys for this rank group from by_rank[r_d]
                in_keys_p: List[tuple] = []
                out_keys_p: List[tuple] = []
                seen_in = set()
                seen_out = set()
                for _, ik, ok_k, _, _ in by_rank[r_d]:
                    if ik not in seen_in:
                        seen_in.add(ik)
                        in_keys_p.append(ik)
                    if ok_k not in seen_out:
                        seen_out.add(ok_k)
                        out_keys_p.append(ok_k)
                in_map = _SN3_IN_MAPS[r_d]
                out_map = _SN3_OUT_MAPS[r_d]
                if not all(ik in in_map for ik in in_keys_p) or not all(ok_k in out_map for ok_k in out_keys_p):
                    ok = False
                    break
                in_cids = tuple(in_map[ik] for ik in in_keys_p)
                out_cids = tuple(out_map[ok_k] for ok_k in out_keys_p)
                # Map canonical bucket id -> local v_i index (or -1 if pruned/absent)
                n_canon = len(out_map)
                canon_to_v = [-1] * n_canon
                for v_i, cid in enumerate(out_cids):
                    canon_to_v[cid] = v_i
                fast_meta[r_d] = (p_idx, in_cids, tuple(canon_to_v))
            else:
                ok = False
                break
        module._sn3_fast_meta = fast_meta if ok else None
    else:
        module._sn3_fast_meta = None

    return plans


def _extract_sn3_hierarchical(x: torch.Tensor) -> Tuple[List[torch.Tensor], List[torch.Tensor], List[torch.Tensor]]:
    """Hierarchical tree extraction of all 21 S_n 3->3 contractions (touches x^3 only 3 sums + 3 diag views)."""
    B, C, n = x.shape[0], x.shape[1], x.shape[2]
    n2 = n * n

    # Level 1 (r=2): 3 sums + 3 zero-copy diagonal views
    s_ij = x.sum(dim=-1)                                    # (B, C, n_i, n_j)
    s_ik = x.sum(dim=-2)                                    # (B, C, n_i, n_k)
    s_jk = x.sum(dim=-3)                                    # (B, C, n_j, n_k)
    d_ij = x.diagonal(dim1=-3, dim2=-2).transpose(-2, -1)   # (B, C, n_{i=j}, n_k)
    d_ik = x.diagonal(dim1=-3, dim2=-1).transpose(-2, -1)   # (B, C, n_{i=k}, n_j)
    d_jk = x.diagonal(dim1=-2, dim2=-1)                     # (B, C, n_i, n_{j=k})

    # Level 2 (r=1): all 10 vectors derived from Level 1 in O(n^2) (never re-scans x!)
    s_i = s_ij.sum(dim=-1)
    s_j = s_ij.sum(dim=-2)
    s_k = s_ik.sum(dim=-2)
    v_i_djk = d_jk.sum(dim=-1)
    v_j_dik = d_ik.sum(dim=-2)
    v_k_dij = d_ij.sum(dim=-2)
    v_dij_sk = d_ij.sum(dim=-1)
    v_dik_sj = d_ik.sum(dim=-1)
    v_djk_si = d_jk.sum(dim=-2)
    d_ijk = d_ij.diagonal(dim1=-2, dim2=-1)

    # Level 3 (r=0): all 5 scalars derived from Level 2 in O(n)
    s_all = s_i.sum(dim=-1)
    t_dij = v_dij_sk.sum(dim=-1)
    t_dik = v_dik_sj.sum(dim=-1)
    t_djk = v_djk_si.sum(dim=-1)
    t_dijk = d_ijk.sum(dim=-1)

    h2 = [
        s_ij.reshape(B, C, n2),
        s_ik.reshape(B, C, n2),
        s_jk.reshape(B, C, n2),
        d_ij.reshape(B, C, n2),
        d_ik.reshape(B, C, n2),
        d_jk.reshape(B, C, n2),
    ]
    h1 = [s_i, s_j, s_k, v_i_djk, v_j_dik, v_k_dij, v_dij_sk, v_dik_sj, v_djk_si, d_ijk]
    h0 = [t.unsqueeze(-1) for t in (s_all, t_dij, t_dik, t_djk, t_dijk)]
    return h2, h1, h0


def _forward_sn3_hierarchical(
    module: nn.Module,
    sn_plans: Sequence[tuple],
    fast_meta: Dict[int, tuple],
    x: torch.Tensor,
    weight: torch.Tensor,
    in_channels: int,
    out_channels: int,
    dim_n: int,
) -> torch.Tensor:
    """Fast S_n 3->3 execution: hierarchical tree extract + rank GEMMs + folded sparse-diag expand."""
    B = x.shape[0]
    n = dim_n
    n2, n3 = n * n, n * n * n
    out_shape = (B, out_channels, n, n, n)
    w_base = weight if weight.dtype == x.dtype else weight.to(dtype=x.dtype)

    # 1. Rank-3 pure permutations (fused Triton on CUDA)
    if 3 in fast_meta:
        plan3 = sn_plans[fast_meta[3][0]]
        _, _, w_name, s_name, g_name, gi_name, perms = plan3
        w_idx = getattr(module, w_name)
        w_sign = getattr(module, s_name).to(dtype=x.dtype)
        G = w_idx.shape[0]
        W_g = w_base[w_idx] * w_sign.view(G, 1, 1)
        if g_name is not None and can_use_triton_fpg(x):
            base_out = triton_full_perm_gather(
                x.reshape(B, in_channels, n3),
                W_g,
                getattr(module, g_name),
                getattr(module, gi_name),
            ).reshape(out_shape)
        elif g_name is not None:
            g_tbl = getattr(module, g_name)
            Y = torch.matmul(
                W_g.reshape(G * out_channels, in_channels),
                x.reshape(B, in_channels, n3),
            ).reshape(B, G, out_channels, n3)
            idx_exp = g_tbl.view(1, G, 1, n3).expand(B, G, out_channels, n3)
            base_out = Y.gather(-1, idx_exp).sum(dim=1).reshape(out_shape)
        else:
            base_out = x.new_zeros(out_shape)
            x_flat = x.reshape(B, in_channels, n3)
            for g_i, perm in enumerate(perms):
                yg = torch.matmul(W_g[g_i], x_flat).reshape(out_shape)
                base_out = base_out + yg.permute(0, 1, *(p + 2 for p in perm))
    else:
        base_out = x.new_zeros(out_shape)

    # 2. Hierarchical 1-pass input extraction for r=2, 1, 0
    h2_all, h1_all, h0_all = _extract_sn3_hierarchical(x)
    h_by_rank = {2: h2_all, 1: h1_all, 0: h0_all}
    y_by_rank: Dict[int, Tuple[torch.Tensor, Tuple[int, ...]]] = {}

    # 3. Single fused BLAS GEMM per present bottleneck rank r in (0, 1, 2)
    for r_d in (0, 1, 2):
        if r_d not in fast_meta:
            continue
        p_idx, in_cids, canon_to_v = fast_meta[r_d]
        _, _, _, _, ci_name, cs_name, us_name, cg_name, col_keys = sn_plans[p_idx]
        cell_idx = getattr(module, ci_name)
        cell_sign = getattr(module, cs_name).to(dtype=x.dtype)
        u_sel = getattr(module, us_name)
        V_r, M_in = cell_idx.shape
        n_sp = n ** r_d

        h_pool = h_by_rank[r_d]
        H_u = torch.stack([h_pool[cid] for cid in in_cids], dim=1)  # (B, U_r, C_in, n_sp)
        H_cols = H_u.index_select(1, u_sel)
        if cg_name is not None:
            cg = getattr(module, cg_name)
            H_cols = H_cols.gather(-1, cg.view(1, M_in, 1, n_sp).expand(B, M_in, in_channels, n_sp))
        elif r_d > 0:
            H_cols = torch.stack(
                [
                    H_u[:, u_i]
                    .reshape(B, in_channels, *(n,) * r_d)
                    .permute(0, 1, *(p + 2 for p in pp))
                    .reshape(B, in_channels, n_sp)
                    for u_i, pp in col_keys
                ],
                dim=1,
            )

        W_mat = (
            w_base[cell_idx] * cell_sign.view(V_r, M_in, 1, 1)
        ).permute(0, 2, 1, 3).reshape(V_r * out_channels, M_in * in_channels)
        Y_v = torch.matmul(
            W_mat, H_cols.reshape(B, M_in * in_channels, n_sp)
        ).reshape(B, V_r, out_channels, *(n,) * r_d)
        y_by_rank[r_d] = (Y_v, canon_to_v)

    def _get(r_d: int, cid: int) -> Optional[torch.Tensor]:
        entry = y_by_rank.get(r_d)
        if entry is None:
            return None
        v_i = entry[1][cid]
        return entry[0][:, v_i] if v_i >= 0 else None

    def _add_opt(acc: Optional[torch.Tensor], term: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        if term is None:
            return acc
        return term if acc is None else (acc + term)

    # 4. Fold all 7 dense broadcasts into at most 3 (B, C_out, n, n) matrices before touching n^3
    b_ij = _get(2, 0)
    y1_0 = _get(1, 0)
    y0_0 = _get(0, 0)
    if y1_0 is not None and y0_0 is not None:
        b_ij = _add_opt(b_ij, (y1_0 + y0_0.unsqueeze(-1)).unsqueeze(-1))
    elif y1_0 is not None:
        b_ij = _add_opt(b_ij, y1_0.unsqueeze(-1))
    elif y0_0 is not None:
        b_ij = _add_opt(b_ij, y0_0.unsqueeze(-1).unsqueeze(-1))
    y1_1 = _get(1, 1)
    if y1_1 is not None:
        b_ij = _add_opt(b_ij, y1_1.unsqueeze(-2))

    b_ik = _get(2, 1)
    y1_2 = _get(1, 2)
    if y1_2 is not None:
        b_ik = _add_opt(b_ik, y1_2.unsqueeze(-2))

    b_jk = _get(2, 2)

    dense_out = base_out
    if b_ij is not None:
        dense_out = dense_out + b_ij.unsqueeze(-1)
    if b_ik is not None:
        dense_out = dense_out + b_ik.unsqueeze(-2)
    if b_jk is not None:
        dense_out = dense_out + b_jk.unsqueeze(-3)

    # 5. Fold all 14 sparse diagonal/delta buckets into 3 O(n^2) matrices + 1 O(n) vector
    d_ij = _get(2, 3)
    t = _get(1, 6)
    if t is not None:
        d_ij = _add_opt(d_ij, t.unsqueeze(-1))
    t = _get(1, 5)
    if t is not None:
        d_ij = _add_opt(d_ij, t.unsqueeze(-2))
    t = _get(0, 1)
    if t is not None:
        d_ij = _add_opt(d_ij, t.unsqueeze(-1).unsqueeze(-1))

    d_ik = _get(2, 4)
    t = _get(1, 7)
    if t is not None:
        d_ik = _add_opt(d_ik, t.unsqueeze(-1))
    t = _get(1, 4)
    if t is not None:
        d_ik = _add_opt(d_ik, t.unsqueeze(-2))
    t = _get(0, 2)
    if t is not None:
        d_ik = _add_opt(d_ik, t.unsqueeze(-1).unsqueeze(-1))

    d_jk = _get(2, 5)
    t = _get(1, 3)
    if t is not None:
        d_jk = _add_opt(d_jk, t.unsqueeze(-1))
    t = _get(1, 8)
    if t is not None:
        d_jk = _add_opt(d_jk, t.unsqueeze(-2))
    t = _get(0, 3)
    if t is not None:
        d_jk = _add_opt(d_jk, t.unsqueeze(-1).unsqueeze(-1))

    d_ijk = _get(1, 9)
    t = _get(0, 4)
    if t is not None:
        d_ijk = _add_opt(d_ijk, t.unsqueeze(-1))

    if d_ij is None and d_ik is None and d_jk is None and d_ijk is None:
        return dense_out

    z2 = x.new_zeros((B, out_channels, n, n))
    z1 = x.new_zeros((B, out_channels, n))
    d_ij = z2 if d_ij is None else d_ij.expand(B, out_channels, n, n)
    d_ik = z2 if d_ik is None else d_ik.expand(B, out_channels, n, n)
    d_jk = z2 if d_jk is None else d_jk.expand(B, out_channels, n, n)
    d_ijk = z1 if d_ijk is None else d_ijk.expand(B, out_channels, n)
    return _sn3_diag_scatter_add_op(dense_out, d_ij, d_ik, d_jk, d_ijk)


def forward_sn_rank_batched(
    module: nn.Module,
    sn_plans: Sequence[tuple],
    x: torch.Tensor,
    weight: torch.Tensor,
    in_order: int,
    out_order: int,
    in_channels: int,
    out_channels: int,
    dim_n: int,
) -> torch.Tensor:
    """Execute compiled S_n rank-batched groups with direct output accumulation."""
    fast_meta = getattr(module, "_sn3_fast_meta", None)
    if fast_meta is not None and in_order == 3 and out_order == 3:
        return _forward_sn3_hierarchical(
            module, sn_plans, fast_meta, x, weight, in_channels, out_channels, dim_n
        )

    B = x.shape[0]
    out_shape = (B, out_channels) + (dim_n,) * out_order
    w_base = weight if weight.dtype == x.dtype else weight.to(dtype=x.dtype)
    out: Optional[torch.Tensor] = None

    for plan in sn_plans:
        kind = plan[0]
        if kind == "sn_full_perm":
            _, r_d, w_name, s_name, g_name, gi_name, perms = plan
            w_idx = getattr(module, w_name)
            w_sign = getattr(module, s_name).to(dtype=x.dtype)
            G = w_idx.shape[0]
            n_sp = dim_n ** r_d
            W_g = w_base[w_idx] * w_sign.view(G, 1, 1)

            if g_name is not None and can_use_triton_fpg(x):
                ym = triton_full_perm_gather(
                    x.reshape(B, in_channels, n_sp),
                    W_g,
                    getattr(module, g_name),
                    getattr(module, gi_name),
                ).reshape(out_shape)
            elif g_name is not None:
                g_tbl = getattr(module, g_name)
                Y = torch.matmul(
                    W_g.reshape(G * out_channels, in_channels),
                    x.reshape(B, in_channels, n_sp),
                ).reshape(B, G, out_channels, n_sp)
                idx_exp = g_tbl.view(1, G, 1, n_sp).expand(B, G, out_channels, n_sp)
                ym = Y.gather(-1, idx_exp).sum(dim=1).reshape(out_shape)
            else:
                # Memory-safe fallback for huge n^r > 4096 (never allocates (B, G, C_out, n^r))
                ym = x.new_zeros(out_shape)
                x_flat = x.reshape(B, in_channels, n_sp)
                for g_i, perm in enumerate(perms):
                    yg = torch.matmul(W_g[g_i], x_flat).reshape(out_shape)
                    ym = ym + yg.permute(0, 1, *(p + 2 for p in perm))
            out = ym if out is None else (out + ym)
        else:
            _, r_d, in_specs, out_specs, ci_name, cs_name, us_name, cg_name, col_keys = plan
            cell_idx = getattr(module, ci_name)
            cell_sign = getattr(module, cs_name).to(dtype=x.dtype)
            u_sel = getattr(module, us_name)
            V_r, M_in = cell_idx.shape
            n_sp = dim_n ** r_d

            # 1. Compute U_r unique input contractions
            h_list = [_extract_sn_input(x, spec, in_order) for spec in in_specs]
            H_u = torch.stack(h_list, dim=1)  # (B, U_r, C_in, n_sp)
            H_cols = H_u.index_select(1, u_sel)  # (B, M_in, C_in, n_sp)
            if cg_name is not None:
                cg = getattr(module, cg_name)
                H_cols = H_cols.gather(-1, cg.view(1, M_in, 1, n_sp).expand(B, M_in, in_channels, n_sp))
            elif r_d > 0:
                H_cols = torch.stack(
                    [
                        H_u[:, u_i]
                        .reshape(B, in_channels, *(dim_n,) * r_d)
                        .permute(0, 1, *(p + 2 for p in pp))
                        .reshape(B, in_channels, n_sp)
                        for u_i, pp in col_keys
                    ],
                    dim=1,
                )

            # 2. Single rank-r BLAS GEMM across all diagrams in this group
            W_mat = (
                w_base[cell_idx] * cell_sign.view(V_r, M_in, 1, 1)
            ).permute(0, 2, 1, 3).reshape(V_r * out_channels, M_in * in_channels)
            Y_v = torch.matmul(
                W_mat, H_cols.reshape(B, M_in * in_channels, n_sp)
            ).reshape(B, V_r, out_channels, *(dim_n,) * r_d)

            # 3. Expand each unique output bucket and accumulate directly into `out`
            for v_i, out_spec in enumerate(out_specs):
                ym = _expand_sn_output(Y_v[:, v_i], out_spec, dim_n)
                out = ym if out is None else (out + ym)

    if out is None:
        out = x.new_zeros(out_shape)
    return out


def audit_sn_plan_coverage(
    module: nn.Module,
    sn_plans: Sequence[tuple],
    num_basis: int,
) -> Dict[str, object]:
    """Verify every S_n basis diagram index `0..num_basis-1` appears exactly once."""
    seen: List[int] = []
    by_rank: Dict[int, int] = {}

    for plan in sn_plans:
        kind = plan[0]
        r_d = int(plan[1])
        if kind == "sn_full_perm":
            w_idx = getattr(module, plan[2]).tolist()
            seen.extend(w_idx)
            by_rank[r_d] = by_rank.get(r_d, 0) + len(w_idx)
        else:
            cell_idx = getattr(module, plan[4])
            cell_sign = getattr(module, plan[5])
            active = cell_sign != 0.0
            active_idx = cell_idx[active].tolist()
            seen.extend(active_idx)
            by_rank[r_d] = by_rank.get(r_d, 0) + len(active_idx)

    expected = list(range(num_basis))
    sorted_seen = sorted(seen)
    exact_once = sorted_seen == expected
    return {
        "exact_once": exact_once,
        "total_assigned": len(seen),
        "num_basis": num_basis,
        "by_rank": by_rank,
        "missing": sorted(set(expected) - set(seen)),
        "duplicates": sorted(i for i in set(seen) if seen.count(i) > 1),
    }
