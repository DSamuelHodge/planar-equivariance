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

    return plans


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
