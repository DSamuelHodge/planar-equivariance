"""Unified matrix-free equivariant neural network layers."""

from __future__ import annotations

from typing import Callable, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from planar_eq.core.diagrams import (
    Factorization,
    generate_basis,
    normalize_group,
    prune_dependent_basis,
)
from planar_eq.core.cuda_kernels import (
    can_use_cuda_ext,
    cuda_brauer_2_2_n3_fwd,
    cuda_cross_2_1_fwd,
    cuda_cup_accum_44_n3,
    cuda_o3_44_hybrid_fwd,
    cuda_trace4_n3,
)
from planar_eq.core.ops import apply_factorization, symplectic_form
from planar_eq.core.sn_plan import build_sn_rank_batched_plan, forward_sn_rank_batched
from planar_eq.core.triton_kernels import (
    can_use_triton_fpg,
    triton_brauer_2_2,
    triton_cross_2_1,
    triton_cup_accum_44,
    triton_full_perm_gather,
    triton_full_perm_gather_rank4,
    triton_o_2_4,
    triton_o_4_2,
    triton_trace4_all,
)


class MatrixFreePlanarLinear(nn.Module):
    """Matrix-free equivariant linear layer mapping order `k` -> order `l` tensors.

    Input shape:  `(B, C_in, n, ..., n)`  with `k` trailing spatial axes.
    Output shape: `(B, C_out, n, ..., n)` with `l` trailing spatial axes.

    Supports `O(n)`, `SO(n)`, `Sp(n)`, and `S_n` with zero dense basis operator
    materialization.

    Args:
        in_order:     Input tensor order `k >= 0`.
        out_order:    Output tensor order `l >= 0`.
        in_channels:  Number of input channels `C_in`.
        out_channels: Number of output channels `C_out`.
        dim_n:        Vector space dimension `n`.
        group:        Symmetry group: `'O(n)'`, `'SO(n)'`, `'Sp(n)'`, or `'S_n'`.
        prune_syzygies: If True, prune finite-`n` linearly dependent diagrams using
                        matrix-free randomized probes at initialization.
        bias:         If True and `out_order == 0` (or `group == 'S_n'`), add an
                      equivariant bias parameter.
        in_symmetrizer:  Optional O(n)-equivariant projection applied to inputs (and during
                         basis pruning) to restrict the domain to a symmetric subspace
                         (e.g., `symmetrize_rank2`, `symmetrize_minor_rank4`, `project_stf_rank4`).
        out_symmetrizer: Optional O(n)-equivariant projection applied to outputs (and during
                         basis pruning) to restrict the codomain to a symmetric subspace
                         (e.g., `symmetrize_voigt`). Automatically enables quotient pruning.
    """

    def __init__(
        self,
        in_order: int,
        out_order: int,
        in_channels: int,
        out_channels: int,
        dim_n: int,
        group: str = "O(n)",
        prune_syzygies: bool = False,
        bias: bool = False,
        in_symmetrizer: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
        out_symmetrizer: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
        use_bottleneck_cse: bool | str = "auto",
    ) -> None:
        super().__init__()
        self.in_order = in_order
        self.out_order = out_order
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.dim_n = dim_n
        self.group = normalize_group(group)
        self.in_symmetrizer = in_symmetrizer
        self.out_symmetrizer = out_symmetrizer
        self.use_bottleneck_cse = use_bottleneck_cse

        basis: Sequence[Factorization] = generate_basis(
            in_order=in_order,
            out_order=out_order,
            group=self.group,
            dim_n=dim_n,
        )
        if prune_syzygies or in_symmetrizer is not None or out_symmetrizer is not None:
            basis = prune_dependent_basis(
                basis=basis,
                in_order=in_order,
                out_order=out_order,
                dim_n=dim_n,
                group=self.group,
                in_symmetrizer=in_symmetrizer,
                out_symmetrizer=out_symmetrizer,
            )
        self.basis = tuple(basis)
        self._fast_plan = self._build_fast_single_plan(self.basis)
        use_sn_cse = (len(self.basis) >= 3) if self.use_bottleneck_cse == "auto" else bool(self.use_bottleneck_cse)
        if self.group == "sn" and use_sn_cse and len(self.basis) > 0:
            self._sn_plans = build_sn_rank_batched_plan(
                self, self.basis, in_order=in_order, out_order=out_order, dim_n=dim_n
            )
            self._rank_plans, self._fallback_indices = [], []
        else:
            self._sn_plans = []
            self._rank_plans, self._fallback_indices = (
                ([], []) if self._fast_plan is not None else self._build_rank_batched_plan(self.basis)
            )
        self._fused_44_plan = self._build_fused_44_plan()
        self._fused_42_plan = self._build_fused_42_plan()
        self._fused_24_plan = self._build_fused_24_plan()

        # Register static index buffers for Levi-Civita fast paths (zero slice/stack backward bloat)
        if self._fast_plan is not None:
            fk = self._fast_plan[0]
            if fk == "cross_2_1":
                self.register_buffer("_lc_pos", torch.tensor([5, 6, 1], dtype=torch.long), persistent=False)
                self.register_buffer("_lc_neg", torch.tensor([7, 2, 3], dtype=torch.long), persistent=False)
            elif fk == "det_3_0":
                self.register_buffer("_lc_idx", torch.tensor([5, 15, 19, 7, 11, 21], dtype=torch.long), persistent=False)
                self.register_buffer("_lc_sgn", torch.tensor([1.0, 1.0, 1.0, -1.0, -1.0, -1.0]), persistent=False)
            elif fk == "symp_2_0":
                self.register_buffer("_symp_flat", symplectic_form(dim_n).flatten().clone(), persistent=False)

        if self.group in ("on", "son"):
            self.register_buffer("eye", torch.eye(dim_n))
            self.register_buffer("symp_j", None)
        elif self.group == "spn":
            self.register_buffer("eye", None)
            self.register_buffer("symp_j", symplectic_form(dim_n))
        else:
            self.register_buffer("eye", None)
            self.register_buffer("symp_j", None)

        self.weight = nn.Parameter(
            torch.empty(len(self.basis), out_channels, in_channels)
        )
        nn.init.normal_(
            self.weight,
            mean=0.0,
            std=(1.0 / max(len(self.basis) * in_channels, 1)) ** 0.5,
        )

        if bias:
            if out_order == 0:
                self.bias = nn.Parameter(torch.zeros(out_channels))
            elif self.group == "sn":
                # Constant tensor bias is S_n-equivariant for any order
                self.bias = nn.Parameter(torch.zeros(out_channels))
            else:
                raise ValueError(
                    f"Scalar bias is only equivariant for out_order=0 or group='S_n', "
                    f"got out_order={out_order}, group={group!r}."
                )
        else:
            self.register_parameter("bias", None)

    @property
    def num_basis(self) -> int:
        return len(self.basis)

    @staticmethod
    def _perm_parity(perm: Sequence[int]) -> float:
        inv = 0
        for i in range(len(perm)):
            pi = perm[i]
            for j in range(i + 1, len(perm)):
                if pi > perm[j]:
                    inv += 1
        return -1.0 if (inv % 2) else 1.0

    def _build_fast_single_plan(self, basis: tuple[Factorization, ...]):
        """Recognize exact small-basis algebraic fast paths (zero Python loops / stack bloat)."""
        if self.group not in ("on", "son", "spn"):
            return None
        k = self.in_order
        l = self.out_order
        n = self.dim_n

        # O(n) / SO(n) 2 -> 2 (exact 3-term Brauer algebra: w0*X + w1*X^T + w2*tr(X)*I)
        if len(basis) == 3 and k == 2 and l == 2 and self.group in ("on", "son"):
            idx_id = idx_tr = idx_tp = None
            for idx, fac in enumerate(basis):
                p = fac.planar
                if p.free_bottom_count != 0 or p.free_top_count != 0 or p.sign != 1.0:
                    idx_id = None
                    break
                if p.num_bottom_pairs == 1 and p.num_top_pairs == 1:
                    idx_tp = idx
                elif p.num_bottom_pairs == 0 and p.num_top_pairs == 0:
                    # Map input axis i -> output axis position
                    out_pos_of_in = tuple(fac.sigma_out[fac.sigma_in.index(i)] for i in range(2))
                    if out_pos_of_in == (0, 1):
                        idx_id = idx
                    elif out_pos_of_in == (1, 0):
                        idx_tr = idx
            if idx_id is not None and idx_tr is not None and idx_tp is not None:
                return ("brauer_2_2", (idx_id, idx_tr, idx_tp))

        if len(basis) != 1:
            return None
        fac = basis[0]
        p = fac.planar
        sigma_in = fac.sigma_in if fac.sigma_in else tuple(range(k))
        sigma_out = fac.sigma_out if fac.sigma_out else tuple(range(l))

        # 1 -> 1: identity channel mixing for O(n), SO(n), Sp(n)
        if (
            k == 1
            and l == 1
            and p.num_bottom_pairs == 0
            and p.num_top_pairs == 0
            and p.free_bottom_count == 0
            and p.free_top_count == 0
        ):
            return ("id_1_1", float(p.sign))

        # 2 -> 0: trace (O(n)/SO(n)) or symplectic contraction (Sp(n))
        if (
            k == 2
            and l == 0
            and p.num_bottom_pairs == 1
            and p.num_top_pairs == 0
            and p.free_bottom_count == 0
            and p.free_top_count == 0
        ):
            if self.group == "spn":
                eff_sign = float(p.sign) * self._perm_parity(sigma_in)
                return ("symp_2_0", eff_sign)
            return ("trace_2_0", float(p.sign))

        # SO(3) Levi-Civita single-diagram fast paths (dim_n == 3)
        if self.group == "son" and n == 3 and p.num_bottom_pairs == 0 and p.num_top_pairs == 0:
            if k == 2 and l == 1 and p.free_bottom_count == 2 and p.free_top_count == 1:
                eff_sign = float(p.sign) * self._perm_parity(sigma_in)
                return ("cross_2_1", eff_sign)
            if k == 3 and l == 0 and p.free_bottom_count == 3 and p.free_top_count == 0:
                eff_sign = float(p.sign) * self._perm_parity(sigma_in)
                return ("det_3_0", eff_sign)
            if k == 1 and l == 2 and p.free_bottom_count == 1 and p.free_top_count == 2:
                eff_sign = float(p.sign) * self._perm_parity(sigma_out)
                return ("skew_1_2", eff_sign)

        return None

    def _forward_fast(self, x: torch.Tensor) -> torch.Tensor:
        kind, meta = self._fast_plan

        if kind == "brauer_2_2":
            i_id, i_tr, i_tp = meta
            if can_use_triton_fpg(x):
                return triton_brauer_2_2(x, self.weight[i_id], self.weight[i_tr], self.weight[i_tp])
            if not torch.is_grad_enabled() and self.dim_n == 3 and can_use_cuda_ext(x):
                return cuda_brauer_2_2_n3_fwd(x, self.weight[i_id], self.weight[i_tr], self.weight[i_tp])
            B, C_in, n, _ = x.shape
            xf = x.reshape(B, C_in, n * n)
            tr = x.diagonal(dim1=-2, dim2=-1).sum(dim=-1)
            y0 = torch.matmul(self.weight[i_id], xf).reshape(B, self.out_channels, n, n)
            y1 = torch.matmul(self.weight[i_tr], xf).reshape(B, self.out_channels, n, n).transpose(-2, -1)
            eye = self.eye if (self.eye.device == x.device and self.eye.dtype == x.dtype) else torch.eye(n, device=x.device, dtype=x.dtype)
            return y0 + y1 + F.linear(tr, self.weight[i_tp]).unsqueeze(-1).unsqueeze(-1) * eye

        sign = meta
        w = self.weight[0] if sign == 1.0 else (self.weight[0] * sign)

        if kind == "id_1_1":
            return torch.matmul(w, x)

        if kind == "trace_2_0":
            tr = x.diagonal(dim1=-2, dim2=-1).sum(dim=-1)
            return F.linear(tr, w)

        if kind == "symp_2_0":
            jf = self._symp_flat
            if jf.device != x.device or jf.dtype != x.dtype:
                jf = symplectic_form(self.dim_n, device=x.device, dtype=x.dtype).flatten()
            s = torch.matmul(x.flatten(-2), jf)
            return F.linear(s, w)

        if kind == "cross_2_1":
            if can_use_triton_fpg(x):
                return triton_cross_2_1(x, w)
            if not torch.is_grad_enabled() and can_use_cuda_ext(x):
                return cuda_cross_2_1_fwd(x, w)
            B, C_in = x.shape[0], self.in_channels
            xf = x.reshape(B, C_in, 9)
            c = xf.index_select(-1, self._lc_pos) - xf.index_select(-1, self._lc_neg)
            return torch.matmul(w, c)

        if kind == "det_3_0":
            B, C_in = x.shape[0], self.in_channels
            xf = x.reshape(B, C_in, 27)
            sgn = self._lc_sgn.to(dtype=x.dtype)
            d = torch.matmul(xf.index_select(-1, self._lc_idx), sgn)
            return F.linear(d, w)

        if kind == "skew_1_2":
            v = torch.matmul(w, x)
            v0, v1, v2 = v[..., 0], v[..., 1], v[..., 2]
            zero = torch.zeros_like(v0)
            row0 = torch.stack([zero, v2, -v1], dim=-1)
            row1 = torch.stack([-v2, zero, v0], dim=-1)
            row2 = torch.stack([v1, -v0, zero], dim=-1)
            return torch.stack([row0, row1, row2], dim=-2)

        raise AssertionError(f"Unknown fast plan kind: {kind}")

    def _build_rank_batched_plan(self, basis: tuple[Factorization, ...]):
        """Compile diagrams into rank-batched GPU-friendly BLAS GEMM plans (zero per-diagram loops).

        Groups all classical (non-Levi-Civita) diagrams by bottleneck rank `r = k - 2*c_d`
        (at most 3 ranks for order <= 4):
          - For each rank `r`:
            1. Deduplicates input contractions (`U_r <= 6`).
            2. Fuses ALL diagrams of rank `r` into ONE single BLAS `matmul` at spatial size `n^r`
               using a precomputed static `(V_r, M_in)` weight-index + sign-mask tensor.
            3. Expands only the `V_r` unique output cup-layouts (`V_4=1, V_2=6, V_0=3` on `4->4`).
          - For `r == out_order` (`num_top_pairs == 0`, e.g. `24` `r=4` perms on `4->4`), uses
            ONE fused `matmul` + ONE static `gather` + `sum` (3 CUDA kernels for all 24 diagrams).
        """
        use_cse = (len(basis) >= 3) if self.use_bottleneck_cse == "auto" else bool(self.use_bottleneck_cse)
        if not use_cse or self.group not in ("on", "son", "spn") or len(basis) == 0:
            return [], list(range(len(basis)))

        k = self.in_order
        l = self.out_order
        n = self.dim_n
        by_rank: dict[int, list] = {}
        fallback: list[int] = []

        for idx, fac in enumerate(basis):
            p = fac.planar
            if p.free_bottom_count > 0 or p.free_top_count > 0:
                fallback.append(idx)
                continue

            c_d = p.num_bottom_pairs
            r_d = k - 2 * c_d
            sigma_in = fac.sigma_in if fac.sigma_in else tuple(range(k))
            raw_through = sigma_in[:r_d]
            canon_through = tuple(sorted(raw_through))
            pairs = tuple(
                (sigma_in[r_d + 2 * m], sigma_in[r_d + 2 * m + 1]) for m in range(c_d)
            )
            if self.group == "spn":
                in_key = (canon_through, pairs)
            else:
                canon_pairs = tuple(sorted((min(a, b), max(a, b)) for a, b in pairs))
                in_key = (canon_through, canon_pairs)

            n_top = 2 * p.num_top_pairs
            sigma_out = fac.sigma_out if fac.sigma_out else tuple(range(l))
            out_cup_pairs = []
            for m_top in range(p.num_top_pairs):
                pos_a = sigma_out.index(2 * m_top)
                pos_b = sigma_out.index(2 * m_top + 1)
                if self.group == "spn":
                    out_cup_pairs.append((pos_a, pos_b))
                else:
                    out_cup_pairs.append((min(pos_a, pos_b), max(pos_a, pos_b)))
            out_cup_key = (
                p.num_top_pairs,
                tuple(sorted(out_cup_pairs)) if self.group != "spn" else tuple(out_cup_pairs),
            )
            cup_pos_set = {pos for pair in out_cup_pairs for pos in pair}
            out_through_pos = [pos for pos in range(l) if pos not in cup_pos_set]
            # Through-axis permutation (0-indexed spatial axes of length r_d)
            pre_perm_0 = tuple(
                canon_through.index(raw_through[sigma_out[pos] - n_top])
                for pos in out_through_pos
            )
            expanded_positions = list(out_through_pos)
            for pos_a, pos_b in out_cup_key[1]:
                expanded_positions.extend([pos_a, pos_b])
            post_perm = tuple(expanded_positions.index(pos) + 2 for pos in range(l))
            post_is_id = post_perm == tuple(range(2, 2 + l))

            by_rank.setdefault(r_d, []).append(
                (idx, c_d, in_key, out_cup_key, pre_perm_0, post_perm, post_is_id, float(p.sign))
            )

        plans = []
        buf_id = 0
        for r_d in sorted(by_rank.keys()):
            items = by_rank[r_d]
            c_d = items[0][1]
            n_sp = n ** r_d

            # Unique input contractions for this rank
            in_keys: list = []
            in_key_to_u: dict = {}
            in_specs = []
            for it in items:
                ik = it[2]
                if ik not in in_key_to_u:
                    in_key_to_u[ik] = len(in_keys)
                    in_keys.append(ik)
                    canon_through, canon_pairs = ik
                    in_perm_sp = list(canon_through)
                    for a, b in canon_pairs:
                        in_perm_sp.extend([a, b])
                    in_perm = tuple(i + 2 for i in in_perm_sp)
                    in_specs.append((in_perm, in_perm == tuple(range(2, 2 + k))))

            # Special fast path when r_d == l (no output cups, e.g. 24 r=4 perms on 4->4):
            # - For l == 4 (arbitrary n, zero n^4 index table cap!): use compact (G, 4) stride tables
            #   for Triton + optional g_tbl for n == 3 legacy CUDA C++ hybrid inference.
            # - For l != 4 and n_sp <= 4096: use static (G, n^l) gather table.
            if r_d == l and c_d == 0 and l == 4:
                G = len(items)
                w_idx = torch.tensor([it[0] for it in items], dtype=torch.long)
                w_sign = torch.tensor([it[7] for it in items], dtype=torch.float32)
                perms_4 = tuple(it[4] for it in items)
                pows = (n ** 3, n ** 2, n, 1)
                s_fwd_rows = []
                s_inv_rows = []
                for perm in perms_4:
                    # base_grid.permute(*perm)[a0,a1,a2,a3] = sum_d a_d * n^(3 - perm[d])
                    s_fwd_rows.append([pows[perm[d]] for d in range(4)])
                    inv_perm = [0, 0, 0, 0]
                    for d, p_val in enumerate(perm):
                        inv_perm[p_val] = d
                    s_inv_rows.append([pows[inv_perm[d]] for d in range(4)])
                s_fwd = torch.tensor(s_fwd_rows, dtype=torch.int32)
                s_inv = torch.tensor(s_inv_rows, dtype=torch.int32)

                w_name = f"_rb_widx_{buf_id}"
                s_name = f"_rb_wsgn_{buf_id}"
                sf_name = f"_rb_sfwd_{buf_id}"
                si_name = f"_rb_sinv_{buf_id}"
                g_name = None
                gi_name = None
                if n_sp <= 4096:
                    base_grid = torch.arange(n_sp, dtype=torch.long).reshape((n,) * 4)
                    gather_tbl = torch.stack([base_grid.permute(*perm).reshape(-1) for perm in perms_4], dim=0)
                    gather_inv = torch.argsort(gather_tbl, dim=-1).contiguous()
                    g_name = f"_rb_gath_{buf_id}"
                    gi_name = f"_rb_ginv_{buf_id}"
                    self.register_buffer(g_name, gather_tbl, persistent=False)
                    self.register_buffer(gi_name, gather_inv, persistent=False)
                buf_id += 1
                self.register_buffer(w_name, w_idx, persistent=False)
                self.register_buffer(s_name, w_sign, persistent=False)
                self.register_buffer(sf_name, s_fwd, persistent=False)
                self.register_buffer(si_name, s_inv, persistent=False)
                plans.append(("full_perm_gather_4", r_d, c_d, w_name, s_name, sf_name, si_name, g_name, gi_name, perms_4))
                continue

            if r_d == l and c_d == 0 and n_sp <= 4096:
                G = len(items)
                w_idx = torch.tensor([it[0] for it in items], dtype=torch.long)
                w_sign = torch.tensor([it[7] for it in items], dtype=torch.float32)
                # Build flat gather table (G, n^l): out[g, flat(i_0..i_{l-1})] = y[g, flat(i_{p_0}..)]
                base_grid = torch.arange(n_sp, dtype=torch.long).reshape((n,) * l)
                gather_rows = [base_grid.permute(*it[4]).reshape(-1) for it in items]
                gather_tbl = torch.stack(gather_rows, dim=0)  # (G, n_sp)
                gather_inv = torch.argsort(gather_tbl, dim=-1).contiguous()

                w_name = f"_rb_widx_{buf_id}"
                s_name = f"_rb_wsgn_{buf_id}"
                g_name = f"_rb_gath_{buf_id}"
                gi_name = f"_rb_ginv_{buf_id}"
                buf_id += 1
                self.register_buffer(w_name, w_idx, persistent=False)
                self.register_buffer(s_name, w_sign, persistent=False)
                self.register_buffer(g_name, gather_tbl, persistent=False)
                self.register_buffer(gi_name, gather_inv, persistent=False)
                plans.append(("full_perm_gather", r_d, c_d, w_name, s_name, g_name, gi_name))
                continue

            # General rank-r batched GEMM plan:
            # Unique (u_idx, pre_perm_0) input columns and unique out_cup_key output buckets
            col_keys: list = []
            col_to_j: dict = {}
            out_keys: list = []
            out_to_v: dict = {}
            out_meta: list = []
            for it in items:
                ck = (in_key_to_u[it[2]], it[4])
                if ck not in col_to_j:
                    col_to_j[ck] = len(col_keys)
                    col_keys.append(ck)
                ok = it[3]
                if ok not in out_to_v:
                    out_to_v[ok] = len(out_keys)
                    out_keys.append(ok)
                    out_meta.append((ok[0], it[5], it[6], ok[1]))  # (num_top, post_perm, post_is_id, cup_pairs)

            V_r = len(out_keys)
            M_in = len(col_keys)
            # Map each (v, j) cell to its diagram weight index + sign (0 mask if absent)
            cell_idx = torch.zeros((V_r, M_in), dtype=torch.long)
            cell_sign = torch.zeros((V_r, M_in), dtype=torch.float32)
            for it in items:
                v = out_to_v[it[3]]
                j = col_to_j[(in_key_to_u[it[2]], it[4])]
                cell_idx[v, j] = it[0]
                cell_sign[v, j] = it[7]

            # Build flat gather indices for all M_in (u, pre_perm_0) columns in ONE op!
            u_sel = torch.tensor([ck[0] for ck in col_keys], dtype=torch.long)  # (M_in,)
            if r_d > 0 and n_sp <= 4096:
                base_grid = torch.arange(n_sp, dtype=torch.long).reshape((n,) * r_d)
                perm_rows = [base_grid.permute(*ck[1]).reshape(-1) for ck in col_keys]
                col_gather = torch.stack(perm_rows, dim=0)  # (M_in, n_sp)
            else:
                col_gather = None

            ci_name = f"_rb_cidx_{buf_id}"
            cs_name = f"_rb_csgn_{buf_id}"
            us_name = f"_rb_usel_{buf_id}"
            cg_name = f"_rb_cgath_{buf_id}" if col_gather is not None else None
            buf_id += 1
            self.register_buffer(ci_name, cell_idx, persistent=False)
            self.register_buffer(cs_name, cell_sign, persistent=False)
            self.register_buffer(us_name, u_sel, persistent=False)
            if col_gather is not None:
                self.register_buffer(cg_name, col_gather, persistent=False)

            plans.append(
                ("rank_gemm", r_d, c_d, in_specs, out_meta, ci_name, cs_name, us_name, cg_name, col_keys)
            )
        return plans, fallback

    def _build_fused_44_plan(self):
        """Prepare O(1)-memory index/order buffers for fused Triton O(n) 4->4 (arbitrary n)."""
        if (
            self.group != "on"
            or self.in_order != 4
            or self.out_order != 4
            or self._fallback_indices
            or len(self._rank_plans) != 3
        ):
            return None
        p0, p1, p2 = self._rank_plans
        if p0[0] != "rank_gemm" or p0[1] != 0 or p1[0] != "rank_gemm" or p1[1] != 2 or p2[0] != "full_perm_gather_4":
            return None
        if len(p0[3]) != 3 or len(p1[3]) != 6 or len(p0[4]) != 3 or len(p1[4]) != 6:
            return None

        dtag_map = {((0, 1), (2, 3)): 0, ((0, 2), (1, 3)): 1, ((0, 3), (1, 2)): 2}
        pair_map = {(0, 1): 0, (0, 2): 1, (0, 3): 2, (1, 2): 3, (1, 3): 4, (2, 3): 5}

        # O(1) zero-allocation canonical mapping directly from out_cup_pairs
        r0_map = [dtag_map[cup_pairs] for _, _, _, cup_pairs in p0[4]]
        r2_map = [pair_map[cup_pairs[0]] for _, _, _, cup_pairs in p1[4]]

        tperm0 = torch.tensor(
            [
                dtag_map[tuple(sorted([tuple(sorted(p - 2 for p in ip[0:2])), tuple(sorted(p - 2 for p in ip[2:4]))]))]
                for ip, _ in p0[3]
            ],
            dtype=torch.long,
        )
        tperm2 = torch.tensor(
            [pair_map[tuple(sorted(p - 2 for p in ip[2:4]))] for ip, _ in p1[3]],
            dtype=torch.long,
        )

        self.register_buffer("_f44_ord0", torch.argsort(torch.tensor(r0_map, dtype=torch.long)), persistent=False)
        self.register_buffer("_f44_ord2", torch.argsort(torch.tensor(r2_map, dtype=torch.long)), persistent=False)
        self.register_buffer("_f44_us0", tperm0[getattr(self, p0[7])], persistent=False)
        self.register_buffer("_f44_us1", tperm2[getattr(self, p1[7])], persistent=False)
        return (p0, p1, p2)

    def _build_fused_42_plan(self):
        """Prepare static index/sign buffers for fused Triton O(n)/SO(n) 4->2 (full or pruned)."""
        if (
            self.group not in ("on", "son")
            or self.in_order != 4
            or self.out_order != 2
            or len(self.basis) == 0
        ):
            return None
        pair_map = {(0, 1): 0, (0, 2): 1, (0, 3): 2, (1, 2): 3, (1, 3): 4, (2, 3): 5}
        dtag_map = {((0, 1), (2, 3)): 0, ((0, 2), (1, 3)): 1, ((0, 3), (1, 2)): 2}
        idx_id = [0] * 6
        sgn_id = [0.0] * 6
        idx_tr = [0] * 6
        sgn_tr = [0.0] * 6
        idx_r0 = [0] * 3
        sgn_r0 = [0.0] * 3
        seen_id = [False] * 6
        seen_tr = [False] * 6
        seen_r0 = [False] * 3

        for idx, fac in enumerate(self.basis):
            p = fac.planar
            if p.free_bottom_count > 0 or p.free_top_count > 0:
                return None
            sigma_in = fac.sigma_in if fac.sigma_in else tuple(range(4))
            sigma_out = fac.sigma_out if fac.sigma_out else tuple(range(2))
            if p.num_bottom_pairs == 1 and p.num_top_pairs == 0:
                raw_through = sigma_in[:2]
                canon_through = tuple(sorted(raw_through))
                pair = (min(sigma_in[2], sigma_in[3]), max(sigma_in[2], sigma_in[3]))
                u = pair_map[pair]
                out_axes = (raw_through[sigma_out[0]], raw_through[sigma_out[1]])
                if out_axes == canon_through:
                    if seen_id[u]:
                        return None
                    seen_id[u] = True
                    idx_id[u] = idx
                    sgn_id[u] = float(p.sign)
                else:
                    if seen_tr[u]:
                        return None
                    seen_tr[u] = True
                    idx_tr[u] = idx
                    sgn_tr[u] = float(p.sign)
            elif p.num_bottom_pairs == 2 and p.num_top_pairs == 1:
                p1 = (min(sigma_in[0], sigma_in[1]), max(sigma_in[0], sigma_in[1]))
                p2 = (min(sigma_in[2], sigma_in[3]), max(sigma_in[2], sigma_in[3]))
                d = dtag_map[tuple(sorted((p1, p2)))]
                if seen_r0[d]:
                    return None
                seen_r0[d] = True
                idx_r0[d] = idx
                sgn_r0[d] = float(p.sign)
            else:
                return None

        all_ones = all(s == 1.0 for s in sgn_id + sgn_tr + sgn_r0)
        self.register_buffer("_f42_idx_all", torch.tensor(idx_id + idx_tr + idx_r0, dtype=torch.long), persistent=False)
        self.register_buffer("_f42_sgn_all", torch.tensor(sgn_id + sgn_tr + sgn_r0, dtype=torch.float32), persistent=False)
        return ("fused_42", all_ones)

    def _build_fused_24_plan(self):
        """Prepare static index/sign buffers for fused Triton O(n)/SO(n) 2->4 (exact adjoint of 4->2)."""
        if (
            self.group not in ("on", "son")
            or self.in_order != 2
            or self.out_order != 4
            or len(self.basis) == 0
        ):
            return None
        pair_map = {(0, 1): 0, (0, 2): 1, (0, 3): 2, (1, 2): 3, (1, 3): 4, (2, 3): 5}
        dtag_map = {((0, 1), (2, 3)): 0, ((0, 2), (1, 3)): 1, ((0, 3), (1, 2)): 2}
        idx_id = [0] * 6
        sgn_id = [0.0] * 6
        idx_tr = [0] * 6
        sgn_tr = [0.0] * 6
        idx_r0 = [0] * 3
        sgn_r0 = [0.0] * 3
        seen_id = [False] * 6
        seen_tr = [False] * 6
        seen_r0 = [False] * 3

        for idx, fac in enumerate(self.basis):
            p = fac.planar
            if p.free_bottom_count > 0 or p.free_top_count > 0:
                return None
            sigma_in = fac.sigma_in if fac.sigma_in else tuple(range(2))
            sigma_out = fac.sigma_out if fac.sigma_out else tuple(range(4))
            if p.num_bottom_pairs == 0 and p.num_top_pairs == 1:
                pa = sigma_out.index(0)
                pb = sigma_out.index(1)
                pair = (min(pa, pb), max(pa, pb))
                u = pair_map[pair]
                free_out = [pos for pos in range(4) if pos not in pair]
                in_0 = sigma_in[sigma_out[free_out[0]] - 2]
                in_1 = sigma_in[sigma_out[free_out[1]] - 2]
                if (in_0, in_1) == (0, 1):
                    if seen_id[u]:
                        return None
                    seen_id[u] = True
                    idx_id[u] = idx
                    sgn_id[u] = float(p.sign)
                else:
                    if seen_tr[u]:
                        return None
                    seen_tr[u] = True
                    idx_tr[u] = idx
                    sgn_tr[u] = float(p.sign)
            elif p.num_bottom_pairs == 1 and p.num_top_pairs == 2:
                pa0, pb0 = sigma_out.index(0), sigma_out.index(1)
                pa1, pb1 = sigma_out.index(2), sigma_out.index(3)
                p1 = (min(pa0, pb0), max(pa0, pb0))
                p2 = (min(pa1, pb1), max(pa1, pb1))
                d = dtag_map[tuple(sorted((p1, p2)))]
                if seen_r0[d]:
                    return None
                seen_r0[d] = True
                idx_r0[d] = idx
                sgn_r0[d] = float(p.sign)
            else:
                return None

        all_ones = all(s == 1.0 for s in sgn_id + sgn_tr + sgn_r0)
        self.register_buffer("_f24_idx_id", torch.tensor(idx_id, dtype=torch.long), persistent=False)
        self.register_buffer("_f24_sgn_id", torch.tensor(sgn_id, dtype=torch.float32), persistent=False)
        self.register_buffer("_f24_idx_tr", torch.tensor(idx_tr, dtype=torch.long), persistent=False)
        self.register_buffer("_f24_sgn_tr", torch.tensor(sgn_tr, dtype=torch.float32), persistent=False)
        self.register_buffer("_f24_idx_r0", torch.tensor(idx_r0, dtype=torch.long), persistent=False)
        self.register_buffer("_f24_sgn_r0", torch.tensor(sgn_r0, dtype=torch.float32), persistent=False)
        return ("fused_24", all_ones)

    def _forward_fused_42_accel(self, x: torch.Tensor) -> torch.Tensor:
        _, all_ones = self._fused_42_plan
        B, C_in = x.shape[0], self.in_channels
        n = self.dim_n
        xf = x.reshape(B, C_in, n ** 4)
        w = self.weight if self.weight.dtype == x.dtype else self.weight.to(dtype=x.dtype)
        w_all = w.index_select(0, self._f42_idx_all)
        if not all_ones:
            w_all = w_all * self._f42_sgn_all.to(dtype=x.dtype).view(15, 1, 1)
        w_id, w_tr, w_r0 = w_all.split((6, 6, 3), dim=0)
        return triton_o_4_2(xf, w_id, w_tr, w_r0, n).reshape(B, self.out_channels, n, n)

    def _forward_fused_24_accel(self, x: torch.Tensor) -> torch.Tensor:
        _, all_ones = self._fused_24_plan
        B, C_in = x.shape[0], self.in_channels
        n = self.dim_n
        xf = x.reshape(B, C_in, n * n)
        w = self.weight if self.weight.dtype == x.dtype else self.weight.to(dtype=x.dtype)
        if all_ones:
            w_id_t = w[self._f24_idx_id].transpose(-2, -1)
            w_tr_t = w[self._f24_idx_tr].transpose(-2, -1)
            w_r0_t = w[self._f24_idx_r0].transpose(-2, -1)
        else:
            w_id_t = (w[self._f24_idx_id] * self._f24_sgn_id.to(dtype=x.dtype).view(6, 1, 1)).transpose(-2, -1)
            w_tr_t = (w[self._f24_idx_tr] * self._f24_sgn_tr.to(dtype=x.dtype).view(6, 1, 1)).transpose(-2, -1)
            w_r0_t = (w[self._f24_idx_r0] * self._f24_sgn_r0.to(dtype=x.dtype).view(3, 1, 1)).transpose(-2, -1)
        return triton_o_2_4(xf, w_id_t, w_tr_t, w_r0_t, n).reshape(B, self.out_channels, n, n, n, n)

    def _forward_fused_44_accel(self, x: torch.Tensor) -> torch.Tensor:
        p0, p1, p2 = self._fused_44_plan
        B = x.shape[0]
        C_in, C_out, n = self.in_channels, self.out_channels, self.dim_n
        n2, n4 = n * n, n ** 4
        xf = x.reshape(B, C_in, n4)

        _, _, _, w_name, s_name, sf_name, si_name, g_name, gi_name, _ = p2
        w_idx = getattr(self, w_name)
        w_sgn = getattr(self, s_name).to(dtype=x.dtype)
        w_base = self.weight if self.weight.dtype == x.dtype else self.weight.to(dtype=x.dtype)
        W_g = w_base[w_idx] * w_sgn.view(-1, 1, 1)

        ci0, cs0 = getattr(self, p0[5]), getattr(self, p0[6]).to(dtype=x.dtype)
        V0, M0 = ci0.shape
        W0 = (
            (w_base[ci0] * cs0.view(V0, M0, 1, 1))
            .permute(0, 2, 1, 3)
            .reshape(V0, C_out, M0 * C_in)[self._f44_ord0]
            .reshape(V0 * C_out, M0 * C_in)
        )
        ci1, cs1 = getattr(self, p1[5]), getattr(self, p1[6]).to(dtype=x.dtype)
        cg1 = getattr(self, p1[8]) if p1[8] is not None else None
        V2, M2 = ci1.shape
        W2 = (
            (w_base[ci1] * cs1.view(V2, M2, 1, 1))
            .permute(0, 2, 1, 3)
            .reshape(V2, C_out, M2 * C_in)[self._f44_ord2]
            .reshape(V2 * C_out, M2 * C_in)
        )

        # Inference fast path: CUDA C++ + cuBLAS Hybrid (legacy n == 3 no_grad path)
        if not torch.is_grad_enabled() and n == 3 and g_name is not None and can_use_cuda_ext(x):
            g_tbl = getattr(self, g_name)
            return cuda_o3_44_hybrid_fwd(
                xf, W_g, g_tbl, W0, self._f44_us0, W2, self._f44_us1, cg1, V0, M0, V2, M2
            )

        # Training & general-n path:
        #   - n <= 8 (n^4 <= 4096): zero-division gather-table FPG (fastest, <= 786 KB table)
        #   - n >  8 (n^4 >  4096): zero-table stride-based FPG4 (384-byte stride table, scales to n=16+)
        if g_name is not None:
            base_out = triton_full_perm_gather(xf, W_g, getattr(self, g_name), getattr(self, gi_name))
        else:
            base_out = triton_full_perm_gather_rank4(xf, W_g, getattr(self, sf_name), getattr(self, si_name), n)
        use_cu4 = (n == 3) and g_name is not None and can_use_cuda_ext(x)
        if use_cu4:
            h_r2, h_r0 = cuda_trace4_n3(xf, getattr(self, g_name))
        else:
            h_r2, h_r0 = triton_trace4_all(xf, n=n)

        y_r0 = torch.matmul(W0, h_r0.index_select(1, self._f44_us0).reshape(B, M0 * C_in, 1)).reshape(B, V0, C_out)
        hc2 = h_r2.index_select(1, self._f44_us1)
        if cg1 is not None:
            hc2 = hc2.gather(-1, cg1.view(1, M2, 1, n2).expand(B, M2, C_in, n2))
        else:
            # Arbitrary n > 64 fallback
            hc2 = torch.stack(
                [
                    h_r2[:, self._f44_us1[j]].reshape(B, C_in, n, n).permute(0, 1, *(p + 2 for p in pp)).reshape(B, C_in, n2)
                    for j, (_, pp) in enumerate(p1[9])
                ],
                dim=1,
            )
        y_r2 = torch.matmul(W2, hc2.reshape(B, M2 * C_in, n2)).reshape(B, V2, C_out, n2)

        if use_cu4:
            return cuda_cup_accum_44_n3(base_out, y_r2, y_r0).reshape(B, C_out, n, n, n, n)
        return triton_cup_accum_44(base_out, y_r2, y_r0, n=n).reshape(B, C_out, n, n, n, n)

    def _forward_rank_batched(self, x: torch.Tensor) -> torch.Tensor:
        if self._fused_44_plan is not None and (can_use_triton_fpg(x) or (not torch.is_grad_enabled() and self.dim_n == 3 and can_use_cuda_ext(x))):
            return self._forward_fused_44_accel(x)
        if self._fused_42_plan is not None and can_use_triton_fpg(x):
            return self._forward_fused_42_accel(x)
        if self._fused_24_plan is not None and can_use_triton_fpg(x):
            return self._forward_fused_24_accel(x)
        B = x.shape[0]
        C_in = self.in_channels
        C_out = self.out_channels
        n = self.dim_n
        out_shape = (B, C_out) + (n,) * self.out_order
        out: Optional[torch.Tensor] = None

        form = None
        if self.group == "spn":
            form = (self.symp_j if self.symp_j is not None else symplectic_form(n, device=x.device, dtype=x.dtype)).to(
                device=x.device, dtype=x.dtype
            )
        elif self.group in ("on", "son"):
            form = (self.eye if self.eye is not None else torch.eye(n, device=x.device, dtype=x.dtype)).to(
                device=x.device, dtype=x.dtype
            )

        w_base = self.weight if self.weight.dtype == x.dtype else self.weight.to(dtype=x.dtype)

        for plan in self._rank_plans:
            kind = plan[0]
            if kind == "full_perm_gather_4":
                _, r_d, _, w_name, s_name, sf_name, si_name, g_name, gi_name, perms_4 = plan
                w_idx = getattr(self, w_name)
                w_sign = getattr(self, s_name).to(dtype=x.dtype)
                G = w_idx.shape[0]
                n_sp = n ** 4
                W_g = w_base[w_idx] * w_sign.view(G, 1, 1)
                if can_use_triton_fpg(x):
                    if g_name is not None:
                        ym = triton_full_perm_gather(
                            x.reshape(B, C_in, n_sp), W_g, getattr(self, g_name), getattr(self, gi_name)
                        ).reshape(out_shape)
                    else:
                        ym = triton_full_perm_gather_rank4(
                            x.reshape(B, C_in, n_sp),
                            W_g,
                            getattr(self, sf_name),
                            getattr(self, si_name),
                            n,
                        ).reshape(out_shape)
                elif g_name is not None:
                    g_tbl = getattr(self, g_name)
                    Y = torch.matmul(
                        W_g.reshape(G * C_out, C_in), x.reshape(B, C_in, n_sp)
                    ).reshape(B, G, C_out, n_sp)
                    idx_exp = g_tbl.view(1, G, 1, n_sp).expand(B, G, C_out, n_sp)
                    ym = Y.gather(-1, idx_exp).sum(dim=1).reshape(out_shape)
                else:
                    # Memory-safe CPU / high-n fallback: never allocates (B, G, C_out, n^4)
                    ym = x.new_zeros(out_shape)
                    x_flat = x.reshape(B, C_in, n_sp)
                    for g_i, perm in enumerate(perms_4):
                        yg = torch.matmul(W_g[g_i], x_flat).reshape(out_shape)
                        ym = ym + yg.permute(0, 1, *(p + 2 for p in perm))
                out = ym if out is None else (out + ym)
            elif kind == "full_perm_gather":
                _, r_d, _, w_name, s_name, g_name, gi_name = plan
                w_idx = getattr(self, w_name)
                w_sign = getattr(self, s_name).to(dtype=x.dtype)
                g_tbl = getattr(self, g_name)  # (G, n^l)
                G, n_sp = g_tbl.shape

                W_g = w_base[w_idx] * w_sign.view(G, 1, 1)
                if can_use_triton_fpg(x):
                    g_inv = getattr(self, gi_name)
                    ym = triton_full_perm_gather(
                        x.reshape(B, C_in, n_sp), W_g, g_tbl, g_inv
                    ).reshape(out_shape)
                else:
                    # Fallback: fused BLAS GEMM + batched gather + sum
                    Y = torch.matmul(
                        W_g.reshape(G * C_out, C_in), x.reshape(B, C_in, n_sp)
                    ).reshape(B, G, C_out, n_sp)
                    idx_exp = g_tbl.view(1, G, 1, n_sp).expand(B, G, C_out, n_sp)
                    ym = Y.gather(-1, idx_exp).sum(dim=1).reshape(out_shape)
                out = ym if out is None else (out + ym)
            else:
                _, r_d, c_d, in_specs, out_meta, ci_name, cs_name, us_name, cg_name, col_keys = plan
                cell_idx = getattr(self, ci_name)  # (V_r, M_in)
                cell_sign = getattr(self, cs_name).to(dtype=x.dtype)  # (V_r, M_in)
                u_sel = getattr(self, us_name)  # (M_in,)
                V_r, M_in = cell_idx.shape
                n_sp = n ** r_d

                # 1. Compute U_r unique input contractions (U_r <= 6)
                h_list = []
                for in_perm, in_is_id in in_specs:
                    h = x if in_is_id else x.permute(0, 1, *in_perm)
                    if c_d > 0:
                        if self.group == "spn":
                            J_flat = form.reshape(-1)
                            n2_sp = n * n
                            for _ in range(c_d):
                                h = torch.matmul(h.reshape(*h.shape[:-2], n2_sp), J_flat)
                        else:
                            for _ in range(c_d):
                                h = h.diagonal(dim1=-2, dim2=-1).sum(dim=-1)
                    h_list.append(h.reshape(B, C_in, n_sp))

                # 2. Build (B, M_in * C_in, n_sp) in ONE batched gather
                H_u = torch.stack(h_list, dim=1)  # (B, U_r, C_in, n_sp)
                H_cols = H_u.index_select(1, u_sel)  # (B, M_in, C_in, n_sp)
                if cg_name is not None:
                    cg = getattr(self, cg_name)  # (M_in, n_sp)
                    H_cols = H_cols.gather(-1, cg.view(1, M_in, 1, n_sp).expand(B, M_in, C_in, n_sp))
                elif r_d > 0:
                    # Fallback for huge n_sp > 4096
                    H_cols = torch.stack(
                        [
                            H_u[:, u_i].reshape(B, C_in, *(n,) * r_d).permute(0, 1, *(p + 2 for p in pp)).reshape(B, C_in, n_sp)
                            for u_i, pp in col_keys
                        ],
                        dim=1,
                    )

                # 3. ONE fused BLAS GEMM for ALL diagrams of rank r_d!
                # W_mat: (V_r, M_in, C_out, C_in) -> (V_r * C_out, M_in * C_in)
                W_mat = (
                    w_base[cell_idx] * cell_sign.view(V_r, M_in, 1, 1)
                ).permute(0, 2, 1, 3).reshape(V_r * C_out, M_in * C_in)
                Y_v = torch.matmul(W_mat, H_cols.reshape(B, M_in * C_in, n_sp)).reshape(
                    B, V_r, C_out, *(n,) * r_d
                )

                # 4. Expand only the V_r unique output cup-layouts (V_4=1, V_2=6, V_0=3)
                for v_i, (num_top, post_perm, post_is_id, _) in enumerate(out_meta):
                    ym = Y_v[:, v_i]
                    for _ in range(num_top):
                        ym = ym.unsqueeze(-1).unsqueeze(-1) * form
                    if not post_is_id:
                        ym = ym.permute(0, 1, *post_perm)
                    out = ym if out is None else (out + ym)

        if out is None:
            out = x.new_zeros(out_shape)

        if self._fallback_indices:
            diag_outs = torch.stack(
                [
                    apply_factorization(
                        self.basis[i],
                        x,
                        dim_n=self.dim_n,
                        group=self.group,
                        eye=self.eye,
                        symp_j=self.symp_j,
                    )
                    for i in self._fallback_indices
                ],
                dim=0,
            )
            out = out + torch.einsum("doi,dbi...->bo...", self.weight[self._fallback_indices], diag_outs)
        return out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 2 + self.in_order:
            raise ValueError(
                f"Expected input with {2 + self.in_order} dims (B, C, *spatial), "
                f"got shape {tuple(x.shape)}."
            )
        if self.in_symmetrizer is not None:
            x = self.in_symmetrizer(x)
        if len(self.basis) == 0:
            out_shape = (x.shape[0], self.out_channels) + (self.dim_n,) * self.out_order
            out = x.new_zeros(out_shape)
        elif self._fast_plan is not None:
            out = self._forward_fast(x)
        elif self._fused_42_plan is not None and can_use_triton_fpg(x):
            out = self._forward_fused_42_accel(x)
        elif self._fused_24_plan is not None and can_use_triton_fpg(x):
            out = self._forward_fused_24_accel(x)
        elif self._sn_plans:
            out = forward_sn_rank_batched(
                self,
                self._sn_plans,
                x,
                self.weight,
                in_order=self.in_order,
                out_order=self.out_order,
                in_channels=self.in_channels,
                out_channels=self.out_channels,
                dim_n=self.dim_n,
            )
        elif self._rank_plans:
            out = self._forward_rank_batched(x)
        else:
            diag_outs = torch.stack(
                [
                    apply_factorization(
                        fac,
                        x,
                        dim_n=self.dim_n,
                        group=self.group,
                        eye=self.eye,
                        symp_j=self.symp_j,
                    )
                    for fac in self.basis
                ],
                dim=0,
            )
            out = torch.einsum("doi,dbi...->bo...", self.weight, diag_outs)
        if self.out_symmetrizer is not None:
            out = self.out_symmetrizer(out)
        if self.bias is not None:
            b_shape = (1, self.out_channels) + (1,) * self.out_order
            out = out + self.bias.view(b_shape)
        return out

    def extra_repr(self) -> str:
        return (
            f"in_order={self.in_order}, out_order={self.out_order}, "
            f"in_channels={self.in_channels}, out_channels={self.out_channels}, "
            f"dim_n={self.dim_n}, group={self.group!r}, num_basis={len(self.basis)}"
        )


class PlanarQuadraticBlock(nn.Module):
    """Purely algebraic equivariant residual block on order-2 tensors:

        Y = X + Linear(2 -> 2)(X) + Linear(4 -> 2)(X ⊗ X)
    """

    def __init__(
        self,
        channels: int,
        dim_n: int,
        group: str = "O(n)",
        prune_syzygies: bool = False,
    ) -> None:
        super().__init__()
        self.linear = MatrixFreePlanarLinear(
            2, 2, channels, channels, dim_n=dim_n, group=group, prune_syzygies=prune_syzygies
        )
        self.quadratic = MatrixFreePlanarLinear(
            4, 2, channels, channels, dim_n=dim_n, group=group, prune_syzygies=prune_syzygies
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_sq = torch.einsum("...ab,...cd->...abcd", x, x)
        return x + self.linear(x) + self.quadratic(x_sq)
