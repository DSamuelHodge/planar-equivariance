"""Unified matrix-free equivariant neural network layers."""

from __future__ import annotations

from typing import Callable, Optional, Sequence

import torch
import torch.nn as nn

from planar_eq.core.diagrams import (
    Factorization,
    generate_basis,
    normalize_group,
    prune_dependent_basis,
)
from planar_eq.core.ops import apply_factorization, symplectic_form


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
        self._rank_plans, self._fallback_indices = self._build_rank_batched_plan(self.basis)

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
        use_cse = (len(basis) >= 20) if self.use_bottleneck_cse == "auto" else bool(self.use_bottleneck_cse)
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
            # ONE fused GEMM on raw x -> (B, G, C_out, n^l) + ONE static gather + sum!
            if r_d == l and c_d == 0 and n_sp <= 4096:
                G = len(items)
                w_idx = torch.tensor([it[0] for it in items], dtype=torch.long)
                w_sign = torch.tensor([it[7] for it in items], dtype=torch.float32)
                # Build flat gather table (G, n^l): out[g, flat(i_0..i_{l-1})] = y[g, flat(i_{p_0}..)]
                base_grid = torch.arange(n_sp, dtype=torch.long).reshape((n,) * l)
                gather_rows = [base_grid.permute(*it[4]).reshape(-1) for it in items]
                gather_tbl = torch.stack(gather_rows, dim=0)  # (G, n_sp)

                w_name = f"_rb_widx_{buf_id}"
                s_name = f"_rb_wsgn_{buf_id}"
                g_name = f"_rb_gath_{buf_id}"
                buf_id += 1
                self.register_buffer(w_name, w_idx, persistent=False)
                self.register_buffer(s_name, w_sign, persistent=False)
                self.register_buffer(g_name, gather_tbl, persistent=False)
                plans.append(("full_perm_gather", r_d, c_d, w_name, s_name, g_name))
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
                    out_meta.append((ok[0], it[5], it[6]))  # (num_top, post_perm, post_is_id)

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

    def _forward_rank_batched(self, x: torch.Tensor) -> torch.Tensor:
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

        for plan in self._rank_plans:
            kind = plan[0]
            if kind == "full_perm_gather":
                _, r_d, _, w_name, s_name, g_name = plan
                w_idx = getattr(self, w_name)
                w_sign = getattr(self, s_name).to(dtype=x.dtype)
                g_tbl = getattr(self, g_name)  # (G, n^l)
                G, n_sp = g_tbl.shape

                # 1. ONE fused BLAS GEMM: (G*C_out, C_in) @ (B, C_in, n^l) -> (B, G, C_out, n^l)
                W_g = self.weight[w_idx] * w_sign.view(G, 1, 1)
                Y = torch.matmul(W_g.reshape(G * C_out, C_in), x.reshape(B, C_in, n_sp)).reshape(
                    B, G, C_out, n_sp
                )
                # 2. ONE batched gather + sum over G diagrams -> (B, C_out, *spatial)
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
                            for _ in range(c_d):
                                h = torch.einsum("...ij,ij->...", h, form)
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
                    self.weight[cell_idx] * cell_sign.view(V_r, M_in, 1, 1)
                ).permute(0, 2, 1, 3).reshape(V_r * C_out, M_in * C_in)
                Y_v = torch.matmul(W_mat, H_cols.reshape(B, M_in * C_in, n_sp)).reshape(
                    B, V_r, C_out, *(n,) * r_d
                )

                # 4. Expand only the V_r unique output cup-layouts (V_4=1, V_2=6, V_0=3)
                for v_i, (num_top, post_perm, post_is_id) in enumerate(out_meta):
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
