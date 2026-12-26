"""Unified matrix-free equivariant neural network layers."""

from __future__ import annotations

from typing import Callable, Optional, Sequence

import torch
import torch.nn as nn

from planar_eq.diagrams import (
    Factorization,
    generate_basis,
    normalize_group,
    prune_dependent_basis,
)
from planar_eq.ops import apply_factorization, symplectic_form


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
        use_bottleneck_cse: bool = True,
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
        self._cse_groups, self._out_expand_meta, self._fallback_indices = self._build_cse_plan(self.basis)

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

    def _build_cse_plan(self, basis: tuple[Factorization, ...]):
        """Group classical diagrams by canonical input contraction AND output cup expansion (double CSE).

        1. Input CSE: computes each unique input contraction `x -> h_c: (B, C_in, n^{r_d})` ONCE,
           then executes ONE fused BLAS matmul at bottleneck spatial size `n^{r_d}`.
        2. Output CSE: for `num_top_pairs > 0`, accumulates all contributions sharing the same
           output cup-position layout BEFORE expanding cups (e.g., on `O(3)` `4->4`, 58 `r=2`
           diagrams expand only 6 times instead of 58, and 9 `r=0` diagrams expand only 3 times).
        """
        if not self.use_bottleneck_cse or self.group not in ("on", "son", "spn") or len(basis) == 0:
            return [], [], list(range(len(basis)))

        groups: dict = {}
        fallback: list[int] = []
        k = self.in_order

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
                key = (r_d, canon_through, pairs)
            else:
                canon_pairs = tuple(sorted((min(a, b), max(a, b)) for a, b in pairs))
                key = (r_d, canon_through, canon_pairs)

            n_top = 2 * p.num_top_pairs
            # Canonical planar output layout: [top_pairs (2*num_top) | raw_through (r_d)]
            # Find where each top_pair and each through-axis lands in the final output tensor.
            sigma_out = fac.sigma_out if fac.sigma_out else tuple(range(self.out_order))
            # sigma_out[out_pos] = planar_pos
            # For output CSE: group by the exact final positions of the cup axes (`out_cup_pos`)
            # and apply the small `r_d`-dim through-permutation BEFORE expanding cups!
            out_cup_pairs = []
            for m_top in range(p.num_top_pairs):
                pos_a = sigma_out.index(2 * m_top)
                pos_b = sigma_out.index(2 * m_top + 1)
                if self.group == "spn":
                    out_cup_pairs.append((pos_a, pos_b))
                else:
                    out_cup_pairs.append((min(pos_a, pos_b), max(pos_a, pos_b)))
            out_cup_key = (p.num_top_pairs, tuple(sorted(out_cup_pairs)) if self.group != "spn" else tuple(out_cup_pairs))

            # Surviving through axes appear in `out` at ascending positions `out_through_pos`:
            cup_pos_set = {pos for pair in out_cup_pairs for pos in pair}
            out_through_pos = [pos for pos in range(self.out_order) if pos not in cup_pos_set]
            # At output position `pos in out_through_pos`, we need planar_pos = sigma_out[pos],
            # which is through-index `t = planar_pos - n_top`, which came from `canon_through.index(raw_through[t])`!
            pre_perm = tuple(
                canon_through.index(raw_through[sigma_out[pos] - n_top]) + 2
                for pos in out_through_pos
            )
            pre_is_id = pre_perm == tuple(range(2, 2 + r_d))

            # Build the shared post-cup-expansion permutation for `out_cup_key`:
            # After cup expansion onto `(B, C_out, *out_through_pos_axes)`, layout is:
            #   [out_through_pos (r_d) | flat(out_cup_pairs) (2*num_top)]
            expanded_positions = list(out_through_pos)
            for pos_a, pos_b in out_cup_key[1]:
                expanded_positions.extend([pos_a, pos_b])
            post_perm = tuple(expanded_positions.index(pos) + 2 for pos in range(self.out_order))
            post_is_id = post_perm == tuple(range(2, 2 + self.out_order))

            entry = (idx, out_cup_key, pre_perm, pre_is_id, post_perm, post_is_id, float(p.sign))
            groups.setdefault(key, []).append(entry)

        plan = []
        out_expand_meta: dict = {}
        for (r_d, canon_through, canon_pairs), entries in groups.items():
            in_perm_spatial = list(canon_through)
            for a, b in canon_pairs:
                in_perm_spatial.extend([a, b])
            in_perm = tuple(i + 2 for i in in_perm_spatial)
            in_is_id = in_perm == tuple(range(2, 2 + k))
            weight_indices = [e[0] for e in entries]
            for e in entries:
                out_cup_key = e[1]
                if out_cup_key not in out_expand_meta:
                    out_expand_meta[out_cup_key] = (e[4], e[5])  # (post_perm, post_is_id)
            plan.append((r_d, len(canon_pairs), in_perm, in_is_id, weight_indices, entries))
        return plan, out_expand_meta, fallback

    def _forward_bottleneck_cse(self, x: torch.Tensor) -> torch.Tensor:
        B = x.shape[0]
        out_shape = (B, self.out_channels) + (self.dim_n,) * self.out_order
        out: Optional[torch.Tensor] = None

        form = None
        if self.group == "spn":
            form = self.symp_j if self.symp_j is not None else symplectic_form(
                self.dim_n, device=x.device, dtype=x.dtype
            )
            form = form.to(device=x.device, dtype=x.dtype)
        elif self.group in ("on", "son"):
            form = self.eye if self.eye is not None else torch.eye(
                self.dim_n, device=x.device, dtype=x.dtype
            )
            form = form.to(device=x.device, dtype=x.dtype)

        # Accumulate contributions by output cup-expansion key BEFORE expanding cups!
        out_buckets: dict = {}

        for r_d, c_d, in_perm, in_is_id, weight_indices, entries in self._cse_groups:
            # 1. Shared input contraction (computed ONCE per unique contraction key)
            h = x if in_is_id else x.permute(0, 1, *in_perm)
            if c_d > 0:
                if self.group == "spn":
                    for _ in range(c_d):
                        h = torch.einsum("...ij,ij->...", h, form)
                else:
                    for _ in range(c_d):
                        h = h.diagonal(dim1=-2, dim2=-1).sum(dim=-1)

            # 2. ONE fused BLAS GEMM at bottleneck spatial size n^{r_d}
            W_g = self.weight[weight_indices]  # (G, C_out, C_in)
            G = len(weight_indices)
            spatial_shape = h.shape[2:]
            n_sp = 1
            for s in spatial_shape:
                n_sp *= s
            h_flat = h.reshape(B, self.in_channels, n_sp)
            W_flat = W_g.reshape(G * self.out_channels, self.in_channels)
            y_all = torch.matmul(W_flat, h_flat).reshape(
                B, G, self.out_channels, *spatial_shape
            )

            # 3. Accumulate in small bottleneck space n^{r_d} by output cup-expansion key
            for m, (_, out_cup_key, pre_perm, pre_is_id, _, _, sign) in enumerate(entries):
                ym = y_all[:, m]  # (B, C_out, *spatial_r)
                if not pre_is_id:
                    ym = ym.permute(0, 1, *pre_perm)
                if sign != 1.0:
                    ym = ym * sign
                if out_cup_key in out_buckets:
                    out_buckets[out_cup_key] = out_buckets[out_cup_key] + ym
                else:
                    out_buckets[out_cup_key] = ym

        # 4. Expand each unique output cup-layout ONCE and sum into `out`
        for out_cup_key, bucket in out_buckets.items():
            num_top = out_cup_key[0]
            post_perm, post_is_id = self._out_expand_meta[out_cup_key]
            ym = bucket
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
        elif self._cse_groups:
            out = self._forward_bottleneck_cse(x)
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
