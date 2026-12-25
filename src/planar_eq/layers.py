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
