"""Trainable braided-planar U_q(sl_2)-equivariant layers with learnable complex q."""

from __future__ import annotations

import math
from typing import List, Literal, Optional

import torch
import torch.nn as nn

from planar_eq.quantum.primitives import (
    BraidedFactorization,
    QuantumPlanarDiagram,
    apply_braided_factorization,
    build_uq_sl2_primitives,
)

QMode = Literal["real", "unit_circle", "complex"]

BASIS_2_TO_2: List[BraidedFactorization] = [
    BraidedFactorization((), QuantumPlanarDiagram(0, 0), ()),
    BraidedFactorization(((0, 1),), QuantumPlanarDiagram(0, 0), ()),
]

BASIS_4_TO_2: List[BraidedFactorization] = [
    BraidedFactorization((), QuantumPlanarDiagram(1, 0), ()),
    BraidedFactorization(((2, 1), (1, 1)), QuantumPlanarDiagram(1, 0), ()),
    BraidedFactorization((), QuantumPlanarDiagram(2, 1), ()),
    BraidedFactorization((), QuantumPlanarDiagram(1, 0), ((0, 1),)),
]


class QuantumPlanarLinear(nn.Module):
    """Braided-planar U_q(sl_2)-equivariant layer with learnable real, unit-circle, or complex q.

    Parameterizes `q = exp(log_r + i * gamma)`:
      - `q_mode="real"`:        `log_r` trainable, `gamma = 0` fixed  (|Delta| >= 1)
      - `q_mode="unit_circle"`: `log_r = 0` fixed, `gamma` trainable  (|Delta| <= 1, critical!)
      - `q_mode="complex"`:     both `log_r` and `gamma` trainable
    """

    def __init__(
        self,
        basis: List[BraidedFactorization],
        in_channels: int,
        out_channels: int,
        q_init_r: float = 1.0,
        q_init_gamma: float = 0.0,
        q_mode: QMode = "complex",
        learn_q: bool = True,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        if q_init_r <= 0:
            raise ValueError(f"q_init_r must be > 0, got {q_init_r}.")
        self.basis = basis
        self.q_mode = q_mode

        log_r_t = torch.tensor(math.log(q_init_r), dtype=dtype)
        gamma_t = torch.tensor(q_init_gamma, dtype=dtype)
        if q_mode == "unit_circle":
            self.register_buffer("log_r", torch.zeros((), dtype=dtype))
            self.gamma = nn.Parameter(gamma_t, requires_grad=learn_q)
        elif q_mode == "real":
            self.log_r = nn.Parameter(log_r_t, requires_grad=learn_q)
            self.register_buffer("gamma", torch.zeros((), dtype=dtype))
        elif q_mode == "complex":
            self.log_r = nn.Parameter(log_r_t, requires_grad=learn_q)
            self.gamma = nn.Parameter(gamma_t, requires_grad=learn_q)
        else:
            raise ValueError(f"Unknown q_mode {q_mode!r}. Expected 'real', 'unit_circle', or 'complex'.")

        self.weight = nn.Parameter(
            torch.empty(len(basis), out_channels, in_channels, dtype=dtype)
        )
        nn.init.normal_(self.weight, mean=0.0, std=0.5)

    @property
    def q(self) -> torch.Tensor:
        if self.q_mode == "real":
            return torch.exp(self.log_r)
        return torch.exp(torch.complex(self.log_r, self.gamma))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, cap, cup, R, R_inv = build_uq_sl2_primitives(self.log_r, self.gamma)
        w = self.weight.to(cap.dtype) if torch.is_complex(cap) else self.weight
        out: Optional[torch.Tensor] = None
        for idx, fac in enumerate(self.basis):
            d_x = apply_braided_factorization(fac, x, cap, cup, R, R_inv)
            term = torch.einsum("oi,bi...->bo...", w[idx], d_x)
            out = term if out is None else (out + term)
        return out
