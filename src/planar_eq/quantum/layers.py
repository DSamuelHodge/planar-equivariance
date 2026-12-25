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

    def forward(
        self,
        x: torch.Tensor,
        log_r: Optional[torch.Tensor] = None,
        gamma: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        lr = self.log_r if log_r is None else log_r
        gm = self.gamma if gamma is None else gamma
        _, cap, cup, R, R_inv = build_uq_sl2_primitives(
            lr, gm, use_complex=(self.q_mode != "real")
        )
        w = self.weight.to(cap.dtype) if torch.is_complex(cap) else self.weight
        out: Optional[torch.Tensor] = None
        for idx, fac in enumerate(self.basis):
            d_x = apply_braided_factorization(fac, x, cap, cup, R, R_inv)
            term = torch.einsum("oi,bi...->bo...", w[idx], d_x)
            out = term if out is None else (out + term)
        return out


class QuantumPlanarNet(nn.Module):
    """Multi-layer braided-planar U_q(sl_2)-equivariant network with shared learnable q.

    Maps order-4 tensors `(B, C_in, 2, 2, 2, 2)` -> order-2 tensors `(B, C_out, 2, 2)`
    via an initial `4 -> 2` braided-planar layer followed by residual `2 -> 2` layers
    and a final `2 -> 2` projection. Every layer shares the exact same differentiable
    `(log_r, gamma)` parameters, preserving exact `U_q(sl_2)` Hopf equivariance across
    arbitrary depth.
    """

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        num_layers: int = 2,
        q_init_r: float = 1.0,
        q_init_gamma: float = 0.0,
        q_mode: QMode = "complex",
        learn_q: bool = True,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        if num_layers < 1:
            raise ValueError(f"num_layers must be >= 1, got {num_layers}.")
        if q_init_r <= 0:
            raise ValueError(f"q_init_r must be > 0, got {q_init_r}.")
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

        self.in_layer = QuantumPlanarLinear(
            BASIS_4_TO_2,
            in_channels=in_channels,
            out_channels=hidden_channels,
            q_init_r=q_init_r,
            q_init_gamma=q_init_gamma,
            q_mode=q_mode,
            learn_q=False,
            dtype=dtype,
        )
        self.hidden_layers = nn.ModuleList(
            [
                QuantumPlanarLinear(
                    BASIS_2_TO_2,
                    in_channels=hidden_channels,
                    out_channels=hidden_channels,
                    q_init_r=q_init_r,
                    q_init_gamma=q_init_gamma,
                    q_mode=q_mode,
                    learn_q=False,
                    dtype=dtype,
                )
                for _ in range(num_layers - 1)
            ]
        )
        self.out_layer = QuantumPlanarLinear(
            BASIS_2_TO_2,
            in_channels=hidden_channels,
            out_channels=out_channels,
            q_init_r=q_init_r,
            q_init_gamma=q_init_gamma,
            q_mode=q_mode,
            learn_q=False,
            dtype=dtype,
        )

    @property
    def q(self) -> torch.Tensor:
        if self.q_mode == "real":
            return torch.exp(self.log_r)
        return torch.exp(torch.complex(self.log_r, self.gamma))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.in_layer(x, log_r=self.log_r, gamma=self.gamma)
        for layer in self.hidden_layers:
            h = h + layer(h, log_r=self.log_r, gamma=self.gamma)
        return self.out_layer(h, log_r=self.log_r, gamma=self.gamma)
