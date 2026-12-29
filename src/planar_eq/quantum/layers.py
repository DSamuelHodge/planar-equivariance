"""Trainable braided-planar U_q(sl_2)-equivariant layers with learnable complex q."""

from __future__ import annotations

import math
from typing import List, Literal, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from planar_eq.quantum.primitives import (
    BraidedFactorization,
    QuantumPlanarDiagram,
    apply_braided_factorization,
    build_uq_sl2_primitives,
)

QMode = Literal["real", "unit_circle", "complex"]
GateMode = Literal["none", "bilinear", "tanh", "mlp_tanh"]

# Full-rank basis for Hom_{U_q(sl_2)}(V^{\otimes 2}, V^{\otimes 2}), dim = C_2 = 2.
BASIS_2_TO_2: List[BraidedFactorization] = [
    BraidedFactorization((), QuantumPlanarDiagram(0, 0), ()),
    BraidedFactorization(((0, 1),), QuantumPlanarDiagram(0, 0), ()),
]

# Crossing-free Catalan basis for Hom_{U_q(sl_2)}(V^{\otimes 2}, V^{\otimes 2}), dim = C_2 = 2.
CATALAN_2_TO_2: List[BraidedFactorization] = [
    BraidedFactorization((), QuantumPlanarDiagram(0, 0), ()),
    BraidedFactorization((), QuantumPlanarDiagram(bottom_pair_slots=(0,), top_pair_slots=(0,)), ()),
]

# Full-rank crossing-free Catalan basis for Hom_{U_q(sl_2)}(V^{\otimes 4}, V^{\otimes 2}), dim = C_3 = 5.
# Replaces the earlier 4-element braided set (which had rank 3/5 due to R-matrix linear dependence).
CATALAN_4_TO_2: List[BraidedFactorization] = [
    BraidedFactorization((), QuantumPlanarDiagram(bottom_pair_slots=(2,)), ()),
    BraidedFactorization((), QuantumPlanarDiagram(bottom_pair_slots=(1,)), ()),
    BraidedFactorization((), QuantumPlanarDiagram(bottom_pair_slots=(0,)), ()),
    BraidedFactorization((), QuantumPlanarDiagram(bottom_pair_slots=(0, 0), top_pair_slots=(0,)), ()),
    BraidedFactorization((), QuantumPlanarDiagram(bottom_pair_slots=(1, 0), top_pair_slots=(0,)), ()),
]

BASIS_4_TO_2: List[BraidedFactorization] = CATALAN_4_TO_2


def _init_q_params(
    module: nn.Module,
    q_init_r: float,
    q_init_gamma: float,
    q_mode: QMode,
    learn_q: bool,
    dtype: torch.dtype,
) -> None:
    if q_init_r <= 0 or not math.isfinite(q_init_r):
        raise ValueError(f"q_init_r must be finite and > 0, got {q_init_r}.")
    if not math.isfinite(q_init_gamma):
        raise ValueError(f"q_init_gamma must be finite, got {q_init_gamma}.")
    if not dtype.is_floating_point:
        raise TypeError(f"dtype for (log_r, gamma) must be a real floating-point dtype, got {dtype}.")

    log_r_t = torch.tensor(math.log(q_init_r), dtype=dtype)
    gamma_t = torch.tensor(q_init_gamma, dtype=dtype)
    if q_mode == "unit_circle":
        module.register_buffer("log_r", torch.zeros((), dtype=dtype))
        module.gamma = nn.Parameter(gamma_t, requires_grad=learn_q)
    elif q_mode == "real":
        module.log_r = nn.Parameter(log_r_t, requires_grad=learn_q)
        module.register_buffer("gamma", torch.zeros((), dtype=dtype))
    elif q_mode == "complex":
        module.log_r = nn.Parameter(log_r_t, requires_grad=learn_q)
        module.gamma = nn.Parameter(gamma_t, requires_grad=learn_q)
    else:
        raise ValueError(f"Unknown q_mode {q_mode!r}. Expected 'real', 'unit_circle', or 'complex'.")


def _compute_q(log_r: torch.Tensor, gamma: torch.Tensor, q_mode: QMode) -> torch.Tensor:
    if q_mode == "real":
        return torch.exp(log_r)
    return torch.exp(torch.complex(log_r, gamma))


def _compute_A_branch_free(
    log_r: torch.Tensor,
    gamma: torch.Tensor,
    use_complex: Optional[bool],
) -> torch.Tensor:
    """Compute `A = exp(0.5 * (log_r + i * gamma))` without `sqrt` branch cuts at `gamma = +/-pi`."""
    inputs_complex = log_r.is_complex() or gamma.is_complex()
    if use_complex is None:
        use_complex = inputs_complex or gamma.requires_grad or bool((gamma != 0).any().item())
    if use_complex:
        if inputs_complex:
            z = log_r + 1j * gamma
        else:
            real_dtype = torch.promote_types(log_r.dtype, gamma.dtype)
            z = torch.complex(log_r.to(real_dtype), gamma.to(real_dtype))
    else:
        z = log_r
    return torch.exp(0.5 * z)


class QuantumScalarGate(nn.Module):
    """U_q(sl_2)-equivariant scalar-gated nonlinearity on order-2 tensors `(B, C, 2, 2)`.

    Extracts invariant channel scalars via:
      - linear q-trace:      `s1_c = sum_{i,j} cap_{ij} h_{c,ij}` (strictly U_q(sl_2)-invariant
        under the linear action of `Delta(E), Delta(F), Delta(K)` for ALL `q in C^x`).
      - quadratic q-pairing: `s2_c = sum_{i,j,k,l} cap_{il} cap_{jk} h_{c,ij} h_{c,kl}`
        (optional, `use_quadratic=True`; strictly invariant only under the braided coproduct
        for `q != 1` — under linear `Delta(E), Delta(F)` action it is exact only at `q = 1`,
        and strictly `K`/Cartan-invariant for all `q`).

    Modes:
      - `gate_mode="bilinear"`: holomorphic finite-degree morphism `h + g(s) * h`
        (pole-free on all of C).
      - `gate_mode="tanh"`: analytic gate `tanh(W s + b) * h`.
      - `gate_mode="mlp_tanh"`: 2-layer `Linear -> SiLU -> Linear -> tanh` scalar gate
        for real `q_mode="real"` (rejects complex tensors since `SiLU` is non-holomorphic).
    """

    def __init__(
        self,
        channels: int,
        gate_mode: GateMode = "bilinear",
        use_quadratic: bool = False,
        complex_weights: bool = False,
        hidden_dim: Optional[int] = None,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        if channels < 1:
            raise ValueError(f"channels must be >= 1, got {channels}.")
        if gate_mode not in ("none", "bilinear", "tanh", "mlp_tanh"):
            raise ValueError(
                f"Unknown gate_mode {gate_mode!r}. Expected 'none', 'bilinear', 'tanh', or 'mlp_tanh'."
            )
        if gate_mode == "mlp_tanh" and complex_weights:
            raise ValueError("gate_mode='mlp_tanh' uses SiLU and only supports real weights/tensors.")

        self.channels = channels
        self.gate_mode = gate_mode
        self.use_quadratic = use_quadratic
        in_features = 2 * channels if use_quadratic else channels
        w_dtype = (
            torch.complex64
            if (complex_weights and dtype == torch.float32)
            else (torch.complex128 if (complex_weights and dtype == torch.float64) else dtype)
        )

        if gate_mode in ("bilinear", "tanh"):
            self.proj = nn.Parameter(torch.empty(channels, in_features, dtype=w_dtype))
            nn.init.normal_(self.proj, mean=0.0, std=1.0 / math.sqrt(in_features))
            if gate_mode == "tanh":
                self.bias = nn.Parameter(torch.zeros(channels, dtype=w_dtype))
            else:
                self.register_parameter("bias", None)
            self.mlp = None
        elif gate_mode == "mlp_tanh":
            self.register_parameter("proj", None)
            self.register_parameter("bias", None)
            h_dim = hidden_dim if hidden_dim is not None else max(16, 2 * in_features)
            self.mlp = nn.Sequential(
                nn.Linear(in_features, h_dim, dtype=dtype),
                nn.SiLU(),
                nn.Linear(h_dim, channels, dtype=dtype),
            )
        else:
            self.register_parameter("proj", None)
            self.register_parameter("bias", None)
            self.mlp = None

    def forward(self, h: torch.Tensor, cap: torch.Tensor) -> torch.Tensor:
        if self.gate_mode == "none":
            return h
        if h.ndim != 4 or h.shape[1] != self.channels or h.shape[2:] != (2, 2):
            raise ValueError(
                f"QuantumScalarGate expects h of shape (B, {self.channels}, 2, 2), got {tuple(h.shape)}."
            )

        common_dtype = torch.promote_types(h.dtype, cap.dtype)
        h_c = h.to(common_dtype) if h.dtype != common_dtype else h
        cap_c = cap.to(common_dtype) if cap.dtype != common_dtype else cap

        # Linear q-trace invariant: (B, C) — strictly U_q(sl_2)-invariant for all q in C^x
        B, C = h_c.shape[0], h_c.shape[1]
        s1 = torch.matmul(h_c.reshape(B, C, 4), cap_c.reshape(4))
        if self.use_quadratic:
            # Quadratic nested-cap pairing via tr((H cap)(H cap^T)): exact match to
            # einsum("bnij,bnkl,il,jk->bn", h_c, h_c, cap_c, cap_c) with far lower FLOPs.
            m_a = torch.matmul(h_c, cap_c)
            m_b = torch.matmul(h_c, cap_c.transpose(-2, -1))
            s2 = (m_a * m_b.transpose(-2, -1)).sum(dim=(-2, -1))
            feats = torch.cat([s1, s2], dim=-1)
        else:
            feats = s1

        if self.gate_mode == "mlp_tanh":
            if h_c.is_complex() or cap_c.is_complex():
                raise ValueError(
                    "gate_mode='mlp_tanh' uses SiLU and requires real inputs/primitives (q_mode='real')."
                )
            assert self.mlp is not None
            gate = torch.tanh(self.mlp(feats))
            return gate.unsqueeze(-1).unsqueeze(-1) * h_c

        proj = self.proj.to(common_dtype) if self.proj.dtype != common_dtype else self.proj
        gate_pre = F.linear(feats, proj)
        if self.gate_mode == "bilinear":
            return h_c + gate_pre.unsqueeze(-1).unsqueeze(-1) * h_c

        bias = self.bias.to(common_dtype) if self.bias.dtype != common_dtype else self.bias
        gate = torch.tanh(gate_pre + bias)
        return gate.unsqueeze(-1).unsqueeze(-1) * h_c


class QuantumPlanarLinear(nn.Module):
    """Braided-planar U_q(sl_2)-equivariant layer with learnable real, unit-circle, or complex q.

    Parameterizes `q = exp(log_r + i * gamma)`:
      - `q_mode="real"`:        `log_r` trainable, `gamma = 0` fixed  (|Delta| >= 1)
      - `q_mode="unit_circle"`: `log_r = 0` fixed, `gamma` trainable  (|Delta| <= 1, critical!)
      - `q_mode="complex"`:     both `log_r` and `gamma` trainable

    Set `owns_q=False` when sharing `(log_r, gamma)` or precomputed `primitives`
    from a parent module (such as `QuantumPlanarNet`) to avoid unused buffers.
    """

    def __init__(
        self,
        basis: Sequence[BraidedFactorization],
        in_channels: int,
        out_channels: int,
        q_init_r: float = 1.0,
        q_init_gamma: float = 0.0,
        q_mode: QMode = "complex",
        learn_q: bool = True,
        owns_q: bool = True,
        complex_weights: bool = False,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        if len(basis) == 0:
            raise ValueError("basis must be a non-empty sequence of BraidedFactorization.")
        if in_channels < 1 or out_channels < 1:
            raise ValueError(
                f"in_channels ({in_channels}) and out_channels ({out_channels}) must be >= 1."
            )
        if not dtype.is_floating_point:
            raise TypeError(f"dtype must be a real floating-point dtype, got {dtype}.")

        self.basis: Tuple[BraidedFactorization, ...] = tuple(basis)
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.q_mode = q_mode
        self.owns_q = owns_q

        if owns_q:
            _init_q_params(self, q_init_r, q_init_gamma, q_mode, learn_q, dtype)
        else:
            self.register_parameter("log_r", None)
            self.register_parameter("gamma", None)

        if complex_weights:
            w_dtype = torch.complex64 if dtype == torch.float32 else torch.complex128
        else:
            w_dtype = dtype

        self.weight = nn.Parameter(
            torch.empty(len(self.basis), out_channels, in_channels, dtype=w_dtype)
        )
        std = 1.0 / math.sqrt(len(self.basis) * in_channels)
        nn.init.normal_(self.weight, mean=0.0, std=std)

    @property
    def q(self) -> torch.Tensor:
        if not self.owns_q:
            raise RuntimeError("This QuantumPlanarLinear has owns_q=False; query q on the parent module.")
        return _compute_q(self.log_r, self.gamma, self.q_mode)

    def forward(
        self,
        x: torch.Tensor,
        log_r: Optional[torch.Tensor] = None,
        gamma: Optional[torch.Tensor] = None,
        primitives: Optional[Tuple[torch.Tensor, ...]] = None,
    ) -> torch.Tensor:
        if x.ndim < 2 or x.shape[1] != self.in_channels:
            raise ValueError(
                f"Expected x of shape (B, {self.in_channels}, *spatial), got {tuple(x.shape)}."
            )

        if primitives is not None:
            if len(primitives) == 4:
                cap, cup, R, R_inv = primitives
                A: Optional[torch.Tensor] = None
            elif len(primitives) == 5:
                cap, cup, R, R_inv, A = primitives
            else:
                raise ValueError(
                    f"primitives must be (cap, cup, R, R_inv) or (cap, cup, R, R_inv, A), got len={len(primitives)}."
                )
        else:
            lr = self.log_r if log_r is None else log_r
            gm = self.gamma if gamma is None else gamma
            if lr is None or gm is None:
                raise ValueError(
                    "QuantumPlanarLinear with owns_q=False requires either `primitives` or both `log_r` and `gamma`."
                )
            if log_r is None and gamma is None:
                use_complex: Optional[bool] = self.q_mode != "real"
            else:
                use_complex = True if (self.q_mode != "real" or lr.is_complex() or gm.is_complex()) else None
            _, cap, cup, R, R_inv = build_uq_sl2_primitives(lr, gm, use_complex=use_complex)
            A = (
                _compute_A_branch_free(lr, gm, use_complex)
                if any(fac.planar.writhe != 0 for fac in self.basis)
                else None
            )

        common_dtype = torch.promote_types(self.weight.dtype, cap.dtype)
        w = self.weight.to(common_dtype) if self.weight.dtype != common_dtype else self.weight

        B = x.shape[0]
        out: Optional[torch.Tensor] = None
        for idx, fac in enumerate(self.basis):
            d_x = apply_braided_factorization(fac, x, cap, cup, R, R_inv, A=A)
            if d_x.dtype != common_dtype:
                d_x = d_x.to(common_dtype)
            sp = d_x.shape[2:]
            term = torch.matmul(w[idx], d_x.reshape(B, self.in_channels, -1)).reshape(
                B, self.out_channels, *sp
            )
            out = term if out is None else (out + term)

        assert out is not None
        return out


class QuantumPlanarNet(nn.Module):
    """Multi-layer braided-planar U_q(sl_2)-equivariant network with shared learnable q.

    Maps order-4 tensors `(B, C_in, 2, 2, 2, 2)` -> order-2 tensors `(B, C_out, 2, 2)`
    via a full-rank `4 -> 2` Catalan layer followed by residual `2 -> 2` layers
    (optionally gated by `QuantumScalarGate`) and a final `2 -> 2` projection.
    Primitives `(cap, cup, R, R_inv)` are built once per forward pass and shared across
    all layers, preserving exact `U_q(sl_2)` Hopf equivariance across arbitrary depth.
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
        complex_weights: bool = False,
        gate_mode: GateMode = "none",
        use_quadratic_gate: bool = False,
        use_catalan_2_to_2: bool = False,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        if num_layers < 1:
            raise ValueError(f"num_layers must be >= 1, got {num_layers}.")
        if in_channels < 1 or hidden_channels < 1 or out_channels < 1:
            raise ValueError(
                f"Channel counts must be >= 1, got ({in_channels}, {hidden_channels}, {out_channels})."
            )

        self.q_mode = q_mode
        self.num_layers = num_layers
        self.residual_scale = 1.0 / math.sqrt(max(1, num_layers - 1))
        _init_q_params(self, q_init_r, q_init_gamma, q_mode, learn_q, dtype)

        basis_2 = CATALAN_2_TO_2 if use_catalan_2_to_2 else BASIS_2_TO_2

        self.in_layer = QuantumPlanarLinear(
            CATALAN_4_TO_2,
            in_channels=in_channels,
            out_channels=hidden_channels,
            q_mode=q_mode,
            owns_q=False,
            complex_weights=complex_weights,
            dtype=dtype,
        )
        self.hidden_layers = nn.ModuleList(
            [
                QuantumPlanarLinear(
                    basis_2,
                    in_channels=hidden_channels,
                    out_channels=hidden_channels,
                    q_mode=q_mode,
                    owns_q=False,
                    complex_weights=complex_weights,
                    dtype=dtype,
                )
                for _ in range(num_layers - 1)
            ]
        )
        self.gates = nn.ModuleList(
            [
                QuantumScalarGate(
                    channels=hidden_channels,
                    gate_mode=gate_mode,
                    use_quadratic=use_quadratic_gate,
                    complex_weights=complex_weights,
                    dtype=dtype,
                )
                for _ in range(num_layers - 1)
            ]
        )
        self.out_layer = QuantumPlanarLinear(
            basis_2,
            in_channels=hidden_channels,
            out_channels=out_channels,
            q_mode=q_mode,
            owns_q=False,
            complex_weights=complex_weights,
            dtype=dtype,
        )

    @property
    def q(self) -> torch.Tensor:
        return _compute_q(self.log_r, self.gamma, self.q_mode)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 6 or x.shape[2:] != (2, 2, 2, 2):
            raise ValueError(
                f"QuantumPlanarNet expects x of shape (B, C_in, 2, 2, 2, 2), got {tuple(x.shape)}."
            )

        _, cap, cup, R, R_inv = build_uq_sl2_primitives(
            self.log_r, self.gamma, use_complex=(self.q_mode != "real")
        )
        prims = (cap, cup, R, R_inv)

        h = self.in_layer(x, primitives=prims)
        for layer, gate in zip(self.hidden_layers, self.gates):
            delta = layer(gate(h, cap), primitives=prims)
            h = h + self.residual_scale * delta
        return self.out_layer(h, primitives=prims)
