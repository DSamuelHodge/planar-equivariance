"""Differentiable U_q(sl_2) primitives for real AND complex q = exp(log_r + i*gamma).

Supports:
- Real gapped regime:   q = exp(log_r), gamma = 0         (|Delta| >= 1)
- Unit-circle critical: q = exp(i * gamma), log_r = 0     (|Delta| = |cos(gamma)| <= 1)
- Full complex plane:   q = exp(log_r + i * gamma)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import torch

BraidWord = Tuple[Tuple[int, int], ...]


@dataclass(frozen=True)
class QuantumPlanarDiagram:
    num_bottom_pairs: int = 0
    num_top_pairs: int = 0
    framing_factor: float = 1.0


@dataclass(frozen=True)
class BraidedFactorization:
    braid_in: BraidWord
    planar: QuantumPlanarDiagram
    braid_out: BraidWord


def build_uq_sl2_primitives(
    log_r: torch.Tensor,
    gamma: torch.Tensor,
    use_complex: bool | None = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Differentiably construct `(q, cap, cup, R_check, R_check_inv)` from `(log_r, gamma)`.

    Sets `q = exp(log_r + i * gamma)` and `A = q^(1/2) = exp(0.5 * (log_r + i * gamma))`.
    Pass `use_complex` explicitly in hot paths (e.g. `q_mode != "real"`) to avoid
    host-device syncs on GPU and TPU/XLA.
    """
    if use_complex is None:
        use_complex = (
            torch.is_complex(log_r)
            or torch.is_complex(gamma)
            or gamma.requires_grad
            or bool((gamma != 0).any().item())
        )
    if use_complex:
        z = torch.complex(log_r, gamma)
        A = torch.exp(0.5 * z)
        A_inv = torch.exp(-0.5 * z)
        q = torch.exp(z)
        zero = torch.zeros_like(A)
        cap = torch.stack([torch.stack([zero, A]), torch.stack([-A_inv, zero])])
        cup = torch.stack([torch.stack([zero, -A]), torch.stack([A_inv, zero])])
        U = torch.einsum("ab,cd->abcd", cup, cap)
        I4 = torch.eye(4, device=log_r.device, dtype=A.dtype).reshape(2, 2, 2, 2)
    else:
        A = torch.exp(0.5 * log_r)
        A_inv = torch.exp(-0.5 * log_r)
        q = torch.exp(log_r)
        zero = torch.zeros_like(A)
        cap = torch.stack([torch.stack([zero, A]), torch.stack([-A_inv, zero])])
        cup = torch.stack([torch.stack([zero, -A]), torch.stack([A_inv, zero])])
        U = torch.einsum("ab,cd->abcd", cup, cap)
        I4 = torch.eye(4, device=log_r.device, dtype=log_r.dtype).reshape(2, 2, 2, 2)

    R_check = A * I4 + A_inv * U
    R_check_inv = A_inv * I4 + A * U
    return q, cap, cup, R_check, R_check_inv


def build_uq_sl2_coproducts(
    q: torch.Tensor,
    order: int = 2,
) -> Dict[str, torch.Tensor]:
    """Construct U_q(sl_2) Hopf algebra coproducts `Delta^(order)(E), (F), (K)` on V^{\\otimes order}."""
    dtype = q.dtype
    device = q.device
    one = torch.ones((), device=device, dtype=dtype)
    zero = torch.zeros((), device=device, dtype=dtype)

    I = torch.eye(2, device=device, dtype=dtype)
    K = torch.stack([torch.stack([q, zero]), torch.stack([zero, one / q])])
    K_inv = torch.stack([torch.stack([one / q, zero]), torch.stack([zero, q])])
    E = torch.stack([torch.stack([zero, one]), torch.stack([zero, zero])])
    F = torch.stack([torch.stack([zero, zero]), torch.stack([one, zero])])

    if order == 1:
        return {"E": E, "F": F, "K": K}

    # Iterated coassociative coproduct:
    #   Delta(E) = E ⊗ K + I ⊗ E
    #   Delta(F) = F ⊗ I + K^{-1} ⊗ F
    #   Delta(K) = K ⊗ K
    cur_E, cur_F, cur_K, cur_Kinv, cur_I = E, F, K, K_inv, I
    for _ in range(order - 1):
        cur_E = torch.kron(cur_E, K) + torch.kron(cur_I, E)
        cur_F = torch.kron(cur_F, I) + torch.kron(cur_Kinv, F)
        cur_K = torch.kron(cur_K, K)
        cur_Kinv = torch.kron(cur_Kinv, K_inv)
        cur_I = torch.kron(cur_I, I)
    return {"E": cur_E, "F": cur_F, "K": cur_K}


def apply_braid(
    x: torch.Tensor,
    word: BraidWord,
    R: torch.Tensor,
    R_inv: torch.Tensor,
) -> torch.Tensor:
    """Apply a braid word sequentially to spatial axes of `(N, 2, ..., 2)`."""
    h = x
    for slot, power in word:
        op = R if power > 0 else R_inv
        a, b = slot + 1, slot + 2
        if torch.is_complex(op) and not torch.is_complex(h):
            h = h.to(op.dtype)
        elif torch.is_complex(h) and not torch.is_complex(op):
            op = op.to(h.dtype)
        h = torch.tensordot(h, op, dims=([a, b], [2, 3]))
        ndim = h.ndim
        perm = list(range(0, a)) + [ndim - 2, ndim - 1] + list(range(a, ndim - 2))
        h = h.permute(*perm).contiguous()
    return h


def quantum_planar_mult(
    planar: QuantumPlanarDiagram,
    x: torch.Tensor,
    cap: torch.Tensor,
    cup: torch.Tensor,
) -> torch.Tensor:
    """Execute q-deformed planar core on `(N, *spatial)`."""
    h = x
    if torch.is_complex(cap) and not torch.is_complex(h):
        h = h.to(cap.dtype)
    elif torch.is_complex(h) and not torch.is_complex(cap):
        cap = cap.to(h.dtype)
        cup = cup.to(h.dtype)

    for _ in range(planar.num_bottom_pairs):
        h = torch.einsum("...ij,ij->...", h, cap)
    for _ in range(planar.num_top_pairs):
        h = torch.einsum("ij,n...->nij...", cup, h)
    if planar.framing_factor != 1.0:
        h = h * planar.framing_factor
    return h


def apply_braided_factorization(
    fac: BraidedFactorization,
    x: torch.Tensor,
    cap: torch.Tensor,
    cup: torch.Tensor,
    R: torch.Tensor,
    R_inv: torch.Tensor,
) -> torch.Tensor:
    """Run `braid_in -> quantum_planar_mult -> braid_out` on `(B, C, *spatial)`."""
    B, C = x.shape[:2]
    h = x.reshape(B * C, *x.shape[2:])
    h = apply_braid(h, fac.braid_in, R, R_inv)
    h = quantum_planar_mult(fac.planar, h, cap, cup)
    h = apply_braid(h, fac.braid_out, R, R_inv)
    return h.reshape(B, C, *h.shape[1:])
