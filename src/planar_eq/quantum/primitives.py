"""Differentiable U_q(sl_2) primitives for real AND complex q = exp(log_r + i*gamma).

Supports:
- Real gapped regime:   q = exp(log_r), gamma = 0         (|Delta| >= 1)
- Unit-circle critical: q = exp(i * gamma), log_r = 0     (|Delta| = |cos(gamma)| <= 1)
- Full complex plane:   q = exp(log_r + i * gamma)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch

BraidWord = Tuple[Tuple[int, int], ...]


@dataclass(frozen=True)
class QuantumPlanarDiagram:
    """Planar core of a U_q(sl_2) morphism.

    Attributes:
        num_bottom_pairs: Number of rightmost adjacent input pairs contracted with `cap`
            when `bottom_pair_slots` is empty.
        num_top_pairs: Number of leftmost adjacent output pairs created with `cup`
            when `top_pair_slots` is empty.
        framing_factor: Optional static scalar factor (e.g. +/-1.0 classical sign).
        writhe: Integer ribbon writhe; contributes the q-dependent Kauffman-bracket
            twist factor `(-A**3)**writhe = (-q**(3/2))**writhe` when nonzero.
            Under `R_check = A*I + A^{-1}*U_TL`, note that `R_check_inv @ cup = (-A**3)*cup`
            (`writhe=+1`) and `R_check @ cup = (-A**-3)*cup` (`writhe=-1`).
        bottom_pair_slots: Optional sequence of 0-based spatial slot indices for direct
            innermost adjacent cap contractions `(slot, slot + 1)` without braiding.
            Indices refer to the tensor shape at each contraction step.
        top_pair_slots: Optional sequence of 0-based spatial slot indices where `cup`
            pairs are inserted directly into the output tensor.
    """

    num_bottom_pairs: int = 0
    num_top_pairs: int = 0
    framing_factor: float = 1.0
    writhe: int = 0
    bottom_pair_slots: Tuple[int, ...] = ()
    top_pair_slots: Tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if self.num_bottom_pairs < 0 or self.num_top_pairs < 0:
            raise ValueError(
                f"num_bottom_pairs ({self.num_bottom_pairs}) and "
                f"num_top_pairs ({self.num_top_pairs}) must be non-negative."
            )
        if not isinstance(self.writhe, int) or isinstance(self.writhe, bool):
            raise TypeError(f"writhe must be an int, got {type(self.writhe).__name__}.")
        if self.bottom_pair_slots:
            if any(not isinstance(s, int) or isinstance(s, bool) or s < 0 for s in self.bottom_pair_slots):
                raise ValueError(f"bottom_pair_slots must contain non-negative ints, got {self.bottom_pair_slots}.")
            if self.num_bottom_pairs not in (0, len(self.bottom_pair_slots)):
                raise ValueError(
                    f"num_bottom_pairs ({self.num_bottom_pairs}) conflicts with "
                    f"len(bottom_pair_slots) ({len(self.bottom_pair_slots)})."
                )
        if self.top_pair_slots:
            if any(not isinstance(s, int) or isinstance(s, bool) or s < 0 for s in self.top_pair_slots):
                raise ValueError(f"top_pair_slots must contain non-negative ints, got {self.top_pair_slots}.")
            if self.num_top_pairs not in (0, len(self.top_pair_slots)):
                raise ValueError(
                    f"num_top_pairs ({self.num_top_pairs}) conflicts with "
                    f"len(top_pair_slots) ({len(self.top_pair_slots)})."
                )


@dataclass(frozen=True)
class BraidedFactorization:
    """Factorization of a U_q(sl_2) morphism as `braid_out o planar o braid_in`."""

    braid_in: BraidWord
    planar: QuantumPlanarDiagram
    braid_out: BraidWord

    def __post_init__(self) -> None:
        for name, word in (("braid_in", self.braid_in), ("braid_out", self.braid_out)):
            for entry in word:
                if len(entry) != 2:
                    raise ValueError(f"{name} entries must be (slot, power) pairs, got {entry!r}.")
                slot, power = entry
                if (
                    not isinstance(slot, int)
                    or isinstance(slot, bool)
                    or slot < 0
                    or not isinstance(power, int)
                    or isinstance(power, bool)
                ):
                    raise ValueError(
                        f"{name} entries must have non-negative int slot and int power, got {entry!r}."
                    )


def _validate_scalar_param(t: torch.Tensor, name: str) -> None:
    if not isinstance(t, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(t).__name__}.")
    if t.ndim != 0:
        raise ValueError(f"{name} must be a 0-D scalar tensor, got shape {tuple(t.shape)}.")
    if not (t.is_floating_point() or t.is_complex()):
        raise TypeError(f"{name} must have a floating-point or complex dtype, got {t.dtype}.")


def build_uq_sl2_primitives(
    log_r: torch.Tensor,
    gamma: torch.Tensor,
    use_complex: Optional[bool] = None,
    *,
    validate_finite: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Differentiably construct `(q, cap, cup, R_check, R_check_inv)` from `(log_r, gamma)`.

    Sets `q = exp(log_r + i * gamma)` and `A = q^(1/2) = exp(0.5 * (log_r + i * gamma))`.
    Pass `use_complex` explicitly in hot paths (e.g. `q_mode != "real"`) to avoid
    host-device syncs on GPU and TPU/XLA. Set `validate_finite=True` during debugging
    to check for NaN/Inf inputs (incurs a host-device sync).
    """
    _validate_scalar_param(log_r, "log_r")
    _validate_scalar_param(gamma, "gamma")
    if log_r.device != gamma.device:
        raise ValueError(
            f"log_r ({log_r.device}) and gamma ({gamma.device}) must be on the same device."
        )
    if validate_finite and not (bool(torch.isfinite(log_r).item()) and bool(torch.isfinite(gamma).item())):
        raise ValueError("log_r and gamma must be finite.")

    inputs_complex = log_r.is_complex() or gamma.is_complex()
    if use_complex is None:
        use_complex = (
            inputs_complex
            or gamma.requires_grad
            or bool((gamma != 0).any().item())
        )
    elif not use_complex and inputs_complex:
        raise ValueError("use_complex=False is incompatible with complex log_r or gamma.")

    if use_complex:
        if inputs_complex:
            z = log_r + 1j * gamma
        else:
            real_dtype = torch.promote_types(log_r.dtype, gamma.dtype)
            z = torch.complex(log_r.to(real_dtype), gamma.to(real_dtype))
    else:
        z = log_r

    A = torch.exp(0.5 * z)
    A_inv = torch.exp(-0.5 * z)
    q = torch.exp(z)
    zero = torch.zeros_like(A)

    # Bilinear U_q(sl_2)-invariant cap and cup satisfying:
    #   cap o cup = -(q + q^{-1}) = -[2]_q
    #   (cap (x) I)(I (x) cup) = I_2,  (I (x) cap)(cup (x) I) = I_2
    cap = torch.stack([torch.stack([zero, A]), torch.stack([-A_inv, zero])])
    cup = torch.stack([torch.stack([zero, -A]), torch.stack([A_inv, zero])])
    U = torch.einsum("ab,cd->abcd", cup, cap)
    I4 = torch.eye(4, device=A.device, dtype=A.dtype).reshape(2, 2, 2, 2)

    R_check = A * I4 + A_inv * U
    R_check_inv = A_inv * I4 + A * U
    return q, cap, cup, R_check, R_check_inv


def build_uq_sl2_coproducts(
    q: torch.Tensor,
    order: int = 2,
    *,
    validate_finite: bool = False,
) -> Dict[str, torch.Tensor]:
    """Construct U_q(sl_2) Hopf algebra coproducts `Delta^(order)(E), (F), (K)` on V^{\\otimes order}."""
    _validate_scalar_param(q, "q")
    if not isinstance(order, int) or isinstance(order, bool) or order < 1:
        raise ValueError(f"order must be an integer >= 1, got {order!r}.")
    if validate_finite:
        if not bool(torch.isfinite(q).item()):
            raise ValueError("q must be finite.")
        if bool((q == 0).item()):
            raise ValueError("q must be nonzero (U_q(sl_2) requires invertible q in C^x).")

    one = torch.ones_like(q)
    zero = torch.zeros_like(q)
    q_inv = one / q

    I = torch.eye(2, device=q.device, dtype=q.dtype)
    K = torch.stack([torch.stack([q, zero]), torch.stack([zero, q_inv])])
    K_inv = torch.stack([torch.stack([q_inv, zero]), torch.stack([zero, q])])
    E = torch.stack([torch.stack([zero, one]), torch.stack([zero, zero])])
    F = torch.stack([torch.stack([zero, zero]), torch.stack([one, zero])])

    if order == 1:
        return {"E": E, "F": F, "K": K}

    # Iterated coassociative coproduct:
    #   Delta(E) = E (x) K + I (x) E
    #   Delta(F) = F (x) I + K^{-1} (x) F
    #   Delta(K) = K (x) K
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
    """Apply a braid word sequentially to spatial axes of `(N, *spatial)`."""
    if x.ndim < 1:
        raise ValueError(f"x must have at least a batch axis (N, *spatial), got {tuple(x.shape)}.")
    if R.shape != (2, 2, 2, 2) or R_inv.shape != (2, 2, 2, 2):
        raise ValueError(
            f"R and R_inv must have shape (2, 2, 2, 2), got {tuple(R.shape)} and {tuple(R_inv.shape)}."
        )
    if not word:
        return x

    common_dtype = torch.promote_types(x.dtype, torch.promote_types(R.dtype, R_inv.dtype))
    h = x.to(common_dtype) if x.dtype != common_dtype else x
    R_cast = R.to(common_dtype) if R.dtype != common_dtype else R
    R_inv_cast = R_inv.to(common_dtype) if R_inv.dtype != common_dtype else R_inv

    ndim = h.ndim
    applied_any = False
    R_mat = R_cast.reshape(4, 4)
    Ri_mat = R_inv_cast.reshape(4, 4)
    op_cache: Dict[int, torch.Tensor] = {1: R_cast, -1: R_inv_cast}
    for slot, power in word:
        if power == 0:
            continue
        if ndim < 3:
            raise ValueError(
                f"x must have shape (N, *spatial) with at least 2 spatial axes for a non-trivial braid, "
                f"got {tuple(x.shape)}."
            )
        a, b = slot + 1, slot + 2
        if slot < 0 or b >= ndim:
            raise IndexError(
                f"Braid slot {slot} acts on axes ({a}, {b}), out of bounds for tensor of ndim={ndim}."
            )
        if h.shape[a] != 2 or h.shape[b] != 2:
            raise ValueError(
                f"Braid slot {slot} expects spatial dimensions (2, 2) at axes ({a}, {b}), "
                f"got ({h.shape[a]}, {h.shape[b]})."
            )
        op = op_cache.get(power)
        if op is None:
            base = R_mat if power > 0 else Ri_mat
            op = torch.matrix_power(base, abs(power)).reshape(2, 2, 2, 2)
            op_cache[power] = op
        perm = list(range(0, a)) + [ndim - 2, ndim - 1] + list(range(a, ndim - 2))
        h = torch.tensordot(h, op, dims=([a, b], [2, 3])).permute(*perm)
        applied_any = True

    return h.contiguous() if applied_any else h


def quantum_planar_mult(
    planar: QuantumPlanarDiagram,
    x: torch.Tensor,
    cap: torch.Tensor,
    cup: torch.Tensor,
    A: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Execute q-deformed planar core on `(N, *spatial)`.

    Supports both boundary contraction/creation (`num_bottom_pairs`, `num_top_pairs`)
    and direct nested planar contraction/insertion (`bottom_pair_slots`, `top_pair_slots`)
    without braided routing. If `planar.writhe != 0`, pass `A = exp(0.5 * z)` (branch-cut-free
    `q^(1/2)`) to apply the differentiable ribbon twist factor `(-A**3)**writhe`.
    """
    if x.ndim < 1:
        raise ValueError(f"x must have at least a batch axis (N, *spatial), got shape {tuple(x.shape)}.")
    if cap.shape != (2, 2) or cup.shape != (2, 2):
        raise ValueError(
            f"cap and cup must have shape (2, 2), got {tuple(cap.shape)} and {tuple(cup.shape)}."
        )
    if planar.writhe != 0:
        if A is None:
            raise ValueError(
                f"planar.writhe={planar.writhe} requires A = q^(1/2) to compute the ribbon twist (-A**3)**writhe."
            )
        _validate_scalar_param(A, "A")

    common_dtype = torch.promote_types(x.dtype, torch.promote_types(cap.dtype, cup.dtype))
    if A is not None:
        common_dtype = torch.promote_types(common_dtype, A.dtype)

    h = x.to(common_dtype) if x.dtype != common_dtype else x
    cap_cast = cap.to(common_dtype) if cap.dtype != common_dtype else cap
    cup_cast = cup.to(common_dtype) if cup.dtype != common_dtype else cup

    # Bottom cap contractions
    if planar.bottom_pair_slots:
        for slot in planar.bottom_pair_slots:
            a, b = slot + 1, slot + 2
            if b >= h.ndim:
                raise IndexError(
                    f"bottom_pair_slot {slot} acts on axes ({a}, {b}), out of bounds for ndim={h.ndim}."
                )
            if h.shape[a] != 2 or h.shape[b] != 2:
                raise ValueError(
                    f"bottom_pair_slot {slot} expects shape (2, 2) at axes ({a}, {b}), "
                    f"got ({h.shape[a]}, {h.shape[b]})."
                )
            h = torch.tensordot(h, cap_cast, dims=([a, b], [0, 1]))
    else:
        required_spatial = 2 * planar.num_bottom_pairs
        if h.ndim - 1 < required_spatial:
            raise ValueError(
                f"num_bottom_pairs={planar.num_bottom_pairs} requires at least {required_spatial} "
                f"spatial axes, but x has only {h.ndim - 1}."
            )
        cap_vec = cap_cast.reshape(4)
        for _ in range(planar.num_bottom_pairs):
            if h.shape[-2] != 2 or h.shape[-1] != 2:
                raise ValueError(
                    f"Bottom cap contraction expects trailing spatial dims (2, 2), got {tuple(h.shape[-2:])}."
                )
            h = torch.matmul(h.reshape(*h.shape[:-2], 4), cap_vec)

    # Top cup insertions
    if planar.top_pair_slots:
        for slot in planar.top_pair_slots:
            max_slot = h.ndim - 1
            if slot > max_slot:
                raise IndexError(
                    f"top_pair_slot {slot} out of bounds for current spatial rank {max_slot}."
                )
            # Outer product appends (2, 2) at the end, then move into (slot + 1, slot + 2)
            h = h.unsqueeze(-1).unsqueeze(-1) * cup_cast
            ndim = h.ndim
            perm = list(range(0, slot + 1)) + [ndim - 2, ndim - 1] + list(range(slot + 1, ndim - 2))
            h = h.permute(*perm)
    else:
        for _ in range(planar.num_top_pairs):
            h = torch.einsum("ij,n...->nij...", cup_cast, h)

    # Differentiable ribbon twist (-A^3)^writhe
    if planar.writhe != 0:
        assert A is not None
        A_cast = A.to(common_dtype) if A.dtype != common_dtype else A
        twist = (-A_cast.pow(3)).pow(planar.writhe) if planar.writhe > 0 else (-A_cast.pow(-3)).pow(-planar.writhe)
        h = h * twist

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
    A: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Run `braid_in -> quantum_planar_mult -> braid_out` on `(B, C, *spatial)`."""
    if x.ndim < 2:
        raise ValueError(
            f"x must have shape (B, C, *spatial) with ndim >= 2, got shape {tuple(x.shape)}."
        )
    B, C = x.shape[:2]
    h = x.reshape(B * C, *x.shape[2:])
    h = apply_braid(h, fac.braid_in, R, R_inv)
    h = quantum_planar_mult(fac.planar, h, cap, cup, A=A)
    h = apply_braid(h, fac.braid_out, R, R_inv)
    return h.reshape(B, C, *h.shape[1:])
