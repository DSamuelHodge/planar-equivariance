"""Physical projections and realizability guardrails for Reynolds stress anisotropy."""

from __future__ import annotations

from functools import lru_cache
from typing import Dict, Optional

import torch


@lru_cache(maxsize=16)
def _eye3_cached(device_type: str, device_index: Optional[int], dtype: torch.dtype) -> torch.Tensor:
    dev = torch.device(device_type, device_index) if device_index is not None else torch.device(device_type)
    return torch.eye(3, device=dev, dtype=dtype)


def project_symmetric_traceless(t: torch.Tensor) -> torch.Tensor:
    """O(3)-equivariant projection onto symmetric, traceless 3x3 tensors."""
    sym = 0.5 * (t + t.transpose(-2, -1))
    tr = sym.diagonal(dim1=-2, dim2=-1).sum(dim=-1) * (1.0 / 3.0)
    eye = _eye3_cached(t.device.type, t.device.index, t.dtype)
    return sym - tr.unsqueeze(-1).unsqueeze(-1) * eye


def project_realizable(
    b: torch.Tensor,
    mode: str = "soft_clip",
    eps: float = 1e-6,
) -> torch.Tensor:
    """Project symmetric traceless 3x3 anisotropy tensor `b` into the Lumley triangle.

    Physical Reynolds stress anisotropy `b_ij = <u_i u_j> / (2k) - delta_ij / 3`
    must be symmetric, traceless, and satisfy the eigenvalue bounds:
        -1/3 <= lambda_1 <= lambda_2 <= lambda_3 <= 2/3,   sum(lambda_i) == 0.

    Since eigendecomposition commutes with orthogonal similarity `R b R^T`, any
    symmetric permutation-equivariant mapping of the eigenvalues preserves exact
    O(3) frame indifference!

    Args:
        b:    Input tensor of shape `(..., 3, 3)`.
        mode: `'clip'` (hard clamp + re-center onto traceless simplex, exact) or
              `'soft_clip'` (smooth differentiable scaling by max violation factor
              so gradients remain well-behaved).
        eps:  Numerical margin inside the boundary (`1/3 - eps`).
    """
    b_sym = project_symmetric_traceless(b)
    if mode == "soft_clip":
        # Smooth, O(3)-equivariant radial scaling inside the Lumley triangle:
        # Since eigenvalues satisfy sum=0, every eigenvalue lies in [-1/3, 2/3]
        # iff max_i (-3*lambda_i) <= 1 and max_i (1.5*lambda_i) <= 1.
        evals = torch.linalg.eigvalsh(b_sym)  # (..., 3), differentiable & O(3)-invariant
        limit = 1.0 - eps
        v_low = (-3.0 * evals).amax(dim=-1)   # <= 1 iff lambda_min >= -1/3
        v_high = (1.5 * evals).amax(dim=-1)   # <= 1 iff lambda_max <= 2/3
        violation = torch.maximum(v_low, v_high).clamp(min=1.0)
        scale = (limit / violation).clamp(max=1.0)
        return b_sym * scale.unsqueeze(-1).unsqueeze(-1)

    if mode == "clip":
        # Exact Euclidean projection onto {lambda in [lo, hi]^3, sum(lambda) = 0}
        # via vectorized bisection on the Lagrange multiplier nu:
        #   lambda(nu) = clamp(evals - nu, lo, hi)
        evals, evecs = torch.linalg.eigh(b_sym)
        lo = -1.0 / 3.0 + eps
        hi = 2.0 / 3.0 - eps
        nu_lo = evals.amin(dim=-1, keepdim=True) - hi
        nu_hi = evals.amax(dim=-1, keepdim=True) - lo
        n_iters = 50 if evals.dtype == torch.float64 else 30
        for _ in range(n_iters):
            nu_mid = 0.5 * (nu_lo + nu_hi)
            s = evals.sub(nu_mid).clamp(min=lo, max=hi).sum(dim=-1, keepdim=True)
            nu_lo = torch.where(s > 0, nu_mid, nu_lo)
            nu_hi = torch.where(s > 0, nu_hi, nu_mid)
        lam = (evals - 0.5 * (nu_lo + nu_hi)).clamp(min=lo, max=hi)
        return (evecs * lam.unsqueeze(-2)) @ evecs.transpose(-2, -1)

    raise ValueError(f"Unknown realizability mode {mode!r}. Expected 'soft_clip' or 'clip'.")


@torch.no_grad()
def realizability_metrics(b: torch.Tensor, tol: float = 1e-6) -> Dict[str, float]:
    """Compute symmetry, traceless, and Lumley realizability violation diagnostics."""
    sym_err = (b - b.transpose(-2, -1)).abs().max().item()
    tr_err = b.diagonal(dim1=-2, dim2=-1).sum(dim=-1).abs().max().item()
    evals = torch.linalg.eigvalsh(0.5 * (b + b.transpose(-2, -1)))
    lam_min = evals[..., 0].min().item()
    lam_max = evals[..., -1].max().item()
    violated = ((evals[..., 0] < -1.0 / 3.0 - tol) | (evals[..., -1] > 2.0 / 3.0 + tol)).float().mean().item()
    return {
        "symmetry_max_err": sym_err,
        "trace_max_err": tr_err,
        "lambda_min": lam_min,
        "lambda_max": lam_max,
        "realizability_violation_rate": violated,
    }
