"""Physical projections and realizability guardrails for Reynolds stress anisotropy."""

from __future__ import annotations

import math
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


def _sym3x3_traceless_minmax_eig(b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Closed-form depressed-cubic `(lambda_min, lambda_max)` for symmetric traceless 3x3 tensors.

    Avoids cuSOLVER's ~1 GB workspace allocation for batched 3x3 `torch.linalg.eigvalsh` on CUDA.
    Uses exact `clamp(-1, 1)` in forward (`~1e-15` accuracy) and an interior clamp in backward
    so gradients remain finite even at zero or uniaxial degenerate stress states.
    """
    is64 = b.dtype == torch.float64
    eps_p = 1e-24 if is64 else 1e-12
    eps_r = 1e-12 if is64 else 1e-6

    b00, b11, b22 = b[..., 0, 0], b[..., 1, 1], b[..., 2, 2]
    b01, b02, b12 = b[..., 0, 1], b[..., 0, 2], b[..., 1, 2]
    p2 = b00 * b00 + b11 * b11 + b22 * b22 + 2.0 * (b01 * b01 + b02 * b02 + b12 * b12)
    p = torch.sqrt((p2 * (1.0 / 6.0)).clamp(min=eps_p))
    det_b = (
        b00 * b11 * b22
        + 2.0 * b01 * b02 * b12
        - b00 * b12 * b12
        - b11 * b02 * b02
        - b22 * b01 * b01
    )
    r_raw = 0.5 * det_b / (p * p * p)
    r_fwd = r_raw.clamp(-1.0, 1.0)
    if torch.is_grad_enabled() and b.requires_grad:
        r_bwd = r_raw.clamp(-1.0 + eps_r, 1.0 - eps_r)
        r = r_fwd.detach() + (r_bwd - r_bwd.detach())
    else:
        r = r_fwd
    phi = torch.acos(r) * (1.0 / 3.0)
    lam_max = 2.0 * p * torch.cos(phi)
    lam_min = 2.0 * p * torch.cos(phi + (2.0 * math.pi / 3.0))
    return lam_min, lam_max


from planar_eq.domains.cfd.cuda_lumley import cuda_project_realizable


def _project_simplex3_zero_sum_torch(lam: torch.Tensor, lo: float, hi: float) -> torch.Tensor:
    """Exact closed-form Euclidean projection of `(..., 3)` eigenvalues onto `{[lo, hi]^3, sum=0}`."""
    s_lam, idx = torch.sort(lam, dim=-1)
    l0, l1, l2 = s_lam[..., 0], s_lam[..., 1], s_lam[..., 2]
    lo_t = torch.full_like(l0, lo)
    hi_t = torch.full_like(l0, hi)
    mid3_t = torch.full_like(l0, -(lo + hi))
    neg2lo_t = torch.full_like(l0, -2.0 * lo)
    neg2hi_t = torch.full_like(l0, -2.0 * hi)

    all_free = (l0 >= lo) & (l2 <= hi)
    nu1 = 0.5 * (l1 + l2 + lo)
    c1 = (l0 - nu1 <= lo) & (l1 - nu1 >= lo) & (l2 - nu1 <= hi)
    nu2 = 0.5 * (l0 + l1 + hi)
    c2 = (l2 - nu2 >= hi) & (l0 - nu2 >= lo) & (l1 - nu2 <= hi)
    c4 = (-2.0 * lo <= hi) & (l1 - (l2 + 2.0 * lo) <= lo) & (l0 - (l2 + 2.0 * lo) <= lo)
    c5 = (-2.0 * hi >= lo) & (l1 - (l0 + 2.0 * hi) >= hi) & (l2 - (l0 + 2.0 * hi) >= hi)

    o0 = torch.where(all_free, l0, torch.where(c1, lo_t, torch.where(c2, l0 - nu2, torch.where(c4, lo_t, torch.where(c5, neg2hi_t, lo_t)))))
    o1 = torch.where(all_free, l1, torch.where(c1, l1 - nu1, torch.where(c2, l1 - nu2, torch.where(c4, lo_t, torch.where(c5, hi_t, mid3_t)))))
    o2 = torch.where(all_free, l2, torch.where(c1, l2 - nu1, torch.where(c2, hi_t, torch.where(c4, neg2lo_t, torch.where(c5, hi_t, hi_t)))))
    out_sorted = torch.stack([o0, o1, o2], dim=-1)
    return torch.empty_like(out_sorted).scatter(-1, idx, out_sorted)


class _SafeLumleyClipTorch(torch.autograd.Function):
    """Exact KKT + Lorentzian-broadened SafeEigh autograd for Lumley `clip` fallback."""

    @staticmethod
    def forward(ctx, b_sym: torch.Tensor, eps: float, lorentz_eps: float):
        lo = -1.0 / 3.0 + eps
        hi = 2.0 / 3.0 - eps
        evals, evecs = torch.linalg.eigh(b_sym)
        lam_p = _project_simplex3_zero_sum_torch(evals, lo, hi)
        out = (evecs * lam_p.unsqueeze(-2)) @ evecs.transpose(-2, -1)
        ctx.save_for_backward(evals, evecs, lam_p)
        ctx.lo = lo
        ctx.hi = hi
        ctx.lorentz_eps = lorentz_eps
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        evals, evecs, lam_p = ctx.saved_tensors
        g_sym = project_symmetric_traceless(grad_out)
        M = evecs.transpose(-2, -1) @ g_sym @ evecs
        tol = 1e-10 if evals.dtype == torch.float64 else 1e-6
        fmask = ((lam_p > ctx.lo + tol) & (lam_p < ctx.hi - tol)).to(evals.dtype)
        fsum = fmask.sum(dim=-1, keepdim=True).clamp(min=1.0)
        diag_M = M.diagonal(dim1=-2, dim2=-1)
        gmean = (fmask * diag_M).sum(dim=-1, keepdim=True) / fsum
        diag_D = fmask * (diag_M - gmean)

        dl = evals.unsqueeze(-1) - evals.unsqueeze(-2)
        dlp = lam_p.unsqueeze(-1) - lam_p.unsqueeze(-2)
        Q = (dlp * dl) / (dl * dl + ctx.lorentz_eps)
        eye = _eye3_cached(evals.device.type, evals.device.index, evals.dtype)
        D = Q * M * (1.0 - eye) + torch.diag_embed(diag_D)
        grad_in = evecs @ D @ evecs.transpose(-2, -1)
        return grad_in, None, None


class _SafeLumleySoftTorch(torch.autograd.Function):
    """Exact Lorentzian-broadened SafeEigh autograd for Lumley `soft_clip` fallback."""

    @staticmethod
    def forward(ctx, b_sym: torch.Tensor, eps: float, lorentz_eps: float):
        evals, evecs = torch.linalg.eigh(b_sym)
        v_low = -3.0 * evals[..., 0]
        v_high = 1.5 * evals[..., 2]
        viol = torch.maximum(v_low, v_high).clamp(min=1.0)
        scale = ((1.0 - eps) / viol).clamp(max=1.0)
        out = b_sym * scale.unsqueeze(-1).unsqueeze(-1)
        ctx.save_for_backward(b_sym, evals, evecs, scale, v_low, v_high)
        ctx.eps = eps
        ctx.lorentz_eps = lorentz_eps
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        b_sym, evals, evecs, scale, v_low, v_high = ctx.saved_tensors
        g_sym = project_symmetric_traceless(grad_out)
        dot_gb = (g_sym * b_sym).sum(dim=(-2, -1))
        viol = torch.maximum(v_low, v_high)
        active = (viol > 1.0).to(b_sym.dtype)
        use_low = v_low >= v_high
        v_act = torch.where(use_low.unsqueeze(-1), evecs[..., :, 0], evecs[..., :, 2])
        c_lam = torch.where(use_low, torch.full_like(viol, -3.0), torch.full_like(viol, 1.5))
        coeff = -active * dot_gb * (1.0 - ctx.eps) / (viol * viol + ctx.lorentz_eps) * c_lam
        eye = _eye3_cached(b_sym.device.type, b_sym.device.index, b_sym.dtype)
        vv = v_act.unsqueeze(-1) * v_act.unsqueeze(-2) - (1.0 / 3.0) * eye
        grad_in = scale.unsqueeze(-1).unsqueeze(-1) * g_sym + coeff.unsqueeze(-1).unsqueeze(-1) * vv
        return grad_in, None, None


def project_realizable(
    b: torch.Tensor,
    mode: str = "soft_clip",
    eps: float = 1e-6,
) -> torch.Tensor:
    """Project symmetric traceless 3x3 anisotropy tensor `b` into the Lumley triangle.

    Physical Reynolds stress anisotropy `b_ij = <u_i u_j> / (2k) - delta_ij / 3`
    must be symmetric, traceless, and satisfy the eigenvalue bounds:
        -1/3 <= lambda_1 <= lambda_2 <= lambda_3 <= 2/3,   sum(lambda_i) == 0.

    On CUDA ``float32`` with ``nvcc``, dispatches to the fused register-resident cyclic
    Jacobi CUDA C++ kernel (zero cuSOLVER workspace, exact KKT + SafeEigh Lorentzian
    backward). Otherwise uses exact ``SafeEigh`` / closed-form KKT PyTorch fallbacks
    with zero ``acos`` singularities and zero bisection iterations.
    """
    if mode not in ("soft_clip", "clip"):
        raise ValueError(f"Unknown realizability mode {mode!r}. Expected 'soft_clip' or 'clip'.")

    cu_out = cuda_project_realizable(b, mode=mode, eps=eps)
    if cu_out is not None:
        return cu_out

    b_sym = project_symmetric_traceless(b)
    lorentz_eps = 1e-12
    if mode == "soft_clip":
        if torch.is_grad_enabled() and b_sym.requires_grad:
            return _SafeLumleySoftTorch.apply(b_sym, eps, lorentz_eps)
        lam_min, lam_max = _sym3x3_traceless_minmax_eig(b_sym)
        limit = 1.0 - eps
        violation = torch.maximum(-3.0 * lam_min, 1.5 * lam_max).clamp(min=1.0)
        scale = (limit / violation).clamp(max=1.0)
        return b_sym * scale.unsqueeze(-1).unsqueeze(-1)

    if torch.is_grad_enabled() and b_sym.requires_grad:
        return _SafeLumleyClipTorch.apply(b_sym, eps, lorentz_eps)
    evals, evecs = torch.linalg.eigh(b_sym)
    lam = _project_simplex3_zero_sum_torch(evals, -1.0 / 3.0 + eps, 2.0 / 3.0 - eps)
    return (evecs * lam.unsqueeze(-2)) @ evecs.transpose(-2, -1)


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
