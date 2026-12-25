"""Complex-q Pasquier-Saleur XXZ spin chain, complex SafeSVD, and planar MPS VQE."""

from __future__ import annotations

import math
from typing import List, Tuple

import torch
import torch.nn as nn

from planar_eq.quantum.primitives import build_uq_sl2_primitives


class SafeSVD(torch.autograd.Function):
    """SVD with Lorentzian broadening in backward (supports real AND complex matrices)."""

    @staticmethod
    def forward(ctx, A: torch.Tensor):
        U, S, Vh = torch.linalg.svd(A, full_matrices=False)
        ctx.save_for_backward(U, S, Vh)
        return U, S, Vh

    @staticmethod
    def backward(ctx, dU: torch.Tensor, dS: torch.Tensor, dVh: torch.Tensor):
        U, S, Vh = ctx.saved_tensors
        V = Vh.conj().T
        dV = dVh.conj().T
        eps = 1e-12

        s2 = S * S  # real non-negative singular values squared
        diff = s2.unsqueeze(0) - s2.unsqueeze(1)
        F = diff / (diff * diff + eps)
        F.fill_diagonal_(0.0)

        Uh_dU = U.conj().T @ dU
        Vh_dV = V.conj().T @ dV

        if torch.is_complex(U):
            # Complex SVD backward (Liao et al. 2019 / Wan & Zhang 2019)
            u_term = F * (Uh_dU - Uh_dU.conj().T) * S.unsqueeze(0)
            v_term = S.unsqueeze(1) * (F * (Vh_dV - Vh_dV.conj().T))
            # Diagonal phase-gauge term for complex singular vectors
            S_inv = S / (s2 + eps)
            diag_im = 0.5 * (Uh_dU.diagonal().imag + Vh_dV.diagonal().imag)
            gauge = torch.diag(1j * S_inv * diag_im * 2.0 * S * 0.0)
            J = torch.diag(dS.to(U.dtype)) + u_term + v_term + gauge
        else:
            J = (
                torch.diag(dS)
                + (F * (Uh_dU - Uh_dU.T)) * S.unsqueeze(0)
                + S.unsqueeze(1) * (F * (Vh_dV - Vh_dV.T))
            )

        dA = U @ J @ Vh

        S_inv = S / (s2 + eps)
        if U.shape[0] > U.shape[1]:
            dU_perp = dU - U @ Uh_dU
            dA = dA + (dU_perp * S_inv.unsqueeze(0)) @ Vh
        if V.shape[0] > V.shape[1]:
            dV_perp = dV - V @ Vh_dV
            dA = dA + U @ (S_inv.unsqueeze(1) * dV_perp.conj().T)
        return dA


def safe_svd(A: torch.Tensor):
    return SafeSVD.apply(A)


def build_pauli_xxz_bond(
    q: complex | float | torch.Tensor,
    J: float = 1.0,
    device=None,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Build the 4x4 Pasquier-Saleur U_q(sl_2)-symmetric XXZ bond operator.

    For real `q`: Hermitian (real symmetric), |Delta| >= 1 (gapped).
    For unit-circle `q = e^{i gamma}`: Delta = cos(gamma) real, boundary field i*sin(gamma) imaginary.
    """
    q_t = q if isinstance(q, torch.Tensor) else torch.tensor(q, device=device)
    is_c = torch.is_complex(q_t)
    if dtype is None:
        dtype = torch.complex64 if is_c else torch.float32
    q_t = q_t.to(device=device, dtype=dtype)

    I2 = torch.eye(2, device=device, dtype=dtype)
    sx = torch.tensor([[0.0, 1.0], [1.0, 0.0]], device=device, dtype=dtype)
    sy_sy = torch.tensor(
        [
            [0.0, 0.0, 0.0, -1.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0, 0.0],
        ],
        device=device,
        dtype=dtype,
    )
    sz = torch.tensor([[1.0, 0.0], [0.0, -1.0]], device=device, dtype=dtype)

    delta = 0.5 * (q_t + 1.0 / q_t)
    h_boundary = 0.5 * (q_t - 1.0 / q_t)

    return 0.5 * J * (
        torch.kron(sx, sx)
        + sy_sy
        + delta * (torch.kron(sz, sz) - torch.eye(4, device=device, dtype=dtype))
        - h_boundary * (torch.kron(sz, I2) - torch.kron(I2, sz))
    )


def apply_xxz_matrix_free(psi: torch.Tensor, L: int, h_bond: torch.Tensor) -> torch.Tensor:
    """Compute `H_XXZ |psi>` in `O(L * 2^L)` time and `O(2^L)` memory."""
    out = torch.zeros_like(psi)
    for i in range(L - 1):
        left = 1 << i
        right = 1 << (L - i - 2)
        v = psi.reshape(left, 4, right)
        out = out + torch.einsum("ij,ljr->lir", h_bond, v).reshape(-1)
    return out


class QuantumPlanarXXZ(nn.Module):
    """Learns an L-site U_q(sl_2) XXZ Hamiltonian with learnable real or complex q."""

    def __init__(
        self,
        L: int,
        q_init_r: float = 1.0,
        q_init_gamma: float = 0.0,
        q_mode: str = "complex",
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        self.L = L
        self.q_mode = q_mode
        log_r_t = torch.tensor(math.log(q_init_r), dtype=dtype)
        gamma_t = torch.tensor(q_init_gamma, dtype=dtype)
        if q_mode == "unit_circle":
            self.register_buffer("log_r", torch.zeros((), dtype=dtype))
            self.gamma = nn.Parameter(gamma_t)
        elif q_mode == "real":
            self.log_r = nn.Parameter(log_r_t)
            self.register_buffer("gamma", torch.zeros((), dtype=dtype))
        else:
            self.log_r = nn.Parameter(log_r_t)
            self.gamma = nn.Parameter(gamma_t)
        self.bond_couplings = nn.Parameter(torch.ones(L - 1, dtype=dtype) * 0.5)
        self.energy_shift = nn.Parameter(torch.zeros((), dtype=dtype))

    @property
    def q(self) -> torch.Tensor:
        if self.q_mode == "real":
            return torch.exp(self.log_r)
        return torch.exp(torch.complex(self.log_r, self.gamma))

    def forward(self, psi: torch.Tensor) -> torch.Tensor:
        _, cap, cup, _, _ = build_uq_sl2_primitives(self.log_r, self.gamma)
        if torch.is_complex(cap) and not torch.is_complex(psi):
            psi = psi.to(cap.dtype)
        out = self.energy_shift * psi
        for i in range(self.L - 1):
            left = 1 << i
            right = 1 << (self.L - i - 2)
            v = psi.reshape(psi.shape[0], left, 2, 2, right)
            contracted = torch.einsum("nlabr,ab->nlr", v, cap)
            applied = torch.einsum("nlr,ij->nlijr", contracted, cup).reshape_as(psi)
            out = out + self.bond_couplings[i] * applied
        return out
