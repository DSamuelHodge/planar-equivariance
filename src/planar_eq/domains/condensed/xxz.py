"""Complex-q Pasquier-Saleur XXZ spin chain, batched SafeSVD, and vectorized planar MPS VQE."""

from __future__ import annotations

import ctypes
import hashlib
import math
import shutil
import subprocess
import tempfile
from collections import OrderedDict
from functools import lru_cache
from pathlib import Path
from typing import List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from planar_eq.quantum.primitives import build_uq_sl2_primitives


class SafeSVD(torch.autograd.Function):
    """Batched SVD with Lorentzian broadening in backward (real AND complex, GPU/TPU safe).

    Supports both 2D `(M, N)` and batched `(*batch, M, N)` inputs without in-place ops.
    """

    @staticmethod
    def forward(ctx, A: torch.Tensor):
        U, S, Vh = torch.linalg.svd(A, full_matrices=False)
        ctx.save_for_backward(U, S, Vh)
        return U, S, Vh

    @staticmethod
    def backward(ctx, dU: torch.Tensor, dS: torch.Tensor, dVh: torch.Tensor):
        U, S, Vh = ctx.saved_tensors
        V = Vh.mH
        dV = dVh.mH
        eps = 1e-12
        K = S.shape[-1]

        s2 = S * S  # (..., K) real non-negative
        diff = s2.unsqueeze(-2) - s2.unsqueeze(-1)  # (..., K, K)
        eye = torch.eye(K, device=A_device(U), dtype=diff.dtype)
        F_mat = (diff / (diff * diff + eps)) * (1.0 - eye)

        Uh_dU = U.mH @ dU
        Vh_dV = V.mH @ dV
        S_inv = S / (s2 + eps)

        if torch.is_complex(U):
            # Complex SVD backward (Liao et al. 2019 / Wan & Zhang 2019) including diagonal phase term
            aU = Uh_dU - Uh_dU.mH
            aV = Vh_dV - Vh_dV.mH
            u_term = F_mat * aU * S.unsqueeze(-2)
            v_term = S.unsqueeze(-1) * (F_mat * aV)
            diag_phase = (
                0.25
                * (aU.diagonal(dim1=-2, dim2=-1) - aV.diagonal(dim1=-2, dim2=-1))
                * S_inv
            )
            J = torch.diag_embed(dS.to(U.dtype) + diag_phase) + u_term + v_term
        else:
            J = (
                torch.diag_embed(dS)
                + (F_mat * (Uh_dU - Uh_dU.mT)) * S.unsqueeze(-2)
                + S.unsqueeze(-1) * (F_mat * (Vh_dV - Vh_dV.mT))
            )

        dA = U @ J @ Vh

        if U.shape[-2] > U.shape[-1]:
            dU_perp = dU - U @ Uh_dU
            dA = dA + (dU_perp * S_inv.unsqueeze(-2)) @ Vh
        if V.shape[-2] > V.shape[-1]:
            dV_perp = dV - V @ Vh_dV
            dA = dA + U @ (S_inv.unsqueeze(-1) * dV_perp.mH)
        return dA


def A_device(t: torch.Tensor) -> torch.device:
    return t.device


def safe_svd(A: torch.Tensor):
    return SafeSVD.apply(A)


@lru_cache(maxsize=16)
def _pauli_xxz_mats_cached(
    device_type: str,
    device_index: Optional[int],
    dtype: torch.dtype,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    dev = torch.device(device_type, device_index) if device_index is not None else torch.device(device_type)
    I2 = torch.eye(2, device=dev, dtype=dtype)
    sx = torch.tensor([[0.0, 1.0], [1.0, 0.0]], device=dev, dtype=dtype)
    sy_sy = torch.tensor(
        [
            [0.0, 0.0, 0.0, -1.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0, 0.0],
        ],
        device=dev,
        dtype=dtype,
    )
    sz = torch.tensor([[1.0, 0.0], [0.0, -1.0]], device=dev, dtype=dtype)
    return (
        torch.kron(sx, sx) + sy_sy,
        torch.kron(sz, sz) - torch.eye(4, device=dev, dtype=dtype),
        torch.kron(sz, I2) - torch.kron(I2, sz),
        sz,
        I2,
    )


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
    dev = q_t.device

    xy_term, zz_term, zb_term, _, _ = _pauli_xxz_mats_cached(dev.type, dev.index, dtype)
    inv_q = 1.0 / q_t
    delta = 0.5 * (q_t + inv_q)
    h_boundary = 0.5 * (q_t - inv_q)

    return 0.5 * J * (xy_term + delta * zz_term - h_boundary * zb_term)


@lru_cache(maxsize=16)
def _build_sz_total_diag_cached(
    L: int,
    device_type: str,
    device_index: Optional[int],
    dtype: torch.dtype,
) -> torch.Tensor:
    dev = torch.device(device_type, device_index) if device_index is not None else torch.device(device_type)
    idx = torch.arange(1 << L, device=dev, dtype=torch.long)
    shifts = torch.arange(L, device=dev, dtype=torch.long)
    bits = (idx.unsqueeze(1) >> shifts.unsqueeze(0)) & 1  # (2^L, L) in {0, 1}
    # spin-up (bit 0) -> +1, spin-down (bit 1) -> -1
    return (1 - 2 * bits).sum(dim=1).to(dtype=dtype)


def build_sz_total_diag(L: int, device=None, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Return the exact diagonal of `sum_{i=0}^{L-1} sigma_i^z` as a length-`2^L` tensor."""
    dev = torch.device(device) if device is not None else torch.device("cpu")
    return _build_sz_total_diag_cached(L, dev.type, dev.index, dtype)


def apply_xxz_matrix_free(
    psi: torch.Tensor,
    L: int,
    h_bond: torch.Tensor,
    h_z: float | torch.Tensor = 0.0,
) -> torch.Tensor:
    """Compute `H_XXZ |psi>` in `O(L * 2^L)` time and `O(2^L)` memory.

    Supports both unbatched `(2^L,)` and batched `(*batch, 2^L)` statevectors.
    Optionally adds a longitudinal symmetry-breaking field `h_z * sum_i sigma_i^z`.
    """
    squeeze = psi.ndim == 1
    x = psi.unsqueeze(0) if squeeze else psi.reshape(-1, 1 << L)
    B = x.shape[0]
    out = torch.zeros_like(x)
    for i in range(L - 1):
        left = 1 << i
        right = 1 << (L - i - 2)
        v = x.reshape(B, left, 4, right)
        out = out + torch.matmul(h_bond, v).reshape(B, 1 << L)
    if isinstance(h_z, torch.Tensor) or h_z != 0.0:
        sz_diag = build_sz_total_diag(L, device=x.device, dtype=x.real.dtype if torch.is_complex(x) else x.dtype)
        out = out + (h_z * sz_diag).unsqueeze(0) * x
    return out.squeeze(0) if squeeze else out.reshape(psi.shape)


class QuantumPlanarXXZ(nn.Module):
    """Learns an L-site U_q(sl_2) XXZ Hamiltonian with learnable real or complex q.

    Optionally supports:
      - `uniform_J=True`: single shared scalar coupling `J` across all bonds.
      - `learn_hz=True`: additional learnable longitudinal field `h_z * sum_i sigma_i^z`
        for joint discovery of `(q, J, h_z)` under symmetry-breaking perturbations.
    """

    def __init__(
        self,
        L: int,
        q_init_r: float = 1.0,
        q_init_gamma: float = 0.0,
        q_mode: str = "complex",
        uniform_J: bool = False,
        learn_hz: bool = False,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        self.L = L
        self.q_mode = q_mode
        self.uniform_J = uniform_J
        self.learn_hz = learn_hz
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

        if uniform_J:
            self.bond_couplings = nn.Parameter(torch.tensor(0.5, dtype=dtype))
        else:
            self.bond_couplings = nn.Parameter(torch.ones(L - 1, dtype=dtype) * 0.5)
        self.energy_shift = nn.Parameter(torch.zeros((), dtype=dtype))

        if learn_hz:
            self.h_z = nn.Parameter(torch.zeros((), dtype=dtype))
            self.register_buffer("_sz_diag", build_sz_total_diag(L, dtype=dtype))
        else:
            self.register_buffer("h_z", torch.zeros((), dtype=dtype))
            self.register_buffer("_sz_diag", torch.empty(0, dtype=dtype))

    @property
    def q(self) -> torch.Tensor:
        if self.q_mode == "real":
            return torch.exp(self.log_r)
        return torch.exp(torch.complex(self.log_r, self.gamma))

    def forward(self, psi: torch.Tensor) -> torch.Tensor:
        _, cap, cup, _, _ = build_uq_sl2_primitives(
            self.log_r, self.gamma, use_complex=(self.q_mode != "real")
        )
        if torch.is_complex(cap) and not torch.is_complex(psi):
            psi = psi.to(cap.dtype)
        elif torch.is_complex(psi) and not torch.is_complex(cap):
            cap = cap.to(psi.dtype)
            cup = cup.to(psi.dtype)
        out = self.energy_shift * psi
        if self.learn_hz:
            out = out + (self.h_z * self._sz_diag).unsqueeze(0) * psi
        for i in range(self.L - 1):
            left = 1 << i
            right = 1 << (self.L - i - 2)
            v = psi.reshape(psi.shape[0], left, 2, 2, right)
            contracted = torch.einsum("nlabr,ab->nlr", v, cap)
            applied = torch.einsum("nlr,ij->nlijr", contracted, cup).reshape_as(psi)
            c_i = self.bond_couplings if self.uniform_J else self.bond_couplings[i]
            out = out + c_i * applied
        return out


def _parallel_scan_left(mats: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Kogge-Stone parallel inclusive left matrix product in `O(log2 L)` batched `bmm` steps.

    Given `mats: (L, D, D)`, returns `(P, log_s)` where:
      `P[k] * exp(log_s[k]) = mats[0] @ mats[1] @ ... @ mats[k]` for `k = 0..L-1`.
    Log-scaling prevents underflow/overflow at arbitrary chain length `L`.
    """
    L = mats.shape[0]
    s0 = mats.abs().amax(dim=(-2, -1)).clamp(min=1e-12)
    P = mats / s0[:, None, None]
    log_s = torch.log(s0)
    stride = 1
    while stride < L:
        prod = torch.bmm(P[:-stride], P[stride:])
        sc = prod.abs().amax(dim=(-2, -1)).clamp(min=1e-12)
        P = torch.cat([P[:stride], prod / sc[:, None, None]], dim=0)
        log_s = torch.cat([log_s[:stride], log_s[:-stride] + log_s[stride:] + torch.log(sc)], dim=0)
        stride <<= 1
    return P, log_s


def _parallel_scan_right(mats: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Kogge-Stone parallel inclusive right matrix product in `O(log2 L)` batched `bmm` steps.

    Given `mats: (L, D, D)`, returns `(Q, log_s)` where:
      `Q[k] * exp(log_s[k]) = mats[k] @ mats[k+1] @ ... @ mats[L-1]` for `k = 0..L-1`.
    """
    L = mats.shape[0]
    s0 = mats.abs().amax(dim=(-2, -1)).clamp(min=1e-12)
    Q = mats / s0[:, None, None]
    log_s = torch.log(s0)
    stride = 1
    while stride < L:
        prod = torch.bmm(Q[:-stride], Q[stride:])
        sc = prod.abs().amax(dim=(-2, -1)).clamp(min=1e-12)
        Q = torch.cat([prod / sc[:, None, None], Q[-stride:]], dim=0)
        log_s = torch.cat([log_s[:-stride] + log_s[stride:] + torch.log(sc), log_s[-stride:]], dim=0)
        stride <<= 1
    return Q, log_s


def _stack_cores(cores: Union[torch.Tensor, List[torch.Tensor]]) -> torch.Tensor:
    """Convert either a `(L, chi, 2, chi)` tensor or a legacy list of cores to `(L, chi, 2, chi)`."""
    if isinstance(cores, torch.Tensor):
        return cores
    chi = max(max(c.shape[0], c.shape[2]) for c in cores)
    padded = []
    for c in cores:
        dl, _, dr = c.shape
        padded.append(F.pad(c, (0, chi - dr, 0, 0, 0, chi - dl)))
    return torch.stack(padded, dim=0)


def _sequential_envs(cores: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Normalized `O(L * chi^3)` environment contractions for large `chi > 16`."""
    L, chi, _, _ = cores.shape
    device, dtype = cores.device, cores.dtype
    real_dtype = cores.real.dtype if torch.is_complex(cores) else dtype

    e0 = torch.zeros((chi, chi), device=device, dtype=dtype)
    e0[0, 0] = 1.0

    L_list = [e0]
    log_L_list = [torch.zeros((), device=device, dtype=real_dtype)]
    cur = e0
    cur_log = log_L_list[0]
    for s in range(L):
        A = cores[s]
        nxt = torch.einsum("ab,adc,bde->ce", cur, A, A.conj())
        sc = nxt.abs().amax().clamp(min=1e-12)
        cur = nxt / sc
        cur_log = cur_log + torch.log(sc)
        L_list.append(cur)
        log_L_list.append(cur_log)

    R_list: List[torch.Tensor] = [e0] * (L + 1)
    log_R_list: List[torch.Tensor] = [torch.zeros((), device=device, dtype=real_dtype)] * (L + 1)
    cur_r = e0
    cur_log_r = log_R_list[L]
    for s in range(L - 1, -1, -1):
        A = cores[s]
        nxt = torch.einsum("adc,bde,ce->ab", A, A.conj(), cur_r)
        sc = nxt.abs().amax().clamp(min=1e-12)
        cur_r = nxt / sc
        cur_log_r = cur_log_r + torch.log(sc)
        R_list[s] = cur_r
        log_R_list[s] = cur_log_r

    L_env = torch.stack(L_list, dim=0)  # (L+1, chi, chi)
    log_L = torch.stack(log_L_list, dim=0)  # (L+1,)
    R_env = torch.stack(R_list, dim=0)  # (L+1, chi, chi)
    log_R = torch.stack(log_R_list, dim=0)  # (L+1,)
    norm_sq = L_env[L, 0, 0]
    log_Z = log_L[L]
    return L_env, log_L, R_env, log_R, norm_sq, log_Z


def _parallel_scan_both(mats: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused Left + Right Kogge-Stone parallel matrix scan in ONE `O(log2 M)` batched `bmm` loop.

    Halves CUDA kernel launches compared to separate left/right scans by batching
    `[T, T.flip(0).transpose(-2, -1)]` into `(2, M, D, D)`.
    """
    M, D, _ = mats.shape
    pair = torch.stack([mats, mats.flip(0).transpose(-2, -1)], dim=0)  # (2, M, D, D)
    s0 = pair.abs().amax(dim=(-2, -1)).clamp(min=1e-12)  # (2, M)
    P = pair / s0[:, :, None, None]
    log_s = torch.log(s0)  # (2, M)

    stride = 1
    while stride < M:
        cnt = M - stride
        prod = torch.bmm(
            P[:, :-stride].reshape(2 * cnt, D, D),
            P[:, stride:].reshape(2 * cnt, D, D),
        ).reshape(2, cnt, D, D)
        sc = prod.abs().amax(dim=(-2, -1)).clamp(min=1e-12)  # (2, cnt)
        P = torch.cat([P[:, :stride], prod / sc[:, :, None, None]], dim=1)
        log_s = torch.cat([log_s[:, :stride], log_s[:, :-stride] + log_s[:, stride:] + torch.log(sc)], dim=1)
        stride <<= 1

    P_left, log_left = P[0], log_s[0]
    Q_right = P[1].flip(0).transpose(-2, -1)
    log_right = log_s[1].flip(0)
    return P_left, log_left, Q_right, log_right


def _hybrid_blocked_envs(
    cores: torch.Tensor,
    block_size: int = 4,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """GPU-optimized hybrid blocked parallel environment scan with fused L+R scans.

    Partitions the chain into `M = ceil(L / B)` chunks (default `B=4` power-of-2):
      1. Builds all `M` chunk transfer matrices in parallel via binary-tree batched `bmm`
         (`log2(B) = 2` GPU kernels total for `B=4`, or `O(chi^5)` contraction for `chi > 8`).
      2. Runs ONE fused Left+Right parallel scan over only `M = L / B` chunk matrices.
      3. Sweeps exact left & right environments inside all `M` chunks in parallel (`B` steps).
    """
    L, chi, _, _ = cores.shape
    device, dtype = cores.device, cores.dtype
    real_dtype = cores.real.dtype if torch.is_complex(cores) else dtype
    B = min(max(block_size, 1), L)
    M = (L + B - 1) // B
    L_pad = M * B

    if L_pad > L:
        pad_n = L_pad - L
        id_core = torch.zeros((pad_n, chi, 2, chi), device=device, dtype=dtype)
        id_core[:, :, 0, :] = torch.eye(chi, device=device, dtype=dtype).unsqueeze(0)
        C_pad = torch.cat([cores, id_core], dim=0)
    else:
        C_pad = cores

    C_blk = C_pad.reshape(M, B, chi, 2, chi)  # (M, B, chi, 2, chi)
    D = chi * chi

    # 1. Parallel chunk transfer-matrix build across all M chunks
    is_pow2 = (B & (B - 1)) == 0
    if is_pow2 and chi <= 8:
        # Binary-tree batched bmm reduction: only log2(B) GPU kernels (2 kernels for B=4!)
        T_all = torch.einsum("mtadc,mtbde->mtabce", C_blk, C_blk.conj()).reshape(M, B, D, D)
        s0 = T_all.abs().amax(dim=(-2, -1)).clamp(min=1e-12)
        T_cur = T_all / s0[:, :, None, None]
        log_cur = torch.log(s0)  # (M, B)
        width = B
        while width > 1:
            half = width // 2
            left_t = T_cur[:, 0::2].reshape(M * half, D, D)
            right_t = T_cur[:, 1::2].reshape(M * half, D, D)
            prod = torch.bmm(left_t, right_t).reshape(M, half, D, D)
            sc = prod.abs().amax(dim=(-2, -1)).clamp(min=1e-12)
            T_cur = prod / sc[:, :, None, None]
            log_cur = log_cur[:, 0::2] + log_cur[:, 1::2] + torch.log(sc)
            width = half
        T_flat = T_cur.squeeze(1)  # (M, D, D)
        log_T = log_cur.squeeze(1)  # (M,)
    else:
        # O(chi^5) single-site contraction for larger chi or non-power-of-2 B
        T_blk = torch.eye(D, device=device, dtype=dtype).reshape(1, chi, chi, chi, chi).expand(M, -1, -1, -1, -1).clone()
        log_T = torch.zeros((M,), device=device, dtype=real_dtype)
        for t in range(B):
            A = C_blk[:, t]
            tmp = torch.einsum("mabce,mcdp->mabepd", T_blk, A)
            T_blk = torch.einsum("mabepd,medq->mabpq", tmp, A.conj())
            sc = T_blk.abs().amax(dim=(1, 2, 3, 4)).clamp(min=1e-12)
            T_blk = T_blk / sc[:, None, None, None, None]
            log_T = log_T + torch.log(sc)
        T_flat = T_blk.reshape(M, D, D)

    # 2. ONE fused Left + Right parallel scan over ONLY M chunk matrices
    P_blk, log_P_rel, Q_blk, log_Q_rel = _parallel_scan_both(T_flat)
    log_P_blk = log_P_rel + torch.cumsum(log_T, dim=0)
    log_Q_blk = log_Q_rel + torch.flip(torch.cumsum(torch.flip(log_T, dims=[0]), dim=0), dims=[0])

    # 3. Parallel O(L * chi^3) in-chunk left & right sweeps across all M chunks (only B steps)
    e0 = torch.zeros((1, chi, chi), device=device, dtype=dtype)
    e0[0, 0, 0] = 1.0
    zero_log = torch.zeros((1,), device=device, dtype=real_dtype)

    if M > 1:
        cur_L = torch.cat([e0, P_blk[:-1, 0, :].reshape(M - 1, chi, chi)], dim=0)
        cur_log_L = torch.cat([zero_log, log_P_blk[:-1]], dim=0)
        cur_R = torch.cat([Q_blk[1:, :, 0].reshape(M - 1, chi, chi), e0], dim=0)
        cur_log_R = torch.cat([log_Q_blk[1:], zero_log], dim=0)
    else:
        cur_L, cur_log_L = e0, zero_log
        cur_R, cur_log_R = e0, zero_log

    L_steps: List[torch.Tensor] = [cur_L] * (B + 1)
    log_L_steps: List[torch.Tensor] = [cur_log_L] * (B + 1)
    R_steps: List[torch.Tensor] = [cur_R] * (B + 1)
    log_R_steps: List[torch.Tensor] = [cur_log_R] * (B + 1)

    for t in range(B):
        # Forward L step at t
        A_l = C_blk[:, t]
        nxt_L = torch.einsum("mab,madc,mbde->mce", cur_L, A_l, A_l.conj())
        sc_L = nxt_L.abs().amax(dim=(-2, -1)).clamp(min=1e-12)
        cur_L = nxt_L / sc_L[:, None, None]
        cur_log_L = cur_log_L + torch.log(sc_L)
        L_steps[t + 1] = cur_L
        log_L_steps[t + 1] = cur_log_L

        # Backward R step at B - 1 - t
        tr = B - 1 - t
        A_r = C_blk[:, tr]
        nxt_R = torch.einsum("madc,mbde,mce->mab", A_r, A_r.conj(), cur_R)
        sc_R = nxt_R.abs().amax(dim=(-2, -1)).clamp(min=1e-12)
        cur_R = nxt_R / sc_R[:, None, None]
        cur_log_R = cur_log_R + torch.log(sc_R)
        R_steps[tr] = cur_R
        log_R_steps[tr] = cur_log_R

    L_sites = torch.stack(L_steps[:-1], dim=1).reshape(L_pad, chi, chi)
    log_L_sites = torch.stack(log_L_steps[:-1], dim=1).reshape(L_pad)
    L_env = torch.cat([L_sites, L_steps[-1][-1:]], dim=0)[: L + 1]
    log_L = torch.cat([log_L_sites, log_L_steps[-1][-1:]], dim=0)[: L + 1]

    R_sites = torch.stack(R_steps[:-1], dim=1).reshape(L_pad, chi, chi)
    log_R_sites = torch.stack(log_R_steps[:-1], dim=1).reshape(L_pad)
    R_env = torch.cat([R_sites, R_steps[-1][-1:]], dim=0)[: L + 1]
    log_R = torch.cat([log_R_sites, log_R_steps[-1][-1:]], dim=0)[: L + 1]

    norm_sq = L_env[L, 0, 0]
    log_Z = log_L[L]
    return L_env, log_L, R_env, log_R, norm_sq, log_Z


def _mps_self_envs(
    C: torch.Tensor,
    env_mode: str = "auto",
    block_size: int = 4,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute full normalized left/right self-environments `(L_env, log_L, R_env, log_R, norm_sq, log_Z)`."""
    L, chi, _, _ = C.shape
    device, dtype = C.device, C.dtype
    real_dtype = C.real.dtype if torch.is_complex(C) else dtype

    mode = env_mode
    if mode == "auto":
        if chi <= 8:
            mode = "kogge_stone"
        elif chi <= 16 and L >= 16:
            mode = "hybrid"
        else:
            mode = "sequential"

    if mode == "hybrid":
        return _hybrid_blocked_envs(C, block_size=block_size)
    if mode == "kogge_stone":
        D = chi * chi
        T = torch.einsum("sadc,sbde->sabce", C, C.conj()).reshape(L, D, D)
        P, log_P, Q, log_Q = _parallel_scan_both(T)
        e0 = torch.zeros((1, chi, chi), device=device, dtype=dtype)
        e0[0, 0, 0] = 1.0
        zero_log = torch.zeros((1,), device=device, dtype=real_dtype)
        L_env = torch.cat([e0, P[:, 0, :].reshape(L, chi, chi)], dim=0)
        log_L = torch.cat([zero_log, log_P], dim=0)
        R_env = torch.cat([Q[:, :, 0].reshape(L, chi, chi), e0], dim=0)
        log_R = torch.cat([log_Q, zero_log], dim=0)
        return L_env, log_L, R_env, log_R, P[L - 1, 0, 0], log_P[L - 1]
    return _sequential_envs(C)


def compute_biorthogonal_expectation(
    cores_left: Union[torch.Tensor, List[torch.Tensor]],
    cores_right: Union[torch.Tensor, List[torch.Tensor]],
    h_bond: torch.Tensor,
    env_mode: str = "auto",
    block_size: int = 4,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute biorthogonal Rayleigh quotient `<psi_L|H|psi_R> / <psi_L|psi_R>` for MPS.

    Designed for the non-Hermitian PT-symmetric unit-circle regime (`q = exp(i * gamma)`),
    where the left and right eigenstates of `H(q)` differ (`<psi_L| = <psi_R^*|` for the
    complex-symmetric Pasquier-Saleur XXZ chain, or two independent variational MPS).

    Returns `(energy, overlap_ratio)` where `overlap_ratio = |<psi_L|psi_R>|^2 / (||psi_L||^2 ||psi_R||^2)`.
    """
    is_self_ref = cores_left is cores_right
    C_L = _stack_cores(cores_left)
    C_R = C_L if is_self_ref else _stack_cores(cores_right)
    if C_L.shape != C_R.shape:
        raise ValueError(
            f"cores_left shape {tuple(C_L.shape)} must match cores_right shape {tuple(C_R.shape)}."
        )
    L, chi, _, _ = C_R.shape
    device = C_R.device
    dtype = torch.promote_types(C_L.dtype, C_R.dtype)
    dtype = torch.promote_types(dtype, h_bond.dtype)
    C_L = C_L.to(dtype=dtype, device=device)
    C_R = C_L if is_self_ref else C_R.to(dtype=dtype, device=device)
    hb = h_bond.reshape(2, 2, 2, 2).to(dtype=dtype, device=device)
    real_dtype = C_R.real.dtype if torch.is_complex(C_R) else dtype

    # Transfer matrix T_{L->R} with C_R on ket, C_L^* on bra
    def _overlap_envs(A_ket: torch.Tensor, B_bra: torch.Tensor):
        mode = env_mode
        if mode == "auto":
            mode = "kogge_stone" if chi <= 8 else "sequential"
        if mode == "kogge_stone":
            D = chi * chi
            T = torch.einsum("sadc,sbde->sabce", A_ket, B_bra.conj()).reshape(L, D, D)
            P, log_P, Q, log_Q = _parallel_scan_both(T)
            e0 = torch.zeros((1, chi, chi), device=device, dtype=dtype)
            e0[0, 0, 0] = 1.0
            zero_log = torch.zeros((1,), device=device, dtype=real_dtype)
            L_b = torch.cat([e0, P[:-2, 0, :].reshape(L - 2, chi, chi)], dim=0) if L > 2 else e0
            log_L_b = torch.cat([zero_log, log_P[:-2]], dim=0) if L > 2 else zero_log
            R_b = torch.cat([Q[2:, :, 0].reshape(L - 2, chi, chi), e0], dim=0) if L > 2 else e0
            log_R_b = torch.cat([log_Q[2:], zero_log], dim=0) if L > 2 else zero_log
            return L_b, log_L_b, R_b, log_R_b, P[L - 1, 0, 0], log_P[L - 1]
        # Normalized sequential left/right scan
        L_list: List[torch.Tensor] = []
        log_L_list: List[torch.Tensor] = []
        cur = torch.zeros((chi, chi), device=device, dtype=dtype)
        cur[0, 0] = 1.0
        log_cur = torch.zeros((), device=device, dtype=real_dtype)
        L_list.append(cur)
        log_L_list.append(log_cur)
        for s in range(L):
            nxt = torch.einsum("ab,adc,bde->ce", cur, A_ket[s], B_bra[s].conj())
            sc = nxt.abs().amax().clamp(min=1e-12)
            cur = nxt / sc
            log_cur = log_cur + torch.log(sc)
            L_list.append(cur)
            log_L_list.append(log_cur)

        R_list: List[torch.Tensor] = [torch.empty(0)] * (L + 1)
        log_R_list: List[torch.Tensor] = [torch.empty(0)] * (L + 1)
        rcur = torch.zeros((chi, chi), device=device, dtype=dtype)
        rcur[0, 0] = 1.0
        log_rcur = torch.zeros((), device=device, dtype=real_dtype)
        R_list[L] = rcur
        log_R_list[L] = log_rcur
        for s in range(L - 1, -1, -1):
            nxt = torch.einsum("adc,bde,ce->ab", A_ket[s], B_bra[s].conj(), rcur)
            sc = nxt.abs().amax().clamp(min=1e-12)
            rcur = nxt / sc
            log_rcur = log_rcur + torch.log(sc)
            R_list[s] = rcur
            log_R_list[s] = log_rcur
        L_env = torch.stack(L_list, dim=0)
        log_L = torch.stack(log_L_list, dim=0)
        R_env = torch.stack(R_list, dim=0)
        log_R = torch.stack(log_R_list, dim=0)
        return L_env[: L - 1], log_L[: L - 1], R_env[2 : L + 1], log_R[2 : L + 1], L_env[L, 0, 0], log_L[L]

    L_bonds, log_L_bonds, R_bonds, log_R_bonds, ov_raw, log_ov = _overlap_envs(C_R, C_L)
    # Guard tiny biorthogonal overlap near exceptional points
    eps = 1e-12
    ov_safe = ov_raw + torch.where(ov_raw.abs() < eps, torch.full_like(ov_raw, eps), torch.zeros_like(ov_raw))

    theta_R = torch.einsum("badc,bces->bades", C_R[:-1], C_R[1:])
    theta_L = theta_R if is_self_ref else torch.einsum("badc,bces->bades", C_L[:-1], C_L[1:])
    h_theta_R = torch.einsum("ijde,blder->blijr", hb, theta_R)

    scale = torch.exp((log_L_bonds + log_R_bonds - log_ov).clamp(min=-60.0, max=60.0))
    e_raw = torch.einsum("bac,baijr,bcijs,brs->b", L_bonds, h_theta_R, theta_L.conj(), R_bonds)
    energy = ((e_raw * scale) / ov_safe).sum()

    if is_self_ref:
        overlap_ratio = torch.ones((), device=device, dtype=real_dtype)
    else:
        # Normalized overlap ratio |<psi_L|psi_R>|^2 / (||psi_L||^2 ||psi_R||^2)
        _, _, _, _, norm_R, log_ZR = _overlap_envs(C_R, C_R)
        _, _, _, _, norm_L, log_ZL = _overlap_envs(C_L, C_L)
        log_ratio = (2.0 * log_ov - log_ZR - log_ZL).clamp(min=-80.0, max=80.0)
        ov_mag = ov_raw.abs().pow(2) / (norm_R.real * norm_L.real).clamp(min=1e-24)
        overlap_ratio = (ov_mag * torch.exp(log_ratio)).clamp(min=0.0, max=1.0)
    return energy, overlap_ratio


def compute_eigenvalue_residual(
    psi: torch.Tensor,
    q: torch.Tensor | complex | float,
    energy: torch.Tensor | complex | float | None = None,
    J: float | torch.Tensor = 1.0,
    h_z: float | torch.Tensor = 0.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact statevector eigenvalue-variance residual `||(H(q) - E)|psi>||^2 / ||psi||^2`.

    Suitable for both Hermitian (real `q`) and non-Hermitian PT-symmetric (unit-circle/complex `q`)
    XXZ Hamiltonians. When `energy is None`, uses the optimal Rayleigh quotient
    `E = <psi|H(q)|psi> / <psi|psi>`, which eliminates `E` analytically for Hamiltonian learning
    and non-Hermitian eigenstate VQE.

    Returns `(residual, energy)`.
    """
    if psi.ndim != 1:
        raise ValueError(f"Expected 1D statevector psi of shape (2^L,), got {tuple(psi.shape)}.")
    dim = psi.shape[0]
    L = int(round(math.log2(dim)))
    if (1 << L) != dim:
        raise ValueError(f"Statevector length {dim} must be a power of 2.")

    q_t = q if isinstance(q, torch.Tensor) else torch.tensor(q, device=psi.device)
    dtype = torch.promote_types(psi.dtype, q_t.dtype)
    psi_c = psi.to(dtype=dtype)
    h_bond = build_pauli_xxz_bond(q_t, J=J, device=psi.device, dtype=dtype)
    h_psi = apply_xxz_matrix_free(psi_c, L, h_bond, h_z=h_z)
    norm_sq = torch.vdot(psi_c, psi_c).real.clamp(min=1e-24)

    if energy is None:
        E = torch.vdot(psi_c, h_psi) / norm_sq
    else:
        E = energy if isinstance(energy, torch.Tensor) else torch.tensor(energy, device=psi.device, dtype=dtype)
        E = E.to(device=psi.device, dtype=dtype)

    res_vec = h_psi - E * psi_c
    residual = torch.vdot(res_vec, res_vec).real / norm_sq
    return residual.clamp(min=0.0), E


def build_xxz_mpo_tensors(
    q: torch.Tensor | complex | float,
    L: int,
    energy: torch.Tensor | complex | float = 0.0,
    J: float | torch.Tensor = 1.0,
    h_z: float | torch.Tensor = 0.0,
    device=None,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Build exact bond-dimension-5 MPO tensor `(L, 5, 2, 2, 5)` for `H_XXZ(q) - energy * I`.

    Virtual indices: `0 = start`, `1 = sigma^x`, `2 = sigma^y`, `3 = sigma^z`, `4 = end`.
    The boundary field `-(J/2) h_b (sigma_1^z - sigma_L^z)` is encoded strictly at sites 0 and L-1,
    matching `apply_xxz_matrix_free(..., build_pauli_xxz_bond(q, J), h_z=h_z)` to machine precision.
    """
    q_t = q if isinstance(q, torch.Tensor) else torch.tensor(q, device=device)
    if dtype is None:
        dtype = torch.complex128 if q_t.dtype == torch.complex128 else (
            torch.complex64 if q_t.is_complex() else q_t.dtype
        )
    if device is None:
        device = q_t.device
    q_t = q_t.to(device=device, dtype=dtype)
    J_t = (J if isinstance(J, torch.Tensor) else torch.tensor(J, device=device)).to(device=device, dtype=dtype)
    hz_t = (h_z if isinstance(h_z, torch.Tensor) else torch.tensor(h_z, device=device)).to(device=device, dtype=dtype)
    E_t = (energy if isinstance(energy, torch.Tensor) else torch.tensor(energy, device=device)).to(device=device, dtype=dtype)

    delta = 0.5 * (q_t + 1.0 / q_t)
    h_b = 0.5 * (q_t - 1.0 / q_t)
    cx = 0.5 * J_t
    cy = 0.5 * J_t
    cz = 0.5 * J_t * delta
    alpha = -0.5 * J_t * delta
    beta = -0.5 * J_t * h_b

    I2 = torch.eye(2, device=device, dtype=dtype)
    sx = torch.tensor([[0.0, 1.0], [1.0, 0.0]], device=device, dtype=dtype)
    if dtype.is_complex:
        sy = torch.tensor([[0.0, -1.0j], [1.0j, 0.0]], device=device, dtype=dtype)
    else:
        # Fallback for real q: (c_y * sy) x sy is real; use -i*sy factor absorbed below
        sy = torch.tensor([[0.0, -1.0], [1.0, 0.0]], device=device, dtype=dtype)
    sz = torch.tensor([[1.0, 0.0], [0.0, -1.0]], device=device, dtype=dtype)

    # For real dtype, (i*sy) x (i*sy) = - (sy x sy), so flip left factor sign for real-only MPO
    sy_left = cy * sy if dtype.is_complex else -cy * sy

    zero2 = torch.zeros((2, 2), device=device, dtype=dtype)
    W_base = torch.stack(
        [
            torch.stack([I2, cx * sx, sy_left, cz * sz, zero2], dim=0),
            torch.stack([zero2, zero2, zero2, zero2, sx], dim=0),
            torch.stack([zero2, zero2, zero2, zero2, sy], dim=0),
            torch.stack([zero2, zero2, zero2, zero2, sz], dim=0),
            torch.stack([zero2, zero2, zero2, zero2, I2], dim=0),
        ],
        dim=0,
    )  # (5, 5, 2, 2) -> permute to (5, 2, 2, 5): (w_in, s_out, s_in, w_out)
    W_base = W_base.permute(0, 2, 3, 1)

    scalar_site = ((L - 1) * alpha - E_t) / float(L)
    b_sites = hz_t.expand(L)
    if L == 1:
        b_all = b_sites
    elif L == 2:
        b_all = b_sites + torch.stack([beta, -beta])
    else:
        b_all = b_sites + torch.cat(
            [beta.unsqueeze(0), torch.zeros(L - 2, device=device, dtype=dtype), (-beta).unsqueeze(0)]
        )
    corners = scalar_site * I2.unsqueeze(0) + b_all.view(L, 1, 1) * sz.unsqueeze(0)  # (L, 2, 2)
    W_all = W_base.unsqueeze(0).expand(L, -1, -1, -1, -1)
    top_row = torch.cat([W_all[:, 0:1, :, :, :4], corners.view(L, 1, 2, 2, 1)], dim=-1)
    return torch.cat([top_row, W_all[:, 1:]], dim=1)


_CUDA_XXZ_MPO_SRC = r"""
#include <cuda_runtime.h>
#include <math.h>

__global__ void xxz_mpo_normsq_c64_k(
    const float2* __restrict__ C, const float2* __restrict__ W,
    float* __restrict__ res_num_out, float* __restrict__ log_G_out, int L, int chi
) {
    extern __shared__ float2 smem_c[];
    const int Dw = 5;
    int szG = chi*Dw*chi*Dw, szT = Dw*chi*Dw*2*chi;
    float2 *G = smem_c, *T = smem_c + szG, *T2 = T + szT;
    __shared__ float s_max;
    int tid = threadIdx.x;
    for (int i=tid; i<szG; i+=blockDim.x) G[i] = make_float2(0.f, 0.f);
    if (tid == 0) G[0] = make_float2(1.f, 0.f);
    float log_G = 0.f;
    __syncthreads();
    int szCs = chi*2*chi, szWs = Dw*2*2*Dw;
    for (int s=0; s<L; ++s) {
        const float2 *Cs = C + s*szCs, *Ws = W + s*szWs;
        for (int idx=tid; idx<szT; idx+=blockDim.x) {
            int rem=idx, A=rem%chi; rem/=chi; int d=rem%2; rem/=2; int w=rem%Dw; rem/=Dw; int b=rem%chi; int v=rem/chi;
            float re=0.f, im=0.f;
            for (int a=0; a<chi; ++a) {
                float2 g = G[((a*Dw+v)*chi+b)*Dw+w], c = Cs[(a*2+d)*chi+A];
                re += g.x*c.x - g.y*c.y; im += g.x*c.y + g.y*c.x;
            }
            T[idx] = make_float2(re, im);
        }
        __syncthreads();
        for (int idx=tid; idx<szT; idx+=blockDim.x) {
            int rem=idx, V=rem%Dw; rem/=Dw; int p=rem%2; rem/=2; int A=rem%chi; rem/=chi; int w=rem%Dw; int b=rem/Dw;
            float re=0.f, im=0.f;
            for (int v=0; v<Dw; ++v) for (int d=0; d<2; ++d) {
                float2 ww = Ws[((v*2+p)*2+d)*Dw+V];
                if (ww.x==0.f && ww.y==0.f) continue;
                float2 t = T[(((v*chi+b)*Dw+w)*2+d)*chi+A];
                re += t.x*ww.x - t.y*ww.y; im += t.x*ww.y + t.y*ww.x;
            }
            T2[idx] = make_float2(re, im);
        }
        __syncthreads();
        for (int idx=tid; idx<szT; idx+=blockDim.x) {
            int rem=idx, Wo=rem%Dw; rem/=Dw; int e=rem%2; rem/=2; int b=rem%chi; rem/=chi; int V=rem%Dw; int A=rem/Dw;
            float re=0.f, im=0.f;
            for (int w=0; w<Dw; ++w) for (int p=0; p<2; ++p) {
                float2 ww = Ws[((w*2+p)*2+e)*Dw+Wo];
                if (ww.x==0.f && ww.y==0.f) continue;
                float2 t = T2[(((b*Dw+w)*chi+A)*2+p)*Dw+V];
                re += t.x*ww.x + t.y*ww.y; im += t.y*ww.x - t.x*ww.y;
            }
            T[idx] = make_float2(re, im);
        }
        __syncthreads();
        float lmax = 0.f;
        for (int idx=tid; idx<szG; idx+=blockDim.x) {
            int rem=idx, Wo=rem%Dw; rem/=Dw; int Bi=rem%chi; rem/=chi; int V=rem%Dw; int A=rem/Dw;
            float re=0.f, im=0.f;
            for (int b=0; b<chi; ++b) for (int e=0; e<2; ++e) {
                float2 t = T[(((A*Dw+V)*chi+b)*2+e)*Dw+Wo], c = Cs[(b*2+e)*chi+Bi];
                re += t.x*c.x + t.y*c.y; im += t.y*c.x - t.x*c.y;
            }
            G[idx] = make_float2(re, im);
            float mag = sqrtf(re*re + im*im);
            if (mag > lmax) lmax = mag;
        }
        for (int off=16; off>0; off>>=1) lmax = fmaxf(lmax, __shfl_down_sync(0xffffffff, lmax, off));
        __shared__ float wm[8];
        int lane = tid & 31, wid = tid >> 5;
        if (lane == 0) wm[wid] = lmax;
        __syncthreads();
        if (wid == 0) {
            float m = (lane < ((blockDim.x+31)>>5)) ? wm[lane] : 0.f;
            for (int off=16; off>0; off>>=1) m = fmaxf(m, __shfl_down_sync(0xffffffff, m, off));
            if (lane == 0) s_max = fmaxf(m, 1e-12f);
        }
        __syncthreads();
        float inv_s = 1.f / s_max;
        for (int idx=tid; idx<szG; idx+=blockDim.x) { G[idx].x *= inv_s; G[idx].y *= inv_s; }
        log_G += logf(s_max);
        __syncthreads();
    }
    if (tid == 0) { res_num_out[0] = G[(Dw-1)*chi*Dw + (Dw-1)].x; log_G_out[0] = log_G; }
}

extern "C" void l_xxz_mpo_c64(const float* C, const float* W, float* rn, float* lg, int L, int chi, cudaStream_t st) {
    int sm = (chi*5*chi*5 + 2*5*chi*5*2*chi)*sizeof(float2);
    xxz_mpo_normsq_c64_k<<<1, 256, sm, st>>>(reinterpret_cast<const float2*>(C), reinterpret_cast<const float2*>(W), rn, lg, L, chi);
}
"""

_XXZ_MPO_LIB_CACHE: dict[int, Optional[ctypes.CDLL]] = {}


def _load_xxz_mpo_lib(device: torch.device) -> Optional[ctypes.CDLL]:
    if not torch.cuda.is_available() or shutil.which("nvcc") is None:
        return None
    idx = device.index if device.index is not None else torch.cuda.current_device()
    if idx in _XXZ_MPO_LIB_CACHE:
        return _XXZ_MPO_LIB_CACHE[idx]
    try:
        major, minor = torch.cuda.get_device_capability(idx)
        digest = hashlib.sha1(_CUDA_XXZ_MPO_SRC.encode("utf-8")).hexdigest()[:12]
        out_dir = Path(tempfile.gettempdir()) / "planar_eq_cuda_cache"
        out_dir.mkdir(parents=True, exist_ok=True)
        so_path = out_dir / f"xxz_mpo_sm{major}{minor}_{digest}.so"
        if not so_path.exists():
            cu_path = out_dir / f"xxz_mpo_sm{major}{minor}_{digest}.cu"
            cu_path.write_text(_CUDA_XXZ_MPO_SRC, encoding="utf-8")
            proc = subprocess.run(
                ["nvcc", "-O3", "--use_fast_math", f"-arch=sm_{major}{minor}", "-shared", "-Xcompiler", "-fPIC", str(cu_path), "-o", str(so_path)],
                capture_output=True, text=True, check=False,
            )
            if proc.returncode != 0:
                _XXZ_MPO_LIB_CACHE[idx] = None
                return None
        lib = ctypes.CDLL(str(so_path))
        vp = ctypes.c_void_p
        lib.l_xxz_mpo_c64.argtypes = [vp, vp, vp, vp, ctypes.c_int, ctypes.c_int, vp]
        _XXZ_MPO_LIB_CACHE[idx] = lib
        return lib
    except Exception:
        _XXZ_MPO_LIB_CACHE[idx] = None
        return None


def compute_mps_eigenvalue_residual(
    cores: Union[torch.Tensor, List[torch.Tensor]],
    q: torch.Tensor | complex | float,
    energy: torch.Tensor | complex | float | None = None,
    J: float | torch.Tensor = 1.0,
    h_z: float | torch.Tensor = 0.0,
    env_mode: str = "auto",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact `O(L * D_W^2 * chi^3)` MPS residual `||(H(q) - E)|psi>||^2 / ||psi||^2` for ANY `L`.

    Uses the exact bond-dimension-5 MPO for `H_XXZ(q) - E * I`, avoiding both `O(2^L)` memory
    and `O(L^2)` bond-pair blowup. Reuses a single parallel environment scan for Rayleigh
    quotient `E`, longitudinal field expectation, and `||psi||^2` normalization.
    """
    C = _stack_cores(cores)
    L, chi, _, _ = C.shape
    device = C.device
    q_t = q if isinstance(q, torch.Tensor) else torch.tensor(q, device=device)
    dtype = torch.promote_types(C.dtype, q_t.dtype)
    C = C.to(dtype=dtype)
    real_dtype = C.real.dtype if torch.is_complex(C) else dtype

    # Single normalized self-environment scan reused for E, <sigma^z>, and ||psi||^2
    L_env, log_L, R_env, log_R, norm_raw, log_N = _mps_self_envs(C, env_mode=env_mode)
    eps = 1e-12
    norm_safe = norm_raw + torch.where(
        norm_raw.abs() < eps, torch.full_like(norm_raw, eps), torch.zeros_like(norm_raw)
    )

    if energy is None:
        h_bond = build_pauli_xxz_bond(q_t, J=J, device=device, dtype=dtype)
        hb = h_bond.reshape(2, 2, 2, 2)
        L_bonds = L_env[: L - 1]
        log_L_bonds = log_L[: L - 1]
        R_bonds = R_env[2 : L + 1]
        log_R_bonds = log_R[2 : L + 1]
        theta = torch.einsum("badc,bces->bades", C[:-1], C[1:])
        h_theta = torch.einsum("ijde,blder->blijr", hb, theta)
        sc_b = torch.exp((log_L_bonds + log_R_bonds - log_N).clamp(min=-60.0, max=60.0))
        e_raw = torch.einsum("bac,baijr,bcijs,brs->b", L_bonds, h_theta, theta.conj(), R_bonds)
        E_est = ((e_raw * sc_b) / norm_safe).sum()

        if isinstance(h_z, torch.Tensor) or h_z != 0.0:
            _, _, _, sz, _ = _pauli_xxz_mats_cached(device.type, device.index, dtype)
            sc_s = torch.exp((log_L[:-1] + log_R[1:] - log_N).clamp(min=-60.0, max=60.0))
            sz_vals = torch.einsum("sab,sadc,pd,sbpf,scf->s", L_env[:-1], C, sz, C.conj(), R_env[1:])
            E_est = E_est + h_z * ((sz_vals * sc_s) / norm_safe).sum()
        E = E_est.to(dtype=dtype)
    else:
        E = (energy if isinstance(energy, torch.Tensor) else torch.tensor(energy, device=device)).to(
            device=device, dtype=dtype
        )

    W = build_xxz_mpo_tensors(q_t, L, energy=E, J=J, h_z=h_z, device=device, dtype=dtype)  # (L, 5, 2, 2, 5)
    Dw = 5

    # Fused CUDA C++ single-launch shared-memory MPO contraction (sparse block skip, chi <= 4, no_grad)
    if (
        C.is_cuda
        and dtype == torch.complex64
        and chi <= 4
        and not (torch.is_grad_enabled() and (C.requires_grad or (isinstance(q_t, torch.Tensor) and q_t.requires_grad)))
        and not (hasattr(torch, "compiler") and torch.compiler.is_compiling())
    ):
        lib = _load_xxz_mpo_lib(device)
        if lib is not None:
            rn = torch.empty(1, device=device, dtype=torch.float32)
            lg = torch.empty(1, device=device, dtype=torch.float32)
            st = ctypes.c_void_p(torch.cuda.current_stream(device).cuda_stream)
            lib.l_xxz_mpo_c64(C.contiguous().data_ptr(), W.contiguous().data_ptr(), rn.data_ptr(), lg.data_ptr(), L, chi, st)
            norm_sq = norm_raw.real.clamp(min=1e-24)
            scale = torch.exp((lg[0] - log_N).clamp(min=-80.0, max=80.0))
            return ((rn[0] / norm_sq) * scale).clamp(min=0.0), E

    # Exact MPO norm-squared contraction via BLAS matmul (avoids per-site einsum parsing)
    # State env: G[a, v, b, w] where a=ket_chi, v=ket_Dw, b=bra_chi, w=bra_Dw
    W_m = W.permute(0, 1, 3, 2, 4).reshape(L, Dw * 2, 2 * Dw).contiguous()   # (v*d, p*V)
    Wc_m = W.conj().reshape(L, Dw * 2, 2 * Dw).contiguous()                  # (w*p, e*W)
    C_m = C.reshape(L, chi, 2 * chi).contiguous()                            # (a, d*A)
    Cc_m = C.conj().reshape(L, chi * 2, chi).contiguous()                    # (b*e, B)

    G = torch.zeros((chi, Dw, chi, Dw), device=device, dtype=dtype)
    G[0, 0, 0, 0] = 1.0
    log_G = torch.zeros((), device=device, dtype=real_dtype)
    for s in range(L):
        t1 = torch.matmul(G.permute(1, 2, 3, 0).reshape(Dw * chi * Dw, chi), C_m[s]).view(Dw, chi, Dw, 2, chi)
        t2 = torch.matmul(t1.permute(1, 2, 4, 0, 3).reshape(chi * Dw * chi, Dw * 2), W_m[s]).view(chi, Dw, chi, 2, Dw)
        t3 = torch.matmul(t2.permute(2, 4, 0, 1, 3).reshape(chi * Dw * chi, Dw * 2), Wc_m[s]).view(chi, Dw, chi, 2, Dw)
        G = torch.matmul(t3.permute(0, 1, 4, 2, 3).reshape(chi * Dw * Dw, chi * 2), Cc_m[s]).view(chi, Dw, Dw, chi).permute(0, 1, 3, 2)
        sc = G.abs().amax().clamp(min=1e-12)
        G = G / sc
        log_G = log_G + torch.log(sc)

    res_num = G[0, Dw - 1, 0, Dw - 1].real
    norm_sq = norm_raw.real.clamp(min=1e-24)
    scale = torch.exp((log_G - log_N).clamp(min=-80.0, max=80.0))
    residual = ((res_num / norm_sq) * scale).clamp(min=0.0)
    return residual, E


def compute_energy_and_variance(
    cores: Union[torch.Tensor, List[torch.Tensor]],
    h_bond: torch.Tensor,
    exact_variance_max_L: int = 12,
    env_mode: str = "auto",
    block_size: int = 4,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute `<psi|H|psi>/<psi|psi>` and energy variance for an open-boundary MPS.

    Vectorized for GPU & TPU:
      - `env_mode="auto"`: uses Hybrid Blocked Parallel Scan (`O(chi^5)` chunk build + parallel
        scan over `L/B` chunks + `O(L*chi^3)` in-chunk sweep) for `chi <= 12` and `L >= 16`,
        Kogge-Stone for tiny `L < 16` & `chi <= 8`, and normalized `O(L*chi^3)` for large `chi`.
      - `env_mode` can also be pinned to `"hybrid"`, `"kogge_stone"`, or `"sequential"`.
      - Contracts ALL `L - 1` two-site bond energies and local variances in ONE batched `einsum`.
      - For `L <= exact_variance_max_L`, computes exact `<H^2> - <H>^2` via statevector contraction.
    """
    C = _stack_cores(cores)  # (L, chi, 2, chi)
    L, chi, _, _ = C.shape
    device, dtype = C.device, C.dtype
    real_dtype = C.real.dtype if torch.is_complex(C) else dtype
    hb = h_bond.reshape(2, 2, 2, 2).to(dtype=dtype, device=device)

    mode = env_mode
    if mode == "auto":
        if chi <= 8:
            mode = "kogge_stone"
        elif chi <= 16 and L >= 16:
            mode = "hybrid"
        else:
            mode = "sequential"

    if mode == "hybrid":
        L_env, log_L, R_env, log_R, norm_sq, log_Z = _hybrid_blocked_envs(C, block_size=block_size)
        L_bonds = L_env[: L - 1]
        log_L_bonds = log_L[: L - 1]
        R_bonds = R_env[2 : L + 1]
        log_R_bonds = log_R[2 : L + 1]
    elif mode == "kogge_stone":
        # Build all L transfer matrices in ONE vectorized einsum: (L, chi^2, chi^2)
        D = chi * chi
        T = torch.einsum("sadc,sbde->sabce", C, C.conj()).reshape(L, D, D)
        P, log_P, Q, log_Q = _parallel_scan_both(T)

        e0 = torch.zeros((1, chi, chi), device=device, dtype=dtype)
        e0[0, 0, 0] = 1.0
        zero_log = torch.zeros((1,), device=device, dtype=real_dtype)

        # Exclusive left environments L_env[0..L-1] (we need 0..L-2 for bonds)
        L_bonds = torch.cat([e0, P[:-2, 0, :].reshape(L - 2, chi, chi)], dim=0) if L > 2 else e0
        log_L_bonds = torch.cat([zero_log, log_P[:-2]], dim=0) if L > 2 else zero_log

        # Exclusive right environments R_env[2..L] (we need 2..L for bonds)
        R_bonds = torch.cat([Q[2:, :, 0].reshape(L - 2, chi, chi), e0], dim=0) if L > 2 else e0
        log_R_bonds = torch.cat([log_Q[2:], zero_log], dim=0) if L > 2 else zero_log

        norm_sq = P[L - 1, 0, 0]
        log_Z = log_P[L - 1]
    else:
        L_env, log_L, R_env, log_R, norm_sq, log_Z = _sequential_envs(C)
        L_bonds = L_env[: L - 1]
        log_L_bonds = log_L[: L - 1]
        R_bonds = R_env[2 : L + 1]
        log_R_bonds = log_R[2 : L + 1]

    # ALL (L - 1) two-site bond contractions in ONE batched einsum!
    theta = torch.einsum("badc,bces->bades", C[:-1], C[1:])  # (L-1, chi, 2, 2, chi)
    h_theta = torch.einsum("ijde,blder->blijr", hb, theta)  # (L-1, chi, 2, 2, chi)

    scale = torch.exp((log_L_bonds + log_R_bonds - log_Z).clamp(min=-60.0, max=60.0))
    e_raw = torch.einsum("bac,baijr,bcijs,brs->b", L_bonds, h_theta, theta.conj(), R_bonds)
    bond_energies = (e_raw * scale) / norm_sq
    energy = bond_energies.sum()

    if L <= exact_variance_max_L:
        # Exact variance via statevector contraction (small L)
        psi = C[0, 0]  # (2, chi)
        for i in range(1, L - 1):
            psi = torch.einsum("...a,adb->...db", psi, C[i])
        psi = torch.einsum("...a,ad->...d", psi, C[L - 1, :, :, 0]).reshape(-1)
        psi = psi / psi.norm()
        h_psi = apply_xxz_matrix_free(psi, L, h_bond.to(dtype=psi.dtype, device=psi.device))
        e_exact = torch.vdot(psi, h_psi)
        h2_exact = torch.vdot(h_psi, h_psi)
        var = (h2_exact - e_exact * e_exact).real.clamp(min=0.0)
        return energy.real, var

    # Vectorized local 2-site variance proxy for large L (ONE batched einsum)
    h2_raw = torch.einsum("bac,baijr,bcijs,brs->b", L_bonds, h_theta, h_theta.conj(), R_bonds)
    h2_bonds = (h2_raw * scale) / norm_sq
    var_sum = (h2_bonds - bond_energies * bond_energies).real.clamp(min=0.0).sum()
    return energy.real, var_sum


def _safe_lam_inv(lam: torch.Tensor) -> torch.Tensor:
    """Safely invert non-negative Vidal bond weights without blowing up zero-padded channels."""
    tau = 1e-10 if lam.dtype == torch.float64 else 1e-6
    return torch.where(lam > tau, 1.0 / lam.clamp(min=tau), torch.zeros_like(lam))


def _analytic_cup_svd(cup: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact charge-preserving SVD of the anti-diagonal U_q(sl_2) cup tensor.

    Avoids arbitrary unitary mixing of the degenerate `|0>` / `|1>` Schmidt vectors
    at `|q| = 1` (including `q = 1` and the entire critical unit circle).
    Returns `(U, S, Vh)` with `U @ diag(S) @ Vh == cup / ||cup||`.
    """
    c01 = cup[0, 1]
    c10 = cup[1, 0]
    a01 = c01.abs()
    a10 = c10.abs()
    nrm = torch.sqrt(a01 * a01 + a10 * a10).clamp(min=1e-12)
    s0 = a01 / nrm
    s1 = a10 / nrm
    S = torch.stack([s0, s1])
    u0 = c01 / a01.clamp(min=1e-12)
    u1 = c10 / a10.clamp(min=1e-12)
    zero = torch.zeros_like(u0)
    one = torch.ones_like(u0)
    U = torch.stack([torch.stack([u0, zero]), torch.stack([zero, u1])])
    Vh = torch.stack([torch.stack([zero, one]), torch.stack([one, zero])])
    return U, S, Vh


_SZ_SECTOR_CACHE: "OrderedDict[tuple, tuple]" = OrderedDict()
_SZ_SECTOR_CACHE_MAX = 64


def _get_sz_sector_plan(
    q_left: torch.Tensor,
    v_left: torch.Tensor,
    q_right: torch.Tensor,
    v_right: torch.Tensor,
    P: int,
    chi: int,
    device: torch.device,
):
    key = (
        P,
        chi,
        device.type,
        device.index,
        q_left.numpy().tobytes(),
        v_left.numpy().tobytes(),
        q_right.numpy().tobytes(),
        v_right.numpy().tobytes(),
    )
    cached = _SZ_SECTOR_CACHE.get(key)
    if cached is not None:
        _SZ_SECTOR_CACHE.move_to_end(key)
        return cached

    q_l_list = q_left.tolist()
    v_l_list = v_left.tolist()
    q_r_list = q_right.tolist()
    v_r_list = v_right.tolist()

    row_by_p: List[dict[int, List[int]]] = []
    col_by_p: List[dict[int, List[int]]] = []
    active_charges: set[int] = set()
    for p in range(P):
        rb: dict[int, List[int]] = {}
        cb: dict[int, List[int]] = {}
        for alpha in range(chi):
            if not v_l_list[p][alpha]:
                continue
            qa = q_l_list[p][alpha]
            rb.setdefault(qa + 1, []).append(alpha * 2)
            rb.setdefault(qa - 1, []).append(alpha * 2 + 1)
        for beta in range(chi):
            if not v_r_list[p][beta]:
                continue
            qb = q_r_list[p][beta]
            cb.setdefault(qb - 1, []).append(beta)
            cb.setdefault(qb + 1, []).append(chi + beta)
        row_by_p.append(rb)
        col_by_p.append(cb)
        active_charges.update(set(rb.keys()) & set(cb.keys()))

    charges = sorted(active_charges)
    if not charges:
        plan = (None, None, None, None, None)
    else:
        p_idx = torch.arange(P, device=device)[:, None, None]
        sector_specs = []
        valid_all_parts: List[torch.Tensor] = []
        q_all_parts: List[torch.Tensor] = []
        offset = 0
        for q_val in charges:
            rows_list = [row_by_p[p].get(q_val, []) for p in range(P)]
            cols_list = [col_by_p[p].get(q_val, []) for p in range(P)]
            r_max = max(len(r) for r in rows_list)
            c_max = max(len(c) for c in cols_list)
            k_q = min(r_max, c_max)
            if k_q == 0:
                continue

            row_idx = torch.zeros((P, r_max), dtype=torch.long)
            col_idx = torch.zeros((P, c_max), dtype=torch.long)
            row_mask = torch.zeros((P, r_max), dtype=torch.bool)
            col_mask = torch.zeros((P, c_max), dtype=torch.bool)
            k_valid = torch.zeros((P, k_q), dtype=torch.bool)

            for p in range(P):
                rp = rows_list[p]
                cp = cols_list[p]
                nr, nc = len(rp), len(cp)
                if nr > 0 and nc > 0:
                    row_idx[p, :nr] = torch.tensor(rp, dtype=torch.long)
                    col_idx[p, :nc] = torch.tensor(cp, dtype=torch.long)
                    row_mask[p, :nr] = True
                    col_mask[p, :nc] = True
                    k_valid[p, : min(nr, nc)] = True

            r_d = row_idx.to(device)
            c_d = col_idx.to(device)
            rm_d = row_mask.to(device)
            cm_d = col_mask.to(device)
            valid_all_parts.append(k_valid)
            q_all_parts.append(torch.full((P, k_q), q_val, dtype=torch.long))
            sector_specs.append((offset, k_q, r_max, c_max, r_d, c_d, rm_d, cm_d, rm_d[:, :, None] & cm_d[:, None, :]))
            offset += k_q

        if not sector_specs:
            plan = (None, None, None, None, None)
        else:
            valid_all_cpu = torch.cat(valid_all_parts, dim=1)
            q_all_cpu = torch.cat(q_all_parts, dim=1)
            valid_all_d = valid_all_cpu.to(device)
            plan = (p_idx, sector_specs, valid_all_cpu, valid_all_d, q_all_cpu)

    _SZ_SECTOR_CACHE[key] = plan
    if len(_SZ_SECTOR_CACHE) > _SZ_SECTOR_CACHE_MAX:
        _SZ_SECTOR_CACHE.popitem(last=False)
    return plan


def _sz_block_svd_batched(
    mat: torch.Tensor,
    q_left: torch.Tensor,
    v_left: torch.Tensor,
    q_right: torch.Tensor,
    v_right: torch.Tensor,
    chi: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Batched S^z charge-sector block-diagonal SafeSVD for `(P, 2*chi, 2*chi)` bond matrices.

    Conserves integer Cartan charge `2*m_z` (`|0> -> +1, |1> -> -1`) exactly across every
    bond truncation, eliminates cross-sector singular-value degeneracies in backward, and
    reduces SVD cost from `O((2*chi)^3)` to `sum_q O((2*chi_q)^3)`.
    `q_left/right` and `v_left/right` are kept on CPU so sector discovery causes zero GPU syncs;
    resolved sector index tensors are LRU-cached across steps.
    """
    P = mat.shape[0]
    device = mat.device
    dtype = mat.dtype
    real_dtype = mat.real.dtype if torch.is_complex(mat) else dtype

    p_idx, sector_specs, valid_all_cpu, valid_all_d, q_all_cpu = _get_sz_sector_plan(
        q_left, v_left, q_right, v_right, P, chi, device
    )
    if sector_specs is None:
        U_z = torch.zeros((P, 2 * chi, chi), device=device, dtype=dtype)
        S_z = torch.zeros((P, chi), device=device, dtype=real_dtype)
        Vh_z = torch.zeros((P, chi, 2 * chi), device=device, dtype=dtype)
        q_z = torch.zeros((P, chi), dtype=torch.long)
        v_z = torch.zeros((P, chi), dtype=torch.bool)
        return U_z, S_z, Vh_z, q_z, v_z

    sector_data = []
    s_all_parts: List[torch.Tensor] = []
    for off, k_q, r_max, c_max, r_d, c_d, rm_d, cm_d, mask_rc in sector_specs:
        M_q = mat[p_idx, r_d[:, :, None], c_d[:, None, :]] * mask_rc.to(dtype)
        U_q, S_q, Vh_q = safe_svd(M_q)  # (P, r_max, k_q), (P, k_q), (P, k_q, c_max)
        s_all_parts.append(S_q)
        sector_data.append((off, k_q, r_max, c_max, U_q, Vh_q, r_d, c_d, rm_d, cm_d))

    S_all = torch.cat(s_all_parts, dim=1)  # (P, K_tot)
    K_tot = S_all.shape[1]
    K_sel = min(chi, K_tot)

    score = torch.where(valid_all_d, S_all.detach(), torch.full_like(S_all.detach(), -1.0))
    top_idx_d = torch.topk(score, k=K_sel, dim=1, largest=True, sorted=True).indices  # (P, K_sel)
    top_idx_cpu = top_idx_d.cpu()

    top_valid_cpu = torch.gather(valid_all_cpu, dim=1, index=top_idx_cpu)
    top_q_cpu = torch.gather(q_all_cpu, dim=1, index=top_idx_cpu)
    top_valid_d = top_valid_cpu.to(device)
    S_sel = torch.gather(S_all, dim=1, index=top_idx_d) * top_valid_d.to(real_dtype)

    U_acc = torch.zeros((P, 2 * chi, K_sel), device=device, dtype=dtype)
    Vh_acc = torch.zeros((P, K_sel, 2 * chi), device=device, dtype=dtype)

    for off, k_q, r_max, c_max, U_q, Vh_q, r_d, c_d, rm_d, cm_d in sector_data:
        sel_mask = top_valid_cpu & (top_idx_cpu >= off) & (top_idx_cpu < off + k_q)
        if not sel_mask.any():
            continue
        local_j = (top_idx_cpu - off).clamp(0, k_q - 1).to(device)
        sel_m = sel_mask.to(device).to(dtype)

        lj_u = local_j[:, None, :].expand(P, r_max, K_sel)
        U_sel = torch.gather(U_q, dim=2, index=lj_u) * sel_m[:, None, :] * rm_d[:, :, None].to(dtype)
        U_acc = U_acc.scatter_add(1, r_d[:, :, None].expand(P, r_max, K_sel), U_sel)

        lj_v = local_j[:, :, None].expand(P, K_sel, c_max)
        Vh_sel = torch.gather(Vh_q, dim=1, index=lj_v) * sel_m[:, :, None] * cm_d[:, None, :].to(dtype)
        Vh_acc = Vh_acc.scatter_add(2, c_d[:, None, :].expand(P, K_sel, c_max), Vh_sel)

    if K_sel < chi:
        pad = chi - K_sel
        U_k = F.pad(U_acc, (0, pad))
        S_k = F.pad(S_sel, (0, pad))
        Vh_k = F.pad(Vh_acc, (0, 0, 0, pad))
        q_mid_new = F.pad(top_q_cpu, (0, pad), value=0)
        v_mid_new = F.pad(top_valid_cpu, (0, pad), value=False)
    else:
        U_k, S_k, Vh_k = U_acc, S_sel, Vh_acc
        q_mid_new, v_mid_new = top_q_cpu, top_valid_cpu

    return U_k, S_k, Vh_k, q_mid_new, v_mid_new


class MPSQuantumPlanarVQE(nn.Module):
    """Vectorized brickwork dimer-cup MPS ansatz using batched `safe_svd` for GPU & TPU.

    Stores the entire open-boundary MPS as a single static-shape tensor `(L, chi, 2, chi)`.
    Each brickwork layer applies ALL `L // 2` even bonds in ONE batched contraction + ONE
    batched `safe_svd`, then ALL `L // 2 - 1` odd bonds in ONE batched contraction + ONE
    batched `safe_svd` — zero Python loops over `L`.

    Optional Track 2 scaling modes:
      - `canonical_mode="vidal"`: Vidal Gamma-Lambda (Simple Update) form storing bond
        singular values `lam: (L+1, chi)` to weight exterior entanglement environments during
        parallel even/odd SVD truncation (exact local canonical environment).
      - `svd_mode="sz_block"`: Exact `S^z` Cartan charge-sector block-diagonal SafeSVD,
        preserving integer `2*m_z` symmetry across every truncation and reducing SVD cost
        from `O((2*chi)^3)` to `sum_q O((2*chi_q)^3)`.
    """

    def __init__(
        self,
        L: int,
        depth: int = 2,
        max_bond_dim: int = 8,
        q_init_r: float = 1.0,
        q_init_gamma: float = 0.0,
        q_mode: str = "complex",
        learn_q: bool = True,
        gate_mode: str = "linear",
        canonical_mode: str = "symmetric",
        svd_mode: str = "dense",
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        if L < 2 or L % 2 != 0:
            raise ValueError(f"MPSQuantumPlanarVQE requires even L >= 2, got {L}.")
        if max_bond_dim < 2:
            raise ValueError(f"MPSQuantumPlanarVQE requires max_bond_dim >= 2, got {max_bond_dim}.")
        if gate_mode not in ("linear", "unitary"):
            raise ValueError(f"gate_mode must be 'linear' or 'unitary', got {gate_mode!r}.")
        if canonical_mode not in ("symmetric", "vidal"):
            raise ValueError(f"canonical_mode must be 'symmetric' or 'vidal', got {canonical_mode!r}.")
        if svd_mode not in ("dense", "sz_block"):
            raise ValueError(f"svd_mode must be 'dense' or 'sz_block', got {svd_mode!r}.")
        self.L = L
        self.depth = depth
        self.max_bond_dim = max_bond_dim
        self.q_mode = q_mode
        self.gate_mode = gate_mode
        self.canonical_mode = canonical_mode
        self.svd_mode = svd_mode

        log_r_t = torch.tensor(math.log(q_init_r), dtype=dtype)
        gamma_t = torch.tensor(q_init_gamma, dtype=dtype)
        if q_mode == "unit_circle":
            self.register_buffer("log_r", torch.zeros((), dtype=dtype))
            self.gamma = nn.Parameter(gamma_t, requires_grad=learn_q)
        elif q_mode == "real":
            self.log_r = nn.Parameter(log_r_t, requires_grad=learn_q)
            self.register_buffer("gamma", torch.zeros((), dtype=dtype))
        else:
            self.log_r = nn.Parameter(log_r_t, requires_grad=learn_q)
            self.gamma = nn.Parameter(gamma_t, requires_grad=learn_q)

        if gate_mode == "unitary":
            # Strictly unitary U_q(su(2))-equivariant projector gate (real q > 0):
            #   U(theta) = exp(-i * theta * P_0) = I + ((exp(-i * theta) - 1) / d) * U_TL
            self.theta = nn.Parameter(0.1 * torch.randn(depth, L - 1, dtype=dtype))
            self.register_parameter("alpha", None)
            self.register_parameter("beta", None)
        else:
            # Trainable gate coefficients per layer per bond: alpha * I + beta * U(q)
            self.alpha = nn.Parameter(torch.ones(depth, L - 1, dtype=dtype))
            self.beta = nn.Parameter(0.1 * torch.randn(depth, L - 1, dtype=dtype))
            self.register_parameter("theta", None)

    @property
    def q(self) -> torch.Tensor:
        if self.q_mode == "real":
            return torch.exp(self.log_r)
        return torch.exp(torch.complex(self.log_r, self.gamma))

    def _init_dimer_charges(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return initial CPU `(bond_q, bond_valid)` of shape `(L+1, chi)` for dimer-cup state."""
        chi = self.max_bond_dim
        bond_q = torch.zeros((self.L + 1, chi), dtype=torch.long)
        bond_valid = torch.zeros((self.L + 1, chi), dtype=torch.bool)
        # Even bonds (0, 2, ..., L): product bond between dimers, single active q=0 state
        bond_valid[0::2, 0] = True
        # Odd bonds (1, 3, ..., L-1): intra-dimer bond from analytic cup SVD, charges (+1, -1)
        bond_q[1::2, 0] = 1
        bond_q[1::2, 1] = -1
        bond_valid[1::2, :2] = True
        return bond_q, bond_valid

    def _init_dimer_cores(self, cup: torch.Tensor) -> torch.Tensor:
        """Create static-shape `(L, chi, 2, chi)` normalized dimerized cup product state."""
        chi = self.max_bond_dim
        if self.svd_mode == "sz_block" or self.canonical_mode == "vidal":
            U, S, Vh = _analytic_cup_svd(cup)
        else:
            cup_n = cup / cup.norm()
            U, S, Vh = safe_svd(cup_n)  # (2, 2), (2,), (2, 2)
        sqrt_s = torch.sqrt(S.clamp(min=1e-12)).to(U.dtype)
        A0 = (U * sqrt_s.unsqueeze(0)).reshape(1, 2, 2)
        B0 = (sqrt_s.unsqueeze(1) * Vh).reshape(2, 2, 1)
        A_pad = F.pad(A0, (0, chi - 2, 0, 0, 0, chi - 1))  # (chi, 2, chi)
        B_pad = F.pad(B0, (0, chi - 1, 0, 0, 0, chi - 2))  # (chi, 2, chi)
        pair = torch.stack([A_pad, B_pad], dim=0)  # (2, chi, 2, chi)
        return pair.repeat(self.L // 2, 1, 1, 1)  # (L, chi, 2, chi)

    def _init_vidal_state(self, cup: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Create Vidal `(gammas, lam)` for the normalized dimerized cup product state.

        Satisfies `lam[j] * gamma[j] * lam[j+1] * gamma[j+1] * lam[j+2] == cup / ||cup||`
        exactly with both left- and right-canonical conditions holding at depth 0.
        """
        chi = self.max_bond_dim
        U, S, Vh = _analytic_cup_svd(cup)
        real_dtype = S.dtype
        G_L = F.pad(U.reshape(1, 2, 2), (0, chi - 2, 0, 0, 0, chi - 1))  # (chi, 2, chi)
        G_R = F.pad(Vh.reshape(2, 2, 1), (0, chi - 1, 0, 0, 0, chi - 2))  # (chi, 2, chi)
        gammas = torch.stack([G_L, G_R], dim=0).repeat(self.L // 2, 1, 1, 1)  # (L, chi, 2, chi)

        lam = torch.zeros((self.L + 1, chi), device=cup.device, dtype=real_dtype)
        lam[0::2, 0] = 1.0
        lam[1::2, :2] = S.unsqueeze(0)
        return gammas, lam

    def _apply_batched_pairs(
        self,
        pairs: torch.Tensor,
        c_id: torch.Tensor,
        c_tl: torch.Tensor,
        cap: torch.Tensor,
        cup: torch.Tensor,
        lam_L: torch.Tensor | None = None,
        lam_M: torch.Tensor | None = None,
        lam_R: torch.Tensor | None = None,
        q_L: torch.Tensor | None = None,
        v_L: torch.Tensor | None = None,
        q_R: torch.Tensor | None = None,
        v_R: torch.Tensor | None = None,
    ) -> Tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        """Apply disjoint rank-1 Temperley-Lieb gates `(c_id * I + c_tl * |cup><cap|)` in ONE batched SVD.

        Exploits the rank-1 structure `U_TL = |cup><cap|` (`4*chi^2` MACs instead of `16*chi^2`).
        Supports both symmetric split and Vidal Gamma-Lambda Simple Update (`lam_L, lam_M, lam_R`),
        and both dense `safe_svd` and exact `S^z` block-diagonal SVD (`q_L, v_L, q_R, v_R`).
        """
        P, _, chi, _, _ = pairs.shape
        A = pairs[:, 0]  # (P, chi, 2, chi)
        B = pairs[:, 1]  # (P, chi, 2, chi)
        use_vidal = lam_L is not None

        if use_vidal:
            # Weight by full canonical environment: lam_L * Gamma_L * lam_M * Gamma_R * lam_R
            A_w = A * lam_L.to(A.dtype)[:, :, None, None] * lam_M.to(A.dtype)[:, None, None, :]
            B_w = B * lam_R.to(B.dtype)[:, None, None, :]
            theta = torch.einsum("padc,pces->pades", A_w, B_w)
        else:
            theta = torch.einsum("padc,pces->pades", A, B)  # (P, chi, 2, 2, chi)

        if torch.is_complex(c_tl) and not torch.is_complex(theta):
            theta = theta.to(c_tl.dtype)
            cap = cap.to(c_tl.dtype)
            cup = cup.to(c_tl.dtype)
        proj = torch.einsum("de,plder->plr", cap, theta)  # (P, chi, chi)
        theta = (
            c_id.to(theta.dtype).view(P, 1, 1, 1, 1) * theta
            + torch.einsum("p,ij,plr->plijr", c_tl.to(theta.dtype), cup, proj)
        )
        mat = theta.reshape(P, chi * 2, 2 * chi)

        if self.svd_mode == "sz_block":
            U_k, S_k, Vh_k, q_mid_new, v_mid_new = _sz_block_svd_batched(
                mat, q_L, v_L, q_R, v_R, chi
            )
        else:
            U, S, Vh = safe_svd(mat)
            U_k = U[:, :, :chi]  # (P, 2*chi, chi)
            S_k = S[:, :chi]  # (P, chi)
            Vh_k = Vh[:, :chi, :]  # (P, chi, 2*chi)
            q_mid_new, v_mid_new = None, None

        S_k = S_k / S_k.norm(dim=-1, keepdim=True).clamp(min=1e-12)

        if use_vidal:
            inv_L = _safe_lam_inv(lam_L).to(U_k.dtype)
            inv_R = _safe_lam_inv(lam_R).to(Vh_k.dtype)
            A_new = U_k.reshape(P, chi, 2, chi) * inv_L[:, :, None, None]
            B_new = Vh_k.reshape(P, chi, 2, chi) * inv_R[:, None, None, :]
            return torch.stack([A_new, B_new], dim=1), S_k, q_mid_new, v_mid_new

        sqrt_s = torch.sqrt(S_k.clamp(min=1e-12)).to(U_k.dtype)
        A_new = (U_k * sqrt_s.unsqueeze(1)).reshape(P, chi, 2, chi)
        B_new = (sqrt_s.unsqueeze(2) * Vh_k).reshape(P, chi, 2, chi)
        return torch.stack([A_new, B_new], dim=1), None, q_mid_new, v_mid_new

    def forward_cores(self) -> torch.Tensor:
        """Return contiguous static-shape MPS tensor `(L, chi, 2, chi)`."""
        q, cap, cup, _, _ = build_uq_sl2_primitives(
            self.log_r, self.gamma, use_complex=(self.q_mode != "real")
        )
        chi = self.max_bond_dim
        use_vidal = self.canonical_mode == "vidal"
        use_sz = self.svd_mode == "sz_block"

        if use_vidal:
            cores, lam = self._init_vidal_state(cup)
        else:
            cores = self._init_dimer_cores(cup)  # (L, chi, 2, chi)
            lam = None

        if use_sz:
            bond_q, bond_valid = self._init_dimer_charges()
        else:
            bond_q, bond_valid = None, None

        if self.gate_mode == "unitary":
            c_dtype = torch.complex128 if self.theta.dtype == torch.float64 else torch.complex64
            cores = cores.to(c_dtype)
            cap = cap.to(c_dtype)
            cup = cup.to(c_dtype)
            loop_d = -(q + 1.0 / q).to(c_dtype)

        for d in range(self.depth):
            if self.gate_mode == "unitary":
                # U(theta) = I + ((exp(-i * theta) - 1) / d) * U_TL
                c_tl_even = (torch.exp(torch.complex(torch.zeros_like(self.theta[d, 0::2]), -self.theta[d, 0::2])) - 1.0) / loop_d
                c_id_even = torch.ones_like(c_tl_even)
            else:
                c_id_even = self.alpha[d, 0::2]
                c_tl_even = self.beta[d, 0::2]

            # Even bonds: (0,1), (2,3), ..., (L-2, L-1) in ONE batched SVD
            even_pairs = cores.reshape(self.L // 2, 2, chi, 2, chi)
            even_updated, s_even, q_even, v_even = self._apply_batched_pairs(
                even_pairs,
                c_id_even,
                c_tl_even,
                cap,
                cup,
                lam_L=lam[0 : self.L : 2] if use_vidal else None,
                lam_M=lam[1 : self.L : 2] if use_vidal else None,
                lam_R=lam[2 : self.L + 1 : 2] if use_vidal else None,
                q_L=bond_q[0 : self.L : 2] if use_sz else None,
                v_L=bond_valid[0 : self.L : 2] if use_sz else None,
                q_R=bond_q[2 : self.L + 1 : 2] if use_sz else None,
                v_R=bond_valid[2 : self.L + 1 : 2] if use_sz else None,
            )
            cores = even_updated.reshape(self.L, chi, 2, chi)
            if use_vidal:
                lam_new = lam.clone()
                lam_new[1 : self.L : 2] = s_even
                lam = lam_new
            if use_sz:
                bond_q[1 : self.L : 2] = q_even
                bond_valid[1 : self.L : 2] = v_even

            # Odd bonds: (1,2), (3,4), ..., (L-3, L-2) in ONE batched SVD
            if self.L > 2:
                if self.gate_mode == "unitary":
                    c_tl_odd = (torch.exp(torch.complex(torch.zeros_like(self.theta[d, 1::2]), -self.theta[d, 1::2])) - 1.0) / loop_d
                    c_id_odd = torch.ones_like(c_tl_odd)
                else:
                    c_id_odd = self.alpha[d, 1::2]
                    c_tl_odd = self.beta[d, 1::2]
                odd_pairs = cores[1:-1].reshape(self.L // 2 - 1, 2, chi, 2, chi)
                odd_updated, s_odd, q_odd, v_odd = self._apply_batched_pairs(
                    odd_pairs,
                    c_id_odd,
                    c_tl_odd,
                    cap,
                    cup,
                    lam_L=lam[1 : self.L - 1 : 2] if use_vidal else None,
                    lam_M=lam[2 : self.L - 1 : 2] if use_vidal else None,
                    lam_R=lam[3 : self.L : 2] if use_vidal else None,
                    q_L=bond_q[1 : self.L - 1 : 2] if use_sz else None,
                    v_L=bond_valid[1 : self.L - 1 : 2] if use_sz else None,
                    q_R=bond_q[3 : self.L : 2] if use_sz else None,
                    v_R=bond_valid[3 : self.L : 2] if use_sz else None,
                )
                cores = torch.cat(
                    [cores[:1], odd_updated.reshape(self.L - 2, chi, 2, chi), cores[-1:]],
                    dim=0,
                )
                if use_vidal:
                    lam_new = lam.clone()
                    lam_new[2 : self.L - 1 : 2] = s_odd
                    lam = lam_new
                if use_sz:
                    bond_q[2 : self.L - 1 : 2] = q_odd
                    bond_valid[2 : self.L - 1 : 2] = v_odd

        if use_vidal:
            # Absorb sqrt(lam) symmetrically so cores match standard (L, chi, 2, chi) interface
            sqrt_lam = torch.sqrt(lam.clamp(min=0.0)).to(cores.dtype)
            cores = cores * sqrt_lam[:-1, :, None, None] * sqrt_lam[1:, None, None, :]
        return cores

    def energy(
        self,
        h_bond: torch.Tensor | None = None,
        J: float = 1.0,
        env_mode: str = "auto",
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute `(energy, variance)` against `h_bond` (or the model's own `q` XXZ bond)."""
        cores = self.forward_cores()
        if h_bond is None:
            h_bond = build_pauli_xxz_bond(self.q, J=J, device=cores.device)
        return compute_energy_and_variance(cores, h_bond, env_mode=env_mode)

    def residual_energy(
        self,
        q: torch.Tensor | complex | float | None = None,
        energy: torch.Tensor | complex | float | None = None,
        J: float = 1.0,
        h_z: float = 0.0,
        env_mode: str = "auto",
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute exact MPO eigenvalue-variance residual `||(H(q) - E)|psi>||^2 / ||psi||^2`."""
        cores = self.forward_cores()
        q_target = self.q if q is None else q
        return compute_mps_eigenvalue_residual(cores, q_target, energy=energy, J=J, h_z=h_z, env_mode=env_mode)

    def biorthogonal_energy(
        self,
        left_vqe: "MPSQuantumPlanarVQE",
        h_bond: torch.Tensor | None = None,
        J: float = 1.0,
        env_mode: str = "auto",
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute `<psi_L|H|psi_R> / <psi_L|psi_R>` and overlap ratio for non-Hermitian VQE."""
        cores_R = self.forward_cores()
        cores_L = left_vqe.forward_cores()
        if h_bond is None:
            h_bond = build_pauli_xxz_bond(self.q, J=J, device=cores_R.device)
        return compute_biorthogonal_expectation(cores_L, cores_R, h_bond, env_mode=env_mode)
