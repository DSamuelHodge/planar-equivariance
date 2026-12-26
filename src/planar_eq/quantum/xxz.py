"""Complex-q Pasquier-Saleur XXZ spin chain, batched SafeSVD, and vectorized planar MPS VQE."""

from __future__ import annotations

import math
from typing import List, Tuple, Union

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


def build_sz_total_diag(L: int, device=None, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Return the exact diagonal of `sum_{i=0}^{L-1} sigma_i^z` as a length-`2^L` tensor."""
    idx = torch.arange(1 << L, device=device, dtype=torch.long)
    shifts = torch.arange(L, device=device, dtype=torch.long)
    bits = (idx.unsqueeze(1) >> shifts.unsqueeze(0)) & 1  # (2^L, L) in {0, 1}
    # spin-up (bit 0) -> +1, spin-down (bit 1) -> -1
    sz_sum = (1 - 2 * bits).sum(dim=1).to(dtype=dtype)
    return sz_sum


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
        out = out + torch.einsum("ij,bljr->blir", h_bond, v).reshape(B, 1 << L)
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
    `q_left/right` and `v_left/right` are kept on CPU so sector discovery causes zero GPU syncs.
    """
    P = mat.shape[0]
    device = mat.device
    dtype = mat.dtype
    real_dtype = mat.real.dtype if torch.is_complex(mat) else dtype

    q_l_list = q_left.tolist()
    v_l_list = v_left.tolist()
    q_r_list = q_right.tolist()
    v_r_list = v_right.tolist()

    # Build row/col index lists per (bond, charge sector) on CPU
    # mat row index: r = alpha * 2 + s1 -> charge = q_left[p, alpha] + (1 - 2*s1)
    # mat col index: c = s2 * chi + beta -> charge = q_right[p, beta] - (1 - 2*s2)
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
        U_z = torch.zeros((P, 2 * chi, chi), device=device, dtype=dtype)
        S_z = torch.zeros((P, chi), device=device, dtype=real_dtype)
        Vh_z = torch.zeros((P, chi, 2 * chi), device=device, dtype=dtype)
        q_z = torch.zeros((P, chi), dtype=torch.long)
        v_z = torch.zeros((P, chi), dtype=torch.bool)
        return U_z, S_z, Vh_z, q_z, v_z

    p_idx = torch.arange(P, device=device)[:, None, None]
    sector_data = []
    s_all_parts: List[torch.Tensor] = []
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

        M_q = mat[p_idx, r_d[:, :, None], c_d[:, None, :]]
        M_q = M_q * (rm_d[:, :, None] & cm_d[:, None, :]).to(dtype)

        U_q, S_q, Vh_q = safe_svd(M_q)  # (P, r_max, k_q), (P, k_q), (P, k_q, c_max)

        s_all_parts.append(S_q)
        valid_all_parts.append(k_valid)
        q_all_parts.append(torch.full((P, k_q), q_val, dtype=torch.long))
        sector_data.append((offset, k_q, r_max, c_max, U_q, Vh_q, r_d, c_d, rm_d, cm_d))
        offset += k_q

    S_all = torch.cat(s_all_parts, dim=1)  # (P, K_tot)
    valid_all_cpu = torch.cat(valid_all_parts, dim=1)  # (P, K_tot)
    q_all_cpu = torch.cat(q_all_parts, dim=1)  # (P, K_tot)
    K_tot = S_all.shape[1]
    K_sel = min(chi, K_tot)

    valid_all_d = valid_all_cpu.to(device)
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
