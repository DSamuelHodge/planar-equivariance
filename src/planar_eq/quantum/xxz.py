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

        if torch.is_complex(U):
            # Complex SVD backward (Liao et al. 2019 / Wan & Zhang 2019)
            u_term = F_mat * (Uh_dU - Uh_dU.mH) * S.unsqueeze(-2)
            v_term = S.unsqueeze(-1) * (F_mat * (Vh_dV - Vh_dV.mH))
            J = torch.diag_embed(dS.to(U.dtype)) + u_term + v_term
        else:
            J = (
                torch.diag_embed(dS)
                + (F_mat * (Uh_dU - Uh_dU.mT)) * S.unsqueeze(-2)
                + S.unsqueeze(-1) * (F_mat * (Vh_dV - Vh_dV.mT))
            )

        dA = U @ J @ Vh

        S_inv = S / (s2 + eps)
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


def compute_energy_and_variance(
    cores: Union[torch.Tensor, List[torch.Tensor]],
    h_bond: torch.Tensor,
    exact_variance_max_L: int = 12,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute `<psi|H|psi>/<psi|psi>` and energy variance for an open-boundary MPS.

    Vectorized for GPU & TPU:
      - Uses log-scaled Kogge-Stone parallel prefix/suffix scan (`O(log2 L)` batched `bmm`)
        for `chi <= 16`, or normalized `O(L * chi^3)` environments for `chi > 16`.
      - Contracts ALL `L - 1` two-site bond energies and local variances in ONE batched `einsum`.
      - For `L <= exact_variance_max_L`, computes exact `<H^2> - <H>^2` via statevector contraction.
    """
    C = _stack_cores(cores)  # (L, chi, 2, chi)
    L, chi, _, _ = C.shape
    device, dtype = C.device, C.dtype
    real_dtype = C.real.dtype if torch.is_complex(C) else dtype
    hb = h_bond.reshape(2, 2, 2, 2).to(dtype=dtype, device=device)

    if chi <= 8:
        # Build all L transfer matrices in ONE vectorized einsum: (L, chi^2, chi^2)
        D = chi * chi
        T = torch.einsum("sadc,sbde->sabce", C, C.conj()).reshape(L, D, D)
        P, log_P = _parallel_scan_left(T)
        Q, log_Q = _parallel_scan_right(T)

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


class MPSQuantumPlanarVQE(nn.Module):
    """Vectorized brickwork dimer-cup MPS ansatz using batched `safe_svd` for GPU & TPU.

    Stores the entire open-boundary MPS as a single static-shape tensor `(L, chi, 2, chi)`.
    Each brickwork layer applies ALL `L // 2` even bonds in ONE batched contraction + ONE
    batched `safe_svd`, then ALL `L // 2 - 1` odd bonds in ONE batched contraction + ONE
    batched `safe_svd` — zero Python loops over `L`.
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
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        if L < 2 or L % 2 != 0:
            raise ValueError(f"MPSQuantumPlanarVQE requires even L >= 2, got {L}.")
        if max_bond_dim < 2:
            raise ValueError(f"MPSQuantumPlanarVQE requires max_bond_dim >= 2, got {max_bond_dim}.")
        self.L = L
        self.depth = depth
        self.max_bond_dim = max_bond_dim
        self.q_mode = q_mode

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

        # Trainable gate coefficients per layer per bond: alpha * I + beta * U(q)
        self.alpha = nn.Parameter(torch.ones(depth, L - 1, dtype=dtype))
        self.beta = nn.Parameter(0.1 * torch.randn(depth, L - 1, dtype=dtype))

    @property
    def q(self) -> torch.Tensor:
        if self.q_mode == "real":
            return torch.exp(self.log_r)
        return torch.exp(torch.complex(self.log_r, self.gamma))

    def _init_dimer_cores(self, cup: torch.Tensor) -> torch.Tensor:
        """Create static-shape `(L, chi, 2, chi)` normalized dimerized cup product state."""
        chi = self.max_bond_dim
        cup_n = cup / cup.norm()
        U, S, Vh = safe_svd(cup_n)  # (2, 2), (2,), (2, 2)
        sqrt_s = torch.sqrt(S.clamp(min=1e-12)).to(U.dtype)
        A0 = (U * sqrt_s.unsqueeze(0)).reshape(1, 2, 2)
        B0 = (sqrt_s.unsqueeze(1) * Vh).reshape(2, 2, 1)
        A_pad = F.pad(A0, (0, chi - 2, 0, 0, 0, chi - 1))  # (chi, 2, chi)
        B_pad = F.pad(B0, (0, chi - 1, 0, 0, 0, chi - 2))  # (chi, 2, chi)
        pair = torch.stack([A_pad, B_pad], dim=0)  # (2, chi, 2, chi)
        return pair.repeat(self.L // 2, 1, 1, 1)  # (L, chi, 2, chi)

    def _apply_batched_pairs(
        self,
        pairs: torch.Tensor,
        alpha: torch.Tensor,
        beta: torch.Tensor,
        I4: torch.Tensor,
        U_tl: torch.Tensor,
    ) -> torch.Tensor:
        """Apply disjoint two-site gates to `(P, 2, chi, 2, chi)` in ONE batched SVD."""
        P, _, chi, _, _ = pairs.shape
        A = pairs[:, 0]  # (P, chi, 2, chi)
        B = pairs[:, 1]  # (P, chi, 2, chi)

        gates = (
            alpha.to(U_tl.dtype).view(P, 1, 1, 1, 1) * I4.unsqueeze(0)
            + beta.to(U_tl.dtype).view(P, 1, 1, 1, 1) * U_tl.unsqueeze(0)
        )  # (P, 2, 2, 2, 2)

        theta = torch.einsum("padc,pces->pades", A, B)  # (P, chi, 2, 2, chi)
        theta = torch.einsum("pijde,plder->plijr", gates, theta)
        mat = theta.reshape(P, chi * 2, 2 * chi)

        U, S, Vh = safe_svd(mat)
        U_k = U[:, :, :chi]  # (P, 2*chi, chi)
        S_k = S[:, :chi]  # (P, chi)
        Vh_k = Vh[:, :chi, :]  # (P, chi, 2*chi)

        S_k = S_k / S_k.norm(dim=-1, keepdim=True).clamp(min=1e-12)
        sqrt_s = torch.sqrt(S_k.clamp(min=1e-12)).to(U_k.dtype)

        A_new = (U_k * sqrt_s.unsqueeze(1)).reshape(P, chi, 2, chi)
        B_new = (sqrt_s.unsqueeze(2) * Vh_k).reshape(P, chi, 2, chi)
        return torch.stack([A_new, B_new], dim=1)  # (P, 2, chi, 2, chi)

    def forward_cores(self) -> torch.Tensor:
        """Return contiguous static-shape MPS tensor `(L, chi, 2, chi)`."""
        _, cap, cup, _, _ = build_uq_sl2_primitives(
            self.log_r, self.gamma, use_complex=(self.q_mode != "real")
        )
        U_tl = torch.einsum("ij,kl->ijkl", cup, cap)
        I4 = torch.eye(4, device=cup.device, dtype=cup.dtype).reshape(2, 2, 2, 2)
        cores = self._init_dimer_cores(cup)  # (L, chi, 2, chi)
        chi = self.max_bond_dim

        for d in range(self.depth):
            # Even bonds: (0,1), (2,3), ..., (L-2, L-1) in ONE batched SVD
            even_pairs = cores.reshape(self.L // 2, 2, chi, 2, chi)
            even_updated = self._apply_batched_pairs(
                even_pairs, self.alpha[d, 0::2], self.beta[d, 0::2], I4, U_tl
            )
            cores = even_updated.reshape(self.L, chi, 2, chi)

            # Odd bonds: (1,2), (3,4), ..., (L-3, L-2) in ONE batched SVD
            if self.L > 2:
                odd_pairs = cores[1:-1].reshape(self.L // 2 - 1, 2, chi, 2, chi)
                odd_updated = self._apply_batched_pairs(
                    odd_pairs, self.alpha[d, 1::2], self.beta[d, 1::2], I4, U_tl
                )
                cores = torch.cat(
                    [cores[:1], odd_updated.reshape(self.L - 2, chi, 2, chi), cores[-1:]],
                    dim=0,
                )
        return cores

    def energy(
        self,
        h_bond: torch.Tensor | None = None,
        J: float = 1.0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute `(energy, variance)` against `h_bond` (or the model's own `q` XXZ bond)."""
        cores = self.forward_cores()
        if h_bond is None:
            h_bond = build_pauli_xxz_bond(self.q, J=J, device=cores.device)
        return compute_energy_and_variance(cores, h_bond)
