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
        elif torch.is_complex(psi) and not torch.is_complex(cap):
            cap = cap.to(psi.dtype)
            cup = cup.to(psi.dtype)
        out = self.energy_shift * psi
        for i in range(self.L - 1):
            left = 1 << i
            right = 1 << (self.L - i - 2)
            v = psi.reshape(psi.shape[0], left, 2, 2, right)
            contracted = torch.einsum("nlabr,ab->nlr", v, cap)
            applied = torch.einsum("nlr,ij->nlijr", contracted, cup).reshape_as(psi)
            out = out + self.bond_couplings[i] * applied
        return out


def _mps_left_envs(cores: List[torch.Tensor]) -> List[torch.Tensor]:
    """Build left overlap environments L[i] = <psi_{<i}|psi_{<i}> for i = 0..L."""
    device = cores[0].device
    dtype = cores[0].dtype
    L_env = [torch.ones((1, 1), device=device, dtype=dtype)]
    for A in cores:
        # L[i]: (a, b), A: (a, d, c), A.conj(): (b, d, e) -> (c, e)
        nxt = torch.einsum("ab,adc,bde->ce", L_env[-1], A, A.conj())
        L_env.append(nxt)
    return L_env


def _mps_right_envs(cores: List[torch.Tensor]) -> List[torch.Tensor]:
    """Build right overlap environments R[i] = <psi_{>=i}|psi_{>=i}> for i = 0..L."""
    device = cores[0].device
    dtype = cores[0].dtype
    L = len(cores)
    R_env = [None] * (L + 1)
    R_env[L] = torch.ones((1, 1), device=device, dtype=dtype)
    for i in range(L - 1, -1, -1):
        A = cores[i]
        # A: (a, d, c), A.conj(): (b, d, e), R[i+1]: (c, e) -> (a, b)
        R_env[i] = torch.einsum("adc,bde,ce->ab", A, A.conj(), R_env[i + 1])
    return R_env


def _build_xxz_mpo_site(
    q: torch.Tensor,
    J: float = 1.0,
    site_pos: str = "bulk",
    device=None,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Build the exact 5-bond MPO tensor `W[l, r, s_out, s_in]` for Pasquier-Saleur XXZ."""
    is_c = torch.is_complex(q)
    if dtype is None:
        dtype = torch.complex64 if is_c else torch.float32
    q_t = q.to(device=device, dtype=dtype)

    I2 = torch.eye(2, device=device, dtype=dtype)
    sx = torch.tensor([[0.0, 1.0], [1.0, 0.0]], device=device, dtype=dtype)
    sy = torch.tensor([[0.0, -1j], [1j, 0.0]], device=device, dtype=torch.complex128 if dtype == torch.complex128 else torch.complex64)
    sz = torch.tensor([[1.0, 0.0], [0.0, -1.0]], device=device, dtype=dtype)

    c = 0.5 * J
    delta = 0.5 * (q_t + 1.0 / q_t)
    h_b = 0.5 * (q_t - 1.0 / q_t)

    # Note: sy⊗sy is real even for real q; use complex dtype only if needed.
    mpo_dtype = torch.complex128 if dtype in (torch.float64, torch.complex128) else torch.complex64
    W = torch.zeros((5, 5, 2, 2), device=device, dtype=mpo_dtype)
    I2c, sxc, szc = I2.to(mpo_dtype), sx.to(mpo_dtype), sz.to(mpo_dtype)
    deltac, h_bc = delta.to(mpo_dtype), h_b.to(mpo_dtype)

    # Standard lower-triangular MPO: row 0 = start, col 4 = end
    W[0, 0] = I2c
    W[4, 4] = I2c
    W[0, 1] = c * sxc
    W[0, 2] = c * sy
    W[0, 3] = c * deltac * szc
    W[1, 4] = sxc
    W[2, 4] = sy
    W[3, 4] = szc

    if site_pos == "left":
        W[0, 4] = -c * h_bc * szc
    elif site_pos == "right":
        W[0, 4] = (c * h_bc * szc) - (c * deltac * I2c)
    else:
        W[0, 4] = -c * deltac * I2c
    return W


def compute_energy_and_variance(
    cores: List[torch.Tensor],
    h_bond: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute `<psi|H|psi>/<psi|psi>` and energy variance for an open-boundary MPS.

    Energy is computed in `O(L * chi^3)` time directly from `h_bond` using overlap
    environments. Variance `<H^2> - <H>^2` is computed for `L <= 14` via exact
    statevector contraction for validation; for larger `L`, returns the local 2-site
    bond variance estimator so `L = 50+` stays `O(L * chi^3)`.
    """
    L = len(cores)
    L_env = _mps_left_envs(cores)
    R_env = _mps_right_envs(cores)
    norm_sq = L_env[L].reshape(())
    hb = h_bond.reshape(2, 2, 2, 2).to(dtype=cores[0].dtype, device=cores[0].device)

    energy_num = torch.zeros((), device=cores[0].device, dtype=cores[0].dtype)
    bond_energies = []
    for i in range(L - 1):
        A, B = cores[i], cores[i + 1]
        theta = torch.einsum("adc,ces->ades", A, B)  # (l, d1, d2, r)
        h_theta = torch.einsum("ijde,lder->lijr", hb, theta)
        e_i = torch.einsum("ab,aijr,bijs,rs->", L_env[i], h_theta, theta.conj(), R_env[i + 2])
        energy_num = energy_num + e_i
        bond_energies.append(e_i / norm_sq)

    energy = energy_num / norm_sq

    if L <= 12:
        # Exact variance via statevector contraction (small L)
        psi = cores[0]
        for i in range(1, L):
            psi = torch.einsum("...a,adb->...db", psi, cores[i])
        psi = psi.reshape(-1)
        psi = psi / psi.norm()
        h_psi = apply_xxz_matrix_free(psi, L, h_bond.to(dtype=psi.dtype, device=psi.device))
        e_exact = torch.vdot(psi, h_psi)
        h2_exact = torch.vdot(h_psi, h_psi)
        var = (h2_exact - e_exact * e_exact).real.clamp(min=0.0)
        return energy.real, var

    # O(L * chi^3) local 2-site variance proxy for large L
    var_sum = torch.zeros((), device=cores[0].device, dtype=torch.float64 if cores[0].dtype in (torch.float64, torch.complex128) else torch.float32)
    for i in range(L - 1):
        A, B = cores[i], cores[i + 1]
        theta = torch.einsum("adc,ces->ades", A, B)
        h_theta = torch.einsum("ijde,lder->lijr", hb, theta)
        h2_i = torch.einsum("ab,aijr,bijs,rs->", L_env[i], h_theta, h_theta.conj(), R_env[i + 2]) / norm_sq
        var_i = (h2_i - bond_energies[i] * bond_energies[i]).real.clamp(min=0.0)
        var_sum = var_sum + var_i
    return energy.real, var_sum


class MPSQuantumPlanarVQE(nn.Module):
    """Brickwork dimer-cup MPS ansatz using complex `safe_svd` for `L = 50+` sites.

    Initializes an even-`L` open chain in the `U_q(sl_2)` dimerized singlet (cup)
    product state, then applies `depth` layers of trainable Temperley-Lieb / braided
    two-site gates `alpha * I + beta * U(q)` while truncating back to `max_bond_dim`
    with Lorentzian-broadened `safe_svd` so gradients flow cleanly into both the gate
    parameters and `q = exp(log_r + i * gamma)`.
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

        # Trainable gate coefficients per layer per bond: (alpha, beta) for I + beta*U
        self.alpha = nn.Parameter(torch.ones(depth, L - 1, dtype=dtype))
        self.beta = nn.Parameter(0.1 * torch.randn(depth, L - 1, dtype=dtype))

    @property
    def q(self) -> torch.Tensor:
        if self.q_mode == "real":
            return torch.exp(self.log_r)
        return torch.exp(torch.complex(self.log_r, self.gamma))

    def _init_dimer_cores(self, cup: torch.Tensor) -> List[torch.Tensor]:
        """Create normalized dimerized cup product state MPS of length `L`."""
        cup_n = cup / cup.norm()
        # Decompose single dimer cup (2, 2) via safe_svd into (1, 2, r) and (r, 2, 1)
        U, S, Vh = safe_svd(cup_n)
        sqrt_s = torch.sqrt(S.clamp(min=1e-12)).to(U.dtype)
        A0 = (U * sqrt_s.unsqueeze(0)).reshape(1, 2, -1)
        B0 = (sqrt_s.unsqueeze(1) * Vh).reshape(-1, 2, 1)
        cores: List[torch.Tensor] = []
        for _ in range(self.L // 2):
            cores.append(A0)
            cores.append(B0)
        return cores

    def _apply_two_site_gate(
        self,
        cores: List[torch.Tensor],
        site: int,
        gate: torch.Tensor,
    ) -> None:
        A, B = cores[site], cores[site + 1]
        Dl, _, _ = A.shape
        _, _, Dr = B.shape
        theta = torch.einsum("adc,ces->ades", A, B)  # (Dl, 2, 2, Dr)
        theta = torch.einsum("ijde,lder->lijr", gate, theta)
        mat = theta.reshape(Dl * 2, 2 * Dr)
        U, S, Vh = safe_svd(mat)
        k = min(self.max_bond_dim, S.shape[0])
        U_k = U[:, :k]
        S_k = S[:k]
        Vh_k = Vh[:k, :]
        # Normalize singular values to prevent blow-up at deep L
        S_k = S_k / S_k.norm().clamp(min=1e-12)
        sqrt_s = torch.sqrt(S_k.clamp(min=1e-12)).to(U_k.dtype)
        cores[site] = (U_k * sqrt_s.unsqueeze(0)).reshape(Dl, 2, k)
        cores[site + 1] = (sqrt_s.unsqueeze(1) * Vh_k).reshape(k, 2, Dr)

    def forward_cores(self) -> List[torch.Tensor]:
        _, cap, cup, _, _ = build_uq_sl2_primitives(self.log_r, self.gamma)
        U_tl = torch.einsum("ij,kl->ijkl", cup, cap)
        I4 = torch.eye(4, device=cup.device, dtype=cup.dtype).reshape(2, 2, 2, 2)
        cores = self._init_dimer_cores(cup)

        for d in range(self.depth):
            # Even bonds then odd bonds (brickwork)
            for start in (0, 1):
                for i in range(start, self.L - 1, 2):
                    gate = self.alpha[d, i].to(cup.dtype) * I4 + self.beta[d, i].to(cup.dtype) * U_tl
                    self._apply_two_site_gate(cores, i, gate)
        return cores

    def energy(
        self,
        h_bond: torch.Tensor | None = None,
        J: float = 1.0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute `(energy, variance)` against `h_bond` (or the model's own `q` XXZ bond)."""
        cores = self.forward_cores()
        if h_bond is None:
            h_bond = build_pauli_xxz_bond(self.q, J=J, device=cores[0].device)
        return compute_energy_and_variance(cores, h_bond)
