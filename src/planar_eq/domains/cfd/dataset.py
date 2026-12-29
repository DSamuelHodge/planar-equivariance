"""Dataset loaders and synthetic incompressible RANS/DNS benchmarks."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from planar_eq.domains.cfd.realizability import _eye3_cached, project_realizable


def sample_incompressible_flow_gradients(
    batch_size: int,
    scale: float = 0.8,
    seed: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Sample random traceless velocity gradients and decompose into `(S, Omega)`."""
    gen = torch.Generator().manual_seed(seed) if seed is not None else None
    grad_u = torch.randn(batch_size, 3, 3, generator=gen) * scale
    tr = grad_u.diagonal(dim1=-2, dim2=-1).sum(dim=-1) * (1.0 / 3.0)
    grad_u = grad_u - tr.unsqueeze(-1).unsqueeze(-1) * _eye3_cached("cpu", None, grad_u.dtype)

    S = 0.5 * (grad_u + grad_u.transpose(-2, -1))
    Omega = 0.5 * (grad_u - grad_u.transpose(-2, -1))
    return S, Omega


def nonlinear_pope_target(
    S: torch.Tensor,
    Omega: torch.Tensor,
    enforce_realizable: bool = True,
) -> torch.Tensor:
    """Synthetic nonlinear eddy-viscosity target over Pope's integrity basis."""
    eye = _eye3_cached(S.device.type, S.device.index, S.dtype)
    S2 = S @ S
    O2 = Omega @ Omega
    tr_S2 = S2.diagonal(dim1=-2, dim2=-1).sum(dim=-1)
    tr_O2 = O2.diagonal(dim1=-2, dim2=-1).sum(dim=-1)

    g1 = (-0.12 / (1.0 + 0.5 * tr_S2)).view(-1, 1, 1)
    g2 = (0.06 / (1.0 + 0.3 * tr_O2.abs())).view(-1, 1, 1)
    g3 = (0.08 * torch.tanh(0.4 * tr_S2)).view(-1, 1, 1)

    T1 = S
    T2 = S @ Omega - Omega @ S
    T3 = S2 - (tr_S2 / 3.0).view(-1, 1, 1) * eye
    b = g1 * T1 + g2 * T2 + g3 * T3
    return project_realizable(b, mode="soft_clip") if enforce_realizable else b


class McConkeyTurbulenceDataset(Dataset):
    """Loads real RANS/DNS turbulence fields (McConkey et al. 2021 format) or synthetic data.

    Expected `.npy` files in `data_dir`:
      - `{case_prefix}_grad_u.npy`  : shape `(N, 3, 3)` or `(N, 9)`
      - `{case_prefix}_k.npy`       : shape `(N,)`
      - `{case_prefix}_omega.npy`   : shape `(N,)` (or `_epsilon.npy` for `timescale_mode='epsilon'`)
      - `{case_prefix}_b_dns.npy`   : shape `(N, 3, 3)` or `(N, 9)`
    """

    def __init__(
        self,
        data_dir: Optional[str] = None,
        case_prefix: str = "komegasst_phll_case_1p0",
        timescale_mode: str = "omega",
        max_norm: float = 10.0,
        synthetic_size: int = 2048,
        seed: Optional[int] = 42,
    ) -> None:
        if data_dir is not None:
            root = Path(data_dir)
            grad_u = np.load(root / f"{case_prefix}_grad_u.npy").reshape(-1, 3, 3)
            k = np.load(root / f"{case_prefix}_k.npy").reshape(-1)
            b_dns = np.load(root / f"{case_prefix}_b_dns.npy").reshape(-1, 3, 3)

            if timescale_mode == "omega":
                omega = np.load(root / f"{case_prefix}_omega.npy").reshape(-1)
                tau = 1.0 / (0.09 * np.clip(omega, 1e-8, None))
            elif timescale_mode == "epsilon":
                eps = np.load(root / f"{case_prefix}_epsilon.npy").reshape(-1)
                tau = k / np.clip(eps, 1e-8, None)
            else:
                raise ValueError(f"Unsupported timescale_mode {timescale_mode!r}.")

            grad_u_t = torch.from_numpy(grad_u).float()
            tau_t = torch.from_numpy(tau).float().view(-1, 1, 1)

            S_raw = 0.5 * (grad_u_t + grad_u_t.transpose(-2, -1)) * tau_t
            O_raw = 0.5 * (grad_u_t - grad_u_t.transpose(-2, -1)) * tau_t

            self.S = S_raw.clamp(-max_norm, max_norm)
            self.Omega = O_raw.clamp(-max_norm, max_norm)
            self.b_target = torch.from_numpy(b_dns).float()
        else:
            self.S, self.Omega = sample_incompressible_flow_gradients(
                synthetic_size, scale=0.8, seed=seed
            )
            self.b_target = nonlinear_pope_target(self.S, self.Omega, enforce_realizable=True)

    def __len__(self) -> int:
        return self.S.shape[0]

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.S[idx], self.Omega[idx], self.b_target[idx]
