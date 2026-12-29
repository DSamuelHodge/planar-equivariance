"""Track 1 Sp(2d) demo: Hamiltonian phase-space flow under non-orthogonal canonical squeezes.

Compares SymplecticPlanarFlow (Sp(2d)-equivariant) vs. Unconstrained MLP on:
  1. In-distribution vector-field MSE & R^2
  2. Non-orthogonal canonical squeeze S in Sp(2d) \\ O(2d) (where O(2d) models also fail!)
  3. 100-step RK4 rollout trajectory error & symplectic 2-form conservation |omega(t) - omega(0)|

Supports CPU, CUDA GPU, and Google Cloud TPU (via torch_xla when available).
"""

from __future__ import annotations

import os
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from planar_eq.domains.symplectic import (
    SymplecticPlanarFlow,
    anharmonic_symplectic_rhs,
    rk4_step,
    sample_random_symplectic,
    symplectic_inner_product,
)


def get_device() -> tuple[torch.device, object | None]:
    if os.environ.get("USE_TPU", "0") == "1" or "COLAB_TPU_ADDR" in os.environ:
        try:
            import torch_xla.core.xla_model as xm  # type: ignore

            return xm.xla_device(), xm
        except ImportError:
            pass
    if torch.cuda.is_available():
        return torch.device("cuda"), None
    return torch.device("cpu"), None


def sync_device(device: torch.device, xm: object | None) -> None:
    if xm is not None:
        xm.mark_step()  # type: ignore[attr-defined]
    elif device.type == "cuda":
        torch.cuda.synchronize()


class UnconstrainedPhaseMLP(nn.Module):
    def __init__(self, dim_n: int = 4, hidden: int = 64):
        super().__init__()
        self.dim_n = dim_n
        self.net = nn.Sequential(
            nn.Linear(2 * dim_n, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 2 * dim_n),
        )

    def forward(self, z1: torch.Tensor, z2: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out = self.net(torch.cat([z1, z2], dim=-1))
        return out[:, : self.dim_n], out[:, self.dim_n :]


def r2_score(pred: torch.Tensor, target: torch.Tensor) -> float:
    ss_res = ((target - pred) ** 2).sum()
    ss_tot = ((target - target.mean(dim=0, keepdim=True)) ** 2).sum()
    return (1.0 - ss_res / (ss_tot + 1e-12)).item()


def evaluate(name, model, z1_te, z2_te, dz1_te, dz2_te, S, device, xm):
    model.eval()
    with torch.no_grad():
        t0 = time.perf_counter()
        p1, p2 = model(z1_te, z2_te)
        sync_device(device, xm)
        ms = (time.perf_counter() - t0) * 1000.0

        pred_cat = torch.cat([p1, p2], dim=-1)
        targ_cat = torch.cat([dz1_te, dz2_te], dim=-1)
        mse_id = ((pred_cat - targ_cat) ** 2).mean().item()
        r2_id = r2_score(pred_cat, targ_cat)

        # Canonical symplectic squeeze S in Sp(2d) \ O(2d)
        z1_s, z2_s = z1_te @ S.T, z2_te @ S.T
        dz1_s_true, dz2_s_true = dz1_te @ S.T, dz2_te @ S.T
        p1_s, p2_s = model(z1_s, z2_s)
        err_sp = max(
            (p1_s - p1 @ S.T).abs().max().item(),
            (p2_s - p2 @ S.T).abs().max().item(),
        )
        r2_sp = r2_score(
            torch.cat([p1_s, p2_s], dim=-1),
            torch.cat([dz1_s_true, dz2_s_true], dim=-1),
        )

        # 100-step RK4 rollout on squeezed initial conditions
        dt = 0.02
        z1_gt, z2_gt = z1_s[:64].clone(), z2_s[:64].clone()
        z1_m, z2_m = z1_s[:64].clone(), z2_s[:64].clone()
        w0 = symplectic_inner_product(z1_m, z2_m)
        for _ in range(100):
            z1_gt, z2_gt = rk4_step(anharmonic_symplectic_rhs, z1_gt, z2_gt, dt)
            z1_m, z2_m = rk4_step(model, z1_m, z2_m, dt)
        rollout_mse = 0.5 * (
            ((z1_m - z1_gt) ** 2).mean().item() + ((z2_m - z2_gt) ** 2).mean().item()
        )
        w_drift = (symplectic_inner_product(z1_m, z2_m) - w0).abs().max().item()

    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"[{name}] ({n_params:>5} params | {ms:>5.2f} ms)\n"
        f"  In-Dist:          MSE = {mse_id:.3e} | R^2 = {r2_id:.4f}\n"
        f"  Sp(n) Squeezed:   R^2 = {r2_sp:.4f} | Max |f(S·z)-S·f(z)| = {err_sp:.2e}\n"
        f"  100-step Rollout: Trajectory MSE = {rollout_mse:.3e} | Max |omega(t)-omega(0)| = {w_drift:.2e}\n"
    )


def main() -> None:
    torch.manual_seed(42)
    device, xm = get_device()
    backend = "TPU (XLA)" if xm is not None else str(device)
    dim_n = 6  # Sp(6): 3-DOF canonical phase space
    print(f"Device: {backend} | PyTorch: {torch.__version__} | Phase Space: Sp({dim_n})\n")

    z1_tr = torch.randn(4096, dim_n) * 0.7
    z2_tr = torch.randn(4096, dim_n) * 0.7
    dz1_tr, dz2_tr = anharmonic_symplectic_rhs(z1_tr, z2_tr)

    z1_te = torch.randn(512, dim_n, device=device) * 0.7
    z2_te = torch.randn(512, dim_n, device=device) * 0.7
    dz1_te, dz2_te = anharmonic_symplectic_rhs(z1_te, z2_te)

    S = sample_random_symplectic(dim_n, squeeze_scale=2.0, seed=99, device=device)
    tr_loader = DataLoader(TensorDataset(z1_tr, z2_tr, dz1_tr, dz2_tr), batch_size=256, shuffle=True)

    configs = [
        ("Unconstrained Phase-Space MLP", UnconstrainedPhaseMLP(dim_n=dim_n, hidden=64), 40, 5e-3),
        ("SymplecticPlanarFlow (Sp(6))", SymplecticPlanarFlow(dim_n=dim_n, hidden=32), 40, 8e-3),
    ]

    for name, model, epochs, lr in configs:
        model = model.to(device)
        opt = torch.optim.Adam(model.parameters(), lr=lr)
        for _ in range(epochs):
            model.train()
            for a, b, da, db in tr_loader:
                a, b, da, db = a.to(device), b.to(device), da.to(device), db.to(device)
                opt.zero_grad()
                p1, p2 = model(a, b)
                loss = ((p1 - da) ** 2).mean() + ((p2 - db) ** 2).mean()
                loss.backward()
                opt.step()
                if xm is not None:
                    xm.mark_step()  # type: ignore[attr-defined]
        evaluate(name, model, z1_te, z2_te, dz1_te, dz2_te, S, device, xm)


if __name__ == "__main__":
    main()
