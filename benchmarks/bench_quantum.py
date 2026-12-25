"""Track 2 benchmark: differentiable symmetry discovery across XXZ phases + MPS L=50 scaling."""

from __future__ import annotations

import cmath
import math
import time

import torch

from planar_eq.quantum import (
    MPSQuantumPlanarVQE,
    QuantumPlanarXXZ,
    apply_xxz_matrix_free,
    build_pauli_xxz_bond,
)


def run_phase_recovery_sweep(device: torch.device) -> None:
    print("=== XXZ Symmetry Discovery Sweep (starting near q = 1, XXX limit) ===")
    cases = [
        ("Critical (Delta = -0.50)", "unit_circle", 1.0, 2.0 * math.pi / 3.0, 1.0, 0.2),
        ("Critical (Delta =  0.00)", "unit_circle", 1.0, math.pi / 2.0, 1.0, 0.2),
        ("Critical (Delta =  0.50)", "unit_circle", 1.0, math.pi / 3.0, 1.0, 0.1),
        ("Gapped   (Delta =  1.25)", "real", 2.0, 0.0, 1.05, 0.0),
        ("Gapped   (Delta =  1.80)", "real", 3.3, 0.0, 1.05, 0.0),
    ]
    L = 4
    true_J = 1.5
    torch.manual_seed(0)
    psi = torch.randn(256, 2**L, dtype=torch.complex64, device=device)
    psi = psi / psi.norm(dim=-1, keepdim=True)

    header = f"{'Phase':<26} | {'True Delta':>10} | {'Learned Delta':>13} | {'|err|':>9} | {'Loss':>9} | {'Time':>7}"
    print(header)
    print("-" * len(header))

    for label, mode, r_true, g_true, r_init, g_init in cases:
        q_true = r_true * cmath.exp(1j * g_true)
        delta_true = (0.5 * (q_true + 1.0 / q_true)).real
        h_bond = build_pauli_xxz_bond(q=q_true, J=true_J, device=device, dtype=torch.complex64)
        with torch.no_grad():
            y = torch.stack([apply_xxz_matrix_free(p, L, h_bond) for p in psi], dim=0)

        model = QuantumPlanarXXZ(
            L=L, q_init_r=r_init, q_init_gamma=g_init, q_mode=mode
        ).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=0.05)

        t0 = time.perf_counter()
        loss_val = float("nan")
        for _ in range(350):
            opt.zero_grad()
            pred = model(psi)
            loss = (pred - y).abs().pow(2).mean()
            loss.backward()
            opt.step()
            loss_val = loss.item()
        if device.type == "cuda":
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0

        q_learn = model.q.detach().item()
        delta_learn = (0.5 * (q_learn + 1.0 / q_learn)).real
        err = abs(delta_learn - delta_true)
        print(
            f"{label:<26} | {delta_true:10.4f} | {delta_learn:13.4f} | {err:9.2e} | {loss_val:9.2e} | {dt:6.2f}s"
        )


def run_mps_scaling_bench(device: torch.device) -> None:
    print("\n=== MPSQuantumPlanarVQE Scaling (unit-circle critical q, chi=6, depth=2) ===")
    header = f"{'L':>4} | {'chi':>4} | {'Energy/site':>12} | {'Var (proxy)':>12} | {'Fwd+Bwd ms':>10}"
    print(header)
    print("-" * len(header))

    gamma = math.pi / 3.0  # Delta = 0.5
    h_bond = build_pauli_xxz_bond(
        q=cmath.exp(1j * gamma), J=1.0, device=device, dtype=torch.complex64
    )

    for L in (12, 24, 50):
        torch.manual_seed(0)
        vqe = MPSQuantumPlanarVQE(
            L=L, depth=2, max_bond_dim=6, q_init_gamma=gamma, q_mode="unit_circle"
        ).to(device)
        # Warmup
        e, var = vqe.energy(h_bond)
        e.backward()
        vqe.zero_grad()
        if device.type == "cuda":
            torch.cuda.synchronize()

        t0 = time.perf_counter()
        iters = 3
        for _ in range(iters):
            vqe.zero_grad()
            e, var = vqe.energy(h_bond)
            e.backward()
        if device.type == "cuda":
            torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000.0 / iters
        print(
            f"{L:4d} | {6:4d} | {e.item() / L:12.5f} | {var.item():12.3e} | {ms:10.1f}"
        )


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | PyTorch: {torch.__version__}\n")
    run_phase_recovery_sweep(device)
    run_mps_scaling_bench(device)


if __name__ == "__main__":
    main()
