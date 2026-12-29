"""Benchmark for experimental engine math upgrades (branch: feat/engine-math-upgrades).

Compares:
  1. Bottleneck-rank channel mixing + CSE vs. naive stacked `MatrixFreePlanarLinear`
     on O(n) 4->4 and 4->2 maps (fwd+bwd latency & peak VRAM).
  2. Hybrid Blocked Parallel Scan (O(chi^5) chunk build + L/B scan) vs. full Kogge-Stone
     vs. sequential O(L*chi^3) across chain lengths L = 32, 64, 128, 256 and chi = 6, 8, 12.
"""

from __future__ import annotations

import time
import torch

from planar_eq.core.layers import MatrixFreePlanarLinear
from planar_eq.domains.condensed.xxz import (
    MPSQuantumPlanarVQE,
    build_pauli_xxz_bond,
    compute_energy_and_variance,
)


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()


def bench_cse(device: torch.device) -> None:
    print("=== 1. Bottleneck-Rank Channel Mixing + CSE vs. Naive Stacked (O(n)) ===")
    print(f"{'Map':<8} | {'n':>2} | {'C':>3} | {'Naive ms':>9} | {'CSE ms':>8} | {'Speedup':>7} | {'VRAM Naive->CSE (MB)':>22}")
    print("-" * 76)
    configs = [
        (4, 4, 3, 16, 16),
        (4, 4, 3, 32, 16),
        (4, 2, 3, 32, 32),
        (4, 2, 8, 16, 16),
    ]
    for k, l, n, C, B in configs:
        x = torch.randn((B, C) + (n,) * k, device=device)
        m_naive = MatrixFreePlanarLinear(k, l, C, C, dim_n=n, group="O(n)", prune_syzygies=True, use_bottleneck_cse=False).to(device)
        m_cse = MatrixFreePlanarLinear(k, l, C, C, dim_n=n, group="O(n)", prune_syzygies=True, use_bottleneck_cse=True).to(device)

        times, mems = [], []
        for mod in (m_naive, m_cse):
            for _ in range(3):
                mod.zero_grad()
                mod(x).pow(2).mean().backward()
            sync(device)
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            t0 = time.perf_counter()
            for _ in range(10):
                mod.zero_grad()
                mod(x).pow(2).mean().backward()
                sync(device)
            dt = (time.perf_counter() - t0) * 1000.0 / 10.0
            mb = torch.cuda.max_memory_allocated(device) / (1024**2) if device.type == "cuda" else 0.0
            times.append(dt)
            mems.append(mb)
        print(
            f"{k}->{l:<5} | {n:>2} | {C:>3} | {times[0]:>9.2f} | {times[1]:>8.2f} | {times[0]/times[1]:>6.2f}x | {mems[0]:>9.1f} -> {mems[1]:<9.1f}"
        )


def bench_mps_scan(device: torch.device) -> None:
    print("\n=== 2. Hybrid Blocked Parallel Scan vs. Kogge-Stone vs. Sequential MPS Envs ===")
    print(f"{'L':>4} | {'chi':>3} | {'KS ms':>9} | {'Hybrid ms':>9} | {'Seq ms':>9} | {'KS/Hybrid':>9}")
    print("-" * 58)
    for L, chi in [(32, 8), (64, 8), (128, 8), (64, 12)]:
        vqe = MPSQuantumPlanarVQE(L=L, depth=1, max_bond_dim=chi, q_init_gamma=0.6, q_mode="unit_circle").to(device)
        h_bond = build_pauli_xxz_bond(vqe.q.detach(), J=1.0, device=device)
        with torch.no_grad():
            cores = vqe.forward_cores().detach()

        row = []
        for mode in ("kogge_stone", "hybrid", "sequential"):
            c_req = cores.clone().requires_grad_(True)
            for _ in range(2):
                e, _ = compute_energy_and_variance(c_req, h_bond, exact_variance_max_L=0, env_mode=mode, block_size=4)
                e.backward()
                c_req.grad = None
            sync(device)
            t0 = time.perf_counter()
            for _ in range(5):
                e, _ = compute_energy_and_variance(c_req, h_bond, exact_variance_max_L=0, env_mode=mode, block_size=4)
                e.backward()
                c_req.grad = None
                sync(device)
            row.append((time.perf_counter() - t0) * 1000.0 / 5.0)
        print(f"{L:>4} | {chi:>3} | {row[0]:>9.2f} | {row[1]:>9.2f} | {row[2]:>9.2f} | {row[0]/row[1]:>8.2f}x")


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | PyTorch: {torch.__version__}\n")
    bench_cse(device)
    bench_mps_scan(device)


if __name__ == "__main__":
    main()
