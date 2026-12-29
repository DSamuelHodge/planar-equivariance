"""Track 2 stress-test suite: noisy q-discovery, random initializations, joint (q, J, h_z),
and vectorized GPU/TPU MPS scaling up to L = 100.

Supports CPU, CUDA GPU, and Google Cloud TPU (via torch_xla when available).
"""

from __future__ import annotations

import cmath
import math
import os
import time

import torch

from planar_eq.domains.condensed import (
    MPSQuantumPlanarVQE,
    QuantumPlanarXXZ,
    apply_xxz_matrix_free,
    build_pauli_xxz_bond,
)


def get_device() -> tuple[torch.device, object | None]:
    """Detect TPU (torch_xla), CUDA GPU, or CPU."""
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


def add_complex_noise(y: torch.Tensor, snr_db: float | None) -> torch.Tensor:
    if snr_db is None or math.isinf(snr_db):
        return y
    sig_power = y.abs().pow(2).mean()
    noise_power = sig_power / (10.0 ** (snr_db / 10.0))
    std = torch.sqrt(noise_power / 2.0)
    noise = torch.complex(torch.randn_like(y.real) * std, torch.randn_like(y.real) * std)
    return y + noise


def run_noisy_snr_sweep(device: torch.device, xm: object | None) -> None:
    print("=== 1. Noisy Observation Sweep (SNR Robustness) ===")
    L = 4
    true_J = 1.5
    torch.manual_seed(0)
    psi = torch.randn(512, 1 << L, dtype=torch.complex64, device=device)
    psi = psi / psi.norm(dim=-1, keepdim=True)

    phases = [
        ("Critical (Delta= 0.50)", "unit_circle", 1.0, math.pi / 3.0, 1.0, 0.15),
        ("Gapped   (Delta= 1.25)", "real", 2.0, 0.0, 1.05, 0.0),
    ]
    snrs = [float("inf"), 40.0, 30.0, 20.0, 10.0]

    header = f"{'Phase':<24} | {'SNR (dB)':>8} | {'True Delta':>10} | {'Learned':>10} | {'|err|':>9}"
    print(header)
    print("-" * len(header))

    for label, mode, r_true, g_true, r_init, g_init in phases:
        q_true = r_true * cmath.exp(1j * g_true)
        delta_true = (0.5 * (q_true + 1.0 / q_true)).real
        h_bond = build_pauli_xxz_bond(q=q_true, J=true_J, device=device, dtype=torch.complex64)
        with torch.no_grad():
            y_clean = apply_xxz_matrix_free(psi, L, h_bond)

        for snr in snrs:
            torch.manual_seed(42)
            y_obs = add_complex_noise(y_clean, snr)
            model = QuantumPlanarXXZ(L=L, q_init_r=r_init, q_init_gamma=g_init, q_mode=mode).to(device)
            opt = torch.optim.Adam(model.parameters(), lr=0.05)
            for _ in range(300):
                opt.zero_grad()
                loss = (model(psi) - y_obs).abs().pow(2).mean()
                loss.backward()
                opt.step()
                if xm is not None:
                    xm.mark_step()  # type: ignore[attr-defined]
            sync_device(device, xm)
            q_l = model.q.detach().item()
            delta_l = (0.5 * (q_l + 1.0 / q_l)).real
            snr_str = "inf" if math.isinf(snr) else f"{snr:4.0f}"
            print(f"{label:<24} | {snr_str:>8} | {delta_true:10.4f} | {delta_l:10.4f} | {abs(delta_l - delta_true):9.2e}")


def run_random_init_basin(device: torch.device, xm: object | None) -> None:
    print("\n=== 2. Far-from-XXX & Random Initializations (Basin of Attraction) ===")
    L = 4
    true_J = 1.5
    torch.manual_seed(1)
    psi = torch.randn(256, 1 << L, dtype=torch.complex64, device=device)
    psi = psi / psi.norm(dim=-1, keepdim=True)

    experiments = [
        (
            "Critical (Delta=-0.50)",
            "unit_circle",
            1.0,
            2.0 * math.pi / 3.0,
            [(1.0, g) for g in (0.1, 0.5, 1.0, 1.5, 2.0, 2.5, 2.9, -1.0)],
        ),
        (
            "Gapped   (Delta= 1.50)",
            "real",
            1.5 + math.sqrt(1.5**2 - 1.0),
            0.0,
            [(r, 0.0) for r in (0.3, 0.5, 0.8, 1.05, 1.5, 2.0, 4.0, 6.0)],
        ),
    ]

    header = f"{'Target Phase':<24} | {'Converged (<1e-3)':>17} | {'Median |err|':>12} | {'Max |err|':>10}"
    print(header)
    print("-" * len(header))

    for label, mode, r_true, g_true, inits in experiments:
        q_true = r_true * cmath.exp(1j * g_true)
        delta_true = (0.5 * (q_true + 1.0 / q_true)).real
        h_bond = build_pauli_xxz_bond(q=q_true, J=true_J, device=device, dtype=torch.complex64)
        with torch.no_grad():
            y = apply_xxz_matrix_free(psi, L, h_bond)

        errs = []
        for r_init, g_init in inits:
            model = QuantumPlanarXXZ(L=L, q_init_r=r_init, q_init_gamma=g_init, q_mode=mode).to(device)
            opt = torch.optim.Adam(model.parameters(), lr=0.05)
            for _ in range(400):
                opt.zero_grad()
                loss = (model(psi) - y).abs().pow(2).mean()
                loss.backward()
                opt.step()
                if xm is not None:
                    xm.mark_step()  # type: ignore[attr-defined]
            sync_device(device, xm)
            q_l = model.q.detach().item()
            delta_l = (0.5 * (q_l + 1.0 / q_l)).real
            errs.append(abs(delta_l - delta_true))

        errs_sorted = sorted(errs)
        n_ok = sum(1 for e in errs if e < 1e-3)
        med = errs_sorted[len(errs_sorted) // 2]
        print(f"{label:<24} | {f'{n_ok}/{len(inits)}':>17} | {med:12.2e} | {max(errs):10.2e}")


def run_joint_discovery(device: torch.device, xm: object | None) -> None:
    print("\n=== 3. Joint Discovery: Unknown (q, J, h_z) with Symmetry-Breaking Field ===")
    L = 4
    true_J = 1.75
    true_hz = 0.65
    torch.manual_seed(2)
    psi = torch.randn(512, 1 << L, dtype=torch.complex64, device=device)
    psi = psi / psi.norm(dim=-1, keepdim=True)

    cases = [
        ("Critical + h_z (clean)", "unit_circle", 1.0, math.pi / 3.0, 1.0, 0.15, float("inf")),
        ("Critical + h_z (25 dB)", "unit_circle", 1.0, math.pi / 3.0, 1.0, 0.15, 25.0),
        ("Gapped   + h_z (clean)", "real", 2.0, 0.0, 1.05, 0.0, float("inf")),
        ("Gapped   + h_z (25 dB)", "real", 2.0, 0.0, 1.05, 0.0, 25.0),
    ]

    header = (
        f"{'Case':<24} | {'Delta (true->pred)':>20} | {'J (true->pred)':>16} | {'h_z (true->pred)':>18}"
    )
    print(header)
    print("-" * len(header))

    for label, mode, r_true, g_true, r_init, g_init, snr in cases:
        q_true = r_true * cmath.exp(1j * g_true)
        delta_true = (0.5 * (q_true + 1.0 / q_true)).real
        h_bond = build_pauli_xxz_bond(q=q_true, J=true_J, device=device, dtype=torch.complex64)
        with torch.no_grad():
            y = add_complex_noise(apply_xxz_matrix_free(psi, L, h_bond, h_z=true_hz), snr)

        model = QuantumPlanarXXZ(
            L=L, q_init_r=r_init, q_init_gamma=g_init, q_mode=mode, uniform_J=True, learn_hz=True
        ).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=0.05)
        for _ in range(400):
            opt.zero_grad()
            loss = (model(psi) - y).abs().pow(2).mean()
            loss.backward()
            opt.step()
            if xm is not None:
                xm.mark_step()  # type: ignore[attr-defined]
        sync_device(device, xm)

        q_l = model.q.detach().item()
        delta_l = (0.5 * (q_l + 1.0 / q_l)).real
        J_l = model.bond_couplings.detach().item()
        hz_l = model.h_z.detach().item()
        print(
            f"{label:<24} | {delta_true:7.3f} -> {delta_l:7.4f}  | "
            f"{true_J:5.2f} -> {J_l:6.3f}  | {true_hz:5.2f} -> {hz_l:7.4f}"
        )


def run_vectorized_mps_scaling(device: torch.device, xm: object | None) -> None:
    print("\n=== 4. Vectorized Batched-SVD MPS Scaling (Zero Python Loops Over L) ===")
    header = f"{'L':>4} | {'chi':>4} | {'Energy/site':>12} | {'Var (proxy)':>12} | {'Fwd+Bwd ms':>10}"
    print(header)
    print("-" * len(header))

    gamma = math.pi / 3.0
    h_bond = build_pauli_xxz_bond(q=cmath.exp(1j * gamma), J=1.0, device=device, dtype=torch.complex64)

    configs = [(12, 6), (24, 6), (50, 6), (100, 6), (50, 16)]
    if device.type == "cuda" or xm is not None:
        configs.append((50, 32))

    for L, chi in configs:
        torch.manual_seed(0)
        vqe = MPSQuantumPlanarVQE(
            L=L, depth=2, max_bond_dim=chi, q_init_gamma=gamma, q_mode="unit_circle"
        ).to(device)
        # Warmup
        e, var = vqe.energy(h_bond)
        e.backward()
        vqe.zero_grad()
        sync_device(device, xm)

        t0 = time.perf_counter()
        iters = 3
        for _ in range(iters):
            vqe.zero_grad()
            e, var = vqe.energy(h_bond)
            e.backward()
            sync_device(device, xm)
        ms = (time.perf_counter() - t0) * 1000.0 / iters
        print(f"{L:4d} | {chi:4d} | {e.item() / L:12.5f} | {var.item():12.3e} | {ms:10.1f}")


def main() -> None:
    device, xm = get_device()
    backend = "TPU (XLA)" if xm is not None else str(device)
    print(f"Device: {backend} | PyTorch: {torch.__version__}\n")
    run_noisy_snr_sweep(device, xm)
    run_random_init_basin(device, xm)
    run_joint_discovery(device, xm)
    run_vectorized_mps_scaling(device, xm)


if __name__ == "__main__":
    main()
