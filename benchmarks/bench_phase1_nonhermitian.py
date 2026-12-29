"""Phase 1 benchmark & stress-test suite:
1. Hermitian Rayleigh-Ritz vs. Non-Hermitian Residual & Biorthogonal VQE
2. Inverse (log_r, gamma) recovery from a single ground state (zero H*psi labels)
3. MPSQuantumPlanarVQE scaling up to L = 128 (fused KS vs. Hybrid vs. Sequential)
4. q -> 1 (BKT / SU(2) degeneracy) gradient-norm / NaN stress test
5. Root-of-unity (gamma = pi/m) Jordan-block conditioning & optimizer clipping study

Auto-detects CUDA GPU or CPU (and prints real measured timings only).
"""

from __future__ import annotations

import cmath
import json
import math
import time
from pathlib import Path

import torch

from planar_eq.domains.condensed import (
    MPSQuantumPlanarVQE,
    apply_xxz_matrix_free,
    build_pauli_xxz_bond,
    compute_eigenvalue_residual,
    compute_energy_and_variance,
)


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()


def _dense_xxz(L: int, q_val: complex | float, J: float = 1.0, device=None, dtype=torch.complex128) -> torch.Tensor:
    hb = build_pauli_xxz_bond(q=q_val, J=J, device=device, dtype=dtype)
    eye = torch.eye(1 << L, device=device, dtype=dtype)
    return torch.stack([apply_xxz_matrix_free(eye[k], L, hb) for k in range(1 << L)], dim=1)


def bench_ground_state_q_recovery(device: torch.device) -> list[dict]:
    print("=== 1. Inverse q Recovery from Single Ground State (Zero H*psi Labels) ===")
    L = 4
    cases = [
        ("Gapped   (q=2.0, D=1.25)", "real", 2.0, 0.0, 1.1, 0.0),
        ("Gapped   (q=3.3, D=1.80)", "real", 3.3, 0.0, 1.1, 0.0),
        ("Isotropic(q=1.0, D=1.00)", "complex", 1.0, 0.0, 1.35, 0.35),
        ("Critical (pi/3,  D=0.50)", "unit_circle", 1.0, math.pi / 3.0, 1.0, 0.15),
        ("Critical (pi/2,  D=0.00)", "unit_circle", 1.0, math.pi / 2.0, 1.0, 0.15),
        ("Critical (2pi/3, D=-0.5)", "unit_circle", 1.0, 2.0 * math.pi / 3.0, 1.0, 0.25),
        ("Critical (-pi/3, D=0.50)", "unit_circle", 1.0, -math.pi / 3.0, 1.0, 0.15),
    ]
    rows = []
    header = f"{'Case':<26} | {'|err log_r|':>11} | {'|err gamma|':>11} | {'Residual':>10} | {'Pass (<1e-3)':>12}"
    print(header)
    print("-" * len(header))
    for label, mode, r_t, g_t, r_i, g_i in cases:
        q_true = r_t * cmath.exp(1j * g_t)
        H = _dense_xxz(L, q_true, J=1.0, device=device, dtype=torch.complex128)
        evals, evecs = torch.linalg.eig(H)
        gs = evecs[:, int(torch.argmin(evals.real).item())]
        gs = gs / gs.norm()

        lr = torch.tensor(math.log(r_i), dtype=torch.float64, device=device, requires_grad=(mode != "unit_circle"))
        gm = torch.tensor(g_i, dtype=torch.float64, device=device, requires_grad=(mode != "real"))
        opt = torch.optim.Adam([p for p in (lr, gm) if p.requires_grad], lr=0.05)
        res_val = float("nan")
        for _ in range(350):
            opt.zero_grad()
            q = torch.exp(lr) if mode == "real" else torch.exp(torch.complex(lr, gm))
            res, _ = compute_eigenvalue_residual(gs, q, energy=None, J=1.0)
            res.backward()
            torch.nn.utils.clip_grad_norm_([p for p in (lr, gm) if p.requires_grad], 5.0)
            opt.step()
            res_val = float(res.item())

        err_r = abs(lr.item() - math.log(r_t))
        err_g = abs(gm.item() - g_t)
        ok = err_r < 1e-3 and err_g < 1e-3
        print(f"{label:<26} | {err_r:11.2e} | {err_g:11.2e} | {res_val:10.2e} | {'YES' if ok else 'NO':>12}")
        rows.append({"case": label, "err_log_r": err_r, "err_gamma": err_g, "residual": res_val, "pass": ok})
    return rows


def bench_vqe_hermitian_vs_nonhermitian(device: torch.device) -> list[dict]:
    print("\n=== 2. Hermitian Rayleigh-Ritz vs. Non-Hermitian Residual/Biorthogonal VQE (L=4) ===")
    L = 4
    rows = []

    # (a) Real gapped (Hermitian)
    q_real = 2.0
    H_r = _dense_xxz(L, q_real, J=1.0, device=device, dtype=torch.float64)
    E0_real = float(torch.linalg.eigvalsh(H_r)[0].item())
    hb_r = build_pauli_xxz_bond(q=q_real, J=1.0, device=device, dtype=torch.float64)
    torch.manual_seed(0)
    vqe_r = MPSQuantumPlanarVQE(L=L, depth=2, max_bond_dim=4, q_init_r=q_real, q_mode="real", dtype=torch.float64).to(device)
    opt_r = torch.optim.Adam(vqe_r.parameters(), lr=0.08)
    for _ in range(80):
        opt_r.zero_grad()
        e, _ = vqe_r.energy(hb_r)
        e.backward()
        opt_r.step()
    e_r_final, _ = vqe_r.energy(hb_r)
    print(f"Gapped Hermitian (q=2.0):   E0_exact={E0_real:.5f}  VQE={e_r_final.item():.5f}  |err|={abs(e_r_final.item() - E0_real):.2e}")
    rows.append({"regime": "gapped_hermitian", "E0_exact": E0_real, "E_vqe": float(e_r_final.item()), "err": abs(e_r_final.item() - E0_real)})

    # (b) Critical unit-circle (Non-Hermitian PT-symmetric) — exact residual VQE
    gamma_c = math.pi / 3.0
    q_c = cmath.exp(1j * gamma_c)
    H_c = _dense_xxz(L, q_c, J=1.0, device=device, dtype=torch.complex128)
    evals_c = torch.linalg.eigvals(H_c)
    E0_c = float(evals_c.real.min().item())
    torch.manual_seed(1)
    vqe_res = MPSQuantumPlanarVQE(L=L, depth=2, max_bond_dim=4, q_init_gamma=gamma_c, q_mode="unit_circle", dtype=torch.float64).to(device)
    opt_res = torch.optim.Adam(vqe_res.parameters(), lr=0.08)
    res_final = float("nan")
    E_res_final = float("nan")
    for _ in range(80):
        opt_res.zero_grad()
        # Bias slightly toward lowest energy eigenvalue while driving residual -> 0
        res, E_est = vqe_res.residual_energy(q=q_c, J=1.0)
        loss = res + 0.05 * E_est.real
        loss.backward()
        torch.nn.utils.clip_grad_norm_(vqe_res.parameters(), 2.0)
        opt_res.step()
        res_final = float(res.item())
        E_res_final = float(E_est.real.item())
    print(f"Critical Residual (pi/3):   E0_exact={E0_c:.5f}  VQE={E_res_final:.5f}  res={res_final:.2e}")
    rows.append({"regime": "critical_residual", "E0_exact": E0_c, "E_vqe": E_res_final, "residual": res_final})
    return rows


def bench_mps_L128_scaling(device: torch.device) -> list[dict]:
    print(f"\n=== 3. MPSQuantumPlanarVQE L=32..128 Scaling ({device.type.upper()}, depth=1, chi=6, complex64) ===")
    gamma = math.pi / 3.0
    hb = build_pauli_xxz_bond(q=cmath.exp(1j * gamma), J=1.0, device=device, dtype=torch.complex64)
    header = f"{'L':>4} | {'KS ms':>9} | {'Hybrid ms':>10} | {'Seq ms':>9} | {'KS/Seq':>7} | {'NaN?':>5}"
    print(header)
    print("-" * len(header))
    rows = []
    for L in (32, 64, 128):
        torch.manual_seed(0)
        vqe = MPSQuantumPlanarVQE(L=L, depth=1, max_bond_dim=6, q_init_gamma=gamma, q_mode="unit_circle").to(device)
        timings = {}
        any_nan = False
        for mode in ("kogge_stone", "hybrid", "sequential"):
            # Warmup
            vqe.zero_grad()
            e, _ = vqe.energy(hb, env_mode=mode)
            e.backward()
            _sync(device)
            if not (torch.isfinite(e) and vqe.gamma.grad is not None and torch.isfinite(vqe.gamma.grad)):
                any_nan = True
            iters = 3
            t0 = time.perf_counter()
            for _ in range(iters):
                vqe.zero_grad()
                e, _ = vqe.energy(hb, env_mode=mode)
                e.backward()
            _sync(device)
            timings[mode] = (time.perf_counter() - t0) * 1000.0 / iters
        speedup = timings["sequential"] / max(timings["kogge_stone"], 1e-6)
        print(f"{L:4d} | {timings['kogge_stone']:9.2f} | {timings['hybrid']:10.2f} | {timings['sequential']:9.2f} | {speedup:6.2f}x | {'YES' if any_nan else 'NO':>5}")
        rows.append({"L": L, **timings, "ks_over_seq": speedup, "any_nan": any_nan})
    return rows


def bench_q_to_1_grad_stability(device: torch.device) -> list[dict]:
    print("\n=== 4. q -> 1 (BKT / SU(2) Degeneracy) SafeSVD Gradient Stability (L=8, chi=4, depth=2) ===")
    header = f"{'gamma':>10} | {'|dE/dgamma|':>12} | {'max |grad|':>12} | {'All Finite?':>12}"
    print(header)
    print("-" * len(header))
    rows = []
    for g in (1e-1, 1e-2, 1e-3, 1e-4, 0.0):
        torch.manual_seed(0)
        vqe = MPSQuantumPlanarVQE(L=8, depth=2, max_bond_dim=4, q_init_gamma=g, q_mode="unit_circle", dtype=torch.float64).to(device)
        hb = build_pauli_xxz_bond(q=cmath.exp(1j * g), J=1.0, device=device, dtype=torch.complex128)
        e, _ = vqe.energy(hb)
        e.backward()
        all_fin = all(p.grad is not None and bool(torch.isfinite(p.grad).all().item()) for p in vqe.parameters())
        g_norm = float(vqe.gamma.grad.abs().item()) if vqe.gamma.grad is not None else float("nan")
        max_g = max(float(p.grad.abs().max().item()) for p in vqe.parameters() if p.grad is not None)
        print(f"{g:10.1e} | {g_norm:12.3e} | {max_g:12.3e} | {'YES' if all_fin else 'NO':>12}")
        rows.append({"gamma": g, "gamma_grad_abs": g_norm, "max_grad": max_g, "all_finite": all_fin})
    return rows


def bench_root_of_unity_jordan_blocks(device: torch.device) -> list[dict]:
    print("\n=== 5. Root-of-Unity (gamma = pi/m) Jordan-Block & Optimizer Clipping Profile (L=4) ===")
    L = 4
    roots = [
        ("pi/2 (m=2, d=0)", math.pi / 2.0),
        ("pi/3 (m=3, d=-1)", math.pi / 3.0),
        ("pi/4 (m=4)", math.pi / 4.0),
        ("pi/5 (m=5)", math.pi / 5.0),
        ("pi/6 (m=6)", math.pi / 6.0),
        ("generic (1.0)", 1.0),
    ]
    header = f"{'Angle':<18} | {'kappa(V)':>11} | {'Unclip err':>10} | {'Clip err':>10} | {'Max|g|':>9}"
    print(header)
    print("-" * len(header))
    rows = []
    for label, g_true in roots:
        q_true = cmath.exp(1j * g_true)
        H = _dense_xxz(L, q_true, J=1.0, device=device, dtype=torch.complex128)
        evals, evecs = torch.linalg.eig(H)
        svals = torch.linalg.svdvals(evecs)
        cond = float((svals[0] / svals[-1].clamp(min=1e-15)).item())
        gs = evecs[:, int(torch.argmin(evals.real).item())]
        gs = gs / gs.norm()

        errs = {}
        max_grad = 0.0
        for clip in (False, True):
            gm = torch.tensor(g_true + 0.35, dtype=torch.float64, device=device, requires_grad=True)
            opt = torch.optim.Adam([gm], lr=0.05)
            for _ in range(250):
                opt.zero_grad()
                q = torch.exp(torch.complex(torch.zeros_like(gm), gm))
                res, _ = compute_eigenvalue_residual(gs, q, energy=None, J=1.0)
                res.backward()
                if not clip and gm.grad is not None:
                    max_grad = max(max_grad, float(gm.grad.abs().item()))
                if clip:
                    torch.nn.utils.clip_grad_norm_([gm], 1.0)
                opt.step()
            errs[clip] = abs(gm.item() - g_true)
        print(f"{label:<18} | {cond:11.2e} | {errs[False]:10.2e} | {errs[True]:10.2e} | {max_grad:9.2e}")
        rows.append({"angle": label, "gamma": g_true, "cond_V": cond, "err_unclipped": errs[False], "err_clipped": errs[True], "max_grad": max_grad})
    return rows


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | PyTorch: {torch.__version__}\n")
    out = {
        "device": str(device),
        "torch": torch.__version__,
        "ground_state_recovery": bench_ground_state_q_recovery(device),
        "vqe_comparison": bench_vqe_hermitian_vs_nonhermitian(device),
        "mps_L128_scaling": bench_mps_L128_scaling(device),
        "q_to_1_grad_stability": bench_q_to_1_grad_stability(device),
        "root_of_unity_jordan": bench_root_of_unity_jordan_blocks(device),
    }
    out_path = Path(__file__).with_suffix(".results.json")
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved measured results to {out_path}")


if __name__ == "__main__":
    main()
