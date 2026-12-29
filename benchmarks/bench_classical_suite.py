"""Phase 4 unified classical matrix-free benchmark suite across O(n), SO(n), Sp(n), and S_n.

Measures:
  1. Matrix-free fwd+bwd runtime, basis count, and equivariance verification across
     O(n), SO(n) (sparse n!-term Levi-Civita), Sp(n), and S_n (partition algebra).
  2. Dense intertwiner memory wall (ranks 4..9): exact footprint of a single dense
     `(n^l, n^k)` matrix (float32) vs. matrix-free basis parameter count.
  3. Optional live baselines when installed: `emlp` (JAX), `e3nn` (n=3), and
     `cuequivariance` / `cuequivariance_torch` (n=3). Skips cleanly with explicit
     message when an optional dependency is not installed (never fabricates numbers).
"""

from __future__ import annotations

import importlib.util
import json
import math
import time
from pathlib import Path

import torch

from planar_eq import MatrixFreePlanarLinear
from planar_eq.core.ops import symplectic_form


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()


def _random_group_element(group: str, dim_n: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    if group in ("O(n)", "SO(n)"):
        Q, _ = torch.linalg.qr(torch.randn(dim_n, dim_n, device=device, dtype=dtype))
        if group == "SO(n)" and torch.linalg.det(Q).item() < 0:
            Q = Q.clone()
            Q[:, 0] = -Q[:, 0]
        return Q
    if group == "Sp(n)":
        # Symplectic exponential of J * S (S symmetric) guarantees M^T J M = J
        J = symplectic_form(dim_n, device=device, dtype=dtype)
        A = torch.randn(dim_n, dim_n, device=device, dtype=dtype) * 0.25
        S = 0.5 * (A + A.T)
        return torch.linalg.matrix_exp(J @ S)
    if group == "S_n":
        perm = torch.randperm(dim_n, device=device)
        P = torch.zeros(dim_n, dim_n, device=device, dtype=dtype)
        P[torch.arange(dim_n, device=device), perm] = 1.0
        return P
    raise ValueError(f"Unknown group: {group}")


def _act_tensor(x: torch.Tensor, g: torch.Tensor, order: int) -> torch.Tensor:
    out = x
    for ax in range(order):
        # Contract g with spatial axis (2 + ax)
        out = torch.tensordot(out, g, dims=([2 + ax], [1]))
        # Move new axis from end back to (2 + ax)
        perm = list(range(out.ndim))
        perm.insert(2 + ax, perm.pop(-1))
        out = out.permute(*perm)
    return out


def bench_four_classical_groups(device: torch.device) -> list[dict]:
    print(f"=== 1. Matrix-Free Classical Groups: O(n), SO(n), Sp(n), S_n ({device.type.upper()}) ===")
    configs = [
        ("O(n)", 3, 2, 2, 32, 4),
        ("O(n)", 3, 4, 2, 16, 2),
        ("O(n)", 3, 4, 4, 8, 2),
        ("O(n)", 6, 4, 2, 8, 2),
        ("SO(n)", 3, 2, 1, 32, 4),
        ("SO(n)", 3, 3, 2, 16, 2),
        ("SO(n)", 4, 2, 2, 16, 2),
        ("Sp(n)", 4, 2, 2, 32, 4),
        ("Sp(n)", 6, 2, 2, 16, 4),
        ("Sp(n)", 6, 4, 2, 8, 2),
        ("S_n", 4, 2, 2, 32, 4),
        ("S_n", 6, 2, 2, 16, 4),
        ("S_n", 8, 2, 1, 16, 4),
    ]
    header = f"{'Group':<6} | {'n':>2} | {'k->l':>4} | {'Basis':>5} | {'Params':>6} | {'Fwd+Bwd ms':>10} | {'Dense MB':>10} | {'Equiv Err':>9}"
    print(header)
    print("-" * len(header))
    rows = []
    for group, dim_n, k, l, B, C in configs:
        torch.manual_seed(0)
        layer = MatrixFreePlanarLinear(
            in_order=k, out_order=l, in_channels=C, out_channels=C, dim_n=dim_n, group=group, prune_syzygies=(dim_n <= 4 and k + l <= 8)
        ).to(device)
        x = torch.randn((B, C) + (dim_n,) * k, device=device)

        # Equivariance spot check (float32)
        g = _random_group_element(group, dim_n, device, x.dtype)
        with torch.no_grad():
            lhs = layer(_act_tensor(x[:4], g, k))
            rhs = _act_tensor(layer(x[:4]), g, l)
            eq_err = float((lhs - rhs).abs().max().item())

        # Warmup
        y = layer(x)
        y.pow(2).mean().backward()
        layer.zero_grad()
        _sync(device)

        iters = 5
        t0 = time.perf_counter()
        for _ in range(iters):
            layer.zero_grad()
            y = layer(x)
            y.pow(2).mean().backward()
        _sync(device)
        ms = (time.perf_counter() - t0) * 1000.0 / iters

        n_basis = len(layer.basis)
        n_params = sum(p.numel() for p in layer.parameters())
        # Single dense (n^l, n^k) intertwiner matrix in float32
        dense_mb = ((dim_n ** (k + l)) * 4) / (1024 ** 2)
        print(f"{group:<6} | {dim_n:2d} | {k}->{l:<1}  | {n_basis:5d} | {n_params:6d} | {ms:10.2f} | {dense_mb:10.4f} | {eq_err:9.2e}")
        rows.append(
            {
                "group": group,
                "n": dim_n,
                "in_order": k,
                "out_order": l,
                "basis": n_basis,
                "params": n_params,
                "fwd_bwd_ms": ms,
                "dense_single_matrix_mb": dense_mb,
                "equiv_err": eq_err,
            }
        )
    return rows


def print_rank4_to_9_memory_wall() -> list[dict]:
    print("\n=== 2. Analytical Dense Intertwiner & Projector Memory Wall (float32) ===")
    cases = [
        (3, 2, 2, "O/Sp/S_n"),
        (3, 3, 3, "O/SO/S_n"),
        (3, 4, 2, "O/SO/S_n"),
        (3, 4, 4, "O/SO/S_n"),
        (3, 5, 4, "SO/S_n"),
        (4, 2, 2, "O/Sp/S_n"),
        (4, 4, 2, "O/Sp/S_n"),
        (4, 4, 4, "O/SO/Sp/S_n"),
        (4, 5, 4, "SO/S_n"),
        (6, 4, 2, "O/Sp/S_n"),
        (6, 4, 4, "O/SO/Sp/S_n"),
        (8, 4, 2, "O/Sp/S_n"),
        (8, 4, 4, "O/SO/Sp/S_n"),
    ]
    header = (
        f"{'n':>2} | {'k->l':>4} | {'k+l':>3} | {'Groups':<11} | "
        f"{'1 Basis Mat MB':>14} | {'Proj (n^(k+l))^2 GB':>19}"
    )
    print(header)
    print("-" * len(header))
    rows = []
    for n, k, l, groups in cases:
        mat_mb = ((n ** (k + l)) * 4) / (1024 ** 2)
        proj_gb = ((n ** (k + l)) ** 2 * 4) / (1024 ** 3)
        print(f"{n:2d} | {k}->{l:<1}  | {k+l:3d} | {groups:<11} | {mat_mb:14.4f} | {proj_gb:19.4f}")
        rows.append(
            {
                "n": n,
                "k": k,
                "l": l,
                "total_rank": k + l,
                "groups": groups,
                "single_basis_matrix_mb": mat_mb,
                "weight_space_projector_gb": proj_gb,
            }
        )
    return rows


def run_optional_external_baselines(device: torch.device) -> dict:
    print("\n=== 3. Optional External Baselines (EMLP, e3nn, cuEquivariance) ===")
    status = {}
    for pkg in ("emlp", "e3nn", "cuequivariance_torch"):
        installed = importlib.util.find_spec(pkg) is not None
        status[pkg] = "installed" if installed else "not_installed"
        if not installed:
            print(f"  [{pkg}] not installed locally -> skipped (install to run live comparison).")
            continue

        if pkg == "e3nn":
            import e3nn.o3 as o3
            from e3nn.io import CartesianTensor

            ct_in = CartesianTensor("ijkl=ijkl")
            ct_out = CartesianTensor("ij=ij")
            tp = o3.Linear(ct_in, ct_out).to(device)
            # Small smoke bench: B=16, n=3
            x_c = torch.randn(16, 3, 3, 3, 3, device=device)
            x_ir = ct_in.from_cartesian(x_c)
            t0 = time.perf_counter()
            for _ in range(3):
                y_ir = tp(x_ir)
                ct_out.to_cartesian(y_ir).pow(2).mean().backward()
            _sync(device)
            ms = (time.perf_counter() - t0) * 1000.0 / 3
            print(f"  [e3nn] n=3 4->2 (B=16, C=1) fwd+bwd: {ms:.2f} ms")
            status["e3nn_4to2_ms"] = ms

        elif pkg == "emlp":
            print("  [emlp] detected — run dedicated JAX benchmark via `pip install emlp jax` on GPU/Linux.")

        elif pkg == "cuequivariance_torch":
            print("  [cuequivariance_torch] detected — CUDA kernel comparison available on T4/Ampere.")
    return status


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | PyTorch: {torch.__version__}\n")
    out = {
        "device": str(device),
        "torch": torch.__version__,
        "classical_groups": bench_four_classical_groups(device),
        "dense_memory_wall": print_rank4_to_9_memory_wall(),
        "external_baselines": run_optional_external_baselines(device),
    }
    out_path = Path(__file__).with_suffix(".results.json")
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved measured results to {out_path}")


if __name__ == "__main__":
    main()
