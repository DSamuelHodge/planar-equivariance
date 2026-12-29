"""Benchmarks for MatrixFreePlanarLinear vs dense compiled baseline and high-n stress test."""

import time

import torch
import torch.nn as nn

from planar_eq import MatrixFreePlanarLinear, apply_factorization, generate_basis
from planar_eq.domains.cfd import InvariantGatedPlanarClosure, sample_incompressible_flow_gradients


class DenseCompiledPlanarLinear(nn.Module):
    """Baseline that materializes (B_basis, n^l, n^k) operator matrices at __init__."""

    def __init__(self, in_order: int, out_order: int, in_channels: int, out_channels: int, dim_n: int = 3):
        super().__init__()
        self.dim_n = dim_n
        self.out_order = out_order
        basis = generate_basis(in_order, out_order, group="O(n)", dim_n=dim_n)
        in_dim = dim_n ** in_order
        out_dim = dim_n ** out_order
        eye_in = torch.eye(in_dim).reshape(in_dim, 1, *(dim_n,) * in_order)
        eye_n = torch.eye(dim_n)
        compiled = []
        with torch.no_grad():
            for fac in basis:
                op = apply_factorization(fac, eye_in, dim_n=dim_n, group="O(n)", eye=eye_n)
                compiled.append(op.reshape(in_dim, out_dim).T)
        self.register_buffer("basis_ops", torch.stack(compiled, dim=0))
        self.weight = nn.Parameter(torch.empty(len(basis), out_channels, in_channels))
        nn.init.normal_(self.weight, std=0.2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C = x.shape[:2]
        x_flat = x.reshape(B, C, -1)
        eff = torch.einsum("doi,djk->ojik", self.weight, self.basis_ops)
        out = torch.einsum("ojik,bik->boj", eff, x_flat)
        return out.reshape(B, -1, *(self.dim_n,) * self.out_order)


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()


def _time_fwd_bwd(fn, device: torch.device, warmup: int = 10, iters: int = 50) -> float:
    for _ in range(warmup):
        fn()
    _sync(device)
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    _sync(device)
    return (time.perf_counter() - t0) / iters * 1000.0


def main() -> None:
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | PyTorch: {torch.__version__}\n")

    # 1. Order 4 -> 2, n = 3 (CFD regime)
    x3 = torch.randn(1024, 4, 3, 3, 3, 3, device=device)
    dense_3 = DenseCompiledPlanarLinear(4, 2, 4, 4, dim_n=3).to(device)
    mf_3 = MatrixFreePlanarLinear(4, 2, 4, 4, dim_n=3, group="O(n)").to(device)
    mf_3.weight.data.copy_(dense_3.weight.data)

    with torch.no_grad():
        diff = (dense_3(x3) - mf_3(x3)).abs().max().item()

    t_dense = _time_fwd_bwd(
        lambda: (dense_3.zero_grad(set_to_none=True), dense_3(x3).pow(2).sum().backward()), device
    )
    t_mf = _time_fwd_bwd(
        lambda: (mf_3.zero_grad(set_to_none=True), mf_3(x3).pow(2).sum().backward()), device
    )
    print("=== 1. Order 4 -> 2 (n=3, B=1024, C=4, fwd+bwd) ===")
    print(f"Max numerical diff:        {diff:.2e}")
    print(f"DenseCompiledPlanarLinear: {t_dense:.2f} ms/step")
    print(f"MatrixFreePlanarLinear:    {t_mf:.2f} ms/step ({t_dense / t_mf:.2f}x speedup)\n")

    # 2. High-dimension stress test (n = 16, order 4 -> 2)
    n = 16
    in_dim, out_dim, n_basis = n ** 4, n ** 2, 15
    dense_eye_gb = (in_dim * in_dim * 4) / (1024 ** 3)
    dense_ops_gb = (n_basis * out_dim * in_dim * 4) / (1024 ** 3)

    layer_16 = MatrixFreePlanarLinear(4, 2, 2, 2, dim_n=n, group="O(n)").to(device)
    x16 = torch.randn(4, 2, n, n, n, n, device=device)
    t_16 = _time_fwd_bwd(
        lambda: (layer_16.zero_grad(set_to_none=True), layer_16(x16).pow(2).sum().backward()),
        device,
        warmup=3,
        iters=15,
    )
    op_mem_kb = (sum(p.numel() for p in layer_16.parameters()) + layer_16.eye.numel()) * 4 / 1024.0
    print(f"=== 2. High-Dimension Stress Test (n={n}, order 4 -> 2) ===")
    print(f"Dense basis_ops memory:    {dense_ops_gb:.2f} GB (+ {dense_eye_gb:.2f} GB eye_in -> OOM)")
    print(f"MatrixFree operator mem:   {op_mem_kb:.2f} KB (weights + 16x16 eye)")
    print(f"MatrixFree fwd+bwd time:   {t_16:.2f} ms/step\n")

    # 3. Full InvariantGatedPlanarClosure (TBNN with realizability)
    tbnn = InvariantGatedPlanarClosure(realizable=True).to(device)
    S, Omega = sample_incompressible_flow_gradients(1024, seed=7)
    S, Omega = S.to(device), Omega.to(device)
    t_tbnn = _time_fwd_bwd(
        lambda: (tbnn.zero_grad(set_to_none=True), tbnn(S, Omega).pow(2).sum().backward()),
        device,
        warmup=5,
        iters=30,
    )
    n_params = sum(p.numel() for p in tbnn.parameters())
    print("=== 3. InvariantGatedPlanarClosure (B=1024, realizable=True, fwd+bwd) ===")
    print(f"Parameters:                {n_params}")
    print(f"Time per step:             {t_tbnn:.2f} ms/step")


if __name__ == "__main__":
    main()
