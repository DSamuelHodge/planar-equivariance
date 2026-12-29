"""Track 1 benchmark: Native Cartesian 4th-order continuum mechanics (4->2 and 4->4)
across dimensions n = 3..12, plus optional head-to-head e3nn comparison at n = 3.

Supports CPU, CUDA GPU, and Google Cloud TPU (via torch_xla when available).
"""

from __future__ import annotations

import os
import time

import torch
import torch.nn as nn

from planar_eq.core.layers import MatrixFreePlanarLinear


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


def bench_cartesian_continuum(device: torch.device, xm: object | None) -> None:
    print("=== 1. Native Cartesian 4th-Order Continuum Maps (O(n), Matrix-Free) ===")
    header = f"{'Map':<8} | {'n':>3} | {'Basis':>5} | {'Params':>7} | {'Fwd+Bwd ms':>10} | {'Peak MB':>8}"
    print(header)
    print("-" * len(header))

    configs = [
        (4, 2, 3, 64),
        (4, 2, 4, 64),
        (4, 2, 6, 32),
        (4, 2, 8, 16),
        (4, 2, 12, 8),
        (4, 4, 3, 32),
        (4, 4, 4, 16),
    ]

    for l_in, k_out, n, B in configs:
        layer = MatrixFreePlanarLinear(
            in_order=l_in,
            out_order=k_out,
            in_channels=2,
            out_channels=2,
            dim_n=n,
            group="O(n)",
            prune_syzygies=(n <= 4 and l_in + k_out <= 6),
        ).to(device)
        x = torch.randn(B, 2, *([n] * l_in), device=device, requires_grad=True)

        # Warmup
        y = layer(x)
        y.pow(2).mean().backward()
        layer.zero_grad()
        x.grad = None
        sync_device(device, xm)

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        iters = 5
        t0 = time.perf_counter()
        for _ in range(iters):
            layer.zero_grad()
            x.grad = None
            y = layer(x)
            y.pow(2).mean().backward()
            sync_device(device, xm)
        ms = (time.perf_counter() - t0) * 1000.0 / iters
        peak_mb = (
            torch.cuda.max_memory_allocated(device) / (1024**2)
            if device.type == "cuda"
            else 0.0
        )
        n_params = sum(p.numel() for p in layer.parameters())
        print(
            f"{f'{l_in}->{k_out}':<8} | {n:3d} | {layer.num_basis:5d} | {n_params:7d} | {ms:10.2f} | {peak_mb:8.1f}"
        )


def bench_e3nn_comparison_n3(device: torch.device, xm: object | None) -> None:
    print("\n=== 2. Head-to-Head n=3 Elasticity Map (4->2, B=256, C=4): Cartesian vs e3nn ===")
    B, C = 256, 4
    x_cart = torch.randn(B, C, 3, 3, 3, 3, device=device, requires_grad=True)

    # MatrixFreePlanarLinear (native Cartesian)
    cart_layer = MatrixFreePlanarLinear(
        4, 2, C, C, dim_n=3, group="O(n)", prune_syzygies=True
    ).to(device)

    for _ in range(3):
        y = cart_layer(x_cart)
        y.pow(2).mean().backward()
        cart_layer.zero_grad()
        x_cart.grad = None
    sync_device(device, xm)

    iters = 20
    t0 = time.perf_counter()
    for _ in range(iters):
        cart_layer.zero_grad()
        x_cart.grad = None
        y = cart_layer(x_cart)
        y.pow(2).mean().backward()
        sync_device(device, xm)
    ms_cart = (time.perf_counter() - t0) * 1000.0 / iters
    params_cart = sum(p.numel() for p in cart_layer.parameters())
    print(f"  [planar-equivariance Cartesian 4->2] params={params_cart:5d} | fwd+bwd={ms_cart:.2f} ms")

    try:
        from e3nn import io as e3io  # type: ignore
        from e3nn import o3  # type: ignore
    except ImportError:
        print("  [e3nn] not installed (install with `pip install e3nn` in Colab to run head-to-head).")
        return

    # Spherical-harmonic pipeline: Cartesian (3,3,3,3) -> irreps via CartesianTensor -> o3.Linear -> Cartesian (3,3)
    ct_in = e3io.CartesianTensor("ijkl")
    ct_out = e3io.CartesianTensor("ij")
    irreps_in = o3.Irreps([(C * mul, ir) for mul, ir in ct_in])
    irreps_out = o3.Irreps([(C * mul, ir) for mul, ir in ct_out])
    e3_linear = o3.Linear(irreps_in, irreps_out).to(device)

    # Pre-cache change-of-basis matrices on device
    def e3_forward(x4: torch.Tensor) -> torch.Tensor:
        # x4: (B, C, 3, 3, 3, 3)
        ir_in = ct_in.from_cartesian(x4).reshape(B, -1)
        ir_out = e3_linear(ir_in).reshape(B, C, -1)
        return ct_out.to_cartesian(ir_out)

    for _ in range(3):
        y = e3_forward(x_cart)
        y.pow(2).mean().backward()
        e3_linear.zero_grad()
        x_cart.grad = None
    sync_device(device, xm)

    t0 = time.perf_counter()
    for _ in range(iters):
        e3_linear.zero_grad()
        x_cart.grad = None
        y = e3_forward(x_cart)
        y.pow(2).mean().backward()
        sync_device(device, xm)
    ms_e3 = (time.perf_counter() - t0) * 1000.0 / iters
    params_e3 = sum(p.numel() for p in e3_linear.parameters())
    print(f"  [e3nn CartesianTensor + o3.Linear  ] params={params_e3:5d} | fwd+bwd={ms_e3:.2f} ms")
    print(f"  Ratio (e3nn / planar-equivariance): {ms_e3 / ms_cart:.2f}x")


def main() -> None:
    device, xm = get_device()
    backend = "TPU (XLA)" if xm is not None else str(device)
    print(f"Device: {backend} | PyTorch: {torch.__version__}\n")
    bench_cartesian_continuum(device, xm)
    bench_e3nn_comparison_n3(device, xm)


if __name__ == "__main__":
    main()
