# planar-equivariance

A **matrix-free equivariant tensor engine** and **differentiable quantum-group symmetry toolkit** for PyTorch based on Pearce-Crump's diagrammatic factorization (`sigma_in -> planar_mult -> sigma_out`).

## Why `planar-equivariance`?

> **Other libraries make neural networks and simulators obey a symmetry you already know; `planar-equivariance` executes high-order Cartesian equivariance matrix-free across `O(n)/SO(n)/Sp(n)/S_n` and makes quantum-group symmetry `q` itself differentiable so models can discover it.**

- **vs. `e3nn` / `escnn` / `MACE`:** Those libraries specialize in 3D spherical-harmonic irreps (`SO(3)`/`E(3)`). When you need high-order **Cartesian** tensors or arbitrary `n` across `O(n)`, `SO(n)`, `Sp(n)`, and `S_n`, dense intertwiner bases blow up as $O(n^{l+k})$ (and Levi-Civita as $n^n$). Our matrix-free engine stays flat in VRAM across `n = 3..16`.
- **vs. `ITensor` / `TeNPy` / `PennyLane`:** Those tools excel at mature tensor-network/circuit simulation with **fixed** symmetry quantum numbers. `planar_eq.quantum` treats complex $q = e^{\log r + i\gamma}$ as a **learnable parameter inside the categorical primitives** (cups, caps, braidings, coproducts) so gradient descent can recover the hidden symmetry from data or energy minimization.

### Track 1 — Classical Matrix-Free Engine (`planar_eq`, `planar_eq.cfd`)

Supports exact equivariance without materializing dense `(n^l, n^k)` basis matrices:
- **`O(n)`** — Orthogonal group (Brauer algebra, full reflections $\det(R) = \pm 1$)
- **`SO(n)`** — Special orthogonal group (Brauer + sparse `n!`-term Levi-Civita $\varepsilon$ contraction, never materializing an $n^n$ tensor)
- **`Sp(n)`** — Symplectic group (Brauer with skew-symmetric bilinear form $J$)
- **`S_n`** — Symmetric group (set partition diagrams: bottom-only, cross, and top-only blocks)

Also includes a production-oriented **CFD Turbulence Closure (TBNN)** module (`planar_eq.cfd`) with:
- Automatic $O(3)$ scalar invariant extraction (`4 -> 0`) and tensor integrity basis (`2 -> 2`, `4 -> 2`)
- Symmetry, tracelessness, and **Lumley triangle realizability** eigenvalue projection (`soft_clip` & exact vectorized bisection `clip`)
- `McConkeyTurbulenceDataset` loader + synthetic incompressible nonlinear Pope generator
- PyTorch 2 `ExportedProgram` (`.pt2`) and ONNX export utilities (`planar_eq.export`)

### Track 2 — Differentiable `U_q(sl_2)` & Symmetry Discovery (`planar_eq.quantum`)

- **`build_uq_sl2_primitives(log_r, gamma)`** — differentiable `cap`, `cup`, `R_check`, `R_check_inv` for real gapped ($|\Delta| \ge 1$), unit-circle critical ($q = e^{i\gamma}, |\Delta| \le 1$), and general complex $q$
- **`QuantumPlanarLinear` / `QuantumPlanarNet`** — braided-planar `U_q(sl_2)`-equivariant layers and multi-layer residual networks with shared learnable complex `q`
- **`QuantumPlanarXXZ`** — learns $L$-site Pasquier–Saleur XXZ Hamiltonians and recovers hidden `q` across both critical and gapped phases
- **`MPSQuantumPlanarVQE`** — brickwork dimer-cup MPS ansatz using Lorentzian-broadened complex `safe_svd` that scales to `L = 50+` sites in $O(L \chi^3)$ time

## Quick Start

```python
import torch
from planar_eq import MatrixFreePlanarLinear
from planar_eq.cfd import InvariantGatedPlanarClosure

# Exact O(3)-equivariant (order 4 -> order 2) layer — matrix-free
layer = MatrixFreePlanarLinear(
    in_order=4, out_order=2, in_channels=4, out_channels=4, dim_n=3, group="O(n)"
)
x = torch.randn(16, 4, 3, 3, 3, 3)
y = layer(x)  # shape: (16, 4, 3, 3)

# CFD turbulence closure with O(3) frame indifference & realizability projection
tbnn = InvariantGatedPlanarClosure(realizable=True)
S = torch.randn(32, 3, 3)
S = 0.5 * (S + S.transpose(-2, -1))
S = S - S.diagonal(dim1=-2, dim2=-1).sum(-1, keepdim=True).unsqueeze(-1) / 3.0 * torch.eye(3)
Omega = 0.5 * (torch.randn(32, 3, 3) - torch.randn(32, 3, 3).transpose(-2, -1))
b = tbnn(S, Omega)  # strictly symmetric, traceless, realizable, O(3)-equivariant
```

## Benchmarks (Tesla T4 GPU, PyTorch `2.14.1+cu130`)

### Matrix-Free Scaling (`4 -> 2`, `C_in=C_out=2`, fwd+bwd)

| `n` | `B` | Dense ms | Dense MB | Matrix-Free ms | Matrix-Free MB |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 3 | 1024 | 1.00 | 17.2 | 1.46 | 19.6 |
| 4 | 256 | 1.00 | 17.5 | 1.70 | 17.7 |
| 6 | 64 | 1.01 | 28.1 | 1.48 | **17.4** |
| 8 | 16 | OOM | 79+ est. | **1.46** | **17.0** |
| 12 | 8 | OOM | 1,811+ est. | **1.48** | **18.2** |
| 16 | 4 | OOM | 17,344+ est. | **1.43** | **18.6** |

`torch.compile(InvariantGatedPlanarClosure)` (`realizable=True`, `B=1024`, fwd+bwd): **8.09 ms → 3.03 ms/step** (**2.67×** speedup over eager T4, **9.27×** faster than CPU).

### TBNN vs Baselines (`4096` train / `1024` in-dist / `512` extreme OOD)

| Model | Params | T4 Inference | In-Dist MSE | $O(3)$ Refl Err | Extreme OOD Lumley Violation |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Linear Eddy Viscosity | 1 | 0.17 ms | `2.341e-03` | `1.49e-08` | `31.8%` |
| Unconstrained MLP (`18-64-64-9`) | 5,961 | 0.69 ms | `1.169e-04` | `5.57e-02` | `99.6%` (`[-4.398, 5.885]`) |
| **`InvariantGatedPlanarClosure`** | **1,968** | **3.21 ms** | **`5.400e-07`** | **`2.16e-07`** | **`0.0%` (`[-0.333, 0.660]`)** |

## Running Tests & Benchmarks

```bash
pytest
python benchmarks/bench_matrix_free.py
python benchmarks/bench_tbnn_baselines.py
python benchmarks/bench_quantum.py
```
