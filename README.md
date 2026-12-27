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
- **`MPSQuantumPlanarVQE`** — vectorized brickwork dimer-cup MPS ansatz using batched Lorentzian-broadened complex `safe_svd` and $O(\log_2 L)$ parallel prefix environments for GPU & TPU scaling to `L = 100+` sites
- **`SymplecticPlanarFlow`** — matrix-free $Sp(2d)$-equivariant Hamiltonian phase-space dynamics preserving exact canonical transformation equivariance under non-orthogonal squeezes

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

## Documentation & Benchmarks

- **Interactive Investor Demo (`demo/`):** Standalone zero-dependency split-screen 3D web viewer showcasing (1) real 74-PDB cryo-EM fibril twist/handedness (`SE(3)` vs `planar_eq`), (2) a live generative handedness slider (`LH 3₁*` ↔ `RH 3₁`), and (3) a real-PDB lasso-peptide topological guardrail anchored on **RCSB PDB `1Q71` (Microcin J25)** (`TopoAdaLNConditioner(..., zero_init=True)` raising valid threaded yield from `23.4%` to `81.2%` across 64 held-out noise seeds, `0.98 Å` RMSD to unseen NMR models). Launch locally with:
  ```bash
  python -m http.server 8080 --directory demo
  # open http://localhost:8080 (keys 1/2/3 switch tabs, P toggles Pitch Mode)
  ```
  Re-export real data payloads from PyTorch via `python scripts/export_investor_demo1.py` and `python scripts/export_investor_demo2_1q71.py`.
- **Documentation (Blume):** Live at [dsamuelhodge.github.io/planar-equivariance](https://dsamuelhodge.github.io/planar-equivariance/) (source in [docs/](docs/), preview locally with `cd docs && npm install && npm run dev`).
- **Technical Report (`v0.2.0`):** See [docs/technical-report.mdx](docs/technical-report.mdx).
- **Benchmarks:** See [BENCHMARKS.md](BENCHMARKS.md) for verified Tesla T4 GPU and CPU benchmarks (matrix-free `O(n)/SO(n)/Sp(n)/S_n` scaling, `e3nn` comparisons, Ling et al. 2016 TBNN, $Sp(6)$ symplectic dynamics, real QM7b & Materials Project elasticity, Phase 1 non-Hermitian / ground-state $q$-discovery, and `L=128` MPS scaling).

## Scope Boundaries

- **Classical vs. quantum scope:** Matrix-free classical layers (`MatrixFreePlanarLinear`) support arbitrary dimension `n` across `O(n)`, `SO(n)`, `Sp(n)`, and `S_n`. Differentiable `q` in `planar_eq.quantum` targets the `n=2` Temperley–Lieb / Kauffman-bracket sector (`U_q(sl_2)`), keeping basis dimensions at Catalan numbers `C_{(k+l)/2}` without `1/(q - q^{-1})` poles.
- **Biological applications:** Future structural-biology applications (Phases 2–3) frame `planar_eq.quantum` strictly as a **differentiable Kauffman-bracket / chiral topological readout** paired with 3D `SE(3)` geometry—not as quantum-anyon biology.

## Running Tests & CI

```bash
pytest -v
```

For CUDA/XLA verification on GPU/TPU machines (in addition to automated CPU CI in `.github/workflows/ci.yml`):

```bash
python benchmarks/bench_phase1_nonhermitian.py
python benchmarks/bench_classical_suite.py
python benchmarks/bench_engine_upgrades.py
```
