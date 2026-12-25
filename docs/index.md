---
title: planar-equivariance
description: Matrix-free Cartesian equivariant tensor engine for O(n), SO(n), Sp(n), S_n and differentiable complex-q U_q(sl_2) symmetry discovery in PyTorch.
---

# `planar-equivariance`

> **Other libraries make neural networks and simulators obey a symmetry you already know; `planar-equivariance` executes high-order Cartesian equivariance matrix-free across `O(n)/SO(n)/Sp(n)/S_n` and makes quantum-group symmetry `q` itself differentiable so models can discover it.**

## Two Complementary Tracks

1. **[Classical Matrix-Free Engine](/classical-engine)** — Implements Pearce-Crump’s diagrammatic factorization (`sigma_in -> planar_mult -> sigma_out`) without materializing dense `(n^l, n^k)` intertwiners or `n^n` Levi-Civita tensors. Includes production-oriented modules for **CFD turbulence closures** (`InvariantGatedPlanarClosure`), **Hamiltonian phase-space dynamics** (`SymplecticPlanarFlow`), and **molecular/materials tensor properties** (`CartesianPolarizabilityNet`, `CartesianElasticityMPNN`).
2. **[Differentiable `U_q(sl_2)` & Quantum Symmetry Discovery](/quantum-symmetry)** — Parameterizes the braided ribbon primitives (`cap`, `cup`, `R_check`, `R_check_inv`) by continuous complex $q = e^{\log r + i\gamma}$, enabling gradient-based recovery of unknown spin-chain anisotropy $\Delta$ under noise and coupled with a zero-loop vectorized GPU/TPU MPS VQE (`L = 100+`).

## Installation

```bash
git clone https://github.com/DSamuelHodge/planar-equivariance.git
cd planar-equivariance
pip install -e .
```

## Quick Start

```python
import torch
from planar_eq import MatrixFreePlanarLinear
from planar_eq.quantum import QuantumPlanarXXZ

# Track 1: Matrix-free O(n) equivariant 4 -> 2 map
layer = MatrixFreePlanarLinear(
    in_order=4, out_order=2, in_channels=4, out_channels=4, dim_n=3, group="O(n)"
)
y = layer(torch.randn(16, 4, 3, 3, 3, 3))  # (16, 4, 3, 3)

# Track 2: Differentiable U_q(sl_2) XXZ model with learnable unit-circle q = exp(i * gamma)
xxz = QuantumPlanarXXZ(L=4, q_init_gamma=0.15, q_mode="unit_circle", uniform_J=True, learn_hz=True)
```

## Documentation Map

- [Classical Matrix-Free Engine](/classical-engine)
- [Differentiable `U_q(sl_2)` & MPS VQE](/quantum-symmetry)
- [Technical Report (v0.1.0)](/technical-report)
