---
title: Classical Matrix-Free Engine
description: Matrix-free equivariant linear layers for O(n), SO(n), Sp(n), and S_n, plus CFD, symplectic, and molecular/materials modules.
---

# Classical Matrix-Free Engine (Track 1)

`MatrixFreePlanarLinear` executes equivariant linear maps between tensor-power spaces $(\mathbb{R}^n)^{\otimes l} \to (\mathbb{R}^n)^{\otimes k}$ using the diagrammatic factorization $\sigma_{\text{in}} \to \text{planar\_mult} \to \sigma_{\text{out}}$ (Pearce-Crump 2023; Pearce-Crump & Knottenbelt 2024) without materializing dense $n^{l+k}$ basis matrices.

## Supported Groups

| Group | Diagrammatic Algebra | Key Feature |
| :--- | :--- | :--- |
| `O(n)` | Brauer algebra | Full orthogonal symmetry including reflections ($\det R = \pm 1$) |
| `SO(n)` | Brauer–Grood algebra | Sparse `n!`-term Levi-Civita $\varepsilon$ contraction (never materializes $n^n$) |
| `Sp(n)` | Symplectic Brauer | Skew-symmetric bilinear form $J = \begin{pmatrix}0 & I \\ -I & 0\end{pmatrix}$ for even $n = 2d$ |
| `S_n` | Partition algebra | Set-partition blocks (bottom-only, cross, top-only) |

Pass `prune_syzygies=True` to automatically prune finite-$n$ linearly dependent diagrams via matrix-free randomized probes at initialization.

## Domain Modules

### 1. CFD Turbulence Closure (`planar_eq.cfd`)
`InvariantGatedPlanarClosure` maps strain-rate and rotation-rate tensors $(S, \Omega) \mapsto b_{ij}$ with:
- Automatic $O(3)$ invariant extraction (`4 -> 0`) and quadratic integrity basis (`2 -> 2`, `4 -> 2`)
- Exact symmetry, tracelessness, and **Lumley triangle realizability** eigenvalue projection (`soft_clip` or exact vectorized bisection `clip`)
- `torch.export` (`.pt2`) and ONNX export (`planar_eq.export`)

### 2. Symplectic Phase-Space Dynamics (`planar_eq.symplectic`)
`SymplecticPlanarFlow` learns $Sp(2d)$-equivariant Hamiltonian vector fields that remain strictly equivariant even under non-orthogonal canonical hyperbolic squeezes $S \in Sp(2d) \setminus O(2d)$, where both unconstrained MLPs and $O(2d)$ models break.

### 3. Molecular & Materials Tensor Properties (`planar_eq.molecular`)
- `CartesianPolarizabilityNet`: Predicts rank-2 polarizability $\alpha_{ij}$ and rank-3 hyperpolarizability $\beta_{ijk}$ on variable-size padded 3D molecules using pool-before-planar readouts.
- `CartesianElasticityMPNN`: 2-layer Cartesian message-passing network supporting exact periodic boundary conditions (`forward_periodic`) for stress $\sigma_{ij}$ and 4th-order elasticity $C_{ijkl}$.
