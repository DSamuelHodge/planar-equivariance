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

## Symmetry-Restricted Brauer Quotients & Cartesian STF Idempotents

For physical tensors living in symmetric subspaces (e.g., symmetric rank-2 stress or Voigt-symmetric 4th-order elasticity $C_{ijkl} = C_{jikl} = C_{ijlk} = C_{klij}$), `MatrixFreePlanarLinear` accepts optional $O(n)$-equivariant `in_symmetrizer` and `out_symmetrizer` hooks (such as `symmetrize_rank2`, `symmetrize_minor_rank4`, `symmetrize_voigt`, `project_stf_rank2`, `project_stf_rank4`). Matrix-free randomized probing then prunes the Brauer basis down to the **exact Schur’s lemma quotient dimension** (e.g., `4 -> 4` `O(3)` drops from `91` diagrams to `1` for `STF^4 -> Voigt`, `5` for `TotalSym^4 -> Voigt`, `9` for `Voigt -> Voigt`, and `11` for `MinorSym^4 -> Voigt`).

In parallel, `decompose_stf_rank2`, `decompose_stf_rank4`, `unit_vector_stf2`, and `unit_vector_stf4` decompose Cartesian tensors into mutually orthogonal $O(n)$ irreps (`0e ⊥ 2e ⊥ 4e`) directly via Brauer-trace idempotents—zero spherical harmonics or Clebsch–Gordan tables required.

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
