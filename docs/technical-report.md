---
title: Technical Report (v0.1.0)
description: Matrix-Free Cartesian Equivariance Across O(n), SO(n), Sp(n), S_n and Differentiable Complex-q U_q(sl_2) Symmetry Discovery.
---

# Matrix-Free Cartesian Equivariance and Differentiable $U_q(\mathfrak{sl}_2)$ Symmetry Discovery

**Version:** `v0.1.0` Technical Report  
**Repository:** [github.com/DSamuelHodge/planar-equivariance](https://github.com/DSamuelHodge/planar-equivariance)

---

## Abstract

We present `planar-equivariance`, a PyTorch library uniting two complementary capabilities: (1) a **matrix-free Cartesian equivariant tensor engine** for the classical groups $O(n)$, $SO(n)$, $Sp(n)$, and $S_n$ built on Pearce-Crump’s diagrammatic factorization $\sigma_{\text{in}} \to \text{planar\_mult} \to \sigma_{\text{out}}$, and (2) a **differentiable quantum-group symmetry module** for the Drinfeld–Jimbo enveloping algebra $U_q(\mathfrak{sl}_2)$ in which the continuous deformation parameter $q = e^{\log r + i\gamma}$ is itself optimized via reverse-mode automatic differentiation inside the categorical primitives (`cap`, `cup`, $\check{R}$, $\check{R}^{-1}$).

On an NVIDIA Tesla T4 GPU, our matrix-free engine maintains flat memory (`17–22 MB`) and latency (`1.4–3.6 ms`) for 4th-order Cartesian maps across $n = 3 \ldots 16$ where dense intertwiners OOM by $n = 8$, and executes an identical 240-parameter $n=3$ elasticity map (`4 -> 2`) **94.6× faster** than `e3nn` (`CartesianTensor` + `o3.Linear`). Wrapped in end-to-end physics architectures, our engine outperforms a realizable Ling et al. (2016) TBNN on CFD turbulence closures (**9.4× lower in-dist MSE**, **3.1× lower extreme-OOD MSE**), preserves exact canonical equivariance under non-orthogonal $Sp(6) \setminus O(6)$ hyperbolic squeezes (**71× lower 100-step rollout MSE**), and beats `e3nn` on **both real-data chemistry and materials benchmarks**: **QM7b LR-CCSD molecular polarizabilities** (**3.3–7.0× faster**, lower VRAM, lower RMSE/MAE) and **63-element Materials Project 4th-order elastic tensors** (**4.6× faster**, `R² = 0.8028`, MAE `5.35 GPa`, Voigt $K_V$ MAE `10.91 GPa` via symmetry-restricted Brauer-quotient pruning, Cartesian STF idempotents, and continuum-exact $1/V$ intensive pooling). On the quantum side, gradient descent recovers hidden XXZ anisotropy $\Delta = \frac{1}{2}(q + q^{-1})$ across both critical ($|q|=1$) and gapped ($q \in \mathbb{R}$) phases—under 10–40 dB noise, from 8/8 distant initializations, and jointly with unknown couplings $(J, h_z)$—while a zero-loop batched-SVD MPS VQE with $O(\log_2 L)$ Kogge–Stone parallel prefix environments scales nearly flat on GPU from $L=12$ (`37.6 ms`) to $L=100$ (`43.4 ms`, **15.1× faster** than sequential loops at $L=50$).

---

## 1. Motivation & Contribution Boundaries

To state our contributions cleanly without overclaiming:

- **Inherited classical theory:** The spanning sets (Brauer, Brauer–Grood, and partition algebras) and the $\sigma_{\text{in}} \to \text{planar\_mult} \to \sigma_{\text{out}}$ factorization are due to Pearce-Crump (2023) and Pearce-Crump & Knottenbelt (2024).
- **Distinction from Pearce-Crump (ICML 2025, CMQG-ENN):** Pearce-Crump (arXiv:2311.06358) uses Woronowicz’s Tannaka–Krein duality to characterize fixed equivariant linear layers for *easy* compact matrix quantum groups governed by unweighted set-partition categories ($O_n^+, S_n^+, H_n^+, B_n^+$). Our `planar_eq.quantum` operates in a distinct algebraic setting—the **Drinfeld–Jimbo / Pasquier–Saleur $U_q(\mathfrak{sl}_2)$ braided ribbon (Temperley–Lieb) category**—and treats $q = e^{\log r + i\gamma}$ as a **differentiable, learnable parameter**.
- **Distinction from classical symmetry discovery:** Frameworks such as Augerino (Benton et al., 2020) and LieGAN (Yang et al., 2023) learn classical Lie-group or affine symmetries via augmentation distributions or adversarial generators. Here, gradient descent directly optimizes a non-commutative quantum-group deformation parameter $q$ inside categorical primitives.
- **Lineage of `SafeSVD`:** Our degenerate-spectrum SVD stabilization is not a new mathematical method; it is a batched, zero-in-place (GPU & TPU/XLA-safe) PyTorch implementation of **Liao et al. (PRX 2019)** Lorentzian broadening ($1/x \to x / (x^2 + \epsilon)$) combined with **Wan & Zhang (2019)** complex SVD adjoints (omitting the diagonal phase-gauge term, which is exact for all gauge-invariant losses such as energies, variances, and $|\cdot|^2$ norms).

**Our core contributions are:**
1. **Production-grade matrix-free Cartesian engine** across $O(n)$, $SO(n)$, $Sp(n)$, and $S_n$ with automatic finite-$n$ syzygy pruning, sparse $n!$-term Levi-Civita contraction, and `.pt2`/ONNX export.
2. **Differentiable complex-$q$ $U_q(\mathfrak{sl}_2)$ primitives & symmetry discovery**, validated under noise, distant initializations, and symmetry-breaking longitudinal fields.
3. **Zero-loop GPU/TPU-vectorized MPS VQE**, replacing sequential $O(L)$ Python brickwork loops with batched `safe_svd` and log-scaled $O(\log_2 L)$ Kogge–Stone parallel prefix scans.
4. **End-to-end physics architectures & honest real-data comparisons** against Ling et al. (2016) TBNN and `e3nn` on CFD, symplectic dynamics, QM7b polarizabilities, and Materials Project elasticity.

---

## 2. Architecture & Systems Design

### 2.1 Matrix-Free Classical Execution (`planar_eq`)
Each basis diagram $\pi$ is factorized into input permutation $\sigma_{\text{in}}$, a planar core (`planar_mult`: adjacent contractions, $\varepsilon$-contractions, or partition merges/splits), and output permutation $\sigma_{\text{out}}$. Tensors remain in `(B, C, *spatial)` layout without ever materializing dense $(n^l, n^k)$ intertwiner matrices. For $SO(n)$, Levi-Civita contractions sum over precomputed sparse `n!`-term index/sign tuples rather than dense $n^n$ arrays.

### 2.2 Pool-Before-Planar Optimization for Molecular & Materials Tensors
For global tensor properties (polarizability $\alpha_{ij}$, hyperpolarizability $\beta_{ijk}$, crystal stress $\sigma_{ij}$, elasticity $C_{ijkl}$), linearity of `MatrixFreePlanarLinear` implies:

$$\sum_{a=1}^N \mathcal{L}\big(g_a(\text{inv}_a)\, T_a\big) \equiv \mathcal{L}\!\left(\sum_{a=1}^N g_a(\text{inv}_a)\, T_a\right).$$

Applying per-atom nonlinear invariant gating $g_a$ and pooling over atoms *before* executing high-rank planar readouts (`3->3`, `4->2`, `4->4`) reduces activation VRAM by $N\times$ (e.g., `610 MB → 70.9 MB` on 4th-order elasticity) with zero loss of equivariant expressivity.

### 2.3 Differentiable $U_q(\mathfrak{sl}_2)$ & Batched-SVD Parallel-Scan MPS
From trainable scalars $(\log r, \gamma)$, we construct $q = e^{\log r + i\gamma}$, $A = q^{1/2}$, and exact `cap`, `cup`, and Kauffman braiding operators $\check{R} = A I + A^{-1} U_{\text{TL}}$, $\check{R}^{-1} = A^{-1} I + A U_{\text{TL}}$ without host-device `.item()` syncs. In `MPSQuantumPlanarVQE`, the entire open-boundary chain is stored as a static-shape tensor `(L, chi, 2, chi)`. Each brickwork depth applies all `L // 2` even bonds in one batched `safe_svd` and all `L // 2 - 1` odd bonds in one batched `safe_svd`. For $\chi \le 8$, left/right overlap environments are computed via log-scaled Kogge–Stone parallel prefix/suffix scans in $\lceil \log_2 L \rceil$ batched `bmm` calls (preventing underflow/overflow at arbitrary $L$); for $\chi > 8$, normalized $O(L \chi^3)$ scans avoid $O(\chi^6)$ transfer-matrix scaling.

---

## 3. Empirical Summary (NVIDIA Tesla T4, PyTorch `2.14.1+cu130`)

Full tables and reproduction commands are maintained in `BENCHMARKS.md`. Key highlights:

| Benchmark | Key Result |
| :--- | :--- |
| **Matrix-free `O(n)` `4 -> 2` ($n=3\ldots16$)** | Flat `1.43–1.70 ms`, `17.0–19.6 MB` VRAM; dense OOMs at $n \ge 8$. |
| **Pure $n=3$ elasticity `4 -> 2` vs. `e3nn`** | Same 240-param space: `3.41 ms` vs. `322.32 ms` (**94.6× faster**). |
| **CFD closure vs. Ling et al. (2016) TBNN** | `3.10 ms` vs. `3.53 ms`; **9.4× lower** in-dist MSE (`8.09e-07`, $R^2=0.9997$), **3.1× lower** extreme-OOD MSE, `0.0%` Lumley violations. |
| **$Sp(6)$ Hamiltonian flow (hyperbolic squeeze)** | $R^2 = 0.9923$ under $S \in Sp(6)\setminus O(6)$ (MLP `0.6475`); **71× lower** 100-step rollout MSE, **73× lower** 2-form drift. |
| **Real QM7b LR-CCSD polarizability (6k mols)** | **3.3–7.0× faster** (`9.65–12.54` vs `40.70–67.46 ms`), lower VRAM (`48.9` vs `53.1 MB`), lower RMSE (`2.086` vs `2.115 a.u.`) & MAE (`1.270` vs `1.310 a.u.`). |
| **Real MP elasticity (1,005 crystals, exact PBC)** | **4.62× faster** (`40.73` vs `188.06 ms`), beats `e3nn` across all metrics (`R²=0.8028` vs `0.7759–0.8011`, MAE `5.35` vs `5.49–5.94 GPa`, $K_V$ MAE `10.91` vs `11.56–14.67 GPa`). |
| **$U_q(\mathfrak{sl}_2)$ $q$-discovery stress tests** | Clean error `0.00e+00`–`5.14e-08`; smooth $1/\sqrt{\text{SNR}}$ down to `10 dB` (`5.4–6.1e-03`); **8/8** random-init convergence; joint $(q, J, h_z)$ recovery clean & at `25 dB`. |
| **Vectorized MPS VQE (`chi=6`, `depth=2`)** | `L=12→100` nearly flat (`37.6 → 43.4 ms`); **15.1× faster** at $L=50$ than sequential Python loop (`41.7` vs `630.1 ms`). |

---

## 4. Honest Limitations & `v0.2.0` Roadmap

1. **Theoretical characterization of Cartesian Brauer-quotient advantage (PR #2):** With symmetry-restricted Brauer-quotient pruning, Cartesian STF idempotents, and intensive $1/V$ pooling now outperforming spherical `e3nn` on both real datasets, the next priority is formalizing the theoretical basis (basis conditioning, gradient orthogonality, and avoidance of Clebsch–Gordan rank-4 bottlenecks) behind this advantage.
2. **Gauge-invariant `SafeSVD` scope:** Omitting the complex diagonal phase-gauge term is exact for physical observables and norms, but phase-dependent losses on raw singular vectors require the full Wan & Zhang (2019) gauge term.
3. **Broader hardware validation:** Final A100/H100 and Cloud TPU (`torch_xla`) runs are scheduled once higher-memory accelerators are available.

---

## References

- **Benton, G., Finzi, M., Izmailov, P., & Wilson, A. G.** (2020). *Learning Invariances in Neural Networks from Training Data* (Augerino). NeurIPS.
- **de Jong, M. et al.** (2015). *Charting the complete elastic properties of inorganic crystalline compounds*. Scientific Data, 2, 150009.
- **Liao, H.-J., Liu, J.-G., Wang, L., & Xiang, T.** (2019). *Differentiable Programming Tensor Networks*. Physical Review X, 9, 031041.
- **Ling, J., Kurzawski, A., & Templeton, J.** (2016). *Reynolds averaged turbulence modelling using deep neural networks with embedded invariance*. Journal of Fluid Mechanics, 807, 155–166.
- **Pasquier, V., & Saleur, H.** (1990). *Common structures between finite systems and conformal field theories through quantum groups*. Nuclear Physics B, 330(2–3), 523–556.
- **Pearce-Crump, E.** (2023). *An Algorithm for Computing with Brauer's Group Equivariant Neural Network Layers*. arXiv:2304.14165.
- **Pearce-Crump, E.** (2025). *Compact Matrix Quantum Group Equivariant Neural Networks*. ICML 2025 (arXiv:2311.06358).
- **Pearce-Crump, E., & Knottenbelt, W. J.** (2024). *A Diagrammatic Approach to Improve Computational Efficiency in Group Equivariant Neural Networks*. arXiv:2412.10837.
- **Song, Y., Sebe, N., & Wang, W.** (2021). *Why Approximate Matrix Square Root Outperforms Accurate SVD in Global Covariance Pooling?* ICCV 2021 (arXiv:2105.02498).
- **Wan, Z.-Q., & Zhang, S.-X.** (2019). *Automatic Differentiation for Complex Valued SVD*. arXiv:1909.02659.
- **Wang, W., Dang, Z., Hu, Y., Fua, P., & Salzmann, M.** (2021). *Robust Differentiable SVD*. IEEE TPAMI (arXiv:2104.03821).
- **Wilkins, D. M. et al.** (2019). *Accurate molecular polarizabilities with coupled cluster theory and machine learning* (QM7b / AlphaML). PNAS, 116(9), 3401–3406.
- **Yang, J., Walters, R., Dehmamy, N., & Yu, R.** (2023). *Generative Adversarial Symmetry Discovery* (LieGAN). ICML 2023.
- **Zhang, Y., & Hu, Y.** (2024). *Differentiable SVD based on Moore-Penrose Pseudoinverse for Inverse Imaging Problems*. arXiv:2411.14141.
