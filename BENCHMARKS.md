# Benchmarks

All GPU numbers below were measured on an **NVIDIA Tesla T4** (`PyTorch 2.14.1+cu130`). Every benchmark script auto-detects **CUDA GPU**, **Google Cloud TPU (`torch_xla`, set `USE_TPU=1`)**, or **CPU**.

---

## 1. Matrix-Free High-Order Cartesian Scaling (`O(n)`)

`python benchmarks/bench_matrix_free.py` — `4 -> 2` layer (`C_in = C_out = 2`, fwd+bwd):

| `n` | `B` | Dense ms | Dense MB | Matrix-Free ms | Matrix-Free MB |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 3 | 1024 | 1.00 | 17.2 | 1.46 | 19.6 |
| 4 | 256 | 1.00 | 17.5 | 1.70 | 17.7 |
| 6 | 64 | 1.01 | 28.1 | 1.48 | **17.4** |
| 8 | 16 | OOM | 79+ est. | **1.46** | **17.0** |
| 12 | 8 | OOM | 1,811+ est. | **1.48** | **18.2** |
| 16 | 4 | OOM | 17,344+ est. | **1.43** | **18.6** |

`torch.compile(InvariantGatedPlanarClosure)` (`realizable=True`, `B=1024`, fwd+bwd): **8.09 ms → 3.03 ms/step** (**2.67×** over eager T4).

---

## 2. Native Cartesian 4th-Order Continuum Mechanics vs. `e3nn`

`python benchmarks/bench_continuum.py`

### 4th-Order `O(n)` Maps (`C_in = C_out = 2`, fwd+bwd)

| Map | `n` | Basis | Params | Fwd+Bwd ms | Peak MB |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `4 -> 2` | 3 | 15 | 60 | `3.36` | `16.5` |
| `4 -> 2` | 4 | 15 | 60 | `3.39` | `16.9` |
| `4 -> 2` | 6 | 15 | 60 | `3.47` | `17.7` |
| `4 -> 2` | 8 | 15 | 60 | `3.41` | `18.4` |
| `4 -> 2` | 12 | 15 | 60 | `3.57` | `21.5` |
| `4 -> 4` | 3 | 105 | 420 | `20.19` | `20.5` |
| `4 -> 4` | 4 | 105 | 420 | `22.24` | `23.4` |

### Head-to-Head $n=3$ Elasticity Map (`4 -> 2`, `B=256`, `C=4`)

| Implementation | Params | Fwd+Bwd ms (T4) | Relative |
| :--- | :---: | :---: | :---: |
| **`planar-equivariance` (Native Cartesian)** | **240** | **`3.41 ms`** | **1.0×** |
| `e3nn` (`CartesianTensor` + `o3.Linear`) | 240 | `322.32 ms` | `94.6×` slower |

Both implementations span the exact same 240-parameter $O(3)$-equivariant linear space; staying in native Cartesian coordinates avoids the 4th-order Clebsch–Gordan spherical-harmonic transform and inverse transform.

---

## 3. CFD Turbulence Closure vs. Ling et al. (2016) TBNN

`python benchmarks/bench_tbnn_baselines.py` (`4096` train / `1024` in-dist / `512` extreme OOD near-wall strain):

| Model | Params | Inference (T4) | In-Dist MSE ($R^2$) | $O(3)$ Refl Err | Extreme OOD MSE | Lumley Violations |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Linear Eddy Viscosity (Boussinesq) | 1 | `0.16 ms` | `2.351e-03` (`0.2080`) | `1.49e-08` | `4.341e-02` | `25.0%` |
| Unconstrained MLP (`18-64-64-9`) | 5,961 | `2.51 ms` | `1.148e-04` (`0.9613`) | `7.62e-02` | `5.912e-01` | `99.6%` |
| Ling et al. (2016) TBNN (10-basis, raw) | 1,578 | `2.57 ms` | `2.278e-05` (`0.9923`) | `4.32e-07` | `3.348e+05` | `99.8%` |
| Ling et al. (2016) TBNN (10-basis, Realizable) | 1,578 | `3.53 ms` | `7.621e-06` (`0.9974`) | `2.40e-07` | `3.607e-02` | `0.0%` |
| **`InvariantGatedPlanarClosure` (Realizable)** | **1,968** | **`3.10 ms`** | **`8.087e-07` (`0.9997`)** | **`1.71e-07`** | **`1.166e-02`** | **`0.0%`** |

---

## 4. $Sp(6)$ Hamiltonian Phase-Space Dynamics

`python benchmarks/bench_symplectic.py` — 3-DOF anharmonic symplectic flow tested under a non-orthogonal canonical hyperbolic squeeze $S \in Sp(6) \setminus O(6)$:

| Model | Params | Inference (T4) | In-Dist $R^2$ | $Sp(6)$ Squeezed $R^2$ | Max $\|f(S\cdot z) - S\cdot f(z)\|$ | 100-step Rollout MSE | Max $\|\omega(t) - \omega(0)\|$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Unconstrained Phase-Space MLP | 5,772 | `0.39 ms` | `0.9494` | `0.6475` | `1.38e+01` | `2.914e+00` | `5.78e+00` |
| **`SymplecticPlanarFlow` (`Sp(6)`)** | **1,492** | **`1.07 ms`** | **`0.9916`** | **`0.9923`** | **`1.76e-05`** | **`4.107e-02`** | **`7.96e-02`** |

---

## 5. Track 2 — Differentiable `U_q(sl_2)` Discovery & Vectorized MPS Scaling

`python benchmarks/bench_q_discovery.py`

### Noisy Observation Sweep (SNR Robustness, $L=4, B=512$)

| Phase | SNR (dB) | True $\Delta$ | Learned $\Delta$ | $\|\hat{\Delta} - \Delta\|$ |
| :--- | :---: | :---: | :---: | :---: |
| Critical (unit-circle) | $\infty$ | `0.5000` | `0.5000` | `5.14e-08` |
| Critical (unit-circle) | `40` | `0.5000` | `0.5002` | `1.92e-04` |
| Critical (unit-circle) | `30` | `0.5000` | `0.5006` | `6.07e-04` |
| Critical (unit-circle) | `20` | `0.5000` | `0.5019` | `1.92e-03` |
| Critical (unit-circle) | `10` | `0.5000` | `0.5061` | `6.07e-03` |
| Gapped (real $q$) | $\infty$ | `1.2500` | `1.2500` | `0.00e+00` |
| Gapped (real $q$) | `40` | `1.2500` | `1.2498` | `1.71e-04` |
| Gapped (real $q$) | `30` | `1.2500` | `1.2495` | `5.42e-04` |
| Gapped (real $q$) | `20` | `1.2500` | `1.2483` | `1.71e-03` |
| Gapped (real $q$) | `10` | `1.2500` | `1.2446` | `5.41e-03` |

### Far-from-XXX & Random Initializations (8 Initializations Each)

| Target Phase | Converged ($< 10^{-3}$) | Median $\|\text{err}\|$ | Max $\|\text{err}\|$ |
| :--- | :---: | :---: | :---: |
| Critical ($\Delta = -0.50$) | **8/8** | `1.57e-07` | `3.65e-07` |
| Gapped ($\Delta = 1.50$) | **8/8** | `2.62e-07` | `6.55e-07` |

### Joint Discovery: Unknown $(q, J, h_z)$ with Symmetry-Breaking Longitudinal Field

| Case | $\Delta$ (true → pred) | $J$ (true → pred) | $h_z$ (true → pred) |
| :--- | :---: | :---: | :---: |
| Critical + $h_z$ (clean) | `0.500 -> 0.5000` | `1.75 -> 1.750` | `0.65 -> 0.6500` |
| Critical + $h_z$ (25 dB) | `0.500 -> 0.4992` | `1.75 -> 1.750` | `0.65 -> 0.6506` |
| Gapped + $h_z$ (clean) | `1.250 -> 1.2500` | `1.75 -> 1.750` | `0.65 -> 0.6500` |
| Gapped + $h_z$ (25 dB) | `1.250 -> 1.2515` | `1.75 -> 1.749` | `0.65 -> 0.6493` |

### Vectorized Batched-SVD MPS Scaling (`MPSQuantumPlanarVQE`, `depth=2`, fwd+bwd)

Zero Python loops over $L$ (batched brickwork `safe_svd` + $O(\log_2 L)$ log-scaled Kogge–Stone parallel prefix scan for $\chi \le 8$):

| $L$ | $\chi$ | Energy / site | Fwd+Bwd (T4) | Speedup vs. Sequential Loop |
| :---: | :---: | :---: | :---: | :---: |
| 12 | 6 | `-0.47263` | **`37.6 ms`** | **3.5×** (`132.2 ms`) |
| 24 | 6 | `-0.64600` | **`41.7 ms`** | **7.2×** (`302.1 ms`) |
| 50 | 6 | `-0.62646` | **`41.7 ms`** | **15.1×** (`630.1 ms`) |
| 100 | 6 | `-0.58557` | **`43.4 ms`** | — |
| 50 | 16 | `-0.62654` | **`296.0 ms`** | — |
| 50 | 32 | `-0.62654` | **`346.2 ms`** | — |

---

## 6. Molecular & Materials Tensor Properties vs. `e3nn`

`python benchmarks/bench_molecular_tensors.py` — both models share the exact same quadratic Gaussian RBF (`num_rbf=20`, $r \in [0.2, 5.0]$), smooth cosine cutoff, and species embedding frontend.

### Experiment 1 — Molecular Polarizability ($\alpha_{ij}$, rank-2) & Hyperpolarizability ($\beta_{ijk}$, rank-3)

| Model | Params | Fwd+Bwd (T4) | Peak VRAM | $\alpha_{ij}$ MSE ($R^2$) | $\beta_{ijk}$ MSE ($R^2$) | $O(3)$ Refl Err |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`planar-equivariance` (`CartesianPolarizabilityNet`)** | 5,310 | **`17.87 ms` (6.4×)** | **`24.9 MB`** | **`2.162` (`0.9778`)** | **`6.371e-02` (`0.9271`)** | `9.16e-05` / `2.00e-05` |
| `e3nn` (`Spherical PolarizabilityNet`) | 3,792 | `114.48 ms` | `28.4 MB` | `5.139` (`0.9472`) | `1.232e-01` (`0.8590`) | `9.16e-05` / `2.19e-05` |

### Experiment 2 — Materials Stress ($\sigma_{ij}$, rank-2) & 4th-Order Elasticity ($C_{ijkl}$, rank-4) MPNN

| Model | Params | Fwd+Bwd (T4) | Peak VRAM | $\sigma_{ij}$ MSE ($R^2$) | $C_{ijkl}$ MSE ($R^2$) | $O(3)$ Refl Err |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`planar-equivariance` (`CartesianElasticityMPNN`)** | 6,976 | **`49.60 ms` (3.1×)** | `70.9 MB` | **`1.595e-04` (`0.9933`)** | **`1.051e-04` (`0.9732`)** | `1.07e-06` / `1.31e-06` |
| `e3nn` (`Spherical ElasticityMPNN`) | 4,588 | `155.11 ms` | **`28.0 MB`** | `1.800e-04` (`0.9925`) | `1.612e-04` (`0.9589`) | `4.77e-07` / `5.96e-07` |

---

## 7. Real-Data Chemistry & Materials Benchmarks vs. `e3nn` & MACE-Style $\nu=3$ ACE

`python benchmarks/bench_real_data.py` — public quantum-chemistry & DFT crystal datasets (identical quadratic RBF, cosine cutoff, and neighbor graphs for all models).

### Real Dataset 1 — QM7b LR-CCSD Polarizability (Wilkins et al., *PNAS* 2019; 6,000 molecules, `5k` train / `1k` test)

| Model | Params | Fwd+Bwd (T4) | Peak VRAM | Full $\alpha$ RMSE (a.u.) | Full $\alpha$ MAE (a.u.) | $R^2$ | Iso MAE | Aniso MAE | $O(3)$ Err |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `planar-equivariance` (`CartesianPolarizabilityNet`) | 5,147 | **`9.63 ms`** | **`48.9 MB`** | `1.988` | `1.189` | `0.9542` | `1.391` | `1.025` | `5.34e-05` |
| `e3nn` (`Spherical PolarizabilityNet`) | 3,962 | `58.66 ms` | `53.2 MB` | `1.940` | `1.179` | `0.9564` | `1.490` | `0.979` | `4.58e-05` |
| **`planar-equivariance` (`CartesianACEPolarizabilityNet`, $\nu=3$)** | 11,055 | **`24.60 ms` (3.98×)** | `79.1 MB` | **`1.037`** | **`0.615`** | **`0.9875`** | **`0.632`** | **`0.556`** | `3.81e-05` |
| `MACE-style Spherical ACE` ($\nu=3$, `e3nn`) | 7,803 | `97.86 ms` | `61.7 MB` | `1.276` | `0.786` | `0.9811` | `0.704` | `0.725` | `4.58e-05` |

### Real Dataset 2 — Materials Project Elasticity (de Jong et al., *Sci. Data* 2015; 1,005 crystals $\le 20$ sites, 63 elements, exact PBC)

| Model | Params | Fwd+Bwd (T4) | Peak VRAM | $C_{ijkl}$ MAE (GPa) | $C_{ijkl}$ RMSE (GPa) | $R^2$ | Voigt $K_V$ MAE (GPa) | $O(3)$ Err |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `planar-equivariance` (`CartesianElasticityMPNN`, Dir A+B+C) | 7,405 | **`29.83 ms` (4.33×)** | `55.2 MB` | `5.39` | `16.16` | `0.7991` | `10.89` | `3.36e-04` |
| `e3nn` (`Periodic Spherical ElasticityMPNN`, fair $1/V$) | 5,656 | `129.31 ms` | **`51.5 MB`** | `6.00` | `17.83` | `0.7554` | `14.72` | `3.66e-04` |
| **`planar-equivariance` (`CartesianACEElasticityMPNN`, $\nu=3$)** | 12,970 | **`47.67 ms` (3.41×)** | `63.1 MB` | **`5.36`** | **`15.97`** | **`0.8038`** | `9.77` | `3.66e-04` |
| `MACE-style Spherical ACE` ($\nu=3$, `e3nn`, fair $1/V$ + gate) | 11,354 | `162.76 ms` | `60.2 MB` | `5.38` | **`15.97`** | **`0.8038`** | **`9.55`** | `1.53e-04` |

### Brauer-Quotient Gram-Matrix Conditioning (`benchmarks/analyze_brauer_conditioning.py`, $O(3)$)

| Intertwiner Space $U \to W$ | Raw Brauer | $n=3$ Pruned | Exact Quotient Dim | Nullity Removed | $\kappa(G_{\text{quot}})$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| $\text{STF}_2 \to \text{STF}_2$ | 3 | 3 | **1** | 2 | **1.00** |
| $\text{STF}_2 \to \mathbb{V}_4$ | 15 | 15 | **2** | 13 | **2.53** |
| $\text{STF}_4 \to \mathbb{V}_4$ | 105 | 91 | **1** | 90 | **1.00** |
| $\operatorname{Sym}^4 \to \mathbb{V}_4$ | 105 | 91 | **5** | 86 | **4.60** |
| $\mathbb{V}_4 \to \mathbb{V}_4$ | 105 | 91 | **9** | 82 | **13.74** |
| $\text{MinorSym}_4 \to \mathbb{V}_4$ | 105 | 91 | **11** | 80 | **13.70** |

---

## 8. Conservative Interatomic Potentials on Revised MD17 (rMD17)

`python benchmarks/bench_rmd17.py` — Official rMD17 Split 01 (Christensen & von Lilienfeld 2020; `1,000` train / `1,000` test, 50 epochs, batch size `32`, exact double-backprop conservative forces $F_i = -\nabla_{\mathbf{r}_i} E$):

### Ethanol (`9` atoms, NVIDIA Tesla T4 GPU)

| Model | Params | Train Step (T4) | MD `B=1` (T4) | Peak VRAM | Energy MAE (meV) | Force MAE (meV/Å) | $O(3)$ Force Err | Net Force |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`planar-equivariance` (`PlanarMACEPotential`, $\nu=3$)** | 23,081 | **`69.69 ms` (1.44×)** | **`27.81 ms`** | `27.4 MB` | **`12.55`** | **`49.30`** | `1.01e-02` | `7.15e-04` |
| `MACE-style Spherical Potential` ($\nu=3$, `e3nn`) | 17,913 | `100.14 ms` | `30.05 ms` | **`25.6 MB`** | `35.89` | `72.56` | `1.05e-02` | `6.56e-04` |

### Aspirin (`21` atoms, Local CPU Run — `PyTorch 2.16.0+cpu`, 50 epochs)

| Model | Params | Train Step (CPU) | MD `B=1` (CPU) | Energy MAE (meV) | Force MAE (meV/Å) | $O(3)$ Force Err | Net Force |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`planar-equivariance` (`PlanarMACEPotential`, $\nu=3$)** | 23,081 | `177.54 ms` | `23.97 ms` | **`46.39`** | **`88.85`** | `2.65e-02` | `2.00e-03` |

*(Note: Aspirin was run locally on CPU without `e3nn` installed; T4 GPU head-to-head run pending.)*

---

## 9. Engine Math Upgrades: Rank-Batched Double-CSE & Hybrid Blocked MPS Scan

`python benchmarks/bench_engine_upgrades.py` (NVIDIA Tesla T4 GPU, `PyTorch 2.14.1+cu130`):

### Rank-Batched Double-CSE vs. Naive Stacked `MatrixFreePlanarLinear` (`O(n)`)

| Map | `n` | `C` | Naive ms | CSE ms | Speedup | Peak VRAM (Naive → CSE) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `4 -> 4` (91 diagrams) | 3 | 16 | `8.75` | **`6.09`** | **1.44×** | `31.1 → 19.0 MB` (**-39%**) |
| `4 -> 4` (91 diagrams) | 3 | 32 | `9.13` | **`5.45`** | **1.68×** | `46.4 → 22.9 MB` (**-51%**) |
| `4 -> 2` (15 diagrams) | 3 | 32 | **`1.74`** | `2.92` | `0.60×` | `17.8 → 18.2 MB` |
| `4 -> 2` (15 diagrams) | 8 | 16 | **`1.79`** | `2.39` | `0.75×` | `22.2 → 22.8 MB` |

`use_bottleneck_cse="auto"` activates rank-batched CSE when `num_basis >= 20` and keeps single-stack when `num_basis < 20`.

### Fused L+R Kogge–Stone vs. Hybrid Blocked Parallel Scan vs. Sequential MPS Envs

| $L$ | $\chi$ | Fused L+R KS (T4) | Hybrid Blocked (T4) | Sequential $O(L\chi^3)$ (T4) | Best Speedup vs. Seq |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 32 | 8 | **`16.55 ms`** | `27.82 ms` | `115.63 ms` | **7.0×** |
| 64 | 8 | **`18.24 ms`** | `27.87 ms` | `216.97 ms` | **11.9×** |
| 128 | 8 | **`23.93 ms`** | `31.30 ms` | `437.96 ms` | **18.3×** |
| 64 | 12 | `49.52 ms` | **`31.80 ms`** | `216.71 ms` | **6.81×** (**1.56×** vs. KS) |

`env_mode="auto"` dispatches $\chi \le 8 \to$ Fused L+R Kogge–Stone, $9 \le \chi \le 16 \to$ Hybrid Blocked Parallel Scan, $\chi > 16 \to$ Normalized Sequential.

---

## 9. Phase 1 — Non-Hermitian VQE, Ground-State `q` Recovery & Root-of-Unity Stress Tests (CPU)

`python benchmarks/bench_phase1_nonhermitian.py` *(measured on CPU, `PyTorch 2.16.0+cpu` — run on T4 GPU to collect CUDA timings)*

### Single-Ground-State Inverse `q` Recovery (Zero `H*psi` Action Labels, $L=4$)

Minimizing `compute_eigenvalue_residual(psi_0, q)` ($\|(H(q) - E(q))|\psi_0\rangle\|^2 / \|\psi_0\|^2$) from a **single** ground state $|\psi_0\rangle$:

| Case | $|\text{err } \log r|$ | $|\text{err } \gamma|$ | Residual | Pass ($< 10^{-3}$) |
| :--- | :---: | :---: | :---: | :---: |
| Gapped ($q=2.0, \Delta=1.25$) | `2.46e-09` | `0.00e+00` | `1.80e-17` | YES |
| Gapped ($q=3.3, \Delta=1.80$) | `2.19e-08` | `0.00e+00` | `1.55e-16` | YES |
| Isotropic ($q=1.0, \Delta=1.00$) | `5.43e-10` | `1.37e-11` | `3.73e-18` | YES |
| Critical ($\gamma=\pi/3, \Delta=0.50$) | `0.00e+00` | `9.52e-09` | `9.47e-17` | YES |
| Critical ($\gamma=\pi/2, \Delta=0.00$) | `0.00e+00` | `1.67e-08` | `1.38e-16` | YES |
| Critical ($\gamma=2\pi/3, \Delta=-0.50$) | `0.00e+00` | `4.95e-09` | `1.64e-16` | YES |
| Critical ($\gamma=-\pi/3, \Delta=0.50$) | `0.00e+00` | `8.49e-09` | `2.18e-16` | YES |

- **Gapped Hermitian VQE ($L=4, q=2.0$):** `E0_exact = -5.63746`, `VQE = -5.63746` (`|err| = 7.53e-07`).
- **Critical Non-Hermitian Residual VQE ($L=4, \gamma=\pi/3$):** `E0_exact = -3.00000`, `VQE = -3.02420`, residual `5.97e-04`.

### `MPSQuantumPlanarVQE` Scaling to $L=128$ (CPU, `depth=1, chi=6, complex64`)

| $L$ | Fused KS ms | Hybrid Blocked ms | Sequential ms | Best Speedup vs. Seq | Any NaN? |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 32 | **`27.52`** | `27.84` | `51.11` | **1.86×** | NO |
| 64 | `50.31` | **`36.72`** | `113.76` | **3.10×** | NO |
| 128 | `126.22` | **`54.80`** | `191.61` | **3.50×** (**2.30×** vs. KS) | NO |

### `q -> 1` (BKT / $SU(2)$ Degeneracy) & Root-of-Unity Jordan-Block Stability

- **`q -> 1` (`L=8, chi=4, depth=2`):** All gradients strictly finite down to exact `gamma = 0.0` (`|dE/dgamma|`: `1.94e-1 → 2.71e-2 → 2.77e-3 → 2.77e-4 → 0.00`, `max |grad| = 1.223`).
- **Root-of-unity (`L=4`):** Although $H(q)$ exhibits severe Jordan-block eigenvector ill-conditioning at $\gamma = \pi/2, \pi/3, \pi/4$ ($\kappa(V) = 8.17\times 10^8, 1.51\times 10^8, 1.65\times 10^8$ vs. `16.2` at $\pi/5$, `9.24` at $\pi/6$, `109` generic), the residual objective avoids inverting $V$ and converges smoothly (`4.65e-08 – 4.30e-07`, `max |grad| = 0.295–0.386`, identical with/without clipping).

---

## 10. Phase 4 — Unified Classical 4-Group Suite & Dense Projector Memory Wall (CPU)

`python benchmarks/bench_classical_suite.py` *(measured on CPU, `PyTorch 2.16.0+cpu`; `emlp`, `e3nn`, `cuequivariance_torch` skipped when not installed locally)*

| Group | $n$ | `k->l` | Basis | Params | Fwd+Bwd (CPU) | Single Basis Mat MB | Equiv Err (`float32`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `O(n)` | 3 | `2->2` | 3 | 48 | `0.47 ms` | `0.0003` | `4.77e-07` |
| `O(n)` | 3 | `4->2` | 15 | 60 | `0.95 ms` | `0.0028` | `1.43e-06` |
| `O(n)` | 3 | `4->4` | 91 | 364 | `2.56 ms` | `0.0250` | `8.34e-07` |
| `O(n)` | 6 | `4->2` | 15 | 60 | `0.95 ms` | `0.1780` | `2.09e-06` |
| `SO(n)` | 3 | `2->1` | 1 | 16 | `0.67 ms` | `0.0001` | `4.77e-07` |
| `SO(n)` | 3 | `3->2` | 6 | 24 | `1.53 ms` | `0.0009` | `9.54e-07` |
| `SO(n)` | 4 | `2->2` | 4 | 16 | `0.82 ms` | `0.0010` | `7.15e-07` |
| `Sp(n)` | 4 | `2->2` | 3 | 48 | `0.83 ms` | `0.0010` | `7.15e-07` |
| `Sp(n)` | 6 | `2->2` | 3 | 48 | `0.45 ms` | `0.0049` | `7.15e-07` |
| `Sp(n)` | 6 | `4->2` | 15 | 60 | `2.01 ms` | `0.1780` | `2.38e-06` |
| `S_n` | 4 | `2->2` | 15 | 240 | `1.30 ms` | `0.0010` | `4.77e-07` |
| `S_n` | 6 | `2->2` | 15 | 240 | `0.93 ms` | `0.0049` | `9.54e-07` |
| `S_n` | 8 | `2->1` | 5 | 80 | `1.02 ms` | `0.0020` | `1.91e-06` |

### Analytical Weight-Space Projector Memory Wall (`float32`, $(n^{k+l})^2 \times 4$ bytes)

A dense equivariance solver forming a weight-space constraint/projector matrix of size $(n^{k+l}, n^{k+l})$ hits:
- `n=3, 4->4` (`k+l=8`): `0.16 GB`
- `n=3, 5->4` (`k+l=9`, `SO/S_n`): `1.44 GB`
- `n=4, 4->4` (`k+l=8`): `16.0 GB`
- `n=4, 5->4` (`k+l=9`, `SO/S_n`): `256.0 GB`
- `n=6, 4->4` (`k+l=8`): `10.5 TB`
- `n=8, 4->4` (`k+l=8`): `1.05 PB`

---

## 11. Phase 2 — Synthetic 3D Chiral Knot, Twisted Bundle & Ablation Gate (CPU)

`python benchmarks/bench_phase2_chiral_knots.py` (`M = 16` Fibonacci-sphere right-handed projections, 3 seeds, zero explicit writhe feature so `q = 1` vs. `q != 1` isolates the pure quantum-braid chirality signal)

- **Exact mirror-symmetry check:** `|V_{3_1}(q) - V_{3_1*}(q^-1)| = 7.20e-16` (and per-direction `writhe(-r, d) == -writhe(r, d)` exact).

| Model | Task (a) Trefoil $3_1$ vs $\overline{3_1}$ | Task (b) 3-Strand Twist $R^2$ | Task (c) Knot vs Twisted Unknot |
| :--- | :---: | :---: | :---: |
| **`KauffmanBraidReadout` (`q=unit_circle`, learnable)** | **`100.0% ± 0.0%`** | **`0.986 ± 0.006`** | `100.0% ± 0.0%` |
| **`KauffmanBraidReadout` (`q=complex`, learnable)** | **`100.0% ± 0.0%`** | **`0.986 ± 0.002`** | `100.0% ± 0.0%` |
| `KauffmanBraidReadout` (`q=fixed_pi3`, frozen $e^{i\pi/3}$) | `100.0% ± 0.0%` | `0.042 ± 0.039` | `100.0% ± 0.0%` |
| `KauffmanBraidReadout` (`q=fixed_1`, frozen $q=1$) | `56.2% ± 0.0%` | `-0.039 ± 0.024` | `100.0% ± 0.0%` |
| Local $O(3)$ GNN | `32.3% ± 1.5%` | `-0.086 ± 0.153` | `100.0% ± 0.0%` |
| Local $SE(3)$ GNN | `52.1% ± 1.5%` | `-0.266 ± 0.009` | `100.0% ± 0.0%` |

### Reviewer-Proofed Baselines (z-scored, 3 seeds)

Baseline design details (for reproducibility):
- **`Local O(3)`**: curve/bundle edge-local mean & std of bond length $\|d_i\|$, consecutive cosines $\hat{d}_i \cdot \hat{d}_{i+1}$ and $\hat{d}_{i+1} \cdot \hat{d}_{i+2}$ (6 features, strictly reflection-invariant; no global cutoff radius, backbone-sequential edges).
- **`Local SE(3)`**: adds mean & std of local signed scalar triple product $(\hat{d}_i \times \hat{d}_{i+1}) \cdot \hat{d}_{i+2}$ (8 features, chiral pseudoscalar). Note why local `SE(3)` struggles even **after z-scoring** (train-set mean/std): under 3D coordinate noise (`0.03–0.04`, ~10% of bundle step length `0.31`), step-level triple products fluctuate strongly (`tau.std = 0.092` vs. `|mean| = 0.002`, Pearson `r = -0.429` on bundle twist and `+0.217` on trefoil chirality), whereas the global braid trace averages out local noise topologically.
- **`Multi-q frozen (3x)`**: concatenates `KauffmanBraidReadout` features at **3 fixed angles** $\gamma \in \{\pi/6, \pi/3, \pi/2\}$ (13 features total, 2.6× wider than a single learned $q$).

| Baseline (z-scored) | Task (a) Trefoil $3_1$ vs $\overline{3_1}$ | Task (b) 3-Strand Twist $R^2$ |
| :--- | :---: | :---: |
| `Local O(3)` (z-scored, 6 feats) | `26.0% ± 3.9%` | `-7.040 ± 1.029` |
| `Local SE(3)` (z-scored, 8 feats) | `47.9% ± 2.9%` | `-0.776 ± 0.078` |
| `Multi-q frozen (3x)` ($\pi/6, \pi/3, \pi/2$, 13 feats) | `100.0% ± 0.0%` | `0.798 ± 0.022` |
| **`KauffmanBraidReadout` (1 learned `q`, 5 feats)** | **`100.0% ± 0.0%`** | **`0.986 ± 0.006`** |

A **single learned `q`** (`gamma: 0.6000 → 0.3833`) beats even a **3× hand-picked frozen grid** (`+0.188 R²` with 2.6× fewer features) by tuning the topological Nyquist frequency below $\pi/6 \approx 0.5236$.

**Go/No-Go Signal — PASS (proceed to Phase 3):**
- **Task (a):** Every chiral $q \neq 1$ model hits `100%`, while $q = 1$ (`56.2%`), local $O(3)$ (`32.3%`), and local $SE(3)$ (`52.1%`) collapse near chance.
- **Task (b):** Learnable $q$ achieves **`R² = 0.986`** vs. frozen root-of-unity $q = e^{i\pi/3}$ (`0.042`, where periodicity wraps around across twist $[-2.5\pi, +2.5\pi]$), frozen $q=1$ (`-0.039`), and local $O(3)/SE(3)$ GNNs (`-0.086 / -0.266`). Gradient descent moved `gamma` from `0.6000` down to **`0.3833`** (away from low-order roots of unity $\pi/3 \approx 1.0472$, $\pi/5 \approx 0.6283$, train MSE `0.0063`) so the Kauffman–Jones phase unwinds injectively across the full twist range.
- **Task (c) honest caveat:** All models saturated at `100%` because the synthetic trefoil and twisted unknot also differed in average crossing count and local curvature; hardened with equal-arclength/equal-curvature Reidemeister-equivalent unknots in **Task (c-hard)** below.

### Task (c-hard) — Equal-Arclength, Equal-Curvature Reidemeister-Hardened Knot vs. Unknot

`python benchmarks/bench_phase2_hardened_unknot.py` (3 seeds, `n_train=64`, `n_test=40`, `M=16` Fibonacci sphere, `include_writhe_feature=False`)

Using the trefoil's unknotting number $u(3_1) = 1$, both classes start from the same parametric trefoil ($\text{hand} \in \{-1, +1\}$) and receive the **exact same** Gaussian $z$-bump `1 - 3 exp(-0.5 ((t - tc)/0.35)^2)`—centered at one of the **6 crossing points** for unknots $0_1$ (flipping exactly one crossing sign, verified `[-1, +1, -1]` with non-zero gap `0.152–0.305`) or one of the **3 crossing-free midpoints** for trefoils $3_1$ (preserving `[-1, -1, -1]` with gap `0.264–0.304`). Both classes are uniformly arclength-resampled ($L = 2\pi$ exact), perturbed with 3D noise (`0.025`), and randomly rotated in $SO(3)$.

- **Post-noise test diagnostics:** arclength `6.5814` (knot) vs. `6.5955` (unknot, `0.21%` diff); mean curvature `0.6430` vs. `0.6565` (`2.1%` diff); mean projected crossings `5.29` vs. `5.41` (`2.2%` diff).

| Model | Features | Test Acc (3 seeds) | Learned $\gamma$ |
| :--- | :---: | :---: | :---: |
| `Local O(3)` (z-scored) | 6 | `49.2% ± 2.4%` | — |
| `Local SE(3)` (z-scored) | 8 | `52.5% ± 2.0%` | — |
| `Kauffman q=fixed_1` (non-chiral) | 5 | `61.7% ± 4.2%` | — |
| `Kauffman q=fixed_pi3` (frozen $e^{i\pi/3}$) | 5 | `78.3% ± 2.4%` | — |
| `Multi-q frozen (3x)` ($\pi/6, \pi/3, \pi/2$) | 13 | `100.0% ± 0.0%` | — |
| **`Kauffman q=unit_circle` (1 learned `q`)** | **5** | **`100.0% ± 0.0%`** | **`0.5493`** |
| **`Kauffman q=complex` (1 learned `q`)** | **5** | **`99.2% ± 1.2%`** | **`0.5331`** |

*Every local geometric baseline collapses to chance (`49.2% / 52.5%`), non-chiral $q=1$ drops to `61.7%`, and frozen $\pi/3$ aliases to `78.3%`, whereas a single learned $q$ converges directly to $\gamma \approx 0.549$ (matching the $\pi/6 \approx 0.524$ band discovered only by the 3× frozen grid) and reaches **`100.0% ± 0.0%`** with 2.6× fewer features.*

---

## 12. Phase 3 — Structural Biology Pilot (Real Cryo-EM Fibril PDBs & In-Silico RI-Peptide Ranking)

> **Framing Guardrail:** `planar_eq.quantum.bio` is positioned strictly as a **chiral topological ML** readout paired with 3D `SE(3)` geometry (not quantum-anyon biology). Task B peptide rankings are **in-silico hypotheses** requiring downstream MD refinement and wet-lab validation (ThT fluorescence kinetics, cryo-EM, cellular toxicity, BBB permeability).

### Task A — Real Public RCSB Cryo-EM Amyloid Fibril Atlas (74 PDBs, 136 Protofilament Stacks, 5 Families)

`python scripts/fetch_phase3_pdbs.py --expanded && python benchmarks/bench_phase3_fibrils.py`

> **Apples-to-Apples Note (Zero Target Leakage):** Raw cryo-EM PDB deposits contain 3–6 symmetry-unique rungs (~5–15° total twist). `extend_helical_bundle` propagates each protofilament purely from its deposited layer-to-layer rigid transform `(twist_deg, rise_angstrom)` (no external twist label) to a 120-layer (~57 nm) 3-strand cross-$\beta$ column bundle. For strict parity, **`SE(3) only (ext bundle)`** receives the **exact same extended `(3, 20, 3)` bundle coordinates** as `KauffmanBraidReadout` (via `extract_se3_bundle_features`), while **`SE(3) only (raw stack)`** is also reported for transparency.

Strict **5-fold PDB-grouped cross-validation** (zero chain leakage across train and test) spanning **5 disease-relevant families** (resolution $\le 4.2$ Å, pure single-protein fibrils; 7 of 81 downloaded PDBs had only 1–2 deposited rungs and were skipped cleanly):
- **$\alpha$-synuclein:** 22 PDBs / 40 stacks
- **Tau:** 18 PDBs / 29 stacks
- **A$\beta$:** 14 PDBs / 26 stacks
- **TDP-43:** 8 PDBs / 12 stacks
- **IAPP / amylin:** 12 PDBs / 29 stacks
- **Measured twist range:** `[-4.153°, +2.004°]` deg/layer, including **8 real right-handed cryo-EM stacks** across 6 PDBs (`6SHS`, `7PY2`, `8CG3`, `8CGG`, `8CGH`, `8EZD`).

| Model | Task A1: 5-Family Acc (Fold / OOF) | Task A2: Twist MAE (deg/layer) | Task A2 $R^2$ | Learned $\gamma$ |
| :--- | :---: | :---: | :---: | :---: |
| `SE(3) only (raw stack)` | `78.0% ± 4.0%` (`77.9%`) | `0.787 ± 0.134` | `-0.214` | — |
| `SE(3) only (ext bundle)` *(apples-to-apples)* | `82.4% ± 7.9%` (`82.4%`) | `0.470 ± 0.111` | `0.256` | — |
| `Hybrid(ext) + q=1 (frozen)` | `81.6% ± 6.4%` (`81.6%`) | `0.344 ± 0.166` | `0.491` | — |
| `Hybrid(ext) + q=pi/3 (frozen)` | `75.4% ± 6.0%` (`75.7%`) | `0.342 ± 0.134` | `0.546` | — |
| **`Hybrid(ext) + q=unit_circle` (learnable)** | `75.7% ± 5.0%` (`75.7%`) | **`0.130 ± 0.038`** | **`0.954`** | **`0.445`** |
| **`Hybrid(raw) + q=unit_circle` (learnable)** | **`84.3% ± 5.3%` (`84.6%`)** | `0.194 ± 0.067` | `0.875` | `0.420` |
| **`Kauffman only` (`unit_circle`, learnable)** | `51.8% ± 7.1%` (`52.2%`) | **`0.123 ± 0.023`** | **`0.942`** | **`0.348`** |

**PDB-Clustered Paired Statistical Significance (10,000 bootstrap resamples over 74 independent PDB clusters):**

| Comparison (A − B) | Mean $\Delta$ | 95% PDB-Clustered CI | Paired $t$ ($p_t$) | Wilcoxon $p$ |
| :--- | :---: | :---: | :---: | :---: |
| A1 Acc: `Hybrid(raw)` − `SE(3) raw` | `+6.62 pp` | `[-2.27, +16.03] pp` | `+1.58` (`0.118`) | `0.149` *(n.s.)* |
| A1 Acc: `Hybrid(ext)` − `SE(3) ext` | `-6.62 pp` | `[-15.56, +2.19] pp` | `-0.95` (`0.346`) | `0.507` *(n.s.)* |
| **A2 MAE: `Kauffman only` − `SE(3) raw`** | **`-0.656°`** | **`[-0.846, -0.483]`** | **`-7.01` (`9.78e-10`)** | **`2.26e-11`** |
| **A2 MAE: `Kauffman only` − `SE(3) ext`** | **`-0.343°`** | **`[-0.522, -0.200]`** | **`-4.66` (`1.40e-05`)** | **`2.66e-08`** |
| **A2 MAE: `Hybrid(ext)` − `SE(3) ext`** | **`-0.339°`** | **`[-0.516, -0.199]`** | **`-4.65` (`1.47e-05`)** | **`1.52e-08`** |
| **A2 MAE: `Kauffman only` − `Hybrid(ext) q=1`** | **`-0.221°`** | **`[-0.366, -0.109]`** | **`-3.60` (`5.73e-04`)** | **`2.89e-06`** |

*Key findings:*
- **Signed twist & chirality (Task A2):** Even when given the **exact same 120-layer extended bundle coordinates**, `Kauffman only` (`0.123 ± 0.023°/layer`, `R² = 0.942`) and `Hybrid(ext) + q=unit_circle` (`0.130 ± 0.038°/layer`, **`R² = 0.954`**) cut MAE by **3.6–3.8×** over `SE(3) only (ext bundle)` (`0.470°/layer`, `R² = 0.256`; Wilcoxon $p \le 2.7 \times 10^{-8}$) and **2.6×** over frozen $q = e^{i\pi/3}$ (`0.342°/layer`). Remarkably, gradient descent on real cryo-EM fibrils converges to $\gamma = 0.348\text{–}0.445$—the **same topological Nyquist band** learned on synthetic 3-strand bundles ($\gamma = 0.383$).
- **5-family fold classification (Task A1):** Expanding from 19 to 74 PDBs tightened fold std **~4×** (`± 23.9% → ± 5.0–7.9%`). Local backbone/fold features drive most family separation (`SE(3) ext` `82.4%`, `Hybrid(raw)` **`84.3%`**, `+6.6 pp` over raw `SE(3)` with $p = 0.118$, n.s.).
- *(Original 19-PDB / 33-stack 3-family pilot remains reproducible via `python benchmarks/bench_phase3_fibrils.py --pilot`: `Hybrid + unit_circle` `71.4% ± 23.9%` on A1, `Kauffman only` `0.365 ± 0.498°/layer` vs. `SE(3) raw` `0.702 ± 0.464°/layer` on A2.)*

### Task B — In-Silico $\alpha$-Synuclein `NAC_71-82` RI-Peptide Capping Pilot (`6CU7`)

`python benchmarks/bench_phase3_ri_peptides.py` (real `6CU7` `VAL-THR-GLY-VAL-THR-ALA-VAL-ALA-GLN-LYS-THR-VAL`, rise `4.859 Å`; explicit **in-silico geometric proxy score**, not experimental $\Delta G$)

| Model | Spearman $\rho$ | Pairwise Acc | Top-5 Enrichment |
| :--- | :---: | :---: | :---: |
| `SE(3) only` | `+0.973` | `100.0%` | `1.80×` |
| `Hybrid + q=1 (frozen)` | `+0.978` | `100.0%` | `1.80×` |
| `Hybrid + q=pi/3 (frozen)` | `+0.977` | `100.0%` | `1.80×` |
| `Hybrid + q=unit_circle` | `+0.975` | `99.5%` | `1.80×` |
| `Kauffman only (unit_circle)` | `+0.293` | `55.8%` | `1.20×` |

*Honest negative/scoping finding:* On a single un-extended 12-residue $\beta$-strand pair (~0–1 projected crossings), the geometric proxy is already saturated by local `SE(3)` + sequence hydropathy features (`+0.973`). Chiral Kauffman–Jones braid readouts pay off specifically on **extended, twisted, multi-strand topologies** (Phase 2 Task (b) and Phase 3 Task A), not short uncrossed peptide segments.

---

## Reproducing

```bash
pytest -v
python benchmarks/analyze_brauer_conditioning.py
python benchmarks/bench_matrix_free.py
python benchmarks/bench_continuum.py
python benchmarks/bench_tbnn_baselines.py
python benchmarks/bench_q_discovery.py
python benchmarks/bench_phase1_nonhermitian.py
python benchmarks/bench_phase2_chiral_knots.py
python benchmarks/bench_phase2_hardened_unknot.py
python scripts/fetch_phase3_pdbs.py --expanded
python benchmarks/bench_phase3_fibrils.py
python benchmarks/bench_phase3_ri_peptides.py
python benchmarks/bench_classical_suite.py
python benchmarks/bench_molecular_tensors.py
python benchmarks/bench_real_data.py
python benchmarks/bench_rmd17.py
python benchmarks/bench_engine_upgrades.py
```
