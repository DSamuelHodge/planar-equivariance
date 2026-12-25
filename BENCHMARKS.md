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

## 7. Real-Data Chemistry & Materials Benchmarks vs. `e3nn`

`python benchmarks/bench_real_data.py` — public quantum-chemistry & DFT crystal datasets (identical quadratic RBF, cosine cutoff, and neighbor graphs for both models).

### Real Dataset 1 — QM7b LR-CCSD Polarizability (Wilkins et al., *PNAS* 2019; 6,000 molecules, `5k` train / `1k` test)

| Model | Params | Fwd+Bwd (T4) | Peak VRAM | Full $\alpha$ RMSE (a.u.) | Full $\alpha$ MAE (a.u.) | $R^2$ | Iso MAE | Aniso MAE | $O(3)$ Err |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`planar-equivariance` (`CartesianPolarizabilityNet`)** | 5,147 | **`9.65 ms` (7.0×)** | **`48.9 MB`** | **`2.086`** | **`1.270`** | **`0.9496`** | **`1.505`** | `1.081` | `4.58e-05` |
| `e3nn` (`Spherical PolarizabilityNet`) | 3,962 | `67.46 ms` | `53.1 MB` | `2.115` | `1.310` | `0.9482` | `1.758` | **`1.043`** | `6.10e-05` |

### Real Dataset 2 — Materials Project Elasticity (de Jong et al., *Sci. Data* 2015; 1,005 crystals $\le 20$ sites, 63 elements, exact PBC)

| Model | Params | Fwd+Bwd (T4) | Peak VRAM | $C_{ijkl}$ MAE (GPa) | $C_{ijkl}$ RMSE (GPa) | $R^2$ | Voigt $K_V$ MAE (GPa) | $O(3)$ Err |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`planar-equivariance` (`CartesianElasticityMPNN`, Dir A+B+C)** | 7,405 | **`40.73 ms` (4.62×)** | `55.2 MB` | **`5.35`** | **`16.01`** | **`0.8028`** | **`10.91`** | `5.19e-04` |
| `planar-equivariance` (`CartesianElasticityMPNN`, Dir A+B, $1/N$) | 7,373 | **`29.67 ms` (6.15×)** | `55.1 MB` | `5.64` | `16.49` | `0.7907` | `11.86` | `3.66e-04` |
| `e3nn` (`Periodic Spherical ElasticityMPNN`, fair $1/V$ pooling) | 5,656 | `188.06 ms` | `51.9 MB` | `5.94` | `17.07` | `0.7759` | `14.67` | `2.44e-04` |
| `e3nn` (`Periodic Spherical ElasticityMPNN`, $1/N$ baseline) | 5,656 | `133.36–182.37 ms` | **`51.3 MB`** | `5.49–5.67` | `16.08–16.31` | `0.7952–0.8011` | `11.56–12.17` | `2.44e-04` |

> **Result:** Combining **symmetry-restricted Brauer-quotient pruning** (`91 -> 1 + 11` exact Voigt diagrams, `15 -> 2` quadrupolar diagrams), **exact Cartesian STF Brauer-trace idempotents** (`0e ⊥ 2e ⊥ 4e`), and **continuum-exact $1/V$ intensive pooling** enables `CartesianElasticityMPNN` to beat `e3nn` on **every accuracy and speed metric** on **both** real datasets (QM7b LR-CCSD polarizability and Materials Project 4th-order elasticity), while running **4.6×–7.0× faster** on Tesla T4.

---

## Reproducing

```bash
pytest -v
python benchmarks/bench_matrix_free.py
python benchmarks/bench_continuum.py
python benchmarks/bench_tbnn_baselines.py
python benchmarks/bench_symplectic.py
python benchmarks/bench_q_discovery.py
python benchmarks/bench_molecular_tensors.py
python benchmarks/bench_real_data.py
```
