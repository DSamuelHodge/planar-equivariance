# Paper Outline & Abstract Draft

**Working Title:** *Diagrammatic Equivariance Without Spherical Harmonics: Matrix-Free Classical Intertwiners and Differentiable $U_q(\mathfrak{sl}_2)$ Symmetry Learning*

*(Alternative shorter title: **Planar Equivariance: Matrix-Free Intertwiners, Differentiable Quantum Groups, and Learnable Chiral Topology**)*

---

## Abstract (Draft)

Group-equivariant neural networks typically rely on either dense weight-space intertwiner projectors—whose memory scales as $O(n^{2(k+l)})$ and becomes intractable beyond small dimensions or ranks—or specialized spherical-harmonic Clebsch–Gordan pipelines tailored to $O(3)/SE(3)$. We present **planar-equivariance** (`planar_eq`), a unified diagrammatic framework covering both classical matrix groups ($O(n), SO(n), Sp(n), S_n$) and the continuous quantum-group deformation $U_q(\mathfrak{sl}_2)$ in a single PyTorch engine.

First, for classical groups at arbitrary dimension $n$, we factorize each basis partition/Brauer diagram into input permutations, a planar core (adjacent contractions, sparse Levi-Civita $\varepsilon$-tuples, or partition merges/splits), and output permutations, eliminating dense intertwiner matrices and reducing peak activation memory via pool-before-planar readouts and rank-batched common-subexpression elimination (Double-CSE). On an NVIDIA Tesla T4 GPU, native Cartesian $O(3)$ elasticity maps (`4 -> 2`, `C=4`) run **94.6× faster** than `e3nn` (`3.41 ms` vs. `322.32 ms`), `O(3)` `4 -> 4` maps (`C=32`) gain **1.68× speed / −51% VRAM** via rank-batched Double-CSE, real QM7b CCSD polarizability ($\nu=3$ ACE) reaches **$R^2 = 0.9875$ at 3.98× faster** than MACE-style `e3nn`, rMD17 ethanol achieves **12.55 meV / 49.30 meV/Å** at **1.44× faster**, and $Sp(6)$ Hamiltonian flows preserve symplectic structure under non-orthogonal canonical squeezes (`1.76e-05` equivariance error).

Second, for the $n=2$ Temperley–Lieb / Kauffman-bracket sector $U_q(\mathfrak{sl}_2)$, we construct branch-cut-free differentiable braid generators ($\check{R} = AI + A^{-1}U_{\text{TL}}$ and strictly unitary projector gates $U(\theta) = e^{-i\theta P_0}$ for real $q > 0$) paired with a batched-SVD, parallel-scan matrix product state (`MPSQuantumPlanarVQE`) reaching $L = 128$ spins with exact complex `SafeSVD` adjoints, Vidal $\Gamma\Lambda$ truncation, and $S^z$ block-diagonal SVD. Minimizing an MPO-based eigenvalue residual $\|(H(q) - E(q))|\psi_0\rangle\|^2/\|\psi_0\|^2$ recovers unknown $q = e^{\log r + i\gamma}$ from a **single** ground state across gapped, isotropic ($q=1$), and critical root-of-unity regimes (including Jordan-block points with $\kappa(V) > 10^8$) to $< 2.2\times 10^{-8}$ error with zero `H*psi` action labels.

Third, lifting $U_q(\mathfrak{sl}_2)$ to 3D chiral topology via Fibonacci-sphere braid projections (`KauffmanBraidReadout`), we show that making $q$ learnable resolves the phase-aliasing bottleneck of fixed roots of unity: on continuous 3-strand bundle twist regression ($[-2.5\pi, +2.5\pi]$), a **single learned $q$** (`5` features, $\gamma: 0.600 \to 0.383$) achieves **$R^2 = 0.986 \pm 0.006$**, outperforming frozen $q = e^{i\pi/3}$ (`0.042`), a **$3\times$ frozen multi-$q$ ensemble** (`0.798`, `13` features), and local $O(3)/SE(3)$ baselines (`-0.086 / -0.266`). On a Reidemeister-hardened equal-arclength, equal-curvature unknot benchmark (`u(3_1) = 1`), local $O(3)/SE(3)$ collapse to chance (`49.2% / 52.5%`) while a single learned $q$ hits **`100.0% ± 0.0%`** ($\gamma = 0.5493$). On an expanded public RCSB cryo-EM amyloid fibril atlas (**74 PDBs / 136 protofilament stacks** across 5 families, 5-fold PDB-grouped CV, including 8 real right-handed stacks), learnable-$q$ Kauffman–Jones readouts reduce signed helical twist MAE from **`0.470 ± 0.111°`** (apples-to-apples extended-bundle `SE(3)`, $R^2 = 0.256$) to **`0.130 ± 0.038°`** (`Hybrid`, $R^2 = 0.954$, Wilcoxon $p = 1.52 \times 10^{-8}$) and **`0.123 ± 0.023°`** (`Kauffman only`, $R^2 = 0.942$, $\gamma = 0.348$, $p = 2.66 \times 10^{-8}$), while transparently reporting that fold-level family classification (`Hybrid raw` `84.3%` vs. `SE(3) raw` `78.0%`, $p = 0.118$) and short uncrossed 12-residue `NAC_71-82` peptide pairs are dominated by local `SE(3)` geometry.

---

## Target Venue Framing & Core Thesis

- **Primary thesis:** One diagrammatic abstraction—*planar category morphisms executed matrix-free*—yields (i) dramatic speed/memory wins over spherical harmonics and dense projectors across $O(n), SO(n), Sp(n), S_n$, (ii) exact end-to-end differentiable quantum-group discovery at $L = 100+$, and (iii) learnable-Nyquist chiral topological readouts that win **specifically in the multi-crossing / extended-topology regime**.
- **Scope guardrails (explicit in Section 1 & Limitations):**
  - Classical matrix-free layers support arbitrary $n$; `planar_eq.quantum` targets the $n=2$ Temperley–Lieb / Kauffman-bracket sector ($U_q(\mathfrak{sl}_2)$). Higher-rank BMW / $q$-Hecke extensions are left for future work.
  - Biological evaluations position `planar_eq.quantum.bio` strictly as **chiral topological ML** paired with 3D `SE(3)` geometry (not quantum-anyon biology). Task B peptide rankings are **in-silico hypotheses** requiring MD refinement and wet-lab validation.

---

## Section-by-Section Outline

### 1. Introduction
- Two bottlenecks of equivariant deep learning:
  1. Dense weight-space projectors (`EMLP` / constraint solvers) hit an $O(n^{2(k+l)})$ memory wall (`n=4, 5->4` = 256 GB; `n=6, 4->4` = 10.5 TB; `n=8, 4->4` = 1.05 PB).
  2. Spherical-harmonic pipelines (`e3nn`, MACE) require Clebsch–Gordan transforms tied to $O(3)/SE(3)$ and do not generalize naturally to $Sp(n)$, $S_n$, or $U_q(\mathfrak{sl}_2)$.
- Three key contributions (mirroring the 3 experimental pillars).

### 2. Theory & Matrix-Free Diagrammatic Engine (Pillar 1)
- **2.1 Partition/Brauer/Signed-Brauer/Symplectic Diagram Factorization:**
  - $\pi = \sigma_{\text{out}} \circ \text{planar\_core} \circ \sigma_{\text{in}}$ in native `(B, C, *spatial)` layout; sparse $n!$-term Levi-Civita $\varepsilon$-tuples for $SO(n)$; finite-$n$ syzygy pruning (`105 -> 91` for `O(3)` `4 -> 4`).
- **2.2 Rank-Batched Double-CSE (`use_bottleneck_cse="auto"`):**
  - Grouping diagrams by bottleneck rank collapses Python loops into 1 fused BLAS `matmul` per rank.
  - Hardware crossover on T4: `num_basis >= 20` (`4 -> 4`, 91 diagrams: **1.68× faster, −51% VRAM**), single-stack for `num_basis < 20` (`4 -> 2`, 15 diagrams fits L2 cache).
- **2.3 Pool-Before-Planar & Brauer-Quotient Conditioning:**
  - Exact linearity identity $\sum_a \mathcal{L}(g_a(\text{inv}_a) T_a) \equiv \mathcal{L}(\sum_a g_a(\text{inv}_a) T_a)$ cuts elasticity activation VRAM by $N\times$ (`610 → 70.9 MB`).
  - Symmetry-restricted Brauer-quotient removes nullity (`STF_4 -> V_4`: `105 -> 1`, $\kappa(G_{\text{quot}}) = 1.00$; `MinorSym_4 -> V_4`: `105 -> 11`, $\kappa = 13.70$).
- **2.4 Born-Stable Elasticity (`voigt_psd_square`):**
  - 4-index Cartesian contraction `einsum("...ijpq,...pqkl->...ijkl", M, M)` implicitly applies exact orthonormal Mandel weights with strict $O(n)$ equivariance (`atol = 1e-12` in `float64`) and guaranteed $C \succeq 0$.

### 3. Differentiable $U_q(\mathfrak{sl}_2)$ & Parallel-Scan MPS (Pillar 2)
- **3.1 Branch-Cut-Free Kauffman Generators & Strictly Unitary Gate:**
  - $A = \exp(\frac{1}{2}(\log r + i\gamma))$, bilinear $\text{cap} = (0, q^{1/2}; -q^{-1/2}, 0) = -\text{cup}^T$, Kauffman braiding $\check{R} = AI + A^{-1}U_{\text{TL}}$.
  - Identifying non-unitarity of $\check{R}$ for $q \neq \pm 1$ on $\mathbb{C}^{2\otimes L}$ and introducing $U(\theta) = e^{-i\theta P_0}$ (`gate_mode="unitary"`, $\|UU^\dagger - I\| < 10^{-14}$, $4\chi^2$ rank-1 action) plus real-only `mlp_tanh`.
- **3.2 Vectorized Batched-SVD Hybrid-Scan MPS:**
  - Static `(L, chi, 2, chi)` storage, batched even/odd brickwork `safe_svd` (exact complex diagonal phase adjoint), Vidal $\Gamma\Lambda$, $S^z$ block-diagonal SVD.
  - Hardware-calibrated `env_mode="auto"` on T4: fused L+R Kogge–Stone ($\chi \le 8$: **7.0×–18.3×** vs. seq), Hybrid Blocked ($9 \le \chi \le 16$: **6.81×** vs. seq at $L=64, \chi=12$), Sequential ($\chi > 16$).
- **3.3 Non-Hermitian MPO Eigenvalue Residual & Jordan-Block Stability:**
  - Exact $D_W = 5$ MPO for $H(q) - E(q) I$, complex Rayleigh quotient via `compute_biorthogonal_expectation`.
  - Why residual minimization sidesteps Jordan-block eigenvector blowup ($\kappa(V) = 8.17\times 10^8$ at $\gamma = \pi/2$, yet residual error stays $1.12\times 10^{-7}$ with `max |grad| = 0.386`).

### 4. Learnable-$q$ Chiral Topology & Braid Readouts (Pillar 3)
- **4.1 3D-to-Braid Projection & Exact Quantum Trace:**
  - Antipodal-closed Fibonacci sphere ($M = 16$), signed crossings, exact Kauffman trace $\text{tr}_q(B) = \operatorname{Tr}((-K)^{\otimes m} B)$ with `|V_{3_1}(q) - V_{3_1*}(q^-1)| = 7.20e-16` and `tr_q(3_1) = tr_q(3_1*) = 2` at $q = 1$.
  - `include_writhe_feature=False` isolates pure quantum-braid chirality.
- **4.2 Topological Nyquist Tuning Mechanism:**
  - Why frozen roots of unity alias over wide twist ranges (`[-2.5pi, +2.5pi]`: `q=e^{i pi/3}` $R^2 = 0.042$; 3× frozen multi-$q$ ensemble $R^2 = 0.798$), whereas gradient descent shifts $\gamma: 0.600 \to 0.383$ to stay injective (**$R^2 = 0.986$**).
- **4.3 Reidemeister-Hardened Knot vs. Unknot Benchmark (Task c-hard):**
  - Unknotting-number $u(3_1) = 1$ crossing-switched unknots vs. crossing-free-bumped trefoils with matched arclength (`6.5814` vs. `6.5955`), curvature (`0.6430` vs. `0.6565`), and crossings (`5.29` vs. `5.41`): `Local O(3)` `49.2% ± 2.4%`, `Local SE(3)` `52.5% ± 2.0%`, `q=1` `61.7% ± 4.2%`, `q=e^{i\pi/3}` `78.3% ± 2.4%`, 3× frozen grid (13f) `100.0%`, single learned `q=unit_circle` (5f) **`100.0% ± 0.0%`** ($\gamma = 0.5493$), `q=complex` `99.2% ± 1.2%` ($\gamma = 0.5331$).

### 5. Experiments

#### Table 1 — Classical Matrix-Free Suite, Memory Wall & Real Chemistry/Materials (T4 GPU)
- `O(n)` `4 -> 2` scaling up to `n=16` (`1.43 ms`, `18.6 MB` vs. dense OOM `17.3 GB+`).
- `n=3` elasticity `4 -> 2` vs. `e3nn`: **`3.41 ms` vs. `322.32 ms` (94.6×)**.
- CFD turbulence closure vs. TBNN (`Realizable`): `MSE 8.09e-07` ($R^2 = 0.9997$, `0.0%` Lumley violations, `3.10 ms`).
- $Sp(6)$ Hamiltonian dynamics under hyperbolic squeeze: `R^2 = 0.9923`, equivariance error `1.76e-05` (vs. MLP `R^2 = 0.6475`, err `13.8`).
- QM7b LR-CCSD ($\nu=3$ ACE): `RMSE 1.037`, `R^2 = 0.9875`, **`24.60 ms` (3.98× vs. MACE-style `e3nn`)**.
- MP Elasticity ($\nu=3$ ACE): `MAE 5.36 GPa`, `R^2 = 0.8038`, **`47.67 ms` (3.41× vs. MACE-style `e3nn`)**.
- rMD17 Ethanol ($\nu=3$): `E=12.55 meV`, `F=49.30 meV/Å`, **`69.69 ms` (1.44× vs. MACE-style `e3nn`)**.
- Aspirin CPU (`21` atoms): `E=46.39 meV`, `F=88.85 meV/Å` *(mark T4 head-to-head as pending/future)*.

#### Table 2 — Differentiable `U_q(sl_2)` Recovery & MPS Scaling
- Single-ground-state inverse `q` recovery (zero `H*psi` labels): **7/7** converged (`err 5.4e-10 – 2.2e-08`, residual `3.7e-18 – 2.2e-16`).
- Noisy SNR sweep (10–$\infty$ dB) & joint $(q, J, h_z)$ recovery (`8/8` random initializations).
- Root-of-unity Jordan-block stress test ($\gamma = \pi/2, \pi/3, \pi/4, \pi/5, \pi/6$) and $q \to 1$ BKT gradient stability (`max |grad| = 1.223`, finite down to $\gamma = 0.0$).
- `MPSQuantumPlanarVQE` scaling up to $L=128$ (T4 for $L=12..100, \chi=6..32$; CPU for $L=32..128$ Hybrid `3.50×` vs. Seq).

#### Table 3 — Synthetic Chiral Topology & Reviewer-Proofed Ablations (Phase 2)
- Task (a) Trefoil $3_1$ vs. $\overline{3_1}$: `100.0%` (`q != 1`) vs. `56.2%` (`q=1`), `26.0%` (`Local O(3)` z-scored), `47.9%` (`Local SE(3)` z-scored).
- Task (b) 3-Strand Twist $R^2$: **`0.986`** (1 learned $q$, 5 feats) vs. `0.798` (3× frozen multi-$q$, 13 feats), `0.042` (frozen $\pi/3$), `-0.039` (`q=1`), `-0.776` (`Local SE(3)` z-scored).
- Task (c-hard) Equal-Arclength, Equal-Curvature Reidemeister-Hardened Unknot (5f learned vs. 13f 3× frozen grid): `Local O(3)` `49.2%`, `Local SE(3)` `52.5%`, `q=1` `61.7%`, `q=e^{i\pi/3}` `78.3%`, 3× frozen `100.0%`, learned `q=unit_circle` **`100.0%`** ($\gamma = 0.5493$), `q=complex` `99.2%` ($\gamma = 0.5331$).

#### Table 4 — Real Public RCSB Cryo-EM Amyloid Fibril Atlas & Honest Task B Scoping (Phase 3)
- Expanded 5-family cohort (**74 PDBs / 136 stacks**: `alpha_syn` 22/40, `tau` 18/29, `abeta` 14/26, `tdp43` 8/12, `iapp` 12/29; twist `[-4.153°, +2.004°]`), 5-fold PDB-grouped CV (zero chain leakage), strict apples-to-apples `SE(3) only (ext bundle)` + `SE(3) only (raw stack)` baselines (`extend_helical_bundle` uses only deposited cryo-EM transforms, no external label):
  - **Task A2 (signed twist, deg/layer):** `SE(3) raw` `0.787 ± 0.134` ($R^2 = -0.214$), `SE(3) ext` `0.470 ± 0.111` ($R^2 = 0.256$), `Hybrid(ext) q=1` `0.344 ± 0.166` ($R^2 = 0.491$), `Hybrid(ext) q=pi/3` `0.342 ± 0.134` ($R^2 = 0.546$), **`Hybrid(ext) q=unit_circle` `0.130 ± 0.038` ($R^2 = 0.954$, $\gamma = 0.445$)**, **`Kauffman only` `0.123 ± 0.023` ($R^2 = 0.942$, $\gamma = 0.348$)**.
  - **PDB-clustered paired significance (10,000 resamples, 74 PDBs):** `Kauffman` vs. `SE(3) ext` $\Delta = -0.343°$ (`95% CI [-0.522, -0.200]`, $t = -4.66$, $p_t = 1.40 \times 10^{-5}$, Wilcoxon $p = 2.66 \times 10^{-8}$); `Hybrid(ext)` vs. `SE(3) ext` $\Delta = -0.339°$ (`[-0.516, -0.199]`, $t = -4.65$, $p_t = 1.47 \times 10^{-5}$, Wilcoxon $p = 1.52 \times 10^{-8}$); `Kauffman` vs. `Hybrid(ext) q=1` $\Delta = -0.221°$ (`[-0.366, -0.109]`, $t = -3.60$, $p_t = 5.73 \times 10^{-4}$, Wilcoxon $p = 2.89 \times 10^{-6}$).
  - **Task A1 (5-family classification):** `SE(3) raw` `78.0% ± 4.0%`, `SE(3) ext` `82.4% ± 7.9%`, `Hybrid(ext) unit_circle` `75.7% ± 5.0%` ($p = 0.346$, n.s.), `Hybrid(raw) unit_circle` **`84.3% ± 5.3%`** (`+6.6 pp` vs. `SE(3) raw`, `95% CI [-2.3, +16.0]`, $p = 0.118$, n.s.).
- Real right-handed cryo-EM chirality cohort (`6SHS`, `8EZD`, `7PY2`, `8CG3`, `8CGG`, `8CGH` — 8 RH stacks).
- Task B `6CU7` `NAC_71-82` (explicit **in-silico geometric proxy**): `SE(3) only` `+0.973` vs. `Hybrid` `+0.975` vs. `Kauffman only` `+0.293` — honest delineation of the short uncrossed regime.

### 6. Related Work
- Equivariant linear layers & projectors (`EMLP` Finzi et al. 2021; `G-CNN` Cohen & Welling 2016; `Equivariant Transformer` / tensor networks).
- Spherical-harmonic atomistic potentials (`e3nn` Geiger & Smidt 2022; `NequIP` Batzner et al. 2022; `MACE` Batatia et al. 2022; `cuEquivariance`).
- Turbulence & continuum mechanics (`TBNN` Ling et al. 2016).
- Quantum-group symmetries, Temperley–Lieb / XXZ chains, and knot-invariant ML (Kauffman 1987; Pasquier & Saleur 1990; topological/braid descriptors for biomolecules).

### 7. Limitations, Negative Findings & Future Work
- **Scope:** `planar_eq.quantum` covers $n=2$ ($U_q(\mathfrak{sl}_2)$); extending to BMW / $q$-Hecke algebras unlocks higher-rank quantum equivariance.
- **Biological scoping:** Short uncrossed peptides (`NAC_71-82`) are saturated by local `SE(3)` + hydropathy; Task B rankings are strictly geometric proxy hypotheses pending MD + wet-lab validation.
- **Hardware follow-ups:** T4 calibration of `sz_block` vs. `dense` SVD crossover, Triton/Inductor fusion of the Hybrid Blocked in-chunk sweep to push its sweet spot down to $\chi \le 8$ and past $\chi = 16$, and T4 head-to-head rMD17 Aspirin vs. `e3nn`.
- **Topological follow-ups:** Expanding multi-strand braid extraction ($m \ge 4$ strands) for knotted proteins and multi-protofilament supercoils.

### 8. Conclusion & Reproducibility
- Open-source repository: `https://github.com/DSamuelHodge/planar-equivariance`, CI (`Python 3.10–3.12`), one-command benchmark reproduction scripts + checked-in `.results.json` files.
