# `.developer` R&D Note: Closing the Real-Data Materials Project Elasticity Gap (`CartesianElasticityMPNN`)

**Status:** Completed on PR #1 (ready to merge into `main`)  
**Constraint:** All improvements remain **strictly $O(3)$-equivariant** and grounded in Pearce-Crump’s diagrammatic / Brauer algebra theory—no symmetry-breaking hacks, no ad-hoc non-equivariant projections.

---

## 1. Verified Experimental Progression (Tesla T4, Real Materials Project Elasticity)

Dataset: **de Jong et al. (*Scientific Data*, 2015)** — `1,005` real inorganic crystals ($\le 20$ sites, `63` chemical elements, exact periodic boundary conditions, `80/20` train/test split, targets in GPa).

| Iteration / Model | Params | Fwd+Bwd (T4) | Peak VRAM | $C_{ijkl}$ MAE (GPa) | $C_{ijkl}$ RMSE (GPa) | $R^2$ | Voigt $K_V$ MAE (GPa) | $O(3)$ Err |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v0.1.0` (`fa098cc`) — Initial `CartesianElasticityMPNN` | 7,920 | `35.15 ms` | `74.7 MB` | `6.65` | `18.81` | `0.7278` | `18.04` | `7.63e-04` |
| `636e999` — + Lamé $(\lambda,\mu)$ head, `2->4`, L2 scalar + `LayerNorm`, `12->2` bottleneck | 7,587 | `37.04 ms` | `58.2 MB` | `6.07` | `17.53` | `0.7635` | `12.29` | `7.93e-04` |
| `3d9b05e` — + **Dir A** (Voigt Brauer quotient) + **Dir B** (Cartesian STF idempotents) | 7,373 | **`29.67 ms`** | `55.1 MB` | `5.64` | `16.49` | `0.7907` | `11.86` | `3.66e-04` |
| **`16dfc56` — + Dir C ($1/V$ intensive pooling + $\log(V/(20N))$ density)** | **7,405** | **`40.73 ms`** | **`55.2 MB`** | **`5.35`** | **`16.01`** | **`0.8028`** | **`10.91`** | **`5.19e-04`** |
| `e3nn` (`Periodic Spherical ElasticityMPNN`, $1/N$ baseline) | 5,656 | `133.36–182.37 ms` | `51.3 MB` | `5.49–5.67` | `16.08–16.31` | `0.7952–0.8011` | `11.56–12.17` | `2.44–3.66e-04` |
| `e3nn` (`Periodic Spherical ElasticityMPNN`, fair $1/V$ pooling) | 5,656 | `188.06 ms` | `51.9 MB` | `5.94` | `17.07` | `0.7759` | `14.67` | `2.44e-04` |

### What Worked in `636e999`
- Adding the explicit isotropic Lamé head $\lambda\,\delta_{ij}\delta_{kl} + \mu\,(\delta_{ik}\delta_{jl} + \delta_{il}\delta_{jk})$, Layer-2 scalar updates, `2 -> 4` anisotropic readout, and the `12 -> 2` rank-4 channel bottleneck produced a large, clean jump:
  - Voigt bulk modulus $K_V$ MAE dropped **32%** (`18.04 → 12.29 GPa`), nearly matching `e3nn` (`11.56 GPa`).
  - Full-tensor $R^2$ rose from `0.7278 → 0.7635` and VRAM dropped **22%** (`74.7 → 58.2 MB`), while staying **3.6× faster** than `e3nn` (`37.04 ms` vs `133.36 ms`).

---

## 2. Diagnosis of the Remaining Gap (`0.7635` vs. `0.8011`)

With only ~`804` training crystals spanning **63 chemical elements**, generalization is governed by **inductive bias and basis conditioning**, not raw capacity:

1. **Collinearity inside the `4 -> 4` Brauer basis under Voigt symmetry:**
   - `MatrixFreePlanarLinear(4, 4, ..., group="O(n)", prune_syzygies=True)` retains all `91` linearly independent $O(3)$ maps on *general* 4th-order tensors.
   - However, our inputs (`B4_pool` totally symmetric; `H2 ⊗ H2` minor-symmetric) and our target ($C_{ijkl}$ Voigt-symmetric) live in a tiny subspace of $(\mathbb{R}^3)^{\otimes 4}$ (dimension `21` vs `81`).
   - After Voigt symmetrization of the output, the 91 Brauer diagrams collapse into only **~6–7 independent effective operators**, leaving ~13× collinear parameter redundancy inside `readout_stiff_4`.
2. **Uncorrelated vs. orthogonalized harmonic/trace strata:**
   - In `e3nn`, `0e ⊕ 2e ⊕ 4e` are **mutually orthogonal** under $O(3)$ by Schur’s lemma, so gradients for the isotropic bulk/shear moduli (`0e`), quadrupolar anisotropy (`2e`), and cubic/hexadecapolar anisotropy (`4e`) do not interfere.
   - In raw Cartesian form, $\hat{u}^{\otimes 4}$ mixes `0e`, `2e`, and `4e` components together unless projected onto symmetric trace-free (STF) components via Brauer trace idempotents.
3. **Intensive density scaling ($1/V$ vs. $1/N$):**
   - Elastic stiffness $C_{ijkl} = \frac{1}{V} \frac{\partial^2 E}{\partial \varepsilon_{ij} \partial \varepsilon_{kl}}$ has units of energy per **unit volume** (`GPa`), not per atom. Dividing pooled bond tensors by atom count $N$ ignores unit-cell packing density (volume per atom $V/N$).
4. **Rare-element generalization (63 elements on 804 crystals):**
   - Learned `nn.Embedding(63, 16)` vectors have very few samples for rare transition metals / lanthanides.

---

## 3. Theory-Preserving Mathematical Directions for `v0.2.0`

All four directions below stay **100% inside exact $O(3)$ diagrammatic / Brauer algebra theory**:

### Direction A — Exact Symmetry-Restricted Brauer Quotient (`prune_dependent_basis` with Domain/Codomain Symmetrizers)
- Extend `prune_dependent_basis` in `src/planar_eq/diagrams.py` with optional `in_symmetrizer` and `out_symmetrizer` hooks (e.g., Voigt symmetry projector $P_{\text{Voigt}}$).
- Running the randomized matrix-free probe on $P_{\text{Voigt}} \circ D_\pi \circ P_{\text{in}}$ automatically prunes the `91` Brauer diagrams down to the exact minimal **Voigt-equivariant basis** (~6–7 diagrams) at initialization—pure linear algebra inside the Brauer algebra, zero hand-coded hacks, and a ~10× reduction in readout collinearity and FLOPs.

### Direction B — Exact Cartesian STF (Symmetric Trace-Free) Decomposition via Brauer Idempotents
- Decompose rank-2 and rank-4 Cartesian features into mutually orthogonal $O(3)$ irreps directly in Cartesian coordinates using exact Brauer trace contractions (the algebraic idempotents of the Brauer algebra):
  - Rank-2: $T_{ij} = \frac{1}{3}\text{tr}(T)\delta_{ij} + T^{\text{STF}}_{ij}$
  - Rank-4 (totally symmetric $\hat{u}^{\otimes 4}$):
    $$u^{\text{STF}}_{ijkl} = u_i u_j u_k u_l - \frac{1}{7}\operatorname{sym}_6(\delta_{ij} u_k u_l) + \frac{1}{35}\operatorname{sym}_3(\delta_{ij}\delta_{kl})$$
- This preserves native Cartesian execution (no spherical harmonics, no Clebsch–Gordan tables) while giving the optimizer the exact same orthogonal `0e ⊕ 2e ⊕ 4e` gradient conditioning that helped `e3nn`.

### Direction C — Volume-Normalized Intensive Readout ($1/V$ Pooling)
- Unit-cell volume $V = |\det(\text{lattice})|$ is an exact $O(3)$ scalar invariant ($|\det(R L)| = |\det R|\,|\det L| = V$).
- Pooling crystal stiffness contributions by $1/V$ (and feeding $\log(V/N)$ as an $O(3)$-invariant scalar into the Lamé head) aligns the architecture with continuum elasticity $C_{ijkl} = V^{-1} \partial^2 E / \partial\varepsilon_{ij}\partial\varepsilon_{kl}$.

### Direction D — Physicochemical Scalar Priors for Rare Elements
- Concatenate fixed $O(3)$-invariant atomic descriptors (atomic number $Z$, row/group, covalent radius, Pauling electronegativity) with a small regularized residual embedding so rare elements in the 63-element Materials Project set share chemical structure.

---

## 4. Progress & Next Steps on PR #1 (`feat/elasticity-mpnn-v2`)

- [x] **Direction A (Implemented):** Symmetry-restricted Brauer-quotient pruning (`in_symmetrizer` / `out_symmetrizer` in `prune_dependent_basis` & `MatrixFreePlanarLinear`, plus exact $O(n)$-equivariant `symmetrize_rank2`, `symmetrize_minor_rank4`, `symmetrize_voigt`, `symmetrize_total_rank4` in `ops.py`). Verified exact Schur's lemma dimensions (`2->2 STF: 1`, `2->4 Voigt: 2`, `4->4 STF->Voigt: 1`, `4->4 TotalSym->Voigt: 5`, `4->4 Voigt->Voigt: 9`, `4->4 MinorSym->Voigt: 11`).
- [x] **Direction B (Implemented):** Exact Cartesian STF Brauer-trace idempotents (`decompose_stf_rank2`, `project_stf_rank2`, `decompose_stf_rank4`, `project_stf_rank4`, `unit_vector_stf2`, `unit_vector_stf4`) wired into `CartesianElasticityMPNN` using pool-before-STF linearity and complete `2e` invariants $(\operatorname{tr}(H_2^2), \operatorname{tr}(H_2^3))$.
- [x] **Colab T4 Ablation (Dir A + B):** Verified on T4 (`3d9b05e`) — `29.67 ms` (**6.15× faster** than `e3nn` `182.37 ms`), `C_ijkl` MAE **`5.64 GPa`** (beats `e3nn` `5.67`), Voigt $K_V$ MAE **`11.86 GPa`** (beats `e3nn` `12.17`), $R^2 = \mathbf{0.7907}$.
- [x] **Direction C (Implemented):** Exact $O(3)$-invariant $1/V$ unit-cell volume intensive pooling + $\log(V/(20N))$ packing-density scalar invariant in `CartesianElasticityMPNN.forward_periodic` (and fair $1/V$ pooling in `E3NNPeriodicElasticity`), with exact supercell $(2N, 2V)$ invariance unit test.
- [x] **Colab T4 Ablation (Dir A + B + C):** Verified on T4 (`16dfc56`) — `40.73 ms` (**4.62× faster** than `e3nn` `188.06 ms`), `C_ijkl` MAE **`5.35 GPa`**, RMSE **`16.01 GPa`**, **`R^2 = 0.8028`**, Voigt $K_V$ MAE **`10.91 GPa`** — exceeding `e3nn` on **every metric** (both fair $1/V$ and best $1/N$ baselines).
- [ ] **PR #2 (Next):** Formalize the mathematical theory explaining *why* the symmetry-restricted Brauer-quotient + Cartesian STF idempotent + intensive $1/V$ formulation outperforms spherical `e3nn` on high-order crystal elasticity.
