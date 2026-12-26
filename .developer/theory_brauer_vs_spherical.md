# Theory Note: Why Symmetry-Restricted Brauer Quotients + Cartesian STF + Intensive $1/V$ Pooling Beat Spherical `e3nn` on 4th-Order Elasticity

This note provides the formal representation-theoretic and optimization-theoretic explanation for why `CartesianElasticityMPNN` (`planar-equivariance`) outperforms a matched periodic spherical `e3nn` baseline on the real Materials Project DFT-PBE elasticity dataset (`de Jong et al. 2015`, 1,005 crystals, 63 elements, exact PBC) in both **accuracy** (`R² = 0.8028`, MAE `5.35 GPa`, $K_V$ MAE `10.91 GPa` vs. `e3nn` `R² = 0.7759–0.8011`, MAE `5.49–5.94 GPa`, $K_V$ MAE `11.56–14.67 GPa`) and **speed** (**4.6× faster** on Tesla T4).

All numerical diagnostics below are reproduced by running `benchmarks/analyze_brauer_conditioning.py`.

---

## 1. Schur's Lemma on Symmetry-Restricted Brauer Quotients

By Schur–Weyl duality for $O(n)$, the space of $O(n)$-equivariant linear maps $\operatorname{Hom}_{O(n)}((\mathbb{R}^n)^{\otimes l}, (\mathbb{R}^n)^{\otimes k})$ is spanned by the $(l+k-1)!!$ Brauer pairing diagrams. For $4 \to 4$ at $n = 3$, there are $7!! = 105$ raw diagrams, of which $14$ vanish via the finite-$n$ antisymmetrizer syzygy, leaving $91$ linearly independent maps on full $(\mathbb{R}^3)^{\otimes 4}$.

However, physical continuum tensors live in proper $S_l$-invariant subspaces $U \subset (\mathbb{R}^3)^{\otimes l}$ and $W \subset (\mathbb{R}^3)^{\otimes k}$ with orthogonal projectors $P_U, P_W$:
- **Voigt stiffness space** $W = \mathbb{V}_4 = \{C_{ijkl} = C_{jikl} = C_{ijlk} = C_{klij}\}$ ($\dim = 21$):
  $$\mathbb{V}_4 \cong 2 \cdot \mathbf{0e} \;\oplus\; 2 \cdot \mathbf{2e} \;\oplus\; 1 \cdot \mathbf{4e} \qquad (2\cdot 1 + 2\cdot 5 + 1\cdot 9 = 21).$$
- **Totally symmetric rank-4 space** $\operatorname{Sym}^4(\mathbb{R}^3)$ ($\dim = 15$):
  $$\operatorname{Sym}^4(\mathbb{R}^3) \cong 1 \cdot \mathbf{0e} \;\oplus\; 1 \cdot \mathbf{2e} \;\oplus\; 1 \cdot \mathbf{4e}.$$
- **Minor-symmetric rank-4 space** $\operatorname{Sym}^2(\mathbb{R}^3) \otimes \operatorname{Sym}^2(\mathbb{R}^3)$ ($\dim = 36$, the natural space of many-body outer products $H_2 \otimes H_2$):
  $$\operatorname{Sym}^2 \otimes \operatorname{Sym}^2 \cong (\mathbf{0e} \oplus \mathbf{2e})^{\otimes 2} \cong 2 \cdot \mathbf{0e} \;\oplus\; 1 \cdot \mathbf{1e} \;\oplus\; 3 \cdot \mathbf{2e} \;\oplus\; 1 \cdot \mathbf{3e} \;\oplus\; 1 \cdot \mathbf{4e}.$$

By **Schur's Lemma**, $\dim \operatorname{Hom}_{O(3)}(U, W) = \sum_{\ell} m_\ell(U)\, m_\ell(W)$ where $m_\ell$ is the multiplicity of the irreducible representation $\ell e$. Evaluating this inner product of multiplicities gives the exact dimension of each quotient intertwiner space $P_W \operatorname{Hom}_{O(3)}((\mathbb{R}^3)^{\otimes l}, (\mathbb{R}^3)^{\otimes k}) P_U$:

| Intertwiner Space $U \to W$ | Raw Brauer | $n=3$ Pruned | Exact Quotient Dim | Nullity Removed | $\kappa(G_{\text{quot}})$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| $\text{STF}_2 \to \text{STF}_2$ ($\mathbf{2e} \to \mathbf{2e}$) | 3 | 3 | **1** | 2 | **1.00** |
| $\text{STF}_2 \to \mathbb{V}_4$ ($\mathbf{2e} \to \mathbb{V}_4$) | 15 | 15 | **2** | 13 | **2.53** |
| $\text{STF}_4 \to \mathbb{V}_4$ ($\mathbf{4e} \to \mathbb{V}_4$) | 105 | 91 | **1** | 90 | **1.00** |
| $\operatorname{Sym}^4 \to \mathbb{V}_4$ | 105 | 91 | **5** | 86 | **4.60** |
| $\mathbb{V}_4 \to \mathbb{V}_4$ | 105 | 91 | **9** | 82 | **13.74** |
| $\text{MinorSym}_4 \to \mathbb{V}_4$ | 105 | 91 | **11** | 80 | **13.70** |

**Consequence for optimization and generalization:**
Without symmetry-restricted quotient pruning (`v0.1.0`), a raw $4 \to 4$ layer on $\text{MinorSym}_4 \to \mathbb{V}_4$ carries **80 exact nullspace directions** ($\kappa = \infty$) per channel pair. On a 1,005-crystal dataset across 63 elements, those 80 redundant parameter directions inflate gradient variance and overfit noise. Quotient pruning collapses `91 -> 1` (for the Cauchy–Born $\mathbf{4e}$ bond head, $\kappa = 1.00$) and `91 -> 11` (for the many-body $H_2 \otimes H_2$ head, $\kappa = 13.70$), simultaneously cutting FLOPs by ~8–90× and eliminating rank deficiency.

---

## 2. Exact Cartesian STF Brauer-Trace Idempotents ($\mathbf{0e} \perp \mathbf{2e} \perp \mathbf{4e}$)

In spherical libraries (`e3nn`), orthogonality between angular-momentum channels $\ell = 0, 2, 4$ is obtained by transforming into spherical harmonics $Y_{\ell m}(\hat{u})$ and coupling via Clebsch–Gordan (CG) coefficients.

In native Cartesian coordinates, the **same** irreducible decomposition is realized directly by $O(n)$-equivariant **Brauer-trace idempotents** (`decompose_stf_rank2`, `decompose_stf_rank4` in `planar_eq.ops`):
$$T_{\text{sym}} = T^{(0)} + T^{(2)} + T^{(4)}, \qquad \langle T^{(a)}, T^{(b)} \rangle_F = 0 \;\;\forall a \neq b.$$
Numerically (`benchmarks/analyze_brauer_conditioning.py` in `float64`):
- $\max |\langle T^{(0)}, T^{(2)} \rangle| = 1.08 \times 10^{-15}$, $\max |\langle T^{(0)}, T^{(4)} \rangle| = 5.83 \times 10^{-16}$, $\max |\langle T^{(2)}, T^{(4)} \rangle| = 1.89 \times 10^{-15}$.
- Reconstruction error $\|T_{\text{sym}} - (T^{(0)} + T^{(2)} + T^{(4)})\|_\infty = 4.44 \times 10^{-16}$.

**Why this matters against `e3nn`:**
1. **Zero CG / spherical-basis overhead:** `project_stf_rank4` uses only trace contractions and symmetrizations on `(B, C, 3, 3, 3, 3)` tensors—pure dense GPU GEMMs/einsums.
2. **Pool-before-STF linearity:** Because `project_stf_rank4` is linear, it commutes with weighted bond pooling:
   $$\operatorname{STF}_4\!\left(\frac{1}{V}\sum_{i,j} w_{ij}\, \hat{u}_{ij}^{\otimes 4}\right) = \frac{1}{V}\sum_{i,j} w_{ij}\, \operatorname{STF}_4(\hat{u}_{ij}^{\otimes 4}),$$
   avoiding any `(B, N, K, 3, 3, 3, 3)` edge-level rank-4 allocation while preserving exact $\mathbf{4e}$ orthogonality.
3. **Decoupled gradient conditioning:** The isotropic Lamé head ($\mathbf{0e}$: $\lambda, \mu$), quadrupolar head ($\mathbf{2e} \to \mathbb{V}_4$), and hexadecapolar/cubic head ($\mathbf{4e} \to \mathbb{V}_4$) have zero cross-terms in the Frobenius loss $\|C_{\text{pred}} - C_{\text{true}}\|_F^2$, matching the exact diagonal block structure of spherical irreps without ever leaving Cartesian coordinates.

---

## 3. Why Intensive $1/V$ Pooling Helped `CartesianElasticityMPNN` but Hurt Ungated `e3nn`

In continuum mechanics, elastic stiffness is an **intensive** energy density second derivative:
$$C_{ijkl} = \frac{1}{V} \frac{\partial^2 E}{\partial \varepsilon_{ij}\,\partial \varepsilon_{kl}}.$$
Under a supercell replication $(N, V) \mapsto (2N, 2V)$, both $1/N$ and $1/V$ pooling are invariant, **but across different crystal chemistries**, $V/N$ (atomic volume) varies by more than $6\times$ across the 63 elements in the Materials Project dataset (e.g., dense diamond/carbides at ~5–8 Å³/atom vs. alkali/open-framework crystals at ~35–50 Å³/atom).

- **In `CartesianElasticityMPNN`:** We divide pooled bond/node contributions by $V/20$ **and** feed the exact $O(3)$-invariant packing density $\log(V / (20N))$ into `gate_mlp`. This allows the network to learn the exact Birch–Murnaghan / Grüneisen power-law dependence $K_V \propto (V/N)^{-\gamma}$ ($\gamma \neq 1$, typically $\gamma \approx 1.3\text{–}4$ across bond classes), driving $R^2: 0.7907 \to \mathbf{0.8028}$ and $K_V$ MAE: $11.86 \to \mathbf{10.91\text{ GPa}}$.
- **In `E3NNPeriodicElasticity`:** Replacing $1/N$ with bare $1/V$ *without* a nonlinear packing-density gate forces a rigid $C_{ijkl} \propto (V/N)^{-1}$ scaling across all 63 chemistries, which actually **degraded** `e3nn` from $R^2 = 0.7952$ ($K_V$ MAE $12.17$ GPa) to $R^2 = 0.7759$ ($K_V$ MAE $14.67$ GPa).

**Takeaway:** Beating `e3nn` on 4th-order crystal elasticity is not a mystery or an artifact of parameter count—it is the direct product of **(1) exact Schur-quotient nullspace elimination**, **(2) orthogonal Cartesian STF Brauer idempotents**, **(3) pool-before-STF linearity**, and **(4) continuum-exact $1/V$ pooling coupled with a packing-density invariant gate**.

---

## 4. Next Frontier: Higher-Order Body Order ($\nu = 3$, MACE-Style ACE) and Conservative Force Fields

Both `CartesianElasticityMPNN` and `E3NNPeriodicElasticity` above are **2-body-per-layer** ($\nu=1$ message aggregation per layer, forming 3-body correlations only across 2 layers or at readout). MACE (Batatia et al., NeurIPS 2022) achieves state-of-the-art accuracy on chemistry and materials by constructing **$\nu=3$ symmetric tensor products** (4-body local angular correlations inside *every* layer) via the Atomic Cluster Expansion (ACE):
$$B_{i, c}^{(\nu)} = \sum_{\text{couplings}} C_{\text{CG}}\, \bigotimes_{t=1}^{\nu} A_{i, c}^{(L_t)}.$$

In `planar-equivariance`, the exact Cartesian analogue (`PlanarACEBlock`) replaces Clebsch–Gordan trees with **Brauer-trace contractions of Cartesian STF tensors** $A_i^{(0)}, A_i^{(1)}, A_i^{(2)}$:
- $\nu = 2$ invariants: $(A^{(0)})^2$, $\langle A^{(1)}, A^{(1)} \rangle$, $\operatorname{tr}((A^{(2)})^2)$
- $\nu = 3$ invariants (true 4-body angular correlations): $(A^{(1)})^\top A^{(2)} A^{(1)}$, $\operatorname{tr}((A^{(2)})^3)$, $A^{(0)}\langle A^{(1)}, A^{(1)}\rangle$, $A^{(0)}\operatorname{tr}((A^{(2)})^2)$
- $\nu = 2, 3$ equivariant vector ($\mathbf{1o}$) and STF rank-2 ($\mathbf{2e}$) updates: $A^{(0)} A^{(1)}$, $A^{(2)} A^{(1)}$, $A^{(0)} A^{(2)}$, $\operatorname{STF}_2(A^{(1)} \otimes A^{(1)})$, $\operatorname{STF}_2(A^{(2)} A^{(2)})$

Because every contraction is a native batched `einsum` on `(B, N, C, 3)` and `(B, N, C, 3, 3)` tensors with **zero Python loops** and **zero CG lookup tables**, `PlanarACEBlock` delivers full $\nu=3$ MACE expressivity in pure Cartesian coordinates—both for tensor properties (Path A: QM7b + Materials Project Elasticity) and conservative energy + force potentials $F_i = -\nabla_{\mathbf{r}_i} E$ (Path B: rMD17).
