# Developer Theory & Math Note: Vidal $\Gamma\Lambda$, $S^z$ Block-Diagonal SVD & Complex `SafeSVD` Phase Fix

This note documents the exact algebra, bug fix, and CPU benchmarks for `feat/mps-vidal-sz-svd`, plus a brief boundary note on PR #4's `BesselRadialBasis`.

---

## 1. Complex `SafeSVD.backward` Diagonal Phase Term (Bug Fix)

For a complex matrix $A = U S V^\dagger$ and a real scalar loss $\mathcal{L}(U, S, V^\dagger)$ under PyTorch's Wirtinger convention $d\mathcal{L} = \operatorname{Re}\operatorname{Tr}(\bar{Z}^\dagger dZ)$, let:
$$d\Omega_U = U^\dagger dU, \qquad d\Omega_V = V^\dagger dV, \qquad a_U = U^\dagger \bar{U} - (U^\dagger \bar{U})^\dagger, \qquad a_V = V^\dagger \bar{V} - (V^\dagger \bar{V})^\dagger.$$
From $dC = U^\dagger dA V = d\Omega_U S + dS - S d\Omega_V$, the imaginary diagonal satisfies $\operatorname{Im}\operatorname{diag}(d\Omega_U - d\Omega_V) = S^{-1}\operatorname{Im}\operatorname{diag}(dC)$. For gauge-invariant losses (such as truncated SVD reconstructions $U_{:r} S_{:r} V^\dagger_{:r}$ and MPS expectation values $\langle\psi|H|\psi\rangle$), $\operatorname{Im}\operatorname{diag}(U^\dagger \bar{U} + V^\dagger \bar{V}) = 0$, contributing a **nonzero diagonal phase term** to $J$:
$$J_{\text{diag,phase}} = \tfrac{1}{4}\operatorname{diag}\!\big((a_U - a_V) S_{\text{inv}}\big), \qquad S_{\text{inv}} = \frac{S}{S^2 + \varepsilon}.$$

Previously, `SafeSVD.backward` omitted $J_{\text{diag,phase}}$ in the complex branch:
- On `MPSQuantumPlanarVQE` (`L=8, depth=3, chi=4, q_mode="complex"`), `gamma.grad` returned **`-0.02152537`** instead of the exact central finite difference **`+1.71935674`**.
- After adding $J_{\text{diag,phase}}$, both `dense` and `sz_block` pass `torch.autograd.gradcheck` on square, tall, and wide complex truncated SVDs (`eps=1e-6, atol=1e-5`) and match central finite differences to **`< 1e-6`**.

*(Note: when a truncation cut splits an exact degenerate multiplet—e.g. `chi=3` on the `unit_circle` $|q|=1$ doublet—`topk` itself has a discrete jump across the degeneracy boundary regardless of backward formula.)*

---

## 2. Vidal $\Gamma\Lambda$ (Simple Update) (`canonical_mode="vidal"`)

Plain symmetric splitting stores $(\Lambda^{[j]})^{1/2}\Gamma^{[j]}(\Lambda^{[j+1]})^{1/2}$, which under-weights exterior Schmidt values by a power of $1/2$ during parallel even/odd truncation. Storing explicit bond weights `lam: (L+1, chi)` updates each disjoint bond pair using its full local canonical environment:
$$\Theta_{j,j+1} = \operatorname{diag}(\Lambda^{[j]})\,\Gamma^{[j]}\,\operatorname{diag}(\Lambda^{[j+1]})\,\Gamma^{[j+1]}\,\operatorname{diag}(\Lambda^{[j+2]}),$$
truncates $\tilde{\Theta} = G_{j,j+1}\Theta \approx U_{:\chi} S_{:\chi} V^\dagger_{:\chi}$, sets $\Lambda^{[j+1]}_{\text{new}} = S_{:\chi}/\|S_{:\chi}\|_2$, and divides out exterior weights via a thresholded safe inverse `_safe_lam_inv` ($\tau = 10^{-10}$ in `float64`, $10^{-6}$ in `float32`, zeroing unused padded channels). On exit from `forward_cores()`, $\sqrt{\Lambda}$ is absorbed symmetrically so downstream `compute_energy_and_variance` requires no changes.

**Measured truncation infidelity** (`1 - |<exact|approx>|`, $L=8$, depth=4, `gate_mode="unitary"`, `float64`, vs. exact $\chi=16$ statevector):

| $\chi$ | `symmetric` | `vidal` | Error Reduction |
| :---: | :---: | :---: | :---: |
| 2 | `2.681e-01` | `1.985e-01` | **1.35×** |
| 3 | `1.258e-01` | `8.622e-02` | **1.46×** |
| 4 | `1.670e-03` | `7.090e-04` | **2.35×** |
| 6 | `4.592e-04` | `2.551e-04` | **1.80×** |

---

## 3. $S^z$ Charge-Sector Block-Diagonal SVD (`svd_mode="sz_block"`)

Because the $U_q(\mathfrak{sl}_2)$ cup/cap tensors and both `linear`/`unitary` gates strictly conserve integer Cartan charge $2m_z$ ($|0\rangle \mapsto +1, |1\rangle \mapsto -1$):
- **Analytic cup SVD (`_analytic_cup_svd`):** Replaces `safe_svd(cup_n)` with the exact diagonal-unitary / anti-diagonal-unitary factorization of the anti-diagonal cup tensor, preventing arbitrary unitary mixing of the degenerate $|0\rangle/|1\rangle$ doublet at $|q|=1$.
- **Block-diagonal batched SVD (`_sz_block_svd_batched`):** Keeps discrete `(bond_q, bond_valid)` metadata of shape `(L+1, chi)` **on CPU** (zero GPU syncs for sector discovery). Each bond matrix splits into independent blocks where $q_L[\alpha] + q_{\text{phys}}(s_1) = q_R[\beta] - q_{\text{phys}}(s_2)$. One batched `safe_svd` runs per active sector $q$, the global top-$\chi$ Schmidt modes are gathered across sectors, and `U_k`, `Vh_k` are assembled out-of-place via `scatter_add`.
- **Symmetry guarantee:** Global $\|(S^z_{\text{tot}})|\psi\rangle\| < 10^{-12}$ in `float64` across arbitrary depth, truncation, and real/unit-circle/complex $q$.

**Measured CPU timing** (`forward_cores()`, $L=16$, depth=2, `gate_mode="unitary"`, `float32`, `torch 2.16.0+cpu`):

| $\chi$ | `dense` | `sz_block` | Speedup |
| :---: | :---: | :---: | :---: |
| 8 | 11.37 ms | 30.11 ms | 0.38× |
| 16 | 15.27 ms | 30.98 ms | 0.49× |
| 32 | 30.48 ms | 34.76 ms | 0.88× |
| 48 | 61.76 ms | **39.80 ms** | **1.55×** |

Because Python per-sector dispatch dominates at small $\chi$, `svd_mode="dense"` remains the default pending T4 GPU crossover benchmarks.

---

## 4. Note on `BesselRadialBasis` (PR #4, `c031f3a`)

The quintic polynomial envelope $f_{\text{env}}(x) = 1 - 10x^3 + 15x^4 - 6x^5$ satisfies $f_{\text{env}}(1) = f'_{\text{env}}(1) = f''_{\text{env}}(1) = 0$ ($C^2$-smooth at $r = r_{\max}$ for conservative forces and elasticity). The cutoff factor `(dist > 1e-4)` cleanly masks self-edges ($r = 0$); for distinct atoms ($r \gg 10^{-4}\,\text{\AA}$), $\sin(f_n r)/r$ is $C^\infty$-smooth and well-conditioned (and in the limit $r \to 0$, $\sin(f_n r)/r \to f_n$ remains finite).
