---
title: Differentiable U_q(sl_2) & MPS VQE
description: Learnable complex deformation parameter q = exp(log r + i gamma) inside braided ribbon primitives and vectorized GPU/TPU MPS VQE.
---

# Differentiable `U_q(sl_2)` & Symmetry Discovery (Track 2)

`planar_eq.quantum` treats the quantum-group deformation parameter

$$q = e^{\log r + i\gamma}, \qquad \Delta = \tfrac{1}{2}(q + q^{-1})$$

as a continuous, differentiable parameter inside the categorical primitives (`cap`, `cup`, `R_check`, `R_check_inv`) of the Drinfeld–Jimbo / Pasquier–Saleur $U_q(\mathfrak{sl}_2)$ braided ribbon category.

## Deformation Regimes (`q_mode`)

- `q_mode="real"`: $\gamma = 0$ fixed, $\log r$ trainable ($|\Delta| \ge 1$, gapped XXZ phase)
- `q_mode="unit_circle"`: $\log r = 0$ fixed, $\gamma$ trainable ($|\Delta| = |\cos\gamma| \le 1$, critical XXZ phase)
- `q_mode="complex"`: both $\log r$ and $\gamma$ trainable across $\mathbb{C}^\times$

## Core Components

- **`build_uq_sl2_primitives(log_r, gamma, use_complex=...)`**: Constructs $(q, \text{cap}, \text{cup}, \check{R}, \check{R}^{-1})$ with zero host-device `.item()` syncs for GPU & TPU/XLA compatibility.
- **`QuantumPlanarLinear` & `QuantumPlanarNet`**: Braided-planar $U_q(\mathfrak{sl}_2)$ Hopf-equivariant layers (`4 -> 2`, `2 -> 2`) sharing one differentiable $(\log r, \gamma)$ pair across arbitrary depth.
- **`QuantumPlanarXXZ`**: Learns $L$-site Pasquier–Saleur XXZ Hamiltonians, recovering hidden anisotropy $\Delta$ under 10–40 dB noise, from distant initializations, and jointly with unknown couplings $(J, h_z)$.
- **`MPSQuantumPlanarVQE` & `safe_svd`**:
  - Stores the open-boundary MPS as a single static-shape `(L, chi, 2, chi)` tensor.
  - Applies all `L // 2` even bonds in **one batched SVD** and all `L // 2 - 1` odd bonds in **one batched SVD** (zero Python loops over $L$).
  - Uses log-scaled $O(\log_2 L)$ Kogge–Stone parallel prefix/suffix environments for $\chi \le 8$ and normalized $O(L \chi^3)$ environments for $\chi > 8$.
  - Stabilizes degenerate singular-value gradients via Lorentzian broadening (Liao et al. 2019) + complex SVD adjoints (Wan & Zhang 2019).
