"""Numerical conditioning & orthogonality diagnostics: Brauer quotients + Cartesian STF vs raw Brauer.

Computes exact Gram-matrix rank, singular value spectra, and condition numbers kappa(G)
for O(3) intertwiner spaces relevant to 4th-order elasticity (C_ijkl), demonstrating why
symmetry-restricted Brauer quotients + Cartesian STF idempotents eliminate rank deficiency,
collinearity, and cross-irrep gradient interference.
"""

from __future__ import annotations

import torch

from planar_eq.core.diagrams import generate_basis, prune_dependent_basis
from planar_eq.core.ops import (
    apply_factorization,
    decompose_stf_rank4,
    project_stf_rank2,
    project_stf_rank4,
    symmetrize_minor_rank4,
    symmetrize_total_rank4,
    symmetrize_voigt,
)


def _basis_operator_matrix(
    diagrams,
    in_order: int,
    out_order: int,
    dim_n: int = 3,
    in_sym=None,
    out_sym=None,
    n_probes: int = 128,
) -> torch.Tensor:
    """Evaluate each diagram operator on `n_probes` random tensors and return `(M, D)` matrix."""
    gen = torch.Generator().manual_seed(2026)
    shape = (n_probes, 1) + (dim_n,) * in_order
    x = torch.randn(shape, generator=gen, dtype=torch.float64)
    if in_sym is not None:
        x = in_sym(x)
    rows = []
    for diag in diagrams:
        y = apply_factorization(diag, x, dim_n=dim_n, group="O(n)")
        if out_sym is not None:
            y = out_sym(y)
        rows.append(y.reshape(-1))
    return torch.stack(rows, dim=0)


def analyze_space(
    label: str,
    in_order: int,
    out_order: int,
    in_sym=None,
    out_sym=None,
    dim_n: int = 3,
) -> None:
    raw = generate_basis(in_order, out_order, group="O(n)", dim_n=dim_n)
    pruned_n = prune_dependent_basis(raw, in_order, out_order, dim_n=dim_n, group="O(n)")
    pruned_sym = prune_dependent_basis(
        raw, in_order, out_order, dim_n=dim_n, group="O(n)", in_symmetrizer=in_sym, out_symmetrizer=out_sym
    )

    M_raw_on_sym = _basis_operator_matrix(pruned_n, in_order, out_order, dim_n, in_sym, out_sym)
    sv_raw = torch.linalg.svdvals(M_raw_on_sym)
    rank_raw = int((sv_raw > 1e-8 * sv_raw[0]).sum().item())
    nullity_raw = len(pruned_n) - rank_raw

    M_quot = _basis_operator_matrix(pruned_sym, in_order, out_order, dim_n, in_sym, out_sym)
    # Normalize each basis operator to unit Frobenius norm to measure pure directional conditioning
    M_quot_unit = M_quot / M_quot.norm(dim=1, keepdim=True).clamp(min=1e-12)
    sv_quot = torch.linalg.svdvals(M_quot_unit)
    kappa_quot = (sv_quot[0] / sv_quot[-1]).item() if sv_quot[-1] > 1e-12 else float("inf")

    print(
        f"{label:<26} | raw={len(raw):>3} | n=3={len(pruned_n):>2} "
        f"| quot={len(pruned_sym):>2} | nullity_removed={nullity_raw:>2} "
        f"| kappa(quot)={kappa_quot:>6.2f}"
    )


def analyze_stf_orthogonality() -> None:
    gen = torch.Generator().manual_seed(99)
    t = torch.randn(32, 3, 3, 3, 3, generator=gen, dtype=torch.float64)
    t_sym = symmetrize_total_rank4(t)
    t0, t2, t4 = decompose_stf_rank4(t_sym)

    ip_02 = (t0 * t2).sum(dim=(-4, -3, -2, -1)).abs().max().item()
    ip_04 = (t0 * t4).sum(dim=(-4, -3, -2, -1)).abs().max().item()
    ip_24 = (t2 * t4).sum(dim=(-4, -3, -2, -1)).abs().max().item()
    rec_err = (t_sym - (t0 + t2 + t4)).abs().max().item()

    # Pythagoras energy partition E[||T||^2] = E[||T0||^2] + E[||T2||^2] + E[||T4||^2]
    e_tot = (t_sym**2).sum(dim=(-4, -3, -2, -1)).mean().item()
    e0 = (t0**2).sum(dim=(-4, -3, -2, -1)).mean().item()
    e2 = (t2**2).sum(dim=(-4, -3, -2, -1)).mean().item()
    e4 = (t4**2).sum(dim=(-4, -3, -2, -1)).mean().item()

    print("\n=== Exact Cartesian STF Rank-4 Orthogonal Decomposition (0e ⊥ 2e ⊥ 4e) ===")
    print(f"Max |<T0, T2>| = {ip_02:.2e} | Max |<T0, T4>| = {ip_04:.2e} | Max |<T2, T4>| = {ip_24:.2e}")
    print(f"Max reconstruction error ||T_sym - (T0 + T2 + T4)|| = {rec_err:.2e}")
    print(
        f"Pythagorean variance share (dim 1 + 5 + 9 = 15): "
        f"0e={100*e0/e_tot:.1f}% (1/15=6.7%), 2e={100*e2/e_tot:.1f}% (5/15=33.3%), "
        f"4e={100*e4/e_tot:.1f}% (9/15=60.0%)"
    )


def main() -> None:
    print("=== Symmetry-Restricted Brauer Quotient Conditioning (O(3), n=3) ===")
    analyze_space("STF2 -> STF2", 2, 2, project_stf_rank2, project_stf_rank2)
    analyze_space("STF2 -> Voigt4", 2, 4, project_stf_rank2, symmetrize_voigt)
    analyze_space("STF4 -> Voigt4", 4, 4, project_stf_rank4, symmetrize_voigt)
    analyze_space("TotalSym4 -> Voigt4", 4, 4, symmetrize_total_rank4, symmetrize_voigt)
    analyze_space("Voigt4 -> Voigt4", 4, 4, symmetrize_voigt, symmetrize_voigt)
    analyze_space("MinorSym4 -> Voigt4", 4, 4, symmetrize_minor_rank4, symmetrize_voigt)
    analyze_stf_orthogonality()


if __name__ == "__main__":
    main()
