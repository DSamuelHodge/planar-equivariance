"""Diagrammatic basis generation, canonicalization, and Pearce-Crump factorization.

Supports:
- O(n):  Brauer diagrams (all perfect matchings of k + l vertices)
- SO(n): Brauer diagrams + H_alpha free-vertex diagrams (k + l - n even)
- Sp(n): Brauer diagrams with signed orientations (skew-symmetric form J)
- S_n:   Set partition diagrams (Bell numbers B_{k+l})
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Callable, Iterable, List, Literal, Optional, Sequence, Tuple

GroupName = Literal["O(n)", "SO(n)", "Sp(n)", "S_n"]


def normalize_group(group: str) -> str:
    """Normalize user-supplied group names to canonical keys: 'on', 'son', 'spn', 'sn'."""
    g = group.lower().replace("(", "").replace(")", "").replace("_", "").replace(" ", "")
    if g in ("on", "o", "orthogonal"):
        return "on"
    if g in ("son", "so", "specialorthogonal"):
        return "son"
    if g in ("spn", "sp", "symplectic"):
        return "spn"
    if g in ("sn", "s", "sym", "symmetric"):
        return "sn"
    raise ValueError(
        f"Unsupported group {group!r}. Expected one of: 'O(n)', 'SO(n)', 'Sp(n)', 'S_n'."
    )


@dataclass(frozen=True)
class PlanarDiagram:
    """Canonical planar core after `sigma_in` has been applied.

    For classical groups (O(n), SO(n), Sp(n)):
        Input layout:  [ through (q) | bottom_pairs (2r) | free_bottom (f_b) ]
        Output layout: [ top_pairs (2p) | through (q) | free_top (f_t) ]
        (For O(n)/Sp(n), f_b = f_t = 0.)

    For S_n (set partition diagrams):
        `bottom_blocks`: tuple of block tuples of bottom indices (each merged/summed).
        `cross_blocks`:  tuple of (bottom_indices_tuple, top_indices_tuple) for blocks
                         spanning both bottom and top.
        `top_blocks`:    tuple of block tuples of top indices (each created as tied axes).
    """

    num_bottom_pairs: int = 0
    num_top_pairs: int = 0
    free_bottom_count: int = 0
    free_top_count: int = 0
    sign: float = 1.0
    # S_n partition metadata (empty for classical groups)
    bottom_blocks: Tuple[Tuple[int, ...], ...] = ()
    cross_blocks: Tuple[Tuple[Tuple[int, ...], Tuple[int, ...]], ...] = ()
    top_blocks: Tuple[Tuple[int, ...], ...] = ()


@dataclass(frozen=True)
class Factorization:
    """Pearce-Crump factorization: D = sigma_out ∘ PlanarCore ∘ sigma_in."""

    sigma_in: Tuple[int, ...]
    planar: PlanarDiagram
    sigma_out: Tuple[int, ...]


def _perfect_matchings(nodes: Sequence[int]) -> Iterable[List[Tuple[int, int]]]:
    """Yield all perfect matchings of `nodes` (count = (m - 1)!!)."""
    if not nodes:
        yield []
        return
    first = nodes[0]
    rest = nodes[1:]
    for i, partner in enumerate(rest):
        remaining = list(rest[:i]) + list(rest[i + 1 :])
        for tail in _perfect_matchings(remaining):
            yield [(first, partner)] + tail


def _choose_combinations(items: Sequence[int], r: int) -> Iterable[Tuple[int, ...]]:
    """Yield all r-combinations of `items` preserving order."""
    n = len(items)
    if r == 0:
        yield ()
        return
    if r > n:
        return
    if r == n:
        yield tuple(items)
        return
    first = items[0]
    rest = items[1:]
    for tail in _choose_combinations(rest, r - 1):
        yield (first,) + tail
    yield from _choose_combinations(rest, r)


def _set_partitions(items: Sequence[int]) -> Iterable[List[Tuple[int, ...]]]:
    """Yield all set partitions of `items` (count = Bell(|items|))."""
    if not items:
        yield []
        return
    first = items[0]
    for part in _set_partitions(items[1:]):
        for i in range(len(part)):
            yield part[:i] + [(first,) + part[i]] + part[i + 1 :]
        yield [(first,)] + part


def _factor_matching(
    matching: Sequence[Tuple[int, int]],
    k: int,
    l: int,
    free_bottom: Tuple[int, ...] = (),
    free_top: Tuple[int, ...] = (),
    sign: float = 1.0,
) -> Factorization:
    """Factor a (partial) matching into canonical (sigma_in, PlanarDiagram, sigma_out)."""
    bottom_pairs: List[Tuple[int, int]] = []
    top_pairs: List[Tuple[int, int]] = []
    through: List[Tuple[int, int]] = []

    for u, v in matching:
        if u < k and v < k:
            a, b = (u, v) if u < v else (v, u)
            bottom_pairs.append((a, b))
        elif u >= k and v >= k:
            a, b = (u - k, v - k)
            a, b = (a, b) if a < b else (b, a)
            top_pairs.append((a, b))
        else:
            b, t = (u, v - k) if u < k else (v, u - k)
            through.append((b, t))

    # Canonical ordering for deterministic basis
    bottom_pairs.sort()
    top_pairs.sort()
    through.sort()

    # Input canonical layout: [ through_bottoms (q) | bottom_pairs (2r) | free_bottom (f_b) ]
    sigma_in = (
        tuple(b for b, _ in through)
        + tuple(idx for pair in bottom_pairs for idx in pair)
        + tuple(free_bottom)
    )

    # Output layout produced by planar_mult: [ top_pairs (2p) | through_tops (q) | free_top (f_t) ]
    current_top_order = (
        [idx for pair in top_pairs for idx in pair]
        + [t for _, t in through]
        + list(free_top)
    )
    sigma_out = tuple(current_top_order.index(j) for j in range(l))

    return Factorization(
        sigma_in=sigma_in,
        planar=PlanarDiagram(
            num_bottom_pairs=len(bottom_pairs),
            num_top_pairs=len(top_pairs),
            free_bottom_count=len(free_bottom),
            free_top_count=len(free_top),
            sign=sign,
        ),
        sigma_out=sigma_out,
    )


def _generate_brauer_basis(k: int, l: int, check_even: bool = True) -> Tuple[Factorization, ...]:
    """Generate all (k -> l) Brauer diagrams factored into canonical form."""
    if check_even and (k + l) % 2 != 0:
        raise ValueError(f"Brauer basis requires k + l even, got k={k}, l={l}.")
    if (k + l) % 2 != 0:
        return ()
    nodes = list(range(k + l))
    basis = [_factor_matching(m, k, l) for m in _perfect_matchings(nodes)]
    return tuple(basis)


def _generate_son_basis(k: int, l: int, dim_n: int) -> Tuple[Factorization, ...]:
    """Generate the spanning set of SO(n)-equivariant diagrams (k -> l).

    Includes:
    1. All Brauer diagrams (if k + l is even)
    2. All H_alpha diagrams with n free vertices attached to a single Levi-Civita
       tensor epsilon (if k + l >= n and (k + l - n) is even)
    """
    diagrams: List[Factorization] = []

    if (k + l) % 2 == 0:
        diagrams.extend(_generate_brauer_basis(k, l, check_even=False))

    if dim_n is not None and (k + l) >= dim_n and (k + l - dim_n) % 2 == 0:
        all_nodes = list(range(k + l))
        for free_nodes in _choose_combinations(all_nodes, dim_n):
            free_set = set(free_nodes)
            free_bottom = tuple(u for u in free_nodes if u < k)
            free_top = tuple(u - k for u in free_nodes if u >= k)
            matched_nodes = [u for u in all_nodes if u not in free_set]
            for matching in _perfect_matchings(matched_nodes):
                diagrams.append(
                    _factor_matching(
                        matching,
                        k,
                        l,
                        free_bottom=free_bottom,
                        free_top=free_top,
                        sign=1.0,
                    )
                )

    if not diagrams:
        raise ValueError(
            f"No SO({dim_n})-equivariant diagrams exist for order {k} -> {l}."
        )
    return tuple(diagrams)


def _generate_sn_basis(k: int, l: int) -> Tuple[Factorization, ...]:
    """Generate all (k -> l) S_n set-partition basis diagrams (Bell(k + l)).

    Vertices: bottom = 0..k-1, top = k..k+l-1.
    Each partition is represented directly in canonical block form with identity
    sigma_in and sigma_out since block indices reference the original tensor axes.
    """
    nodes = list(range(k + l))
    basis: List[Factorization] = []
    for partition in _set_partitions(nodes):
        bottom_blocks: List[Tuple[int, ...]] = []
        cross_blocks: List[Tuple[Tuple[int, ...], Tuple[int, ...]]] = []
        top_blocks: List[Tuple[int, ...]] = []

        for block in partition:
            b = tuple(sorted(u for u in block if u < k))
            t = tuple(sorted(u - k for u in block if u >= k))
            if b and not t:
                bottom_blocks.append(b)
            elif t and not b:
                top_blocks.append(t)
            else:
                cross_blocks.append((b, t))

        bottom_blocks.sort()
        cross_blocks.sort()
        top_blocks.sort()

        basis.append(
            Factorization(
                sigma_in=tuple(range(k)),
                planar=PlanarDiagram(
                    bottom_blocks=tuple(bottom_blocks),
                    cross_blocks=tuple(cross_blocks),
                    top_blocks=tuple(top_blocks),
                ),
                sigma_out=tuple(range(l)),
            )
        )
    return tuple(basis)


@lru_cache(maxsize=256)
def generate_basis(
    in_order: int,
    out_order: int,
    group: str = "O(n)",
    dim_n: Optional[int] = None,
) -> Tuple[Factorization, ...]:
    """Cached generator for equivariant basis factorizations.

    Args:
        in_order:  Input tensor order k >= 0.
        out_order: Output tensor order l >= 0.
        group:     One of 'O(n)', 'SO(n)', 'Sp(n)', 'S_n'.
        dim_n:     Vector space dimension n. Required for 'SO(n)' (and evenness check for 'Sp(n)').
    """
    if in_order < 0 or out_order < 0:
        raise ValueError(f"Tensor orders must be non-negative, got ({in_order}, {out_order}).")

    g = normalize_group(group)

    if g == "on":
        return _generate_brauer_basis(in_order, out_order)

    if g == "spn":
        if dim_n is not None and dim_n % 2 != 0:
            raise ValueError(f"Sp(n) requires even dimension n, got {dim_n}.")
        return _generate_brauer_basis(in_order, out_order)

    if g == "son":
        if dim_n is None:
            raise ValueError("dim_n must be specified when generating an SO(n) basis.")
        if dim_n < 1:
            raise ValueError(f"dim_n must be >= 1, got {dim_n}.")
        return _generate_son_basis(in_order, out_order, dim_n)

    if g == "sn":
        return _generate_sn_basis(in_order, out_order)

    raise AssertionError(f"Unhandled group key: {g}")


def generate_brauer_basis(k: int, l: int) -> List[Factorization]:
    """Backwards-compatible helper returning a list of O(n) Brauer factorizations."""
    return list(generate_basis(k, l, group="O(n)"))


@lru_cache(maxsize=128)
def _prune_dependent_basis_cached(
    basis: Tuple[Factorization, ...],
    in_order: int,
    out_order: int,
    dim_n: int,
    group_key: str,
    num_probes: Optional[int],
    tol: float,
    seed: int,
) -> Tuple[int, ...]:
    return _compute_kept_indices(
        basis=basis,
        in_order=in_order,
        out_order=out_order,
        dim_n=dim_n,
        group_key=group_key,
        num_probes=num_probes,
        tol=tol,
        seed=seed,
        in_symmetrizer=None,
        out_symmetrizer=None,
    )


def _compute_kept_indices(
    basis: Sequence[Factorization],
    in_order: int,
    out_order: int,
    dim_n: int,
    group_key: str,
    num_probes: Optional[int],
    tol: float,
    seed: int,
    in_symmetrizer: Optional[Callable],
    out_symmetrizer: Optional[Callable],
) -> Tuple[int, ...]:
    import torch

    from planar_eq.core.ops import apply_factorization

    has_sym = (in_symmetrizer is not None) or (out_symmetrizer is not None)
    min_elems = max(len(basis) * (8 if has_sym else 4), 128 if has_sym else 64)
    out_elems = max(dim_n ** out_order, 1)
    if num_probes is None:
        num_probes = max(8 if has_sym else 4, min(128, (min_elems + out_elems - 1) // out_elems))

    gen = torch.Generator().manual_seed(seed)
    probe_shape = (num_probes, 1) + (dim_n,) * in_order
    probes = torch.randn(probe_shape, generator=gen, dtype=torch.float64)
    if in_symmetrizer is not None:
        probes = in_symmetrizer(probes)

    cols = []
    with torch.no_grad():
        for fac in basis:
            y = apply_factorization(fac, probes, dim_n=dim_n, group=group_key)
            if out_symmetrizer is not None:
                y = out_symmetrizer(y)
            cols.append(y.reshape(-1))

    M = torch.stack(cols, dim=1)  # (num_probes * n^l, num_diagrams)

    # Modified/DGKS Gram-Schmidt using vectorized BLAS gemv (2 passes for stability)
    num_rows, num_cols = M.shape
    Q = torch.empty((num_rows, num_cols), dtype=M.dtype, device=M.device)
    kept_indices: List[int] = []
    rank = 0
    for j in range(num_cols):
        v = M[:, j]
        orig_norm = float(v.norm().item())
        if orig_norm < tol:
            continue
        if rank > 0:
            Qk = Q[:, :rank]
            v = v - Qk @ (Qk.t() @ v)
            # Re-orthogonalize once (DGKS) for numerical stability
            v = v - Qk @ (Qk.t() @ v)
        else:
            v = v.clone()
        v_norm = float(v.norm().item())
        if v_norm > tol * orig_norm:
            Q[:, rank] = v / v_norm
            rank += 1
            kept_indices.append(j)

    return tuple(kept_indices)


def prune_dependent_basis(
    basis: Sequence[Factorization],
    in_order: int,
    out_order: int,
    dim_n: int,
    group: str = "O(n)",
    num_probes: Optional[int] = None,
    tol: float = 1e-6,
    seed: int = 0,
    in_symmetrizer: Optional[Callable] = None,
    out_symmetrizer: Optional[Callable] = None,
) -> List[Factorization]:
    """Prune finite-n linearly dependent (syzygy) diagrams using randomized probes.

    When n is small relative to the tensor order (e.g., SO(3) or O(3) on order 4 -> 2),
    or when inputs/outputs are restricted to a symmetric subspace (e.g., symmetric rank-2
    or Voigt-symmetric rank-4 elasticity tensors via `in_symmetrizer` / `out_symmetrizer`),
    the full diagrammatic basis can be heavily overcomplete. Rather than materializing the
    dense `(n^l, n^k)` operator matrices, this evaluates each diagram
    `out_symmetrizer(D_pi(in_symmetrizer(probes)))` using the matrix-free kernel and keeps
    a maximal linearly independent subset via modified Gram-Schmidt with re-orthogonalization.
    """
    if len(basis) <= 1 and in_symmetrizer is None and out_symmetrizer is None:
        return list(basis)

    g = normalize_group(group)
    if in_symmetrizer is None and out_symmetrizer is None:
        kept = _prune_dependent_basis_cached(
            tuple(basis), in_order, out_order, dim_n, g, num_probes, tol, seed
        )
    else:
        kept = _compute_kept_indices(
            basis, in_order, out_order, dim_n, g, num_probes, tol, seed, in_symmetrizer, out_symmetrizer
        )
    return [basis[i] for i in kept]
