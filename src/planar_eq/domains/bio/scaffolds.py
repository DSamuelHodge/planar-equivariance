"""Multi-scaffold therapeutic peptide registry, real PDB loaders, and exact topology oracles.

Covers three distinct topologically constrained peptide families anchored on real
RCSB PDB solution NMR ensembles:
  1. Cystine-knot / knottin (`1NB1` kalata B1 CCK cyclotide, `2IT7` EETI-II linear ICK).
  2. Lasso peptides (`2LTI` astexin-1 9+14, `2M37` 9+10, distinct from `1Q71` 8+13).
  3. Cyclic cystine ladder (`1HVZ` RTD-1, 3 parallel non-knotted disulfides — piercing control).

All oracles are strictly **independent** of `KauffmanBraidReadout` (exact Möller–Trumbore
piercing, Ericson segment–segment clearance, Newell orientation sign, covalent closure,
and disulfide Cα–Cα spans in native Ångströms).
"""

from __future__ import annotations

import math
import urllib.request
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Callable, Dict, List, Literal, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from planar_eq.domains.bio.lasso import seg_seg_dist_batch
from planar_eq.topology import (
    KauffmanBraidReadout,
    encode_bundles_pool_braids_batch,
    encode_curves_2strand_writhe_batch,
    encode_curves_pool_braids_batch,
    exact_closed_gauss_linking_batch,
)

ScaffoldKind = Literal["ick", "lasso", "ladder"]


@dataclass(frozen=True)
class ScaffoldSpec:
    """Topology specification for a real RCSB PDB peptide scaffold."""

    pdb_id: str
    name: str
    kind: ScaffoldKind
    num_residues: int
    expected_models: int
    cyclic: bool = False
    # 0-indexed (Cys_a, Cys_b) disulfide pairs; for ICK: (I-IV, II-V, III-VI) so III-VI pierces I..II-V..IV
    disulfides: Tuple[Tuple[int, int], ...] = ()
    # For lasso scaffolds: N-terminal macrolactam ring size (residues 0..n_ring-1)
    n_ring: int = 0
    # Expected chirality sign of threading segment against oriented Newell ring normal (+1, -1, or 0 for ladder)
    expected_sign: int = 0
    # Native Ångström oracle thresholds (calibrated with wide margin against real NMR ensembles)
    d_clash_ang: float = 2.0
    d_node_clash_ang: float = 2.2
    max_ring_gap_ang: float = 7.5
    min_ss_ca_ang: float = 2.8
    max_ss_ca_ang: float = 7.5
    max_cyclic_gap_ang: float = 4.6
    # Recommended flow coordinate scale (Å)
    coord_scale_ang: float = 4.0

    @property
    def pdb_url(self) -> str:
        return f"https://files.rcsb.org/download/{self.pdb_id}.pdb"

    @property
    def is_knotted_or_threaded(self) -> bool:
        return self.kind in ("ick", "lasso")


SCAFFOLD_SPECS: Dict[str, ScaffoldSpec] = {
    "1NB1": ScaffoldSpec(
        pdb_id="1NB1",
        name="Kalata B1 (CCK cyclotide)",
        kind="ick",
        num_residues=29,
        expected_models=20,
        cyclic=True,
        # SSBOND: Cys1-Cys15, Cys5-Cys17, Cys10-Cys22 (0-indexed)
        disulfides=((0, 14), (4, 16), (9, 21)),
        expected_sign=1,
        d_clash_ang=2.0,
        d_node_clash_ang=2.2,
        min_ss_ca_ang=3.2,
        max_ss_ca_ang=7.5,
        max_cyclic_gap_ang=4.6,
        coord_scale_ang=4.5,
    ),
    "2IT7": ScaffoldSpec(
        pdb_id="2IT7",
        name="EETI-II (linear ICK knottin)",
        kind="ick",
        num_residues=28,
        expected_models=30,
        cyclic=False,
        # SSBOND: Cys2-Cys19, Cys9-Cys21, Cys15-Cys27 (0-indexed)
        disulfides=((1, 18), (8, 20), (14, 26)),
        expected_sign=1,
        d_clash_ang=2.0,
        d_node_clash_ang=2.2,
        min_ss_ca_ang=3.2,
        max_ss_ca_ang=7.5,
        coord_scale_ang=4.5,
    ),
    "2LTI": ScaffoldSpec(
        pdb_id="2LTI",
        name="Astexin-1 (lasso 9+14)",
        kind="lasso",
        num_residues=23,
        expected_models=20,
        cyclic=False,
        # LINK: N GLY1 -- CG ASP9
        n_ring=9,
        expected_sign=-1,
        d_clash_ang=2.0,
        d_node_clash_ang=2.2,
        max_ring_gap_ang=7.0,
        coord_scale_ang=3.8,
    ),
    "2M37": ScaffoldSpec(
        pdb_id="2M37",
        name="Astexin-2 (lasso 9+10)",
        kind="lasso",
        num_residues=19,
        expected_models=20,
        cyclic=False,
        # LINK: N GLY1 -- CG ASP9
        n_ring=9,
        expected_sign=-1,
        d_clash_ang=2.0,
        d_node_clash_ang=2.2,
        max_ring_gap_ang=7.0,
        coord_scale_ang=3.5,
    ),
    "1HVZ": ScaffoldSpec(
        pdb_id="1HVZ",
        name="RTD-1 (cyclic cystine ladder)",
        kind="ladder",
        num_residues=18,
        expected_models=20,
        cyclic=True,
        # SSBOND: Cys3-Cys16, Cys5-Cys14, Cys7-Cys12; LINK: N GLY1 -- C ARG18
        disulfides=((2, 15), (4, 13), (6, 11)),
        expected_sign=0,
        d_clash_ang=2.0,
        d_node_clash_ang=2.2,
        min_ss_ca_ang=2.6,
        max_ss_ca_ang=6.2,
        max_cyclic_gap_ang=4.6,
        coord_scale_ang=3.8,
    ),
}

PRIMARY_THREE_SCAFFOLD_IDS: Tuple[str, ...] = ("1NB1", "2IT7", "2LTI", "1HVZ")


def _default_pdb_cache_dir() -> Path:
    return Path(__file__).resolve().parents[4] / "benchmarks" / "data" / "pdbs"


def _seg_seg_dist_f64(
    p1: torch.Tensor,
    p2: torch.Tensor,
    q1: torch.Tensor,
    q2: torch.Tensor,
    eps: float = 1e-12,
) -> float:
    """Exact Ericson 3D segment–segment minimum Euclidean distance."""
    d1 = p2 - p1
    d2 = q2 - q1
    r = p1 - q1
    a = float(torch.dot(d1, d1).item())
    e = float(torch.dot(d2, d2).item())
    f = float(torch.dot(d2, r).item())
    if a <= eps and e <= eps:
        return float(torch.linalg.norm(p1 - q1).item())
    if a <= eps:
        t = max(0.0, min(1.0, f / e))
        return float(torch.linalg.norm(p1 - (q1 + t * d2)).item())
    c = float(torch.dot(d1, r).item())
    if e <= eps:
        s = max(0.0, min(1.0, -c / a))
        return float(torch.linalg.norm((p1 + s * d1) - q1).item())
    b = float(torch.dot(d1, d2).item())
    denom = a * e - b * b
    s = max(0.0, min(1.0, (b * f - c * e) / denom)) if denom > eps else 0.0
    t = (b * s + f) / e
    if t < 0.0:
        t = 0.0
        s = max(0.0, min(1.0, -c / a))
    elif t > 1.0:
        t = 1.0
        s = max(0.0, min(1.0, (b - c) / a))
    return float(torch.linalg.norm((p1 + s * d1) - (q1 + t * d2)).item())


def _segment_triangle_intersect(
    p0: torch.Tensor,
    p1: torch.Tensor,
    v0: torch.Tensor,
    v1: torch.Tensor,
    v2: torch.Tensor,
    eps: float = 1e-9,
) -> Optional[Tuple[torch.Tensor, int]]:
    """Exact Möller–Trumbore test for segment `p0 -> p1` hitting triangle `(v0, v1, v2)`."""
    direction = p1 - p0
    e1 = v1 - v0
    e2 = v2 - v0
    h = torch.linalg.cross(direction, e2)
    det = float(torch.dot(e1, h).item())
    if abs(det) < eps:
        return None
    inv_det = 1.0 / det
    s = p0 - v0
    u = inv_det * float(torch.dot(s, h).item())
    if u < -1e-6 or u > 1.0 + 1e-6:
        return None
    q = torch.linalg.cross(s, e1)
    v = inv_det * float(torch.dot(direction, q).item())
    if v < -1e-6 or (u + v) > 1.0 + 1e-6:
        return None
    t = inv_det * float(torch.dot(e2, q).item())
    if 0.0 <= t <= 1.0:
        return p0 + t * direction, (1 if det > 0.0 else -1)
    return None


def _newell_normal(ring: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    rc = ring.mean(dim=0)
    n = ring.shape[0]
    normal = torch.zeros(3, dtype=ring.dtype, device=ring.device)
    for k in range(n):
        normal = normal + torch.linalg.cross(ring[k] - rc, ring[(k + 1) % n] - rc)
    norm_val = float(torch.linalg.norm(normal).item())
    if norm_val > 1e-12:
        normal = normal / norm_val
    return rc, normal


def _rodrigues(axis: torch.Tensor, angle: float, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    a = axis.to(dtype=dtype)
    a = a / a.norm().clamp(min=1e-8)
    K = torch.tensor(
        [[0.0, -a[2].item(), a[1].item()],
         [a[2].item(), 0.0, -a[0].item()],
         [-a[1].item(), a[0].item(), 0.0]],
        dtype=dtype,
    )
    return torch.eye(3, dtype=dtype) + math.sin(angle) * K + (1.0 - math.cos(angle)) * (K @ K)


def _align_ring_to_z(m: torch.Tensor, ring: torch.Tensor, orient_ref: Optional[torch.Tensor] = None) -> torch.Tensor:
    rc, normal = _newell_normal(ring)
    if orient_ref is not None and float(torch.dot(orient_ref - rc, normal).item()) < 0.0:
        normal = -normal
    z_axis = torch.tensor([0.0, 0.0, 1.0], dtype=torch.float64)
    v = torch.linalg.cross(normal, z_axis)
    s = float(v.norm().item())
    c = float(torch.dot(normal, z_axis).item())
    if s < 1e-10:
        R = torch.eye(3, dtype=torch.float64) if c > 0.0 else torch.diag(torch.tensor([1.0, -1.0, -1.0], dtype=torch.float64))
    else:
        K = torch.tensor(
            [[0.0, -v[2].item(), v[1].item()],
             [v[2].item(), 0.0, -v[0].item()],
             [-v[1].item(), v[0].item(), 0.0]],
            dtype=torch.float64,
        )
        R = torch.eye(3, dtype=torch.float64) + K + (K @ K) * ((1.0 - c) / (s * s))
    pts = (m - rc) @ R.T
    return pts - pts.mean(dim=0, keepdim=True)


def parse_pdb_ssbonds(pdb_path: Path) -> List[Tuple[int, int]]:
    """Parse 0-indexed residue sequence positions of `SSBOND` records (first chain order)."""
    # Build mapping from PDB residue seqnum -> 0-based CA index from first model
    res_to_idx: Dict[Tuple[str, int], int] = {}
    idx = 0
    in_first = True
    for line in pdb_path.read_text(encoding="utf-8").splitlines():
        if line.startswith("ENDMDL"):
            in_first = False
            break
        if in_first and line.startswith("ATOM") and line[12:16].strip() == "CA":
            key = (line[21:22].strip(), int(line[22:26].strip()))
            if key not in res_to_idx:
                res_to_idx[key] = idx
                idx += 1
    bonds: List[Tuple[int, int]] = []
    for line in pdb_path.read_text(encoding="utf-8").splitlines():
        if line.startswith("SSBOND"):
            k1 = (line[15:16].strip(), int(line[17:21].strip()))
            k2 = (line[29:30].strip(), int(line[31:35].strip()))
            if k1 in res_to_idx and k2 in res_to_idx:
                a, b = res_to_idx[k1], res_to_idx[k2]
                bonds.append((min(a, b), max(a, b)))
    return bonds


def load_scaffold_nmr_models(
    spec: ScaffoldSpec | str,
    *,
    cache_dir: Optional[Path] = None,
    download: bool = True,
) -> Tuple[torch.Tensor, List[str], List[Tuple[int, int]]]:
    """Load, validate, and SO(3)-align all real NMR `Cα` models for a `ScaffoldSpec`.

    Returns `(models_ang: (M, N, 3), residue_labels, parsed_ssbonds)`.
    """
    if isinstance(spec, str):
        spec = SCAFFOLD_SPECS[spec.upper()]
    cdir = cache_dir or _default_pdb_cache_dir()
    pdb_path = cdir / f"{spec.pdb_id}.pdb"
    if not pdb_path.exists():
        if not download:
            raise FileNotFoundError(f"Cached PDB missing: {pdb_path}")
        cdir.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(spec.pdb_url, pdb_path)

    models: List[List[List[float]]] = []
    res_labels: List[str] = []
    cur: List[List[float]] = []
    for line in pdb_path.read_text(encoding="utf-8").splitlines():
        if line.startswith("MODEL"):
            cur = []
        elif line.startswith("ENDMDL"):
            if cur:
                models.append(cur)
        elif line.startswith("ATOM") and line[12:16].strip() == "CA":
            if not models:
                res_labels.append(f"{line[17:20].strip()}{int(line[22:26].strip())}")
            cur.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
    if not models and cur:
        models.append(cur)

    parsed_ss = parse_pdb_ssbonds(pdb_path)
    if spec.disulfides:
        if set(parsed_ss) != set(spec.disulfides):
            raise ValueError(
                f"PDB {spec.pdb_id} SSBOND mismatch: parsed {parsed_ss}, spec {spec.disulfides}."
            )

    aligned: List[torch.Tensor] = []
    for raw in models:
        m = torch.tensor(raw, dtype=torch.float64)
        if m.shape[0] != spec.num_residues:
            raise ValueError(
                f"PDB {spec.pdb_id} residue count {m.shape[0]} != spec {spec.num_residues}."
            )
        if spec.kind in ("ick", "ladder"):
            ring = embedded_disulfide_ring(m, spec.disulfides)
            (i3, i6) = spec.disulfides[2]
            pts = _align_ring_to_z(m, ring, orient_ref=m[i6])
        else:
            ring = m[: spec.n_ring]
            pts = _align_ring_to_z(m, ring, orient_ref=m[-1])
        aligned.append(pts.float())
    return torch.stack(aligned, dim=0), res_labels, parsed_ss


def embedded_disulfide_ring(
    coords: torch.Tensor,
    disulfides: Sequence[Tuple[int, int]],
) -> torch.Tensor:
    """Extract the closed embedded macrocycle `[I..II, V..IV]` formed by the first 2 disulfides.

    Handles both parallel (`i4 <= i5`, e.g., ICK/CCK `1NB1`, `2IT7`) and antiparallel
    (`i4 > i5`, e.g., cystine ladder `1HVZ`) second-strand residue ordering.
    """
    (i1, i4), (i2, i5) = disulfides[0], disulfides[1]
    seg2 = torch.flip(coords[i4 : i5 + 1], dims=[0]) if i4 <= i5 else coords[i5 : i4 + 1]
    return torch.cat([coords[i1 : i2 + 1], seg2], dim=0)


def evaluate_ick_oracle(
    coords_ang: torch.Tensor,
    spec: ScaffoldSpec,
    *,
    check_chirality: bool = True,
) -> Dict[str, object]:
    """Independent exact geometric oracle for cystine-knot (ICK/CCK) and cystine-ladder scaffolds.

    Validates:
      1. Optional head-to-tail cyclic peptide closure (`|Cα[-1] - Cα[0]| <= max_cyclic_gap_ang`).
      2. All 3 disulfide `Cα–Cα` bond spans inside `[min_ss_ca_ang, max_ss_ca_ang]`.
      3. Non-adjacent `Cα–Cα` steric clearance (`>= d_node_clash_ang`).
      4. Exact segment–segment clearance between the 3rd bridge (`III–VI`) and embedded macrocycle edges.
      5. Exact Möller–Trumbore piercing count & orientation sign vs. the oriented Newell normal.
    """
    pts = coords_ang.detach().to(device="cpu", dtype=torch.float64)
    N = pts.shape[0]
    (i1, i4), (i2, i5), (i3, i6) = spec.disulfides

    ss_dists = [float(torch.linalg.norm(pts[a] - pts[b]).item()) for a, b in spec.disulfides]
    cyc_gap = float(torch.linalg.norm(pts[-1] - pts[0]).item()) if spec.cyclic else 0.0

    ring = embedded_disulfide_ring(pts, spec.disulfides)
    n_r = ring.shape[0]
    rc, normal = _newell_normal(ring)
    p0, p1 = pts[i3], pts[i6]

    pierce_points: List[List[float]] = []
    linking_sign = 0
    for k in range(n_r):
        hit = _segment_triangle_intersect(p0, p1, rc, ring[k], ring[(k + 1) % n_r])
        if hit is not None:
            hit_pt, _ = hit
            pierce_points.append([float(v) for v in hit_pt.tolist()])
            linking_sign = 1 if float(torch.dot(p1 - p0, normal).item()) > 0.0 else -1
            break

    min_br_dist = min(_seg_seg_dist_f64(ring[k], ring[(k + 1) % n_r], p0, p1) for k in range(n_r))

    ss_set = {(a, b) for a, b in spec.disulfides} | {(b, a) for a, b in spec.disulfides}
    min_nn_dist = float("inf")
    for a in range(N):
        for b in range(a + 2, N):
            if spec.cyclic and a == 0 and b == N - 1:
                continue
            if (a, b) in ss_set:
                continue
            d = float(torch.linalg.norm(pts[a] - pts[b]).item())
            if d < min_nn_dist:
                min_nn_dist = d

    broken_cyc = spec.cyclic and cyc_gap > spec.max_cyclic_gap_ang
    broken_ss = any(d < spec.min_ss_ca_ang or d > spec.max_ss_ca_ang for d in ss_dists)
    has_clash = (min_br_dist < spec.d_clash_ang) or (min_nn_dist < spec.d_node_clash_ang)
    pc = len(pierce_points)

    if broken_cyc:
        cat = "broken_cyclic_bond"
    elif broken_ss:
        cat = "broken_disulfide"
    elif has_clash:
        cat = "self_piercing_clash"
    elif spec.kind == "ladder":
        cat = "valid_ladder" if pc == 0 else "false_pierced"
    else:
        if pc == 0:
            cat = "unthreaded"
        elif check_chirality and spec.expected_sign != 0 and linking_sign != spec.expected_sign:
            cat = "mirror_threaded"
        else:
            cat = "valid_ick"

    valid = cat in ("valid_ick", "valid_ladder")
    return {
        "pdb_id": spec.pdb_id,
        "kind": spec.kind,
        "category": cat,
        "valid": valid,
        "pierce_count": pc,
        "pierce_points": pierce_points,
        "linking_sign": linking_sign,
        "ss_dists_ang": ss_dists,
        "cyclic_gap_ang": cyc_gap,
        "min_bridge_ring_dist": min_br_dist,
        "min_nonadj_dist": min_nn_dist,
    }


def evaluate_lasso_scaffold_oracle(
    coords_ang: torch.Tensor,
    spec: ScaffoldSpec,
    *,
    check_chirality: bool = True,
) -> Dict[str, object]:
    """Independent exact geometric oracle for lasso peptides (e.g., `2LTI`, `2M37`, `1Q71`)."""
    pts = coords_ang.detach().to(device="cpu", dtype=torch.float64)
    n_ring = spec.n_ring
    ring = pts[:n_ring]
    tail = pts[n_ring:]
    ring_gap = float(torch.linalg.norm(ring[-1] - ring[0]).item())
    if ring_gap > spec.max_ring_gap_ang:
        return {
            "pdb_id": spec.pdb_id,
            "kind": spec.kind,
            "category": "broken_ring",
            "valid": False,
            "pierce_count": 0,
            "pierce_points": [],
            "linking_sign": 0,
            "ring_gap": ring_gap,
            "min_tail_ring_dist": 0.0,
            "min_nonadj_dist": 0.0,
        }

    rc, normal = _newell_normal(ring)
    pierce_points: List[List[float]] = []
    linking_sign = 0
    for k in range(1, tail.shape[0] - 1):
        p0, p1 = tail[k], tail[k + 1]
        for i in range(n_ring):
            hit = _segment_triangle_intersect(p0, p1, rc, ring[i], ring[(i + 1) % n_ring])
            if hit is not None:
                hit_pt, _ = hit
                pierce_points.append([float(v) for v in hit_pt.tolist()])
                linking_sign = 1 if float(torch.dot(p1 - p0, normal).item()) > 0.0 else -1
                break

    min_tr_dist = float("inf")
    for k in range(1, tail.shape[0] - 1):
        q1, q2 = tail[k], tail[k + 1]
        for i in range(n_ring):
            d = _seg_seg_dist_f64(ring[i], ring[(i + 1) % n_ring], q1, q2)
            if d < min_tr_dist:
                min_tr_dist = d

    N = pts.shape[0]
    min_nn_dist = float("inf")
    for i in range(N):
        for j in range(i + 2, N):
            if (i == 0 and j == n_ring - 1) or (i == n_ring - 1 and j == n_ring):
                continue
            d = float(torch.linalg.norm(pts[i] - pts[j]).item())
            if d < min_nn_dist:
                min_nn_dist = d

    pc = len(pierce_points)
    if min_tr_dist < spec.d_clash_ang or min_nn_dist < spec.d_node_clash_ang:
        cat = "self_piercing_clash"
    elif pc >= 2:
        cat = "double_pierced"
    elif pc == 0:
        cat = "unthreaded"
    elif check_chirality and spec.expected_sign != 0 and linking_sign != spec.expected_sign:
        cat = "mirror_threaded"
    else:
        cat = "valid_threaded"

    return {
        "pdb_id": spec.pdb_id,
        "kind": spec.kind,
        "category": cat,
        "valid": cat == "valid_threaded",
        "pierce_count": pc,
        "pierce_points": pierce_points,
        "linking_sign": linking_sign,
        "ring_gap": ring_gap,
        "min_tail_ring_dist": min_tr_dist,
        "min_nonadj_dist": min_nn_dist,
    }


def evaluate_scaffold_oracle(
    coords_ang: torch.Tensor,
    spec: ScaffoldSpec | str,
    *,
    check_chirality: bool = True,
) -> Dict[str, object]:
    """Dispatch to the exact independent geometric oracle for any registered scaffold."""
    if isinstance(spec, str):
        spec = SCAFFOLD_SPECS[spec.upper()]
    if spec.kind in ("ick", "ladder"):
        return evaluate_ick_oracle(coords_ang, spec, check_chirality=check_chirality)
    return evaluate_lasso_scaffold_oracle(coords_ang, spec, check_chirality=check_chirality)


def kabsch_rmsd(p: torch.Tensor, q: torch.Tensor) -> float:
    """Proper SO(3) Kabsch RMSD between two `(N, 3)` backbones."""
    pc = p.to(dtype=torch.float64) - p.to(dtype=torch.float64).mean(dim=0, keepdim=True)
    qc = q.to(dtype=torch.float64) - q.to(dtype=torch.float64).mean(dim=0, keepdim=True)
    U, _, Vh = torch.linalg.svd(pc.T @ qc)
    d = torch.sign(torch.linalg.det(Vh.T @ U.T))
    D = torch.diag(torch.tensor([1.0, 1.0, d.item()], dtype=torch.float64))
    R = Vh.T @ D @ U.T
    return float((pc @ R.T - qc).pow(2).sum(dim=-1).mean().sqrt().item())


def pairwise_rmsd(pts: torch.Tensor, max_n: int = 32) -> float:
    """Mean proper-SO(3) pairwise Kabsch RMSD across `(K, N, 3)` samples."""
    sub = pts[:max_n]
    n = sub.shape[0]
    if n < 2:
        return 0.0
    tot, cnt = 0.0, 0
    for i in range(n):
        for j in range(i + 1, n):
            tot += kabsch_rmsd(sub[i], sub[j])
            cnt += 1
    return tot / cnt


@lru_cache(maxsize=32)
def _cached_nonadj_pairs_for_spec(
    pdb_id: str,
    n_total: int,
    cyclic: bool,
    n_ring: int,
    disulfides: Tuple[Tuple[int, int], ...],
    device_type: str,
    device_index: Optional[int],
) -> Tuple[torch.Tensor, torch.Tensor]:
    dev = torch.device(device_type, device_index) if device_index is not None else torch.device(device_type)
    ii, jj = torch.triu_indices(n_total, n_total, offset=2, device=dev)
    keep = torch.ones_like(ii, dtype=torch.bool)
    if disulfides:
        if cyclic:
            keep &= ~((ii == 0) & (jj == n_total - 1))
        for a, b in disulfides:
            lo, hi = (a, b) if a < b else (b, a)
            keep &= ~((ii == lo) & (jj == hi))
    else:
        keep &= ~(((ii == 0) & (jj == n_ring - 1)) | ((ii == n_ring - 1) & (jj == n_ring)))
    return ii[keep], jj[keep]


def scaffold_steric_energy_batch_ang(
    coords_ang: torch.Tensor,
    spec: ScaffoldSpec | str,
    *,
    d_safe: float = 2.45,
    d_node_safe: float = 2.25,
) -> torch.Tensor:
    """Vectorized continuous steric + covalent-closure penalty `(K,)` for SMC steering."""
    if isinstance(spec, str):
        spec = SCAFFOLD_SPECS[spec.upper()]
    pts = coords_ang.to(dtype=torch.float64)
    K, N, _ = pts.shape
    dev = pts.device
    energy = torch.zeros(K, device=dev, dtype=torch.float64)

    if spec.kind in ("ick", "ladder"):
        (i1, i4), (i2, i5), (i3, i6) = spec.disulfides
        for a, b in spec.disulfides:
            d = torch.linalg.norm(pts[:, a] - pts[:, b], dim=-1)
            energy = energy + 4.0 * (
                F.relu(spec.min_ss_ca_ang + 0.4 - d).pow(2)
                + F.relu(d - (spec.max_ss_ca_ang - 0.5)).pow(2)
            )
        if spec.cyclic:
            d_cyc = torch.linalg.norm(pts[:, -1] - pts[:, 0], dim=-1)
            energy = energy + 6.0 * F.relu(d_cyc - (spec.max_cyclic_gap_ang - 0.3)).pow(2)
        seg2 = torch.flip(pts[:, i4 : i5 + 1], dims=[1]) if i4 <= i5 else pts[:, i5 : i4 + 1]
        ring = torch.cat([pts[:, i1 : i2 + 1], seg2], dim=1)
        p1 = ring
        p2 = torch.roll(ring, -1, dims=1)
        q1 = pts[:, i3].unsqueeze(1).expand_as(p1)
        q2 = pts[:, i6].unsqueeze(1).expand_as(p2)
        d_br = seg_seg_dist_batch(p1, p2, q1, q2)
        energy = energy + 12.0 * F.relu((d_safe - d_br) / d_safe).pow(2).sum(dim=-1)
    else:
        n_r = spec.n_ring
        ring = pts[:, :n_r]
        tail = pts[:, n_r:]
        rg = torch.linalg.norm(ring[:, -1] - ring[:, 0], dim=-1)
        energy = energy + 4.0 * F.relu((rg - (spec.max_ring_gap_ang - 0.5)) / 1.5).pow(2)
        if tail.shape[1] >= 3:
            q1 = tail[:, 1:-1].unsqueeze(2)
            q2 = tail[:, 2:].unsqueeze(2)
            p1 = ring.unsqueeze(1)
            p2 = torch.roll(ring, -1, dims=1).unsqueeze(1)
            d_tr = seg_seg_dist_batch(p1, p2, q1, q2)
            energy = energy + 12.0 * F.relu((d_safe - d_tr) / d_safe).pow(2).sum(dim=(-2, -1))

    ii, jj = _cached_nonadj_pairs_for_spec(
        spec.pdb_id, N, spec.cyclic, spec.n_ring, spec.disulfides, dev.type, dev.index
    )
    d_nn = torch.linalg.norm(pts[:, ii] - pts[:, jj], dim=-1)
    energy = energy + 6.0 * F.relu((d_node_safe - d_nn) / d_node_safe).pow(2).sum(dim=-1)
    return energy.to(dtype=coords_ang.dtype)


def _split_components_for_link_batch(
    coords: torch.Tensor,
    spec: ScaffoldSpec,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fully vectorized `(K, N, 3) -> (ring_rs: (K, Ns, 3), strand: (K, Ns, 3))`."""
    if spec.kind in ("ick", "ladder"):
        (i1, i4), (i2, i5), (i3, i6) = spec.disulfides
        seg2 = torch.flip(coords[:, i4 : i5 + 1], dims=[1]) if i4 <= i5 else coords[:, i5 : i4 + 1]
        ring = torch.cat([coords[:, i1 : i2 + 1], seg2], dim=1)
        ring_closed = torch.cat([ring, ring[:, :1]], dim=1)
        N = coords.shape[1]
        lo, hi = max(0, i3 - 1), min(N - 1, i3 + 1)
        lo2, hi2 = max(0, i6 - 1), min(N - 1, i6 + 1)
        strand = torch.cat([coords[:, lo : hi + 1], coords[:, lo2 : hi2 + 1]], dim=1)
    else:
        n_r = spec.n_ring
        ring_closed = torch.cat([coords[:, :n_r], coords[:, :1]], dim=1)
        strand = coords[:, n_r:]
    n_s = strand.shape[1]
    n_rc = ring_closed.shape[1] - 1
    idx = torch.linspace(0.0, float(n_rc), n_s, device=coords.device, dtype=coords.dtype)
    i0 = idx.floor().long().clamp(0, n_rc - 1)
    i1 = (i0 + 1).clamp(0, n_rc)
    frac = (idx - i0.to(coords.dtype)).view(1, n_s, 1)
    ring_rs = ring_closed[:, i0] * (1.0 - frac) + ring_closed[:, i1] * frac
    return ring_rs, strand


@torch.no_grad()
def compute_abelian_scaffold_features(
    coords_ang: torch.Tensor,
    spec: ScaffoldSpec | str,
    dirs: torch.Tensor,
) -> torch.Tensor:
    """Zero-loop vectorized Abelian baseline `(K, 4)`: writhe, |writhe|, crossings, and Gauss `Lk`."""
    if isinstance(spec, str):
        spec = SCAFFOLD_SPECS[spec.upper()]
    pts = coords_ang / spec.coord_scale_ang
    w, c = encode_curves_2strand_writhe_batch(
        pts, dirs.to(device=pts.device, dtype=pts.dtype), closed=spec.cyclic
    )
    wf = w.to(dtype=torch.float32)
    cf = c.to(dtype=torch.float32)
    ring_rs, strand = _split_components_for_link_batch(pts, spec)
    offset = torch.tensor([[[0.0, 0.0, 12.0]]], device=pts.device, dtype=pts.dtype)
    far_a = strand[:, -1:] + offset
    far_b = strand[:, :1] + offset
    strand_c = torch.cat([strand, far_a, far_b], dim=1)
    lk = exact_closed_gauss_linking_batch(ring_rs, strand_c).to(dtype=torch.float32)
    return torch.stack([wf.mean(dim=-1), wf.abs().mean(dim=-1), cf.mean(dim=-1), lk], dim=-1)


@torch.no_grad()
def compute_uq_sl2_scaffold_features(
    coords_ang: torch.Tensor,
    spec: ScaffoldSpec | str,
    readout: KauffmanBraidReadout,
    dirs: torch.Tensor,
    *,
    max_strands: int = 3,
) -> torch.Tensor:
    """Zero-loop C++/CUDA-batched `U_q(sl_2)` Kauffman braid features `(K, 2*F)`."""
    if isinstance(spec, str):
        spec = SCAFFOLD_SPECS[spec.upper()]
    pts = coords_ang / spec.coord_scale_ang
    dev = readout.log_r.device
    full_braids = encode_curves_pool_braids_batch(
        pts, dirs, closed=spec.cyclic, max_strands=max_strands
    )
    full_f = readout.forward_features(full_braids).float()

    ring_rs, strand = _split_components_for_link_batch(pts, spec)
    bundles = torch.stack([ring_rs, strand], dim=1)  # (K, 2, Ns, 3)
    bundle_braids = encode_bundles_pool_braids_batch(bundles, dirs)
    link_f = readout.forward_features(bundle_braids).float()
    return torch.cat([full_f, link_f], dim=-1).to(device=dev)


def make_scaffold_energy_fn(
    spec: ScaffoldSpec | str,
    mode: Literal["steric", "abelian_steric", "uq_sl2_steric"],
    *,
    c_target: Optional[torch.Tensor] = None,
    readout: Optional[KauffmanBraidReadout] = None,
    dirs: Optional[torch.Tensor] = None,
    w_topo: float = 1.0,
    w_steric: float = 1.0,
) -> Callable[[torch.Tensor], torch.Tensor]:
    """Build a `(K, N, 3) -> (K,)` Ångström energy function for the 4-way SMC ablation."""
    if isinstance(spec, str):
        spec = SCAFFOLD_SPECS[spec.upper()]

    def _fn(coords_ang: torch.Tensor) -> torch.Tensor:
        e_st = scaffold_steric_energy_batch_ang(coords_ang, spec)
        if mode == "steric":
            return w_steric * e_st
        assert c_target is not None and dirs is not None
        tgt = c_target.to(device=coords_ang.device, dtype=torch.float32).unsqueeze(0)
        if mode == "abelian_steric":
            f = compute_abelian_scaffold_features(coords_ang, spec, dirs)
        elif mode == "uq_sl2_steric":
            assert readout is not None
            f = compute_uq_sl2_scaffold_features(coords_ang, spec, readout, dirs).to(coords_ang.device)
        else:
            raise ValueError(f"Unknown mode: {mode}")
        e_topo = (f - tgt).pow(2).mean(dim=-1).to(dtype=coords_ang.dtype)
        return w_topo * e_topo + w_steric * e_st

    return _fn


def generate_scaffold_decoys(
    models_ang: torch.Tensor,
    spec: ScaffoldSpec | str,
    *,
    num_per_kind: int = 8,
    seed: int = 0,
) -> Dict[str, List[torch.Tensor]]:
    """Generate realistic topology-failure decoys from real NMR models for oracle verification."""
    if isinstance(spec, str):
        spec = SCAFFOLD_SPECS[spec.upper()]
    rng = torch.Generator().manual_seed(seed)
    n_m = models_ang.shape[0]
    decoys: Dict[str, List[torch.Tensor]] = {}

    # 1. Exact O(3) mirror image (preserves every bond length and pairwise distance!)
    mirrors: List[torch.Tensor] = []
    for k in range(num_per_kind):
        m = models_ang[k % n_m].clone()
        m[:, 2] = -m[:, 2]
        mirrors.append(m)
    if spec.is_knotted_or_threaded:
        decoys["mirror_threaded"] = mirrors

    if spec.kind in ("ick", "ladder"):
        (i1, i4), (i2, i5), (i3, i6) = spec.disulfides
        # 2. Broken disulfide (shift residue i6 outward by 4.5 Å)
        broken_ss: List[torch.Tensor] = []
        for k in range(num_per_kind):
            m = models_ang[k % n_m].clone()
            vec = m[i6] - m[i3]
            m[i6] = m[i6] + 4.5 * (vec / vec.norm().clamp(min=1e-6))
            broken_ss.append(m)
        decoys["broken_disulfide"] = broken_ss

        # 3. Broken cyclic bond (for CCK / ladder)
        if spec.cyclic:
            broken_cyc: List[torch.Tensor] = []
            for k in range(num_per_kind):
                m = models_ang[k % n_m].clone()
                vec = m[-1] - m[0]
                m[-1] = m[-1] + 4.0 * (vec / vec.norm().clamp(min=1e-6))
                broken_cyc.append(m)
            decoys["broken_cyclic_bond"] = broken_cyc

        # 4. Unthreaded (or false-pierced for ladder): translate bridge III-VI out of / into the macrocycle
        alt_name = "unthreaded" if spec.kind == "ick" else "false_pierced"
        alt: List[torch.Tensor] = []
        for k in range(n_m * 4):
            if len(alt) >= num_per_kind:
                break
            m = models_ang[k % n_m].clone()
            ring = embedded_disulfide_ring(m, spec.disulfides)
            rc, normal = _newell_normal(ring)
            if spec.kind == "ick":
                # Try multiple radial directions & distances to find a clash-free unthreaded bridge
                base_p = m[i3] - rc
                base_p = base_p - torch.dot(base_p, normal) * normal
                if base_p.norm() < 1e-4:
                    base_p = torch.tensor([1.0, 0.0, 0.0])
                base_p = base_p / base_p.norm()
                e2 = torch.linalg.cross(normal, base_p)
                e2 = e2 / e2.norm().clamp(min=1e-6)
                found = None
                for dist_s in (6.5, 8.0, 10.0, 5.0):
                    for ang_i in range(12):
                        ang = 2.0 * math.pi * ang_i / 12.0
                        perp = math.cos(ang) * base_p + math.sin(ang) * e2
                        cand = m.clone()
                        cand[i3] = cand[i3] + dist_s * perp
                        cand[i6] = cand[i6] + dist_s * perp
                        if evaluate_ick_oracle(cand, spec)["category"] == alt_name:
                            found = cand
                            break
                    if found is not None:
                        break
                if found is not None:
                    alt.append(found)
            else:
                # Widen the tiny ladder macrocycle slightly around rc so the pierced decoy is clash-free
                for idx_r in list(range(i1, i2 + 1)) + list(range(min(i4, i5), max(i4, i5) + 1)):
                    m[idx_r] = rc + 1.5 * (m[idx_r] - rc)
                m[i3] = rc - 2.4 * normal
                m[i6] = rc + 2.4 * normal
                # Keep cyclic closure and outer disulfides inside native bounds
                if spec.cyclic and i1 > 0:
                    m[0] = m[-1] + 3.8 * ((m[0] - m[-1]) / (m[0] - m[-1]).norm().clamp(min=1e-6))
                if evaluate_ick_oracle(m, spec)["category"] == alt_name:
                    alt.append(m)
        if alt:
            decoys[alt_name] = alt

        # 5. Self-piercing clash: pull bridge directly onto a macrocycle edge
        clashes: List[torch.Tensor] = []
        for k in range(num_per_kind):
            m = models_ang[k % n_m].clone()
            ring = embedded_disulfide_ring(m, spec.disulfides)
            edge_mid = 0.5 * (ring[0] + ring[1])
            mid_b = 0.5 * (m[i3] + m[i6])
            delta = edge_mid - mid_b
            m[i3] = m[i3] + delta
            m[i6] = m[i6] + delta
            if evaluate_ick_oracle(m, spec)["category"] == "self_piercing_clash":
                clashes.append(m)
        if clashes:
            decoys["self_piercing_clash"] = clashes
    else:
        # Lasso decoys: bond-length-preserving hinge rotation of tail around ring[-1]
        n_r = spec.n_ring
        for kind, lo, hi in (("self_piercing_clash", 0.30, 0.85), ("unthreaded", 1.05, 1.85)):
            bucket: List[torch.Tensor] = []
            for _ in range(num_per_kind * 40):
                if len(bucket) >= num_per_kind:
                    break
                m = models_ang[int(torch.randint(0, n_m, (1,), generator=rng).item())].clone()
                pivot = m[n_r - 1]
                az = float(torch.rand((), generator=rng).item()) * 2.0 * math.pi
                axis = torch.tensor([math.cos(az), math.sin(az), 0.1 * float(torch.randn((), generator=rng).item())])
                ang = lo + float(torch.rand((), generator=rng).item()) * (hi - lo)
                R = _rodrigues(axis, ang)
                m[n_r:] = pivot + (m[n_r:] - pivot) @ R.T
                m = m - m.mean(dim=0, keepdim=True)
                if evaluate_lasso_scaffold_oracle(m, spec)["category"] == kind:
                    bucket.append(m)
            if bucket:
                decoys[kind] = bucket

    return decoys
