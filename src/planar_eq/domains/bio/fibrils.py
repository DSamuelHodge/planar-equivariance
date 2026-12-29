"""Phase 3: Pure-Python PDB parser, cross-beta protofilament extractor & Hybrid SE(3)+KauffmanNet.

Framing guardrail:
  - Positions `planar_eq.quantum.bio` strictly as a **chiral topological ML** readout
    paired with 3D SE(3) geometry (NOT quantum-anyon biology).
  - Peptide-capping rankings produced on Task B are **in-silico hypotheses** requiring
    downstream MD refinement and wet-lab validation (ThT kinetics, cryo-EM, toxicity, BBB).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Literal, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from planar_eq.topology.kauffman import (
    KauffmanBraidReadout,
    ProjectedBraid,
    TopoQMode,
    encode_bundle_pool_braids,
    fibonacci_sphere,
)

HybridMode = Literal["hybrid", "se3_only", "kauffman_only"]


@dataclass
class ParsedChain:
    chain_id: str
    resseqs: List[int]
    resnames: List[str]
    coords_ca: torch.Tensor  # (N, 3) float64 in Angstroms


@dataclass
class ProtofilamentSample:
    """Real cryo-EM protofilament stack extracted from a public PDB entry."""

    pdb_id: str
    family: str          # "alpha_syn" | "tau" | "abeta"
    polymorph: str       # human-readable polymorph label
    coords_stack: torch.Tensor  # (K, N, 3) float64 aligned rungs
    bundle_3: torch.Tensor      # (3, K, 3) float64 3-strand cross-beta column bundle
    twist_deg: float     # measured signed twist per cross-beta layer (deg)
    rise_angstrom: float # measured helical rise per layer (A)
    handedness: int      # -1 left-handed, +1 right-handed


def parse_pdb_ca_chains(pdb_path: str | Path) -> Dict[str, ParsedChain]:
    """Parse C-alpha coordinates and residue metadata from model 1 of a standard PDB file."""
    chains: Dict[str, Tuple[List[int], List[str], List[List[float]]]] = {}
    seen_res: Dict[str, set[Tuple[int, str]]] = {}

    with open(pdb_path, "r", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            if line.startswith("ENDMDL"):
                break
            if not line.startswith("ATOM  "):
                continue
            atom_name = line[12:16].strip()
            if atom_name != "CA":
                continue
            alt_loc = line[16]
            if alt_loc not in (" ", "A"):
                continue
            resname = line[17:20].strip()
            chain_id = line[21].strip() or "_"
            try:
                resseq = int(line[22:26].strip())
                icode = line[26]
                x = float(line[30:38])
                y = float(line[38:46])
                z = float(line[46:54])
            except ValueError:
                continue
            key = (resseq, icode)
            seen = seen_res.setdefault(chain_id, set())
            if key in seen:
                continue
            seen.add(key)
            rs, rn, cr = chains.setdefault(chain_id, ([], [], []))
            rs.append(resseq)
            rn.append(resname)
            cr.append([x, y, z])

    return {
        cid: ParsedChain(
            chain_id=cid,
            resseqs=rs,
            resnames=rn,
            coords_ca=torch.tensor(cr, dtype=torch.float64),
        )
        for cid, (rs, rn, cr) in chains.items()
        if len(cr) >= 5
    }


def _signed_twist_about_axis(p0: torch.Tensor, p1: torch.Tensor, axis: torch.Tensor) -> float:
    """Estimate signed helical twist angle (degrees) from rung p0 to rung p1 about `axis`."""
    c0 = p0.mean(dim=0)
    c1 = p1.mean(dim=0)
    r0 = p0 - c0
    r1 = p1 - c1
    # Project vectors perpendicular to fibril axis
    p0_perp = r0 - torch.outer(r0 @ axis, axis)
    p1_perp = r1 - torch.outer(r1 @ axis, axis)
    n0 = p0_perp.norm(dim=-1)
    n1 = p1_perp.norm(dim=-1)
    valid = (n0 > 1.0) & (n1 > 1.0)
    if int(valid.sum().item()) < 3:
        return 0.0
    u0 = p0_perp[valid] / n0[valid].unsqueeze(-1)
    u1 = p1_perp[valid] / n1[valid].unsqueeze(-1)
    cos_a = (u0 * u1).sum(dim=-1).clamp(-1.0, 1.0)
    sin_a = (torch.linalg.cross(u0, u1) @ axis).clamp(-1.0, 1.0)
    ang = torch.atan2(sin_a, cos_a)
    # Circular mean angle in degrees
    mean_ang = math.atan2(float(torch.sin(ang).mean().item()), float(torch.cos(ang).mean().item()))
    return math.degrees(mean_ang)


def _select_3_spread_residues(rung_mean: torch.Tensor) -> Tuple[int, int, int]:
    """Select 3 residue indices maximizing radial spread around the rung centroid."""
    N = rung_mean.shape[0]
    if N < 3:
        return (0, min(1, N - 1), N - 1)
    centered = rung_mean - rung_mean.mean(dim=0, keepdim=True)
    # 1st residue: farthest from centroid
    i0 = int(centered.norm(dim=-1).argmax().item())
    # 2nd residue: farthest from i0
    d0 = (centered - centered[i0]).norm(dim=-1)
    i1 = int(d0.argmax().item())
    # 3rd residue: maximizes triangle area |(r - r0) x (r1 - r0)|
    v01 = centered[i1] - centered[i0]
    area = torch.linalg.cross(centered - centered[i0], v01.unsqueeze(0).expand_as(centered)).norm(dim=-1)
    i2 = int(area.argmax().item())
    return tuple(sorted((i0, i1, i2)))  # type: ignore[return-value]


def extract_protofilament_stacks(
    chains: Dict[str, ParsedChain],
    pdb_id: str,
    family: str,
    polymorph: str,
    min_rungs: int = 3,
    min_rise: float = 3.5,
    max_rise: float = 6.2,
    max_centroid_perp: float = 10.0,
) -> List[ProtofilamentSample]:
    """Group stacked amyloid chains from a PDB entry into ordered cross-beta protofilaments.

    Clusters chains with identical residue count whose centroids lie along a common
    ~4.75 A/layer fibril axis (separating distinct protofilaments in multi-protofilament
    fibrils such as tau PHF/SF or alpha-synuclein rod/twister polymorphs).
    """
    if not chains:
        return []
    by_len: Dict[int, List[ParsedChain]] = {}
    for ch in chains.values():
        by_len.setdefault(ch.coords_ca.shape[0], []).append(ch)

    # Keep the dominant chain length (the repeating fibril core subunit)
    dom_len = max(by_len.keys(), key=lambda L: len(by_len[L]))
    core_chains = by_len[dom_len]
    if len(core_chains) < min_rungs:
        return []

    centroids = torch.stack([c.coords_ca.mean(dim=0) for c in core_chains], dim=0)  # (M, 3)
    # Find the exact cross-beta fibril axis from ~4.75 A nearest-neighbor inter-rung vectors.
    # (Centroid PCA fails on short multi-protofilament deposits wider than they are tall!)
    M = centroids.shape[0]
    dists = torch.cdist(centroids, centroids)
    step_vecs = []
    for i in range(M):
        for j in range(i + 1, M):
            d_ij = float(dists[i, j].item())
            if min_rise <= d_ij <= max_rise:
                step_vecs.append(centroids[j] - centroids[i])
    if step_vecs:
        V = torch.stack(step_vecs, dim=0)
        # Align signs consistently before averaging (or take top singular vector of V)
        _, _, Vh = torch.linalg.svd(V, full_matrices=False)
        axis = Vh[0] / Vh[0].norm().clamp(min=1e-12)
    else:
        cent_c = centroids - centroids.mean(dim=0, keepdim=True)
        _, _, Vh = torch.linalg.svd(cent_c, full_matrices=False)
        axis = Vh[0] / Vh[0].norm().clamp(min=1e-12)

    # Fallback: if protofilaments are slightly curved/twisted, cluster via ~4.75 A adjacency graph
    perp_coords = centroids - torch.outer(centroids @ axis, axis)
    used = [False] * len(core_chains)
    clusters: List[List[int]] = []
    for i in range(len(core_chains)):
        if used[i]:
            continue
        # BFS over cross-beta rung neighbors (~4.75 A)
        comp: List[int] = []
        queue = [i]
        used[i] = True
        while queue:
            cur = queue.pop()
            comp.append(cur)
            for j in range(len(core_chains)):
                if used[j]:
                    continue
                d_ij = float(dists[cur, j].item())
                if min_rise <= d_ij <= max_rise:
                    if float((perp_coords[j] - perp_coords[cur]).norm().item()) < max_centroid_perp:
                        used[j] = True
                        queue.append(j)
        if len(comp) >= min_rungs:
            clusters.append(comp)

    samples: List[ProtofilamentSample] = []
    for grp in clusters:
        # Sort rungs monotonically along fibril axis
        grp.sort(key=lambda idx: float(torch.dot(centroids[idx], axis).item()))
        # Filter to contiguous cross-beta spacing
        ordered = [grp[0]]
        for idx in grp[1:]:
            dz = float(torch.dot(centroids[idx] - centroids[ordered[-1]], axis).item())
            if min_rise <= dz <= max_rise:
                ordered.append(idx)
            elif dz > max_rise and len(ordered) < min_rungs:
                ordered = [idx]
        if len(ordered) < min_rungs:
            continue

        stack = torch.stack([core_chains[idx].coords_ca for idx in ordered], dim=0)  # (K, N, 3)
        # Recompute tight per-stack fibril axis from consecutive rung centroids
        c_stack = stack.mean(dim=1)  # (K, 3)
        local_axis = c_stack[-1] - c_stack[0]
        local_axis = local_axis / local_axis.norm().clamp(min=1e-12)
        rises = [(c_stack[k + 1] - c_stack[k]).dot(local_axis).item() for k in range(stack.shape[0] - 1)]
        mean_rise = sum(rises) / len(rises)
        twists = [_signed_twist_about_axis(stack[k], stack[k + 1], local_axis) for k in range(stack.shape[0] - 1)]
        mean_twist = sum(twists) / len(twists)
        hand = -1 if mean_twist < 0.0 else 1

        # Build 3-strand cross-beta column bundle (3, K, 3) running along the fibril axis
        rung0_centered = stack[0] - stack[0].mean(dim=0, keepdim=True)
        i0, i1, i2 = _select_3_spread_residues(rung0_centered)
        bundle = torch.stack([stack[:, i0, :], stack[:, i1, :], stack[:, i2, :]], dim=0)  # (3, K, 3)

        samples.append(
            ProtofilamentSample(
                pdb_id=pdb_id,
                family=family,
                polymorph=polymorph,
                coords_stack=stack,
                bundle_3=bundle,
                twist_deg=mean_twist,
                rise_angstrom=mean_rise,
                handedness=hand,
            )
        )
    return samples


def extend_helical_bundle(sample: ProtofilamentSample, num_layers: int = 18) -> torch.Tensor:
    """Propagate a real cryo-EM protofilament's measured `(twist_deg, rise_angstrom)` to `num_layers` rungs.

    Cryo-EM PDB deposits typically include only 3-6 symmetry-unique rungs (spanning ~5-15 deg
    total twist, too short for a full 180-deg projected strand crossing). Applying the PDB's
    exact measured helical operator `(R(twist_deg), +rise_angstrom * axis)` generates the
    physical filament segment matching cryo-EM helical symmetry without altering geometry.
    """
    stack = sample.coords_stack
    c_stack = stack.mean(dim=1)
    axis = c_stack[-1] - c_stack[0]
    axis = axis / axis.norm().clamp(min=1e-12)
    origin = stack[0].mean(dim=0)

    r0 = stack[0] - origin
    i0, i1, i2 = _select_3_spread_residues(r0)
    seed_pts = r0[[i0, i1, i2]]  # (3, 3)

    theta_rad = math.radians(sample.twist_deg)
    # Rodrigues rotation formula around `axis`
    K_mat = torch.tensor(
        [
            [0.0, -axis[2].item(), axis[1].item()],
            [axis[2].item(), 0.0, -axis[0].item()],
            [-axis[1].item(), axis[0].item(), 0.0],
        ],
        dtype=torch.float64,
    )
    I3 = torch.eye(3, dtype=torch.float64)
    strands = []
    for k in range(num_layers):
        ang = k * theta_rad
        R_k = I3 + math.sin(ang) * K_mat + (1.0 - math.cos(ang)) * (K_mat @ K_mat)
        pts_k = (seed_pts @ R_k.T) + (k * sample.rise_angstrom) * axis
        strands.append(pts_k)
    # (K, 3, 3) -> (3, K, 3)
    return torch.stack(strands, dim=1)


def extract_se3_bundle_features(bundle: torch.Tensor) -> torch.Tensor:
    """Extract 9 SE(3)-invariant + chiral local features directly from a `(3, K, 3)` strand bundle.

    Used for strict apples-to-apples comparisons where both the SE(3) baseline and
    `KauffmanBraidReadout` observe the exact same extended 3-strand bundle coordinates.
    """
    d = bundle[:, 1:, :] - bundle[:, :-1, :]
    l = d.norm(dim=-1).clamp(min=1e-8)
    u = d / l.unsqueeze(-1)
    cos01 = (u[:, :-1, :] * u[:, 1:, :]).sum(dim=-1)
    tau = (torch.linalg.cross(u[:, :-2, :], u[:, 1:-1, :]) * u[:, 2:, :]).sum(dim=-1)
    d01 = (bundle[0] - bundle[1]).norm(dim=-1)
    d12 = (bundle[1] - bundle[2]).norm(dim=-1)
    d02 = (bundle[0] - bundle[2]).norm(dim=-1)
    return torch.stack(
        [
            l.mean(),
            l.std(),
            cos01.mean(),
            cos01.std(),
            tau.mean(),
            tau.std(),
            d01.mean(),
            d12.mean(),
            d02.mean(),
        ]
    )


def extract_se3_protofilament_features(stack: torch.Tensor) -> torch.Tensor:
    """Extract 10 rotation-invariant + chiral local SE(3) features from a protofilament `(K, N, 3)`."""
    K, N, _ = stack.shape
    # Intra-chain C_alpha-C_alpha geometry
    d_intra = stack[:, 1:, :] - stack[:, :-1, :]
    l_intra = d_intra.norm(dim=-1).clamp(min=1e-8)
    u_intra = d_intra / l_intra.unsqueeze(-1)
    cos_intra = (u_intra[:, :-1, :] * u_intra[:, 1:, :]).sum(dim=-1)
    # Local signed backbone torsion (chiral SE(3) pseudoscalar)
    tau_intra = (torch.linalg.cross(u_intra[:, :-2, :], u_intra[:, 1:-1, :]) * u_intra[:, 2:, :]).sum(dim=-1)

    # Inter-rung cross-beta rise / H-bond spacing
    d_rung = stack[1:, :, :] - stack[:-1, :, :]
    l_rung = d_rung.norm(dim=-1)

    # Rung radius of gyration & end-to-end distance
    cent = stack.mean(dim=1, keepdim=True)
    rg = (stack - cent).pow(2).sum(dim=-1).mean(dim=-1).sqrt()
    e2e = (stack[:, -1, :] - stack[:, 0, :]).norm(dim=-1)

    return torch.stack(
        [
            l_intra.mean(),
            cos_intra.mean(),
            cos_intra.std(),
            tau_intra.mean(),
            tau_intra.std(),
            l_rung.mean(),
            l_rung.std(),
            rg.mean(),
            e2e.mean(),
            torch.tensor(float(N), dtype=torch.float64),
        ]
    )


class HybridSE3KauffmanNet(nn.Module):
    """Hybrid SE(3) local geometry + `KauffmanBraidReadout` chiral topological head.

    Supports ablation modes:
      - `"hybrid"`:        concatenates SE(3) and Kauffman embeddings
      - `"se3_only"`:      SE(3) local geometric branch only
      - `"kauffman_only"`: Kauffman-bracket chiral topological branch only
    """

    def __init__(
        self,
        se3_dim: int,
        out_dim: int,
        mode: HybridMode = "hybrid",
        num_strands: int = 3,
        q_mode: TopoQMode = "unit_circle",
        q_init_r: float = 1.0,
        q_init_gamma: float = 0.6,
        hidden_dim: int = 32,
        include_writhe_feature: bool = False,
        dtype: torch.dtype = torch.float64,
    ) -> None:
        super().__init__()
        self.mode = mode
        self.se3_dim = se3_dim
        self.kauffman: Optional[KauffmanBraidReadout] = None
        if mode in ("hybrid", "kauffman_only"):
            self.kauffman = KauffmanBraidReadout(
                out_dim=hidden_dim,
                num_strands=num_strands,
                q_mode=q_mode,
                q_init_r=q_init_r,
                q_init_gamma=q_init_gamma,
                hidden_dim=hidden_dim,
                include_writhe_feature=include_writhe_feature,
                include_head=False,
                dtype=dtype,
            )
            topo_dim = self.kauffman.in_features
        else:
            topo_dim = 0

        if mode == "se3_only":
            in_dim = se3_dim
        elif mode == "kauffman_only":
            in_dim = topo_dim
        else:
            in_dim = se3_dim + topo_dim

        self.fusion = nn.Sequential(
            nn.Linear(in_dim, hidden_dim, dtype=dtype),
            nn.SiLU(),
            nn.Linear(hidden_dim, out_dim, dtype=dtype),
        )

    def forward(
        self,
        se3_feats: torch.Tensor,
        braids: Sequence[Sequence[ProjectedBraid]],
    ) -> torch.Tensor:
        if self.mode == "se3_only":
            return self.fusion(se3_feats)
        assert self.kauffman is not None
        k_feats = self.kauffman.forward_features(braids)
        if self.mode == "kauffman_only":
            return self.fusion(k_feats)
        return self.fusion(torch.cat([se3_feats, k_feats], dim=-1))
