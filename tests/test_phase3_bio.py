"""Unit tests for Phase 3: pure-Python PDB parser, protofilament twist extractor & HybridSE3KauffmanNet."""

from pathlib import Path

import pytest
import torch

from planar_eq.domains.bio import (
    HybridSE3KauffmanNet,
    extend_helical_bundle,
    extract_protofilament_stacks,
    extract_se3_bundle_features,
    extract_se3_protofilament_features,
    parse_pdb_ca_chains,
    steric_energy_batch_ang,
)
from planar_eq.topology import encode_bundle_pool_braids, fibonacci_sphere


def _write_synthetic_amyloid_pdb(path: Path, twist_deg: float = -2.0, rise: float = 4.8, num_rungs: int = 5) -> None:
    """Write a minimal valid 5-rung twisted amyloid PDB file with 2 side-by-side protofilaments."""
    import math

    lines = []
    atom_id = 1
    theta_rad = math.radians(twist_deg)
    base_pts = [
        (0.0, 0.0), (3.8, 0.0), (7.2, 1.2), (9.5, 4.0), (7.0, 6.8), (3.2, 6.5), (0.0, 4.2), (-2.5, 2.0)
    ]
    for pf, x_shift in enumerate((0.0, 26.0)):
        for r in range(num_rungs):
            chain_id = chr(ord("A") + pf * num_rungs + r)
            ang = r * theta_rad
            ca, sa = math.cos(ang), math.sin(ang)
            z = r * rise
            for res_i, (bx, by) in enumerate(base_pts, start=1):
                rx = x_shift + ca * bx - sa * by
                ry = sa * bx + ca * by
                lines.append(
                    f"ATOM  {atom_id:5d}  CA  ALA {chain_id}{res_i:4d}    {rx:8.3f}{ry:8.3f}{z:8.3f}  1.00 20.00           C\n"
                )
                atom_id += 1
    path.write_text("".join(lines), encoding="utf-8")


def test_parse_and_extract_protofilament_twist_and_handedness(tmp_path):
    pdb_lh = tmp_path / "lh.pdb"
    _write_synthetic_amyloid_pdb(pdb_lh, twist_deg=-2.25, rise=4.80, num_rungs=5)
    chains_lh = parse_pdb_ca_chains(pdb_lh)
    assert len(chains_lh) == 10
    stacks_lh = extract_protofilament_stacks(chains_lh, "SYN_LH", "alpha_syn", "test")
    assert len(stacks_lh) == 2
    for s in stacks_lh:
        assert s.handedness == -1
        assert abs(s.twist_deg - (-2.25)) < 0.05
        assert abs(s.rise_angstrom - 4.80) < 0.05

    pdb_rh = tmp_path / "rh.pdb"
    _write_synthetic_amyloid_pdb(pdb_rh, twist_deg=+2.00, rise=4.83, num_rungs=5)
    stacks_rh = extract_protofilament_stacks(parse_pdb_ca_chains(pdb_rh), "SYN_RH", "abeta", "test")
    assert len(stacks_rh) == 2
    for s in stacks_rh:
        assert s.handedness == +1
        assert abs(s.twist_deg - (+2.00)) < 0.05


@pytest.mark.parametrize("mode", ["hybrid", "se3_only", "kauffman_only"])
def test_hybrid_se3_kauffman_net_forward_and_backward(tmp_path, mode):
    pdb_p = tmp_path / "lh.pdb"
    _write_synthetic_amyloid_pdb(pdb_p, twist_deg=-2.5, rise=4.8, num_rungs=5)
    stacks = extract_protofilament_stacks(parse_pdb_ca_chains(pdb_p), "SYN", "tau", "test")
    dirs = fibonacci_sphere(8)
    se3_feats = torch.stack([extract_se3_protofilament_features(s.coords_stack) for s in stacks], dim=0)
    braids = [encode_bundle_pool_braids(extend_helical_bundle(s, num_layers=100)[:, ::5, :], dirs) for s in stacks]

    net = HybridSE3KauffmanNet(se3_dim=se3_feats.shape[-1], out_dim=3, mode=mode, num_strands=3, q_mode="unit_circle")
    out = net(se3_feats, braids)
    assert out.shape == (2, 3)
    loss = out.pow(2).sum()
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())


def test_extract_se3_bundle_features_so3_invariant_and_chiral(tmp_path):
    pdb_lh = tmp_path / "lh.pdb"
    _write_synthetic_amyloid_pdb(pdb_lh, twist_deg=-2.2, rise=4.8, num_rungs=5)
    s_lh = extract_protofilament_stacks(parse_pdb_ca_chains(pdb_lh), "LH", "alpha_syn", "test")[0]
    b_lh = extend_helical_bundle(s_lh, num_layers=120)[:, ::6, :]
    f_lh = extract_se3_bundle_features(b_lh)
    assert f_lh.shape == (9,) and torch.isfinite(f_lh).all()

    # Exact SO(3) rotation invariance
    g = torch.Generator().manual_seed(7)
    Q, _ = torch.linalg.qr(torch.randn(3, 3, generator=g, dtype=torch.float64))
    if torch.linalg.det(Q).item() < 0:
        Q[:, 0] = -Q[:, 0]
    f_rot = extract_se3_bundle_features(torch.einsum("ski,ji->skj", b_lh, Q))
    assert torch.allclose(f_lh, f_rot, atol=1e-11)

    # Mirror reflection flips signed torsion (index 4) while keeping lengths/cosines/distances identical
    b_refl = b_lh.clone()
    b_refl[..., 2] = -b_refl[..., 2]
    f_refl = extract_se3_bundle_features(b_refl)
    assert torch.allclose(f_lh[[0, 1, 2, 3, 5, 6, 7, 8]], f_refl[[0, 1, 2, 3, 5, 6, 7, 8]], atol=1e-11)
    assert torch.allclose(f_lh[4], -f_refl[4], atol=1e-11)
    assert f_lh[4].abs().item() > 1e-5


def test_steric_energy_batch_ang_parity_and_autograd():
    import sys
    benchmarks_dir = str(Path(__file__).resolve().parents[1] / "benchmarks")
    if benchmarks_dir not in sys.path:
        sys.path.insert(0, benchmarks_dir)
    from exp_1q71_smc_ablation import _steric_energy_batch_ang

    torch.manual_seed(17)
    pts = torch.randn(10, 21, 3, dtype=torch.float64) * 3.2
    pts[0, 1] = pts[0, 0]   # degenerate ring edge
    pts[1, 10] = pts[1, 9]  # degenerate tail edge
    es_ref, en_ref, er_ref = _steric_energy_batch_ang(pts)
    es_new, en_new, er_new = steric_energy_batch_ang(pts)
    assert torch.allclose(es_new.float(), es_ref, atol=1e-6, rtol=1e-6)
    assert torch.allclose(en_new.float(), en_ref, atol=1e-6, rtol=1e-6)
    assert torch.allclose(er_new.float(), er_ref, atol=1e-6, rtol=1e-6)

    pts_g = (torch.randn(4, 21, 3) * 3.0).requires_grad_(True)
    es_g, en_g, er_g = steric_energy_batch_ang(pts_g)
    (es_g + en_g + er_g).sum().backward()
    assert pts_g.grad is not None and torch.isfinite(pts_g.grad).all()
