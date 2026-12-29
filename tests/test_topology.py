"""Tests for Phase 2: 3D-curve-to-braid encoder, Kauffman-Jones exact trace & mirror symmetry."""

import math

import pytest
import torch

from planar_eq.topology import (
    KauffmanBraidReadout,
    encode_bundle_pool_braids,
    encode_curve_pool_braids,
    fibonacci_sphere,
    kauffman_quantum_trace,
    project_bundle_to_braid,
    project_curve_to_braid,
    right_handed_frame,
)
from planar_eq.quantum import build_uq_sl2_primitives


def _trefoil(n: int = 48, handedness: int = 1) -> torch.Tensor:
    t = torch.linspace(0.0, 2.0 * math.pi, n + 1, dtype=torch.float64)[:-1]
    x = torch.sin(t) + 2.0 * torch.sin(2.0 * t)
    y = torch.cos(t) - 2.0 * torch.cos(2.0 * t)
    z = -handedness * torch.sin(3.0 * t)
    return torch.stack([x, y, z], dim=-1)


def _twisted_bundle(num_strands: int = 3, n: int = 24, total_twist: float = 2.0 * math.pi) -> torch.Tensor:
    s = torch.linspace(0.0, 1.0, n, dtype=torch.float64)
    strands = []
    for k in range(num_strands):
        phase = 2.0 * math.pi * k / num_strands
        ang = phase + total_twist * s
        x = torch.cos(ang)
        y = 4.0 * (s - 0.5)
        z = torch.sin(ang)
        strands.append(torch.stack([x, y, z], dim=-1))
    return torch.stack(strands, dim=0)


def test_fibonacci_sphere_antipodal_and_right_handed_frame():
    dirs = fibonacci_sphere(16)
    assert dirs.shape == (16, 3)
    assert torch.allclose(dirs.norm(dim=-1), torch.ones(16, dtype=torch.float64), atol=1e-12)
    # Even num_dirs is closed under central inversion d <-> -d
    assert torch.allclose(dirs[:8], -dirs[8:], atol=1e-12)
    for m in range(16):
        u, v, d = right_handed_frame(dirs[m])
        assert torch.allclose(torch.linalg.cross(u, v), d, atol=1e-12)


@pytest.mark.parametrize(
    "log_r_val,gamma_val",
    [
        (math.log(1.35), 0.0),
        (0.0, 0.7),
        (math.log(1.25), 0.55),
    ],
)
def test_kauffman_jones_trace_reidemeister1_and_mirror_symmetry(log_r_val, gamma_val):
    lr = torch.tensor(log_r_val, dtype=torch.float64)
    gm = torch.tensor(gamma_val, dtype=torch.float64)
    q, _, _, R, R_inv = build_uq_sl2_primitives(lr, gm, use_complex=True)
    A = torch.exp(0.5 * torch.complex(lr, gm))

    # Inverse q primitives for exact mirror theorem: V_K(q) == V_{K*}(q^{-1})
    q_i, _, _, R_i, R_inv_i = build_uq_sl2_primitives(-lr, -gm, use_complex=True)
    A_i = torch.exp(0.5 * torch.complex(-lr, -gm))

    # Reidemeister-I stabilization: V(sigma_1) == V(sigma_1^-1) == 1
    v_pos1 = kauffman_quantum_trace(((0, 1),), 2, q, A, R, R_inv, normalize_writhe=True)
    v_neg1 = kauffman_quantum_trace(((0, -1),), 2, q, A, R, R_inv, normalize_writhe=True)
    assert torch.allclose(v_pos1, torch.ones_like(v_pos1), atol=1e-12)
    assert torch.allclose(v_neg1, torch.ones_like(v_neg1), atol=1e-12)

    # Trefoil (sigma_1^3) vs mirror trefoil (sigma_1^-3)
    v_31 = kauffman_quantum_trace(((0, 3),), 2, q, A, R, R_inv, normalize_writhe=True)
    v_31_mirror_qinv = kauffman_quantum_trace(((0, -3),), 2, q_i, A_i, R_i, R_inv_i, normalize_writhe=True)
    assert torch.allclose(v_31, v_31_mirror_qinv, atol=1e-12)

    # Trefoil distinguishes itself from mirror for q != 1
    v_31_mirror = kauffman_quantum_trace(((0, -3),), 2, q, A, R, R_inv, normalize_writhe=True)
    assert (v_31 - v_31_mirror).abs().item() > 1e-2


def test_kauffman_collapse_at_q_equals_1():
    lr = torch.tensor(0.0, dtype=torch.float64)
    gm = torch.tensor(0.0, dtype=torch.float64)
    q, _, _, R, R_inv = build_uq_sl2_primitives(lr, gm, use_complex=True)
    A = torch.exp(0.5 * torch.complex(lr, gm))

    v_31 = kauffman_quantum_trace(((0, 3),), 2, q, A, R, R_inv, normalize_writhe=True)
    v_31m = kauffman_quantum_trace(((0, -3),), 2, q, A, R, R_inv, normalize_writhe=True)
    assert torch.allclose(v_31, v_31m, atol=1e-12)


def test_3d_mirror_reflection_flips_writhe_and_trefoil_chirality():
    dirs = fibonacci_sphere(16)
    pos = _trefoil(n=48, handedness=+1)
    neg = _trefoil(n=48, handedness=-1)  # exact reflection z -> -z
    inv = -pos                           # central inversion r -> -r

    # Exact per-direction mirror flip under central inversion r -> -r
    pb_pos = project_curve_to_braid(pos, dirs[0], closed=True, max_strands=2)
    pb_inv = project_curve_to_braid(inv, dirs[0], closed=True, max_strands=2)
    assert pb_pos.num_crossings == pb_inv.num_crossings
    assert pb_pos.writhe == -pb_inv.writhe

    # Pool mean writhe flips EXACTLY under central inversion (antipodal-closed grid)
    pool_pos = encode_curve_pool_braids(pos, dirs, closed=True, max_strands=2)
    pool_inv = encode_curve_pool_braids(inv, dirs, closed=True, max_strands=2)
    pool_neg = encode_curve_pool_braids(neg, dirs, closed=True, max_strands=2)
    w_pos = sum(p.writhe for p in pool_pos) / len(pool_pos)
    w_inv = sum(p.writhe for p in pool_inv) / len(pool_inv)
    w_neg = sum(p.writhe for p in pool_neg) / len(pool_neg)
    assert w_pos * w_inv < 0.0
    assert abs(w_pos + w_inv) < 1e-12
    # z -> -z reflection matches up to discrete spherical-grid sampling
    assert w_pos * w_neg < 0.0
    assert abs(w_pos + w_neg) < 0.5

    # Multi-strand bundle twist flips sign identically under reflection
    b_pos = _twisted_bundle(3, 24, +2.0 * math.pi)
    b_neg = _twisted_bundle(3, 24, -2.0 * math.pi)
    pb_bp = encode_bundle_pool_braids(b_pos, dirs)
    pb_bn = encode_bundle_pool_braids(b_neg, dirs)
    wb_pos = sum(p.writhe for p in pb_bp) / len(pb_bp)
    wb_neg = sum(p.writhe for p in pb_bn) / len(pb_bn)
    assert wb_pos * wb_neg < 0.0
    assert abs(wb_pos) > 1.0


def test_kauffman_braid_readout_q_vs_q1_and_autograd():
    dirs = fibonacci_sphere(12)
    pos = _trefoil(n=48, handedness=+1)
    inv = -pos
    batch = [
        encode_curve_pool_braids(pos, dirs, closed=True, max_strands=2),
        encode_curve_pool_braids(inv, dirs, closed=True, max_strands=2),
    ]

    # Frozen q=1 baseline MUST produce identical features for knot and mirror knot
    m_q1 = KauffmanBraidReadout(out_dim=2, num_strands=2, q_mode="fixed_1")
    with torch.no_grad():
        f_q1 = m_q1.forward_features(batch)
    assert torch.allclose(f_q1[0], f_q1[1], atol=1e-12)

    # Learnable unit_circle q MUST distinguish knot vs mirror and propagate nonzero grad to gamma
    m_uc = KauffmanBraidReadout(out_dim=2, num_strands=2, q_mode="unit_circle", q_init_gamma=0.6)
    f_uc = m_uc.forward_features(batch)
    assert (f_uc[0] - f_uc[1]).abs().max().item() > 1e-2
    loss = (f_uc[0] - f_uc[1]).pow(2).sum()
    loss.backward()
    assert m_uc.gamma.grad is not None and torch.isfinite(m_uc.gamma.grad)
    assert m_uc.gamma.grad.abs().item() > 0.0


def test_hardened_unknot_generator_matched_geometry():
    import sys
    from pathlib import Path
    root = Path(__file__).resolve().parent.parent
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from benchmarks.bench_phase2_hardened_unknot import make_hardened_knot_or_unknot

    rng = torch.Generator().manual_seed(123)
    k = make_hardened_knot_or_unknot(True, 40, rng, noise=0.0, apply_so3=False)
    u = make_hardened_knot_or_unknot(False, 40, rng, noise=0.0, apply_so3=False)

    def _stats(pts):
        d = torch.roll(pts, -1, 0) - pts
        l = d.norm(dim=-1)
        un = d / l.unsqueeze(-1)
        curv = torch.acos((un * torch.roll(un, -1, 0)).sum(-1).clamp(-1, 1))
        return l.sum().item(), curv.mean().item()

    lk, kk = _stats(k)
    lu, ku = _stats(u)
    assert abs(lk - 2.0 * math.pi) < 1e-10
    assert abs(lu - 2.0 * math.pi) < 1e-10
    assert abs(kk - ku) < 0.01
