"""Tests for Phase 2: 3D-curve-to-braid encoder, Kauffman-Jones exact trace & mirror symmetry."""

import math

import pytest
import torch

from planar_eq.topology import (
    KauffmanBraidReadout,
    canonical_bundle_frame,
    canonical_curve_frame,
    canonical_mirror_paired_frames,
    encode_bundle_pool_braids,
    encode_curve_pool_braids,
    equatorial_ring_local,
    exact_closed_gauss_linking,
    exact_jones_state_sum,
    exact_link_jones_state_sum,
    fibonacci_sphere,
    kauffman_quantum_trace,
    mirror_paired_sphere_local,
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


def test_canonical_frames_exact_so3_invariance_and_mirror_conjugation():
    rng = torch.Generator().manual_seed(7)
    u_m, _, vh_m = torch.linalg.svd(torch.randn(3, 3, generator=rng, dtype=torch.float64))
    rot = u_m @ vh_m
    if torch.linalg.det(rot) < 0:
        u_m[:, -1] *= -1.0
        rot = u_m @ vh_m
    mir = torch.diag(torch.tensor([1.0, -1.0, 1.0], dtype=torch.float64))
    dirs_half = fibonacci_sphere(6)
    ro = KauffmanBraidReadout(out_dim=1, num_strands=3, q_mode="unit_circle", q_init_gamma=0.55, include_writhe_feature=True).double()

    # 1. Open single curve (with explicit right-handed canonical frame)
    s = torch.linspace(0.0, 2.5 * math.pi, 36, dtype=torch.float64)
    curve = torch.stack([torch.sin(s) + 0.6 * torch.sin(2 * s), torch.cos(s) - 0.5 * torch.cos(2 * s), 0.7 * s], dim=-1)

    def _curve_feats(pts: torch.Tensor) -> torch.Tensor:
        frames = canonical_mirror_paired_frames(canonical_curve_frame(pts), dirs_half)
        bs = [project_curve_to_braid(pts, fr[2], closed=False, max_strands=3, frame=fr) for fr in frames]
        with torch.no_grad():
            return ro.forward_features([bs])[0]

    fc_o = _curve_feats(curve)
    fc_r = _curve_feats(curve @ rot.T)
    fc_m = _curve_feats(curve @ mir.T)
    assert torch.allclose(fc_o, fc_r, atol=1e-12)
    assert torch.allclose(fc_o[[0, 2, 4]], fc_m[[0, 2, 4]], atol=1e-12)
    assert torch.allclose(fc_o[[1, 3, 5]], -fc_m[[1, 3, 5]], atol=1e-12)

    # 2. Multi-strand open bundle (both mirror-paired sphere and equatorial ring via canonical frames)
    bundle = _twisted_bundle(3, 24, 2.5 * math.pi)
    for dirs_loc in (dirs_half, equatorial_ring_local(6)):
        def _bundle_feats(b: torch.Tensor) -> torch.Tensor:
            frames = canonical_mirror_paired_frames(canonical_bundle_frame(b), dirs_loc)
            bs = [project_bundle_to_braid(b, fr[2], frame=fr) for fr in frames]
            with torch.no_grad():
                return ro.forward_features([bs])[0]

        fb_o = _bundle_feats(bundle)
        fb_r = _bundle_feats(bundle @ rot.T)
        fb_m = _bundle_feats(bundle @ mir.T)
        assert torch.allclose(fb_o, fb_r, atol=1e-12)
        assert torch.allclose(fb_o[[0, 2, 4]], fb_m[[0, 2, 4]], atol=1e-12)
        assert torch.allclose(fb_o[[1, 3, 5]], -fb_m[[1, 3, 5]], atol=1e-12)


def test_exact_jones_state_sum_and_closed_gauss_linking():
    A = complex(math.cos(0.275), math.sin(0.275))  # exp(0.5j * 0.55)
    t_q = A ** -4
    expected_31 = t_q + t_q ** 3 - t_q ** 4

    t = torch.linspace(0.0, 2.0 * math.pi, 49, dtype=torch.float64)[:-1]
    unknot = torch.stack([torch.cos(t), torch.sin(t), 0.1 * torch.sin(3.0 * t)], dim=-1)
    tr_pos = _trefoil(n=48, handedness=+1)
    tr_neg = _trefoil(n=48, handedness=-1)
    views = [
        torch.tensor([0.0, 0.0, 1.0], dtype=torch.float64),
        torch.tensor([0.3, 0.4, 0.86], dtype=torch.float64),
        torch.tensor([0.7, -0.5, 0.5], dtype=torch.float64),
    ]
    assert abs(exact_jones_state_sum(unknot, views[1], A) - (1.0 + 0.0j)) < 1e-12
    vals_p = [exact_jones_state_sum(tr_pos, d, A) for d in views]
    val_m = exact_jones_state_sum(tr_neg, views[1], A)
    # All viewing directions match the exact same Jones polynomial (and mirror == conjugate)
    assert max(abs(v - vals_p[0]) for v in vals_p) < 1e-12
    assert abs(vals_p[0] - val_m.conjugate()) < 1e-12
    assert min(abs(vals_p[0] - expected_31), abs(vals_p[0] - expected_31.conjugate())) < 1e-12

    # Exact Klenin-Langowski solid-angle Gauss linking on Hopf link (Lk = +1)
    loop_a = torch.stack([torch.cos(t), torch.sin(t), torch.zeros_like(t)], dim=-1)
    loop_b = torch.stack([1.0 + torch.cos(t), torch.zeros_like(t), torch.sin(t)], dim=-1)
    lk_hopf = exact_closed_gauss_linking(loop_a, loop_b)
    assert abs(abs(lk_hopf) - 1.0) < 1e-12


def test_exact_link_jones_borromean_so3_mirror_and_permutation():
    import itertools

    A = complex(math.cos(0.275), math.sin(0.275))  # exp(0.5j * 0.55)
    t_q = A ** -4
    d_loop = -(A * A + A ** -2)
    v_bor_th = -t_q**3 + 3 * t_q**2 - 2 * t_q + 4 - 2 * t_q**-1 + 3 * t_q**-2 - t_q**-3
    v_unl3_th = d_loop ** 2
    v_41_th = t_q**2 - t_q + 1 - t_q**-1 + t_q**-2

    th = torch.linspace(0.0, 2.0 * math.pi, 37, dtype=torch.float64)[:-1]
    a_r, b_r, gap = 2.0, 1.0, 4.6
    bor = [
        torch.stack([a_r * torch.cos(th), b_r * torch.sin(th), torch.zeros_like(th)], dim=-1),
        torch.stack([torch.zeros_like(th), a_r * torch.cos(th), b_r * torch.sin(th)], dim=-1),
        torch.stack([b_r * torch.sin(th), torch.zeros_like(th), a_r * torch.cos(th)], dim=-1),
    ]
    unl3 = [
        torch.stack([a_r * torch.cos(th) - gap, b_r * torch.sin(th), torch.zeros_like(th)], dim=-1),
        torch.stack([torch.zeros_like(th), a_r * torch.cos(th), b_r * torch.sin(th)], dim=-1),
        torch.stack([b_r * torch.sin(th) + gap, torch.zeros_like(th), a_r * torch.cos(th)], dim=-1),
    ]
    # Chiral Hopf link (Lk = +1, non-real Jones polynomial: tests O(3) mirror conjugation!)
    hopf = [
        torch.stack([torch.cos(th), torch.sin(th), torch.zeros_like(th)], dim=-1),
        torch.stack([1.0 + torch.cos(th), torch.zeros_like(th), torch.sin(th)], dim=-1),
    ]
    # Figure-eight knot 4_1 (amphichiral, Wr ~ 0)
    t4 = torch.linspace(0.0, 2.0 * math.pi, 65, dtype=torch.float64)[:-1]
    k41 = torch.stack(
        [(2.0 + torch.cos(2.0 * t4)) * torch.cos(3.0 * t4),
         (2.0 + torch.cos(2.0 * t4)) * torch.sin(3.0 * t4),
         torch.sin(4.0 * t4)],
        dim=-1,
    )

    view1 = torch.tensor([0.3, 0.4, 0.86], dtype=torch.float64)
    view2 = torch.tensor([0.6, -0.5, 0.62], dtype=torch.float64)

    # 1. Exact theory values & pairwise zero linking on Borromean
    vb = exact_link_jones_state_sum(bor, view1, A, max_crossings=12)
    vu = exact_link_jones_state_sum(unl3, view1, A, max_crossings=12)
    v41 = exact_jones_state_sum(k41, view1, A, max_crossings=12)
    assert abs(vb - v_bor_th) < 1e-12
    assert abs(vu - v_unl3_th) < 1e-12
    assert abs(v41 - v_41_th) < 1e-12
    assert abs(vb - vu) > 2.0
    for i, j in ((0, 1), (0, 2), (1, 2)):
        assert abs(exact_closed_gauss_linking(bor[i], bor[j])) < 1e-12
        assert abs(exact_closed_gauss_linking(unl3[i], unl3[j])) < 1e-12

    # 2. SO(3) invariance (random rotation preserves V to ~1e-12)
    rng = torch.Generator().manual_seed(19)
    u_m, _, vh_m = torch.linalg.svd(torch.randn(3, 3, generator=rng, dtype=torch.float64))
    rot = u_m @ vh_m
    if torch.linalg.det(rot) < 0:
        u_m[:, -1] *= -1.0
        rot = u_m @ vh_m
    bor_rot = [c @ rot.T for c in bor]
    vb_rot = exact_link_jones_state_sum(bor_rot, view2, A, max_crossings=12)
    assert abs(vb_rot - vb) < 1e-12
    hopf_rot = [c @ rot.T for c in hopf]
    vh = exact_link_jones_state_sum(hopf, view1, A, max_crossings=12)
    vh_rot = exact_link_jones_state_sum(hopf_rot, view2, A, max_crossings=12)
    assert abs(vh_rot - vh) < 1e-12

    # 3. O(3) mirror conjugation on chiral Hopf link & trefoil (V(mirror) == conj(V))
    mir = torch.diag(torch.tensor([1.0, -1.0, 1.0], dtype=torch.float64))
    vh_mir = exact_link_jones_state_sum([c @ mir.T for c in hopf], view1, A, max_crossings=12)
    assert abs(vh.imag) > 0.1  # genuinely chiral!
    assert abs(vh_mir - vh.conjugate()) < 1e-12
    tr_pos = _trefoil(n=48, handedness=+1)
    vtr_p = exact_link_jones_state_sum([tr_pos], view1, A, max_crossings=12)
    vtr_m = exact_link_jones_state_sum([tr_pos @ mir.T], view1, A, max_crossings=12)
    assert abs(vtr_p.imag) > 0.1
    assert abs(vtr_m - vtr_p.conjugate()) < 1e-12

    # 4. Component-permutation invariance across all 3! = 6 orderings of Borromean rings
    for perm in itertools.permutations(range(3)):
        vb_perm = exact_link_jones_state_sum([bor[i] for i in perm], view1, A, max_crossings=12)
        assert abs(vb_perm - vb) < 1e-12
