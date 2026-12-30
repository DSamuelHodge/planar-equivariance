"""Tests for the 3-scaffold therapeutic PDB suite, independent oracles, and SteerableFlowAdapter."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn as nn

from planar_eq.domains.bio import (
    PRIMARY_THREE_SCAFFOLD_IDS,
    SCAFFOLD_SPECS,
    compute_abelian_scaffold_features,
    compute_uq_sl2_scaffold_features,
    evaluate_scaffold_oracle,
    generate_scaffold_decoys,
    load_scaffold_nmr_models,
    make_scaffold_energy_fn,
    pairwise_rmsd,
    scaffold_steric_energy_batch_ang,
)
from planar_eq.generative import (
    FrameFlowAdapter,
    SyntheticSE3BackboneAdapter,
    run_steered_smc,
    so3_exp,
    so3_log,
    so3_sde_step,
)
from planar_eq.topology import KauffmanBraidReadout, fibonacci_sphere


@pytest.mark.parametrize("pdb_id", PRIMARY_THREE_SCAFFOLD_IDS)
def test_real_nmr_ensembles_pass_independent_oracles(pdb_id: str) -> None:
    spec = SCAFFOLD_SPECS[pdb_id]
    models_ang, labels, parsed_ss = load_scaffold_nmr_models(spec, download=False)
    assert models_ang.shape == (spec.expected_models, spec.num_residues, 3)
    assert len(labels) == spec.num_residues
    if spec.disulfides:
        assert set(parsed_ss) == set(spec.disulfides)

    for i in range(models_ang.shape[0]):
        res = evaluate_scaffold_oracle(models_ang[i], spec)
        assert res["valid"], f"{pdb_id} model {i} failed oracle: {res}"
        if spec.is_knotted_or_threaded:
            assert res["pierce_count"] == 1
            assert res["linking_sign"] == spec.expected_sign
        else:
            assert res["pierce_count"] == 0

    # Zero steric/closure penalty shock on real native NMR models
    e_native = scaffold_steric_energy_batch_ang(models_ang, spec)
    assert torch.isfinite(e_native).all()
    assert float(e_native.max().item()) < 1e-2


@pytest.mark.parametrize("pdb_id", PRIMARY_THREE_SCAFFOLD_IDS)
def test_oracle_catches_all_realistic_decoys(pdb_id: str) -> None:
    spec = SCAFFOLD_SPECS[pdb_id]
    models_ang, _, _ = load_scaffold_nmr_models(spec, download=False)
    decoys = generate_scaffold_decoys(models_ang, spec, num_per_kind=6, seed=7)
    if spec.kind == "ick":
        for req in ("mirror_threaded", "unthreaded", "self_piercing_clash", "broken_disulfide"):
            assert req in decoys and len(decoys[req]) > 0, f"Missing {req} decoys for {pdb_id}"
    elif spec.kind == "lasso":
        for req in ("mirror_threaded", "unthreaded", "self_piercing_clash"):
            assert req in decoys and len(decoys[req]) > 0, f"Missing {req} decoys for {pdb_id}"
    else:
        for req in ("broken_disulfide", "broken_cyclic_bond", "self_piercing_clash"):
            assert req in decoys and len(decoys[req]) > 0, f"Missing {req} decoys for {pdb_id}"
    for expected_cat, items in decoys.items():
        assert len(items) > 0, f"No decoys generated for {pdb_id}/{expected_cat}"
        for d in items:
            res = evaluate_scaffold_oracle(d, spec)
            assert not res["valid"], f"{pdb_id} {expected_cat} decoy falsely passed: {res}"
            assert res["category"] == expected_cat, (
                f"{pdb_id} expected {expected_cat}, got {res['category']}"
            )


@pytest.mark.parametrize("pdb_id", ["1NB1", "2IT7", "2LTI", "1HVZ"])
def test_oracle_so3_invariance_and_o3_mirror_flip(pdb_id: str) -> None:
    spec = SCAFFOLD_SPECS[pdb_id]
    models_ang, _, _ = load_scaffold_nmr_models(spec, download=False)
    m = models_ang[0]
    ref = evaluate_scaffold_oracle(m, spec)

    # Proper SO(3) rotation + translation leaves category, pierce count, and sign unchanged
    R = so3_exp(torch.tensor([0.7, -1.1, 0.45], dtype=torch.float64)).float()
    shift = torch.tensor([12.3, -4.5, 7.8])
    r_res = evaluate_scaffold_oracle(m @ R.T + shift, spec)
    assert r_res["category"] == ref["category"]
    assert r_res["pierce_count"] == ref["pierce_count"]
    assert r_res["linking_sign"] == ref["linking_sign"]

    # O(3) reflection flips linking_sign for threaded/knotted scaffolds
    m_mir = m.clone()
    m_mir[:, 0] = -m_mir[:, 0]
    m_res = evaluate_scaffold_oracle(m_mir, spec)
    if spec.is_knotted_or_threaded:
        assert m_res["linking_sign"] == -ref["linking_sign"]
        assert m_res["category"] == "mirror_threaded"
        assert not m_res["valid"]
    else:
        assert m_res["pierce_count"] == 0
        assert m_res["valid"]


def test_so3_lie_algebra_and_sde_noise_orthogonality() -> None:
    torch.manual_seed(0)
    w = torch.randn(16, 20, 3) * 0.6
    R = so3_exp(w)
    # Round-trip log(exp(w)) == w
    w_rec = so3_log(R)
    assert torch.allclose(w, w_rec, atol=1e-4)

    # Orthogonal with det = +1
    eye = torch.eye(3).expand_as(R)
    assert torch.allclose(R.transpose(-1, -2) @ R, eye, atol=1e-5)
    assert torch.allclose(torch.linalg.det(R), torch.ones(16, 20), atol=1e-5)

    # SDE step stays strictly on SO(3) and increases particle spread vs ODE
    rot_vel = torch.randn(16, 20, 3) * 0.2
    R_ode = so3_sde_step(R, rot_vel, dt=0.05, rot_sde_noise=0.0, t_val=0.4)
    R_sde = so3_sde_step(R, rot_vel, dt=0.05, rot_sde_noise=0.5, t_val=0.4)
    assert torch.allclose(R_sde.transpose(-1, -2) @ R_sde, eye, atol=1e-5)
    assert torch.allclose(torch.linalg.det(R_sde), torch.ones(16, 20), atol=1e-5)
    assert (R_sde - R_ode).norm().item() > 0.1


class _MockFrameFlowModel(nn.Module):
    """Mimics `microsoft/protein-frame-flow` output dict contract."""

    def __init__(self, target_trans: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("target_trans", target_trans)

    def forward(self, batch: dict) -> dict:
        K, N, _ = batch["trans_t"].shape
        assert batch["rotmats_t"].shape == (K, N, 3, 3)
        assert batch["t"].shape == (K,)
        assert batch["res_mask"].shape == (K, N)
        target = self.target_trans.unsqueeze(0).expand(K, N, 3)
        # Smooth denoiser contraction (unlike a degenerate constant point) so SDE noise spreads particles
        x_t = batch["trans_t"]
        t_v = batch["t"].view(K, 1, 1)
        pred_trans = target + 0.35 * (1.0 - t_v) * (x_t - target) + 0.25 * (x_t - target)
        return {
            "pred_trans": pred_trans,
            "pred_rotmats": torch.eye(3, device=target.device).view(1, 1, 3, 3).expand(K, N, 3, 3),
        }


def test_frameflow_adapter_contract_and_sde_diversity() -> None:
    torch.manual_seed(42)
    spec = SCAFFOLD_SPECS["1NB1"]
    models_ang, _, _ = load_scaffold_nmr_models(spec, download=False)
    mock = _MockFrameFlowModel(models_ang[0])
    adapter = FrameFlowAdapter(mock, coord_scale_ang=1.0)

    torch.manual_seed(42)
    res_ode = run_steered_smc(
        adapter, energy_fn=None, num_points=spec.num_residues,
        num_particles=6, num_steps=16, sde_noise=0.0, rot_sde_noise=0.0,
    )
    torch.manual_seed(42)
    res_sde = run_steered_smc(
        adapter, energy_fn=None, num_points=spec.num_residues,
        num_particles=6, num_steps=16, sde_noise=0.80, rot_sde_noise=0.25,
    )
    assert res_sde.all_ca_ang.shape == (6, spec.num_residues, 3)
    assert res_sde.final_rotmats is not None
    assert torch.allclose(
        res_sde.final_rotmats.transpose(-1, -2) @ res_sde.final_rotmats,
        torch.eye(3).expand_as(res_sde.final_rotmats),
        atol=1e-5,
    )
    assert torch.allclose(
        torch.linalg.det(res_sde.final_rotmats),
        torch.ones(spec.num_residues),
        atol=1e-5,
    )
    # SDE noise injection must preserve strictly greater diversity than deterministic ODE
    div_ode = pairwise_rmsd(res_ode.all_ca_ang)
    div_sde = pairwise_rmsd(res_sde.all_ca_ang)
    assert div_sde > div_ode, f"Expected SDE diversity ({div_sde:.3f}) > ODE ({div_ode:.3f})"


def test_local_4way_smc_ablation_on_ick_1nb1() -> None:
    """Smoke-test the full 4-way adapter steering pipeline on real PDB 1NB1 (prioritized ICK)."""
    torch.manual_seed(123)
    spec = SCAFFOLD_SPECS["1NB1"]
    models_ang, _, _ = load_scaffold_nmr_models(spec, download=False)
    decoys = generate_scaffold_decoys(models_ang, spec, num_per_kind=2, seed=5)

    # Frozen SE(3) test backbone emitting 25% valid, 25% mirror, 25% unthreaded, 25% clash
    templates = torch.stack([
        models_ang[0],
        decoys["mirror_threaded"][0],
        decoys["unthreaded"][0],
        decoys["self_piercing_clash"][0],
    ], dim=0)
    probs = torch.tensor([0.25, 0.25, 0.25, 0.25])

    dirs = fibonacci_sphere(8)
    readout = KauffmanBraidReadout(out_dim=2, num_strands=3, q_mode="unit_circle", q_init_gamma=0.55).eval()
    c_uq = compute_uq_sl2_scaffold_features(models_ang[:4], spec, readout, dirs).mean(dim=0)
    c_ab = compute_abelian_scaffold_features(models_ang[:4], spec, dirs).mean(dim=0)

    e_st = make_scaffold_energy_fn(spec, "steric", w_steric=1.0)
    e_ab = make_scaffold_energy_fn(spec, "abelian_steric", c_target=c_ab, dirs=dirs, w_topo=4.0, w_steric=1.0)
    e_uq = make_scaffold_energy_fn(spec, "uq_sl2_steric", c_target=c_uq, readout=readout, dirs=dirs, w_topo=4.0, w_steric=1.0)

    def _rate(energy_fn, n_seeds=8):
        ok = 0
        for s in range(n_seeds):
            torch.manual_seed(1000 + s)
            ad = SyntheticSE3BackboneAdapter(templates, probs, drift_jitter=0.05, seed=2000 + s)
            res = run_steered_smc(
                ad, energy_fn, spec.num_residues,
                num_particles=8, num_steps=12, beta=8.0,
                steer_t_range=(0.25, 0.92), steer_every=2, sde_noise=0.12,
            )
            if evaluate_scaffold_oracle(res.best_ca_ang, spec)["valid"]:
                ok += 1
        return ok

    # Verify the full pipeline runs cleanly & U_q(sl_2) strictly beats unguarded baseline
    v_unguarded = _rate(None)
    v_steric = _rate(e_st)
    v_abelian = _rate(e_ab)
    v_uq = _rate(e_uq)
    assert v_uq >= 6, f"Expected U_q(sl_2) SMC >= 6/8 valid 1NB1 knots, got {v_uq}/8 (ung={v_unguarded}, st={v_steric}, ab={v_abelian})"
    assert v_uq > v_unguarded and v_uq > v_steric, (
        f"Expected U_q(sl_2) ({v_uq}/8) to beat unguarded ({v_unguarded}/8) and steric-only ({v_steric}/8)"
    )


def test_batched_gauss_linking_and_bundle_pool_parity() -> None:
    """Zero-loop batched Gauss linking and bundle-pool projection match scalar references."""
    from planar_eq.topology import (
        encode_bundle_pool_braids,
        encode_bundles_pool_braids_batch,
        exact_closed_gauss_linking,
        exact_closed_gauss_linking_batch,
    )

    torch.manual_seed(0)
    t = torch.linspace(0.0, 2.0 * math.pi, 17)[:-1]
    a_list, b_list = [], []
    for k in range(5):
        shift = 0.3 * k
        a_list.append(torch.stack([torch.cos(t), torch.sin(t), torch.zeros_like(t)], dim=-1))
        b_list.append(torch.stack([torch.cos(t) + 0.7 + shift, torch.zeros_like(t), torch.sin(t)], dim=-1))
    a_b = torch.stack(a_list, dim=0)
    b_b = torch.stack(b_list, dim=0)
    lk_batch = exact_closed_gauss_linking_batch(a_b, b_b)
    lk_ref = torch.tensor([exact_closed_gauss_linking(a_b[k], b_b[k]) for k in range(5)], dtype=torch.float64)
    assert torch.allclose(lk_batch, lk_ref, atol=1e-12)

    dirs = fibonacci_sphere(8)
    bundles = torch.stack([a_b, b_b], dim=1)  # (5, 2, 16, 3)
    got = encode_bundles_pool_braids_batch(bundles, dirs)
    ref = [encode_bundle_pool_braids(bundles[k], dirs) for k in range(5)]
    assert got == ref

