"""Unit tests for Pattern 1: Topological CFG & Feynman-Kac SMC Steering."""

import math

import pytest
import torch

from planar_eq.topology import KauffmanBraidReadout, encode_curve_pool_braids, fibonacci_sphere
from planar_eq.generative import (
    TopoAdaLNConditioner,
    TopoConditionedFlowNet,
    flow_matching_loss,
    make_kauffman_curve_readout,
    sample_cfg,
    sample_smc_steered,
    sample_smc_steered_batched,
)
from planar_eq.generative.flow_guidance import _cfg_velocity


def _trefoil(n: int = 24, handedness: int = 1) -> torch.Tensor:
    t = torch.linspace(0.0, 2.0 * math.pi, n + 1, dtype=torch.float32)[:-1]
    x = torch.sin(t) + 2.0 * torch.sin(2.0 * t)
    y = torch.cos(t) - 2.0 * torch.cos(2.0 * t)
    z = -handedness * torch.sin(3.0 * t)
    pts = torch.stack([x, y, z], dim=-1)
    return pts - pts.mean(dim=0, keepdim=True)


def test_topo_adaln_conditioner_cfg_dropout_and_mask():
    cond = TopoAdaLNConditioner(topo_dim=5, cond_dim=16, cfg_drop_prob=1.0)
    t = torch.linspace(0.1, 0.9, 4)
    c = torch.randn(4, 5)

    # In train mode with cfg_drop_prob=1.0, output matches unconditional (c_topo=None)
    cond.train()
    assert torch.allclose(cond(t, c), cond(t, None), atol=1e-7)

    # Explicit force_drop_mask overrides cfg_drop_prob
    no_drop = torch.zeros(4, dtype=torch.bool)
    cond.eval()
    assert torch.allclose(cond(t, c), cond(t, c, force_drop_mask=no_drop), atol=1e-7)
    partial = torch.tensor([True, False, True, False])
    out_p = cond(t, c, force_drop_mask=partial)
    out_u = cond(t, None)
    assert torch.allclose(out_p[0], out_u[0], atol=1e-7)
    assert torch.allclose(out_p[2], out_u[2], atol=1e-7)


def test_topo_adaln_conditioner_zero_init_identity_and_grad():
    torch.manual_seed(42)
    cond = TopoAdaLNConditioner(topo_dim=5, cond_dim=16, cfg_drop_prob=0.0, zero_init=True)
    cond.eval()
    t = torch.linspace(0.1, 0.9, 4)
    c = torch.randn(4, 5)

    out_cond = cond(t, c)
    out_uncond = cond(t, None)
    # Exact bit-for-bit invariance at step 0 (matches time_mlp output alone)
    assert torch.equal(out_cond, out_uncond)

    # First backward pass still delivers nonzero finite gradients to topo_mlp[-1]
    loss = out_cond.pow(2).sum()
    loss.backward()
    assert cond.topo_mlp[-1].weight.grad is not None
    assert cond.topo_mlp[-1].bias.grad is not None
    assert cond.topo_mlp[-1].weight.grad.abs().sum().item() > 0.0
    assert cond.topo_mlp[-1].bias.grad.abs().sum().item() > 0.0


def test_topo_conditioned_flow_net_translation_invariance_and_loss_grads():
    torch.manual_seed(0)
    model = TopoConditionedFlowNet(topo_dim=5, hidden_dim=32, num_layers=2, num_heads=4, cfg_drop_prob=0.5)
    x = torch.randn(6, 16, 3)
    t = torch.rand(6)
    c = torch.randn(6, 5)

    # Translation invariance of predicted velocity & zero-mean output
    v1 = model(x, t, c)
    v2 = model(x + torch.tensor([5.0, -3.0, 2.0]), t, c)
    assert torch.allclose(v1, v2, atol=1e-5)
    assert v1.mean(dim=1).abs().max().item() < 1e-5

    # Flow matching loss backpropagates cleanly including null_topo_emb
    loss = flow_matching_loss(model, x, c)
    assert torch.isfinite(loss)
    loss.backward()
    assert model.cond.null_topo_emb.grad is not None
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())


def test_sample_cfg_ignores_accidental_train_mode():
    torch.manual_seed(1)
    model = TopoConditionedFlowNet(topo_dim=5, hidden_dim=32, num_layers=1, num_heads=4, cfg_drop_prob=0.99)
    c_target = torch.randn(2, 5)

    model.eval()
    torch.manual_seed(7)
    s_eval = sample_cfg(model, (2, 12, 3), c_target, num_steps=5, cfg_scale=2.0)

    model.train()
    torch.manual_seed(7)
    s_train = sample_cfg(model, (2, 12, 3), c_target, num_steps=5, cfg_scale=2.0)

    assert torch.allclose(s_eval, s_train, atol=1e-6)
    assert s_eval.mean(dim=1).abs().max().item() < 1e-4


@pytest.mark.parametrize("exact_sde_drift", [False, True])
def test_sample_smc_steered_with_real_kauffman_readout(exact_sde_drift):
    torch.manual_seed(2)
    dirs = fibonacci_sphere(8)
    readout = KauffmanBraidReadout(out_dim=2, num_strands=2, q_mode="unit_circle", q_init_gamma=0.6)
    readout_fn = make_kauffman_curve_readout(readout, dirs, closed=True, max_strands=2)

    target_curve = _trefoil(n=20, handedness=+1).unsqueeze(0)
    c_target = readout_fn(target_curve).squeeze(0).float()

    model = TopoConditionedFlowNet(topo_dim=c_target.shape[0], hidden_dim=32, num_layers=1, num_heads=4)
    model.eval()

    res = sample_smc_steered(
        model,
        readout_fn,
        c_target,
        num_points=20,
        num_particles=6,
        num_steps=10,
        cfg_scale=1.5,
        beta=15.0,
        steer_t_range=(0.4, 0.9),
        steer_every=2,
        sde_noise=0.08,
        exact_sde_drift=exact_sde_drift,
    )
    assert res.best_sample.shape == (20, 3)
    assert res.all_particles.shape == (6, 20, 3)
    assert res.final_scores.shape == (6,)
    assert torch.isfinite(res.all_particles).all()
    assert torch.isfinite(res.final_scores).all()
    assert len(res.ess_history) > 0
    best_idx = int(torch.argmin(res.final_scores).item())
    assert torch.allclose(res.best_sample, res.all_particles[best_idx])


def test_fused_cfg_velocity_exact_parity():
    torch.manual_seed(9)
    model = TopoConditionedFlowNet(topo_dim=5, hidden_dim=32, num_layers=2, num_heads=4, cfg_drop_prob=0.8).double()
    model.train()  # verify force_drop_mask overrides stochastic CFG dropout
    x = torch.randn(5, 16, 3, dtype=torch.float64)
    t = torch.rand(5, dtype=torch.float64)
    c = torch.randn(5, 5, dtype=torch.float64)
    no_drop = torch.zeros(5, dtype=torch.bool)
    with torch.no_grad():
        v_ref = model(x, t, None) + 2.5 * (model(x, t, c, force_drop_mask=no_drop) - model(x, t, None))
        v_fused = _cfg_velocity(model, x, t, c, 2.5)
    assert torch.allclose(v_fused, v_ref, atol=1e-13, rtol=1e-13)


def test_make_kauffman_curve_readout_fast_matches_reference():
    torch.manual_seed(11)
    dirs = fibonacci_sphere(10)
    readout = KauffmanBraidReadout(out_dim=2, num_strands=2, q_mode="unit_circle", q_init_gamma=0.6).eval()
    fast_fn = make_kauffman_curve_readout(readout, dirs, closed=True, max_strands=2)
    curves = torch.stack([_trefoil(n=20, handedness=1 if i % 2 == 0 else -1) for i in range(6)], dim=0).double()
    curves = curves + 0.05 * torch.randn_like(curves)
    with torch.no_grad():
        f_fast = fast_fn(curves)
        braids = [encode_curve_pool_braids(curves[i], dirs, closed=True, max_strands=2) for i in range(6)]
        f_ref = readout.forward_features(braids)
    assert torch.allclose(f_fast, f_ref, atol=1e-13, rtol=1e-13)


@pytest.mark.parametrize("anneal_beta", [False, True])
def test_sample_smc_steered_batched_and_anneal_beta(anneal_beta):
    torch.manual_seed(13)
    dirs = fibonacci_sphere(8)
    readout = KauffmanBraidReadout(out_dim=2, num_strands=2, q_mode="unit_circle", q_init_gamma=0.6).eval()
    readout_fn = make_kauffman_curve_readout(readout, dirs, closed=True, max_strands=2)
    c_target = readout_fn(_trefoil(n=20, handedness=1).unsqueeze(0)).squeeze(0).float()

    model = TopoConditionedFlowNet(topo_dim=c_target.shape[0], hidden_dim=32, num_layers=1, num_heads=4).eval()
    res = sample_smc_steered_batched(
        model,
        readout_fn,
        c_target,
        num_points=20,
        num_samples=4,
        num_particles=6,
        num_steps=10,
        cfg_scale=1.5,
        beta=15.0,
        anneal_beta=anneal_beta,
        steer_t_range=(0.4, 0.9),
        steer_every=2,
        sde_noise=0.08,
        exact_sde_drift=True,
    )
    assert res.best_samples.shape == (4, 20, 3)
    assert res.all_particles.shape == (4, 6, 20, 3)
    assert res.final_scores.shape == (4, 6)
    assert res.num_resamples.shape == (4,)
    assert res.ess_history.shape[1] == 4 and res.ess_history.shape[0] > 0
    assert torch.isfinite(res.all_particles).all()
    assert torch.isfinite(res.final_scores).all()
    best_idx = torch.argmin(res.final_scores, dim=-1)
    for s in range(4):
        assert torch.allclose(res.best_samples[s], res.all_particles[s, best_idx[s]])
