"""Unit tests for the Demo 2 lasso-peptide geometric oracle & guardrail setup."""

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "benchmarks") not in sys.path:
    sys.path.insert(0, str(ROOT / "benchmarks"))

from exp_lasso_guardrail import (  # noqa: E402
    N_RING,
    N_TOTAL,
    _sample_single_conformer,
    evaluate_lasso_oracle,
    generate_lasso_dataset,
)
from planar_eq.generative import TopoAdaLNConditioner, TopoConditionedFlowNet  # noqa: E402


def test_lasso_oracle_classifies_all_three_classes():
    xs, ys = generate_lasso_dataset(num_per_class=6, seed=7, noise=0.02)
    assert xs.shape == (18, N_TOTAL, 3)
    for i, expected in enumerate(ys):
        info = evaluate_lasso_oracle(xs[i])
        assert info["category"] == expected, f"Expected {expected}, got {info}"
        if expected == "valid_threaded":
            assert info["valid"] is True
            assert info["pierce_count"] == 1
            assert info["min_tail_ring_dist"] >= 0.58
        elif expected == "unthreaded":
            assert info["valid"] is False
            assert info["pierce_count"] == 0
        else:
            assert info["valid"] is False
            assert info["clash_pair"] is not None


def test_lasso_oracle_detects_broken_ring():
    rng = torch.Generator().manual_seed(11)
    pts = _sample_single_conformer("valid_threaded", rng, noise=0.0)
    pts[0] = pts[0] + torch.tensor([5.0, 0.0, 0.0])  # snap covalent macrolactam closure
    info = evaluate_lasso_oracle(pts)
    assert info["category"] == "broken_ring"
    assert info["valid"] is False


def test_lasso_oracle_rigid_so3_invariance():
    rng = torch.Generator().manual_seed(23)
    pts = _sample_single_conformer("valid_threaded", rng, noise=0.0)
    # 90-degree proper rotation around X axis + translation
    R = torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]], dtype=torch.float32)
    pts_rot = pts @ R.T + torch.tensor([3.5, -2.1, 7.0])
    i1 = evaluate_lasso_oracle(pts)
    i2 = evaluate_lasso_oracle(pts_rot)
    assert i1["category"] == i2["category"]
    assert i1["pierce_count"] == i2["pierce_count"]
    assert abs(i1["min_tail_ring_dist"] - i2["min_tail_ring_dist"]) < 1e-5
    assert abs(i1["ring_gap"] - i2["ring_gap"]) < 1e-5


def test_zero_init_guardrail_preserves_pretrained_flow_bit_for_bit():
    torch.manual_seed(5)
    model = TopoConditionedFlowNet(topo_dim=10, hidden_dim=32, num_layers=2, num_heads=4, cfg_drop_prob=0.2)
    model.cond = TopoAdaLNConditioner(topo_dim=10, cond_dim=32, cfg_drop_prob=0.2, zero_init=True)
    model.eval()
    x = torch.randn(4, N_TOTAL, 3)
    t = torch.linspace(0.1, 0.9, 4)
    c = torch.randn(4, 10)
    with torch.no_grad():
        assert torch.equal(model(x, t, c_topo=None), model(x, t, c_topo=c))
