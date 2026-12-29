"""Tests for CFD TBNN closure, realizability guardrails, and training convergence."""

import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from planar_eq.domains.cfd import (
    InvariantGatedPlanarClosure,
    McConkeyTurbulenceDataset,
    project_realizable,
    realizability_metrics,
    sample_incompressible_flow_gradients,
)


@pytest.mark.parametrize("mode", ["soft_clip", "clip"])
def test_realizability_projection_and_o3_equivariance(mode):
    torch.manual_seed(0)
    # Deliberately extreme random matrices that violate Lumley bounds
    raw = torch.randn(64, 3, 3, dtype=torch.float64) * 5.0
    proj = project_realizable(raw, mode=mode)
    metrics = realizability_metrics(proj, tol=1e-5)

    assert metrics["symmetry_max_err"] < 1e-12
    assert metrics["trace_max_err"] < 1e-12
    assert metrics["lambda_min"] >= -1.0 / 3.0 - 1e-5
    assert metrics["lambda_max"] <= 2.0 / 3.0 + 1e-5
    assert metrics["realizability_violation_rate"] == 0.0

    # Check exact O(3) equivariance with a reflection (det = -1)
    Q, _ = torch.linalg.qr(torch.randn(3, 3, dtype=torch.float64))
    if torch.det(Q) > 0:
        Q[:, 0] *= -1
    rot = lambda t: torch.einsum("ij,bjk,lk->bil", Q, t, Q)

    lhs = project_realizable(rot(raw), mode=mode)
    rhs = rot(proj)
    assert torch.allclose(lhs, rhs, atol=1e-10, rtol=1e-10)


def test_tbnn_training_and_physical_constraints():
    torch.manual_seed(42)
    dataset = McConkeyTurbulenceDataset(data_dir=None, synthetic_size=1024, seed=42)
    loader = DataLoader(dataset, batch_size=256, shuffle=True)

    model = InvariantGatedPlanarClosure(
        n_invariants=8, tensor_channels=4, mlp_hidden=32, realizable=True
    )
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    loss_fn = nn.MSELoss()

    losses = []
    for _ in range(30):
        ep_loss = 0.0
        for S_b, O_b, b_b in loader:
            opt.zero_grad()
            loss = loss_fn(model(S_b, O_b), b_b)
            loss.backward()
            opt.step()
            ep_loss += loss.item() * S_b.shape[0]
        losses.append(ep_loss / len(dataset))

    assert losses[-1] < losses[0] * 0.05  # strong convergence

    # Verify constraints and O(3) frame indifference on extreme gradients
    S_test, O_test = sample_incompressible_flow_gradients(64, scale=5.0, seed=99)
    Q, _ = torch.linalg.qr(torch.randn(3, 3))
    if torch.det(Q) > 0:
        Q[:, 0] *= -1
    rot = lambda t: torch.einsum("ij,bjk,lk->bil", Q, t, Q)

    with torch.no_grad():
        b_rot_in = model(rot(S_test), rot(O_test))
        b_rot_out = rot(model(S_test, O_test))
        frame_err = (b_rot_in - b_rot_out).abs().max().item()
        metrics = realizability_metrics(b_rot_in, tol=1e-5)

    assert frame_err < 1e-5
    assert metrics["symmetry_max_err"] < 1e-6
    assert metrics["trace_max_err"] < 1e-6
    assert metrics["realizability_violation_rate"] == 0.0


def test_realizability_soft_clip_analytic_parity_and_degenerate_grads():
    torch.manual_seed(7)
    raw = torch.randn(128, 3, 3, dtype=torch.float64) * 5.0
    raw[0] = 0.0
    raw[1] = torch.diag(torch.tensor([2.0, -1.0, -1.0], dtype=torch.float64))
    raw[2] = torch.diag(torch.tensor([-2.0, 1.0, 1.0], dtype=torch.float64))
    raw[3] = torch.diag(torch.tensor([1e-10, -5e-11, -5e-11], dtype=torch.float64))

    # Compare against eigvalsh reference in float64 (exact forward parity)
    b_sym = 0.5 * (raw + raw.transpose(-2, -1))
    b_sym = b_sym - (b_sym.diagonal(dim1=-2, dim2=-1).sum(-1) / 3.0).unsqueeze(-1).unsqueeze(-1) * torch.eye(3, dtype=torch.float64)
    ev = torch.linalg.eigvalsh(b_sym)
    viol = torch.maximum((-3.0 * ev).amax(-1), (1.5 * ev).amax(-1)).clamp(min=1.0)
    ref = b_sym * ((1.0 - 1e-6) / viol).clamp(max=1.0).unsqueeze(-1).unsqueeze(-1)

    got = project_realizable(raw, mode="soft_clip")
    assert torch.allclose(got, ref, atol=1e-12, rtol=1e-12)

    # Verify finite gradients at zero and uniaxial degenerate states in both fp32 and f64
    for dt in (torch.float32, torch.float64):
        rg = raw.to(dt).clone().detach().requires_grad_(True)
        out = project_realizable(rg, mode="soft_clip")
        out.pow(2).sum().backward()
        assert rg.grad is not None and torch.isfinite(rg.grad).all()


def test_realizability_clip_exact_kkt_backward_matches_fd():
    torch.manual_seed(19)
    b = torch.randn(6, 3, 3, dtype=torch.float64) * 1.5
    b = 0.5 * (b + b.transpose(-2, -1))
    b = b - (b.diagonal(dim1=-2, dim2=-1).sum(-1) / 3.0).unsqueeze(-1).unsqueeze(-1) * torch.eye(3, dtype=torch.float64)
    g_w = torch.randn_like(b)

    x = b.clone().requires_grad_(True)
    (project_realizable(x, mode="clip") * g_w).sum().backward()
    grad_got = x.grad

    h = 1e-6
    fd = torch.zeros_like(b)
    for r in range(3):
        for c in range(3):
            xp = b.clone(); xp[:, r, c] += h
            xm = b.clone(); xm[:, r, c] -= h
            fd[:, r, c] = ((project_realizable(xp, mode="clip") - project_realizable(xm, mode="clip")) * g_w).sum((-2, -1)) / (2.0 * h)
    assert torch.allclose(grad_got, fd, atol=1e-6, rtol=1e-5)

    # Degenerate zero & uniaxial clip backward must stay finite
    deg = torch.zeros(3, 3, 3, dtype=torch.float64)
    deg[1] = torch.diag(torch.tensor([2.0, -1.0, -1.0], dtype=torch.float64))
    deg[2] = torch.diag(torch.tensor([-2.0, 1.0, 1.0], dtype=torch.float64))
    deg.requires_grad_(True)
    project_realizable(deg, mode="clip").pow(2).sum().backward()
    assert deg.grad is not None and torch.isfinite(deg.grad).all()
