"""Experiment: Pattern 1 (Topological CFG + Feynman-Kac SMC) Chiral Trefoil Generation.

Trains a compact `TopoConditionedFlowNet` on left- vs. right-handed 3D trefoils
(3_1 vs. 3_1*) conditioned purely on `KauffmanBraidReadout.forward_features`
(`include_writhe_feature=False`, zero coordinate gradients through discrete crossings).

Compares 4 inference strategies on generating requested chirality (8 targets: 4 LH + 4 RH):
  1. Unconditional Euler ODE (`cfg_scale=0.0`)
  2. Topological CFG (`sample_cfg`, `cfg_scale=2.0`)
  3. CFG + Feynman-Kac SMC Steering (heuristic EM noise, `exact_sde_drift=False`)
  4. CFG + Feynman-Kac SMC Steering (exact rectified-flow score drift, `exact_sde_drift=True`)
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List

import torch

from planar_eq.topology import (
    KauffmanBraidReadout,
    encode_curve_pool_braids,
    fibonacci_sphere,
)
from planar_eq.generative import (
    TopoConditionedFlowNet,
    flow_matching_loss,
    make_kauffman_curve_readout,
    sample_cfg,
    sample_smc_steered,
)


def _make_trefoil_batch(num: int, n_pts: int, rng: torch.Generator, noise: float = 0.03) -> tuple[torch.Tensor, torch.Tensor]:
    curves = []
    hands = []
    for i in range(num):
        hand = 1 if i % 2 == 0 else -1
        # Keep consistent arc-length parameterization matching the transformer's `arc` feature
        t = torch.linspace(0.0, 2.0 * math.pi, n_pts + 1, dtype=torch.float32)[:-1]
        scale = 0.8 + 0.08 * float(torch.randn((), generator=rng).item())
        x = scale * (torch.sin(t) + 2.0 * torch.sin(2.0 * t))
        y = scale * (torch.cos(t) - 2.0 * torch.cos(2.0 * t))
        z = -hand * scale * torch.sin(3.0 * t)
        pts = torch.stack([x, y, z], dim=-1)
        pts = pts - pts.mean(dim=0, keepdim=True)
        pts = pts + noise * torch.randn(pts.shape, generator=rng, dtype=torch.float32)
        curves.append(pts)
        hands.append(hand)
    return torch.stack(curves, dim=0), torch.tensor(hands, dtype=torch.long)


def _mean_writhe(coords: torch.Tensor, dirs: torch.Tensor) -> float:
    braids = encode_curve_pool_braids(coords.detach().to("cpu", dtype=torch.float64), dirs, closed=True, max_strands=2)
    return sum(b.writhe for b in braids) / len(braids)


def _best_kabsch_rmse(pts: torch.Tensor, ref: torch.Tensor) -> float:
    """Kabsch SO(3) (proper rotation, det=+1) RMSE so chirality cannot be inverted by alignment."""
    p = pts - pts.mean(dim=0, keepdim=True)
    r = ref - ref.mean(dim=0, keepdim=True)
    H = p.T @ r
    U, _, Vh = torch.linalg.svd(H)
    d = torch.sign(torch.linalg.det(Vh.T @ U.T))
    D = torch.diag(torch.tensor([1.0, 1.0, d.item()], dtype=pts.dtype))
    R = Vh.T @ D @ U.T
    aligned = p @ R.T
    return float((aligned - r).pow(2).sum(dim=-1).mean().sqrt().item())


def main() -> None:
    torch.manual_seed(0)
    rng = torch.Generator().manual_seed(77)
    n_pts = 28
    dirs = fibonacci_sphere(16)

    readout = KauffmanBraidReadout(out_dim=2, num_strands=2, q_mode="unit_circle", q_init_gamma=0.6)
    readout.eval()
    readout_fn = make_kauffman_curve_readout(readout, dirs, closed=True, max_strands=2)

    print("Building trefoil training set & computing clean Kauffman braid embeddings...", flush=True)
    x_train, h_train = _make_trefoil_batch(96, n_pts, rng, noise=0.03)
    c_train = readout_fn(x_train).float()
    # Canonical reference curves for geometry RMSE (no reflection allowed)
    ref_pos, _ = _make_trefoil_batch(1, n_pts, torch.Generator().manual_seed(1), noise=0.0)
    ref_pos = ref_pos[0]
    ref_neg = ref_pos.clone()
    ref_neg[:, 2] = -ref_neg[:, 2]
    c_pos = readout_fn(ref_pos.unsqueeze(0)).squeeze(0).float()
    c_neg = readout_fn(ref_neg.unsqueeze(0)).squeeze(0).float()
    w_ref_pos = _mean_writhe(ref_pos, dirs)
    w_ref_neg = _mean_writhe(ref_neg, dirs)
    print(f"  Canonical writhes: 3_1={w_ref_pos:+.2f}, 3_1*={w_ref_neg:+.2f} | ||c_pos - c_neg||={float((c_pos-c_neg).norm()):.3f}", flush=True)

    # Train compact TopoConditionedFlowNet with mini-batches
    model = TopoConditionedFlowNet(topo_dim=c_train.shape[-1], hidden_dim=64, num_layers=3, num_heads=4, cfg_drop_prob=0.2)
    opt = torch.optim.Adam(model.parameters(), lr=4e-3)
    model.train()
    epochs = 280
    for ep in range(epochs):
        opt.zero_grad()
        loss = flow_matching_loss(model, x_train, c_train)
        loss.backward()
        opt.step()
        if (ep + 1) % 70 == 0:
            print(f"  epoch {ep+1:3d}/{epochs} | flow_matching_loss = {loss.item():.4f}", flush=True)
    model.eval()

    # Targets: 4 RH (+1) and 4 LH (-1)
    targets = [(+1, c_pos, ref_pos, w_ref_pos) for _ in range(4)] + [(-1, c_neg, ref_neg, w_ref_neg) for _ in range(4)]

    def eval_mode(name: str, samples: List[torch.Tensor], resamples: List[int] | None = None, ess_means: List[float] | None = None) -> Dict[str, float]:
        mses, ch_ok, rmses = [], [], []
        for s, (hand, c_tgt, ref, w_ref) in zip(samples, targets):
            f_s = readout_fn(s.unsqueeze(0)).squeeze(0).float()
            mses.append(float((f_s - c_tgt).pow(2).mean().item()))
            w_s = _mean_writhe(s, dirs)
            ch_ok.append(1.0 if (w_s * w_ref > 0.0) else 0.0)
            rmses.append(_best_kabsch_rmse(s, ref))
        d = {
            "mean_topo_mse": sum(mses) / len(mses),
            "chirality_acc": sum(ch_ok) / len(ch_ok),
            "mean_kabsch_rmse": sum(rmses) / len(rmses),
        }
        extra = ""
        if resamples is not None and ess_means is not None:
            d["mean_resamples"] = sum(resamples) / len(resamples)
            d["mean_ess"] = sum(ess_means) / len(ess_means)
            extra = f" | resamples={d['mean_resamples']:.1f}, ESS={d['mean_ess']:.1f}"
        print(
            f"  {name:<30} | Chirality: {d['chirality_acc']*100:5.1f}% | Topo MSE: {d['mean_topo_mse']:.4f} | Kabsch RMSE: {d['mean_kabsch_rmse']:.3f}{extra}",
            flush=True,
        )
        return d

    print("\n=== Pattern 1 Sampling Comparison (8 targets: 4 RH 3_1 + 4 LH 3_1*) ===", flush=True)
    results = {}

    torch.manual_seed(10)
    s_uncond = [sample_cfg(model, (1, n_pts, 3), None, num_steps=30, cfg_scale=0.0)[0] for _ in targets]
    results["unconditional"] = eval_mode("Unconditional (cfg=0.0)", s_uncond)

    torch.manual_seed(10)
    s_cfg = [sample_cfg(model, (1, n_pts, 3), c_tgt.unsqueeze(0), num_steps=30, cfg_scale=2.0)[0] for _, c_tgt, _, _ in targets]
    results["cfg_2.0"] = eval_mode("Topological CFG (cfg=2.0)", s_cfg)

    for label, key, exact_drift in [
        ("CFG + SMC (heuristic EM)", "smc_heuristic", False),
        ("CFG + SMC (exact SDE drift)", "smc_exact_drift", True),
    ]:
        torch.manual_seed(10)
        best_samples, res_cnts, ess_ms = [], [], []
        for _, c_tgt, _, _ in targets:
            res = sample_smc_steered(
                model,
                readout_fn,
                c_tgt,
                num_points=n_pts,
                num_particles=12,
                num_steps=30,
                cfg_scale=2.0,
                beta=1.5,
                steer_t_range=(0.45, 0.95),
                steer_every=3,
                sde_noise=0.06,
                exact_sde_drift=exact_drift,
            )
            best_samples.append(res.best_sample)
            res_cnts.append(res.num_resamples)
            ess_ms.append(sum(res.ess_history) / max(1, len(res.ess_history)))
        results[key] = eval_mode(label, best_samples, res_cnts, ess_ms)

    out_path = Path(__file__).with_suffix(".results.json")
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
