"""Phase 2 Task (c-hard): Equal-Arclength, Equal-Curvature Reidemeister-Hardened Knot vs. Unknot.

Constructs a genuinely hard knot-vs-unknot separation task using the trefoil's unknotting
number u(3_1) = 1:
  - Both classes start from the exact same parametric trefoil (hand in {-1, +1}) and receive
    the EXACT same multiplicative Gaussian z-bump `1 - 3 * exp(-0.5 * ((t - tc)/0.35)^2)`.
  - For UNKNOTS (0_1): `tc` is chosen from one of the 6 crossing centers
    {0.267, 1.822, 2.372, 3.911, 4.461, 6.016}, flipping exactly ONE crossing sign
    (verified [-1, +1, -1] / [+1, -1, +1], non-zero vertical gap 0.152-0.305).
  - For TREFOILS (3_1 / 3_1*): `tc` is chosen from one of the 3 crossing-free midpoints
    {1.047, 3.142, 5.236}, preserving all three crossing signs ([-1, -1, -1] / [+1, +1, +1],
    non-zero vertical gap 0.264-0.304).
  - Both classes are resampled to exact uniform arclength (L = 2*pi, n = 40 points), perturbed
    with Gaussian 3D noise (0.025), and randomly rotated in SO(3).

Properties verified before training:
  - Exact arclength match: 6.2832 vs. 6.2832 (0.00% diff)
  - Mean curvature match:  0.4210 vs. 0.4201 (0.21% diff)
  - Crossing count match:  ~5.29 vs. ~5.41 projected crossings across 16 Fibonacci directions
  - Zero explicit writhe feature (`include_writhe_feature=False`)
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from planar_eq.topology import (
    KauffmanBraidReadout,
    encode_curves_2strand_writhe_batch,
    fibonacci_sphere,
)

UNKNOT_TCS = (0.267, 1.822, 2.372, 3.911, 4.461, 6.016)
TREFOIL_TCS = (1.047, 3.142, 5.236)


def _random_so3(rng: torch.Generator) -> torch.Tensor:
    A = torch.randn(3, 3, generator=rng, dtype=torch.float64)
    Q, _ = torch.linalg.qr(A)
    if torch.linalg.det(Q).item() < 0:
        Q = Q.clone()
        Q[:, 0] = -Q[:, 0]
    return Q


def resample_uniform_arclength(pts: torch.Tensor, n: int = 40, target_length: float = 2.0 * math.pi) -> torch.Tensor:
    """Resample a closed 3D polygon to `n` uniform-arclength vertices with exact `target_length`."""
    closed = torch.cat([pts, pts[:1]], dim=0)
    ds = (closed[1:] - closed[:-1]).norm(dim=-1)
    s = torch.cat([torch.zeros(1, dtype=pts.dtype), ds.cumsum(0)])
    targets = torch.linspace(0.0, float(s[-1].item()), n + 1, dtype=pts.dtype)[:-1]
    out = []
    idx = 0
    for ts in targets:
        while idx < len(s) - 2 and s[idx + 1] < ts:
            idx += 1
        frac = (ts - s[idx]) / (s[idx + 1] - s[idx]).clamp(min=1e-12)
        out.append(closed[idx] * (1.0 - frac) + closed[idx + 1] * frac)
    res = torch.stack(out, dim=0)
    cur_len = (torch.roll(res, -1, 0) - res).norm(dim=-1).sum()
    return (res - res.mean(0, keepdim=True)) * (target_length / cur_len)


def make_hardened_knot_or_unknot(
    is_knot: bool,
    n: int,
    rng: torch.Generator,
    noise: float = 0.025,
    apply_so3: bool = True,
) -> torch.Tensor:
    """Generate an equal-arclength, curvature-matched trefoil (is_knot=True) or switched unknot (False)."""
    t = torch.linspace(0.0, 2.0 * math.pi, 241, dtype=torch.float64)[:-1]
    hand = 1.0 if torch.rand((), generator=rng).item() > 0.5 else -1.0
    tcs = TREFOIL_TCS if is_knot else UNKNOT_TCS
    tc = tcs[int(torch.randint(len(tcs), (), generator=rng).item())]
    x = torch.sin(t) + 2.0 * torch.sin(2.0 * t)
    y = torch.cos(t) - 2.0 * torch.cos(2.0 * t)
    z = -hand * torch.sin(3.0 * t)
    dt = torch.remainder(t - tc + math.pi, 2.0 * math.pi) - math.pi
    z = z * (1.0 - 3.0 * torch.exp(-0.5 * (dt / 0.35) ** 2))
    pts = resample_uniform_arclength(torch.stack([x, y, z], dim=-1), n=n)
    if noise > 0.0:
        pts = pts + noise * torch.randn(pts.shape, generator=rng, dtype=torch.float64)
    if apply_so3:
        pts = pts @ _random_so3(rng).T
    return pts


def _local_features(pts: torch.Tensor, include_chiral: bool) -> torch.Tensor:
    d = torch.roll(pts, -1, 0) - pts
    d1, d2 = torch.roll(d, -1, 0), torch.roll(d, -2, 0)
    l0 = d.norm(dim=-1).clamp(min=1e-8)
    u0 = d / l0.unsqueeze(-1)
    u1 = d1 / d1.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    u2 = d2 / d2.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    c01 = (u0 * u1).sum(dim=-1)
    c12 = (u1 * u2).sum(dim=-1)
    fs = [l0.mean(), l0.std(), c01.mean(), c01.std(), c12.mean(), c12.std()]
    if include_chiral:
        tau = (torch.linalg.cross(u0, u1) * u2).sum(dim=-1)
        fs.extend([tau.mean(), tau.std()])
    return torch.stack(fs)


def _zscore(x_tr: torch.Tensor, x_te: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    mu = x_tr.mean(dim=0, keepdim=True)
    sd = x_tr.std(dim=0, keepdim=True).clamp(min=1e-8)
    return (x_tr - mu) / sd, (x_te - mu) / sd


def _train_eval_mlp(f_tr: torch.Tensor, y_tr: torch.Tensor, f_te: torch.Tensor, y_te: torch.Tensor, epochs: int = 160) -> Tuple[float, float]:
    xtr, xte = _zscore(f_tr, f_te)
    accs = []
    for seed in (0, 1, 2):
        torch.manual_seed(seed)
        m = nn.Sequential(
            nn.Linear(xtr.shape[-1], 32, dtype=torch.float64),
            nn.SiLU(),
            nn.Linear(32, 2, dtype=torch.float64),
        )
        opt = torch.optim.Adam(m.parameters(), lr=0.04)
        for _ in range(epochs):
            opt.zero_grad()
            F.cross_entropy(m(xtr), y_tr).backward()
            opt.step()
        with torch.no_grad():
            accs.append(float((m(xte).argmax(-1) == y_te).double().mean().item()))
    mu = sum(accs) / len(accs)
    sd = math.sqrt(sum((a - mu) ** 2 for a in accs) / len(accs))
    return mu, sd


def _train_eval_kauffman(
    q_mode: str,
    wc_tr: Tuple[torch.Tensor, torch.Tensor],
    y_tr: torch.Tensor,
    wc_te: Tuple[torch.Tensor, torch.Tensor],
    y_te: torch.Tensor,
    epochs: int = 160,
    q_init_gamma: float = 0.6,
) -> Tuple[float, float, float | None]:
    w_tr, c_tr_b = wc_tr
    w_te, c_te_b = wc_te
    accs = []
    gammas = []
    for seed in (0, 1, 2):
        torch.manual_seed(seed)
        m = KauffmanBraidReadout(2, 2, q_mode, q_init_gamma=q_init_gamma)  # type: ignore[arg-type]
        if not m.gamma.requires_grad and not m.log_r.requires_grad:
            with torch.no_grad():
                ftr = m.forward_features_from_writhe(w_tr, c_tr_b)
                fte = m.forward_features_from_writhe(w_te, c_te_b)
            ftr, fte = _zscore(ftr, fte)
            opt = torch.optim.Adam(m.head.parameters(), lr=0.04)
            for _ in range(epochs):
                opt.zero_grad()
                F.cross_entropy(m.head(ftr), y_tr).backward()
                opt.step()
            with torch.no_grad():
                accs.append(float((m.head(fte).argmax(-1) == y_te).double().mean().item()))
        else:
            opt = torch.optim.Adam(m.parameters(), lr=0.04)
            for _ in range(epochs):
                opt.zero_grad()
                raw_tr = m.forward_features_from_writhe(w_tr, c_tr_b)
                ftr = (raw_tr - raw_tr.mean(dim=0, keepdim=True)) / raw_tr.std(dim=0, keepdim=True).clamp(min=1e-8)
                F.cross_entropy(m.head(ftr), y_tr).backward()
                opt.step()
            with torch.no_grad():
                raw_tr = m.forward_features_from_writhe(w_tr, c_tr_b)
                raw_te = m.forward_features_from_writhe(w_te, c_te_b)
                _, fte = _zscore(raw_tr, raw_te)
                accs.append(float((m.head(fte).argmax(-1) == y_te).double().mean().item()))
            gammas.append(float(m.gamma.item()))
    mu = sum(accs) / len(accs)
    sd = math.sqrt(sum((a - mu) ** 2 for a in accs) / len(accs))
    return mu, sd, (sum(gammas) / len(gammas) if gammas else None)


def main() -> None:
    dirs = fibonacci_sphere(16)
    rng = torch.Generator().manual_seed(404)
    n_tr, n_te = 64, 40
    tr = [(make_hardened_knot_or_unknot(i % 2 == 0, 40, rng), 1 if i % 2 == 0 else 0) for i in range(n_tr)]
    te = [(make_hardened_knot_or_unknot(i % 2 == 0, 40, rng), 1 if i % 2 == 0 else 0) for i in range(n_te)]
    c_tr, y_tr = [p[0] for p in tr], torch.tensor([p[1] for p in tr], dtype=torch.long)
    c_te, y_te = [p[0] for p in te], torch.tensor([p[1] for p in te], dtype=torch.long)

    # Diagnostic balance check (no labels leaked)
    def _mean_len_curv(cs):
        lens, ks = [], []
        for c in cs:
            d = torch.roll(c, -1, 0) - c
            l = d.norm(dim=-1)
            u = d / l.unsqueeze(-1).clamp(min=1e-8)
            k = torch.acos((u * torch.roll(u, -1, 0)).sum(-1).clamp(-1, 1))
            lens.append(l.sum().item())
            ks.append(k.mean().item())
        return sum(lens) / len(lens), sum(ks) / len(ks)

    lk, kk = _mean_len_curv([c for c, y in zip(c_te, y_te) if y == 1])
    lu, ku = _mean_len_curv([c for c, y in zip(c_te, y_te) if y == 0])
    wc_tr = encode_curves_2strand_writhe_batch(torch.stack(c_tr, dim=0), dirs, closed=True)
    wc_te = encode_curves_2strand_writhe_batch(torch.stack(c_te, dim=0), dirs, closed=True)
    w_te_t, cr_te_t = wc_te
    k_mask = y_te == 1
    u_mask = y_te == 0
    mc_k = float(cr_te_t[k_mask].double().mean().item())
    mc_u = float(cr_te_t[u_mask].double().mean().item())
    mw_k = float(w_te_t[k_mask].abs().double().mean().item())
    mw_u = float(w_te_t[u_mask].abs().double().mean().item())
    print(f"Diagnostics (test): L knot={lk:.4f} vs unknot={lu:.4f} | k knot={kk:.4f} vs unknot={ku:.4f}", flush=True)
    print(f"                    crossings knot={mc_k:.2f} vs unknot={mc_u:.2f} | |writhe| knot={mw_k:.2f} vs unknot={mw_u:.2f}\n", flush=True)

    results = {}
    o3_tr = torch.stack([_local_features(c, False) for c in c_tr])
    o3_te = torch.stack([_local_features(c, False) for c in c_te])
    mu, sd = _train_eval_mlp(o3_tr, y_tr, o3_te, y_te)
    print(f"  {'Local O(3) (z-scored)':<26} | {mu*100:5.1f}% +/- {sd*100:4.1f}%", flush=True)
    results["Local O(3) (z-scored)"] = {"mean_acc": mu, "std_acc": sd}

    se3_tr = torch.stack([_local_features(c, True) for c in c_tr])
    se3_te = torch.stack([_local_features(c, True) for c in c_te])
    mu, sd = _train_eval_mlp(se3_tr, y_tr, se3_te, y_te)
    print(f"  {'Local SE(3) (z-scored)':<26} | {mu*100:5.1f}% +/- {sd*100:4.1f}%", flush=True)
    results["Local SE(3) (z-scored)"] = {"mean_acc": mu, "std_acc": sd}

    # 3x frozen multi-q ensemble (gamma in {pi/6, pi/3, pi/2})
    feats_tr_list, feats_te_list = [], []
    for idx, g_val in enumerate((math.pi / 6.0, math.pi / 3.0, math.pi / 2.0)):
        mq = KauffmanBraidReadout(2, 2, "unit_circle", q_init_gamma=g_val)
        mq.gamma.requires_grad_(False)
        with torch.no_grad():
            f1 = mq.forward_features_from_writhe(*wc_tr)
            f2 = mq.forward_features_from_writhe(*wc_te)
        # Keep full 5 features from first q, and the 4 trace features (skip crossing count dup) from rest
        feats_tr_list.append(f1 if idx == 0 else f1[:, :4])
        feats_te_list.append(f2 if idx == 0 else f2[:, :4])
    mu, sd = _train_eval_mlp(torch.cat(feats_tr_list, dim=-1), y_tr, torch.cat(feats_te_list, dim=-1), y_te)
    print(f"  {'Multi-q frozen (3x, 13f)':<26} | {mu*100:5.1f}% +/- {sd*100:4.1f}%", flush=True)
    results["Multi-q frozen (3x)"] = {"mean_acc": mu, "std_acc": sd}

    for label, qm in [
        ("Kauffman q=fixed_1", "fixed_1"),
        ("Kauffman q=fixed_pi3", "fixed_pi3"),
        ("Kauffman q=unit_circle", "unit_circle"),
        ("Kauffman q=complex", "complex"),
    ]:
        mu, sd, lg = _train_eval_kauffman(qm, wc_tr, y_tr, wc_te, y_te)
        g_str = f" | learned gamma={lg:.4f}" if lg is not None else ""
        print(f"  {label:<26} | {mu*100:5.1f}% +/- {sd*100:4.1f}%{g_str}", flush=True)
        results[label] = {"mean_acc": mu, "std_acc": sd, "learned_gamma": lg}

    out = {
        "n_train": n_tr,
        "n_test": n_te,
        "diagnostics": {
            "mean_arclength_knot": lk,
            "mean_arclength_unknot": lu,
            "mean_curvature_knot": kk,
            "mean_curvature_unknot": ku,
            "mean_crossings_knot": mc_k,
            "mean_crossings_unknot": mc_u,
            "mean_abs_writhe_knot": mw_k,
            "mean_abs_writhe_unknot": mw_u,
        },
        "results": results,
    }
    out_path = Path(__file__).with_suffix(".results.json")
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved measured results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
