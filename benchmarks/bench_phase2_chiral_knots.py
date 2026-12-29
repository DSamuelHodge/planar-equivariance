"""Phase 2 Go/No-Go Ablation: Synthetic 3D Chiral Knot, Twisted Ribbon & Knot/Unlink Benchmarks.

Tasks (all generated as 3D space curves with random SO(3) rotations & Gaussian coordinate noise):
  (a) Left- vs. right-handed trefoil classification (3_1 vs 3_1*)
  (b) Synthetic beta-sheet-like 3-strand bundle twist regression (continuous twist in [-2.5pi, +2.5pi])
  (c) Knot vs. unlink / unknot separation (trefoil 3_1 / 3_1* vs figure-8-twisted unknot)

Compares (mean +/- std over 3 seeds):
  - KauffmanBraidReadout (q_mode="unit_circle", learnable q = e^{i gamma})
  - KauffmanBraidReadout (q_mode="complex",     learnable q = e^{log r + i gamma})
  - KauffmanBraidReadout (q_mode="fixed_pi3",   frozen q = e^{i pi/3})
  - KauffmanBraidReadout (q_mode="fixed_1",     frozen q = 1, classical non-chiral)
  - Local O(3) GNN baseline (reflection-invariant pairwise distances + cosine angles)
  - Local SE(3) GNN baseline (adds local signed triple-product torsion along backbone edges)

Also runs the exact mirror-symmetry check: V_{K*}(q) == V_K(q^{-1}) (gamma <-> -gamma).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from planar_eq.topology import (
    KauffmanBraidReadout,
    compile_braid_batch,
    encode_bundle_pool_braids,
    encode_curves_2strand_writhe_batch,
    fibonacci_sphere,
    kauffman_quantum_trace,
)
from planar_eq.quantum import build_uq_sl2_primitives


def _random_so3(rng: torch.Generator) -> torch.Tensor:
    A = torch.randn(3, 3, generator=rng, dtype=torch.float64)
    Q, _ = torch.linalg.qr(A)
    if torch.linalg.det(Q).item() < 0:
        Q = Q.clone()
        Q[:, 0] = -Q[:, 0]
    return Q


def _make_trefoil(n: int, handedness: int, rng: torch.Generator, noise: float = 0.04) -> torch.Tensor:
    t = torch.linspace(0.0, 2.0 * math.pi, n + 1, dtype=torch.float64)[:-1]
    scale = 1.0 + 0.1 * torch.randn((), generator=rng, dtype=torch.float64)
    x = scale * (torch.sin(t) + 2.0 * torch.sin(2.0 * t))
    y = scale * (torch.cos(t) - 2.0 * torch.cos(2.0 * t))
    z = -handedness * scale * torch.sin(3.0 * t)
    pts = torch.stack([x, y, z], dim=-1)
    pts = pts + noise * torch.randn(pts.shape, generator=rng, dtype=torch.float64)
    return pts @ _random_so3(rng).T


def _make_twisted_unknot(n: int, rng: torch.Generator, noise: float = 0.04) -> torch.Tensor:
    """Twisted non-planar unknot with local torsion and crossings (hard negative for local GNNs)."""
    t = torch.linspace(0.0, 2.0 * math.pi, n + 1, dtype=torch.float64)[:-1]
    hand = 1.0 if torch.rand((), generator=rng).item() > 0.5 else -1.0
    amp = 0.8 + 0.6 * torch.rand((), generator=rng, dtype=torch.float64)
    x = 2.0 * torch.cos(t) + 0.4 * torch.cos(2.0 * t)
    y = 2.0 * torch.sin(t) - 0.4 * torch.sin(2.0 * t)
    z = hand * amp * torch.sin(2.0 * t)
    pts = torch.stack([x, y, z], dim=-1)
    pts = pts + noise * torch.randn(pts.shape, generator=rng, dtype=torch.float64)
    return pts @ _random_so3(rng).T


def _make_twisted_bundle(num_strands: int, n: int, twist: float, rng: torch.Generator, noise: float = 0.03) -> torch.Tensor:
    s = torch.linspace(0.0, 1.0, n, dtype=torch.float64)
    rad = 0.9 + 0.15 * torch.randn((), generator=rng, dtype=torch.float64)
    strands = []
    for k in range(num_strands):
        phase = 2.0 * math.pi * k / num_strands
        ang = phase + twist * s
        x = rad * torch.cos(ang)
        y = 4.2 * (s - 0.5)
        z = rad * torch.sin(ang)
        strands.append(torch.stack([x, y, z], dim=-1))
    bundle = torch.stack(strands, dim=0)
    bundle = bundle + noise * torch.randn(bundle.shape, generator=rng, dtype=torch.float64)
    R = _random_so3(rng)
    return torch.einsum("sni,ji->snj", bundle, R)


def _curve_local_features(pts: torch.Tensor, closed: bool, include_chiral: bool) -> torch.Tensor:
    """Compute summary edge-local O(3) or SE(3) geometric descriptors on a 3D curve."""
    if closed:
        d = torch.roll(pts, -1, dims=0) - pts
        d_next = torch.roll(d, -1, dims=0)
        d_next2 = torch.roll(d, -2, dims=0)
    else:
        d = pts[1:] - pts[:-1]
        d_next = d[1:]
        d_next2 = d[2:]
        d = d[:-2]
        d_next = d_next[:-1]
    l0 = d.norm(dim=-1).clamp(min=1e-8)
    l1 = d_next.norm(dim=-1).clamp(min=1e-8)
    l2 = d_next2.norm(dim=-1).clamp(min=1e-8)
    u0 = d / l0.unsqueeze(-1)
    u1 = d_next / l1.unsqueeze(-1)
    u2 = d_next2 / l2.unsqueeze(-1)
    cos01 = (u0 * u1).sum(dim=-1)
    cos12 = (u1 * u2).sum(dim=-1)
    feats = [l0.mean(), l0.std(), cos01.mean(), cos01.std(), cos12.mean(), cos12.std()]
    if include_chiral:
        # Signed local torsion via scalar triple product (u0 x u1) . u2
        tau = (torch.linalg.cross(u0, u1) * u2).sum(dim=-1)
        feats.extend([tau.mean(), tau.std()])
    else:
        feats.extend([torch.zeros_like(l0.mean()), torch.zeros_like(l0.mean())])
    return torch.stack(feats)


def _bundle_local_features(bundle: torch.Tensor, include_chiral: bool) -> torch.Tensor:
    fs = torch.stack([_curve_local_features(bundle[s], closed=False, include_chiral=include_chiral) for s in range(bundle.shape[0])])
    return fs.mean(dim=0)


class LocalGeoMLP(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden_dim: int = 32, dtype: torch.dtype = torch.float64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim, dtype=dtype),
            nn.SiLU(),
            nn.Linear(hidden_dim, out_dim, dtype=dtype),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def _train_eval_cls(
    model: nn.Module,
    x_tr,
    y_tr: torch.Tensor,
    x_te,
    y_te: torch.Tensor,
    epochs: int = 160,
    lr: float = 0.04,
) -> Tuple[float, float | None]:
    is_wc = isinstance(model, KauffmanBraidReadout) and isinstance(x_tr, tuple)
    frozen_braid = (
        isinstance(model, KauffmanBraidReadout)
        and not model.log_r.requires_grad
        and not model.gamma.requires_grad
    )
    if frozen_braid:
        with torch.no_grad():
            f_tr = model.forward_features_from_writhe(*x_tr) if is_wc else model.forward_features(x_tr)
            f_te = model.forward_features_from_writhe(*x_te) if is_wc else model.forward_features(x_te)
        opt = torch.optim.Adam(model.head.parameters(), lr=lr)
        for _ in range(epochs):
            opt.zero_grad()
            F.cross_entropy(model.head(f_tr), y_tr).backward()
            opt.step()
        with torch.no_grad():
            acc = float((model.head(f_te).argmax(dim=-1) == y_te).double().mean().item())
        return acc, None

    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(epochs):
        opt.zero_grad()
        logits = model.head(model.forward_features_from_writhe(*x_tr)) if is_wc else model(x_tr)
        F.cross_entropy(logits, y_tr).backward()
        opt.step()
    with torch.no_grad():
        logits_te = model.head(model.forward_features_from_writhe(*x_te)) if is_wc else model(x_te)
        acc = float((logits_te.argmax(dim=-1) == y_te).double().mean().item())
    q_gamma = float(model.gamma.item()) if hasattr(model, "gamma") and model.gamma.requires_grad else None
    return acc, q_gamma


def _train_eval_reg(
    model: nn.Module,
    x_tr,
    y_tr: torch.Tensor,
    x_te,
    y_te: torch.Tensor,
    epochs: int = 180,
    lr: float = 0.04,
) -> float:
    frozen_braid = (
        isinstance(model, KauffmanBraidReadout)
        and not model.log_r.requires_grad
        and not model.gamma.requires_grad
    )
    if frozen_braid:
        with torch.no_grad():
            f_tr = model.forward_features(x_tr)
            f_te = model.forward_features(x_te)
        opt = torch.optim.Adam(model.head.parameters(), lr=lr)
        for _ in range(epochs):
            opt.zero_grad()
            loss = F.mse_loss(model.head(f_tr).squeeze(-1), y_tr)
            loss.backward()
            opt.step()
        with torch.no_grad():
            pred = model.head(f_te).squeeze(-1)
            ss_res = ((pred - y_te) ** 2).sum().item()
            ss_tot = ((y_te - y_te.mean()) ** 2).sum().item()
            return float(1.0 - ss_res / max(ss_tot, 1e-12))

    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(epochs):
        opt.zero_grad()
        pred = model(x_tr).squeeze(-1)
        loss = F.mse_loss(pred, y_tr)
        loss.backward()
        opt.step()
    with torch.no_grad():
        pred = model(x_te).squeeze(-1)
        ss_res = ((pred - y_te) ** 2).sum().item()
        ss_tot = ((y_te - y_te.mean()) ** 2).sum().item()
        return float(1.0 - ss_res / max(ss_tot, 1e-12))


def run_mirror_check() -> float:
    lr = torch.tensor(math.log(1.3), dtype=torch.float64)
    gm = torch.tensor(0.65, dtype=torch.float64)
    q, _, _, R, R_inv = build_uq_sl2_primitives(lr, gm, use_complex=True)
    A = torch.exp(0.5 * torch.complex(lr, gm))
    q_i, _, _, R_i, R_inv_i = build_uq_sl2_primitives(-lr, -gm, use_complex=True)
    A_i = torch.exp(0.5 * torch.complex(-lr, -gm))
    v_k = kauffman_quantum_trace(((0, 3),), 2, q, A, R, R_inv, normalize_writhe=True)
    v_km_inv = kauffman_quantum_trace(((0, -3),), 2, q_i, A_i, R_i, R_inv_i, normalize_writhe=True)
    err = float((v_k - v_km_inv).abs().item())
    print(f"=== Mirror Symmetry Check: |V_{{3_1}}(q) - V_{{3_1*}}(q^-1)| = {err:.2e} ===\n", flush=True)
    return err


def run_task_a_trefoil(dirs: torch.Tensor) -> dict:
    print("=== Task (a): Left- vs. Right-Handed Trefoil Classification (3_1 vs 3_1*, 3 seeds) ===")
    rng = torch.Generator().manual_seed(101)
    n_tr, n_te = 48, 32
    curves_tr = [_make_trefoil(40, 1 if i % 2 == 0 else -1, rng) for i in range(n_tr)]
    y_tr = torch.tensor([1 if i % 2 == 0 else 0 for i in range(n_tr)], dtype=torch.long)
    curves_te = [_make_trefoil(40, 1 if i % 2 == 0 else -1, rng) for i in range(n_te)]
    y_te = torch.tensor([1 if i % 2 == 0 else 0 for i in range(n_te)], dtype=torch.long)

    braids_tr = encode_curves_2strand_writhe_batch(torch.stack(curves_tr, dim=0), dirs, closed=True)
    braids_te = encode_curves_2strand_writhe_batch(torch.stack(curves_te, dim=0), dirs, closed=True)
    o3_tr = torch.stack([_curve_local_features(c, True, False) for c in curves_tr])
    o3_te = torch.stack([_curve_local_features(c, True, False) for c in curves_te])
    se3_tr = torch.stack([_curve_local_features(c, True, True) for c in curves_tr])
    se3_te = torch.stack([_curve_local_features(c, True, True) for c in curves_te])

    results = {}
    for name, maker, xtr, xte in [
        ("Kauffman q=unit_circle", lambda: KauffmanBraidReadout(2, 2, "unit_circle", q_init_gamma=0.6), braids_tr, braids_te),
        ("Kauffman q=complex", lambda: KauffmanBraidReadout(2, 2, "complex", q_init_r=1.1, q_init_gamma=0.6), braids_tr, braids_te),
        ("Kauffman q=fixed_pi3", lambda: KauffmanBraidReadout(2, 2, "fixed_pi3"), braids_tr, braids_te),
        ("Kauffman q=fixed_1", lambda: KauffmanBraidReadout(2, 2, "fixed_1"), braids_tr, braids_te),
        ("Local O(3) GNN", lambda: LocalGeoMLP(8, 2), o3_tr, o3_te),
        ("Local SE(3) GNN", lambda: LocalGeoMLP(8, 2), se3_tr, se3_te),
    ]:
        accs = []
        for seed in (0, 1, 2):
            torch.manual_seed(seed)
            acc, _ = _train_eval_cls(maker(), xtr, y_tr, xte, y_te)
            accs.append(acc)
        mean_acc = sum(accs) / len(accs)
        std_acc = math.sqrt(sum((a - mean_acc) ** 2 for a in accs) / len(accs))
        print(f"  {name:<24} | Test Acc: {mean_acc*100:5.1f}% +/- {std_acc*100:4.1f}%", flush=True)
        results[name] = {"mean_acc": mean_acc, "std_acc": std_acc}
    return results


def run_task_b_bundle_twist(dirs: torch.Tensor) -> dict:
    print("\n=== Task (b): 3-Strand Beta-Sheet Bundle Twist Regression (R^2, 3 seeds) ===")
    rng = torch.Generator().manual_seed(202)
    n_tr, n_te = 48, 32
    tw_tr = (torch.rand(n_tr, generator=rng, dtype=torch.float64) * 5.0 - 2.5) * math.pi
    tw_te = (torch.rand(n_te, generator=rng, dtype=torch.float64) * 5.0 - 2.5) * math.pi
    b_tr = [_make_twisted_bundle(3, 20, float(tw_tr[i].item()), rng) for i in range(n_tr)]
    b_te = [_make_twisted_bundle(3, 20, float(tw_te[i].item()), rng) for i in range(n_te)]
    y_tr = tw_tr / math.pi
    y_te = tw_te / math.pi

    braids_tr = compile_braid_batch([encode_bundle_pool_braids(b, dirs) for b in b_tr], num_strands=3)
    braids_te = compile_braid_batch([encode_bundle_pool_braids(b, dirs) for b in b_te], num_strands=3)
    o3_tr = torch.stack([_bundle_local_features(b, False) for b in b_tr])
    o3_te = torch.stack([_bundle_local_features(b, False) for b in b_te])
    se3_tr = torch.stack([_bundle_local_features(b, True) for b in b_tr])
    se3_te = torch.stack([_bundle_local_features(b, True) for b in b_te])

    results = {}
    for name, maker, xtr, xte in [
        ("Kauffman q=unit_circle", lambda: KauffmanBraidReadout(1, 3, "unit_circle", q_init_gamma=0.6), braids_tr, braids_te),
        ("Kauffman q=complex", lambda: KauffmanBraidReadout(1, 3, "complex", q_init_r=1.1, q_init_gamma=0.6), braids_tr, braids_te),
        ("Kauffman q=fixed_pi3", lambda: KauffmanBraidReadout(1, 3, "fixed_pi3"), braids_tr, braids_te),
        ("Kauffman q=fixed_1", lambda: KauffmanBraidReadout(1, 3, "fixed_1"), braids_tr, braids_te),
        ("Local O(3) GNN", lambda: LocalGeoMLP(8, 1), o3_tr, o3_te),
        ("Local SE(3) GNN", lambda: LocalGeoMLP(8, 1), se3_tr, se3_te),
    ]:
        r2s = []
        for seed in (0, 1, 2):
            torch.manual_seed(seed)
            r2s.append(_train_eval_reg(maker(), xtr, y_tr, xte, y_te))
        mean_r2 = sum(r2s) / len(r2s)
        std_r2 = math.sqrt(sum((r - mean_r2) ** 2 for r in r2s) / len(r2s))
        print(f"  {name:<24} | Test R^2: {mean_r2:6.3f} +/- {std_r2:5.3f}", flush=True)
        results[name] = {"mean_r2": mean_r2, "std_r2": std_r2}
    return results


def run_task_c_knot_unknot(dirs: torch.Tensor) -> dict:
    print("\n=== Task (c): Knot (3_1 / 3_1*) vs. Twisted Unknot Separation (3 seeds) ===")
    rng = torch.Generator().manual_seed(303)
    n_tr, n_te = 48, 32
    def _sample(i):
        if i % 2 == 0:
            hand = 1 if (i // 2) % 2 == 0 else -1
            return _make_trefoil(40, hand, rng), 1
        return _make_twisted_unknot(40, rng), 0

    pairs_tr = [_sample(i) for i in range(n_tr)]
    pairs_te = [_sample(i) for i in range(n_te)]
    c_tr = [p[0] for p in pairs_tr]
    y_tr = torch.tensor([p[1] for p in pairs_tr], dtype=torch.long)
    c_te = [p[0] for p in pairs_te]
    y_te = torch.tensor([p[1] for p in pairs_te], dtype=torch.long)

    braids_tr = encode_curves_2strand_writhe_batch(torch.stack(c_tr, dim=0), dirs, closed=True)
    braids_te = encode_curves_2strand_writhe_batch(torch.stack(c_te, dim=0), dirs, closed=True)
    o3_tr = torch.stack([_curve_local_features(c, True, False) for c in c_tr])
    o3_te = torch.stack([_curve_local_features(c, True, False) for c in c_te])
    se3_tr = torch.stack([_curve_local_features(c, True, True) for c in c_tr])
    se3_te = torch.stack([_curve_local_features(c, True, True) for c in c_te])

    results = {}
    for name, maker, xtr, xte in [
        ("Kauffman q=unit_circle", lambda: KauffmanBraidReadout(2, 2, "unit_circle", q_init_gamma=0.6), braids_tr, braids_te),
        ("Kauffman q=complex", lambda: KauffmanBraidReadout(2, 2, "complex", q_init_r=1.1, q_init_gamma=0.6), braids_tr, braids_te),
        ("Kauffman q=fixed_pi3", lambda: KauffmanBraidReadout(2, 2, "fixed_pi3"), braids_tr, braids_te),
        ("Kauffman q=fixed_1", lambda: KauffmanBraidReadout(2, 2, "fixed_1"), braids_tr, braids_te),
        ("Local O(3) GNN", lambda: LocalGeoMLP(8, 2), o3_tr, o3_te),
        ("Local SE(3) GNN", lambda: LocalGeoMLP(8, 2), se3_tr, se3_te),
    ]:
        accs = []
        for seed in (0, 1, 2):
            torch.manual_seed(seed)
            acc, _ = _train_eval_cls(maker(), xtr, y_tr, xte, y_te)
            accs.append(acc)
        mean_acc = sum(accs) / len(accs)
        std_acc = math.sqrt(sum((a - mean_acc) ** 2 for a in accs) / len(accs))
        print(f"  {name:<24} | Test Acc: {mean_acc*100:5.1f}% +/- {std_acc*100:4.1f}%", flush=True)
        results[name] = {"mean_acc": mean_acc, "std_acc": std_acc}
    return results


def main() -> None:
    dirs = fibonacci_sphere(16)
    out = {
        "num_projections": 16,
        "mirror_error": run_mirror_check(),
        "task_a_trefoil": run_task_a_trefoil(dirs),
        "task_b_bundle_twist": run_task_b_bundle_twist(dirs),
        "task_c_knot_unknot": run_task_c_knot_unknot(dirs),
    }
    out_path = Path(__file__).with_suffix(".results.json")
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved measured results to {out_path}")


if __name__ == "__main__":
    main()
