"""Generate 3 publication-grade vector SVG figures directly from real repo benchmarks/data.

Figures emitted into `paper/figures/`:
  1. fig1_gamma_nyquist_phase_unwrap.svg  — Task (b) R^2 vs fixed gamma + learned q trajectory
  2. fig2_hardened_unknot_u31.svg         — u(3_1)=1 crossing-switched unknot vs trefoil + bars
  3. fig3_cryoem_twist_scatter.svg        — 74-PDB / 136-stack OOF predicted vs true twist scatter
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from benchmarks.bench_phase2_chiral_knots import _make_twisted_bundle
from benchmarks.bench_phase2_hardened_unknot import resample_uniform_arclength
from benchmarks.bench_phase3_fibrils import (
    _load_real_fibril_dataset,
    _make_pdb_grouped_folds,
    _train_eval_fold_reg,
)
from planar_eq.topology import (
    KauffmanBraidReadout,
    encode_bundle_pool_braids,
    fibonacci_sphere,
)

FIG_DIR = ROOT / "paper" / "figures"

FONT = "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif"


def _svg_header(w: int, h: int) -> List[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" style="background:#ffffff;font-family:{FONT}">',
        '<defs>',
        '  <style>',
        '    .title { font-size: 14px; font-weight: 700; fill: #0f172a; }',
        '    .subtitle { font-size: 11px; fill: #475569; }',
        '    .axis-label { font-size: 11.5px; font-weight: 600; fill: #1e293b; }',
        '    .tick { font-size: 9.5px; fill: #475569; }',
        '    .annot { font-size: 9.5px; fill: #0f172a; }',
        '    .legend { font-size: 10px; fill: #1e293b; }',
        '  </style>',
        '</defs>',
    ]


def _make_fig1() -> None:
    print("Generating Figure 1: Task (b) gamma phase-unwrapping sweep...", flush=True)
    dirs = fibonacci_sphere(16)
    rng = torch.Generator().manual_seed(202)
    n_tr, n_te = 48, 32
    tw_tr = (torch.rand(n_tr, generator=rng, dtype=torch.float64) * 5.0 - 2.5) * math.pi
    tw_te = (torch.rand(n_te, generator=rng, dtype=torch.float64) * 5.0 - 2.5) * math.pi
    b_tr = [_make_twisted_bundle(3, 20, float(tw_tr[i].item()), rng) for i in range(n_tr)]
    b_te = [_make_twisted_bundle(3, 20, float(tw_te[i].item()), rng) for i in range(n_te)]
    y_tr = tw_tr / math.pi
    y_te = tw_te / math.pi
    br_tr = [encode_bundle_pool_braids(b, dirs) for b in b_tr]
    br_te = [encode_bundle_pool_braids(b, dirs) for b in b_te]

    gammas = [0.10, 0.18, 0.25, 0.30, 0.35, 0.383, 0.42, 0.48, 0.524, 0.60, 0.70, 0.785, 0.90, 1.047, 1.20, 1.38, 1.571]
    r2s: List[float] = []
    for g_val in gammas:
        torch.manual_seed(0)
        m = KauffmanBraidReadout(1, 3, "unit_circle", q_init_gamma=g_val)
        m.gamma.requires_grad_(False)
        with torch.no_grad():
            ftr = m.forward_features(br_tr)
            fte = m.forward_features(br_te)
        opt = torch.optim.Adam(m.head.parameters(), lr=0.04)
        for _ in range(180):
            opt.zero_grad()
            F.mse_loss(m.head(ftr).squeeze(-1), y_tr).backward()
            opt.step()
        with torch.no_grad():
            pred = m.head(fte).squeeze(-1)
            ss_res = ((pred - y_te) ** 2).sum().item()
            ss_tot = ((y_te - y_te.mean()) ** 2).sum().item()
            r2s.append(max(-0.2, min(1.0, 1.0 - ss_res / max(ss_tot, 1e-12))))

    # Also measure learned trajectory for seed 0
    torch.manual_seed(0)
    m_learn = KauffmanBraidReadout(1, 3, "unit_circle", q_init_gamma=0.60)
    opt = torch.optim.Adam(m_learn.parameters(), lr=0.04)
    traj: List[Tuple[float, float]] = []
    for ep in range(181):
        if ep in (0, 20, 45, 80, 120, 180):
            with torch.no_grad():
                pred = m_learn(br_te).squeeze(-1)
                ss_res = ((pred - y_te) ** 2).sum().item()
                ss_tot = ((y_te - y_te.mean()) ** 2).sum().item()
                traj.append((float(m_learn.gamma.item()), max(-0.2, min(1.0, 1.0 - ss_res / max(ss_tot, 1e-12)))))
        if ep < 180:
            opt.zero_grad()
            F.mse_loss(m_learn(br_tr).squeeze(-1), y_tr).backward()
            opt.step()
    print(f"  Learned trajectory endpoints: {traj[0]} -> {traj[-1]}", flush=True)

    # SVG layout
    W, H = 760, 400
    ml, mr, mt, mb = 68, 28, 56, 56
    pw, ph = W - ml - mr, H - mt - mb
    x_min, x_max = 0.05, 1.62
    y_min, y_max = -0.15, 1.06

    def sx(x: float) -> float:
        return ml + (x - x_min) / (x_max - x_min) * pw

    def sy(y: float) -> float:
        return mt + (y_max - y) / (y_max - y_min) * ph

    lines = _svg_header(W, H)
    lines.append('<text x="68" y="26" class="title">Topological Nyquist Tuning on 3-Strand Bundle Twist (Phase 2 Task b)</text>')
    lines.append('<text x="68" y="42" class="subtitle">Fixed γ aliases across [−2.5π, +2.5π]; seed-0 trajectory plotted below (3-seed mean: γ → 0.383, R² = 0.986, 5 feats) vs. 3× frozen grid (R² = 0.798, 13 feats)</text>')

    # Grid & axes
    for yt in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
        yy = sy(yt)
        lines.append(f'<line x1="{ml}" y1="{yy:.1f}" x2="{ml+pw}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        lines.append(f'<text x="{ml-8}" y="{yy+3.5:.1f}" text-anchor="end" class="tick">{yt:.1f}</text>')
    for xt, lab in [(0.1, "0.1"), (0.3, "0.3"), (0.5236, "π/6"), (0.7854, "π/4"), (1.0472, "π/3"), (1.3, "1.3"), (1.5708, "π/2")]:
        xx = sx(xt)
        lines.append(f'<line x1="{xx:.1f}" y1="{mt}" x2="{xx:.1f}" y2="{mt+ph}" stroke="#f1f5f9" stroke-width="1"/>')
        lines.append(f'<text x="{xx:.1f}" y="{mt+ph+16}" text-anchor="middle" class="tick">{lab}</text>')

    # Shaded injective Nyquist band [0.28, 0.46]
    lines.append(f'<rect x="{sx(0.28):.1f}" y="{mt}" width="{sx(0.46)-sx(0.28):.1f}" height="{ph}" fill="#dbeafe" opacity="0.45"/>')
    lines.append(f'<text x="{sx(0.37):.1f}" y="{mt+14}" text-anchor="middle" font-size="9" font-weight="600" fill="#1d4ed8">Injective Nyquist band</text>')

    # Horizontal baseline: 3x frozen multi-q ensemble (0.798)
    y_mq = sy(0.798)
    lines.append(f'<line x1="{ml}" y1="{y_mq:.1f}" x2="{ml+pw}" y2="{y_mq:.1f}" stroke="#f59e0b" stroke-width="1.6" stroke-dasharray="6,4"/>')
    lines.append(f'<text x="{ml+pw-6}" y="{y_mq-6:.1f}" text-anchor="end" font-size="9.5" font-weight="600" fill="#b45309">3× frozen grid (π/6, π/3, π/2; 13 feats): R² = 0.798</text>')

    # Axes frame
    lines.append(f'<rect x="{ml}" y="{mt}" width="{pw}" height="{ph}" fill="none" stroke="#94a3b8" stroke-width="1"/>')

    # Fixed gamma sweep curve
    pts = " ".join(f"{sx(g):.1f},{sy(r):.1f}" for g, r in zip(gammas, r2s))
    lines.append(f'<polyline fill="none" stroke="#0f172a" stroke-width="2.2" points="{pts}"/>')
    for g, r in zip(gammas, r2s):
        col = "#dc2626" if abs(g - 1.047) < 0.01 else "#0f172a"
        rad = 4.6 if abs(g - 1.047) < 0.01 else 3.2
        lines.append(f'<circle cx="{sx(g):.1f}" cy="{sy(r):.1f}" r="{rad}" fill="{col}" stroke="#ffffff" stroke-width="1"/>')

    # Highlight frozen pi/3
    idx_pi3 = min(range(len(gammas)), key=lambda i: abs(gammas[i] - 1.047))
    lines.append(f'<text x="{sx(gammas[idx_pi3])+8:.1f}" y="{sy(r2s[idx_pi3])+14:.1f}" font-size="9.5" font-weight="600" fill="#b91c1c">q = e^(iπ/3) aliases (0.042 mean)</text>')

    # Learned gradient-descent trajectory
    t_pts = " ".join(f"{sx(g):.1f},{sy(r):.1f}" for g, r in traj)
    lines.append(f'<polyline fill="none" stroke="#2563eb" stroke-width="2.6" points="{t_pts}"/>')
    lines.append(f'<circle cx="{sx(traj[0][0]):.1f}" cy="{sy(traj[0][1]):.1f}" r="5" fill="#ffffff" stroke="#2563eb" stroke-width="2"/>')
    lines.append(f'<text x="{sx(traj[0][0])+8:.1f}" y="{sy(traj[0][1])+4:.1f}" font-size="9.5" font-weight="600" fill="#1d4ed8">init γ=0.600</text>')
    lines.append(f'<circle cx="{sx(traj[-1][0]):.1f}" cy="{sy(traj[-1][1]):.1f}" r="6" fill="#2563eb" stroke="#ffffff" stroke-width="1.5"/>')
    lines.append(f'<text x="{sx(traj[-1][0])+9:.1f}" y="{sy(traj[-1][1])+4:.1f}" font-size="9.5" font-weight="700" fill="#1d4ed8">learned γ={traj[-1][0]:.3f} (R²={traj[-1][1]:.3f})</text>')

    # Axis labels
    lines.append(f'<text x="{ml+pw/2:.1f}" y="{H-14}" text-anchor="middle" class="axis-label">Deformation Angle γ (q = e^(iγ), radians)</text>')
    lines.append(f'<text x="19" y="{mt+ph/2:.1f}" text-anchor="middle" transform="rotate(-90 19 {mt+ph/2:.1f})" class="axis-label">Test R² (Normalized Bundle Twist)</text>')
    lines.append('</svg>')
    (FIG_DIR / "fig1_gamma_nyquist_phase_unwrap.svg").write_text("\n".join(lines), encoding="utf-8")


def _make_fig2() -> None:
    print("Generating Figure 2: u(3_1)=1 crossing-switched unknot + Task (c-hard) bars...", flush=True)
    p2h = json.loads((ROOT / "benchmarks" / "bench_phase2_hardened_unknot.results.json").read_text(encoding="utf-8"))

    t = torch.linspace(0.0, 2.0 * math.pi, 241, dtype=torch.float64)[:-1]

    def bumped(tc: float) -> Tuple[torch.Tensor, torch.Tensor]:
        x = torch.sin(t) + 2.0 * torch.sin(2.0 * t)
        y = torch.cos(t) - 2.0 * torch.cos(2.0 * t)
        z = -torch.sin(3.0 * t)
        dt = torch.remainder(t - tc + math.pi, 2.0 * math.pi) - math.pi
        w = torch.exp(-0.5 * (dt / 0.35) ** 2)
        z = z * (1.0 - 3.0 * w)
        return resample_uniform_arclength(torch.stack([x, y, z], dim=-1), 160), w

    # Left panel: Trefoil (bump at midpoint tc=3.142), Middle panel: Unknot (bump at crossing tc=1.822)
    pts_k, _ = bumped(3.142)
    pts_u, _ = bumped(1.822)

    W, H = 900, 380
    lines = _svg_header(W, H)
    lines.append('<text x="24" y="26" class="title">Reidemeister-Hardened Knot vs. Unknot (Phase 2 Task c-hard, u(3₁) = 1)</text>')
    lines.append('<text x="24" y="42" class="subtitle">Identical Gaussian z-bump at a crossing-free midpoint (3₁) vs. one crossing (0₁): matched L (0.21%), κ (2.1%), and crossings (2.2%); include_writhe_feature=False</text>')

    def draw_knot_panel(pts: torch.Tensor, cx: float, cy: float, scale: float, title: str, badge: str, badge_col: str, bump_tc: float):
        lines.append(f'<rect x="{cx-125:.1f}" y="62" width="250" height="275" rx="8" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1"/>')
        lines.append(f'<text x="{cx:.1f}" y="82" text-anchor="middle" font-size="11.5" font-weight="700" fill="#0f172a">{title}</text>')
        lines.append(f'<rect x="{cx-78:.1f}" y="90" width="156" height="19" rx="9" fill="{badge_col}" opacity="0.14"/>')
        lines.append(f'<text x="{cx:.1f}" y="103" text-anchor="middle" font-size="9.5" font-weight="600" fill="{badge_col}">{badge}</text>')
        # Draw curve segments colored by z-depth, highlighting the Gaussian bump arc
        n = pts.shape[0]
        zmin, zmax = float(pts[:, 2].min()), float(pts[:, 2].max())
        for i in range(n):
            j = (i + 1) % n
            x1, y1, z1 = cx + float(pts[i, 0]) * scale, cy - float(pts[i, 1]) * scale, float(pts[i, 2])
            x2, y2 = cx + float(pts[j, 0]) * scale, cy - float(pts[j, 1]) * scale
            t_i = 2.0 * math.pi * i / n
            dt = ((t_i - bump_tc + math.pi) % (2.0 * math.pi)) - math.pi
            in_bump = abs(dt) < 0.55
            zn = (z1 - zmin) / max(zmax - zmin, 1e-6)
            if in_bump:
                col = "#dc2626" if badge_col == "#dc2626" else "#2563eb"
                sw = 3.4
            else:
                gray = int(170 - 125 * zn)
                col = f"rgb({gray},{gray+8},{gray+22})"
                sw = 2.2
            lines.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{col}" stroke-width="{sw}" stroke-linecap="round"/>')
        # Small crossing-location marker on bump center
        lines.append(f'<text x="{cx:.1f}" y="324" text-anchor="middle" font-size="9" fill="#475569">L = 2π exact | bump σ = 0.35 rad (colored)</text>')

    draw_knot_panel(pts_k, 148, 212, 82.0, "Trefoil 3₁ (crossing-free bump)", "Signs: [−1, −1, −1] (sum −3)", "#2563eb", 3.142)
    draw_knot_panel(pts_u, 416, 212, 82.0, "Unknot 0₁ (crossing-switched bump)", "Signs: [−1, +1, −1] (sum −1)", "#dc2626", 1.822)

    # Right panel: Task (c-hard) accuracy bar chart
    bx, by, bw, bh = 562, 62, 314, 275
    lines.append(f'<rect x="{bx}" y="{by}" width="{bw}" height="{bh}" rx="8" fill="#ffffff" stroke="#cbd5e1" stroke-width="1"/>')
    lines.append(f'<text x="{bx+bw/2:.1f}" y="{by+20}" text-anchor="middle" font-size="11.5" font-weight="700" fill="#0f172a">Test Accuracy (3 seeds, zero writhe)</text>')
    rows = [
        ("Local O(3) (z)", p2h["results"]["Local O(3) (z-scored)"]["mean_acc"], "#94a3b8"),
        ("Local SE(3) (z)", p2h["results"]["Local SE(3) (z-scored)"]["mean_acc"], "#64748b"),
        ("Kauffman q=1", p2h["results"]["Kauffman q=fixed_1"]["mean_acc"], "#cbd5e1"),
        ("Kauffman q=e^(iπ/3)", p2h["results"]["Kauffman q=fixed_pi3"]["mean_acc"], "#f59e0b"),
        ("3× frozen (13f)", p2h["results"]["Multi-q frozen (3x)"]["mean_acc"], "#0ea5e9"),
        ("Learned complex (5f)", p2h["results"]["Kauffman q=complex"]["mean_acc"], "#1d4ed8"),
        ("Learned unit_circ (5f)", p2h["results"]["Kauffman q=unit_circle"]["mean_acc"], "#2563eb"),
    ]
    bar_left, bar_max_w = bx + 128, 144
    # 50% chance line
    x50 = bar_left + 0.5 * bar_max_w
    lines.append(f'<line x1="{x50:.1f}" y1="{by+32}" x2="{x50:.1f}" y2="{by+248}" stroke="#ef4444" stroke-width="1" stroke-dasharray="3,3"/>')
    lines.append(f'<text x="{x50:.1f}" y="{by+262}" text-anchor="middle" font-size="8.5" fill="#dc2626">50% chance</text>')
    for i, (lab, acc, col) in enumerate(rows):
        yy = by + 40 + i * 30
        lines.append(f'<text x="{bar_left-6}" y="{yy+13}" text-anchor="end" font-size="9.2" font-weight="600" fill="#1e293b">{lab}</text>')
        lines.append(f'<rect x="{bar_left}" y="{yy}" width="{acc*bar_max_w:.1f}" height="18" rx="3" fill="{col}"/>')
        lines.append(f'<text x="{bar_left+acc*bar_max_w+4:.1f}" y="{yy+13}" font-size="9.2" font-weight="700" fill="#0f172a">{acc*100:.1f}%</text>')

    lines.append(f'<text x="{W/2:.1f}" y="{H-12}" text-anchor="middle" class="subtitle">Post-noise test diagnostics: L = 6.581 vs 6.596 (0.21%) · κ = 0.643 vs 0.657 (2.1%) · crossings = 5.29 vs 5.41 (2.2%) · learned γ = 0.549 (unit_circle)</text>')
    lines.append('</svg>')
    (FIG_DIR / "fig2_hardened_unknot_u31.svg").write_text("\n".join(lines), encoding="utf-8")


def _make_fig3() -> None:
    print("Generating Figure 3: 74-PDB / 136-stack cryo-EM predicted vs true twist scatter...", flush=True)
    pdb_dir = ROOT / "benchmarks" / "data" / "pdbs"
    samples, _, se3_ext, braids_all = _load_real_fibril_dataset(pdb_dir, expanded=True, num_layers=120, num_dirs=16)
    y_twist = torch.tensor([s.twist_deg for s in samples], dtype=torch.float64)
    folds = _make_pdb_grouped_folds(samples, n_folds=5)

    def collect_oof(mode: str, qm: str) -> Tuple[List[float], float, float]:
        oof = [0.0] * len(samples)
        errs: List[float] = []
        for f_idx, (tr, te) in enumerate(folds):
            preds, abs_e, _ = _train_eval_fold_reg(
                mode, qm,
                se3_ext[tr], [braids_all[i] for i in tr], y_twist[tr],
                se3_ext[te], [braids_all[i] for i in te], y_twist[te],
                seed=f_idx,
            )
            for idx, pr in zip(te, preds):
                oof[idx] = pr
            errs.extend(abs_e)
        pt = torch.tensor(oof, dtype=torch.float64)
        ss_res = ((pt - y_twist) ** 2).sum().item()
        ss_tot = ((y_twist - y_twist.mean()) ** 2).sum().item()
        return oof, sum(errs) / len(errs), 1.0 - ss_res / max(ss_tot, 1e-12)

    oof_se3, mae_se3, r2_se3 = collect_oof("se3_only", "fixed_1")
    oof_hyb, mae_hyb, r2_hyb = collect_oof("hybrid", "unit_circle")

    fam_colors = {
        "alpha_syn": "#2563eb",
        "tau": "#7c3aed",
        "abeta": "#059669",
        "tdp43": "#ea580c",
        "iapp": "#64748b",
    }
    fam_labels = {
        "alpha_syn": "α-synuclein (22/40)",
        "tau": "Tau (18/29)",
        "abeta": "Aβ (14/26)",
        "tdp43": "TDP-43 (8/12)",
        "iapp": "IAPP / amylin (12/29)",
    }

    W, H = 880, 420
    lines = _svg_header(W, H)
    lines.append('<text x="28" y="26" class="title">Real Public RCSB Cryo-EM Amyloid Fibril Atlas (74 PDBs, 136 Stacks, 5-Fold PDB-Grouped CV)</text>')
    lines.append('<text x="28" y="42" class="subtitle">Both models receive the exact same extended (3, 20, 3) bundle coordinates (zero target leakage); Wilcoxon p = 1.52×10⁻⁸ across 74 independent PDB clusters</text>')

    lo, hi = -4.5, 2.5

    def draw_scatter(ox: float, oy: float, size: float, title: str, oof: List[float], mae: float, r2: float, note: str):
        def sx(v: float) -> float:
            return ox + (v - lo) / (hi - lo) * size

        def sy(v: float) -> float:
            return oy + (hi - v) / (hi - lo) * size

        # Background + grid
        lines.append(f'<rect x="{ox}" y="{oy}" width="{size}" height="{size}" fill="#ffffff" stroke="#94a3b8" stroke-width="1"/>')
        for tk in (-4, -3, -2, -1, 0, 1, 2):
            xx, yy = sx(tk), sy(tk)
            lines.append(f'<line x1="{xx:.1f}" y1="{oy}" x2="{xx:.1f}" y2="{oy+size}" stroke="#f1f5f9" stroke-width="1"/>')
            lines.append(f'<line x1="{ox}" y1="{yy:.1f}" x2="{ox+size}" y2="{yy:.1f}" stroke="#f1f5f9" stroke-width="1"/>')
            lines.append(f'<text x="{xx:.1f}" y="{oy+size+14}" text-anchor="middle" class="tick">{tk:+d}°</text>')
            lines.append(f'<text x="{ox-6}" y="{yy+3.5:.1f}" text-anchor="end" class="tick">{tk:+d}°</text>')
        # Zero chirality crosshairs
        lines.append(f'<line x1="{sx(0):.1f}" y1="{oy}" x2="{sx(0):.1f}" y2="{oy+size}" stroke="#cbd5e1" stroke-width="1" stroke-dasharray="3,3"/>')
        lines.append(f'<line x1="{ox}" y1="{sy(0):.1f}" x2="{ox+size}" y2="{sy(0):.1f}" stroke="#cbd5e1" stroke-width="1" stroke-dasharray="3,3"/>')
        # Diagonal y = x
        lines.append(f'<line x1="{sx(lo):.1f}" y1="{sy(lo):.1f}" x2="{sx(hi):.1f}" y2="{sy(hi):.1f}" stroke="#0f172a" stroke-width="1.4" stroke-dasharray="5,4"/>')

        # Points (LH circles first, then RH diamonds on top)
        for s, pr in zip(samples, oof):
            if s.twist_deg > 0:
                continue
            pr_c = max(lo, min(hi, pr))
            col = fam_colors[s.family]
            lines.append(f'<circle cx="{sx(s.twist_deg):.1f}" cy="{sy(pr_c):.1f}" r="3.6" fill="{col}" fill-opacity="0.78" stroke="#ffffff" stroke-width="0.6"/>')
        for s, pr in zip(samples, oof):
            if s.twist_deg <= 0:
                continue
            pr_c = max(lo, min(hi, pr))
            col = fam_colors[s.family]
            cx, cy = sx(s.twist_deg), sy(pr_c)
            d = 5.2
            lines.append(f'<polygon points="{cx:.1f},{cy-d:.1f} {cx+d:.1f},{cy:.1f} {cx:.1f},{cy+d:.1f} {cx-d:.1f},{cy:.1f}" fill="{col}" stroke="#0f172a" stroke-width="1.2"/>')

        lines.append(f'<text x="{ox+size/2:.1f}" y="{oy-10}" text-anchor="middle" font-size="11.5" font-weight="700" fill="#0f172a">{title}</text>')
        lines.append(f'<rect x="{ox+8}" y="{oy+8}" width="144" height="38" rx="5" fill="#f8fafc" stroke="#cbd5e1" stroke-width="0.8"/>')
        lines.append(f'<text x="{ox+15}" y="{oy+23}" font-size="10" font-weight="700" fill="#0f172a">MAE = {mae:.3f}°/layer</text>')
        lines.append(f'<text x="{ox+15}" y="{oy+38}" font-size="10" font-weight="700" fill="#1d4ed8">OOF R² = {r2:.3f}</text>')
        lines.append(f'<text x="{ox+size/2:.1f}" y="{oy+size+31}" text-anchor="middle" class="axis-label">Measured Cryo-EM Twist (deg/layer)</text>')
        if note:
            lines.append(f'<text x="{sx(1.5):.1f}" y="{sy(2.15):.1f}" text-anchor="middle" font-size="8.6" font-weight="600" fill="#0f172a">{note}</text>')

    draw_scatter(58, 76, 286, "SE(3) only (ext bundle)", oof_se3, mae_se3, r2_se3, "")
    draw_scatter(398, 76, 286, "Hybrid(ext) + q=unit_circle (γ=0.445)", oof_hyb, mae_hyb, r2_hyb, "8 RH stacks")
    lines.append(f'<text x="16" y="219" text-anchor="middle" transform="rotate(-90 16 219)" class="axis-label">OOF Predicted Twist (deg/layer)</text>')

    # Legend column on the right
    lx, ly = 708, 92
    lines.append(f'<rect x="{lx-10}" y="{ly-18}" width="160" height="196" rx="6" fill="#f8fafc" stroke="#cbd5e1" stroke-width="0.8"/>')
    lines.append(f'<text x="{lx}" y="{ly}" font-size="10.5" font-weight="700" fill="#0f172a">Amyloid Family (PDB/stacks)</text>')
    for i, f in enumerate(("alpha_syn", "tau", "abeta", "tdp43", "iapp")):
        yy = ly + 22 + i * 22
        lines.append(f'<circle cx="{lx+6}" cy="{yy-3}" r="4.2" fill="{fam_colors[f]}"/>')
        lines.append(f'<text x="{lx+16}" y="{yy}" class="legend">{fam_labels[f]}</text>')
    yy = ly + 140
    lines.append(f'<line x1="{lx}" y1="{yy-10}" x2="{lx+140}" y2="{yy-10}" stroke="#cbd5e1" stroke-width="0.8"/>')
    lines.append(f'<polygon points="{lx+6},{yy-1} {lx+11},{yy+4} {lx+6},{yy+9} {lx+1},{yy+4}" fill="#059669" stroke="#0f172a" stroke-width="1.1"/>')
    lines.append(f'<text x="{lx+16}" y="{yy+8}" class="legend">Right-handed (8 stacks)</text>')
    lines.append(f'<text x="{lx+16}" y="{yy+22}" font-size="8.3" fill="#475569">6SHS, 8EZD, 7PY2,</text>')
    lines.append(f'<text x="{lx+16}" y="{yy+32}" font-size="8.3" fill="#475569">8CG3, 8CGG, 8CGH</text>')

    lines.append('</svg>')
    (FIG_DIR / "fig3_cryoem_twist_scatter.svg").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    _make_fig1()
    _make_fig2()
    _make_fig3()
    print(f"\nGenerated 3 vector SVG figures in {FIG_DIR}", flush=True)


if __name__ == "__main__":
    main()
