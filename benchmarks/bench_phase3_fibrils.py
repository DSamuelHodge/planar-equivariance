"""Phase 3 Task A — Expanded Public RCSB Cryo-EM Amyloid Fibril Benchmark.

Uses 74 extracted public RCSB cryo-EM amyloid fibril PDBs (136 protofilament stacks,
twist range [-4.15, +2.00] deg/layer, including 8 real right-handed stacks across
6SHS, 8EZD, 7PY2, 8CG3, 8CGG, 8CGH) spanning 5 disease-relevant families:
  - alpha-synuclein (22 PDBs / 40 stacks)
  - tau             (18 PDBs / 29 stacks)
  - Abeta           (14 PDBs / 26 stacks)
  - TDP-43          ( 8 PDBs / 12 stacks)
  - IAPP / amylin   (12 PDBs / 29 stacks)

Apples-to-apples design (zero target leakage):
  - `extend_helical_bundle` propagates each stack purely from its deposited cryo-EM
    layer-to-layer rigid transform (no external twist label).
  - `SE(3) only (ext bundle)` receives the EXACT SAME extended `(3, 20, 3)` bundle
    coordinates as `KauffmanBraidReadout` (via `extract_se3_bundle_features`), while
    `SE(3) only (raw stack)` is also reported for raw-vs-extended transparency.
  - Strict PDB-grouped 5-fold CV (zero chains from the same PDB across train/test).
  - Reports PDB-clustered paired bootstrap 95% CIs, paired t-tests, and Wilcoxon
    signed-rank p-values.

Usage:
  python benchmarks/bench_phase3_fibrils.py            # expanded 5-family cohort (74 PDBs)
  python benchmarks/bench_phase3_fibrils.py --pilot    # original 3-family pilot (19 PDBs)
"""

from __future__ import annotations

import json
import math
import random
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.fetch_phase3_pdbs import CURATED_FIBRIL_PDBS, EXPANDED_FIBRIL_PDBS, fetch_all
from planar_eq.domains.bio.fibrils import (
    HybridSE3KauffmanNet,
    ProtofilamentSample,
    extend_helical_bundle,
    extract_protofilament_stacks,
    extract_se3_bundle_features,
    extract_se3_protofilament_features,
    parse_pdb_ca_chains,
)
from planar_eq.topology.kauffman import compile_braid_batch, encode_bundle_pool_braids, fibonacci_sphere

ALL_FAMILIES = ["alpha_syn", "tau", "abeta", "tdp43", "iapp"]
PILOT_FAMILIES = ["alpha_syn", "tau", "abeta"]


def _zscore(x_tr: torch.Tensor, x_te: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    mu = x_tr.mean(dim=0, keepdim=True)
    sd = x_tr.std(dim=0, keepdim=True).clamp(min=1e-8)
    return (x_tr - mu) / sd, (x_te - mu) / sd


def _student_t_two_sided_p(t_stat: float, df: int) -> float:
    """Two-sided Student-t p-value via Simpson integration of the exact density (no SciPy)."""
    if df <= 0 or not math.isfinite(t_stat):
        return float("nan")
    t_abs = abs(t_stat)
    c = math.exp(math.lgamma(0.5 * (df + 1)) - math.lgamma(0.5 * df)) / math.sqrt(df * math.pi)
    # Integrate f(x) from 0 to t_abs, then p = 1 - 2 * int_0^{t_abs} f(x) dx
    n = 400
    h = t_abs / n if t_abs > 0 else 0.0
    if h == 0.0:
        return 1.0

    def pdf(x: float) -> float:
        return c * ((1.0 + (x * x) / df) ** (-0.5 * (df + 1)))

    s = pdf(0.0) + pdf(t_abs)
    for k in range(1, n):
        s += (4.0 if k % 2 == 1 else 2.0) * pdf(k * h)
    area = (h / 3.0) * s
    return max(0.0, min(1.0, 1.0 - 2.0 * area))


def _paired_stats(
    vals_a: List[float],
    vals_b: List[float],
    groups: List[str],
    seed: int = 42,
    n_boot: int = 10000,
) -> dict:
    """Compute paired (a - b) mean, PDB-clustered bootstrap 95% CI, paired t, and Wilcoxon p."""
    diffs = [a - b for a, b in zip(vals_a, vals_b)]
    n = len(diffs)
    # Cluster diffs by PDB ID so stacks from the same PDB are never treated as independent
    by_pdb: Dict[str, List[float]] = {}
    for g, d in zip(groups, diffs):
        by_pdb.setdefault(g, []).append(d)
    pdb_means = [sum(v) / len(v) for v in by_pdb.values()]
    m_pdb = len(pdb_means)
    mean_d = sum(diffs) / n
    mean_pdb = sum(pdb_means) / m_pdb
    sd_pdb = math.sqrt(sum((x - mean_pdb) ** 2 for x in pdb_means) / max(m_pdb - 1, 1))
    t_stat = mean_pdb / (sd_pdb / math.sqrt(m_pdb)) if sd_pdb > 1e-12 else 0.0
    p_t = _student_t_two_sided_p(t_stat, m_pdb - 1)

    # Normal-approximation Wilcoxon signed-rank on PDB-level paired differences
    nz = [(abs(x), 1 if x > 0 else -1) for x in pdb_means if abs(x) > 1e-12]
    if len(nz) >= 5:
        nz.sort(key=lambda pair: pair[0])
        # Average ranks for ties
        w_pos = 0.0
        i = 0
        while i < len(nz):
            j = i + 1
            while j < len(nz) and nz[j][0] == nz[i][0]:
                j += 1
            avg_rank = 0.5 * (i + 1 + j)
            for k in range(i, j):
                if nz[k][1] > 0:
                    w_pos += avg_rank
            i = j
        nr = len(nz)
        mu_w = 0.25 * nr * (nr + 1)
        sd_w = math.sqrt(nr * (nr + 1) * (2 * nr + 1) / 24.0)
        z = (w_pos - mu_w) / max(sd_w, 1e-12)
        p_w = math.erfc(abs(z) / math.sqrt(2.0))
    else:
        p_w = float("nan")

    rng = random.Random(seed)
    pdb_keys = list(by_pdb.keys())
    boots = []
    for _ in range(n_boot):
        sample_keys = [pdb_keys[rng.randrange(m_pdb)] for _ in range(m_pdb)]
        total = 0.0
        cnt = 0
        for pk in sample_keys:
            vals = by_pdb[pk]
            total += sum(vals)
            cnt += len(vals)
        boots.append(total / max(cnt, 1))
    boots.sort()
    ci_lo = boots[int(0.025 * n_boot)]
    ci_hi = boots[int(0.975 * n_boot)]
    return {
        "mean_diff_stack": mean_d,
        "mean_diff_pdb": mean_pdb,
        "n_pdbs": m_pdb,
        "ci95_pdb_boot": [ci_lo, ci_hi],
        "paired_t": t_stat,
        "p_t_two_sided": p_t,
        "p_wilcoxon": p_w,
    }


def _load_real_fibril_dataset(
    pdb_dir: Path,
    expanded: bool = True,
    num_layers: int = 120,
    num_dirs: int = 16,
):
    entries = EXPANDED_FIBRIL_PDBS if expanded else CURATED_FIBRIL_PDBS
    if not (pdb_dir / "6CU7.pdb").exists() or (expanded and not (pdb_dir / "8AZ7.pdb").exists()):
        fetch_all(pdb_dir, expanded=expanded)
    dirs = fibonacci_sphere(num_dirs)
    samples: List[ProtofilamentSample] = []
    se3_raw_list: List[torch.Tensor] = []
    se3_ext_list: List[torch.Tensor] = []
    braid_list = []

    for pid, fam, poly in entries:
        p = pdb_dir / f"{pid}.pdb"
        if not p.exists():
            continue
        chains = parse_pdb_ca_chains(p)
        stacks = extract_protofilament_stacks(chains, pid, fam, poly)
        for s in stacks:
            samples.append(s)
            se3_raw_list.append(extract_se3_protofilament_features(s.coords_stack))
            # Propagate exact measured (twist_deg, rise_angstrom) to 120-layer (~57 nm) bundle
            bundle_full = extend_helical_bundle(s, num_layers=num_layers)[:, ::6, :]
            se3_ext_list.append(extract_se3_bundle_features(bundle_full))
            braid_list.append(encode_bundle_pool_braids(bundle_full, dirs))
    return samples, torch.stack(se3_raw_list, dim=0), torch.stack(se3_ext_list, dim=0), braid_list


def _make_pdb_grouped_folds(samples: List[ProtofilamentSample], n_folds: int = 5) -> List[Tuple[List[int], List[int]]]:
    pdb_to_fam: Dict[str, str] = {}
    for s in samples:
        pdb_to_fam[s.pdb_id] = s.family
    ordered_pdbs = sorted(pdb_to_fam.keys(), key=lambda pid: (pdb_to_fam[pid], pid))
    fold_pdbs: List[set[str]] = [set() for _ in range(n_folds)]
    for i, pid in enumerate(ordered_pdbs):
        fold_pdbs[i % n_folds].add(pid)
    folds = []
    for k in range(n_folds):
        tr = [i for i, s in enumerate(samples) if s.pdb_id not in fold_pdbs[k]]
        te = [i for i, s in enumerate(samples) if s.pdb_id in fold_pdbs[k]]
        folds.append((tr, te))
    return folds


def _train_eval_fold_cls(
    mode: str,
    q_mode: str,
    n_classes: int,
    se3_tr: torch.Tensor,
    b_tr,
    y_tr: torch.Tensor,
    se3_te: torch.Tensor,
    b_te,
    y_te: torch.Tensor,
    epochs: int = 140,
    seed: int = 0,
) -> Tuple[float, List[int]]:
    torch.manual_seed(seed)
    se3_tr_n, se3_te_n = _zscore(se3_tr, se3_te)
    model = HybridSE3KauffmanNet(
        se3_dim=se3_tr.shape[-1],
        out_dim=n_classes,
        mode=mode,  # type: ignore[arg-type]
        num_strands=3,
        q_mode=q_mode,  # type: ignore[arg-type]
        q_init_gamma=0.5,
        hidden_dim=24,
    )
    frozen_q = model.kauffman is None or (not model.kauffman.log_r.requires_grad and not model.kauffman.gamma.requires_grad)
    if frozen_q and model.kauffman is not None:
        with torch.no_grad():
            k_tr = model.kauffman.forward_features(b_tr)
            k_te = model.kauffman.forward_features(b_te)
        x_tr = k_tr if mode == "kauffman_only" else torch.cat([se3_tr_n, k_tr], dim=-1)
        x_te = k_te if mode == "kauffman_only" else torch.cat([se3_te_n, k_te], dim=-1)
        opt = torch.optim.Adam(model.fusion.parameters(), lr=0.03)
        for _ in range(epochs):
            opt.zero_grad()
            F.cross_entropy(model.fusion(x_tr), y_tr).backward()
            opt.step()
        with torch.no_grad():
            preds = model.fusion(x_te).argmax(-1)
    else:
        opt = torch.optim.Adam(model.parameters(), lr=0.03)
        for _ in range(epochs):
            opt.zero_grad()
            F.cross_entropy(model(se3_tr_n, b_tr), y_tr).backward()
            opt.step()
        with torch.no_grad():
            preds = model(se3_te_n, b_te).argmax(-1)
    correct = (preds == y_te).double().tolist()
    return sum(correct) / len(correct), [int(c) for c in correct]


def _train_eval_fold_reg(
    mode: str,
    q_mode: str,
    se3_tr: torch.Tensor,
    b_tr,
    y_tr: torch.Tensor,
    se3_te: torch.Tensor,
    b_te,
    y_te: torch.Tensor,
    epochs: int = 180,
    seed: int = 0,
) -> Tuple[List[float], List[float], float | None]:
    torch.manual_seed(seed)
    se3_tr_n, se3_te_n = _zscore(se3_tr, se3_te)
    model = HybridSE3KauffmanNet(
        se3_dim=se3_tr.shape[-1],
        out_dim=1,
        mode=mode,  # type: ignore[arg-type]
        num_strands=3,
        q_mode=q_mode,  # type: ignore[arg-type]
        q_init_gamma=0.5,
        hidden_dim=24,
    )
    frozen_q = model.kauffman is None or (not model.kauffman.log_r.requires_grad and not model.kauffman.gamma.requires_grad)
    if frozen_q and model.kauffman is not None:
        with torch.no_grad():
            k_tr = model.kauffman.forward_features(b_tr)
            k_te = model.kauffman.forward_features(b_te)
        x_tr = k_tr if mode == "kauffman_only" else torch.cat([se3_tr_n, k_tr], dim=-1)
        x_te = k_te if mode == "kauffman_only" else torch.cat([se3_te_n, k_te], dim=-1)
        opt = torch.optim.Adam(model.fusion.parameters(), lr=0.03)
        for _ in range(epochs):
            opt.zero_grad()
            F.mse_loss(model.fusion(x_tr).squeeze(-1), y_tr).backward()
            opt.step()
        with torch.no_grad():
            pred = model.fusion(x_te).squeeze(-1)
    else:
        opt = torch.optim.Adam(model.parameters(), lr=0.03)
        for _ in range(epochs):
            opt.zero_grad()
            F.mse_loss(model(se3_tr_n, b_tr).squeeze(-1), y_tr).backward()
            opt.step()
        with torch.no_grad():
            pred = model(se3_te_n, b_te).squeeze(-1)

    abs_err = (pred - y_te).abs().tolist()
    learned_g = float(model.kauffman.gamma.item()) if (model.kauffman is not None and model.kauffman.gamma.requires_grad) else None
    return pred.tolist(), abs_err, learned_g


def main() -> None:
    expanded = "--pilot" not in sys.argv
    pdb_dir = ROOT / "benchmarks" / "data" / "pdbs"
    samples, se3_raw, se3_ext, braids_all = _load_real_fibril_dataset(
        pdb_dir, expanded=expanded, num_layers=120, num_dirs=16
    )
    fams = ALL_FAMILIES if expanded else PILOT_FAMILIES
    fam_to_idx = {f: i for i, f in enumerate(fams)}
    n_pdbs = len({s.pdb_id for s in samples})
    rh_pdbs = sorted({s.pdb_id for s in samples if s.twist_deg > 0})
    print(
        f"Loaded {len(samples)} real protofilament stacks from {n_pdbs} RCSB PDBs "
        f"({len(fams)} families, {sum(1 for s in samples if s.twist_deg > 0)} RH stacks across {rh_pdbs}).",
        flush=True,
    )
    y_fam = torch.tensor([fam_to_idx[s.family] for s in samples], dtype=torch.long)
    y_twist = torch.tensor([s.twist_deg for s in samples], dtype=torch.float64)
    pdb_ids = [s.pdb_id for s in samples]
    folds = _make_pdb_grouped_folds(samples, n_folds=5)

    # Apples-to-apples configs: both raw AND extended-bundle SE(3) baselines included!
    configs = [
        ("SE(3) only (raw stack)", "se3_only", "fixed_1", se3_raw),
        ("SE(3) only (ext bundle)", "se3_only", "fixed_1", se3_ext),
        ("Hybrid(ext) + q=1", "hybrid", "fixed_1", se3_ext),
        ("Hybrid(ext) + q=pi/3", "hybrid", "fixed_pi3", se3_ext),
        ("Hybrid(ext) + q=unit_circle", "hybrid", "unit_circle", se3_ext),
        ("Hybrid(raw) + q=unit_circle", "hybrid", "unit_circle", se3_raw),
        ("Kauffman only (unit_circle)", "kauffman_only", "unit_circle", se3_ext),
    ]

    print(f"\n=== Task A1: {len(fams)}-Family Polymorph Classification (5-fold PDB-grouped CV, zero leakage) ===", flush=True)
    cls_res = {}
    oof_cls: Dict[str, List[float]] = {}
    for label, mode, qm, feat in configs:
        accs = []
        oof_corr = [0.0] * len(samples)
        for f_idx, (tr, te) in enumerate(folds):
            b_tr = compile_braid_batch([braids_all[i] for i in tr], num_strands=3) if mode != "se3_only" else []
            b_te = compile_braid_batch([braids_all[i] for i in te], num_strands=3) if mode != "se3_only" else []
            acc, corr = _train_eval_fold_cls(
                mode, qm, len(fams),
                feat[tr], b_tr, y_fam[tr],
                feat[te], b_te, y_fam[te],
                seed=f_idx,
            )
            accs.append(acc)
            for idx, c in zip(te, corr):
                oof_corr[idx] = float(c)
        oof_cls[label] = oof_corr
        mu = sum(accs) / len(accs)
        sd = math.sqrt(sum((a - mu) ** 2 for a in accs) / len(accs))
        oof_mu = sum(oof_corr) / len(oof_corr)
        print(f"  {label:<28} | Fold Acc: {mu*100:5.1f}% +/- {sd*100:4.1f}% | OOF: {oof_mu*100:5.1f}%", flush=True)
        cls_res[label] = {"mean_acc": mu, "std_acc": sd, "oof_acc": oof_mu, "fold_accs": accs}

    print(f"\n=== Task A2: Signed Helical Twist Regression (deg/layer, 5-fold PDB-grouped CV) ===", flush=True)
    print(f"  Twist range across real PDBs: [{y_twist.min().item():+.3f}, {y_twist.max().item():+.3f}] deg/layer", flush=True)
    reg_res = {}
    oof_abs: Dict[str, List[float]] = {}
    for label, mode, qm, feat in configs:
        maes = []
        gammas = []
        oof_p = [0.0] * len(samples)
        oof_e = [0.0] * len(samples)
        for f_idx, (tr, te) in enumerate(folds):
            b_tr = compile_braid_batch([braids_all[i] for i in tr], num_strands=3) if mode != "se3_only" else []
            b_te = compile_braid_batch([braids_all[i] for i in te], num_strands=3) if mode != "se3_only" else []
            preds, errs, lg = _train_eval_fold_reg(
                mode, qm,
                feat[tr], b_tr, y_twist[tr],
                feat[te], b_te, y_twist[te],
                seed=f_idx,
            )
            maes.append(sum(errs) / len(errs))
            for idx, pr, er in zip(te, preds, errs):
                oof_p[idx] = pr
                oof_e[idx] = er
            if lg is not None:
                gammas.append(lg)
        oof_abs[label] = oof_e
        mu = sum(maes) / len(maes)
        sd = math.sqrt(sum((m - mu) ** 2 for m in maes) / len(maes))
        pt = torch.tensor(oof_p, dtype=torch.float64)
        ss_res = ((pt - y_twist) ** 2).sum().item()
        ss_tot = ((y_twist - y_twist.mean()) ** 2).sum().item()
        r2 = float(1.0 - ss_res / max(ss_tot, 1e-12))
        oof_mae = sum(oof_e) / len(oof_e)
        g_str = f" | gamma={sum(gammas)/len(gammas):.3f}" if gammas else ""
        print(f"  {label:<28} | Fold MAE: {mu:5.3f} +/- {sd:4.3f} | OOF MAE: {oof_mae:5.3f} | R^2: {r2:6.3f}{g_str}", flush=True)
        reg_res[label] = {
            "mean_mae_deg": mu,
            "std_mae_deg": sd,
            "oof_mae_deg": oof_mae,
            "oof_r2": r2,
            "fold_maes": maes,
            "learned_gammas": gammas,
        }

    # PDB-clustered paired statistical significance tests
    print("\n=== Paired PDB-Clustered Significance Tests (10,000 bootstrap resamples) ===", flush=True)
    sig_tests = {
        "a1_hybrid_raw_vs_se3_raw": _paired_stats(
            oof_cls["Hybrid(raw) + q=unit_circle"], oof_cls["SE(3) only (raw stack)"], pdb_ids
        ),
        "a1_hybrid_ext_vs_se3_ext": _paired_stats(
            oof_cls["Hybrid(ext) + q=unit_circle"], oof_cls["SE(3) only (ext bundle)"], pdb_ids
        ),
        "a2_mae_kauffman_minus_se3_raw": _paired_stats(
            oof_abs["Kauffman only (unit_circle)"], oof_abs["SE(3) only (raw stack)"], pdb_ids
        ),
        "a2_mae_kauffman_minus_se3_ext": _paired_stats(
            oof_abs["Kauffman only (unit_circle)"], oof_abs["SE(3) only (ext bundle)"], pdb_ids
        ),
        "a2_mae_hybrid_ext_minus_se3_ext": _paired_stats(
            oof_abs["Hybrid(ext) + q=unit_circle"], oof_abs["SE(3) only (ext bundle)"], pdb_ids
        ),
        "a2_mae_kauffman_minus_hybrid_q1": _paired_stats(
            oof_abs["Kauffman only (unit_circle)"], oof_abs["Hybrid(ext) + q=1"], pdb_ids
        ),
    }
    for name, st in sig_tests.items():
        lo, hi = st["ci95_pdb_boot"]
        print(
            f"  {name:<34} | diff={st['mean_diff_stack']:+.4f} | 95% CI [{lo:+.4f}, {hi:+.4f}] "
            f"| t={st['paired_t']:+.2f} (p={st['p_t_two_sided']:.4g}) | Wilcoxon p={st['p_wilcoxon']:.4g}",
            flush=True,
        )

    out = {
        "cohort": "expanded_5fam" if expanded else "pilot_3fam",
        "num_pdbs": n_pdbs,
        "num_stacks": len(samples),
        "num_families": len(fams),
        "families": fams,
        "twist_range_deg": [float(y_twist.min().item()), float(y_twist.max().item())],
        "rh_pdbs": rh_pdbs,
        "num_rh_stacks": sum(1 for s in samples if s.twist_deg > 0),
        "task_a1_classification": cls_res,
        "task_a2_twist_regression": reg_res,
        "paired_significance": sig_tests,
    }
    out_path = Path(__file__).with_suffix(".results.json") if expanded else Path(__file__).with_name("bench_phase3_fibrils_pilot.results.json")
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved measured results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
