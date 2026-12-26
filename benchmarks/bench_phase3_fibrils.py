"""Phase 3 Task A — Real Public PDB Cryo-EM Amyloid Fibril Polymorph & Twist Benchmark.

Uses 19 verified RCSB cryo-EM structures (33 extracted protofilament stacks) across:
  - alpha-synuclein: 6CU7 (rod), 6CU8 (twister), 6H6B, 6RT0 (2A), 6RTB (2B), 6XYO (MSA I), 6XYP (MSA II), 6A6B
  - tau:             5O3L (AD PHF), 5O3T (AD SF), 6GX5 (Pick), 6NWP (CTE I), 6NWQ (CTE II), 6QJH (snake)
  - Abeta:           5OQV (Abeta42), 7Q4B (Type I), 7Q4M (Type II), 6W0O (Abeta40 AD), 6SHS (Abeta40 RH!)

Strict PDB-level grouped 5-fold cross-validation (zero chain leakage across train and test).
Compares:
  - se3_only (local SE(3) backbone/rung geometry, z-scored per fold)
  - hybrid + Kauffman(fixed_1)
  - hybrid + Kauffman(fixed_pi3)
  - hybrid + Kauffman(unit_circle, learnable q)
  - kauffman_only (unit_circle, learnable q)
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

from scripts.fetch_phase3_pdbs import CURATED_FIBRIL_PDBS, fetch_all
from planar_eq.quantum.bio import (
    HybridSE3KauffmanNet,
    ProtofilamentSample,
    extend_helical_bundle,
    extract_protofilament_stacks,
    extract_se3_protofilament_features,
    parse_pdb_ca_chains,
)
from planar_eq.quantum.topology import encode_bundle_pool_braids, fibonacci_sphere

FAMILY_TO_IDX = {"alpha_syn": 0, "tau": 1, "abeta": 2}


def _zscore(x_tr: torch.Tensor, x_te: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    mu = x_tr.mean(dim=0, keepdim=True)
    sd = x_tr.std(dim=0, keepdim=True).clamp(min=1e-8)
    return (x_tr - mu) / sd, (x_te - mu) / sd


def _load_real_fibril_dataset(pdb_dir: Path, num_layers: int = 120, num_dirs: int = 16):
    if not (pdb_dir / "6CU7.pdb").exists():
        fetch_all(pdb_dir)
    dirs = fibonacci_sphere(num_dirs)
    samples: List[ProtofilamentSample] = []
    se3_list: List[torch.Tensor] = []
    braid_list = []

    for pid, fam, poly in CURATED_FIBRIL_PDBS:
        p = pdb_dir / f"{pid}.pdb"
        if not p.exists():
            continue
        chains = parse_pdb_ca_chains(p)
        stacks = extract_protofilament_stacks(chains, pid, fam, poly)
        for s in stacks:
            samples.append(s)
            se3_list.append(extract_se3_protofilament_features(s.coords_stack))
            # Propagate exact measured (twist_deg, rise_angstrom) to physical filament segment
            # Subsample every 6th rung -> 20 points along 120-layer (~57 nm) cross-beta ribbon
            bundle_full = extend_helical_bundle(s, num_layers=num_layers)[:, ::6, :]
            braid_list.append(encode_bundle_pool_braids(bundle_full, dirs))
    return samples, torch.stack(se3_list, dim=0), braid_list


def _make_pdb_grouped_folds(samples: List[ProtofilamentSample], n_folds: int = 5) -> List[Tuple[List[int], List[int]]]:
    """Deterministic PDB-grouped K-fold split (zero chains from the same PDB across train/test)."""
    # Stratify PDBs roughly by family so each fold covers multiple families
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
    se3_tr: torch.Tensor,
    b_tr,
    y_tr: torch.Tensor,
    se3_te: torch.Tensor,
    b_te,
    y_te: torch.Tensor,
    epochs: int = 120,
    seed: int = 0,
) -> float:
    torch.manual_seed(seed)
    se3_tr_n, se3_te_n = _zscore(se3_tr, se3_te)
    model = HybridSE3KauffmanNet(
        se3_dim=se3_tr.shape[-1],
        out_dim=3,
        mode=mode,  # type: ignore[arg-type]
        num_strands=3,
        q_mode=q_mode,  # type: ignore[arg-type]
        q_init_gamma=0.5,
        hidden_dim=24,
    )
    # Cache frozen braid features for speed when q is fixed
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
            return float((model.fusion(x_te).argmax(-1) == y_te).double().mean().item())

    opt = torch.optim.Adam(model.parameters(), lr=0.03)
    for _ in range(epochs):
        opt.zero_grad()
        F.cross_entropy(model(se3_tr_n, b_tr), y_tr).backward()
        opt.step()
    with torch.no_grad():
        return float((model(se3_te_n, b_te).argmax(-1) == y_te).double().mean().item())


def _train_eval_fold_reg(
    mode: str,
    q_mode: str,
    se3_tr: torch.Tensor,
    b_tr,
    y_tr: torch.Tensor,
    se3_te: torch.Tensor,
    b_te,
    y_te: torch.Tensor,
    epochs: int = 160,
    seed: int = 0,
) -> Tuple[float, float, float | None]:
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

    mae = float((pred - y_te).abs().mean().item())
    learned_g = float(model.kauffman.gamma.item()) if (model.kauffman is not None and model.kauffman.gamma.requires_grad) else None
    return mae, float(pred.std().item()), learned_g


def main() -> None:
    pdb_dir = ROOT / "benchmarks" / "data" / "pdbs"
    samples, se3_all, braids_all = _load_real_fibril_dataset(pdb_dir, num_layers=120, num_dirs=16)
    print(f"Loaded {len(samples)} real protofilament stacks from {len({s.pdb_id for s in samples})} RCSB PDBs.", flush=True)
    y_fam = torch.tensor([FAMILY_TO_IDX[s.family] for s in samples], dtype=torch.long)
    y_twist = torch.tensor([s.twist_deg for s in samples], dtype=torch.float64)
    folds = _make_pdb_grouped_folds(samples, n_folds=5)

    # Also compute pooled OOF predictions for R^2 and MAE on twist regression
    configs = [
        ("SE(3) only", "se3_only", "fixed_1"),
        ("Hybrid + q=1 (frozen)", "hybrid", "fixed_1"),
        ("Hybrid + q=pi/3 (frozen)", "hybrid", "fixed_pi3"),
        ("Hybrid + q=unit_circle", "hybrid", "unit_circle"),
        ("Kauffman only (unit_circle)", "kauffman_only", "unit_circle"),
    ]

    print("\n=== Task A1: 3-Family Polymorph Classification (5-fold PDB-grouped CV, zero leakage) ===", flush=True)
    cls_res = {}
    for label, mode, qm in configs:
        accs = []
        for f_idx, (tr, te) in enumerate(folds):
            acc = _train_eval_fold_cls(
                mode, qm,
                se3_all[tr], [braids_all[i] for i in tr], y_fam[tr],
                se3_all[te], [braids_all[i] for i in te], y_fam[te],
                seed=f_idx,
            )
            accs.append(acc)
        mu = sum(accs) / len(accs)
        sd = math.sqrt(sum((a - mu) ** 2 for a in accs) / len(accs))
        print(f"  {label:<28} | PDB-OOF Acc: {mu*100:5.1f}% +/- {sd*100:4.1f}%", flush=True)
        cls_res[label] = {"mean_acc": mu, "std_acc": sd, "fold_accs": accs}

    print("\n=== Task A2: Signed Helical Twist Regression (deg/layer, 5-fold PDB-grouped CV) ===", flush=True)
    print(f"  Twist range across real PDBs: [{y_twist.min().item():+.3f}, {y_twist.max().item():+.3f}] deg/layer (incl. RH 6SHS!)", flush=True)
    reg_res = {}
    for label, mode, qm in configs:
        maes = []
        gammas = []
        for f_idx, (tr, te) in enumerate(folds):
            mae, _, lg = _train_eval_fold_reg(
                mode, qm,
                se3_all[tr], [braids_all[i] for i in tr], y_twist[tr],
                se3_all[te], [braids_all[i] for i in te], y_twist[te],
                seed=f_idx,
            )
            maes.append(mae)
            if lg is not None:
                gammas.append(lg)
        mu = sum(maes) / len(maes)
        sd = math.sqrt(sum((m - mu) ** 2 for m in maes) / len(maes))
        g_str = f" | learned gamma={sum(gammas)/len(gammas):.3f}" if gammas else ""
        print(f"  {label:<28} | MAE: {mu:5.3f} +/- {sd:4.3f} deg/layer{g_str}", flush=True)
        reg_res[label] = {"mean_mae_deg": mu, "std_mae_deg": sd, "learned_gammas": gammas}

    # Verify right-handed 6SHS chirality vs mirror-flipped LH cohort
    rh_idx = [i for i, s in enumerate(samples) if s.pdb_id == "6SHS"]
    print(f"\n  Real RH fibril check (6SHS, {len(rh_idx)} stacks): measured twists = {[round(samples[i].twist_deg, 3) for i in rh_idx]} deg/layer", flush=True)

    out = {
        "num_pdbs": len({s.pdb_id for s in samples}),
        "num_stacks": len(samples),
        "twist_range_deg": [float(y_twist.min().item()), float(y_twist.max().item())],
        "dataset_summary": [
            {
                "pdb_id": s.pdb_id,
                "family": s.family,
                "polymorph": s.polymorph,
                "rungs": int(s.coords_stack.shape[0]),
                "residues": int(s.coords_stack.shape[1]),
                "rise_A": round(s.rise_angstrom, 3),
                "twist_deg": round(s.twist_deg, 3),
                "handedness": "RH" if s.handedness > 0 else "LH",
            }
            for s in samples
        ],
        "task_a1_classification": cls_res,
        "task_a2_twist_regression": reg_res,
    }
    out_path = Path(__file__).with_suffix(".results.json")
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved measured results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
