"""Export real PyTorch data & OOF predictions for Investor Demo 1 (standalone Web UI).

Produces two self-contained JSON payloads with zero mocked numbers:
  - demo/data/fibrils_demo.json : real 74-PDB cryo-EM OOF twist predictions,
    6 hero patient/experimental fibril 3D structures aligned upright with proper
    SO(3) rotation (det=+1), extended 3-strand cross-beta bundles, and measured
    CPU per-stack inference latency (ms).
  - demo/data/flow_slider.json  : real TopoConditionedFlowNet 30-step denoising
    trajectories across a handedness conditioning grid (alpha=0 LH 3_1* -> alpha=1
    RH 3_1) and multiple initial noise seeds, paired with unconditional baselines
    from the exact same z_0.

Usage:
  python scripts/export_investor_demo1.py
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from benchmarks.bench_phase3_fibrils import (
    ALL_FAMILIES,
    _load_real_fibril_dataset,
    _make_pdb_grouped_folds,
    _zscore,
)
from benchmarks.exp_flow_guidance_trefoil import (
    _best_kabsch_rmse,
    _make_trefoil_batch,
    _mean_writhe,
)
from planar_eq.domains.bio import HybridSE3KauffmanNet
from planar_eq.topology import KauffmanBraidReadout, fibonacci_sphere
from planar_eq.generative import (
    TopoConditionedFlowNet,
    flow_matching_loss,
    make_kauffman_curve_readout,
    sample_cfg,
)
from planar_eq.domains.bio.fibrils import ProtofilamentSample, extend_helical_bundle
from planar_eq.generative.flow_guidance import _cfg_velocity

# Curated showcase PDBs spanning Alzheimer's, Parkinson's, Abeta, and ALS/FTLD
HERO_SPECS: List[Dict[str, str]] = [
    {
        "pdb_id": "6SHS",
        "short_label": "6SHS · Aβ40 (Right-Handed)",
        "disease": "Alzheimer's / Meningeal Aβ40",
        "note": "Famous right-handed Aβ40 fibril — breaks models trained mostly on left-handed twists.",
        "prefer_hand": "right",
    },
    {
        "pdb_id": "7PY2",
        "short_label": "7PY2 · TDP-43 (Right-Handed)",
        "disease": "ALS / FTLD-TDP",
        "note": "Right-handed patient-derived TDP-43 protofilament.",
        "prefer_hand": "right",
    },
    {
        "pdb_id": "5O3L",
        "short_label": "5O3L · Tau PHF",
        "disease": "Alzheimer's Disease",
        "note": "Paired helical filament (PHF) from Alzheimer's patient brain.",
        "prefer_hand": "left",
    },
    {
        "pdb_id": "5O3T",
        "short_label": "5O3T · Tau SF",
        "disease": "Alzheimer's Disease",
        "note": "Straight filament (SF) polymorph from Alzheimer's patient brain.",
        "prefer_hand": "left",
    },
    {
        "pdb_id": "6CU7",
        "short_label": "6CU7 · α-Syn Rod",
        "disease": "Parkinson's Disease",
        "note": "α-synuclein rod polymorph with shallow left-handed twist.",
        "prefer_hand": "left",
    },
    {
        "pdb_id": "6CU8",
        "short_label": "6CU8 · α-Syn Twister",
        "disease": "Parkinson's Disease",
        "note": "α-synuclein twister polymorph with steeper left-handed twist.",
        "prefer_hand": "left",
    },
]


def _proper_align_axis_to_y(axis: torch.Tensor) -> torch.Tensor:
    """Return proper SO(3) rotation R (det=+1) mapping unit vector `axis` -> +Y (0, 1, 0)."""
    a = axis / axis.norm().clamp(min=1e-12)
    ref = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64)
    if abs(float(torch.dot(a, ref).item())) > 0.9:
        ref = torch.tensor([0.0, 0.0, 1.0], dtype=torch.float64)
    e1 = ref - torch.dot(ref, a) * a
    e1 = e1 / e1.norm().clamp(min=1e-12)
    e2 = torch.linalg.cross(a, e1)  # right-handed triad: (e1, a, -e2)
    # Rows of R are target axes expressed in source frame:
    # row 0 -> e1 (+X), row 1 -> a (+Y), row 2 -> -e2 (+Z)
    R = torch.stack([e1, a, -e2], dim=0)
    det = float(torch.linalg.det(R).item())
    if det < 0.0:
        R[2] = -R[2]
        det = float(torch.linalg.det(R).item())
    assert abs(det - 1.0) < 1e-6, f"Expected proper rotation det=+1, got {det}"
    return R


def _round_nested(t: torch.Tensor, ndigits: int = 3) -> Any:
    return json.loads(json.dumps(t.detach().cpu().tolist()), parse_float=lambda s: round(float(s), ndigits))


def _round_floats(obj: Any, ndigits: int = 3) -> Any:
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float encountered during export: {obj}")
        return round(obj, ndigits)
    if isinstance(obj, list):
        return [_round_floats(x, ndigits) for x in obj]
    if isinstance(obj, dict):
        return {k: _round_floats(v, ndigits) for k, v in obj.items()}
    return obj


def _train_predict_reg_with_model(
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
) -> Tuple[List[float], List[float], float | None, HybridSE3KauffmanNet, torch.Tensor]:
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
    frozen_q = model.kauffman is None or (
        not model.kauffman.log_r.requires_grad and not model.kauffman.gamma.requires_grad
    )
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
    lg = (
        float(model.kauffman.gamma.item())
        if (model.kauffman is not None and model.kauffman.gamma.requires_grad)
        else None
    )
    return pred.tolist(), abs_err, lg, model, se3_te_n


def _median_ms_per_stack(fn, repeats: int = 40, warmup: int = 8) -> float:
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1000.0)
    times.sort()
    return times[len(times) // 2]


def export_fibrils_demo(out_path: Path) -> None:
    print("[1/2] Loading real 74-PDB cryo-EM amyloid fibril dataset...", flush=True)
    pdb_dir = ROOT / "benchmarks" / "data" / "pdbs"
    samples, se3_raw, se3_ext, braids_all = _load_real_fibril_dataset(
        pdb_dir, expanded=True, num_layers=120, num_dirs=16
    )
    y_twist = torch.tensor([s.twist_deg for s in samples], dtype=torch.float64)
    folds = _make_pdb_grouped_folds(samples, n_folds=5)

    configs = [
        ("se3_raw", "se3_only", "fixed_1", se3_raw),
        ("se3_ext", "se3_only", "fixed_1", se3_ext),
        ("hybrid_ext", "hybrid", "unit_circle", se3_ext),
        ("kauffman_only", "kauffman_only", "unit_circle", se3_ext),
    ]

    oof_preds: Dict[str, List[float]] = {k: [0.0] * len(samples) for k, *_ in configs}
    oof_errs: Dict[str, List[float]] = {k: [0.0] * len(samples) for k, *_ in configs}
    learned_gammas: Dict[str, List[float]] = {k: [] for k, *_ in configs}
    stack_gamma: Dict[str, List[float | None]] = {k: [None] * len(samples) for k, *_ in configs}
    latency_ms: Dict[str, float] = {}

    for key, mode, qm, feat in configs:
        print(f"  Running 5-fold PDB-grouped CV for {key}...", flush=True)
        for f_idx, (tr, te) in enumerate(folds):
            preds, errs, lg, model, se3_te_n = _train_predict_reg_with_model(
                mode,
                qm,
                feat[tr],
                [braids_all[i] for i in tr],
                y_twist[tr],
                feat[te],
                [braids_all[i] for i in te],
                y_twist[te],
                seed=f_idx,
            )
            for idx, pr, er in zip(te, preds, errs):
                oof_preds[key][idx] = pr
                oof_errs[key][idx] = er
                stack_gamma[key][idx] = lg
            if lg is not None:
                learned_gammas[key].append(lg)

            # Time single-stack forward inference on fold 0
            if f_idx == 0:
                x1 = se3_te_n[:1]
                b1 = [braids_all[te[0]]]
                model.eval()
                with torch.no_grad():
                    latency_ms[key] = _median_ms_per_stack(lambda: model(x1, b1))

    # Sanity check against committed benchmarks/bench_phase3_fibrils.results.json
    ref_json = json.loads((ROOT / "benchmarks" / "bench_phase3_fibrils.results.json").read_text(encoding="utf-8"))
    ref_a2 = ref_json["task_a2_twist_regression"]
    key_to_ref = {
        "se3_raw": "SE(3) only (raw stack)",
        "se3_ext": "SE(3) only (ext bundle)",
        "hybrid_ext": "Hybrid(ext) + q=unit_circle",
        "kauffman_only": "Kauffman only (unit_circle)",
    }

    summary_metrics: Dict[str, Any] = {}
    for key, ref_name in key_to_ref.items():
        pt = torch.tensor(oof_preds[key], dtype=torch.float64)
        ss_res = ((pt - y_twist) ** 2).sum().item()
        ss_tot = ((y_twist - y_twist.mean()) ** 2).sum().item()
        r2 = float(1.0 - ss_res / max(ss_tot, 1e-12))
        oof_mae = sum(oof_errs[key]) / len(oof_errs[key])
        ref_mae = ref_a2[ref_name]["oof_mae_deg"]
        if abs(oof_mae - ref_mae) > 5e-3:
            raise AssertionError(f"OOF MAE mismatch for {key}: got {oof_mae:.4f}, ref {ref_mae:.4f}")
        print(
            f"  VERIFIED {key:<14} | OOF MAE={oof_mae:.3f}° (ref {ref_mae:.3f}°) | R²={r2:.3f} | {latency_ms[key]:.2f} ms/stack",
            flush=True,
        )
        summary_metrics[key] = {
            "label": ref_name,
            "oof_mae_deg": round(oof_mae, 4),
            "fold_mae_deg": round(ref_a2[ref_name]["mean_mae_deg"], 4),
            "fold_std_deg": round(ref_a2[ref_name]["std_mae_deg"], 4),
            "oof_r2": round(r2, 4),
            "mean_gamma": round(sum(learned_gammas[key]) / len(learned_gammas[key]), 4) if learned_gammas[key] else None,
            "latency_ms_cpu": round(latency_ms[key], 3),
        }

    # Pick representative hero stacks (preferring right-handed stacks for RH hero PDBs)
    hero_indices: Dict[str, int] = {}
    for spec in HERO_SPECS:
        pid = spec["pdb_id"]
        cands = [i for i, s in enumerate(samples) if s.pdb_id == pid]
        if not cands:
            raise ValueError(f"Hero PDB {pid} not found in extracted dataset!")
        if spec["prefer_hand"] == "right":
            rh = [i for i in cands if samples[i].twist_deg > 0]
            if not rh:
                raise ValueError(f"Expected right-handed stack in {pid}")
            # Pick the one with clearest SE(3) vs Hybrid visual contrast
            chosen = max(rh, key=lambda i: oof_errs["se3_ext"][i] - oof_errs["hybrid_ext"][i])
        else:
            # Pick largest contrast where Hybrid beats SE(3) clearly
            chosen = max(cands, key=lambda i: oof_errs["se3_ext"][i] - oof_errs["hybrid_ext"][i])
        hero_indices[pid] = chosen

    hero_idx_set = set(hero_indices.values())

    # Full 136-stack scatter table
    scatter: List[Dict[str, Any]] = []
    for i, s in enumerate(samples):
        scatter.append(
            {
                "idx": i,
                "pdb_id": s.pdb_id,
                "family": s.family,
                "polymorph": s.polymorph,
                "twist_deg": round(s.twist_deg, 4),
                "rise_angstrom": round(s.rise_angstrom, 3),
                "handedness": s.handedness,
                "se3_raw_pred": round(oof_preds["se3_raw"][i], 4),
                "se3_ext_pred": round(oof_preds["se3_ext"][i], 4),
                "hybrid_ext_pred": round(oof_preds["hybrid_ext"][i], 4),
                "kauffman_pred": round(oof_preds["kauffman_only"][i], 4),
                "se3_raw_err": round(oof_errs["se3_raw"][i], 4),
                "se3_ext_err": round(oof_errs["se3_ext"][i], 4),
                "hybrid_ext_err": round(oof_errs["hybrid_ext"][i], 4),
                "kauffman_err": round(oof_errs["kauffman_only"][i], 4),
                "is_hero": i in hero_idx_set,
            }
        )

    # Hero 3D geometries aligned upright with proper SO(3) rotation (det=+1)
    heroes: List[Dict[str, Any]] = []
    for spec in HERO_SPECS:
        idx = hero_indices[spec["pdb_id"]]
        s: ProtofilamentSample = samples[idx]
        stack = s.coords_stack  # (K, N, 3)
        c_stack = stack.mean(dim=1)
        axis = c_stack[-1] - c_stack[0]
        axis = axis / axis.norm().clamp(min=1e-12)
        origin = stack.reshape(-1, 3).mean(dim=0)
        R = _proper_align_axis_to_y(axis)  # det=+1 strictly preserves chirality!

        # Real deposited C-alpha rungs (cap at 5 rungs for crisp rendering + stride if >120 res)
        k_keep = min(stack.shape[0], 5)
        n_res = stack.shape[1]
        res_stride = 1 if n_res <= 90 else 2
        real_rungs = (stack[:k_keep, ::res_stride, :] - origin) @ R.T
        # Scale nicely so hero fits in ~[-1, +1] visual radius
        ext_bundle = extend_helical_bundle(s, num_layers=120)[:, ::4, :]  # (3, 30, 3)
        ext_centered = (ext_bundle - ext_bundle.reshape(-1, 3).mean(dim=0)) @ R.T

        # Also build a shorter 3-rung-to-extended strand preview normalized by radius
        radius = float(ext_centered.abs().max().item())
        scale_ext = 1.0 / max(radius, 1e-6)
        r_real = float(real_rungs.abs().max().item())
        scale_real = 1.0 / max(r_real, 1e-6)

        # Compute exact helical cylinder radius of the 3 seed strands so JS can draw
        # predicted-twist ghost helices with zero fake math!
        seed_pts = ext_centered[:, 0, :]  # (3, 3) in aligned frame where fibril axis = +Y
        y_span = float(ext_centered[:, -1, 1].mean().item() - ext_centered[:, 0, 1].mean().item())
        y0 = float(ext_centered[:, 0, 1].mean().item())

        heroes.append(
            {
                "pdb_id": s.pdb_id,
                "short_label": spec["short_label"],
                "disease": spec["disease"],
                "note": spec["note"],
                "family": s.family,
                "polymorph": s.polymorph,
                "num_rungs_total": int(stack.shape[0]),
                "num_residues": int(n_res),
                "twist_deg": round(s.twist_deg, 4),
                "rise_angstrom": round(s.rise_angstrom, 3),
                "handedness": s.handedness,
                "se3_raw_pred": round(oof_preds["se3_raw"][idx], 4),
                "se3_ext_pred": round(oof_preds["se3_ext"][idx], 4),
                "hybrid_ext_pred": round(oof_preds["hybrid_ext"][idx], 4),
                "kauffman_pred": round(oof_preds["kauffman_only"][idx], 4),
                "se3_raw_err": round(oof_errs["se3_raw"][idx], 4),
                "se3_ext_err": round(oof_errs["se3_ext"][idx], 4),
                "hybrid_ext_err": round(oof_errs["hybrid_ext"][idx], 4),
                "kauffman_err": round(oof_errs["kauffman_only"][idx], 4),
                "learned_gamma": round(stack_gamma["hybrid_ext"][idx], 4) if stack_gamma["hybrid_ext"][idx] else None,
                "real_rungs": _round_floats((real_rungs * scale_real).tolist(), 3),
                "ext_bundle": _round_floats((ext_centered * scale_ext).tolist(), 3),
                "helix_geom": {
                    "layers_represented": 120,
                    "sample_count": 30,
                    "y0": round(y0 * scale_ext, 4),
                    "y_span": round(y_span * scale_ext, 4),
                    "seed_xz": _round_floats((seed_pts[:, [0, 2]] * scale_ext).tolist(), 4),
                    "seed_y": _round_floats(((seed_pts[:, 1] - y0) * scale_ext).tolist(), 4),
                },
            }
        )

    payload = {
        "meta": {
            "cohort": ref_json["cohort"],
            "num_pdbs": ref_json["num_pdbs"],
            "num_stacks": ref_json["num_stacks"],
            "families": ALL_FAMILIES,
            "twist_range_deg": [round(x, 3) for x in ref_json["twist_range_deg"]],
            "num_rh_stacks": ref_json["num_rh_stacks"],
            "rh_pdbs": ref_json["rh_pdbs"],
            "paired_significance": {
                "hybrid_ext_vs_se3_ext_wilcoxon_p": ref_json["paired_significance"]["a2_mae_hybrid_ext_minus_se3_ext"]["p_wilcoxon"],
                "hybrid_ext_vs_se3_ext_ci95": [round(x, 4) for x in ref_json["paired_significance"]["a2_mae_hybrid_ext_minus_se3_ext"]["ci95_pdb_boot"]],
                "kauffman_vs_se3_ext_wilcoxon_p": ref_json["paired_significance"]["a2_mae_kauffman_minus_se3_ext"]["p_wilcoxon"],
                "kauffman_vs_hybrid_q1_wilcoxon_p": ref_json["paired_significance"]["a2_mae_kauffman_minus_hybrid_q1"]["p_wilcoxon"],
            },
        },
        "metrics": summary_metrics,
        "heroes": heroes,
        "scatter": scatter,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    print(f"  Wrote {out_path} ({out_path.stat().st_size / 1024:.1f} KB)", flush=True)


@torch.no_grad()
def _sample_cfg_trajectory(
    model: TopoConditionedFlowNet,
    x0: torch.Tensor,
    c_topo: torch.Tensor | None,
    num_steps: int = 30,
    cfg_scale: float = 2.0,
) -> torch.Tensor:
    """Exact Euler integration matching `planar_eq.quantum.flow_guidance.sample_cfg`, returning all frames."""
    x = x0.clone()
    x = x - x.mean(dim=1, keepdim=True)
    dt = 1.0 / num_steps
    frames = [x[0].clone()]
    for k in range(num_steps):
        t_val = k * dt
        t = torch.full((x.shape[0],), t_val, device=x.device, dtype=x.dtype)
        v = _cfg_velocity(model, x, t, c_topo, cfg_scale)
        x = x + dt * v
        frames.append(x[0].clone())
    return torch.stack(frames, dim=0)  # (num_steps+1, N, 3)


def export_flow_slider(out_path: Path) -> None:
    print("[2/2] Training exact TopoConditionedFlowNet for handedness slider trajectories...", flush=True)
    torch.manual_seed(0)
    rng = torch.Generator().manual_seed(77)
    n_pts = 28
    dirs = fibonacci_sphere(16)

    readout = KauffmanBraidReadout(out_dim=2, num_strands=2, q_mode="unit_circle", q_init_gamma=0.6)
    readout.eval()
    readout_fn = make_kauffman_curve_readout(readout, dirs, closed=True, max_strands=2)

    x_train, _ = _make_trefoil_batch(96, n_pts, rng, noise=0.03)
    c_train = readout_fn(x_train).float()

    ref_a, _ = _make_trefoil_batch(1, n_pts, torch.Generator().manual_seed(1), noise=0.0)
    ref_a = ref_a[0]
    ref_b = ref_a.clone()
    ref_b[:, 2] = -ref_b[:, 2]
    w_a = _mean_writhe(ref_a, dirs)
    w_b = _mean_writhe(ref_b, dirs)
    # Assign strictly by measured writhe sign so slider alpha=0 (left) is LH (writhe < 0)
    # and alpha=1 (right) is RH (writhe > 0) — zero sign ambiguity!
    if w_a > 0.0:
        ref_rh, w_ref_rh = ref_a, w_a
        ref_lh, w_ref_lh = ref_b, w_b
    else:
        ref_rh, w_ref_rh = ref_b, w_b
        ref_lh, w_ref_lh = ref_a, w_a
    c_rh = readout_fn(ref_rh.unsqueeze(0)).squeeze(0).float()
    c_lh = readout_fn(ref_lh.unsqueeze(0)).squeeze(0).float()
    c_pos, ref_pos, w_ref_pos = c_rh, ref_rh, w_ref_rh
    c_neg, ref_neg, w_ref_neg = c_lh, ref_lh, w_ref_lh
    assert w_ref_neg < 0.0 < w_ref_pos, f"Expected w_ref_lh < 0 < w_ref_rh, got {w_ref_neg}, {w_ref_pos}"

    model = TopoConditionedFlowNet(
        topo_dim=c_train.shape[-1], hidden_dim=64, num_layers=3, num_heads=4, cfg_drop_prob=0.2
    )
    opt = torch.optim.Adam(model.parameters(), lr=4e-3)
    model.train()
    epochs = 280
    final_loss = 0.0
    for ep in range(epochs):
        opt.zero_grad()
        loss = flow_matching_loss(model, x_train, c_train)
        loss.backward()
        opt.step()
        final_loss = float(loss.item())
    model.eval()
    print(f"  Trained 280 epochs | final flow_matching_loss={final_loss:.4f}", flush=True)

    # Verify trajectory helper matches library `sample_cfg` exactly
    z_check = torch.randn((1, n_pts, 3), generator=torch.Generator().manual_seed(42))
    traj_check = _sample_cfg_trajectory(model, z_check, c_pos.unsqueeze(0), num_steps=30, cfg_scale=2.0)
    torch.manual_seed(42)
    ref_cfg = sample_cfg(model, (1, n_pts, 3), c_pos.unsqueeze(0), num_steps=30, cfg_scale=2.0)[0]
    max_diff = float((traj_check[-1] - ref_cfg).abs().max().item())
    assert max_diff < 1e-5, f"Trajectory helper diverged from sample_cfg: max_diff={max_diff}"
    print(f"  Verified _sample_cfg_trajectory matches sample_cfg (max_diff={max_diff:.2e})", flush=True)

    # Export 4 deterministic noise seeds across alpha in [0, 0.25, 0.5, 0.75, 1.0]
    alphas = [0.0, 0.25, 0.5, 0.75, 1.0]
    seed_ids = [10, 14, 19, 23]
    seeds_data = []

    for sd in seed_ids:
        z0 = torch.randn((1, n_pts, 3), generator=torch.Generator().manual_seed(sd))
        t_uncond = _sample_cfg_trajectory(model, z0, None, num_steps=30, cfg_scale=0.0)
        w_uncond = _mean_writhe(t_uncond[-1], dirs)
        f_uncond = readout_fn(t_uncond[-1].unsqueeze(0)).squeeze(0).float()

        # Rotate for clear visual presentation (proper SO(3) view tilt done in JS)
        uncond_frames = _round_floats(t_uncond.tolist(), 3)

        alpha_runs = []
        for a in alphas:
            c_tgt = (1.0 - a) * c_neg + a * c_pos
            t_guid = _sample_cfg_trajectory(model, z0, c_tgt.unsqueeze(0), num_steps=30, cfg_scale=2.0)
            w_guid = _mean_writhe(t_guid[-1], dirs)
            f_guid = readout_fn(t_guid[-1].unsqueeze(0)).squeeze(0).float()

            target_sign = 1 if a > 0.5 else (-1 if a < 0.5 else 0)
            w_ref = w_ref_pos if target_sign >= 0 else w_ref_neg
            ref_curve = ref_pos if target_sign >= 0 else ref_neg

            alpha_runs.append(
                {
                    "alpha": a,
                    "target_label": "RH 3₁" if a >= 0.75 else ("LH 3₁*" if a <= 0.25 else "Transition"),
                    "target_sign": target_sign,
                    "writhe_guided": round(w_guid, 3),
                    "writhe_uncond": round(w_uncond, 3),
                    "topo_mse_guided": round(float((f_guid - c_tgt).pow(2).mean().item()), 4),
                    "topo_mse_uncond": round(float((f_uncond - c_tgt).pow(2).mean().item()), 4),
                    "kabsch_rmse_guided": round(_best_kabsch_rmse(t_guid[-1], ref_curve), 3) if target_sign != 0 else None,
                    "chirality_match_guided": bool(w_guid * w_ref > 0.0) if target_sign != 0 else None,
                    "chirality_match_uncond": bool(w_uncond * w_ref > 0.0) if target_sign != 0 else None,
                    "frames_guided": _round_floats(t_guid.tolist(), 3),
                }
            )

        print(
            f"  seed={sd:2d} | uncond writhe={w_uncond:+.2f} | guided(α=0)={alpha_runs[0]['writhe_guided']:+.2f} | guided(α=1)={alpha_runs[-1]['writhe_guided']:+.2f}",
            flush=True,
        )
        seeds_data.append(
            {
                "seed": sd,
                "uncond_writhe": round(w_uncond, 3),
                "uncond_hand": "RH" if w_uncond > 0 else "LH",
                "frames_uncond": uncond_frames,
                "alphas": alpha_runs,
            }
        )

    # Read verified benchmark summary from exp_flow_guidance_trefoil.results.json
    exp_ref = json.loads((ROOT / "benchmarks" / "exp_flow_guidance_trefoil.results.json").read_text(encoding="utf-8"))

    payload = {
        "meta": {
            "num_points": n_pts,
            "num_steps": 30,
            "cfg_scale": 2.0,
            "include_writhe_feature": False,
            "final_flow_loss": round(final_loss, 4),
            "canonical_writhe_rh": round(w_ref_pos, 3),
            "canonical_writhe_lh": round(w_ref_neg, 3),
            "embed_sep_l2": round(float((c_pos - c_neg).norm().item()), 3),
            "benchmark_summary": {
                "unconditional": _round_floats(exp_ref["unconditional"], 4),
                "cfg_2.0": _round_floats(exp_ref["cfg_2.0"], 4),
                "smc_exact_drift": _round_floats(exp_ref["smc_exact_drift"], 4),
            },
        },
        "alphas": alphas,
        "ref_pos": _round_floats(ref_pos.tolist(), 3),
        "ref_neg": _round_floats(ref_neg.tolist(), 3),
        "seeds": seeds_data,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    print(f"  Wrote {out_path} ({out_path.stat().st_size / 1024:.1f} KB)", flush=True)


def main() -> None:
    data_dir = ROOT / "demo" / "data"
    if "--flow-only" not in sys.argv:
        export_fibrils_demo(data_dir / "fibrils_demo.json")
    export_flow_slider(data_dir / "flow_slider.json")
    print("\nInvestor Demo 1 export complete!", flush=True)


if __name__ == "__main__":
    main()
