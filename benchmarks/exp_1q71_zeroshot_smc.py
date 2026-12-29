"""Zero-Shot Inference-Time Steering Ablation on Un-Guarded Real PDB `1Q71` Base Model.

Tests Caveat #2 strictly on the **hard, non-saturated un-guarded pretrained `1Q71` base flow**
(`cfg = 0.0`, NO guardrail fine-tuning!) so active Feynman–Kac resampling genuinely fires
(`mean_resamples > 0`, `ESS < 0.55 * K`), and compares against strictly **equal-compute (`K=8`, `NFE=240`)
Best-of-K baselines** with identical selection energy `E(x)`:

  1. `base_k1_ode`         : Single-sample un-guarded base (`K=1`, `NFE=30`)
  2. `base_best8_topo_ode` : Best-of-8 (`K=8`, ODE, no resampling), pure Kauffman MSE
  3. `base_smc8_topo`      : FK-SMC (`K=8`, exact SDE + active resampling), pure Kauffman MSE
  4. `base_best8_clash_ode`: Best-of-8 (`K=8`, ODE, no resampling), clash-aware `E(x)`
  5. `base_best8_clash_sde`: Best-of-8 (`K=8`, exact SDE, NO resampling!), clash-aware `E(x)`
  6. `base_smc8_clash`     : FK-SMC (`K=8`, exact SDE + active resampling!), clash-aware `E(x)`
  7. `cfg_k1_finetuned`    : Fine-tuned `TopoAdaLNConditioner(zero_init=True)` (`K=1`, `NFE=30`)

Reports exact paired McNemar p-values, active resampling counts, ESS, held-out `1Q71` NMR
Models 17–20 RMSD (Å), pairwise diversity RMSD (Å), and ms/seed.
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "benchmarks") not in sys.path:
    sys.path.insert(0, str(ROOT / "benchmarks"))

from exp_1q71_smc_ablation import (  # noqa: E402
    _mcnemar_exact_p,
    _run_particle_sampler,
    _steric_energy_batch_ang,
)
from exp_lasso_1q71 import (  # noqa: E402
    COORD_SCALE,
    N_TOTAL,
    _min_rmsd_to_refs,
    _pairwise_rmsd,
    compute_1q71_topo_features,
    evaluate_1q71_oracle,
    generate_1q71_dataset,
    load_1q71_nmr_models,
)
from planar_eq.topology import KauffmanBraidReadout, fibonacci_sphere
from planar_eq.generative import (
    TopoAdaLNConditioner,
    TopoConditionedFlowNet,
    flow_matching_loss,
    make_kauffman_curve_readout,
    sample_cfg,
)


def _train_base_and_ft(seed: int = 42):
    torch.manual_seed(seed)
    all_models_ang, _ = load_1q71_nmr_models(download=True)
    train_models, test_models = all_models_ang[:16], all_models_ang[16:]
    x_train_ang, y_train = generate_1q71_dataset(train_models, num_per_class=96, seed=seed)
    x_train = x_train_ang / COORD_SCALE

    dirs = fibonacci_sphere(12)
    readout = KauffmanBraidReadout(out_dim=2, num_strands=2, q_mode="unit_circle", q_init_gamma=0.55)
    readout.eval()
    readout_fn = make_kauffman_curve_readout(readout, dirs, closed=False, max_strands=2)
    c_train = compute_1q71_topo_features(x_train, readout, readout_fn, dirs)
    topo_dim = c_train.shape[-1]
    idx_v = torch.tensor([i for i, y in enumerate(y_train) if y == "valid_threaded"])
    c_valid = c_train[idx_v].mean(dim=0)

    model = TopoConditionedFlowNet(topo_dim=topo_dim, hidden_dim=64, num_layers=3, num_heads=4, cfg_drop_prob=0.25)
    model.cond = TopoAdaLNConditioner(topo_dim=topo_dim, cond_dim=64, cfg_drop_prob=0.25, zero_init=True)
    base_params = [p for n, p in model.named_parameters() if "cond.topo_mlp" not in n and "cond.null_topo_emb" not in n]
    opt = torch.optim.Adam(base_params, lr=3.5e-3)
    B, bsz = x_train.shape[0], 72
    model.train()
    for _ in range(240):
        perm = torch.randperm(B)[:bsz]
        x1 = x_train[perm] - x_train[perm].mean(dim=1, keepdim=True)
        x0 = torch.randn_like(x1)
        x0 = x0 - x0.mean(dim=1, keepdim=True)
        t = torch.rand(bsz) * (1.0 - 2e-4) + 1e-4
        tv = t.view(bsz, 1, 1)
        opt.zero_grad()
        loss = torch.nn.functional.mse_loss(model(x0 * (1.0 - tv) + tv * x1, t, c_topo=None), x1 - x0)
        loss.backward()
        opt.step()

    pretrained_t = {k: v.detach().clone() for k, v in model.cond.time_mlp.state_dict().items()}
    model.cond = TopoAdaLNConditioner(topo_dim=topo_dim, cond_dim=64, cfg_drop_prob=0.25, zero_init=True)
    model.cond.time_mlp.load_state_dict(pretrained_t)
    base_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    ft_opt = torch.optim.Adam(model.parameters(), lr=2.5e-3)
    model.train()
    for _ in range(220):
        perm = torch.randperm(B)[:bsz]
        ft_opt.zero_grad()
        loss = flow_matching_loss(model, x_train[perm], c_train[perm])
        loss.backward()
        ft_opt.step()
    ft_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.eval()
    return model, base_state, ft_state, readout, readout_fn, dirs, c_valid, test_models


def main() -> None:
    t_all = time.perf_counter()
    print("Training 1Q71 base (time-only) + zero_init fine-tuned checkpoints...", flush=True)
    model, base_state, ft_state, readout, readout_fn, dirs, c_valid, test_models = _train_base_and_ft(seed=42)
    eval_seeds = [2000 + i for i in range(64)]

    def topo_energy_fn(x_scaled: torch.Tensor) -> torch.Tensor:
        f = compute_1q71_topo_features(x_scaled, readout, readout_fn, dirs)
        return (f - c_valid.unsqueeze(0)).pow(2).mean(dim=-1)

    def clash_energy_fn(x_scaled: torch.Tensor) -> torch.Tensor:
        e_t = topo_energy_fn(x_scaled)
        e_s, e_n, e_r = _steric_energy_batch_ang(x_scaled * COORD_SCALE, d_safe=2.6, d_node_safe=2.3, ring_gap_soft=6.8)
        return e_t + 10.0 * e_s + 5.0 * e_n + 4.0 * e_r

    def eval_method(name: str, fn) -> Tuple[Dict[str, object], List[bool]]:
        t0 = time.perf_counter()
        samples, res_cnts, ess_vals = [], [], []
        for sd in eval_seeds:
            s, rc, em = fn(sd)
            samples.append(s)
            res_cnts.append(rc)
            ess_vals.append(em)
        elapsed = time.perf_counter() - t0
        stack = torch.stack(samples, dim=0)
        counts = {"valid_threaded": 0, "unthreaded": 0, "self_piercing_clash": 0, "double_pierced": 0, "broken_ring": 0}
        flags, rmsds, dists = [], [], []
        for i in range(stack.shape[0]):
            info = evaluate_1q71_oracle(stack[i])
            counts[str(info["category"])] += 1
            flags.append(bool(info["valid"]))
            dists.append(float(info["min_tail_ring_dist"]))
            if info["valid"]:
                rmsds.append(_min_rmsd_to_refs(stack[i], test_models))
        div = _pairwise_rmsd(stack, max_n=32)
        d = {
            "n": len(eval_seeds),
            "valid_count": counts["valid_threaded"],
            "valid_rate": counts["valid_threaded"] / len(eval_seeds),
            "counts": counts,
            "mean_heldout_rmsd_ang": round(sum(rmsds) / len(rmsds), 3) if rmsds else None,
            "diversity_pairwise_rmsd_ang": round(div, 3),
            "mean_min_dist_ang": round(sum(dists) / len(dists), 3),
            "mean_resamples": round(sum(res_cnts) / len(res_cnts), 2),
            "mean_ess": round(sum(ess_vals) / len(ess_vals), 2),
            "sec_total": round(elapsed, 2),
            "ms_per_seed": round(1000.0 * elapsed / len(eval_seeds), 1),
        }
        rmsd_s = f"{d['mean_heldout_rmsd_ang']:.3f}Å" if d["mean_heldout_rmsd_ang"] is not None else "  —  "
        print(
            f"  {name:<24} | Valid: {d['valid_count']:2d}/64 ({d['valid_rate']*100:5.1f}%) | "
            f"clash={counts['self_piercing_clash']:2d} unthr={counts['unthreaded']:2d} brk={counts['broken_ring']:1d} | "
            f"RMSD={rmsd_s} div={div:.3f}Å | resamp={d['mean_resamples']:.2f} ESS={d['mean_ess']:.2f} | {d['ms_per_seed']:.0f}ms",
            flush=True,
        )
        return d, flags

    print("\n=== Zero-Shot Inference-Time Steering on UN-GUARDED 1Q71 Base (cfg=0.0, K=8, NFE=240) ===", flush=True)
    results, flags_map = {}, {}

    model.load_state_dict(base_state)
    model.eval()
    results["base_k1_ode"], flags_map["base_k1_ode"] = eval_method(
        "Base K=1 (ODE)",
        lambda sd: (
            ((torch.manual_seed(sd) and None) or (sample_cfg(model, (1, N_TOTAL, 3), None, num_steps=30, cfg_scale=0.0)[0] * COORD_SCALE)),
            0, 1.0,
        ),
    )
    results["base_best8_topo_ode"], flags_map["base_best8_topo_ode"] = eval_method(
        "Base Best-of-8 (topo)",
        lambda sd: _run_particle_sampler(model, topo_energy_fn, c_valid, sd, num_particles=8, cfg_scale=0.0, use_sde=False, use_resampling=False),
    )
    results["base_smc8_topo"], flags_map["base_smc8_topo"] = eval_method(
        "Base FK-SMC 8 (topo)",
        lambda sd: _run_particle_sampler(
            model, topo_energy_fn, c_valid, sd, num_particles=8, cfg_scale=0.0, use_sde=True, sde_noise=0.16,
            use_resampling=True, beta=25.0, steer_t_range=(0.30, 0.94), steer_every=2, ess_frac=0.60,
        ),
    )
    results["base_best8_clash_ode"], flags_map["base_best8_clash_ode"] = eval_method(
        "Base Best-of-8 (clash)",
        lambda sd: _run_particle_sampler(model, clash_energy_fn, c_valid, sd, num_particles=8, cfg_scale=0.0, use_sde=False, use_resampling=False),
    )
    results["base_best8_clash_sde"], flags_map["base_best8_clash_sde"] = eval_method(
        "Base Best-of-8 (c+SDE)",
        lambda sd: _run_particle_sampler(
            model, clash_energy_fn, c_valid, sd, num_particles=8, cfg_scale=0.0, use_sde=True, sde_noise=0.16, use_resampling=False,
        ),
    )
    results["base_smc8_clash"], flags_map["base_smc8_clash"] = eval_method(
        "Base FK-SMC 8 (clash)",
        lambda sd: _run_particle_sampler(
            model, clash_energy_fn, c_valid, sd, num_particles=8, cfg_scale=0.0, use_sde=True, sde_noise=0.16,
            use_resampling=True, beta=12.0, steer_t_range=(0.30, 0.94), steer_every=2, ess_frac=0.60,
        ),
    )

    model.load_state_dict(ft_state)
    model.eval()
    results["cfg_k1_finetuned"], flags_map["cfg_k1_finetuned"] = eval_method(
        "CFG K=1 (finetuned)",
        lambda sd: (
            ((torch.manual_seed(sd) and None) or (sample_cfg(model, (1, N_TOTAL, 3), c_valid.unsqueeze(0), num_steps=30, cfg_scale=2.0)[0] * COORD_SCALE)),
            0, 1.0,
        ),
    )

    def pair_test(a_key: str, b_key: str) -> Dict[str, object]:
        fa, fb = flags_map[a_key], flags_map[b_key]
        a_only = sum(1 for x, y in zip(fa, fb) if x and not y)
        b_only = sum(1 for x, y in zip(fa, fb) if y and not x)
        return {"a": a_key, "b": b_key, "a_only_valid": a_only, "b_only_valid": b_only, "exact_mcnemar_p": _mcnemar_exact_p(a_only, b_only)}

    sig = {
        "smc_topo_vs_best8_topo": pair_test("base_smc8_topo", "base_best8_topo_ode"),
        "smc_clash_vs_best8_clash_ode": pair_test("base_smc8_clash", "base_best8_clash_ode"),
        "smc_clash_vs_best8_clash_sde": pair_test("base_smc8_clash", "base_best8_clash_sde"),
        "smc_clash_vs_base_k1": pair_test("base_smc8_clash", "base_k1_ode"),
        "smc_clash_vs_cfg_k1": pair_test("base_smc8_clash", "cfg_k1_finetuned"),
    }
    print("\n=== Paired Exact McNemar Tests ===", flush=True)
    for k, v in sig.items():
        print(f"  {k:<30}: +{v['a_only_valid']} / -{v['b_only_valid']} | p = {v['exact_mcnemar_p']:.4g}", flush=True)

    payload = {
        "pdb_id": "1Q71",
        "regime": "zero_shot_steering_on_unguarded_base_cfg0",
        "n_eval": 64,
        "num_particles": 8,
        "num_steps": 30,
        "sde_noise": 0.16,
        "beta_topo": 25.0,
        "beta_clash": 12.0,
        "ess_frac": 0.60,
        "total_elapsed_sec": round(time.perf_counter() - t_all, 2),
        "methods": results,
        "paired_mcnemar": sig,
    }
    out = Path(__file__).with_suffix(".results.json")
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved {out} (total {payload['total_elapsed_sec']:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
