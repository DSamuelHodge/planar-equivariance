"""High-Value Follow-Up: Equal-Compute Feynman–Kac SMC vs. Best-of-K on Real PDB `1Q71`.

Directly tests Caveat #2 on the **real non-saturated Microcin J25 (`1Q71`) regime**, where
single-sample CFG (`K=1`) achieves `52/64 (81.25%)` with **`12` honest residual clashes**.

Compares 6 strictly compute-matched configurations across ALL 64 held-out seeds (`2000..2063`):
  1. `cfg_k1`               : Single-sample CFG (`K=1`, `NFE=30`) — baseline checkpoint
  2. `best_of_k_topo`       : Best-of-K (`K=8`, `NFE=240`, ODE, no resampling), scored by pure Kauffman MSE
  3. `smc_topo_only`        : Feynman–Kac SMC (`K=8`, `NFE=240`, exact SDE drift, pure Kauffman MSE)
  4. `best_of_k_clash_ode`  : Best-of-K (`K=8`, `NFE=240`, ODE, no resampling), scored by composite `E(x)`
  5. `best_of_k_clash_sde`  : Best-of-K (`K=8`, `NFE=240`, exact SDE drift, NO resampling!), scored by `E(x)`
  6. `smc_clash_aware`      : Feynman–Kac SMC (`K=8`, `NFE=240`, exact SDE drift + ESS-gated resampling!), `E(x)`

Composite energy `E(x)` uses **continuous, oracle-label-free steric repulsion + pure Kauffman MSE**:
  `E(x) = ||f_kauffman(x) - c_valid||^2
        + w_steric * relu((d_safe - min_tail_ring_dist) / d_safe)^2
        + w_node   * relu((d_node_safe - min_nonadj_dist) / d_node_safe)^2
        + w_ring   * relu((ring_gap - 7.0) / 1.5)^2`

Also reports **paired exact McNemar p-values**, **active resampling stats (`ESS`, `num_resamples`)**,
**per-seed runtime**, **held-out `1Q71` NMR Models 17–20 RMSD (Å)**, and **diversity RMSD (Å)**.
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List, Tuple

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "benchmarks") not in sys.path:
    sys.path.insert(0, str(ROOT / "benchmarks"))

from exp_lasso_1q71 import (  # noqa: E402
    COORD_SCALE,
    D_CLASH_ANG,
    D_NODE_CLASH_ANG,
    N_RING,
    N_TOTAL,
    _kabsch_rmsd,
    _min_rmsd_to_refs,
    _pairwise_rmsd,
    compute_1q71_topo_features,
    evaluate_1q71_oracle,
    generate_1q71_dataset,
    load_1q71_nmr_models,
)
from exp_lasso_guardrail import _seg_seg_dist  # noqa: E402
from planar_eq.topology import KauffmanBraidReadout, fibonacci_sphere
from planar_eq.generative import (
    TopoAdaLNConditioner,
    TopoConditionedFlowNet,
    flow_matching_loss,
    make_kauffman_curve_readout,
    sample_cfg,
)
from planar_eq.generative.flow_guidance import _cfg_velocity, _systematic_resample  # noqa: E402


# ---------------------------------------------------------------------------
# Fast Vectorized Continuous Steric-Clash Energy (NO discrete valid/invalid label)
# ---------------------------------------------------------------------------

def _steric_energy_batch_ang(
    coords_ang: torch.Tensor,
    *,
    d_safe: float = 2.45,
    d_node_safe: float = 2.25,
    ring_gap_soft: float = 6.8,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute `(E_steric, E_node, E_ring)` continuous penalties for a batch `(K, 21, 3)` in Å."""
    pts = coords_ang.detach().to(device="cpu", dtype=torch.float64)
    K = pts.shape[0]
    e_steric = torch.zeros(K, dtype=torch.float64)
    e_node = torch.zeros(K, dtype=torch.float64)
    e_ring = torch.zeros(K, dtype=torch.float64)

    for b in range(K):
        x = pts[b]
        ring = x[:N_RING]
        tail = x[N_RING:]

        # Ring closure soft penalty
        rg = float(torch.linalg.norm(ring[-1] - ring[0]).item())
        if rg > ring_gap_soft:
            e_ring[b] = ((rg - ring_gap_soft) / 1.5) ** 2

        # Tail-edge vs ring-edge minimum distance (continuous steric barrier)
        min_tr = float("inf")
        steric_acc = 0.0
        for k in range(1, tail.shape[0] - 1):
            q1, q2 = tail[k], tail[k + 1]
            for i in range(N_RING):
                p1, p2 = ring[i], ring[(i + 1) % N_RING]
                d, _, _ = _seg_seg_dist(p1, p2, q1, q2)
                if d < min_tr:
                    min_tr = d
                if d < d_safe:
                    steric_acc += ((d_safe - d) / d_safe) ** 2
        e_steric[b] = steric_acc

        # Non-adjacent node-node soft repulsion
        node_acc = 0.0
        for i in range(N_TOTAL):
            for j in range(i + 2, N_TOTAL):
                if (i == 0 and j == N_RING - 1) or (i == N_RING - 1 and j == N_RING):
                    continue
                d = float(torch.linalg.norm(x[i] - x[j]).item())
                if d < d_node_safe:
                    node_acc += ((d_node_safe - d) / d_node_safe) ** 2
        e_node[b] = node_acc

    return e_steric.float(), e_node.float(), e_ring.float()


def _mcnemar_exact_p(b: int, c: int) -> float:
    """Two-sided exact McNemar binomial p-value for discordant pairs `(b, c)`."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    # Sum binomial tails <= k
    tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return min(1.0, 2.0 * tail)


@torch.no_grad()
def _run_particle_sampler(
    model: torch.nn.Module,
    energy_fn: Callable[[torch.Tensor], torch.Tensor],
    c_valid: torch.Tensor,
    seed: int,
    *,
    num_particles: int = 8,
    num_steps: int = 30,
    cfg_scale: float = 2.0,
    use_sde: bool = False,
    sde_noise: float = 0.14,
    use_resampling: bool = False,
    beta: float = 4.0,
    steer_t_range: Tuple[float, float] = (0.35, 0.94),
    steer_every: int = 2,
    ess_frac: float = 0.55,
) -> Tuple[torch.Tensor, int, float]:
    """Unified equal-NFE particle sampler covering ODE Best-of-K, SDE Best-of-K, and FK-SMC."""
    torch.manual_seed(seed)
    K = num_particles
    c_batch = c_valid.unsqueeze(0).expand(K, -1)

    x = torch.randn(K, N_TOTAL, 3, dtype=torch.float32)
    x = x - x.mean(dim=1, keepdim=True)
    dt = 1.0 / num_steps
    sqrt_dt = math.sqrt(dt)
    t_start, t_end = steer_t_range

    log_w = torch.zeros(K, dtype=torch.float32)
    prev_log_pot = torch.zeros(K, dtype=torch.float32)
    num_resamples = 0
    ess_hist: List[float] = []

    for step in range(num_steps):
        t_val = step * dt
        t = torch.full((K,), t_val, dtype=torch.float32)
        v = _cfg_velocity(model, x, t, c_batch, cfg_scale)

        if use_resampling and (t_start <= t_val <= t_end) and (step % steer_every == 0):
            x_1_hat = x + (1.0 - t_val) * v
            e_hat = energy_fn(x_1_hat)
            log_pot = -beta * e_hat
            log_w = log_w + (log_pot - prev_log_pot)
            prev_log_pot = log_pot

            probs = torch.softmax(log_w, dim=0)
            ess = float((1.0 / probs.pow(2).sum()).item())
            ess_hist.append(ess)

            if ess < ess_frac * K:
                idx = _systematic_resample(log_w)
                x = x[idx]
                v = v[idx]
                prev_log_pot = prev_log_pot[idx]
                log_w.zero_()
                num_resamples += 1

        if use_sde and step < num_steps - 1:
            sigma_t = sde_noise * math.sqrt(max(0.0, 1.0 - t_val))
            # Exact Gaussian rectified-flow score drift preserving p_t(x_t)
            score = (t_val * v - x) / max(1.0 - t_val, 1e-2)
            drift = v + 0.5 * (sigma_t * sigma_t) * score
            noise = torch.randn_like(x)
            noise = noise - noise.mean(dim=1, keepdim=True)
            x = x + dt * drift + sigma_t * sqrt_dt * noise
        else:
            x = x + dt * v

    # Final selection among the K surviving particles using the exact same energy_fn
    final_e = energy_fn(x)
    best_idx = int(torch.argmin(final_e).item())
    mean_ess = sum(ess_hist) / len(ess_hist) if ess_hist else float(K)
    return x[best_idx] * COORD_SCALE, num_resamples, mean_ess


def _train_1q71_model(seed: int = 42) -> Tuple[torch.nn.Module, KauffmanBraidReadout, Callable, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Train exact same 1Q71 checkpoint as `exp_lasso_1q71.py` (verifying 15/64 -> 52/64)."""
    torch.manual_seed(seed)
    all_models_ang, _ = load_1q71_nmr_models(download=True)
    train_models = all_models_ang[:16]
    test_models = all_models_ang[16:]

    x_train_ang, y_train = generate_1q71_dataset(train_models, num_per_class=96, seed=seed)
    x_train = x_train_ang / COORD_SCALE

    dirs = fibonacci_sphere(12)
    readout = KauffmanBraidReadout(out_dim=2, num_strands=2, q_mode="unit_circle", q_init_gamma=0.55)
    readout.eval()
    readout_fn = make_kauffman_curve_readout(readout, dirs, closed=False, max_strands=2)
    c_train = compute_1q71_topo_features(x_train, readout, readout_fn, dirs)
    topo_dim = c_train.shape[-1]

    idx_v = torch.tensor([i for i, y in enumerate(y_train) if y == "valid_threaded"])
    c_valid_proto = c_train[idx_v].mean(dim=0)

    model = TopoConditionedFlowNet(topo_dim=topo_dim, hidden_dim=64, num_layers=3, num_heads=4, cfg_drop_prob=0.25)
    model.cond = TopoAdaLNConditioner(topo_dim=topo_dim, cond_dim=64, cfg_drop_prob=0.25, zero_init=True)

    # Stage 1: time-only pretrain
    base_params = [p for n, p in model.named_parameters() if "cond.topo_mlp" not in n and "cond.null_topo_emb" not in n]
    base_opt = torch.optim.Adam(base_params, lr=3.5e-3)
    B, bsz = x_train.shape[0], 72
    model.train()
    for _ in range(240):
        perm = torch.randperm(B)[:bsz]
        x1_c = x_train[perm] - x_train[perm].mean(dim=1, keepdim=True)
        x0 = torch.randn_like(x1_c)
        x0 = x0 - x0.mean(dim=1, keepdim=True)
        t = torch.rand(bsz) * (1.0 - 2e-4) + 1e-4
        tv = t.view(bsz, 1, 1)
        base_opt.zero_grad()
        loss = torch.nn.functional.mse_loss(model(x0 * (1.0 - tv) + tv * x1_c, t, c_topo=None), x1_c - x0)
        loss.backward()
        base_opt.step()

    pretrained_t = {k: v.detach().clone() for k, v in model.cond.time_mlp.state_dict().items()}
    model.cond = TopoAdaLNConditioner(topo_dim=topo_dim, cond_dim=64, cfg_drop_prob=0.25, zero_init=True)
    model.cond.time_mlp.load_state_dict(pretrained_t)

    # Stage 2: guardrail fine-tune
    ft_opt = torch.optim.Adam(model.parameters(), lr=2.5e-3)
    model.train()
    for _ in range(220):
        perm = torch.randperm(B)[:bsz]
        ft_opt.zero_grad()
        loss = flow_matching_loss(model, x_train[perm], c_train[perm])
        loss.backward()
        ft_opt.step()
    model.eval()
    return model, readout, readout_fn, dirs, c_valid_proto, test_models


def main() -> None:
    print("Training exact 1Q71 checkpoint (Models 1–16 train, 17–20 held out)...", flush=True)
    t_start_all = time.perf_counter()
    model, readout, readout_fn, dirs, c_valid, test_models = _train_1q71_model(seed=42)
    eval_seeds = [2000 + i for i in range(64)]

    def topo_energy_fn(x_scaled: torch.Tensor) -> torch.Tensor:
        f = compute_1q71_topo_features(x_scaled, readout, readout_fn, dirs)
        return (f - c_valid.unsqueeze(0)).pow(2).mean(dim=-1)

    def clash_energy_fn(x_scaled: torch.Tensor) -> torch.Tensor:
        e_topo = topo_energy_fn(x_scaled)
        e_s, e_n, e_r = _steric_energy_batch_ang(x_scaled * COORD_SCALE, d_safe=2.45, d_node_safe=2.25, ring_gap_soft=6.8)
        return e_topo + 12.0 * e_s + 6.0 * e_n + 4.0 * e_r

    def eval_method(name: str, fn) -> Tuple[Dict[str, object], List[bool]]:
        t0 = time.perf_counter()
        samples = []
        res_cnts = []
        ess_vals = []
        for sd in eval_seeds:
            s, r_cnt, ess_m = fn(sd)
            samples.append(s)
            res_cnts.append(r_cnt)
            ess_vals.append(ess_m)
        elapsed = time.perf_counter() - t0
        stack = torch.stack(samples, dim=0)

        counts = {"valid_threaded": 0, "unthreaded": 0, "self_piercing_clash": 0, "double_pierced": 0, "broken_ring": 0}
        flags: List[bool] = []
        rmsds = []
        dists = []
        for i in range(stack.shape[0]):
            info = evaluate_1q71_oracle(stack[i])
            counts[str(info["category"])] += 1
            flags.append(bool(info["valid"]))
            dists.append(float(info["min_tail_ring_dist"]))
            if info["valid"]:
                rmsds.append(_min_rmsd_to_refs(stack[i], test_models))

        div = _pairwise_rmsd(stack, max_n=32)
        res = {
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
        print(
            f"  {name:<22} | Valid: {res['valid_count']:2d}/64 ({res['valid_rate']*100:5.1f}%) | "
            f"clash={counts['self_piercing_clash']:2d} unthr={counts['unthreaded']:2d} brk={counts['broken_ring']:1d} | "
            f"RMSD={res['mean_heldout_rmsd_ang']:.3f}Å div={div:.3f}Å | "
            f"resamp={res['mean_resamples']:.2f} ESS={res['mean_ess']:.2f} | {res['ms_per_seed']:.0f}ms/seed",
            flush=True,
        )
        return res, flags

    print("\n=== Equal-Compute 1Q71 SMC vs Best-of-K Ablation (64 held-out seeds, K=8, NFE=240) ===", flush=True)
    results: Dict[str, Dict[str, object]] = {}
    flags_map: Dict[str, List[bool]] = {}

    # 1. Single-sample CFG (K=1, NFE=30)
    results["cfg_k1"], flags_map["cfg_k1"] = eval_method(
        "CFG K=1 (ODE)",
        lambda sd: (
            ((torch.manual_seed(sd) and None) or (sample_cfg(model, (1, N_TOTAL, 3), c_valid.unsqueeze(0), num_steps=30, cfg_scale=2.0)[0] * COORD_SCALE)),
            0,
            1.0,
        ),
    )

    # 2. Best-of-K (K=8, ODE, pure Kauffman MSE)
    results["best_of_k_topo"], flags_map["best_of_k_topo"] = eval_method(
        "Best-of-8 (topo ODE)",
        lambda sd: _run_particle_sampler(model, topo_energy_fn, c_valid, sd, num_particles=8, use_sde=False, use_resampling=False),
    )

    # 3. FK-SMC (K=8, exact SDE, pure Kauffman MSE)
    results["smc_topo_only"], flags_map["smc_topo_only"] = eval_method(
        "FK-SMC 8 (topo SDE)",
        lambda sd: _run_particle_sampler(
            model, topo_energy_fn, c_valid, sd, num_particles=8, use_sde=True, sde_noise=0.14,
            use_resampling=True, beta=6.0, steer_t_range=(0.35, 0.94), steer_every=2, ess_frac=0.55,
        ),
    )

    # 4. Best-of-K (K=8, ODE, clash-aware E(x))
    results["best_of_k_clash_ode"], flags_map["best_of_k_clash_ode"] = eval_method(
        "Best-of-8 (clash ODE)",
        lambda sd: _run_particle_sampler(model, clash_energy_fn, c_valid, sd, num_particles=8, use_sde=False, use_resampling=False),
    )

    # 5. Best-of-K (K=8, exact SDE, NO resampling — isolates resampling effect!)
    results["best_of_k_clash_sde"], flags_map["best_of_k_clash_sde"] = eval_method(
        "Best-of-8 (clash SDE)",
        lambda sd: _run_particle_sampler(
            model, clash_energy_fn, c_valid, sd, num_particles=8, use_sde=True, sde_noise=0.14, use_resampling=False,
        ),
    )

    # 6. FK-SMC (K=8, exact SDE + ESS-gated resampling, clash-aware E(x))
    results["smc_clash_aware"], flags_map["smc_clash_aware"] = eval_method(
        "FK-SMC 8 (clash SDE)",
        lambda sd: _run_particle_sampler(
            model, clash_energy_fn, c_valid, sd, num_particles=8, use_sde=True, sde_noise=0.14,
            use_resampling=True, beta=4.0, steer_t_range=(0.35, 0.94), steer_every=2, ess_frac=0.55,
        ),
    )

    # Paired exact McNemar significance tests
    def pair_test(a_key: str, b_key: str) -> Dict[str, object]:
        fa, fb = flags_map[a_key], flags_map[b_key]
        a_only = sum(1 for x, y in zip(fa, fb) if x and not y)
        b_only = sum(1 for x, y in zip(fa, fb) if y and not x)
        p = _mcnemar_exact_p(a_only, b_only)
        return {"a": a_key, "b": b_key, "a_only_valid": a_only, "b_only_valid": b_only, "exact_mcnemar_p": p}

    sig = {
        "smc_clash_vs_cfg_k1": pair_test("smc_clash_aware", "cfg_k1"),
        "smc_clash_vs_best8_topo": pair_test("smc_clash_aware", "best_of_k_topo"),
        "smc_clash_vs_best8_clash_ode": pair_test("smc_clash_aware", "best_of_k_clash_ode"),
        "smc_clash_vs_best8_clash_sde": pair_test("smc_clash_aware", "best_of_k_clash_sde"),
        "smc_topo_vs_best8_topo": pair_test("smc_topo_only", "best_of_k_topo"),
    }
    print("\n=== Paired Exact McNemar Tests ===", flush=True)
    for k, v in sig.items():
        print(f"  {k:<30}: +{v['a_only_valid']} / -{v['b_only_valid']} | p = {v['exact_mcnemar_p']:.4g}", flush=True)

    payload = {
        "pdb_id": "1Q71",
        "n_eval": len(eval_seeds),
        "num_particles": 8,
        "num_steps": 30,
        "cfg_scale": 2.0,
        "sde_noise": 0.14,
        "clash_weights": {"w_steric": 12.0, "w_node": 6.0, "w_ring": 4.0, "d_safe_ang": 2.45, "d_node_safe_ang": 2.25},
        "total_elapsed_sec": round(time.perf_counter() - t_start_all, 2),
        "methods": results,
        "paired_mcnemar": sig,
    }
    out_path = Path(__file__).with_suffix(".results.json")
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path} (total {payload['total_elapsed_sec']:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
