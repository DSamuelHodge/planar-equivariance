"""3-Scaffold Therapeutic Peptide Benchmark for Frozen SE(3) Flow Backbones (FrameFlow).

Evaluates zero-retraining inference-time Feynman–Kac / SMC steering across four real
RCSB PDB NMR ensembles spanning three distinct topological families:
  1. Cystine-knot / knottin (PRIORITY): `1NB1` (kalata B1, CCK cyclotide) & `2IT7` (EETI-II, linear ICK).
  2. Lasso peptide #2 (beyond `1Q71`): `2LTI` (astexin-1, 9-res ring + 14-res tail).
  3. Cyclic cystine ladder (control): `1HVZ` (RTD-1, 3 parallel non-knotted disulfides).

Runs the strict 4-way ablation at matched particle count `K`, step count `T`, and SDE noise:
  1. `unguarded`          (frozen backbone, no steering)
  2. `steric_only`        (continuous clash + SS/cyclic closure penalty only)
  3. `abelian_steric`     (writhe + |writhe| + crossings + Gauss `Lk` + steric)
  4. `uq_sl2_steric`      (non-abelian `U_q(sl_2)` `KauffmanBraidReadout` + steric)

Usage:
  Local CPU smoke/verification (deterministic frozen SE(3) test backbone):
    uv run --no-sync python benchmarks/bench_3scaffold_frameflow.py --mode local
  Colab L4 with real frozen `microsoft/protein-frame-flow`:
    python benchmarks/bench_3scaffold_frameflow.py --mode frameflow --num-seeds 32 --num-particles 8
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional

import torch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from planar_eq.domains.bio import (  # noqa: E402
    PRIMARY_THREE_SCAFFOLD_IDS,
    SCAFFOLD_SPECS,
    ScaffoldSpec,
    compute_abelian_scaffold_features,
    compute_uq_sl2_scaffold_features,
    evaluate_scaffold_oracle,
    generate_scaffold_decoys,
    kabsch_rmsd,
    load_scaffold_nmr_models,
    make_scaffold_energy_fn,
    pairwise_rmsd,
)
from planar_eq.generative import (  # noqa: E402
    FrameFlowAdapter,
    SteerableFlowAdapter,
    SyntheticSE3BackboneAdapter,
    run_steered_smc,
)
from planar_eq.topology import KauffmanBraidReadout, fibonacci_sphere  # noqa: E402
from planar_eq.topology.cpp_kernels import load_cpp_topology_lib  # noqa: E402
from planar_eq.topology.cuda_projection import load_kauffman_lib  # noqa: E402


def _detect_native_backend(device: torch.device) -> str:
    cuda_ok = device.type == "cuda" and load_kauffman_lib(device) is not None
    cpp_ok = load_cpp_topology_lib() is not None
    if cuda_ok and cpp_ok:
        return "CUDA + C++ -O3"
    if cuda_ok:
        return "CUDA"
    if cpp_ok:
        return "C++ -O3"
    return "NONE (no g++/clang++/nvcc found — slow fallback)"


def _build_local_adapter(
    spec: ScaffoldSpec,
    train_models: torch.Tensor,
    seed: int,
) -> SyntheticSE3BackboneAdapter:
    """Build a realistic multi-mode frozen SE(3) test backbone (25% valid, 75% failure modes)."""
    decoys = generate_scaffold_decoys(train_models, spec, num_per_kind=2, seed=seed)
    mode_list = [train_models[0]]
    for k in ("mirror_threaded", "unthreaded", "false_pierced", "self_piercing_clash", "broken_disulfide"):
        if k in decoys and decoys[k]:
            mode_list.append(decoys[k][0])
    templates = torch.stack(mode_list, dim=0)
    # 25% valid, 75% distributed across realistic failure modes
    if templates.shape[0] > 1:
        probs = torch.empty(templates.shape[0], dtype=torch.float64)
        probs[0] = 0.25
        probs[1:] = 0.75 / (templates.shape[0] - 1)
    else:
        probs = torch.ones(1, dtype=torch.float64)
    return SyntheticSE3BackboneAdapter(templates, probs, drift_jitter=0.06, seed=seed)


def _load_real_frameflow_adapter(device: torch.device) -> FrameFlowAdapter:
    """Load frozen `microsoft/protein-frame-flow` weights when installed in the environment."""
    try:
        from experiments import inference_se3_flows  # type: ignore  # noqa: F401
        from models import flow_module  # type: ignore  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "FrameFlow (`microsoft/protein-frame-flow`) is not installed in this environment. "
            "Run with `--mode local` on CPU, or install FrameFlow + weights on Colab L4."
        ) from exc
    raise NotImplementedError(
        "Pass your loaded `(model, flow_matcher)` directly into `FrameFlowAdapter(model, flow_matcher=fm)`."
    )


def _feature_separations(
    spec: ScaffoldSpec,
    train_models: torch.Tensor,
    readout: KauffmanBraidReadout,
    dirs: torch.Tensor,
) -> Dict[str, Dict[str, float]]:
    """Measure valid-vs-decoy prototype separation for Abelian vs U_q(sl_2) readouts."""
    decoys = generate_scaffold_decoys(train_models, spec, num_per_kind=6, seed=11)
    ab_v = compute_abelian_scaffold_features(train_models, spec, dirs).mean(dim=0)
    uq_v = compute_uq_sl2_scaffold_features(train_models, spec, readout, dirs).mean(dim=0)
    out: Dict[str, Dict[str, float]] = {"abelian": {}, "uq_sl2": {}}
    for k, items in decoys.items():
        bt = torch.stack(items, dim=0)
        ab_d = compute_abelian_scaffold_features(bt, spec, dirs).mean(dim=0)
        uq_d = compute_uq_sl2_scaffold_features(bt, spec, readout, dirs).mean(dim=0)
        out["abelian"][k] = round(float((ab_v - ab_d).norm().item()), 4)
        out["uq_sl2"][k] = round(float((uq_v - uq_d).norm().item()), 4)
    return out


def run_benchmark(
    *,
    mode: str = "local",
    pdb_ids: List[str] = list(PRIMARY_THREE_SCAFFOLD_IDS),
    num_seeds: int = 16,
    num_particles: int = 8,
    num_steps: int = 20,
    sde_noise: float = 0.16,
    rot_sde_noise: float = 0.10,
    beta: float = 8.0,
    w_topo: float = 4.0,
    w_steric: float = 1.0,
    num_views: int = 12,
    device_str: str = "cpu",
    allow_fallback: bool = False,
    save_json: Optional[Path] = None,
) -> Dict[str, object]:
    device = torch.device(device_str)
    backend = _detect_native_backend(device)
    print(f"Active topology backend: {backend} | device={device}", flush=True)
    if backend.startswith("NONE") and not allow_fallback:
        raise RuntimeError(
            "No native C++/CUDA compiler (g++/clang++/nvcc) found in this environment. "
            "Run on Colab L4 / Linux with compilers installed so native kernels execute, "
            "or pass --allow-fallback for a non-benchmark sanity check."
        )
    dirs = fibonacci_sphere(num_views).to(device)
    readout = KauffmanBraidReadout(
        out_dim=2, num_strands=3, q_mode="unit_circle", q_init_gamma=0.55
    ).to(device).eval()

    frameflow_adapter: Optional[FrameFlowAdapter] = None
    if mode == "frameflow":
        frameflow_adapter = _load_real_frameflow_adapter(device)

    results: Dict[str, object] = {
        "mode": mode,
        "num_seeds": num_seeds,
        "num_particles": num_particles,
        "num_steps": num_steps,
        "sde_noise": sde_noise,
        "rot_sde_noise": rot_sde_noise,
        "beta": beta,
        "w_topo": w_topo,
        "w_steric": w_steric,
        "scaffolds": {},
    }

    for pdb_id in pdb_ids:
        spec = SCAFFOLD_SPECS[pdb_id.upper()]
        all_models, _, _ = load_scaffold_nmr_models(spec, download=True)
        n_split = max(1, int(0.8 * all_models.shape[0]))
        train_models = all_models[:n_split]
        test_models = all_models[n_split:]
        oracle_pass = sum(1 for i in range(all_models.shape[0]) if evaluate_scaffold_oracle(all_models[i], spec)["valid"])

        seps = _feature_separations(spec, train_models, readout, dirs)
        c_ab = compute_abelian_scaffold_features(train_models, spec, dirs).mean(dim=0)
        c_uq = compute_uq_sl2_scaffold_features(train_models, spec, readout, dirs).mean(dim=0)

        methods: Dict[str, Optional[Callable[[torch.Tensor], torch.Tensor]]] = {
            "unguarded": None,
            "steric_only": make_scaffold_energy_fn(spec, "steric", w_steric=w_steric),
            "abelian_steric": make_scaffold_energy_fn(
                spec, "abelian_steric", c_target=c_ab, dirs=dirs, w_topo=w_topo, w_steric=w_steric
            ),
            "uq_sl2_steric": make_scaffold_energy_fn(
                spec, "uq_sl2_steric", c_target=c_uq, readout=readout, dirs=dirs, w_topo=w_topo, w_steric=w_steric
            ),
        }

        print(f"\n=== {pdb_id} | {spec.name} (NMR oracle valid: {oracle_pass}/{all_models.shape[0]}) ===", flush=True)
        print(f"  Prototype sep (Abelian) : {seps['abelian']}", flush=True)
        print(f"  Prototype sep (U_q(sl2)): {seps['uq_sl2']}", flush=True)

        scaf_out: Dict[str, object] = {
            "name": spec.name,
            "kind": spec.kind,
            "num_residues": spec.num_residues,
            "nmr_valid": f"{oracle_pass}/{all_models.shape[0]}",
            "separations": seps,
            "methods": {},
        }

        for mname, e_fn in methods.items():
            samples: List[torch.Tensor] = []
            cats: Dict[str, int] = {}
            valid_rmsds: List[float] = []
            resamps: List[int] = []
            ms_list: List[float] = []
            t0 = time.perf_counter()

            for s in range(num_seeds):
                torch.manual_seed(3000 + s)
                adapter: SteerableFlowAdapter = (
                    frameflow_adapter
                    if frameflow_adapter is not None
                    else _build_local_adapter(spec, train_models, seed=5000 + s)
                )
                res = run_steered_smc(
                    adapter,
                    e_fn,
                    spec.num_residues,
                    num_particles=num_particles,
                    num_steps=num_steps,
                    beta=beta,
                    anneal_beta=True,
                    steer_t_range=(0.25, 0.94),
                    steer_every=2,
                    sde_noise=sde_noise,
                    rot_sde_noise=rot_sde_noise,
                    exact_sde_drift=True,
                    device=device,
                )
                best = res.best_ca_ang.cpu()
                samples.append(best)
                ev = evaluate_scaffold_oracle(best, spec)
                c_key = str(ev["category"])
                cats[c_key] = cats.get(c_key, 0) + 1
                if ev["valid"]:
                    valid_rmsds.append(min(kabsch_rmsd(best, test_models[j]) for j in range(test_models.shape[0])))
                resamps.append(res.num_resamples)
                ms_list.append(res.wall_ms)

            valid_n = sum(v for k, v in cats.items() if k in ("valid_ick", "valid_threaded", "valid_ladder"))
            div = pairwise_rmsd(torch.stack(samples, dim=0))
            mean_rmsd = sum(valid_rmsds) / max(1, len(valid_rmsds))
            mean_ms = sum(ms_list) / len(ms_list)
            total_s = time.perf_counter() - t0
            print(
                f"  {mname:16s} | Valid: {valid_n:2d}/{num_seeds} ({100*valid_n/num_seeds:5.1f}%) | "
                f"RMSD: {mean_rmsd:.3f} A | Div: {div:.3f} A | "
                f"{mean_ms:6.1f} ms/seed | resamp={sum(resamps)/len(resamps):.2f} | cats={cats}",
                flush=True,
            )
            scaf_out["methods"][mname] = {
                "valid_count": valid_n,
                "valid_rate": valid_n / num_seeds,
                "mean_heldout_rmsd_ang": round(mean_rmsd, 4),
                "diversity_pairwise_rmsd_ang": round(div, 4),
                "mean_wall_ms": round(mean_ms, 2),
                "total_sec": round(total_s, 2),
                "mean_resamples": round(sum(resamps) / len(resamps), 2),
                "categories": cats,
            }

        results["scaffolds"][pdb_id] = scaf_out

    if save_json is not None:
        save_json.parent.mkdir(parents=True, exist_ok=True)
        save_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"\nSaved results -> {save_json}")
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("local", "frameflow"), default="local")
    parser.add_argument("--pdbs", nargs="+", default=list(PRIMARY_THREE_SCAFFOLD_IDS))
    parser.add_argument("--num-seeds", type=int, default=16)
    parser.add_argument("--num-particles", type=int, default=8)
    parser.add_argument("--num-steps", type=int, default=20)
    parser.add_argument("--sde-noise", type=float, default=0.16)
    parser.add_argument("--rot-sde-noise", type=float, default=0.10)
    parser.add_argument("--beta", type=float, default=8.0)
    parser.add_argument("--w-topo", type=float, default=4.0)
    parser.add_argument("--w-steric", type=float, default=1.0)
    parser.add_argument("--num-views", type=int, default=12)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--allow-fallback", action="store_true")
    parser.add_argument(
        "--out",
        default=str(ROOT / "benchmarks" / "bench_3scaffold_frameflow.local.results.json"),
    )
    args = parser.parse_args()
    run_benchmark(
        mode=args.mode,
        pdb_ids=args.pdbs,
        num_seeds=args.num_seeds,
        num_particles=args.num_particles,
        num_steps=args.num_steps,
        sde_noise=args.sde_noise,
        rot_sde_noise=args.rot_sde_noise,
        beta=args.beta,
        w_topo=args.w_topo,
        w_steric=args.w_steric,
        num_views=args.num_views,
        device_str=args.device,
        allow_fallback=args.allow_fallback,
        save_json=Path(args.out),
    )


if __name__ == "__main__":
    main()
