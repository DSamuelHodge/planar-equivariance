"""Clean Real Frozen FrameFlow (`pdb_amortization`) Benchmark Using the Exact `1Q71` Winning Recipe.

Directly applies every lesson from `flow_guidance.py` + `exp_1q71_smc_ablation.py`:
  - Uses `FrameFlowAdapter` with exact `res_idx` and per-particle self-conditioning `trans_sc`.
  - Uses `run_steered_smc` with constant `beta=4.0`, `steer_t_range=(0.35, 0.94)`, `steer_every=2`,
    `ess_frac=0.55`, and logs `mean_ess` + `num_resamples` (no ad-hoc inline SMC loop!).
  - Exact `1Q71` energy weights: `w_topo=1.0`, `w_steric=12.0` (`d_safe=2.45 Å`), `w_node=6.0`
    (`d_node_safe=2.25 Å`), using the high-SNR 2-component ring–bridge `U_q(sl_2)` link readout
    (`3.02x` chiral SNR vs. `1.27x` full-backbone on real FrameFlow `2IT7` loops).
  - Compares equal-NFE `Best-of-K` (`use_resampling=False`) vs. `FK-SMC` (`use_resampling=True`)
    across `steric`, `abelian`, and `uq_link`, plus `unguarded_sde`.

Supports:
  - `2IT7` (EETI-II linear ICK knottin, 6 fixed Cys + 22 free loop res)
  - `1NB1` (Kalata B1 CCK cyclotide, 6 fixed Cys + pinned cyclic termini [0, 28] + 21 free loop res)
  - `2LTI` (Astexin-1 lasso 9+14, 9 fixed ring res + pinned steric lock tip + 12 free loop res)
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import types
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from planar_eq.domains.bio import (  # noqa: E402
    SCAFFOLD_SPECS,
    ScaffoldSpec,
    compute_abelian_scaffold_features,
    compute_uq_sl2_scaffold_features,
    evaluate_scaffold_oracle,
    kabsch_rmsd,
    load_scaffold_nmr_models,
    make_scaffold_energy_fn,
    pairwise_rmsd,
)
from planar_eq.domains.bio.lasso import seg_seg_dist_batch  # noqa: E402
from planar_eq.domains.bio.scaffolds import (  # noqa: E402
    _cached_nonadj_pairs_for_spec,
    _split_components_for_link_batch,
)
from planar_eq.generative import (  # noqa: E402
    FlowState,
    FrameFlowAdapter,
    run_steered_smc,
    so3_exp,
    so3_log,
    so3_sde_step,
)
from planar_eq.topology import (  # noqa: E402
    KauffmanBraidReadout,
    encode_bundles_pool_braids_batch,
    fibonacci_sphere,
)


def _template_frames(coords: torch.Tensor) -> torch.Tensor:
    tang = torch.zeros_like(coords)
    tang[..., :-1, :] = coords[..., 1:, :] - coords[..., :-1, :]
    tang[..., -1, :] = tang[..., -2, :]
    e1 = tang / tang.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    up = torch.tensor([0.0, 0.0, 1.0], device=coords.device, dtype=coords.dtype).expand_as(e1)
    alt = torch.tensor([1.0, 0.0, 0.0], device=coords.device, dtype=coords.dtype).expand_as(e1)
    ref = torch.where((e1 * up).sum(dim=-1, keepdim=True).abs() > 0.9, alt, up)
    e2 = torch.linalg.cross(ref, e1)
    e2 = e2 / e2.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    e3 = torch.linalg.cross(e1, e2)
    return torch.stack([e1, e2, e3], dim=-1)


class MotifFrameFlowAdapter(FrameFlowAdapter):
    """`FrameFlowAdapter` subclass locking a fixed motif subset while keeping `res_idx` & `trans_sc`."""

    def __init__(
        self,
        model: torch.nn.Module,
        ref_models_ang: torch.Tensor,
        fixed_idx: Sequence[int],
        *,
        mirror_init_frac: float = 0.0,
        t_eps: float = 5e-2,
    ) -> None:
        super().__init__(model, prior_trans_std_ang=10.0, coord_scale_ang=1.0, t_eps=t_eps)
        self.ref_models_ang = ref_models_ang
        self.fixed_idx = list(fixed_idx)
        self.mirror_init_frac = float(mirror_init_frac)

    def sample_prior(self, num_particles: int, num_points: int, device: torch.device, dtype: torch.dtype) -> FlowState:
        K, N = num_particles, num_points
        refs = self.ref_models_ang.to(device=device, dtype=dtype)
        m_idx = torch.randint(0, refs.shape[0], (K,), device=device)
        x1_ref = refs[m_idx].clone()
        if self.mirror_init_frac > 0.0:
            is_mir = torch.rand(K, device=device) < self.mirror_init_frac
            x1_ref[is_mir, :, 2] = -x1_ref[is_mir, :, 2]
        R_rand = so3_exp(torch.randn(K, 3, device=device, dtype=dtype) * math.pi)
        x1_ref = torch.bmm(x1_ref, R_rand.transpose(-1, -2))
        x1_ref = x1_ref - x1_ref.mean(dim=1, keepdim=True)
        r1_ref = _template_frames(x1_ref)

        diff_mask = torch.ones(K, N, device=device, dtype=dtype)
        diff_mask[:, self.fixed_idx] = 0.0
        dm3 = diff_mask.unsqueeze(-1)
        dm33 = diff_mask.view(K, N, 1, 1)

        x0 = torch.randn(K, N, 3, device=device, dtype=dtype) * 10.0
        x0 = x0 - x0.mean(dim=1, keepdim=True)
        x = torch.where(dm3 > 0.5, x0, x1_ref)
        rot = torch.where(dm33 > 0.5, so3_exp(torch.randn(K, N, 3, device=device, dtype=dtype) * math.pi), r1_ref)
        return FlowState(
            trans_t=x,
            rotmats_t=rot,
            extra={
                "res_mask": torch.ones(K, N, device=device, dtype=dtype),
                "diffuse_mask": diff_mask,
                "res_idx": torch.arange(N, device=device, dtype=dtype).unsqueeze(0).expand(K, N),
                "trans_sc": torch.zeros_like(x),
                "motif_trans": x1_ref,
                "motif_rot": r1_ref,
            },
        )

    def predict(self, state: FlowState, t: torch.Tensor):
        out = self._call_model(state, t)
        dm3 = state.extra["diffuse_mask"].unsqueeze(-1)
        x1_hat = torch.where(dm3 > 0.5, out["pred_trans"], state.extra["motif_trans"])
        state.extra["trans_sc"] = x1_hat.detach()
        denom = (1.0 - t.view(-1, 1, 1)).clamp(min=self.t_eps)
        trans_vel = (x1_hat - state.trans_t) / denom
        rot_vel = so3_log(state.rotmats_t.transpose(-1, -2) @ out["pred_rotmats"]) / denom
        return trans_vel, rot_vel, x1_hat

    def step(self, state, trans_vel, rot_vel, t_val, dt, **kwargs):
        nxt = super().step(state, trans_vel, rot_vel, t_val, dt, **kwargs)
        dm3 = state.extra["diffuse_mask"].unsqueeze(-1)
        dm33 = state.extra["diffuse_mask"].view(state.trans_t.shape[0], state.trans_t.shape[1], 1, 1)
        x_locked = torch.where(dm3 > 0.5, nxt.trans_t, state.extra["motif_trans"])
        r_locked = torch.where(dm33 > 0.5, nxt.rotmats_t, state.extra["motif_rot"])
        return FlowState(trans_t=x_locked, rotmats_t=r_locked, extra=state.extra)


def _fixed_motif_for_spec(sc: ScaffoldSpec) -> List[int]:
    if sc.kind == "ick":
        base = sorted({i for pair in sc.disulfides for i in pair})
        # Pin N/C termini for head-to-tail cyclic cyclotides (e.g., 1NB1)
        if sc.cyclic:
            return sorted(set(base) | {0, sc.num_residues - 1})
        return base
    if sc.kind == "lasso":
        # Pin macrolactam ring + steric-lock residue flanking piercing tip
        return list(range(sc.n_ring)) + [sc.num_residues - 2, sc.num_residues - 1]
    return sorted({i for pair in sc.disulfides for i in pair} | {0, sc.num_residues - 1})


def make_1q71_style_energy_fn(
    sc: ScaffoldSpec,
    mode: str,
    *,
    c_ab_tgt: Optional[torch.Tensor] = None,
    c_uq_link_tgt: Optional[torch.Tensor] = None,
    readout: Optional[KauffmanBraidReadout] = None,
    dirs: Optional[torch.Tensor] = None,
    d_safe: float = 2.45,
    d_node_safe: float = 2.25,
    w_topo: float = 1.0,
    w_steric: float = 12.0,
    w_node: float = 6.0,
    w_ring: float = 4.0,
):
    """Exact `exp_1q71_smc_ablation.py` continuous composite energy in native Ångströms."""
    def _fn(coords_ang: torch.Tensor) -> torch.Tensor:
        pts = coords_ang.to(dtype=torch.float64)
        _, N, _ = pts.shape
        dev = pts.device
        if sc.kind in ("ick", "ladder"):
            (i1, i4), (i2, i5), (i3, i6) = sc.disulfides
            seg2 = torch.flip(pts[:, i4 : i5 + 1], dims=[1]) if i4 <= i5 else pts[:, i5 : i4 + 1]
            ring = torch.cat([pts[:, i1 : i2 + 1], seg2], dim=1)
            p1, p2 = ring, torch.roll(ring, -1, dims=1)
            q1 = pts[:, i3].unsqueeze(1).expand_as(p1)
            q2 = pts[:, i6].unsqueeze(1).expand_as(p2)
            d_tr = seg_seg_dist_batch(p1, p2, q1, q2)
            e_st = F.relu((d_safe - d_tr) / d_safe).pow(2).sum(dim=-1)
            e_rg = torch.zeros_like(e_st)
            if sc.cyclic:
                gap = torch.linalg.norm(pts[:, -1] - pts[:, 0], dim=-1)
                e_rg = F.relu((gap - (sc.max_cyclic_gap_ang - 0.3)) / 1.5).pow(2)
        else:
            n_r = sc.n_ring
            ring, tail = pts[:, :n_r], pts[:, n_r:]
            rg = torch.linalg.norm(ring[:, -1] - ring[:, 0], dim=-1)
            e_rg = F.relu((rg - (sc.max_ring_gap_ang - 0.5)) / 1.5).pow(2)
            q1, q2 = tail[:, 1:-1].unsqueeze(2), tail[:, 2:].unsqueeze(2)
            p1, p2 = ring.unsqueeze(1), torch.roll(ring, -1, dims=1).unsqueeze(1)
            d_tr = seg_seg_dist_batch(p1, p2, q1, q2)
            e_st = F.relu((d_safe - d_tr) / d_safe).pow(2).sum(dim=(-2, -1))
        ii, jj = _cached_nonadj_pairs_for_spec(
            sc.pdb_id, N, sc.cyclic, sc.n_ring, sc.disulfides, dev.type, dev.index
        )
        d_nn = torch.linalg.norm(pts[:, ii] - pts[:, jj], dim=-1)
        e_nd = F.relu((d_node_safe - d_nn) / d_node_safe).pow(2).sum(dim=-1)
        e_geom = (w_steric * e_st + w_node * e_nd + w_ring * e_rg).float()
        if mode == "steric":
            return e_geom
        if mode == "abelian":
            e_t = make_scaffold_energy_fn(
                sc, "abelian_steric", c_target=c_ab_tgt, dirs=dirs, w_topo=1.0, w_steric=0.0
            )(coords_ang).float()
        elif mode == "uq_link":
            assert readout is not None and dirs is not None and c_uq_link_tgt is not None
            p_sc = coords_ang / sc.coord_scale_ang
            rr, st = _split_components_for_link_batch(p_sc, sc)
            br = encode_bundles_pool_braids_batch(torch.stack([rr, st], dim=1), dirs)
            lf = readout.forward_features(br).float().to(dev)
            e_t = (lf - c_uq_link_tgt.unsqueeze(0)).pow(2).mean(dim=-1)
        else:
            raise ValueError(mode)
        return w_topo * e_t + e_geom
    return _fn


def load_frameflow_motif_model(ff_dir: Path, device: torch.device) -> torch.nn.Module:
    from omegaconf import OmegaConf
    if str(ff_dir) not in sys.path:
        sys.path.insert(0, str(ff_dir))
    if "torch_scatter" not in sys.modules:
        ts = types.ModuleType("torch_scatter")
        def _scatter_sum(src, index, dim=-1, out=None, dim_size=None, reduce="sum"):
            sz = list(src.shape)
            sz[dim] = dim_size if dim_size is not None else int(index.max().item()) + 1
            res = out if out is not None else torch.zeros(sz, device=src.device, dtype=src.dtype)
            idx = index.expand_as(src) if index.shape != src.shape else index
            return res.scatter_add_(dim, idx.long(), src)
        ts.scatter_sum = _scatter_sum
        ts.scatter_add = _scatter_sum
        ts.scatter = _scatter_sum
        sys.modules["torch_scatter"] = ts
    from models.flow_model import FlowModel  # type: ignore
    cfg = OmegaConf.load(ff_dir / "weights" / "pdb_amortization" / "config.yaml")
    model = FlowModel(cfg.model)
    ckpt = torch.load(ff_dir / "weights" / "pdb_amortization" / "published.ckpt", map_location="cpu", weights_only=False)
    sd = {k[len("model."):]: v for k, v in ckpt["state_dict"].items() if k.startswith("model.")}
    model.load_state_dict(sd, strict=False)
    return model.to(device).eval()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ff-dir", default="/content/protein-frame-flow")
    parser.add_argument("--pdbs", nargs="+", default=["2IT7", "1NB1", "2LTI"])
    parser.add_argument("--mirror-frac", type=float, default=0.5)
    parser.add_argument("--num-seeds", type=int, default=24)
    parser.add_argument("--num-particles", type=int, default=12)
    parser.add_argument("--num-steps", type=int, default=22)
    parser.add_argument("--sde-noise", type=float, default=0.9)
    parser.add_argument("--rot-sde-noise", type=float, default=0.12)
    parser.add_argument("--beta", type=float, default=4.0)
    parser.add_argument("--w-topo", type=float, default=1.0)
    parser.add_argument("--w-steric", type=float, default=12.0)
    parser.add_argument("--w-node", type=float, default=6.0)
    parser.add_argument("--out", default=str(ROOT / "benchmarks" / "bench_real_frameflow_1q71recipe.l4.results.json"))
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_frameflow_motif_model(Path(args.ff_dir), device)
    dirs = fibonacci_sphere(12).to(device)
    readout = KauffmanBraidReadout(out_dim=2, num_strands=3, q_mode="unit_circle", q_init_gamma=0.55).to(device).eval()

    results: Dict[str, object] = {
        "recipe": {
            "w_topo": args.w_topo, "w_steric": args.w_steric, "w_node": args.w_node,
            "beta": args.beta, "anneal_beta": False, "steer_t_range": [0.35, 0.94],
            "mirror_frac": args.mirror_frac, "K": args.num_particles, "T": args.num_steps,
            "num_seeds": args.num_seeds,
        },
        "scaffolds": {},
    }

    for pid in args.pdbs:
        sc = SCAFFOLD_SPECS[pid.upper()]
        all_m, _, _ = load_scaffold_nmr_models(sc, download=True)
        n_sp = max(1, int(0.8 * all_m.shape[0]))
        tr_cu, te = all_m[:n_sp].to(device), all_m[n_sp:]
        fidx = _fixed_motif_for_spec(sc)
        adapter = MotifFrameFlowAdapter(model, tr_cu, fidx, mirror_init_frac=args.mirror_frac)
        cab = compute_abelian_scaffold_features(tr_cu, sc, dirs).mean(dim=0)
        cuq_all = compute_uq_sl2_scaffold_features(tr_cu, sc, readout, dirs)
        cuq_link = cuq_all[:, cuq_all.shape[-1] // 2:].mean(dim=0).to(device)

        e_st = make_1q71_style_energy_fn(sc, "steric", w_topo=args.w_topo, w_steric=args.w_steric, w_node=args.w_node)
        e_ab = make_1q71_style_energy_fn(sc, "abelian", c_ab_tgt=cab, dirs=dirs, w_topo=args.w_topo, w_steric=args.w_steric, w_node=args.w_node)
        e_uq = make_1q71_style_energy_fn(sc, "uq_link", c_uq_link_tgt=cuq_link, readout=readout, dirs=dirs, w_topo=args.w_topo, w_steric=args.w_steric, w_node=args.w_node)

        print(f"\n=== {pid} {sc.name} | fixed={fidx} | free={sc.num_residues-len(fidx)} | mir={args.mirror_frac:.0%} ===", flush=True)
        valid_key = "valid_ick" if sc.kind == "ick" else ("valid_threaded" if sc.kind == "lasso" else "valid_ladder")
        arms = [
            ("unguarded_sde", None, False),
            ("bok_steric_sde", e_st, False),
            ("smc_steric", e_st, True),
            ("bok_abelian_sde", e_ab, False),
            ("smc_abelian", e_ab, True),
            ("bok_uq_link_sde", e_uq, False),
            ("smc_uq_link", e_uq, True),
        ]
        sc_d = {}
        for aname, efn, do_rs in arms:
            samples, cats, bonds, rm_v, rm_a, ms_l, rs_l, ess_l = [], {}, [], [], [], [], [], []
            for s in range(args.num_seeds):
                torch.manual_seed(11000 + s)
                res = run_steered_smc(
                    adapter, efn, sc.num_residues,
                    num_particles=args.num_particles, num_steps=args.num_steps,
                    beta=args.beta, anneal_beta=False, use_resampling=do_rs,
                    steer_t_range=(0.35, 0.94), steer_every=2, ess_frac=0.55,
                    sde_noise=args.sde_noise, rot_sde_noise=args.rot_sde_noise,
                    exact_sde_drift=True, device=device,
                )
                best = res.best_ca_ang.cpu()
                samples.append(best)
                bonds.append(float((best[1:] - best[:-1]).norm(dim=-1).mean().item()))
                ev = evaluate_scaffold_oracle(best, sc)
                ck = str(ev["category"]); cats[ck] = cats.get(ck, 0) + 1
                rm = min(kabsch_rmsd(best, te[j]) for j in range(te.shape[0]))
                rm_a.append(rm)
                if ev["valid"]:
                    rm_v.append(rm)
                ms_l.append(res.wall_ms); rs_l.append(res.num_resamples); ess_l.append(res.mean_ess)
            vn = cats.get(valid_key, 0)
            div = pairwise_rmsd(torch.stack(samples, dim=0))
            m_rm = sum(rm_v) / len(rm_v) if rm_v else sum(rm_a) / len(rm_a)
            print(
                f"  {aname:16s} | Valid:{vn:2d}/{args.num_seeds} ({100*vn/args.num_seeds:5.1f}%) | "
                f"CA-CA:{sum(bonds)/len(bonds):.2f}A | Div:{div:.2f}A | RMSD:{m_rm:.2f}A | "
                f"{sum(ms_l)/len(ms_l):.0f}ms | rs={sum(rs_l)/len(rs_l):.1f} ESS={sum(ess_l)/len(ess_l):.1f} | {cats}",
                flush=True,
            )
            sc_d[aname] = {
                "valid": vn, "valid_rate": vn / args.num_seeds,
                "ca_ca_ang": round(sum(bonds) / len(bonds), 3), "div_ang": round(div, 3),
                "rmsd_ang": round(m_rm, 3), "wall_ms": round(sum(ms_l) / len(ms_l), 1),
                "resamples": round(sum(rs_l) / len(rs_l), 2), "mean_ess": round(sum(ess_l) / len(ess_l), 2),
                "cats": cats,
            }
        results["scaffolds"][pid] = sc_d

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSAVED -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
