"""Real Frozen FrameFlow + BOTH Mechanisms of `flow_guidance.py`.

Integrates `KauffmanBraidReadout` (via `compute_uq_sl2_scaffold_features`) into frozen
`microsoft/protein-frame-flow` (`weights/pdb_amortization/published.ckpt`, 16.78M params)
with ZERO changes to `project_curve_to_braid` and NO backprop through discrete crossings.

Implements BOTH complementary mechanisms of `planar_eq.generative.flow_guidance`:
  1. Mechanism 1 (`TopoAdaLNConditioner` + CFG):
     Freezes 100% of FrameFlow's pretrained weights and attaches a zero-initialized
     scalar node-conditioning residual (`0.0e+00` bit-for-bit step-0 diff) driven by
     `TopoAdaLNConditioner(topo_dim, c_s, cfg_drop_prob=0.2)` on clean `c_topo = readout_fn(x_1)`.
     Trained on real NMR models + negative decoys (`mirror_threaded`, `unthreaded`,
     `self_piercing_clash`) with CFG dropout.
  2. Mechanism 2 (Inference-time Feynman–Kac / SMC steering):
     Runs ON TOP OF the CFG-guided velocity field (`v_u + cfg_scale * (v_c - v_u)`),
     evaluating `readout_fn(x_1_hat)` + continuous steric energy on 1-step clean predictions
     inside `t in [0.35, 0.94]` with exact Gaussian rectified-flow score drift and
     ESS-gated systematic resampling.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
import types
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from planar_eq.domains.bio import (  # noqa: E402
    SCAFFOLD_SPECS,
    ScaffoldSpec,
    compute_uq_sl2_scaffold_features,
    evaluate_scaffold_oracle,
    generate_scaffold_decoys,
    kabsch_rmsd,
    load_scaffold_nmr_models,
    pairwise_rmsd,
)
from planar_eq.domains.bio.lasso import seg_seg_dist_batch  # noqa: E402
from planar_eq.domains.bio.scaffolds import (  # noqa: E402
    _cached_nonadj_pairs_for_spec,
    _split_components_for_link_batch,
)
from planar_eq.generative import (  # noqa: E402
    TopoAdaLNConditioner,
    so3_exp,
    so3_log,
    so3_sde_step,
)
from planar_eq.generative.flow_guidance import _systematic_resample  # noqa: E402
from planar_eq.topology import (  # noqa: E402
    KauffmanBraidReadout,
    encode_bundles_pool_braids_batch,
    fibonacci_sphere,
)
from planar_eq.topology.cpp_kernels import load_cpp_topology_lib  # noqa: E402
from planar_eq.topology.cuda_projection import load_kauffman_lib  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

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


def _fixed_motif_for_spec(sc: ScaffoldSpec) -> List[int]:
    if sc.kind == "ick":
        base = sorted({i for pair in sc.disulfides for i in pair})
        if sc.cyclic:
            return sorted(set(base) | {0, sc.num_residues - 1})
        return base
    if sc.kind == "lasso":
        return list(range(sc.n_ring)) + [sc.num_residues - 2, sc.num_residues - 1]
    return sorted({i for pair in sc.disulfides for i in pair} | {0, sc.num_residues - 1})


def load_frameflow_motif_model(ff_dir: Path, device: torch.device) -> nn.Module:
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
    ckpt = torch.load(
        ff_dir / "weights" / "pdb_amortization" / "published.ckpt",
        map_location="cpu",
        weights_only=False,
    )
    sd = {k[len("model."):]: v for k, v in ckpt["state_dict"].items() if k.startswith("model.")}
    model.load_state_dict(sd, strict=False)
    model = model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


# ---------------------------------------------------------------------------
# Mechanism 1: Zero-Init `TopoAdaLNConditioner` Plugged into Frozen FrameFlow
# ---------------------------------------------------------------------------

class TopoConditionedFrameFlow(nn.Module):
    """Frozen FrameFlow + zero-init scalar `TopoAdaLNConditioner` CFG adapter.

    All 16.78M pretrained FrameFlow parameters remain frozen and in `eval()` mode.
    Only `self.cond` (`TopoAdaLNConditioner`) and `self.block_projs` (zero-initialized
    `Linear(c_s, c_s)` residuals into each IPA block's invariant scalar `node_embed`)
    are trainable. Step-0 output is bit-for-bit identical (`0.0e+00`) to frozen FrameFlow.
    """

    def __init__(
        self,
        base_model: nn.Module,
        topo_dim: int,
        *,
        cfg_drop_prob: float = 0.2,
    ) -> None:
        super().__init__()
        self.base_model = base_model
        for p in self.base_model.parameters():
            p.requires_grad_(False)
        self.base_model.eval()

        c_s = int(base_model._ipa_conf.c_s)
        num_blocks = int(base_model._ipa_conf.num_blocks)
        self.c_s = c_s
        self.num_blocks = num_blocks

        # Reuse `flow_guidance.TopoAdaLNConditioner` directly (CFG dropout + null_topo_emb).
        # Zero-init goes on `block_projs` so step-0 is strictly 0.0e+00 AND step-1 grads are nonzero.
        self.cond = TopoAdaLNConditioner(
            topo_dim=topo_dim,
            cond_dim=c_s,
            cfg_drop_prob=cfg_drop_prob,
            zero_init=False,
        )
        self.block_projs = nn.ModuleList([nn.Linear(c_s, c_s) for _ in range(num_blocks)])
        for proj in self.block_projs:
            nn.init.zeros_(proj.weight)
            nn.init.zeros_(proj.bias)

    def train(self, mode: bool = True) -> "TopoConditionedFrameFlow":
        super().train(mode)
        self.base_model.eval()  # keep frozen backbone strictly in eval mode
        return self

    def trainable_parameters(self) -> List[nn.Parameter]:
        return list(self.cond.parameters()) + list(self.block_projs.parameters())

    def forward(
        self,
        input_feats: Dict[str, torch.Tensor],
        c_topo: Optional[torch.Tensor] = None,
        force_drop_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        from data import utils as du  # type: ignore

        bm = self.base_model
        node_mask = input_feats["res_mask"]
        edge_mask = node_mask[:, None] * node_mask[:, :, None]
        diffuse_mask = input_feats["diffuse_mask"]
        res_index = input_feats["res_idx"]
        so3_t = input_feats["so3_t"]
        r3_t = input_feats["r3_t"]
        trans_t = input_feats["trans_t"]
        rotmats_t = input_feats["rotmats_t"]
        trans_sc = input_feats.get("trans_sc", torch.zeros_like(trans_t))

        with torch.no_grad():
            init_node_embed = bm.node_feature_net(so3_t, r3_t, node_mask, diffuse_mask, res_index)
            init_edge_embed = bm.edge_feature_net(init_node_embed, trans_t, trans_sc, edge_mask, diffuse_mask)
            curr_rigids = bm.rigids_ang_to_nm(du.create_rigid(rotmats_t, trans_t))

        t_1d = r3_t.squeeze(-1)
        cond_vec = F.silu(self.cond(t_1d, c_topo=c_topo, force_drop_mask=force_drop_mask))

        node_embed = init_node_embed * node_mask[..., None]
        edge_embed = init_edge_embed * edge_mask[..., None]
        for b in range(self.num_blocks):
            node_embed = node_embed + self.block_projs[b](cond_vec).unsqueeze(1) * node_mask[..., None]
            ipa_embed = bm.trunk[f"ipa_{b}"](node_embed, edge_embed, curr_rigids, node_mask)
            ipa_embed = ipa_embed * node_mask[..., None]
            node_embed = bm.trunk[f"ipa_ln_{b}"](node_embed + ipa_embed)
            seq_tfmr_out = bm.trunk[f"seq_tfmr_{b}"](
                node_embed, src_key_padding_mask=(1 - node_mask).to(torch.bool)
            )
            node_embed = node_embed + bm.trunk[f"post_tfmr_{b}"](seq_tfmr_out)
            node_embed = bm.trunk[f"node_transition_{b}"](node_embed)
            node_embed = node_embed * node_mask[..., None]
            rigid_update = bm.trunk[f"bb_update_{b}"](node_embed * node_mask[..., None])
            curr_rigids = curr_rigids.compose_q_update_vec(
                rigid_update, (node_mask * diffuse_mask)[..., None]
            )
            if b < self.num_blocks - 1:
                edge_embed = bm.trunk[f"edge_transition_{b}"](node_embed, edge_embed)
                edge_embed = edge_embed * edge_mask[..., None]

        curr_rigids = bm.rigids_nm_to_ang(curr_rigids)
        return {
            "pred_trans": curr_rigids.get_trans(),
            "pred_rotmats": curr_rigids.get_rots().get_rot_mats(),
        }


def build_scaffold_cfg_dataset(
    sc: ScaffoldSpec,
    train_models_ang: torch.Tensor,
    readout: KauffmanBraidReadout,
    dirs: torch.Tensor,
    device: torch.device,
    *,
    num_neg_per_kind: int = 16,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, float]]:
    """Build real NMR positive + decoy negative `(x_1_ang, c_topo)` pairs with zero crossing grad."""
    decoys = generate_scaffold_decoys(train_models_ang.cpu(), sc, num_per_kind=num_neg_per_kind, seed=42)
    x_list: List[torch.Tensor] = [train_models_ang[i].cpu() for i in range(train_models_ang.shape[0])]
    labels: List[str] = ["valid"] * train_models_ang.shape[0]
    for kind, lst in decoys.items():
        for m in lst:
            x_list.append(m.cpu())
            labels.append(kind)

    x_all = torch.stack(x_list, dim=0).to(device=device, dtype=torch.float32)
    x_all = x_all - x_all.mean(dim=1, keepdim=True)
    with torch.no_grad():
        c_all = compute_uq_sl2_scaffold_features(x_all, sc, readout, dirs).to(device=device, dtype=torch.float32)
    idx_valid = torch.tensor([i for i, y in enumerate(labels) if y == "valid"], device=device)
    c_valid_proto = c_all[idx_valid].mean(dim=0)

    sep: Dict[str, float] = {}
    for kind in sorted(set(labels)):
        if kind == "valid":
            continue
        ik = torch.tensor([i for i, y in enumerate(labels) if y == kind], device=device)
        sep[kind] = round(float((c_all[ik].mean(dim=0) - c_valid_proto).norm().item()), 4)
    return x_all, c_all, c_valid_proto, sep


def train_frameflow_cfg_adapter(
    wrapped: TopoConditionedFrameFlow,
    x_all_ang: torch.Tensor,
    c_all: torch.Tensor,
    fixed_idx: Sequence[int],
    *,
    num_steps: int = 300,
    batch_size: int = 32,
    lr: float = 1e-3,
    t_eps: float = 5e-2,
    seed: int = 42,
) -> Tuple[float, float]:
    """Train ONLY `TopoAdaLNConditioner` + zero-init `block_projs` with flow matching + CFG dropout."""
    torch.manual_seed(seed)
    dev = x_all_ang.device
    B_all, N, _ = x_all_ang.shape
    diff_mask_1d = torch.ones(N, device=dev, dtype=torch.float32)
    diff_mask_1d[list(fixed_idx)] = 0.0
    res_idx_1d = torch.arange(N, device=dev, dtype=torch.float32)

    opt = torch.optim.AdamW(wrapped.trainable_parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=num_steps, eta_min=1e-4)

    wrapped.train()
    first_loss = 0.0
    last_loss = 0.0
    for step in range(num_steps):
        idx = torch.randint(0, B_all, (batch_size,), device=dev)
        x1 = x_all_ang[idx].clone()
        c_b = c_all[idx]

        # Random SO(3) augmentation (c_topo is SO(3)-invariant across Fibonacci sphere views)
        R_rand = so3_exp(torch.randn(batch_size, 3, device=dev) * math.pi)
        x1 = torch.bmm(x1, R_rand.transpose(-1, -2))
        x1 = x1 - x1.mean(dim=1, keepdim=True)
        r1 = _template_frames(x1)

        dm = diff_mask_1d.unsqueeze(0).expand(batch_size, N)
        dm3 = dm.unsqueeze(-1)
        dm33 = dm.view(batch_size, N, 1, 1)

        t = torch.rand(batch_size, device=dev) * (1.0 - 2.0 * t_eps) + t_eps
        tv3 = t.view(batch_size, 1, 1)
        tv33 = t.view(batch_size, 1, 1, 1)

        x0 = torch.randn_like(x1) * 10.0
        x0 = x0 - x0.mean(dim=1, keepdim=True)
        xt = torch.where(dm3 > 0.5, (1.0 - tv3) * x0 + tv3 * x1, x1)

        r0 = so3_exp(torch.randn(batch_size, N, 3, device=dev) * math.pi)
        dR = so3_log(r0.transpose(-1, -2) @ r1)
        rt = torch.where(dm33 > 0.5, r0 @ so3_exp(tv33 * dR), r1)

        feats = {
            "res_mask": torch.ones(batch_size, N, device=dev),
            "diffuse_mask": dm,
            "res_idx": res_idx_1d.unsqueeze(0).expand(batch_size, N),
            "so3_t": t.unsqueeze(-1),
            "r3_t": t.unsqueeze(-1),
            "trans_t": xt,
            "rotmats_t": rt,
            "trans_sc": torch.zeros_like(xt),
        }
        opt.zero_grad(set_to_none=True)
        out = wrapped(feats, c_topo=c_b)
        denom = dm.sum().clamp(min=1.0)
        loss_tr = ((out["pred_trans"] - x1).pow(2).sum(dim=-1) * dm).sum() / (denom * 100.0)
        loss_rt = ((out["pred_rotmats"] - r1).pow(2).sum(dim=(-2, -1)) * dm).sum() / denom
        loss = loss_tr + 0.25 * loss_rt
        loss.backward()
        torch.nn.utils.clip_grad_norm_(wrapped.trainable_parameters(), 1.0)
        opt.step()
        sched.step()
        val = float(loss.item())
        if step == 0:
            first_loss = val
        last_loss = val
        if (step + 1) in (100, 200, num_steps):
            print(f"    cfg-adapter step {step+1:3d}/{num_steps} | loss={val:.4f} (tr={float(loss_tr):.4f}, rt={float(loss_rt):.4f})", flush=True)

    wrapped.eval()
    return first_loss, last_loss


# ---------------------------------------------------------------------------
# Mechanism 2: Inference-Time FK-SMC / Best-of-K On Top of CFG FrameFlow
# ---------------------------------------------------------------------------

def _make_energy_fn(
    sc: ScaffoldSpec,
    readout: KauffmanBraidReadout,
    dirs: torch.Tensor,
    c_link_tgt: torch.Tensor,
    *,
    w_topo: float = 1.0,
    w_steric: float = 12.0,
    w_node: float = 6.0,
    w_ring: float = 4.0,
    d_safe: float = 2.45,
    d_node_safe: float = 2.25,
):
    def _fn(coords_ang: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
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

        p_sc = coords_ang / sc.coord_scale_ang
        rr, st = _split_components_for_link_batch(p_sc, sc)
        br = encode_bundles_pool_braids_batch(torch.stack([rr, st], dim=1), dirs)
        lf = readout.forward_features(br).float().to(dev)
        e_topo = (lf - c_link_tgt.unsqueeze(0)).pow(2).mean(dim=-1)
        return w_topo * e_topo + e_geom, e_geom

    return _fn


@torch.no_grad()
def _cfg_frameflow_velocity(
    wrapped: TopoConditionedFrameFlow,
    feats: Dict[str, torch.Tensor],
    t_val: float,
    c_target: Optional[torch.Tensor],
    cfg_scale: float,
    t_eps: float = 5e-2,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused 2*K CFG pass matching `flow_guidance._cfg_velocity`."""
    xt = feats["trans_t"]
    rt = feats["rotmats_t"]
    K = xt.shape[0]
    denom = max(1.0 - t_val, t_eps)

    if c_target is None or cfg_scale == 0.0:
        out = wrapped(feats, c_topo=None)
        x1_hat = out["pred_trans"]
        r1_hat = out["pred_rotmats"]
    elif cfg_scale == 1.0:
        c_b = c_target.unsqueeze(0).expand(K, -1)
        no_drop = torch.zeros(K, device=xt.device, dtype=torch.bool)
        out = wrapped(feats, c_topo=c_b, force_drop_mask=no_drop)
        x1_hat = out["pred_trans"]
        r1_hat = out["pred_rotmats"]
    else:
        feats_2k = {k: torch.cat([v, v], dim=0) for k, v in feats.items()}
        c_2k = c_target.unsqueeze(0).expand(2 * K, -1)
        drop_2k = torch.empty(2 * K, device=xt.device, dtype=torch.bool)
        drop_2k[:K] = True
        drop_2k[K:] = False
        out_2k = wrapped(feats_2k, c_topo=c_2k, force_drop_mask=drop_2k)
        tu, tc = out_2k["pred_trans"].chunk(2, dim=0)
        ru, rc = out_2k["pred_rotmats"].chunk(2, dim=0)
        x1_hat = tu + cfg_scale * (tc - tu)
        wu = so3_log(rt.transpose(-1, -2) @ ru)
        wc = so3_log(rt.transpose(-1, -2) @ rc)
        r1_hat = rt @ so3_exp(wu + cfg_scale * (wc - wu))

    dm3 = feats["diffuse_mask"].unsqueeze(-1)
    x1_hat = torch.where(dm3 > 0.5, x1_hat, xt)
    trans_vel = (x1_hat - xt) / denom
    rot_vel = so3_log(rt.transpose(-1, -2) @ r1_hat) / denom
    return trans_vel, rot_vel, x1_hat


@torch.no_grad()
def run_frameflow_cfg_smc(
    wrapped: TopoConditionedFrameFlow,
    ref_models_ang: torch.Tensor,
    fixed_idx: Sequence[int],
    c_target: Optional[torch.Tensor],
    energy_fn,
    *,
    num_particles: int = 12,
    num_steps: int = 22,
    cfg_scale: float = 0.0,
    mirror_init_frac: float = 0.5,
    use_resampling: bool = False,
    use_sde: bool = False,
    use_energy_select: bool = False,
    clash_free_select: bool = False,
    sde_noise: float = 0.9,
    rot_sde_noise: float = 0.12,
    beta: float = 4.0,
    steer_t_range: Tuple[float, float] = (0.35, 0.94),
    steer_every: int = 2,
    ess_frac: float = 0.55,
    t_eps: float = 5e-2,
    device: torch.device,
) -> Tuple[torch.Tensor, float, int, float]:
    K = num_particles
    N = ref_models_ang.shape[1]
    t0 = time.perf_counter()

    m_idx = torch.randint(0, ref_models_ang.shape[0], (K,), device=device)
    x1_ref = ref_models_ang[m_idx].clone().to(device=device, dtype=torch.float32)
    if mirror_init_frac > 0.0:
        is_mir = torch.rand(K, device=device) < mirror_init_frac
        x1_ref[is_mir, :, 2] = -x1_ref[is_mir, :, 2]
    R_rand = so3_exp(torch.randn(K, 3, device=device) * math.pi)
    x1_ref = torch.bmm(x1_ref, R_rand.transpose(-1, -2))
    x1_ref = x1_ref - x1_ref.mean(dim=1, keepdim=True)
    r1_ref = _template_frames(x1_ref)

    diff_mask = torch.ones(K, N, device=device)
    diff_mask[:, list(fixed_idx)] = 0.0
    dm3 = diff_mask.unsqueeze(-1)
    dm33 = diff_mask.view(K, N, 1, 1)
    res_idx = torch.arange(N, device=device, dtype=torch.float32).unsqueeze(0).expand(K, N)
    res_mask = torch.ones(K, N, device=device)

    x0 = torch.randn(K, N, 3, device=device) * 10.0
    x0 = x0 - x0.mean(dim=1, keepdim=True)
    xt = torch.where(dm3 > 0.5, x0, x1_ref)
    rt = torch.where(dm33 > 0.5, so3_exp(torch.randn(K, N, 3, device=device) * math.pi), r1_ref)

    dt = 1.0 / num_steps
    sqrt_dt = math.sqrt(dt)
    t_start, t_end = steer_t_range
    log_w = torch.zeros(K, device=device)
    prev_log_pot = torch.zeros(K, device=device)
    ess_hist: List[float] = []
    num_resamples = 0

    for step in range(num_steps):
        t_val = step * dt
        t_col = torch.full((K, 1), t_val, device=device)
        feats = {
            "res_mask": res_mask,
            "diffuse_mask": diff_mask,
            "res_idx": res_idx,
            "so3_t": t_col,
            "r3_t": t_col,
            "trans_t": xt,
            "rotmats_t": rt,
            "trans_sc": torch.zeros_like(xt),
        }
        trans_vel, rot_vel, x1_hat = _cfg_frameflow_velocity(wrapped, feats, t_val, c_target, cfg_scale, t_eps=t_eps)

        if use_resampling and (t_start <= t_val <= t_end) and (step % max(1, steer_every) == 0):
            e_tot, _ = energy_fn(x1_hat)
            log_pot = -beta * e_tot
            log_w = log_w + (log_pot - prev_log_pot)
            prev_log_pot = log_pot
            probs = torch.softmax(log_w, dim=0)
            ess = float((1.0 / probs.pow(2).sum()).item())
            ess_hist.append(ess)
            if ess < ess_frac * K:
                idx = _systematic_resample(log_w)
                xt, rt = xt[idx], rt[idx]
                x1_ref, r1_ref = x1_ref[idx], r1_ref[idx]
                trans_vel, rot_vel = trans_vel[idx], rot_vel[idx]
                prev_log_pot = prev_log_pot[idx]
                log_w.zero_()
                num_resamples += 1

        if use_sde and step < num_steps - 1 and sde_noise > 0.0:
            sigma_t = sde_noise * math.sqrt(max(0.0, 1.0 - t_val))
            score = (t_val * trans_vel - xt) / max(1.0 - t_val, 1e-2)
            # FrameFlow prior std = 10.0 Å -> variance = 100.0
            drift = trans_vel + 0.5 * (sigma_t * sigma_t) * (score / 100.0)
            noise = torch.randn_like(xt)
            noise = noise - noise.mean(dim=1, keepdim=True)
            xt_next = xt + dt * drift + sigma_t * sqrt_dt * noise
            rt_next = so3_sde_step(rt, rot_vel, dt, rot_sde_noise * math.sqrt(max(0.0, 1.0 - t_val)))
        else:
            xt_next = xt + dt * trans_vel
            rt_next = rt @ so3_exp(dt * rot_vel)

        xt = torch.where(dm3 > 0.5, xt_next, x1_ref)
        rt = torch.where(dm33 > 0.5, rt_next, r1_ref)

    if use_energy_select:
        e_tot, e_geom = energy_fn(xt)
        if clash_free_select:
            # Exact lexicographic tie-breaker: prefer clash-free particles (`e_geom <= 1e-4`), then lowest total energy
            cf_mask = e_geom <= 1e-4
            if cf_mask.any():
                masked = torch.where(cf_mask, e_tot, torch.full_like(e_tot, float("inf")))
                best_idx = int(torch.argmin(masked).item())
            else:
                best_idx = int(torch.argmin(e_geom).item())
        else:
            best_idx = int(torch.argmin(e_tot).item())
    else:
        best_idx = 0

    wall_ms = (time.perf_counter() - t0) * 1e3
    mean_ess = sum(ess_hist) / len(ess_hist) if ess_hist else float(K)
    return xt[best_idx].cpu(), wall_ms, num_resamples, mean_ess


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ff-dir", default="/content/protein-frame-flow")
    parser.add_argument("--pdbs", nargs="+", default=["2IT7"])
    parser.add_argument("--mirror-frac", type=float, default=0.5)
    parser.add_argument("--num-seeds", type=int, default=24)
    parser.add_argument("--num-particles", type=int, default=12)
    parser.add_argument("--num-steps", type=int, default=22)
    parser.add_argument("--cfg-scale", type=float, default=2.0)
    parser.add_argument("--train-steps", type=int, default=300)
    parser.add_argument("--out", default=str(ROOT / "benchmarks" / "bench_frameflow_cfg_smc.l4.results.json"))
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cpp_ok = load_cpp_topology_lib() is not None
    cuda_ok = load_kauffman_lib(device) is not None if device.type == "cuda" else False
    print(f"DEVICE: {device} | C++: {cpp_ok} | CUDA: {cuda_ok}", flush=True)
    assert cpp_ok and (device.type != "cuda" or cuda_ok), "Native C++/CUDA backends required!"

    base_model = load_frameflow_motif_model(Path(args.ff_dir), device)
    dirs = fibonacci_sphere(12).to(device)
    readout = KauffmanBraidReadout(out_dim=2, num_strands=3, q_mode="unit_circle", q_init_gamma=0.55).to(device).eval()

    results: Dict[str, object] = {"args": vars(args), "backend": {"cpp": cpp_ok, "cuda": cuda_ok}, "scaffolds": {}}
    for pid in args.pdbs:
        sc = SCAFFOLD_SPECS[pid.upper()]
        all_m, _, _ = load_scaffold_nmr_models(sc, download=True)
        n_sp = max(1, int(0.8 * all_m.shape[0]))
        tr_cu, te = all_m[:n_sp].to(device), all_m[n_sp:]
        fidx = _fixed_motif_for_spec(sc)

        x_all, c_all, c_valid_proto, sep = build_scaffold_cfg_dataset(sc, tr_cu, readout, dirs, device, num_neg_per_kind=16)
        c_link_tgt = c_valid_proto[c_valid_proto.shape[0] // 2:].to(device)
        print(f"\n=== {pid} {sc.name} | fixed={fidx} | free={sc.num_residues-len(fidx)} | mir={args.mirror_frac:.0%} | train_n={x_all.shape[0]} | proto_sep={sep} ===", flush=True)

        wrapped = TopoConditionedFrameFlow(base_model, topo_dim=c_valid_proto.shape[0], cfg_drop_prob=0.2).to(device)
        # Verify exact bit-for-bit 0.0e+00 step-0 diff vs frozen base FrameFlow
        with torch.no_grad():
            x_chk = tr_cu[:2].clone()
            r_chk = _template_frames(x_chk)
            dm_chk = torch.ones(2, sc.num_residues, device=device)
            dm_chk[:, fidx] = 0.0
            f_chk = {
                "res_mask": torch.ones(2, sc.num_residues, device=device),
                "diffuse_mask": dm_chk,
                "res_idx": torch.arange(sc.num_residues, device=device, dtype=torch.float32).unsqueeze(0).expand(2, -1),
                "so3_t": torch.full((2, 1), 0.5, device=device),
                "r3_t": torch.full((2, 1), 0.5, device=device),
                "trans_t": x_chk,
                "rotmats_t": r_chk,
                "trans_sc": torch.zeros_like(x_chk),
            }
            base_out = base_model(f_chk)["pred_trans"]
            wrap_out = wrapped(f_chk, c_topo=c_valid_proto.unsqueeze(0).expand(2, -1))["pred_trans"]
            step0_diff = float((wrap_out - base_out).abs().max().item())
        print(f"  zero_init step-0 max diff vs frozen FrameFlow: {step0_diff:.1e}", flush=True)
        n_train = sum(p.numel() for p in wrapped.trainable_parameters())
        n_frozen = sum(p.numel() for p in wrapped.base_model.parameters())
        print(f"  params: trainable={n_train:,} | frozen_frameflow={n_frozen:,}", flush=True)

        loss0, loss1 = train_frameflow_cfg_adapter(
            wrapped, x_all, c_all, fidx, num_steps=args.train_steps, batch_size=32, lr=1e-3
        )
        energy_fn = _make_energy_fn(sc, readout, dirs, c_link_tgt)
        valid_key = "valid_ick" if sc.kind == "ick" else ("valid_threaded" if sc.kind == "lasso" else "valid_ladder")

        arms = [
            ("base_unguarded_k1",   dict(c_target=None,          cfg_scale=0.0,            num_particles=1,                  use_sde=False, use_resampling=False, use_energy_select=False, clash_free_select=False)),
            ("mech2_only_bok_uq",   dict(c_target=None,          cfg_scale=0.0,            num_particles=args.num_particles, use_sde=True,  use_resampling=False, use_energy_select=True,  clash_free_select=True)),
            ("mech2_only_smc_uq",   dict(c_target=None,          cfg_scale=0.0,            num_particles=args.num_particles, use_sde=True,  use_resampling=True,  use_energy_select=True,  clash_free_select=True)),
            ("mech1_cfg_k1",        dict(c_target=c_valid_proto, cfg_scale=args.cfg_scale, num_particles=1,                  use_sde=False, use_resampling=False, use_energy_select=False, clash_free_select=False)),
            ("mech1+2_cfg_bok_uq",  dict(c_target=c_valid_proto, cfg_scale=args.cfg_scale, num_particles=args.num_particles, use_sde=True,  use_resampling=False, use_energy_select=True,  clash_free_select=True)),
            ("mech1+2_cfg_smc_uq",  dict(c_target=c_valid_proto, cfg_scale=args.cfg_scale, num_particles=args.num_particles, use_sde=True,  use_resampling=True,  use_energy_select=True,  clash_free_select=True)),
        ]

        sc_out: Dict[str, object] = {
            "step0_max_diff": step0_diff,
            "trainable_params": n_train,
            "frozen_params": n_frozen,
            "proto_sep": sep,
            "train_loss_start": round(loss0, 4),
            "train_loss_end": round(loss1, 4),
            "arms": {},
        }
        for aname, kw in arms:
            samples, cats, bonds, rm_v, rm_a, ms_l, rs_l, ess_l = [], {}, [], [], [], [], [], []
            for s in range(args.num_seeds):
                torch.manual_seed(11000 + s)
                best, ms, rs, ess = run_frameflow_cfg_smc(
                    wrapped, tr_cu, fidx, kw["c_target"], energy_fn,
                    num_particles=kw["num_particles"],
                    num_steps=args.num_steps,
                    cfg_scale=kw["cfg_scale"],
                    mirror_init_frac=args.mirror_frac,
                    use_resampling=kw["use_resampling"],
                    use_sde=kw["use_sde"],
                    use_energy_select=kw["use_energy_select"],
                    clash_free_select=kw["clash_free_select"],
                    device=device,
                )
                samples.append(best)
                bonds.append(float((best[1:] - best[:-1]).norm(dim=-1).mean().item()))
                ev = evaluate_scaffold_oracle(best, sc)
                ck = str(ev["category"])
                cats[ck] = cats.get(ck, 0) + 1
                rm = min(kabsch_rmsd(best, te[j]) for j in range(te.shape[0]))
                rm_a.append(rm)
                if ev["valid"]:
                    rm_v.append(rm)
                ms_l.append(ms)
                rs_l.append(rs)
                ess_l.append(ess)
            vn = cats.get(valid_key, 0)
            div = pairwise_rmsd(torch.stack(samples, dim=0))
            m_rm = sum(rm_v) / len(rm_v) if rm_v else sum(rm_a) / len(rm_a)
            rec = {
                "valid": vn, "valid_rate": round(vn / args.num_seeds, 4),
                "ca_ca_ang": round(sum(bonds) / len(bonds), 3),
                "div_ang": round(div, 3), "rmsd_ang": round(m_rm, 3),
                "wall_ms": round(sum(ms_l) / len(ms_l), 1),
                "resamples": round(sum(rs_l) / len(rs_l), 2),
                "mean_ess": round(sum(ess_l) / len(ess_l), 2),
                "cats": cats,
            }
            sc_out["arms"][aname] = rec
            print(
                f"  {aname:20s} | Valid:{vn:2d}/{args.num_seeds} ({100*vn/args.num_seeds:5.1f}%) | "
                f"CA-CA:{rec['ca_ca_ang']:.2f}A | Div:{rec['div_ang']:.2f}A | RMSD:{rec['rmsd_ang']:.2f}A | "
                f"{rec['wall_ms']:.0f}ms | rs={rec['resamples']:.1f} ESS={rec['mean_ess']:.1f} | {cats}",
                flush=True,
            )
        results["scaffolds"][pid] = sc_out

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSAVED -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
