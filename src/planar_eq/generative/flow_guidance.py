"""Pattern 1: Topological Classifier-Free Guidance (CFG) & Feynman-Kac SMC Steering.

Integrates `KauffmanBraidReadout` (or any discrete-projection topological readout)
into 3D coordinate Flow Matching / Diffusion models with ZERO changes to
`project_curve_to_braid` and no backprop through discrete crossings.

Two complementary mechanisms:
  1. `TopoConditionedFlowNet` + `flow_matching_loss` + `sample_cfg`:
     Conditions a rectified-flow velocity model `v_theta(x_t, t, c_topo)` on clean
     topological embeddings `c_topo = readout_fn(x_1)` with CFG dropout.
  2. `sample_smc_steered`:
     Inference-time Feynman-Kac / Sequential Monte Carlo (SMC) particle steering
     that evaluates `readout_fn(x_1_hat)` on 1-step clean predictions during the
     mid-to-late denoising window `t in [t_start, t_end]` and resamples particles
     via ESS-gated systematic resampling.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from typing import Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from planar_eq.topology.kauffman import (
    KauffmanBraidReadout,
    encode_curve_pool_braids,
    precompute_right_handed_frames,
)

ReadoutFn = Callable[[torch.Tensor], torch.Tensor]


@lru_cache(maxsize=32)
def _sinusoidal_freqs_cached(
    half: int,
    device_type: str,
    device_index: Optional[int],
    dtype: torch.dtype,
) -> torch.Tensor:
    dev = torch.device(device_type, device_index) if device_index is not None else torch.device(device_type)
    return torch.exp(
        -math.log(10000.0) * torch.arange(half, device=dev, dtype=dtype) / max(1, half - 1)
    ) * (2.0 * math.pi)


@lru_cache(maxsize=32)
def _arc_grid_cached(
    n: int,
    device_type: str,
    device_index: Optional[int],
    dtype: torch.dtype,
) -> torch.Tensor:
    dev = torch.device(device_type, device_index) if device_index is not None else torch.device(device_type)
    return torch.linspace(0.0, 1.0, n, device=dev, dtype=dtype).view(1, n, 1)


def _sinusoidal_time_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    """Standard sinusoidal embedding for scalar flow time `t` in `[0, 1]`."""
    if t.ndim != 1:
        raise ValueError(f"Expected 1-D time tensor (B,), got shape {tuple(t.shape)}.")
    half = dim // 2
    freqs = _sinusoidal_freqs_cached(half, t.device.type, t.device.index, t.dtype)
    args = t[:, None] * freqs[None, :]
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
    if dim % 2 == 1:
        emb = F.pad(emb, (0, 1))
    return emb


class TopoAdaLNConditioner(nn.Module):
    """Drop-in AdaLN-Zero conditioner combining flow time `t` and `c_topo`.

    Can be plugged into any existing 3D protein/curve denoiser (FrameFlow, Proteina,
    DiT, SE(3)-Transformer) to inject `KauffmanBraidReadout` embeddings with CFG.
    """

    def __init__(
        self,
        topo_dim: int,
        cond_dim: int,
        cfg_drop_prob: float = 0.1,
        zero_init: bool = False,
    ) -> None:
        super().__init__()
        if topo_dim < 1 or cond_dim < 2:
            raise ValueError(f"topo_dim ({topo_dim}) >= 1 and cond_dim ({cond_dim}) >= 2 required.")
        if not (0.0 <= cfg_drop_prob <= 1.0):
            raise ValueError(f"cfg_drop_prob must be in [0, 1], got {cfg_drop_prob}.")

        self.topo_dim = topo_dim
        self.cond_dim = cond_dim
        self.cfg_drop_prob = cfg_drop_prob
        self.zero_init = zero_init

        self.time_mlp = nn.Sequential(
            nn.Linear(cond_dim, cond_dim),
            nn.SiLU(),
            nn.Linear(cond_dim, cond_dim),
        )
        self.topo_mlp = nn.Sequential(
            nn.LayerNorm(topo_dim),
            nn.Linear(topo_dim, cond_dim),
            nn.SiLU(),
            nn.Linear(cond_dim, cond_dim),
        )
        self.null_topo_emb = nn.Parameter(torch.zeros(1, cond_dim))
        if zero_init:
            # ControlNet-style: pretrained denoiser conditioning is bit-for-bit unchanged at step 0
            nn.init.zeros_(self.topo_mlp[-1].weight)
            nn.init.zeros_(self.topo_mlp[-1].bias)

    def forward(
        self,
        t: torch.Tensor,
        c_topo: Optional[torch.Tensor] = None,
        force_drop_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Return combined conditioning vector `(B, cond_dim)`."""
        t_emb = self.time_mlp(_sinusoidal_time_embedding(t, self.cond_dim))
        B = t.shape[0]

        if c_topo is None:
            topo_emb = self.null_topo_emb.expand(B, -1)
        else:
            if c_topo.shape != (B, self.topo_dim):
                raise ValueError(
                    f"Expected c_topo of shape ({B}, {self.topo_dim}), got {tuple(c_topo.shape)}."
                )
            topo_emb = self.topo_mlp(c_topo)
            if force_drop_mask is not None:
                drop = force_drop_mask.to(device=t.device, dtype=torch.bool).view(B, 1)
                topo_emb = torch.where(drop, self.null_topo_emb.expand(B, -1), topo_emb)
            elif self.training and self.cfg_drop_prob > 0.0:
                drop = torch.rand(B, 1, device=t.device) < self.cfg_drop_prob
                topo_emb = torch.where(drop, self.null_topo_emb.expand(B, -1), topo_emb)

        return t_emb + topo_emb


class _AdaLNTransformerBlock(nn.Module):
    """Lightweight AdaLN-Zero sequence block over curve/backbone residues `(B, N, D)`."""

    def __init__(self, hidden_dim: int, cond_dim: int, num_heads: int = 4) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_dim, elementwise_affine=False)
        self.attn = nn.MultiheadAttention(hidden_dim, num_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(hidden_dim, elementwise_affine=False)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, 4 * hidden_dim),
            nn.SiLU(),
            nn.Linear(4 * hidden_dim, hidden_dim),
        )
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(cond_dim, 6 * hidden_dim))
        # AdaLN-Zero initialization: blocks start near identity
        nn.init.zeros_(self.ada[-1].weight)
        nn.init.zeros_(self.ada[-1].bias)

    def forward(self, h: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        shift1, scale1, gate1, shift2, scale2, gate2 = self.ada(cond).chunk(6, dim=-1)
        h_n = self.norm1(h) * (1.0 + scale1.unsqueeze(1)) + shift1.unsqueeze(1)
        attn_out, _ = self.attn(h_n, h_n, h_n, need_weights=False)
        h = h + gate1.unsqueeze(1) * attn_out
        h_n2 = self.norm2(h) * (1.0 + scale2.unsqueeze(1)) + shift2.unsqueeze(1)
        h = h + gate2.unsqueeze(1) * self.ffn(h_n2)
        return h


class TopoConditionedFlowNet(nn.Module):
    """Reference rectified-flow velocity model `v_theta(x_t, t, c_topo)` on `(B, N, 3)` curves.

    Swap the trunk with any SE(3)/FrameFlow backbone while keeping `TopoAdaLNConditioner`
    and the CFG / SMC helpers unchanged.
    """

    def __init__(
        self,
        topo_dim: int,
        hidden_dim: int = 128,
        num_layers: int = 4,
        num_heads: int = 4,
        cfg_drop_prob: float = 0.1,
    ) -> None:
        super().__init__()
        self.cond = TopoAdaLNConditioner(topo_dim, hidden_dim, cfg_drop_prob=cfg_drop_prob)
        self.in_proj = nn.Linear(4, hidden_dim)  # (x, y, z, normalized arc position s in [0, 1])
        self.blocks = nn.ModuleList(
            [_AdaLNTransformerBlock(hidden_dim, hidden_dim, num_heads) for _ in range(num_layers)]
        )
        self.out_norm = nn.LayerNorm(hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, 3)

    def forward(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        c_topo: Optional[torch.Tensor] = None,
        force_drop_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if x_t.ndim != 3 or x_t.shape[-1] != 3:
            raise ValueError(f"Expected x_t of shape (B, N, 3), got {tuple(x_t.shape)}.")
        B, N, _ = x_t.shape
        x_centered = x_t - x_t.mean(dim=1, keepdim=True)
        arc = _arc_grid_cached(N, x_t.device.type, x_t.device.index, x_t.dtype).expand(B, N, 1)
        h = self.in_proj(torch.cat([x_centered, arc], dim=-1))
        cond = self.cond(t, c_topo=c_topo, force_drop_mask=force_drop_mask)
        for blk in self.blocks:
            h = blk(h, cond)
        v = self.out_proj(self.out_norm(h))
        return v - v.mean(dim=1, keepdim=True)


def flow_matching_loss(
    model: nn.Module,
    x_1: torch.Tensor,
    c_topo: torch.Tensor,
    *,
    t_eps: float = 1e-4,
) -> torch.Tensor:
    """Conditional Rectified Flow Matching loss with automatic CFG dropout in `model`."""
    if x_1.ndim != 3 or x_1.shape[-1] != 3:
        raise ValueError(f"Expected x_1 of shape (B, N, 3), got {tuple(x_1.shape)}.")
    B = x_1.shape[0]
    x_1_c = x_1 - x_1.mean(dim=1, keepdim=True)
    x_0 = torch.randn_like(x_1_c)
    x_0 = x_0 - x_0.mean(dim=1, keepdim=True)

    t = torch.rand(B, device=x_1.device, dtype=x_1.dtype) * (1.0 - 2.0 * t_eps) + t_eps
    t_view = t.view(B, 1, 1)
    x_t = (1.0 - t_view) * x_0 + t_view * x_1_c
    u_t = x_1_c - x_0

    v_pred = model(x_t, t, c_topo=c_topo)
    return F.mse_loss(v_pred, u_t)


def _cfg_velocity(
    model: nn.Module,
    x_t: torch.Tensor,
    t: torch.Tensor,
    c_target: Optional[torch.Tensor],
    cfg_scale: float,
    *,
    c_batch_2b: Optional[torch.Tensor] = None,
    drop_mask_2b: Optional[torch.Tensor] = None,
    no_drop_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Compute CFG velocity using a single fused `2*B` batch pass when `cfg_scale` mixes branches."""
    if c_target is None or cfg_scale == 0.0:
        return model(x_t, t, c_topo=None)
    B = x_t.shape[0]
    if cfg_scale == 1.0:
        no_drop = no_drop_mask if no_drop_mask is not None else torch.zeros(B, device=x_t.device, dtype=torch.bool)
        return model(x_t, t, c_topo=c_target, force_drop_mask=no_drop)

    x_2b = torch.cat([x_t, x_t], dim=0)
    t_2b = torch.cat([t, t], dim=0)
    if c_batch_2b is None:
        c_batch_2b = torch.cat([c_target, c_target], dim=0)
    if drop_mask_2b is None:
        drop_mask_2b = torch.empty(2 * B, device=x_t.device, dtype=torch.bool)
        drop_mask_2b[:B] = True
        drop_mask_2b[B:] = False
    v_uncond, v_cond = model(x_2b, t_2b, c_topo=c_batch_2b, force_drop_mask=drop_mask_2b).chunk(2, dim=0)
    return v_uncond + cfg_scale * (v_cond - v_uncond)


@torch.no_grad()
def sample_cfg(
    model: nn.Module,
    shape: Tuple[int, int, int],
    c_target: Optional[torch.Tensor] = None,
    *,
    num_steps: int = 50,
    cfg_scale: float = 2.0,
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Standard Euler ODE sampler with fused Topological Classifier-Free Guidance."""
    if num_steps < 1:
        raise ValueError(f"num_steps must be >= 1, got {num_steps}.")
    B, N, D = shape
    if D != 3:
        raise ValueError(f"Expected shape (B, N, 3), got {shape}.")

    dev = device or (c_target.device if c_target is not None else torch.device("cpu"))
    x = torch.randn(B, N, 3, device=dev, dtype=dtype)
    x = x - x.mean(dim=1, keepdim=True)
    dt = 1.0 / num_steps
    t_sched = torch.linspace(0.0, 1.0 - dt, num_steps, device=dev, dtype=dtype)

    c_batch_2b = None
    drop_mask_2b = None
    no_drop_mask = None
    if c_target is not None and cfg_scale != 0.0:
        if cfg_scale == 1.0:
            no_drop_mask = torch.zeros(B, device=dev, dtype=torch.bool)
        else:
            c_batch_2b = torch.cat([c_target, c_target], dim=0)
            drop_mask_2b = torch.empty(2 * B, device=dev, dtype=torch.bool)
            drop_mask_2b[:B] = True
            drop_mask_2b[B:] = False

    for step in range(num_steps):
        t = t_sched[step].expand(B)
        v = _cfg_velocity(
            model,
            x,
            t,
            c_target,
            cfg_scale,
            c_batch_2b=c_batch_2b,
            drop_mask_2b=drop_mask_2b,
            no_drop_mask=no_drop_mask,
        )
        x = x + dt * v
    return x


def _systematic_resample(log_weights: torch.Tensor) -> torch.Tensor:
    """Low-variance systematic resampling from log-weights `(K,)`."""
    K = log_weights.shape[0]
    probs = torch.softmax(log_weights, dim=0)
    cdf = torch.cumsum(probs, dim=0)
    cdf[-1] = 1.0
    u0 = torch.rand((), device=log_weights.device, dtype=log_weights.dtype) / K
    u = u0 + torch.arange(K, device=log_weights.device, dtype=log_weights.dtype) / K
    return torch.searchsorted(cdf, u).clamp(0, K - 1)


def _systematic_resample_batched(log_weights: torch.Tensor) -> torch.Tensor:
    """Vectorized low-variance systematic resampling from log-weights `(S, K)`."""
    S, K = log_weights.shape
    probs = torch.softmax(log_weights, dim=-1)
    cdf = torch.cumsum(probs, dim=-1)
    cdf[:, -1] = 1.0
    u0 = torch.rand((S, 1), device=log_weights.device, dtype=log_weights.dtype) / K
    grid = torch.arange(K, device=log_weights.device, dtype=log_weights.dtype).unsqueeze(0) / K
    u = u0 + grid
    return torch.searchsorted(cdf, u).clamp(0, K - 1)


def make_kauffman_curve_readout(
    readout: KauffmanBraidReadout,
    dirs: torch.Tensor,
    *,
    closed: bool = True,
    max_strands: int = 2,
) -> ReadoutFn:
    """Wrap `KauffmanBraidReadout` as a `(B, N, 3) -> (B, F)` `ReadoutFn`.

    Uses the vectorized 2-strand writhe LUT (`forward_curves_2strand`) with lazily
    cached orthonormal frames when `max_strands == 2` and `readout.num_strands == 2`.
    """
    if max_strands == 2 and readout.num_strands == 2:
        dirs_cpu64 = dirs.detach().to(device="cpu", dtype=torch.float64)
        frames_cpu64 = precompute_right_handed_frames(dirs_cpu64)
        frames_cache: Dict[torch.device, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {
            torch.device("cpu"): frames_cpu64
        }

        @torch.no_grad()
        def _fn_fast(coords: torch.Tensor) -> torch.Tensor:
            dev = readout.log_r.device
            fr = frames_cache.get(dev)
            if fr is None:
                fr = tuple(f.to(device=dev) for f in frames_cpu64)
                frames_cache[dev] = fr
            c64 = coords.detach().to(device=dev, dtype=torch.float64)
            return readout.forward_curves_2strand(c64, dirs_cpu64, closed=closed, frames=fr)

        return _fn_fast

    @torch.no_grad()
    def _fn(coords: torch.Tensor) -> torch.Tensor:
        c64 = coords.detach().to(device="cpu", dtype=torch.float64)
        braids = [
            encode_curve_pool_braids(c64[i], dirs, closed=closed, max_strands=max_strands)
            for i in range(c64.shape[0])
        ]
        return readout.forward_features(braids)

    return _fn


@dataclass
class SMCSteeringResult:
    best_sample: torch.Tensor        # (N, 3) lowest-energy particle
    all_particles: torch.Tensor      # (K, N, 3) final particle ensemble
    final_scores: torch.Tensor       # (K,) final topological MSE to c_target
    ess_history: List[float]         # ESS at each steering step
    num_resamples: int               # Total resampling events triggered


@dataclass
class BatchedSMCSteeringResult:
    best_samples: torch.Tensor       # (S, N, 3) lowest-energy particle per seed
    all_particles: torch.Tensor      # (S, K, N, 3) final particle ensembles
    final_scores: torch.Tensor       # (S, K) final topological MSE to c_target
    ess_history: torch.Tensor        # (T_steer, S) ESS per seed at each steering step
    num_resamples: torch.Tensor      # (S,) total resampling events triggered per seed


@torch.no_grad()
def sample_smc_steered(
    model: nn.Module,
    readout_fn: ReadoutFn,
    c_target: torch.Tensor,
    num_points: int,
    *,
    num_particles: int = 16,
    num_steps: int = 50,
    cfg_scale: float = 1.5,
    beta: float = 10.0,
    anneal_beta: bool = False,
    steer_t_range: Tuple[float, float] = (0.4, 0.95),
    steer_every: int = 2,
    sde_noise: float = 0.08,
    exact_sde_drift: bool = False,
    ess_frac: float = 0.5,
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
) -> SMCSteeringResult:
    """Feynman-Kac / SMC topological particle steering for Flow Matching.

    Scores 1-step clean predictions `x_1_hat = x_t + (1 - t) * v` with `readout_fn`
    (e.g. `make_kauffman_curve_readout(readout, dirs)`) during `t in steer_t_range`,
    accumulates incremental log-potentials, and performs ESS-gated systematic
    resampling without needing coordinate gradients through discrete crossings.

    If `exact_sde_drift=True`, adds the exact Gaussian rectified-flow score drift
    `0.5 * sigma_t^2 * (t * v - x) / max(1 - t, 1e-2)` so the marginal `p_t(x_t)`
    remains invariant while injecting exploration noise for particle diversity.
    If `anneal_beta=True`, ramps inverse temperature linearly from `0` to `beta`
    across `steer_t_range`.
    """
    if num_particles < 2:
        raise ValueError(f"num_particles must be >= 2 for SMC steering, got {num_particles}.")
    if num_steps < 2:
        raise ValueError(f"num_steps must be >= 2, got {num_steps}.")
    if c_target.ndim == 2 and c_target.shape[0] == 1:
        c_target = c_target.squeeze(0)
    if c_target.ndim != 1:
        raise ValueError(f"c_target must be 1-D (topo_dim,), got shape {tuple(c_target.shape)}.")

    dev = device or c_target.device
    K = num_particles
    c_tgt = c_target.to(device=dev, dtype=dtype)
    c_batch = c_tgt.unsqueeze(0).expand(K, -1)

    c_batch_2b = None
    drop_mask_2b = None
    no_drop_mask = None
    if cfg_scale == 1.0:
        no_drop_mask = torch.zeros(K, device=dev, dtype=torch.bool)
    elif cfg_scale != 0.0:
        c_batch_2b = c_tgt.unsqueeze(0).expand(2 * K, -1)
        drop_mask_2b = torch.empty(2 * K, device=dev, dtype=torch.bool)
        drop_mask_2b[:K] = True
        drop_mask_2b[K:] = False

    x = torch.randn(K, num_points, 3, device=dev, dtype=dtype)
    x = x - x.mean(dim=1, keepdim=True)

    dt = 1.0 / num_steps
    sqrt_dt = math.sqrt(dt)
    t_sched = torch.linspace(0.0, 1.0 - dt, num_steps, device=dev, dtype=dtype)
    t_start, t_end = steer_t_range
    t_span = max(t_end - t_start, 1e-6)
    steer_step = max(1, steer_every)

    log_w = torch.zeros(K, device=dev, dtype=dtype)
    prev_log_pot = torch.zeros(K, device=dev, dtype=dtype)
    ess_history: List[float] = []
    num_resamples = 0

    for step in range(num_steps):
        t_val = step * dt
        t = t_sched[step].expand(K)
        v = _cfg_velocity(
            model,
            x,
            t,
            c_batch,
            cfg_scale,
            c_batch_2b=c_batch_2b,
            drop_mask_2b=drop_mask_2b,
            no_drop_mask=no_drop_mask,
        )

        in_window = (t_start <= t_val <= t_end) and (step % steer_step == 0)
        if in_window:
            x_1_hat = x + (1.0 - t_val) * v
            topo_feats = readout_fn(x_1_hat).to(device=dev, dtype=dtype)
            if topo_feats.shape != (K, c_tgt.shape[0]):
                raise ValueError(
                    f"readout_fn returned shape {tuple(topo_feats.shape)}, "
                    f"expected ({K}, {c_tgt.shape[0]})."
                )
            mse = (topo_feats - c_batch).pow(2).mean(dim=-1)
            beta_t = beta * min(1.0, max(0.0, (t_val - t_start) / t_span)) if anneal_beta else beta
            log_pot = -beta_t * mse
            log_w = log_w + (log_pot - prev_log_pot)
            prev_log_pot = log_pot

            probs = torch.softmax(log_w, dim=0)
            ess = float((1.0 / probs.pow(2).sum()).item())
            ess_history.append(ess)

            if ess < ess_frac * K:
                idx = _systematic_resample(log_w)
                x = x[idx]
                v = v[idx]
                prev_log_pot = prev_log_pot[idx]
                log_w.zero_()
                num_resamples += 1

        if sde_noise > 0.0 and step < num_steps - 1:
            sigma_t = sde_noise * math.sqrt(max(0.0, 1.0 - t_val))
            drift = v
            if exact_sde_drift:
                score = (t_val * v - x) / max(1.0 - t_val, 1e-2)
                drift = v + 0.5 * (sigma_t * sigma_t) * score
            noise = torch.randn_like(x)
            noise = noise - noise.mean(dim=1, keepdim=True)
            x = x + dt * drift + sigma_t * sqrt_dt * noise
        else:
            x = x + dt * v

    final_feats = readout_fn(x).to(device=dev, dtype=dtype)
    final_scores = (final_feats - c_batch).pow(2).mean(dim=-1)
    best_idx = int(torch.argmin(final_scores).item())

    return SMCSteeringResult(
        best_sample=x[best_idx],
        all_particles=x,
        final_scores=final_scores,
        ess_history=ess_history,
        num_resamples=num_resamples,
    )


@torch.no_grad()
def sample_smc_steered_batched(
    model: nn.Module,
    readout_fn: ReadoutFn,
    c_target: torch.Tensor,
    num_points: int,
    *,
    num_samples: int = 16,
    num_particles: int = 8,
    num_steps: int = 50,
    cfg_scale: float = 1.5,
    beta: float = 10.0,
    anneal_beta: bool = False,
    steer_t_range: Tuple[float, float] = (0.4, 0.95),
    steer_every: int = 2,
    sde_noise: float = 0.08,
    exact_sde_drift: bool = False,
    ess_frac: float = 0.5,
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
) -> BatchedSMCSteeringResult:
    """Batched Feynman-Kac / SMC steering over `(S, K, N, 3)` ensembles in one fused loop.

    Runs `num_samples` (`S`) independent `num_particles` (`K`) SMC samplers in parallel
    with fused `2*S*K` CFG velocity passes and sync-free vectorized systematic resampling.
    Accepts either a shared 1-D target `(topo_dim,)` or per-sample targets `(S, topo_dim)`.
    """
    if num_samples < 1:
        raise ValueError(f"num_samples must be >= 1, got {num_samples}.")
    if num_particles < 2:
        raise ValueError(f"num_particles must be >= 2, got {num_particles}.")
    if num_steps < 2:
        raise ValueError(f"num_steps must be >= 2, got {num_steps}.")

    dev = device or c_target.device
    S, K = num_samples, num_particles
    SK = S * K

    if c_target.ndim == 1:
        c_s = c_target.to(device=dev, dtype=dtype).unsqueeze(0).expand(S, -1)
    elif c_target.ndim == 2 and c_target.shape[0] == 1:
        c_s = c_target.to(device=dev, dtype=dtype).expand(S, -1)
    elif c_target.ndim == 2 and c_target.shape[0] == S:
        c_s = c_target.to(device=dev, dtype=dtype)
    else:
        raise ValueError(
            f"c_target must have shape (topo_dim,) or ({S}, topo_dim), got {tuple(c_target.shape)}."
        )
    topo_dim = c_s.shape[-1]
    c_flat = c_s.unsqueeze(1).expand(S, K, topo_dim).reshape(SK, topo_dim)

    c_batch_2b = None
    drop_mask_2b = None
    no_drop_mask = None
    if cfg_scale == 1.0:
        no_drop_mask = torch.zeros(SK, device=dev, dtype=torch.bool)
    elif cfg_scale != 0.0:
        c_batch_2b = torch.cat([c_flat, c_flat], dim=0)
        drop_mask_2b = torch.empty(2 * SK, device=dev, dtype=torch.bool)
        drop_mask_2b[:SK] = True
        drop_mask_2b[SK:] = False

    x = torch.randn(SK, num_points, 3, device=dev, dtype=dtype)
    x = x - x.mean(dim=1, keepdim=True)

    dt = 1.0 / num_steps
    sqrt_dt = math.sqrt(dt)
    t_sched = torch.linspace(0.0, 1.0 - dt, num_steps, device=dev, dtype=dtype)
    t_start, t_end = steer_t_range
    t_span = max(t_end - t_start, 1e-6)
    steer_step = max(1, steer_every)

    log_w = torch.zeros(S, K, device=dev, dtype=dtype)
    prev_log_pot = torch.zeros(S, K, device=dev, dtype=dtype)
    ess_rows: List[torch.Tensor] = []
    num_resamples = torch.zeros(S, device=dev, dtype=torch.long)
    row_offsets = torch.arange(S, device=dev, dtype=torch.long).unsqueeze(1) * K
    identity_idx = torch.arange(K, device=dev, dtype=torch.long).unsqueeze(0).expand(S, K)

    for step in range(num_steps):
        t_val = step * dt
        t = t_sched[step].expand(SK)
        v = _cfg_velocity(
            model,
            x,
            t,
            c_flat,
            cfg_scale,
            c_batch_2b=c_batch_2b,
            drop_mask_2b=drop_mask_2b,
            no_drop_mask=no_drop_mask,
        )

        in_window = (t_start <= t_val <= t_end) and (step % steer_step == 0)
        if in_window:
            x_1_hat = x + (1.0 - t_val) * v
            topo_feats = readout_fn(x_1_hat).to(device=dev, dtype=dtype)
            if topo_feats.shape != (SK, topo_dim):
                raise ValueError(
                    f"readout_fn returned shape {tuple(topo_feats.shape)}, "
                    f"expected ({SK}, {topo_dim})."
                )
            mse = (topo_feats - c_flat).pow(2).mean(dim=-1).view(S, K)
            beta_t = beta * min(1.0, max(0.0, (t_val - t_start) / t_span)) if anneal_beta else beta
            log_pot = -beta_t * mse
            log_w = log_w + (log_pot - prev_log_pot)
            prev_log_pot = log_pot

            probs = torch.softmax(log_w, dim=-1)
            ess = 1.0 / probs.pow(2).sum(dim=-1)  # (S,)
            ess_rows.append(ess)

            need_resamp = ess < (ess_frac * K)  # (S,)
            local_idx = _systematic_resample_batched(log_w)
            sel_local = torch.where(need_resamp.unsqueeze(1), local_idx, identity_idx)
            flat_idx = (row_offsets + sel_local).reshape(SK)
            x = x[flat_idx]
            v = v[flat_idx]
            prev_log_pot = torch.gather(prev_log_pot, 1, sel_local)
            log_w = torch.where(need_resamp.unsqueeze(1), torch.zeros_like(log_w), log_w)
            num_resamples = num_resamples + need_resamp.to(torch.long)

        if sde_noise > 0.0 and step < num_steps - 1:
            sigma_t = sde_noise * math.sqrt(max(0.0, 1.0 - t_val))
            drift = v
            if exact_sde_drift:
                score = (t_val * v - x) / max(1.0 - t_val, 1e-2)
                drift = v + 0.5 * (sigma_t * sigma_t) * score
            noise = torch.randn_like(x)
            noise = noise - noise.mean(dim=1, keepdim=True)
            x = x + dt * drift + sigma_t * sqrt_dt * noise
        else:
            x = x + dt * v

    final_feats = readout_fn(x).to(device=dev, dtype=dtype)
    final_scores = (final_feats - c_flat).pow(2).mean(dim=-1).view(S, K)
    all_particles = x.view(S, K, num_points, 3)
    best_idx = torch.argmin(final_scores, dim=-1)
    best_samples = all_particles[torch.arange(S, device=dev), best_idx]
    ess_hist = (
        torch.stack(ess_rows, dim=0)
        if ess_rows
        else torch.empty((0, S), device=dev, dtype=dtype)
    )
    return BatchedSMCSteeringResult(
        best_samples=best_samples,
        all_particles=all_particles,
        final_scores=final_scores,
        ess_history=ess_hist,
        num_resamples=num_resamples,
    )
