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
from typing import Callable, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from planar_eq.topology.kauffman import KauffmanBraidReadout, encode_curve_pool_braids

ReadoutFn = Callable[[torch.Tensor], torch.Tensor]


def _sinusoidal_time_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    """Standard sinusoidal embedding for scalar flow time `t` in `[0, 1]`."""
    if t.ndim != 1:
        raise ValueError(f"Expected 1-D time tensor (B,), got shape {tuple(t.shape)}.")
    half = dim // 2
    freqs = torch.exp(
        -math.log(10000.0) * torch.arange(half, device=t.device, dtype=t.dtype) / max(1, half - 1)
    )
    args = t[:, None] * freqs[None, :] * (2.0 * math.pi)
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
        arc = torch.linspace(0.0, 1.0, N, device=x_t.device, dtype=x_t.dtype).view(1, N, 1).expand(B, N, 1)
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
) -> torch.Tensor:
    if c_target is None or cfg_scale == 0.0:
        return model(x_t, t, c_topo=None)
    # Explicitly disable stochastic CFG dropout during sampling even if model.train() is set
    no_drop = torch.zeros(x_t.shape[0], device=x_t.device, dtype=torch.bool)
    if cfg_scale == 1.0:
        return model(x_t, t, c_topo=c_target, force_drop_mask=no_drop)
    v_uncond = model(x_t, t, c_topo=None)
    v_cond = model(x_t, t, c_topo=c_target, force_drop_mask=no_drop)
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
    """Standard Euler ODE sampler with Topological Classifier-Free Guidance."""
    if num_steps < 1:
        raise ValueError(f"num_steps must be >= 1, got {num_steps}.")
    B, N, D = shape
    if D != 3:
        raise ValueError(f"Expected shape (B, N, 3), got {shape}.")

    dev = device or (c_target.device if c_target is not None else torch.device("cpu"))
    x = torch.randn(B, N, 3, device=dev, dtype=dtype)
    x = x - x.mean(dim=1, keepdim=True)
    dt = 1.0 / num_steps

    for step in range(num_steps):
        t_val = step * dt
        t = torch.full((B,), t_val, device=dev, dtype=dtype)
        v = _cfg_velocity(model, x, t, c_target, cfg_scale)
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
    idx = torch.searchsorted(cdf, u).clamp(0, K - 1)
    return idx


def make_kauffman_curve_readout(
    readout: KauffmanBraidReadout,
    dirs: torch.Tensor,
    *,
    closed: bool = True,
    max_strands: int = 2,
) -> ReadoutFn:
    """Wrap `KauffmanBraidReadout.forward_features` as a `(B, N, 3) -> (B, F)` `ReadoutFn`."""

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

    x = torch.randn(K, num_points, 3, device=dev, dtype=dtype)
    x = x - x.mean(dim=1, keepdim=True)

    dt = 1.0 / num_steps
    sqrt_dt = math.sqrt(dt)
    t_start, t_end = steer_t_range

    log_w = torch.zeros(K, device=dev, dtype=dtype)
    prev_log_pot = torch.zeros(K, device=dev, dtype=dtype)
    ess_history: List[float] = []
    num_resamples = 0

    for step in range(num_steps):
        t_val = step * dt
        t = torch.full((K,), t_val, device=dev, dtype=dtype)
        v = _cfg_velocity(model, x, t, c_batch, cfg_scale)

        in_window = (t_start <= t_val <= t_end) and (step % max(1, steer_every) == 0)
        if in_window:
            x_1_hat = x + (1.0 - t_val) * v
            topo_feats = readout_fn(x_1_hat).to(device=dev, dtype=dtype)
            if topo_feats.shape != (K, c_tgt.shape[0]):
                raise ValueError(
                    f"readout_fn returned shape {tuple(topo_feats.shape)}, "
                    f"expected ({K}, {c_tgt.shape[0]})."
                )
            mse = (topo_feats - c_batch).pow(2).mean(dim=-1)
            log_pot = -beta * mse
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
