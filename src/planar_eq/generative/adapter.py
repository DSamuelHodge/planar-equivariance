"""Drop-in `SteerableFlowAdapter` for frozen external SE(3) flow/diffusion backbones.

Supports **zero-retraining** inference-time Feynman–Kac / SMC topological steering
with **SDE noise injection** on both `R^3` translations and `SO(3)` backbone frames
so SMC particles maintain diversity and avoid premature collapse.

Included adapters:
  - `FrameFlowAdapter`: wraps a frozen `microsoft/protein-frame-flow` `(model, flow_matcher)`
    pair using its native `(trans_t, rotmats_t, t)` state representation.
  - `CoordinateFlowAdapter`: wraps any `(x_t, t) -> v_t` coordinate flow model
    (optionally CFG-conditioned).
  - `SyntheticSE3BackboneAdapter`: lightweight pure-PyTorch SE(3) rectified-flow
    backbone for local CPU verification and ablations prior to GPU foundation runs.
"""

from __future__ import annotations

import math
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from planar_eq.generative.flow_guidance import _systematic_resample

EnergyFn = Callable[[torch.Tensor], torch.Tensor]


# ---------------------------------------------------------------------------
# Exact SO(3) Lie algebra utilities (proper det=+1, numerically safe near 0/pi)
# ---------------------------------------------------------------------------

def so3_hat(w: torch.Tensor) -> torch.Tensor:
    """Map tangent vector `(..., 3)` to skew-symmetric matrix `(..., 3, 3)`."""
    wx, wy, wz = w[..., 0], w[..., 1], w[..., 2]
    z = torch.zeros_like(wx)
    return torch.stack(
        [
            torch.stack([z, -wz, wy], dim=-1),
            torch.stack([wz, z, -wx], dim=-1),
            torch.stack([-wy, wx, z], dim=-1),
        ],
        dim=-2,
    )


def so3_vee(W: torch.Tensor) -> torch.Tensor:
    """Map skew-symmetric matrix `(..., 3, 3)` to tangent vector `(..., 3)`."""
    return torch.stack([W[..., 2, 1], W[..., 0, 2], W[..., 1, 0]], dim=-1)


def so3_exp(w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Exact Rodrigues exponential map `so(3) -> SO(3)` (`det=+1`, orthogonal)."""
    theta_sq = (w * w).sum(dim=-1, keepdim=True)
    theta = torch.sqrt(theta_sq + 1e-16)
    small = theta < eps
    a = torch.where(small, 1.0 - theta_sq / 6.0, torch.sin(theta) / theta)
    b = torch.where(small, 0.5 - theta_sq / 24.0, (1.0 - torch.cos(theta)) / (theta_sq + 1e-16))
    K = so3_hat(w)
    eye = torch.eye(3, device=w.device, dtype=w.dtype).expand_as(K)
    return eye + a.unsqueeze(-1) * K + b.unsqueeze(-1) * (K @ K)


def so3_log(R: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Numerically safe logarithmic map `SO(3) -> so(3)` (returns axis-angle vector)."""
    trace = R[..., 0, 0] + R[..., 1, 1] + R[..., 2, 2]
    cos_t = ((trace - 1.0) * 0.5).clamp(-1.0 + 1e-7, 1.0 - 1e-7)
    theta = torch.acos(cos_t)
    small = theta < eps
    skew = 0.5 * (R - R.transpose(-1, -2))
    v = so3_vee(skew)
    scale = torch.where(small, torch.ones_like(theta), theta / torch.sin(theta).clamp(min=1e-7))
    return v * scale.unsqueeze(-1)


def so3_sde_step(
    rotmats_t: torch.Tensor,
    rot_vel: torch.Tensor,
    dt: float,
    rot_sde_noise: float,
    t_val: float,
) -> torch.Tensor:
    """Right-invariant Euler–Maruyama step on `SO(3)` preserving exact orthogonality."""
    sqrt_dt = math.sqrt(max(dt, 0.0))
    sigma_r = rot_sde_noise * math.sqrt(max(0.0, 1.0 - t_val))
    step_w = dt * rot_vel
    if sigma_r > 0.0:
        step_w = step_w + sigma_r * sqrt_dt * torch.randn_like(rot_vel)
    return rotmats_t @ so3_exp(step_w)


def project_to_so3(R: torch.Tensor) -> torch.Tensor:
    """Re-orthogonalize batched matrices `(..., 3, 3)` onto proper `SO(3)` (`det=+1`)."""
    orig_shape = R.shape
    Rf = R.reshape(-1, 3, 3).to(dtype=torch.float64)
    U, _, Vh = torch.linalg.svd(Rf)
    det = torch.linalg.det(U @ Vh)
    D = torch.ones(Rf.shape[0], 3, device=R.device, dtype=torch.float64)
    D[:, 2] = torch.where(det < 0, -1.0, 1.0)
    out = (U * D.unsqueeze(1)) @ Vh
    return out.to(dtype=R.dtype).reshape(orig_shape)


# ---------------------------------------------------------------------------
# Adapter State & Base Interface
# ---------------------------------------------------------------------------

@dataclass
class FlowState:
    """Unified particle state for coordinate or SE(3) frame flow-matching models."""

    trans_t: torch.Tensor                      # (K, N, 3) translations (centered)
    rotmats_t: Optional[torch.Tensor] = None   # (K, N, 3, 3) optional SO(3) backbone frames
    extra: Dict[str, Any] = field(default_factory=dict)

    def resample(self, idx: torch.Tensor) -> "FlowState":
        new_rot = self.rotmats_t[idx] if self.rotmats_t is not None else None
        new_extra: Dict[str, Any] = {}
        K = self.trans_t.shape[0]
        for k, v in self.extra.items():
            if isinstance(v, torch.Tensor) and v.ndim >= 1 and v.shape[0] == K:
                new_extra[k] = v[idx]
            else:
                new_extra[k] = v
        return FlowState(trans_t=self.trans_t[idx], rotmats_t=new_rot, extra=new_extra)


class SteerableFlowAdapter(ABC):
    """Abstract adapter enabling zero-training FK-SMC steering on any flow/diffusion backbone."""

    def __init__(
        self,
        coord_scale_ang: float = 1.0,
        t_eps: float = 1e-2,
        prior_trans_std: float = 1.0,
    ) -> None:
        self.coord_scale_ang = float(coord_scale_ang)
        self.t_eps = float(t_eps)
        self.prior_trans_std = float(prior_trans_std)

    @abstractmethod
    def sample_prior(
        self,
        num_particles: int,
        num_points: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> FlowState:
        """Sample initial `t = 0` particle ensemble."""

    @abstractmethod
    def predict(
        self,
        state: FlowState,
        t: torch.Tensor,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
        """Return `(trans_vel, rot_vel_or_none, trans_1_hat)` at flow time `t: (K,)`."""

    def to_ca_ang(self, trans: torch.Tensor) -> torch.Tensor:
        """Convert backbone translation units into native Ångströms `(K, N, 3)`."""
        return trans * self.coord_scale_ang

    def step(
        self,
        state: FlowState,
        trans_vel: torch.Tensor,
        rot_vel: Optional[torch.Tensor],
        t_val: float,
        dt: float,
        *,
        sde_noise: float = 0.0,
        rot_sde_noise: float = 0.0,
        exact_sde_drift: bool = True,
        is_last_step: bool = False,
    ) -> FlowState:
        """Advance particle state with optional `R^3` + `SO(3)` SDE noise injection."""
        x = state.trans_t
        if sde_noise > 0.0 and not is_last_step:
            sqrt_dt = math.sqrt(max(dt, 0.0))
            sigma_t = sde_noise * math.sqrt(max(0.0, 1.0 - t_val))
            drift = trans_vel
            if exact_sde_drift:
                # Exact rectified-flow conditional score for x_0 ~ N(0, prior_trans_std^2 I):
                #   grad log p(x_t | x_1) = (t * v - x_t) / ((1 - t) * prior_trans_std^2)
                var0 = max(self.prior_trans_std * self.prior_trans_std, 1e-6)
                score = (t_val * trans_vel - x) / max((1.0 - t_val) * var0, self.t_eps)
                drift = trans_vel + 0.5 * (sigma_t * sigma_t) * score
            noise = torch.randn_like(x)
            noise = noise - noise.mean(dim=1, keepdim=True)
            x_next = x + dt * drift + sigma_t * sqrt_dt * noise
        else:
            x_next = x + dt * trans_vel
        x_next = x_next - x_next.mean(dim=1, keepdim=True)

        r_next = state.rotmats_t
        if state.rotmats_t is not None and rot_vel is not None:
            r_eff = rot_sde_noise if not is_last_step else 0.0
            r_next = so3_sde_step(state.rotmats_t, rot_vel, dt, r_eff, t_val)
            if is_last_step:
                r_next = project_to_so3(r_next)
        return FlowState(trans_t=x_next, rotmats_t=r_next, extra=state.extra)


# ---------------------------------------------------------------------------
# Concrete Adapters
# ---------------------------------------------------------------------------

class FrameFlowAdapter(SteerableFlowAdapter):
    """Drop-in adapter for frozen `microsoft/protein-frame-flow` `(model, flow_matcher)` pairs.

    Matches FrameFlow's native `SE(3)` parameterization (`trans_t: (K, N, 3)`,
    `rotmats_t: (K, N, 3, 3)` in Ångströms). Supply `forward_fn` if wrapping a custom
    fork or Hydra-configured checkpoint whose batch dict keys differ.
    """

    def __init__(
        self,
        model: nn.Module,
        *,
        flow_matcher: Optional[Any] = None,
        forward_fn: Optional[Callable[[nn.Module, FlowState, torch.Tensor], Dict[str, torch.Tensor]]] = None,
        prior_trans_std_ang: float = 10.0,
        coord_scale_ang: float = 1.0,
        t_eps: float = 1e-2,
    ) -> None:
        super().__init__(
            coord_scale_ang=coord_scale_ang,
            t_eps=t_eps,
            prior_trans_std=prior_trans_std_ang,
        )
        self.model = model
        self.flow_matcher = flow_matcher
        self.forward_fn = forward_fn
        self.prior_trans_std_ang = float(prior_trans_std_ang)

    def sample_prior(
        self,
        num_particles: int,
        num_points: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> FlowState:
        K, N = num_particles, num_points
        if self.flow_matcher is not None and hasattr(self.flow_matcher, "sample_prior"):
            prior = self.flow_matcher.sample_prior(K, N)
            if isinstance(prior, tuple):
                trans_0, rot_0 = prior[0].to(device=device, dtype=dtype), prior[1].to(device=device, dtype=dtype)
            else:
                trans_0 = prior["trans_t"].to(device=device, dtype=dtype)
                rot_0 = prior["rotmats_t"].to(device=device, dtype=dtype)
        else:
            trans_0 = torch.randn(K, N, 3, device=device, dtype=dtype) * self.prior_trans_std_ang
            # Uniform-ish random SO(3) prior via random tangent vectors
            rot_0 = so3_exp(torch.randn(K, N, 3, device=device, dtype=dtype) * math.pi)
        trans_0 = trans_0 - trans_0.mean(dim=1, keepdim=True)
        res_mask = torch.ones(K, N, device=device, dtype=dtype)
        res_idx = torch.arange(N, device=device, dtype=dtype).unsqueeze(0).expand(K, N)
        trans_sc = torch.zeros_like(trans_0)
        return FlowState(
            trans_t=trans_0,
            rotmats_t=rot_0,
            extra={"res_mask": res_mask, "res_idx": res_idx, "trans_sc": trans_sc},
        )

    def _call_model(self, state: FlowState, t: torch.Tensor) -> Dict[str, torch.Tensor]:
        if self.forward_fn is not None:
            return self.forward_fn(self.model, state, t)
        K, N, _ = state.trans_t.shape
        dev, dt = state.trans_t.device, state.trans_t.dtype
        res_mask = state.extra.get("res_mask", torch.ones(K, N, device=dev, dtype=dt))
        diffuse_mask = state.extra.get("diffuse_mask", res_mask)
        res_idx = state.extra.get("res_idx", torch.arange(N, device=dev, dtype=dt).unsqueeze(0).expand(K, N))
        trans_sc = state.extra.get("trans_sc", torch.zeros_like(state.trans_t))
        t_c = t.clamp(self.t_eps, 0.999)
        batch = {
            "trans_t": state.trans_t,
            "rotmats_t": state.rotmats_t,
            "t": t_c,
            "res_mask": res_mask,
            "diffuse_mask": diffuse_mask,
            "res_idx": res_idx,
            "so3_t": t_c.unsqueeze(-1),
            "r3_t": t_c.unsqueeze(-1),
            "trans_sc": trans_sc,
        }
        out = self.model(batch)
        if "pred_trans" in out:
            state.extra["trans_sc"] = out["pred_trans"].detach()
        return out

    def predict(
        self,
        state: FlowState,
        t: torch.Tensor,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
        out = self._call_model(state, t)
        t_v = t.view(-1, 1, 1)
        denom = (1.0 - t_v).clamp(min=self.t_eps)

        if "pred_trans" in out:
            trans_1_hat = out["pred_trans"]
            trans_vel = (trans_1_hat - state.trans_t) / denom
        elif "trans_velocity" in out:
            trans_vel = out["trans_velocity"]
            trans_1_hat = state.trans_t + (1.0 - t_v) * trans_vel
        else:
            raise KeyError(f"FrameFlow output missing 'pred_trans' or 'trans_velocity': {list(out.keys())}")
        trans_1_hat = trans_1_hat - trans_1_hat.mean(dim=1, keepdim=True)
        trans_vel = trans_vel - trans_vel.mean(dim=1, keepdim=True)

        rot_vel: Optional[torch.Tensor] = None
        if state.rotmats_t is not None:
            if "pred_rotmats" in out:
                dR = state.rotmats_t.transpose(-1, -2) @ out["pred_rotmats"]
                rot_vel = so3_log(dR) / denom
            elif "rot_velocity" in out:
                rot_vel = out["rot_velocity"]
        return trans_vel, rot_vel, trans_1_hat


class CoordinateFlowAdapter(SteerableFlowAdapter):
    """Wrap any coordinate rectified-flow model `(x_t, t, ...) -> v_t` (with optional CFG)."""

    def __init__(
        self,
        model: nn.Module,
        *,
        coord_scale_ang: float = 1.0,
        c_topo: Optional[torch.Tensor] = None,
        cfg_scale: float = 1.0,
    ) -> None:
        super().__init__(coord_scale_ang=coord_scale_ang, prior_trans_std=1.0)
        self.model = model
        self.c_topo = c_topo
        self.cfg_scale = float(cfg_scale)

    def sample_prior(
        self,
        num_particles: int,
        num_points: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> FlowState:
        x = torch.randn(num_particles, num_points, 3, device=device, dtype=dtype)
        return FlowState(trans_t=x - x.mean(dim=1, keepdim=True))

    def predict(
        self,
        state: FlowState,
        t: torch.Tensor,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
        x = state.trans_t
        if self.c_topo is None or self.cfg_scale == 0.0:
            v = self.model(x, t)
        elif self.cfg_scale == 1.0:
            c = self.c_topo.to(device=x.device, dtype=x.dtype).expand(x.shape[0], -1)
            no_drop = torch.zeros(x.shape[0], device=x.device, dtype=torch.bool)
            v = self.model(x, t, c, force_drop_mask=no_drop)
        else:
            K = x.shape[0]
            c = self.c_topo.to(device=x.device, dtype=x.dtype).expand(K, -1)
            no_drop = torch.zeros(K, device=x.device, dtype=torch.bool)
            v_u = self.model(x, t, None)
            v_c = self.model(x, t, c, force_drop_mask=no_drop)
            v = v_u + self.cfg_scale * (v_c - v_u)
        v = v - v.mean(dim=1, keepdim=True)
        x1_hat = x + (1.0 - t.view(-1, 1, 1)) * v
        return v, None, x1_hat


class SyntheticSE3BackboneAdapter(SteerableFlowAdapter):
    """Lightweight frozen SE(3) flow backbone mixing valid and mis-threaded modes.

    Simulates a real un-guarded foundation model (e.g., FrameFlow) prior to spinning up
    GPU compute: emits both valid structures AND realistic unthreaded/mirror/clash modes
    along a rectified-flow path with proper `SO(3)` frames, so the 4-way SMC ablation
    can be exercised deterministically on CPU.
    """

    def __init__(
        self,
        mode_templates_ang: torch.Tensor,
        mode_probs: Optional[torch.Tensor] = None,
        *,
        coord_scale_ang: float = 1.0,
        drift_jitter: float = 0.05,
        seed: int = 0,
    ) -> None:
        super().__init__(coord_scale_ang=coord_scale_ang, prior_trans_std=4.0)
        self.modes = mode_templates_ang.detach().clone()  # (M, N, 3) in Å
        self.modes = self.modes - self.modes.mean(dim=1, keepdim=True)
        M = self.modes.shape[0]
        if mode_probs is None:
            self.probs = torch.full((M,), 1.0 / M, dtype=torch.float64)
        else:
            p = mode_probs.to(dtype=torch.float64)
            self.probs = p / p.sum()
        self.drift_jitter = float(drift_jitter)
        self._gen = torch.Generator().manual_seed(seed)

    def _template_frames(self, coords: torch.Tensor) -> torch.Tensor:
        """Build right-handed local backbone frames `(..., N, 3, 3)` along `Cα` tangents."""
        N = coords.shape[-2]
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

    def sample_prior(
        self,
        num_particles: int,
        num_points: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> FlowState:
        K = num_particles
        modes_dev = self.modes.to(device=device, dtype=dtype)
        idx = torch.multinomial(self.probs, K, replacement=True, generator=self._gen).to(device=device)
        targets = modes_dev[idx]
        # Random proper SO(3) rotation per particle to model SE(3) foundation diversity
        R = so3_exp(torch.randn(K, 3, device=device, dtype=dtype) * math.pi)
        targets = torch.bmm(targets, R.transpose(-1, -2))
        targets = targets + self.drift_jitter * torch.randn_like(targets)
        targets = targets - targets.mean(dim=1, keepdim=True)
        x0 = torch.randn(K, num_points, 3, device=device, dtype=dtype) * 4.0
        x0 = x0 - x0.mean(dim=1, keepdim=True)
        r0 = so3_exp(torch.randn(K, num_points, 3, device=device, dtype=dtype) * 0.5)
        r_tgt = self._template_frames(targets)
        return FlowState(
            trans_t=x0,
            rotmats_t=r0,
            extra={"target_trans": targets, "target_rot": r_tgt, "mode_idx": idx},
        )

    def predict(
        self,
        state: FlowState,
        t: torch.Tensor,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
        t_v = t.view(-1, 1, 1)
        denom = (1.0 - t_v).clamp(min=self.t_eps)
        target = state.extra["target_trans"]
        trans_vel = (target - state.trans_t) / denom
        trans_1_hat = target
        rot_vel = None
        if state.rotmats_t is not None and "target_rot" in state.extra:
            dR = state.rotmats_t.transpose(-1, -2) @ state.extra["target_rot"]
            rot_vel = so3_log(dR) / denom
        return trans_vel, rot_vel, trans_1_hat


# ---------------------------------------------------------------------------
# Unified FK-SMC Steering Engine & 4-Way Ablation
# ---------------------------------------------------------------------------

@dataclass
class AdapterSMCResult:
    best_ca_ang: torch.Tensor        # (N, 3) lowest-energy particle in Å
    all_ca_ang: torch.Tensor         # (K, N, 3) final ensemble in Å
    final_energies: torch.Tensor     # (K,)
    ess_history: List[float]
    num_resamples: int
    wall_ms: float
    ms_per_step: float
    final_rotmats: Optional[torch.Tensor] = None  # (N, 3, 3) when SE(3) frames are present
    mean_ess: float = 0.0


@torch.no_grad()
def run_steered_smc(
    adapter: SteerableFlowAdapter,
    energy_fn: Optional[EnergyFn],
    num_points: int,
    *,
    num_particles: int = 8,
    num_steps: int = 30,
    beta: float = 4.0,
    anneal_beta: bool = False,
    use_resampling: bool = True,
    steer_t_range: Tuple[float, float] = (0.35, 0.94),
    steer_every: int = 2,
    sde_noise: float = 0.25,
    rot_sde_noise: float = 0.10,
    exact_sde_drift: bool = True,
    ess_frac: float = 0.55,
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
) -> AdapterSMCResult:
    """Zero-training Feynman–Kac / SMC steering on any `SteerableFlowAdapter`."""
    dev = device or torch.device("cpu")
    K = num_particles
    dt = 1.0 / num_steps
    t_start, t_end = steer_t_range
    t_span = max(t_end - t_start, 1e-6)
    steer_step = max(1, steer_every)

    t0 = time.perf_counter()
    state = adapter.sample_prior(K, num_points, dev, dtype)
    log_w = torch.zeros(K, device=dev, dtype=dtype)
    prev_log_pot = torch.zeros(K, device=dev, dtype=dtype)
    ess_history: List[float] = []
    num_resamples = 0

    for step in range(num_steps):
        t_val = step * dt
        t = torch.full((K,), t_val, device=dev, dtype=dtype)
        trans_vel, rot_vel, trans_1_hat = adapter.predict(state, t)

        if use_resampling and energy_fn is not None and (t_start <= t_val <= t_end) and (step % steer_step == 0):
            ca_hat = adapter.to_ca_ang(trans_1_hat)
            energies = energy_fn(ca_hat).to(device=dev, dtype=dtype)
            beta_t = beta * min(1.0, max(0.0, (t_val - t_start) / t_span)) if anneal_beta else beta
            log_pot = -beta_t * energies
            log_w = log_w + (log_pot - prev_log_pot)
            prev_log_pot = log_pot

            probs = torch.softmax(log_w, dim=0)
            ess = float((1.0 / probs.pow(2).sum()).item())
            ess_history.append(ess)

            if ess < ess_frac * K:
                idx = _systematic_resample(log_w)
                state = state.resample(idx)
                trans_vel = trans_vel[idx]
                if rot_vel is not None:
                    rot_vel = rot_vel[idx]
                prev_log_pot = prev_log_pot[idx]
                log_w.zero_()
                num_resamples += 1

        state = adapter.step(
            state,
            trans_vel,
            rot_vel,
            t_val,
            dt,
            sde_noise=sde_noise,
            rot_sde_noise=rot_sde_noise,
            exact_sde_drift=exact_sde_drift,
            is_last_step=(step == num_steps - 1),
        )

    all_ca = adapter.to_ca_ang(state.trans_t)
    if energy_fn is not None:
        final_e = energy_fn(all_ca).to(device=dev, dtype=dtype)
        best_idx = int(torch.argmin(final_e).item())
    else:
        final_e = torch.zeros(K, device=dev, dtype=dtype)
        best_idx = 0
    wall_ms = (time.perf_counter() - t0) * 1e3
    best_rot = state.rotmats_t[best_idx] if state.rotmats_t is not None else None
    mean_ess = sum(ess_history) / len(ess_history) if ess_history else float(K)
    return AdapterSMCResult(
        best_ca_ang=all_ca[best_idx],
        all_ca_ang=all_ca,
        final_energies=final_e,
        ess_history=ess_history,
        num_resamples=num_resamples,
        wall_ms=wall_ms,
        ms_per_step=wall_ms / num_steps,
        final_rotmats=best_rot,
        mean_ess=mean_ess,
    )
