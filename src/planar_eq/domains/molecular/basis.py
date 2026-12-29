"""Radial basis functions for Cartesian molecular and crystal models."""

from __future__ import annotations

import math
from typing import Tuple

import torch
import torch.nn as nn


class GaussianRadialBasis(nn.Module):
    """Vectorized Gaussian radial basis with smooth cosine or C^2 quintic polynomial cutoff."""

    def __init__(
        self,
        num_rbf: int = 20,
        r_min: float = 0.2,
        r_max: float = 5.0,
        smooth_envelope: bool = False,
    ) -> None:
        super().__init__()
        self.num_rbf = num_rbf
        self.r_max = r_max
        self.inv_r_max = 1.0 / r_max
        self.smooth_envelope = smooth_envelope
        # Quadratic spacing puts finer resolution at short range where 1/r^2, 1/r^3 vary fastest
        u = torch.linspace(0.0, 1.0, num_rbf)
        centers = r_min + (r_max - r_min) * (u * u)
        widths = torch.diff(centers, prepend=centers[:1] - (centers[1] - centers[0])).clamp(min=0.12)
        self.register_buffer("centers", centers)
        self.register_buffer("gamma", 0.5 / (widths * widths))

    def forward(self, dist: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return `(rbf, cutoff)` for pairwise distances `dist: (*shape)`."""
        x = (dist * self.inv_r_max).clamp(max=1.0)
        if self.smooth_envelope:
            # C^2-smooth polynomial envelope: f(1)=f'(1)=f''(1)=0 for exact double-backprop forces
            x3 = x * x * x
            cutoff = 1.0 - 10.0 * x3 + 15.0 * x3 * x - 6.0 * x3 * x * x
        else:
            cutoff = 0.5 * (torch.cos(math.pi * x) + 1.0)
        cutoff = cutoff * ((dist < self.r_max) & (dist > 1e-4)).to(dist.dtype)
        diff = dist.unsqueeze(-1) - self.centers
        rbf = torch.exp(-self.gamma * diff * diff) * cutoff.unsqueeze(-1)
        return rbf, cutoff


class BesselRadialBasis(nn.Module):
    """Orthogonal 3D Radial Bessel basis (DimeNet/MACE) with C^2 quintic polynomial cutoff.

    Computes `sqrt(2 / r_max) * sin(f_n * r) / r * f_env(r)` with frequencies initialized to
    `f_n = n * pi / r_max` (trainable by default), providing orthogonal radial conditioning
    and smooth second derivatives for conservative forces and crystal elasticity.
    """

    def __init__(
        self,
        num_rbf: int = 20,
        r_max: float = 5.0,
        trainable: bool = True,
    ) -> None:
        super().__init__()
        self.num_rbf = num_rbf
        self.r_max = r_max
        self.inv_r_max = 1.0 / r_max
        self.norm = math.sqrt(2.0 / r_max)
        freqs = torch.arange(1, num_rbf + 1, dtype=torch.float32) * (math.pi / r_max)
        if trainable:
            self.freqs = nn.Parameter(freqs)
        else:
            self.register_buffer("freqs", freqs)

    def forward(self, dist: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return `(rbf, cutoff)` for pairwise distances `dist: (*shape)`."""
        x = (dist * self.inv_r_max).clamp(max=1.0)
        x3 = x * x * x
        cutoff = (1.0 - 10.0 * x3 + 15.0 * x3 * x - 6.0 * x3 * x * x) * (
            (dist < self.r_max) & (dist > 1e-4)
        ).to(dist.dtype)
        d_safe = dist.clamp(min=1e-4).unsqueeze(-1)
        rbf = (self.norm * torch.sin(d_safe * self.freqs.to(dist.dtype)) / d_safe) * cutoff.unsqueeze(-1)
        return rbf, cutoff


def _build_radial_basis(
    radial_basis: str,
    num_rbf: int,
    r_max: float,
    smooth_envelope: bool = False,
) -> nn.Module:
    if radial_basis == "bessel":
        return BesselRadialBasis(num_rbf=num_rbf, r_max=r_max, trainable=True)
    if radial_basis == "gaussian":
        return GaussianRadialBasis(num_rbf=num_rbf, r_max=r_max, smooth_envelope=smooth_envelope)
    raise ValueError(f"radial_basis must be 'gaussian' or 'bessel', got {radial_basis!r}.")
