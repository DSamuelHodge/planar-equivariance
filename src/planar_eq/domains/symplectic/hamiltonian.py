"""Sp(2d)-equivariant Hamiltonian phase-space dynamics built on MatrixFreePlanarLinear."""

from __future__ import annotations

import torch
import torch.nn as nn

from planar_eq.core.layers import MatrixFreePlanarLinear
from planar_eq.core.ops import symplectic_form


def symplectic_inner_product(z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
    """Compute canonical symplectic 2-form `omega(z1, z2) = z1^T J z2` for `z1, z2: (..., 2d)`."""
    n = z1.shape[-1]
    J = symplectic_form(n, device=z1.device, dtype=z1.dtype)
    return torch.einsum("...i,ij,...j->...", z1, J, z2)


def sample_random_symplectic(
    n: int,
    squeeze_scale: float = 1.5,
    seed: int = 0,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Construct an exact non-orthogonal symplectic matrix `S in Sp(n)` (`S^T J S = J`).

    Combines an orthogonal symplectic rotation `U in Sp(n) cap O(n)` with a hyperbolic
    canonical squeeze `D = diag(lambda, lambda^{-1})`, so `S` is genuinely non-orthogonal
    (`||S^T S - I|| > 0`) while satisfying `S^T J S = J` to machine precision.
    """
    if n % 2 != 0:
        raise ValueError(f"Sp(n) requires even n, got {n}.")
    m = n // 2
    gen = torch.Generator().manual_seed(seed)
    # Random unitary M = A + i B -> orthogonal symplectic [[A, -B], [B, A]]
    A = torch.randn(m, m, generator=gen, dtype=dtype)
    B = torch.randn(m, m, generator=gen, dtype=dtype)
    U_c, _ = torch.linalg.qr(torch.complex(A, B))
    Ar, Bi = U_c.real, U_c.imag
    R_sp = torch.cat([torch.cat([Ar, -Bi], dim=1), torch.cat([Bi, Ar], dim=1)], dim=0)

    # Non-orthogonal hyperbolic squeeze: q -> lam * q, p -> (1/lam) * p
    lam = torch.linspace(squeeze_scale, squeeze_scale * 1.4, m, dtype=dtype)
    D_sp = torch.diag(torch.cat([lam, 1.0 / lam], dim=0))
    return (R_sp @ D_sp @ R_sp.T).to(device=device, dtype=dtype)


def anharmonic_symplectic_rhs(
    z1: torch.Tensor,
    z2: torch.Tensor,
    alpha: float = 1.5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact Hamilton's equations for `H(z1, z2) = 0.5 * omega^2 + 0.5 * alpha * log(1 + omega^2)`.

    Strictly Sp(2d)-equivariant (`f(S z1, S z2) = S f(z1, z2)` for all `S in Sp(2d)`),
    smoothly nonlinear, globally Lipschitz, and conserves `omega(z1(t), z2(t)) = z1^T J z2`.
    """
    w = symplectic_inner_product(z1, z2).unsqueeze(-1)
    dphi = w + alpha * w / (1.0 + w * w)
    return -dphi * z2, dphi * z1


class SymplecticPlanarFlow(nn.Module):
    """Matrix-free Sp(2d)-equivariant phase-space vector field `(z1, z2) -> (dz1, dz2)`.

    Automatically extracts Sp(2d)-invariant scalars via `MatrixFreePlanarLinear(2 -> 0, group='Sp(n)')`
    (spanning `z1^T J z2` without hand-coding `J`), gates equivariant `1 -> 1` Sp(2d) vector
    channels with an invariant MLP, and guarantees exact canonical transformation equivariance
    even under non-orthogonal hyperbolic squeezes `S in Sp(2d) \\ O(2d)`.
    """

    def __init__(
        self,
        dim_n: int = 4,
        n_invariants: int = 4,
        hidden: int = 32,
        vector_channels: int = 4,
    ) -> None:
        super().__init__()
        if dim_n % 2 != 0:
            raise ValueError(f"SymplecticPlanarFlow requires even dim_n, got {dim_n}.")
        self.dim_n = dim_n
        self.inv_layer = MatrixFreePlanarLinear(
            in_order=2,
            out_order=0,
            in_channels=1,
            out_channels=n_invariants,
            dim_n=dim_n,
            group="Sp(n)",
        )
        self.gate_mlp = nn.Sequential(
            nn.Linear(n_invariants, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 2 * vector_channels),
        )
        self.vec_layer = MatrixFreePlanarLinear(
            in_order=1,
            out_order=1,
            in_channels=2,
            out_channels=vector_channels,
            dim_n=dim_n,
            group="Sp(n)",
        )

    def forward(self, z1: torch.Tensor, z2: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # Order-2 outer product tensor X = z1 ⊗ z2: (B, 1, n, n)
        x2 = torch.einsum("bi,bj->bij", z1, z2).unsqueeze(1)
        inv = self.inv_layer(x2)  # (B, n_invariants)
        inv_scaled = torch.sign(inv) * torch.log1p(inv.abs())
        gates = self.gate_mlp(inv_scaled)
        g1, g2 = gates.chunk(2, dim=-1)  # each (B, vector_channels)

        z_stack = torch.stack([z1, z2], dim=1)  # (B, 2, n)
        vecs = self.vec_layer(z_stack)  # (B, vector_channels, n)
        dz1 = torch.einsum("bc,bci->bi", g1, vecs)
        dz2 = torch.einsum("bc,bci->bi", g2, vecs)
        return dz1, dz2


def rk4_step(
    rhs_fn,
    z1: torch.Tensor,
    z2: torch.Tensor,
    dt: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single 4th-order Runge-Kutta integration step."""
    k1_1, k1_2 = rhs_fn(z1, z2)
    k2_1, k2_2 = rhs_fn(z1 + 0.5 * dt * k1_1, z2 + 0.5 * dt * k1_2)
    k3_1, k3_2 = rhs_fn(z1 + 0.5 * dt * k2_1, z2 + 0.5 * dt * k2_2)
    k4_1, k4_2 = rhs_fn(z1 + dt * k3_1, z2 + dt * k3_2)
    z1_next = z1 + (dt / 6.0) * (k1_1 + 2.0 * k2_1 + 2.0 * k3_1 + k4_1)
    z2_next = z2 + (dt / 6.0) * (k1_2 + 2.0 * k2_2 + 2.0 * k3_2 + k4_2)
    return z1_next, z2_next
