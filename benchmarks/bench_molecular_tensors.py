"""Head-to-head Chemistry & Materials Tensor Benchmarks: planar-equivariance vs. e3nn.

Experiment 1 — Molecular Polarizability (alpha_ij, rank-2) & Hyperpolarizability (beta_ijk, rank-3):
  Multi-species 3D molecular point clouds with many-body dipole-induced-dipole targets.
  Compares `CartesianPolarizabilityNet` vs. parameter-matched `e3nn` spherical baseline
  on BOTH test accuracy (MSE, R^2, O(3) reflection error) AND wall-clock step time & VRAM.

Experiment 2 — Materials Stress (sigma_ij, rank-2) & 4th-Order Elasticity Tensor (C_ijkl, rank-4):
  Local 3D crystal environments with Cauchy-Born nonlinear bond-network stiffness targets.
  Compares 2-layer `CartesianElasticityMPNN` vs. parameter-matched `e3nn` spherical MPNN.

Supports CPU, CUDA GPU, and Google Cloud TPU (via torch_xla when available).
"""

from __future__ import annotations

import math
import os
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from planar_eq.domains.molecular import (
    CartesianElasticityMPNN,
    CartesianPolarizabilityNet,
    GaussianRadialBasis,
    compute_pairwise_geometry,
)


def get_device() -> tuple[torch.device, object | None]:
    if os.environ.get("USE_TPU", "0") == "1" or "COLAB_TPU_ADDR" in os.environ:
        try:
            import torch_xla.core.xla_model as xm  # type: ignore

            return xm.xla_device(), xm
        except ImportError:
            pass
    if torch.cuda.is_available():
        return torch.device("cuda"), None
    return torch.device("cpu"), None


def sync_device(device: torch.device, xm: object | None) -> None:
    if xm is not None:
        xm.mark_step()  # type: ignore[attr-defined]
    elif device.type == "cuda":
        torch.cuda.synchronize()


def random_reflection(device: torch.device, seed: int = 77) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    Q, _ = torch.linalg.qr(torch.randn(3, 3, generator=gen))
    if torch.det(Q) > 0:
        Q[:, 0] *= -1
    return Q.to(device)


def r2_score(pred: torch.Tensor, target: torch.Tensor) -> float:
    ss_res = ((target - pred) ** 2).sum()
    ss_tot = ((target - target.mean(dim=0, keepdim=True)) ** 2).sum()
    return (1.0 - ss_res / (ss_tot + 1e-12)).item()


# ---------------------------------------------------------------------------
# Physically grounded many-body synthetic generators (exact O(3) equivariant)
# ---------------------------------------------------------------------------


def generate_molecular_dataset(
    num_samples: int,
    num_atoms: int = 9,
    num_species: int = 5,
    r_max: float = 5.0,
    seed: int = 0,
):
    """Generate 3D multi-species clouds with many-body polarizability & hyperpolarizability."""
    gen = torch.Generator().manual_seed(seed)
    pos = torch.randn(num_samples, num_atoms, 3, generator=gen) * 1.4
    species = torch.randint(0, num_species, (num_samples, num_atoms), generator=gen)

    # Species-dependent atomic polarizabilities and hyperpolarizability couplings
    sp_alpha = torch.tensor([0.8, 1.4, 1.1, 1.7, 0.6])[species]  # (B, N)
    sp_beta = torch.tensor([0.3, -0.5, 0.4, 0.7, -0.2])[species]

    _, dist, unit = compute_pairwise_geometry(pos)
    cut = 0.5 * (torch.cos(math.pi * (dist / r_max).clamp(max=1.0)) + 1.0)
    cut = cut * (dist < r_max).float() * (dist > 0.25).float()
    decay2 = cut / (dist.clamp(min=0.5) ** 2)
    decay3 = cut / (dist.clamp(min=0.5) ** 3)

    # 2-body Applequist/Thole-like dipole-dipole interaction + 3-body local correlation
    pair_a = sp_alpha.unsqueeze(2) * sp_alpha.unsqueeze(1) * decay3  # (B, N, N)
    I3 = torch.eye(3).view(1, 3, 3)

    # Local rank-2 environment M_a = sum_b pair_a * u_ab u_ab^T
    M2 = torch.einsum("nab,nabi,nabj->naij", pair_a, unit, unit)  # (B, N, 3, 3)
    M2_sq = torch.einsum("naik,nakj->naij", M2, M2)  # 3-body correlation!
    alpha = (
        sp_alpha.sum(dim=1)[:, None, None] * I3
        + 0.4 * M2.sum(dim=1)
        + 0.15 * M2_sq.sum(dim=1)
    )
    alpha = 0.5 * (alpha + alpha.transpose(-2, -1))

    # Many-body hyperpolarizability beta_ijk (totally symmetric rank-3, parity-odd)
    pair_b = (sp_beta.unsqueeze(2) * sp_alpha.unsqueeze(1)) * decay2
    v1 = torch.einsum("nab,nabi->nai", pair_b, unit)  # (B, N, 3)
    b_2body = torch.einsum("nab,nabi,nabj,nabk->nijk", pair_b, unit, unit, unit)
    b_3body = torch.einsum("nai,najk->nijk", v1, M2)
    beta = 0.5 * b_2body + 0.25 * b_3body
    beta = (
        beta
        + beta.permute(0, 1, 3, 2)
        + beta.permute(0, 2, 1, 3)
        + beta.permute(0, 2, 3, 1)
        + beta.permute(0, 3, 1, 2)
        + beta.permute(0, 3, 2, 1)
    ) / 6.0
    return pos, species, alpha, beta


def generate_materials_dataset(
    num_samples: int,
    num_atoms: int = 10,
    num_species: int = 4,
    r_max: float = 5.0,
    seed: int = 10,
):
    """Generate perturbed 3D crystal environments with Cauchy-Born stress & 4th-order stiffness."""
    gen = torch.Generator().manual_seed(seed)
    # Perturbed local cubic/FCC-like cluster with random anisotropic strain
    base = torch.randn(num_samples, num_atoms, 3, generator=gen) * 1.5
    strain = torch.eye(3).unsqueeze(0) + 0.15 * torch.randn(num_samples, 3, 3, generator=gen)
    pos = torch.einsum("nij,naj->nai", strain, base)
    species = torch.randint(0, num_species, (num_samples, num_atoms), generator=gen)

    sp_k = torch.tensor([1.0, 1.5, 0.8, 1.3])[species]
    _, dist, unit = compute_pairwise_geometry(pos)
    cut = 0.5 * (torch.cos(math.pi * (dist / r_max).clamp(max=1.0)) + 1.0)
    cut = cut * (dist < r_max).float() * (dist > 0.3).float()
    k_bond = sp_k.unsqueeze(2) * sp_k.unsqueeze(1) * cut * torch.exp(-0.5 * dist)

    # Local bond tensor B_a = sum_b k_ab u_ab u_ab^T
    B2 = torch.einsum("nab,nabi,nabj->naij", k_bond, unit, unit)
    B2_sq = torch.einsum("naik,nakj->naij", B2, B2)
    stress = (0.6 * B2 + 0.2 * B2_sq).mean(dim=1)
    stress = 0.5 * (stress + stress.transpose(-2, -1))

    # 4th-order Cauchy-Born + many-body anisotropic stiffness C_ijkl
    C_pair = torch.einsum("nab,nabi,nabj,nabk,nabl->nijkl", k_bond, unit, unit, unit, unit) / num_atoms
    C_mb = torch.einsum("naij,nakl->nijkl", B2, B2) / num_atoms
    stiff = 0.7 * C_pair + 0.25 * C_mb
    stiff = 0.5 * (stiff + stiff.permute(0, 2, 1, 3, 4))
    stiff = 0.5 * (stiff + stiff.permute(0, 1, 2, 4, 3))
    stiff = 0.5 * (stiff + stiff.permute(0, 3, 4, 1, 2))
    return pos, species, stress, stiff


# ---------------------------------------------------------------------------
# Optional parameter-matched e3nn spherical baselines
# ---------------------------------------------------------------------------


def build_e3nn_baselines():
    try:
        from e3nn import io as e3io  # type: ignore
        from e3nn import o3  # type: ignore
    except ImportError:
        return None, None

    class E3NNPolarizabilityNet(nn.Module):
        """Parameter-matched e3nn spherical baseline for alpha_ij & beta_ijk."""

        def __init__(self, num_species=5, emb_dim=16, num_rbf=20, r_max=5.0, mul=4, hidden=32):
            super().__init__()
            self.mul = mul
            self.rbf = GaussianRadialBasis(num_rbf=num_rbf, r_max=r_max)
            self.species_emb = nn.Embedding(num_species, emb_dim)
            self.sh_irreps = o3.Irreps("1x0e + 1x1o + 1x2e + 1x3o")
            self.node_irreps = o3.Irreps(f"{mul}x0e + {mul}x1o + {mul}x2e + {mul}x3o")

            self.edge_mlp = nn.Sequential(
                nn.Linear(num_rbf + 2 * emb_dim, hidden),
                nn.SiLU(),
                nn.Linear(hidden, 4 * mul),
            )
            self.tp = o3.FullyConnectedTensorProduct(
                self.node_irreps, self.node_irreps, self.node_irreps
            )
            self.ct_alpha = e3io.CartesianTensor("ij=ji")
            self.ct_beta = e3io.CartesianTensor("ijk=ikj=jik")
            self.head_alpha = o3.Linear(self.node_irreps, self.ct_alpha)
            self.head_beta = o3.Linear(self.node_irreps, self.ct_beta)

        def forward(self, pos: torch.Tensor, species: torch.Tensor):
            B, N, _ = pos.shape
            _, dist, unit = compute_pairwise_geometry(pos)
            rbf, cutoff = self.rbf(dist)
            z = self.species_emb(species)
            zi = z.unsqueeze(2).expand(B, N, N, -1)
            zj = z.unsqueeze(1).expand(B, N, N, -1)
            w = self.edge_mlp(torch.cat([rbf, zi, zj], dim=-1)) * cutoff.unsqueeze(-1)  # (B, N, N, 4*mul)

            sh = o3.spherical_harmonics(
                self.sh_irreps, unit.reshape(-1, 3), normalize=False, normalization="component"
            ).reshape(B, N, N, -1)
            # Multiply each l-block of sh by its mul radial weights
            w0, w1, w2, w3 = w.chunk(4, dim=-1)
            f0 = (w0 * sh[..., 0:1]).sum(dim=2)
            f1 = torch.einsum("nabc,nabm->nacm", w1, sh[..., 1:4]).reshape(B, N, -1)
            f2 = torch.einsum("nabc,nabm->nacm", w2, sh[..., 4:9]).reshape(B, N, -1)
            f3 = torch.einsum("nabc,nabm->nacm", w3, sh[..., 9:16]).reshape(B, N, -1)
            feat = torch.cat([f0, f1, f2, f3], dim=-1).reshape(B * N, -1)

            # Many-body spherical tensor product correlation
            feat = feat + self.tp(feat, feat)
            alpha_ir = self.head_alpha(feat).reshape(B, N, -1).sum(dim=1)
            beta_ir = self.head_beta(feat).reshape(B, N, -1).sum(dim=1)
            return self.ct_alpha.to_cartesian(alpha_ir), self.ct_beta.to_cartesian(beta_ir)

    class E3NNElasticityMPNN(nn.Module):
        """Parameter-matched 2-layer e3nn spherical MPNN for stress & 4th-order stiffness."""

        def __init__(self, num_species=4, emb_dim=16, num_rbf=20, r_max=5.0, mul=4, hidden=32):
            super().__init__()
            self.mul = mul
            self.rbf = GaussianRadialBasis(num_rbf=num_rbf, r_max=r_max)
            self.species_emb = nn.Embedding(num_species, emb_dim)
            self.sh_irreps = o3.Irreps("1x0e + 1x2e")
            self.node_irreps = o3.Irreps(f"{mul}x0e + {mul}x2e")
            self.out_irreps = o3.Irreps(f"{mul}x0e + {mul}x2e + {mul}x4e")

            self.mp1_edge = nn.Sequential(
                nn.Linear(num_rbf + 2 * emb_dim, hidden),
                nn.SiLU(),
                nn.Linear(hidden, 2 * mul),
            )
            self.mp1_lin = o3.Linear(self.node_irreps, self.node_irreps)

            self.mp2_edge = nn.Sequential(
                nn.Linear(num_rbf + 2 * emb_dim + mul, hidden),
                nn.SiLU(),
                nn.Linear(hidden, 2 * mul),
            )
            self.mp2_lin = o3.Linear(self.node_irreps, self.node_irreps)
            self.tp_readout = o3.FullyConnectedTensorProduct(
                self.node_irreps, self.node_irreps, self.out_irreps
            )
            self.ct_stress = e3io.CartesianTensor("ij=ji")
            self.ct_stiff = e3io.CartesianTensor("ijkl=jikl=ijlk=klij")
            self.head_stress = o3.Linear(self.out_irreps, self.ct_stress)
            self.head_stiff = o3.Linear(self.out_irreps, self.ct_stiff)

        def forward(self, pos: torch.Tensor, species: torch.Tensor):
            B, N, _ = pos.shape
            _, dist, unit = compute_pairwise_geometry(pos)
            rbf, cutoff = self.rbf(dist)
            h = self.species_emb(species)
            hi = h.unsqueeze(2).expand(B, N, N, -1)
            hj = h.unsqueeze(1).expand(B, N, N, -1)

            sh = o3.spherical_harmonics(
                self.sh_irreps, unit.reshape(-1, 3), normalize=False, normalization="component"
            ).reshape(B, N, N, -1)  # (B, N, N, 6)

            w1 = self.mp1_edge(torch.cat([rbf, hi, hj], dim=-1)) * cutoff.unsqueeze(-1)
            w1_0, w1_2 = w1.chunk(2, dim=-1)
            f0 = (w1_0 * sh[..., 0:1]).sum(dim=2)
            f2 = torch.einsum("nabc,nabm->nacm", w1_2, sh[..., 1:6]).reshape(B, N, -1)
            feat = self.mp1_lin(torch.cat([f0, f2], dim=-1).reshape(B * N, -1)).reshape(B, N, -1)

            # Layer 2 message passing
            inv_j = feat[..., : self.mul].unsqueeze(1).expand(B, N, N, -1)
            w2 = self.mp2_edge(torch.cat([rbf, hi, hj, inv_j], dim=-1)) * cutoff.unsqueeze(-1)
            w2_0, w2_2 = w2.chunk(2, dim=-1)
            df0 = (w2_0 * sh[..., 0:1]).sum(dim=2)
            df2 = torch.einsum("nabc,nabm->nacm", w2_2, sh[..., 1:6]).reshape(B, N, -1)
            feat = feat + self.mp2_lin(torch.cat([df0, df2], dim=-1).reshape(B * N, -1)).reshape(B, N, -1)

            feat_f = feat.reshape(B * N, -1)
            mb = self.tp_readout(feat_f, feat_f)
            s_ir = self.head_stress(mb).reshape(B, N, -1).mean(dim=1)
            c_ir = self.head_stiff(mb).reshape(B, N, -1).mean(dim=1)
            return self.ct_stress.to_cartesian(s_ir), self.ct_stiff.to_cartesian(c_ir)

    return E3NNPolarizabilityNet, E3NNElasticityMPNN


def train_and_evaluate(
    name: str,
    model: nn.Module,
    tr_loader: DataLoader,
    pos_te: torch.Tensor,
    sp_te: torch.Tensor,
    y1_te: torch.Tensor,
    y2_te: torch.Tensor,
    Q: torch.Tensor,
    y2_order: int,
    epochs: int,
    lr: float,
    device: torch.device,
    xm: object | None,
) -> None:
    model = model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    n_params = sum(p.numel() for p in model.parameters())

    # Train
    for _ in range(epochs):
        model.train()
        for p_b, s_b, t1_b, t2_b in tr_loader:
            p_b, s_b = p_b.to(device), s_b.to(device)
            t1_b, t2_b = t1_b.to(device), t2_b.to(device)
            opt.zero_grad()
            o1, o2 = model(p_b, s_b)
            loss = ((o1 - t1_b) ** 2).mean() + ((o2 - t2_b) ** 2).mean()
            loss.backward()
            opt.step()
            if xm is not None:
                xm.mark_step()  # type: ignore[attr-defined]

    # Timing fwd+bwd on a batch of 64
    model.train()
    p_bm, s_bm = pos_te[:64], sp_te[:64]
    for _ in range(3):
        opt.zero_grad()
        o1, o2 = model(p_bm, s_bm)
        (o1.pow(2).mean() + o2.pow(2).mean()).backward()
    sync_device(device, xm)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    iters = 10
    t0 = time.perf_counter()
    for _ in range(iters):
        opt.zero_grad()
        o1, o2 = model(p_bm, s_bm)
        (o1.pow(2).mean() + o2.pow(2).mean()).backward()
        sync_device(device, xm)
    step_ms = (time.perf_counter() - t0) * 1000.0 / iters
    peak_mb = torch.cuda.max_memory_allocated(device) / (1024**2) if device.type == "cuda" else 0.0

    # Test accuracy + O(3) reflection equivariance
    model.eval()
    with torch.no_grad():
        p1, p2 = model(pos_te, sp_te)
        r2_1 = r2_score(p1, y1_te)
        r2_2 = r2_score(p2, y2_te)
        mse_1 = ((p1 - y1_te) ** 2).mean().item()
        mse_2 = ((p2 - y2_te) ** 2).mean().item()

        pos_rot = torch.einsum("ij,bnj->bni", Q, pos_te)
        p1_r, p2_r = model(pos_rot, sp_te)
        err1 = (p1_r - torch.einsum("ia,jb,nab->nij", Q, Q, p1)).abs().max().item()
        if y2_order == 3:
            err2 = (p2_r - torch.einsum("ia,jb,kc,nabc->nijk", Q, Q, Q, p2)).abs().max().item()
        else:
            err2 = (
                p2_r - torch.einsum("ia,jb,kc,ld,nabcd->nijkl", Q, Q, Q, Q, p2)
            ).abs().max().item()

    lbl1, lbl2 = ("alpha", "beta") if y2_order == 3 else ("stress", "C_ijkl")
    print(
        f"[{name}] ({n_params:>5} params | fwd+bwd={step_ms:>6.2f} ms | peak={peak_mb:>5.1f} MB)\n"
        f"  {lbl1:<6}: MSE = {mse_1:.3e} | R^2 = {r2_1:.4f} | O(3) err = {err1:.2e}\n"
        f"  {lbl2:<6}: MSE = {mse_2:.3e} | R^2 = {r2_2:.4f} | O(3) err = {err2:.2e}\n"
    )


def main() -> None:
    torch.manual_seed(42)
    device, xm = get_device()
    backend = "TPU (XLA)" if xm is not None else str(device)
    print(f"Device: {backend} | PyTorch: {torch.__version__}\n")

    Q = random_reflection(device)
    E3NNPol, E3NNElast = build_e3nn_baselines()

    # ---------------- Experiment 1: Molecular Polarizability & Hyperpolarizability ----------------
    print("=== Experiment 1: Molecular Polarizability (alpha_ij) & Hyperpolarizability (beta_ijk) ===")
    p_tr, s_tr, a_tr, b_tr = generate_molecular_dataset(1024, num_atoms=9, seed=1)
    p_te, s_te, a_te, b_te = generate_molecular_dataset(256, num_atoms=9, seed=2)
    loader1 = DataLoader(TensorDataset(p_tr, s_tr, a_tr, b_tr), batch_size=64, shuffle=True)
    p_te, s_te, a_te, b_te = p_te.to(device), s_te.to(device), a_te.to(device), b_te.to(device)

    train_and_evaluate(
        "planar-equivariance CartesianPolarizabilityNet",
        CartesianPolarizabilityNet(num_species=5, tensor_channels=3, hidden=32),
        loader1, p_te, s_te, a_te, b_te, Q, y2_order=3, epochs=30, lr=5e-3, device=device, xm=xm,
    )
    if E3NNPol is not None:
        train_and_evaluate(
            "e3nn Spherical PolarizabilityNet (matched)",
            E3NNPol(num_species=5, mul=4, hidden=32),
            loader1, p_te, s_te, a_te, b_te, Q, y2_order=3, epochs=30, lr=5e-3, device=device, xm=xm,
        )
    else:
        print("  [e3nn] not installed (install with `pip install e3nn` in Colab for head-to-head).\n")

    # ---------------- Experiment 2: Materials Stress & 4th-Order Elasticity Tensor ----------------
    print("=== Experiment 2: Materials Stress (sigma_ij) & 4th-Order Elasticity (C_ijkl) MPNN ===")
    mp_tr, ms_tr, st_tr, c_tr = generate_materials_dataset(1024, num_atoms=10, seed=3)
    mp_te, ms_te, st_te, c_te = generate_materials_dataset(256, num_atoms=10, seed=4)
    loader2 = DataLoader(TensorDataset(mp_tr, ms_tr, st_tr, c_tr), batch_size=64, shuffle=True)
    mp_te, ms_te, st_te, c_te = mp_te.to(device), ms_te.to(device), st_te.to(device), c_te.to(device)

    train_and_evaluate(
        "planar-equivariance CartesianElasticityMPNN",
        CartesianElasticityMPNN(num_species=4, tensor_channels=3, hidden=32),
        loader2, mp_te, ms_te, st_te, c_te, Q, y2_order=4, epochs=30, lr=5e-3, device=device, xm=xm,
    )
    if E3NNElast is not None:
        train_and_evaluate(
            "e3nn Spherical ElasticityMPNN (matched)",
            E3NNElast(num_species=4, mul=4, hidden=32),
            loader2, mp_te, ms_te, st_te, c_te, Q, y2_order=4, epochs=30, lr=5e-3, device=device, xm=xm,
        )
    else:
        print("  [e3nn] not installed (install with `pip install e3nn` in Colab for head-to-head).\n")


if __name__ == "__main__":
    main()
