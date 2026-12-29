"""Path B Benchmark: Conservative Interatomic Potentials on Revised MD17 (rMD17).

Compares `PlanarMACEPotential` (2-layer nu=3 Cartesian Brauer-ACE, zero CG tables) against
a matched `MACESphericalPotential` (2-layer nu=3 e3nn spherical ACE) on the official rMD17
Split 01 (1,000 train / 1,000 test, Christensen & von Lilienfeld 2020, DOI: 10.6084/m9.figshare.12672038).

Both models predict total potential energy `E` and exact conservative forces `F = -grad_r E`
via double-backprop autograd with identical C^2-smooth polynomial radial envelopes.

Reports:
  - Energy MAE (meV) & Force MAE (meV/A)
  - Exact O(3) reflection equivariance error on forces: max |F(Q r) - Q F(r)|
  - Exact translational force conservation: max ||sum_i F_i||
  - Training step time (fwd + force bwd, ms), MD inference latency (B=1 E+F, ms/step), peak VRAM (MB)
"""

from __future__ import annotations

import os
import tempfile
import time
import urllib.request
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from planar_eq.domains.molecular import (
    GaussianRadialBasis,
    PlanarMACEPotential,
    compute_pairwise_geometry,
)

KCAL_MOL_TO_EV = 0.0433641039
EV_TO_MEV = 1000.0

RMD17_URLS = {
    "ethanol": "https://ndownloader.figshare.com/files/62265733",
    "aspirin": "https://ndownloader.figshare.com/files/62265757",
}
SPLIT_TRAIN_01_URL = "https://ndownloader.figshare.com/files/62265793"
SPLIT_TEST_01_URL = "https://ndownloader.figshare.com/files/62265781"

CACHE_DIR = Path(os.environ.get("PLANAR_EQ_CACHE", Path(tempfile.gettempdir()) / "planar_eq_data"))


def download_cached(url: str, filename: str) -> Path:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = CACHE_DIR / filename
    if not path.exists():
        print(f"Downloading {filename}...")
        urllib.request.urlretrieve(url, path)
    return path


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


def random_reflection(device: torch.device, seed: int = 91) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    Q, _ = torch.linalg.qr(torch.randn(3, 3, generator=gen))
    if torch.det(Q) > 0:
        Q[:, 0] *= -1
    return Q.to(device)


def load_rmd17_split01(molecule: str):
    """Load official rMD17 Split 01 (1,000 train / 1,000 test) in Angstrom, eV, and eV/A."""
    npz_path = download_cached(RMD17_URLS[molecule], f"rmd17_{molecule}.npz")
    tr_csv = download_cached(SPLIT_TRAIN_01_URL, "rmd17_index_train_01.csv")
    te_csv = download_cached(SPLIT_TEST_01_URL, "rmd17_index_test_01.csv")

    tr_idx = np.loadtxt(tr_csv, dtype=np.int64)
    te_idx = np.loadtxt(te_csv, dtype=np.int64)

    data = np.load(npz_path)
    z_raw = data["nuclear_charges"].astype(np.int64)
    uniq = np.unique(z_raw)
    z_map = {int(z): i for i, z in enumerate(uniq)}
    sp_single = torch.tensor([z_map[int(z)] for z in z_raw], dtype=torch.long)

    coords = data["coords"].astype(np.float32)
    energies = (data["energies"].astype(np.float64) * KCAL_MOL_TO_EV)
    forces = (data["forces"].astype(np.float32) * KCAL_MOL_TO_EV)

    e_mean = float(energies[tr_idx].mean())
    e_tr = torch.from_numpy((energies[tr_idx] - e_mean).astype(np.float32))
    e_te = torch.from_numpy((energies[te_idx] - e_mean).astype(np.float32))

    r_tr = torch.from_numpy(coords[tr_idx])
    r_te = torch.from_numpy(coords[te_idx])
    f_tr = torch.from_numpy(forces[tr_idx])
    f_te = torch.from_numpy(forces[te_idx])

    sp_tr = sp_single.unsqueeze(0).expand(len(tr_idx), -1).clone()
    sp_te = sp_single.unsqueeze(0).expand(len(te_idx), -1).clone()
    return (r_tr, sp_tr, e_tr, f_tr), (r_te, sp_te, e_te, f_te), len(uniq)


def build_mace_spherical_potential():
    """Matched 2-layer nu=3 MACE-style spherical potential using e3nn (eager mode for double-backprop)."""
    try:
        from e3nn import o3, set_optimization_defaults  # type: ignore

        # Critical for double-backprop forces: e3nn's TorchScript JIT stalls/hangs on create_graph=True
        set_optimization_defaults(jit_script_fx=False)
    except ImportError:
        return None

    class SphericalMACEBlock(nn.Module):
        def __init__(self, emb_dim: int, num_rbf: int, mul: int, hidden: int, has_prev: bool = False):
            super().__init__()
            self.mul = mul
            self.has_prev = has_prev
            self.sh_irreps = o3.Irreps("1x0e + 1x1o + 1x2e")
            self.a_irreps = o3.Irreps(f"{mul}x0e + {mul}x1o + {mul}x2e")
            self.s_irreps = o3.Irreps(f"{2 * mul}x0e")
            self.edge_mlp = nn.Sequential(
                nn.Linear(num_rbf + 2 * emb_dim, hidden),
                nn.SiLU(),
                nn.Linear(hidden, 3 * mul),
            )
            self.tp_nu2 = o3.FullyConnectedTensorProduct(self.a_irreps, self.a_irreps, self.a_irreps)
            self.tp_nu3_s = o3.FullyConnectedTensorProduct(self.a_irreps, self.a_irreps, self.s_irreps)
            self.lin_out = o3.Linear(self.a_irreps, self.a_irreps)
            self.node_mlp = nn.Sequential(
                nn.Linear(emb_dim + 3 * mul, hidden),
                nn.SiLU(),
                nn.Linear(hidden, emb_dim),
            )

        def forward(self, h, feat_prev, rbf, cutoff, sh):
            B, N, K, _ = rbf.shape
            hi = h.unsqueeze(2).expand(B, N, K, -1)
            hj = h.unsqueeze(1).expand(B, N, K, -1)
            w = self.edge_mlp(torch.cat([rbf, hi, hj], dim=-1)) * cutoff.unsqueeze(-1)
            w0, w1, w2 = w.chunk(3, dim=-1)
            a0 = (w0 * sh[..., 0:1]).sum(dim=2)
            a1 = torch.einsum("nakc,nakm->nacm", w1, sh[..., 1:4]).reshape(B, N, -1)
            a2 = torch.einsum("nakc,nakm->nacm", w2, sh[..., 4:9]).reshape(B, N, -1)
            A = torch.cat([a0, a1, a2], dim=-1).reshape(B * N, -1) * (1.0 / 2.5)
            if self.has_prev and feat_prev is not None:
                A = A + feat_prev.reshape(B * N, -1)

            B2 = self.tp_nu2(A, A)
            B3_s = torch.asinh(self.tp_nu3_s(A, B2)).reshape(B, N, -1)
            B2_s = torch.asinh(B2[:, : self.mul]).reshape(B, N, -1)
            b_cat = torch.cat([B2_s, B3_s], dim=-1)
            h_new = h + self.node_mlp(torch.cat([h, b_cat], dim=-1))
            feat_new = self.lin_out(A + B2).reshape(B, N, -1)
            return h_new, feat_new, b_cat

    class MACESphericalPotential(nn.Module):
        def __init__(self, num_species: int, emb_dim=24, num_rbf=20, r_max=5.0, mul=4, hidden=48):
            super().__init__()
            self.rbf = GaussianRadialBasis(num_rbf=num_rbf, r_max=r_max, smooth_envelope=True)
            self.species_emb = nn.Embedding(num_species, emb_dim)
            self.species_e0 = nn.Embedding(num_species, 1)
            self.sh_irreps = o3.Irreps("1x0e + 1x1o + 1x2e")
            self.ace1 = SphericalMACEBlock(emb_dim, num_rbf, mul, hidden, has_prev=False)
            self.ace2 = SphericalMACEBlock(emb_dim, num_rbf, mul, hidden, has_prev=True)
            self.readout_1 = nn.Linear(emb_dim + 3 * mul, 1)
            self.readout_2 = nn.Sequential(
                nn.Linear(emb_dim + 3 * mul, hidden),
                nn.SiLU(),
                nn.Linear(hidden, 1),
            )

        def energy(self, pos: torch.Tensor, species: torch.Tensor) -> torch.Tensor:
            B, N, _ = pos.shape
            _, dist, unit = compute_pairwise_geometry(pos)
            rbf, cutoff = self.rbf(dist)
            sh = o3.spherical_harmonics(
                self.sh_irreps, unit.reshape(-1, 3), normalize=False, normalization="component"
            ).reshape(B, N, N, -1)
            h = self.species_emb(species)
            h1, feat1, b1 = self.ace1(h, None, rbf, cutoff, sh)
            h2, _, b2 = self.ace2(h1, feat1, rbf, cutoff, sh)
            e_atom = (
                self.species_e0(species)
                + self.readout_1(torch.cat([h1, b1], dim=-1))
                + self.readout_2(torch.cat([h2, b2], dim=-1))
            ).squeeze(-1)
            return e_atom.sum(dim=1)

        def forward(self, pos: torch.Tensor, species: torch.Tensor, create_graph: bool | None = None):
            if create_graph is None:
                create_graph = self.training
            pos_req = pos if pos.requires_grad else pos.detach().requires_grad_(True)
            e = self.energy(pos_req, species)
            (grad_pos,) = torch.autograd.grad(
                e.sum(), pos_req, create_graph=create_graph, retain_graph=create_graph
            )
            return e, -grad_pos

    return MACESphericalPotential


def run_molecule_benchmark(
    molecule: str,
    device: torch.device,
    xm: object | None,
    MACESpherical,
    epochs: int = 80,
) -> None:
    print(f"=== rMD17 Conservative Force Field: {molecule.capitalize()} (Split 01, 1000 train / 1000 test) ===")
    (r_tr, sp_tr, e_tr, f_tr), (r_te, sp_te, e_te, f_te), num_sp = load_rmd17_split01(molecule)
    print(f"Atoms: {r_tr.shape[1]} | Species: {num_sp} | Epochs: {epochs}\n")

    tr_loader = DataLoader(TensorDataset(r_tr, sp_tr, e_tr, f_tr), batch_size=32, shuffle=True)
    te_loader = DataLoader(TensorDataset(r_te, sp_te, e_te, f_te), batch_size=64, shuffle=False)
    Q = random_reflection(device)

    models = [
        (
            "planar-equivariance PlanarMACEPotential (nu=3)",
            PlanarMACEPotential(num_species=num_sp, emb_dim=24, num_rbf=20, r_max=5.0, tensor_channels=6, hidden=48),
        )
    ]
    if MACESpherical is not None:
        models.append(
            (
                "MACE-style Spherical Potential (nu=3, e3nn)",
                MACESpherical(num_species=num_sp, emb_dim=24, num_rbf=20, r_max=5.0, mul=4, hidden=48),
            )
        )

    w_e, w_f = 1.0, 100.0
    for name, model in models:
        print(f"Training {name}...", flush=True)
        t_start = time.perf_counter()
        model = model.to(device)
        opt = torch.optim.Adam(model.parameters(), lr=3e-3, amsgrad=True)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        n_params = sum(p.numel() for p in model.parameters())

        for ep in range(1, epochs + 1):
            model.train()
            for rb, sb, eb, fb in tr_loader:
                rb, sb, eb, fb = rb.to(device), sb.to(device), eb.to(device), fb.to(device)
                opt.zero_grad()
                ep_pred, fp_pred = model(rb, sb, create_graph=True)
                loss = w_e * ((ep_pred - eb) ** 2).mean() + w_f * ((fp_pred - fb) ** 2).mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
                opt.step()
                if xm is not None:
                    xm.mark_step()  # type: ignore[attr-defined]
            sched.step()
            if ep == 1 or ep % 10 == 0 or ep == epochs:
                print(f"  epoch {ep:>2}/{epochs} ({time.perf_counter() - t_start:.1f}s)", flush=True)

        # Timing 1: Training step (B=16, double-backprop E + F)
        model.train()
        rb, sb, eb, fb = r_te[:16].to(device), sp_te[:16].to(device), e_te[:16].to(device), f_te[:16].to(device)
        for _ in range(3):
            opt.zero_grad()
            ep, fp = model(rb, sb, create_graph=True)
            (w_e * ((ep - eb) ** 2).mean() + w_f * ((fp - fb) ** 2).mean()).backward()
        sync_device(device, xm)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        t0 = time.perf_counter()
        for _ in range(10):
            opt.zero_grad()
            ep, fp = model(rb, sb, create_graph=True)
            (w_e * ((ep - eb) ** 2).mean() + w_f * ((fp - fb) ** 2).mean()).backward()
            sync_device(device, xm)
        train_ms = (time.perf_counter() - t0) * 1000.0 / 10.0
        peak_mb = torch.cuda.max_memory_allocated(device) / (1024**2) if device.type == "cuda" else 0.0

        # Timing 2: MD Inference step (B=1 single molecule, E + F)
        model.eval()
        r1, s1 = r_te[:1].to(device), sp_te[:1].to(device)
        for _ in range(5):
            model(r1, s1, create_graph=False)
        sync_device(device, xm)
        t0 = time.perf_counter()
        for _ in range(30):
            model(r1, s1, create_graph=False)
            sync_device(device, xm)
        md_ms = (time.perf_counter() - t0) * 1000.0 / 30.0

        # Evaluation on full 1,000 test set
        e_errs, f_errs = [], []
        for rb, sb, eb, fb in te_loader:
            rb, sb, eb, fb = rb.to(device), sb.to(device), eb.to(device), fb.to(device)
            ep, fp = model(rb, sb, create_graph=False)
            e_errs.append((ep.detach() - eb).abs())
            f_errs.append((fp.detach() - fb).abs())
        e_mae_mev = torch.cat(e_errs).mean().item() * EV_TO_MEV
        f_mae_mev = torch.cat(f_errs).mean().item() * EV_TO_MEV

        # Exact O(3) reflection equivariance & translational conservation check
        r_chk, s_chk = r_te[:16].to(device), sp_te[:16].to(device)
        e0, f0 = model(r_chk, s_chk, create_graph=False)
        r_rot = torch.einsum("ij,bnj->bni", Q, r_chk)
        e_r, f_r = model(r_rot, s_chk, create_graph=False)
        o3_f_err = (f_r - torch.einsum("ij,bnj->bni", Q, f0)).abs().max().item() * EV_TO_MEV
        o3_e_err = (e_r - e0).abs().max().item() * EV_TO_MEV
        net_force = f0.sum(dim=1).abs().max().item() * EV_TO_MEV

        print(
            f"[{name}] ({n_params:>5} params | train={train_ms:>6.2f} ms | MD B=1={md_ms:>5.2f} ms | peak={peak_mb:>5.1f} MB)\n"
            f"  Energy MAE = {e_mae_mev:>6.2f} meV | Force MAE = {f_mae_mev:>6.2f} meV/A\n"
            f"  O(3) Force err = {o3_f_err:.2e} meV/A | O(3) Energy err = {o3_e_err:.2e} meV | Net Force = {net_force:.2e} meV/A\n"
        )


def main() -> None:
    torch.manual_seed(42)
    device, xm = get_device()
    backend = "TPU (XLA)" if xm is not None else str(device)
    print(f"Device: {backend} | PyTorch: {torch.__version__}\n")

    MACESpherical = build_mace_spherical_potential()
    if MACESpherical is None:
        print("Note: e3nn not installed; running PlanarMACEPotential only.\n")

    epochs = int(os.environ.get("RMD17_EPOCHS", "50"))
    mols = [m.strip() for m in os.environ.get("RMD17_MOLECULES", "ethanol").split(",") if m.strip()]
    for mol in mols:
        run_molecule_benchmark(mol, device, xm, MACESpherical, epochs=epochs)


if __name__ == "__main__":
    main()
