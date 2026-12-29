"""Real-data head-to-head benchmarks: planar-equivariance vs. e3nn on public chemistry & materials datasets.

Dataset 1 — QM7b LR-CCSD Polarizability (Wilkins et al., PNAS 2019; Materials Cloud rmp9p-1k216):
  7,211 real organic molecules (H, C, N, O, S, Cl) with full 3x3 LR-CCSD/d-aug-cc-pVDZ
  polarizability tensors alpha_ij (in atomic units). Reports full-tensor RMSE/MAE/R^2,
  isotropic & anisotropic MAE, O(3) reflection error, step time, and peak VRAM.

Dataset 2 — Materials Project Elasticity (de Jong et al., Scientific Data 2015; Figshare 13220603):
  Real inorganic crystals with exact periodic boundary conditions (PBC) and full 3x3x3x3
  DFT-PBE elastic stiffness tensors C_ijkl (in GPa). Reports full-tensor MAE/RMSE/R^2,
  Voigt bulk modulus K_V MAE (GPa), O(3) reflection error, step time, and peak VRAM.

Zero external chemistry dependencies required (downloads & caches automatically via urllib).
"""

from __future__ import annotations

import gzip
import json
import os
import re
import tempfile
import time
import urllib.request
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from planar_eq.domains.molecular import (
    CartesianACEElasticityMPNN,
    CartesianACEPolarizabilityNet,
    CartesianElasticityMPNN,
    CartesianPolarizabilityNet,
    GaussianRadialBasis,
    compute_pairwise_geometry,
)

QM7B_URL = "https://archive.materialscloud.org/api/records/rmp9p-1k216/files/qm7b_coords.xyz/content"
MP_ELASTIC_URL = "https://ndownloader.figshare.com/files/13220603"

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
# Dataset 1 Loader: QM7b LR-CCSD full 3x3 polarizability tensors
# ---------------------------------------------------------------------------


def load_qm7b_polarizability(max_molecules: int = 6000):
    """Parse `qm7b_coords.xyz` into padded `(pos, species, mask, alpha_ccsd)` tensors."""
    path = download_cached(QM7B_URL, "qm7b_coords.xyz")
    elem_map: dict[str, int] = {}
    pol_re = re.compile(r'ccsd_pol="([^"]+)"')

    mols_pos, mols_sp, mols_alpha = [], [], []
    with open(path, "r", encoding="utf-8") as f:
        while len(mols_pos) < max_molecules:
            line = f.readline()
            if not line:
                break
            line = line.strip()
            if not line:
                continue
            n_atoms = int(line)
            header = f.readline()
            m = pol_re.search(header)
            if m is None:
                for _ in range(n_atoms):
                    f.readline()
                continue
            # Order per Materials Cloud README: axx ayy azz axy axz ayz
            axx, ayy, azz, axy, axz, ayz = [float(v) for v in m.group(1).split()]
            alpha = np.array(
                [[axx, axy, axz], [axy, ayy, ayz], [axz, ayz, azz]], dtype=np.float32
            )
            coords = np.zeros((n_atoms, 3), dtype=np.float32)
            sp = np.zeros(n_atoms, dtype=np.int64)
            for i in range(n_atoms):
                parts = f.readline().split()
                el = parts[0]
                if el not in elem_map:
                    elem_map[el] = len(elem_map)
                sp[i] = elem_map[el]
                coords[i] = [float(parts[1]), float(parts[2]), float(parts[3])]
            mols_pos.append(coords)
            mols_sp.append(sp)
            mols_alpha.append(alpha)

    M = len(mols_pos)
    max_n = max(p.shape[0] for p in mols_pos)
    pos = torch.zeros((M, max_n, 3), dtype=torch.float32)
    species = torch.zeros((M, max_n), dtype=torch.long)
    mask = torch.zeros((M, max_n), dtype=torch.float32)
    for i, (p, s) in enumerate(zip(mols_pos, mols_sp)):
        n = p.shape[0]
        pos[i, :n] = torch.from_numpy(p)
        species[i, :n] = torch.from_numpy(s)
        mask[i, :n] = 1.0
    alpha_t = torch.from_numpy(np.stack(mols_alpha, axis=0))
    return pos, species, mask, alpha_t, len(elem_map)


# ---------------------------------------------------------------------------
# Dataset 2 Loader: Materials Project de Jong et al. (2015) Elasticity
# ---------------------------------------------------------------------------

VOIGT_TO_IJ = [(0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)]


def voigt6x6_to_tensor3x3x3x3(v: np.ndarray) -> np.ndarray:
    """Convert a 6x6 Voigt elastic stiffness matrix to a 3x3x3x3 rank-4 tensor C_ijkl."""
    C = np.zeros((3, 3, 3, 3), dtype=np.float32)
    for I, (i, j) in enumerate(VOIGT_TO_IJ):
        for J, (k, l) in enumerate(VOIGT_TO_IJ):
            val = float(v[I, J])
            for a, b in ((i, j), (j, i)):
                for c, d in ((k, l), (l, k)):
                    C[a, b, c, d] = val
    return C


def build_periodic_neighbors(
    frac_coords: np.ndarray,
    lattice: np.ndarray,
    r_max: float = 5.0,
    k_max: int = 32,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact periodic neighbor displacements `(N, K, 3)`, indices `(N, K)`, and mask `(N, K)`."""
    N = frac_coords.shape[0]
    # Determine required supercell image range along each lattice vector
    lat_norms = np.linalg.norm(lattice, axis=1).clip(min=1.0)
    reps = np.ceil(r_max / lat_norms).astype(int).clip(min=1, max=3)
    grid = np.stack(
        np.meshgrid(
            np.arange(-reps[0], reps[0] + 1),
            np.arange(-reps[1], reps[1] + 1),
            np.arange(-reps[2], reps[2] + 1),
            indexing="ij",
        ),
        axis=-1,
    ).reshape(-1, 3)  # (S, 3)
    shifts_cart = grid @ lattice  # (S, 3)
    cart = frac_coords @ lattice  # (N, 3)

    # All periodic images: (N, S, 3) -> (N*S, 3)
    img_pos = (cart[:, None, :] + shifts_cart[None, :, :]).reshape(-1, 3)
    img_idx = np.repeat(np.arange(N, dtype=np.int64), grid.shape[0])

    rel_out = np.zeros((N, k_max, 3), dtype=np.float32)
    idx_out = np.zeros((N, k_max), dtype=np.int64)
    mask_out = np.zeros((N, k_max), dtype=np.float32)

    for a in range(N):
        diff = cart[a][None, :] - img_pos  # r_a - r_img
        dist = np.linalg.norm(diff, axis=-1)
        valid = np.where((dist > 1e-4) & (dist < r_max))[0]
        if len(valid) > 0:
            order = valid[np.argsort(dist[valid])[:k_max]]
            k = len(order)
            rel_out[a, :k] = diff[order]
            idx_out[a, :k] = img_idx[order]
            mask_out[a, :k] = 1.0
    return rel_out, idx_out, mask_out


def load_mp_elasticity(max_nsites: int = 20, r_max: float = 5.0, k_max: int = 32):
    """Load de Jong et al. (2015) MP elasticity dataset with exact PBC neighbor graphs."""
    path = download_cached(MP_ELASTIC_URL, "elastic_tensor_2015.json.gz")
    with gzip.open(path, "rt", encoding="utf-8") as f:
        raw = json.load(f)
    cols = raw["columns"]
    i_struct = cols.index("structure")
    i_et = cols.index("elastic_tensor")
    i_nsites = cols.index("nsites")

    elem_map: dict[str, int] = {}
    crystals = []
    for row in raw["data"]:
        nsites = row[i_nsites]
        if nsites > max_nsites or nsites < 1:
            continue
        et6 = np.array(row[i_et]["data"], dtype=np.float32)
        if et6.shape != (6, 6) or not np.isfinite(et6).all():
            continue
        # Filter extreme outliers (>1000 GPa) for clean training stability
        if np.abs(et6).max() > 1000.0:
            continue
        struct = row[i_struct]
        lattice = np.array(struct["lattice"]["matrix"], dtype=np.float32)
        vol = float(abs(np.linalg.det(lattice)))
        if vol <= 1e-3:
            continue
        sites = struct["sites"]
        frac = np.array([s["abc"] for s in sites], dtype=np.float32)
        sp = np.zeros(len(sites), dtype=np.int64)
        for idx_s, s in enumerate(sites):
            el = s["species"][0]["element"]
            if el not in elem_map:
                elem_map[el] = len(elem_map)
            sp[idx_s] = elem_map[el]
        rel, nbr, emask = build_periodic_neighbors(frac, lattice, r_max=r_max, k_max=k_max)
        C4 = voigt6x6_to_tensor3x3x3x3(et6)
        crystals.append((sp, rel, nbr, emask, vol, C4))

    M = len(crystals)
    species = torch.zeros((M, max_nsites), dtype=torch.long)
    atom_mask = torch.zeros((M, max_nsites), dtype=torch.float32)
    rel_pos = torch.zeros((M, max_nsites, k_max, 3), dtype=torch.float32)
    nbr_idx = torch.zeros((M, max_nsites, k_max), dtype=torch.long)
    edge_mask = torch.zeros((M, max_nsites, k_max), dtype=torch.float32)
    cell_vol = torch.zeros((M,), dtype=torch.float32)
    C_target = torch.zeros((M, 3, 3, 3, 3), dtype=torch.float32)

    for m, (sp, rel, nbr, emask, vol, C4) in enumerate(crystals):
        n = len(sp)
        species[m, :n] = torch.from_numpy(sp)
        atom_mask[m, :n] = 1.0
        rel_pos[m, :n] = torch.from_numpy(rel)
        nbr_idx[m, :n] = torch.from_numpy(nbr)
        edge_mask[m, :n] = torch.from_numpy(emask)
        cell_vol[m] = vol
        C_target[m] = torch.from_numpy(C4)

    return species, atom_mask, rel_pos, nbr_idx, edge_mask, cell_vol, C_target, len(elem_map)


# ---------------------------------------------------------------------------
# Optional e3nn Spherical Baselines (sharing identical RBF & neighbor graphs)
# ---------------------------------------------------------------------------


def build_e3nn_real_baselines():
    try:
        from e3nn import io as e3io  # type: ignore
        from e3nn import o3, set_optimization_defaults  # type: ignore

        set_optimization_defaults(jit_script_fx=False)
    except ImportError:
        return None, None, None, None

    class E3NNQM7bPolarizability(nn.Module):
        def __init__(self, num_species: int, emb_dim=16, num_rbf=20, r_max=5.0, mul=4, hidden=32):
            super().__init__()
            self.mul = mul
            self.rbf = GaussianRadialBasis(num_rbf=num_rbf, r_max=r_max)
            self.species_emb = nn.Embedding(num_species, emb_dim)
            self.species_iso = nn.Embedding(num_species, 1)
            self.sh_irreps = o3.Irreps("1x0e + 1x1o + 1x2e")
            self.node_irreps = o3.Irreps(f"{mul}x0e + {mul}x1o + {mul}x2e")
            self.edge_mlp = nn.Sequential(
                nn.Linear(num_rbf + 2 * emb_dim, hidden),
                nn.SiLU(),
                nn.Linear(hidden, hidden),
                nn.SiLU(),
                nn.Linear(hidden, 3 * mul),
            )
            self.tp = o3.FullyConnectedTensorProduct(
                self.node_irreps, self.node_irreps, self.node_irreps
            )
            self.ct_alpha = e3io.CartesianTensor("ij=ji")
            self.head_alpha = o3.Linear(self.node_irreps, self.ct_alpha)

        def forward(self, pos: torch.Tensor, species: torch.Tensor, atom_mask: torch.Tensor):
            B, N, _ = pos.shape
            _, dist, unit = compute_pairwise_geometry(pos)
            rbf, cutoff = self.rbf(dist)
            m = atom_mask.to(pos.dtype)
            pm = m.unsqueeze(2) * m.unsqueeze(1)
            cutoff = cutoff * pm
            rbf = rbf * pm.unsqueeze(-1)

            z = self.species_emb(species)
            zi = z.unsqueeze(2).expand(B, N, N, -1)
            zj = z.unsqueeze(1).expand(B, N, N, -1)
            w = self.edge_mlp(torch.cat([rbf, zi, zj], dim=-1)) * cutoff.unsqueeze(-1)
            w0, w1, w2 = w.chunk(3, dim=-1)

            sh = o3.spherical_harmonics(
                self.sh_irreps, unit.reshape(-1, 3), normalize=False, normalization="component"
            ).reshape(B, N, N, -1)
            f0 = (w0 * sh[..., 0:1]).sum(dim=2)
            f1 = torch.einsum("nabc,nabm->nacm", w1, sh[..., 1:4]).reshape(B, N, -1)
            f2 = torch.einsum("nabc,nabm->nacm", w2, sh[..., 4:9]).reshape(B, N, -1)
            feat = torch.cat([f0, f1, f2], dim=-1).reshape(B * N, -1)
            feat = (feat + self.tp(feat, feat)).reshape(B, N, -1) * m.unsqueeze(-1)

            alpha_ir = self.head_alpha(feat.sum(dim=1))
            alpha = self.ct_alpha.to_cartesian(alpha_ir)
            I3 = torch.eye(3, device=pos.device, dtype=pos.dtype).unsqueeze(0)
            iso = (self.species_iso(species) * m.unsqueeze(-1)).sum(dim=1).unsqueeze(-1) * I3
            return alpha + iso

    class E3NNPeriodicElasticity(nn.Module):
        def __init__(self, num_species: int, emb_dim=16, num_rbf=20, r_max=5.0, mul=4, hidden=32):
            super().__init__()
            self.mul = mul
            self.rbf = GaussianRadialBasis(num_rbf=num_rbf, r_max=r_max)
            self.species_emb = nn.Embedding(num_species, emb_dim)
            self.sh_irreps = o3.Irreps("1x0e + 1x2e + 1x4e")
            self.node_irreps = o3.Irreps(f"{mul}x0e + {mul}x2e")
            self.out_irreps = o3.Irreps(f"{mul}x0e + {mul}x2e + {mul}x4e")

            self.mp1_edge = nn.Sequential(
                nn.Linear(num_rbf + 2 * emb_dim, hidden),
                nn.SiLU(),
                nn.Linear(hidden, 3 * mul),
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
            self.ct_stiff = e3io.CartesianTensor("ijkl=jikl=ijlk=klij")
            self.head_stiff = o3.Linear(self.out_irreps, self.ct_stiff)

        def forward_periodic(self, species, atom_mask, rel_pos, nbr_idx, edge_mask, cell_volume=None):
            B, N, K, _ = rel_pos.shape
            m = atom_mask.to(rel_pos.dtype)
            n_valid = m.sum(dim=1).clamp(min=1.0)
            pool_denom = (
                (cell_volume.to(rel_pos.dtype) / 20.0).clamp(min=1e-3)
                if cell_volume is not None
                else n_valid
            )
            dist = torch.linalg.norm(rel_pos, dim=-1)
            unit = rel_pos / dist.unsqueeze(-1).clamp(min=1e-6)
            rbf, cutoff = self.rbf(dist)
            cutoff = cutoff * edge_mask
            rbf = rbf * edge_mask.unsqueeze(-1)

            h = self.species_emb(species)
            batch_ar = torch.arange(B, device=species.device)[:, None, None]
            hi = h.unsqueeze(2).expand(B, N, K, -1)
            hj = h[batch_ar, nbr_idx]

            sh = o3.spherical_harmonics(
                self.sh_irreps, unit.reshape(-1, 3), normalize=False, normalization="component"
            ).reshape(B, N, K, -1)  # 1 + 5 + 9 = 15

            w1 = self.mp1_edge(torch.cat([rbf, hi, hj], dim=-1)) * cutoff.unsqueeze(-1)
            w1_0, w1_2, w1_4 = w1.chunk(3, dim=-1)
            f0 = (w1_0 * sh[..., 0:1]).sum(dim=2)
            f2 = torch.einsum("nakc,nakm->nacm", w1_2, sh[..., 1:6]).reshape(B, N, -1)
            f4_direct = torch.einsum("nakc,nakm->ncm", w1_4, sh[..., 6:15]).reshape(B, -1) / pool_denom.unsqueeze(-1)

            feat = self.mp1_lin(torch.cat([f0, f2], dim=-1).reshape(B * N, -1)).reshape(B, N, -1) * m.unsqueeze(-1)

            inv_j = feat[..., : self.mul][batch_ar, nbr_idx]
            w2 = self.mp2_edge(torch.cat([rbf, hi, hj, inv_j], dim=-1)) * cutoff.unsqueeze(-1)
            w2_0, w2_2 = w2.chunk(2, dim=-1)
            df0 = (w2_0 * sh[..., 0:1]).sum(dim=2)
            df2 = torch.einsum("nakc,nakm->nacm", w2_2, sh[..., 1:6]).reshape(B, N, -1)
            feat = (feat + self.mp2_lin(torch.cat([df0, df2], dim=-1).reshape(B * N, -1)).reshape(B, N, -1)) * m.unsqueeze(-1)

            mb = self.tp_readout(feat.reshape(B * N, -1), feat.reshape(B * N, -1)).reshape(B, N, -1)
            mb_pool = (mb * m.unsqueeze(-1)).sum(dim=1) / pool_denom.unsqueeze(-1)
            # Add direct 4e bond contribution into the trailing 4e slice of out_irreps
            mb_pool = mb_pool.clone()
            mb_pool[:, -9 * self.mul :] = mb_pool[:, -9 * self.mul :] + f4_direct
            return None, self.ct_stiff.to_cartesian(self.head_stiff(mb_pool))

    class SphericalMACELayer(nn.Module):
        """Matched MACE-style nu=3 spherical ACE interaction layer (A -> A x A -> A x A x A)."""

        def __init__(self, emb_dim: int, num_rbf: int, mul: int, hidden: int, has_prev: bool = False):
            super().__init__()
            self.mul = mul
            self.has_prev = has_prev
            self.sh_irreps = o3.Irreps("1x0e + 1x1o + 1x2e")
            self.a_irreps = o3.Irreps(f"{mul}x0e + {mul}x1o + {mul}x2e")
            self.s_irreps = o3.Irreps(f"{2 * mul}x0e")

            in_edge = num_rbf + 2 * emb_dim
            self.edge_mlp = nn.Sequential(
                nn.Linear(in_edge, hidden),
                nn.SiLU(),
                nn.Linear(hidden, 3 * mul),
            )
            # nu=2 symmetric product: A x A -> (0e + 1o + 2e)
            self.tp_nu2 = o3.FullyConnectedTensorProduct(self.a_irreps, self.a_irreps, self.a_irreps)
            # nu=3 symmetric product: A x (A x A) -> 0e (4-body invariants)
            self.tp_nu3_s = o3.FullyConnectedTensorProduct(self.a_irreps, self.a_irreps, self.s_irreps)
            self.lin_out = o3.Linear(self.a_irreps, self.a_irreps)
            self.node_mlp = nn.Sequential(
                nn.Linear(emb_dim + 3 * mul, hidden),
                nn.SiLU(),
                nn.Linear(hidden, emb_dim),
            )

        def forward(self, h, feat_prev, rbf, cutoff, sh, atom_mask, nbr_idx=None):
            B, N, K, _ = rbf.shape
            m = atom_mask.to(h.dtype)
            hi = h.unsqueeze(2).expand(B, N, K, -1)
            if nbr_idx is None:
                hj = h.unsqueeze(1).expand(B, N, K, -1)
            else:
                batch_ar = torch.arange(B, device=h.device)[:, None, None]
                hj = h[batch_ar, nbr_idx]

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
            h_new = (h + self.node_mlp(torch.cat([h, B2_s, B3_s], dim=-1))) * m.unsqueeze(-1)
            feat_new = (self.lin_out(A + B2)).reshape(B, N, -1) * m.unsqueeze(-1)
            return h_new, feat_new

    class MACESphericalPolarizability(nn.Module):
        def __init__(self, num_species: int, emb_dim=16, num_rbf=20, r_max=5.0, mul=3, hidden=32):
            super().__init__()
            self.rbf = GaussianRadialBasis(num_rbf=num_rbf, r_max=r_max)
            self.species_emb = nn.Embedding(num_species, emb_dim)
            self.species_iso = nn.Embedding(num_species, 1)
            self.sh_irreps = o3.Irreps("1x0e + 1x1o + 1x2e")
            self.ace1 = SphericalMACELayer(emb_dim, num_rbf, mul, hidden, has_prev=False)
            self.ace2 = SphericalMACELayer(emb_dim, num_rbf, mul, hidden, has_prev=True)
            self.ct_alpha = e3io.CartesianTensor("ij=ji")
            self.head_alpha = o3.Linear(self.ace2.a_irreps, self.ct_alpha)
            self.iso_head = nn.Linear(emb_dim, 1)

        def forward(self, pos: torch.Tensor, species: torch.Tensor, atom_mask: torch.Tensor):
            B, N, _ = pos.shape
            _, dist, unit = compute_pairwise_geometry(pos)
            rbf, cutoff = self.rbf(dist)
            m = atom_mask.to(pos.dtype)
            pm = m.unsqueeze(2) * m.unsqueeze(1)
            cutoff = cutoff * pm
            rbf = rbf * pm.unsqueeze(-1)
            sh = o3.spherical_harmonics(
                self.sh_irreps, unit.reshape(-1, 3), normalize=False, normalization="component"
            ).reshape(B, N, N, -1)

            h = self.species_emb(species) * m.unsqueeze(-1)
            h, feat = self.ace1(h, None, rbf, cutoff, sh, m, nbr_idx=None)
            h, feat = self.ace2(h, feat, rbf, cutoff, sh, m, nbr_idx=None)
            alpha = self.ct_alpha.to_cartesian(self.head_alpha(feat.sum(dim=1)))
            I3 = torch.eye(3, device=pos.device, dtype=pos.dtype).unsqueeze(0)
            iso = ((self.species_iso(species) + self.iso_head(h)) * m.unsqueeze(-1)).sum(dim=1).unsqueeze(-1) * I3
            return alpha + iso

    class MACESphericalElasticity(nn.Module):
        def __init__(self, num_species: int, emb_dim=16, num_rbf=20, r_max=5.0, mul=3, hidden=32):
            super().__init__()
            self.mul = mul
            self.rbf = GaussianRadialBasis(num_rbf=num_rbf, r_max=r_max)
            self.species_emb = nn.Embedding(num_species, emb_dim)
            self.sh_irreps = o3.Irreps("1x0e + 1x1o + 1x2e")
            self.sh4_irreps = o3.Irreps("1x4e")
            self.ace1 = SphericalMACELayer(emb_dim, num_rbf, mul, hidden, has_prev=False)
            self.ace2 = SphericalMACELayer(emb_dim, num_rbf, mul, hidden, has_prev=True)
            self.out_irreps = o3.Irreps(f"{mul}x0e + {mul}x2e + {mul}x4e")
            self.tp_readout = o3.FullyConnectedTensorProduct(
                self.ace2.a_irreps, self.ace2.a_irreps, self.out_irreps
            )
            self.bond4_mlp = nn.Sequential(
                nn.Linear(num_rbf + 2 * emb_dim, hidden), nn.SiLU(), nn.Linear(hidden, mul)
            )
            self.vol_gate = nn.Sequential(
                nn.Linear(emb_dim + 1, hidden), nn.SiLU(), nn.Linear(hidden, 2)
            )
            self.ct_stiff = e3io.CartesianTensor("ijkl=jikl=ijlk=klij")
            self.head_stiff = o3.Linear(self.out_irreps, self.ct_stiff)

        def forward_periodic(self, species, atom_mask, rel_pos, nbr_idx, edge_mask, cell_volume=None):
            B, N, K, _ = rel_pos.shape
            m = atom_mask.to(rel_pos.dtype)
            n_valid = m.sum(dim=1).clamp(min=1.0)
            if cell_volume is not None:
                v_norm = (cell_volume.to(rel_pos.dtype) / 20.0).clamp(min=1e-3)
                pool_denom = v_norm
                log_v_atom = torch.log((v_norm / n_valid).clamp(min=1e-3))
            else:
                pool_denom = n_valid
                log_v_atom = torch.zeros_like(n_valid)

            dist = torch.sqrt((rel_pos * rel_pos).sum(dim=-1) + 1e-12)
            unit = rel_pos / dist.unsqueeze(-1).clamp(min=1e-6)
            rbf, cutoff = self.rbf(dist)
            cutoff = cutoff * edge_mask
            rbf = rbf * edge_mask.unsqueeze(-1)

            sh = o3.spherical_harmonics(
                self.sh_irreps, unit.reshape(-1, 3), normalize=False, normalization="component"
            ).reshape(B, N, K, -1)
            sh4 = o3.spherical_harmonics(
                self.sh4_irreps, unit.reshape(-1, 3), normalize=False, normalization="component"
            ).reshape(B, N, K, 9)

            h = self.species_emb(species) * m.unsqueeze(-1)
            h, feat = self.ace1(h, None, rbf, cutoff, sh, m, nbr_idx=nbr_idx)
            h, feat = self.ace2(h, feat, rbf, cutoff, sh, m, nbr_idx=nbr_idx)

            batch_ar = torch.arange(B, device=species.device)[:, None, None]
            hi = h.unsqueeze(2).expand(B, N, K, -1)
            hj = h[batch_ar, nbr_idx]
            w4 = self.bond4_mlp(torch.cat([rbf, hi, hj], dim=-1)) * cutoff.unsqueeze(-1)
            f4_direct = torch.einsum("nakc,nakm->ncm", w4, sh4).reshape(B, -1) / pool_denom.unsqueeze(-1)

            mb = self.tp_readout(feat.reshape(B * N, -1), feat.reshape(B * N, -1)).reshape(B, N, -1)
            mb_pool = (mb * m.unsqueeze(-1)).sum(dim=1) / pool_denom.unsqueeze(-1)
            mb_pool = mb_pool.clone()
            mb_pool[:, -9 * self.mul :] = mb_pool[:, -9 * self.mul :] + f4_direct

            # Fair packing-density isotropic Lame modulation
            vg = self.vol_gate(torch.cat([h, log_v_atom.view(B, 1, 1).expand(B, N, 1)], dim=-1)) * m.unsqueeze(-1)
            lam = (vg[..., 0].sum(dim=1) / pool_denom).view(B, 1, 1, 1, 1)
            mu = (vg[..., 1].sum(dim=1) / pool_denom).view(B, 1, 1, 1, 1)
            I3 = torch.eye(3, device=rel_pos.device, dtype=rel_pos.dtype)
            iso_bulk = torch.einsum("ij,kl->ijkl", I3, I3).unsqueeze(0)
            iso_shear = (torch.einsum("ik,jl->ijkl", I3, I3) + torch.einsum("il,jk->ijkl", I3, I3)).unsqueeze(0)
            return None, self.ct_stiff.to_cartesian(self.head_stiff(mb_pool)) + lam * iso_bulk + mu * iso_shear

    return E3NNQM7bPolarizability, E3NNPeriodicElasticity, MACESphericalPolarizability, MACESphericalElasticity


# ---------------------------------------------------------------------------
# Benchmark Runners
# ---------------------------------------------------------------------------


def run_qm7b_benchmark(device: torch.device, xm: object | None, E3NNPol, MACEPol) -> None:
    print("=== Real Dataset 1: QM7b LR-CCSD Polarizability (Wilkins et al. 2019, PNAS) ===")
    pos, species, mask, alpha, num_sp = load_qm7b_polarizability(max_molecules=6000)
    print(f"Loaded {pos.shape[0]} molecules | max_atoms={pos.shape[1]} | species={num_sp}\n")

    gen = torch.Generator().manual_seed(42)
    perm = torch.randperm(pos.shape[0], generator=gen)
    tr_idx, te_idx = perm[:5000], perm[5000:6000]

    tr_loader = DataLoader(
        TensorDataset(pos[tr_idx], species[tr_idx], mask[tr_idx], alpha[tr_idx]),
        batch_size=64,
        shuffle=True,
    )
    p_te, s_te, m_te, a_te = (
        pos[te_idx].to(device),
        species[te_idx].to(device),
        mask[te_idx].to(device),
        alpha[te_idx].to(device),
    )
    Q = random_reflection(device)

    models = [
        (
            "planar-equivariance CartesianPolarizabilityNet",
            CartesianPolarizabilityNet(num_species=num_sp, tensor_channels=3, hidden=32, predict_beta=False),
        ),
        (
            "planar-equivariance CartesianACEPolarizabilityNet (nu=3)",
            CartesianACEPolarizabilityNet(num_species=num_sp, tensor_channels=4, hidden=32),
        ),
    ]
    if E3NNPol is not None:
        models.append(("e3nn Spherical PolarizabilityNet", E3NNPol(num_species=num_sp, mul=4, hidden=32)))
    if MACEPol is not None:
        models.append(("MACE-style Spherical ACE PolarizabilityNet (nu=3)", MACEPol(num_species=num_sp, mul=3, hidden=32)))

    I3 = torch.eye(3, device=device).unsqueeze(0)
    for name, model in models:
        print(f"Training {name}...", flush=True)
        t_start = time.perf_counter()
        model = model.to(device)
        opt = torch.optim.Adam(model.parameters(), lr=5e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=25)
        n_params = sum(p.numel() for p in model.parameters())

        for ep in range(1, 26):
            model.train()
            for pb, sb, mb, ab in tr_loader:
                pb, sb, mb, ab = pb.to(device), sb.to(device), mb.to(device), ab.to(device)
                opt.zero_grad()
                loss = ((model(pb, sb, mb) - ab) ** 2).mean()
                loss.backward()
                opt.step()
                if xm is not None:
                    xm.mark_step()  # type: ignore[attr-defined]
            sched.step()
            if ep in (5, 15, 25):
                print(f"  epoch {ep:>2}/25 ({time.perf_counter() - t_start:.1f}s)", flush=True)

        # Timing on batch=64
        model.train()
        pb, sb, mb = p_te[:64], s_te[:64], m_te[:64]
        for _ in range(3):
            opt.zero_grad()
            model(pb, sb, mb).pow(2).mean().backward()
        sync_device(device, xm)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        t0 = time.perf_counter()
        for _ in range(10):
            opt.zero_grad()
            model(pb, sb, mb).pow(2).mean().backward()
            sync_device(device, xm)
        step_ms = (time.perf_counter() - t0) * 1000.0 / 10.0
        peak_mb = torch.cuda.max_memory_allocated(device) / (1024**2) if device.type == "cuda" else 0.0

        model.eval()
        with torch.no_grad():
            pred = model(p_te, s_te, m_te)
            rmse = torch.sqrt(((pred - a_te) ** 2).mean()).item()
            mae = (pred - a_te).abs().mean().item()
            r2 = r2_score(pred, a_te)

            iso_p = pred.diagonal(dim1=-2, dim2=-1).mean(dim=-1)
            iso_t = a_te.diagonal(dim1=-2, dim2=-1).mean(dim=-1)
            iso_mae = (iso_p - iso_t).abs().mean().item()
            aniso_p = pred - iso_p[:, None, None] * I3
            aniso_t = a_te - iso_t[:, None, None] * I3
            aniso_mae = (aniso_p - aniso_t).abs().mean().item()

            p_rot = torch.einsum("ij,bnj->bni", Q, p_te)
            pred_r = model(p_rot, s_te, m_te)
            o3_err = (pred_r - torch.einsum("ia,jb,nab->nij", Q, Q, pred)).abs().max().item()

        print(
            f"[{name}] ({n_params:>5} params | fwd+bwd={step_ms:>6.2f} ms | peak={peak_mb:>5.1f} MB)\n"
            f"  Full alpha (a.u.): RMSE = {rmse:.3f} | MAE = {mae:.3f} | R^2 = {r2:.4f} | O(3) err = {o3_err:.2e}\n"
            f"  Isotropic MAE = {iso_mae:.3f} a.u. | Anisotropic MAE = {aniso_mae:.3f} a.u.\n"
        )


def run_mp_elasticity_benchmark(device: torch.device, xm: object | None, E3NNElast, MACEElast) -> None:
    print("=== Real Dataset 2: Materials Project Elasticity (de Jong et al. 2015, exact PBC) ===")
    sp, amask, rel, nbr, emask, cvol, C4, num_sp = load_mp_elasticity(max_nsites=20, r_max=5.0, k_max=32)
    M = sp.shape[0]
    print(f"Loaded {M} real crystals (<=20 sites) | species={num_sp} | K_max={rel.shape[2]}\n")

    gen = torch.Generator().manual_seed(42)
    perm = torch.randperm(M, generator=gen)
    n_tr = int(0.8 * M)
    tr_idx, te_idx = perm[:n_tr], perm[n_tr:]

    # Scale targets by 100 GPa during training for clean gradients; report metrics in GPa
    scale = 100.0
    tr_loader = DataLoader(
        TensorDataset(
            sp[tr_idx], amask[tr_idx], rel[tr_idx], nbr[tr_idx], emask[tr_idx], cvol[tr_idx], C4[tr_idx] / scale
        ),
        batch_size=32,
        shuffle=True,
    )
    sp_te, am_te, rl_te, nb_te, em_te, cv_te, c_te = (
        sp[te_idx].to(device),
        amask[te_idx].to(device),
        rel[te_idx].to(device),
        nbr[te_idx].to(device),
        emask[te_idx].to(device),
        cvol[te_idx].to(device),
        C4[te_idx].to(device),
    )
    Q = random_reflection(device)

    models = [
        (
            "planar-equivariance CartesianElasticityMPNN",
            CartesianElasticityMPNN(num_species=num_sp, tensor_channels=3, hidden=32),
        ),
        (
            "planar-equivariance CartesianACEElasticityMPNN (nu=3)",
            CartesianACEElasticityMPNN(num_species=num_sp, tensor_channels=3, hidden=32),
        ),
    ]
    if E3NNElast is not None:
        models.append(("e3nn Periodic Spherical ElasticityMPNN", E3NNElast(num_species=num_sp, mul=4, hidden=32)))
    if MACEElast is not None:
        models.append(("MACE-style Spherical ACE ElasticityMPNN (nu=3)", MACEElast(num_species=num_sp, mul=3, hidden=32)))

    for name, model in models:
        print(f"Training {name}...", flush=True)
        t_start = time.perf_counter()
        model = model.to(device)
        opt = torch.optim.Adam(model.parameters(), lr=3e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=40)
        n_params = sum(p.numel() for p in model.parameters())

        for ep in range(1, 41):
            model.train()
            for sb, amb, rlb, nbb, emb, cvb, cb in tr_loader:
                sb, amb, rlb, nbb, emb, cvb, cb = (
                    sb.to(device),
                    amb.to(device),
                    rlb.to(device),
                    nbb.to(device),
                    emb.to(device),
                    cvb.to(device),
                    cb.to(device),
                )
                opt.zero_grad()
                _, pred_c = model.forward_periodic(sb, amb, rlb, nbb, emb, cell_volume=cvb)
                loss = ((pred_c - cb) ** 2).mean()
                loss.backward()
                opt.step()
                if xm is not None:
                    xm.mark_step()  # type: ignore[attr-defined]
            sched.step()
            if ep in (10, 20, 40):
                print(f"  epoch {ep:>2}/40 ({time.perf_counter() - t_start:.1f}s)", flush=True)

        # Timing on batch=32
        model.train()
        sb, amb, rlb, nbb, emb, cvb = sp_te[:32], am_te[:32], rl_te[:32], nb_te[:32], em_te[:32], cv_te[:32]
        for _ in range(3):
            opt.zero_grad()
            _, pc = model.forward_periodic(sb, amb, rlb, nbb, emb, cell_volume=cvb)
            pc.pow(2).mean().backward()
        sync_device(device, xm)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        t0 = time.perf_counter()
        for _ in range(10):
            opt.zero_grad()
            _, pc = model.forward_periodic(sb, amb, rlb, nbb, emb, cell_volume=cvb)
            pc.pow(2).mean().backward()
            sync_device(device, xm)
        step_ms = (time.perf_counter() - t0) * 1000.0 / 10.0
        peak_mb = torch.cuda.max_memory_allocated(device) / (1024**2) if device.type == "cuda" else 0.0

        model.eval()
        with torch.no_grad():
            _, pred_scaled = model.forward_periodic(sp_te, am_te, rl_te, nb_te, em_te, cell_volume=cv_te)
            pred = pred_scaled * scale
            mae = (pred - c_te).abs().mean().item()
            rmse = torch.sqrt(((pred - c_te) ** 2).mean()).item()
            r2 = r2_score(pred, c_te)

            # Voigt Bulk Modulus K_V = (1/9) * sum_{i,j} C_{iijj}
            kv_p = torch.einsum("niijj->n", pred) / 9.0
            kv_t = torch.einsum("niijj->n", c_te) / 9.0
            kv_mae = (kv_p - kv_t).abs().mean().item()

            rl_rot = torch.einsum("ij,bnkj->bnki", Q, rl_te)
            _, pred_r_scaled = model.forward_periodic(sp_te, am_te, rl_rot, nb_te, em_te, cell_volume=cv_te)
            pred_r = pred_r_scaled * scale
            o3_err = (
                pred_r - torch.einsum("ia,jb,kc,ld,nabcd->nijkl", Q, Q, Q, Q, pred)
            ).abs().max().item()

        print(
            f"[{name}] ({n_params:>5} params | fwd+bwd={step_ms:>6.2f} ms | peak={peak_mb:>5.1f} MB)\n"
            f"  Full C_ijkl (GPa): MAE = {mae:.2f} | RMSE = {rmse:.2f} | R^2 = {r2:.4f} | O(3) err = {o3_err:.2e}\n"
            f"  Voigt Bulk Modulus K_V MAE = {kv_mae:.2f} GPa\n"
        )


def main() -> None:
    torch.manual_seed(42)
    device, xm = get_device()
    backend = "TPU (XLA)" if xm is not None else str(device)
    print(f"Device: {backend} | PyTorch: {torch.__version__}\n")

    E3NNPol, E3NNElast, MACEPol, MACEElast = build_e3nn_real_baselines()
    if E3NNPol is None:
        print("Note: e3nn not installed; running planar-equivariance only.\n")

    run_qm7b_benchmark(device, xm, E3NNPol, MACEPol)
    run_mp_elasticity_benchmark(device, xm, E3NNElast, MACEElast)


if __name__ == "__main__":
    main()
