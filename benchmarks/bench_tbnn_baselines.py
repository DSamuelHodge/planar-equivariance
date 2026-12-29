"""Compare InvariantGatedPlanarClosure against Linear Eddy Viscosity and Unconstrained MLP.

Evaluates:
  1. In-distribution test accuracy (MSE, R^2)
  2. Out-of-distribution O(3)-rotated test accuracy (with reflection det = -1)
  3. Extreme near-wall strain robustness (scale = 5.0)
  4. Physical constraints: O(3) frame indifference, symmetry, tracelessness, Lumley realizability
"""

import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from planar_eq.domains.cfd import (
    InvariantGatedPlanarClosure,
    nonlinear_pope_target,
    project_realizable,
    realizability_metrics,
    sample_incompressible_flow_gradients,
)


class LingTBNN(nn.Module):
    """Faithful Ling et al. (2016) Tensor Basis Neural Network.

    Uses Pope's (1975) exact 5 scalar invariants and 10 symmetric traceless
    integrity basis tensors T^(1)...T^(10), with an MLP mapping log1p-scaled
    invariants to basis coefficients g_1...g_10.
    """

    def __init__(self, hidden: int = 32, realizable: bool = False):
        super().__init__()
        self.realizable = realizable
        self.mlp = nn.Sequential(
            nn.Linear(5, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 10),
        )

    @staticmethod
    def _trace(M: torch.Tensor) -> torch.Tensor:
        return M.diagonal(dim1=-2, dim2=-1).sum(dim=-1)

    def forward(self, S: torch.Tensor, O: torch.Tensor) -> torch.Tensor:
        B = S.shape[0]
        I3 = torch.eye(3, device=S.device, dtype=S.dtype).unsqueeze(0).expand(B, 3, 3)

        S2 = S @ S
        O2 = O @ O
        S3 = S2 @ S
        O2S = O2 @ S
        SO2 = S @ O2
        O2S2 = O2 @ S2
        S2O2 = S2 @ O2

        tr_S2 = self._trace(S2)
        tr_O2 = self._trace(O2)
        tr_S3 = self._trace(S3)
        tr_O2S = self._trace(O2S)
        tr_O2S2 = self._trace(O2S2)

        inv = torch.stack([tr_S2, tr_O2, tr_S3, tr_O2S, tr_O2S2], dim=-1)
        inv_scaled = torch.sign(inv) * torch.log1p(inv.abs())
        g = self.mlp(inv_scaled)  # (B, 10)

        T1 = S
        T2 = S @ O - O @ S
        T3 = S2 - (tr_S2[:, None, None] / 3.0) * I3
        T4 = O2 - (tr_O2[:, None, None] / 3.0) * I3
        T5 = O @ S2 - S2 @ O
        T6 = O2S + SO2 - (2.0 * tr_O2S[:, None, None] / 3.0) * I3
        T7 = O @ S @ O2 - O2 @ S @ O
        T8 = S @ O @ S2 - S2 @ O @ S
        T9 = O2S2 + S2O2 - (2.0 * tr_O2S2[:, None, None] / 3.0) * I3
        T10 = O @ S2O2 - O2S2 @ O

        T = torch.stack([T1, T2, T3, T4, T5, T6, T7, T8, T9, T10], dim=1)  # (B, 10, 3, 3)
        b = torch.einsum("bk,bkij->bij", g, T)
        if self.realizable:
            return project_realizable(b, mode="soft_clip")
        return b


class UnconstrainedMLP(nn.Module):
    def __init__(self, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(18, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 9),
        )

    def forward(self, S: torch.Tensor, O: torch.Tensor) -> torch.Tensor:
        x = torch.cat([S.reshape(S.shape[0], 9), O.reshape(O.shape[0], 9)], dim=-1)
        return self.net(x).reshape(-1, 3, 3)


class LinearEddyViscosity(nn.Module):
    def __init__(self):
        super().__init__()
        self.c = nn.Parameter(torch.tensor(-0.1))

    def forward(self, S: torch.Tensor, O: torch.Tensor) -> torch.Tensor:
        return self.c * S


def r2_score(pred: torch.Tensor, target: torch.Tensor) -> float:
    ss_res = ((target - pred) ** 2).sum()
    ss_tot = ((target - target.mean(dim=0, keepdim=True)) ** 2).sum()
    return (1.0 - ss_res / (ss_tot + 1e-12)).item()


def random_reflection(device: torch.device, seed: int = 123) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    Q, _ = torch.linalg.qr(torch.randn(3, 3, generator=gen))
    if torch.det(Q) > 0:
        Q[:, 0] *= -1
    return Q.to(device)


def rotate_tensor(t: torch.Tensor, Q: torch.Tensor) -> torch.Tensor:
    return torch.einsum("ij,bjk,lk->bil", Q, t, Q)


def evaluate(name, model, S_te, O_te, b_te, S_ext, O_ext, b_ext, Q):
    model.eval()
    with torch.no_grad():
        t0 = time.perf_counter()
        pred = model(S_te, O_te)
        if S_te.is_cuda:
            torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000.0

        mse_id = ((pred - b_te) ** 2).mean().item()
        r2_id = r2_score(pred, b_te)

        # Rotated O(3) test (det = -1)
        S_rot, O_rot, b_rot = rotate_tensor(S_te, Q), rotate_tensor(O_te, Q), rotate_tensor(b_te, Q)
        pred_rot_in = model(S_rot, O_rot)
        err_o3 = (pred_rot_in - rotate_tensor(pred, Q)).abs().max().item()
        r2_rot = r2_score(pred_rot_in, b_rot)

        # Extreme near-wall strain test (OOD magnitude)
        pred_ext = model(S_ext, O_ext)
        mse_ext = ((pred_ext - b_ext) ** 2).mean().item()
        m_ext = realizability_metrics(pred_ext, tol=1e-5)

    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"[{name}] ({n_params:>5} params | {ms:>5.2f} ms)\n"
        f"  In-Dist:      MSE = {mse_id:.3e} | R^2 = {r2_id:.4f}\n"
        f"  O(3) Rotated: R^2 = {r2_rot:.4f} | Max |f(R·X)-R·f(X)| = {err_o3:.2e}\n"
        f"  Extreme OOD:  MSE = {mse_ext:.3e} | Sym Err = {m_ext['symmetry_max_err']:.2e} "
        f"| Trace Err = {m_ext['trace_max_err']:.2e} | Lumley Violation = {m_ext['realizability_violation_rate']*100:.1f}% "
        f"(lam in [{m_ext['lambda_min']:.3f}, {m_ext['lambda_max']:.3f}])\n"
    )


def main():
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | PyTorch: {torch.__version__}\n")

    S_tr, O_tr = sample_incompressible_flow_gradients(4096, scale=0.8, seed=1)
    b_tr = nonlinear_pope_target(S_tr, O_tr, enforce_realizable=True)

    S_te, O_te = sample_incompressible_flow_gradients(1024, scale=0.8, seed=2)
    b_te = nonlinear_pope_target(S_te, O_te, enforce_realizable=True)

    S_ext, O_ext = sample_incompressible_flow_gradients(512, scale=5.0, seed=3)
    b_ext = nonlinear_pope_target(S_ext, O_ext, enforce_realizable=True)

    tr_loader = DataLoader(TensorDataset(S_tr, O_tr, b_tr), batch_size=256, shuffle=True)
    S_te, O_te, b_te = S_te.to(device), O_te.to(device), b_te.to(device)
    S_ext, O_ext, b_ext = S_ext.to(device), O_ext.to(device), b_ext.to(device)
    Q = random_reflection(device)

    configs = [
        ("Linear Eddy Viscosity (Boussinesq)", LinearEddyViscosity(), 25, 1e-2),
        ("Unconstrained MLP (18-64-64-9)", UnconstrainedMLP(hidden=64), 40, 5e-3),
        ("Ling et al. (2016) TBNN (10-basis, raw)", LingTBNN(hidden=32, realizable=False), 40, 8e-3),
        ("Ling et al. (2016) TBNN (10-basis, Realizable)", LingTBNN(hidden=32, realizable=True), 40, 8e-3),
        ("InvariantGatedPlanarClosure (Realizable)", InvariantGatedPlanarClosure(realizable=True), 40, 8e-3),
    ]

    for name, model, epochs, lr in configs:
        model = model.to(device)
        opt = torch.optim.Adam(model.parameters(), lr=lr)
        loss_fn = nn.MSELoss()
        for _ in range(epochs):
            model.train()
            for Sb, Ob, bb in tr_loader:
                Sb, Ob, bb = Sb.to(device), Ob.to(device), bb.to(device)
                opt.zero_grad()
                loss = loss_fn(model(Sb, Ob), bb)
                loss.backward()
                opt.step()
        evaluate(name, model, S_te, O_te, b_te, S_ext, O_ext, b_ext, Q)


if __name__ == "__main__":
    main()
