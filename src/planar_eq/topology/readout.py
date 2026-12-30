"""Differentiable Kauffman-bracket / Jones-polynomial braid readout (`nn.Module`)."""

from __future__ import annotations

import math
from typing import Literal, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from planar_eq.quantum.layers import _compute_q, _init_q_params
from planar_eq.quantum.primitives import build_uq_sl2_primitives
from planar_eq.topology.braid_compiler import (
    CompiledBraidBatch,
    _embed_slot_op,
    compile_braid_batch,
)
from planar_eq.topology.projection import ProjectedBraid, encode_curves_2strand_writhe_batch

TopoQMode = Literal["real", "unit_circle", "complex", "fixed_1", "fixed_pi3"]


def _eval_2strand_closed_form(
    wf: torch.Tensor,
    sgn: torch.Tensor,
    z: torch.Tensor,
    d: torch.Tensor,
    d_safe: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact `O(1)` closed-form `B_2` eigenvalues: `A` (mult 3) and `-A^-3` (mult 1)."""
    qdim_trip = d * d - 1.0
    raw_vec = qdim_trip * torch.exp(wf * z) + sgn * torch.exp(-3.0 * wf * z)
    norm_vec = (sgn * qdim_trip * torch.exp(-2.0 * wf * z) + torch.exp(-6.0 * wf * z)) / d_safe
    return raw_vec, norm_vec


def _eval_trie_indexed(
    compiled: CompiledBraidBatch,
    root: torch.Tensor,
    gen_ops: dict[Tuple[int, int], torch.Tensor],
) -> torch.Tensor:
    """Walk the depth-grouped prefix trie with batched `index_select` + `bmm` (autograd-safe, O(N))."""
    dev = root.device
    prev_nodes = root.unsqueeze(0)  # (1, dim, dim)
    node_to_row = {0: 0}
    node_to_depth = {0: 0}
    depth_tensors = [prev_nodes]
    for depth, lv in enumerate(compiled.trie_levels, start=1):
        p_idx = torch.tensor([node_to_row[e[0]] for e in lv], device=dev, dtype=torch.long)
        gens = torch.stack([gen_ops[(e[1], e[2])] for e in lv], dim=0)
        cur_nodes = torch.bmm(gens, prev_nodes.index_select(0, p_idx))
        for row_i, e in enumerate(lv):
            node_to_row[e[3]] = row_i
            node_to_depth[e[3]] = depth
        depth_tensors.append(cur_nodes)
        prev_nodes = cur_nodes
    return torch.stack(
        [depth_tensors[node_to_depth[ni]][node_to_row[ni]] for ni in compiled.word_node_idx],
        dim=0,
    )


def _eval_3strand_schur_weyl(
    compiled: CompiledBraidBatch,
    wf: torch.Tensor,
    sgn: torch.Tensor,
    z: torch.Tensor,
    d: torch.Tensor,
    d_safe: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact pole-free `2x2` Schur-Weyl / `TL_3` prefix-trie evaluation (`V^3 = V_{3/2} + 2 V_{1/2}`)."""
    zero = torch.zeros_like(d)
    one = torch.ones_like(d)
    I2 = torch.eye(2, device=z.device, dtype=z.dtype)
    e1 = torch.stack([torch.stack([d, one]), torch.stack([zero, zero])])
    e2 = torch.stack([torch.stack([zero, zero]), torch.stack([one, d])])
    A = torch.exp(z)
    Ai = torch.exp(-z)
    lam_p = -torch.exp(-3.0 * z)
    lam_n = -torch.exp(3.0 * z)

    c_pows: dict[int, torch.Tensor] = {0: zero}
    if compiled.max_abs_power >= 1:
        cp, cn = Ai, A
        c_pows[1] = cp
        c_pows[-1] = cn
        lp_acc, ln_acc = lam_p, lam_n
        for p in range(2, compiled.max_abs_power + 1):
            cp = A * cp + lp_acc * Ai
            cn = Ai * cn + ln_acc * A
            c_pows[p] = cp
            c_pows[-p] = cn
            lp_acc = lp_acc * lam_p
            ln_acc = ln_acc * lam_n

    gen_ops2: dict[Tuple[int, int], torch.Tensor] = {}
    for lv in compiled.trie_levels:
        for _, slot, pwr, _ in lv:
            key = (slot, pwr)
            if key not in gen_ops2:
                ek = e1 if slot == 0 else e2
                gen_ops2[key] = torch.exp(float(pwr) * z) * I2 + c_pows[pwr] * ek

    w_mats2 = _eval_trie_indexed(compiled, I2, gen_ops2)
    tr_half = w_mats2[:, 0, 0] + w_mats2[:, 1, 1]
    qdim_32 = d * d * d - 2.0 * d
    raw_vec = qdim_32 * torch.exp(wf * z) + d * tr_half
    norm_vec = (raw_vec * (sgn * torch.exp(-3.0 * wf * z))) / d_safe
    return raw_vec, norm_vec


def _eval_general_trie(
    compiled: CompiledBraidBatch,
    num_strands: int,
    log_r: torch.Tensor,
    gamma: torch.Tensor,
    use_complex: bool,
    wf: torch.Tensor,
    sgn: torch.Tensor,
    z: torch.Tensor,
    q: torch.Tensor,
    inv_q: torch.Tensor,
    d_safe: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """General `m`-strand (`m >= 4`) prefix-trie evaluation with cached generator powers."""
    _, _, _, R, R_inv = build_uq_sl2_primitives(log_r, gamma, use_complex=use_complex)
    k1 = torch.stack([-q, -inv_q]).to(dtype=R.dtype)
    wq = k1
    for _ in range(num_strands - 1):
        wq = torch.kron(wq, k1)
    R_mat = R.reshape(4, 4)
    Ri_mat = R_inv.reshape(4, 4)
    dim = 1 << num_strands
    eye4 = torch.eye(4, device=R.device, dtype=R.dtype)
    r_pows: dict[int, torch.Tensor] = {0: eye4}
    cp, cn = eye4, eye4
    for p in range(1, compiled.max_abs_power + 1):
        cp = R_mat @ cp
        cn = Ri_mat @ cn
        r_pows[p] = cp
        r_pows[-p] = cn

    gen_ops: dict[Tuple[int, int], torch.Tensor] = {}
    for lv in compiled.trie_levels:
        for _, slot, pwr, _ in lv:
            k = (slot, pwr)
            if k not in gen_ops:
                gen_ops[k] = _embed_slot_op(r_pows[pwr], slot, num_strands)

    word_mats = _eval_trie_indexed(compiled, torch.eye(dim, device=R.device, dtype=R.dtype), gen_ops)
    raw_vec = (word_mats.diagonal(dim1=-2, dim2=-1) * wq.unsqueeze(0)).sum(dim=-1)
    norm_vec = (raw_vec * (sgn * torch.exp(-3.0 * wf * z))) / d_safe
    return raw_vec, norm_vec


def _pack_features(
    raw_m: torch.Tensor,
    norm_m: torch.Tensor,
    c_means: torch.Tensor,
    w_means: torch.Tensor,
    include_writhe_feature: bool,
) -> torch.Tensor:
    if torch.is_complex(raw_m):
        cols = [raw_m.real, raw_m.imag, norm_m.real, norm_m.imag, c_means]
    else:
        z0 = torch.zeros_like(raw_m)
        cols = [raw_m, z0, norm_m, z0, c_means]
    if include_writhe_feature:
        cols.append(w_means)
    return torch.stack(cols, dim=-1)


class KauffmanBraidReadout(nn.Module):
    """Differentiable Kauffman-bracket / Jones-polynomial readout over projected braids."""

    def __init__(
        self,
        out_dim: int,
        num_strands: int = 2,
        q_mode: TopoQMode = "unit_circle",
        q_init_r: float = 1.0,
        q_init_gamma: float = 0.7,
        hidden_dim: int = 32,
        include_writhe_feature: bool = False,
        include_head: bool = True,
        dtype: torch.dtype = torch.float64,
    ) -> None:
        super().__init__()
        if q_mode == "fixed_1":
            _init_q_params(self, 1.0, 0.0, "complex", learn_q=False, dtype=dtype)
        elif q_mode == "fixed_pi3":
            _init_q_params(self, 1.0, math.pi / 3.0, "unit_circle", learn_q=False, dtype=dtype)
        else:
            _init_q_params(self, q_init_r, q_init_gamma, q_mode, learn_q=True, dtype=dtype)

        self.q_mode = q_mode
        self.num_strands = num_strands
        self.include_writhe_feature = include_writhe_feature
        self.in_features = 6 if include_writhe_feature else 5
        self.head: Optional[nn.Module] = (
            nn.Sequential(
                nn.Linear(self.in_features, hidden_dim, dtype=dtype),
                nn.SiLU(),
                nn.Linear(hidden_dim, out_dim, dtype=dtype),
            )
            if include_head
            else None
        )
        self._base_q_mode = "complex" if q_mode in ("fixed_1", "complex") else q_mode

    @property
    def q(self) -> torch.Tensor:
        return _compute_q(self.log_r, self.gamma, self._base_q_mode)

    def forward_features(
        self,
        projected_batch: Sequence[Sequence[ProjectedBraid]] | CompiledBraidBatch,
    ) -> torch.Tensor:
        """Compute pooled topological feature vectors `(B, 5 or 6)` for a batch of multi-view braids."""
        compiled = (
            projected_batch
            if isinstance(projected_batch, CompiledBraidBatch)
            else compile_braid_batch(projected_batch, self.num_strands)
        )
        use_complex = self._base_q_mode != "real"
        z = 0.5 * (torch.complex(self.log_r, self.gamma) if use_complex else self.log_r)
        q = torch.exp(2.0 * z)
        inv_q = torch.exp(-2.0 * z)
        d = -(q + inv_q)
        d_safe = d + torch.where(d.abs() < 1e-8, torch.full_like(d, 1e-8), torch.zeros_like(d))

        B = compiled.batch_size
        U = len(compiled.unique_words)
        w_means = compiled.w_means.to(device=z.device, dtype=self.log_r.dtype)
        c_means = compiled.c_means.to(device=z.device, dtype=self.log_r.dtype)

        if U == 0:
            raw_m = torch.zeros(B, device=z.device, dtype=z.dtype)
            norm_m = torch.zeros(B, device=z.device, dtype=z.dtype)
        else:
            M = compiled.multiplicity.to(device=z.device, dtype=z.dtype)
            writhes_t = torch.tensor(compiled.word_writhes, device=z.device, dtype=torch.long)
            wf = writhes_t.to(dtype=self.log_r.dtype)
            sgn = torch.where((writhes_t & 1) == 0, torch.ones_like(wf), -torch.ones_like(wf))

            if self.num_strands == 2:
                raw_vec, norm_vec = _eval_2strand_closed_form(wf, sgn, z, d, d_safe)
            elif self.num_strands == 3:
                raw_vec, norm_vec = _eval_3strand_schur_weyl(compiled, wf, sgn, z, d, d_safe)
            else:
                raw_vec, norm_vec = _eval_general_trie(
                    compiled, self.num_strands, self.log_r, self.gamma,
                    use_complex, wf, sgn, z, q, inv_q, d_safe,
                )
            raw_m = M @ raw_vec
            norm_m = M @ norm_vec

        return _pack_features(raw_m, norm_m, c_means, w_means, self.include_writhe_feature)

    def forward_features_from_writhe(
        self,
        writhes: torch.Tensor,
        crossings: torch.Tensor,
    ) -> torch.Tensor:
        """Exact `O(1)` closed-form 2-strand Kauffman readout from `(writhes, crossings): (B, M)`."""
        if self.num_strands != 2:
            raise ValueError(
                f"forward_features_from_writhe requires num_strands=2, got {self.num_strands}."
            )
        use_complex = self._base_q_mode != "real"
        z = 0.5 * (torch.complex(self.log_r, self.gamma) if use_complex else self.log_r)
        d = -(torch.exp(2.0 * z) + torch.exp(-2.0 * z))
        d_safe = d + torch.where(d.abs() < 1e-8, torch.full_like(d, 1e-8), torch.zeros_like(d))

        w_long = writhes.to(device=z.device, dtype=torch.long)
        wf = w_long.to(dtype=self.log_r.dtype)
        sgn = torch.where((w_long & 1) == 0, torch.ones_like(wf), -torch.ones_like(wf))

        raw_vec, norm_vec = _eval_2strand_closed_form(wf, sgn, z, d, d_safe)
        raw_m = raw_vec.mean(dim=-1)
        norm_m = norm_vec.mean(dim=-1)
        c_means = crossings.to(device=z.device, dtype=self.log_r.dtype).mean(dim=-1)
        w_means = wf.mean(dim=-1)
        return _pack_features(raw_m, norm_m, c_means, w_means, self.include_writhe_feature)

    def forward_curves_2strand(
        self,
        curves: torch.Tensor,
        directions: torch.Tensor,
        closed: bool = False,
        eps: float = 1e-9,
        frames: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    ) -> torch.Tensor:
        """End-to-end vectorized 2-strand curve projection + Kauffman feature readout."""
        writhes, crossings = encode_curves_2strand_writhe_batch(
            curves, directions, closed=closed, eps=eps, frames=frames
        )
        return self.forward_features_from_writhe(writhes, crossings)

    def forward(self, projected_batch: Sequence[Sequence[ProjectedBraid]]) -> torch.Tensor:
        return self.head(self.forward_features(projected_batch))
