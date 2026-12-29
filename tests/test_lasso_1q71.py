"""Unit tests for the real PDB 1Q71 (Microcin J25) lasso-peptide guardrail benchmark."""

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "benchmarks") not in sys.path:
    sys.path.insert(0, str(ROOT / "benchmarks"))

from exp_lasso_1q71 import (  # noqa: E402
    N_RING,
    N_TOTAL,
    PDB_CACHE,
    _make_hinged_decoy,
    evaluate_1q71_oracle,
    load_1q71_nmr_models,
)


@pytest.mark.skipif(not PDB_CACHE.exists(), reason="1Q71.pdb not cached locally")
def test_1q71_all_20_real_nmr_models_pass_oracle():
    models, labels = load_1q71_nmr_models(download=False)
    assert models.shape == (20, N_TOTAL, 3)
    assert len(labels) == 21
    assert labels[0] == "GLY1" and labels[7] == "GLU8" and labels[-1] == "GLY21"

    for i in range(models.shape[0]):
        info = evaluate_1q71_oracle(models[i])
        assert info["category"] == "valid_threaded", f"Model {i+1} failed oracle: {info}"
        assert info["pierce_count"] == 1
        assert info["min_tail_ring_dist"] >= 3.0
        assert 5.5 <= info["ring_gap"] <= 6.0


@pytest.mark.skipif(not PDB_CACHE.exists(), reason="1Q71.pdb not cached locally")
def test_1q71_hinged_decoys_preserve_real_bond_lengths():
    models, _ = load_1q71_nmr_models(download=False)
    m0 = models[0]
    true_ring_bonds = (m0[1:N_RING] - m0[: N_RING - 1]).norm(dim=-1)
    true_tail_bonds = (m0[N_RING + 1 :] - m0[N_RING:-1]).norm(dim=-1)

    rng = torch.Generator().manual_seed(9)
    for kind in ("unthreaded", "self_piercing_clash"):
        decoy = None
        for _ in range(15):
            decoy = _make_hinged_decoy(m0, kind, rng)
            if decoy is not None:
                break
        assert decoy is not None, f"Failed to generate '{kind}' decoy from 1Q71"
        assert evaluate_1q71_oracle(decoy)["category"] == kind
        ring_bonds = (decoy[1:N_RING] - decoy[: N_RING - 1]).norm(dim=-1)
        tail_bonds = (decoy[N_RING + 1 :] - decoy[N_RING:-1]).norm(dim=-1)
        # Rigid hinge preserves real 3.80 Å Cα-Cα bonds up to 0.06 Å jitter
        assert (ring_bonds - true_ring_bonds).abs().mean().item() < 0.15
        assert (tail_bonds - true_tail_bonds).abs().mean().item() < 0.15
