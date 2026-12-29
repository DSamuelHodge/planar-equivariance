"""Tests for PyTorch 2 ExportedProgram (.pt2) and ONNX export parity."""

from pathlib import Path

import pytest
import torch

from planar_eq.domains.cfd import InvariantGatedPlanarClosure, sample_incompressible_flow_gradients
from planar_eq.core.export import export_onnx, export_pt2


def test_pt2_export_parity(tmp_path: Path):
    torch.manual_seed(0)
    model = InvariantGatedPlanarClosure(realizable=True).eval()
    S, Omega = sample_incompressible_flow_gradients(8, seed=1)

    out_path = export_pt2(model, (S, Omega), tmp_path / "tbnn.pt2", dynamic_batch=True)
    loaded = torch.export.load(str(out_path)).module()

    # Test with a different batch size to confirm dynamic batching works
    S2, Omega2 = sample_incompressible_flow_gradients(16, seed=2)
    with torch.no_grad():
        ref = model(S2, Omega2)
        got = loaded(S2, Omega2)
    assert torch.allclose(ref, got, atol=1e-6)


def test_onnx_export_parity(tmp_path: Path):
    pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")

    torch.manual_seed(0)
    model = InvariantGatedPlanarClosure(realizable=False).eval()
    S, Omega = sample_incompressible_flow_gradients(4, seed=1)

    onnx_path = export_onnx(model, (S, Omega), tmp_path / "tbnn.onnx")
    sess = ort.InferenceSession(str(onnx_path))

    S2, Omega2 = sample_incompressible_flow_gradients(12, seed=2)
    with torch.no_grad():
        ref = model(S2, Omega2).numpy()
    got = sess.run(None, {"S": S2.numpy(), "Omega": Omega2.numpy()})[0]
    assert torch.allclose(torch.from_numpy(ref), torch.from_numpy(got), atol=1e-5)
