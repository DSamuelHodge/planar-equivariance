"""Export utilities (PyTorch ExportedProgram `.pt2` / ONNX) for CFD solver deployment."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple, Union

import torch
import torch.nn as nn


def export_pt2(
    model: nn.Module,
    example_inputs: Tuple[torch.Tensor, ...],
    output_path: Union[str, Path],
    dynamic_batch: bool = True,
) -> Path:
    """Export a model as a PyTorch 2 `ExportedProgram` (`.pt2`) for AOTInductor / C++ deployment."""
    model_eval = model.eval()
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    dynamic_shapes = None
    if dynamic_batch:
        batch = torch.export.Dim("batch", min=1)
        dynamic_shapes = tuple({0: batch} for _ in example_inputs)
    with torch.no_grad():
        ep = torch.export.export(model_eval, example_inputs, dynamic_shapes=dynamic_shapes)
        torch.export.save(ep, str(path))
    return path


def export_onnx(
    model: nn.Module,
    example_inputs: Union[torch.Tensor, Tuple[torch.Tensor, ...]],
    output_path: Union[str, Path],
    opset_version: int = 17,
    input_names: Tuple[str, ...] = ("S", "Omega"),
    output_names: Tuple[str, ...] = ("b",),
    dynamic_batch: bool = True,
) -> Path:
    """Export a model to ONNX format."""
    model_eval = model.eval()
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    dynamic_axes = None
    if dynamic_batch:
        dynamic_axes = {name: {0: "batch"} for name in (*input_names, *output_names)}
    with torch.no_grad():
        torch.onnx.export(
            model_eval,
            example_inputs,
            str(path),
            opset_version=opset_version,
            input_names=list(input_names),
            output_names=list(output_names),
            dynamic_axes=dynamic_axes,
            dynamo=False,
        )
    return path
