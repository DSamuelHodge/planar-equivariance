"""CFD turbulence modeling utilities built on matrix-free O(3) planar layers."""

from planar_eq.cfd.dataset import (
    McConkeyTurbulenceDataset,
    nonlinear_pope_target,
    sample_incompressible_flow_gradients,
)
from planar_eq.cfd.realizability import (
    project_realizable,
    project_symmetric_traceless,
    realizability_metrics,
)
from planar_eq.cfd.tbnn import InvariantGatedPlanarClosure

__all__ = [
    "InvariantGatedPlanarClosure",
    "McConkeyTurbulenceDataset",
    "nonlinear_pope_target",
    "project_realizable",
    "project_symmetric_traceless",
    "realizability_metrics",
    "sample_incompressible_flow_gradients",
]
