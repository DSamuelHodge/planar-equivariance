"""CFD turbulence modeling utilities built on matrix-free O(3) planar layers."""

from planar_eq.domains.cfd.dataset import (
    McConkeyTurbulenceDataset,
    nonlinear_pope_target,
    sample_incompressible_flow_gradients,
)
from planar_eq.domains.cfd.realizability import (
    project_realizable,
    project_symmetric_traceless,
    realizability_metrics,
)
from planar_eq.domains.cfd.tbnn import InvariantGatedPlanarClosure

__all__ = [
    "InvariantGatedPlanarClosure",
    "McConkeyTurbulenceDataset",
    "nonlinear_pope_target",
    "project_realizable",
    "project_symmetric_traceless",
    "realizability_metrics",
    "sample_incompressible_flow_gradients",
]
