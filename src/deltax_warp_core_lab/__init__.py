"""Public, non-actuating DeltaX Warp Core research diagnostics."""

from .alcubierre import (
    SampleConfig,
    canonical_sha256,
    eulerian_energy_density_j_m3,
    sample_summary,
    shape_derivative_per_m,
    shape_function,
)

__all__ = [
    "SampleConfig",
    "canonical_sha256",
    "eulerian_energy_density_j_m3",
    "sample_summary",
    "shape_derivative_per_m",
    "shape_function",
]

__version__ = "0.2.0"
