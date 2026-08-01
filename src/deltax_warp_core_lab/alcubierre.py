"""Small analytic diagnostics for the Alcubierre metric.

This module is not a numerical-relativity solver. It evaluates closed-form
reference expressions on a Cartesian sample grid and performs no temporal
evolution, optimization, physical control, or actuation.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from typing import Any

SPEED_OF_LIGHT_M_S = 299_792_458.0
GRAVITATIONAL_CONSTANT_M3_KG_S2 = 6.67430e-11
DISPOSITION = "analytic_reference_only_no_physical_or_dynamic_claim"


@dataclass(frozen=True, slots=True)
class SampleConfig:
    """Bounded inputs for a cubic Cartesian reference sample."""

    velocity_c: float = 0.5
    bubble_radius_m: float = 5.0
    sigma_per_m: float = 0.5
    spatial_half_width_m: float = 12.0
    grid_points_per_axis: int = 17

    def __post_init__(self) -> None:
        numeric = {
            "velocity_c": self.velocity_c,
            "bubble_radius_m": self.bubble_radius_m,
            "sigma_per_m": self.sigma_per_m,
            "spatial_half_width_m": self.spatial_half_width_m,
        }
        for name, value in numeric.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"{name} must be numeric")
            if not math.isfinite(float(value)):
                raise ValueError(f"{name} must be finite")
        if not 0.0 <= float(self.velocity_c) <= 1.0:
            raise ValueError("velocity_c must be in [0, 1] for this public baseline")
        if self.bubble_radius_m <= 0.0:
            raise ValueError("bubble_radius_m must be positive")
        if self.sigma_per_m <= 0.0:
            raise ValueError("sigma_per_m must be positive")
        if self.spatial_half_width_m <= self.bubble_radius_m:
            raise ValueError("spatial_half_width_m must exceed bubble_radius_m")
        if (
            isinstance(self.grid_points_per_axis, bool)
            or not isinstance(self.grid_points_per_axis, int)
            or self.grid_points_per_axis < 5
            or self.grid_points_per_axis > 129
            or self.grid_points_per_axis % 2 == 0
        ):
            raise ValueError(
                "grid_points_per_axis must be an odd integer from 5 through 129"
            )


def _sech_squared(value: float) -> float:
    """Return sech(value)^2 without overflowing for large magnitudes."""

    magnitude = abs(value)
    if magnitude > 350.0:
        return 0.0
    inverse_cosh = 1.0 / math.cosh(value)
    return inverse_cosh * inverse_cosh


def shape_function(radius_m: float, bubble_radius_m: float, sigma_per_m: float) -> float:
    """Evaluate the standard smooth top-hat shape function."""

    if radius_m < 0.0:
        raise ValueError("radius_m must be non-negative")
    if bubble_radius_m <= 0.0 or sigma_per_m <= 0.0:
        raise ValueError("bubble_radius_m and sigma_per_m must be positive")
    denominator = 2.0 * math.tanh(sigma_per_m * bubble_radius_m)
    return (
        math.tanh(sigma_per_m * (radius_m + bubble_radius_m))
        - math.tanh(sigma_per_m * (radius_m - bubble_radius_m))
    ) / denominator


def shape_derivative_per_m(
    radius_m: float,
    bubble_radius_m: float,
    sigma_per_m: float,
) -> float:
    """Evaluate the radial derivative of :func:`shape_function`."""

    if radius_m < 0.0:
        raise ValueError("radius_m must be non-negative")
    if bubble_radius_m <= 0.0 or sigma_per_m <= 0.0:
        raise ValueError("bubble_radius_m and sigma_per_m must be positive")
    denominator = 2.0 * math.tanh(sigma_per_m * bubble_radius_m)
    return sigma_per_m * (
        _sech_squared(sigma_per_m * (radius_m + bubble_radius_m))
        - _sech_squared(sigma_per_m * (radius_m - bubble_radius_m))
    ) / denominator


def eulerian_energy_density_j_m3(
    x_m: float,
    y_m: float,
    z_m: float,
    *,
    velocity_c: float,
    bubble_radius_m: float,
    sigma_per_m: float,
) -> float:
    """Return the analytic Eulerian energy-density reference diagnostic.

    ``velocity_c`` is dimensionless. The result describes a property required
    by the declared metric under the stated assumptions; it is not generated
    or measured energy.
    """

    if not 0.0 <= velocity_c <= 1.0:
        raise ValueError("velocity_c must be in [0, 1] for this public baseline")
    radius_squared = x_m * x_m + y_m * y_m + z_m * z_m
    if radius_squared == 0.0:
        return 0.0
    radius_m = math.sqrt(radius_squared)
    transverse_fraction = (y_m * y_m + z_m * z_m) / radius_squared
    derivative = shape_derivative_per_m(
        radius_m,
        bubble_radius_m,
        sigma_per_m,
    )
    scale = SPEED_OF_LIGHT_M_S**4 / (
        32.0 * math.pi * GRAVITATIONAL_CONSTANT_M3_KG_S2
    )
    return -scale * velocity_c**2 * derivative**2 * transverse_fraction


def canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


def sample_summary(config: SampleConfig) -> dict[str, Any]:
    """Evaluate a bounded cubic grid and return a deterministic summary."""

    count = config.grid_points_per_axis
    spacing_m = 2.0 * config.spatial_half_width_m / (count - 1)
    coordinates = [
        -config.spatial_half_width_m + index * spacing_m
        for index in range(count)
    ]
    minimum = 0.0
    negative_sum = 0.0
    negative_points = 0
    finite = True

    for x_m in coordinates:
        for y_m in coordinates:
            for z_m in coordinates:
                density = eulerian_energy_density_j_m3(
                    x_m,
                    y_m,
                    z_m,
                    velocity_c=config.velocity_c,
                    bubble_radius_m=config.bubble_radius_m,
                    sigma_per_m=config.sigma_per_m,
                )
                finite = finite and math.isfinite(density)
                minimum = min(minimum, density)
                if density < 0.0:
                    negative_points += 1
                    negative_sum += -density

    payload: dict[str, Any] = {
        "schema_version": "0.1",
        "model": "alcubierre_analytic_eulerian_energy_density_reference",
        "evidence_class": "analytic_sampled",
        "configuration": asdict(config),
        "grid": {
            "spacing_m": spacing_m,
            "sample_count": count**3,
        },
        "diagnostics": {
            "all_outputs_finite": finite,
            "minimum_energy_density_j_m3": minimum,
            "negative_sample_count": negative_points,
            "riemann_sum_negative_magnitude_j": negative_sum * spacing_m**3,
        },
        "claim_boundary": {
            "disposition": DISPOSITION,
            "einstein_time_evolution": False,
            "physical_realizability": False,
            "negative_energy_generation": False,
            "propulsion": False,
            "actuation": False,
        },
    }
    payload["result_sha256"] = canonical_sha256(payload)
    return payload
