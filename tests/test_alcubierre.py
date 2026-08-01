import json
import math
import tempfile
import unittest
from pathlib import Path

from deltax_warp_core_lab.alcubierre import (
    SampleConfig,
    canonical_sha256,
    eulerian_energy_density_j_m3,
    sample_summary,
    shape_derivative_per_m,
    shape_function,
)
from deltax_warp_core_lab.cli import main


class AlcubierreReferenceTests(unittest.TestCase):
    def test_shape_is_normalized_at_center_and_matches_wall_formula(self):
        self.assertAlmostEqual(shape_function(0.0, 5.0, 0.5), 1.0)
        expected_wall = math.tanh(2.0 * 0.5 * 5.0) / (
            2.0 * math.tanh(0.5 * 5.0)
        )
        self.assertAlmostEqual(
            shape_function(5.0, 5.0, 0.5),
            expected_wall,
        )

    def test_analytic_derivative_matches_centered_difference(self):
        radius = 4.2
        step = 1e-5
        finite_difference = (
            shape_function(radius + step, 5.0, 0.5)
            - shape_function(radius - step, 5.0, 0.5)
        ) / (2.0 * step)
        self.assertAlmostEqual(
            shape_derivative_per_m(radius, 5.0, 0.5),
            finite_difference,
            places=9,
        )

    def test_density_is_zero_on_direction_of_motion_and_negative_off_axis(self):
        on_axis = eulerian_energy_density_j_m3(
            5.0, 0.0, 0.0,
            velocity_c=0.5,
            bubble_radius_m=5.0,
            sigma_per_m=0.5,
        )
        off_axis = eulerian_energy_density_j_m3(
            0.0, 5.0, 0.0,
            velocity_c=0.5,
            bubble_radius_m=5.0,
            sigma_per_m=0.5,
        )
        self.assertEqual(on_axis, 0.0)
        self.assertLess(off_axis, 0.0)
        self.assertTrue(math.isfinite(off_axis))

    def test_density_has_reflection_symmetry(self):
        arguments = {
            "velocity_c": 0.5,
            "bubble_radius_m": 5.0,
            "sigma_per_m": 0.5,
        }
        reference = eulerian_energy_density_j_m3(1.0, 4.0, 2.0, **arguments)
        self.assertEqual(
            reference,
            eulerian_energy_density_j_m3(-1.0, -4.0, -2.0, **arguments),
        )
        self.assertEqual(
            reference,
            eulerian_energy_density_j_m3(1.0, 2.0, 4.0, **arguments),
        )

    def test_summary_is_deterministic_and_self_identifying(self):
        config = SampleConfig(grid_points_per_axis=7)
        first = sample_summary(config)
        second = sample_summary(config)
        self.assertEqual(first, second)
        digest = first.pop("result_sha256")
        self.assertEqual(digest, canonical_sha256(first))
        self.assertTrue(first["diagnostics"]["all_outputs_finite"])
        self.assertFalse(first["claim_boundary"]["propulsion"])

    def test_config_fails_closed_outside_public_bounds(self):
        with self.assertRaises(ValueError):
            SampleConfig(velocity_c=1.1)
        with self.assertRaises(ValueError):
            SampleConfig(grid_points_per_axis=6)
        with self.assertRaises(ValueError):
            SampleConfig(spatial_half_width_m=4.0)

    def test_cli_writes_declared_json(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config_path = root / "config.json"
            output_path = root / "result.json"
            config_path.write_text(
                json.dumps(
                    {
                        "velocity_c": 0.5,
                        "bubble_radius_m": 5.0,
                        "sigma_per_m": 0.5,
                        "spatial_half_width_m": 12.0,
                        "grid_points_per_axis": 7,
                    }
                ),
                encoding="utf-8",
            )
            self.assertEqual(
                main(["sample", "--config", str(config_path), "--output", str(output_path)]),
                0,
            )
            result = json.loads(output_path.read_text(encoding="utf-8"))
            self.assertEqual(result["evidence_class"], "analytic_sampled")


if __name__ == "__main__":
    unittest.main()
