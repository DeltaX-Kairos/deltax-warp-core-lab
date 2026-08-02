from __future__ import annotations

import json
import math
import unittest
from pathlib import Path

import numpy as np

import hypothesis_navigation_v0_1 as experiment


HERE = Path(__file__).resolve().parent
ARTIFACT = HERE / "result_hypothesis_navigation_v0_1.json"
FREEZE = HERE / "PRE_EVALUATION_FREEZE_V0_1.json"


class RecordingDevelopmentVerifier(experiment.PublicWarpaxVerifier):
    def __init__(self) -> None:
        super().__init__()
        self.observed_case_tokens: set[str] = set()

    def observe(
        self, case: experiment.MetricCase, probe_id: str
    ) -> experiment.ProbeObservation:
        self.observed_case_tokens.add(case.case_id)
        return super().observe(case, probe_id)


class HypothesisNavigationDevelopmentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        # Development-only setup.  It intentionally never calls run_experiment
        # and the recording verifier lets a test prove no EVAL token was read.
        cls.verifier = RecordingDevelopmentVerifier()
        cls.library = experiment.ReferenceLibrary(cls.verifier)
        cls.thresholds, cls.development = experiment.calibrate_thresholds(
            cls.verifier, cls.library
        )

    def test_case_catalogs_are_closed_and_ood_families_are_disjoint(self) -> None:
        experiment._validate_case_catalogs()
        groups = [
            {case.case_id for case in experiment.REFERENCE_CASES},
            {case.case_id for case in experiment.DEVELOPMENT_VALIDATION_CASES},
            {case.case_id for case in experiment.EVALUATION_CASES},
        ]
        self.assertFalse(groups[0] & groups[1])
        self.assertFalse(groups[0] & groups[2])
        self.assertFalse(groups[1] & groups[2])
        dev_ood = {
            case.model_kind
            for case in experiment.DEVELOPMENT_VALIDATION_CASES
            if case.expected_decision == experiment.NONE_FAMILY
        }
        eval_ood = {
            case.model_kind
            for case in experiment.EVALUATION_CASES
            if case.expected_decision == experiment.NONE_FAMILY
        }
        self.assertEqual(dev_ood, {"garattini", "warpshell"})
        self.assertEqual(eval_ood, {"lentz", "van_den_broeck"})
        self.assertFalse(dev_ood & eval_ood)

    def test_development_preflight_never_observed_an_evaluation_case(self) -> None:
        evaluation_tokens = {case.case_id for case in experiment.EVALUATION_CASES}
        self.assertFalse(self.verifier.observed_case_tokens & evaluation_tokens)
        self.assertTrue(self.verifier.observed_case_tokens)

    def test_probe_catalog_is_invariant_only_and_costed(self) -> None:
        self.assertEqual(len(experiment.PROBES), 7)
        self.assertEqual(set(experiment.PROBES), set(experiment.PROBE_COSTS))
        self.assertFalse(any("metric" in probe for probe in experiment.PROBES))
        self.assertTrue(all(cost > 0 for cost in experiment.PROBE_COSTS.values()))

    def test_gaussian_evidence_includes_variance_and_normalization(self) -> None:
        probe = "axis_wall_curvature"
        case = experiment.DEVELOPMENT_VALIDATION_CASES[2]
        observation = self.verifier.observe(case, probe)
        scores, distances = self.library.evidence(probe, observation)
        model = self.library.models[probe]
        row = self.library.standardized_observation(probe, observation)
        family = experiment.KNOWN_FAMILIES[2]
        residual = row - model.family_mean[family]
        variance = model.family_variance[family]
        expected_distance = float(np.mean((residual**2) / variance))
        expected_score = -0.5 * float(np.sum(
            (residual**2) / variance + np.log(2.0 * math.pi * variance)
        ))
        self.assertAlmostEqual(distances[2], expected_distance)
        self.assertAlmostEqual(scores[2], expected_score)

    def test_development_thresholds_cover_every_method(self) -> None:
        expected = set(experiment.METHODS) | {"full_probe_oracle"}
        self.assertEqual(set(self.thresholds), expected)
        self.assertEqual(set(self.development), expected)
        for threshold in self.thresholds.values():
            self.assertTrue(math.isfinite(threshold))

    def test_active_baseline_and_deltax_receive_same_acquisition_scores(self) -> None:
        weights = np.asarray([0.08, 0.17, 0.40, 0.23, 0.12])
        used = {"far_curvature"}
        bayes = experiment._select_probe(
            "bayes_active", 3, 1, weights, used, self.library
        )
        delta = experiment._select_probe(
            "deltax_recurrent", 3, 1, weights, used, self.library
        )
        self.assertEqual(bayes, delta)

    def test_random_panel_is_neutral_deterministic_and_varied(self) -> None:
        first = [experiment._random_order(4, seed) for seed in experiment.RANDOM_REPLICATES]
        second = [experiment._random_order(4, seed) for seed in experiment.RANDOM_REPLICATES]
        self.assertEqual(first, second)
        self.assertGreaterEqual(len({tuple(order) for order in first}), 3)

    def test_lambda_gate_is_noncompensatory(self) -> None:
        allowed = experiment._lambda_eligibility(
            "inner_curvature", set(), 0, experiment.PROBE_BUDGET
        )
        duplicate = experiment._lambda_eligibility(
            "inner_curvature", {"inner_curvature"}, 1, experiment.PROBE_BUDGET
        )
        over_budget = experiment._lambda_eligibility(
            "inner_curvature", set(), experiment.PROBE_BUDGET,
            experiment.PROBE_BUDGET,
        )
        self.assertTrue(allowed["eligible"])
        self.assertFalse(duplicate["eligible"])
        self.assertFalse(over_budget["eligible"])

    def test_development_traces_are_hash_chained_and_updates_recompute(self) -> None:
        case = experiment.DEVELOPMENT_VALIDATION_CASES[3]
        for method in (
            "bayes_active",
            "deltax_recurrent",
            "deltax_fixed_probes",
            "deltax_no_consequence_memory",
        ):
            row = experiment.run_case(
                case, method, self.verifier, self.library,
                self.thresholds[method], case_ordinal=3,
            )
            self.assertEqual(
                experiment._validate_trace(row, method, self.library), []
            )
            self.assertEqual(len(row["probes_used"]), experiment.PROBE_BUDGET)
            self.assertEqual(len(set(row["probes_used"])), experiment.PROBE_BUDGET)

    def test_no_consequence_memory_really_resets_outcome_state(self) -> None:
        method = "deltax_no_consequence_memory"
        row = experiment.run_case(
            experiment.DEVELOPMENT_VALIDATION_CASES[4], method,
            self.verifier, self.library, self.thresholds[method], case_ordinal=4,
        )
        expected = 1.0 / len(experiment.KNOWN_FAMILIES)
        for transition in row["transitions"]:
            prior = experiment._event_payload(transition, "prior_field")["weights"]
            self.assertTrue(all(abs(value - expected) < 1e-12 for value in prior.values()))
        self.assertEqual(row["fit_evidence_probe_count"], 1)

    def test_wrong_budget_is_rejected_before_a_verifier_call(self) -> None:
        before = set(self.verifier.observed_case_tokens)
        with self.assertRaises(ValueError):
            experiment.run_case(
                experiment.DEVELOPMENT_VALIDATION_CASES[0],
                "deltax_recurrent", self.verifier, self.library, None,
                case_ordinal=0, budget=3,
            )
        self.assertEqual(before, self.verifier.observed_case_tokens)

    def test_core_evaluation_rejects_an_unfrozen_manifest(self) -> None:
        with self.assertRaises(RuntimeError):
            experiment.run_experiment({}, attempt_id="not-an-active-attempt")

    def test_invalid_trace_has_fail_closed_disposition_precedence(self) -> None:
        aggregates = {
            method: {
                "macro_class_accuracy": 1.0,
                "out_of_grammar_false_selection_count": 0,
                "trace_failures": {},
                "maximum_component_correction": 0.0,
            }
            for method in experiment.METHODS
        }
        aggregates["uniform_bayes"]["trace_failures"] = {
            "DEV-X": ["semantic_failure"]
        }
        self.assertEqual(
            experiment._disposition(aggregates),
            "invalid_experiment_trace_or_bound_failure",
        )

    def test_runtime_is_bound_to_clean_public_checkout(self) -> None:
        provenance = experiment.runtime_provenance()
        self.assertTrue(provenance["warpax_repository_clean"])
        self.assertIn("/deltax_public_benchmarks/warpax/src/warpax/", provenance["warpax_import_path"])
        self.assertEqual(provenance["jax_backend"], "cpu")

    def test_freeze_manifest_if_present(self) -> None:
        if not FREEZE.exists():
            self.skipTest("pre-evaluation freeze has not been created")
        manifest = json.loads(FREEZE.read_text(encoding="utf-8"))
        experiment.validate_freeze_manifest(manifest)

    def test_existing_artifact_is_read_only_validated_not_regenerated(self) -> None:
        if not ARTIFACT.exists():
            self.skipTest("evaluation artifact does not yet exist")
        result = json.loads(ARTIFACT.read_text(encoding="utf-8"))
        self.assertTrue(experiment.verify_result_hash(result))
        for method, rows in result["evaluation"].items():
            for row in rows:
                self.assertEqual(
                    experiment._validate_trace(row, method, self.library), []
                )


if __name__ == "__main__":
    unittest.main(verbosity=2)
