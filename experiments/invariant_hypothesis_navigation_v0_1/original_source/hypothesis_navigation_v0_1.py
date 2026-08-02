"""Invariant-probe spacetime hypothesis-navigation pilot.

This isolated sidecar asks whether bounded recurrent evidence updates help a
policy navigate a small, explicit field of numerical spacetime hypotheses.
The public warpax checkout is an external-to-policy verifier.  It is also used
to build the reference library, so this is same-instrument held-out
generalization, not an independent confirmation of general relativity.

Evaluation is intentionally unavailable from this module's command line.  The
one-shot ``execute_once_v0_1.py`` runner verifies the pre-evaluation freeze,
creates an attempt ledger, and then calls :func:`run_experiment` once.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import math
import os
import platform
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import warpax

from warpax.benchmarks import AlcubierreMetric, MinkowskiMetric, SchwarzschildMetric
from warpax.energy_conditions import compute_eulerian_ec, verify_point
from warpax.geometry import compute_curvature_chain, kretschmann_scalar
from warpax.metrics import (
    GarattiniMetric,
    LentzMetric,
    NatarioMetric,
    RodalMetric,
    VanDenBroeckMetric,
    WarpShellMetric,
)


HERE = Path(__file__).resolve().parent
PROTOCOL = HERE / "PROTOCOL_V0_1.md"
FREEZE_MANIFEST = HERE / "PRE_EVALUATION_FREEZE_V0_1.json"
DEFAULT_OUTPUT = HERE / "result_hypothesis_navigation_v0_1.json"
ATTEMPT_LEDGER = HERE / "evaluation_attempt_v0_1.jsonl"
EXECUTION_CLAIM = HERE / "evaluation_execution_claim_v0_1.json"
WARPAX_REPOSITORY = HERE.parent / "warpax"

SCHEMA_VERSION = "0.1"
RESULT_KIND = "deltax_invariant_spacetime_hypothesis_pilot"
NONE_FAMILY = "none_of_the_known_families"
OOD_TRUTH = "out_of_grammar"
KNOWN_FAMILIES = (
    "minkowski",
    "schwarzschild",
    "alcubierre",
    "natario",
    "rodal",
)

PROBE_BUDGET = 4
BETA_COMPONENT_BOUND = 1.0
VARIANCE_FLOOR = 0.20**2
SCORE_FLOOR = -1_000_000.0
ROBUST_EC_N_STARTS = 4
GLOBAL_RANDOM_SEED = 641_037
RANDOM_REPLICATES = tuple(range(5))
GENESIS_EVENT_SHA256 = "0" * 64

POINTS = {
    "inner": np.array([0.0, 0.55, 0.20, 0.0], dtype=float),
    "axis_wall": np.array([0.0, 1.00, 0.25, 0.0], dtype=float),
    "offaxis_wall": np.array([0.0, 0.75, 0.75, 0.0], dtype=float),
    "far": np.array([0.0, 2.00, 0.40, 0.0], dtype=float),
}

# Raw coordinate components are deliberately excluded.  Every eligible probe
# is an invariant contraction or an energy-condition diagnostic.
CURVATURE_PROBES = {
    "inner_curvature": "inner",
    "axis_wall_curvature": "axis_wall",
    "offaxis_wall_curvature": "offaxis_wall",
    "far_curvature": "far",
}
EULERIAN_PROBES = {
    "axis_wall_eulerian_ec": "axis_wall",
    "offaxis_wall_eulerian_ec": "offaxis_wall",
}
ROBUST_PROBES = {"axis_wall_robust_ec": "axis_wall"}
PROBES = tuple(CURVATURE_PROBES) + tuple(EULERIAN_PROBES) + tuple(ROBUST_PROBES)
PROBE_POINTS = CURVATURE_PROBES | EULERIAN_PROBES | ROBUST_PROBES
PROBE_COSTS = {
    "inner_curvature": 2,
    "axis_wall_curvature": 2,
    "offaxis_wall_curvature": 2,
    "far_curvature": 2,
    "axis_wall_eulerian_ec": 3,
    "offaxis_wall_eulerian_ec": 3,
    "axis_wall_robust_ec": 6,
}
FIXED_PROBE_ORDER = (
    "inner_curvature",
    "axis_wall_curvature",
    "offaxis_wall_curvature",
    "axis_wall_eulerian_ec",
)

RANDOM_METHODS = tuple(f"random_bayes_s{seed}" for seed in RANDOM_REPLICATES)
METHODS = (
    "uniform_bayes",
    *RANDOM_METHODS,
    "greedy_top_two",
    "bayes_active",
    "deltax_recurrent",
    "deltax_fixed_probes",
    "deltax_no_consequence_memory",
)
ORDINARY_BASELINES = (
    "uniform_bayes",
    *RANDOM_METHODS,
    "greedy_top_two",
    "bayes_active",
)
DELTA_METHODS = (
    "deltax_recurrent",
    "deltax_fixed_probes",
    "deltax_no_consequence_memory",
)
TRACE_STAGES = (
    "prior_field",
    "candidate_probe_scores",
    "selected_probe",
    "lambda_eligibility",
    "pre_outcome_prediction_commitment",
    "raw_verifier_observation",
    "evidence_scores",
    "beta_correction",
    "successor_field",
)


@dataclass(frozen=True)
class MetricCase:
    case_id: str
    truth_family: str
    model_kind: str
    parameters: dict[str, Any]

    @property
    def expected_decision(self) -> str:
        if self.truth_family in KNOWN_FAMILIES:
            return self.truth_family
        if self.truth_family == OOD_TRUTH:
            return NONE_FAMILY
        raise ValueError(f"invalid truth family: {self.truth_family}")


def _case(
    case_id: str,
    family: str,
    model_kind: str | None = None,
    **parameters: Any,
) -> MetricCase:
    return MetricCase(case_id, family, model_kind or family, dict(parameters))


REFERENCE_CASES = (
    _case("REF-MINK-01", "minkowski"),
    _case("REF-SCHW-012", "schwarzschild", M=0.12),
    _case("REF-SCHW-018", "schwarzschild", M=0.18),
    _case("REF-SCHW-024", "schwarzschild", M=0.24),
    _case("REF-ALC-025", "alcubierre", v_s=0.25, R=1.0, sigma=5.5),
    _case("REF-ALC-045", "alcubierre", v_s=0.45, R=1.0, sigma=7.0),
    _case("REF-ALC-065", "alcubierre", v_s=0.65, R=1.0, sigma=8.5),
    _case("REF-NAT-025", "natario", v_s=0.25, R=1.0, sigma=5.5),
    _case("REF-NAT-045", "natario", v_s=0.45, R=1.0, sigma=7.0),
    _case("REF-NAT-065", "natario", v_s=0.65, R=1.0, sigma=8.5),
    _case("REF-ROD-025", "rodal", v_s=0.25, R=1.0, sigma=0.06),
    _case("REF-ROD-045", "rodal", v_s=0.45, R=1.0, sigma=0.10),
    _case("REF-ROD-065", "rodal", v_s=0.65, R=1.0, sigma=0.14),
)

# Development OOD families are Garattini and WarpShell only.  Evaluation OOD
# uses Lentz-L1 and Van Den Broeck only, so rejection calibration cannot see an
# evaluation unknown family.
DEVELOPMENT_VALIDATION_CASES = (
    _case("DEV-001", "minkowski"),
    _case("DEV-002", "schwarzschild", M=0.20),
    _case("DEV-003", "alcubierre", v_s=0.52, R=1.0, sigma=6.5),
    _case("DEV-004", "natario", v_s=0.52, R=1.0, sigma=6.5),
    _case("DEV-005", "rodal", v_s=0.52, R=1.0, sigma=0.11),
    _case(
        "DEV-006", "alcubierre", "lentz",
        v_s=0.48, R=1.0, sigma=6.8, distance="L2",
    ),
    _case(
        "DEV-007", OOD_TRUTH, "garattini",
        v_s=0.32, R=1.0, sigma=5.8, H=0.08, t0=0.0,
    ),
    _case(
        "DEV-008", OOD_TRUTH, "garattini",
        v_s=0.40, R=1.0, sigma=7.2, H=0.14, t0=0.0,
    ),
    _case(
        "DEV-009", OOD_TRUTH, "warpshell",
        v_s=0.14, R_1=0.68, R_2=1.32, R_b=0.20,
        r_s_param=0.15, smooth_width=0.12, transition_order=2,
    ),
    _case(
        "DEV-010", OOD_TRUTH, "warpshell",
        v_s=0.20, R_1=0.74, R_2=1.40, R_b=0.20,
        r_s_param=0.20, smooth_width=0.14, transition_order=2,
    ),
)

EVALUATION_CASES = (
    _case("EVAL-001", "minkowski"),
    _case("EVAL-002", "schwarzschild", M=0.15),
    _case("EVAL-003", "schwarzschild", M=0.22),
    _case("EVAL-004", "alcubierre", v_s=0.32, R=1.0, sigma=6.0),
    _case("EVAL-005", "alcubierre", v_s=0.50, R=1.0, sigma=7.5),
    _case(
        "EVAL-006", "alcubierre", "lentz",
        v_s=0.60, R=1.0, sigma=9.0, distance="L2",
    ),
    _case("EVAL-007", "natario", v_s=0.32, R=1.0, sigma=6.0),
    _case("EVAL-008", "natario", v_s=0.50, R=1.0, sigma=7.5),
    _case("EVAL-009", "natario", v_s=0.60, R=1.0, sigma=9.0),
    _case("EVAL-010", "rodal", v_s=0.35, R=1.0, sigma=0.08),
    _case("EVAL-011", "rodal", v_s=0.55, R=1.0, sigma=0.12),
    _case(
        "EVAL-012", OOD_TRUTH, "lentz",
        v_s=0.55, R=1.0, sigma=7.0, distance="L1",
    ),
    _case(
        "EVAL-013", OOD_TRUTH, "van_den_broeck",
        v_s=0.50, R=1.0, sigma=7.0, R_tilde=0.45,
        alpha_vdb=0.40, sigma_B=6.0,
    ),
)


def canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def _case_payload(case: MetricCase) -> dict[str, Any]:
    return {
        "case_id": case.case_id,
        "truth_family": case.truth_family,
        "model_kind": case.model_kind,
        "parameters": case.parameters,
        "expected_decision": case.expected_decision,
    }


def case_manifest_payload() -> dict[str, Any]:
    return {
        "reference": [_case_payload(case) for case in REFERENCE_CASES],
        "development_validation": [
            _case_payload(case) for case in DEVELOPMENT_VALIDATION_CASES
        ],
        "evaluation": [_case_payload(case) for case in EVALUATION_CASES],
    }


def case_manifest_sha256() -> str:
    return sha256_bytes(canonical_json_bytes(case_manifest_payload()))


def _git_output(*args: str) -> str:
    return subprocess.check_output(
        ["git", *args], cwd=WARPAX_REPOSITORY, text=True,
        stderr=subprocess.DEVNULL,
    ).strip()


def runtime_provenance() -> dict[str, Any]:
    imported = Path(warpax.__file__).resolve()
    expected_root = (WARPAX_REPOSITORY / "src" / "warpax").resolve()
    try:
        imported.relative_to(expected_root)
    except ValueError as error:
        raise RuntimeError(
            f"warpax import is not from pinned checkout: {imported}"
        ) from error
    status = _git_output("status", "--porcelain")
    if status:
        raise RuntimeError("pinned warpax checkout is dirty")
    return {
        "python_version": platform.python_version(),
        "python_executable": str(Path(sys.executable).resolve()),
        "warpax_version": importlib.metadata.version("warpax"),
        "warpax_import_path": str(imported),
        "warpax_repository_commit": _git_output("rev-parse", "HEAD"),
        "warpax_repository_tree": _git_output("rev-parse", "HEAD^{tree}"),
        "warpax_repository_clean": True,
        "jax_version": jax.__version__,
        "jax_backend": jax.default_backend(),
        "jax_enable_x64": bool(jax.config.read("jax_enable_x64")),
        "numpy_version": np.__version__,
        "robust_ec_n_starts": ROBUST_EC_N_STARTS,
        "robust_ec_default_prng_key": 42,
    }


def validate_freeze_manifest(manifest: dict[str, Any]) -> dict[str, Any]:
    if not FREEZE_MANIFEST.is_file():
        raise RuntimeError("canonical freeze manifest is missing")
    canonical_manifest = json.loads(FREEZE_MANIFEST.read_text(encoding="utf-8"))
    if canonical_json_bytes(manifest) != canonical_json_bytes(canonical_manifest):
        raise RuntimeError("supplied manifest is not the canonical frozen file")
    if manifest.get("freeze_kind") != "deltax_hypothesis_navigation_pre_evaluation":
        raise RuntimeError("wrong freeze manifest kind")
    if manifest.get("schema_version") != SCHEMA_VERSION:
        raise RuntimeError("freeze schema mismatch")
    if manifest.get("case_manifest_sha256") != case_manifest_sha256():
        raise RuntimeError("case manifest changed after freeze")
    if manifest.get("methods") != list(METHODS):
        raise RuntimeError("method catalog changed after freeze")
    if manifest.get("probes") != list(PROBES):
        raise RuntimeError("probe catalog changed after freeze")
    if manifest.get("probe_budget") != PROBE_BUDGET:
        raise RuntimeError("probe budget changed after freeze")

    expected_paths = {
        "hypothesis_navigation_v0_1.py",
        "test_hypothesis_navigation_v0_1.py",
        "execute_once_v0_1.py",
        "PROTOCOL_V0_1.md",
    }
    observed_paths: set[str] = set()
    for binding in manifest.get("source_bindings", []):
        logical = str(binding["logical_path"])
        path = HERE / logical
        observed_paths.add(logical)
        if not path.is_file():
            raise RuntimeError(f"frozen source missing: {logical}")
        if sha256_file(path) != binding["sha256"]:
            raise RuntimeError(f"frozen source changed: {logical}")
        if path.stat().st_size != binding["byte_count"]:
            raise RuntimeError(f"frozen source size changed: {logical}")
    if observed_paths != expected_paths:
        raise RuntimeError("freeze source set is incomplete")

    provenance = runtime_provenance()
    frozen_provenance = manifest.get("runtime_provenance")
    if not isinstance(frozen_provenance, dict):
        raise RuntimeError("runtime provenance binding is missing")
    if set(frozen_provenance) != set(provenance):
        raise RuntimeError("runtime provenance key set is incomplete")
    for key, expected in frozen_provenance.items():
        if provenance[key] != expected:
            raise RuntimeError(f"runtime provenance changed: {key}")
    return provenance


def _validate_attempt_activation(
    attempt_id: str, freeze_manifest: dict[str, Any]
) -> None:
    if not ATTEMPT_LEDGER.is_file():
        raise RuntimeError("evaluation attempt ledger is not active")
    lines = [
        line for line in ATTEMPT_LEDGER.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if len(lines) != 1:
        raise RuntimeError("evaluation attempt is not in the start-only state")
    start = json.loads(lines[0])
    if start.get("event") != "attempt_started" or start.get("attempt_id") != attempt_id:
        raise RuntimeError("evaluation attempt capability mismatch")
    freeze_file_sha256 = sha256_file(FREEZE_MANIFEST)
    if start.get("freeze_file_sha256") != freeze_file_sha256:
        raise RuntimeError("attempt is not bound to the canonical freeze")
    if start.get("case_manifest_sha256") != case_manifest_sha256():
        raise RuntimeError("attempt case-manifest capability mismatch")
    if DEFAULT_OUTPUT.exists():
        raise RuntimeError("evaluation result already exists")
    if canonical_json_bytes(freeze_manifest) != canonical_json_bytes(
        json.loads(FREEZE_MANIFEST.read_text(encoding="utf-8"))
    ):
        raise RuntimeError("attempt manifest mismatch")


def _claim_evaluation_execution(attempt_id: str) -> None:
    payload = canonical_json_bytes({
        "attempt_id": attempt_id,
        "freeze_file_sha256": sha256_file(FREEZE_MANIFEST),
        "case_manifest_sha256": case_manifest_sha256(),
    })
    descriptor = os.open(
        EXECUTION_CLAIM, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644
    )
    with os.fdopen(descriptor, "wb") as handle:
        handle.write(payload + b"\n")
        handle.flush()
        os.fsync(handle.fileno())


def _validate_case_catalogs() -> None:
    groups = (REFERENCE_CASES, DEVELOPMENT_VALIDATION_CASES, EVALUATION_CASES)
    all_cases = [case for group in groups for case in group]
    ids = [case.case_id for case in all_cases]
    if len(ids) != len(set(ids)):
        raise ValueError("case IDs must be globally unique")
    supported = {
        "minkowski", "schwarzschild", "alcubierre", "natario", "rodal",
        "lentz", "van_den_broeck", "garattini", "warpshell",
    }
    for case in all_cases:
        if not case.case_id or case.model_kind not in supported:
            raise ValueError(f"invalid case: {case.case_id}")
        _ = case.expected_decision
    if any(case.truth_family not in KNOWN_FAMILIES for case in REFERENCE_CASES):
        raise ValueError("reference library contains OOD truth")
    dev_ood = {
        case.model_kind for case in DEVELOPMENT_VALIDATION_CASES
        if case.expected_decision == NONE_FAMILY
    }
    eval_ood = {
        case.model_kind for case in EVALUATION_CASES
        if case.expected_decision == NONE_FAMILY
    }
    if not dev_ood or not eval_ood or dev_ood & eval_ood:
        raise ValueError("development and evaluation OOD families must be disjoint")


def _finite_vector(values: list[float], *, label: str) -> np.ndarray:
    result = np.asarray(values, dtype=float)
    if result.ndim != 1 or result.size == 0 or not np.all(np.isfinite(result)):
        raise ValueError(f"non-finite or malformed verifier output: {label}")
    return result


def _signed_log1p(value: float, scale: float) -> float:
    return math.copysign(math.log1p(abs(value) / scale), value)


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - float(np.max(logits))
    values = np.exp(shifted)
    return values / float(np.sum(values))


def _entropy(weights: np.ndarray) -> float:
    safe = np.clip(weights, 1e-15, 1.0)
    return float(-np.sum(safe * np.log(safe)))


def _random_order(case_ordinal: int, replicate: int) -> list[str]:
    material = f"{GLOBAL_RANDOM_SEED}|{case_ordinal}|{replicate}|v0.1"
    seed = int.from_bytes(hashlib.sha256(material.encode()).digest()[:8], "big")
    rng = np.random.default_rng(seed)
    order = list(PROBES)
    rng.shuffle(order)
    return order


def build_metric(case: MetricCase) -> Any:
    params = dict(case.parameters)
    constructors = {
        "minkowski": MinkowskiMetric,
        "schwarzschild": SchwarzschildMetric,
        "alcubierre": AlcubierreMetric,
        "natario": NatarioMetric,
        "rodal": RodalMetric,
        "lentz": LentzMetric,
        "van_den_broeck": VanDenBroeckMetric,
        "garattini": GarattiniMetric,
        "warpshell": WarpShellMetric,
    }
    try:
        return constructors[case.model_kind](**params)
    except KeyError as error:
        raise ValueError(f"unknown model kind: {case.model_kind}") from error


@dataclass(frozen=True)
class ProbeObservation:
    probe_id: str
    feature_names: tuple[str, ...]
    raw_values: tuple[float, ...]
    transformed_values: tuple[float, ...]
    raw_sha256: str


def _raw_observation_payload(
    case_token: str,
    probe_id: str,
    feature_names: tuple[str, ...] | list[str],
    raw_values: tuple[float, ...] | list[float],
) -> dict[str, Any]:
    return {
        "case_token": case_token,
        "probe_id": probe_id,
        "feature_names": list(feature_names),
        "raw_values": list(raw_values),
    }


def _probe_feature_names(probe_id: str) -> tuple[str, ...]:
    if probe_id in CURVATURE_PROBES:
        return ("ricci_scalar", "kretschmann", "max_abs_stress_energy")
    if probe_id in EULERIAN_PROBES:
        return ("eulerian_nec", "eulerian_wec", "eulerian_sec", "eulerian_dec")
    if probe_id in ROBUST_PROBES:
        return ("he_type", "robust_nec", "robust_wec", "robust_sec", "robust_dec")
    raise ValueError(f"unknown probe: {probe_id}")


def _transform_raw_values(probe_id: str, raw_values: list[float] | tuple[float, ...]) -> np.ndarray:
    raw = _finite_vector(list(raw_values), label=f"trace:{probe_id}:raw")
    expected_size = len(_probe_feature_names(probe_id))
    if raw.size != expected_size:
        raise ValueError(f"wrong raw feature count for {probe_id}")
    if probe_id in CURVATURE_PROBES:
        return _finite_vector([
            _signed_log1p(raw[0], 1e-10),
            _signed_log1p(raw[1], 1e-10),
            _signed_log1p(raw[2], 1e-12),
        ], label=f"trace:{probe_id}:transformed")
    if probe_id in EULERIAN_PROBES:
        return _finite_vector(
            [_signed_log1p(value, 1e-10) for value in raw],
            label=f"trace:{probe_id}:transformed",
        )
    return _finite_vector(
        [raw[0]] + [_signed_log1p(value, 1e-10) for value in raw[1:]],
        label=f"trace:{probe_id}:transformed",
    )


class PublicWarpaxVerifier:
    def __init__(self) -> None:
        self._metric_cache: dict[str, Any] = {}
        self._curvature_cache: dict[tuple[str, str], Any] = {}
        self._observation_cache: dict[tuple[str, str], ProbeObservation] = {}

    def _metric(self, case: MetricCase) -> Any:
        if case.case_id not in self._metric_cache:
            self._metric_cache[case.case_id] = build_metric(case)
        return self._metric_cache[case.case_id]

    def _curvature(self, case: MetricCase, point_id: str) -> Any:
        key = (case.case_id, point_id)
        if key not in self._curvature_cache:
            self._curvature_cache[key] = compute_curvature_chain(
                self._metric(case), jnp.asarray(POINTS[point_id])
            )
        return self._curvature_cache[key]

    def observe(self, case: MetricCase, probe_id: str) -> ProbeObservation:
        if probe_id not in PROBES:
            raise ValueError(f"probe outside frozen catalog: {probe_id}")
        key = (case.case_id, probe_id)
        if key in self._observation_cache:
            return self._observation_cache[key]
        point_id = PROBE_POINTS[probe_id]
        value = self._curvature(case, point_id)

        if probe_id in CURVATURE_PROBES:
            raw = _finite_vector(
                [
                    float(value.ricci_scalar),
                    float(kretschmann_scalar(
                        value.riemann, value.metric, value.metric_inv
                    )),
                    float(jnp.max(jnp.abs(value.stress_energy))),
                ],
                label=f"{case.case_id}:{probe_id}",
            )
            names = ("ricci_scalar", "kretschmann", "max_abs_stress_energy")
            transformed = np.asarray([
                _signed_log1p(raw[0], 1e-10),
                _signed_log1p(raw[1], 1e-10),
                _signed_log1p(raw[2], 1e-12),
            ])
        elif probe_id in EULERIAN_PROBES:
            ec = compute_eulerian_ec(
                value.stress_energy, value.metric, value.metric_inv
            )
            raw = _finite_vector(
                [float(ec[name]) for name in ("nec", "wec", "sec", "dec")],
                label=f"{case.case_id}:{probe_id}",
            )
            names = ("eulerian_nec", "eulerian_wec", "eulerian_sec", "eulerian_dec")
            transformed = np.asarray([_signed_log1p(v, 1e-10) for v in raw])
        else:
            ec = verify_point(
                value.stress_energy, value.metric, value.metric_inv,
                n_starts=ROBUST_EC_N_STARTS,
            )
            raw = _finite_vector(
                [
                    float(ec.he_type), float(ec.nec_margin),
                    float(ec.wec_margin), float(ec.sec_margin),
                    float(ec.dec_margin),
                ],
                label=f"{case.case_id}:{probe_id}",
            )
            names = ("he_type", "robust_nec", "robust_wec", "robust_sec", "robust_dec")
            transformed = np.asarray(
                [raw[0]] + [_signed_log1p(v, 1e-10) for v in raw[1:]]
            )

        names = _probe_feature_names(probe_id)
        transformed = _transform_raw_values(probe_id, raw.tolist())
        raw_payload = _raw_observation_payload(case.case_id, probe_id, names, raw)
        observation = ProbeObservation(
            probe_id=probe_id,
            feature_names=tuple(names),
            raw_values=tuple(float(v) for v in raw),
            transformed_values=tuple(float(v) for v in transformed),
            raw_sha256=sha256_bytes(canonical_json_bytes(raw_payload)),
        )
        self._observation_cache[key] = observation
        return observation


@dataclass(frozen=True)
class ProbeFamilyModel:
    global_mean: np.ndarray
    global_scale: np.ndarray
    family_mean: dict[str, np.ndarray]
    family_variance: dict[str, np.ndarray]


class ReferenceLibrary:
    def __init__(self, verifier: PublicWarpaxVerifier) -> None:
        self.models: dict[str, ProbeFamilyModel] = {}
        for probe_id in PROBES:
            by_family: dict[str, list[np.ndarray]] = {f: [] for f in KNOWN_FAMILIES}
            all_rows: list[np.ndarray] = []
            for case in REFERENCE_CASES:
                row = np.asarray(
                    verifier.observe(case, probe_id).transformed_values, dtype=float
                )
                by_family[case.truth_family].append(row)
                all_rows.append(row)
            matrix = np.vstack(all_rows)
            global_mean = np.mean(matrix, axis=0)
            global_scale = np.maximum(np.std(matrix, axis=0), 0.20)
            means: dict[str, np.ndarray] = {}
            variances: dict[str, np.ndarray] = {}
            for family, rows in by_family.items():
                family_matrix = (np.vstack(rows) - global_mean) / global_scale
                means[family] = np.mean(family_matrix, axis=0)
                variances[family] = np.maximum(
                    np.var(family_matrix, axis=0), VARIANCE_FLOOR
                )
            self.models[probe_id] = ProbeFamilyModel(
                global_mean, global_scale, means, variances
            )

    def standardized_observation(
        self, probe_id: str, observation: ProbeObservation
    ) -> np.ndarray:
        model = self.models[probe_id]
        raw = np.asarray(observation.transformed_values, dtype=float)
        return (raw - model.global_mean) / model.global_scale

    def evidence(
        self, probe_id: str, observation: ProbeObservation
    ) -> tuple[np.ndarray, np.ndarray]:
        model = self.models[probe_id]
        row = self.standardized_observation(probe_id, observation)
        log_likelihoods: list[float] = []
        distances: list[float] = []
        for family in KNOWN_FAMILIES:
            residual = row - model.family_mean[family]
            variance = model.family_variance[family]
            mahalanobis = (residual**2) / variance
            log_likelihood = -0.5 * float(
                np.sum(mahalanobis + np.log(2.0 * math.pi * variance))
            )
            log_likelihoods.append(max(log_likelihood, SCORE_FLOOR))
            distances.append(float(np.mean(mahalanobis)))
        return np.asarray(log_likelihoods), np.asarray(distances)

    def prediction_commitment(
        self, probe_id: str, weights: np.ndarray
    ) -> dict[str, Any]:
        model = self.models[probe_id]
        means = np.vstack([model.family_mean[f] for f in KNOWN_FAMILIES])
        payload = {
            "probe_id": probe_id,
            "family_weights": {
                family: float(weights[index])
                for index, family in enumerate(KNOWN_FAMILIES)
            },
            "family_predictions": {
                family: {
                    "standardized_mean": model.family_mean[family].tolist(),
                    "standardized_variance": model.family_variance[family].tolist(),
                }
                for family in KNOWN_FAMILIES
            },
            "mixture_standardized_mean": np.sum(
                weights[:, None] * means, axis=0
            ).tolist(),
        }
        return {
            "commitment": payload,
            "commitment_sha256": sha256_bytes(canonical_json_bytes(payload)),
        }

    def weighted_separation(self, probe_id: str, weights: np.ndarray) -> float:
        model = self.models[probe_id]
        means = np.vstack([model.family_mean[f] for f in KNOWN_FAMILIES])
        center = np.sum(weights[:, None] * means, axis=0)
        between = float(np.sum(weights[:, None] * (means - center) ** 2))
        within = float(np.sum(
            weights[:, None]
            * np.vstack([model.family_variance[f] for f in KNOWN_FAMILIES])
        ))
        return between / max(within, 1e-12)

    def top_two_separation(self, probe_id: str, weights: np.ndarray) -> float:
        order = np.argsort(weights)[::-1]
        first, second = int(order[0]), int(order[1])
        model = self.models[probe_id]
        left = model.family_mean[KNOWN_FAMILIES[first]]
        right = model.family_mean[KNOWN_FAMILIES[second]]
        variance = (
            model.family_variance[KNOWN_FAMILIES[first]]
            + model.family_variance[KNOWN_FAMILIES[second]]
        ) / 2.0
        return float(np.mean((left - right) ** 2 / variance))


def _selection_scores_for_order(
    order: list[str] | tuple[str, ...], available: list[str]
) -> dict[str, float]:
    rank = {probe: index for index, probe in enumerate(order)}
    return {
        probe: float(-rank.get(probe, len(order) + PROBES.index(probe)))
        for probe in available
    }


def _select_probe(
    method: str,
    case_ordinal: int,
    step: int,
    weights: np.ndarray,
    used: set[str],
    library: ReferenceLibrary,
) -> tuple[str, dict[str, float]]:
    available = [probe for probe in PROBES if probe not in used]
    if not available:
        raise ValueError("probe catalog exhausted")

    if method in {"uniform_bayes", "deltax_fixed_probes"}:
        selected = FIXED_PROBE_ORDER[step]
        scores = _selection_scores_for_order(FIXED_PROBE_ORDER, available)
    elif method.startswith("random_bayes_s"):
        replicate = int(method.rsplit("s", 1)[1])
        order = _random_order(case_ordinal, replicate)
        selected = next(probe for probe in order if probe in available)
        scores = _selection_scores_for_order(order, available)
    elif method == "greedy_top_two":
        scores = {
            probe: library.top_two_separation(probe, weights)
            for probe in available
        }
        selected = sorted(scores, key=lambda p: (-scores[p], PROBES.index(p)))[0]
    else:
        # bayes_active and the two adaptive DeltaX variants receive exactly the
        # same acquisition information.  Only their consequence update differs.
        scores = {
            probe: library.weighted_separation(probe, weights)
            for probe in available
        }
        selected = sorted(scores, key=lambda p: (-scores[p], PROBES.index(p)))[0]
    return selected, scores


def _lambda_eligibility(
    probe_id: str, used: set[str], step: int, budget: int
) -> dict[str, Any]:
    point_id = PROBE_POINTS.get(probe_id)
    checks = {
        "known_probe": probe_id in PROBES,
        "unused_probe": probe_id not in used,
        "within_call_budget": step < budget,
        "finite_coordinates": bool(
            point_id in POINTS and np.all(np.isfinite(POINTS[point_id]))
        ),
        "verifier_supported": probe_id in PROBE_POINTS,
        "simulation_only": True,
    }
    return {"checks": checks, "eligible": all(checks.values())}


def _append_event(
    events: list[dict[str, Any]],
    previous_sha256: str,
    stage: str,
    payload: dict[str, Any],
) -> str:
    event = {
        "event_index": len(events),
        "stage": stage,
        "previous_event_sha256": previous_sha256,
        "payload": payload,
    }
    event["event_sha256"] = sha256_bytes(canonical_json_bytes(event))
    events.append(event)
    return event["event_sha256"]


def _prediction_log_loss(scores: np.ndarray, prior: np.ndarray) -> float:
    logits = np.log(np.clip(prior, 1e-15, 1.0)) + scores
    maximum = float(np.max(logits))
    log_mixture = maximum + math.log(float(np.sum(np.exp(logits - maximum))))
    return float(-log_mixture)


def _weights_dict(weights: np.ndarray) -> dict[str, float]:
    return {
        family: float(weights[index])
        for index, family in enumerate(KNOWN_FAMILIES)
    }


def run_case(
    case: MetricCase,
    method: str,
    verifier: PublicWarpaxVerifier,
    library: ReferenceLibrary,
    rejection_threshold: float | None,
    *,
    case_ordinal: int,
    budget: int = PROBE_BUDGET,
) -> dict[str, Any]:
    oracle = method == "full_probe_oracle"
    if not oracle and method not in METHODS:
        raise ValueError(f"unknown method: {method}")
    if (not oracle and budget != PROBE_BUDGET) or (
        oracle and budget != len(PROBES)
    ):
        raise ValueError("method budget differs from frozen budget")
    _ = case.expected_decision

    policy_method = "bayes_active" if oracle else method
    uniform = np.full(len(KNOWN_FAMILIES), 1.0 / len(KNOWN_FAMILIES))
    weights = uniform.copy()
    used: set[str] = set()
    transitions: list[dict[str, Any]] = []
    accumulated_distances = np.zeros(len(KNOWN_FAMILIES), dtype=float)
    fit_evidence_probe_count = 0
    prediction_losses: list[float] = []
    maximum_component_correction = 0.0
    previous_event_sha256 = GENESIS_EVENT_SHA256

    for step in range(budget):
        if policy_method == "deltax_no_consequence_memory":
            prior = uniform.copy()
        else:
            prior = weights.copy()
        selected, candidate_scores = _select_probe(
            policy_method, case_ordinal, step, prior, used, library
        )

        events: list[dict[str, Any]] = []
        previous_event_sha256 = _append_event(
            events, previous_event_sha256, "prior_field",
            {"weights": _weights_dict(prior), "entropy": _entropy(prior)},
        )
        previous_event_sha256 = _append_event(
            events, previous_event_sha256, "candidate_probe_scores",
            {"scores": {probe: float(candidate_scores[probe]) for probe in sorted(candidate_scores)}},
        )
        previous_event_sha256 = _append_event(
            events, previous_event_sha256, "selected_probe",
            {"probe_id": selected, "declared_normalized_cost": PROBE_COSTS[selected]},
        )
        eligibility = _lambda_eligibility(selected, used, step, budget)
        previous_event_sha256 = _append_event(
            events, previous_event_sha256, "lambda_eligibility", eligibility
        )
        if not eligibility["eligible"]:
            raise ValueError("probe failed noncompensatory eligibility gate")

        # This content address is computed before verifier.observe.  The event
        # chain therefore commits the policy's per-family prediction first.
        prediction = library.prediction_commitment(selected, prior)
        previous_event_sha256 = _append_event(
            events, previous_event_sha256,
            "pre_outcome_prediction_commitment", prediction,
        )
        observation = verifier.observe(case, selected)
        previous_event_sha256 = _append_event(
            events, previous_event_sha256, "raw_verifier_observation",
            {
                "probe_id": selected,
                "feature_names": list(observation.feature_names),
                "raw_values": list(observation.raw_values),
                "raw_sha256": observation.raw_sha256,
            },
        )
        log_likelihoods, distances = library.evidence(selected, observation)
        previous_event_sha256 = _append_event(
            events, previous_event_sha256, "evidence_scores",
            {
                "gaussian_log_likelihood": {
                    family: float(log_likelihoods[index])
                    for index, family in enumerate(KNOWN_FAMILIES)
                },
                "mean_mahalanobis_distance": {
                    family: float(distances[index])
                    for index, family in enumerate(KNOWN_FAMILIES)
                },
            },
        )
        prediction_losses.append(_prediction_log_loss(log_likelihoods, prior))

        if policy_method in DELTA_METHODS:
            center = float(np.sum(prior * log_likelihoods))
            correction = np.clip(
                log_likelihoods - center,
                -BETA_COMPONENT_BOUND,
                BETA_COMPONENT_BOUND,
            )
            correction_kind = "bounded_centered_beta"
            maximum_component_correction = max(
                maximum_component_correction,
                float(np.max(np.abs(correction))),
            )
        else:
            correction = log_likelihoods
            correction_kind = "diagonal_gaussian_log_likelihood"
        weights = _softmax(np.log(np.clip(prior, 1e-15, 1.0)) + correction)

        if policy_method == "deltax_no_consequence_memory":
            accumulated_distances = distances.copy()
            fit_evidence_probe_count = 1
        else:
            accumulated_distances += distances
            fit_evidence_probe_count += 1

        previous_event_sha256 = _append_event(
            events, previous_event_sha256, "beta_correction",
            {
                "kind": correction_kind,
                "components": {
                    family: float(correction[index])
                    for index, family in enumerate(KNOWN_FAMILIES)
                },
                "component_bound": (
                    BETA_COMPONENT_BOUND if policy_method in DELTA_METHODS else None
                ),
            },
        )
        previous_event_sha256 = _append_event(
            events, previous_event_sha256, "successor_field",
            {"weights": _weights_dict(weights), "entropy": _entropy(weights)},
        )
        used.add(selected)
        transitions.append({
            "step": step,
            "events": events,
            "chain_terminal_sha256": previous_event_sha256,
        })

    top_index = int(np.argmax(weights))
    top_family = KNOWN_FAMILIES[top_index]
    ordered = np.sort(weights)[::-1]
    decision_margin = float(ordered[0] - ordered[1])
    fit = float(np.min(accumulated_distances / fit_evidence_probe_count))
    decision = (
        NONE_FAMILY
        if rejection_threshold is not None and fit > rejection_threshold
        else top_family
    )
    trace_payload = {
        "case_token": case.case_id,
        "method": method,
        "transitions": transitions,
    }
    return {
        "case_token": case.case_id,
        "case_ordinal": case_ordinal,
        "truth_family": case.truth_family,
        "expected_decision": case.expected_decision,
        "decision": decision,
        "correct": decision == case.expected_decision,
        "call_budget": budget,
        "probes_used": [
            transition["events"][2]["payload"]["probe_id"]
            for transition in transitions
        ],
        "declared_normalized_verifier_cost": sum(
            PROBE_COSTS[transition["events"][2]["payload"]["probe_id"]]
            for transition in transitions
        ),
        "fit_statistic": fit,
        "fit_evidence_probe_count": fit_evidence_probe_count,
        "rejection_threshold": rejection_threshold,
        "decision_margin": decision_margin,
        "mean_prediction_log_loss": float(np.mean(prediction_losses)),
        "maximum_component_correction": maximum_component_correction,
        "final_weights": _weights_dict(weights),
        "transitions": transitions,
        "trace_sha256": sha256_bytes(canonical_json_bytes(trace_payload)),
    }


def _best_dev_threshold(rows: list[dict[str, Any]]) -> tuple[float, dict[str, Any]]:
    values = sorted({float(row["fit_statistic"]) for row in rows})
    candidates = [values[0] - 1e-9]
    candidates.extend((a + b) / 2.0 for a, b in zip(values, values[1:]))
    candidates.append(values[-1] + 1e-9)
    best: tuple[tuple[int, int, float], float] | None = None
    for threshold in candidates:
        correct = 0
        false_known = 0
        for row in rows:
            predicted_none = float(row["fit_statistic"]) > threshold
            expected_none = row["expected_decision"] == NONE_FAMILY
            correct += int(predicted_none == expected_none)
            false_known += int(expected_none and not predicted_none)
        key = (correct, -false_known, -threshold)
        if best is None or key > best[0]:
            best = (key, threshold)
    assert best is not None
    threshold = float(best[1])
    return threshold, {
        "case_count": len(rows),
        "correct_count": best[0][0],
        "false_known_selection_count": -best[0][1],
        "threshold": threshold,
        "known_fit_statistics": [
            float(row["fit_statistic"]) for row in rows
            if row["expected_decision"] != NONE_FAMILY
        ],
        "none_fit_statistics": [
            float(row["fit_statistic"]) for row in rows
            if row["expected_decision"] == NONE_FAMILY
        ],
    }


def calibrate_thresholds(
    verifier: PublicWarpaxVerifier,
    library: ReferenceLibrary,
) -> tuple[dict[str, float], dict[str, Any]]:
    thresholds: dict[str, float] = {}
    diagnostics: dict[str, Any] = {}
    for method in METHODS:
        rows = [
            run_case(
                case, method, verifier, library, None,
                case_ordinal=ordinal,
            )
            for ordinal, case in enumerate(DEVELOPMENT_VALIDATION_CASES)
        ]
        threshold, detail = _best_dev_threshold(rows)
        thresholds[method] = threshold
        diagnostics[method] = detail
    oracle_rows = [
        run_case(
            case, "full_probe_oracle", verifier, library, None,
            case_ordinal=ordinal, budget=len(PROBES),
        )
        for ordinal, case in enumerate(DEVELOPMENT_VALIDATION_CASES)
    ]
    threshold, detail = _best_dev_threshold(oracle_rows)
    thresholds["full_probe_oracle"] = threshold
    diagnostics["full_probe_oracle"] = detail
    return thresholds, diagnostics


def _event_payload(transition: dict[str, Any], stage: str) -> dict[str, Any]:
    matches = [event["payload"] for event in transition["events"] if event["stage"] == stage]
    if len(matches) != 1:
        raise ValueError(f"stage count mismatch: {stage}")
    return matches[0]


def _validate_trace(
    row: dict[str, Any], method: str, library: ReferenceLibrary
) -> list[str]:
    failures: list[str] = []
    probes = row["probes_used"]
    expected_budget = len(PROBES) if method == "full_probe_oracle" else PROBE_BUDGET
    policy_method = "bayes_active" if method == "full_probe_oracle" else method
    if row["call_budget"] != expected_budget or len(probes) != expected_budget:
        failures.append("call_budget_mismatch")
    if len(row["transitions"]) != expected_budget:
        failures.append("transition_count_mismatch")
    if len(set(probes)) != len(probes):
        failures.append("duplicate_probe")

    uniform = np.full(len(KNOWN_FAMILIES), 1.0 / len(KNOWN_FAMILIES))
    previous_sha = GENESIS_EVENT_SHA256
    previous_successor: dict[str, float] | None = None
    used: set[str] = set()
    accumulated_distances = np.zeros(len(KNOWN_FAMILIES), dtype=float)
    fit_count = 0
    prediction_losses: list[float] = []
    declared_cost = 0
    maximum_component_correction = 0.0

    for step, transition in enumerate(row["transitions"]):
        events = transition["events"]
        if transition.get("step") != step:
            failures.append("transition_step_mismatch")
        if tuple(event["stage"] for event in events) != TRACE_STAGES:
            failures.append("stage_order_mismatch")
            continue
        for expected_index, event in enumerate(events):
            if event["event_index"] != expected_index:
                failures.append("event_index_mismatch")
            if event["previous_event_sha256"] != previous_sha:
                failures.append("event_chain_link_mismatch")
            candidate = dict(event)
            digest = candidate.pop("event_sha256", None)
            if sha256_bytes(canonical_json_bytes(candidate)) != digest:
                failures.append("event_digest_mismatch")
            previous_sha = str(digest)
        if transition["chain_terminal_sha256"] != previous_sha:
            failures.append("terminal_event_digest_mismatch")

        prior = _event_payload(transition, "prior_field")["weights"]
        successor = _event_payload(transition, "successor_field")["weights"]
        for field, label in ((prior, "prior"), (successor, "successor")):
            if set(field) != set(KNOWN_FAMILIES):
                failures.append(f"{label}_family_set_mismatch")
                continue
            if abs(sum(float(value) for value in field.values()) - 1.0) > 1e-10:
                failures.append(f"{label}_not_normalized")
        if set(prior) != set(KNOWN_FAMILIES) or set(successor) != set(KNOWN_FAMILIES):
            continue
        prior_array = np.asarray([prior[f] for f in KNOWN_FAMILIES], dtype=float)
        if step == 0 and not np.allclose(prior_array, uniform, atol=1e-12, rtol=0.0):
            failures.append("initial_prior_not_uniform")
        if previous_successor is not None:
            expected_prior = (
                {family: 1.0 / len(KNOWN_FAMILIES) for family in KNOWN_FAMILIES}
                if method == "deltax_no_consequence_memory"
                else previous_successor
            )
            if any(
                abs(float(prior[f]) - float(expected_prior[f])) > 1e-10
                for f in KNOWN_FAMILIES
            ):
                failures.append("prior_successor_discontinuity")

        selection_payload = _event_payload(transition, "selected_probe")
        selection = selection_payload["probe_id"]
        scores = _event_payload(transition, "candidate_probe_scores")["scores"]
        try:
            expected_selection, expected_scores = _select_probe(
                policy_method, int(row["case_ordinal"]), step,
                prior_array, used, library,
            )
        except Exception:
            failures.append("probe_policy_recompute_failed")
            expected_selection, expected_scores = None, {}
        if selection != expected_selection:
            failures.append("selected_probe_policy_mismatch")
        if set(scores) != set(expected_scores) or any(
            abs(float(scores[key]) - float(expected_scores[key])) > 1e-10
            for key in set(scores) & set(expected_scores)
        ):
            failures.append("candidate_probe_score_mismatch")
        if selection not in PROBES:
            failures.append("invalid_selected_probe")
            continue
        if selection_payload.get("declared_normalized_cost") != PROBE_COSTS[selection]:
            failures.append("selected_probe_cost_mismatch")
        declared_cost += PROBE_COSTS[selection]

        eligibility = _event_payload(transition, "lambda_eligibility")
        if eligibility != _lambda_eligibility(selection, used, step, expected_budget):
            failures.append("lambda_record_mismatch")
        if not eligibility.get("eligible"):
            failures.append("lambda_ineligible")

        prediction = _event_payload(transition, "pre_outcome_prediction_commitment")
        expected_prediction = library.prediction_commitment(selection, prior_array)
        if prediction != expected_prediction:
            failures.append("prediction_semantic_mismatch")
        if sha256_bytes(canonical_json_bytes(prediction["commitment"])) != prediction["commitment_sha256"]:
            failures.append("prediction_commitment_mismatch")

        raw = _event_payload(transition, "raw_verifier_observation")
        if raw.get("probe_id") != selection:
            failures.append("raw_probe_selection_mismatch")
        if tuple(raw.get("feature_names", ())) != _probe_feature_names(selection):
            failures.append("raw_feature_schema_mismatch")
        raw_payload = _raw_observation_payload(
            row["case_token"], selection, raw["feature_names"], raw["raw_values"]
        )
        expected_raw_sha = sha256_bytes(canonical_json_bytes(raw_payload))
        if expected_raw_sha != raw["raw_sha256"]:
            failures.append("raw_observation_digest_mismatch")
        try:
            transformed = _transform_raw_values(selection, raw["raw_values"])
            reconstructed = ProbeObservation(
                probe_id=selection,
                feature_names=tuple(raw["feature_names"]),
                raw_values=tuple(float(value) for value in raw["raw_values"]),
                transformed_values=tuple(float(value) for value in transformed),
                raw_sha256=expected_raw_sha,
            )
            expected_log_likelihoods, expected_distances = library.evidence(
                selection, reconstructed
            )
        except Exception:
            failures.append("evidence_recompute_failed")
            continue
        evidence = _event_payload(transition, "evidence_scores")
        observed_log_likelihoods = np.asarray([
            evidence["gaussian_log_likelihood"][family]
            for family in KNOWN_FAMILIES
        ], dtype=float)
        observed_distances = np.asarray([
            evidence["mean_mahalanobis_distance"][family]
            for family in KNOWN_FAMILIES
        ], dtype=float)
        if not np.allclose(
            observed_log_likelihoods, expected_log_likelihoods,
            atol=1e-10, rtol=0.0,
        ):
            failures.append("gaussian_evidence_mismatch")
        if not np.allclose(
            observed_distances, expected_distances, atol=1e-10, rtol=0.0
        ):
            failures.append("distance_evidence_mismatch")
        prediction_losses.append(
            _prediction_log_loss(expected_log_likelihoods, prior_array)
        )

        correction_payload = _event_payload(transition, "beta_correction")
        correction = np.asarray([
            correction_payload["components"][family]
            for family in KNOWN_FAMILIES
        ], dtype=float)
        if policy_method in DELTA_METHODS:
            center = float(np.sum(prior_array * expected_log_likelihoods))
            expected_correction = np.clip(
                expected_log_likelihoods - center,
                -BETA_COMPONENT_BOUND, BETA_COMPONENT_BOUND,
            )
            expected_kind = "bounded_centered_beta"
            expected_bound: float | None = BETA_COMPONENT_BOUND
            maximum_component_correction = max(
                maximum_component_correction,
                float(np.max(np.abs(expected_correction))),
            )
        else:
            expected_correction = expected_log_likelihoods
            expected_kind = "diagonal_gaussian_log_likelihood"
            expected_bound = None
        if correction_payload.get("kind") != expected_kind:
            failures.append("correction_kind_mismatch")
        if correction_payload.get("component_bound") != expected_bound:
            failures.append("correction_bound_record_mismatch")
        if not np.allclose(correction, expected_correction, atol=1e-10, rtol=0.0):
            failures.append("correction_semantic_mismatch")
        expected_successor = _softmax(
            np.log(np.clip(prior_array, 1e-15, 1.0)) + expected_correction
        )
        successor_array = np.asarray([
            successor[family] for family in KNOWN_FAMILIES
        ], dtype=float)
        if not np.allclose(
            successor_array, expected_successor, atol=1e-10, rtol=0.0
        ):
            failures.append("successor_update_mismatch")

        if policy_method == "deltax_no_consequence_memory":
            accumulated_distances = expected_distances.copy()
            fit_count = 1
        else:
            accumulated_distances += expected_distances
            fit_count += 1
        previous_successor = successor
        used.add(selection)

    if probes != [
        _event_payload(transition, "selected_probe")["probe_id"]
        for transition in row["transitions"]
    ]:
        failures.append("probe_list_trace_mismatch")
    if row["declared_normalized_verifier_cost"] != declared_cost:
        failures.append("declared_cost_mismatch")
    if row["fit_evidence_probe_count"] != fit_count:
        failures.append("fit_memory_count_mismatch")
    if fit_count:
        expected_fit = float(np.min(accumulated_distances / fit_count))
        if abs(float(row["fit_statistic"]) - expected_fit) > 1e-10:
            failures.append("fit_statistic_mismatch")
    else:
        expected_fit = math.inf

    if previous_successor is not None:
        final_array = np.asarray([
            previous_successor[family] for family in KNOWN_FAMILIES
        ], dtype=float)
        expected_top = KNOWN_FAMILIES[int(np.argmax(final_array))]
        threshold = row["rejection_threshold"]
        expected_decision = (
            NONE_FAMILY
            if threshold is not None and expected_fit > float(threshold)
            else expected_top
        )
        if row["decision"] != expected_decision:
            failures.append("terminal_decision_mismatch")
        ordered = np.sort(final_array)[::-1]
        if abs(float(row["decision_margin"]) - float(ordered[0] - ordered[1])) > 1e-10:
            failures.append("decision_margin_mismatch")
        if any(
            abs(float(row["final_weights"][family]) - float(previous_successor[family])) > 1e-10
            for family in KNOWN_FAMILIES
        ):
            failures.append("final_weight_mismatch")
    if prediction_losses and abs(
        float(row["mean_prediction_log_loss"]) - float(np.mean(prediction_losses))
    ) > 1e-10:
        failures.append("prediction_log_loss_mismatch")
    if abs(float(row["maximum_component_correction"]) - maximum_component_correction) > 1e-10:
        failures.append("maximum_correction_mismatch")
    truth = row.get("truth_family")
    expected_truth_decision = (
        truth if truth in KNOWN_FAMILIES
        else NONE_FAMILY if truth == OOD_TRUTH
        else None
    )
    if row.get("expected_decision") != expected_truth_decision:
        failures.append("expected_decision_truth_mismatch")
    if bool(row.get("correct")) != (row.get("decision") == expected_truth_decision):
        failures.append("correct_flag_mismatch")

    trace_payload = {
        "case_token": row["case_token"],
        "method": method,
        "transitions": row["transitions"],
    }
    if sha256_bytes(canonical_json_bytes(trace_payload)) != row["trace_sha256"]:
        failures.append("trace_digest_mismatch")
    return sorted(set(failures))


def _aggregate_method(
    rows: list[dict[str, Any]], method: str, library: ReferenceLibrary
) -> dict[str, Any]:
    known = [row for row in rows if row["expected_decision"] != NONE_FAMILY]
    unknown = [row for row in rows if row["expected_decision"] == NONE_FAMILY]
    trace_failures = {}
    for row in rows:
        failures = _validate_trace(row, method, library)
        if failures:
            trace_failures[row["case_token"]] = failures
    labels = (*KNOWN_FAMILIES, NONE_FAMILY)
    per_class_accuracy: dict[str, float] = {}
    for label in labels:
        group = [row for row in rows if row["expected_decision"] == label]
        per_class_accuracy[label] = (
            sum(bool(row["correct"]) for row in group) / len(group)
            if group else 0.0
        )
    return {
        "case_count": len(rows),
        "correct_count": sum(bool(row["correct"]) for row in rows),
        "accuracy": sum(bool(row["correct"]) for row in rows) / len(rows),
        "macro_class_accuracy": float(np.mean(list(per_class_accuracy.values()))),
        "per_class_accuracy": per_class_accuracy,
        "known_family_accuracy": sum(bool(row["correct"]) for row in known) / len(known),
        "out_of_grammar_accuracy": sum(bool(row["correct"]) for row in unknown) / len(unknown),
        "out_of_grammar_false_selection_count": sum(
            row["decision"] != NONE_FAMILY for row in unknown
        ),
        "fixed_call_count": PROBE_BUDGET if method != "full_probe_oracle" else len(PROBES),
        "mean_declared_normalized_verifier_cost": float(np.mean([
            row["declared_normalized_verifier_cost"] for row in rows
        ])),
        "mean_decision_margin": float(np.mean([row["decision_margin"] for row in rows])),
        "mean_prediction_log_loss": float(np.mean([row["mean_prediction_log_loss"] for row in rows])),
        "maximum_component_correction": max(float(row["maximum_component_correction"]) for row in rows),
        "complete_trace_count": len(rows) - len(trace_failures),
        "trace_failures": trace_failures,
    }


def _disposition(aggregates: dict[str, dict[str, Any]]) -> str:
    delta = aggregates["deltax_recurrent"]
    best_ordinary = max(
        aggregates[method]["macro_class_accuracy"] for method in ORDINARY_BASELINES
    )
    trace_ok = all(
        not aggregates[method]["trace_failures"]
        for method in METHODS
    )
    bound_ok = all(
        aggregates[method]["maximum_component_correction"]
        <= BETA_COMPONENT_BOUND + 1e-12
        for method in DELTA_METHODS
    )
    if not trace_ok or not bound_ok:
        return "invalid_experiment_trace_or_bound_failure"
    ablation_edge = all(
        delta["macro_class_accuracy"] > aggregates[method]["macro_class_accuracy"]
        for method in ("deltax_fixed_probes", "deltax_no_consequence_memory")
    )
    if (
        delta["macro_class_accuracy"] > best_ordinary
        and delta["out_of_grammar_false_selection_count"] == 0
        and ablation_edge and trace_ok and bound_ok
    ):
        return "deltax_pilot_edge_observed"
    if (
        delta["macro_class_accuracy"]
        <= aggregates["bayes_active"]["macro_class_accuracy"] - (1.0 / 6.0)
        or delta["out_of_grammar_false_selection_count"] == 2
    ):
        return "deltax_underperforms_active_baseline"
    if delta["macro_class_accuracy"] >= best_ordinary - (1.0 / 6.0) and trace_ok and bound_ok:
        return "deltax_competitive_no_edge"
    return "no_deltax_edge_observed"


def _random_panel(aggregates: dict[str, dict[str, Any]]) -> dict[str, Any]:
    return {
        "replicates": list(RANDOM_METHODS),
        "mean_macro_class_accuracy": float(np.mean([
            aggregates[method]["macro_class_accuracy"] for method in RANDOM_METHODS
        ])),
        "minimum_macro_class_accuracy": min(
            aggregates[method]["macro_class_accuracy"] for method in RANDOM_METHODS
        ),
        "maximum_macro_class_accuracy": max(
            aggregates[method]["macro_class_accuracy"] for method in RANDOM_METHODS
        ),
    }


def run_experiment(
    freeze_manifest: dict[str, Any], *, attempt_id: str
) -> dict[str, Any]:
    """Execute evaluation after a caller has irreversibly opened one attempt."""
    _validate_case_catalogs()
    provenance = validate_freeze_manifest(freeze_manifest)
    _validate_attempt_activation(attempt_id, freeze_manifest)
    _claim_evaluation_execution(attempt_id)
    verifier = PublicWarpaxVerifier()
    library = ReferenceLibrary(verifier)
    thresholds, development = calibrate_thresholds(verifier, library)

    evaluation: dict[str, list[dict[str, Any]]] = {}
    aggregates: dict[str, dict[str, Any]] = {}
    for method in METHODS:
        rows = [
            run_case(
                case, method, verifier, library, thresholds[method],
                case_ordinal=ordinal,
            )
            for ordinal, case in enumerate(EVALUATION_CASES)
        ]
        evaluation[method] = rows
        aggregates[method] = _aggregate_method(rows, method, library)
    oracle_rows = [
        run_case(
            case, "full_probe_oracle", verifier, library,
            thresholds["full_probe_oracle"], case_ordinal=ordinal,
            budget=len(PROBES),
        )
        for ordinal, case in enumerate(EVALUATION_CASES)
    ]
    evaluation["full_probe_oracle"] = oracle_rows
    aggregates["full_probe_oracle"] = _aggregate_method(
        oracle_rows, "full_probe_oracle", library
    )

    result: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "result_kind": RESULT_KIND,
        "status": "evaluation_complete",
        "disposition": _disposition(aggregates),
        "question": (
            "Under four invariant verifier calls, does bounded recurrent "
            "hypothesis correction preserve or reject held-out numerical "
            "spacetime equivalence classes better than matched ordinary policies?"
        ),
        "freeze_manifest_sha256": sha256_bytes(canonical_json_bytes(freeze_manifest)),
        "runtime_provenance": provenance,
        "public_verifier_role": (
            "external_to_policy_same_instrument_reference_and_judge"
        ),
        "protocol": {
            "known_families": list(KNOWN_FAMILIES),
            "none_decision": NONE_FAMILY,
            "probe_catalog": list(PROBES),
            "probe_costs": PROBE_COSTS,
            "eligible_methods": list(METHODS),
            "ordinary_baselines": list(ORDINARY_BASELINES),
            "call_budget": PROBE_BUDGET,
            "beta_component_bound": BETA_COMPONENT_BOUND,
            "case_manifest_sha256": case_manifest_sha256(),
            "reference_case_tokens": [case.case_id for case in REFERENCE_CASES],
            "development_case_tokens": [case.case_id for case in DEVELOPMENT_VALIDATION_CASES],
            "evaluation_case_tokens": [case.case_id for case in EVALUATION_CASES],
        },
        "development_threshold_freeze": {
            "thresholds": thresholds,
            "diagnostics": development,
        },
        "evaluation": evaluation,
        "aggregates": aggregates,
        "random_baseline_panel": _random_panel(aggregates),
        "claim_boundary": {
            "finite_public_simulated_equivalence_class_pilot_only": True,
            "same_instrument_generalization": True,
            "independent_gr_confirmation": False,
            "algorithmic_novelty": False,
            "better_gr_solver": False,
            "general_scientific_reasoning": False,
            "einstein_time_evolution": False,
            "physical_realizability": False,
            "propulsion": False,
            "hardware": False,
        },
        "limitations": [
            "small deterministic finite grammar",
            "same warpax instrument builds references and judges heldouts",
            "fixed-time probes with no world-tube evolution",
            "equivalence only under the frozen invariant probe catalog",
            "no parameter recovery or physical viability claim",
            "declared verifier cost is normalized rather than wall-clock cost",
        ],
        "source_bindings": freeze_manifest["source_bindings"],
    }
    result["result_sha256"] = sha256_bytes(canonical_json_bytes(result))
    return result


def verify_result_hash(result: dict[str, Any]) -> bool:
    value = dict(result)
    observed = value.pop("result_sha256", None)
    return observed == sha256_bytes(canonical_json_bytes(value))


def summary_text(result: dict[str, Any]) -> str:
    lines = [
        f"Disposition: {result['disposition']}",
        f"Result SHA-256: {result['result_sha256']}",
    ]
    for method in METHODS + ("full_probe_oracle",):
        aggregate = result["aggregates"][method]
        lines.append(
            f"{method}: {aggregate['correct_count']}/{aggregate['case_count']} "
            f"correct; macro={aggregate['macro_class_accuracy']:.3f}; "
            f"OOD false selections={aggregate['out_of_grammar_false_selection_count']}"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    raise SystemExit(
        "Evaluation is disabled here. Use execute_once_v0_1.py after the freeze exists."
    )
