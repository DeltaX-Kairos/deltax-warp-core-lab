"""One-shot executor for the frozen invariant hypothesis pilot."""

from __future__ import annotations

import datetime as dt
import json
import os
import sys
from pathlib import Path
from typing import Any

import hypothesis_navigation_v0_1 as experiment


HERE = Path(__file__).resolve().parent
FREEZE = HERE / "PRE_EVALUATION_FREEZE_V0_1.json"
LEDGER = HERE / "evaluation_attempt_v0_1.jsonl"
CLAIM = HERE / "evaluation_execution_claim_v0_1.json"
RESULT = HERE / "result_hypothesis_navigation_v0_1.json"


def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def _write_json_line_exclusive(path: Path, value: dict[str, Any]) -> None:
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    descriptor = os.open(path, flags, 0o644)
    with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
        handle.write(json.dumps(value, sort_keys=True, allow_nan=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def _append_json_line(path: Path, value: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(value, sort_keys=True, allow_nan=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def _write_result_exclusive(path: Path, value: dict[str, Any]) -> None:
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    descriptor = os.open(path, flags, 0o644)
    with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())


def main() -> int:
    if LEDGER.exists() or CLAIM.exists() or RESULT.exists():
        raise SystemExit(
            "Evaluation is already consumed or a result exists; refusing to retry."
        )
    if not FREEZE.is_file():
        raise SystemExit("Pre-evaluation freeze is missing; refusing to start.")

    freeze_bytes = FREEZE.read_bytes()
    freeze_manifest = json.loads(freeze_bytes)
    # This read-only check happens before attempt activation and cannot touch
    # evaluation observations.
    experiment.validate_freeze_manifest(freeze_manifest)
    attempt_id = experiment.sha256_bytes(
        freeze_bytes + b"|deltax-hypothesis-navigation|attempt-1"
    )
    _write_json_line_exclusive(
        LEDGER,
        {
            "event": "attempt_started",
            "attempt_id": attempt_id,
            "started_at_utc": _utc_now(),
            "freeze_file_sha256": experiment.sha256_bytes(freeze_bytes),
            "case_manifest_sha256": experiment.case_manifest_sha256(),
        },
    )

    try:
        result = experiment.run_experiment(
            freeze_manifest, attempt_id=attempt_id
        )
        result.pop("result_sha256", None)
        result["attempt_id"] = attempt_id
        result["result_sha256"] = experiment.sha256_bytes(
            experiment.canonical_json_bytes(result)
        )
        _write_result_exclusive(RESULT, result)
    except BaseException as error:
        _append_json_line(
            LEDGER,
            {
                "event": "attempt_failed",
                "attempt_id": attempt_id,
                "failed_at_utc": _utc_now(),
                "error_type": type(error).__name__,
                "error_message": str(error),
            },
        )
        raise

    _append_json_line(
        LEDGER,
        {
            "event": "attempt_completed",
            "attempt_id": attempt_id,
            "completed_at_utc": _utc_now(),
            "result_sha256": result["result_sha256"],
            "disposition": result["disposition"],
        },
    )
    print(experiment.summary_text(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
