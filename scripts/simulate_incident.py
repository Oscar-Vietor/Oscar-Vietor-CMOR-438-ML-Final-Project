"""Reproducible incident-response drill for the BIBB prediction & drift service.

Exercises healthy baseline inference, an injected upstream suppression and
distribution-shift incident (``POST /monitoring/drift`` ``"alert"`` + HTTP
``422`` validation), structured JSONL audit logging, and recovery verification
without modifying tracked repository data files.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from fastapi.testclient import TestClient

from dsm_project.artifacts import build_and_save_student_artifact
from dsm_project.data.bibb_modeling import PRE_OUTCOME_FEATURE_COLUMNS
from dsm_project.monitoring import PredictionAuditLogger
from dsm_project.service import create_app

FIXTURE_CSV = Path("data/fixtures/bibb_dazubi_sample.csv")


def run_incident_drill(output_dir: Path) -> dict[str, Any]:
    """Execute the deterministic baseline -> incident -> recovery drill."""
    output_dir.mkdir(parents=True, exist_ok=True)
    bundle_dir = output_dir / "bundle"
    audit_path = output_dir / "audit.jsonl"

    bundle, saved_dir = build_and_save_student_artifact(
        output_dir=bundle_dir,
        data_path=FIXTURE_CSV,
    )
    client = TestClient(create_app(saved_dir, audit_log_path=audit_path))

    ref = bundle.manifest["reference_stats"]
    clean_rows = [
        [float(ref[col]["q25"]) for col in PRE_OUTCOME_FEATURE_COLUMNS],
        [float(ref[col]["median"]) for col in PRE_OUTCOME_FEATURE_COLUMNS],
        [
            float(0.5 * (ref[col]["median"] + ref[col]["q75"]))
            for col in PRE_OUTCOME_FEATURE_COLUMNS
        ],
        [float(ref[col]["q75"]) + 0.01 for col in PRE_OUTCOME_FEATURE_COLUMNS],
    ]

    # 1. Healthy baseline
    base_pred = client.post("/predict", json={"rows": clean_rows[:2]})
    base_pred.raise_for_status()
    base_drift = client.post("/monitoring/drift", json={"rows": clean_rows})
    base_drift.raise_for_status()

    # 2. Injected incident: uncleaned null/missingness + severe cohort shift
    bad_predict_status = client.post(
        "/predict",
        json={"rows": [[30.0, None, 3.0, 20.0, 40.0, 7.0]]},
    ).status_code

    shifted_rows = [
        [88.0, 72.0, 25.0, 5.0, 5.0, 5.0],
        [91.0, None, 28.0, 4.0, 4.0, 4.0],
        [85.0, 75.0, 22.0, 6.0, 6.0, 6.0],
        [89.0, 70.0, 24.0, 5.0, 5.0, 5.0],
    ]
    incident_drift = client.post("/monitoring/drift", json={"rows": shifted_rows})
    incident_drift.raise_for_status()

    # 3. Recovery verification after isolating the corrupted upstream slice
    health = client.get("/health").json()
    recovery_drift = client.post("/monitoring/drift", json={"rows": clean_rows})
    recovery_drift.raise_for_status()

    audit_records = PredictionAuditLogger(audit_path).read_records()
    return {
        "health_status": health["status"],
        "model": health["model"],
        "baseline_drift_status": base_drift.json()["status"],
        "malformed_predict_status": bad_predict_status,
        "incident_drift_status": incident_drift.json()["status"],
        "incident_alerts": incident_drift.json()["alerts"],
        "recovery_drift_status": recovery_drift.json()["status"],
        "audit_log_path": audit_path.as_posix(),
        "audit_record_count": len(audit_records),
    }


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI parser for the incident simulation drill."""
    parser = argparse.ArgumentParser(
        prog="simulate_incident",
        description="Run a reproducible drift & suppression incident drill.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Optional directory for temporary bundle and audit.jsonl output.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the incident drill and print structured JSON evidence."""
    args = build_parser().parse_args(argv)
    if args.output_dir is not None:
        summary = run_incident_drill(Path(args.output_dir))
    else:
        with TemporaryDirectory() as tmp_dir:
            summary = run_incident_drill(Path(tmp_dir))
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
