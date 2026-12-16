"""Unit and integration tests for drift monitoring, audit logging, and API."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from dsm_project.artifacts import build_and_save_student_artifact
from dsm_project.data.bibb_modeling import PRE_OUTCOME_FEATURE_COLUMNS
from dsm_project.monitoring import PredictionAuditLogger, evaluate_feature_drift
from dsm_project.service import create_app

FIXTURE_CSV = Path("data/fixtures/bibb_dazubi_sample.csv")


def _reference_stats() -> dict[str, dict[str, float]]:
    return {
        col: {
            "mean": 25.0,
            "std": 5.0,
            "min": 10.0,
            "max": 40.0,
            "q25": 21.5,
            "median": 25.0,
            "q75": 28.5,
        }
        for col in PRE_OUTCOME_FEATURE_COLUMNS
    }


def test_evaluate_feature_drift_ok_warning_and_alert() -> None:
    ref = _reference_stats()
    rng = np.random.default_rng(438)
    in_dist = pd.DataFrame(
        np.clip(rng.normal(25.0, 5.0, size=(200, 6)), 10.0, 40.0),
        columns=PRE_OUTCOME_FEATURE_COLUMNS,
    )
    ok_report = evaluate_feature_drift(ref, in_dist)
    assert ok_report["status"] == "ok"
    assert ok_report["alerts"] == []
    assert ok_report["warnings"] == []

    shifted = in_dist.copy()
    shifted["new_contracts_foreign_pct"] = 55.0
    alert_report = evaluate_feature_drift(ref, shifted)
    assert alert_report["status"] == "alert"
    assert "new_contracts_foreign_pct" in alert_report["alerts"]
    feat_diag = alert_report["features"]["new_contracts_foreign_pct"]
    assert feat_diag["z_score"] >= 2.0
    assert feat_diag["out_of_range_rate"] == pytest.approx(1.0)

    mild = in_dist.copy()
    mild.iloc[0, 0] = 41.0
    warn_report = evaluate_feature_drift(ref, mild)
    assert warn_report["status"] == "warning"
    assert "new_contracts_female_pct" in warn_report["warnings"]


def test_evaluate_feature_drift_flags_nan_heavy_inputs() -> None:
    ref = _reference_stats()
    df = pd.DataFrame(
        np.full((20, 6), 25.0),
        columns=PRE_OUTCOME_FEATURE_COLUMNS,
    )
    df.iloc[:4, 1] = np.nan
    report = evaluate_feature_drift(ref, df, nan_threshold=0.05)
    assert report["status"] == "alert"
    assert "new_contracts_foreign_pct" in report["alerts"]
    assert report["features"]["new_contracts_foreign_pct"]["missing_rate"] == (
        pytest.approx(0.20)
    )


def test_prediction_audit_logger_round_trip(tmp_path: Path) -> None:
    log_path = tmp_path / "logs" / "audit.jsonl"
    logger = PredictionAuditLogger(log_path)
    logger.log_prediction(
        request_id="req-1",
        model_name="ridge_regression",
        row_count=3,
        high_risk_count=1,
        mean_predicted_rate_pct=28.4,
    )
    logger.log_drift(
        model_name="ridge_regression",
        drift_report={"status": "ok", "n_rows": 3, "alerts": [], "warnings": []},
    )
    records = logger.read_records()
    assert len(records) == 2
    assert records[0]["event_type"] == "prediction"
    assert records[0]["request_id"] == "req-1"
    assert records[1]["event_type"] == "drift_check"
    assert records[1]["status"] == "ok"


def test_monitoring_drift_endpoint_and_audit_log_integration(tmp_path: Path) -> None:
    from dsm_project.data.bibb_modeling import assign_grouped_train_test_split

    bundle, saved_dir = build_and_save_student_artifact(
        output_dir=tmp_path / "student_bundle",
        data_path=FIXTURE_CSV,
    )
    audit_path = tmp_path / "audit.jsonl"
    client = TestClient(create_app(saved_dir, audit_log_path=audit_path))

    fixture_df = pd.read_csv(FIXTURE_CSV)
    train_idx, _ = assign_grouped_train_test_split(
        fixture_df,
        group_column="occupation_name",
        test_fraction=0.25,
        random_state=438,
    )
    rows = fixture_df.iloc[train_idx][list(PRE_OUTCOME_FEATURE_COLUMNS)].values.tolist()

    pred_resp = client.post("/predict", json={"rows": rows[:2]})
    assert pred_resp.status_code == 200

    drift_ok = client.post("/monitoring/drift", json={"rows": rows})
    assert drift_ok.status_code == 200
    assert drift_ok.json()["status"] == "ok"
    assert drift_ok.json()["n_rows"] == len(train_idx)

    shifted_rows = [[99.0, 99.0, 99.0, 99.0, 99.0, 99.0] for _ in range(5)]
    drift_alert = client.post("/monitoring/drift", json={"rows": shifted_rows})
    assert drift_alert.status_code == 200
    assert drift_alert.json()["status"] == "alert"

    records = PredictionAuditLogger(audit_path).read_records()
    assert [rec["event_type"] for rec in records] == [
        "prediction",
        "drift_check",
        "drift_check",
    ]
    assert bundle.manifest["model_name"] == "ridge_regression"


def test_check_drift_cli_exit_codes(tmp_path: Path) -> None:
    from dsm_project.data.bibb_modeling import assign_grouped_train_test_split

    _, saved_dir = build_and_save_student_artifact(
        output_dir=tmp_path / "student_bundle",
        data_path=FIXTURE_CSV,
    )
    audit_path = tmp_path / "cli_audit.jsonl"

    fixture_df = pd.read_csv(FIXTURE_CSV)
    train_idx, _ = assign_grouped_train_test_split(
        fixture_df,
        group_column="occupation_name",
        test_fraction=0.25,
        random_state=438,
    )
    in_dist_csv = tmp_path / "in_dist.csv"
    fixture_df.iloc[train_idx].to_csv(in_dist_csv, index=False)

    ok_proc = subprocess.run(
        [
            sys.executable,
            "scripts/check_drift.py",
            "--artifact",
            str(saved_dir),
            "--input-csv",
            str(in_dist_csv),
            "--audit-log",
            str(audit_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert ok_proc.returncode == 0
    report = json.loads(ok_proc.stdout)
    assert report["status"] in ("ok", "warning")
    assert report["n_rows"] == len(train_idx)

    shifted_csv = tmp_path / "shifted.csv"
    pd.DataFrame(
        [[95.0, 95.0, 95.0, 95.0, 95.0, 95.0]] * 10,
        columns=PRE_OUTCOME_FEATURE_COLUMNS,
    ).to_csv(shifted_csv, index=False)

    alert_proc = subprocess.run(
        [
            sys.executable,
            "scripts/check_drift.py",
            "--artifact",
            str(saved_dir),
            "--input-csv",
            str(shifted_csv),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert alert_proc.returncode == 2
    assert json.loads(alert_proc.stdout)["status"] == "alert"


def test_serve_api_and_cli_expose_audit_log_flag(tmp_path: Path) -> None:
    import importlib.util

    from dsm_project.cli import build_parser as build_cli_parser

    spec = importlib.util.spec_from_file_location("serve_api", "scripts/serve_api.py")
    assert spec is not None and spec.loader is not None
    serve_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(serve_mod)

    audit_path = str(tmp_path / "srv_audit.jsonl")
    serve_args = serve_mod.build_parser().parse_args(["--audit-log", audit_path])
    assert serve_args.audit_log == audit_path

    cli_args = build_cli_parser().parse_args(["serve", "--audit-log", audit_path])
    assert cli_args.audit_log == audit_path


def test_monitoring_drift_all_null_feature_returns_200_valid_json(
    tmp_path: Path,
) -> None:
    _, saved_dir = build_and_save_student_artifact(
        output_dir=tmp_path / "student_bundle",
        data_path=FIXTURE_CSV,
    )
    client = TestClient(create_app(saved_dir))

    rows = [
        [None, 16.4, 3.0, 20.5, 43.4, 28.0],
        [None, 17.0, 3.2, 21.0, 42.0, 29.0],
    ]
    resp = client.post("/monitoring/drift", json={"rows": rows})
    assert resp.status_code == 200
    payload = resp.json()
    assert payload["status"] == "alert"
    col_name = PRE_OUTCOME_FEATURE_COLUMNS[0]
    assert col_name in payload["alerts"]
    col_report = payload["features"][col_name]
    assert col_report["missing_rate"] == pytest.approx(1.0)
    assert col_report["incoming_mean"] is None
    assert col_report["z_score"] is None
    assert col_report["psi"] is None


def test_simulate_incident_drill_reproduces_alert_and_recovery(tmp_path: Path) -> None:
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "simulate_incident", "scripts/simulate_incident.py"
    )
    assert spec is not None and spec.loader is not None
    sim_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sim_mod)

    out_dir = tmp_path / "incident_drill"
    assert sim_mod.main(["--output-dir", str(out_dir)]) == 0
    records = PredictionAuditLogger(out_dir / "audit.jsonl").read_records()
    assert len(records) == 4
    assert records[1]["status"] == "ok"
    assert records[2]["status"] == "alert"
    assert records[3]["status"] == "ok"
