"""Artifact round-trip and FastAPI prediction service contract tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from dsm_project.artifacts import (
    build_and_save_student_artifact,
    load_bundle,
    predict_from_bundle,
    save_bundle,
)
from dsm_project.config import load_config
from dsm_project.data import load_project_dataset
from dsm_project.data.bibb_modeling import PRE_OUTCOME_FEATURE_COLUMNS
from dsm_project.experiments import fit_supervised_candidate
from dsm_project.service import create_app

FIXTURE_CSV = Path("data/fixtures/bibb_dazubi_sample.csv")


def trained_bundle(tmp_path: Path):
    config = load_config("configs/example.toml")
    dataset = load_project_dataset(config)
    result = fit_supervised_candidate(
        dataset,
        config,
        task_name="classification",
        model_name="logistic_regression",
    )
    directory = save_bundle(result, dataset, config, tmp_path / "model")
    return dataset, result, directory


def test_artifact_round_trip_preserves_predictions(tmp_path: Path) -> None:
    dataset, result, directory = trained_bundle(tmp_path)
    loaded = load_bundle(directory)
    frame = dataset.observations.loc[:4, result.feature_names]

    assert loaded.metadata["feature_names"] == list(result.feature_names)
    assert (
        loaded.estimator.predict(frame).tolist()
        == result.estimator.predict(frame).tolist()
    )


def test_api_reports_identity_and_validates_feature_count(tmp_path: Path) -> None:
    dataset, result, directory = trained_bundle(tmp_path)
    client = TestClient(create_app(directory))
    row = dataset.observations.loc[0, result.feature_names].tolist()

    assert client.get("/health").json()["status"] == "ok"
    response = client.post("/predict", json={"rows": [row]})
    assert response.status_code == 200
    assert len(response.json()["predictions"]) == 1
    assert client.post("/predict", json={"rows": [[1.0]]}).status_code == 422


def test_student_service_health_model_and_predict_parity(tmp_path: Path) -> None:
    bundle, saved_dir = build_and_save_student_artifact(
        output_dir=tmp_path / "student_bundle",
        data_path=FIXTURE_CSV,
    )
    client = TestClient(create_app(saved_dir))

    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    ui_resp = client.get("/")
    assert ui_resp.status_code == 200
    assert "BIBB Dual-Apprenticeship Dissolution Explorer" in ui_resp.text
    assert "new_contracts_female_pct" in ui_resp.text
    assert "/monitoring/drift" in ui_resp.text
    assert "summary-card" in ui_resp.text
    assert "gauge-marker" in ui_resp.text
    assert "View Raw JSON Response" in ui_resp.text
    assert "SYNTHETIC FIXTURE" in ui_resp.text
    assert "renderErrorSummary" in ui_resp.text
    health = health_resp.json()
    assert client.app.version == "1.0.6"
    assert health["status"] == "ok"
    assert health["model"] == "ridge_regression"
    assert health["schema_version"] == 1
    assert health["n_features"] == 6
    assert health["q75_threshold"] == pytest.approx(bundle.manifest["q75_threshold"])
    assert bundle.manifest["data_provenance"]["is_offline_fixture"] is True
    assert health["is_offline_fixture"] is True

    model_resp = client.get("/model")
    assert model_resp.status_code == 200
    assert model_resp.json()["feature_names"] == list(PRE_OUTCOME_FEATURE_COLUMNS)

    sample_rows = [
        [20.0, 15.0, 3.0, 22.0, 45.0, 15.0],
        [75.0, 8.0, 0.5, 5.0, 35.0, 59.5],
    ]
    direct = predict_from_bundle(bundle, sample_rows)

    batch_resp = client.post("/predict", json={"rows": sample_rows})
    assert batch_resp.status_code == 200
    payload = batch_resp.json()
    assert payload["model_name"] == "ridge_regression"
    assert np.allclose(
        payload["predicted_dissolution_rate_pct"],
        direct["predicted_dissolution_rate_pct"],
        rtol=0.0,
        atol=1e-12,
    )
    assert payload["high_dissolution_risk"] == direct["high_dissolution_risk"]
    assert payload["q75_threshold"] == pytest.approx(direct["q75_threshold"])

    named_record = dict(zip(PRE_OUTCOME_FEATURE_COLUMNS, sample_rows[0], strict=True))
    single_resp = client.post("/predict", json={"record": named_record})
    assert single_resp.status_code == 200
    assert single_resp.json()["predicted_dissolution_rate_pct"][0] == pytest.approx(
        direct["predicted_dissolution_rate_pct"][0],
        abs=1e-12,
    )


def test_student_service_rejects_malformed_and_missing_artifacts(
    tmp_path: Path,
) -> None:
    with pytest.raises(FileNotFoundError, match="Incomplete model bundle"):
        create_app(tmp_path / "does_not_exist")

    _, saved_dir = build_and_save_student_artifact(
        output_dir=tmp_path / "student_bundle",
        data_path=FIXTURE_CSV,
    )
    client = TestClient(create_app(saved_dir))

    assert client.post("/predict", json={"rows": []}).status_code == 422
    assert client.post("/predict", json={"rows": [[1.0, 2.0]]}).status_code == 422
    assert client.post("/predict", json={"unknown_key": 1}).status_code == 422
    assert (
        client.post(
            "/predict",
            json={"record": {"new_contracts_female_pct": 20.0}},
        ).status_code
        == 422
    )
    assert (
        client.post(
            "/predict",
            content='{"rows": [[20.0, 15.0, NaN, 22.0, 45.0, 15.0]]}',
            headers={"Content-Type": "application/json"},
        ).status_code
        == 422
    )
    assert (
        client.post(
            "/predict",
            json={"rows": [[20.0, 15.0, "bad", 22.0, 45.0, 15.0]]},
        ).status_code
        == 422
    )

    extreme_resp = client.post(
        "/predict",
        json={
            "rows": [
                [-1000.0, -1000.0, -1000.0, -1000.0, -1000.0, -1000.0],
                [1000.0, 1000.0, 1000.0, 1000.0, 1000.0, 1000.0],
            ]
        },
    )
    assert extreme_resp.status_code == 422

    extreme_record_resp = client.post(
        "/predict",
        json={
            "record": {
                col: val
                for col, val in zip(
                    PRE_OUTCOME_FEATURE_COLUMNS,
                    [-1.0, 15.0, 3.0, 22.0, 45.0, 101.0],
                    strict=True,
                )
            }
        },
    )
    assert extreme_record_resp.status_code == 422


def test_save_bundle_refuses_student_manifest_directory(tmp_path: Path) -> None:
    _, saved_dir = build_and_save_student_artifact(
        output_dir=tmp_path / "student_bundle",
        data_path=FIXTURE_CSV,
    )
    config = load_config("configs/example.toml")
    dataset = load_project_dataset(config)
    result = fit_supervised_candidate(
        dataset,
        config,
        task_name="classification",
        model_name="logistic_regression",
    )
    with pytest.raises(ValueError, match="manifest.json"):
        save_bundle(result, dataset, config, saved_dir)
    assert not (saved_dir / "model.joblib").exists()


def test_student_bundle_non_fixture_path_sets_offline_fixture_false(
    tmp_path: Path,
) -> None:
    custom_csv = tmp_path / "custom_bibb.csv"
    custom_csv.write_bytes(FIXTURE_CSV.read_bytes())
    bundle, saved_dir = build_and_save_student_artifact(
        output_dir=tmp_path / "custom_bundle",
        data_path=custom_csv,
    )
    assert bundle.manifest["data_provenance"]["is_offline_fixture"] is False
    client = TestClient(create_app(saved_dir))
    assert client.get("/health").json()["is_offline_fixture"] is False


def test_student_classification_service_preserves_risk_flags(tmp_path: Path) -> None:
    import pandas as pd

    bundle, saved_dir = build_and_save_student_artifact(
        output_dir=tmp_path / "cls_bundle",
        model_name="logistic_regression",
        data_path=FIXTURE_CSV,
    )
    assert bundle.manifest["task_name"] == "classification"
    client = TestClient(create_app(saved_dir))

    fixture_rows = pd.read_csv(FIXTURE_CSV)[
        list(PRE_OUTCOME_FEATURE_COLUMNS)
    ].values.tolist()
    direct = predict_from_bundle(bundle, fixture_rows)
    assert 1 in direct["high_dissolution_risk"]

    resp = client.post("/predict", json={"rows": fixture_rows})
    assert resp.status_code == 200
    payload = resp.json()
    assert payload["high_dissolution_risk"] == direct["high_dissolution_risk"]
    assert 1 in payload["high_dissolution_risk"]
    assert np.allclose(
        payload["predicted_dissolution_rate_pct"],
        direct["predicted_dissolution_rate_pct"],
        rtol=0.0,
        atol=1e-12,
    )
