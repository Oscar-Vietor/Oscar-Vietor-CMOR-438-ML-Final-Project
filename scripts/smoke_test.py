"""Train, persist, load, and exercise the student and reference services locally."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from fastapi.testclient import TestClient

from dsm_project.artifacts import build_and_save_student_artifact, save_bundle
from dsm_project.config import load_config
from dsm_project.data import load_project_dataset
from dsm_project.data.bibb_modeling import PRE_OUTCOME_FEATURE_COLUMNS
from dsm_project.experiments import fit_supervised_candidate
from dsm_project.service import create_app


def main() -> None:
    """Run bounded end-to-end smoke checks for reference and student artifacts."""
    config = load_config("configs/example.toml")
    dataset = load_project_dataset(config)
    result = fit_supervised_candidate(
        dataset,
        config,
        task_name="classification",
        model_name="logistic_regression",
    )
    with TemporaryDirectory() as directory:
        save_bundle(result, dataset, config, directory)
        client = TestClient(create_app(directory))
        assert client.get("/health").status_code == 200
        row = dataset.observations.loc[0, result.feature_names].tolist()
        response = client.post("/predict", json={"rows": [row]})
        response.raise_for_status()
        assert len(response.json()["predictions"]) == 1

    fixture_csv = Path("data/fixtures/bibb_dazubi_sample.csv")
    with TemporaryDirectory() as student_dir:
        _, saved_dir = build_and_save_student_artifact(
            output_dir=Path(student_dir) / "student-bibb-ridge",
            data_path=fixture_csv,
        )
        student_client = TestClient(create_app(saved_dir))
        ui_resp = student_client.get("/")
        assert ui_resp.status_code == 200
        assert "BIBB Dual-Apprenticeship Dissolution Explorer" in ui_resp.text

        health = student_client.get("/health").json()
        assert health["model"] == "ridge_regression"
        assert health["n_features"] == len(PRE_OUTCOME_FEATURE_COLUMNS)
        assert health["is_offline_fixture"] is True

        sample_rows = (
            pd.read_csv(fixture_csv)[list(PRE_OUTCOME_FEATURE_COLUMNS)]
            .head(2)
            .values.tolist()
        )
        pred_resp = student_client.post("/predict", json={"rows": sample_rows})
        pred_resp.raise_for_status()
        assert len(pred_resp.json()["predicted_dissolution_rate_pct"]) == 2

        drift_resp = student_client.post(
            "/monitoring/drift", json={"rows": sample_rows}
        )
        drift_resp.raise_for_status()
        assert drift_resp.json()["n_rows"] == 2

    print("System smoke test passed (reference + student BIBB artifact).")


if __name__ == "__main__":
    main()
