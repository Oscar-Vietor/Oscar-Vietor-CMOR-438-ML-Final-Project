"""Unit and round-trip tests for portable student artifact bundles."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dsm_project.algorithms.registry import create_student_algorithm
from dsm_project.artifacts import (
    STUDENT_ARTIFACT_SCHEMA_VERSION,
    build_and_save_student_artifact,
    compute_reference_stats,
    load_artifact_bundle,
    predict_from_bundle,
    save_student_artifact_bundle,
)
from dsm_project.data.bibb_modeling import PRE_OUTCOME_FEATURE_COLUMNS

FIXTURE_CSV = Path("data/fixtures/bibb_dazubi_sample.csv")


def test_ridge_round_trip_preserves_bit_identical_predictions(tmp_path: Path) -> None:
    rng = np.random.default_rng(438)
    x_train = rng.normal(loc=25.0, scale=8.0, size=(60, 6))
    y_train = 15.0 + 0.5 * x_train[:, 0] - 0.3 * x_train[:, 5]
    mean = x_train.mean(axis=0)
    scale = x_train.std(axis=0)

    est = create_student_algorithm("ridge_regression", alpha=10.0)
    est.fit((x_train - mean) / scale, y_train)
    q75 = float(np.quantile(y_train, 0.75))
    ref_stats = compute_reference_stats(x_train, PRE_OUTCOME_FEATURE_COLUMNS)

    out_dir = save_student_artifact_bundle(
        estimator=est,
        model_name="ridge_regression",
        task_name="regression",
        feature_names=PRE_OUTCOME_FEATURE_COLUMNS,
        scaler_mean=mean,
        scaler_scale=scale,
        q75_threshold=q75,
        hyperparameters={"alpha": 10.0},
        reference_stats=ref_stats,
        holdout_metrics={"rmse_pp": 1.23, "mae_pp": 0.95, "r2": 0.91},
        data_provenance={"source_path": "synthetic", "group_overlap": 0},
        output_dir=tmp_path / "ridge_bundle",
    )

    loaded = load_artifact_bundle(out_dir)
    assert loaded.manifest["schema_version"] == STUDENT_ARTIFACT_SCHEMA_VERSION
    assert loaded.manifest["feature_names"] == list(PRE_OUTCOME_FEATURE_COLUMNS)
    assert loaded.manifest["q75_threshold"] == pytest.approx(q75)

    x_query = rng.normal(loc=25.0, scale=8.0, size=(12, 6))
    direct_preds = est.predict((x_query - mean) / scale)
    bundle_out = predict_from_bundle(loaded, x_query)
    assert np.array_equal(
        np.asarray(bundle_out["predicted_dissolution_rate_pct"]),
        direct_preds,
    )
    assert bundle_out["high_dissolution_risk"] == [
        int(v >= q75) for v in direct_preds.tolist()
    ]

    df_query = pd.DataFrame(x_query, columns=PRE_OUTCOME_FEATURE_COLUMNS)
    df_out = predict_from_bundle(
        loaded, df_query[list(reversed(PRE_OUTCOME_FEATURE_COLUMNS))]
    )
    assert np.allclose(
        np.asarray(df_out["predicted_dissolution_rate_pct"]),
        direct_preds,
        rtol=0.0,
        atol=1e-14,
    )


def test_tree_and_mlp_round_trip_preserve_predictions(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    x_train = rng.normal(size=(50, 6))
    y_train = np.where(x_train[:, 0] > 0.0, 40.0, 20.0)
    mean = np.zeros(6)
    scale = np.ones(6)
    ref_stats = compute_reference_stats(x_train, PRE_OUTCOME_FEATURE_COLUMNS)

    for model_name, params in [
        ("decision_tree_regressor", {"max_depth": 3, "random_state": 7}),
        (
            "mlp_regressor",
            {"hidden_layer_sizes": (8,), "max_iter": 40, "random_state": 7},
        ),
    ]:
        est = create_student_algorithm(model_name, **params)
        est.fit(x_train, y_train)
        out_dir = save_student_artifact_bundle(
            estimator=est,
            model_name=model_name,
            task_name="regression",
            feature_names=PRE_OUTCOME_FEATURE_COLUMNS,
            scaler_mean=mean,
            scaler_scale=scale,
            q75_threshold=35.0,
            hyperparameters=params,
            reference_stats=ref_stats,
            holdout_metrics={"rmse_pp": 0.5},
            data_provenance={"source_path": "synthetic"},
            output_dir=tmp_path / model_name,
        )
        loaded = load_artifact_bundle(out_dir)
        out = predict_from_bundle(loaded, x_train[:5])
        assert np.array_equal(
            np.asarray(out["predicted_dissolution_rate_pct"]),
            est.predict(x_train[:5]),
        )


def test_bundle_validation_rejects_corrupt_schema_and_bad_inputs(
    tmp_path: Path,
) -> None:
    with pytest.raises(FileNotFoundError, match="Incomplete student artifact bundle"):
        load_artifact_bundle(tmp_path / "missing_dir")

    bundle, saved_dir = build_and_save_student_artifact(
        output_dir=tmp_path / "valid_bundle",
        data_path=FIXTURE_CSV,
    )
    assert bundle.manifest["data_provenance"]["group_overlap"] == 0

    with pytest.raises(ValueError, match="Expected 6 features"):
        predict_from_bundle(bundle, [[1.0, 2.0]])

    bad_arr = np.ones((2, 6))
    bad_arr[0, 2] = np.nan
    with pytest.raises(ValueError, match="finite"):
        predict_from_bundle(bundle, bad_arr)

    bad_df = pd.DataFrame({"new_contracts_female_pct": [20.0]})
    with pytest.raises(ValueError, match="Missing required feature columns"):
        predict_from_bundle(bundle, bad_df)

    manifest_path = saved_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["schema_version"] = 999
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported artifact schema_version"):
        load_artifact_bundle(saved_dir)


def test_build_student_artifact_cli_executes_cleanly(tmp_path: Path) -> None:
    out_dir = tmp_path / "cli_bundle"
    proc = subprocess.run(
        [
            sys.executable,
            "scripts/build_student_artifact.py",
            "--output-dir",
            str(out_dir),
            "--data-path",
            str(FIXTURE_CSV),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["model_name"] == "ridge_regression"
    assert payload["data_provenance"]["group_overlap"] == 0
    assert (out_dir / "manifest.json").is_file()
    assert (out_dir / "weights.npz").is_file()


@pytest.mark.parametrize(
    ("model_name", "params", "is_cls"),
    [
        (
            "random_forest_regressor",
            {"n_estimators": 5, "max_depth": 3, "random_state": 7},
            False,
        ),
        (
            "gradient_boosting_regressor",
            {"n_estimators": 5, "max_depth": 2, "random_state": 7},
            False,
        ),
        (
            "random_forest_classifier",
            {"n_estimators": 5, "max_depth": 3, "random_state": 7},
            True,
        ),
        (
            "gradient_boosting_classifier",
            {"n_estimators": 5, "max_depth": 2, "random_state": 7},
            True,
        ),
    ],
)
def test_ensemble_bundle_round_trip_preserves_predictions(
    tmp_path: Path,
    model_name: str,
    params: dict[str, int],
    is_cls: bool,
) -> None:
    bundle, saved_dir = build_and_save_student_artifact(
        output_dir=tmp_path / model_name,
        model_name=model_name,
        hyperparameters=params,
        data_path=FIXTURE_CSV,
    )
    reloaded = load_artifact_bundle(saved_dir)
    assert reloaded.manifest["task_name"] == (
        "classification" if is_cls else "regression"
    )
    sample = pd.read_csv(FIXTURE_CSV)[list(PRE_OUTCOME_FEATURE_COLUMNS)].head(5)
    out_orig = predict_from_bundle(bundle, sample)
    out_reloaded = predict_from_bundle(reloaded, sample)
    assert out_orig["high_dissolution_risk"] == out_reloaded["high_dissolution_risk"]
    assert np.allclose(
        out_orig["predicted_dissolution_rate_pct"],
        out_reloaded["predicted_dissolution_rate_pct"],
        rtol=0.0,
        atol=1e-12,
    )
