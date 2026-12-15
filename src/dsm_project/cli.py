"""Command-line interface for reproducible project operations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import uvicorn

from dsm_project.artifacts import (
    build_and_save_student_artifact,
    predict_from_bundle,
    save_bundle,
)
from dsm_project.config import load_config
from dsm_project.data import load_project_dataset
from dsm_project.data.bibb_modeling import PRE_OUTCOME_FEATURE_COLUMNS
from dsm_project.experiments import (
    fit_supervised_candidate,
    run_clustering_example,
    run_pca_example,
)
from dsm_project.monitoring import configure_logging
from dsm_project.service import create_app


def verify(config_path: str) -> dict[str, object]:
    """Exercise data, supervised, and unsupervised paths without deployment."""

    config = load_config(config_path)
    dataset = load_project_dataset(config)
    regression = fit_supervised_candidate(
        dataset,
        config,
        task_name="regression",
        model_name="linear_regression",
    )
    classification = fit_supervised_candidate(
        dataset,
        config,
        task_name="classification",
        model_name="logistic_regression",
    )
    clustering = run_clustering_example(dataset, config)
    representation = run_pca_example(dataset)
    return {
        "dataset": dataset.provenance.name,
        "rows": len(dataset.observations),
        "regression_rmse": regression.metric_value,
        "classification_balanced_accuracy": classification.metric_value,
        "clustering_silhouette": clustering.silhouette,
        "pca_retained_variance": float(representation.explained_variance_ratio.sum()),
    }


def verify_student(data_path: str | Path | None = None) -> dict[str, object]:
    """Verify the student BIBB DAZUBI artifact & pure-NumPy inference boundary."""
    with TemporaryDirectory() as tmp_dir:
        bundle, _ = build_and_save_student_artifact(
            output_dir=Path(tmp_dir) / "student-bibb-ridge",
            model_name="ridge_regression",
            data_path=data_path,
        )
        ref = bundle.manifest["reference_stats"]
        probe = [[float(ref[col]["median"]) for col in PRE_OUTCOME_FEATURE_COLUMNS]]
        preds = predict_from_bundle(bundle, probe)
        prov = bundle.manifest["data_provenance"]
        return {
            "dataset": "de_bibb_dazubi_2025",
            "model": str(bundle.manifest["model_name"]),
            "is_offline_fixture": bool(prov["is_offline_fixture"]),
            "train_rows": int(prov["train_rows"]),
            "test_rows": int(prov["test_rows"]),
            "holdout_metrics": dict(bundle.manifest["holdout_metrics"]),
            "sample_prediction_pct": float(preds["predicted_dissolution_rate_pct"][0]),
        }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="dsm-project")
    parser.add_argument("--config", default="configs/example.toml")
    commands = parser.add_subparsers(dest="command", required=True)
    verify_cmd = commands.add_parser(
        "verify", help="verify reference and/or student pipelines"
    )
    verify_cmd.add_argument(
        "--student",
        action="store_true",
        help="verify the BIBB student artifact & pure-NumPy boundary",
    )
    verify_cmd.add_argument(
        "--all",
        action="store_true",
        help="verify both the reference template path and the BIBB student boundary",
    )
    train = commands.add_parser("train-example", help="write an example model bundle")
    train.add_argument("--model", default="logistic_regression")
    train.add_argument("--output", default="artifacts/example-classifier")
    train_stu = commands.add_parser(
        "train-student", help="train and write a portable BIBB student bundle"
    )
    train_stu.add_argument("--model", default="ridge_regression")
    train_stu.add_argument("--output", default="artifacts/student-bibb-ridge")
    train_stu.add_argument("--data-path", default=None)
    serve = commands.add_parser("serve", help="serve an approved model bundle")
    serve.add_argument("--artifact", default="artifacts/student-bibb-ridge")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--audit-log", default=None)
    return parser


def main() -> None:
    """Execute one explicit project operation."""

    arguments = build_parser().parse_args()
    configure_logging()
    if arguments.command == "verify":
        if arguments.all:
            payload: dict[str, object] = {
                "reference": verify(arguments.config),
                "student": verify_student(),
            }
        elif arguments.student:
            payload = verify_student()
        else:
            payload = verify(arguments.config)
        print(json.dumps(payload, indent=2, sort_keys=True))
        return
    if arguments.command == "train-student":
        bundle, saved_dir = build_and_save_student_artifact(
            output_dir=Path(arguments.output),
            model_name=arguments.model,
            data_path=arguments.data_path,
        )
        print(
            f"Saved student model bundle ({bundle.manifest['model_name']}): {saved_dir}"
        )
        return
    if arguments.command == "train-example":
        config = load_config(arguments.config)
        dataset = load_project_dataset(config)
        result = fit_supervised_candidate(
            dataset,
            config,
            task_name="classification",
            model_name=arguments.model,
        )
        output = save_bundle(result, dataset, config, Path(arguments.output))
        print(f"Saved model bundle: {output}")
        return
    app = create_app(arguments.artifact, audit_log_path=arguments.audit_log)
    uvicorn.run(app, host=arguments.host, port=arguments.port)


if __name__ == "__main__":
    main()
