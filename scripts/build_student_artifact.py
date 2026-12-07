"""Build and serialize a portable student model artifact bundle.

Trains a student-authored estimator from ``STUDENT_ALGORITHMS`` on the German
BIBB DAZUBI 2025 modeling table (falling back to the CI fixture when local data
is absent) using occupation-grouped splitting and train-only standardization,
then writes ``manifest.json`` and ``weights.npz``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from dsm_project.artifacts import build_and_save_student_artifact


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for student artifact generation.

    Returns
    -------
    argparse.ArgumentParser
        Configured CLI parser.
    """
    parser = argparse.ArgumentParser(
        prog="build_student_artifact",
        description="Train and serialize a portable student model artifact bundle.",
    )
    parser.add_argument(
        "--output-dir",
        default="artifacts/student-bibb-ridge",
        help="Target directory for manifest.json and weights.npz.",
    )
    parser.add_argument(
        "--model",
        default="ridge_regression",
        help="Student estimator key in STUDENT_ALGORITHMS.",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=56.23,
        help="L2 regularization strength when --model is ridge_regression.",
    )
    parser.add_argument(
        "--params-json",
        default=None,
        help="Optional JSON object string of constructor hyperparameters for --model.",
    )
    parser.add_argument(
        "--data-path",
        default=None,
        help="Optional explicit CSV path overriding local/fixture auto-detection.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Train and persist the student artifact bundle and print summary JSON.

    Parameters
    ----------
    argv
        Optional argument vector for programmatic testing.

    Returns
    -------
    int
        Process exit code (``0`` on success).
    """
    args = build_parser().parse_args(argv)
    if args.params_json is not None:
        parsed = json.loads(args.params_json)
        if not isinstance(parsed, dict):
            raise ValueError("--params-json must decode to a JSON object")
        hyperparameters = parsed
    elif args.model == "ridge_regression":
        hyperparameters = {"alpha": args.alpha}
    else:
        hyperparameters = {}
    bundle, saved_dir = build_and_save_student_artifact(
        output_dir=Path(args.output_dir),
        model_name=args.model,
        hyperparameters=hyperparameters,
        data_path=args.data_path,
    )
    summary = {
        "output_dir": saved_dir.as_posix(),
        "schema_version": bundle.manifest["schema_version"],
        "model_name": bundle.manifest["model_name"],
        "q75_threshold": bundle.manifest["q75_threshold"],
        "holdout_metrics": bundle.manifest["holdout_metrics"],
        "data_provenance": bundle.manifest["data_provenance"],
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
