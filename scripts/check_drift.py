"""Evaluate incoming CSV batch drift against a saved student artifact bundle."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from dsm_project.artifacts import load_artifact_bundle
from dsm_project.monitoring import PredictionAuditLogger, evaluate_feature_drift


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for batch drift checks.

    Returns
    -------
    argparse.ArgumentParser
        Configured CLI parser.
    """
    parser = argparse.ArgumentParser(
        prog="check_drift",
        description="Evaluate feature drift against a student artifact bundle.",
    )
    parser.add_argument(
        "--artifact",
        default="artifacts/student-bibb-ridge",
        help="Path to student artifact bundle directory.",
    )
    parser.add_argument(
        "--input-csv",
        required=True,
        help="Incoming CSV file containing the artifact feature columns.",
    )
    parser.add_argument("--z-threshold", type=float, default=2.0)
    parser.add_argument("--psi-threshold", type=float, default=0.2)
    parser.add_argument("--nan-threshold", type=float, default=0.05)
    parser.add_argument(
        "--audit-log",
        default=None,
        help="Optional JSONL audit log path to append the drift check summary.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run feature drift evaluation on ``--input-csv`` and print JSON report.

    Parameters
    ----------
    argv
        Optional argument vector for programmatic testing.

    Returns
    -------
    int
        ``0`` when status is ``"ok"`` or ``"warning"``, ``2`` on ``"alert"``.
    """
    args = build_parser().parse_args(argv)
    bundle = load_artifact_bundle(args.artifact)
    incoming = pd.read_csv(Path(args.input_csv), encoding="utf-8-sig")
    report = evaluate_feature_drift(
        bundle.manifest["reference_stats"],
        incoming,
        z_threshold=args.z_threshold,
        psi_threshold=args.psi_threshold,
        nan_threshold=args.nan_threshold,
    )
    if args.audit_log is not None:
        PredictionAuditLogger(args.audit_log).log_drift(
            model_name=str(bundle.manifest["model_name"]),
            drift_report=report,
        )
    print(json.dumps(report, indent=2, sort_keys=True))
    return 2 if report["status"] == "alert" else 0


if __name__ == "__main__":
    raise SystemExit(main())
