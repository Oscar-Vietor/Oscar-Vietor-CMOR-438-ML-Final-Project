"""Build the non-leaking BIBB DAZUBI 2025 state-occupation modeling table."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from dsm_project.data.bibb_modeling import (
    DEFAULT_BIBB_STATES_PATH,
    DEFAULT_MODELING_OUTPUT_PATH,
    DEFAULT_MODELING_SUMMARY_PATH,
    write_bibb_modeling_table,
)


def parse_args() -> argparse.Namespace:
    """Parse CLI options for constructing bibb_dazubi_modeling_table.csv."""
    parser = argparse.ArgumentParser(
        description=(
            "Build non-leaking BIBB DAZUBI modeling table with grouped train-only "
            "risk thresholds."
        ),
    )
    parser.add_argument(
        "--states-csv",
        type=Path,
        default=DEFAULT_BIBB_STATES_PATH,
        help="Input finalized BIBB state CSV.",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=DEFAULT_MODELING_OUTPUT_PATH,
        help="Output modeling CSV path (git-ignored under data/local/).",
    )
    parser.add_argument(
        "--summary-json",
        type=Path,
        default=DEFAULT_MODELING_SUMMARY_PATH,
        help="Output JSON audit summary path.",
    )
    parser.add_argument(
        "--exclude-lq-method-e",
        action="store_true",
        help="Optionally exclude rows where lq_method_flag == 'E'.",
    )
    return parser.parse_args()


def main() -> None:
    """Generate the modeling CSV and print leakage-audit summary statistics."""
    args = parse_args()
    written = write_bibb_modeling_table(
        states_csv_path=args.states_csv,
        output_csv_path=args.output_csv,
        summary_json_path=args.summary_json,
        exclude_lq_method_e=args.exclude_lq_method_e,
    )
    summary = json.loads(written["summary"].read_text(encoding="utf-8"))
    print(f"Wrote modeling table: {written['modeling_table']}")
    print(f"Wrote modeling summary: {written['summary']}")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
