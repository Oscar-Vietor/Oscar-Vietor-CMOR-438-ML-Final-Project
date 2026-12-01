"""Build cleaned U.S. DOL apprenticeship datasets from raw local downloads."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from dsm_project.data.us_apprenticeship import (
    DEFAULT_OUTPUT_DIR,
    DEFAULT_RAW_DIR,
    write_clean_us_apprenticeship,
)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for building finalized U.S. apprenticeship datasets."""
    parser = argparse.ArgumentParser(
        description="Clean and standardize U.S. DOL Registered Apprenticeship data.",
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=DEFAULT_RAW_DIR,
        help="Directory containing raw DOL ETA HTML and OA Grantee Report files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for finalized U.S. apprenticeship CSVs and summary.json.",
    )
    return parser.parse_args()


def main() -> None:
    """Execute the U.S. apprenticeship cleaning pipeline and print summary stats."""
    args = parse_args()
    written = write_clean_us_apprenticeship(
        raw_dir=args.raw_dir,
        output_dir=args.output_dir,
    )
    summary = json.loads(written["summary"].read_text(encoding="utf-8"))
    print(f"Wrote U.S. apprenticeship finalized outputs to {args.output_dir}:")
    for key, path in written.items():
        print(f"  - {key}: {path}")
    print("\nSummary statistics:")
    print(json.dumps(summary["tables"], indent=2, ensure_ascii=False))
    print("\nState active metric definitions:")
    print(
        json.dumps(
            summary["state_active_metric_definition_counts"],
            indent=2,
            ensure_ascii=False,
        )
    )
    print("\nStatus flag counts:")
    print(json.dumps(summary["status_counts"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
