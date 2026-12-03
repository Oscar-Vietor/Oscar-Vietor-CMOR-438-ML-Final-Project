"""Build cleaned Destatis Berufsbildungsstatistik (21211) datasets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from dsm_project.data.destatis_21211 import (
    DEFAULT_OUTPUT_DIR,
    DEFAULT_RAW_DIR,
    write_clean_destatis_21211,
)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for building finalized Destatis 21211 tables.

    Returns
    -------
    argparse.Namespace
        Parsed ``raw_dir`` and ``output_dir`` filesystem paths.
    """
    parser = argparse.ArgumentParser(
        description="Clean and standardize raw Destatis 21211 Excel workbooks.",
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=DEFAULT_RAW_DIR,
        help="Directory containing raw Destatis 21211 .xlsx files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for finalized Destatis 21211 CSVs and summary.json.",
    )
    return parser.parse_args()


def main() -> None:
    """Execute the Destatis 21211 cleaning pipeline and print audit stats.

    Notes
    -----
    Writes the four finalized CSV panels and ``summary.json`` into
    ``--output-dir`` (git-ignored under ``data/finalized/`` by default).
    """
    args = parse_args()
    written = write_clean_destatis_21211(
        raw_dir=args.raw_dir,
        output_dir=args.output_dir,
    )
    summary = json.loads(written["summary"].read_text(encoding="utf-8"))
    print(f"Wrote Destatis 21211 finalized outputs to {args.output_dir}:")
    for key, path in written.items():
        print(f"  - {key}: {path}")
    print("\nSummary statistics:")
    print(json.dumps(summary["tables"], indent=2, ensure_ascii=False))
    print("\nStatus flag counts:")
    print(json.dumps(summary["status_counts"], indent=2, ensure_ascii=False))
    print("\nMultiple-of-3 confidentiality audit:")
    print(json.dumps(summary["multiple_of_3_audit"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
