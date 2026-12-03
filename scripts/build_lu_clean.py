"""Build cleaned BLS CPS Union (lu) datasets from raw downloaded flat files."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from dsm_project.data.bls_lu import build_clean_bls_lu, write_clean_bls_lu

LOGGER = logging.getLogger("build_lu_clean")


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for raw input and finalized output directories.

    Returns
    -------
    argparse.Namespace
        Parsed ``raw_dir`` and ``out_dir`` filesystem paths.
    """

    parser = argparse.ArgumentParser(
        description="Clean and join BLS CPS Union (lu) flat files."
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path("data/raw/us_unions"),
        help="Directory containing raw BLS lu.* files and provenance.json.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data/finalized/us_unions"),
        help="Directory where cleaned CSVs and summary.json will be written.",
    )
    return parser.parse_args()


def main() -> None:
    """Run the BLS ``lu`` cleaning pipeline, write outputs, and log stats.

    Notes
    -----
    Calls :func:`build_clean_bls_lu` and :func:`write_clean_bls_lu`, writing
    cleaned observation/series CSVs and ``summary.json`` to ``--out-dir``.
    """

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    args = parse_args()

    result = build_clean_bls_lu(args.raw_dir)
    artifacts = write_clean_bls_lu(result, args.out_dir)

    summary = result.summary
    counts = summary["row_counts"]
    reconciliation = summary["reconciliation"]
    coverage = summary["coverage"]

    LOGGER.info(
        "Row counts: series=%d, observations=%d, observed=%d, "
        "missing_or_suppressed=%d, with_footnotes=%d",
        counts["series"],
        counts["observations"],
        counts["observed_numeric_values"],
        counts["missing_or_suppressed_values"],
        counts["rows_with_footnotes"],
    )
    LOGGER.info(
        "Current vs AllData reconciliation: alldata=%d, current=%d, overlap=%d, "
        "alldata_only=%d, current_only=%d, value_diffs=%d, footnote_diffs=%d",
        reconciliation["alldata_rows"],
        reconciliation["current_rows"],
        reconciliation["overlap_rows"],
        reconciliation["alldata_only_rows"],
        reconciliation["current_only_rows"],
        reconciliation["overlap_value_disagreements"],
        reconciliation["overlap_footnote_disagreements"],
    )
    LOGGER.info(
        "Year/period coverage: %s-%s (%d years), periods=%s, periodicities=%s",
        coverage["min_year"],
        coverage["max_year"],
        coverage["distinct_years"],
        coverage["periods"],
        coverage["periodicities"],
    )
    LOGGER.info(
        "Available dimensions (unique labels): %s",
        summary["available_dimensions"],
    )
    LOGGER.info("Missing value markers: %s", summary["missing_value_markers"])
    LOGGER.info("Footnote counts: %s", summary["footnote_code_counts"])
    LOGGER.info(
        "Wrote finalized artifacts to %s: %s",
        args.out_dir,
        {k: v["path"] for k, v in artifacts.items()},
    )


if __name__ == "__main__":
    main()
