"""Build cleaned German BIBB DAZUBI datasets from downloaded Excel workbooks."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from dsm_project.data.bibb_dazubi import (
    build_clean_bibb_dazubi,
    write_clean_bibb_dazubi,
)

LOGGER = logging.getLogger("build_bibb_dazubi_clean")


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for raw input and finalized output directories.

    Returns
    -------
    argparse.Namespace
        Parsed ``raw_dir`` and ``out_dir`` filesystem paths.
    """

    parser = argparse.ArgumentParser(
        description="Clean and join German BIBB DAZUBI workbooks."
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path("data/raw/de_bibb_dazubi"),
        help="Directory containing raw BIBB dazubi_*.xlsx files and provenance.json.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data/finalized/de_bibb_dazubi"),
        help="Directory where cleaned CSVs and summary.json will be written.",
    )
    return parser.parse_args()


def main() -> None:
    """Run the BIBB DAZUBI cleaning pipeline, write outputs, and log stats.

    Notes
    -----
    Delegates parsing and auditing to :func:`build_clean_bibb_dazubi` and
    writes CSVs plus ``summary.json`` into git-ignored ``--out-dir``.
    """

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    args = parse_args()

    result = build_clean_bibb_dazubi(args.raw_dir)
    artifacts = write_clean_bibb_dazubi(result, args.out_dir)

    summary = result.summary
    counts = summary["row_counts"]
    kldb = summary["kldb2010_matching"]
    flags = summary["suppression_and_flags"]

    LOGGER.info(
        "Row counts: national=%d (%d occupations + %d total), "
        "states=%d (%d state-occupations + %d totals), "
        "crosswalk=%d, foreign_timeseries=%d",
        counts["national_total_rows_including_insgesamt"],
        counts["national_occupation_rows"],
        counts["national_insgesamt_rows"],
        counts["state_total_rows_including_insgesamt"],
        counts["state_occupation_rows"],
        counts["state_insgesamt_rows"],
        counts["kldb2010_crosswalk_rows"],
        counts["foreign_share_timeseries_rows"],
    )
    LOGGER.info(
        "KldB 2010 matching: national=%d matched / %d unmapped (%s); "
        "states=%d matched / %d unmapped",
        kldb["national_matched_5_code"],
        kldb["national_unmapped"],
        kldb["national_match_sources"],
        kldb["state_matched_5_code"],
        kldb["state_unmapped"],
    )
    LOGGER.info(
        "Suppression & confidentiality audit: national_statuses=%s, "
        "state_statuses=%s, lq_E_flags=(nat=%d, state=%d), "
        "mult3_violations=(nat=%d, state=%d), nrw_2024_caution_rows=%d",
        flags["national_cell_statuses"],
        flags["state_cell_statuses"],
        flags["national_lq_method_E_count"],
        flags["state_lq_method_E_count"],
        flags["national_multiple_of_3_violations"],
        flags["state_multiple_of_3_violations"],
        flags["state_nrw_2024_part_time_caution_rows"],
    )
    LOGGER.info(
        "Wrote finalized artifacts to %s: %s",
        args.out_dir,
        {k: v["path"] for k, v in artifacts.items()},
    )


if __name__ == "__main__":
    main()
