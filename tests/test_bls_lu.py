"""Unit tests for the reusable BLS CPS Union (lu) parser and cleaner."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pandas as pd
import pytest

from dsm_project.data.bls_lu import (
    BLSLuBuildResult,
    build_clean_bls_lu,
    clean_cell,
    load_and_enrich_series,
    load_and_reconcile_observations,
    parse_bls_tsv,
    resolve_footnote_text,
    write_clean_bls_lu,
)

FIXTURE_DIR = Path(__file__).parents[1] / "data" / "fixtures" / "bls_lu_sample"


def test_clean_cell_strips_whitespace_and_control_chars() -> None:
    """Verify leading/trailing whitespace and control characters are removed."""

    assert clean_cell("  \x00LUU0202851800\x0b\t ") == "LUU0202851800"
    assert clean_cell("\x1f6.2\x7f") == "6.2"
    assert clean_cell("VerkÃ¤ufer/-in") == "Verkäufer/-in"
    assert clean_cell("Verka\u0308ufer/-in") == "Verkäufer/-in"


def test_parse_bls_tsv_handles_trailing_tabs_and_preserves_codes() -> None:
    """Verify trailing empty tabs in lu.periodicity do not break parsing."""

    periodicity = parse_bls_tsv(FIXTURE_DIR / "lu.periodicity")
    assert list(periodicity.columns) == ["periodicity_code", "periodicity_text"]
    assert periodicity.to_dict(orient="records") == [
        {"periodicity_code": "A", "periodicity_text": "Annual"},
        {"periodicity_code": "Q", "periodicity_text": "Quarterly"},
    ]

    series = parse_bls_tsv(FIXTURE_DIR / "lu.series")
    assert series.loc[0, "fips_code"] == "00"
    assert series.loc[0, "series_id"] == "LUU0202851800"


def test_parse_bls_tsv_rejects_unexpected_extra_nonempty_fields(tmp_path: Path) -> None:
    """Verify malformed rows with extra non-empty columns raise ValueError."""

    bad_file = tmp_path / "bad.tsv"
    bad_file.write_text("col_a\tcol_b\n1\t2\textra\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Unexpected extra fields"):
        parse_bls_tsv(bad_file)


def test_resolve_footnote_text_handles_empty_multiple_and_unknown_codes() -> None:
    """Verify single, multi-code, empty, and unknown footnote formatting."""

    mapping = {"5": "Pre-2000 note.", "11": "2025 note."}
    assert resolve_footnote_text("", mapping) == ""
    assert resolve_footnote_text("5, 11", mapping) == "Pre-2000 note. | 2025 note."
    assert resolve_footnote_text("99", mapping) == "[unmapped footnote code: 99]"


def test_load_and_enrich_series_joins_human_readable_labels() -> None:
    """Verify lu.series joins all expected dimension labels."""

    series, footnotes = load_and_enrich_series(FIXTURE_DIR)
    assert len(series) == 3
    assert "7" in footnotes

    row = series.loc[series["series_id"] == "LUU0204899901"].iloc[0]
    assert row["unin_text"] == "Members of unions"
    assert (
        row["earn_text"]
        == "Median usual weekly earnings - in current dollars (second quartile)"
    )
    assert row["occupation_text"] == "Management occupations"
    assert row["fips_text"] == "California"
    assert row["seasonal_text"] == "Not Seasonally Adjusted"


def test_load_and_enrich_series_rejects_duplicate_series_ids(tmp_path: Path) -> None:
    """Verify duplicate series_id entries fail loudly."""

    fixture_copy = tmp_path / "bls"
    shutil.copytree(FIXTURE_DIR, fixture_copy)
    series_path = fixture_copy / "lu.series"
    lines = series_path.read_text(encoding="utf-8").splitlines()
    series_path.write_text("\n".join([*lines, lines[1]]) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Duplicate series_id"):
        load_and_enrich_series(fixture_copy)


def test_load_and_reconcile_observations_flags_suppressed_values_and_reconciles() -> (
    None
):
    """Verify suppressed '-' values stay NaN and Current/AllData reconcile cleanly."""

    observations, reconciliation = load_and_reconcile_observations(FIXTURE_DIR)
    assert reconciliation == {
        "alldata_rows": 5,
        "current_rows": 4,
        "overlap_rows": 4,
        "current_only_rows": 0,
        "alldata_only_rows": 1,
        "overlap_value_disagreements": 0,
        "overlap_footnote_disagreements": 0,
    }

    suppressed = observations.loc[
        (observations["series_id"] == "LUU0204899901") & (observations["year"] == 2024)
    ].iloc[0]
    assert pd.isna(suppressed["value"])
    assert suppressed["value_raw"] == "-"
    assert bool(suppressed["is_missing_value"]) is True
    assert suppressed["value_status"] == "suppressed_or_missing"
    assert suppressed["footnote_codes"] == "7"
    assert bool(suppressed["has_footnote"]) is True


def test_build_and_write_clean_bls_lu_outputs_artifacts(tmp_path: Path) -> None:
    """Verify full build and write pipeline on the offline structural fixture."""

    result = build_clean_bls_lu(FIXTURE_DIR)
    assert isinstance(result, BLSLuBuildResult)
    assert result.summary["row_counts"] == {
        "series": 3,
        "observations": 5,
        "observed_numeric_values": 4,
        "missing_or_suppressed_values": 1,
        "rows_with_footnotes": 4,
    }
    assert result.summary["coverage"]["min_year"] == 1983
    assert result.summary["coverage"]["max_year"] == 2025
    assert result.summary["missing_value_markers"] == {"-": 1}

    out_dir = tmp_path / "finalized"
    artifacts = write_clean_bls_lu(result, out_dir)
    assert (out_dir / "lu_observations_clean.csv").is_file()
    assert (out_dir / "lu_series_clean.csv").is_file()
    assert (out_dir / "summary.json").is_file()
    assert set(artifacts) == {"observations_csv", "series_csv", "summary_json"}

    summary_disk = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary_disk["outputs"]["observations_csv"]["sha256"]
    assert (out_dir / "lu_observations_clean.csv").read_bytes()[:3] == b"\xef\xbb\xbf"
    cleaned = pd.read_csv(out_dir / "lu_observations_clean.csv", encoding="utf-8-sig")
    assert "unin_text" in cleaned.columns
    assert "footnote_text" in cleaned.columns
    assert len(cleaned) == 5
