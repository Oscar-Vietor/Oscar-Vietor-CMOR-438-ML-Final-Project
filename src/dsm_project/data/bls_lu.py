"""Reusable parser, validator, and cleaner for BLS CPS Union (lu) flat files."""

from __future__ import annotations

import hashlib
import json
import logging
import re
import unicodedata
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from dsm_project.data.bibb_dazubi import repair_mojibake

LOGGER = logging.getLogger(__name__)

# Matches ASCII C0/C1 control characters and DEL so raw strings are sanitized cleanly.
_CONTROL_CHAR_RE = re.compile(r"[\x00-\x1f\x7f-\x9f]")

_MISSING_MARKERS = frozenset({"", "-", ".", "NA", "N/A", "NULL", "nan", "NaN"})

# Declarative specification:
# (lookup_filename, series_key_col, lookup_key_col, label_col).
LOOKUP_SPECS: tuple[tuple[str, str, str, str], ...] = (
    ("lu.unin", "unin_code", "unin_code", "unin_text"),
    ("lu.earn", "earn_code", "earn_code", "earn_text"),
    ("lu.occupation", "occupation_code", "occupation_code", "occupation_text"),
    ("lu.indy", "indy_code", "indy_code", "indy_text"),
    ("lu.fips", "fips_code", "fips_code", "fips_text"),
    ("lu.ages", "ages_code", "ages_code", "ages_text"),
    ("lu.class", "class_code", "class_code", "class_text"),
    ("lu.education", "education_code", "education_code", "education_text"),
    ("lu.race", "race_code", "race_code", "race_text"),
    ("lu.orig", "orig_code", "orig_code", "orig_text"),
    ("lu.sexs", "sexs_code", "sexs_code", "sexs_text"),
    ("lu.lfst", "lfst_code", "lfst_code", "lfst_text"),
    ("lu.pcts", "pcts_code", "pcts_code", "pcts_text"),
    ("lu.tdata", "tdata_code", "tdata_code", "tdata_text"),
    ("lu.seasonal", "seasonal", "seasonal_code", "seasonal_text"),
)

DIMENSION_LABEL_COLUMNS: tuple[str, ...] = tuple(spec[3] for spec in LOOKUP_SPECS)


@dataclass(frozen=True, slots=True)
class BLSLuBuildResult:
    """Cleaned BLS CPS Union Affiliation (``lu``) tables and build summary.

    Attributes
    ----------
    series
        Cleaned ``lu.series`` metadata joined with dimension and footnote text.
    observations
        Reconciled annual observation panel (``1983–2025``) with explicit
        ``value_raw``, ``value_status``, and ``source_file`` provenance.
    summary
        Audit dictionary with row counts, year bounds, and footnote/suppression
        totals.
    """

    series: pd.DataFrame
    observations: pd.DataFrame
    summary: dict[str, Any]


def clean_cell(value: str) -> str:
    """Strip whitespace/control chars, normalize NFC, and repair mojibake.

    Parameters
    ----------
    value
        Raw text token read from a BLS tab-delimited flat file.

    Returns
    -------
    str
        Cleaned NFC string with control characters and edge whitespace removed.
    """

    repaired = unicodedata.normalize("NFC", repair_mojibake(value))
    cleaned = _CONTROL_CHAR_RE.sub("", repaired)
    return cleaned.strip()


def parse_bls_tsv(path: Path) -> pd.DataFrame:
    """Parse a tab-delimited BLS flat file while preserving padded code strings.

    Handles trailing empty tab fields (such as those in ``lu.periodicity``) and
    strips whitespace and control characters from every header and data cell.

    Parameters
    ----------
    path
        Path to a BLS ``lu.*`` tab-delimited flat file.

    Returns
    -------
    pandas.DataFrame
        DataFrame with ``string`` dtype across all columns so leading zeros in
        dimension codes remain intact.

    Raises
    ------
    FileNotFoundError
        If ``path`` does not exist.
    ValueError
        If the file is empty, has an invalid header, or contains non-empty
        extra fields beyond the declared header width.
    """

    if not path.is_file():
        raise FileNotFoundError(f"Missing required BLS flat file: {path}")

    raw_text = path.read_text(encoding="utf-8-sig", errors="replace")
    lines = [line for line in raw_text.splitlines() if clean_cell(line)]
    if not lines:
        raise ValueError(f"BLS flat file is empty: {path}")

    raw_headers = [clean_cell(col) for col in lines[0].split("\t")]
    while raw_headers and raw_headers[-1] == "":
        raw_headers.pop()
    if not raw_headers or any(col == "" for col in raw_headers):
        raise ValueError(f"Invalid header row in {path}: {lines[0]!r}")

    num_cols = len(raw_headers)
    parsed_rows: list[list[str]] = []
    for line_no, raw_line in enumerate(lines[1:], start=2):
        fields = [clean_cell(cell) for cell in raw_line.split("\t")]
        if len(fields) > num_cols:
            trailing = fields[num_cols:]
            if any(cell != "" for cell in trailing):
                raise ValueError(
                    f"Unexpected extra fields in {path} line {line_no}: {trailing!r}"
                )
            fields = fields[:num_cols]
        elif len(fields) < num_cols:
            fields.extend([""] * (num_cols - len(fields)))
        parsed_rows.append(fields)

    return pd.DataFrame(parsed_rows, columns=raw_headers, dtype="string")


def _load_lookup_map(
    raw_dir: Path,
    filename: str,
    key_col: str,
    value_col: str,
) -> dict[str, str]:
    """Load one two-column (or multi-column) BLS lookup table into a dict."""

    frame = parse_bls_tsv(raw_dir / filename)
    if key_col not in frame.columns or value_col not in frame.columns:
        raise ValueError(
            f"Lookup {filename} missing required columns {key_col!r}, {value_col!r}"
        )
    return dict(
        zip(
            frame[key_col].astype(str),
            frame[value_col].astype(str),
            strict=True,
        )
    )


def resolve_footnote_text(
    footnote_codes: str,
    footnote_map: dict[str, str],
) -> str:
    """Resolve BLS footnote code tokens into pipe-delimited descriptions.

    Parameters
    ----------
    footnote_codes
        Whitespace- or comma-delimited code string from ``lu.data.*`` or
        ``lu.series``.
    footnote_map
        Mapping loaded from ``lu.footnote`` pairing codes to descriptions.

    Returns
    -------
    str
        Pipe-joined footnote descriptions (empty string when unannotated).
    """

    cleaned = clean_cell(footnote_codes)
    if not cleaned:
        return ""
    tokens = [tok for tok in re.split(r"[\s,]+", cleaned) if tok]
    resolved = [
        footnote_map.get(tok, f"[unmapped footnote code: {tok}]") for tok in tokens
    ]
    return " | ".join(resolved)


def load_and_enrich_series(raw_dir: Path) -> tuple[pd.DataFrame, dict[str, str]]:
    """Parse ``lu.series`` and join all dimension and footnote lookup labels.

    Parameters
    ----------
    raw_dir
        Directory containing ``lu.series`` and BLS ``lu.*`` lookup files.

    Returns
    -------
    tuple[pandas.DataFrame, dict[str, str]]
        Enriched series metadata DataFrame alongside the ``lu.footnote`` lookup
        dictionary.

    Raises
    ------
    ValueError
        If duplicate ``series_id`` entries appear or expected dimension columns
        are missing from ``lu.series``.
    """

    series = parse_bls_tsv(raw_dir / "lu.series")
    if not series["series_id"].is_unique:
        raise ValueError("Duplicate series_id values found in lu.series")

    footnote_map = _load_lookup_map(
        raw_dir, "lu.footnote", "footnote_code", "footnote_text"
    )

    for filename, series_key, lookup_key, label_col in LOOKUP_SPECS:
        if series_key not in series.columns:
            raise ValueError(
                f"lu.series missing expected dimension column {series_key!r}"
            )
        mapping = _load_lookup_map(raw_dir, filename, lookup_key, label_col)
        mapped = series[series_key].astype(str).map(mapping)
        unmapped_count = int(mapped.isna().sum())
        if unmapped_count:
            LOGGER.warning(
                "Dimension %s had %d unmapped values against %s",
                series_key,
                unmapped_count,
                filename,
            )
        series[label_col] = mapped.fillna("").astype("string")

    series["series_footnote_text"] = (
        series["footnote_codes"]
        .astype(str)
        .map(lambda code: resolve_footnote_text(code, footnote_map))
        .astype("string")
    )
    for year_col in ("begin_year", "end_year"):
        if year_col in series.columns:
            series[year_col] = pd.to_numeric(series[year_col], errors="raise").astype(
                "Int64"
            )

    return series, footnote_map


def _parse_data_file(path: Path, source_name: str) -> pd.DataFrame:
    """Parse one BLS ``lu.data.*`` file and preserve raw vs numeric value state."""

    frame = parse_bls_tsv(path)
    expected = ("series_id", "year", "period", "value", "footnote_codes")
    missing_cols = [col for col in expected if col not in frame.columns]
    if missing_cols:
        raise ValueError(f"{path} missing expected columns: {missing_cols}")

    out = frame.loc[:, list(expected)].copy()
    out["year"] = pd.to_numeric(out["year"], errors="raise").astype("Int64")
    out["value_raw"] = out["value"].astype("string")

    is_explicit_marker = out["value_raw"].isin(_MISSING_MARKERS)
    numeric_values = pd.to_numeric(
        out["value_raw"].mask(is_explicit_marker, pd.NA),
        errors="coerce",
    )
    unexpected_non_numeric = numeric_values.isna() & ~is_explicit_marker
    if unexpected_non_numeric.any():
        bad_tokens = sorted(
            out.loc[unexpected_non_numeric, "value_raw"].unique().tolist()
        )
        raise ValueError(
            f"Unexpected non-numeric value tokens in {path.name}: {bad_tokens}"
        )

    out["value"] = numeric_values.astype("float64")
    out["is_missing_value"] = out["value"].isna()
    out["value_status"] = out["is_missing_value"].map(
        lambda missing: "suppressed_or_missing" if missing else "observed"
    )
    out["has_footnote"] = out["footnote_codes"].astype(str).str.strip().ne("")
    out["source_file"] = source_name
    return out


def load_and_reconcile_observations(
    raw_dir: Path,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Load ``lu.data.1.AllData`` and ``lu.data.0.Current`` and reconcile keys.

    Deduplicates overlapping ``(series_id, year, period)`` keys by preferring
    ``lu.data.0.Current`` and audits any value or footnote disagreements.

    Parameters
    ----------
    raw_dir
        Directory containing raw BLS ``lu.data.*`` files.

    Returns
    -------
    tuple[pandas.DataFrame, dict[str, int]]
        Combined sorted observation DataFrame and reconciliation statistics.

    Raises
    ------
    FileNotFoundError
        If neither ``lu.data.1.AllData`` nor ``lu.data.0.Current`` exists.
    """

    all_path = raw_dir / "lu.data.1.AllData"
    cur_path = raw_dir / "lu.data.0.Current"
    if not all_path.is_file() and not cur_path.is_file():
        raise FileNotFoundError(
            f"Neither lu.data.1.AllData nor lu.data.0.Current exists in {raw_dir}"
        )

    all_df = (
        _parse_data_file(all_path, "lu.data.1.AllData") if all_path.is_file() else None
    )
    cur_df = (
        _parse_data_file(cur_path, "lu.data.0.Current") if cur_path.is_file() else None
    )

    key_cols = ["series_id", "year", "period"]
    reconciliation = {
        "alldata_rows": 0 if all_df is None else len(all_df),
        "current_rows": 0 if cur_df is None else len(cur_df),
        "overlap_rows": 0,
        "current_only_rows": 0,
        "alldata_only_rows": 0,
        "overlap_value_disagreements": 0,
        "overlap_footnote_disagreements": 0,
    }

    if all_df is not None and cur_df is not None:
        merged = all_df.merge(
            cur_df,
            on=key_cols,
            how="inner",
            suffixes=("_all", "_cur"),
        )
        reconciliation["overlap_rows"] = len(merged)
        reconciliation["alldata_only_rows"] = len(all_df) - len(merged)
        reconciliation["current_only_rows"] = len(cur_df) - len(merged)

        val_diff = ~(
            (merged["value_raw_all"] == merged["value_raw_cur"])
            | (merged["value_all"].isna() & merged["value_cur"].isna())
        )
        fn_diff = merged["footnote_codes_all"] != merged["footnote_codes_cur"]
        reconciliation["overlap_value_disagreements"] = int(val_diff.sum())
        reconciliation["overlap_footnote_disagreements"] = int(fn_diff.sum())

        combined = pd.concat([cur_df, all_df], ignore_index=True)
        # Prefer lu.data.0.Current if a future snapshot updates recent rows first.
        combined = combined.drop_duplicates(subset=key_cols, keep="first")
    elif all_df is not None:
        combined = all_df
    else:
        assert cur_df is not None
        combined = cur_df

    combined = combined.sort_values(key_cols).reset_index(drop=True)
    return combined, reconciliation


def build_clean_bls_lu(raw_dir: Path) -> BLSLuBuildResult:
    """Build cleaned, joined BLS Union (``lu``) series and observation tables.

    Parameters
    ----------
    raw_dir
        Directory containing raw downloaded BLS ``lu.*`` flat files.

    Returns
    -------
    BLSLuBuildResult
        Enriched ``series`` table, observation-level ``observations`` join,
        and audit ``summary`` metadata.

    Raises
    ------
    ValueError
        If observation rows reference ``series_id`` values absent from
        ``lu.series`` or if observation keys duplicate after reconciliation.
    """

    series, footnote_map = load_and_enrich_series(raw_dir)
    observations, reconciliation = load_and_reconcile_observations(raw_dir)

    periodicity_map = _load_lookup_map(
        raw_dir, "lu.periodicity", "periodicity_code", "periodicity_text"
    )
    observations["periodicity_code"] = (
        observations["period"].astype(str).str.slice(0, 1).astype("string")
    )
    observations["periodicity_text"] = (
        observations["periodicity_code"].astype(str).map(periodicity_map).fillna("")
    ).astype("string")

    observations["footnote_text"] = (
        observations["footnote_codes"]
        .astype(str)
        .map(lambda code: resolve_footnote_text(code, footnote_map))
        .astype("string")
    )

    missing_series = set(observations["series_id"]) - set(series["series_id"])
    if missing_series:
        raise ValueError(
            f"Observations reference series_id missing from lu.series: "
            f"{sorted(missing_series)[:5]}"
        )

    series_for_join = series.drop(columns=["footnote_codes"], errors="ignore")
    joined = observations.merge(
        series_for_join,
        on="series_id",
        how="left",
        validate="many_to_one",
    )

    ordered_cols = [
        "series_id",
        "year",
        "period",
        "periodicity_code",
        "periodicity_text",
        "value",
        "value_raw",
        "is_missing_value",
        "value_status",
        "footnote_codes",
        "footnote_text",
        "has_footnote",
        "series_title",
        "unin_code",
        "unin_text",
        "earn_code",
        "earn_text",
        "occupation_code",
        "occupation_text",
        "indy_code",
        "indy_text",
        "fips_code",
        "fips_text",
        "ages_code",
        "ages_text",
        "class_code",
        "class_text",
        "education_code",
        "education_text",
        "race_code",
        "race_text",
        "orig_code",
        "orig_text",
        "sexs_code",
        "sexs_text",
        "lfst_code",
        "lfst_text",
        "pcts_code",
        "pcts_text",
        "tdata_code",
        "tdata_text",
        "seasonal",
        "seasonal_text",
        "series_footnote_text",
        "begin_year",
        "begin_period",
        "end_year",
        "end_period",
        "source_file",
    ]
    remaining_cols = [col for col in joined.columns if col not in ordered_cols]
    joined = joined.loc[:, ordered_cols + remaining_cols]

    raw_provenance: dict[str, Any] | None = None
    prov_path = raw_dir / "provenance.json"
    if prov_path.is_file():
        raw_provenance = json.loads(prov_path.read_text(encoding="utf-8"))

    lu_txt_path = raw_dir / "lu.txt"
    lu_txt_sha256 = (
        hashlib.sha256(lu_txt_path.read_bytes()).hexdigest()
        if lu_txt_path.is_file()
        else None
    )

    footnote_counts = (
        joined.loc[joined["has_footnote"], "footnote_codes"]
        .astype(str)
        .value_counts()
        .to_dict()
    )
    missing_raw_counts = (
        joined.loc[joined["is_missing_value"], "value_raw"]
        .astype(str)
        .value_counts()
        .to_dict()
    )

    dimension_cardinality = {
        col: int(series[col].nunique(dropna=False))
        for col in DIMENSION_LABEL_COLUMNS
        if col in series.columns
    }

    summary: dict[str, Any] = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "raw_dir": raw_dir.as_posix(),
        "raw_provenance": raw_provenance,
        "lu_txt_sha256": lu_txt_sha256,
        "row_counts": {
            "series": int(len(series)),
            "observations": int(len(joined)),
            "observed_numeric_values": int((~joined["is_missing_value"]).sum()),
            "missing_or_suppressed_values": int(joined["is_missing_value"].sum()),
            "rows_with_footnotes": int(joined["has_footnote"].sum()),
        },
        "reconciliation": reconciliation,
        "coverage": {
            "min_year": int(joined["year"].min()) if not joined.empty else None,
            "max_year": int(joined["year"].max()) if not joined.empty else None,
            "distinct_years": int(joined["year"].nunique()),
            "periods": sorted(joined["period"].astype(str).unique().tolist()),
            "periodicities": sorted(
                joined["periodicity_text"].astype(str).unique().tolist()
            ),
        },
        "available_dimensions": dimension_cardinality,
        "missing_value_markers": missing_raw_counts,
        "footnote_code_counts": footnote_counts,
        "footnote_definitions": footnote_map,
    }

    return BLSLuBuildResult(series=series, observations=joined, summary=summary)


def write_clean_bls_lu(
    result: BLSLuBuildResult,
    out_dir: Path,
) -> dict[str, dict[str, Any]]:
    """Write cleaned BLS ``lu`` CSVs and SHA-256 ``summary.json`` to disk.

    Parameters
    ----------
    result
        Build output produced by :func:`build_clean_bls_lu`.
    out_dir
        Destination directory (typically git-ignored under ``data/finalized/``).

    Returns
    -------
    dict[str, dict[str, Any]]
        Artifact metadata mapping (paths, byte sizes, SHA-256 digests) for
        ``observations_csv``, ``series_csv``, and ``summary_json``.
    """

    out_dir.mkdir(parents=True, exist_ok=True)
    obs_path = out_dir / "lu_observations_clean.csv"
    series_path = out_dir / "lu_series_clean.csv"
    summary_path = out_dir / "summary.json"

    result.observations.to_csv(obs_path, index=False, encoding="utf-8-sig")
    result.series.to_csv(series_path, index=False, encoding="utf-8-sig")

    artifacts: dict[str, dict[str, Any]] = {}
    for key, path in (
        ("observations_csv", obs_path),
        ("series_csv", series_path),
    ):
        payload = path.read_bytes()
        artifacts[key] = {
            "path": path.as_posix(),
            "bytes": len(payload),
            "sha256": hashlib.sha256(payload).hexdigest(),
        }

    full_summary = {
        **result.summary,
        "outputs": artifacts,
    }
    summary_path.write_text(json.dumps(full_summary, indent=2), encoding="utf-8")
    artifacts["summary_json"] = {
        "path": summary_path.as_posix(),
        "bytes": summary_path.stat().st_size,
        "sha256": hashlib.sha256(summary_path.read_bytes()).hexdigest(),
    }
    return artifacts
