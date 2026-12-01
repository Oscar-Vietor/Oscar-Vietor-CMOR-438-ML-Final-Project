"""Ingestion and cleaning utilities for U.S. DOL apprenticeship datasets."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from html.parser import HTMLParser
from pathlib import Path

import pandas as pd

from dsm_project.data.bibb_dazubi import clean_text
from dsm_project.data.destatis_21211 import compute_sha256

DEFAULT_RAW_DIR = Path("data/raw/us_apprenticeship")
DEFAULT_OUTPUT_DIR = Path("data/finalized/us_apprenticeship")

US_STATE_NAME_TO_CODE: dict[str, tuple[str, str, str]] = {
    "alabama": ("AL", "Alabama", "state_or_dc"),
    "alaska": ("AK", "Alaska", "state_or_dc"),
    "arizona": ("AZ", "Arizona", "state_or_dc"),
    "arkansas": ("AR", "Arkansas", "state_or_dc"),
    "california": ("CA", "California", "state_or_dc"),
    "colorado": ("CO", "Colorado", "state_or_dc"),
    "connecticut": ("CT", "Connecticut", "state_or_dc"),
    "delaware": ("DE", "Delaware", "state_or_dc"),
    "district of columbia": ("DC", "District of Columbia", "state_or_dc"),
    "district of colombia": ("DC", "District of Columbia", "state_or_dc"),
    "florida": ("FL", "Florida", "state_or_dc"),
    "georgia": ("GA", "Georgia", "state_or_dc"),
    "hawaii": ("HI", "Hawaii", "state_or_dc"),
    "idaho": ("ID", "Idaho", "state_or_dc"),
    "illinois": ("IL", "Illinois", "state_or_dc"),
    "indiana": ("IN", "Indiana", "state_or_dc"),
    "iowa": ("IA", "Iowa", "state_or_dc"),
    "kansas": ("KS", "Kansas", "state_or_dc"),
    "kentucky": ("KY", "Kentucky", "state_or_dc"),
    "louisiana": ("LA", "Louisiana", "state_or_dc"),
    "maine": ("ME", "Maine", "state_or_dc"),
    "maryland": ("MD", "Maryland", "state_or_dc"),
    "massachusetts": ("MA", "Massachusetts", "state_or_dc"),
    "michigan": ("MI", "Michigan", "state_or_dc"),
    "minnesota": ("MN", "Minnesota", "state_or_dc"),
    "mississippi": ("MS", "Mississippi", "state_or_dc"),
    "missouri": ("MO", "Missouri", "state_or_dc"),
    "montana": ("MT", "Montana", "state_or_dc"),
    "nebraska": ("NE", "Nebraska", "state_or_dc"),
    "nevada": ("NV", "Nevada", "state_or_dc"),
    "new hampshire": ("NH", "New Hampshire", "state_or_dc"),
    "new jersey": ("NJ", "New Jersey", "state_or_dc"),
    "new mexico": ("NM", "New Mexico", "state_or_dc"),
    "new york": ("NY", "New York", "state_or_dc"),
    "north carolina": ("NC", "North Carolina", "state_or_dc"),
    "north dakota": ("ND", "North Dakota", "state_or_dc"),
    "ohio": ("OH", "Ohio", "state_or_dc"),
    "oklahoma": ("OK", "Oklahoma", "state_or_dc"),
    "oregon": ("OR", "Oregon", "state_or_dc"),
    "pennsylvania": ("PA", "Pennsylvania", "state_or_dc"),
    "rhode island": ("RI", "Rhode Island", "state_or_dc"),
    "south carolina": ("SC", "South Carolina", "state_or_dc"),
    "south dakota": ("SD", "South Dakota", "state_or_dc"),
    "tennessee": ("TN", "Tennessee", "state_or_dc"),
    "texas": ("TX", "Texas", "state_or_dc"),
    "utah": ("UT", "Utah", "state_or_dc"),
    "vermont": ("VT", "Vermont", "state_or_dc"),
    "virginia": ("VA", "Virginia", "state_or_dc"),
    "washington": ("WA", "Washington", "state_or_dc"),
    "west virginia": ("WV", "West Virginia", "state_or_dc"),
    "wisconsin": ("WI", "Wisconsin", "state_or_dc"),
    "wyoming": ("WY", "Wyoming", "state_or_dc"),
    "american samoa": ("AS", "American Samoa", "territory"),
    "federated states of micronesia": (
        "FM",
        "Federated States of Micronesia",
        "territory",
    ),
    "guam": ("GU", "Guam", "territory"),
    "marshall islands": ("MH", "Marshall Islands", "territory"),
    "northern marianas": ("MP", "Northern Mariana Islands", "territory"),
    "northern mariana islands": ("MP", "Northern Mariana Islands", "territory"),
    "palau": ("PW", "Palau", "territory"),
    "puerto rico": ("PR", "Puerto Rico", "territory"),
    "virgin islands": ("VI", "U.S. Virgin Islands", "territory"),
    "u.s. virgin islands": ("VI", "U.S. Virgin Islands", "territory"),
    "national programs": ("NAT_PROG", "National Programs", "national_program"),
    "grand total": ("GRAND_TOTAL", "Grand Total", "aggregate_total"),
    "total": ("GRAND_TOTAL", "Grand Total", "aggregate_total"),
}
CODE_TO_STATE_INFO: dict[str, tuple[str, str, str]] = {
    code: (code, canonical, kind)
    for code, canonical, kind in US_STATE_NAME_TO_CODE.values()
    if len(code) == 2
}

NA_TOKENS = {"na", "n/a", "not available"}
DASH_TOKENS = {"-", "—", "–", "--"}
SUPPRESSED_TOKENS = {"*", "**", "***", "s", "d", "x", "suppressed", "redacted"}

OA_WIDGET_SECTIONS: dict[int, tuple[str, str]] = {
    0: ("ABA Round 1", "Participant Serving"),
    1: ("ABA Round 1", "Capacity Building"),
    2: ("SAEF Round 1", "Base Formula Funding Option"),
    3: ("SAEF Round 1", "Competitive Funding Option"),
    4: ("TradesFutures", "TradesFutures Cooperative Agreement"),
}

_STATE_METRIC_ALIASES: dict[str, str] = {
    "active apprentices": "active_apprentices",
    "active apprentice": "active_apprentices",
    "active during apprentices": "active_apprentices",
    "new apprentices": "new_apprentices",
    "completers": "completers",
    "graduates": "completers",
    "total completers": "completers",
    "active programs": "active_programs",
    "active during programs": "active_programs",
    "new programs": "new_programs",
}

_BREAKDOWN_DIMENSIONS: dict[str, str] = {
    "gender": "gender",
    "race": "race",
    "ethnicity": "ethnicity",
    "age": "age",
    "veteran status": "veteran_status",
    "program type": "program_type",
    "occupation": "occupation",
    "occupation title": "occupation",
    "industry": "industry",
    "industry title": "industry",
}


@dataclass(frozen=True)
class USApprenticeshipParsedValue:
    """Structured parse result for a U.S. DOL apprenticeship cell value."""

    raw_value: str
    numeric_value: float | None
    unit: str
    status: str


@dataclass(frozen=True)
class USApprenticeshipBuildResult:
    """Container holding finalized U.S. apprenticeship DataFrames and metadata."""

    national_timeseries: pd.DataFrame
    state_panel: pd.DataFrame
    federal_breakdowns: pd.DataFrame
    oa_grantee_performance: pd.DataFrame
    summary: dict[str, object]


class _HTMLTableExtractor(HTMLParser):
    """Lightweight stdlib HTML table extractor for DOL ETA statistical tables."""

    def __init__(self) -> None:
        super().__init__()
        self.in_table = False
        self.in_row = False
        self.in_cell = False
        self.tables: list[list[list[str]]] = []
        self._cur_table: list[list[str]] = []
        self._cur_row: list[str] = []
        self._cur_cell: list[str] = []

    def handle_starttag(
        self,
        tag: str,
        attrs: list[tuple[str, str | None]],
    ) -> None:
        del attrs
        if tag == "table":
            self.in_table = True
            self._cur_table = []
        elif tag == "tr" and self.in_table:
            self.in_row = True
            self._cur_row = []
        elif tag in ("th", "td") and self.in_row:
            self.in_cell = True
            self._cur_cell = []

    def handle_endtag(self, tag: str) -> None:
        if tag in ("th", "td") and self.in_cell:
            self.in_cell = False
            self._cur_row.append(clean_text("".join(self._cur_cell)))
        elif tag == "tr" and self.in_row:
            self.in_row = False
            if self._cur_row:
                self._cur_table.append(self._cur_row)
        elif tag == "table" and self.in_table:
            self.in_table = False
            self.tables.append(self._cur_table)

    def handle_data(self, data: str) -> None:
        if self.in_cell:
            self._cur_cell.append(data)


def parse_us_apprenticeship_value(
    raw_value: str | int | float | None,
    *,
    metric_kind: str = "count",
    treat_negative_one_as_suppressed: bool = False,
) -> USApprenticeshipParsedValue:
    """Parse U.S. DOL counts, rates, or USD while preserving status/suppression flags.

    Handles 'NA', '-', '*', '**', '***', footnote-suffixed numbers, and the
    DOL Office of Apprenticeship grantee suppression sentinel ``-1`` when enabled.
    """
    if raw_value is None:
        return USApprenticeshipParsedValue("", None, metric_kind, "missing")
    if isinstance(raw_value, bool):
        raise ValueError(f"Unexpected boolean US apprenticeship value: {raw_value!r}")

    raw_text = clean_text(str(raw_value))
    if not raw_text:
        return USApprenticeshipParsedValue("", None, metric_kind, "missing")

    lowered = raw_text.lower()
    if lowered in NA_TOKENS:
        return USApprenticeshipParsedValue(raw_text, None, metric_kind, "not_available")
    if raw_text in DASH_TOKENS:
        return USApprenticeshipParsedValue(
            raw_text,
            None,
            metric_kind,
            "not_reported_or_zero",
        )
    if lowered in SUPPRESSED_TOKENS:
        return USApprenticeshipParsedValue(
            raw_text,
            None,
            metric_kind,
            "suppressed_or_redacted",
        )

    unit = metric_kind
    status = "ok"
    candidate = raw_text
    if candidate.endswith(("*", "†")):
        candidate = candidate.rstrip("*† ").strip()
        status = "footnote_marked"
    if "%" in candidate:
        unit = "percent"
        candidate = candidate.replace("%", "")
    if "$" in candidate:
        unit = "usd"
        candidate = candidate.replace("$", "")

    normalized = candidate.replace(",", "").strip()
    try:
        numeric = float(normalized)
    except ValueError:
        return USApprenticeshipParsedValue(raw_text, None, unit, "unparsed_text")

    if treat_negative_one_as_suppressed and numeric == -1.0:
        return USApprenticeshipParsedValue(raw_text, None, unit, "suppressed_pii")

    return USApprenticeshipParsedValue(raw_text, numeric, unit, status)


def normalize_us_state(raw_state: str | None) -> dict[str, object]:
    """Canonicalize U.S. state/territory names, typos, and 2-letter codes."""
    cleaned = clean_text((raw_state or "").rstrip("* "))
    upper = cleaned.upper()
    lower = cleaned.lower()

    if upper in CODE_TO_STATE_INFO:
        code, canonical, kind = CODE_TO_STATE_INFO[upper]
    elif lower in US_STATE_NAME_TO_CODE:
        code, canonical, kind = US_STATE_NAME_TO_CODE[lower]
    else:
        code, canonical, kind = (upper or "UNKNOWN", cleaned or "Unknown", "unknown")

    is_total = kind in ("national_program", "aggregate_total")
    return {
        "raw_state": cleaned,
        "state_code": code,
        "state_name": canonical,
        "jurisdiction_kind": kind,
        "is_total_row": is_total,
    }


def _assign_parsed_metric(
    target: dict[str, object],
    prefix: str,
    raw_value: object,
    *,
    metric_kind: str = "count",
    treat_negative_one_as_suppressed: bool = False,
) -> None:
    """Attach `<prefix>_raw`, `<prefix>`, and `<prefix>_status` fields."""
    parsed = parse_us_apprenticeship_value(
        None if raw_value is None else str(raw_value),
        metric_kind=metric_kind,
        treat_negative_one_as_suppressed=treat_negative_one_as_suppressed,
    )
    target[f"{prefix}_raw"] = parsed.raw_value
    target[prefix] = parsed.numeric_value
    target[f"{prefix}_status"] = parsed.status


def _normalize_item_metric(item_label: str) -> str:
    """Normalize DOL ETA `Item` row names into canonical metric identifiers."""
    key = clean_text(item_label).lower().rstrip("* ")
    mapping = {
        "active apprentices": "active_apprentices",
        "active male": "active_male",
        "active female": "active_female",
        "new apprentices": "new_apprentices",
        "completers": "completers",
        "total completers": "completers",
        "active programs": "active_programs",
        "new programs": "new_programs",
    }
    return mapping.get(key, re.sub(r"[^a-z0-9]+", "_", key).strip("_"))


def _unwrap_table_header(rows: list[list[str]]) -> tuple[list[str], list[list[str]]]:
    """Handle banner-title tables (like FY 2011-2013 Top 10 Occupations)."""
    if not rows:
        return [], []
    if len(rows[0]) == 1 and len(rows) > 1 and len(rows[1]) > 1:
        return rows[1], rows[2:]
    return rows[0], rows[1:]


def _ingest_national_year_table(
    rows: list[list[str]],
    fiscal_year: int,
    source_file: str,
) -> list[dict[str, object]]:
    """Parse DOL ETA `Fiscal Year` wide annual summary table into long rows."""
    header, body = _unwrap_table_header(rows)
    col_map = [clean_text(h).lower().rstrip("* ") for h in header]
    metric_cols = (
        ("active apprentices", "active_apprentices"),
        ("new apprentices", "new_apprentices"),
        ("total completers", "completers"),
        ("completers", "completers"),
        ("active programs", "active_programs"),
        ("new programs", "new_programs"),
    )
    out: list[dict[str, object]] = []
    for row in body:
        if not row or not re.fullmatch(r"\d{4}", clean_text(row[0])):
            continue
        yr = int(clean_text(row[0]))
        row_padded = list(row) + [""] * max(0, len(col_map) - len(row))
        for raw_col, metric_name in metric_cols:
            if raw_col not in col_map:
                continue
            idx = col_map.index(raw_col)
            rec: dict[str, object] = {
                "series_scope": "national_total",
                "fiscal_year": yr,
                "metric_name": metric_name,
                "unit": "count",
                "source_release_fy": fiscal_year,
                "source_file": source_file,
            }
            _assign_parsed_metric(rec, "value", row_padded[idx], metric_kind="count")
            out.append(rec)
    return out


def _ingest_item_series_table(
    rows: list[list[str]],
    fiscal_year: int,
    source_file: str,
) -> list[dict[str, object]]:
    """Parse DOL ETA `Item | FY 2008 | ...` tables (USMAP or Federal Workload)."""
    header, body = _unwrap_table_header(rows)
    item_labels = [clean_text(r[0]).lower() for r in body if r]
    scope = (
        "usmap_military"
        if any("male" in lbl or "female" in lbl for lbl in item_labels)
        else "federal_workload_rapids"
    )
    year_indices: list[tuple[int, int]] = []
    for idx, col in enumerate(header[1:], start=1):
        match = re.search(r"(\d{4})", col)
        if match:
            year_indices.append((idx, int(match.group(1))))

    out: list[dict[str, object]] = []
    for row in body:
        if not row:
            continue
        metric_name = _normalize_item_metric(row[0])
        for col_idx, yr in year_indices:
            raw_val = row[col_idx] if col_idx < len(row) else ""
            rec: dict[str, object] = {
                "series_scope": scope,
                "fiscal_year": yr,
                "metric_name": metric_name,
                "unit": "count",
                "source_release_fy": fiscal_year,
                "source_file": source_file,
            }
            _assign_parsed_metric(rec, "value", raw_val, metric_kind="count")
            out.append(rec)
    return out


def _ingest_state_table(
    rows: list[list[str]],
    fiscal_year: int,
    source_file: str,
) -> list[dict[str, object]]:
    """Parse DOL ETA state-by-state table with active-definition audit flags."""
    header, body = _unwrap_table_header(rows)
    norm_hdr = [clean_text(h).lower().rstrip("* ") for h in header]
    active_def = (
        "active_during_period"
        if any("active during" in h for h in norm_hdr)
        else "active_end_of_period"
    )
    completer_lbl = "absent_in_source"
    for h in norm_hdr:
        if h in ("completers", "graduates", "total completers"):
            completer_lbl = h
            break

    col_to_metric = {
        idx: _STATE_METRIC_ALIASES[h]
        for idx, h in enumerate(norm_hdr)
        if h in _STATE_METRIC_ALIASES
    }
    expected_metrics = (
        "active_apprentices",
        "new_apprentices",
        "completers",
        "active_programs",
        "new_programs",
    )

    out: list[dict[str, object]] = []
    for row in body:
        if not row:
            continue
        first_cell = clean_text(row[0])
        if not first_cell or first_cell.lower() in ("state", "state name"):
            continue
        state_info = normalize_us_state(first_cell)
        rec: dict[str, object] = {
            "fiscal_year": fiscal_year,
            **state_info,
            "active_metric_definition": active_def,
            "completers_label_raw": completer_lbl,
            "source_file": source_file,
        }
        seen_metrics: set[str] = set()
        for col_idx, metric_name in col_to_metric.items():
            raw_cell = row[col_idx] if col_idx < len(row) else ""
            _assign_parsed_metric(rec, metric_name, raw_cell, metric_kind="count")
            seen_metrics.add(metric_name)
        for absent in expected_metrics:
            if absent not in seen_metrics:
                rec[f"{absent}_raw"] = ""
                rec[absent] = None
                rec[f"{absent}_status"] = "not_in_source_table"

        act = rec.get("active_apprentices")
        comp = rec.get("completers")
        if (
            isinstance(act, (int, float))
            and isinstance(comp, (int, float))
            and act > 0
        ):
            rec["completer_to_active_pct"] = round(100.0 * comp / act, 2)
        else:
            rec["completer_to_active_pct"] = None
        out.append(rec)
    return out


def _ingest_breakdown_table(
    rows: list[list[str]],
    fiscal_year: int,
    source_file: str,
) -> list[dict[str, object]]:
    """Parse DOL ETA Federal Workload demographic/union/occupation/industry tables."""
    header, body = _unwrap_table_header(rows)
    norm_hdr = [clean_text(h).lower().rstrip("* ") for h in header]
    dim = _BREAKDOWN_DIMENSIONS[norm_hdr[0]]

    onet_col_idx = norm_hdr.index("o*net code") if "o*net code" in norm_hdr else None
    metric_cols: list[tuple[int, str, str]] = []
    for idx, col_l in enumerate(norm_hdr[1:], start=1):
        if col_l == "o*net code":
            continue
        if col_l == "percent active apprentices":
            metric_cols.append((idx, "pct_active_apprentices", "percent"))
        elif col_l == "percent active programs":
            metric_cols.append((idx, "pct_active_programs", "percent"))
        elif col_l in _STATE_METRIC_ALIASES:
            metric_cols.append((idx, _STATE_METRIC_ALIASES[col_l], "count"))

    expected_cols = (
        ("active_apprentices", "count"),
        ("new_apprentices", "count"),
        ("completers", "count"),
        ("active_programs", "count"),
        ("new_programs", "count"),
        ("pct_active_apprentices", "percent"),
        ("pct_active_programs", "percent"),
    )

    out: list[dict[str, object]] = []
    for row in body:
        if not row or not clean_text(row[0]):
            continue
        category = clean_text(row[0])
        if category.lower() == norm_hdr[0]:
            continue
        onet_code = (
            clean_text(row[onet_col_idx])
            if onet_col_idx is not None and onet_col_idx < len(row)
            else None
        )
        is_union: bool | None = None
        if dim == "program_type":
            cat_l = category.lower()
            if "non-joint" in cat_l or "employer only" in cat_l:
                is_union = False
            elif "joint" in cat_l:
                is_union = True

        rec: dict[str, object] = {
            "fiscal_year": fiscal_year,
            "series_scope": "federal_workload_rapids",
            "dimension": dim,
            "category": category,
            "onet_code": onet_code,
            "program_type_is_union_joint": is_union,
            "is_total_row": category.lower().rstrip("* ") in ("total", "grand total"),
            "source_file": source_file,
        }
        seen: set[str] = set()
        for col_idx, metric_name, kind in metric_cols:
            raw_cell = row[col_idx] if col_idx < len(row) else ""
            _assign_parsed_metric(rec, metric_name, raw_cell, metric_kind=kind)
            seen.add(metric_name)
        for absent, _ in expected_cols:
            if absent not in seen:
                rec[f"{absent}_raw"] = ""
                rec[absent] = None
                rec[f"{absent}_status"] = "not_in_source_table"
        out.append(rec)
    return out


def parse_dol_eta_html_tables(
    html_text: str,
    fiscal_year: int,
    source_file: str,
) -> dict[str, list[dict[str, object]]]:
    """Extract national, state, and Federal Workload breakdown tables from DOL HTML."""
    extractor = _HTMLTableExtractor()
    extractor.feed(html_text)

    national_rows: list[dict[str, object]] = []
    state_rows: list[dict[str, object]] = []
    breakdown_rows: list[dict[str, object]] = []

    for table in extractor.tables:
        header, _ = _unwrap_table_header(table)
        if not header:
            continue
        first_norm = clean_text(header[0]).lower().rstrip("* ")
        if first_norm == "fiscal year":
            national_rows.extend(
                _ingest_national_year_table(table, fiscal_year, source_file)
            )
        elif first_norm == "item":
            national_rows.extend(
                _ingest_item_series_table(table, fiscal_year, source_file)
            )
        elif first_norm in ("state", "state name"):
            state_rows.extend(_ingest_state_table(table, fiscal_year, source_file))
        elif first_norm in _BREAKDOWN_DIMENSIONS:
            breakdown_rows.extend(
                _ingest_breakdown_table(table, fiscal_year, source_file)
            )

    return {
        "national_rows": national_rows,
        "state_rows": state_rows,
        "breakdown_rows": breakdown_rows,
    }


def parse_oa_grantee_report_html(
    html_text: str,
    source_file: str = "OA_Grantee_Report_7.11.25.html",
) -> pd.DataFrame:
    """Extract structured reactable grantee performance tables from OA report HTML."""
    pattern = re.compile(
        r"<script[^>]*type=[\"']application/json[\"'][^>]*>(.*?)</script>",
        re.DOTALL | re.IGNORECASE,
    )
    records: list[dict[str, object]] = []
    for widget_idx, blob in enumerate(pattern.findall(html_text)):
        try:
            payload = json.loads(blob)
            data = payload["x"]["tag"]["attribs"]["data"]
        except (KeyError, TypeError, json.JSONDecodeError):
            continue
        if not isinstance(data, dict) or not data:
            continue

        n_rows = len(next(iter(data.values())))
        program_family, section_name = OA_WIDGET_SECTIONS.get(
            widget_idx,
            ("Other", f"Widget {widget_idx}"),
        )
        has_reportable = "totalreportableindividutcp" in data
        count_key = (
            "totalreportableindividutcp"
            if has_reportable
            else "totalparticipantsservedtcp"
        )
        participant_metric_type = (
            "reportable_individuals" if has_reportable else "participants_served"
        )

        for row_idx in range(n_rows):
            state_raw = data.get("performancestate", [None] * n_rows)[row_idx]
            state_info = normalize_us_state(
                None if state_raw is None else str(state_raw)
            )
            rec: dict[str, object] = {
                "widget_index": widget_idx,
                "program_family": program_family,
                "report_section": section_name,
                "applicant_name": clean_text(
                    str(data.get("applicantlegalname", [""] * n_rows)[row_idx] or "")
                ),
                "grant_number": clean_text(
                    str(data.get("grantnumber.x", [""] * n_rows)[row_idx] or "")
                ),
                "performance_state_code": state_info["state_code"],
                "performance_state_raw": state_info["raw_state"],
                "grant_type": clean_text(
                    str(data.get("grant_type", [""] * n_rows)[row_idx] or "")
                )
                or section_name,
                "performance_period": clean_text(
                    str(data.get("perfperiod", [""] * n_rows)[row_idx] or "")
                ),
                "grant_status": clean_text(
                    str(data.get("grant_status", [""] * n_rows)[row_idx] or "")
                ),
                "most_recent_report_quarter": clean_text(
                    str(data.get("quarterenddt", [""] * n_rows)[row_idx] or "")
                ),
                "participant_metric_type": participant_metric_type,
                "source_file": source_file,
            }
            _assign_parsed_metric(
                rec,
                "participant_count",
                data.get(count_key, [None] * n_rows)[row_idx],
                metric_kind="count",
                treat_negative_one_as_suppressed=True,
            )
            for src_col, dest_col, kind in (
                ("erq2ratetcp", "erq2_rate", "proportion"),
                ("erq4ratetcp", "erq4_rate", "proportion"),
                ("meq2tcp", "meq2_usd", "usd"),
                ("credratetcp", "cred_rate", "proportion"),
                ("msgratetcp", "msg_rate", "proportion"),
            ):
                if src_col in data:
                    _assign_parsed_metric(
                        rec,
                        dest_col,
                        data[src_col][row_idx],
                        metric_kind=kind,
                        treat_negative_one_as_suppressed=True,
                    )
                else:
                    rec[f"{dest_col}_raw"] = ""
                    rec[dest_col] = None
                    rec[f"{dest_col}_status"] = "not_applicable_capacity_only"
            records.append(rec)

    return pd.DataFrame.from_records(records)


def _audit_status_counts(frames: dict[str, pd.DataFrame]) -> dict[str, int]:
    """Aggregate value status counts across all finalized U.S. DataFrames."""
    counts: dict[str, int] = {}
    for df in frames.values():
        if df.empty:
            continue
        for col in df.columns:
            if col.endswith("_status") and col != "grant_status":
                for val, cnt in df[col].value_counts(dropna=False).items():
                    key = str(val)
                    counts[key] = counts.get(key, 0) + int(cnt)
    return dict(sorted(counts.items()))


def build_clean_us_apprenticeship(
    raw_dir: Path | str = DEFAULT_RAW_DIR,
) -> USApprenticeshipBuildResult:
    """Build cleaned U.S. DOL Registered Apprenticeship DataFrames from raw HTML."""
    raw_path = Path(raw_dir)
    if not raw_path.exists():
        raise FileNotFoundError(
            f"U.S. apprenticeship raw directory does not exist: {raw_path}"
        )

    eta_files = sorted(raw_path.glob("dol_eta_apprenticeship_fy*.html"))
    grantee_file = raw_path / "OA_Grantee_Report_7.11.25.html"
    if not eta_files and not grantee_file.exists():
        raise FileNotFoundError(
            f"No DOL ETA HTML or OA Grantee Report HTML files found in {raw_path}"
        )

    raw_inputs: list[dict[str, object]] = []
    national_map: dict[tuple[str, int, str], dict[str, object]] = {}
    state_records: list[dict[str, object]] = []
    breakdown_records: list[dict[str, object]] = []

    for eta_path in eta_files:
        yr_match = re.search(r"fy(\d{4})", eta_path.name)
        if not yr_match:
            continue
        fy = int(yr_match.group(1))
        html_text = eta_path.read_text(encoding="utf-8")
        raw_inputs.append(
            {
                "filename": eta_path.name,
                "size_bytes": eta_path.stat().st_size,
                "sha256": compute_sha256(eta_path),
            }
        )
        parsed = parse_dol_eta_html_tables(html_text, fy, eta_path.name)
        for rec in parsed["national_rows"]:
            key = (
                str(rec["series_scope"]),
                int(rec["fiscal_year"]),  # type: ignore[arg-type]
                str(rec["metric_name"]),
            )
            national_map[key] = rec
        state_records.extend(parsed["state_rows"])
        breakdown_records.extend(parsed["breakdown_rows"])

    national_df = pd.DataFrame.from_records(
        [national_map[k] for k in sorted(national_map)]
    )
    state_df = pd.DataFrame.from_records(state_records)
    breakdown_df = pd.DataFrame.from_records(breakdown_records)

    if grantee_file.exists():
        raw_inputs.append(
            {
                "filename": grantee_file.name,
                "size_bytes": grantee_file.stat().st_size,
                "sha256": compute_sha256(grantee_file),
            }
        )
        grantee_df = parse_oa_grantee_report_html(
            grantee_file.read_text(encoding="utf-8"),
            source_file=grantee_file.name,
        )
    else:
        grantee_df = pd.DataFrame()

    frames = {
        "national_timeseries": national_df,
        "state_panel": state_df,
        "federal_breakdowns": breakdown_df,
        "oa_grantee_performance": grantee_df,
    }
    state_def_counts = (
        {
            str(k): int(v)
            for k, v in state_df["active_metric_definition"].value_counts().items()
        }
        if "active_metric_definition" in state_df.columns and not state_df.empty
        else {}
    )

    summary: dict[str, object] = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "raw_dir": str(raw_path),
        "raw_inputs": raw_inputs,
        "tables": {
            name: {
                "rows": int(len(df)),
                "columns": list(df.columns),
                "year_range": (
                    [int(df["fiscal_year"].min()), int(df["fiscal_year"].max())]
                    if "fiscal_year" in df.columns and not df.empty
                    else []
                ),
            }
            for name, df in frames.items()
        },
        "state_active_metric_definition_counts": state_def_counts,
        "status_counts": _audit_status_counts(frames),
    }

    return USApprenticeshipBuildResult(
        national_timeseries=national_df,
        state_panel=state_df,
        federal_breakdowns=breakdown_df,
        oa_grantee_performance=grantee_df,
        summary=summary,
    )


def write_clean_us_apprenticeship(
    raw_dir: Path | str = DEFAULT_RAW_DIR,
    output_dir: Path | str = DEFAULT_OUTPUT_DIR,
) -> dict[str, Path]:
    """Build and write finalized U.S. DOL apprenticeship CSV datasets and summary."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    result = build_clean_us_apprenticeship(raw_dir=raw_dir)

    table_frames = {
        "national_timeseries": (
            "us_apprenticeship_national_timeseries.csv",
            result.national_timeseries,
        ),
        "state_panel": (
            "us_apprenticeship_state_panel.csv",
            result.state_panel,
        ),
        "federal_breakdowns": (
            "us_apprenticeship_federal_breakdowns.csv",
            result.federal_breakdowns,
        ),
        "oa_grantee_performance": (
            "us_apprenticeship_oa_grantee_performance.csv",
            result.oa_grantee_performance,
        ),
    }

    written: dict[str, Path] = {}
    outputs_meta: dict[str, object] = {}
    for key, (filename, df) in table_frames.items():
        csv_path = out_path / filename
        df.to_csv(csv_path, index=False, encoding="utf-8")
        written[key] = csv_path
        outputs_meta[filename] = {
            "rows": int(len(df)),
            "size_bytes": csv_path.stat().st_size,
            "sha256": compute_sha256(csv_path),
        }

    summary_payload = dict(result.summary)
    summary_payload["output_files"] = outputs_meta
    summary_path = out_path / "summary.json"
    summary_path.write_text(
        json.dumps(summary_payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    written["summary"] = summary_path
    return written
