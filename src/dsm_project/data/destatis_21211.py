"""Ingestion and cleaning utilities for Destatis Berufsbildungsstatistik (21211)."""

from __future__ import annotations

import hashlib
import json
import math
import re
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from dsm_project.data.bibb_dazubi import clean_text

NS_MAIN = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
NS_REL = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"

DEFAULT_RAW_DIR = Path("data/raw/de_destatis_21211")
DEFAULT_OUTPUT_DIR = Path("data/finalized/de_destatis_21211")

SPECIAL_STATUS_MAP: dict[str, str] = {
    ".": "suppressed_or_unknown",
    "x": "cell_locked_not_meaningful",
    "X": "cell_locked_not_meaningful",
    "-": "structural_zero",
    "–": "series_break",
    "...": "delayed",
    "…": "delayed",
    "/": "not_reliable_suppressed",
}

TOTAL_SENTINEL = "Insgesamt"

TS_NEW_CONTRACTS_COLS = (
    "Statistik_Code",
    "Statistik_Label",
    "Teilgruppe",
    "Ausbildungsbereich",
    "Nationalitaet",
    "Geschlecht",
    "Berichtsjahr",
    "Neuabschluesse_Anzahl",
)
TS_TRAINEES_COLS = (
    "Statistik_Code",
    "Statistik_Label",
    "Teilgruppe",
    "Ausbildungsbereich",
    "Nationalitaet",
    "Geschlecht",
    "Berichtsjahr",
    "Auszubildende_Anzahl",
)
TS_TERMINATIONS_COLS = (
    "Statistik_Code",
    "Statistik_Label",
    "Teilgruppe",
    "Ausbildungsbereich",
    "Nationalitaet",
    "Geschlecht",
    "Berichtsjahr",
    "Loesungen_Anzahl",
)
TS_TERM_RATE_COLS = (
    "Statistik_Code",
    "Statistik_Label",
    "Teilgruppe",
    "Ausbildungsbereich",
    "Nationalitaet",
    "Geschlecht",
    "Berichtsjahr",
    "Loesungsquote_Prozent",
)
TS_EXAMS_COLS = (
    "Statistik_Code",
    "Statistik_Label",
    "Teilgruppe",
    "Ausbildungsbereich",
    "Nationalitaet",
    "Geschlecht",
    "Berichtsjahr",
    "Pruefungen_Anzahl",
    "Bestandene_Pruefungen_Anzahl",
)
TS_OTHER_EXAMS_COLS = (
    "Statistik_Code",
    "Statistik_Label",
    "Teilgruppe",
    "Ausbildungsbereich",
    "Geschlecht",
    "Berichtsjahr",
    "Pruefungen_Anzahl",
    "Bestandene_Pruefungen_Anzahl",
)
TS_INSTRUCTORS_COLS = (
    "Statistik_Code",
    "Statistik_Label",
    "Teilgruppe",
    "Ausbildungsbereich",
    "Fachliche Eignung",
    "Geschlecht",
    "Berichtsjahr",
    "Ausbilder_Anzahl",
)

BL_NEW_CONTRACTS_COLS = (
    "Statistik_Code",
    "Statistik_Label",
    "Teilgruppe",
    "Berichtsjahr",
    "Ausbildungsbereich",
    "Nationalitaet",
    "Geschlecht",
    "Bundesland",
    "Schulabschluss",
    "Neuabschluesse_Anzahl",
)
BL_TRAINEES_COLS = (
    "Statistik_Code",
    "Statistik_Label",
    "Teilgruppe",
    "Berichtsjahr",
    "Ausbildungsbereich",
    "Nationalitaet",
    "Geschlecht",
    "Ausbildungsjahr",
    "Bundesland",
    "Schulabschluss",
    "Auszubildende_Anzahl",
)
BL_TERMINATIONS_COLS = (
    "Statistik_Code",
    "Statistik_Label",
    "Teilgruppe",
    "Berichtsjahr",
    "Ausbildungsbereich",
    "Nationalitaet",
    "Geschlecht",
    "Bundesland",
    "Schulabschluss",
    "Ausbildungsjahr",
    "Probezeit",
    "Loesungen_Anzahl",
)
BL_TERM_RATE_COLS = (
    "Statistik_Code",
    "Statistik_Label",
    "Teilgruppe",
    "Berichtsjahr",
    "Ausbildungsbereich",
    "Nationalitaet",
    "Geschlecht",
    "Bundesland",
    "Loesungsquote_Prozent",
)
BL_EXAMS_COLS = (
    "Statistik_Code",
    "Statistik_Label",
    "Teilgruppe",
    "Berichtsjahr",
    "Ausbildungsbereich",
    "Nationalitaet",
    "Geschlecht",
    "Bundesland",
    "Schulabschluss",
    "Pruefungen_Anzahl",
    "Bestandene_Pruefungen_Anzahl",
)
BL_COMPENSATION_COLS = (
    "Statistik_Code",
    "Statistik_Label",
    "Teilgruppe",
    "Berichtsjahr",
    "Ausbildungsbereich",
    "Geschlecht",
    "Bundesland",
    "Verguetung_Median_EUR",
    "Verguetung_Quartil1_EUR",
    "Verguetung_Quartil3_EUR",
    "Verguetung_Mittelwert_EUR",
)

OCC_NEW_CONTRACTS_COLS = (
    "Statistik_Code",
    "Statistik_Label",
    "Teilgruppe",
    "Berichtsjahr",
    "Berufsgruppe",
    "Kennziffer",
    "Ausbildungsberuf",
    "Ausbildungsbereich",
    "Geschlecht",
    "Schulabschluss",
    "Neuabschluesse_Anzahl",
)
OCC_TRAINEES_COLS = (
    "Statistik_Code",
    "Statistik_Label",
    "Teilgruppe",
    "Berichtsjahr",
    "Berufsgruppe",
    "Kennziffer",
    "Ausbildungsberuf",
    "Ausbildungsbereich",
    "Geschlecht",
    "Schulabschluss",
    "Auszubildende_Anzahl",
)
OCC_TERMINATIONS_COLS = (
    "Statistik_Code",
    "Statistik_Label",
    "Teilgruppe",
    "Berichtsjahr",
    "Berufsgruppe",
    "Kennziffer",
    "Ausbildungsberuf",
    "Ausbildungsbereich",
    "Geschlecht",
    "Schulabschluss",
    "Loesungen_Anzahl",
)
OCC_EXAMS_COLS = (
    "Statistik_Code",
    "Statistik_Label",
    "Teilgruppe",
    "Berichtsjahr",
    "Berufsgruppe",
    "Kennziffer",
    "Ausbildungsberuf",
    "Ausbildungsbereich",
    "Geschlecht",
    "Pruefungen_Anzahl",
    "Vorzeitige_Zulassung_Anzahl",
    "Wiederholungen_Anzahl",
    "Bestandene_Pruefungen_Anzahl",
)

TARGET_SCHEMAS: set[tuple[str, ...]] = {
    TS_NEW_CONTRACTS_COLS,
    TS_TRAINEES_COLS,
    TS_TERMINATIONS_COLS,
    TS_TERM_RATE_COLS,
    TS_EXAMS_COLS,
    TS_OTHER_EXAMS_COLS,
    TS_INSTRUCTORS_COLS,
    BL_NEW_CONTRACTS_COLS,
    BL_TRAINEES_COLS,
    BL_TERMINATIONS_COLS,
    BL_TERM_RATE_COLS,
    BL_EXAMS_COLS,
    BL_COMPENSATION_COLS,
    OCC_NEW_CONTRACTS_COLS,
    OCC_TRAINEES_COLS,
    OCC_TERMINATIONS_COLS,
    OCC_EXAMS_COLS,
}


@dataclass(frozen=True)
class DestatisParsedValue:
    """Structured parse result for a single Destatis 21211 table cell.

    Attributes
    ----------
    raw_value
        Cleaned raw string from the source worksheet cell.
    numeric_value
        Parsed floating-point count, percentage, or EUR compensation value, or
        ``None`` when missing, suppressed, or locked.
    status
        Explicit status marker (e.g., ``"ok"``, ``"revised"``,
        ``"footnote_marked"``, ``"suppressed_or_unknown"``, or
        ``"cell_locked_not_meaningful"``).
    is_multiple_of_3
        Whether an integer count satisfies BStatG § 16 rounding to multiples of
        3, or ``None`` for non-count metrics and non-numeric cells.
    """

    raw_value: str
    numeric_value: float | None
    status: str
    is_multiple_of_3: bool | None


@dataclass(frozen=True)
class Destatis21211BuildResult:
    """Finalized Destatis 21211 multi-panel DataFrames and audit metadata.

    Attributes
    ----------
    timeseries_sector_panel
        Dual-training sector time series (``2013–2025``; loss rates from
        ``2014``) keyed by year, sector, nationality, and sex.
    timeseries_exams_instructors
        Tidy long-format time series for external/master/retraining/instructor
        exams and instructor headcounts (``2013–2025``).
    bundesland_panel
        Federal-state panel (``2023–2025``) combining contracts, terminations,
        exams, and first-year training compensation in EUR.
    occupation_kldb_panel
        KldB 2010 5-digit occupation panel (``2023–2025``) at total schooling.
    summary
        Audit dictionary recording SHA-256 digests, year ranges, status flag
        counts, and BStatG § 16 multiple-of-3 verification results.
    """

    timeseries_sector_panel: pd.DataFrame
    timeseries_exams_instructors: pd.DataFrame
    bundesland_panel: pd.DataFrame
    occupation_kldb_panel: pd.DataFrame
    summary: dict[str, object]


def compute_sha256(path: Path) -> str:
    """Compute the hexadecimal SHA-256 digest of a file via buffered reads.

    Parameters
    ----------
    path
        Path to an existing file on disk.

    Returns
    -------
    str
        Lowercase 64-character hexadecimal SHA-256 digest.
    """
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(65536):
            digest.update(chunk)
    return digest.hexdigest()


def _col_ref_to_idx(cell_ref: str) -> int:
    """Convert an Excel A1 cell reference column prefix to a 0-based index."""
    col_idx = 0
    for ch in cell_ref:
        if ch.isalpha():
            col_idx = col_idx * 26 + (ord(ch.upper()) - ord("A") + 1)
        else:
            break
    return col_idx - 1


def _read_cell_text(
    elem: ET.Element,
    shared_strings: list[str],
) -> str:
    """Extract string value from an OpenXML worksheet <c> element."""
    ctype = elem.attrib.get("t", "")
    if ctype == "s":
        v_el = elem.find(f"{{{NS_MAIN}}}v")
        if v_el is not None and v_el.text is not None:
            return shared_strings[int(v_el.text)]
        return ""
    if ctype == "inlineStr":
        is_el = elem.find(f"{{{NS_MAIN}}}is")
        return "".join(is_el.itertext()) if is_el is not None else ""
    v_el = elem.find(f"{{{NS_MAIN}}}v")
    return v_el.text if v_el is not None and v_el.text is not None else ""


def _read_sheet_rows(
    zf: zipfile.ZipFile,
    target_path: str,
    shared_strings: list[str],
    *,
    max_rows: int | None = None,
) -> list[list[str]]:
    """Stream rows from one OpenXML worksheet member via iterparse."""
    rows: list[list[str]] = []
    current_row: list[str] = []
    with zf.open(target_path) as handle:
        for _, elem in ET.iterparse(handle, events=("end",)):
            if elem.tag == f"{{{NS_MAIN}}}c":
                val = _read_cell_text(elem, shared_strings)
                col_idx = _col_ref_to_idx(elem.attrib.get("r", ""))
                if col_idx >= 0:
                    while len(current_row) <= col_idx:
                        current_row.append("")
                    current_row[col_idx] = val
                else:
                    current_row.append(val)
            elif elem.tag == f"{{{NS_MAIN}}}row":
                rows.append(current_row)
                current_row = []
                elem.clear()
                if max_rows is not None and len(rows) >= max_rows:
                    break
    return rows


def read_xlsx_sheets_filtered(
    path: Path,
    *,
    sheet_names: set[str] | None = None,
    sheet_prefix: str | None = None,
    header_schemas: set[tuple[str, ...]] | None = None,
) -> dict[str, list[list[str]]]:
    """Read selected worksheets from an ``.xlsx`` workbook via streaming XML.

    Parameters
    ----------
    path
        Path to a Destatis Statistical Report ``.xlsx`` workbook.
    sheet_names
        Optional exact worksheet titles to include.
    sheet_prefix
        Optional worksheet name prefix filter (for example ``"csv-"``).
    header_schemas
        Optional allowed row-0 header tuples; sheets whose first row does not
        match are skipped after reading row 0.

    Returns
    -------
    dict[str, list[list[str]]]
        Mapping from matched worksheet title to raw string rows.
    """
    with zipfile.ZipFile(path) as zf:
        wb_root = ET.fromstring(zf.read("xl/workbook.xml"))
        rel_root = ET.fromstring(zf.read("xl/_rels/workbook.xml.rels"))
        rid_to_target: dict[str, str] = {}
        for rel in rel_root:
            rid = rel.attrib.get("Id", "")
            tgt = rel.attrib.get("Target", "").lstrip("/")
            if tgt and not tgt.startswith("xl/"):
                tgt = f"xl/{tgt}"
            rid_to_target[rid] = tgt

        selected_targets: list[tuple[str, str]] = []
        for sheet_el in wb_root.findall(f".//{{{NS_MAIN}}}sheet"):
            name = sheet_el.attrib.get("name", "")
            rid = sheet_el.attrib.get(f"{{{NS_REL}}}id", "")
            if sheet_names is not None and name not in sheet_names:
                if sheet_prefix is None or not name.startswith(sheet_prefix):
                    continue
            elif sheet_prefix is not None and not name.startswith(sheet_prefix):
                continue
            target = rid_to_target.get(rid)
            if target:
                selected_targets.append((name, target))

        shared_strings: list[str] = []
        if "xl/sharedStrings.xml" in zf.namelist():
            with zf.open("xl/sharedStrings.xml") as ss_handle:
                for _, elem in ET.iterparse(ss_handle, events=("end",)):
                    if elem.tag == f"{{{NS_MAIN}}}si":
                        shared_strings.append("".join(elem.itertext()))
                        elem.clear()

        sheets: dict[str, list[list[str]]] = {}
        for name, target in selected_targets:
            if header_schemas is not None:
                header_rows = _read_sheet_rows(
                    zf,
                    target,
                    shared_strings,
                    max_rows=1,
                )
                header_tuple = (
                    tuple(clean_text(col) for col in header_rows[0])
                    if header_rows
                    else ()
                )
                if header_tuple not in header_schemas:
                    continue
            sheets[name] = _read_sheet_rows(zf, target, shared_strings)
    return sheets


def parse_destatis_value(
    raw_value: str | int | float | None,
    *,
    integer_count: bool = True,
) -> DestatisParsedValue:
    """Parse a Destatis 21211 cell while preserving suppression and revision flags.

    Parameters
    ----------
    raw_value
        Raw cell text or numeric scalar extracted from a Destatis CSV sheet.
    integer_count
        When ``True``, rounds parsed counts to integers and checks BStatG § 16
        divisibility by 3. Set to ``False`` for percentages and EUR compensation.

    Returns
    -------
    DestatisParsedValue
        Parsed value with preserved ``raw_value``, explicit ``status``, and
        ``is_multiple_of_3`` flag where applicable.

    Raises
    ------
    ValueError
        If ``raw_value`` is a ``bool`` rather than a statistical value.
    """
    if raw_value is None:
        return DestatisParsedValue("", None, "missing", None)
    if isinstance(raw_value, bool):
        raise ValueError(f"Unexpected boolean Destatis value: {raw_value!r}")

    raw_text = clean_text(str(raw_value))
    if not raw_text:
        return DestatisParsedValue("", None, "missing", None)
    if raw_text in SPECIAL_STATUS_MAP:
        return DestatisParsedValue(raw_text, None, SPECIAL_STATUS_MAP[raw_text], None)

    status = "ok"
    candidate = raw_text
    if re.search(r"[rR]$", candidate):
        candidate = candidate[:-1].strip()
        status = "revised"
    elif candidate.endswith("*"):
        candidate = candidate[:-1].strip()
        status = "footnote_marked"

    normalized = re.sub(r"\s+", "", candidate).replace(",", ".")
    try:
        numeric = float(normalized)
    except ValueError:
        return DestatisParsedValue(raw_text, None, "unparsed_text", None)
    if not math.isfinite(numeric):
        return DestatisParsedValue(raw_text, None, "unparsed_text", None)

    if integer_count:
        rounded_int = int(round(numeric))
        return DestatisParsedValue(
            raw_value=raw_text,
            numeric_value=float(rounded_int),
            status=status,
            is_multiple_of_3=(rounded_int % 3 == 0),
        )
    return DestatisParsedValue(
        raw_value=raw_text,
        numeric_value=numeric,
        status=status,
        is_multiple_of_3=None,
    )


def parse_kldb_2010_code(kennziffer: str | None) -> dict[str, str | None]:
    """Decompose a Destatis ``Kennziffer`` into hierarchical KldB 2010 fields.

    Parameters
    ----------
    kennziffer
        Raw occupation key (zero-padded 5-digit KldB 2010 code or aggregate
        sentinel such as ``"Insgesamt"``).

    Returns
    -------
    dict[str, str | None]
        Dictionary with keys ``kldb_5digit``, ``kldb_1digit_berufsbereich``,
        ``kldb_3digit_berufsgruppe``, and ``kldb_anforderungsniveau``, all
        ``None`` when ``kennziffer`` is not a 5-digit numeric code.
    """
    cleaned = clean_text(kennziffer or "")
    if re.fullmatch(r"\d{5}", cleaned):
        return {
            "kldb_5digit": cleaned,
            "kldb_1digit_berufsbereich": cleaned[0],
            "kldb_3digit_berufsgruppe": cleaned[:3],
            "kldb_anforderungsniveau": cleaned[4],
        }
    return {
        "kldb_5digit": None,
        "kldb_1digit_berufsbereich": None,
        "kldb_3digit_berufsgruppe": None,
        "kldb_anforderungsniveau": None,
    }


def is_destatis_total_row(
    record: dict[str, object],
    dimension_fields: tuple[str, ...],
) -> bool:
    """Return ``True`` if any grouping field holds ``"Insgesamt"``.

    Parameters
    ----------
    record
        Normalized row dictionary representing one tabular slice.
    dimension_fields
        Grouping column names checked for Destatis's aggregate sentinel.

    Returns
    -------
    bool
        ``True`` when at least one grouping field equals ``"Insgesamt"``.
    """
    return any(
        clean_text(str(record.get(f, ""))) == TOTAL_SENTINEL for f in dimension_fields
    )


def _sheet_to_records(rows: list[list[str]]) -> list[dict[str, str]]:
    """Convert raw XML rows (row 0 = header) into cleaned dictionary records."""
    if len(rows) <= 1:
        return []
    header = [clean_text(col) for col in rows[0]]
    width = len(header)
    records: list[dict[str, str]] = []
    for row in rows[1:]:
        if not any(clean_text(cell) for cell in row):
            continue
        padded = list(row) + [""] * max(0, width - len(row))
        records.append({col: clean_text(padded[idx]) for idx, col in enumerate(header)})
    return records


def _assign_metric_fields(
    target: dict[str, object],
    prefix: str,
    raw_value: str,
    *,
    integer_count: bool,
) -> None:
    """Populate <prefix>_raw, <prefix>, <prefix>_status, and optional _mult3 fields."""
    parsed = parse_destatis_value(raw_value, integer_count=integer_count)
    target[f"{prefix}_raw"] = parsed.raw_value
    target[prefix] = parsed.numeric_value
    target[f"{prefix}_status"] = parsed.status
    if integer_count:
        target[f"{prefix}_mult3"] = parsed.is_multiple_of_3


def _collect_workbooks(raw_dir: Path) -> list[Path]:
    """Return Destatis 21211 .xlsx files in chronological release order."""
    if not raw_dir.exists():
        raise FileNotFoundError(f"Destatis raw directory does not exist: {raw_dir}")
    workbooks = sorted(raw_dir.glob("*.xlsx"))
    if not workbooks:
        raise FileNotFoundError(f"No .xlsx workbooks found in {raw_dir}")
    return workbooks


def _build_timeseries_sector_df(
    ts_sector_rows: dict[tuple[int, str, str, str], dict[str, object]],
) -> pd.DataFrame:
    """Finalize wide dual-training sector time-series DataFrame (2015-2025)."""
    records: list[dict[str, object]] = []
    dims = ("ausbildungsbereich", "nationalitaet", "geschlecht")
    for key in sorted(ts_sector_rows):
        row = dict(ts_sector_rows[key])
        num_pass = row.get("bestandene_pruefungen")
        denom = row.get("pruefungen")
        if (
            isinstance(num_pass, (int, float))
            and isinstance(denom, (int, float))
            and denom > 0
        ):
            row["pruefungs_erfolgsquote_pct"] = round(100.0 * num_pass / denom, 2)
        else:
            row["pruefungs_erfolgsquote_pct"] = None
        row["is_total_row"] = is_destatis_total_row(row, dims)
        records.append(row)
    return pd.DataFrame.from_records(records)


def _ingest_ts_other_and_instructors(
    ts_other_map: dict[tuple[object, ...], dict[str, object]],
    workbook_name: str,
    sheet_name: str,
    header: tuple[str, ...],
    recs: list[dict[str, str]],
) -> None:
    """Ingest csv-21211-06..09 exams and csv-21211-10 instructors into tidy map."""
    if header == TS_OTHER_EXAMS_COLS:
        for rec in recs:
            yr = int(rec["Berichtsjahr"])
            for col_name, metric_name in (
                ("Pruefungen_Anzahl", "pruefungen"),
                ("Bestandene_Pruefungen_Anzahl", "bestandene_pruefungen"),
            ):
                parsed = parse_destatis_value(rec[col_name], integer_count=True)
                key = (
                    yr,
                    rec["Teilgruppe"],
                    rec["Ausbildungsbereich"],
                    rec["Geschlecht"],
                    "",
                    metric_name,
                )
                row_obj = {
                    "source_workbook": workbook_name,
                    "source_sheet": sheet_name,
                    "berichtsjahr": yr,
                    "teilgruppe": rec["Teilgruppe"],
                    "ausbildungsbereich": rec["Ausbildungsbereich"],
                    "geschlecht": rec["Geschlecht"],
                    "fachliche_eignung": None,
                    "metric_name": metric_name,
                    "unit": "count",
                    "raw_value": parsed.raw_value,
                    "numeric_value": parsed.numeric_value,
                    "status_flag": parsed.status,
                    "is_multiple_of_3": parsed.is_multiple_of_3,
                }
                row_obj["is_total_row"] = is_destatis_total_row(
                    row_obj,
                    ("ausbildungsbereich", "geschlecht"),
                )
                ts_other_map[key] = row_obj
    elif header == TS_INSTRUCTORS_COLS:
        for rec in recs:
            yr = int(rec["Berichtsjahr"])
            parsed = parse_destatis_value(rec["Ausbilder_Anzahl"], integer_count=True)
            key = (
                yr,
                rec["Teilgruppe"],
                rec["Ausbildungsbereich"],
                rec["Geschlecht"],
                rec["Fachliche Eignung"],
                "ausbilder",
            )
            row_obj = {
                "source_workbook": workbook_name,
                "source_sheet": sheet_name,
                "berichtsjahr": yr,
                "teilgruppe": rec["Teilgruppe"],
                "ausbildungsbereich": rec["Ausbildungsbereich"],
                "geschlecht": rec["Geschlecht"],
                "fachliche_eignung": rec["Fachliche Eignung"],
                "metric_name": "ausbilder",
                "unit": "count",
                "raw_value": parsed.raw_value,
                "numeric_value": parsed.numeric_value,
                "status_flag": parsed.status,
                "is_multiple_of_3": parsed.is_multiple_of_3,
            }
            row_obj["is_total_row"] = is_destatis_total_row(
                row_obj,
                ("ausbildungsbereich", "geschlecht", "fachliche_eignung"),
            )
            ts_other_map[key] = row_obj


def _ensure_bl_slot(
    bl_rows: dict[tuple[int, str, str, str, str], dict[str, object]],
    key: tuple[int, str, str, str, str],
    workbook_name: str,
) -> dict[str, object]:
    """Initialize or update a Bundesland panel dictionary slot."""
    yr, bl, ab, nat, sex = key
    if key not in bl_rows:
        bl_rows[key] = {
            "berichtsjahr": yr,
            "bundesland": bl,
            "ausbildungsbereich": ab,
            "nationalitaet": nat,
            "geschlecht": sex,
            "source_workbook": workbook_name,
        }
    else:
        bl_rows[key]["source_workbook"] = workbook_name
    return bl_rows[key]


def _ensure_occ_slot(
    occ_rows: dict[tuple[int, str, str, str, str, str], dict[str, object]],
    key: tuple[int, str, str, str, str, str],
    workbook_name: str,
) -> dict[str, object]:
    """Initialize or update a KldB 2010 occupation panel dictionary slot."""
    yr, kz, beruf, gruppe, ab, sex = key
    if key not in occ_rows:
        occ_rows[key] = {
            "berichtsjahr": yr,
            "kennziffer": kz,
            **parse_kldb_2010_code(kz),
            "ausbildungsberuf": beruf,
            "berufsgruppe": gruppe,
            "ausbildungsbereich": ab,
            "geschlecht": sex,
            "source_workbook": workbook_name,
        }
    else:
        occ_rows[key]["source_workbook"] = workbook_name
    return occ_rows[key]


def _audit_status_and_rounding(frames: dict[str, pd.DataFrame]) -> dict[str, object]:
    """Compute missing/status marker counts and multiple-of-3 confidentiality audit."""
    status_counts: dict[str, int] = {}
    checked_counts = 0
    mult3_true = 0
    mult3_false = 0
    for df in frames.values():
        if df.empty:
            continue
        for col in df.columns:
            if col.endswith("_status") or col == "status_flag":
                for val, cnt in df[col].value_counts(dropna=False).items():
                    key = str(val)
                    status_counts[key] = status_counts.get(key, 0) + int(cnt)
            elif col.endswith("_mult3") or col == "is_multiple_of_3":
                valid = df[col].dropna()
                checked_counts += int(len(valid))
                mult3_true += int((valid == True).sum())  # noqa: E712
                mult3_false += int((valid == False).sum())  # noqa: E712
    return {
        "status_counts": dict(sorted(status_counts.items())),
        "multiple_of_3_audit": {
            "checked_numeric_count_cells": checked_counts,
            "multiple_of_3_cells": mult3_true,
            "non_multiple_of_3_cells": mult3_false,
        },
    }


def build_clean_destatis_21211(
    raw_dir: Path | str = DEFAULT_RAW_DIR,
) -> Destatis21211BuildResult:
    """Build audited Destatis 21211 DataFrames from raw ``.xlsx`` reports.

    Matches sheets by exact column schema across releases so later workbooks
    override earlier overlapping time-series cells cleanly.

    Parameters
    ----------
    raw_dir
        Directory containing raw Destatis ``.xlsx`` workbooks.

    Returns
    -------
    Destatis21211BuildResult
        Standardized sector time-series, other-exam/instructor, federal-state,
        and KldB 2010 occupation panels plus SHA-256 and rounding audits.

    Raises
    ------
    FileNotFoundError
        If ``raw_dir`` does not exist or contains no ``.xlsx`` files.
    """
    raw_path = Path(raw_dir)
    workbooks = _collect_workbooks(raw_path)

    ts_sector_rows: dict[tuple[int, str, str, str], dict[str, object]] = {}
    ts_other_map: dict[tuple[object, ...], dict[str, object]] = {}
    bl_rows: dict[tuple[int, str, str, str, str], dict[str, object]] = {}
    occ_rows: dict[tuple[int, str, str, str, str, str], dict[str, object]] = {}
    workbook_meta: list[dict[str, object]] = []

    for wb_path in workbooks:
        sheets = read_xlsx_sheets_filtered(
            wb_path,
            sheet_prefix="csv-",
            header_schemas=TARGET_SCHEMAS,
        )
        workbook_meta.append(
            {
                "filename": wb_path.name,
                "size_bytes": wb_path.stat().st_size,
                "sha256": compute_sha256(wb_path),
                "matched_csv_sheets": sorted(sheets.keys()),
            }
        )
        for sheet_name, raw_rows in sheets.items():
            if not raw_rows:
                continue
            header = tuple(clean_text(c) for c in raw_rows[0])
            recs = _sheet_to_records(raw_rows)

            if header in (
                TS_NEW_CONTRACTS_COLS,
                TS_TRAINEES_COLS,
                TS_TERMINATIONS_COLS,
                TS_TERM_RATE_COLS,
                TS_EXAMS_COLS,
            ):
                for rec in recs:
                    key = (
                        int(rec["Berichtsjahr"]),
                        rec["Ausbildungsbereich"],
                        rec["Nationalitaet"],
                        rec["Geschlecht"],
                    )
                    slot = ts_sector_rows.setdefault(
                        key,
                        {
                            "berichtsjahr": key[0],
                            "ausbildungsbereich": key[1],
                            "nationalitaet": key[2],
                            "geschlecht": key[3],
                            "source_workbook": wb_path.name,
                        },
                    )
                    slot["source_workbook"] = wb_path.name
                    if header == TS_NEW_CONTRACTS_COLS:
                        _assign_metric_fields(
                            slot,
                            "neuabschluesse",
                            rec["Neuabschluesse_Anzahl"],
                            integer_count=True,
                        )
                    elif header == TS_TRAINEES_COLS:
                        _assign_metric_fields(
                            slot,
                            "auszubildende",
                            rec["Auszubildende_Anzahl"],
                            integer_count=True,
                        )
                    elif header == TS_TERMINATIONS_COLS:
                        _assign_metric_fields(
                            slot,
                            "loesungen",
                            rec["Loesungen_Anzahl"],
                            integer_count=True,
                        )
                    elif header == TS_TERM_RATE_COLS:
                        _assign_metric_fields(
                            slot,
                            "loesungsquote_pct",
                            rec["Loesungsquote_Prozent"],
                            integer_count=False,
                        )
                    elif header == TS_EXAMS_COLS:
                        _assign_metric_fields(
                            slot,
                            "pruefungen",
                            rec["Pruefungen_Anzahl"],
                            integer_count=True,
                        )
                        _assign_metric_fields(
                            slot,
                            "bestandene_pruefungen",
                            rec["Bestandene_Pruefungen_Anzahl"],
                            integer_count=True,
                        )

            elif header in (TS_OTHER_EXAMS_COLS, TS_INSTRUCTORS_COLS):
                _ingest_ts_other_and_instructors(
                    ts_other_map, wb_path.name, sheet_name, header, recs
                )

            elif header == BL_NEW_CONTRACTS_COLS:
                for rec in recs:
                    if rec["Schulabschluss"] != TOTAL_SENTINEL:
                        continue
                    slot = _ensure_bl_slot(
                        bl_rows,
                        (
                            int(rec["Berichtsjahr"]),
                            rec["Bundesland"],
                            rec["Ausbildungsbereich"],
                            rec["Nationalitaet"],
                            rec["Geschlecht"],
                        ),
                        wb_path.name,
                    )
                    _assign_metric_fields(
                        slot,
                        "neuabschluesse",
                        rec["Neuabschluesse_Anzahl"],
                        integer_count=True,
                    )
            elif header == BL_TRAINEES_COLS:
                for rec in recs:
                    if (
                        rec["Schulabschluss"] != TOTAL_SENTINEL
                        or rec["Ausbildungsjahr"] != TOTAL_SENTINEL
                    ):
                        continue
                    slot = _ensure_bl_slot(
                        bl_rows,
                        (
                            int(rec["Berichtsjahr"]),
                            rec["Bundesland"],
                            rec["Ausbildungsbereich"],
                            rec["Nationalitaet"],
                            rec["Geschlecht"],
                        ),
                        wb_path.name,
                    )
                    _assign_metric_fields(
                        slot,
                        "auszubildende",
                        rec["Auszubildende_Anzahl"],
                        integer_count=True,
                    )
            elif header == BL_TERMINATIONS_COLS:
                for rec in recs:
                    if (
                        rec["Schulabschluss"] != TOTAL_SENTINEL
                        or rec["Ausbildungsjahr"] != TOTAL_SENTINEL
                        or rec["Probezeit"] != TOTAL_SENTINEL
                    ):
                        continue
                    slot = _ensure_bl_slot(
                        bl_rows,
                        (
                            int(rec["Berichtsjahr"]),
                            rec["Bundesland"],
                            rec["Ausbildungsbereich"],
                            rec["Nationalitaet"],
                            rec["Geschlecht"],
                        ),
                        wb_path.name,
                    )
                    _assign_metric_fields(
                        slot,
                        "loesungen",
                        rec["Loesungen_Anzahl"],
                        integer_count=True,
                    )
            elif header == BL_TERM_RATE_COLS:
                for rec in recs:
                    slot = _ensure_bl_slot(
                        bl_rows,
                        (
                            int(rec["Berichtsjahr"]),
                            rec["Bundesland"],
                            rec["Ausbildungsbereich"],
                            rec["Nationalitaet"],
                            rec["Geschlecht"],
                        ),
                        wb_path.name,
                    )
                    _assign_metric_fields(
                        slot,
                        "loesungsquote_pct",
                        rec["Loesungsquote_Prozent"],
                        integer_count=False,
                    )
            elif header == BL_EXAMS_COLS:
                for rec in recs:
                    if rec["Schulabschluss"] != TOTAL_SENTINEL:
                        continue
                    slot = _ensure_bl_slot(
                        bl_rows,
                        (
                            int(rec["Berichtsjahr"]),
                            rec["Bundesland"],
                            rec["Ausbildungsbereich"],
                            rec["Nationalitaet"],
                            rec["Geschlecht"],
                        ),
                        wb_path.name,
                    )
                    _assign_metric_fields(
                        slot,
                        "pruefungen",
                        rec["Pruefungen_Anzahl"],
                        integer_count=True,
                    )
                    _assign_metric_fields(
                        slot,
                        "bestandene_pruefungen",
                        rec["Bestandene_Pruefungen_Anzahl"],
                        integer_count=True,
                    )
            elif header == BL_COMPENSATION_COLS:
                for rec in recs:
                    slot = _ensure_bl_slot(
                        bl_rows,
                        (
                            int(rec["Berichtsjahr"]),
                            rec["Bundesland"],
                            rec["Ausbildungsbereich"],
                            TOTAL_SENTINEL,
                            rec["Geschlecht"],
                        ),
                        wb_path.name,
                    )
                    for src_col, dest_prefix in (
                        ("Verguetung_Median_EUR", "verguetung_median_eur"),
                        ("Verguetung_Quartil1_EUR", "verguetung_q1_eur"),
                        ("Verguetung_Quartil3_EUR", "verguetung_q3_eur"),
                        ("Verguetung_Mittelwert_EUR", "verguetung_mean_eur"),
                    ):
                        _assign_metric_fields(
                            slot, dest_prefix, rec[src_col], integer_count=False
                        )

            elif header in (
                OCC_NEW_CONTRACTS_COLS,
                OCC_TRAINEES_COLS,
                OCC_TERMINATIONS_COLS,
                OCC_EXAMS_COLS,
            ):
                for rec in recs:
                    if (
                        "Schulabschluss" in rec
                        and rec["Schulabschluss"] != TOTAL_SENTINEL
                    ):
                        continue
                    slot = _ensure_occ_slot(
                        occ_rows,
                        (
                            int(rec["Berichtsjahr"]),
                            rec["Kennziffer"],
                            rec["Ausbildungsberuf"],
                            rec["Berufsgruppe"],
                            rec["Ausbildungsbereich"],
                            rec["Geschlecht"],
                        ),
                        wb_path.name,
                    )
                    if header == OCC_NEW_CONTRACTS_COLS:
                        _assign_metric_fields(
                            slot,
                            "neuabschluesse",
                            rec["Neuabschluesse_Anzahl"],
                            integer_count=True,
                        )
                    elif header == OCC_TRAINEES_COLS:
                        _assign_metric_fields(
                            slot,
                            "auszubildende",
                            rec["Auszubildende_Anzahl"],
                            integer_count=True,
                        )
                    elif header == OCC_TERMINATIONS_COLS:
                        _assign_metric_fields(
                            slot,
                            "loesungen",
                            rec["Loesungen_Anzahl"],
                            integer_count=True,
                        )
                    elif header == OCC_EXAMS_COLS:
                        _assign_metric_fields(
                            slot,
                            "pruefungen",
                            rec["Pruefungen_Anzahl"],
                            integer_count=True,
                        )
                        _assign_metric_fields(
                            slot,
                            "vorzeitige_zulassung",
                            rec["Vorzeitige_Zulassung_Anzahl"],
                            integer_count=True,
                        )
                        _assign_metric_fields(
                            slot,
                            "wiederholungen",
                            rec["Wiederholungen_Anzahl"],
                            integer_count=True,
                        )
                        _assign_metric_fields(
                            slot,
                            "bestandene_pruefungen",
                            rec["Bestandene_Pruefungen_Anzahl"],
                            integer_count=True,
                        )

    ts_sector_df = _build_timeseries_sector_df(ts_sector_rows)
    sorted_other_keys = sorted(ts_other_map, key=lambda t: tuple(map(str, t)))
    ts_other_df = pd.DataFrame.from_records(
        [ts_other_map[k] for k in sorted_other_keys]
    )

    bl_dims = ("bundesland", "ausbildungsbereich", "nationalitaet", "geschlecht")
    bl_records = []
    for k in sorted(bl_rows):
        row = dict(bl_rows[k])
        row["is_total_row"] = is_destatis_total_row(row, bl_dims)
        bl_records.append(row)
    bl_df = pd.DataFrame.from_records(bl_records)

    occ_dims = (
        "kennziffer",
        "ausbildungsberuf",
        "berufsgruppe",
        "ausbildungsbereich",
        "geschlecht",
    )
    occ_records = []
    for k in sorted(occ_rows):
        row = dict(occ_rows[k])
        row["is_total_row"] = is_destatis_total_row(row, occ_dims)
        occ_records.append(row)
    occ_df = pd.DataFrame.from_records(occ_records)

    frames = {
        "timeseries_sector_panel": ts_sector_df,
        "timeseries_exams_instructors": ts_other_df,
        "bundesland_panel": bl_df,
        "occupation_kldb_panel": occ_df,
    }
    for df in frames.values():
        for col in df.columns:
            if col.endswith("_status") or col == "status_flag":
                df[col] = df[col].fillna("not_in_source_table")
    audit = _audit_status_and_rounding(frames)
    summary: dict[str, object] = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "raw_dir": str(raw_path),
        "raw_workbooks": workbook_meta,
        "tables": {
            name: {
                "rows": int(len(df)),
                "columns": list(df.columns),
                "year_range": (
                    [int(df["berichtsjahr"].min()), int(df["berichtsjahr"].max())]
                    if "berichtsjahr" in df.columns and not df.empty
                    else []
                ),
                "total_rows": (
                    int(df["is_total_row"].sum())
                    if "is_total_row" in df.columns and not df.empty
                    else 0
                ),
                "leaf_rows": (
                    int((~df["is_total_row"]).sum())
                    if "is_total_row" in df.columns and not df.empty
                    else 0
                ),
            }
            for name, df in frames.items()
        },
        **audit,
    }

    return Destatis21211BuildResult(
        timeseries_sector_panel=ts_sector_df,
        timeseries_exams_instructors=ts_other_df,
        bundesland_panel=bl_df,
        occupation_kldb_panel=occ_df,
        summary=summary,
    )


def write_clean_destatis_21211(
    raw_dir: Path | str = DEFAULT_RAW_DIR,
    output_dir: Path | str = DEFAULT_OUTPUT_DIR,
) -> dict[str, Path]:
    """Build and write finalized Destatis 21211 CSV tables and ``summary.json``.

    Parameters
    ----------
    raw_dir
        Directory containing raw Destatis ``.xlsx`` workbooks.
    output_dir
        Destination directory (typically git-ignored under ``data/finalized/``)
        receiving the four cleaned CSVs and SHA-256 ``summary.json``.

    Returns
    -------
    dict[str, pathlib.Path]
        Mapping of output dataset keys and ``"summary"`` to written paths.
    """
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    result = build_clean_destatis_21211(raw_dir=raw_dir)

    table_frames = {
        "timeseries_sector_panel": (
            "destatis_21211_timeseries_sector_panel.csv",
            result.timeseries_sector_panel,
        ),
        "timeseries_exams_instructors": (
            "destatis_21211_timeseries_exams_instructors.csv",
            result.timeseries_exams_instructors,
        ),
        "bundesland_panel": (
            "destatis_21211_bundesland_panel.csv",
            result.bundesland_panel,
        ),
        "occupation_kldb_panel": (
            "destatis_21211_occupation_kldb_panel.csv",
            result.occupation_kldb_panel,
        ),
    }

    written: dict[str, Path] = {}
    outputs_meta: dict[str, object] = {}
    for key, (filename, df) in table_frames.items():
        csv_path = out_path / filename
        df.to_csv(csv_path, index=False, encoding="utf-8-sig")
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
