"""Reusable parser, validator, and cleaner for German BIBB DAZUBI workbooks."""

from __future__ import annotations

import hashlib
import json
import math
import re
import unicodedata
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

_XLSX_NS = {
    "main": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
    "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
}
_COL_REF_RE = re.compile(r"^([A-Z]+)")
_CONTROL_CHAR_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")
_CONTINUATION_CHARS = "".join(
    sorted(
        {
            bytes([b]).decode("latin-1")
            for b in range(0x80, 0xC0)
        }
        | {
            bytes([b]).decode("cp1252", errors="ignore")
            for b in range(0x80, 0xC0)
        }
        - {""}
    )
)
_MOJIBAKE_RE = re.compile(rf"[ÃÂ][{re.escape(_CONTINUATION_CHARS)}]")
_FOOTNOTE_PREFIXES = ("1 ", "2 ", "3 ", "4 ", "Quelle:", "*")

INDICATORS_WORKBOOK = (
    "dazubi_zusatztabellen_alle-dualen-berufe_indikatoren_aktuelles-bj.xlsx"
)
KLDB_WORKBOOK = "dazubi_berufsliste_erhebungsberufe-mit-berufsschluesseln-kldb2010.xlsx"
ZUORDNUNGEN_WORKBOOK = "dazubi_berufsliste-berufszuordnungen.xlsx"
PDL_WORKBOOK = "dazubi_berufsliste-p-dl_2025.xlsx"
MINT_WORKBOOK = "dazubi_berufsliste-mint_2025.xlsx"
FOREIGN_BERUFE_WORKBOOK = (
    "dazubi_zusatztabellen_auslaendische-azubis_berufe_2024-2025.xlsx"
)

# 22 metric columns following the identifier block in both indicator sheets:
# (column_name, is_absolute_count)
INDICATOR_METRICS: tuple[tuple[str, bool], ...] = (
    ("new_contracts_total", True),
    ("new_contracts_beginners", True),
    ("new_contracts_female_pct", False),
    ("new_contracts_foreign_pct", False),
    ("new_contracts_no_lower_sec_pct", False),
    ("new_contracts_lower_sec_pct", False),
    ("new_contracts_intermediate_sec_pct", False),
    ("new_contracts_upper_sec_pct", False),
    ("new_contracts_foreign_school_unmapped_pct", False),
    ("early_terminations_total", True),
    ("early_termination_rate_lq_pct", False),
    ("lq_method_flag", False),
    ("final_exams_participations_total", True),
    ("final_exams_candidates_total", True),
    ("final_exams_passed_total", True),
    ("final_exams_repeat_count", True),
    ("final_exams_repeat_share_pct", False),
    ("success_rate_eq1_pct", False),
    ("success_rate_eq2_pct", False),
    ("apprentices_stock_dec31_total", True),
    ("apprentices_stock_female_pct", False),
    ("apprentices_stock_foreign_pct", False),
)

ABSOLUTE_COUNT_COLUMNS: tuple[str, ...] = tuple(
    name for name, is_abs in INDICATOR_METRICS if is_abs
)


@dataclass(frozen=True, slots=True)
class BIBBDazubiBuildResult:
    """Cleaned German BIBB DAZUBI tables and build audit summary.

    Attributes
    ----------
    national_indicators
        National-level dual-apprenticeship occupation table (including ``Insgesamt``).
    state_indicators
        Federal-state by occupation indicator table across 16 German Länder.
    kldb_crosswalk
        Survey occupation crosswalk with zero-padded KldB 2010 keys and MINT flags.
    foreign_share_timeseries
        Longitudinal ``2008–2025`` foreign-apprentice share (%) series.
    summary
        Audit dictionary tracking KldB matching, multiples-of-3 checks, ``*``
        suppression counts, ``lq_method_flag == "E"``, and 2024 NRW cautions.
    """

    national_indicators: pd.DataFrame
    state_indicators: pd.DataFrame
    kldb_crosswalk: pd.DataFrame
    foreign_share_timeseries: pd.DataFrame
    summary: dict[str, Any]


def repair_mojibake(value: str) -> str:
    """Repair UTF-8 text accidentally decoded as CP1252 or Latin-1.

    Parameters
    ----------
    value
        Input string possibly containing mojibake sequences such as
        ``"VerkÃ¤ufer/-in"`` or ``"Ã–ffentlicher Dienst"``.

    Returns
    -------
    str
        Repaired UTF-8 text when CP1252/Latin-1 re-decoding succeeds, or the
        original string unchanged when no valid mojibake sequence is found.
    """

    if not _MOJIBAKE_RE.search(value):
        return value
    for legacy_encoding in ("cp1252", "latin-1"):
        try:
            repaired = value.encode(legacy_encoding).decode("utf-8")
        except UnicodeError:
            continue
        return repaired
    return value


def clean_text(value: str) -> str:
    """Normalize whitespace, Unicode NFC form, and strip control/mojibake defects.

    Parameters
    ----------
    value
        Input string from an XML cell, CSV field, or HTML node.

    Returns
    -------
    str
        Trimmed single-space-normalized NFC string without control characters
        or UTF-8/CP1252 mojibake sequences.
    """

    repaired = repair_mojibake(value).replace("\xa0", " ").replace("\xad", "")
    normalized = unicodedata.normalize("NFC", repaired)
    without_ctrl = _CONTROL_CHAR_RE.sub("", normalized)
    return re.sub(r"\s+", " ", without_ctrl).strip()


def _column_index(col_letters: str) -> int:
    """Convert Excel column letters (e.g. 'A', 'AA') to 0-based index."""

    idx = 0
    for ch in col_letters:
        idx = idx * 26 + (ord(ch) - ord("A") + 1)
    return idx - 1


def read_xlsx_sheets(path: Path) -> dict[str, list[list[str]]]:
    """Read all worksheets of an ``.xlsx`` workbook using Python stdlib XML.

    Parameters
    ----------
    path
        Path to an existing ``.xlsx`` workbook archive.

    Returns
    -------
    dict[str, list[list[str]]]
        Mapping from sheet title to cleaned row lists with empty rows omitted.

    Raises
    ------
    FileNotFoundError
        If ``path`` does not exist on disk.
    """

    if not path.is_file():
        raise FileNotFoundError(f"Missing required BIBB Excel file: {path}")

    with zipfile.ZipFile(path) as archive:
        shared_strings: list[str] = []
        if "xl/sharedStrings.xml" in archive.namelist():
            ss_root = ET.fromstring(archive.read("xl/sharedStrings.xml"))
            t_tag = f"{{{_XLSX_NS['main']}}}t"
            for si in ss_root.findall("main:si", _XLSX_NS):
                shared_strings.append("".join(el.text or "" for el in si.iter(t_tag)))

        workbook = ET.fromstring(archive.read("xl/workbook.xml"))
        rels = ET.fromstring(archive.read("xl/_rels/workbook.xml.rels"))
        rel_map = {rel.attrib["Id"]: rel.attrib["Target"] for rel in rels}

        sheets: dict[str, list[list[str]]] = {}
        rid_attr = f"{{{_XLSX_NS['r']}}}id"
        t_tag = f"{{{_XLSX_NS['main']}}}t"

        for sheet_el in workbook.findall(".//main:sheet", _XLSX_NS):
            sheet_name = sheet_el.attrib["name"]
            target = rel_map[sheet_el.attrib[rid_attr]].lstrip("/")
            if not target.startswith("xl/"):
                target = f"xl/{target}"
            sheet_root = ET.fromstring(archive.read(target))

            rows: list[list[str]] = []
            for row_el in sheet_root.findall(".//main:sheetData/main:row", _XLSX_NS):
                row_cells: dict[int, str] = {}
                max_col = -1
                for cell in row_el.findall("main:c", _XLSX_NS):
                    ref = cell.attrib.get("r", "")
                    match = _COL_REF_RE.match(ref)
                    col_idx = _column_index(match.group(1)) if match else max_col + 1
                    cell_type = cell.attrib.get("t", "")

                    if cell_type == "s":
                        val_el = cell.find("main:v", _XLSX_NS)
                        raw_val = (
                            shared_strings[int(val_el.text)]
                            if val_el is not None and val_el.text is not None
                            else ""
                        )
                    elif cell_type == "inlineStr":
                        raw_val = "".join(el.text or "" for el in cell.iter(t_tag))
                    else:
                        val_el = cell.find("main:v", _XLSX_NS)
                        raw_val = (
                            "" if val_el is None or val_el.text is None else val_el.text
                        )

                    row_cells[col_idx] = clean_text(raw_val)
                    if col_idx > max_col:
                        max_col = col_idx

                if max_col >= 0:
                    row_values = [row_cells.get(i, "") for i in range(max_col + 1)]
                    if any(row_values):
                        rows.append(row_values)
            sheets[sheet_name] = rows
        return sheets


def parse_bibb_numeric(raw_value: str) -> tuple[float | None, str]:
    """Parse one BIBB DAZUBI indicator cell while preserving suppression flags.

    Parameters
    ----------
    raw_value
        Raw string token extracted from a BIBB Excel cell.

    Returns
    -------
    tuple[float | None, str]
        Pair ``(numeric_value, status_flag)`` where ``status_flag`` is one of
        ``"observed"``, ``"suppressed_min_cases"`` (``*``),
        ``"suppressed_or_missing"`` (``-/.//X``), or ``"empty"``.

    Raises
    ------
    ValueError
        If a non-empty token is neither numeric nor a recognized marker.
    """

    cleaned = clean_text(raw_value)
    if cleaned == "":
        return None, "empty"
    if cleaned == "*":
        return None, "suppressed_min_cases"
    if cleaned in {"-", ".", "/", "X", "x"}:
        return None, "suppressed_or_missing"
    try:
        parsed = float(cleaned)
    except ValueError as error:
        raise ValueError(
            f"Unexpected non-numeric BIBB cell token: {cleaned!r}"
        ) from error
    if not math.isfinite(parsed):
        raise ValueError(f"Non-finite BIBB numeric token: {cleaned!r}")
    return parsed, "observed"


def normalize_occupation_name(name: str) -> str:
    """Normalize occupation labels for KldB 2010 matching across BIBB tables.

    Parameters
    ----------
    name
        Raw occupation label from a BIBB indicator or crosswalk workbook.

    Returns
    -------
    str
        Normalized label with predecessor/specialty wrappers standardized.
    """

    text = clean_text(name)
    text = text.replace("(ggf. mit Vorgänger)", "")
    text = re.sub(r"\(alle FR\s*-\s*([^)]+)\)", r"(\1)", text)
    text = re.sub(r"-\s+", "-", text)
    return re.sub(r"\s+", " ", text).strip()


def strip_jurisdiction_suffix(name: str) -> str:
    """Remove trailing chamber jurisdiction parentheses such as ``(IH/Hw)``.

    Parameters
    ----------
    name
        Occupation label possibly carrying a trailing jurisdiction tag.

    Returns
    -------
    str
        Normalized base occupation title without trailing parentheses.
    """

    normalized = normalize_occupation_name(name)
    return re.sub(r"\s*\([^)]*\)\s*$", "", normalized).strip()


def extract_jurisdiction_codes(name: str) -> str:
    """Extract trailing parenthetical chamber jurisdiction codes if present.

    Parameters
    ----------
    name
        Raw occupation string (for example ``"Elektroniker/in (IH/Hw)"``).

    Returns
    -------
    str
        Extracted jurisdiction tag text without parentheses, or ``""`` if absent.
    """

    match = re.search(r"\(([^)]+)\)\s*$", clean_text(name))
    return "" if match is None else match.group(1).strip()


def _cell(row: list[str], idx: int) -> str:
    """Return cell value at index or empty string if short row."""

    return row[idx] if idx < len(row) else ""


def load_kldb2010_crosswalk(
    raw_dir: Path,
) -> tuple[pd.DataFrame, dict[str, dict[str, Any]]]:
    """Build the KldB 2010 occupation crosswalk and lookup index from BIBB files.

    Parameters
    ----------
    raw_dir
        Directory containing the downloaded BIBB DAZUBI ``.xlsx`` lists.

    Returns
    -------
    tuple[pandas.DataFrame, dict[str, dict[str, Any]]]
        Survey-occupation crosswalk DataFrame alongside a multi-index dictionary
        used by :func:`resolve_occupation_kldb`.
    """

    kldb_sheets = read_xlsx_sheets(raw_dir / KLDB_WORKBOOK)
    zuord_sheets = read_xlsx_sheets(raw_dir / ZUORDNUNGEN_WORKBOOK)
    pdl_sheets = read_xlsx_sheets(raw_dir / PDL_WORKBOOK)
    mint_sheets = read_xlsx_sheets(raw_dir / MINT_WORKBOOK)

    crosswalk_rows: list[dict[str, Any]] = []
    mint_by_8: dict[str, str] = {}
    for row in mint_sheets["MINT-Berufe 2025"]:
        code8 = _cell(row, 0)
        if re.fullmatch(r"\d{8}", code8):
            mint_by_8[code8] = _cell(row, 2)

    pdl_by_name: dict[str, tuple[str, str]] = {}
    pdl_by_base: dict[str, tuple[str, str]] = {}
    current_sector = ""
    for row in pdl_sheets["Produktions-, DL-Berufe 2025"]:
        c0, c1 = _cell(row, 0), _cell(row, 1)
        if c0 in {"Produktionsberufe", "Dienstleistungsberufe"}:
            current_sector = c0
            continue
        if re.fullmatch(r"\d{5}", c0) and c1:
            norm = normalize_occupation_name(c1)
            pdl_by_name[norm] = (c0, current_sector)
            pdl_by_base.setdefault(strip_jurisdiction_suffix(c1), (c0, current_sector))

    erh_rows = kldb_sheets["Staatl anerk Berufe u Erprobung"]
    erh_start = next(
        (
            idx + 1
            for idx, r in enumerate(erh_rows)
            if _cell(r, 0).startswith("Erhebungsberuf")
        ),
        3,
    )
    for row in erh_rows[erh_start:]:
        occ, abolish_yr, reorg_yr, code8 = (
            _cell(row, 0),
            _cell(row, 1),
            _cell(row, 2),
            _cell(row, 3),
        )
        if (
            not occ
            or occ.startswith(_FOOTNOTE_PREFIXES)
            or len(occ) == 1
            or (not code8 and not abolish_yr and not reorg_yr)
        ):
            continue
        code5 = code8[:5] if len(code8) >= 5 and code8[:5].isdigit() else ""
        crosswalk_rows.append(
            {
                "occupation_name": occ,
                "kldb2010_5_code": code5,
                "kldb2010_8_code": code8,
                "abolished_year": abolish_yr,
                "last_reorg_year": reorg_yr,
                "is_disabled_regulation": False,
                "mint_focus": mint_by_8.get(code8, ""),
                "source_sheet": "Staatl anerk Berufe u Erprobung",
            }
        )

    beh_rows = kldb_sheets["Berufe f Menschen m Behinderung"]
    beh_start = next(
        (
            idx + 1
            for idx, r in enumerate(beh_rows)
            if _cell(r, 0).startswith("Erhebungsberuf")
        ),
        3,
    )
    for row in beh_rows[beh_start:]:
        occ, code8 = _cell(row, 0), _cell(row, 1)
        if not occ or occ.startswith(_FOOTNOTE_PREFIXES) or len(occ) == 1:
            continue
        code5 = code8[:5] if len(code8) >= 5 and code8[:5].isdigit() else ""
        crosswalk_rows.append(
            {
                "occupation_name": occ,
                "kldb2010_5_code": code5,
                "kldb2010_8_code": code8,
                "abolished_year": "",
                "last_reorg_year": "",
                "is_disabled_regulation": True,
                "mint_focus": mint_by_8.get(code8, ""),
                "source_sheet": "Berufe f Menschen m Behinderung",
            }
        )

    vn_by_name: dict[str, dict[str, set[str]]] = {}
    vn_by_base: dict[str, dict[str, set[str]]] = {}
    current_group = ""
    current_5 = ""
    for row in zuord_sheets["Vorgänger-Nachfolger I"][4:]:
        c0, c1, c2 = _cell(row, 0), _cell(row, 1), _cell(row, 2)
        if c1.startswith(_FOOTNOTE_PREFIXES) or c0.startswith(_FOOTNOTE_PREFIXES):
            continue
        if c1:
            current_group = c1
            current_5 = c0 if re.fullmatch(r"\d{5}", c0) else ""
        if current_group and re.fullmatch(r"\d{8}", c2):
            for key, store in (
                (normalize_occupation_name(current_group), vn_by_name),
                (strip_jurisdiction_suffix(current_group), vn_by_base),
            ):
                bucket = store.setdefault(key, {"5": set(), "8": set()})
                bucket["8"].add(c2)
                bucket["5"].add(current_5 or c2[:5])

    crosswalk_df = pd.DataFrame(crosswalk_rows)
    erh_by_name: dict[str, list[str]] = {}
    erh_by_base: dict[str, list[str]] = {}
    for row in crosswalk_rows:
        code8 = row["kldb2010_8_code"]
        if not code8:
            continue
        erh_by_name.setdefault(
            normalize_occupation_name(row["occupation_name"]), []
        ).append(code8)
        erh_by_base.setdefault(
            strip_jurisdiction_suffix(row["occupation_name"]), []
        ).append(code8)

    lookup: dict[str, dict[str, Any]] = {
        "pdl_by_name": pdl_by_name,
        "pdl_by_base": pdl_by_base,
        "vn_by_name": vn_by_name,
        "vn_by_base": vn_by_base,
        "erh_by_name": erh_by_name,
        "erh_by_base": erh_by_base,
        "mint_by_8": mint_by_8,
    }
    return crosswalk_df, lookup


def resolve_occupation_kldb(
    occupation_name: str,
    lookup: dict[str, Any],
) -> dict[str, Any]:
    """Resolve an indicator-sheet occupation label to KldB 2010 and sector metadata.

    Parameters
    ----------
    occupation_name
        Canonical occupation string from a BIBB indicator worksheet.
    lookup
        Multi-key lookup dictionary built by :func:`load_kldb2010_crosswalk`.

    Returns
    -------
    dict[str, Any]
        Metadata dictionary containing ``kldb2010_5_code``,
        ``kldb2010_8_codes``, ``kldb2010_match_source``, ``pdl_sector``,
        ``is_mint``, and ``mint_focus``.
    """

    norm = normalize_occupation_name(occupation_name)
    base = strip_jurisdiction_suffix(occupation_name)

    code5 = ""
    codes8: list[str] = []
    match_source = "unmapped"
    pdl_sector = ""

    if norm in lookup["pdl_by_name"]:
        code5, pdl_sector = lookup["pdl_by_name"][norm]
        match_source = "exact_pdl"
    elif norm in lookup["vn_by_name"]:
        codes5 = sorted(lookup["vn_by_name"][norm]["5"])
        codes8 = sorted(lookup["vn_by_name"][norm]["8"])
        code5 = codes5[0] if len(codes5) == 1 else "|".join(codes5)
        match_source = "vn1_mapping"
    elif norm in lookup["erh_by_name"]:
        codes8 = sorted(set(lookup["erh_by_name"][norm]))
        codes5 = sorted({c[:5] for c in codes8 if len(c) >= 5})
        code5 = "|".join(codes5)
        match_source = "exact_erhebungsberuf"
    elif base in lookup["vn_by_base"]:
        codes5 = sorted(lookup["vn_by_base"][base]["5"])
        codes8 = sorted(lookup["vn_by_base"][base]["8"])
        code5 = codes5[0] if len(codes5) == 1 else "|".join(codes5)
        match_source = "vn1_base_fallback"
    elif base in lookup["pdl_by_base"]:
        code5, pdl_sector = lookup["pdl_by_base"][base]
        match_source = "pdl_base_fallback"
    elif base in lookup["erh_by_base"]:
        codes8 = sorted(set(lookup["erh_by_base"][base]))
        codes5 = sorted({c[:5] for c in codes8 if len(c) >= 5})
        code5 = "|".join(codes5)
        match_source = "erh_base_fallback"

    if not pdl_sector and base in lookup["pdl_by_base"]:
        pdl_sector = lookup["pdl_by_base"][base][1]

    mint_focuses = sorted(
        {lookup["mint_by_8"][c] for c in codes8 if c in lookup["mint_by_8"]}
    )
    return {
        "kldb2010_5_code": code5,
        "kldb2010_8_codes": "|".join(codes8),
        "kldb2010_match_source": match_source,
        "pdl_sector": pdl_sector,
        "is_mint": bool(mint_focuses),
        "mint_focus": " | ".join(mint_focuses),
    }


def _clean_indicator_rows(
    rows: list[list[str]],
    *,
    is_state_table: bool,
    lookup: dict[str, Any],
    reporting_year: int = 2025,
) -> pd.DataFrame:
    """Clean either the national or Bundesland BIBB indicator sheet uniformly."""

    metric_start_col = 3 if is_state_table else 2
    records: list[dict[str, Any]] = []

    for row in rows[5:]:
        first = _cell(row, 0)
        if first.startswith(_FOOTNOTE_PREFIXES):
            continue

        if is_state_table:
            bundesland = first
            rank_raw = _cell(row, 1)
            occ_name = _cell(row, 2)
            region_scope = "Bundesland"
        else:
            bundesland = "Deutschland"
            rank_raw = first
            occ_name = _cell(row, 1)
            region_scope = "Deutschland"

        if not occ_name:
            continue

        is_total_row = occ_name == "Insgesamt"
        rank_val, rank_status = parse_bibb_numeric(rank_raw)
        kldb_info = (
            {
                "kldb2010_5_code": "",
                "kldb2010_8_codes": "",
                "kldb2010_match_source": "aggregate_total",
                "pdl_sector": "",
                "is_mint": False,
                "mint_focus": "",
            }
            if is_total_row
            else resolve_occupation_kldb(occ_name, lookup)
        )

        record: dict[str, Any] = {
            "reporting_year": reporting_year,
            "region_scope": region_scope,
            "bundesland": bundesland,
            "rank": None if rank_val is None else int(rank_val),
            "rank_raw": rank_raw,
            "rank_status": rank_status,
            "occupation_name": occ_name,
            "jurisdiction_codes": (
                "" if is_total_row else extract_jurisdiction_codes(occ_name)
            ),
            "is_total_row": is_total_row,
            "is_disabled_regulation": ("§ 66" in occ_name or "§ 42r" in occ_name),
            **kldb_info,
        }

        suppressed_stars = 0
        mult3_violations = 0
        for offset, (col_name, is_abs_count) in enumerate(INDICATOR_METRICS):
            raw_cell = _cell(row, metric_start_col + offset)
            if col_name == "lq_method_flag":
                if raw_cell not in {"", "E"}:
                    raise ValueError(f"Unexpected lq_method_flag token: {raw_cell!r}")
                record["lq_method_flag"] = raw_cell
                continue

            parsed_val, status = parse_bibb_numeric(raw_cell)
            if status == "suppressed_min_cases":
                suppressed_stars += 1
            if (
                is_abs_count
                and parsed_val is not None
                and int(round(parsed_val)) % 3 != 0
            ):
                mult3_violations += 1

            record[col_name] = parsed_val
            record[f"{col_name}_raw"] = raw_cell
            record[f"{col_name}_status"] = status

        record["suppressed_star_count"] = suppressed_stars
        record["has_suppressed_star"] = suppressed_stars > 0
        record["multiple_of_3_violations"] = mult3_violations
        record["nrw_part_time_2024_caution"] = bundesland == "Nordrhein-Westfalen" and (
            "Medizinische/-r Fachangestellte/-r" in occ_name
            or "Zahnmedizinische/-r Fachangestellte/-r" in occ_name
            or "(FB)" in occ_name
        )
        records.append(record)

    return pd.DataFrame(records)


def clean_foreign_share_timeseries(raw_dir: Path) -> pd.DataFrame:
    """Parse ``2008–2025`` foreign-apprentice share (%) across occupation groups.

    Parameters
    ----------
    raw_dir
        Directory containing the raw BIBB foreign-apprentice workbook.

    Returns
    -------
    pandas.DataFrame
        Annual time-series DataFrame with parsed shares, raw tokens, and
        suppression flags for all eight BIBB occupation categories.
    """

    sheets = read_xlsx_sheets(raw_dir / FOREIGN_BERUFE_WORKBOOK)
    rows = sheets["Ausländeranteile Berufsgruppen"]

    col_names = (
        "foreign_share_all_occupations_pct",
        "foreign_share_production_pct",
        "foreign_share_services_all_pct",
        "foreign_share_services_primary_pct",
        "foreign_share_services_secondary_pct",
        "foreign_share_mint_pct",
        "foreign_share_two_year_pct",
        "foreign_share_disabled_reg_pct",
    )

    records: list[dict[str, Any]] = []
    for row in rows:
        year_raw = _cell(row, 0)
        if year_raw.startswith(_FOOTNOTE_PREFIXES) or not re.fullmatch(
            r"\d{4}", year_raw
        ):
            continue
        entry: dict[str, Any] = {"reporting_year": int(year_raw)}
        for idx, col in enumerate(col_names, start=1):
            raw_val = _cell(row, idx)
            val, status = parse_bibb_numeric(raw_val)
            entry[col] = val
            entry[f"{col}_raw"] = raw_val
            entry[f"{col}_status"] = status
        records.append(entry)
    return pd.DataFrame(records)


def _count_status_markers(df: pd.DataFrame) -> dict[str, int]:
    """Aggregate cell-level suppression and status counts across indicator columns."""

    counts: dict[str, int] = {}
    for col in df.columns:
        if not col.endswith("_status") or col == "rank_status":
            continue
        for label, cnt in df[col].value_counts().to_dict().items():
            counts[str(label)] = counts.get(str(label), 0) + int(cnt)
    return counts


def build_clean_bibb_dazubi(raw_dir: Path) -> BIBBDazubiBuildResult:
    """Build all cleaned German BIBB DAZUBI tables and audit statistics.

    Parameters
    ----------
    raw_dir
        Directory containing raw BIBB DAZUBI Excel workbooks and optional
        ``provenance.json``.

    Returns
    -------
    BIBBDazubiBuildResult
        Standardized national/state indicator frames, KldB 2010 crosswalk,
        foreign-share time series, and anomaly/rounding audit metadata.
    """

    crosswalk_df, lookup = load_kldb2010_crosswalk(raw_dir)
    ind_sheets = read_xlsx_sheets(raw_dir / INDICATORS_WORKBOOK)

    national_df = _clean_indicator_rows(
        ind_sheets["Alle Berufe (BBiG bzw. HwO) D "],
        is_state_table=False,
        lookup=lookup,
    )
    states_df = _clean_indicator_rows(
        ind_sheets["Alle Berufe nach Ländern"],
        is_state_table=True,
        lookup=lookup,
    )
    foreign_ts_df = clean_foreign_share_timeseries(raw_dir)

    raw_provenance: dict[str, Any] | None = None
    prov_path = raw_dir / "provenance.json"
    if prov_path.is_file():
        raw_provenance = json.loads(prov_path.read_text(encoding="utf-8"))

    nat_occ = national_df.loc[~national_df["is_total_row"]]
    state_occ = states_df.loc[~states_df["is_total_row"]]

    summary: dict[str, Any] = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "raw_dir": raw_dir.as_posix(),
        "raw_provenance": raw_provenance,
        "license": "CC BY-SA 4.0 (https://www.bibb.de/oa)",
        "row_counts": {
            "national_total_rows_including_insgesamt": int(len(national_df)),
            "national_occupation_rows": int(len(nat_occ)),
            "national_insgesamt_rows": int(national_df["is_total_row"].sum()),
            "state_total_rows_including_insgesamt": int(len(states_df)),
            "state_occupation_rows": int(len(state_occ)),
            "state_insgesamt_rows": int(states_df["is_total_row"].sum()),
            "kldb2010_crosswalk_rows": int(len(crosswalk_df)),
            "foreign_share_timeseries_rows": int(len(foreign_ts_df)),
        },
        "coverage": {
            "indicator_reporting_year": 2025,
            "foreign_timeseries_min_year": (
                int(foreign_ts_df["reporting_year"].min())
                if not foreign_ts_df.empty
                else None
            ),
            "foreign_timeseries_max_year": (
                int(foreign_ts_df["reporting_year"].max())
                if not foreign_ts_df.empty
                else None
            ),
            "distinct_bundeslaender": int(states_df["bundesland"].nunique()),
        },
        "kldb2010_matching": {
            "national_matched_5_code": int((nat_occ["kldb2010_5_code"] != "").sum()),
            "national_unmapped": int((nat_occ["kldb2010_5_code"] == "").sum()),
            "national_match_sources": (
                nat_occ["kldb2010_match_source"].value_counts().to_dict()
            ),
            "state_matched_5_code": int((state_occ["kldb2010_5_code"] != "").sum()),
            "state_unmapped": int((state_occ["kldb2010_5_code"] == "").sum()),
        },
        "suppression_and_flags": {
            "national_cell_statuses": _count_status_markers(national_df),
            "state_cell_statuses": _count_status_markers(states_df),
            "national_lq_method_E_count": int(
                (national_df["lq_method_flag"] == "E").sum()
            ),
            "state_lq_method_E_count": int((states_df["lq_method_flag"] == "E").sum()),
            "national_multiple_of_3_violations": int(
                national_df["multiple_of_3_violations"].sum()
            ),
            "state_multiple_of_3_violations": int(
                states_df["multiple_of_3_violations"].sum()
            ),
            "state_nrw_2024_part_time_caution_rows": int(
                states_df["nrw_part_time_2024_caution"].sum()
            ),
        },
        "reporting_anomalies": {
            "2024_nrw_part_time_anomaly": (
                "Confirmed reporting error in Berichtsjahr 2024 "
                "(dazubi_berichtsjahre.pdf p. 31): a North Rhine-Westphalia "
                "chamber misreported 1,726 (>86%) new MFA contracts as "
                "part-time (actual ~36 / 2%), inflating NRW MFA part-time "
                "share (~39%), NRW Freie Berufe (18%), and national MFA "
                "(11.5%). ZFA NRW part-time rose to 6% (162 contracts) and "
                "was confirmed accurate by the chamber."
            ),
            "confidentiality_rounding": (
                "All absolute contract/candidate/stock counts are rounded to "
                "multiples of 3 by BIBB/Destatis; totals ('Insgesamt') may "
                "therefore differ from the sum of component rows."
            ),
            "min_denominator_suppression": (
                "Percentages and rates marked '*' (or blank when base < 20) "
                "are suppressed when the underlying denominator is fewer "
                "than 20 cases."
            ),
        },
    }

    return BIBBDazubiBuildResult(
        national_indicators=national_df,
        state_indicators=states_df,
        kldb_crosswalk=crosswalk_df,
        foreign_share_timeseries=foreign_ts_df,
        summary=summary,
    )


def write_clean_bibb_dazubi(
    result: BIBBDazubiBuildResult,
    out_dir: Path,
) -> dict[str, dict[str, Any]]:
    """Write cleaned BIBB DAZUBI CSVs and ``summary.json`` to disk.

    Parameters
    ----------
    result
        Build result returned by :func:`build_clean_bibb_dazubi`.
    out_dir
        Destination directory (typically git-ignored under ``data/finalized/``).

    Returns
    -------
    dict[str, dict[str, Any]]
        Artifact metadata mapping (paths, byte sizes, SHA-256 digests) for all
        written CSVs and ``summary.json``.
    """

    out_dir.mkdir(parents=True, exist_ok=True)
    outputs_spec = (
        (
            "national_indicators_csv",
            "bibb_dazubi_indicators_national_2025_clean.csv",
            result.national_indicators,
        ),
        (
            "state_indicators_csv",
            "bibb_dazubi_indicators_states_2025_clean.csv",
            result.state_indicators,
        ),
        (
            "kldb_crosswalk_csv",
            "bibb_dazubi_kldb2010_crosswalk.csv",
            result.kldb_crosswalk,
        ),
        (
            "foreign_share_timeseries_csv",
            "bibb_dazubi_foreign_share_timeseries_2008_2025_clean.csv",
            result.foreign_share_timeseries,
        ),
    )

    artifacts: dict[str, dict[str, Any]] = {}
    for key, filename, frame in outputs_spec:
        path = out_dir / filename
        frame.to_csv(path, index=False, encoding="utf-8-sig")
        payload = path.read_bytes()
        artifacts[key] = {
            "path": path.as_posix(),
            "rows": int(len(frame)),
            "bytes": len(payload),
            "sha256": hashlib.sha256(payload).hexdigest(),
        }

    summary_path = out_dir / "summary.json"
    full_summary = {**result.summary, "outputs": artifacts}
    summary_path.write_text(json.dumps(full_summary, indent=2), encoding="utf-8")
    artifacts["summary_json"] = {
        "path": summary_path.as_posix(),
        "bytes": summary_path.stat().st_size,
        "sha256": hashlib.sha256(summary_path.read_bytes()).hexdigest(),
    }
    return artifacts
