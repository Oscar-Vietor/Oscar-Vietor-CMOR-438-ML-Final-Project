"""Unit tests for Destatis Berufsbildungsstatistik (21211) ingestion & cleaning."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape

import pandas as pd
import pytest

from dsm_project.data.destatis_21211 import (
    Destatis21211BuildResult,
    build_clean_destatis_21211,
    compute_sha256,
    is_destatis_total_row,
    parse_destatis_value,
    parse_kldb_2010_code,
    read_xlsx_sheets_filtered,
    write_clean_destatis_21211,
)

NS_MAIN = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
NS_REL = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"


def _col_letter(idx: int) -> str:
    """Convert 0-based column index to Excel column letter(s)."""
    result = ""
    cur = idx
    while cur >= 0:
        result = chr(ord("A") + (cur % 26)) + result
        cur = (cur // 26) - 1
    return result


def _write_minimal_xlsx(path: Path, sheets: dict[str, list[list[str]]]) -> None:
    """Write a lightweight, valid OOXML .xlsx workbook with inline strings."""
    ooxml_office = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    sheet_ct = (
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"
    )
    ws_ct = "application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"
    rels_ct = "application/vnd.openxmlformats-package.relationships+xml"
    content_types = [
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>',
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">',
        f'<Default Extension="rels" ContentType="{rels_ct}"/>',
        '<Default Extension="xml" ContentType="application/xml"/>',
        f'<Override PartName="/xl/workbook.xml" ContentType="{sheet_ct}"/>',
    ]
    wb_sheets = []
    wb_rels = []
    sheet_xml_blobs: dict[str, str] = {}

    for idx, (sheet_name, rows) in enumerate(sheets.items(), start=1):
        rid = f"rId{idx}"
        part = f"worksheets/sheet{idx}.xml"
        content_types.append(f'<Override PartName="/xl/{part}" ContentType="{ws_ct}"/>')
        wb_sheets.append(
            f'<sheet name="{escape(sheet_name)}" sheetId="{idx}" r:id="{rid}"/>'
        )
        wb_rels.append(
            f'<Relationship Id="{rid}" '
            f'Type="{ooxml_office}/worksheet" '
            f'Target="{part}"/>'
        )
        row_xml = []
        for r_idx, row in enumerate(rows, start=1):
            cells = []
            for c_idx, val in enumerate(row):
                ref = f"{_col_letter(c_idx)}{r_idx}"
                cells.append(
                    f'<c r="{ref}" t="inlineStr"><is><t>{escape(val)}</t></is></c>'
                )
            row_xml.append(f'<row r="{r_idx}">{"".join(cells)}</row>')
        sheet_xml_blobs[f"xl/{part}"] = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            f'<worksheet xmlns="{NS_MAIN}">'
            f"<sheetData>{''.join(row_xml)}</sheetData>"
            "</worksheet>"
        )

    content_types.append("</Types>")
    workbook_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        f'<workbook xmlns="{NS_MAIN}" xmlns:r="{NS_REL}">'
        f"<sheets>{''.join(wb_sheets)}</sheets>"
        "</workbook>"
    )
    rel_ns = "http://schemas.openxmlformats.org/package/2006/relationships"
    workbook_rels_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        f'<Relationships xmlns="{rel_ns}">'
        f"{''.join(wb_rels)}"
        "</Relationships>"
    )
    root_rels_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        f'<Relationships xmlns="{rel_ns}">'
        '<Relationship Id="rId1" '
        f'Type="{ooxml_office}/officeDocument" '
        'Target="xl/workbook.xml"/>'
        "</Relationships>"
    )

    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", "".join(content_types))
        zf.writestr("_rels/.rels", root_rels_xml)
        zf.writestr("xl/workbook.xml", workbook_xml)
        zf.writestr("xl/_rels/workbook.xml.rels", workbook_rels_xml)
        for member, blob in sheet_xml_blobs.items():
            zf.writestr(member, blob)


def test_parse_destatis_value_markers_and_rounding() -> None:
    """Verify Destatis count rounding checks, decimal rates, and status symbols."""
    ok_count = parse_destatis_value("461919", integer_count=True)
    assert ok_count.numeric_value == 461919.0
    assert ok_count.status == "ok"
    assert ok_count.is_multiple_of_3 is True

    non_mult = parse_destatis_value("461920", integer_count=True)
    assert non_mult.numeric_value == 461920.0
    assert non_mult.is_multiple_of_3 is False

    revised_rate = parse_destatis_value("29,2 r", integer_count=False)
    assert revised_rate.numeric_value == pytest.approx(29.2)
    assert revised_rate.status == "revised"
    assert revised_rate.is_multiple_of_3 is None

    footnote = parse_destatis_value("1050*", integer_count=False)
    assert footnote.numeric_value == 1050.0
    assert footnote.status == "footnote_marked"

    assert parse_destatis_value(".").status == "suppressed_or_unknown"
    assert parse_destatis_value("X").status == "cell_locked_not_meaningful"
    assert parse_destatis_value("-").status == "structural_zero"
    assert parse_destatis_value("…").status == "delayed"
    assert parse_destatis_value("–").status == "series_break"
    assert parse_destatis_value("/").status == "not_reliable_suppressed"
    assert parse_destatis_value(None).status == "missing"
    assert parse_destatis_value("inf").status == "unparsed_text"
    assert parse_destatis_value("nan").status == "unparsed_text"

    with pytest.raises(ValueError, match="Unexpected boolean"):
        parse_destatis_value(True)


def test_parse_kldb_2010_code_and_total_sentinel() -> None:
    """Verify KldB 2010 code decomposition and Insgesamt total-row detection."""
    parsed = parse_kldb_2010_code("25102")
    assert parsed == {
        "kldb_5digit": "25102",
        "kldb_1digit_berufsbereich": "2",
        "kldb_3digit_berufsgruppe": "251",
        "kldb_anforderungsniveau": "2",
    }
    assert parse_kldb_2010_code("Insgesamt")["kldb_5digit"] is None

    assert is_destatis_total_row(
        {"bundesland": "Insgesamt", "geschlecht": "Frauen"},
        ("bundesland", "geschlecht"),
    )
    assert not is_destatis_total_row(
        {"bundesland": "Bayern", "geschlecht": "Frauen"},
        ("bundesland", "geschlecht"),
    )


def test_read_xlsx_filtered_and_end_to_end_pipeline(tmp_path: Path) -> None:
    """Exercise selective XLSX reading, multi-release precedence, and CSV export."""
    raw_dir = tmp_path / "raw"
    out_dir = tmp_path / "finalized"
    raw_dir.mkdir()

    wb_2024 = raw_dir / "statistischer-bericht-2110300247005.xlsx"
    wb_2025 = raw_dir / "statistischer-bericht-2110300257005.xlsx"

    _write_minimal_xlsx(
        wb_2024,
        {
            "21211-01": [["Layout sheet should be ignored"]],
            "csv-21211-01": [
                [
                    "Statistik_Code",
                    "Statistik_Label",
                    "Teilgruppe",
                    "Ausbildungsbereich",
                    "Nationalitaet",
                    "Geschlecht",
                    "Berichtsjahr",
                    "Neuabschluesse_Anzahl",
                ],
                [
                    "21211",
                    "Berufsbildungsstatistik",
                    "Neu abgeschlossene Ausbildungsverträge",
                    "Handwerk",
                    "Deutsche",
                    "Frauen",
                    "2024",
                    "300",
                ],
            ],
            "csv-21211-36": [
                [
                    "Statistik_Code",
                    "Statistik_Label",
                    "Teilgruppe",
                    "Berichtsjahr",
                    "Ausbildungsbereich",
                    "Nationalitaet",
                    "Geschlecht",
                    "Bundesland",
                    "Loesungsquote_Prozent",
                ],
                [
                    "21211",
                    "Berufsbildungsstatistik",
                    "Lösungen",
                    "2024",
                    "Handwerk",
                    "Insgesamt",
                    "Insgesamt",
                    "Bayern",
                    "31.4",
                ],
            ],
        },
    )

    _write_minimal_xlsx(
        wb_2025,
        {
            "csv-21211-ignore": [["Unexpected", "Header"], ["a", "b"]],
            "csv-21211-01": [
                [
                    "Statistik_Code",
                    "Statistik_Label",
                    "Teilgruppe",
                    "Ausbildungsbereich",
                    "Nationalitaet",
                    "Geschlecht",
                    "Berichtsjahr",
                    "Neuabschluesse_Anzahl",
                ],
                [
                    "21211",
                    "Berufsbildungsstatistik",
                    "Neu abgeschlossene Ausbildungsverträge",
                    "Handwerk",
                    "Deutsche",
                    "Frauen",
                    "2024",
                    "303 r",
                ],
                [
                    "21211",
                    "Berufsbildungsstatistik",
                    "Neu abgeschlossene Ausbildungsverträge",
                    "Handwerk",
                    "Deutsche",
                    "Frauen",
                    "2025",
                    ".",
                ],
            ],
            "csv-21211-05": [
                [
                    "Statistik_Code",
                    "Statistik_Label",
                    "Teilgruppe",
                    "Ausbildungsbereich",
                    "Nationalitaet",
                    "Geschlecht",
                    "Berichtsjahr",
                    "Pruefungen_Anzahl",
                    "Bestandene_Pruefungen_Anzahl",
                ],
                [
                    "21211",
                    "Berufsbildungsstatistik",
                    "Abschlussprüfungen",
                    "Handwerk",
                    "Deutsche",
                    "Frauen",
                    "2024",
                    "150",
                    "120",
                ],
            ],
            "csv-21211-10": [
                [
                    "Statistik_Code",
                    "Statistik_Label",
                    "Teilgruppe",
                    "Ausbildungsbereich",
                    "Fachliche Eignung",
                    "Geschlecht",
                    "Berichtsjahr",
                    "Ausbilder_Anzahl",
                ],
                [
                    "21211",
                    "Berufsbildungsstatistik",
                    "Ausbilder/innen",
                    "Handwerk",
                    "Insgesamt",
                    "Frauen",
                    "2025",
                    "900",
                ],
            ],
            "csv-21211-44": [
                [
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
                ],
                [
                    "21211",
                    "Berufsbildungsstatistik",
                    "Neuabschlüsse",
                    "2025",
                    "Handwerk",
                    "Insgesamt",
                    "Bayern",
                    "1020",
                    "950",
                    "1100",
                    "X",
                ],
            ],
            "csv-21211-45": [
                [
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
                ],
                [
                    "21211",
                    "Berufsbildungsstatistik",
                    "Neu abgeschlossene Ausbildungsverträge",
                    "2025",
                    "251",
                    "25102",
                    "Maschinen- und Anlagenführer/in",
                    "Industrie und Handel",
                    "Männer",
                    "Insgesamt",
                    "450",
                ],
                [
                    "21211",
                    "Berufsbildungsstatistik",
                    "Neu abgeschlossene Ausbildungsverträge",
                    "2025",
                    "251",
                    "25102",
                    "Maschinen- und Anlagenführer/in",
                    "Industrie und Handel",
                    "Männer",
                    "Abitur",
                    "90",
                ],
            ],
        },
    )

    filtered = read_xlsx_sheets_filtered(wb_2024, sheet_prefix="csv-")
    assert set(filtered.keys()) == {"csv-21211-01", "csv-21211-36"}

    result = build_clean_destatis_21211(raw_dir)
    assert isinstance(result, Destatis21211BuildResult)

    ts_df = result.timeseries_sector_panel
    row_2024 = ts_df.loc[ts_df["berichtsjahr"] == 2024].iloc[0]
    assert row_2024["neuabschluesse"] == 303.0
    assert row_2024["neuabschluesse_status"] == "revised"
    assert row_2024["pruefungs_erfolgsquote_pct"] == pytest.approx(80.0)
    assert not bool(row_2024["is_total_row"])

    row_2025 = ts_df.loc[ts_df["berichtsjahr"] == 2025].iloc[0]
    assert pd.isna(row_2025["neuabschluesse"])
    assert row_2025["neuabschluesse_status"] == "suppressed_or_unknown"

    occ_df = result.occupation_kldb_panel
    assert len(occ_df) == 1
    assert occ_df.iloc[0]["kldb_3digit_berufsgruppe"] == "251"
    assert occ_df.iloc[0]["neuabschluesse"] == 450.0

    written = write_clean_destatis_21211(raw_dir=raw_dir, output_dir=out_dir)
    assert written["summary"].exists()
    summary = json.loads(written["summary"].read_text(encoding="utf-8"))
    csv_name = written["timeseries_sector_panel"].name
    assert summary["output_files"][csv_name]["sha256"] == compute_sha256(
        written["timeseries_sector_panel"]
    )
    assert summary["status_counts"]["suppressed_or_unknown"] >= 1
    assert summary["status_counts"]["cell_locked_not_meaningful"] >= 1
