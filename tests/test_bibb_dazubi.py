"""Unit tests for the reusable German BIBB DAZUBI workbook cleaner."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape

import pandas as pd
import pytest

from dsm_project.data.bibb_dazubi import (
    FOREIGN_BERUFE_WORKBOOK,
    INDICATORS_WORKBOOK,
    KLDB_WORKBOOK,
    MINT_WORKBOOK,
    PDL_WORKBOOK,
    ZUORDNUNGEN_WORKBOOK,
    BIBBDazubiBuildResult,
    build_clean_bibb_dazubi,
    clean_foreign_share_timeseries,
    clean_text,
    extract_jurisdiction_codes,
    load_kldb2010_crosswalk,
    normalize_occupation_name,
    parse_bibb_numeric,
    read_xlsx_sheets,
    repair_mojibake,
    resolve_occupation_kldb,
    strip_jurisdiction_suffix,
    write_clean_bibb_dazubi,
)


def _col_letter(idx: int) -> str:
    letters = ""
    n = idx + 1
    while n > 0:
        n, rem = divmod(n - 1, 26)
        letters = chr(ord("A") + rem) + letters
    return letters


def _write_minimal_xlsx(path: Path, sheets: dict[str, list[list[str]]]) -> None:
    """Write a minimal valid OOXML .xlsx workbook with inline strings."""

    rels_mime = "application/vnd.openxmlformats-package.relationships+xml"
    main_mime = (
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"
    )
    ws_mime = (
        "application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"
    )
    rel_ns = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"

    content_types = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">',
        f'<Default Extension="rels" ContentType="{rels_mime}"/>',
        '<Default Extension="xml" ContentType="application/xml"/>',
        f'<Override PartName="/xl/workbook.xml" ContentType="{main_mime}"/>',
    ]
    wb_sheets = []
    wb_rels = []
    sheet_xmls: dict[str, str] = {}

    for idx, (sheet_name, rows) in enumerate(sheets.items(), start=1):
        rid = f"rId{idx}"
        target = f"worksheets/sheet{idx}.xml"
        content_types.append(
            f'<Override PartName="/xl/{target}" ContentType="{ws_mime}"/>'
        )
        wb_sheets.append(
            f'<sheet name="{escape(sheet_name)}" sheetId="{idx}" '
            f'xmlns:r="{rel_ns}" r:id="{rid}"/>'
        )
        wb_rels.append(
            f'<Relationship Id="{rid}" Type="{rel_ns}/worksheet" Target="{target}"/>'
        )

        row_parts = []
        for r_idx, row in enumerate(rows, start=1):
            cells = []
            for c_idx, value in enumerate(row):
                ref = f"{_col_letter(c_idx)}{r_idx}"
                cells.append(
                    f'<c r="{ref}" t="inlineStr"><is><t>{escape(value)}</t></is></c>'
                )
            row_parts.append(f'<row r="{r_idx}">{"".join(cells)}</row>')
        sheet_xmls[f"xl/{target}"] = (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
            f"<sheetData>{''.join(row_parts)}</sheetData></worksheet>"
        )

    content_types.append("</Types>")
    root_rels = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        "<Relationships "
        'xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        f'<Relationship Id="rId1" Type="{rel_ns}/officeDocument" '
        'Target="xl/workbook.xml"/>'
        "</Relationships>"
    )
    workbook_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        f"<sheets>{''.join(wb_sheets)}</sheets></workbook>"
    )
    workbook_rels_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        f"{''.join(wb_rels)}</Relationships>"
    )

    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("[Content_Types].xml", "".join(content_types))
        zf.writestr("_rels/.rels", root_rels)
        zf.writestr("xl/workbook.xml", workbook_xml)
        zf.writestr("xl/_rels/workbook.xml.rels", workbook_rels_xml)
        for member, payload in sheet_xmls.items():
            zf.writestr(member, payload)


def _create_fixture_raw_dir(root: Path) -> Path:
    """Create a complete minimal offline BIBB DAZUBI workbook suite."""

    root.mkdir(parents=True, exist_ok=True)
    _write_minimal_xlsx(
        root / KLDB_WORKBOOK,
        {
            "Staatl anerk Berufe u Erprobung": [
                ["zurück"],
                ["Tabelle 1"],
                ["Erhebungsberuf", "Aufhebungsjahr", "Neuordnung", "KldB 2010"],
                ["", "Aufheb", "Neu", ""],
                ["Medizinische/-r Fachangestellte/-r (FB)", "", "2006", "81102820"],
            ],
            "Berufe f Menschen m Behinderung": [
                ["zurück"],
                ["Tabelle 2"],
                ["Erhebungsberuf", "KldB 2010"],
                ["A"],
                ["Assistent/-in (§ 66 BBiG) (IH)", "83212080"],
            ],
        },
    )
    _write_minimal_xlsx(
        root / ZUORDNUNGEN_WORKBOOK,
        {
            "Vorgänger-Nachfolger I": [
                ["zurück"],
                ["Tabelle I"],
                ["5-Steller", "Ausbildungsberufe", "8-Steller", "Erhebungsberufe"],
                ["5-Steller", "", "8-Steller"],
                [
                    "25212",
                    "Kraftfahrzeugmechatroniker/-in (ggf. mit Vorgänger) (IH/Hw/HwEx)",
                    "25212370",
                    "Kraftfahrzeugmechatroniker/-in (Hw)",
                ],
            ]
        },
    )
    _write_minimal_xlsx(
        root / PDL_WORKBOOK,
        {
            "Produktions-, DL-Berufe 2025": [
                ["zurück"],
                ["Titel"],
                ["Code", "Beruf"],
                ["", ""],
                ["Produktionsberufe"],
                ["25212", "Kraftfahrzeugmechatroniker/-in (IH/Hw)"],
                ["Dienstleistungsberufe"],
                ["81102", "Medizinische/-r Fachangestellte/-r (FB)"],
            ]
        },
    )
    _write_minimal_xlsx(
        root / MINT_WORKBOOK,
        {
            "MINT-Berufe 2025": [
                ["zurück"],
                ["Titel"],
                ["Code8", "Beruf", "MINT"],
                ["", "", ""],
                ["25212370", "Kraftfahrzeugmechatroniker/-in (Hw)", "Technik - Kfz"],
            ]
        },
    )

    banner = [["zurück"], ["Tabelle"], ["Header1"], ["Header2"], ["Header3"]]
    nat_rows = [
        *banner,
        [
            "1",
            "Kraftfahrzeugmechatroniker/-in (IH/Hw/HwEx)",
            "300",
            "270",
            "6.0",
            "17.0",
            "2.0",
            "32.0",
            "50.0",
            "14.0",
            "2.0",
            "90",
            "30.0",
            "",
            "150",
            "144",
            "135",
            "12",
            "8.0",
            "90.0",
            "93.75",
            "900",
            "5.5",
            "14.5",
        ],
        [
            "2",
            "Kleinstberuf (§ 66 BBiG) (IH)",
            "12",
            "12",
            "*",
            "*",
            "*",
            "*",
            "*",
            "*",
            "*",
            "3",
            "*",
            "E",
            "6",
            "6",
            "6",
            "0",
            "*",
            "*",
            "*",
            "18",
            "*",
            "*",
        ],
        [
            "",
            "Insgesamt",
            "312",
            "282",
            "6.0",
            "17.0",
            "2.0",
            "32.0",
            "50.0",
            "14.0",
            "2.0",
            "93",
            "30.0",
            "",
            "156",
            "150",
            "141",
            "12",
            "8.0",
            "90.0",
            "94.0",
            "918",
            "5.5",
            "14.5",
        ],
        ["1 Meldefehler Hinweis"],
    ]
    state_rows = [
        *banner,
        [
            "Nordrhein-Westfalen",
            "1",
            "Medizinische/-r Fachangestellte/-r (FB)",
            "3600",
            "3300",
            "98.0",
            "25.0",
            "1.0",
            "20.0",
            "60.0",
            "18.0",
            "1.0",
            "600",
            "20.0",
            "",
            "2400",
            "2340",
            "2100",
            "240",
            "10.0",
            "87.5",
            "89.7",
            "9900",
            "98.0",
            "22.0",
        ],
        [
            "Nordrhein-Westfalen",
            "",
            "Insgesamt",
            "3600",
            "3300",
            "98.0",
            "25.0",
            "1.0",
            "20.0",
            "60.0",
            "18.0",
            "1.0",
            "600",
            "20.0",
            "",
            "2400",
            "2340",
            "2100",
            "240",
            "10.0",
            "87.5",
            "89.7",
            "9900",
            "98.0",
            "22.0",
        ],
    ]
    _write_minimal_xlsx(
        root / INDICATORS_WORKBOOK,
        {
            "Alle Berufe (BBiG bzw. HwO) D ": nat_rows,
            "Alle Berufe nach Ländern": state_rows,
        },
    )
    _write_minimal_xlsx(
        root / FOREIGN_BERUFE_WORKBOOK,
        {
            "Ausländeranteile Berufsgruppen": [
                ["zurück"],
                ["Tabelle 3"],
                [
                    "Jahr",
                    "Insgesamt",
                    "Prod",
                    "DL",
                    "PrimDL",
                    "SekDL",
                    "MINT",
                    "2J",
                    "Beh",
                ],
                ["", "", "", "", "", "", "", "", ""],
                ["2024", "14.7", "11.1", "17.1", "17.3", "16.6", "11.4", "22.8", ""],
                ["2025", "17.8", "13.8", "20.4", "20.6", "20.1", "13.7", "28.2", ""],
            ]
        },
    )
    (root / "provenance.json").write_text(
        json.dumps({"source_url": "https://www.bibb.de/de/12129.php", "files": []}),
        encoding="utf-8",
    )
    return root


def test_text_normalization_and_jurisdiction_helpers() -> None:
    """Verify whitespace/control cleanup and occupation key normalization."""

    assert clean_text("  Kaufmann/\nKauffrau\x00  (IH) ") == "Kaufmann/ Kauffrau (IH)"
    assert (
        normalize_occupation_name(
            "Kraftfahrzeug-\nmechatroniker/-in (ggf. mit Vorgänger) (IH)"
        )
        == "Kraftfahrzeug-mechatroniker/-in (IH)"
    )
    assert strip_jurisdiction_suffix("Medizinische/-r Fachangestellte/-r (FB)") == (
        "Medizinische/-r Fachangestellte/-r"
    )
    assert (
        extract_jurisdiction_codes("Kraftfahrzeugmechatroniker/-in (IH/Hw/HwEx)")
        == "IH/Hw/HwEx"
    )


def test_parse_bibb_numeric_preserves_suppression_statuses() -> None:
    """Verify '*' and '-' suppression tokens vs valid numeric cells."""

    assert parse_bibb_numeric("23769") == (23769.0, "observed")
    assert parse_bibb_numeric("*") == (None, "suppressed_min_cases")
    assert parse_bibb_numeric("-") == (None, "suppressed_or_missing")
    assert parse_bibb_numeric("") == (None, "empty")
    with pytest.raises(ValueError, match="Unexpected non-numeric BIBB cell token"):
        parse_bibb_numeric("INVALID_TOKEN")


def test_read_xlsx_sheets_raises_on_missing_file(tmp_path: Path) -> None:
    """Verify missing workbook fails with FileNotFoundError."""

    with pytest.raises(FileNotFoundError, match="Missing required BIBB Excel file"):
        read_xlsx_sheets(tmp_path / "missing.xlsx")


def test_kldb2010_crosswalk_and_resolution(tmp_path: Path) -> None:
    """Verify KldB 2010 5/8-digit code resolution and MINT/P-DL enrichment."""

    raw_dir = _create_fixture_raw_dir(tmp_path / "raw")
    crosswalk, lookup = load_kldb2010_crosswalk(raw_dir)
    assert len(crosswalk) == 2
    assert bool(crosswalk.loc[1, "is_disabled_regulation"]) is True

    resolved = resolve_occupation_kldb(
        "Kraftfahrzeugmechatroniker/-in (IH/Hw/HwEx)", lookup
    )
    assert resolved["kldb2010_5_code"] == "25212"
    assert resolved["pdl_sector"] == "Produktionsberufe"


def test_clean_foreign_share_timeseries_parses_years_and_empty_cells(
    tmp_path: Path,
) -> None:
    """Verify 2024-2025 foreign share table preserves missing disabled-reg values."""

    raw_dir = _create_fixture_raw_dir(tmp_path / "raw")
    ts = clean_foreign_share_timeseries(raw_dir)
    assert list(ts["reporting_year"]) == [2024, 2025]
    assert pd.isna(ts.loc[0, "foreign_share_disabled_reg_pct"])
    assert ts.loc[0, "foreign_share_disabled_reg_pct_status"] == "empty"
    assert ts.loc[1, "foreign_share_all_occupations_pct"] == pytest.approx(17.8)


def test_build_and_write_clean_bibb_dazubi_pipeline(tmp_path: Path) -> None:
    """Verify full build/write pipeline, suppression flags, totals, and NRW caution."""

    raw_dir = _create_fixture_raw_dir(tmp_path / "raw")
    result = build_clean_bibb_dazubi(raw_dir)
    assert isinstance(result, BIBBDazubiBuildResult)

    nat = result.national_indicators
    assert len(nat) == 3
    assert int(nat["is_total_row"].sum()) == 1
    assert int((nat["lq_method_flag"] == "E").sum()) == 1
    assert int(nat.loc[1, "suppressed_star_count"]) > 0
    assert (
        result.summary["suppression_and_flags"]["national_multiple_of_3_violations"]
        == 0
    )

    states = result.state_indicators
    assert int(states["nrw_part_time_2024_caution"].sum()) == 1

    out_dir = tmp_path / "finalized"
    artifacts = write_clean_bibb_dazubi(result, out_dir)
    assert set(artifacts) == {
        "national_indicators_csv",
        "state_indicators_csv",
        "kldb_crosswalk_csv",
        "foreign_share_timeseries_csv",
        "summary_json",
    }
    summary_disk = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert "2024_nrw_part_time_anomaly" in summary_disk["reporting_anomalies"]
    nat_csv = out_dir / "bibb_dazubi_indicators_national_2025_clean.csv"
    assert nat_csv.read_bytes()[:3] == b"\xef\xbb\xbf"


def test_repair_mojibake_and_nfc_normalization() -> None:
    """Verify UTF-8/CP1252 mojibake, NFD umlauts, and NBSP are normalized."""

    assert repair_mojibake("VerkÃ¤ufer/-in") == "Verkäufer/-in"
    assert repair_mojibake("Ã–ffentlicher Dienst") == "Öffentlicher Dienst"
    assert repair_mojibake("Â§ 66 BBiG") == "§ 66 BBiG"
    assert repair_mojibake("Verkäufer/-in") == "Verkäufer/-in"
    assert repair_mojibake("Straßenbauer/in") == "Straßenbauer/in"
    assert clean_text("Verka\u0308ufer\xad/-in\xa0") == "Verkäufer/-in"
    assert clean_text("Verkäufer/\xa0-in") == "Verkäufer/ -in"
    assert clean_text("VerkÃ¤ufer/-in") == "Verkäufer/-in"
    with pytest.raises(ValueError, match="Non-finite BIBB numeric token"):
        parse_bibb_numeric("inf")
    with pytest.raises(ValueError, match="Non-finite BIBB numeric token"):
        parse_bibb_numeric("NaN")
