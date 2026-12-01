"""Unit tests for U.S. DOL Registered Apprenticeship ingestion & cleaning."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from dsm_project.data.us_apprenticeship import (
    USApprenticeshipBuildResult,
    build_clean_us_apprenticeship,
    normalize_us_state,
    parse_dol_eta_html_tables,
    parse_oa_grantee_report_html,
    parse_us_apprenticeship_value,
    write_clean_us_apprenticeship,
)


def test_parse_us_apprenticeship_value_flags() -> None:
    """Verify number parsing, unit extraction, and suppression/missing flags."""
    num = parse_us_apprenticeship_value("593,690", metric_kind="count")
    assert num.numeric_value == 593690.0
    assert num.status == "ok"
    assert num.unit == "count"

    pct = parse_us_apprenticeship_value("47%*", metric_kind="percent")
    assert pct.numeric_value == 47.0
    assert pct.unit == "percent"
    assert pct.status == "footnote_marked"

    usd = parse_us_apprenticeship_value("$1,250")
    assert usd.numeric_value == 1250.0
    assert usd.unit == "usd"

    assert parse_us_apprenticeship_value("NA").status == "not_available"
    assert parse_us_apprenticeship_value("-").status == "not_reported_or_zero"
    assert parse_us_apprenticeship_value("**").status == "suppressed_or_redacted"
    assert parse_us_apprenticeship_value("").status == "missing"

    sup = parse_us_apprenticeship_value(
        -1,
        metric_kind="proportion",
        treat_negative_one_as_suppressed=True,
    )
    assert sup.numeric_value is None
    assert sup.status == "suppressed_pii"

    non_sup = parse_us_apprenticeship_value(
        -1,
        treat_negative_one_as_suppressed=False,
    )
    assert non_sup.numeric_value == -1.0
    assert non_sup.status == "ok"

    with pytest.raises(ValueError, match="Unexpected boolean"):
        parse_us_apprenticeship_value(False)


def test_normalize_us_state_variants_and_typos() -> None:
    """Verify full names, postal codes, territories, totals, and DOL typos."""
    assert normalize_us_state("District of Colombia")["state_code"] == "DC"
    assert normalize_us_state("TX")["state_name"] == "Texas"
    assert normalize_us_state("Puerto Rico")["jurisdiction_kind"] == "territory"

    nat = normalize_us_state("National Programs")
    assert nat["state_code"] == "NAT_PROG"
    assert bool(nat["is_total_row"]) is True

    gt = normalize_us_state("Grand Total")
    assert gt["state_code"] == "GRAND_TOTAL"
    assert bool(gt["is_total_row"]) is True


def test_parse_dol_eta_html_and_grantee_report_pipeline(tmp_path: Path) -> None:
    """Exercise DOL ETA HTML tables, union flags, Grantee JSON, and CSV export."""
    raw_dir = tmp_path / "raw"
    out_dir = tmp_path / "finalized"
    raw_dir.mkdir()

    fy2012_html = """
    <html><body>
      <table>
        <tr><th>Fiscal Year</th><th>Active Apprentices</th><th>New Apprentices</th>
            <th>Total Completers</th><th>Active Programs</th><th>New Programs</th></tr>
        <tr><td>2011</td><td>357,000</td><td>120,000</td><td>50,000</td><td>20,000</td><td>1,000</td></tr>
      </table>
      <table>
        <tr><th>Item</th><th>FY 2011</th><th>FY 2012</th></tr>
        <tr><td>Active Apprentices</td><td>62,404</td><td>73,748</td></tr>
        <tr><td>Active Male</td><td>51,459</td><td>60,671</td></tr>
      </table>
      <table>
        <tr>
          <th>State</th><th>Active During Apprentices</th>
          <th>Active During Programs</th><th>New Apprentices</th>
          <th>New Programs</th><th>Completers</th>
        </tr>
        <tr>
          <td>District of Colombia</td><td>1,000</td><td>25</td>
          <td>400</td><td>2</td><td></td>
        </tr>
        <tr><td>Texas</td><td>12,000</td><td>300</td><td>4,000</td><td>30</td><td>900</td></tr>
      </table>
      <table>
        <tr><th colspan="2">Top 10 Occupations for Fiscal Year 2012</th></tr>
        <tr><th>Occupation Title</th><th>Active Apprentices</th></tr>
        <tr><td>Electrician</td><td>36,000</td></tr>
      </table>
    </body></html>
    """

    fy2020_html = """
    <html><body>
      <table>
        <tr><th>Fiscal Year</th><th>Active Apprentices</th><th>New Apprentices</th>
            <th>Total Completers</th><th>Active Programs</th><th>New Programs</th></tr>
        <tr><td>2011</td><td>358,500</td><td>121,000</td><td>50,500</td><td>20,100</td><td>1,050</td></tr>
        <tr><td>2020</td><td>585,000</td><td>221,000</td><td>81,000</td><td>26,000</td><td>2,500</td></tr>
      </table>
      <table>
        <tr><th>Item</th><th>2020</th></tr>
        <tr><td>Active Apprentices</td><td>122,767</td></tr>
        <tr><td>Active Male</td><td>93,678</td></tr>
      </table>
      <table>
        <tr><th>Item</th><th>2020</th></tr>
        <tr><td>Active Apprentices</td><td>275,324</td></tr>
        <tr><td>New Apprentices</td><td>110,000</td></tr>
      </table>
      <table>
        <tr><th>State</th><th>Active Apprentices</th><th>New Apprentices</th>
            <th>Completers</th><th>Active Programs</th><th>New Programs</th></tr>
        <tr><th>State</th><th>Active Apprentices</th><th>New Apprentices</th>
            <th>Completers</th><th>Active Programs</th><th>New Programs</th></tr>
        <tr>
          <td>TX</td><td>20,000</td><td>8,000</td><td>3,000</td><td>500</td><td>50</td>
        </tr>
        <tr>
          <td>National Programs</td><td>100,000</td><td>50,000</td>
          <td>15,000</td><td>150</td><td>20</td>
        </tr>
      </table>
      <table>
        <tr><th>Program Type</th><th>Active Apprentices</th><th>Active Programs</th>
            <th>Percent Active Apprentices</th><th>Percent Active Programs</th></tr>
        <tr>
          <td>Employer Only (Non-Joint)</td><td>105,301</td><td>8,545</td>
          <td>38%</td><td>84%</td>
        </tr>
        <tr>
          <td>Joint Labor-Management</td><td>170,023</td><td>1,621</td>
          <td>62%</td><td>16%</td>
        </tr>
      </table>
      <table>
        <tr><th>Occupation Title</th><th>O*NET Code</th><th>Active Apprentices</th></tr>
        <tr><td>Electrician</td><td>47-2111.00</td><td>60,000</td></tr>
      </table>
    </body></html>
    """

    grantee_payload_0 = {
        "x": {
            "tag": {
                "attribs": {
                    "data": {
                        "applicantlegalname": ["Test Grantee"],
                        "grantnumber.x": ["AP00001"],
                        "performancestate": ["TX"],
                        "grant_type": ["Youth"],
                        "perfperiod": ["2022-07-01 to 2026-06-30"],
                        "grant_status": ["Active"],
                        "quarterenddt": ["2024-06-30"],
                        "totalparticipantsservedtcp": [120],
                        "erq2ratetcp": [0.75],
                        "erq4ratetcp": [-1],
                        "meq2tcp": ["NA"],
                        "credratetcp": [0.8],
                        "msgratetcp": [0.9],
                    }
                }
            }
        }
    }
    grantee_payload_1 = {
        "x": {
            "tag": {
                "attribs": {
                    "data": {
                        "applicantlegalname": ["Hub Grantee"],
                        "grantnumber.x": ["AP00002"],
                        "performancestate": ["DC"],
                        "perfperiod": ["2022-07-01 to 2026-06-30"],
                        "grant_status": ["Active"],
                        "quarterenddt": ["2024-06-30"],
                        "totalreportableindividutcp": [-1],
                    }
                }
            }
        }
    }
    grantee_html = (
        "<html><body>"
        '<script type="application/json">'
        f"{json.dumps(grantee_payload_0)}"
        "</script>"
        '<script type="application/json">'
        f"{json.dumps(grantee_payload_1)}"
        "</script>"
        "</body></html>"
    )

    (raw_dir / "dol_eta_apprenticeship_fy2012.html").write_text(
        fy2012_html,
        encoding="utf-8",
    )
    (raw_dir / "dol_eta_apprenticeship_fy2020.html").write_text(
        fy2020_html,
        encoding="utf-8",
    )
    (raw_dir / "OA_Grantee_Report_7.11.25.html").write_text(
        grantee_html,
        encoding="utf-8",
    )

    eta_parsed = parse_dol_eta_html_tables(
        fy2020_html,
        fiscal_year=2020,
        source_file="fy2020.html",
    )
    scopes = {r["series_scope"] for r in eta_parsed["national_rows"]}
    assert scopes == {"national_total", "usmap_military", "federal_workload_rapids"}

    grantee_df = parse_oa_grantee_report_html(grantee_html)
    assert len(grantee_df) == 2
    assert pd.isna(grantee_df.iloc[0]["erq4_rate"])
    assert grantee_df.iloc[0]["erq4_rate_status"] == "suppressed_pii"
    assert grantee_df.iloc[1]["participant_count_status"] == "suppressed_pii"
    assert grantee_df.iloc[1]["erq2_rate_status"] == "not_applicable_capacity_only"

    res = build_clean_us_apprenticeship(raw_dir)
    assert isinstance(res, USApprenticeshipBuildResult)

    # Later FY 2020 release overrides FY 2012's 2011 figure cleanly.
    nat_2011 = res.national_timeseries[
        (res.national_timeseries["series_scope"] == "national_total")
        & (res.national_timeseries["fiscal_year"] == 2011)
        & (res.national_timeseries["metric_name"] == "active_apprentices")
    ].iloc[0]
    assert nat_2011["value"] == 358500.0
    assert nat_2011["source_release_fy"] == 2020

    # State definition flag distinguishes FY 2012 active_during_period vs 2020 stock.
    dc_2012 = res.state_panel[
        (res.state_panel["fiscal_year"] == 2012)
        & (res.state_panel["state_code"] == "DC")
    ].iloc[0]
    assert dc_2012["active_metric_definition"] == "active_during_period"
    assert dc_2012["completers_status"] == "missing"

    # Union vs Non-Joint boolean flag is accurate.
    pt = res.federal_breakdowns[res.federal_breakdowns["dimension"] == "program_type"]
    non_joint = pt[pt["category"] == "Employer Only (Non-Joint)"].iloc[0]
    joint = pt[pt["category"] == "Joint Labor-Management"].iloc[0]
    assert bool(non_joint["program_type_is_union_joint"]) is False
    assert bool(joint["program_type_is_union_joint"]) is True

    written = write_clean_us_apprenticeship(raw_dir=raw_dir, output_dir=out_dir)
    assert written["summary"].exists()
    summary = json.loads(written["summary"].read_text(encoding="utf-8"))
    assert summary["status_counts"]["suppressed_pii"] == 2
    assert summary["state_active_metric_definition_counts"] == {
        "active_during_period": 2,
        "active_end_of_period": 2,
    }
