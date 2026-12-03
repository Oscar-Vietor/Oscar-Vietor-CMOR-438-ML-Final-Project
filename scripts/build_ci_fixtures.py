"""Build compact, purely constructed structural CI fixtures under ``data/fixtures/``.

This script generates deterministic, synthetic CSV fixtures mirroring the exact
schemas of ``bibb_dazubi_modeling_table.csv``, ``lu_observations_clean.csv``,
and ``us_apprenticeship_state_panel.csv`` so offline tests and Notebooks 01–04
can execute cleanly in CI without git-ignored ``data/local/`` or
``data/finalized/`` files.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from dsm_project.data.bibb_modeling import (
    assign_grouped_train_test_split,
    compute_train_only_binary_risk,
    make_bibb_observation_id,
)

DEFAULT_SEED = 438

# 50 U.S. states + District of Columbia with canonical USPS code, name, and FIPS.
US_JURISDICTIONS: tuple[tuple[str, str, int], ...] = (
    ("AL", "Alabama", 1),
    ("AK", "Alaska", 2),
    ("AZ", "Arizona", 4),
    ("AR", "Arkansas", 5),
    ("CA", "California", 6),
    ("CO", "Colorado", 8),
    ("CT", "Connecticut", 9),
    ("DE", "Delaware", 10),
    ("DC", "District of Columbia", 11),
    ("FL", "Florida", 12),
    ("GA", "Georgia", 13),
    ("HI", "Hawaii", 15),
    ("ID", "Idaho", 16),
    ("IL", "Illinois", 17),
    ("IN", "Indiana", 18),
    ("IA", "Iowa", 19),
    ("KS", "Kansas", 20),
    ("KY", "Kentucky", 21),
    ("LA", "Louisiana", 22),
    ("ME", "Maine", 23),
    ("MD", "Maryland", 24),
    ("MA", "Massachusetts", 25),
    ("MI", "Michigan", 26),
    ("MN", "Minnesota", 27),
    ("MS", "Mississippi", 28),
    ("MO", "Missouri", 29),
    ("MT", "Montana", 30),
    ("NE", "Nebraska", 31),
    ("NV", "Nevada", 32),
    ("NH", "New Hampshire", 33),
    ("NJ", "New Jersey", 34),
    ("NM", "New Mexico", 35),
    ("NY", "New York", 36),
    ("NC", "North Carolina", 37),
    ("ND", "North Dakota", 38),
    ("OH", "Ohio", 39),
    ("OK", "Oklahoma", 40),
    ("OR", "Oregon", 41),
    ("PA", "Pennsylvania", 42),
    ("RI", "Rhode Island", 44),
    ("SC", "South Carolina", 45),
    ("SD", "South Dakota", 46),
    ("TN", "Tennessee", 47),
    ("TX", "Texas", 48),
    ("UT", "Utah", 49),
    ("VT", "Vermont", 50),
    ("VA", "Virginia", 51),
    ("WA", "Washington", 53),
    ("WV", "West Virginia", 54),
    ("WI", "Wisconsin", 55),
    ("WY", "Wyoming", 56),
)

GERMAN_STATES: tuple[str, ...] = (
    "Baden-Württemberg",
    "Bayern",
    "Berlin",
    "Hessen",
    "Niedersachsen",
    "Nordrhein-Westfalen",
    "Sachsen",
    "Schleswig-Holstein",
)


def build_bibb_sample_df(seed: int = DEFAULT_SEED) -> pd.DataFrame:
    """Construct an 80-row synthetic BIBB DAZUBI modeling fixture.

    Parameters
    ----------
    seed
        Deterministic NumPy random seed.

    Returns
    -------
    pandas.DataFrame
        Synthetic modeling table with 10 occupations across 8 federal states.
    """
    rng = np.random.default_rng(seed)
    rows: list[dict[str, object]] = []

    # 10 synthetic occupations spanning 4 schooling-tier archetypes.
    for occ_idx in range(1, 11):
        occ_name = f"occ_{occ_idx:02d}"
        tier = (occ_idx - 1) % 4
        if tier == 0:
            base_schools = np.array([8.0, 40.0, 34.0, 12.0])
            base_fem, base_for = 22.0, 28.0
        elif tier == 1:
            base_schools = np.array([1.5, 11.0, 48.0, 37.5])
            base_fem, base_for = 66.0, 11.0
        elif tier == 2:
            base_schools = np.array([1.5, 22.0, 53.0, 21.5])
            base_fem, base_for = 14.0, 11.0
        else:
            base_schools = np.array([0.5, 3.5, 28.0, 66.0])
            base_fem, base_for = 48.0, 5.0

        for state_idx, bundesland in enumerate(GERMAN_STATES):
            schools = np.clip(base_schools + rng.normal(0.0, 2.0, size=4), 0.2, 85.0)
            schools = schools / schools.sum() * float(rng.uniform(96.0, 100.0))
            female_pct = float(np.clip(base_fem + rng.normal(0.0, 4.0), 2.0, 95.0))
            foreign_pct = float(np.clip(base_for + rng.normal(0.0, 3.0), 1.0, 60.0))

            # Linear-plus-noise dissolution rate correlated with lower-sec/foreign.
            lq_rate = float(
                np.clip(
                    12.0
                    + 0.35 * schools[0]
                    + 0.32 * schools[1]
                    + 0.20 * foreign_pct
                    - 0.12 * schools[3]
                    + rng.normal(0.0, 4.5),
                    3.0,
                    65.0,
                )
            )
            is_method_e = bool(occ_idx in (2, 7) and state_idx == 0)
            is_nrw_caution = bool(
                bundesland == "Nordrhein-Westfalen" and occ_idx in (3, 8)
            )
            kldb = 10000 + occ_idx * 100

            rows.append(
                {
                    "observation_id": make_bibb_observation_id(
                        2025, bundesland, occ_name, kldb
                    ),
                    "reporting_year": 2025,
                    "bundesland": bundesland,
                    "occupation_name": occ_name,
                    "kldb2010_5_code": float(kldb),
                    "pdl_sector": ["IH", "Hw", "FB", "ÖD"][tier],
                    "is_mint": bool(tier == 2),
                    "lq_method_flag": np.nan,
                    "is_lq_method_e": is_method_e,
                    "nrw_part_time_2024_caution": is_nrw_caution,
                    "split_role": "train",
                    "new_contracts_female_pct": round(female_pct, 4),
                    "new_contracts_foreign_pct": round(foreign_pct, 4),
                    "new_contracts_no_lower_sec_pct": round(float(schools[0]), 4),
                    "new_contracts_lower_sec_pct": round(float(schools[1]), 4),
                    "new_contracts_intermediate_sec_pct": round(float(schools[2]), 4),
                    "new_contracts_upper_sec_pct": round(float(schools[3]), 4),
                    "early_termination_rate_lq_pct": round(lq_rate, 4),
                    "high_dissolution_risk": 0,
                    "high_dissolution_risk_30pct": int(lq_rate >= 30.0),
                }
            )

    df = pd.DataFrame(rows)
    train_idx, test_idx = assign_grouped_train_test_split(
        df, group_column="occupation_name", test_fraction=0.25, random_state=seed
    )
    df.loc[test_idx, "split_role"] = "test"
    risk_labels, _ = compute_train_only_binary_risk(
        df["early_termination_rate_lq_pct"], train_idx, quantile=0.75
    )
    df["high_dissolution_risk"] = risk_labels.astype(int)
    return df


def build_us_unions_sample_df(seed: int = DEFAULT_SEED) -> pd.DataFrame:
    """Construct a synthetic BLS ``lu`` state-rate fixture for 2014–2021.

    Includes national total rows (``fips_code == 0``) and suppressed rows
    (``value_raw == "-"``, ``footnote_codes == "7"``) to exercise filtering.
    """
    rng = np.random.default_rng(seed)
    rows: list[dict[str, object]] = []
    years = list(range(2014, 2022))

    for state_idx, (state_code, state_name, fips) in enumerate(US_JURISDICTIONS):
        raw_base = 5.0 + (state_idx % 15) * 1.1 + rng.normal(0.0, 1.0)
        base_mem = float(np.clip(raw_base, 2.5, 23.0))
        slope = float(rng.normal(-0.08, 0.22))
        for year in years:
            mem_raw = np.clip(base_mem + slope * (year - 2014), 2.0, 24.5)
            mem_val = round(float(mem_raw), 1)
            rep_raw = np.clip(mem_val + rng.uniform(0.8, 2.0), 2.5, 26.0)
            rep_val = round(float(rep_raw), 1)
            for unin_code, unin_text, val in (
                (1, "Members of unions", mem_val),
                (2, "Represented by unions", rep_val),
            ):
                rows.append(
                    {
                        "series_id": f"LUU0204899{fips:02d}{unin_code}",
                        "year": year,
                        "period": "A01",
                        "value": val,
                        "value_raw": f"{val:.1f}",
                        "is_missing_value": False,
                        "value_status": "observed",
                        "footnote_codes": "",
                        "unin_code": unin_code,
                        "unin_text": unin_text,
                        "earn_code": 0,
                        "earn_text": "Person counts (number in thousands)",
                        "fips_code": fips,
                        "fips_text": state_name,
                        "tdata_code": 1,
                        "tdata_text": "Percents/rates/ratios",
                        "state_code_ref": state_code,
                    }
                )

    # Explicit edge-case rows: national total (fips_code=0) and suppressed row ("-").
    for year in (2014, 2021):
        rows.append(
            {
                "series_id": "LUU0204899001",
                "year": year,
                "period": "A01",
                "value": 10.8,
                "value_raw": "10.8",
                "is_missing_value": False,
                "value_status": "observed",
                "footnote_codes": "",
                "unin_code": 1,
                "unin_text": "Members of unions",
                "earn_code": 0,
                "earn_text": "Person counts (number in thousands)",
                "fips_code": 0,
                "fips_text": "U.S. Total",
                "tdata_code": 1,
                "tdata_text": "Percents/rates/ratios",
                "state_code_ref": "US",
            }
        )
    rows.append(
        {
            "series_id": "LUU0204899011_SUPP",
            "year": 2018,
            "period": "A01",
            "value": np.nan,
            "value_raw": "-",
            "is_missing_value": True,
            "value_status": "suppressed_or_missing",
            "footnote_codes": "7",
            "unin_code": 1,
            "unin_text": "Members of unions",
            "earn_code": 0,
            "earn_text": "Person counts (number in thousands)",
            "fips_code": 1,
            "fips_text": "Alabama",
            "tdata_code": 1,
            "tdata_text": "Percents/rates/ratios",
            "state_code_ref": "AL",
        }
    )
    return pd.DataFrame(rows)


def build_us_apprenticeship_sample_df(seed: int = DEFAULT_SEED) -> pd.DataFrame:
    """Construct a synthetic DOL Apprenticeship state-panel fixture.

    Covers all 51 jurisdictions for FY 2014–2021 (``active_end_of_period``),
    plus explicit FY 2012–2013 ``active_during_period`` and ``is_total_row``
    edge-case rows.
    """
    rng = np.random.default_rng(seed + 1)
    rows: list[dict[str, object]] = []
    years = [2012, 2013, *range(2014, 2022)]

    for state_idx, (state_code, state_name, _) in enumerate(US_JURISDICTIONS):
        base_active = float(1500 + (state_idx % 12) * 850)
        base_programs = float(60 + (state_idx % 10) * 35)
        for year in years:
            metric_def = (
                "active_during_period"
                if year in (2012, 2013)
                else "active_end_of_period"
            )
            scale_mult = 1.35 if year in (2012, 2013) else 1.0
            active = round(base_active * scale_mult * float(rng.uniform(0.92, 1.08)))
            programs = round(base_programs * float(rng.uniform(0.95, 1.05)))
            new_app = round(active * float(rng.uniform(0.25, 0.55)))
            completers = round(active * float(rng.uniform(0.08, 0.20)))
            comp_pct = round(100.0 * completers / active, 4)

            rows.append(
                {
                    "fiscal_year": year,
                    "raw_state": state_name,
                    "state_code": state_code,
                    "state_name": state_name,
                    "jurisdiction_kind": "state_or_dc",
                    "is_total_row": False,
                    "active_metric_definition": metric_def,
                    "active_apprentices": float(active),
                    "active_programs": float(programs),
                    "new_apprentices": float(new_app),
                    "completers": float(completers),
                    "completer_to_active_pct": comp_pct,
                }
            )

    # Explicit national aggregate total row to exercise ~is_total_row filter.
    rows.append(
        {
            "fiscal_year": 2021,
            "raw_state": "Grand Total",
            "state_code": "US",
            "state_name": "Grand Total",
            "jurisdiction_kind": "aggregate_total",
            "is_total_row": True,
            "active_metric_definition": "active_end_of_period",
            "active_apprentices": 593000.0,
            "active_programs": 27000.0,
            "new_apprentices": 241000.0,
            "completers": 89000.0,
            "completer_to_active_pct": 15.0084,
        }
    )
    return pd.DataFrame(rows)


def write_all_ci_fixtures(
    fixtures_dir: Path = Path("data/fixtures"),
    *,
    seed: int = DEFAULT_SEED,
) -> dict[str, Path]:
    """Generate and write all constructed CI fixture CSVs."""
    bibb_path = fixtures_dir / "bibb_dazubi_sample.csv"
    lu_path = fixtures_dir / "us_unions_sample" / "lu_observations_sample.csv"
    ap_path = (
        fixtures_dir
        / "us_apprenticeship_sample"
        / "us_apprenticeship_state_panel_sample.csv"
    )

    bibb_path.parent.mkdir(parents=True, exist_ok=True)
    lu_path.parent.mkdir(parents=True, exist_ok=True)
    ap_path.parent.mkdir(parents=True, exist_ok=True)

    build_bibb_sample_df(seed=seed).to_csv(bibb_path, index=False)
    build_us_unions_sample_df(seed=seed).to_csv(lu_path, index=False)
    build_us_apprenticeship_sample_df(seed=seed).to_csv(ap_path, index=False)

    return {
        "bibb": bibb_path,
        "us_unions": lu_path,
        "us_apprenticeship": ap_path,
    }


def main() -> None:
    """CLI entrypoint to generate constructed CI fixtures."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures-dir", type=Path, default=Path("data/fixtures"))
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()
    written = write_all_ci_fixtures(fixtures_dir=args.fixtures_dir, seed=args.seed)
    for key, path in written.items():
        print(f"wrote {key}: {path}")


if __name__ == "__main__":
    main()
