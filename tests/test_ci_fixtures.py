"""Offline contract and schema tests for constructed CI fixtures."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from dsm_project.config import load_config
from dsm_project.data import (
    FORBIDDEN_LEAKAGE_COLUMNS,
    PRE_OUTCOME_FEATURE_COLUMNS,
    assign_grouped_train_test_split,
    load_project_dataset,
)

PROJECT_ROOT = Path(__file__).parents[1]


def test_build_ci_fixtures_is_deterministic(tmp_path: Path) -> None:
    """Running the fixture builder twice produces byte-identical CSVs."""
    dir_a = tmp_path / "run_a"
    dir_b = tmp_path / "run_b"
    script = PROJECT_ROOT / "scripts/build_ci_fixtures.py"
    for out_dir in (dir_a, dir_b):
        subprocess.run(
            [sys.executable, str(script), "--fixtures-dir", str(out_dir)],
            check=True,
        )

    for rel in (
        "bibb_dazubi_sample.csv",
        "us_unions_sample/lu_observations_sample.csv",
        "us_apprenticeship_sample/us_apprenticeship_state_panel_sample.csv",
    ):
        assert (dir_a / rel).read_text(encoding="utf-8") == (dir_b / rel).read_text(
            encoding="utf-8"
        )


def test_bibb_fixture_supports_grouped_cv_and_project_adapter(tmp_path: Path) -> None:
    """BIBB CI fixture loads via ProjectConfig and supports grouped splits."""
    bibb_path = PROJECT_ROOT / "data/fixtures/bibb_dazubi_sample.csv"
    df = pd.read_csv(bibb_path)

    assert len(df) == 80
    assert df["observation_id"].is_unique
    assert df["occupation_name"].nunique() == 10
    assert set(df["is_lq_method_e"].unique()) == {False, True}
    assert set(df["nrw_part_time_2024_caution"].unique()) == {False, True}
    assert not (set(PRE_OUTCOME_FEATURE_COLUMNS) & set(FORBIDDEN_LEAKAGE_COLUMNS))

    required = [
        *PRE_OUTCOME_FEATURE_COLUMNS,
        "early_termination_rate_lq_pct",
        "high_dissolution_risk",
    ]
    assert not df[required].isna().any().any()
    assert set(df["high_dissolution_risk"].unique()) == {0, 1}

    train_idx, test_idx = assign_grouped_train_test_split(
        df, group_column="occupation_name", test_fraction=0.25, random_state=438
    )
    train_groups = set(df.iloc[train_idx]["occupation_name"])
    test_groups = set(df.iloc[test_idx]["occupation_name"])
    assert len(train_groups & test_groups) == 0
    assert df.iloc[train_idx]["occupation_name"].nunique() >= 5

    cfg_path = tmp_path / "configs" / "ci_bibb.toml"
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text(
        f"""
[project]
name = "CI BIBB Fixture Test"
intended_user = "CI"

[dataset]
adapter = "csv"
name = "BIBB CI Fixture"
source = "constructed"
license = "CC BY-SA 4.0"
path = "{bibb_path.as_posix()}"
observation_unit = "state x occupation"
identifier = "observation_id"
feature_columns = {json.dumps(list(PRE_OUTCOME_FEATURE_COLUMNS))}

[tasks.regression]
name = "predict LQ"
target = "early_termination_rate_lq_pct"
metric = "root_mean_squared_error"

[tasks.classification]
name = "classify risk"
target = "high_dissolution_risk"
metric = "balanced_accuracy"

[split]
random_state = 438
test_fraction = 0.25
group_column = "occupation_name"
time_column = "reporting_year"
""".strip(),
        encoding="utf-8",
    )
    dataset = load_project_dataset(load_config(cfg_path))
    assert len(dataset.observations) == 80


def test_us_fixtures_yield_51_jurisdictions_and_exercise_exclusions() -> None:
    """U.S. fixtures yield 51 states+DC for 2014-2021 and contain edge-case rows."""
    lu_df = pd.read_csv(
        PROJECT_ROOT / "data/fixtures/us_unions_sample/lu_observations_sample.csv"
    )
    ap_rel = (
        "data/fixtures/us_apprenticeship_sample/"
        "us_apprenticeship_state_panel_sample.csv"
    )
    ap_df = pd.read_csv(PROJECT_ROOT / ap_rel)

    # Edge-case rows are present before filtering.
    assert (lu_df["fips_code"] == 0).any()
    assert (lu_df["value_raw"] == "-").any()
    assert (ap_df["fiscal_year"].isin([2012, 2013])).any()
    assert (ap_df["active_metric_definition"] == "active_during_period").any()
    assert ap_df["is_total_row"].any()

    lu_clean = lu_df[
        (lu_df["fips_code"] != 0)
        & (lu_df["period"] == "A01")
        & (lu_df["year"].between(2014, 2021))
        & (lu_df["tdata_code"] == 1)
        & (lu_df["earn_code"] == 0)
        & (~lu_df["is_missing_value"])
    ]
    lu_mem = lu_clean[lu_clean["unin_code"] == 1].groupby("fips_text")["value"].mean()
    lu_rep = lu_clean[lu_clean["unin_code"] == 2].groupby("fips_text")["value"].mean()

    ap_clean = ap_df[
        (ap_df["fiscal_year"].between(2014, 2021))
        & (~ap_df["is_total_row"])
        & (ap_df["jurisdiction_kind"] == "state_or_dc")
    ].copy()
    assert (ap_clean["active_metric_definition"] == "active_end_of_period").all()
    ap_agg = ap_clean.groupby(["state_code", "state_name"], as_index=False)[
        "completer_to_active_pct"
    ].mean()

    merged = ap_agg.merge(
        pd.concat([lu_mem.rename("mem"), lu_rep.rename("rep")], axis=1),
        left_on="state_name",
        right_index=True,
        how="inner",
    )
    assert len(merged) == 51
    vals = merged[["completer_to_active_pct", "mem", "rep"]].to_numpy()
    assert np.isfinite(vals).all()
