"""Unit tests for the shared U.S. BLS + DOL state-panel builder."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from dsm_project.data import (
    US_STATE_PANEL_FEATURE_COLUMNS,
    build_us_state_panel,
    load_us_state_panel,
)
from dsm_project.data.us_state_panel import (
    DEFAULT_FIXTURE_US_AP_PATH,
    DEFAULT_FIXTURE_US_LU_PATH,
)


def test_load_us_state_panel_from_committed_fixtures() -> None:
    state_df, provenance = load_us_state_panel(
        lu_path=DEFAULT_FIXTURE_US_LU_PATH,
        ap_path=DEFAULT_FIXTURE_US_AP_PATH,
    )
    assert len(state_df) == 51
    assert (state_df["n_years"] == 8).all()
    assert provenance["is_offline_fixture"] is True
    assert provenance["n_jurisdictions"] == 51

    features = list(US_STATE_PANEL_FEATURE_COLUMNS)
    assert set(features).issubset(state_df.columns)
    assert not state_df[features].isna().any().any()
    assert np.isfinite(state_df[features].to_numpy(dtype=float)).all()
    assert list(state_df["state_code"]) == sorted(state_df["state_code"].tolist())


def test_build_us_state_panel_enforces_metric_break_and_unit_filters() -> None:
    lu_raw = pd.read_csv(DEFAULT_FIXTURE_US_LU_PATH, low_memory=False)
    ap_raw = pd.read_csv(DEFAULT_FIXTURE_US_AP_PATH)

    # Inject an active_during_period FY 2012-2013 style row into the 2014-2021 window.
    bad_ap = ap_raw.copy()
    eligible_idx = bad_ap.index[
        bad_ap["fiscal_year"].between(2014, 2021)
        & (~bad_ap["is_total_row"])
        & (bad_ap["jurisdiction_kind"] == "state_or_dc")
    ][0]
    bad_ap.loc[eligible_idx, "active_metric_definition"] = "active_during_period"
    with pytest.raises(ValueError, match="active_end_of_period"):
        build_us_state_panel(lu_raw, bad_ap, require_end_of_period_metric=True)

    # Disabling the guard allows sensitivity analysis across mixed metric definitions.
    sens_df = build_us_state_panel(
        lu_raw,
        bad_ap,
        start_year=2011,
        end_year=2021,
        require_end_of_period_metric=False,
    )
    assert len(sens_df) == 51

    # Add a national total row and an earnings row (earn_code=1); neither should
    # alter the 51-state feature matrix.
    extra_lu = lu_raw.iloc[[0, 1]].copy()
    extra_lu.iloc[0, extra_lu.columns.get_loc("fips_code")] = 0
    extra_lu.iloc[0, extra_lu.columns.get_loc("value")] = 9999.0
    extra_lu.iloc[1, extra_lu.columns.get_loc("earn_code")] = 1
    extra_lu.iloc[1, extra_lu.columns.get_loc("value")] = 1500.0

    extra_ap = ap_raw.iloc[[0, 1]].copy()
    extra_ap.iloc[0, extra_ap.columns.get_loc("is_total_row")] = True
    extra_ap.iloc[1, extra_ap.columns.get_loc("jurisdiction_kind")] = "territory"
    extra_ap.iloc[1, extra_ap.columns.get_loc("state_code")] = "PR"

    baseline = build_us_state_panel(lu_raw, ap_raw)
    filtered = build_us_state_panel(
        pd.concat([lu_raw, extra_lu], ignore_index=True),
        pd.concat([ap_raw, extra_ap], ignore_index=True),
    )
    pd.testing.assert_frame_equal(baseline, filtered)


def test_build_us_state_panel_rejects_invalid_year_range_and_missing_paths(
    tmp_path,
) -> None:
    lu_raw = pd.read_csv(DEFAULT_FIXTURE_US_LU_PATH, low_memory=False)
    ap_raw = pd.read_csv(DEFAULT_FIXTURE_US_AP_PATH)
    with pytest.raises(ValueError, match="start_year"):
        build_us_state_panel(lu_raw, ap_raw, start_year=2022, end_year=2020)
    with pytest.raises(FileNotFoundError):
        load_us_state_panel(lu_path=tmp_path / "missing.csv")
