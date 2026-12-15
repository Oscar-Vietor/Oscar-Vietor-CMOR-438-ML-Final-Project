"""Shared U.S. BLS + DOL state-level feature-matrix builder (FY 2014-2021).

Combines U.S. Bureau of Labor Statistics Current Population Survey union
affiliation series (``us_unions``) with U.S. Department of Labor Registered
Apprenticeship state annual panels (``us_apprenticeship``) strictly within the
U.S. institutional boundary, enforcing unit, hierarchy, and metric-break guards.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

US_STATE_PANEL_FEATURE_COLUMNS: tuple[str, ...] = (
    "union_member_pct",
    "union_represented_pct",
    "union_member_trend_pp",
    "completer_to_active_pct",
    "new_to_active_pct",
    "log_apprentices_per_program",
)

DEFAULT_LOCAL_US_LU_PATH = Path("data/finalized/us_unions/lu_observations_clean.csv")
DEFAULT_LOCAL_US_AP_PATH = Path(
    "data/finalized/us_apprenticeship/us_apprenticeship_state_panel.csv"
)
DEFAULT_FIXTURE_US_LU_PATH = Path(
    "data/fixtures/us_unions_sample/lu_observations_sample.csv"
)
DEFAULT_FIXTURE_US_AP_PATH = Path(
    "data/fixtures/us_apprenticeship_sample/us_apprenticeship_state_panel_sample.csv"
)


def _is_us_fixture_path(path: Path) -> bool:
    """Return ``True`` when ``path`` points inside ``data/fixtures/``."""
    parts = [part.lower() for part in path.resolve().parts]
    return any(
        parts[idx] == "data" and parts[idx + 1] == "fixtures"
        for idx in range(len(parts) - 1)
    )


def build_us_state_panel(
    lu_df: pd.DataFrame,
    ap_df: pd.DataFrame,
    *,
    start_year: int = 2014,
    end_year: int = 2021,
    require_end_of_period_metric: bool = True,
) -> pd.DataFrame:
    """Build the aligned U.S. state feature matrix from BLS ``lu`` and DOL panels.

    Parameters
    ----------
    lu_df
        Cleaned BLS CPS union affiliation observations (``lu_observations_clean``).
    ap_df
        Cleaned U.S. DOL Registered Apprenticeship state panel.
    start_year
        Inclusive start year/fiscal year (defaults to ``2014`` to exclude the
        ``FY 2012-2013`` ``active_during_period`` metric break).
    end_year
        Inclusive end year/fiscal year (defaults to ``2021``).
    require_end_of_period_metric
        When ``True``, raise ``ValueError`` if any retained DOL row has
        ``active_metric_definition != "active_end_of_period"``.

    Returns
    -------
    pandas.DataFrame
        State-level dataframe sorted by ``state_code`` with columns
        ``state_code``, ``state_name``, ``n_years``, and
        :data:`US_STATE_PANEL_FEATURE_COLUMNS`.
    """
    if start_year > end_year:
        raise ValueError("start_year must be <= end_year")

    lu_state = lu_df[
        (lu_df["fips_code"] != 0)
        & (lu_df["period"] == "A01")
        & (lu_df["year"].between(start_year, end_year))
        & (lu_df["tdata_code"] == 1)
        & (lu_df["earn_code"] == 0)
        & (~lu_df["is_missing_value"])
    ].copy()
    if lu_state.empty:
        raise ValueError("No eligible BLS state observations remained after filtering")

    lu_mem = (
        lu_state[lu_state["unin_code"] == 1]
        .groupby("fips_text")["value"]
        .mean()
        .rename("union_member_pct")
    )
    lu_rep = (
        lu_state[lu_state["unin_code"] == 2]
        .groupby("fips_text")["value"]
        .mean()
        .rename("union_represented_pct")
    )
    base_yr = (
        start_year
        if (lu_state["year"] == start_year).any()
        else int(lu_state["year"].min())
    )
    lu_base = lu_state[
        (lu_state["unin_code"] == 1) & (lu_state["year"] == base_yr)
    ].set_index("fips_text")["value"]
    lu_end = lu_state[
        (lu_state["unin_code"] == 1) & (lu_state["year"] == end_year)
    ].set_index("fips_text")["value"]
    lu_trend = (lu_end - lu_base).rename("union_member_trend_pp")
    lu_features = pd.concat([lu_mem, lu_rep, lu_trend], axis=1)

    ap_sub = ap_df[
        (ap_df["fiscal_year"].between(start_year, end_year))
        & (~ap_df["is_total_row"])
        & (ap_df["jurisdiction_kind"] == "state_or_dc")
    ].copy()
    if ap_sub.empty:
        raise ValueError("No eligible DOL state rows remained after filtering")
    if (
        require_end_of_period_metric
        and not (ap_sub["active_metric_definition"] == "active_end_of_period").all()
    ):
        raise ValueError(
            "DOL rows include non-'active_end_of_period' metric definitions; "
            "restrict to FY 2014-2021 or set require_end_of_period_metric=False"
        )

    ap_sub["new_to_active_pct"] = (
        100.0 * ap_sub["new_apprentices"] / ap_sub["active_apprentices"]
    )
    ap_sub["apprentices_per_program"] = (
        ap_sub["active_apprentices"] / ap_sub["active_programs"]
    )

    ap_agg = (
        ap_sub.groupby(["state_code", "state_name"])
        .agg(
            completer_to_active_pct=("completer_to_active_pct", "mean"),
            new_to_active_pct=("new_to_active_pct", "mean"),
            log_apprentices_per_program=(
                "apprentices_per_program",
                lambda s: float(np.log1p(s.mean())),
            ),
            n_years=("fiscal_year", "count"),
        )
        .reset_index()
    )

    state_df = (
        ap_agg.merge(lu_features, left_on="state_name", right_index=True, how="inner")
        .sort_values("state_code")
        .reset_index(drop=True)
    )
    feature_cols = list(US_STATE_PANEL_FEATURE_COLUMNS)
    if state_df.empty:
        raise ValueError("Aligned U.S. state panel is empty after merging BLS and DOL")
    if state_df[feature_cols].isna().any().any():
        raise ValueError("Aligned U.S. state panel contains missing feature values")
    if not np.isfinite(state_df[feature_cols].to_numpy(dtype=float)).all():
        raise ValueError("Aligned U.S. state panel contains non-finite feature values")
    return state_df


def load_us_state_panel(
    *,
    lu_path: str | Path | None = None,
    ap_path: str | Path | None = None,
    start_year: int = 2014,
    end_year: int = 2021,
    require_end_of_period_metric: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load finalized U.S. BLS + DOL tables (with CI fixture fallback) and build panel.

    Parameters
    ----------
    lu_path
        Optional explicit path to ``lu_observations_clean.csv``.
    ap_path
        Optional explicit path to ``us_apprenticeship_state_panel.csv``.
    start_year
        Inclusive start year/fiscal year (defaults to ``2014``).
    end_year
        Inclusive end year/fiscal year (defaults to ``2021``).
    require_end_of_period_metric
        Whether to enforce ``active_metric_definition == "active_end_of_period"``.

    Returns
    -------
    tuple[pandas.DataFrame, dict[str, Any]]
        Aligned state-level feature matrix and source-provenance dictionary.
    """
    resolved_lu = (
        Path(lu_path)
        if lu_path is not None
        else (
            DEFAULT_LOCAL_US_LU_PATH
            if DEFAULT_LOCAL_US_LU_PATH.exists()
            else DEFAULT_FIXTURE_US_LU_PATH
        )
    )
    resolved_ap = (
        Path(ap_path)
        if ap_path is not None
        else (
            DEFAULT_LOCAL_US_AP_PATH
            if DEFAULT_LOCAL_US_AP_PATH.exists()
            else DEFAULT_FIXTURE_US_AP_PATH
        )
    )
    if not resolved_lu.is_file() or not resolved_ap.is_file():
        raise FileNotFoundError(
            f"U.S. tables or CI fixtures must exist: LU={resolved_lu}, AP={resolved_ap}"
        )

    lu_raw = pd.read_csv(resolved_lu, low_memory=False)
    ap_raw = pd.read_csv(resolved_ap)
    state_df = build_us_state_panel(
        lu_raw,
        ap_raw,
        start_year=start_year,
        end_year=end_year,
        require_end_of_period_metric=require_end_of_period_metric,
    )
    provenance: dict[str, Any] = {
        "lu_path": resolved_lu.as_posix(),
        "ap_path": resolved_ap.as_posix(),
        "is_offline_fixture": (
            _is_us_fixture_path(resolved_lu) or _is_us_fixture_path(resolved_ap)
        ),
        "lu_raw_rows": int(len(lu_raw)),
        "ap_raw_rows": int(len(ap_raw)),
        "n_jurisdictions": int(len(state_df)),
        "start_year": int(start_year),
        "end_year": int(end_year),
    }
    return state_df, provenance
