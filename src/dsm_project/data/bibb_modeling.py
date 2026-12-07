"""Non-leaking BIBB DAZUBI modeling-table builder for supervised & unsupervised ML."""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from dsm_project.data.bibb_dazubi import clean_text
from dsm_project.data.destatis_21211 import compute_sha256

DEFAULT_BIBB_STATES_PATH = Path(
    "data/finalized/de_bibb_dazubi/bibb_dazubi_indicators_states_2025_clean.csv"
)
DEFAULT_MODELING_OUTPUT_PATH = Path("data/local/bibb_dazubi_modeling_table.csv")
DEFAULT_MODELING_SUMMARY_PATH = Path("data/local/bibb_dazubi_modeling_summary.json")

PRE_OUTCOME_FEATURE_COLUMNS: tuple[str, ...] = (
    "new_contracts_female_pct",
    "new_contracts_foreign_pct",
    "new_contracts_no_lower_sec_pct",
    "new_contracts_lower_sec_pct",
    "new_contracts_intermediate_sec_pct",
    "new_contracts_upper_sec_pct",
)

FORBIDDEN_LEAKAGE_COLUMNS: tuple[str, ...] = (
    "early_terminations_total",
    "final_exams_participations_total",
    "final_exams_candidates_total",
    "final_exams_passed_total",
    "final_exams_repeat_count",
    "final_exams_repeat_share_pct",
    "success_rate_eq1_pct",
    "success_rate_eq2_pct",
    "apprentices_stock_dec31_total",
    "apprentices_stock_female_pct",
    "apprentices_stock_foreign_pct",
    "rank",
)


@dataclass(frozen=True)
class BIBBModelingBuildResult:
    """Validated BIBB DAZUBI modeling DataFrame and leakage-audit metadata.

    Attributes
    ----------
    modeling_table
        Filtered state-by-occupation DataFrame with unique ``observation_id``
        keys, pre-outcome percentage predictors, continuous
        ``early_termination_rate_lq_pct`` targets, and train-only risk labels.
    summary
        Audit dictionary tracking excluded total/suppressed row counts,
        grouped split counts, zero group overlap, and train-only thresholds.
    """

    modeling_table: pd.DataFrame
    summary: dict[str, object]


def make_bibb_observation_id(
    reporting_year: object,
    bundesland: object,
    occupation_name: object,
    kldb_code: object | None = None,
) -> str:
    """Build a deterministic, unique ASCII observation identifier.

    Parameters
    ----------
    reporting_year
        BIBB census reference year (for example ``2025``).
    bundesland
        German federal state label (normalized to an ASCII slug).
    occupation_name
        Canonical BIBB training occupation label used in the SHA-1 hash key.
    kldb_code
        Optional 5-digit KldB 2010 occupation code; falls back to
        ``"unmapped"`` when absent or non-5-digit.

    Returns
    -------
    str
        Deterministic ASCII identifier prefixed with ``"bibb_<year>_"``.
    """
    year_str = clean_text("" if reporting_year is None else str(reporting_year))
    state_raw = clean_text("" if bundesland is None else str(bundesland))
    occ_raw = clean_text("" if occupation_name is None else str(occupation_name))
    kldb_missing = kldb_code is None or bool(pd.isna(kldb_code))
    kldb_raw = clean_text("" if kldb_missing else str(kldb_code))

    ascii_state = (
        unicodedata.normalize("NFKD", state_raw)
        .encode("ascii", "ignore")
        .decode("ascii")
    )
    cleaned_state = re.sub(r"[^A-Za-z0-9]+", "_", ascii_state).strip("_").lower()
    state_slug = cleaned_state or "state"
    kldb_slug = kldb_raw if re.fullmatch(r"\d{5}", kldb_raw) else "unmapped"
    digest = hashlib.sha1(f"{year_str}|{state_raw}|{occ_raw}".encode()).hexdigest()[:10]
    return f"bibb_{year_str}_{state_slug}_{kldb_slug}_{digest}"


def assign_grouped_train_test_split(
    frame: pd.DataFrame,
    *,
    group_column: str = "occupation_name",
    test_fraction: float = 0.25,
    random_state: int = 438,
) -> tuple[np.ndarray, np.ndarray]:
    """Return disjoint grouped train and test positional row indices.

    Parameters
    ----------
    frame
        Input observation DataFrame containing ``group_column``.
    group_column
        Column defining indivisible group boundaries across train and test.
    test_fraction
        Fraction of groups assigned to the holdout partition, strictly in
        ``(0, 1)``.
    random_state
        Seed passed to :func:`numpy.random.default_rng` for deterministic
        group shuffling.

    Returns
    -------
    tuple[numpy.ndarray, numpy.ndarray]
        Positional integer index arrays ``(train_idx, test_idx)`` with zero
        overlapping groups.

    Raises
    ------
    ValueError
        If ``group_column`` is missing, contains null values, has fewer than
        two distinct groups, or ``test_fraction`` lies outside ``(0, 1)``.
    """
    if group_column not in frame:
        raise ValueError(f"Missing group column: {group_column}")
    if frame[group_column].isna().any():
        raise ValueError(f"Group column {group_column!r} contains missing values")
    if frame[group_column].nunique() < 2:
        raise ValueError(
            f"Group column {group_column!r} requires at least two distinct groups"
        )
    if not 0.0 < float(test_fraction) < 1.0:
        raise ValueError("test_fraction must lie strictly between zero and one")

    groups = frame[group_column].to_numpy()
    unique_groups = np.unique(groups)
    n_groups = len(unique_groups)
    n_test = max(1, min(n_groups - 1, int(np.ceil(float(test_fraction) * n_groups))))

    rng = np.random.default_rng(int(random_state))
    shuffled_groups = rng.permutation(unique_groups)
    test_groups = shuffled_groups[:n_test]

    is_test = np.isin(groups, test_groups)
    train_idx = np.flatnonzero(~is_test)
    test_idx = np.flatnonzero(is_test)
    return np.asarray(train_idx, dtype=int), np.asarray(test_idx, dtype=int)


def compute_train_only_binary_risk(
    target_values: pd.Series,
    train_indices: np.ndarray,
    *,
    quantile: float = 0.75,
) -> tuple[pd.Series, float]:
    """Compute a binary risk label from a quantile fit strictly on training rows.

    Parameters
    ----------
    target_values
        Continuous rate series (for example ``early_termination_rate_lq_pct``
        in percent) aligned row-for-row with the candidate modeling frame.
    train_indices
        Positional indices identifying the training rows used to estimate the
        quantile cutoff without inspecting holdout targets.
    quantile
        Quantile in ``(0, 1)`` separating the elevated-risk tier (default
        ``0.75`` for the top quartile).

    Returns
    -------
    tuple[pandas.Series, float]
        Integer series ``(0/1)`` across all rows alongside the scalar cutoff
        learned solely from ``train_indices``.

    Raises
    ------
    ValueError
        If ``quantile`` lies outside ``(0, 1)``, or if training or full-series
        target values are empty or non-finite.
    """
    if not 0.0 < float(quantile) < 1.0:
        raise ValueError("quantile must lie strictly between zero and one")
    train_series = pd.to_numeric(target_values.iloc[train_indices], errors="raise")
    if train_series.empty or not np.isfinite(train_series).all():
        raise ValueError("Training target values must be nonempty and finite")
    threshold = float(np.quantile(train_series.to_numpy(dtype=float), float(quantile)))
    all_values = pd.to_numeric(target_values, errors="raise")
    if not np.isfinite(all_values).all():
        raise ValueError("All target values must be finite before risk thresholding")
    labels = (all_values >= threshold).astype(int)
    return labels, threshold


def _count_dropped_statuses(
    dropped_df: pd.DataFrame,
    required_cols: tuple[str, ...],
) -> dict[str, int]:
    """Summarize upstream *_status reasons on leaf rows dropped for missingness."""
    status_counts: dict[str, int] = {}
    if dropped_df.empty:
        return status_counts
    for col in required_cols:
        status_col = f"{col}_status"
        if status_col not in dropped_df:
            continue
        missing_mask = dropped_df[col].isna()
        for val, cnt in dropped_df.loc[missing_mask, status_col].value_counts().items():
            key = str(val)
            status_counts[key] = status_counts.get(key, 0) + int(cnt)
    return dict(sorted(status_counts.items()))


def build_bibb_modeling_table(
    states_df: pd.DataFrame,
    *,
    feature_columns: tuple[str, ...] = PRE_OUTCOME_FEATURE_COLUMNS,
    target_column: str = "early_termination_rate_lq_pct",
    group_column: str = "occupation_name",
    test_fraction: float = 0.25,
    random_state: int = 438,
    risk_quantile: float = 0.75,
    sensitivity_cutoff_pct: float = 30.0,
    exclude_lq_method_e: bool = False,
) -> BIBBModelingBuildResult:
    """Build a filtered, zero-leakage modeling DataFrame from BIBB state rows.

    Parameters
    ----------
    states_df
        Cleaned state-by-occupation DataFrame produced by
        ``dsm_project.data.bibb_dazubi``.
    feature_columns
        Pre-outcome numerical predictor columns (percentages in ``[0, 100]``).
        Contemporaneous outcomes in :data:`FORBIDDEN_LEAKAGE_COLUMNS` are
        rejected explicitly.
    target_column
        Continuous regression target column name (default
        ``"early_termination_rate_lq_pct"``, unit: percent).
    group_column
        Grouping key enforced across train/test partitions so identical
        occupations never split across folds.
    test_fraction
        Fraction of distinct groups held out for testing, strictly in ``(0, 1)``.
    random_state
        Random seed used for deterministic grouped partitioning.
    risk_quantile
        Training-split quantile defining ``high_dissolution_risk`` without
        inspecting holdout target values.
    sensitivity_cutoff_pct
        Fixed domain cutoff (percent) generating ``high_dissolution_risk_30pct``
        for threshold sensitivity audits.
    exclude_lq_method_e
        If ``True``, exclude rows where ``lq_method_flag == "E"`` (ratio
        fallback instead of the 4-year cohort layer model).

    Returns
    -------
    BIBBModelingBuildResult
        Container with the complete-case modeling table and leakage-audit
        counts (preserving ``is_lq_method_e`` and ``nrw_part_time_2024_caution``).

    Raises
    ------
    ValueError
        If forbidden leakage columns are requested, required columns are
        missing, zero finite rows remain, or ``observation_id`` collides.
    """
    forbidden_overlap = sorted(set(feature_columns) & set(FORBIDDEN_LEAKAGE_COLUMNS))
    if forbidden_overlap:
        raise ValueError(
            f"Forbidden contemporaneous/leakage feature columns: {forbidden_overlap}"
        )
    if target_column in feature_columns:
        raise ValueError("Target column may not appear in feature_columns")

    required_cols = (*feature_columns, target_column)
    missing_cols = [c for c in (*required_cols, "is_total_row") if c not in states_df]
    if missing_cols:
        raise ValueError(f"Input BIBB state DataFrame missing columns: {missing_cols}")

    input_rows = int(len(states_df))
    total_mask = states_df["is_total_row"].astype(bool)
    excluded_total_rows = int(total_mask.sum())
    leaf_df = states_df.loc[~total_mask].copy()

    excluded_lq_method_e_rows = 0
    if exclude_lq_method_e and "lq_method_flag" in leaf_df:
        method_e_mask = leaf_df["lq_method_flag"].fillna("") == "E"
        excluded_lq_method_e_rows = int(method_e_mask.sum())
        leaf_df = leaf_df.loc[~method_e_mask].copy()

    finite_mask = pd.Series(True, index=leaf_df.index)
    for col in required_cols:
        numeric_col = pd.to_numeric(leaf_df[col], errors="coerce")
        leaf_df[col] = numeric_col
        finite_mask &= np.isfinite(numeric_col)

    dropped_incomplete_df = leaf_df.loc[~finite_mask]
    excluded_suppressed_or_missing_rows = int((~finite_mask).sum())
    dropped_status_breakdown = _count_dropped_statuses(
        dropped_incomplete_df, required_cols
    )

    clean_df = leaf_df.loc[finite_mask].reset_index(drop=True)
    if clean_df.empty:
        raise ValueError("No complete-case non-total rows remain after filtering")

    kldb_series = (
        clean_df["kldb2010_5_code"]
        if "kldb2010_5_code" in clean_df
        else pd.Series([None] * len(clean_df))
    )
    clean_df["observation_id"] = [
        make_bibb_observation_id(yr, bl, occ, kldb)
        for yr, bl, occ, kldb in zip(
            clean_df["reporting_year"],
            clean_df["bundesland"],
            clean_df["occupation_name"],
            kldb_series,
            strict=True,
        )
    ]
    if not clean_df["observation_id"].is_unique:
        raise ValueError("Constructed observation_id values are not unique")

    clean_df["is_lq_method_e"] = (
        clean_df["lq_method_flag"].fillna("") == "E"
        if "lq_method_flag" in clean_df
        else False
    )
    if "nrw_part_time_2024_caution" not in clean_df:
        clean_df["nrw_part_time_2024_caution"] = False

    train_idx, test_idx = assign_grouped_train_test_split(
        clean_df,
        group_column=group_column,
        test_fraction=test_fraction,
        random_state=random_state,
    )
    split_role = np.full(len(clean_df), "train", dtype=object)
    split_role[test_idx] = "test"
    clean_df["split_role"] = split_role

    risk_labels, threshold_q75 = compute_train_only_binary_risk(
        clean_df[target_column],
        train_idx,
        quantile=risk_quantile,
    )
    clean_df["high_dissolution_risk"] = risk_labels
    clean_df["high_dissolution_risk_30pct"] = (
        clean_df[target_column] >= float(sensitivity_cutoff_pct)
    ).astype(int)

    context_cols = [
        col
        for col in (
            "observation_id",
            "reporting_year",
            "bundesland",
            "occupation_name",
            "kldb2010_5_code",
            "pdl_sector",
            "is_mint",
            "lq_method_flag",
            "is_lq_method_e",
            "nrw_part_time_2024_caution",
            "split_role",
        )
        if col in clean_df
    ]
    ordered_cols = [
        *context_cols,
        *feature_columns,
        target_column,
        "high_dissolution_risk",
        "high_dissolution_risk_30pct",
    ]
    modeling_df = clean_df.loc[:, ordered_cols].copy()

    train_groups = set(modeling_df.iloc[train_idx][group_column].tolist())
    test_groups = set(modeling_df.iloc[test_idx][group_column].tolist())
    summary: dict[str, object] = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "input_rows": input_rows,
        "excluded_total_rows": excluded_total_rows,
        "excluded_lq_method_e_rows": excluded_lq_method_e_rows,
        "excluded_suppressed_or_missing_rows": excluded_suppressed_or_missing_rows,
        "dropped_cell_status_breakdown": dropped_status_breakdown,
        "output_rows": int(len(modeling_df)),
        "train_rows": int(len(train_idx)),
        "test_rows": int(len(test_idx)),
        "train_distinct_groups": len(train_groups),
        "test_distinct_groups": len(test_groups),
        "group_overlap_count": len(train_groups & test_groups),
        "retained_lq_method_e_rows": int(modeling_df["is_lq_method_e"].sum()),
        "retained_nrw_part_time_2024_caution_rows": int(
            modeling_df["nrw_part_time_2024_caution"].astype(bool).sum()
        ),
        "feature_columns": list(feature_columns),
        "target_column": target_column,
        "group_column": group_column,
        "split_random_state": int(random_state),
        "split_test_fraction": float(test_fraction),
        "risk_quantile": float(risk_quantile),
        "train_only_risk_threshold_lq_pct": threshold_q75,
        "sensitivity_cutoff_pct": float(sensitivity_cutoff_pct),
        "train_high_risk_prevalence": float(
            modeling_df.iloc[train_idx]["high_dissolution_risk"].mean()
        ),
        "test_high_risk_prevalence": float(
            modeling_df.iloc[test_idx]["high_dissolution_risk"].mean()
        ),
        "train_30pct_prevalence": float(
            modeling_df.iloc[train_idx]["high_dissolution_risk_30pct"].mean()
        ),
        "test_30pct_prevalence": float(
            modeling_df.iloc[test_idx]["high_dissolution_risk_30pct"].mean()
        ),
    }
    return BIBBModelingBuildResult(modeling_table=modeling_df, summary=summary)


def write_bibb_modeling_table(
    states_csv_path: Path | str = DEFAULT_BIBB_STATES_PATH,
    output_csv_path: Path | str = DEFAULT_MODELING_OUTPUT_PATH,
    summary_json_path: Path | str | None = DEFAULT_MODELING_SUMMARY_PATH,
    *,
    feature_columns: tuple[str, ...] = PRE_OUTCOME_FEATURE_COLUMNS,
    target_column: str = "early_termination_rate_lq_pct",
    group_column: str = "occupation_name",
    test_fraction: float = 0.25,
    random_state: int = 438,
    risk_quantile: float = 0.75,
    sensitivity_cutoff_pct: float = 30.0,
    exclude_lq_method_e: bool = False,
) -> dict[str, Path]:
    """Read finalized BIBB state CSV, build modeling table, and write outputs.

    Parameters
    ----------
    states_csv_path
        Path to finalized ``bibb_dazubi_indicators_states_2025_clean.csv``.
    output_csv_path
        Destination path for the filtered modeling CSV (typically git-ignored
        under ``data/local/``).
    summary_json_path
        Optional destination path for the audit JSON containing SHA-256 digests,
        row-exclusion statistics, caution counts, and the train-only cutoff.
    feature_columns
        Pre-outcome predictor columns forwarded to
        :func:`build_bibb_modeling_table`.
    target_column
        Continuous target column forwarded to :func:`build_bibb_modeling_table`.
    group_column
        Grouping key forwarded to :func:`build_bibb_modeling_table`.
    test_fraction
        Grouped holdout fraction forwarded to :func:`build_bibb_modeling_table`.
    random_state
        Random seed forwarded to :func:`build_bibb_modeling_table`.
    risk_quantile
        Training-split quantile forwarded to :func:`build_bibb_modeling_table`.
    sensitivity_cutoff_pct
        Fixed domain cutoff forwarded to :func:`build_bibb_modeling_table`.
    exclude_lq_method_e
        Forwarded to :func:`build_bibb_modeling_table` to optionally exclude
        ``lq_method_flag == "E"`` rows.

    Returns
    -------
    dict[str, pathlib.Path]
        Mapping of written artifact roles (``"modeling_table"`` and, when
        requested, ``"summary"``) to their output file paths.

    Raises
    ------
    FileNotFoundError
        If ``states_csv_path`` does not exist on disk.
    """
    src_path = Path(states_csv_path)
    if not src_path.is_file():
        raise FileNotFoundError(f"Finalized BIBB state dataset not found: {src_path}")
    raw_states = pd.read_csv(
        src_path,
        dtype={"kldb2010_5_code": "string"},
        encoding="utf-8-sig",
    )
    result = build_bibb_modeling_table(
        raw_states,
        feature_columns=feature_columns,
        target_column=target_column,
        group_column=group_column,
        test_fraction=test_fraction,
        random_state=random_state,
        risk_quantile=risk_quantile,
        sensitivity_cutoff_pct=sensitivity_cutoff_pct,
        exclude_lq_method_e=exclude_lq_method_e,
    )

    out_csv = Path(output_csv_path)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    result.modeling_table.to_csv(out_csv, index=False, encoding="utf-8-sig")
    written: dict[str, Path] = {"modeling_table": out_csv}

    if summary_json_path is not None:
        out_summary = Path(summary_json_path)
        out_summary.parent.mkdir(parents=True, exist_ok=True)
        payload = dict(result.summary)
        payload["source_csv"] = str(src_path)
        payload["source_csv_sha256"] = compute_sha256(src_path)
        payload["output_csv"] = str(out_csv)
        payload["output_csv_sha256"] = compute_sha256(out_csv)
        out_summary.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        written["summary"] = out_summary

    return written
