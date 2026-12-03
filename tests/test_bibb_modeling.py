"""Unit tests for the non-leaking BIBB DAZUBI modeling-table builder."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dsm_project.config import load_config
from dsm_project.data import load_project_dataset
from dsm_project.data.bibb_modeling import (
    FORBIDDEN_LEAKAGE_COLUMNS,
    PRE_OUTCOME_FEATURE_COLUMNS,
    BIBBModelingBuildResult,
    assign_grouped_train_test_split,
    build_bibb_modeling_table,
    compute_train_only_binary_risk,
    make_bibb_observation_id,
    write_bibb_modeling_table,
)
from dsm_project.data.destatis_21211 import compute_sha256
from dsm_project.experiments import (
    fit_supervised_candidate,
    run_clustering_example,
    run_pca_example,
)


def _sample_bibb_states_df() -> pd.DataFrame:
    """Construct a synthetic BIBB state-occupation DataFrame covering quirks."""
    rows = []
    # 1. Total aggregate row (must always be excluded).
    rows.append(
        {
            "reporting_year": 2025,
            "bundesland": "Bayern",
            "occupation_name": "Insgesamt",
            "kldb2010_5_code": pd.NA,
            "pdl_sector": pd.NA,
            "is_mint": False,
            "is_total_row": True,
            "lq_method_flag": "",
            "nrw_part_time_2024_caution": False,
            "early_termination_rate_lq_pct": 25.0,
            "early_termination_rate_lq_pct_status": "ok",
            **{col: 20.0 for col in PRE_OUTCOME_FEATURE_COLUMNS},
            **{f"{col}_status": "ok" for col in PRE_OUTCOME_FEATURE_COLUMNS},
        }
    )

    # 2. Five distinct occupation groups across 2 states (10 valid leaf rows).
    occupations = [
        ("Kauffrau/-mann für Büromanagement", "71402", 18.0, "", False, "Bayern"),
        ("Kauffrau/-mann für Büromanagement", "71402", 20.0, "", False, "Hessen"),
        ("Elektroniker/in", "26302", 22.0, "", False, "Bayern"),
        ("Elektroniker/in", "26302", 24.0, "", False, "Hessen"),
        ("Bäcker/in", "29222", 34.0, "E", False, "Bayern"),
        ("Bäcker/in", "29222", 38.0, "", False, "Hessen"),
        (
            "Medizinische/-r Fachangestellte/-r",
            "81102",
            28.0,
            "",
            True,
            "Nordrhein-Westfalen",
        ),
        ("Medizinische/-r Fachangestellte/-r", "81102", 26.0, "", False, "Bayern"),
        ("Koch/Köchin", "29302", 45.0, "", False, "Bayern"),
        ("Koch/Köchin", "29302", 42.0, "", False, "Hessen"),
    ]
    for idx, (occ, kldb, lq, flag, nrw, state) in enumerate(occupations):
        rows.append(
            {
                "reporting_year": 2025,
                "bundesland": state,
                "occupation_name": occ,
                "kldb2010_5_code": kldb,
                "pdl_sector": "Dienstleistungsberufe",
                "is_mint": kldb.startswith("26"),
                "is_total_row": False,
                "lq_method_flag": flag,
                "nrw_part_time_2024_caution": nrw,
                "early_termination_rate_lq_pct": lq,
                "early_termination_rate_lq_pct_status": "ok",
                "new_contracts_female_pct": 10.0 + idx,
                "new_contracts_female_pct_status": "ok",
                "new_contracts_foreign_pct": 8.0 + idx * 0.5,
                "new_contracts_foreign_pct_status": "ok",
                "new_contracts_no_lower_sec_pct": 3.0,
                "new_contracts_no_lower_sec_pct_status": "ok",
                "new_contracts_lower_sec_pct": 25.0,
                "new_contracts_lower_sec_pct_status": "ok",
                "new_contracts_intermediate_sec_pct": 50.0,
                "new_contracts_intermediate_sec_pct_status": "ok",
                "new_contracts_upper_sec_pct": 22.0,
                "new_contracts_upper_sec_pct_status": "ok",
            }
        )

    # 3. Suppressed '*' leaf row (must be dropped and audited).
    rows.append(
        {
            "reporting_year": 2025,
            "bundesland": "Bremen",
            "occupation_name": "Kauffrau/-mann für Büromanagement",
            "kldb2010_5_code": "71402",
            "pdl_sector": "Dienstleistungsberufe",
            "is_mint": False,
            "is_total_row": False,
            "lq_method_flag": "",
            "nrw_part_time_2024_caution": False,
            "early_termination_rate_lq_pct": np.nan,
            "early_termination_rate_lq_pct_status": "suppressed_min_cases",
            **{col: 20.0 for col in PRE_OUTCOME_FEATURE_COLUMNS},
            **{f"{col}_status": "ok" for col in PRE_OUTCOME_FEATURE_COLUMNS},
        }
    )
    return pd.DataFrame(rows)


def test_observation_id_and_train_only_threshold_isolation() -> None:
    """Verify unique ASCII IDs and zero test-set influence on train Q75 threshold."""
    id1 = make_bibb_observation_id(2025, "Baden-Württemberg", "Bäcker/in", "29222")
    id2 = make_bibb_observation_id(2025, "Baden-Württemberg", "Koch/Köchin", "29302")
    assert id1.isascii()
    assert id1 != id2
    assert id1 == make_bibb_observation_id(
        2025, "Baden-Württemberg", "Bäcker/in", "29222"
    )

    series_a = pd.Series([10.0, 20.0, 30.0, 40.0, 50.0, 500.0])
    series_b = pd.Series([10.0, 20.0, 30.0, 40.0, 50.0, 1.0])
    train_idx = np.array([0, 1, 2, 3, 4])
    labels_a, thr_a = compute_train_only_binary_risk(series_a, train_idx, quantile=0.75)
    labels_b, thr_b = compute_train_only_binary_risk(series_b, train_idx, quantile=0.75)
    assert thr_a == thr_b == pytest.approx(40.0)
    assert int(labels_a.iloc[5]) == 1
    assert int(labels_b.iloc[5]) == 0


def test_build_bibb_modeling_table_filters_audits_and_splits() -> None:
    """Verify total/suppression filtering, caution flags, and forbidden-column guard."""
    df = _sample_bibb_states_df()

    with pytest.raises(ValueError, match="Forbidden contemporaneous"):
        build_bibb_modeling_table(
            df,
            feature_columns=(
                *PRE_OUTCOME_FEATURE_COLUMNS,
                FORBIDDEN_LEAKAGE_COLUMNS[0],
            ),
        )

    result = build_bibb_modeling_table(df, test_fraction=0.25, random_state=438)
    assert isinstance(result, BIBBModelingBuildResult)
    mt = result.modeling_table

    assert len(mt) == 10
    assert mt["observation_id"].is_unique
    assert result.summary["excluded_total_rows"] == 1
    assert result.summary["excluded_suppressed_or_missing_rows"] == 1
    assert result.summary["dropped_cell_status_breakdown"] == {
        "suppressed_min_cases": 1
    }
    assert result.summary["group_overlap_count"] == 0
    assert result.summary["retained_lq_method_e_rows"] == 1
    assert result.summary["retained_nrw_part_time_2024_caution_rows"] == 1

    train_idx, test_idx = assign_grouped_train_test_split(
        mt, group_column="occupation_name", test_fraction=0.25, random_state=438
    )
    assert (mt.iloc[train_idx]["split_role"] == "train").all()
    assert (mt.iloc[test_idx]["split_role"] == "test").all()

    filtered_e = build_bibb_modeling_table(df, exclude_lq_method_e=True)
    assert filtered_e.summary["excluded_lq_method_e_rows"] == 1
    assert len(filtered_e.modeling_table) == 9


def test_write_bibb_modeling_table_and_csv_adapter_compatibility(
    tmp_path: Path,
) -> None:
    """Verify CSV/JSON export loads cleanly via ProjectConfig & CSVProjectAdapter."""
    states_csv = tmp_path / "states.csv"
    out_csv = tmp_path / "bibb_dazubi_modeling_table.csv"
    out_summary = tmp_path / "bibb_dazubi_modeling_summary.json"
    _sample_bibb_states_df().to_csv(states_csv, index=False)

    written = write_bibb_modeling_table(
        states_csv_path=states_csv,
        output_csv_path=out_csv,
        summary_json_path=out_summary,
    )
    summary = json.loads(written["summary"].read_text(encoding="utf-8"))
    assert summary["output_csv_sha256"] == compute_sha256(written["modeling_table"])

    cfg_path = tmp_path / "configs" / "student.toml"
    cfg_path.parent.mkdir()
    cfg_path.write_text(
        f"""
[project]
name = "BIBB Test"
intended_user = "Analyst"

[dataset]
adapter = "csv"
name = "BIBB Modeling"
source = "synthetic"
license = "CC BY-SA 4.0"
path = "{out_csv.as_posix()}"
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

[tasks.unsupervised]
name = "cluster profiles"
metric = "silhouette"

[split]
random_state = 438
test_fraction = 0.25
group_column = "occupation_name"
time_column = "reporting_year"
""".strip(),
        encoding="utf-8",
    )
    config = load_config(cfg_path)
    dataset = load_project_dataset(config)
    assert len(dataset.observations) == 10
    assert dataset.observations[dataset.identifier].is_unique

    with pytest.raises(ValueError, match="All target values must be finite"):
        compute_train_only_binary_risk(
            pd.Series([10.0, 20.0, 30.0, np.nan]),
            np.array([0, 1, 2]),
        )

    out_custom = tmp_path / "custom_bibb_modeling.csv"
    write_bibb_modeling_table(
        states_csv_path=states_csv,
        output_csv_path=out_custom,
        summary_json_path=None,
        risk_quantile=0.5,
        exclude_lq_method_e=True,
    )
    custom_df = pd.read_csv(out_custom, encoding="utf-8-sig")
    assert len(custom_df) == 9
    assert out_custom.read_bytes()[:3] == b"\xef\xbb\xbf"


def test_committed_bibb_fixture_runs_student_config_end_to_end(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    fixture_states = (
        repo_root / "data/fixtures/bibb_modeling_sample/bibb_dazubi_states_sample.csv"
    )
    assert fixture_states.is_file()
    assert fixture_states.read_bytes()[:3] == b"\xef\xbb\xbf"

    local_dir = tmp_path / "data/local"
    local_dir.mkdir(parents=True)
    modeling_csv = local_dir / "bibb_dazubi_modeling_table.csv"
    summary_json = local_dir / "bibb_dazubi_modeling_summary.json"
    write_bibb_modeling_table(
        states_csv_path=fixture_states,
        output_csv_path=modeling_csv,
        summary_json_path=summary_json,
    )

    cfg_dir = tmp_path / "configs"
    cfg_dir.mkdir()
    student_cfg_path = cfg_dir / "student.toml"
    student_template = (repo_root / "configs/student.toml.example").read_text(
        encoding="utf-8"
    )
    student_cfg_path.write_text(student_template, encoding="utf-8")

    config = load_config(student_cfg_path)
    dataset = load_project_dataset(config)
    assert len(dataset.observations) == 12
    assert "Verkäufer/-in" in set(dataset.observations["occupation_name"])
    assert "Bäcker/in" in set(dataset.observations["occupation_name"])
    assert not any(
        col in dataset.observations.columns for col in FORBIDDEN_LEAKAGE_COLUMNS
    )

    reg = fit_supervised_candidate(
        dataset, config, task_name="regression", model_name="linear_regression"
    )
    clf = fit_supervised_candidate(
        dataset, config, task_name="classification", model_name="logistic_regression"
    )
    clustering = run_clustering_example(dataset, config, clusters=3)
    pca = run_pca_example(dataset, components=2)

    assert np.isfinite(reg.metric_value)
    assert np.isfinite(clf.metric_value)
    assert reg.train_rows + reg.test_rows == 12
    assert len(clustering.labels) == 12
    assert pca.explained_variance_ratio.shape == (2,)
