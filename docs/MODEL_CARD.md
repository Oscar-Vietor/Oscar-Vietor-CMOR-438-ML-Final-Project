# Model card

## Model identity

- **Artifact name / target bundle:** `TO BE VERIFIED` (planned path: `artifacts/bibb-dazubi-dissolution-classifier/` and `artifacts/bibb-dazubi-dissolution-regressor/` via `dsm_project.artifacts.save_bundle`).
- **Source revision:** `TO BE VERIFIED` (branch stack `team/german-bibb-dazubi` -> `team/destatis-21211` -> `team/us-apprenticeship`, base docs prepared after `0b43ed409f29f829e09408b2675828c571e200e5`).
- **Training-data identity:** Planned non-leaking modeling table `data/local/bibb_dazubi_modeling_table.csv` derived from finalized [bibb_dazubi_indicators_states_2025_clean.csv](file:///c:/Users/Oscar/Desktop/cmor-ml/Oscar-Vietor-CMOR-438-ML-Final-Project/data/finalized/de_bibb_dazubi/bibb_dazubi_indicators_states_2025_clean.csv) (`3,789` raw state-occupation rows -> filtered to `~is_total_row` and finite pre-outcome features + `early_termination_rate_lq_pct`, `TO BE VERIFIED`: exact post-filter row count).
- **Configuration identity:** [configs/student.toml.example](file:///c:/Users/Oscar/Desktop/cmor-ml/Oscar-Vietor-CMOR-438-ML-Final-Project/configs/student.toml.example) (copied/adapted locally to git-ignored `configs/student.toml`).
- **Course package version:** `dsm-final-project 0.1.0` (`uv.lock` SHA-256 `06F87F850838BE99443916EC5933F08C41D1D7BF5748DCF64032A305D6C81570`; upstream template release tag `TO BE VERIFIED`).

## Intended use

- **Supported user:** Labor-market policy analysts, VET researchers, and CMOR 438 / INDE 577 reviewers exploring occupation- and state-level structural predictors of premature contract dissolution risk in German dual vocational training.
- **Population & observational unit:** Non-total federal-state (`Bundesland`) by recognized dual-occupation (`KldB 2010` / BIBB survey group) contract cohorts from reporting year `2025` with non-suppressed (`base >= 20`) numerator/denominator denominators (`~is_total_row`).
- **Outcomes & prediction horizon:**
  - *Regression:* Continuous premature contract dissolution rate (`early_termination_rate_lq_pct`, *Lösungsquote* % via cohort-layer *Schichtenmodell* across `Year_0`–`Year_-3`).
  - *Classification:* Binary `high_dissolution_risk` tier defined strictly on the development/training split (`>= Q75` of training `early_termination_rate_lq_pct`, with `>= 30%` fixed domain threshold sensitivity check).
  - *Contextual benchmarks (separate country-specific analyses):* Destatis `21211` `2023–2025` `Bundesland`/KldB panels, U.S. BLS `lu` union density/earnings, and U.S. DOL Registered Apprenticeship state/grant panels.
- **Prohibited uses:** Automated hiring, apprentice selection, termination, individual risk scoring, individual wage setting, or cross-country causal transfer claims equating U.S. union/apprenticeship series with German BBiG/HwO dual contracts.

## Training and selection

- **Preprocessing & leakage guards:** Filter out `is_total_row == True` (`"Insgesamt"`), retain complete-case finite observations on strictly pre-outcome entrant shares (`new_contracts_female_pct`, `new_contracts_foreign_pct`, `new_contracts_no_lower_sec_pct`, `new_contracts_lower_sec_pct`, `new_contracts_intermediate_sec_pct`, `new_contracts_upper_sec_pct`), standardize numeric predictors via `StandardScaler` fit strictly inside training folds, and exclude all contemporaneous outcomes (`early_terminations_total`, `final_exams_*`, `success_rate_*`, `apprentices_stock_*`).
- **Candidate families & baselines:**
  - *Regression:* `MeanRegressor` baseline, `LinearRegression` / Ridge, `BatchLinearRegressor` (`dsm_project.algorithms.linear`), depth-bounded `DecisionTreeRegressor` (`max_depth=4`), `RandomForestRegressor`, `GradientBoostingRegressor`, and `KNeighborsRegressor` / `SVR` (`MLPRegressor` excluded per [PRODUCT_CONTRACT.md](file:///c:/Users/Oscar/Desktop/cmor-ml/Oscar-Vietor-CMOR-438-ML-Final-Project/docs/PRODUCT_CONTRACT.md)).
  - *Classification:* `MajorityClassifier` baseline, `LogisticRegression`, `LinearSVC` / `RBF SVC`, `DecisionTreeClassifier` (`max_depth=4`), `RandomForestClassifier`, `GradientBoostingClassifier`, and student-owned estimators (`TO BE VERIFIED`: exact final student estimator names).
- **Split boundary:** Grouped holdout (`GroupShuffleSplit` / `GroupKFold`) keyed on `group_column = "occupation_name"` (`test_fraction = 0.25`, `random_state = 438`) so identical occupations do not appear in both training and test sets. For longitudinal companions (`destatis_21211`, `us_unions`, `us_apprenticeship`), chronological forward splits (`time_column`) apply.
- **Selection metric, uncertainty, & final-test status:** Regression selected via grouped-CV `root_mean_squared_error` (plus MAE / R²); classification via grouped-CV `balanced_accuracy` (plus PR-AUC / ROC-AUC) with `n >= 500` bootstrap confidence intervals and `±1` cell multiple-of-3 perturbation checks.
  - **Final-test opening date:** `TO BE VERIFIED` (frozen final test split not yet opened).

## Evaluation

- **Holdout metrics & subgroup slices (`TO BE VERIFIED` pending model-table build & training runs):**
  - Regression (`RMSE`, `MAE`, `R²`) vs. `MeanRegressor` across chamber jurisdictions (`IH`, `Hw`, `FB`, `ÖD`, `Lw`, `Hausw`) and contract-volume strata (`20–99` vs. `>= 100` contracts): `TO BE VERIFIED`.
  - Classification (`balanced_accuracy`, `PR-AUC`, `ROC-AUC`, minority-class recall/precision) at train-only `Q75` cutoff and fixed `30%` sensitivity threshold: `TO BE VERIFIED`.
  - Unsupervised (`KMeans` silhouette, multi-seed ARI, `PCA` cumulative explained variance on `~is_total_row` features): `TO BE VERIFIED`.

## Limitations and monitoring

- **Failure modes & unsupported inputs:**
  - *Small-cell suppression bias:* Rows with `< 20` denominator contracts are suppressed (`*`) upstream, biasing complete-case training toward larger states and larger occupations (Bremen, Saarland, and niche trades are underrepresented).
  - *Multiple-of-3 confidentiality noise:* Small counts (`3–18`) incur up to `±1` rounding error per cell, which can jitter derived shares near the `Q75` classification boundary.
  - *2024 NRW MFA & `lq_method_flag == "E"` anomalies:* Any 2024–2025 comparison must inspect `nrw_part_time_2024_caution` and `lq_method_flag` fallback cells (`120` state rows nationally).
  - *Out-of-scope inputs:* Reject missing/`NaN` features (`*`), non-German occupations, mixed `"Insgesamt"` aggregate rows, or post-outcome counts at prediction time.
- **Drift, delayed outcomes, & monitoring (`TO BE VERIFIED`):** Annual census lag (reference Dec 31 published ~8–12 months later) creates delayed outcome feedback; input distribution drift checks on `new_contracts_foreign_pct` and `new_contracts_upper_sec_pct`, suppression-fraction monitoring, and rollback procedures to `MajorityClassifier` / prior approved bundle are `TO BE VERIFIED`.
