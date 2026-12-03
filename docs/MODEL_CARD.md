# Model card

## Model identity

- **Artifact name / target bundle:** `TO BE VERIFIED` (planned path: `artifacts/bibb-dazubi-dissolution-classifier/` and `artifacts/bibb-dazubi-dissolution-regressor/` via `dsm_project.artifacts.save_bundle`).
- **Source revision:** `TO BE VERIFIED` (branch stack `team/german-bibb-dazubi` -> `team/destatis-21211` -> `team/us-apprenticeship`, base docs prepared after `0b43ed409f29f829e09408b2675828c571e200e5`).
- **Training-data identity:** Non-leaking modeling table `data/local/bibb_dazubi_modeling_table.csv` built via `dsm_project.data.bibb_modeling.write_bibb_modeling_table` from finalized [bibb_dazubi_indicators_states_2025_clean.csv](file:///c:/Users/Oscar/Desktop/cmor-ml/Oscar-Vietor-CMOR-438-ML-Final-Project/data/finalized/de_bibb_dazubi/bibb_dazubi_indicators_states_2025_clean.csv) (`3,789` raw state-occupation rows -> `1,923` filtered rows across `227` occupations and `16` Bundesländer; train `1,433` rows / `170` occupations, holdout `490` rows / `57` unseen occupations, `0` group overlap).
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
  - *Regression:* `MeanRegressor` baseline, `LinearRegression` / `Ridge(solver="svd")`, `BatchLinearRegressor`, student `RidgeRegressor` (`"ridge_regression"`), depth-bounded `DecisionTreeRegressor` (`max_depth=4`), `RandomForestRegressor`, `GradientBoostingRegressor`, and `KNeighborsRegressor` / `SVR` (`MLPRegressor` excluded per [PRODUCT_CONTRACT.md](file:///c:/Users/Oscar/Desktop/cmor-ml/Oscar-Vietor-CMOR-438-ML-Final-Project/docs/PRODUCT_CONTRACT.md)).
  - *Classification:* `MajorityClassifier` baseline, `LogisticRegression`, `LinearSVC` / `RBF SVC`, student `LogisticClassifier` (`"logistic_regression"`), student `DecisionTreeClassifier` (`"decision_tree_classifier"`, `max_depth=4`), `RandomForestClassifier`, and `GradientBoostingClassifier`.
- **Split boundary:** Grouped holdout (`GroupShuffleSplit` / `GroupKFold`) keyed on `group_column = "occupation_name"` (`test_fraction = 0.25`, `random_state = 438`) so identical occupations do not appear in both training and test sets. For longitudinal companions (`destatis_21211`, `us_unions`, `us_apprenticeship` restricted to `FY 2014–2021`), chronological forward splits (`time_column`) apply.
- **Selection metric, uncertainty, & final-test status:** Regression selected via grouped-CV `root_mean_squared_error` (plus MAE / R²); classification via grouped-CV `ROC-AUC` / `balanced_accuracy` (plus PR-AUC / Brier) with `n = 1,000` occupation-cluster bootstrap confidence intervals; unsupervised clustering via silhouette score and 20-seed pairwise `ARI` (`>= 0.80` stability target).
  - **Final-test / execution status:** `2026-12-02` for Notebooks 01, 02, and 03; pending for Notebook 04.

## Evaluation

- **Notebook 01 — BIBB DAZUBI 2025 Regression (`notebooks/01-bibb-dissolution-rate-regression.ipynb`, holdout `n = 490`, `57` unseen occupations):**
  - Student `RidgeRegressor` (`alpha = 56.23` via 5-fold `GroupKFold`, `effective_degrees_of_freedom_ = 5.19`) achieves `RMSE = 11.13 pp` (`95%` occupation-cluster bootstrap CI `[10.21, 12.05] pp`), `MAE = 8.99 pp`, and `R² = 0.231` (vs. `MeanRegressor` baseline `RMSE = 13.17 pp`, `MAE = 10.72 pp`, `R² = -0.076`), matching `sklearn.linear_model.Ridge(solver="svd")` to `0.000e+00 pp`.
- **Notebook 02 — BIBB DAZUBI 2025 Classification (`notebooks/02-bibb-dissolution-risk-classification.ipynb`, holdout `n = 490`, `57` unseen occupations, `18.78%` positive vs. `25.05%` train at train-only `q75 = 36.91%`):**
  - Student `LogisticClassifier` (`C = 0.01`, train-OOF-tuned `threshold = 0.25`) achieves `ROC-AUC = 0.760` (`[0.671, 0.837]`), `Balanced Accuracy = 0.701` (`[0.618, 0.774]`), `Recall = 66.3%`, `Precision = 37.0%`, and `F1 = 0.475` (`104` FP = `21.2%` of holdout sample, `31` FN = `6.3%`), vs. `MajorityClassifier` (`Balanced Accuracy = 0.500`, `F1 = 0.000`).
  - Student `DecisionTreeClassifier` (`max_depth = 4`, `min_samples_leaf = 20`) achieves `ROC-AUC = 0.752` (`[0.682, 0.815]`), `Balanced Accuracy = 0.605`, and `F1 = 0.354`.
- **Notebook 03 — U.S. Unsupervised State Clustering (`notebooks/03-us-union-apprenticeship-clustering.ipynb`, `n = 51` jurisdictions, `p = 6` standardized features, `FY 2014–2021`):**
  - Student `PCA` captures `63.28%` of variance in `PC1+PC2` (`40.67%` + `22.61%`) and `77.33%` in `PC1–PC3` (`2`-component reconstruction MSE `0.3672`), matching `sklearn.decomposition.PCA` to `1.665e-16` EVR max diff and `2.220e-15` projection max diff.
  - Student `KMeans` achieves `20`-seed `ARI = 1.0000` (`silhouette = 0.2688`) at `K = 2` and `ARI = 0.8111 ± 0.1583` (`inertia = 182.170`, `silhouette = 0.2566`, `sk_ARI = 0.9477`) at `K = 3`, before degrading at `K = 4` (`ARI = 0.5959`); sensitivity check including `FY 2011–2021` drops `ARI` to `0.4942`, empirically confirming the `FY 2012–2013` metric-break exclusion; boundary states include `IN` (`sil = -0.1255`) and `NV` (`sil = -0.0938`).
- **Notebook 04 — German Unsupervised Segmentation (`notebooks/04-bibb-occupation-tier-clustering.ipynb`, planned):** BIBB DAZUBI `2025` (`PCA` + `KMeans`) with Destatis `21211` wage/dissolution context; inertia, silhouette, cluster stability (ARI), and PCA explained variance are **planned / pending notebook execution**.

## Limitations and monitoring

- **Failure modes & unsupported inputs:**
  - *Small-cell suppression bias:* Rows with `< 20` denominator contracts are suppressed (`*`) upstream, biasing complete-case training toward larger states and larger occupations (Bremen, Saarland, and niche trades are underrepresented).
  - *Multiple-of-3 confidentiality noise:* Small counts (`3–18`) incur up to `±1` rounding error per cell, which can jitter derived shares near the `Q75` classification boundary.
  - *2024 NRW MFA & `lq_method_flag == "E"` anomalies:* Any 2024–2025 comparison must inspect `nrw_part_time_2024_caution` and `lq_method_flag` fallback cells (`120` state rows nationally).
  - *Out-of-scope inputs:* Reject missing/`NaN` features (`*`), non-German occupations, mixed `"Insgesamt"` aggregate rows, or post-outcome counts at prediction time.
- **Drift, delayed outcomes, & monitoring (`TO BE VERIFIED`):** Annual census lag (reference Dec 31 published ~8–12 months later) creates delayed outcome feedback; input distribution drift checks on `new_contracts_foreign_pct` and `new_contracts_upper_sec_pct`, suppression-fraction monitoring, and rollback procedures to `MajorityClassifier` / prior approved bundle are `TO BE VERIFIED`.
