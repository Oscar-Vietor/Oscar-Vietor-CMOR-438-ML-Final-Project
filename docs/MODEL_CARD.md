# Model card

## Model identity

- **Artifact name / target bundle:** `StudentArtifactBundle` (`manifest.json` + `weights.npz`, built via `scripts/build_student_artifact.py` into `artifacts/student-bibb-ridge/`).
- **Source revision:** `main` (incorporating Notebooks 01–06, `STUDENT_ALGORITHMS`, and `dsm_project.monitoring`).
- **Training-data identity:** Non-leaking modeling table `data/local/bibb_dazubi_modeling_table.csv` built via `dsm_project.data.bibb_modeling.write_bibb_modeling_table` from finalized `data/finalized/de_bibb_dazubi/bibb_dazubi_indicators_states_2025_clean.csv` (`3,789` raw state-occupation rows -> `1,923` filtered rows across `227` occupations and `16` Bundesländer; train `1,433` rows / `170` occupations, holdout `490` rows / `57` unseen occupations, `0` group overlap).
- **Configuration identity:** [configs/student.toml.example](../configs/student.toml.example) (copied/adapted locally to git-ignored `configs/student.toml`).
- **Course package version:** `dsm-final-project 1.0.4` (`uv.lock` SHA-256 `16FE93C43FB435B79A367FA4D9FF953AA1EE8DDAEC7C1AAF422175F8514EE3DB`; self-contained local package).

## Intended use

- **Supported user:** Labor-market policy analysts, VET researchers, and CMOR 438 / INDE 577 reviewers exploring occupation- and state-level structural predictors of premature contract dissolution risk in German dual vocational training.
- **Population & observational unit:** Non-total federal-state (`Bundesland`) by recognized dual-occupation (`KldB 2010` / BIBB survey group) contract cohorts from reporting year `2025` with non-suppressed (`base >= 20`) numerator/denominator counts (`~is_total_row`).
- **Outcomes & prediction horizon:**
  - *Regression:* Continuous premature contract dissolution rate (`early_termination_rate_lq_pct`, *Lösungsquote* % via cohort-layer *Schichtenmodell* across `Year_0`–`Year_-3`).
  - *Classification:* Binary `high_dissolution_risk` tier defined strictly on the development/training split (`>= Q75` of training `early_termination_rate_lq_pct`, with `>= 30%` fixed domain threshold sensitivity check).
  - *Contextual benchmarks (separate country-specific analyses):* Destatis `21211` `2023–2025` `Bundesland`/KldB panels, U.S. BLS `lu` union density/earnings, and U.S. DOL Registered Apprenticeship state/grant panels.
- **Prohibited uses:** Automated hiring, apprentice selection, termination, individual risk scoring, individual wage setting, or cross-country causal transfer claims equating U.S. union/apprenticeship series with German BBiG/HwO dual contracts.

## Training and selection

- **Preprocessing & leakage guards:** Filter out `is_total_row == True` (`"Insgesamt"`), retain complete-case finite observations on strictly pre-outcome entrant shares (`new_contracts_female_pct`, `new_contracts_foreign_pct`, `new_contracts_no_lower_sec_pct`, `new_contracts_lower_sec_pct`, `new_contracts_intermediate_sec_pct`, `new_contracts_upper_sec_pct`), standardize numeric predictors via `StandardScaler` fit strictly inside training folds, and exclude all contemporaneous outcomes (`early_terminations_total`, `final_exams_*`, `success_rate_*`, `apprentices_stock_*`).
- **Candidate families & baselines:**
  - *Regression:* `MeanRegressor` baseline, `LinearRegression` / `Ridge(solver="svd")`, `BatchLinearRegressor`, student `RidgeRegressor` (`"ridge_regression"`), `DecisionTreeRegressor`, `KNNRegressor`, `RandomForestRegressor`, `GradientBoostingRegressor`, and `MLPRegressor`.
  - *Classification:* `MajorityClassifier` baseline, `LogisticRegression`, `LinearSVC` / `RBF SVC`, student `LogisticClassifier` (`"logistic_regression"`), `LinearSVM` (`"linear_svm"`), `DecisionTreeClassifier`, `KNNClassifier`, `RandomForestClassifier`, `GradientBoostingClassifier`, and `MLPClassifier`.
- **Split boundary:** Grouped holdout (`GroupShuffleSplit` / `GroupKFold`) keyed on `group_column = "occupation_name"` (`test_fraction = 0.25`, `random_state = 438`) so identical occupations do not appear in both training and test sets. For longitudinal companions (`destatis_21211`, `us_unions`, `us_apprenticeship` restricted to `FY 2014–2021`), chronological forward splits (`time_column`) apply.
- **Selection metric, uncertainty, & final-test status:** Regression selected via grouped-CV `root_mean_squared_error` (plus MAE / R²); classification via grouped-CV `ROC-AUC` / `balanced_accuracy` (plus PR-AUC / Brier) with occupation-cluster bootstrap confidence intervals; unsupervised clustering via silhouette score, multi-seed / subsample `ARI` (`>= 0.80` stability target), and density-percolation checks.
  - **Final-test / execution status:** Verified across all six completed case-study notebooks (`01`–`06`) under both local finalized data and offline `data/fixtures/`.

## Champion Selection Rationale

Although nonlinear tree ensembles (`GradientBoostingRegressor` / `RandomForestRegressor` in Notebook 05) achieve roughly `~0.7 pp` lower holdout RMSE on the full BIBB DAZUBI `2025` table, **`ridge_regression` (`RidgeRegressor`)** is promoted as the deployed champion (`artifacts/student-bibb-ridge/`) for three operational and scientific reasons:
1. **Direct policy interpretability:** Standardized linear coefficients and effective degrees of freedom (`5.187`) expose transparent directional slopes across the six pre-outcome entrant shares without post-hoc black-box approximations.
2. **Portable zero-pickle serialization:** `StudentArtifactBundle` serializes `RidgeRegressor` purely as `manifest.json` + `weights.npz` (zero `pickle`/`joblib` code-execution risk in `Dockerfile` and API serving).
3. **Stable small-sample generalization:** L2 shrinkage prevents overfitting on suppressed/rounded aggregate cells and generalizes reliably across unseen occupations, making the `~0.7 pp` RMSE trade-off worthwhile for a policy-diagnostic service.

## Evaluation

- **Notebook 01 — BIBB DAZUBI 2025 Regression (`notebooks/01-bibb-dissolution-rate-regression.ipynb`, holdout `n = 490`, `57` unseen occupations):**
  - Student `RidgeRegressor` (`alpha = 56.23` selected via 5-fold `GroupKFold`, `effective_degrees_of_freedom_ = 5.187`) achieves `RMSE = 11.1303 pp` (`95%` occupation-cluster bootstrap CI `[10.21, 12.05] pp`), `MAE = 8.9895 pp`, and `R² = 0.2313` (vs. `MeanRegressor` baseline `RMSE = 13.1671 pp`), matching `sklearn.linear_model.Ridge(solver="svd")` to `0.000e+00 pp`.
- **Notebook 02 — BIBB DAZUBI 2025 Classification (`notebooks/02-bibb-dissolution-risk-classification.ipynb`, holdout `n = 490`, `57` unseen occupations, `18.78%` positive vs. `25.05%` train at train-only `q75 = 36.91%`):**
  - Student `LogisticClassifier` (`C = 0.01`, train-OOF-tuned `threshold = 0.25`) achieves `ROC-AUC = 0.7602` (`[0.671, 0.837]`), `PR-AUC = 0.3988`, `Brier = 0.1359`, `Balanced Accuracy = 0.7009` (`[0.618, 0.774]`), `Recall = 66.30%`, `Precision = 36.97%`, and `F1 = 0.4747` (`104` FP = `21.2%` of holdout sample, `31` FN = `6.3%`, `max |prob diff| vs sklearn = 3.319e-04`), vs. `MajorityClassifier` (`Balanced Accuracy = 0.5000`, `F1 = 0.0000`).
  - Student `DecisionTreeClassifier` (`max_depth = 4`, `min_samples_leaf = 20`) achieves `ROC-AUC = 0.7517` (`[0.682, 0.815]`), `PR-AUC = 0.3797`, `Brier = 0.1391`, `Balanced Accuracy = 0.6049`, and `F1 = 0.3537` (`max |prob diff| vs sklearn = 0.000e+00`).
- **Notebook 03 — U.S. Unsupervised State Clustering (`notebooks/03-us-union-apprenticeship-clustering.ipynb`, `n = 51` jurisdictions, `p = 6` standardized features, `FY 2014–2021`):**
  - Student `PCA` captures `63.28%` of variance in `PC1+PC2` (`40.67%` + `22.61%`) and `77.33%` in `PC1–PC3` (`2`-component reconstruction MSE `0.3672`), matching `sklearn.decomposition.PCA` to `1.665e-16` EVR max diff and `2.220e-15` projection max diff.
  - Student `KMeans` achieves `20`-seed `ARI = 1.0000` (`silhouette = 0.2688`) at `K = 2` and `ARI = 0.8111 ± 0.1583` (`inertia = 182.170`, `silhouette = 0.2566`, `sk_ARI = 0.9477`) at `K = 3`, before degrading at `K = 4` (`ARI = 0.5959`); sensitivity check including `FY 2011–2021` drops `ARI` to `0.4942`, empirically confirming the `FY 2012–2013` metric-break exclusion; boundary states include `IN` (`sil = -0.1255`) and `NV` (`sil = -0.0938`).
- **Notebook 04 — German Unsupervised Occupation-Tier Clustering (`notebooks/04-bibb-occupation-tier-clustering.ipynb`, `n = 227` occupations aggregated from `1,923` rows, `p = 6` standardized pre-outcome shares):**
  - Student `PCA` captures `72.72%` of variance in `PC1+PC2` (`47.36%` + `25.36%`) and `85.39%` in `PC1–PC3` (`2`-component reconstruction MSE `0.2728`), matching `sklearn.decomposition.PCA` to `3.331e-16` EVR max diff and `1.199e-14` projection max diff.
  - Student `KMeans` achieves `20`-seed `ARI = 0.9579` (`silhouette = 0.3192`, `sk_ARI = 1.0000`) at `K = 3` and `20`-seed `ARI = 0.9425 ± 0.0917` (`inertia = 554.745`, `silhouette = 0.2828`, `min_size = 34`, `sk_ARI = 0.9443`) at `K = 4` (testing Protsch & Solga 2016), separating held-out realized dissolution rates from `34.16%` mean (`34.00%` median) in Tier 0 (lowest schooling, `n = 50`) down to `14.78%` mean (`13.94%` median) in Tier 3 (*Abitur*, `n = 34`), with intermediate female service/office (`27.23%`, `n = 50`) and male craft/industrial (`23.59%`, `n = 93`) tiers; well-sampled sensitivity (`n_state_cells >= 5`, `n = 149`) yields `ARI = 0.5935`.
- **Notebook 05 — BIBB DAZUBI 2025 Nonlinear, Margin, Ensemble & Neural Comparison (`notebooks/05-bibb-nonlinear-and-ensemble-models.ipynb`):**
  - Evaluates `DecisionTreeRegressor`, `LinearSVM`, `KNNRegressor`/`KNNClassifier`, `RandomForestRegressor`/`RandomForestClassifier`, `GradientBoostingRegressor`/`GradientBoostingClassifier`, and `MLPRegressor`/`MLPClassifier` on the same grouped `occupation_name` split with 500-replicate occupation-cluster bootstrap CIs, `oob_score_` and `staged_predict` diagnostics, training-only grouped-CV `k`-sweep and training-loss convergence curves, subgroup (`pdl_sector` / `is_mint`) error slices, and `scikit-learn` differential checks.
- **Notebook 06 — U.S. State Density Clustering (`notebooks/06-us-density-clustering-dbscan.ipynb`, `n = 51`, `FY 2014–2021`):**
  - Student `DBSCAN` matches `sklearn.cluster.DBSCAN` (`ARI = 1.0`) across all 15 `(eps, min_samples)` grid points; at `eps = 1.5, min_samples = 4` it recovers `3` dense core clusters (`21` core, `11` border, `silhouette = 0.2855` on non-noise states, `ARI = 0.8582` vs. `KMeans(K=3)`), flags `19` sparse jurisdictions as noise (`-1`), and reports 90% subsample perturbation `ARI` stability.

## Limitations and monitoring

- **Failure modes & unsupported inputs:**
  - *Small-cell suppression bias:* Rows with `< 20` denominator contracts are suppressed (`*`) upstream, biasing complete-case training toward larger states and larger occupations (Bremen, Saarland, and niche trades are underrepresented).
  - *Multiple-of-3 confidentiality noise:* Small counts (`3–18`) incur up to `±1` rounding error per cell, which can jitter derived shares near the `Q75` classification boundary.
  - *2024 NRW MFA & `lq_method_flag == "E"` anomalies:* Any 2024–2025 comparison must inspect `nrw_part_time_2024_caution` and `lq_method_flag` fallback cells (`120` state rows nationally).
  - *Out-of-scope inputs:* Reject missing/`NaN` features (`*`), out-of-range percentage inputs outside `[0.0, 100.0]` (rejected with HTTP `422` at `/predict`), non-German occupations, mixed `"Insgesamt"` aggregate rows, or post-outcome counts at prediction time.
- **Drift, delayed outcomes, & monitoring:** Annual census lag (reference Dec 31 published ~8–12 months later) creates delayed outcome feedback; input distribution drift checks (`z_score`, quartile `psi`, `out_of_range_rate`, `missing_rate`) are implemented in `dsm_project.monitoring.drift.evaluate_feature_drift`, `POST /monitoring/drift`, and `scripts/check_drift.py`, with incident-response and rollback procedures documented in [`docs/OPERATIONS.md`](OPERATIONS.md).
