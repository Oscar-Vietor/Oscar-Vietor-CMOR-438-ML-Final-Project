# Operations and Incident Response Runbook

## 1. Service Objectives & Architecture

- **Primary operational role:** Reproducible batch data-pipeline execution (`scripts/pull_*.py`, `scripts/build_*_clean.py`, `scripts/build_bibb_modeling_table.py`), portable student model artifact generation (`scripts/build_student_artifact.py`), bounded FastAPI inference & drift monitoring (`dsm_project.service.app.create_app`, `scripts/serve_api.py`), and batch drift auditing (`scripts/check_drift.py`).
- **Payload & freshness boundaries:**
  - `POST /predict` validates `1` to `1,000` finite numeric feature rows or named records (`extra="forbid"`).
  - `POST /monitoring/drift` evaluates `1` to `5,000` rows against the artifact's training `reference_stats` (`z_score`, `variance_ratio`, `out_of_range_rate`, `missing_rate`, and quartile `psi`).
  - *Freshness cadence:* Upstream official statistical releases update annually (`BLS lu` annual average, `BIBB DAZUBI` & `Destatis 21211` December 31 census, `DOL Apprenticeship` fiscal/program year).

---

## 2. End-to-End Operational Runbook

### A. Build the Portable Student Artifact Bundle

From the repository root:

```bash
# Uses data/local/bibb_dazubi_modeling_table.csv when present,
# falling back automatically to data/fixtures/bibb_dazubi_sample.csv.
uv run python scripts/build_student_artifact.py --output-dir artifacts/student-bibb-ridge
```

This writes two git-ignored files into `artifacts/student-bibb-ridge/`:
- `manifest.json`: schema version (`1`), `model_name`, `feature_names`, train-only `q75_threshold`, `reference_stats` (`mean`, `std`, `min`, `max`, `q25`, `median`, `q75`), `holdout_metrics`, `data_provenance`, and serialized estimator state.
- `weights.npz`: `scaler_mean`, `scaler_scale`, and fitted NumPy parameter arrays.

### B. Start the FastAPI Prediction & Drift Service

```bash
uv run python scripts/serve_api.py --artifact artifacts/student-bibb-ridge --host 127.0.0.1 --port 8000
# Or via package CLI:
uv run dsm-project serve --artifact artifacts/student-bibb-ridge --host 127.0.0.1 --port 8000
```

### C. Query `/health`, `/model`, `/predict`, and `/monitoring/drift`

```bash
# 1. Health & contract check
curl -s http://127.0.0.1:8000/health

# 2. Full artifact manifest
curl -s http://127.0.0.1:8000/model

# 3. Single named-record prediction
curl -s -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"record":{"new_contracts_female_pct":33.8,"new_contracts_foreign_pct":16.4,"new_contracts_no_lower_sec_pct":3.0,"new_contracts_lower_sec_pct":20.5,"new_contracts_intermediate_sec_pct":43.4,"new_contracts_upper_sec_pct":28.0}}'

# 4. Batch drift check against training reference_stats
curl -s -X POST http://127.0.0.1:8000/monitoring/drift \
  -H "Content-Type: application/json" \
  -d '{"rows":[[33.8,16.4,3.0,20.5,43.4,28.0],[40.0,18.0,2.5,19.0,45.0,30.0]]}'
```

### D. Run Batch Drift Checks on CSV Slices

```bash
uv run python scripts/check_drift.py \
  --artifact artifacts/student-bibb-ridge \
  --input-csv data/fixtures/bibb_dazubi_sample.csv \
  --audit-log artifacts/audit.jsonl
```

Exit code is `0` when status is `"ok"` or `"warning"`, and `2` when `"alert"` is triggered.

---

## 3. Logs, Metrics, & Drift Thresholds

- **Service logging (`dsm_project.monitoring.logging.configure_logging`):** Emits structured JSON stdout logs (`request_id`, `model_name`, `row_count`) without exposing raw request payloads or credentials.
- **Audit logging (`dsm_project.monitoring.drift.PredictionAuditLogger`):** Appends structured JSONL summary records (`timestamp`, `event_type`, `request_id`, `model_name`, `row_count`, `high_risk_count`, `mean_predicted_rate_pct`, or `drift_check` `alerts`/`warnings`) to a configurable JSONL path.
- **Drift thresholds (`evaluate_feature_drift`):**
  - `"alert"` if `missing_rate > nan_threshold` (`0.05`), `z_score >= z_threshold` (`2.0`), `psi >= psi_threshold` (`0.20`), or `out_of_range_rate > 0.10`.
  - `"warning"` if any non-zero `missing_rate`, `z_score >= 0.5 * z_threshold`, `psi >= 0.5 * psi_threshold`, or `out_of_range_rate > 0.0`.
  - `"ok"` otherwise.

---

## 4. Alerts, Troubleshooting & Rollback

| Alert / Failure Mode | Signal | Owner | First Diagnostic Check | Likely Cause | Mitigation / Rollback |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Upstream source schema drift | Non-zero exit in `build_*_clean.py` or missing column in `build_bibb_modeling_table.py` | `@Oscar-Vietor` | Inspect workbook/HTML headers vs. `src/dsm_project/data/` | Upstream renamed column or shifted sheet | Update schema matcher cleanly, add regression test, rebuild `data/finalized/` |
| Multiple-of-3 / suppression spike | `non_multiple_of_3_cells > 0` or sudden rise in `*` / `-1` / `suppressed_pii` counts | `@Oscar-Vietor` | Inspect `summary.json` status breakdown | New upstream suppression threshold or reporting anomaly (e.g., NRW 2024 MFA) | Tag caution flag, isolate slice from modeling view, document in `DATASET_CARD.md` |
| HTTP `422` spike on `/predict` | Validation errors on `/predict` | `@Oscar-Vietor` | Compare caller keys/order against `GET /model` `feature_names` | Caller sent `"*"`/`NaN`, missing/unknown keys, or wrong column count | Reject malformed rows cleanly; keep service pinned to validated bundle |
| Feature drift `"alert"` | `scripts/check_drift.py` exit code `2` or `/monitoring/drift` `status == "alert"` | `@Oscar-Vietor` | Inspect `features[col]` (`z_score`, `psi`, `out_of_range_rate`, `missing_rate`) | Cohort demographic shift, uncleaned suppression tokens, or unit mismatch | Audit incoming slice; retrain/re-evaluate candidate bundle on updated census before promotion |
| Missing or corrupt artifact | `FileNotFoundError` or `ValueError` on `create_app` startup | `@Oscar-Vietor` | Check `manifest.json` (`schema_version == 1`) & `weights.npz` | Incomplete build or schema mismatch | Re-run `scripts/build_student_artifact.py` or point `--artifact` to prior verified bundle directory |
