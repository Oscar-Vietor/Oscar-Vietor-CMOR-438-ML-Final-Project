# Operations and Incident Response Runbook

## 1. Service Objectives & Architecture

- **Primary operational role:** Reproducible batch data-pipeline execution (`scripts/pull_*.py`, `scripts/build_*_clean.py`, `scripts/build_bibb_modeling_table.py`), portable student model artifact generation (`scripts/build_student_artifact.py`), bounded FastAPI inference & drift monitoring (`dsm_project.service.app.create_app`, `scripts/serve_api.py`), and batch drift auditing (`scripts/check_drift.py`).
- **Payload & freshness boundaries:**
  - `POST /predict` validates `1` to `1,000` finite numeric feature rows or named records (`extra="forbid"`), enforcing `[0.0, 100.0]` percentage input bounds (HTTP `422` on out-of-range inputs) alongside `[0.0, 100.0]` prediction clipping.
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

Or run the hardened non-root container via Docker Compose:

```bash
docker compose up --build
```

Open `http://localhost:8000/` in a browser for the interactive explorer, and verify service readiness via `curl -s http://localhost:8000/health`. Note that the `Dockerfile` builds `artifacts/student-bibb-ridge` from `data/fixtures/bibb_dazubi_sample.csv` (because `data/local/` is git-ignored), so the containerized service reports `"is_offline_fixture": true` on `GET /health` and displays the `SYNTHETIC FIXTURE` header badge.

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

Exit code is `0` when status is `"ok"` or `"warning"`, and `2` when `"alert"` is triggered. Note that running this command on the full `data/fixtures/bibb_dazubi_sample.csv` against a fixture-trained bundle intentionally returns exit code `2` (`status: "alert"`) because the 3 held-out fixture occupations shift quartiles relative to the 56-row training split (passing only training-split rows returns exit code `0`).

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
| HTTP `422` spike on `/predict` | Validation errors on `/predict` | `@Oscar-Vietor` | Compare caller keys/order and `[0.0, 100.0]` bounds against `GET /model` `feature_names` | Caller sent `"*"`/`NaN`, out-of-range percentages (`< 0` or `> 100`), missing/unknown keys, or wrong column count | Reject malformed rows cleanly; keep service pinned to validated bundle |
| Feature drift `"alert"` | `scripts/check_drift.py` exit code `2` or `/monitoring/drift` `status == "alert"` | `@Oscar-Vietor` | Inspect `features[col]` (`z_score`, `psi`, `out_of_range_rate`, `missing_rate`) | Cohort demographic shift, uncleaned suppression tokens, or unit mismatch | Audit incoming slice; retrain/re-evaluate candidate bundle on updated census before promotion |
| Missing or corrupt artifact | `FileNotFoundError` or `ValueError` on `create_app` startup | `@Oscar-Vietor` | Check `manifest.json` (`schema_version == 1`) & `weights.npz` | Incomplete build or schema mismatch | Re-run `scripts/build_student_artifact.py` or point `--artifact` to prior verified bundle directory |

---

## 5. Reproducible Incident Exercise & Post-Incident Review (PIR)

To verify monitoring, validation, and recovery end-to-end without modifying tracked data files, run the deterministic incident drill:

```bash
uv run python scripts/simulate_incident.py
```

The drill builds a temporary `StudentArtifactBundle` (`ridge_regression`), verifies a healthy baseline (`status == "ok"`), injects an uncleaned `null`/suppressed `/predict` payload (expecting HTTP `422`) plus a shifted/missingness-heavy batch to `POST /monitoring/drift` (expecting `status == "alert"` across all 6 features and JSONL audit log persistence), and verifies clean recovery (`status == "ok"`).

### Post-Incident Review: Drill `PIR-2026-12-07` (Upstream Suppression & Cohort Shift)

#### Summary
- **UTC start and end:** `2026-12-07T18:10:00Z` – `2026-12-07T18:10:05Z` (controlled drill via `scripts/simulate_incident.py`).
- **Client-visible symptom:** Incoming `/predict` requests containing uncleaned `null` values fail with HTTP `422` (`Input should be a valid number`), and `/monitoring/drift` transitions from `"ok"` to `"alert"`.
- **Impact and scope:** All 6 pre-outcome BIBB features (`new_contracts_female_pct`, `new_contracts_foreign_pct`, `new_contracts_no_lower_sec_pct`, `new_contracts_lower_sec_pct`, `new_contracts_intermediate_sec_pct`, `new_contracts_upper_sec_pct`) exceed alert thresholds (`z_score >= 2.0`, `psi >= 0.20`, and `missing_rate > 0.05` on `new_contracts_foreign_pct`); healthy cohorts remain unaffected once the corrupted slice is isolated.
- **Detection source:** `POST /monitoring/drift` (`evaluate_feature_drift`) and `PredictionAuditLogger` JSONL audit stream (`audit.jsonl`).
- **Mitigation:** Reject uncleaned `null`/`NaN` rows at the Pydantic API boundary (`422`), quarantine the shifted/suppressed upstream slice, and verify `GET /health` + clean-slice `/monitoring/drift` (`"ok"`).

#### Timeline
- `T+0s`: Baseline `POST /predict` (`200`) and `POST /monitoring/drift` (`status: "ok"`) recorded in `audit.jsonl` (`@Oscar-Vietor`).
- `T+1s`: Malformed `/predict` payload (`null` in `new_contracts_foreign_pct`) rejected with HTTP `422`; shifted batch with `25%` missingness on `new_contracts_foreign_pct` and `+35 pp` shifts triggers `POST /monitoring/drift` `status: "alert"` (`@Oscar-Vietor`).
- `T+2s`: Corrupted slice isolated; `GET /health` confirms pinned `ridge_regression` bundle (`schema_version == 1`), and clean post-mitigation batch returns `status: "ok"` (`@Oscar-Vietor`).

#### Technical cause
- Upstream suppression tokens (`"*"` converted to `null`) and extreme demographic/schooling composition shifts violated the pre-outcome finite-number and training-distribution assumptions recorded in `manifest.json["reference_stats"]`.

#### Evidence
- **Metric or alert that established scope:** `POST /monitoring/drift` returned `"status": "alert"` with all 6 features listed in `"alerts"`.
- **Trace that localized the operation:** `bad_predict_status == 422` on `/predict` followed by `incident_drift_status == "alert"` on `/monitoring/drift`.
- **Structured event that explained the failure:** `audit.jsonl` (`audit_record_count == 4`) logged `prediction`, `drift_check` (`"ok"`), `drift_check` (`"alert"`), and `drift_check` (`"ok"`).
- **Data/model/outcome evidence:** `manifest.json["reference_stats"]` quartiles vs. injected batch (`missing_rate = 0.25 > 0.05` on `new_contracts_foreign_pct` and `out_of_range_rate > 0.10`).
- **Competing hypothesis rejected:** *Corrupt model bundle or scaler weights* — rejected because `GET /health` returned `"status": "ok"` (`schema_version == 1`) and the clean recovery slice scored `"ok"` without rebuilding or rolling back the bundle.

#### Recovery and verification
- Reversible mitigation: isolate the corrupted upstream CSV/batch and keep the service pinned to the validated `StudentArtifactBundle` (or roll back `--artifact` to the prior verified bundle directory if census drift is genuine).
- Verification: `uv run python scripts/simulate_incident.py` exits `0` with `recovery_drift_status == "ok"` and `tests/test_monitoring.py::test_simulate_incident_drill_reproduces_alert_and_recovery` passes in CI.

#### Follow-up actions

| Action | Owner | Due date | Verification |
| :--- | :--- | :--- | :--- |
| Enforce `build_bibb_modeling_table.py` suppression filter before any batch scoring | `@Oscar-Vietor` | `2026-12-07` | `tests/test_bibb_modeling.py` |
| Run `scripts/check_drift.py --audit-log` on every new annual BIBB census drop | `@Oscar-Vietor` | Annual release | `tests/test_monitoring.py::test_check_drift_cli_exit_codes` |
| Keep `scripts/simulate_incident.py` covered in `pytest` | `@Oscar-Vietor` | `2026-12-07` | `tests/test_monitoring.py::test_simulate_incident_drill_reproduces_alert_and_recovery` |
