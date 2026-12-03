# Operations and incident response

## Service objectives

- **Primary operational role:** Reproducible batch data-pipeline execution (`scripts/pull_*.py`, `scripts/build_*_clean.py`), local CLI verification (`dsm-project verify`), and bounded FastAPI batch/single-table inference service (`dsm_project.service.app.create_app`) for analytical evaluation—not high-frequency consumer production serving.
- **Availability, latency, throughput, & freshness:**
  - Local API service (`127.0.0.1:8000`) validates payloads of `1` to `1,000` numeric feature vectors (`PredictionRequest`, `extra="forbid"`).
  - *Freshness cadence:* Upstream official statistical releases update annually (`BLS lu` annual average, `BIBB DAZUBI` & `Destatis 21211` December 31 census, `DOL Apprenticeship` fiscal/program year).
  - *Target p95 latency / uptime SLA:* `TO BE VERIFIED` (measured locally once final student model bundle is promoted).

## Logs and metrics

- **Implemented service logging (`src/dsm_project/service/app.py` & `dsm_project.monitoring.logging.configure_logging`):**
  - Logs structured `prediction completed` events containing `request_id` (UUIDv4), `model_name`, and `row_count`.
  - Input schema violations (`len(row) != len(feature_names)`, unknown JSON fields, >1,000 rows, non-numeric entries) return HTTP `422` via FastAPI/Pydantic validation.
- **Pipeline provenance & data-quality logging:**
  - Raw acquisition scripts (`scripts/pull_*.py`) log exact HTTP status codes, URLs, byte sizes, retrieval timestamps, and SHA-256 digests in `data/raw/*/provenance.json`.
  - Cleaning scripts (`scripts/build_*_clean.py`) log row counts, missingness/suppression status breakdowns (`suppressed_min_cases`, `suppressed_pii`, `not_in_source_table`), and multiple-of-3 rounding audits in `data/finalized/*/summary.json`.
- **Additional runtime monitoring (`TO BE VERIFIED`):** Recording prediction-value quantiles, feature-range/NaN guard failures, delayed annual outcome reconciliation metrics, and automated latency counters remain `TO BE VERIFIED` (never log credentials, `.env` tokens, or sensitive raw microdata).

## Alerts and diagnosis

| Alert condition | Signal & threshold | Owner | First diagnostic check | Likely hypotheses | Escalation / mitigation |
| --- | --- | --- | --- | --- | --- |
| Upstream source schema drift | Non-zero exit or schema validation error in `build_*_clean.py` / `summary.json` | `@Oscar-Vietor` | Inspect workbook/HTML headers against expected schemas in `src/dsm_project/data/` | Upstream renamed column, shifted CSV sheet number (as seen in Destatis 2023), or HTML structure change | Update schema matcher cleanly, add regression fixture test, regenerate `summary.json` |
| Multiple-of-3 / suppression anomaly spike | `non_multiple_of_3_cells > 0` or sudden rise in `*` / `-1` / `suppressed_pii` counts in `summary.json` | `@Oscar-Vietor` | Inspect `summary.json` status breakdown and upstream errata notes | New upstream suppression threshold, revised cells, or regional reporting anomaly (e.g., NRW 2024 MFA) | Tag caution flag, isolate slice from modeling view, document in `DATASET_CARD.md` |
| Prediction API schema / finite check failure | Spike in HTTP `422` or non-finite feature values on `/predict` | `@Oscar-Vietor` | Query `GET /model` metadata and inspect caller feature ordering vs. `metadata["feature_names"]` | Caller passed uncleaned `"*"`/`"NA"` tokens, leaked target column, or mismatched feature order | Reject malformed rows cleanly; keep service pinned to validated bundle |
| Model quality / slice regression (`TO BE VERIFIED`) | Holdout or annual validation metric falls below baseline (`RMSE` / `balanced_accuracy` failure threshold) | `@Oscar-Vietor` | Inspect subgroup metrics by `ausbildungsbereich` / `bundesland` and missingness regime | Temporal/policy shift (e.g., BBiG revision, COVID/shutdown cohort shock) or train/test threshold mismatch | Block bundle promotion; roll back to previous verified artifact |

## Deployment and rollback

- **Artifact boundary (`src/dsm_project/artifacts/`):** Promoted models are saved as self-contained bundles (`estimator.joblib` + JSON metadata containing `model_name`, `feature_names`, `dataset`, and split parameters—never persisted holdout labels).
- **Verification & serving commands:**
  - Package & lint verification: `uv run --no-sync ruff check src tests scripts` and `uv run --no-sync pytest --ignore=tests/test_notebooks.py -q`
  - Pipeline verification: `uv run --no-sync dsm-project --config configs/student.toml verify` (`TO BE VERIFIED` once modeling table & `configs/student.toml` exist)
  - API startup & health check: `uv run --no-sync dsm-project serve --artifact <bundle_dir> --host 127.0.0.1 --port 8000` followed by `GET /health` (`{"status": "ok"}`) and `GET /model`
- **Promotion & rollback procedure (`TO BE VERIFIED`):** Store immutable timestamped/hashed bundle directories locally under git-ignored `artifacts/`; rollback consists of pointing `dsm-project serve --artifact` at the prior verified bundle directory after confirming feature-schema compatibility in `metadata["feature_names"]`.

## Incident record

`TO BE VERIFIED` — No live serving incident has been exercised yet; at least one controlled failure drill (e.g., malformed `/predict` schema payload, missing feature / `"*"` token rejection, or corrupted CSV validation failure) will be executed and recorded here prior to final milestone submission.
