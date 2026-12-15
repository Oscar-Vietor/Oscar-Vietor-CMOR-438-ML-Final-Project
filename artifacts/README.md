# Generated artifacts

Training commands write local model bundles beneath this directory (`artifacts/` is ignored by Git except for this README so artifacts are rebuilt reproducibly via `scripts/build_student_artifact.py` or a release/container build rather than committed from one laptop).

## Portable `StudentArtifactBundle` (`artifacts/student-bibb-ridge/`)

Built via `uv run python scripts/build_student_artifact.py` using zero-pickle pure-NumPy serialization (`src/dsm_project/artifacts/student_bundle.py`):

- `manifest.json`: schema version, `model_name`, `task_name`, ordered `feature_names` (6 pre-outcome BIBB DAZUBI entrant shares), train-only `q75_threshold`, `hyperparameters`, `reference_stats` (for `POST /monitoring/drift`), `holdout_metrics`, `data_provenance` (including `is_offline_fixture`), and software versions.
- `weights.npz`: standardized feature scaler (`scaler_mean`, `scaler_scale`) and pure-NumPy estimator parameters/coefficients (no `pickle` or `joblib`).

## Legacy reference bundles

`dsm-project train-example` (`src/dsm_project/artifacts/bundle.py`) writes `model.joblib` + `metadata.json` for the template reference path, and `save_bundle()` refuses to overwrite a directory containing a student `manifest.json`.
