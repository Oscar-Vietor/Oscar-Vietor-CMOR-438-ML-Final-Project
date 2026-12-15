# Data Boundaries & Directory Layout

All large upstream downloads, cleaned tables, and derived modeling views stay **local and git-ignored**. Only reproducible ingestion/cleaning scripts (`scripts/`), package modules (`src/dsm_project/data/`), documentation (`docs/DATASET_CARD.md`), and small structural CI fixtures (`data/fixtures/`) are tracked in Git.

## Directory Responsibilities

| Directory | Git Status | Contents & Role |
| --- | --- | --- |
| `data/raw/` | **Ignored** | Unmodified upstream downloads (`.xlsx`, `.html`, `.txt`, `.csv`) and `provenance.json` with HTTP status, UTC retrieval timestamp, and SHA-256 digests. |
| `data/finalized/` | **Ignored** | Standardized, status-flagged (`*_raw`, `*_status`, `is_total_row`) CSV tables, `summary.json` audit reports, and per-dataset `DATASET_CARD.md` files. |
| `data/local/` | **Ignored** | Task-specific, non-leaking modeling tables (e.g., `data/local/bibb_dazubi_modeling_table.csv` built by `dsm_project.data.bibb_modeling`). |
| `data/fixtures/` | **Tracked** | Small, synthetic/constructed CI-safe structural samples preserving schema, suppression tokens, and edge cases without exposing raw/restricted data. |

## Committed Structural CI Fixtures (`data/fixtures/`)

- `data/fixtures/bls_lu_sample/` — Minimal synthetic BLS `lu` series/observation sample for offline parser and status-flag unit tests (`tests/test_bls_lu.py`).
- `data/fixtures/bibb_modeling_sample/` — Minimal synthetic BIBB DAZUBI state-occupation sample (`bibb_dazubi_states_sample.csv` + `provenance.json`) for offline modeling-view unit tests (`tests/test_bibb_modeling.py`).
- `data/fixtures/bibb_dazubi_sample.csv` — Constructed BIBB DAZUBI `2025` state-occupation modeling-view sample for offline Notebooks 01, 02, 04, and 05 and CI validation (PR `#37`).
- `data/fixtures/us_unions_sample/lu_observations_sample.csv` — Constructed BLS `lu` state-level union density sample for offline Notebooks 03 and 06 CI execution (PR `#37`).
- `data/fixtures/us_apprenticeship_sample/us_apprenticeship_state_panel_sample.csv` — Constructed U.S. DOL Apprenticeship `FY 2014–2021` state-panel sample for offline Notebooks 03 and 06 CI execution (PR `#37`).

## Exact Rebuild Commands

Run from the repository root to re-download raw sources and rebuild `data/finalized/` and `data/local/` locally:

```bash
# 1. U.S. BLS CPS Union Affiliation (lu.*)
uv run python scripts/pull_bls_lu.py
uv run python scripts/build_lu_clean.py

# 2. German BIBB DAZUBI (2025 indicators & KldB crosswalk)
uv run python scripts/pull_bibb_dazubi.py
uv run python scripts/build_bibb_dazubi_clean.py

# 3. German Destatis EVAS 21211 (2013–2025 panels)
uv run python scripts/pull_destatis_21211.py
uv run python scripts/build_destatis_21211_clean.py

# 4. U.S. DOL Registered Apprenticeship & OA Grantee Report
uv run python scripts/pull_us_apprenticeship.py
uv run python scripts/build_us_apprenticeship_clean.py

# 5. Build BIBB DAZUBI non-leaking modeling table (data/local/bibb_dazubi_modeling_table.csv)
uv run python scripts/build_bibb_modeling_table.py
```

See [`docs/DATASET_CARD.md`](../docs/DATASET_CARD.md) for full provenance, licensing, suppression rules, and SHA-256 verification.
