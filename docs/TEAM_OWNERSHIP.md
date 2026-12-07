# Team ownership and integration

## Participants

- `@Oscar-Vietor` (`owv1@rice.edu`) — Solo repository maintainer owning data engineering, modeling architecture, documentation, tests, and operations.

## Shared core

Owned and maintained through branch-based pull-request review with `ruff` and `pytest` gates prior to merging:
- Project architecture, configuration & schema contracts (`src/dsm_project/config.py`, `src/dsm_project/contracts.py`, `src/dsm_project/data/registry.py`, `src/dsm_project/cli.py`).
- Cross-cutting governance docs (`docs/PRODUCT_CONTRACT.md`, `docs/DATASET_CARD.md`, `docs/decisions/0001-project-scope.md`, `docs/COURSE_PACKAGE_PROVENANCE.md`, `GEMINI.md`).
- Core repository tests (`tests/test_repository_contract.py`, `tests/test_configuration_and_data.py`, `tests/test_experiments.py`, `tests/test_artifact_and_service.py`).

## Vertical slices and branch structure

| Slice / Branch | Scientific & engineering scope | Owned interfaces, scripts & tests | Dependencies |
| --- | --- | --- | --- |
| U.S. BLS Union Affiliation (`lu`) | Reproducible BLS CPS `lu` ingestion (`1983–2025`), footnote/suppression preservation (`-`, footnotes `5`, `7`, `11`), total-vs.-component guardrails | `scripts/pull_bls_lu.py`, `scripts/build_lu_clean.py`, `src/dsm_project/data/bls_lu.py`, `data/fixtures/bls_lu_sample/`, `tests/test_bls_lu.py` | Feeds U.S. labor-representation benchmarks and longitudinal series baselines. |
| German BIBB DAZUBI (`team/german-bibb-dazubi`) | 2025 dual-apprenticeship national & state indicator parsing, KldB 2010 crosswalk joins, multiple-of-3 & `<20` `*` suppression auditing, NRW 2024 caution tagging | `scripts/pull_bibb_dazubi.py`, `scripts/build_bibb_dazubi_clean.py`, `src/dsm_project/data/bibb_dazubi.py`, `tests/test_bibb_dazubi.py` | Reuses stdlib `.xlsx` reader (`read_xlsx_sheets`) and `clean_text`; feeds German regression/classification/clustering modeling tables. |
| German Destatis EVAS `21211` (`team/destatis-21211`) | Multi-year (`2013–2025` sector, `2023–2025` state & KldB) Statistische Berichte extraction, BStatG § 16 multiple-of-3 verification, training compensation (`Verguetung`) | `scripts/pull_destatis_21211.py`, `scripts/build_destatis_21211_clean.py`, `src/dsm_project/data/destatis_21211.py`, `tests/test_destatis_21211.py` | Reuses `clean_text` from `bibb_dazubi.py`; complements BIBB DAZUBI with multi-year `2023–2025` state/wage panels. |
| U.S. DOL Apprenticeship (`team/us-apprenticeship`) | DOL ETA historical series (`FY 2001–2021`) + `OA_Grantee_Report_7.11.25.html` JSON parsing, state harmonization, `Joint Labor-Management` flag, `-1` PII suppression handling | `scripts/pull_us_apprenticeship.py`, `scripts/build_us_apprenticeship_clean.py`, `src/dsm_project/data/us_apprenticeship.py`, `tests/test_us_apprenticeship.py` | Reuses `clean_text` (`bibb_dazubi.py`) and `compute_sha256` (`destatis_21211.py`). |
| Modeling views, student algorithms & notebooks (`main` / PRs `#20–#39`, `#57–#61`) | Task-specific non-leaking feature builders, `CSVProjectAdapter` / modeling dataset registration, reviewed student algorithms (`src/dsm_project/algorithms/student/`), 9-step notebooks, `docs/MODEL_CARD.md`, `docs/OPERATIONS.md` | `src/dsm_project/algorithms/`, `notebooks/*.ipynb`, `configs/student.toml`, `docs/MODEL_CARD.md` | Depends on finalized outputs and contracts defined in `ADR 0001` & `PRODUCT_CONTRACT.md`. |

## Integration and conflict history

- **Multi-release Destatis sheet shift & schema reconciliation (`team/destatis-21211`):** Destatis's 2023 Statistical Report (`2110300237005.xlsx`) omitted the `b01` overview and `csv-21211-04` *Lösungsquote* sheet, shifting downstream CSV sheet numbers (`csv-21211-28..58`) relative to the 2024 and 2025 releases (`csv-21211-29..59`). Hardcoding sheet names caused missing/mismatched columns across years; instead, `destatis_21211.py` inspects row-0 header tuples via streaming `iterparse` (`header_schemas=TARGET_SCHEMAS`) and prioritizes later releases deterministically so all three years align cleanly.
- **U.S. DOL historical state & union classification quirks (`team/us-apprenticeship`):** Early DOL ETA pages mixed full state names (including `"District of Colombia"`) with 2019–2021 postal abbreviations (`DC`), included `"Active During Apprentices"` (beginning + new contracts in FY `2012–2013`) under the state active column, and labeled non-union programs `"Employer Only (Non-Joint)"` (which matched a naive `"joint" in category` check). The integration contract enforces explicit `active_metric_definition`, exact state normalization, negative-check ordering for union sponsorship (`"non-joint"`/`"employer only"` before `"joint"`), and `-1 -> suppressed_pii` conversion.

## Maintenance responsibility

- `@Oscar-Vietor` owns defect triage, dependency lock maintenance, test suite verification (`ruff` / `pytest`), and final milestone sign-off across data ingestion, modeling, and documentation.
