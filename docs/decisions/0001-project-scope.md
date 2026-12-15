# ADR 0001: Project scope

- Status: accepted
- Date: 2026-11-30

## Context

Our CMOR 438 / INDE 577 project empirically investigates labor-market training, apprenticeship completion/dissolution, and collective labor representation across two distinct institutional settings:
1. **United States:** BLS Current Population Survey (CPS) union affiliation/earnings series (`us_unions`) and U.S. DOL Registered Apprenticeship annual statistics & Office of Apprenticeship grantee cohorts (`us_apprenticeship`).
2. **Germany:** BIBB *Datensystem Auszubildende* (`de_bibb_dazubi`) dual-apprenticeship indicators and Destatis *Berufsbildungsstatistik* (`de_destatis_21211`).

During raw-data inspection and pipeline construction, four structural hazards emerged that would invalidate downstream statistical modeling if left informal:
- Each cleaned dataset embeds macro aggregate/total rows (`"Insgesamt"`, `0000`/`00`/`0` codes, `"Grand Total"`, `"National Programs"`) alongside component occupation/state/demographic slices.
- Each dataset mixes units and accounting scopes (counts vs. rates vs. USD/EUR compensation; U.S. Federal/RAPIDS workload vs. national totals vs. USMAP military; FY `2012–2013` state *"Active During"* vs. year-end stock).
- Public administrative disclosures enforce statutory suppression and confidentiality rounding (German multiples of 3 and `<20` `"*"` suppression; BLS `"-"` suppression; U.S. DOL Grantee `-1` PII sentinel).
- Cross-country variables share surface vocabulary ("apprenticeship", "completion", "union/joint sponsorship") while measuring fundamentally different legal constructs, sampling frames, and occupational taxonomies (KldB 2010 vs. CPS/O*NET).

## Decision

1. **Package-first cleaning & auditability:** All reusable ingestion, parsing, status-flagging, and validation logic lives under `src/dsm_project/data/` (`bls_lu.py`, `bibb_dazubi.py`, `destatis_21211.py`, `us_apprenticeship.py`) with offline synthetic unit tests in `tests/`. Notebooks may only import from `dsm_project`, run controlled experiments, and plot diagnostics.
2. **Git-ignored large/local data boundaries:** `data/raw/`, `data/local/`, `data/finalized/`, `.env`, and `configs/student.toml` remain strictly local and git-ignored. Provenance (`provenance.json`, `summary.json` with SHA-256 digests) and per-dataset `DATASET_CARD.md` documentation capture exact local build state; CI tests rely solely on committed structural fixtures (`data/fixtures/`) and in-memory synthetic inputs.
3. **Mandatory hierarchy & unit segregation before modeling:**
   - Every modeling dataframe must filter `~is_total_row` (`"Insgesamt"`, `"Grand Total"`, `"National Programs"`, `"Total"`) and restrict to a single coherent `series_scope` (`national_total` vs. `federal_workload_rapids` vs. `usmap_military`) and `(tdata_code, pcts_code, earn_code)` unit before feature matrix construction.
   - Cross-country comparative analysis happens at the interpretation/normalized-rate synthesis layer (`Germany` in Notebooks 01, 02, 04, and 05 vs. `U.S.` restricted to `FY 2014–2021` in Notebooks 03 and 06, evaluated with separate country-specific models and matched institutional narratives), **never** by concatenating U.S. and German observations into one pooled feature matrix or cross-imputing labels.
4. **Leakage & temporal cutoff enforcement:**
   - Models predicting dissolution rates (`early_termination_rate_lq_pct`, `loesungsquote_pct`), exam pass rates, or completion ratios must exclude contemporaneous numerators/denominators (`early_terminations_total`, `loesungen`, `bestandene_pruefungen`, `completers`, etc.) and any deterministic transform computed at target time `t`.
   - Time-series datasets enforce strict chronological forward splits (`train <= t_train < val <= t_val < frozen_test`). Cross-sectional `2025` German `Bundesland × occupation` modeling enforces grouped splits (`kldb2010_5_code` / `occupation_name` or `bundesland`) so identical occupations or target thresholds never leak from test into development.
5. **Explicit suppression & anomaly preservation:** No silent zero-imputation or dropping of status codes without audit logging; preserve `*_raw`, `*_status`, BIBB `nrw_part_time_2024_caution`, BLS footnotes (`5`, `7`, `11`), Destatis `*_mult3`, and DOL `active_metric_definition` / `-1` (`suppressed_pii`) guards across modeling tables.

## Alternatives considered

- **Ad-hoc notebook cleaning directly from `.xlsx` / `.html` / `.txt` downloads:** Rejected because it duplicates fragile parsing logic, risks silent coercion of suppression tokens (`"-"`, `"*"`, `"."`, `"X"`, `-1`), and violates the course Package-First rule.
- **Pooled U.S.–Germany joint regression/clustering table:** Rejected because U.S. CPS `lu`, DOL RAPIDS/SAA, and German BBiG/HwO registers differ in observational units, privacy rounding, and legal scope; pooling would produce spurious country-dummy separations rather than valid inference.
- **Dropping all suppressed or anomaly-flagged rows globally before release:** Rejected in the finalized cleaning stage because losing `"*"` (`<20` denominator) or `suppressed_pii` flags silently hides small-cell selection bias; filtering occurs explicitly per task pipeline instead.

## Consequences

- **Benefits:** Strong statistical hygiene against total-row double-counting, target transform leakage, silent suppression coercion (`-1`), and ecological/cross-country fallacies; full CI reproducibility without committing >100 MB of upstream binaries.
- **Costs & follow-up work:** Supervised/unsupervised experiments require a lightweight task-specific modeling-view builder (creating a single unique `observation_id`, binarized classification tier thresholds fit strictly on train folds, and pre-filtered leaf subsets) to plug cleanly into `CSVProjectAdapter` or a dedicated multi-table project adapter in `src/dsm_project/data/registry.py`.
- **Revisit triggers:** Would be revisited only if authenticated microdata access (e.g., GENESIS-Online table exports or restricted RAPIDS micro-records under § 16(6) BStatG / DOL data-use agreements) were obtained, or if FY 2022–2025 U.S. state-level CSV exports became directly downloadable via `apprenticeship.gov`.
