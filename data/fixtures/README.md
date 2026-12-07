# CI fixtures

Place only small, legally redistributable, non-sensitive test records here.
Fixtures verify schemas, transformations, and failure behavior; they are not
evidence that a model generalizes to the full project population.

- `bibb_dazubi_sample.csv`: Compact 80-row BIBB DAZUBI 2025 modeling-table fixture
  used by Notebooks 01, 02, 04, and 05, `scripts/build_student_artifact.py`, and
  `Dockerfile` when `data/local/bibb_dazubi_modeling_table.csv` is absent.
- `bibb_modeling_sample/`: Constructed synthetic BIBB DAZUBI state-occupation
  structural sample (`bibb_dazubi_states_sample.csv`) and `provenance.json`
  used to verify `bibb_modeling`, `configs/student.toml.example`, and
  `CSVProjectAdapter` offline in CI.
- `bls_lu_sample/`: Minimal structural sample of BLS Union (`lu.*`) flat files
  and `provenance.json` used by `tests/test_bls_lu.py`.
- `us_apprenticeship_sample/`: Minimal U.S. DOL Apprenticeship state-panel
  sample (`us_apprenticeship_state_panel_sample.csv`) used by Notebooks 03 and
  06 when `data/finalized/us_apprenticeship/` is absent.
- `us_unions_sample/`: Minimal BLS Union observations sample
  (`lu_observations_sample.csv`) used by Notebooks 03 and 06 when
  `data/finalized/us_unions/` is absent.

