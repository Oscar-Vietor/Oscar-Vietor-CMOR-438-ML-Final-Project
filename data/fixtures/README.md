# CI fixtures

Place only small, legally redistributable, non-sensitive test records here.
Fixtures verify schemas, transformations, and failure behavior; they are not
evidence that a model generalizes to the full project population.

- `bls_lu_sample/`: Minimal structural sample of BLS Union (`lu.*`) flat files
  and `provenance.json` used by `tests/test_bls_lu.py`.
- `bibb_modeling_sample/`: Constructed synthetic BIBB DAZUBI state-occupation
  structural sample (`bibb_dazubi_states_sample.csv`) and `provenance.json`
  used to verify `bibb_modeling`, `configs/student.toml.example`, and
  `CSVProjectAdapter` offline in CI.

