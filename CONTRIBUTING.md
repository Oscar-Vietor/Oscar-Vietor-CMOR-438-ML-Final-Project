# Contributing

Use one issue and one branch for one coherent change in `Oscar-Vietor-CMOR-438-ML-Final-Project`. A pull request must state the user or scientific need, mathematical contract, files changed, verification evidence, data implications (BIBB/Destatis Germany vs. BLS/DOL U.S. non-pooling), and known limitations.

Before requesting review, run:

```bash
uv run ruff check src tests scripts notebooks
uv run ruff format --check src tests scripts notebooks
uv run pytest -q
uv build
```

Reviewers should examine scientific meaning, data leakage, mathematical correctness, interface behavior, failure cases, reproducibility, security, and operational consequences—not merely whether the code runs.

Never include grades, student IDs, accommodations, credentials, private data, or restricted research material in issues, commits, logs, or pull requests. Keep all code cell outputs cleared (`outputs: []`, `execution_count: null`) in `notebooks/00`–`06` per `docs/NOTEBOOK_CASE_STUDY_STANDARD.md`.

## Student algorithm & data changes

An algorithm pull request must add or update pure-NumPy code (zero `sklearn` imports) under `src/dsm_project/algorithms/student/`, register the implementation explicitly in `src/dsm_project/algorithms/registry.py` (`STUDENT_ALGORITHMS`), and add unit + differential tests under `tests/`. Reusable data loaders and modeling-view builders belong under `src/dsm_project/data/` rather than notebook-only cells. A wrapper that only instantiates a `scikit-learn` estimator is a reference adapter, not a student-authored algorithm.
