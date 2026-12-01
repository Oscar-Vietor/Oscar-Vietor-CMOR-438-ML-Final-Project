# CMOR 438 / INDE 577 Final Project Rules

## Folder Boundaries
- **Active Workspace (Read/Write):** `Oscar-Vietor-CMOR-438-ML-Final-Project`. Put all code, notebooks, tests, and documentation here.
- **Reference Workspace (STRICTLY READ-ONLY):** `../course-materials`. NEVER edit, delete, or commit anything in this folder. Only read it to check course guidelines, templates, and shared algorithms.

## Project Topic
- Focus: Empirical machine learning analysis of unions and apprenticeship programs (US and/or Germany).

## Syllabus & Architecture Requirements
- **Package-First Rule:** Put all reusable data loaders, ML algorithms (at least two), and evaluation metrics inside `src/dsm_project/`. Notebooks may only import from `dsm_project`, run experiments, and display plots/analysis.
- **Unit Testing:** Every function or class added to `src/dsm_project/` must have a matching `pytest` unit test in `tests/`.
- **Notebook Standard:** Follow the 9-step case-study narrative arc (question, data source/license, data audit, purposeful visuals, method/math, package import, evaluation/baselines, failure modes, bounded conclusions).
- **Documentation:** Maintain a clear `README.md`, inline code comments, Markdown notebook explanations, and required course docs (Product Contract, Dataset Card, Model Card, and Course Package Provenance).
- **Secrets & Data:** Never commit API keys, `.env` files, or massive raw datasets. Clear notebook outputs before committing unless explicitly asked to keep them rendered.

## Git Commit & Push Workflow
- After completing any logical unit of work, run `pytest` (once tests exist) to verify everything passes.
- Stage only relevant files inside `Oscar-Vietor-CMOR-438-ML-Final-Project`.
- Write a concise, descriptive commit message explaining what changed and why.
- Push to GitHub (`git push`). Never run `git push --force` and never commit inside `../course-materials`.
