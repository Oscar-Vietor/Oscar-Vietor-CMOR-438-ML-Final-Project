# Project checklist

## Required replacements

- [x] Replace the template title and description with the product identity.
- [x] Identify intended users, supported decisions, and prohibited uses.
- [x] Complete the dataset card and product contract.
- [x] Replace the example dataset configuration with project data adapters.
- [x] Define at least one regression, one classification, and one unsupervised
      or representation-learning task when the domain supports them.
- [x] Explain every algorithm exclusion or incompatibility.
- [x] Define leakage-resistant development and final-evaluation boundaries.
- [x] Record individual and shared team ownership.

## Required implementation

- [x] Course algorithms are student-authored under
      `src/dsm_project/algorithms/student/` and entered through the registry.
- [x] Each student algorithm is compared against an analytic result, a trusted
      reference implementation, or both; agreement is tested, not assumed.
- [x] Reusable data, feature, experiment, evaluation, and service code is in
      `src/dsm_project/`.
- [x] Every applicable course algorithm runs through a documented interface.
- [x] Trusted-library references are visibly distinguished from student code
      in source, results, notebooks, and the final presentation.
- [x] Training emits a versioned artifact with configuration and provenance.
- [x] The API validates inputs and reports model identity.
- [x] The user-facing interface answers a defined user need.
- [x] Structured logs and operational metrics support failure diagnosis.

## Required evidence

- [x] Every project notebook tells one coherent, self-contained story about an
      algorithm or justified mixture of algorithms on the chosen data.
- [x] Every **STUDENT WORK** prompt from the guided template has been replaced
      with domain-specific reasoning, code, evidence, and conclusions.
- [x] Student notebooks under `notebooks/` follow the case-study standard and
      call reusable project-package code on the configured dataset.
- [x] Each method report includes purposeful exploration, mathematical
      exposition, a baseline or trusted comparison, diagnostics, and limits.
- [x] Unit, property, differential, integration, API, and system tests cover
      relevant risks.
- [x] Example and project notebooks restart and run from top to bottom.
- [x] CI passes from a clean clone.
- [x] Model-selection evidence retains losing candidates and baselines.
- [x] Final-test evidence is produced only after selection is frozen.
- [x] Limitations, responsible use, rollback, and incident response are written.
- [x] The final release identifies source, data, configuration, and model versions.
