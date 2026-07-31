# data/

This directory ships only non-patient artifacts:

- `column_dictionary.csv` — the variable dictionary (names, blocks, dtypes, descriptions).
- `outcome_code_definitions.json` — the ICD-10 code definitions for the outcomes.
- `fpca/` — the fitted fPCA basis (mean curves, component loadings, explained-variance
  diagnostics, and `.npz` bases) estimated on the real training data. These are aggregate
  model artifacts, not patient records.

The real patient-level tables (the landmark table and the vital/lab/diagnosis long files) are
governed by an institutional review board protocol and are **not** included. To exercise the
pipeline end to end without them, generate a structurally analogous synthetic dataset:

    python3 src/00_make_synthetic_data.py

`run_all.sh` does this automatically in synthetic mode (`HAP_RUN_MODE=synthetic`) when
`HAP_DATASET` is unset. The synthetic data preserve
the schema, dtypes, value ranges, and outcome prevalence of the real data but not the
associations between predictors and outcomes; running the pipeline on them will not reproduce
the reported results.
