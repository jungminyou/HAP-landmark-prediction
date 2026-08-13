# Changelog

## Journal transition and CV-selection transparency (peer-review revision 6)

Prepared for submission to BMC Geriatrics; no analysis or numerical change.

### Added
- **`results/cv_selection_full.csv`** — the full 5-configuration training-set cross-validation
  ranking (out-of-fold AUROC and AP) per outcome, written by `02_nested_cv_selection.py`. The
  selected/runner-up values match `results/selected_config.json` unchanged; the file backs the
  new appendix table reporting all cross-validation AUROCs (Additional file 4, Table S4).

### Changed
- **`src/02_nested_cv_selection.py`** — now persists the full CV ranking (previously only the
  winner and runner-up were written to `selected_config.json`; the full ranking was printed to
  the console only). Selection logic is untouched.
- **`figures/jmir_1200px/` renamed to `figures/submission_1200px/`** — journal-neutral name for
  the 1200 px derivative figures. `figure_manifest.json` keys and paths, `check_repo.py`, and
  `README.md` updated; file hashes are unchanged and the manifest check passes.
- **`src/10_figure4_shap.py`** — comment wording made journal-neutral.

Historical entries below retain their original wording, including references to the earlier
JMIR submission, as an accurate record of past revisions.

## Submission polish (peer-review revision 5)

Release-hygiene cleanup for the JMIR submission; no analysis or numerical change.

### Removed
- **`results/diagnostics/deprecated_p_values.csv`** — removed from the archive to avoid any
  impression that P values are reported. The manuscript summarizes model comparisons only by
  whether the paired patient-cluster 95% CI includes zero. `04_cluster_bootstrap.py` still
  computes these tail areas for the code audit, `results/diagnostics/README.txt` explains they are
  not used, and `.gitignore` now blocks the file from re-entering the repository.
- **`.pytest_cache/` and all `__pycache__/`** — local build artefacts, not part of the release.

### Changed
- **`src/10_figure4_shap.py`** — docstring wording "Each figure" → "Each panel" (Figure 4 is one
  composite figure with three panels), matching the manuscript caption.

## Submission polish (peer-review revision 4)

Documentation and naming clarity for the JMIR submission; no analysis or numerical change.

### Changed
- **`src/05_ap_brier_ci.py` renamed to `src/05_average_precision_brier_ci.py`** to remove any
  AUPRC/AP naming ambiguity (the metric is non-interpolated average precision). References in
  `README.md` and `run_all.sh` updated.
- **`README.md`** — added an explicit note that Figure 4 explains each *selected* model directly,
  using TreeSHAP for the tree-ensemble outcomes (AKI, septic shock) and an exact
  `shap.LinearExplainer` on the fitted coefficients for the composite (logistic regression), with
  no tree-based surrogate.

## Release hygiene: real-data objects, no per-row artefacts (peer-review revision 3)

A reviewer found that the public archive mixed canonical paper outputs with artefacts left over
from synthetic test runs (a synthetic-schema `shock` model, per-patient prediction CSVs). Those
were synthetic-run residue, not a methods problem, but they conflicted with the Data Availability
statement and could not reproduce Table 2. All exported objects were regenerated from a single
real-data run and the per-row artefacts removed.

### Changed
- **`models/shock_*`** — re-exported from the real data (was a synthetic-schema object with
  `nursing_item_01..38`); now carries the real nursing variable names. AKI and composite objects
  re-exported in the same run so all three share one provenance.
- **`models/{outcome}_calibrator.json`**, **`results/oof_calibrators/*`** — regenerated so the
  released calibrator is byte-identical to the out-of-fold calibrator behind Table 4 (training
  rows AKI 3992, shock 2378, composite 2214, matching the manuscript).
- **`models/MODEL_CARD.md`** — added a Provenance section (single real-data run, training sizes,
  calibrator identity, synthetic generator vs shipped CSVs).
- **`data/README.md`** — fixed the generator path (`src/00_make_synthetic_data.py`, not `code/`).

### Removed
- **`results/three_model_preds_*` and `three_model_trainpreds_*`** — per-patient predictions are
  not part of the release (only aggregate result tables). `.gitignore` already blocks them.

### Added checks (`src/check_repo.py`)
- each exported model object is from a real-data run (no `nursing_item_*` synthetic schema);
- each `models/{outcome}_calibrator.json` is byte-identical to its `results/oof_calibrators/`
  counterpart.

---

## Composite SHAP: direct explanation of the selected logistic model (peer-review revision 2)

The composite outcome's selected model is logistic regression. Figure 4C and the composite
attribution percentages were previously computed with an XGBoost surrogate on the same
feature set, because TreeSHAP requires a tree ensemble. A reviewer noted that agreement of
coefficient signs does not guarantee that feature ranking, attribution magnitude, or block
share match the selected model. We therefore now explain the selected logistic model
**directly** with `shap.LinearExplainer` on its fitted standardized coefficients (exact,
additive on the log-odds scale); no tree-based surrogate is used for any figure.

### Impact (real-data re-run)
Explaining the selected model directly changed the composite attribution substantially:

| block | XGBoost surrogate (old) | LinearExplainer, selected model (new) |
|---|---|---|
| vital trajectory | 48.7% | 31.7% |
| laboratory | 38.1% | 33.3% |
| nursing | 12.3% | 33.2% |
| demographics | 0.8% | 1.7% |

The nursing block's share rose from 12.3% to 33.2%, and a documented history of hypertension
(4.6%) and weight change (3.8%) became leading features — confirming the reviewer's point that
surrogate magnitudes should not be read as the selected model's own. AKI and septic shock are
unchanged (their selected models are XGBoost, still explained with exact TreeSHAP).

### Changed
- **`src/10_figure4_shap.py`** — added `logistic_shap()` (LinearExplainer with the modern
  masker API, falling back to the older keyword on shap < the masker release) and routes each
  outcome to TreeSHAP or LinearExplainer by its selected algorithm.
- **`results/shap_feature_importance.csv`**, **`results/CANONICAL_VALUES.json`** (composite rows),
  **`figures/Figure4C_SHAP_composite.{png,pdf}`** — regenerated on the real data.

### Verification
Re-running the full pipeline on the real data reproduced the published quantities exactly where
they should be unchanged: censoring 31.8%/43.0%/31.1%, fPCA PC1-3 86.4-93.1% (PC1 72.9-82.7%),
and the septic-shock/AKI SHAP shares (e.g. septic-shock SBP fPCA1 10.7%, trajectory block 47.8%).

---

## Reproducibility hardening (peer-review revision)

Added a test and CI layer and closed the gaps a reviewer flagged. **No analysis logic or
result table was changed**; the pipeline that produced `results/` is unchanged. The additions
make it harder for the code, the released artefacts and the manuscript text to drift apart.

### Added
- **`tests/`** — data-free `pytest` suite (21 tests) covering the strictly-future landmark
  label, the causal fPCA curve and deterministic SVD signs, the physiological vital-sign range
  filter, and `config.py` self-consistency. See `tests/README.md`.
- **`.github/workflows/ci.yml`** — CI running `compileall`, `pytest` and `check_repo.py` on
  Python 3.11 and 3.12.
- **`.gitignore`** — blocks every patient-level artefact (source/intermediate landmark tables,
  per-patient predictions, raw vitals/labs extracts) from being committed. `check_repo.py`
  section 5 already enforced this against git; the file makes the intent explicit.
- **`check_repo.py`** — two new checks:
  - fPCA explained-variance diagnostics stay in the reported bands (PC1 73–83%, PC1-3 86–93%);
  - recalibrated decision-curve net benefit is positive only over a low-threshold band, not the
    whole 0.02–0.40 range (guards against the DCA overstatement corrected in the manuscript).

### Changed
- **`run_all.sh`** — the final `check_repo.py` call is now a gate: on a real-data run it must
  pass (removed the unconditional `|| true`). Set `HAP_ALLOW_CHECK_FAIL=1` to downgrade it to a
  warning. On a synthetic run `check_repo.py` still exits 0 because it skips the numeric
  comparisons by design.
- **`requirements.txt`** — added `pytest` (testing only; the pinned analysis versions are
  unchanged).
- **`README.md`** — new "Tests and consistency checks" section; repository layout and code
  notes updated to describe the gate and the fPCA-diagnostics check.

### Context
These changes accompany a manuscript consistency revision in which the decision-curve net-benefit
statements and the fPCA explained-variance figures in the text were corrected to match the
released `results/dca_oof_curves.csv` and `data/fpca/fpca_basis_diagnostics.csv`. The new
automated checks pin those same quantities so the agreement is maintained going forward.
