# Landmark dynamic prediction of septic shock, AKI and their composite in older adults with hospital-acquired pneumonia

Analysis code, fitted model objects and result tables for the manuscript submitted to the
*Journal of Medical Internet Research*.

The study asks three questions, in parallel, for three complications of hospital-acquired
pneumonia (HAP) in patients aged 65 or older:

1. Can day-by-day risk be predicted from routinely collected vital signs, blood counts and
   nursing assessments?
2. Does encoding the vital-sign history as a cumulative functional-PCA (fPCA) trajectory beat a
   same-day summary of the same signals?
3. Do gradient-boosted trees or a recurrent network beat regularized logistic regression?

**The short answers: moderately; no clearly; no.** The most consequential finding is
methodological, and is described below.

---

## The finding you should not miss

The source landmark table gives every patient a complete day-0-to-day-27 grid, whether or not
they were still in hospital. Discharge, death and transfer dates are **not** in the extract. A
patient discharged on day 10 therefore still receives landmark rows for days 11–27, and those
rows get labelled *negative* simply because no outcome code appears.

They are not negatives. They are person-days on which **nobody was looking**.

`00d_observation_censor.py` reconstructs a patient-specific observation endpoint from the
clinical record (last vital sign, last laboratory result, last coded diagnosis, or the patient's
own outcome day) and **censors** any landmark row whose 3-day horizon runs past it.

|              | person-days    | censored | positives lost | event rate      |
| ------------ | -------------- | -------- | -------------- | --------------- |
| Septic shock | 5033 → 3431   | 31.8 %   | **0**    | 8.1 % → 11.9 % |
| AKI          | 10 032 → 5714 | 43.0 %   | **0**    | 1.4 % → 2.4 %  |
| Composite    | 4566 → 3144   | 31.1 %   | **0**    | 8.4 % → 12.2 % |

Censoring removes **no positive landmark day at all** — only unobserved negatives. And it
*lowers* apparent discrimination:

| outcome      | uncensored AUROC | censored (primary) | Δ      |
| ------------ | ---------------- | ------------------ | ------- |
| Septic shock | 0.808            | **0.754**    | −0.054 |
| Composite    | 0.875            | **0.765**    | −0.110 |
| AKI          | 0.761            | **0.772**    | +0.011  |

A landmark design that carries patients forward past the end of their record inflates apparent
performance for the two hemodynamically driven outcomes. The censored numbers are the primary
analysis; the uncensored ones are reported as a sensitivity analysis.

---

## Headline results (observation-censored, primary)

Configuration selected by 5-fold patient-level cross-validation **within the training partition
only**. No tie-break rule: the highest CV-OOF AUROC wins, and the runner-up margin is recorded
in `results/selected_config.json`.

| outcome      | selected              | CV-OOF (margin) | test AUROC | AP    | Brier |
| ------------ | --------------------- | --------------- | ---------- | ----- | ----- |
| AKI          | Summary / XGBoost     | 0.640 (+0.049)  | 0.772      | 0.088 | 0.041 |
| Septic shock | Trajectory / XGBoost  | 0.787 (+0.003)  | 0.754      | 0.302 | 0.166 |
| Composite    | Trajectory / Logistic | 0.762 (+0.000)  | 0.765      | 0.288 | 0.178 |

**None of the nine comparisons between the selected configuration and the other non-LSTM
configurations had a paired 95% CI excluding zero on the held-out data.** At this sample size the
choice of representation and model class is not resolvable, and we report it as such rather than
as a finding. The LSTM ranked last
for every outcome and was never selected.

---

## Quick start (no data required)

```bash
pip install -r requirements.txt
HAP_RUN_MODE=synthetic ./run_all.sh
```

`run_all.sh` requires an explicit `HAP_RUN_MODE` (`synthetic` or `real`) and exits if it is
unset, so a synthetic run can never be mistaken for a real one. In `synthetic` mode with no
`HAP_DATASET` set, the pipeline generates a synthetic dataset with the same schema and runs end
to end — `00` through `12`, including figures and model export. It verifies that the code
executes; **the numbers it produces are meaningless by design** (the synthetic data preserve
marginal distributions, not the associations between predictors and outcomes).

**Synthetic-mode limitation.** The synthetic generator produces the landmark table and the
vital-sign files but not synthetic laboratory or diagnosis long files. The observation-endpoint
reconstruction in `00d_observation_censor.py` therefore runs in synthetic mode without the
lab/diagnosis inputs (it prints that they are absent and skips them), so the *full* real-mode
endpoint path — which folds in the last lab and diagnosis day — is exercised only on the real
data. In real mode all five inputs are required and the complete endpoint path runs.

## Tests and consistency checks

Two independent layers guard the results, both runnable without patient data:

```bash
pytest -q                 # unit tests: label logic, causal fPCA, vital bounds, config
python3 src/check_repo.py # released artefacts: result tables, model objects, fPCA + DCA
```

- **`pytest`** exercises the *logic* on tiny in-memory inputs (see `tests/README.md`): the
  strictly-future landmark label `(event > t) & (event <= t+3)`, the causal fPCA curve and its
  deterministic SVD signs, the physiological vital-sign range filter, and `config.py`
  self-consistency.
- **`check_repo.py`** validates the *committed artefacts*: `config.BEST_CONFIG` matches the CV
  winner, one canonical AP/Brier per cell, the exported models expect 101/116 features with no
  bookkeeping columns, the fPCA explained-variance diagnostics stay in the reported bands
  (PC1 73–83%, PC1-3 86–93%), the recalibrated decision-curve net benefit is positive only over
  a low-threshold band (not the whole 0.02–0.40 range), and no patient-level file is tracked by
  git. It exits non-zero on any failure.

Both run automatically in CI (`.github/workflows/ci.yml`) on Python 3.11 and 3.12. On a
synthetic checkout the numeric comparisons in `check_repo.py` are skipped automatically, so the
suite is green in both situations. `run_all.sh` also runs `check_repo.py` as a gate at the end
of a real-data run (set `HAP_ALLOW_CHECK_FAIL=1` to downgrade it to a warning).

## Reproducing the published results

Requires approved access to the source data under the governing IRB protocol.

```bash
export HAP_RUN_MODE=real
export HAP_DATASET=/path/to/landmark_timevarying_dataset.csv
export HAP_VITALS=/path/to/vitals_daily_summary_long.csv
export HAP_VITALS_HIGHRES=/path/to/vitals_highres_long_minus14_to_30.csv
export HAP_LABS=/path/to/labs_daily_summary_long.csv
export HAP_DX=/path/to/diagnoses_long_minus14_to_30.csv
./run_all.sh
```

---

## Pipeline

| step   | script                               | what it does                                                     |
| ------ | ------------------------------------ | ---------------------------------------------------------------- |
| 00     | `00_make_synthetic_data.py`        | synthetic stand-in dataset (skipped if`HAP_DATASET` is set)    |
| 00a    | `00a_dedup_landmark.py`            | removes 648 byte-identical duplicate landmark rows               |
| 00c    | `00c_extend_grid.py`               | extends the grid from day 25 to**day 27** (see below)      |
| 00d    | `00d_observation_censor.py`        | **censors landmark rows whose horizon was never observed** |
| 00b    | `00b_build_fpca.py`                | fPCA basis + the per-outcome modelling tables                    |
| 01     | `01_train_three_models.py`         | fits all 5 configurations × 3 outcomes                          |
| 02     | `02_nested_cv_selection.py`        | selects one configuration per outcome, training set only         |
| 03     | `03_recalibration_oof.py`          | out-of-fold Platt / isotonic recalibration                       |
| 04     | `04_cluster_bootstrap.py`          | paired patient-cluster bootstrap between models                  |
| 05     | `05_average_precision_brier_ci.py` | bootstrap CIs for AP and Brier                                   |
| 06     | `06_single_source_analysis.py`     | what each feature block contributes alone (Table 5)              |
| 07     | `07_subgroup_sensitivity.py`       | subgroups; day-index sensitivity                                 |
| 11     | `11_collect_results.py`            | validates that the canonical tables cover all three outcomes     |
| 08–10 | figure scripts                       | Figures 2, 3, 4A–4C                                             |
| 12     | `12_export_models.py`              | fitted model + preprocessing + calibrator + model card           |

Scripts 01–07 each iterate over all three outcomes internally, loading each outcome's own
modelling table (the fPCA basis is outcome-specific), and write the combined three-outcome
tables directly to `results/`. `run_all.sh` therefore runs 01–07 once, then exports the fitted
objects per outcome (12), and `11_collect_results.py` validates that every canonical table
covers all three outcomes.

Each panel of Figure 4 explains the *selected* model for that outcome directly, so the SHAP
explainer is matched to the model class. For AKI and septic shock the selected configuration is a
tree ensemble, so `10_figure4_shap.py` uses exact TreeSHAP. **For the composite outcome the
selected model is logistic regression, so it is explained with an exact linear explainer
(`shap.LinearExplainer`) applied to the fitted standardized coefficients — no tree-based surrogate
is fitted.** This is why the three panels are not directly comparable in absolute SHAP magnitude:
a surrogate would have attributed a different (smaller) share to the nursing block than the direct
linear explanation does.

### Why the grid stops at day 27

The observation window runs to day 30 and the horizon is 3 days, so a landmark row at day *t*
has a fully observed horizon only if *t* + 3 ≤ 30, i.e. **up to day 27**.

* **Day 25** (the original grid) wastes days 26–27 and, worse, an outcome first coded on day 29
  cannot become positive at *any* landmark day. Three septic-shock and two AKI patients had an
  incident event the design simply could not see.
* **Day 28** would push the last horizon to day 31, outside the window.

At day 27 every incident outcome in the cohort (latest first-event day = 29) falls inside the
horizon of at least one landmark row.

### How the fPCA embedding is built

At landmark day *t*, the curve for a vital sign is that patient's series of **daily means over
days 0…t**, placed on the 0–27 grid. Gaps between observed days ≤ *t* are interpolated; positions
after the last observation are held flat. **No measurement from day *t*+1 or later can enter the
curve.**

Three properties are enforced deliberately:

1. **The basis is refitted inside every CV fold** (`fpca_fold.py`), on the at-risk curves of the
   inner-training patients only — so the selection metric is fully out of fold. Reusing one basis
   across folds collapsed the septic-shock selection margin to 5 × 10⁻⁵; refitting per fold
   restores it to 0.003.
2. **The basis sees only at-risk landmark days.** A training patient's landmark days *after* their
   event never enter the basis, so it cannot learn post-event physiology.
3. **No fabricated curve for missing days.** Landmark days before a patient's first recording are
   left missing and imputed to the training mean, exactly as the summary features are. (An earlier
   version filled them with a constant zero curve — physiologically impossible — which gave more
   than half of all patient-days an identical fabricated score.)

The slope descriptor is anchored on each component's **first observed score**, not on day 0:
anchoring on day 0 silently forced the slope to zero for every landmark day of the 12 % of
patients whose first vital recording comes later.

---

## Repository layout

```
src/                 analysis pipeline (config.py holds every path, seed and hyperparameter)
  check_repo.py      consistency gate over the released artefacts (run it after cloning)
tests/               fast, data-free unit tests (pytest); see tests/README.md
.github/workflows/   CI: compileall + pytest + check_repo on Python 3.11 and 3.12
.gitignore           blocks every patient-level artefact from being committed
data/
  column_dictionary.csv          every column, its block, whether it is time-varying
  outcome_code_definitions.json  ICD-10 code sets, prevalence rules, the exact estimand
  fpca/                          mean curves, component loadings, explained variance
models/         fitted model, preprocessing object, calibrator and ordered feature list
                for the selected configuration of each outcome (see MODEL_CARD.md)
results/        every table and figure input reported in the paper
figures/        Figures 2, 3 and 4A–4C (jmir_1200px/ holds journal-spec copies)
```

## What is deliberately **not** here

* **No patient-level data, predictions or outcome labels.** The manuscript states that
  patient-level data cannot be shared; releasing per-row predictions joined to real outcomes would
  contradict that. Only aggregate result tables are in `results/`.
* The real `landmark_timevarying_dataset.csv` and the vitals / labs / diagnosis extracts. Point the
  environment variables above at them if you have approved access.

## Notes on the code

* Column names in the source EMR are Korean and appear as string literals (`"맥박"` = pulse,
  `"과거력_고혈암"` = history of hypertension, and so on). They are **data identifiers** and are
  reproduced verbatim; figure labels are mapped to English for display only.
* Everything is deterministic: one seed (`config.RNG_SEED = 260617`) governs the patient-level
  split, the cross-validation folds and model initialization.
* `results/selected_config.json` is written by `02` and records the CV winner, the runner-up and
  the margin. `config.BEST_CONFIG` must agree with it; on a real-data run `check_repo.py` fails
  (non-zero exit) if it does not, and `run_all.sh` stops there rather than silently continuing.
* `data/fpca/fpca_basis_diagnostics.csv` holds the per-signal explained-variance ratios that the
  manuscript reports; `check_repo.py` verifies they stay within the reported bands so the text
  and the released diagnostics cannot drift apart.

## Citation

Manuscript under review. Please cite the paper once published; until then, cite this repository.

## Licence

MIT (see `LICENSE`). The licence covers the code only — not the underlying patient data, which
remain governed by the institutional review board approval.
