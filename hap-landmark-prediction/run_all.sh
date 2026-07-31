#!/usr/bin/env bash
# Reproduce the full analysis, in order.
#
# Explicit run mode is REQUIRED so a synthetic run can never be mistaken for a real one:
#
# Synthetic (verifies the code runs end to end; numbers are meaningless by design):
#     HAP_RUN_MODE=synthetic ./run_all.sh
#
# Real data (with approved access) — ALL FIVE inputs are required:
#     export HAP_RUN_MODE=real
#     export HAP_DATASET=/path/to/landmark_timevarying_dataset.csv
#     export HAP_VITALS=/path/to/vitals_daily_summary_long.csv
#     export HAP_VITALS_HIGHRES=/path/to/vitals_highres_long_minus14_to_30.csv
#     export HAP_LABS=/path/to/labs_daily_summary_long.csv
#     export HAP_DX=/path/to/diagnoses_long_minus14_to_30.csv
#     ./run_all.sh
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT/src"

# --- reproducibility: pin every math-library thread pool to one thread BEFORE any Python
# starts. XGBoost's multi-threaded histogram reductions are not bit-reproducible, which can
# move a metric in the third decimal (septic-shock AUROC 0.754 vs 0.769). Export at the shell
# level so it is inherited by every subprocess. Set HAP_ALLOW_THREADS=1 to opt out.
if [ "${HAP_ALLOW_THREADS:-0}" != "1" ]; then
  export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
         NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
fi

# --- explicit run mode (no silent inference from file paths) ---
MODE="${HAP_RUN_MODE:-}"
if [ "$MODE" != "real" ] && [ "$MODE" != "synthetic" ]; then
  echo "ERROR: set HAP_RUN_MODE=real or HAP_RUN_MODE=synthetic." >&2
  exit 2
fi

if [ "$MODE" = "real" ]; then
  # real mode: all five inputs must exist, or stop (do not silently reconstruct a different
  # observation endpoint from a subset). The censoring step needs LABS and DX too.
  missing=0
  for v in HAP_DATASET HAP_VITALS HAP_VITALS_HIGHRES HAP_LABS HAP_DX; do
    path="${!v:-}"
    if [ -z "$path" ]; then echo "ERROR: real mode requires \$$v" >&2; missing=1
    elif [ ! -f "$path" ]; then echo "ERROR: \$$v points at a missing file: $path" >&2; missing=1; fi
  done
  [ "$missing" = "0" ] || { echo "Aborting: real mode needs all five inputs." >&2; exit 2; }
  echo "### run mode: REAL (threads pinned=${HAP_ALLOW_THREADS:-0}=>1)"
fi

echo "### 00   synthetic data (synthetic mode only)"
if [ "$MODE" = "synthetic" ]; then
  if [ -z "${HAP_DATASET:-}" ]; then
    python3 00_make_synthetic_data.py
    export HAP_DATASET="$ROOT/data/synthetic_landmark_dataset.csv"
    export HAP_VITALS="$ROOT/data/synthetic_vitals_daily_summary_long.csv"
    export HAP_VITALS_HIGHRES="$ROOT/data/synthetic_vitals_highres_long.csv"
  fi
fi

# Resolve the derived-data directory from config so the writers (00a-00d) and the HAP_DATASET
# handoffs below use the SAME location. In synthetic mode config redirects this to
# data/synthetic_derived/ so a quick start cannot overwrite the committed real modelling tables.
DERIVED="$(cd "$ROOT/src" && python3 -c 'import config,sys; sys.stdout.write(str(config.DERIVED_DATA_DIR))')"
echo "### derived-data dir: $DERIVED"

echo "### 00a  remove exact-duplicate landmark rows"
python3 00a_dedup_landmark.py
export HAP_DATASET="$DERIVED/landmark_dedup.csv"

echo "### 00c  extend the landmark grid to day 27 (horizon then ends at day 30)"
python3 00c_extend_grid.py
export HAP_DATASET="$DERIVED/landmark_grid27.csv"

echo "### 00d  censor landmark rows whose 3-day horizon was never observed"
echo "###      (discharge/death/transfer dates are absent; the endpoint is reconstructed"
echo "###       from the last vital, lab, diagnosis code, or the patient's own outcome)"
python3 00d_observation_censor.py
export HAP_DATASET="$DERIVED/landmark_observed.csv"

echo "### 00b  build the fPCA basis and the per-outcome modelling tables"
echo "###      (basis: TRAINING patients' AT-RISK landmark curves only, per outcome)"
python3 00b_build_fpca.py

# 00b writes one modelling table per outcome, each carrying that outcome's causal fPCA
# columns plus all laboratory / nursing / demographic / event / at-risk columns.
#
# Scripts 01-07 already iterate over all three outcomes internally, loading each outcome's own
# table (the fPCA basis is per-outcome). Running them once is therefore sufficient and correct;
# the previous outer per-outcome loop re-ran each of them three times (up to 3x the training and
# CV cost) for no change in output. Only model export (12) is genuinely per-outcome, so only
# that step stays in a per-outcome loop below.
export HAP_DATASET="$DERIVED/fpca/modelling_table_composite.csv"   # 01/03 redirect per-outcome
echo "### 01   train all five configurations for every outcome, write test-set predictions"
python3 01_train_three_models.py
echo "### 02   configuration selection by patient-level CV within the training set"
python3 02_nested_cv_selection.py
echo "### 03   out-of-fold recalibration (Platt on the log-odds, isotonic)"
python3 03_recalibration_oof.py
echo "### 04   paired patient-cluster bootstrap between configurations"
python3 04_cluster_bootstrap.py
echo "### 05   bootstrap CIs for AP and Brier"
python3 05_average_precision_brier_ci.py
echo "### 06   single-source and representation analysis (Table 5)"
python3 06_single_source_analysis.py
echo "### 07   subgroup and day-index sensitivity analyses"
python3 07_subgroup_sensitivity.py

echo
echo "### 12   export the fitted model, preprocessing and recalibration objects (per outcome)"
for OUTCOME in aki shock composite; do
  echo "----- export: ${OUTCOME} -----"
  export HAP_DATASET="$DERIVED/fpca/modelling_table_${OUTCOME}.csv"
  export HAP_OUTCOME="${OUTCOME}"
  python3 12_export_models.py
done

echo
echo "### 11   collect each outcome's own rows into the final tables"
python3 11_collect_results.py

echo "### 08   Figure 2 (ROC, PR)"
python3 08_figure2_roc_pr.py
echo "### 09   Figure 3 (decision curves, calibration)"
python3 09_figure3_dca_calibration.py
echo "### 10   Figure 4 (SHAP)"
python3 10_figure4_shap.py

echo
# Repository consistency gate. On a REAL-data run the result tables are canonical,
# so any inconsistency must stop the pipeline (no "|| true"). On a synthetic run the
# result tables are meaningless by design and check_repo.py itself SKIPs the numeric
# comparisons, so it still exits 0 there.
if [ -z "${HAP_ALLOW_CHECK_FAIL:-}" ]; then
  python3 check_repo.py
else
  echo "### check_repo failures tolerated (HAP_ALLOW_CHECK_FAIL is set)"
  python3 check_repo.py || true
fi
echo
echo "Done. Tables in results/, figures in figures/."
