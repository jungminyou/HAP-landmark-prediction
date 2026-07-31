"""
Central configuration for the HAP landmark prediction analysis.

The patient-level data used in the paper are governed by an institutional review
board protocol and cannot be released. By default this repository points at the
synthetic dataset in `data/`, which has the same structure, column names, value
ranges, and outcome prevalence as the real data but contains no real patient
information. Running the pipeline on the synthetic data confirms that the code
executes end to end; it does NOT reproduce the numbers in the paper, and any
performance metrics obtained from it are meaningless by design.

To reproduce the published results (with approved access to the original data),
point the two environment variables below at the real files:

    export HAP_DATASET=/path/to/landmark_timevarying_dataset.csv
    export HAP_VITALS=/path/to/vitals_daily_summary_long.csv
"""
from __future__ import annotations
import os
from pathlib import Path

# Determinism: XGBoost's histogram reductions depend on the number of worker threads, so a
# multi-threaded run can shift a metric in the third decimal (e.g. septic-shock AUROC 0.754 vs
# 0.769) even with a fixed seed. We pin every BLAS/OpenMP pool to a single thread here — before
# numpy, scikit-learn, or xgboost are imported anywhere — and every XGBoost estimator sets
# n_jobs=1. This makes Table 2, Figure 2, SHAP, and the exported models bit-reproducible across
# runs. Set HAP_ALLOW_THREADS=1 to opt out (faster, but no longer bit-reproducible).
if os.environ.get("HAP_ALLOW_THREADS") != "1":
    for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
               "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ.setdefault(_v, "1")

REPO_ROOT = Path(__file__).resolve().parent.parent

# ---------------------------------------------------------------- data inputs
_DEFAULT_DATASET = REPO_ROOT / "data" / "synthetic_landmark_dataset.csv"
_DEFAULT_HIGHRES = REPO_ROOT / "data" / "synthetic_vitals_highres_long.csv"
_DEFAULT_VITALS = REPO_ROOT / "data" / "synthetic_vitals_daily_summary_long.csv"

DATASET_PATH = Path(os.environ.get("HAP_DATASET", _DEFAULT_DATASET))
VITALS_PATH = Path(os.environ.get("HAP_VITALS", _DEFAULT_VITALS))
# High-resolution (timestamped) vitals, used ONLY by 00b_build_fpca.py to build the
# fPCA basis and the daily curves.  Not needed by any other script.
VITALS_HIGHRES_PATH = Path(os.environ.get("HAP_VITALS_HIGHRES", _DEFAULT_HIGHRES))

# Run mode is DECLARED, not inferred. Inferring from DATASET_PATH == default breaks the moment
# the pipeline rewrites HAP_DATASET to a derived path (data/landmark_dedup.csv, ...), which would
# flip a synthetic run to "real". run_all.sh sets HAP_RUN_MODE; if it is unset we fall back to the
# path heuristic only as a last resort and say so.
_RUN_MODE = os.environ.get("HAP_RUN_MODE", "").lower()
if _RUN_MODE in ("real", "synthetic"):
    USING_SYNTHETIC = (_RUN_MODE == "synthetic")
    RUN_MODE_SOURCE = "HAP_RUN_MODE"
else:
    USING_SYNTHETIC = (DATASET_PATH == _DEFAULT_DATASET) or ("synthetic" in DATASET_PATH.name)
    RUN_MODE_SOURCE = "inferred (set HAP_RUN_MODE to make this explicit)"

# --------------------------------------------------------------- data outputs
# Real and synthetic runs must not overwrite each other's artifacts. Real outputs stay at the
# canonical roots (results/, figures/, models/) so the released, paper-matching files keep their
# expected paths. A synthetic run is redirected under a synthetic/ subroot, so cloning the
# release and running the synthetic quick start cannot clobber the committed canonical CSVs,
# models, or figures. Set HAP_SYNTHETIC_INPLACE=1 to force synthetic outputs to the canonical
# roots (only useful for isolated synthetic-only checkouts).
_SYN_SUB = (USING_SYNTHETIC and os.environ.get("HAP_SYNTHETIC_INPLACE") != "1")
_OUT_ROOT = (REPO_ROOT / "synthetic") if _SYN_SUB else REPO_ROOT
RESULTS_DIR = _OUT_ROOT / "results"
FIGURES_DIR = _OUT_ROOT / "figures"
MODELS_DIR = _OUT_ROOT / "models"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# Derived preprocessing artifacts (landmark_dedup.csv, landmark_grid27.csv, landmark_observed.csv,
# observation_endpoint.csv, and fpca/ with the per-outcome modelling tables and basis .npz).
# In real mode these live under data/ as before, so the released real modelling tables keep their
# expected paths. In synthetic mode they are redirected under data/synthetic_derived/ so a
# synthetic quick start can never overwrite the committed real aggregate fPCA artifacts. Both the
# writers (00a-00d) and the readers resolve paths through these two variables. HAP_DERIVED_DIR
# overrides the location explicitly; HAP_SYNTHETIC_INPLACE=1 keeps synthetic derived files in data/.
_DATA_DIR = REPO_ROOT / "data"
if os.environ.get("HAP_DERIVED_DIR"):
    DERIVED_DATA_DIR = Path(os.environ["HAP_DERIVED_DIR"])
elif _SYN_SUB:
    DERIVED_DATA_DIR = _DATA_DIR / "synthetic_derived"
else:
    DERIVED_DATA_DIR = _DATA_DIR
FPCA_DIR = DERIVED_DATA_DIR / "fpca"
DERIVED_DATA_DIR.mkdir(parents=True, exist_ok=True)
FPCA_DIR.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------- analysis setup
RNG_SEED = 260617          # governs the patient split, CV folds, and model init
# The observation window runs to day 30 and the horizon is 3 days, so a landmark row at day t
# is usable whenever t + HORIZON_DAYS <= 30, i.e. up to day 27.  The source table stopped at
# day 25, which meant an outcome first coded on day 29 could not become positive at ANY
# landmark day (3 septic-shock and 2 AKI patients were affected).  00c_extend_grid.py extends
# the grid to day 27, which removes that artefact.
LANDMARK_MAX_DAY = 27      # landmark days 0..27; horizon then ends at day 30
HORIZON_DAYS = 3           # predict the outcome within t+1 .. t+3
TEST_FRACTION = 0.30       # patient-level held-out fraction
N_CV_FOLDS = 5             # inner CV folds used for model selection
N_BOOTSTRAP = 500          # patient-cluster bootstrap replicates for CIs
N_BOOTSTRAP_PAIRED = 2000  # replicates for paired between-model comparisons
CLASSIFICATION_THRESHOLD = 0.10  # fixed a priori for recall/precision/F1

# The five vital signs that are summarized. The source file also contains CBC and
# CRP rows; those must NOT be summarized here, because they enter the models once
# as laboratory features. Summarizing them again would double-count them.
VITAL5 = {"맥박", "SBP", "DBP", "체온", "호흡"}
VITAL_NAME_TO_ENGLISH = {
    "맥박": "pulse",
    "SBP": "sbp",
    "DBP": "dbp",
    "체온": "temperature",
    "호흡": "respiration",
}
SUMMARY_STATS = ["mean", "min", "max", "median", "std", "count"]  # 5 x 6 = 30 features
N_FPCA_COMPONENTS = 3  # per vital sign -> 15 scores -> 45 trajectory features

# ------------------------------------------------------- selected best models
# Chosen by patient-level cross-validation within the TRAINING set only
# (see 02_nested_cv_selection.py). The held-out test set is used once, for the
# final evaluation reported in the paper.
# Selected purely by the CV-OOF AUROC in 02_nested_cv_selection.py. No tie-break rule is
# applied: the highest CV-OOF AUROC wins, and the margins are reported in the Results so that
# readers can see how close the runners-up were.
BEST_CONFIG = {
    # Selected by CV-OOF AUROC on the OBSERVATION-CENSORED risk set (primary analysis).
    # No tie-break rule: the highest CV-OOF AUROC wins; runner-up margins are reported.
    "aki": "Summary/XGBoost",          # CV-OOF 0.640 (runner-up Summary/Logistic 0.591)
    "shock": "Trajectory/XGBoost",     # CV-OOF 0.787 (runner-up Summary/XGBoost 0.784)
    "composite": "Trajectory/Logistic",# CV-OOF 0.762 (runner-up Summary/XGBoost 0.762)
}

OUTCOMES = ["aki", "shock", "composite"]
OUTCOME_LABEL = {"aki": "AKI", "shock": "Septic shock", "composite": "Composite"}
CONFIGS = [
    "Summary/Logistic",
    "Summary/XGBoost",
    "Trajectory/Logistic",
    "Trajectory/XGBoost",
    "Trajectory/LSTM",
]

# ------------------------------------------------------------ hyperparameters
LOGISTIC_PARAMS = dict(lr=0.04, l2=0.08, epochs=3000)
XGB_PARAMS = dict(
    n_estimators=300, max_depth=3, learning_rate=0.04,
    subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
    reg_lambda=2.0, gamma=0.5, eval_metric="logloss",
)
LSTM_PARAMS = dict(hidden_dim=16, lr=0.015, l2=1e-4, epochs=25)


def banner() -> None:
    """Print which dataset is in use, so a synthetic run is never mistaken for a real one."""
    print("=" * 72)
    print(f"dataset      : {DATASET_PATH}")
    print(f"vitals       : {VITALS_PATH}")
    print(f"vitals_hires : {VITALS_HIGHRES_PATH}")
    print(f"labs         : {os.environ.get('HAP_LABS', '(unset)')}")
    print(f"diagnoses    : {os.environ.get('HAP_DX', '(unset)')}")
    if USING_SYNTHETIC:
        print("MODE    : SYNTHETIC DATA — results are NOT meaningful and do not")
        print("          reproduce the published numbers. Real mode requires all five")
        print("          inputs: HAP_DATASET, HAP_VITALS, HAP_VITALS_HIGHRES, HAP_LABS, HAP_DX.")
    else:
        print("MODE    : real data")
    print(f"mode via: {RUN_MODE_SOURCE}")
    print("=" * 72)
