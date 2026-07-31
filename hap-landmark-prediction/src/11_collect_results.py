"""
Validate the final result tables.

Earlier versions of the pipeline ran scripts 01-07 three times (once per outcome's modelling
table) and wrote each run under results/by_outcome/{outcome}/; this script then stitched each
outcome's rows from its own basis run. Scripts 01-07 now load each outcome's own table
internally and write the combined three-outcome tables directly to results/, so the stitching is
already done. This script therefore no longer collects anything -- it VALIDATES that each
canonical table exists in results/ and contains all three outcomes, and fails loudly if not.
"""
from __future__ import annotations
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pandas as pd
import config as CFG

LABEL = {"aki": "AKI", "shock": "Septic shock", "composite": "Composite"}

# file -> outcome column (values are either the short key or the display label)
FILES = {
    "three_model_metrics.csv":        "Outcome",
    "ap_brier_ci.csv":                "Outcome",
    "delong_cluster_compare.csv":     "outcome",
    "recal_oof_compare.csv":          "outcome",
    "cal_oof_curves.csv":             "outcome",
    "dca_oof_curves.csv":             "outcome",
    "trajectory_value_analysis.csv":  "Outcome",
    "three_model_subgroup.csv":       "Outcome",
    "three_model_sensitivity.csv":    "Outcome",
}


def main() -> None:
    R = CFG.RESULTS_DIR
    problems = []
    for fn, col in FILES.items():
        p = R / fn
        if not p.exists():
            problems.append(f"missing: {fn}")
            continue
        d = pd.read_csv(p)
        if col not in d.columns:
            problems.append(f"{fn}: no '{col}' column")
            continue
        present = set(d[col].astype(str))
        # accept either short keys ('aki') or display labels ('AKI')
        for short, label in LABEL.items():
            if short not in present and label not in present:
                problems.append(f"{fn}: missing outcome '{label}'")
        print(f"  {fn:34s} {len(d):5d} rows  ({d[col].astype(str).nunique()} outcomes)")

    # per-outcome prediction files (real runs only; absent in the release)
    for o in LABEL:
        pf = R / f"three_model_preds_{o}.csv"
        print(f"  three_model_preds_{o}.csv{'':<9} "
              + ("present" if pf.exists() else "absent (ok in release)"))

    if problems:
        print("\nFAILED validation:")
        for m in problems:
            print(f"  - {m}")
        sys.exit(1)
    print(f"\nall canonical tables present and cover all three outcomes in {R}")


if __name__ == "__main__":
    main()
