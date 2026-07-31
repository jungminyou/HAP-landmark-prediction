"""
Generate a synthetic dataset with the same structure as the real analytic data.

The real patient-level data are governed by an IRB protocol and cannot be shared.
This script produces a stand-in with identical column names, dtypes, value ranges,
and outcome prevalence, so that the analysis pipeline can be executed end to end
by anyone.

IMPORTANT
---------
The synthetic data are randomly generated and preserve only marginal
distributional characteristics. They do NOT preserve the associations between
predictors and outcomes. Running the pipeline on them will therefore not
reproduce the numbers reported in the paper, and any performance metrics obtained
from them are meaningless by design. They exist to demonstrate that the code runs,
not to reproduce findings.
"""
from __future__ import annotations
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as CFG

import numpy as np
import pandas as pd

RNG = np.random.default_rng(CFG.RNG_SEED)

N_PATIENTS = 463
MAX_DAY = CFG.LANDMARK_MAX_DAY
VITAL5_KO = {"맥박","SBP","DBP","체온","호흡"}

# Column groups, matching the real dataset (96 columns total)
FPCA_COLS = [
    f"{v}_FPCA{i}"
    for v in ["respiration", "pulse", "temperature", "sbp", "dbp"]
    for i in (1, 2, 3)
]
LAB_COLS = [
    "Basophil(#)[Whole blood]", "Basophil(%)[Whole blood]",
    "CRP (C-Reactive Protein)[Serum]", "CRP (high-sensitivity)[Serum]",
    "Delta neutrophil 1[Whole blood]", "Delta neutrophil 2[Whole blood]",
    "Eosinophil(#)[Whole blood]", "Eosinophil(%)[Whole blood]",
    "Hct[Whole blood]", "Hemoglobin[Whole blood]",
    "LUC(#)[Whole blood]", "LUC(%)[Whole blood]",
    "Lymphocyte(#)[Whole blood]", "Lymphocyte(%)[Whole blood]",
    "MCH[Whole blood]", "MCHC[Whole blood]", "MCV[Whole blood]",
    "MPV[Whole blood]", "Monocyte(#)[Whole blood]", "Monocyte(%)[Whole blood]",
    "Neutrophil(#)[Whole blood]", "Neutrophil(%)[Whole blood]",
    "PDW(%)[Whole blood]", "PDW(fL)[Whole blood]", "PLT Count[Whole blood]",
    "Polymorphonuclear leukocytes[Whole blood]", "RBC COUNT[Whole blood]",
    "RDW[Whole blood]", "Thrombotic microangiopathy score[Whole blood]",
    "WBC COUNT[Whole blood]", "nRBC(%)[Whole blood]",
]
NURSING_COLS = [f"nursing_item_{i:02d}" for i in range(1, 39)]

VITAL_RANGES = {  # (mean, sd, lo, hi) used for the daily vital-sign long file
    "맥박": (95, 18, 40, 180),
    "SBP": (115, 18, 60, 200),
    "DBP": (65, 10, 30, 120),
    "체온": (37.0, 0.8, 34.0, 41.0),
    "호흡": (20, 4, 8, 45),
}


def make_landmark_dataset() -> pd.DataFrame:
    pids = RNG.choice(np.arange(100000, 999999), size=N_PATIENTS, replace=False)
    rows = []
    for pid in pids:
        # A patient contributes landmark rows up to a random end of follow-up.
        last_day = int(RNG.integers(3, MAX_DAY + 1))

        # Event days. Prevalence is matched to the real data at the patient level:
        # septic shock is common, AKI is rarer; both can be prevalent at day 0.
        shock_day = np.nan
        aki_day = np.nan
        if RNG.random() < 0.71:                       # ever septic shock
            shock_day = 0 if RNG.random() < 0.29 else int(RNG.integers(1, last_day + 4))
        if RNG.random() < 0.27:                       # ever AKI
            aki_day = 0 if RNG.random() < 0.54 else int(RNG.integers(1, last_day + 4))

        # Fixed baseline covariates (as in the real data, labs and nursing items
        # are recorded around diagnosis and carried forward unchanged).
        age = float(np.clip(RNG.normal(76.6, 7.1), 65, 99))
        sex = int(RNG.choice([1, 2], p=[0.63, 0.37]))
        lab_vals = {c: float(np.abs(RNG.normal(10, 5))) for c in LAB_COLS}
        nursing_vals = {c: int(RNG.random() < 0.3) for c in NURSING_COLS}

        # fPCA scores are the only genuinely time-varying block.
        base_scores = {c: RNG.normal(0, 30) for c in FPCA_COLS}
        for day in range(0, last_day + 1):
            r = {"PID": int(pid), "day_from_dx": day, "Age": age, "Sex": sex}
            for c in FPCA_COLS:
                r[c] = float(base_scores[c] + RNG.normal(0, 8) * (day > 0))
            r.update(lab_vals)
            r.update(nursing_vals)
            r["first_shock_day"] = shock_day
            r["first_aki_day"] = aki_day
            # At-risk indicators, mirroring the real risk-set construction:
            # a patient is at risk for an outcome until that outcome has occurred.
            r["secondary_at_risk"] = int(np.isnan(shock_day) or day < shock_day)
            r["exploratory_at_risk"] = int(np.isnan(aki_day) or day < aki_day)
            r["primary_at_risk"] = int(r["secondary_at_risk"] or r["exploratory_at_risk"])
            r["secondary_septic_shock"] = int(not np.isnan(shock_day))
            r["exploratory_any_AKI"] = int(not np.isnan(aki_day))
            r["primary_any_early_complication"] = int(
                (not np.isnan(shock_day)) or (not np.isnan(aki_day))
            )
            rows.append(r)
    df = pd.DataFrame(rows)
    cols = (["PID", "day_from_dx", "Sex", "Age"] + FPCA_COLS + LAB_COLS + NURSING_COLS
            + ["first_shock_day", "first_aki_day", "primary_at_risk", "secondary_at_risk",
               "exploratory_at_risk", "primary_any_early_complication",
               "secondary_septic_shock", "exploratory_any_AKI"])
    return df[cols]


def make_vitals_long(df: pd.DataFrame) -> pd.DataFrame:
    """Daily vital-sign summary in long format, one row per patient-day-signal.

    The real file also contains CBC/CRP rows. Those are reproduced here so that the
    5-vital filter in the analysis code is exercised exactly as it is on the real data.
    """
    rows = []
    for pid, g in df.groupby("PID"):
        for day in g["day_from_dx"].unique():
            for name, (mu, sd, lo, hi) in VITAL_RANGES.items():
                n_meas = int(RNG.integers(8, 30))
                vals = np.clip(RNG.normal(mu, sd, n_meas), lo, hi)
                rows.append({
                    "PID": int(pid), "rel_day": int(day), "vital_name": name,
                    "mean": float(vals.mean()), "min": float(vals.min()),
                    "max": float(vals.max()), "median": float(np.median(vals)),
                    "std": float(vals.std()), "count": n_meas,
                })
            for name in LAB_COLS:   # CBC/CRP rows, which the analysis must exclude
                v = float(np.abs(RNG.normal(10, 5)))
                rows.append({
                    "PID": int(pid), "rel_day": int(day), "vital_name": name,
                    "mean": v, "min": v, "max": v, "median": v, "std": 0.0, "count": 1,
                })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    out_dir = CFG.REPO_ROOT / "data"
    out_dir.mkdir(parents=True, exist_ok=True)

    df = make_landmark_dataset()
    df.to_csv(out_dir / "synthetic_landmark_dataset.csv", index=False)
    print(f"synthetic_landmark_dataset.csv  {df.shape[0]} rows x {df.shape[1]} cols, "
          f"{df['PID'].nunique()} patients")

    vs = make_vitals_long(df)
    vs.to_csv(out_dir / "synthetic_vitals_daily_summary_long.csv", index=False)

    # FIX (review item 3): 00b_build_fpca.py needs a timestamped ("high-resolution") vitals
    # file.  Without it the synthetic quick start stops at 00b and the README's claim that
    # "anyone can confirm the code runs end to end" is false.  Emit a synthetic one with the
    # same schema as the real vitals_highres_long_minus14_to_30.csv.
    hr_rows = []
    for _, r in vs.iterrows():
        if r["vital_name"] not in VITAL5_KO:
            continue
        n = int(max(1, r.get("count", 3) if "count" in vs.columns else 3))
        for k in range(n):
            hr_rows.append({
                "PID": int(r["PID"]),
                "pneumonia_dx_date": "2019-01-01",
                "recorded_at": f"2019-01-01 {min(23, 2 + (24 // max(1, n)) * k):02d}:00:00",
                "rel_day": int(r["rel_day"]),
                "hour_from_dx": int(r["rel_day"]) * 24 + k,
                "clock_hour": min(23, 2 + (24 // max(1, n)) * k),
                "vital_name": r["vital_name"],
                "value": float(r["mean"]) + float(RNG.normal(0, 1.5)),
            })
    hr = pd.DataFrame(hr_rows)
    hr.to_csv(out_dir / "synthetic_vitals_highres_long.csv", index=False)
    print(f"synthetic_vitals_highres_long.csv        {hr.shape[0]} rows, "
          f"{hr['PID'].nunique()} patients")
    print(f"synthetic_vitals_daily_summary_long.csv  {vs.shape[0]} rows, "
          f"{vs['vital_name'].nunique()} signals")

    print("\nThese data are random. They do not reproduce the published results.")
