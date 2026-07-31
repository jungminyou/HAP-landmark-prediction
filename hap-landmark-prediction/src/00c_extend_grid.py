"""
Extend the landmark grid from day 0-25 to day 0-27.

WHY.  The observation window runs to day 30 and the prediction horizon is 3 days, so a
landmark row at day t is usable whenever t+3 <= 30, i.e. up to day 27.  The source table
stopped at day 25, which left the horizon of the last usable landmark rows (days 26 and 27,
covering events on days 27-30) unexamined.  The practical consequence was that outcomes first
coded on day 29 could not become positive at ANY landmark day: 3 patients with incident septic
shock and 2 with incident AKI contributed no positive landmark day despite having an incident
event inside the observation window.  Extending the grid to day 27 removes that artefact.

WHAT IT DOES.  For each patient, appends rows for days 26 and 27, carrying forward the fixed
baseline covariates (laboratory, nursing, demographics) exactly as the source table does for
days 1-25, and recomputing the at-risk flags from first_event_day.  Vital-sign features are NOT
copied: they are rebuilt downstream by 00b_build_fpca.py (fPCA) and by vital_summary() in the
modelling scripts, both of which read the raw vitals, which extend to day 30.

The source table gives EVERY patient a complete day 0-25 grid (463 patients x 26 days =
12,038 rows), independently of whether a vital sign was recorded on a given day.  The two new
days are therefore added for every patient as well, so the grid stays rectangular and the
extension does not silently change the at-risk definition.  Landmark days with no vital-sign
recording are handled exactly as they already are on days 0-25: the fPCA score is missing and
is imputed to the training mean, and the {vital}_observed flag is 0.
"""
from __future__ import annotations
import os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import config as CFG

NEW_MAX = 27          # 27 + HORIZON(3) = 30 = end of the observation window
VITALS = Path(os.environ.get("HAP_VITALS", CFG.VITALS_PATH))


def main() -> None:
    lm = pd.read_csv(CFG.DATASET_PATH)
    old_max = int(lm.day_from_dx.max())
    dst = CFG.DERIVED_DATA_DIR / "landmark_grid27.csv"
    if old_max >= NEW_MAX:
        # FIX: run_all.sh points HAP_DATASET at landmark_grid27.csv unconditionally, so the
        # file must exist even when the grid already reaches day 27 (as the synthetic data do).
        lm.to_csv(dst, index=False)
        print(f"grid already reaches day {old_max}; copied unchanged to {dst}")
        return

    per_patient = lm.groupby("PID").size()
    assert per_patient.nunique() == 1, "source grid is not rectangular; extension assumes it is"
    print(f"source grid: {len(lm)} rows = {lm.PID.nunique()} patients x {per_patient.iloc[0]} days")

    fpca = [c for c in lm.columns if "_FPCA" in c]
    # Extend days 26-27 by repeating each patient's LAST source row (day 25). For the baseline
    # blocks (laboratory, nursing, demographics) this equals carrying the value forward, because
    # the source table already held those blocks constant across landmark days for almost all
    # patients. The fPCA scores are set to NaN here and rebuilt downstream from the raw vitals
    # (which extend to day 30), so the vital trajectory on days 26-27 is genuine, not copied.
    last = lm.sort_values("day_from_dx").groupby("PID").tail(1).set_index("PID")

    new_rows = []
    for d in range(old_max + 1, NEW_MAX + 1):
        blk = last.copy()                      # each patient's last source row (day 25)
        blk["day_from_dx"] = d
        blk[fpca] = np.nan                     # rebuilt downstream from the raw vitals
        new_rows.append(blk.reset_index())
        print(f"  day {d}: {len(blk)} patients")

    out = pd.concat([lm] + new_rows, ignore_index=True)

    # --- recompute the at-risk flags and event labels on the FULL grid
    t = out["day_from_dx"]
    shock, aki = out["first_shock_day"], out["first_aki_day"]
    out["secondary_at_risk"] = (shock.isna() | (t < shock)).astype(int)
    out["exploratory_at_risk"] = (aki.isna() | (t < aki)).astype(int)
    if "primary_at_risk" in out.columns:
        first_any = pd.concat([shock, aki], axis=1).min(axis=1)
        out["primary_at_risk"] = (first_any.isna() | (t < first_any)).astype(int)

    out = out.sort_values(["PID", "day_from_dx"]).reset_index(drop=True)
    assert out.duplicated(["PID", "day_from_dx"]).sum() == 0

    out.to_csv(dst, index=False)

    print(f"\nlandmark rows : {len(lm)} -> {len(out)}")
    for nm, col, ev in [("septic shock", "secondary_at_risk", "first_shock_day"),
                        ("AKI", "exploratory_at_risk", "first_aki_day")]:
        w = out[out[col] == 1]
        y = ((w[ev] > w.day_from_dx) & (w[ev] <= w.day_from_dx + CFG.HORIZON_DAYS))
        inc = out.groupby("PID")[ev].first().dropna()
        inc = inc[inc > 0]
        pos_pts = w.loc[y.to_numpy(), "PID"].nunique()
        print(f"  {nm:13s} person-days {len(w):5d}  positive landmark days {int(y.sum()):4d}  "
              f"patients with >=1 positive {pos_pts:3d}  (incident patients {len(inc)})")
    print(f"\nwrote {dst}")


if __name__ == "__main__":
    main()
