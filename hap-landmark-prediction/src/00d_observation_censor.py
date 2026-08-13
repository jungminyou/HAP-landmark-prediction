"""
Restrict the landmark risk set to rows whose 3-day horizon was actually observed.

THE PROBLEM.  The source landmark table gives every patient a complete day-0-to-day-27 grid,
independently of whether the patient was still in hospital.  Discharge, death and transfer
dates are not in the extract, so a patient who left on day 10 still received landmark rows for
days 11-27, and those rows were labelled NEGATIVE simply because no outcome code appeared.
For septic shock 37% of negative rows, and for AKI 45%, sat on a horizon that was never
observed.  Those are not "no event"; they are "we stopped looking".

THE FIX.  Reconstruct a patient-specific observation endpoint from the clinical record itself,
then keep a landmark row only if its horizon is covered:

    endpoint(p) = max( last day with a vital-sign measurement,
                       last day with a laboratory result,
                       last day with any coded diagnosis,
                       the patient's own outcome day )        , capped at day 30

    keep row (p, t)  iff   the outcome occurs within the horizon      -> POSITIVE (always kept)
                     or    t + HORIZON <= endpoint(p)                 -> NEGATIVE with an
                                                                         observed horizon

    drop row (p, t)  iff   no outcome in the horizon AND t + HORIZON > endpoint(p)
                           (censored by end of observation -- NOT a negative)

Including the patient's own event day in the endpoint is necessary: an outcome code is itself
evidence that the patient was under observation that day.  Without it, four AKI events would
have been coded after their apparent endpoint.

A positive row is never dropped: if the event is observed inside the horizon, the horizon was
by definition observed up to the event.

Outputs
    data/observation_endpoint.csv     PID, endpoint_day, and the sources it came from
    data/landmark_observed.csv        the censored landmark table (set HAP_DATASET to this)
    results/censoring_flow.csv        rows/patients dropped per outcome, for Additional file 2
"""
from __future__ import annotations
import os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import config as CFG

H = CFG.HORIZON_DAYS
WINDOW_END = 30          # last day of the administrative extraction window

VITALS = Path(os.environ.get("HAP_VITALS", CFG.VITALS_PATH))
LABS = Path(os.environ.get("HAP_LABS", CFG.REPO_ROOT / "data" / "labs_daily_summary_long.csv"))
DX = Path(os.environ.get("HAP_DX", CFG.REPO_ROOT / "data" / "diagnoses_long_minus14_to_30.csv"))


def _last_day(path: Path, cohort: set) -> pd.Series:
    if not path.exists():
        # In real mode the observation endpoint MUST use labs and diagnoses; silently skipping
        # them reconstructs a different endpoint than the paper. Fail loudly. In synthetic mode
        # these files legitimately may not exist, so we skip with a note.
        if not CFG.USING_SYNTHETIC:
            raise SystemExit(
                f"ERROR: real mode requires {path.name}, but it is missing at {path}. "
                f"Set HAP_LABS and HAP_DX to the real files (the observation endpoint depends "
                f"on them). To intentionally reconstruct the endpoint without them, set "
                f"HAP_RUN_MODE=synthetic or provide the files.")
        print(f"  (absent, skipped: {path.name})")
        return pd.Series(dtype=float)
    d = pd.read_csv(path, usecols=["PID", "rel_day"])
    d = d[d.PID.isin(cohort) & d.rel_day.between(0, WINDOW_END)]
    return d.groupby("PID")["rel_day"].max()


def build_endpoint(lm: pd.DataFrame) -> pd.DataFrame:
    cohort = set(lm.PID.unique())
    ev = lm.groupby("PID")[["first_shock_day", "first_aki_day"]].first()
    E = pd.DataFrame(index=sorted(cohort))
    E["last_vital"] = _last_day(VITALS, cohort)
    E["last_lab"] = _last_day(LABS, cohort)
    E["last_dx"] = _last_day(DX, cohort)
    # an outcome code is itself proof the patient was still being observed that day
    E["event_day"] = ev.max(axis=1)
    E["endpoint_day"] = E[["last_vital", "last_lab", "last_dx", "event_day"]].max(axis=1)
    E["endpoint_day"] = E["endpoint_day"].clip(0, WINDOW_END).fillna(0)

    # invariant: no outcome may fall after its own endpoint
    for c in ("first_shock_day", "first_aki_day"):
        v = ev[c].reindex(E.index)
        bad = ((v.notna()) & (v > 0) & (v > E.endpoint_day)).sum()
        assert bad == 0, f"{bad} patients have {c} after their observation endpoint"
    return E.reset_index(names="PID")


def main() -> None:
    lm = pd.read_csv(CFG.DATASET_PATH)
    E = build_endpoint(lm)
    dst_e = CFG.DERIVED_DATA_DIR / "observation_endpoint.csv"
    E.to_csv(dst_e, index=False)
    print(f"observation endpoint: median day {E.endpoint_day.median():.0f}, "
          f"IQR {E.endpoint_day.quantile(.25):.0f}-{E.endpoint_day.quantile(.75):.0f}, "
          f"{int((E.endpoint_day == WINDOW_END).sum())}/{len(E)} observed to day {WINDOW_END}")

    lm = lm.merge(E[["PID", "endpoint_day"]], on="PID", how="left")
    t = lm.day_from_dx

    # per-outcome horizon labels, used only to decide which rows are censorable
    pos_shock = (lm.first_shock_day > t) & (lm.first_shock_day <= t + H)
    pos_aki = (lm.first_aki_day > t) & (lm.first_aki_day <= t + H)
    horizon_seen = (t + H) <= lm.endpoint_day

    # a row survives if the horizon was observed, or if the event is inside it
    lm["horizon_observed_shock"] = (horizon_seen | pos_shock).astype(int)
    lm["horizon_observed_aki"] = (horizon_seen | pos_aki).astype(int)
    lm["horizon_observed_composite"] = (horizon_seen | pos_shock | pos_aki).astype(int)

    rows = []
    for name, atrisk, keep in [
            ("shock", "secondary_at_risk", "horizon_observed_shock"),
            ("aki", "exploratory_at_risk", "horizon_observed_aki"),
            ("composite", "secondary_at_risk", "horizon_observed_composite")]:
        w = lm[lm[atrisk] == 1]
        if name == "composite":
            w = w[~((w.first_aki_day.notna()) & (w.first_aki_day <= w.day_from_dx))]
        kept = w[w[keep] == 1]
        rows.append(dict(outcome=name,
                         person_days_before=len(w), person_days_after=len(kept),
                         person_days_censored=len(w) - len(kept),
                         pct_censored=round(100 * (len(w) - len(kept)) / len(w), 1),
                         patients_before=w.PID.nunique(), patients_after=kept.PID.nunique(),
                         patients_lost=w.PID.nunique() - kept.PID.nunique()))
        print(f"  {name:10s} person-days {len(w):6d} -> {len(kept):6d} "
              f"({len(w)-len(kept):5d} censored, {100*(len(w)-len(kept))/len(w):4.1f}%)  "
              f"patients {w.PID.nunique()} -> {kept.PID.nunique()}")

    CFG.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(CFG.RESULTS_DIR / "censoring_flow.csv", index=False)

    dst = CFG.DERIVED_DATA_DIR / "landmark_observed.csv"
    lm.to_csv(dst, index=False)
    print(f"\nwrote {dst}")
    print("Downstream scripts must filter on horizon_observed_{outcome} in get_workset().")


if __name__ == "__main__":
    main()
