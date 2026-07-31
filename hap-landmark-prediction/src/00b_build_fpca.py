"""
Build the vital-sign fPCA embedding for the landmark design, and emit the FULL
per-outcome modelling table that scripts 01-10 consume.

This replaces the legacy embedding, which was fitted on all patients, encoded each
landmark day from that day's measurements only (an intra-day, hour-of-day embedding
carrying no cumulative history), and substituted an artificial zero curve for days
with no recording.

Design guarantees
-----------------
(1) CAUSAL.  At landmark day t the curve is the patient's daily-mean series over days
    0..t on the 0..25 grid.  Gaps between observed days <= t are interpolated between
    those observed days; positions after the last observation are held flat.  No
    measurement from day t+1 or later can enter the curve.

(2) TRAIN-ONLY, AT-RISK-ONLY BASIS.  The basis is fitted separately for each outcome
    (the outcomes are split at the patient level separately), on TRAINING patients only,
    and only on curves from landmark days inside that outcome's at-risk risk set.
    Post-event landmark days of training patients therefore never enter the basis, so
    the basis cannot learn post-event physiology.

(3) NO FABRICATED CURVE.  A landmark day before a patient's first vital-sign recording
    gets no curve; the score is left missing and imputed to the training mean downstream,
    exactly as the summary features are.  A `{vital}_observed` flag records this.

Outputs (data/fpca/):
    modelling_table_{aki,shock,composite}.csv   <- point HAP_DATASET at these
    basis_{outcome}_{vital}.npz                 <- mean curve, loadings, explained variance
    fpca_basis_loadings.csv, fpca_basis_diagnostics.csv
"""
from __future__ import annotations
import os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import config as CFG

RAW = Path(os.environ.get("HAP_VITALS_HIGHRES", CFG.VITALS_HIGHRES_PATH))
OUT = CFG.FPCA_DIR
OUT.mkdir(parents=True, exist_ok=True)

VITAL5  = {"맥박": "pulse", "SBP": "sbp", "DBP": "dbp", "체온": "temperature", "호흡": "respiration"}
MAX_DAY = CFG.LANDMARK_MAX_DAY
HORIZON = CFG.HORIZON_DAYS
N_COMP  = CFG.N_FPCA_COMPONENTS
SEED    = CFG.RNG_SEED
TESTF   = CFG.TEST_FRACTION
GRID    = np.arange(MAX_DAY + 1)

BOUNDS = {"pulse": (20, 250), "sbp": (40, 260), "dbp": (20, 180),
          "temperature": (30, 43), "respiration": (4, 60)}


def daily_means() -> pd.DataFrame:
    v = pd.read_csv(RAW, usecols=["PID", "rel_day", "vital_name", "value"])
    v = v[v.vital_name.isin(VITAL5) & v.rel_day.between(0, MAX_DAY)].copy()
    v["vital"] = v.vital_name.map(VITAL5)
    lo = v.vital.map(lambda k: BOUNDS[k][0])
    hi = v.vital.map(lambda k: BOUNDS[k][1])
    v = v[(v.value >= lo) & (v.value <= hi)]
    return (v.groupby(["PID", "vital", "rel_day"])["value"].mean()
             .rename("daily_mean").reset_index())


def build_curves(dm: pd.DataFrame, vital: str):
    sub = dm[dm.vital == vital]
    pids, days, curves = [], [], []
    for pid, g in sub.groupby("PID", sort=True):
        g = g.sort_values("rel_day")
        od, ov = g.rel_day.to_numpy(float), g.daily_mean.to_numpy(float)
        for t in GRID:
            m = od <= t
            if not m.any():
                continue                                                   # (3)
            d, y = od[m], ov[m]
            pids.append(pid); days.append(int(t))
            curves.append(np.interp(GRID, d, y, left=y[0], right=y[-1]))   # (1)
    return np.array(pids), np.array(days), np.vstack(curves)


def fit_basis(train_curves, k=N_COMP):
    mean_curve = train_curves.mean(0)
    _, s, vt = np.linalg.svd(train_curves - mean_curve, full_matrices=False)
    comps = vt[:k].copy()
    for i in range(k):
        j = np.argmax(np.abs(comps[i]))
        if comps[i, j] < 0:
            comps[i] *= -1
    evr = (s ** 2) / (s ** 2).sum()
    return mean_curve, comps, evr[:k]


def _censor(w, lm, outcome):
    """Restrict to landmark rows whose 3-day horizon was observed (00d_observation_censor.py)."""
    col = f"horizon_observed_{outcome}"
    if col not in lm.columns:
        return w
    return w[w[col] == 1].copy()

def worksets(lm: pd.DataFrame) -> dict:
    out = {}
    ar = lm[lm.secondary_at_risk == 1].copy()
    ar["y"] = ((ar.first_shock_day > ar.day_from_dx) &
               (ar.first_shock_day <= ar.day_from_dx + HORIZON)).astype(int)
    out["shock"] = _censor(ar, lm, "shock")
    ak = lm[lm.exploratory_at_risk == 1].copy()
    ak["y"] = ((ak.first_aki_day > ak.day_from_dx) &
               (ak.first_aki_day <= ak.day_from_dx + HORIZON)).astype(int)
    out["aki"] = _censor(ak, lm, "aki")
    w0 = lm[lm.secondary_at_risk == 1].copy()
    w0 = w0[~((w0.first_aki_day.notna()) & (w0.first_aki_day <= w0.day_from_dx))].copy()
    s3 = (w0.first_shock_day > w0.day_from_dx) & (w0.first_shock_day <= w0.day_from_dx + HORIZON)
    a3 = (w0.first_aki_day > w0.day_from_dx) & (w0.first_aki_day <= w0.day_from_dx + HORIZON)
    w0["y"] = (s3 | a3).astype(int)
    out["composite"] = _censor(w0, lm, "composite")
    return out


def patient_split(work: pd.DataFrame):
    rng = np.random.default_rng(SEED)
    py = work.groupby("PID")["y"].max().reset_index()
    tr, te = [], []
    for cls in (0, 1):
        v = py.loc[py.y == cls, "PID"].to_numpy().copy()
        rng.shuffle(v)
        n = max(1, int(round(len(v) * TESTF)))
        te.extend(v[:n]); tr.extend(v[n:])
    return np.array(tr), np.array(te)


def main() -> None:
    lm = pd.read_csv(CFG.DATASET_PATH)
    old_fpca = [c for c in lm.columns if "_FPCA" in c]
    dm = daily_means()
    curves = {v: build_curves(dm, v) for v in VITAL5.values()}
    diag, loads = [], []

    for outcome, work in worksets(lm).items():
        tr_pids, te_pids = patient_split(work)
        tr = set(tr_pids.tolist())
        at_risk = set(map(tuple, work[["PID", "day_from_dx"]].to_numpy()))
        print(f"\n=== {outcome}: {len(tr_pids)} train / {len(te_pids)} test patients"
              f"  (basis: training patients' AT-RISK landmark curves only) ===")

        merged = None
        for vital in VITAL5.values():
            pids, days, C = curves[vital]
            mask = np.fromiter(((p in tr) and ((p, d) in at_risk)
                                for p, d in zip(pids, days)), bool, len(pids))
            mean_curve, comps, evr = fit_basis(C[mask])                    # (2)
            sc = (C - mean_curve) @ comps.T

            df = pd.DataFrame({"PID": pids, "day_from_dx": days})
            for i in range(N_COMP):
                df[f"{vital}_FPCA{i+1}"] = sc[:, i]
            df[f"{vital}_observed"] = 1
            merged = df if merged is None else merged.merge(df, on=["PID", "day_from_dx"], how="outer")

            np.savez(OUT / f"basis_{outcome}_{vital}.npz",
                     mean_curve=mean_curve, components=comps, evr=evr)
            diag.append(dict(outcome=outcome, vital=vital, basis_curves=int(mask.sum()),
                             evr_pc1=round(float(evr[0]), 4),
                             evr_pc1_3=round(float(evr.sum()), 4)))
            for i in range(N_COMP):
                loads.append(dict(outcome=outcome, vital=vital, component=str(i + 1),
                                  explained_variance_ratio=round(float(evr[i]), 4),
                                  **{f"loading_day{d}": round(float(comps[i, d]), 6)
                                     for d in range(len(GRID))}))
            loads.append(dict(outcome=outcome, vital=vital, component="mean_curve",
                              explained_variance_ratio=None,
                              **{f"loading_day{d}": round(float(mean_curve[d]), 4)
                                 for d in range(len(GRID))}))
            print(f"   {vital:12s} basis curves={int(mask.sum()):6d}   "
                  f"EVR PC1={evr[0]*100:5.1f}%   PC1-3={evr.sum()*100:5.1f}%")

        # ---------- full modelling table for this outcome
        base = lm.drop(columns=old_fpca)
        tbl = base.merge(merged, on=["PID", "day_from_dx"], how="left")
        newf = [c for c in merged.columns if "_FPCA" in c]
        flags = [c for c in tbl.columns if c.endswith("_observed")]
        tbl[flags] = tbl[flags].fillna(0).astype(int)
        i = list(lm.columns).index(old_fpca[0])
        order = list(lm.columns[:i]) + newf + \
                [c for c in lm.columns[i:] if c not in old_fpca] + flags
        tbl = tbl[[c for c in dict.fromkeys(order) if c in tbl.columns]]
        dst = OUT / f"modelling_table_{outcome}.csv"
        tbl.to_csv(dst, index=False)
        na = int(tbl[newf].isna().any(axis=1).sum())
        print(f"   -> {dst.name}: {len(tbl)} rows x {len(tbl.columns)} cols; "
              f"{na} rows precede the patient's first vital (train-mean imputed downstream)")

    pd.DataFrame(diag).to_csv(OUT / "fpca_basis_diagnostics.csv", index=False)
    pd.DataFrame(loads).to_csv(OUT / "fpca_basis_loadings.csv", index=False)
    print(f"\nwrote {OUT}/modelling_table_{{aki,shock,composite}}.csv")


if __name__ == "__main__":
    main()
