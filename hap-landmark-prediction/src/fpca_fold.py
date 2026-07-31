"""
Refit the fPCA basis INSIDE every inner cross-validation fold.

Review item 3.  Until now the basis was fitted once per outcome on the at-risk curves of that
outcome's *outer* training patients, and then reused inside every inner CV fold.  The outer
held-out test patients never entered the basis, so the reported test AUROCs are not affected.
But the inner *validation* patients did contribute to the basis, so the CV-OOF AUROC used to
CHOOSE the configuration -- and the OOF predictions used to fit the recalibrators -- were not
fully out-of-fold for the trajectory configurations.

That matters here because the septic-shock CV margins are tiny (0.8388 vs 0.8388), so even a
small optimism could decide which configuration is selected.

This module rebuilds, for an arbitrary set of fold-training patients:
    at-risk prefix curves -> mean curve -> SVD loadings -> projection of the fold-validation
    curves -> current / cummean / slope descriptors
so that scripts 02 and 03 can call it once per fold.

The outer test evaluation is unchanged: the basis is refitted on the full outer training set
and applied to the test set, exactly as before.
"""
from __future__ import annotations
import os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import config as CFG

VITAL5 = {"맥박": "pulse", "SBP": "sbp", "DBP": "dbp", "체온": "temperature", "호흡": "respiration"}
GRID = np.arange(CFG.LANDMARK_MAX_DAY + 1)
N_COMP = CFG.N_FPCA_COMPONENTS
BOUNDS = {"pulse": (20, 250), "sbp": (40, 260), "dbp": (20, 180),
          "temperature": (30, 43), "respiration": (4, 60)}

_CURVES: dict | None = None       # {vital: (pids, days, curves)} -- built once, reused per fold


def _daily_means() -> pd.DataFrame:
    raw = Path(os.environ.get("HAP_VITALS_HIGHRES", CFG.VITALS_HIGHRES_PATH))
    v = pd.read_csv(raw, usecols=["PID", "rel_day", "vital_name", "value"])
    v = v[v.vital_name.isin(VITAL5) & v.rel_day.between(0, CFG.LANDMARK_MAX_DAY)].copy()
    v["vital"] = v.vital_name.map(VITAL5)
    lo = v.vital.map(lambda k: BOUNDS[k][0]); hi = v.vital.map(lambda k: BOUNDS[k][1])
    v = v[(v.value >= lo) & (v.value <= hi)]
    return (v.groupby(["PID", "vital", "rel_day"])["value"].mean()
             .rename("daily_mean").reset_index())


def build_curves() -> dict:
    """Causal cumulative curves for every (patient, landmark day). Built once, cached."""
    global _CURVES
    if _CURVES is not None:
        return _CURVES
    dm = _daily_means()
    out = {}
    for vital in VITAL5.values():
        sub = dm[dm.vital == vital]
        pids, days, curves = [], [], []
        for pid, g in sub.groupby("PID", sort=True):
            g = g.sort_values("rel_day")
            od, ov = g.rel_day.to_numpy(float), g.daily_mean.to_numpy(float)
            for t in GRID:
                m = od <= t
                if not m.any():
                    continue
                d, y = od[m], ov[m]
                pids.append(pid); days.append(int(t))
                curves.append(np.interp(GRID, d, y, left=y[0], right=y[-1]))
        out[vital] = (np.array(pids), np.array(days), np.vstack(curves))
    _CURVES = out
    return out


def _fit_basis(train_curves: np.ndarray):
    mean_curve = train_curves.mean(0)
    _, s, vt = np.linalg.svd(train_curves - mean_curve, full_matrices=False)
    comps = vt[:N_COMP].copy()
    for i in range(N_COMP):                       # deterministic sign convention
        j = np.argmax(np.abs(comps[i]))
        if comps[i, j] < 0:
            comps[i] *= -1
    return mean_curve, comps


def fpca_scores_for_fold(fit_pids, at_risk_keys) -> pd.DataFrame:
    """fPCA scores for EVERY (patient, landmark day), with the basis fitted only on the
    at-risk landmark curves of `fit_pids`.

    fit_pids     : patients allowed to contribute to the basis (the inner-training fold)
    at_risk_keys : set of (PID, day) that are in this outcome's at-risk risk set
    """
    curves = build_curves()
    fit = set(int(p) for p in fit_pids)
    merged = None
    for vital, (pids, days, C) in curves.items():
        mask = np.fromiter(((int(p) in fit) and ((int(p), int(d)) in at_risk_keys)
                            for p, d in zip(pids, days)), bool, len(pids))
        if mask.sum() < N_COMP + 1:
            raise RuntimeError(f"too few basis curves for {vital}: {int(mask.sum())}")
        mean_curve, comps = _fit_basis(C[mask])
        sc = (C - mean_curve) @ comps.T
        df = pd.DataFrame({"PID": pids, "day_from_dx": days})
        for i in range(N_COMP):
            df[f"{vital}_FPCA{i+1}"] = sc[:, i]
        merged = df if merged is None else merged.merge(df, on=["PID", "day_from_dx"], how="outer")
    return merged


def trajectory_features(base: pd.DataFrame, fp: list[str]):
    """current / cummean / slope; slope anchored on each component's first OBSERVED score."""
    pcs = []
    for _, g in base[["PID", "day_from_dx"] + fp].sort_values(["PID", "day_from_dx"]).groupby("PID"):
        g = g.copy()
        cur = g[["PID", "day_from_dx"] + fp].rename(columns={c: f"{c}_current" for c in fp})
        mn = g[fp].expanding().mean().reset_index(level=0, drop=True)
        mn.columns = [f"{c}_cummean" for c in fp]
        day = g["day_from_dx"].to_numpy(float)
        first_val = g[fp].bfill().iloc[0]
        first_day = {c: (day[g[c].notna().to_numpy()][0] if g[c].notna().any() else np.nan) for c in fp}
        elapsed = pd.DataFrame({c: day - first_day[c] for c in fp}, index=g.index).where(lambda d: d > 0)
        sl = g[fp].subtract(first_val, axis=1).div(elapsed).fillna(0.0)
        sl.columns = [f"{c}_slope_from_first_obs" for c in fp]
        pcs.append(pd.concat([cur[["PID", "day_from_dx"]],
                              cur.drop(columns=["PID", "day_from_dx"]), mn, sl], axis=1))
    tr = pd.concat(pcs, ignore_index=True)
    return tr, [c for c in tr.columns if c not in ["PID", "day_from_dx"]]
