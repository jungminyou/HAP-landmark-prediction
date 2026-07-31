"""
Export the fitted model objects, recalibration objects, and preprocessing objects for the
configuration selected for each outcome, so that a third party can evaluate the final models
without the patient-level data.

Writes to models/:
    {outcome}_model.json | .npz    the fitted XGBoost booster (JSON) or logistic coefficients
    {outcome}_preproc.npz          imputation means and standardization mean/SD, train-fitted
    {outcome}_calibrator.json      Platt (slope, intercept on the log-odds) and the isotonic knots
    {outcome}_features.json        the exact ordered feature list the model expects
    MODEL_CARD.md                  what each object is and how to apply it

Run after 00b, once per outcome (HAP_DATASET = that outcome's modelling table).
"""
from __future__ import annotations
import json, os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import config as CFG

from model_core import BinaryLogistic, vital_summary, patient_split
import importlib.util as _ilu
# 01_train_three_models has a numeric leading name; load it via importlib.
_spec = _ilu.spec_from_file_location("train01", Path(__file__).resolve().parent / "01_train_three_models.py")
train01 = _ilu.module_from_spec(_spec); _spec.loader.exec_module(train01)   # defines functions only; main() is guarded

OUT = CFG.MODELS_DIR
OUT.mkdir(exist_ok=True)


def main() -> None:
    outcome = os.environ.get("HAP_OUTCOME")
    if outcome is None:
        sys.exit("set HAP_OUTCOME to the outcome whose modelling table HAP_DATASET points at")

    rep, algo = CFG.BEST_CONFIG[outcome].split("/")
    F = train01.load_frames(outcome)
    work = train01.get_workset(outcome, F)
    trp, tep = patient_split(work, "y")
    trm = work["PID"].isin(trp).to_numpy()
    tem = work["PID"].isin(tep).to_numpy()
    y = work["y"].to_numpy()

    # feature matrix for the selected representation
    vs = F["vs"]
    vsum, vcols = vital_summary(vs, work[["PID", "day_from_dx"]])
    base = F["demo"] + F["lab"] + F["nursing"]
    if rep == "Summary":
        feats = vcols + base
        X = pd.concat([vsum[vcols].reset_index(drop=True),
                       work[base].reset_index(drop=True)], axis=1)[feats]
    else:
        traj, traj_cols = F["traj"], F["traj_cols"]
        tw = work[["PID", "day_from_dx"]].merge(
            traj.drop_duplicates(["PID", "day_from_dx"]), on=["PID", "day_from_dx"], how="left")
        feats = traj_cols + base
        X = pd.concat([tw[traj_cols].reset_index(drop=True),
                       work[base].reset_index(drop=True)], axis=1)[feats]
    X = X.apply(pd.to_numeric, errors="coerce").to_numpy(float)

    # preprocessing fitted on the training partition only
    tr = X[trm]
    mu = np.nanmean(tr, 0); sd = np.nanstd(tr, 0)
    mu = np.where(np.isfinite(mu), mu, 0.0)
    sd = np.where(np.isfinite(sd), sd, 1.0); sd[sd == 0] = 1.0
    xtr = (np.where(np.isnan(tr), mu, tr) - mu) / sd
    np.savez(OUT / f"{outcome}_preproc.npz", impute_mean=mu, scale_mean=mu, scale_sd=sd,
             feature_names=np.array(feats, dtype=object))
    json.dump({"representation": rep, "algorithm": algo, "features": list(feats)},
              open(OUT / f"{outcome}_features.json", "w"), indent=1)

    # fitted model
    if algo == "XGBoost":
        import xgboost as xgb
        spw = float((y[trm] == 0).sum() / max(1, (y[trm] == 1).sum()))
        clf = xgb.XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.04,
                                subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
                                reg_lambda=2.0, gamma=0.5, scale_pos_weight=spw,
                                eval_metric="logloss", random_state=CFG.RNG_SEED, n_jobs=1)
        clf.fit(xtr, y[trm])
        clf.get_booster().save_model(str(OUT / f"{outcome}_model.json"))
    else:
        mdl = BinaryLogistic().fit(xtr, y[trm])
        np.savez(OUT / f"{outcome}_model.npz", beta=mdl.beta,   # beta[0] = intercept
                 feature_names=np.array(feats, dtype=object))

    # ---- recalibration objects: REUSE the canonical calibrator that 03_recalibration_oof.py
    # fitted on its out-of-fold training predictions. That is the object behind Table 4 and
    # dca_oof_curves.csv. Re-deriving it here risked a different procedure (03 uses stratified
    # folds and, for trajectory models, refits the fPCA basis inside each fold; a simple
    # shuffle + array_split here did neither), so the exported calibrator could silently differ
    # from the reported one. We now copy 03's object verbatim instead of recomputing it.
    src_cal = CFG.RESULTS_DIR / "oof_calibrators" / f"{outcome}_calibrator.json"
    if not src_cal.exists():
        sys.exit(
            f"missing {src_cal}. Run 03_recalibration_oof.py for '{outcome}' before 12_export_models.py "
            f"so the exported calibrator is identical to the one behind Table 4."
        )
    cal_obj = json.loads(src_cal.read_text())
    # Guard: the saved calibrator must describe the same selected configuration we are exporting.
    if cal_obj.get("representation") != rep or cal_obj.get("algorithm") != algo:
        sys.exit(
            f"{src_cal} describes {cal_obj.get('representation')}/{cal_obj.get('algorithm')}, "
            f"but 12 is exporting {rep}/{algo}. Re-run 03 for '{outcome}'."
        )
    json.dump(cal_obj, open(OUT / f"{outcome}_calibrator.json", "w"), indent=1)
    platt_slope = float(cal_obj["platt"]["slope"])

    print(f"{outcome}: exported {CFG.BEST_CONFIG[outcome]} "
          f"({len(feats)} features, {int(trm.sum())} training rows, "
          f"Platt slope {platt_slope:.3f}; calibrator copied from 03)")


def _write_card() -> None:
    """One card describing all three exported models (written after the last outcome)."""
    import json as _j
    lines = ["# Model card\n",
             "Fitted objects for the configuration selected for each outcome by patient-level\n",
             "cross-validation within the training partition only.\n\n",
             "| outcome | selected configuration | features | model file | calibrator |\n",
             "|---|---|---|---|---|\n"]
    for o in CFG.OUTCOMES:
        fj = OUT / f"{o}_features.json"
        if not fj.exists():
            continue
        meta = _j.load(open(fj))
        mf = f"{o}_model.json" if meta["algorithm"] == "XGBoost" else f"{o}_model.npz"
        lines.append(f"| {o} | {meta['representation']}/{meta['algorithm']} | "
                     f"{len(meta['features'])} | `{mf}` | `{o}_calibrator.json` |\n")
    lines += ["\n## How to apply\n",
              "1. Build the feature matrix in the exact order given in `{outcome}_features.json`.\n",
              "2. Impute missing values with `impute_mean` and standardize with `scale_mean`/`scale_sd`\n",
              "   from `{outcome}_preproc.npz` (all fitted on the training partition only).\n",
              "3. Score with the model file.\n",
              "4. Recalibrate: `p_cal = sigmoid(slope * logit(p_raw) + intercept)` using the Platt\n",
              "   entry of `{outcome}_calibrator.json`, or apply the isotonic knots.\n\n",
              "## Intended use\n",
              "Research only. Single-centre, retrospective, internally validated. External validation\n",
              "and setting-specific recalibration are required before any clinical use.\n"]

    # Provenance is generated here (not hand-written) so a clean run cannot silently drop it.
    # For each outcome we record the feature schema hash and whether the exported calibrator is
    # byte-identical to the canonical out-of-fold calibrator behind Table 4.
    import hashlib as _h
    lines += ["\n## Provenance\n",
              "Generated by `12_export_models.py` on export. Each object below comes from the same\n",
              "run that produced it; the repository ships a synthetic **generator**\n",
              "(`src/00_make_synthetic_data.py`), not synthetic CSVs, so re-running on synthetic data\n",
              "reproduces the workflow but not these numbers.\n\n",
              "| outcome | feature schema sha256 (first 12) | calibrator == canonical OOF |\n",
              "|---|---|---|\n"]
    oof_dir = CFG.RESULTS_DIR / "oof_calibrators"
    for o in CFG.OUTCOMES:
        fj = OUT / f"{o}_features.json"
        if not fj.exists():
            continue
        schema = _j.dumps(_j.load(open(fj))["features"], ensure_ascii=False).encode()
        shash = _h.sha256(schema).hexdigest()[:12]
        mc = OUT / f"{o}_calibrator.json"; oc = oof_dir / f"{o}_calibrator.json"
        identical = "n/a"
        if mc.exists() and oc.exists():
            m = _j.load(open(mc)); c = _j.load(open(oc))
            identical = "yes" if (m.get("platt") == c.get("platt") and
                                  m.get("isotonic") == c.get("isotonic")) else "NO"
        lines.append(f"| {o} | `{shash}` | {identical} |\n")
    (OUT / "MODEL_CARD.md").write_text("".join(lines), encoding="utf-8")
    print(f"wrote {OUT/'MODEL_CARD.md'}")


if __name__ == "__main__":
    main()
    if os.environ.get("HAP_OUTCOME") == CFG.OUTCOMES[-1]:
        _write_card()
