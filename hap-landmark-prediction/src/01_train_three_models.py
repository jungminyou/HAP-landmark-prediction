"""Train the five configurations for each outcome and write metrics + test predictions.

Definitions live in model_core.py (side-effect-free). This script's data loading, training,
and CSV writing run ONLY under main(), so importing it never overwrites results.
"""
from __future__ import annotations
import os, sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as CFG
import numpy as np, pandas as pd

from model_core import (
    sigmoid, patient_split, standardize, trajectory_features, vital_summary,
    BinaryLogistic, fit_xgb, NumpyLSTM, build_sequences,
    auc_roc, auc_pr, cluster_ci, class_metrics, net_benefit,
)

OUT = CFG.RESULTS_DIR


def _table_for(outcome):
    """Path to a specific outcome's modelling table. The fPCA basis is refit per outcome, so
    each outcome MUST be scored on its own table; using one table for all three would score
    (say) septic shock on the composite basis and silently change its metrics."""
    env = os.environ.get("HAP_DATASET")
    if env:
        p = Path(env)
        # If HAP_DATASET points at one outcome's table, redirect to the requested outcome's
        # sibling table in the same directory; otherwise use it as given.
        for oc in ("aki", "shock", "composite"):
            if p.name == f"modelling_table_{oc}.csv":
                return p.with_name(f"modelling_table_{outcome}.csv")
        return p
    return CFG.REPO_ROOT / "data" / "fpca" / f"modelling_table_{outcome}.csv"


def load_frames(outcome):
    """Load one OUTCOME's modelling table and the vital-summary table, and derive the
    feature-block column lists. No global side effects."""
    df = pd.read_csv(_table_for(outcome))
    fpca = [c for c in df.columns if "_FPCA" in c]
    lab = [c for c in df.columns if "[Whole blood]" in c or "[Serum]" in c]
    demo = ["Sex", "Age"]
    meta = ["PID", "day_from_dx", "first_shock_day", "first_aki_day", "complications",
            "complication_day", "primary_at_risk", "secondary_at_risk", "exploratory_at_risk",
            "primary_any_early_complication", "secondary_septic_shock", "exploratory_any_AKI"]
    # Bookkeeping columns emitted by 00b/00d that encode the censoring rule (and the patient's
    # discharge time). They are NOT predictors; excluding them keeps the counts at 101/116.
    OBSERVATION_FLAGS = ["pulse_observed", "sbp_observed", "dbp_observed",
                         "temperature_observed", "respiration_observed",
                         "endpoint_day", "horizon_observed_shock", "horizon_observed_aki",
                         "horizon_observed_composite"]
    nursing = [c for c in df.columns if c not in fpca + lab + demo + meta + OBSERVATION_FLAGS]
    traj, traj_cols = trajectory_features(df, fpca)
    vs = pd.read_csv(CFG.VITALS_PATH)
    return dict(df=df, fpca=fpca, lab=lab, demo=demo, nursing=nursing,
                traj=traj, traj_cols=traj_cols, vs=vs)


_CENSOR_WARNED = False
def apply_observation_censoring(w, outcome):
    global _CENSOR_WARNED
    col = f"horizon_observed_{outcome}"
    if col not in w.columns:
        if not _CENSOR_WARNED:
            print(f"  [warn] {col} absent - observation censoring NOT applied")
            _CENSOR_WARNED = True
        return w
    n0 = len(w)
    w = w[w[col] == 1].copy().reset_index(drop=True)
    print(f"  observation censoring ({outcome}): {n0} -> {len(w)} person-days "
          f"({n0-len(w)} censored, {100*(n0-len(w))/max(1,n0):.1f}%)")
    return w


def get_workset(outcome, F):
    """Build the at-risk, observation-censored workset for one outcome. F is load_frames()."""
    df = F["df"]
    if outcome == "shock":
        ar = (df['secondary_at_risk'] == 1) | (df['secondary_at_risk'] == True)
        work = df[ar].copy().reset_index(drop=True)
        t = work['day_from_dx']
        work['y'] = ((work['first_shock_day'] > t) & (work['first_shock_day'] <= t + 3)).astype(int)
    elif outcome == "aki":
        ar = (df['exploratory_at_risk'] == 1) | (df['exploratory_at_risk'] == True)
        work = df[ar].copy().reset_index(drop=True)
        t = work['day_from_dx']
        work['y'] = ((work['first_aki_day'] > t) & (work['first_aki_day'] <= t + 3)).astype(int)
    else:  # composite
        ar = (df['secondary_at_risk'] == 1) | (df['secondary_at_risk'] == True)
        w0 = df[ar].copy().reset_index(drop=True)
        t0 = w0['day_from_dx']
        aki_already = (w0['first_aki_day'].notna()) & (w0['first_aki_day'] <= t0)
        work = w0[~aki_already].copy().reset_index(drop=True)
        t = work['day_from_dx']
        s3 = ((work['first_shock_day'] > t) & (work['first_shock_day'] <= t + 3)).astype(int)
        a3 = ((work['first_aki_day'] > t) & (work['first_aki_day'] <= t + 3)).astype(int)
        work['y'] = ((s3 == 1) | (a3 == 1)).astype(int)
    return apply_observation_censoring(work, outcome)


def build_design(outcome, F):
    """Assemble the summary and trajectory design matrices and split masks for one outcome."""
    work = get_workset(outcome, F)
    trp, tep = patient_split(work, 'y')
    trm = work["PID"].isin(trp).to_numpy(); tem = work["PID"].isin(tep).to_numpy()
    y = work['y'].to_numpy()
    traj_w = work[["PID", "day_from_dx"]].merge(
        F["traj"].drop_duplicates(["PID", "day_from_dx"]), on=["PID", "day_from_dx"], how="left"
    ).reset_index(drop=True)
    vsum_w, vsum_cols = vital_summary(F["vs"], work[["PID", "day_from_dx"]])
    base_cols = F["demo"] + F["lab"] + F["nursing"]   # day_from_dx EXCLUDED (primary analysis)
    Xsum = pd.concat([vsum_w[vsum_cols].reset_index(drop=True),
                      work[base_cols].reset_index(drop=True)], axis=1).apply(pd.to_numeric, errors="coerce").to_numpy(float)
    Xtraj = pd.concat([traj_w[F["traj_cols"]].reset_index(drop=True),
                       work[base_cols].reset_index(drop=True)], axis=1).apply(pd.to_numeric, errors="coerce").to_numpy(float)
    return dict(work=work, trm=trm, tem=tem, y=y, Xsum=Xsum, Xtraj=Xtraj, vsum_cols=vsum_cols)


def main():
    metrics_rows = []; preds_store = {}
    for outcome in ["aki", "shock", "composite"]:
        F = load_frames(outcome)
        D = build_design(outcome, F)
        work, trm, tem, y = D["work"], D["trm"], D["tem"], D["y"]
        ytr, yte = y[trm], y[tem]; pid_te = work.loc[tem, "PID"].to_numpy()
        xs_tr, xs_te = standardize(D["Xsum"], trm, tem)
        xt_tr, xt_te = standardize(D["Xtraj"], trm, tem)

        scores = {}
        scores["Summary/Logistic"] = BinaryLogistic().fit(xs_tr, ytr).predict_proba(xs_te)
        scores["Summary/XGBoost"] = fit_xgb(xs_tr, ytr, xs_te)
        scores["Trajectory/Logistic"] = BinaryLogistic().fit(xt_tr, ytr).predict_proba(xt_te)
        scores["Trajectory/XGBoost"] = fit_xgb(xt_tr, ytr, xt_te)
        seq_feats = F["fpca"] + F["lab"] + F["demo"] + F["nursing"]
        Xseq, mask = build_sequences(work, seq_feats, trm, tem)
        lstm = NumpyLSTM(input_dim=len(seq_feats), hidden_dim=16).fit(Xseq[trm], mask[trm], ytr, epochs=25)
        scores["Trajectory/LSTM"] = lstm.predict_proba(Xseq[tem], mask[tem])

        BEST_CFG = CFG.BEST_CONFIG[outcome]
        if BEST_CFG == "Summary/XGBoost":
            best_tr = fit_xgb(xs_tr, ytr, xs_tr)
        elif BEST_CFG == "Trajectory/XGBoost":
            best_tr = fit_xgb(xt_tr, ytr, xt_tr)
        elif BEST_CFG == "Summary/Logistic":
            best_tr = BinaryLogistic().fit(xs_tr, ytr).predict_proba(xs_tr)
        else:
            best_tr = BinaryLogistic().fit(xt_tr, ytr).predict_proba(xt_tr)
        pd.DataFrame({"y_true": ytr, "best_train_score": best_tr}).to_csv(
            OUT / f"three_model_trainpreds_{outcome}.csv", index=False)

        preds_store[outcome] = pd.DataFrame({"PID": pid_te, "y_true": yte, **scores})
        print(f"\n=== {outcome.upper()} (at-risk {len(work)}, {int(y.sum())}, test {int(yte.sum())}) ===")
        for cfg, sc in scores.items():
            au = auc_roc(yte, sc); ap = auc_pr(yte, sc)
            cm = class_metrics(yte, sc, 0.10); nb = net_benefit(yte, sc, 0.10)
            lo, hi = cluster_ci(pid_te, yte, sc, auc_roc)
            metrics_rows.append(dict(Outcome=outcome, Config=cfg, AUROC=au, AUROC_lo=lo, AUROC_hi=hi, AUPRC=ap,
                Bal_acc=cm["Bal_acc"], Recall=cm["Recall"], Precision=cm["Precision"], F1=cm["F1"], Brier=cm["Brier"], NB10=nb))
            print(f"  {cfg:22} AUROC {au:.3f} ({lo:.3f}-{hi:.3f})  AP {ap:.3f}  Brier {cm['Brier']:.3f}  NB {nb:+.3f}")

    pd.DataFrame(metrics_rows).to_csv(OUT / "three_model_metrics.csv", index=False)
    for oc, pdf in preds_store.items():
        pdf.to_csv(OUT / f"three_model_preds_{oc}.csv", index=False)
    print("\nsaved: three_model_metrics.csv + three_model_preds_{aki,shock,composite}.csv")


if __name__ == "__main__":
    CFG.banner()
    main()
