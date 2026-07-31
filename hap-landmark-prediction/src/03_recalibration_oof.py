"""
Out-of-fold Platt and isotonic recalibration of the selected model for each outcome.

Recalibration functions are fitted on predictions that are out of fold with respect to the
training partition (5 patient-level folds, all preprocessing refitted inside each fold), then
applied once to the held-out test set. Fitting the recalibrator on in-sample training
predictions is also computed, for comparison, and is optimistic.

Platt scaling is a one-dimensional unpenalized logistic regression on the predicted LOG-ODDS.

Writes:
    recal_oof_compare.csv, dca_oof_curves.csv, cal_oof_curves.csv
"""
import sys, os
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as CFG
import fpca_fold

CFG.banner()
import sys, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression

RNG_SEED = CFG.RNG_SEED
DATASET = CFG.DATASET_PATH
VITALS = CFG.VITALS_PATH
LANDMARK_MAX_DAY = CFG.LANDMARK_MAX_DAY   # FIX: was hardcoded 25; read from config

def sigmoid(z): return 1/(1+np.exp(-np.clip(z,-30,30)))

class BinaryLogistic:
    def __init__(self,lr=0.04,l2=0.08,epochs=3000): self.lr=lr;self.l2=l2;self.epochs=epochs;self.beta=None
    def fit(self,X,y):
        Xb=np.c_[np.ones(X.shape[0]),X];rng=np.random.default_rng(RNG_SEED)
        self.beta=rng.normal(0,0.01,Xb.shape[1]);n=len(y)
        pos=max(1,y.sum());neg=max(1,n-y.sum());w=np.where(y==1,n/(2*pos),n/(2*neg))
        for _ in range(self.epochs):
            p=sigmoid(Xb@self.beta);g=Xb.T@((p-y)*w)/n;g[1:]+=self.l2*self.beta[1:];self.beta-=self.lr*g
        return self
    def predict_proba(self,X): return sigmoid(np.c_[np.ones(X.shape[0]),X]@self.beta)

import xgboost as xgb
def fit_xgb(xtr,ytr,xte):
    spw=(len(ytr)-ytr.sum())/max(1,ytr.sum())
    clf=xgb.XGBClassifier(n_estimators=300,max_depth=3,learning_rate=0.04,subsample=0.8,
        colsample_bytree=0.8,min_child_weight=5,reg_lambda=2.0,gamma=0.5,scale_pos_weight=spw,
        eval_metric="logloss",random_state=RNG_SEED,n_jobs=1)
    clf.fit(xtr,ytr);return clf.predict_proba(xte)[:,1]

def standardize_fit(tr):
    mu=np.nanmean(tr,0);sd=np.nanstd(tr,0)
    mu=np.where(np.isfinite(mu),mu,0.0);sd=np.where(np.isfinite(sd),sd,1.0);sd[sd==0]=1.0
    return mu,sd
def standardize_apply(mat,mu,sd): return (np.where(np.isnan(mat),mu,mat)-mu)/sd

def trajectory_features(base,fp):
    """current / cummean / slope -- all strictly backward-looking.

    FIX (review item 5-2): the slope is anchored on each component's FIRST OBSERVED
    score and the day it was observed, not on day 0.  Anchoring on day 0 made `first`
    NaN for the 12.3% of patients whose day-0 score is missing (their first vital
    recording comes later); every slope then became NaN and the trailing fillna(0.0)
    collapsed the descriptor to zero for all of their landmark days.
    """
    pcs=[]
    for _,g in base[["PID","day_from_dx"]+fp].sort_values(["PID","day_from_dx"]).groupby("PID"):
        g=g.copy()
        cur=g[["PID","day_from_dx"]+fp].rename(columns={c:f"{c}_current" for c in fp})
        mn=g[fp].expanding().mean().reset_index(level=0,drop=True)
        mn.columns=[f"{c}_cummean" for c in fp]
        day=g["day_from_dx"].to_numpy(float)
        first_val=g[fp].bfill().iloc[0]                       # first non-missing score
        first_day={c:(day[g[c].notna().to_numpy()][0] if g[c].notna().any() else np.nan) for c in fp}
        elapsed=pd.DataFrame({c:day-first_day[c] for c in fp},index=g.index).where(lambda d:d>0)
        sl=g[fp].subtract(first_val,axis=1).div(elapsed).fillna(0.0)
        sl.columns=[f"{c}_slope_from_first_obs" for c in fp]
        pcs.append(pd.concat([cur[["PID","day_from_dx"]],
                              cur.drop(columns=["PID","day_from_dx"]),mn,sl],axis=1))
    tr=pd.concat(pcs,ignore_index=True)
    return tr,[c for c in tr.columns if c not in ["PID","day_from_dx"]]

def vital_summary(vs,keys):
    VITAL5={"\ub9e5\ubc15","SBP","DBP","\uccb4\uc628","\ud638\ud761"}
    v=vs[vs["vital_name"].isin(VITAL5)].rename(columns={"rel_day":"day_from_dx"})
    stats=["mean","min","max","median","std","count"]
    wide=v.pivot_table(index=["PID","day_from_dx"],columns="vital_name",values=stats,aggfunc="first")
    wide.columns=[f"vs_{vn}_{st}" for st,vn in wide.columns];wide=wide.reset_index()
    m=keys.merge(wide,on=["PID","day_from_dx"],how="left")
    return m,[c for c in m.columns if c.startswith("vs_")]

def patient_split(df,outcome):
    rng=np.random.default_rng(RNG_SEED);py=df.groupby("PID")[outcome].max().reset_index();tr=[];te=[]
    for cls in [0,1]:
        v=py.loc[py[outcome]==cls,"PID"].to_numpy().copy();rng.shuffle(v)
        n=max(1,int(round(len(v)*0.30)));te.extend(v[:n]);tr.extend(v[n:])
    return np.array(tr),np.array(te)

# ---- metrics ----
def auc_roc(y,s):
    y=np.asarray(y);s=np.asarray(s);npos=y.sum();nneg=len(y)-npos
    if npos==0 or nneg==0: return np.nan
    o=np.argsort(s);r=np.empty(len(s));ss=s[o];i=0
    while i<len(s):
        j=i+1
        while j<len(s) and ss[j]==ss[i]: j+=1
        r[o[i:j]]=(i+1+j)/2;i=j
    return (r[y==1].sum()-npos*(npos+1)/2)/(npos*nneg)
def brier(y,p): return float(np.mean((p-y)**2))
def ece(y,p,bins=10):
    edges=np.linspace(0,1,bins+1);e=0.0;n=len(y)
    for i in range(bins):
        m=(p>=edges[i])&(p<edges[i+1]) if i<bins-1 else (p>=edges[i])&(p<=edges[i+1])
        if m.sum()>0: e+=m.sum()/n*abs(y[m].mean()-p[m].mean())
    return e
def cal_slope(y,p):
    eps=1e-6;pc=np.clip(p,eps,1-eps);logit=np.log(pc/(1-pc))
    lr=LogisticRegression(fit_intercept=True,C=1e6,solver='lbfgs',max_iter=1000)
    lr.fit(logit.reshape(-1,1),y);return float(lr.coef_[0][0])
def cal_intercept(y,p):
    eps=1e-6;pc=np.clip(p,eps,1-eps);logit=np.log(pc/(1-pc))
    lr=LogisticRegression(fit_intercept=True,C=1e6,solver='lbfgs',max_iter=1000)
    lr.fit(logit.reshape(-1,1),y);return float(lr.intercept_[0])
def net_benefit(y,s,pt):
    yp=(s>=pt).astype(int);tp=((yp==1)&(y==1)).sum();fp=((yp==1)&(y==0)).sum();n=len(y)
    return tp/n-(fp/n)*(pt/(1-pt))

# ---- load data ----
# The fPCA basis is refit per outcome, so each outcome MUST be scored on its own modelling
# table. Loading one table for all three (the old behaviour) scored septic shock on whatever
# table HAP_DATASET happened to point at -- and run_all.sh leaves it on the composite table
# after the loop, so shock recalibration/DCA silently used the composite basis (AUROC 0.769
# instead of 0.754). load_outcome_frames() rebinds the module globals to the requested
# outcome's table and is called at the top of every loop iteration below.
def _table_for(outcome):
    env = os.environ.get("HAP_DATASET")
    if env:
        p = Path(env)
        for oc in ("aki", "shock", "composite"):
            if p.name == f"modelling_table_{oc}.csv":
                return p.with_name(f"modelling_table_{outcome}.csv")
        return p
    return CFG.REPO_ROOT / "data" / "fpca" / f"modelling_table_{outcome}.csv"


def load_outcome_frames(outcome):
    """Rebind df/fpca/lab/nursing/base/traj/traj_cols to this outcome's own table."""
    global df, fpca, lab, demo, nursing, base, traj, traj_cols
    df = pd.read_csv(_table_for(outcome))
    fpca = [c for c in df.columns if "FPCA" in c]
    lab = [c for c in df.columns if "[Whole blood]" in c or "[Serum]" in c]
    demo = ["Sex", "Age"]
    meta = ["PID", "day_from_dx", "first_shock_day", "first_aki_day", "primary_at_risk",
            "secondary_at_risk", "exploratory_at_risk", "primary_any_early_complication",
            "secondary_septic_shock", "exploratory_any_AKI"]
    OBSERVATION_FLAGS = ["pulse_observed", "sbp_observed", "dbp_observed",
                         "temperature_observed", "respiration_observed",
                         "endpoint_day", "horizon_observed_shock", "horizon_observed_aki",
                         "horizon_observed_composite"]
    nursing = [c for c in df.columns if c not in fpca + lab + demo + meta + OBSERVATION_FLAGS]
    traj, traj_cols = trajectory_features(df, fpca)
    base = demo + lab + nursing


# initial load (aki) so module-level references resolve; the loop reloads per outcome.
load_outcome_frames("aki")
vs=pd.read_csv(VITALS)

# FIX: read the selected configuration from config.py (was hardcoded and could drift
# out of sync with what 02_nested_cv_selection.py actually selects).
BEST={o:tuple(c.split("/")) for o,c in CFG.BEST_CONFIG.items()}
NAME={"aki":"AKI","shock":"Septic shock","composite":"Composite"}

# ---- observation censoring (00d_observation_censor.py) ----------------------------------
# Keep only landmark rows whose 3-day horizon was actually observed.  A row with no outcome in
# the horizon AND a horizon extending past the patient's last clinical record is censored, not
# labelled negative.  If the column is absent (e.g. a synthetic table built without 00d) the
# filter is a no-op and a warning is printed once.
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

def get_workset(outcome):
    if outcome=="shock":
        w=df[df["secondary_at_risk"]==1].copy();t=w["day_from_dx"]
        w["y"]=((w["first_shock_day"]>t)&(w["first_shock_day"]<=t+3)).astype(int)
    elif outcome=="aki":
        w=df[df["exploratory_at_risk"]==1].copy();t=w["day_from_dx"]
        w["y"]=((w["first_aki_day"]>t)&(w["first_aki_day"]<=t+3)).astype(int)
    else:  # composite
        w0=df[df["secondary_at_risk"]==1].copy();t0=w0["day_from_dx"]
        aa=(w0["first_aki_day"].notna())&(w0["first_aki_day"]<=t0)
        w=w0[~aa].copy().reset_index(drop=True);t=w["day_from_dx"]
        s3=((w["first_shock_day"]>t)&(w["first_shock_day"]<=t+3))
        a3=((w["first_aki_day"]>t)&(w["first_aki_day"]<=t+3))
        w["y"]=((s3)|(a3)).astype(int)
    return apply_observation_censoring(w.reset_index(drop=True), outcome)


def build_X(work, rep):
    traj_w=work[["PID","day_from_dx"]].merge(traj.drop_duplicates(["PID","day_from_dx"]),
             on=["PID","day_from_dx"],how="left").reset_index(drop=True)
    vsum_w,vsum_cols=vital_summary(vs,work[["PID","day_from_dx"]])
    if rep=="Summary":
        X=pd.concat([vsum_w[vsum_cols].reset_index(drop=True),work[base].reset_index(drop=True)],axis=1)
    else:
        X=pd.concat([traj_w[traj_cols].reset_index(drop=True),work[base].reset_index(drop=True)],axis=1)
    return X.apply(pd.to_numeric,errors="coerce").to_numpy(float)

def fit_predict(rep,algo,xtr,ytr,xte):
    if algo=="XGBoost": return fit_xgb(xtr,ytr,xte)
    else: return BinaryLogistic().fit(xtr,ytr).predict_proba(xte)

def kfold_patient(pids_train, y_by_pid, k=5):
    """patient-level stratified k-fold indices"""
    rng=np.random.default_rng(RNG_SEED)
    pos=[p for p in pids_train if y_by_pid[p]==1]
    neg=[p for p in pids_train if y_by_pid[p]==0]
    rng.shuffle(pos);rng.shuffle(neg)
    folds=[[] for _ in range(k)]
    for i,p in enumerate(pos): folds[i%k].append(p)
    for i,p in enumerate(neg): folds[i%k].append(p)
    return folds

print("="*90)
print("item 3: in-sample vs out-of-fold Platt/Isotonic recalibration comparison")
print("="*90)

rows=[]
STORE_CURVES={}
for oc in ["aki","shock","composite"]:
    load_outcome_frames(oc)   # rebind df/traj/etc to THIS outcome's table (fPCA basis is per-outcome)
    rep,algo=BEST[oc]
    work=get_workset(oc)
    trp,tep=patient_split(work,'y')
    trm=work["PID"].isin(trp).to_numpy();tem=work["PID"].isin(tep).to_numpy()
    y=work['y'].to_numpy();ytr,yte=y[trm],y[tem]
    X=build_X(work,rep)
    mu,sd=standardize_fit(X[trm])
    xtr=standardize_apply(X[trm],mu,sd);xte=standardize_apply(X[tem],mu,sd)

    # test (final model: all train )
    p_te=fit_predict(rep,algo,xtr,ytr,xte)

    # --- in-sample train ( ) ---
    p_tr_insample=fit_predict(rep,algo,xtr,ytr,xtr)

    # --- OOF train ( ) ---
    train_pids=work.loc[trm,"PID"].to_numpy()
    y_by_pid=work.groupby("PID")['y'].max().to_dict()
    folds=kfold_patient(list(dict.fromkeys(train_pids)), y_by_pid, k=5)
    p_tr_oof=np.full(len(ytr),np.nan)
    # train
    train_idx=np.where(trm)[0]
    train_pid_arr=work["PID"].to_numpy()[train_idx]
    for f in range(5):
        val_pids=set(folds[f])
        val_mask=np.array([pid in val_pids for pid in train_pid_arr])
        fit_mask=~val_mask
        if val_mask.sum()==0 or fit_mask.sum()==0: continue
        # FIX (review item 7-1): imputation + scaling are refitted INSIDE each fold, on the
        # inner-training rows only.  Previously xtr had been standardized with the mean/SD of
        # the whole training partition, so validation-fold rows leaked into those statistics
        # and the "out-of-fold" predictions were not fully out-of-fold.
        # FIX (review item 3): for a trajectory configuration the fPCA BASIS is also refitted
        # inside the fold, on the at-risk curves of the inner-training patients only, so the
        # OOF predictions the recalibrator is fitted on are genuinely out-of-fold.
        if rep=="Trajectory":
            at_risk_keys=set(map(tuple, work[["PID","day_from_dx"]].astype(int).to_numpy()))
            fit_pids=[p for p in dict.fromkeys(train_pids) if p not in val_pids]
            fold_fp=fpca_fold.fpca_scores_for_fold(fit_pids, at_risk_keys)
            fold_fp_cols=[c for c in fold_fp.columns if "_FPCA" in c]
            fold_base=work[["PID","day_from_dx"]].merge(fold_fp,on=["PID","day_from_dx"],how="left")
            f_traj,f_traj_cols=fpca_fold.trajectory_features(fold_base,fold_fp_cols)
            f_traj_w=work[["PID","day_from_dx"]].merge(
                f_traj.drop_duplicates(["PID","day_from_dx"]),on=["PID","day_from_dx"],how="left")
            X_fold=pd.concat([f_traj_w[f_traj_cols].reset_index(drop=True),
                              work[base].reset_index(drop=True)],axis=1
                             ).apply(pd.to_numeric,errors="coerce").to_numpy(float)
        else:
            X_fold=X
        Xtr_raw=X_fold[trm]
        mu_f,sd_f=standardize_fit(Xtr_raw[fit_mask])
        xf=standardize_apply(Xtr_raw[fit_mask],mu_f,sd_f)
        xv=standardize_apply(Xtr_raw[val_mask],mu_f,sd_f)
        p_fold=fit_predict(rep,algo,xf,ytr[fit_mask],xv)
        p_tr_oof[val_mask]=p_fold

    # calibration fit: in-sample vs OOF
    for method,p_tr in [("in-sample",p_tr_insample),("OOF",p_tr_oof)]:
        valid=~np.isnan(p_tr)
        # FIX (review item 7-2): Platt scaling is a logistic recalibration of the predicted
        # LOG-ODDS, unpenalised -- as stated in Methods.  The previous code regressed on the
        # raw probability with sklearn's default L2 penalty (C=1.0), which is a different
        # transform and shrank the recalibration slope toward zero.
        eps=1e-6
        lg_tr=np.log(np.clip(p_tr[valid],eps,1-eps)/(1-np.clip(p_tr[valid],eps,1-eps)))
        lg_te=np.log(np.clip(p_te,eps,1-eps)/(1-np.clip(p_te,eps,1-eps)))
        platt=LogisticRegression(C=1e6,solver='lbfgs',max_iter=1000).fit(lg_tr.reshape(-1,1),ytr[valid])
        p_te_platt=platt.predict_proba(lg_te.reshape(-1,1))[:,1]
        iso=IsotonicRegression(out_of_bounds="clip").fit(p_tr[valid],ytr[valid])
        p_te_iso=iso.predict(p_te)
        for cal_name,sc in [("Raw",p_te),("Platt",p_te_platt),("Isotonic",p_te_iso)]:
            rows.append({"outcome":NAME[oc],"fit":method,"cal":cal_name,
                "AUROC":round(auc_roc(yte,sc),3),"Brier":round(brier(yte,sc),3),
                "cal_slope":round(cal_slope(yte,sc),3),"cal_intercept":round(cal_intercept(yte,sc),3),"ECE":round(ece(yte,sc),3),
                "NB10":round(net_benefit(yte,sc,0.10),3)})
        # OOF test saved ()
        if method=="OOF":
            STORE_CURVES[oc]={"y":yte.copy(),"raw":p_te.copy(),
                              "platt":p_te_platt.copy(),"iso":p_te_iso.copy(),
                              "prev":float(yte.mean())}
            # Persist the calibrator fitted on these OOF training predictions. This is the
            # SAME object that produced the Table 4 recalibration and the dca_oof_curves.csv
            # net benefits. 12_export_models.py reuses it verbatim rather than refitting, so
            # the released {outcome}_calibrator.json cannot diverge from the reported OOF
            # procedure (stratified 5-fold, per-fold fPCA basis refit for trajectory models).
            CALIB_DIR = CFG.RESULTS_DIR / "oof_calibrators"
            CALIB_DIR.mkdir(parents=True, exist_ok=True)
            import json as _json
            _obj = {
                "outcome": oc,
                "representation": rep,
                "algorithm": algo,
                "platt": {"applies_to": "logit of the model probability",
                          "slope": float(platt.coef_[0][0]),
                          "intercept": float(platt.intercept_[0]),
                          "formula": "p_cal = sigmoid(slope * logit(p_raw) + intercept)"},
                "isotonic": {"applies_to": "the model probability directly",
                             "x": [float(v) for v in iso.X_thresholds_],
                             "y": [float(v) for v in iso.y_thresholds_]},
                "fitted_on": "out-of-fold predictions from stratified 5-fold patient-level CV "
                             "within the training partition; per-fold fPCA basis refit for "
                             "trajectory configurations",
                "n_oof_rows": int(valid.sum()),
            }
            _json.dump(_obj, open(CALIB_DIR / f"{oc}_calibrator.json", "w"), indent=1)

res=pd.DataFrame(rows)
res.to_csv(CFG.RESULTS_DIR / "recal_oof_compare.csv",index=False)

# saved (DCA per-threshold + calibration bins) - OOF
import json
THRESH=[round(0.02*k,2) for k in range(1,21)]
dca_rows=[];cal_rows=[]
for oc,S in STORE_CURVES.items():
    y=S["y"];prev=S["prev"]
    for pt in THRESH:
        row={"outcome":NAME[oc],"pt":pt,"prev":round(prev,4),
             "NB_raw":round(net_benefit(y,S["raw"],pt),6),
             "NB_platt":round(net_benefit(y,S["platt"],pt),6),
             "NB_iso":round(net_benefit(y,S["iso"],pt),6),
             "NB_treat_all":round(prev-(1-prev)*(pt/(1-pt)),6)}
        dca_rows.append(row)
    # calibration curve (10 bins) raw & platt
    for lbl,p in [("raw",S["raw"]),("platt",S["platt"])]:
        edges=np.linspace(0,1,11)
        for b in range(10):
            m=(p>=edges[b])&(p<edges[b+1]) if b<9 else (p>=edges[b])&(p<=edges[b+1])
            if m.sum()>0:
                cal_rows.append({"outcome":NAME[oc],"which":lbl,"bin":b,
                    "mean_pred":round(float(p[m].mean()),6),
                    "obs_freq":round(float(y[m].mean()),6),"n":int(m.sum())})
pd.DataFrame(dca_rows).to_csv(CFG.RESULTS_DIR / "dca_oof_curves.csv",index=False)
pd.DataFrame(cal_rows).to_csv(CFG.RESULTS_DIR / "cal_oof_curves.csv",index=False)

# : outcome in-sample vs OOF
for oc in ["AKI","Septic shock","Composite"]:
    print(f"\n{'='*90}\n{oc}\n{'='*90}")
    sub=res[res["outcome"]==oc]
    print(f"{'fit':11} {'cal':9} {'AUROC':>6} {'Brier':>6} {'CalS':>7} {'ECE':>6} {'NB':>7}")
    for _,r in sub.iterrows():
        print(f"{r['fit']:11} {r['cal']:9} {r['AUROC']:>6.3f} {r['Brier']:>6.3f} {r['cal_slope']:>7.3f} {r['ECE']:>6.3f} {r['NB10']:>+7.3f}")
print("\nsaved: recal_oof_compare.csv, dca_oof_curves.csv, cal_oof_curves.csv, "
      "oof_calibrators/{aki,shock,composite}_calibrator.json")
