"""
Subgroup performance and the day-index sensitivity analysis.

Subgroups: sex, and age dichotomized at 75 years, evaluated within the held-out test set using
the configuration selected for that outcome. Reported with patient-cluster bootstrap CIs.

Sensitivity: refit the selected configuration with the day index (days since diagnosis) added
to the feature set, to show that the primary results are not driven by calendar time.

Writes:
    three_model_subgroup.csv, three_model_sensitivity.csv
"""
import sys, os
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as CFG

CFG.banner()
import numpy as np, pandas as pd
from pathlib import Path
import warnings
import xgboost as xgb

vs=pd.read_csv(CFG.VITALS_PATH)
OUT = CFG.RESULTS_DIR; RNG_SEED = CFG.RNG_SEED

def sigmoid(z): return 1/(1+np.exp(-np.clip(z,-35,35)))
def psplit(d,o):
    rng=np.random.default_rng(RNG_SEED);py=d.groupby("PID")[o].max().reset_index();tr=[];te=[]
    for cls in [0,1]:
        v=py.loc[py[o]==cls,"PID"].to_numpy().copy();rng.shuffle(v)
        n=max(1,int(round(len(v)*0.30)));te.extend(v[:n]);tr.extend(v[n:])
    return np.array(tr),np.array(te)
def stdz(m,trm,tem):
    tr=m[trm];te=m[tem]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore");mu=np.nanmean(tr,0);sd=np.nanstd(tr,0)
    mu=np.where(np.isfinite(mu),mu,0.0);sd=np.where(np.isfinite(sd),sd,1.0);sd[sd==0]=1.0
    return (np.where(np.isnan(tr),mu,tr)-mu)/sd,(np.where(np.isnan(te),mu,te)-mu)/sd
def trajf(base,fp):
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
    v=vs[vs["vital_name"].isin(VITAL5)].rename(columns={"rel_day":"day_from_dx"});stats=["mean","min","max","median","std","count"]
    wide=v.pivot_table(index=["PID","day_from_dx"],columns="vital_name",values=stats,aggfunc="first")
    wide.columns=[f"vs_{vn}_{st}" for st,vn in wide.columns];wide=wide.reset_index()
    m=keys.merge(wide,on=["PID","day_from_dx"],how="left")
    return m,[c for c in m.columns if c.startswith("vs_")]
class BinaryLogistic:
    def __init__(self,lr=0.04,l2=0.08,epochs=3000): self.lr=lr;self.l2=l2;self.epochs=epochs;self.beta=None
    def fit(self,X,y):
        Xb=np.c_[np.ones(X.shape[0]),X];rng=np.random.default_rng(RNG_SEED);self.beta=rng.normal(0,0.01,Xb.shape[1]);n=len(y)
        pos=max(1,y.sum());neg=max(1,n-y.sum());w=np.where(y==1,n/(2*pos),n/(2*neg))
        for _ in range(self.epochs):
            p=sigmoid(Xb@self.beta);g=Xb.T@((p-y)*w)/n;g[1:]+=self.l2*self.beta[1:];self.beta-=self.lr*g
        return self
    def predict_proba(self,X): return sigmoid(np.c_[np.ones(X.shape[0]),X]@self.beta)
def fit_xgb(xtr,ytr,xte):
    spw=(len(ytr)-ytr.sum())/max(1,ytr.sum())
    clf=xgb.XGBClassifier(n_estimators=300,max_depth=3,learning_rate=0.04,subsample=0.8,colsample_bytree=0.8,min_child_weight=5,reg_lambda=2.0,gamma=0.5,scale_pos_weight=spw,eval_metric="logloss",random_state=RNG_SEED,n_jobs=1)
    clf.fit(xtr,ytr);return clf.predict_proba(xte)[:,1]
def auc_roc(y,s):
    y=np.asarray(y).astype(int);npos=y.sum();nneg=len(y)-npos
    if npos==0 or nneg==0:return np.nan
    o=np.argsort(s);ss=s[o];r=np.empty(len(s));i=0
    while i<len(s):
        j=i+1
        while j<len(s) and ss[j]==ss[i]:j+=1
        r[o[i:j]]=(i+1+j)/2;i=j
    return (r[y==1].sum()-npos*(npos+1)/2)/(npos*nneg)
def auc_pr(y,s):
    # Standard non-interpolated AP (sklearn); tie-order invariant. See model_core.auc_pr.
    from sklearn.metrics import average_precision_score
    y=np.asarray(y).astype(int)
    if y.sum()==0:return np.nan
    return float(average_precision_score(y,s))
def boot_ci(pid,y,s,n=CFG.N_BOOTSTRAP):
    pid=np.asarray(pid);y=np.asarray(y);s=np.asarray(s);up=np.unique(pid);rng=np.random.default_rng(RNG_SEED);v=[]
    for _ in range(n):
        samp=rng.choice(up,len(up),replace=True);idx=np.concatenate([np.where(pid==p)[0] for p in samp]);yy=y[idx]
        if 0<yy.sum()<len(yy):v.append(auc_roc(yy,s[idx]))
    return (np.percentile(v,2.5),np.percentile(v,97.5)) if v else (np.nan,np.nan)

def _table_for(outcome):
    env=os.environ.get("HAP_DATASET")
    if env:
        p=Path(env)
        for oc in ("aki","shock","composite"):
            if p.name==f"modelling_table_{oc}.csv":
                return p.with_name(f"modelling_table_{outcome}.csv")
        return p
    return CFG.REPO_ROOT/"data"/"fpca"/f"modelling_table_{outcome}.csv"

def load_outcome_frames(outcome):
    """Rebind df and feature-block lists to this outcome's own table (per-outcome fPCA basis)."""
    global df,fpca,lab,demo,nursing,traj,tcols
    df=pd.read_csv(_table_for(outcome))
    fpca=[c for c in df.columns if "_FPCA" in c];lab=[c for c in df.columns if "[Whole blood]" in c or "[Serum]" in c];demo=["Sex","Age"]
    meta=["PID","day_from_dx","first_shock_day","first_aki_day","complications","complication_day","primary_at_risk","secondary_at_risk","exploratory_at_risk","primary_any_early_complication","secondary_septic_shock","exploratory_any_AKI"]
    OBSERVATION_FLAGS=["pulse_observed","sbp_observed","dbp_observed",
                       "temperature_observed","respiration_observed",
                       "endpoint_day","horizon_observed_shock","horizon_observed_aki",
                       "horizon_observed_composite"]
    nursing=[c for c in df.columns if c not in fpca+lab+demo+meta+OBSERVATION_FLAGS]
    traj,tcols=trajf(df,fpca)

load_outcome_frames("aki")   # initial load; the outcome loops reload per outcome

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

def get_work(oc):
    if oc=="shock":
        ar=(df['secondary_at_risk']==1)|(df['secondary_at_risk']==True);w=df[ar].copy().reset_index(drop=True)
        t=w['day_from_dx'];w['y']=((w['first_shock_day']>t)&(w['first_shock_day']<=t+3)).astype(int)
    elif oc=="aki":
        ar=(df['exploratory_at_risk']==1)|(df['exploratory_at_risk']==True);w=df[ar].copy().reset_index(drop=True)
        t=w['day_from_dx'];w['y']=((w['first_aki_day']>t)&(w['first_aki_day']<=t+3)).astype(int)
    else:
        ar=(df['secondary_at_risk']==1)|(df['secondary_at_risk']==True);w0=df[ar].copy().reset_index(drop=True)
        t0=w0['day_from_dx'];aa=(w0['first_aki_day'].notna())&(w0['first_aki_day']<=t0);w=w0[~aa].copy().reset_index(drop=True)
        t=w['day_from_dx'];s3=((w['first_shock_day']>t)&(w['first_shock_day']<=t+3));a3=((w['first_aki_day']>t)&(w['first_aki_day']<=t+3))
        w['y']=((s3)|(a3)).astype(int)
    return apply_observation_censoring(w, oc)

# best config: (feature set, method)
# FIX: read the selected configuration from config.py (was hardcoded).
_ALGO={"Logistic":"logistic","XGBoost":"xgb","LSTM":"lstm"}
BEST={o:(c.split("/")[0].lower(),_ALGO[c.split("/")[1]]) for o,c in CFG.BEST_CONFIG.items()}
NAME={"aki":"AKI","shock":"Septic shock","composite":"Composite"}

def build_and_predict(oc, include_day):
    w=get_work(oc)
    fs,method=BEST[oc]
    trp,tep=psplit(w,'y');trm=w["PID"].isin(trp).to_numpy();tem=w["PID"].isin(tep).to_numpy()
    y=w['y'].to_numpy()
    daycol=["day_from_dx"] if include_day else []
    base=daycol+demo+lab+nursing
    if fs=="trajectory":
        tw=w[["PID","day_from_dx"]].merge(traj.drop_duplicates(["PID","day_from_dx"]),on=["PID","day_from_dx"],how="left").reset_index(drop=True)
        X=pd.concat([tw[tcols].reset_index(drop=True),w[base].reset_index(drop=True)],axis=1)
        feat=tcols+base
    else:
        vsum,vcols=vital_summary(vs,w[["PID","day_from_dx"]])
        X=pd.concat([vsum[vcols].reset_index(drop=True),w[base].reset_index(drop=True)],axis=1)
        feat=vcols+base
    Xn=X[feat].apply(pd.to_numeric,errors="coerce").to_numpy(float)
    xtr,xte=stdz(Xn,trm,tem)
    if method=="xgb": s=fit_xgb(xtr,y[trm],xte)
    else: s=BinaryLogistic().fit(xtr,y[trm]).predict_proba(xte)
    return w,tem,y[tem],s

# ===== Subgroup =====
print("="*70);print("Subgroup ( model, each best config)");print("="*70)
sub_rows=[]
for oc in ["aki","shock","composite"]:
    load_outcome_frames(oc)   # per-outcome table (fPCA basis is outcome-specific)
    w,tem,yte,s=build_and_predict(oc,include_day=False)
    te=w[tem].reset_index(drop=True);pid=te["PID"].to_numpy();sex=te["Sex"].to_numpy();age=te["Age"].to_numpy()
    def sg(mask,label):
        yy=yte[mask];pp=s[mask];pd_=pid[mask]
        if len(np.unique(yy))<2: return dict(Outcome=NAME[oc],Group=label,n=int(mask.sum()),events=int(yy.sum()),AUROC=None,lo=None,hi=None,AUPRC=None)
        lo,hi=boot_ci(pd_,yy,pp)
        return dict(Outcome=NAME[oc],Group=label,n=int(mask.sum()),events=int(yy.sum()),AUROC=round(auc_roc(yy,pp),3),lo=round(lo,3),hi=round(hi,3),AUPRC=round(auc_pr(yy,pp),3))
    print(f"\n[{NAME[oc]}]")
    for mask,label in [(np.ones(len(yte),bool),"Overall"),(sex==1,"Male"),(sex==2,"Female"),(age<75,"Age <75"),(age>=75,"Age ≥75")]:
        r=sg(mask,label);sub_rows.append(r)
        au=f"{r['AUROC']:.3f} ({r['lo']:.3f}-{r['hi']:.3f})" if r['AUROC'] is not None else "—"
        print(f"  {label:10} n={r['n']:4} ev={r['events']:3}  AUROC {au}  AP {r['AUPRC']}")
pd.DataFrame(sub_rows).to_csv(OUT/"three_model_subgroup.csv",index=False)

# ===== Sensitivity: day_from_dx included =====
print("\n"+"="*70);print("Sensitivity: day_from_dx feature included vs excluded ( model)");print("="*70)
sens_rows=[]
for oc in ["aki","shock","composite"]:
    load_outcome_frames(oc)   # per-outcome table (fPCA basis is outcome-specific)
    _,_,yte0,s0=build_and_predict(oc,include_day=False)
    _,_,yte1,s1=build_and_predict(oc,include_day=True)
    a0=auc_roc(yte0,s0);a1=auc_roc(yte1,s1)
    sens_rows.append(dict(Outcome=NAME[oc],AUROC_excl_day=round(a0,3),AUROC_incl_day=round(a1,3),delta=round(a1-a0,3)))
    print(f"{NAME[oc]:14} excluded {a0:.3f} | included {a1:.3f} | Δ {a1-a0:+.3f}")
pd.DataFrame(sens_rows).to_csv(OUT/"three_model_sensitivity.csv",index=False)
print("\nsaved: three_model_subgroup.csv, three_model_sensitivity.csv")
