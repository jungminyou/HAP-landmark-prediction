"""
What each feature block contributes on its own (Table 5).

Two questions:
  1. Within the trajectory representation, which descriptor carries the signal -- the current
     level of each fPCA component, its cumulative mean, or its slope?
  2. How far does each single source (vital signs, laboratory, nursing) get on its own, and
     does the cumulative trajectory encoding beat the same-day summary encoding of the same
     vital signs?

All single-source models use XGBoost on the identical patient-level partition.

Writes:
    trajectory_value_analysis.csv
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
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.font_manager as fm

for fp in [f.fname for f in fm.fontManager.ttflist if f.name=="Liberation Sans"]: fm.fontManager.addfont(fp)
matplotlib.rcParams["font.family"]="Liberation Sans"; matplotlib.rcParams["pdf.fonttype"]=42; matplotlib.rcParams["axes.unicode_minus"]=False

vs=pd.read_csv(CFG.VITALS_PATH)
R = CFG.RESULTS_DIR; FIG = CFG.FIGURES_DIR; RNG_SEED = CFG.RNG_SEED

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
def fitx(xtr,ytr,xte):
    spw=(len(ytr)-ytr.sum())/max(1,ytr.sum())
    clf=xgb.XGBClassifier(n_estimators=300,max_depth=3,learning_rate=0.04,subsample=0.8,colsample_bytree=0.8,min_child_weight=5,reg_lambda=2.0,gamma=0.5,scale_pos_weight=spw,eval_metric="logloss",random_state=RNG_SEED,n_jobs=1)
    clf.fit(xtr,ytr);return clf.predict_proba(xte)[:,1]
def auc(y,s):
    y=np.asarray(y).astype(int);npos=y.sum();nneg=len(y)-npos
    if npos==0 or nneg==0:return np.nan
    o=np.argsort(s);ss=s[o];r=np.empty(len(s));i=0
    while i<len(s):
        j=i+1
        while j<len(s) and ss[j]==ss[i]:j+=1
        r[o[i:j]]=(i+1+j)/2;i=j
    return (r[y==1].sum()-npos*(npos+1)/2)/(npos*nneg)
def vital_summary(vs,keys):
    VITAL5={"\ub9e5\ubc15","SBP","DBP","\uccb4\uc628","\ud638\ud761"}
    v=vs[vs["vital_name"].isin(VITAL5)].rename(columns={"rel_day":"day_from_dx"});stats=["mean","min","max","median","std","count"]
    wide=v.pivot_table(index=["PID","day_from_dx"],columns="vital_name",values=stats,aggfunc="first")
    wide.columns=[f"vs_{vn}_{st}" for st,vn in wide.columns];wide=wide.reset_index()
    m=keys.merge(wide,on=["PID","day_from_dx"],how="left")
    return m,[c for c in m.columns if c.startswith("vs_")]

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
    global df,fpca,lab,demo,nursing,traj,tcols,cur_cols,mean_cols,slope_cols
    df=pd.read_csv(_table_for(outcome))
    fpca=[c for c in df.columns if "_FPCA" in c];lab=[c for c in df.columns if "[Whole blood]" in c or "[Serum]" in c];demo=["Sex","Age"]
    meta=["PID","day_from_dx","first_shock_day","first_aki_day","complications","complication_day","primary_at_risk","secondary_at_risk","exploratory_at_risk","primary_any_early_complication","secondary_septic_shock","exploratory_any_AKI"]
    OBSERVATION_FLAGS=["pulse_observed","sbp_observed","dbp_observed",
                       "temperature_observed","respiration_observed",
                       "endpoint_day","horizon_observed_shock","horizon_observed_aki",
                       "horizon_observed_composite"]
    nursing=[c for c in df.columns if c not in fpca+lab+demo+meta+OBSERVATION_FLAGS]
    traj,tcols=trajf(df,fpca)
    cur_cols=[c for c in tcols if c.endswith("_current")];mean_cols=[c for c in tcols if c.endswith("_cummean")];slope_cols=[c for c in tcols if c.endswith("_slope_from_first_obs")]

load_outcome_frames("aki")   # initial load; the outcome loop reloads per outcome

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

rows=[]
for oc in ["shock","aki","composite"]:
    load_outcome_frames(oc)   # per-outcome table (fPCA basis is outcome-specific)
    w=get_work(oc)
    tw=w[["PID","day_from_dx"]].merge(traj.drop_duplicates(["PID","day_from_dx"]),on=["PID","day_from_dx"],how="left").reset_index(drop=True)
    vsum,vcols=vital_summary(vs,w[["PID","day_from_dx"]])
    trp,tep=psplit(w,'y');trm=w["PID"].isin(trp).to_numpy();tem=w["PID"].isin(tep).to_numpy()
    y=w['y'].to_numpy();yte=y[tem]
    def run(cols,src):
        X=src[cols].apply(pd.to_numeric,errors="coerce").to_numpy(float);xtr,xte=stdz(X,trm,tem);return auc(yte,fitx(xtr,y[trm],xte))
    r=dict(Outcome=oc,test_pos=int(yte.sum()),
        traj_current=run(cur_cols,tw),traj_slope=run(slope_cols,tw),traj_all=run(tcols,tw),
        vital_summary=run(vcols,vsum),lab_only=run(lab,w),nursing_only=run(nursing,w),
        vital_as_traj=run(tcols,tw),vital_as_summary=run(vcols,vsum))
    rows.append(r)
res=pd.DataFrame(rows)
res.to_csv(R/"trajectory_value_analysis.csv",index=False)
print(res.to_string(index=False))

# : + trajectory
fig,axes=plt.subplots(1,2,figsize=(14,5.5))
LABo={"shock":"Septic shock","aki":"AKI","composite":"Composite"};COLo={"shock":"#c25400","aki":"#2a9d8f","composite":"#5c4d9a"}
# (A)
ax=axes[0];x=np.arange(3);wd=0.25
for i,oc in enumerate(["shock","aki","composite"]):
    rr=res[res['Outcome']==oc].iloc[0]
    ax.bar(x+i*wd,[rr['vital_summary'],rr['lab_only'],rr['nursing_only']],wd,label=LABo[oc],color=COLo[oc])
ax.axhline(0.5,color="#999",ls="--",lw=1)
ax.set_xticks(x+wd);ax.set_xticklabels(["Vital signs","Blood tests","Nursing"],fontsize=10)
ax.set_ylabel("AUROC (single source)",fontsize=11);ax.set_ylim(0.45,0.85)
ax.set_title("(A) Predictive power by signal source",fontsize=12,fontweight="bold")
ax.spines[["top","right"]].set_visible(False);ax.legend(fontsize=9.5,frameon=False);ax.grid(alpha=0.2,axis="y")
# (B) trajectory
ax=axes[1]
for i,oc in enumerate(["shock","aki","composite"]):
    rr=res[res['Outcome']==oc].iloc[0]
    ax.bar(x+i*wd,[rr['traj_current'],rr['traj_slope'],rr['traj_all']],wd,label=LABo[oc],color=COLo[oc])
ax.axhline(0.5,color="#999",ls="--",lw=1)
ax.set_xticks(x+wd);ax.set_xticklabels(["Current level","Change slope","Full trajectory"],fontsize=10)
ax.set_ylabel("AUROC (trajectory component)",fontsize=11);ax.set_ylim(0.45,0.85)
ax.set_title("(B) Predictive power by trajectory component",fontsize=12,fontweight="bold")
ax.spines[["top","right"]].set_visible(False);ax.legend(fontsize=9.5,frameon=False);ax.grid(alpha=0.2,axis="y")
fig.suptitle("Where the predictive signal lives: signal source and temporal component",fontsize=13,fontweight="bold",y=1.0)
fig.tight_layout();fig.savefig(FIG/"Trajectory_Value_Analysis.png",dpi=200,bbox_inches="tight");fig.savefig(FIG/"Trajectory_Value_Analysis.pdf",bbox_inches="tight");plt.close(fig)
print("saved Trajectory_Value_Analysis")
