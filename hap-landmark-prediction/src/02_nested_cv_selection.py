"""
Select one configuration per outcome using the TRAINING partition only.

The training patients are split into 5 patient-level folds. Every configuration is fitted on
4 folds and scored on the held-out fold; the out-of-fold AUROC pooled over the 5 folds is the
selection metric. All data-dependent preprocessing -- the fPCA basis, imputation values and
standardization parameters -- is refitted inside each fold on the inner-training patients only,
so the selection metric is fully out of fold.

The held-out test partition is never touched here. No tie-break rule is applied: the highest
CV-OOF AUROC wins, and the runner-up margin is recorded.

Writes:
    selected_config.json   the CV winner, runner-up and margin for each outcome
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
import xgboost as xgb

RNG_SEED = CFG.RNG_SEED
DATASET = CFG.DATASET_PATH
VITALS = CFG.VITALS_PATH

def sigmoid(z): return 1.0/(1.0+np.exp(-np.clip(z,-35,35)))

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

def fit_xgb(xtr,ytr,xte):
    spw=(len(ytr)-ytr.sum())/max(1,ytr.sum())
    clf=xgb.XGBClassifier(n_estimators=300,max_depth=3,learning_rate=0.04,subsample=0.8,
        colsample_bytree=0.8,min_child_weight=5,reg_lambda=2.0,gamma=0.5,scale_pos_weight=spw,
        eval_metric="logloss",random_state=RNG_SEED,n_jobs=1)
    clf.fit(xtr,ytr);return clf.predict_proba(xte)[:,1]

def auc_roc(y,s):
    y=np.asarray(y);s=np.asarray(s);npos=y.sum();nneg=len(y)-npos
    if npos==0 or nneg==0: return np.nan
    o=np.argsort(s);r=np.empty(len(s));ss=s[o];i=0
    while i<len(s):
        j=i+1
        while j<len(s) and ss[j]==ss[i]: j+=1
        r[o[i:j]]=(i+1+j)/2;i=j
    return (r[y==1].sum()-npos*(npos+1)/2)/(npos*nneg)

def auc_pr(y,s):
    # Standard non-interpolated AP (sklearn); tie-order invariant. See model_core.auc_pr.
    from sklearn.metrics import average_precision_score
    y=np.asarray(y);s=np.asarray(s)
    if y.sum()==0: return np.nan
    return float(average_precision_score(y,s))

def standardize_fit(tr):
    mu=np.nanmean(tr,0);sd=np.nanstd(tr,0)
    mu=np.where(np.isfinite(mu),mu,0.0);sd=np.where(np.isfinite(sd),sd,1.0);sd[sd==0]=1.0
    return mu,sd
def standardize_apply(mat,mu,sd): return (np.where(np.isnan(mat),mu,mat)-mu)/sd

def trajectory_features(base,fp):
    """current / cummean / slope -- all strictly backward-looking.

    FIX (review item 5-2): the slope is anchored on each component's FIRST OBSERVED score
    and the day it was observed, not on day 0.  Anchoring on day 0 left `first` NaN for the
    12.3% of patients whose day-0 score is missing, so every slope became NaN and the
    trailing fillna(0.0) collapsed the descriptor to zero for all of their landmark days.
    """
    pcs=[]
    for _,g in base[["PID","day_from_dx"]+fp].sort_values(["PID","day_from_dx"]).groupby("PID"):
        g=g.copy()
        cur=g[["PID","day_from_dx"]+fp].rename(columns={c:f"{c}_current" for c in fp})
        mn=g[fp].expanding().mean().reset_index(level=0,drop=True)
        mn.columns=[f"{c}_cummean" for c in fp]
        day=g["day_from_dx"].to_numpy(float)
        first_val=g[fp].bfill().iloc[0]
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

# ---- load ----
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
    """Rebind df/fpca/lab/nursing/traj to this outcome's own table (per-outcome fPCA basis)."""
    global df,fpca,lab,demo,nursing,traj,traj_cols
    df=pd.read_csv(_table_for(outcome))
    fpca=[c for c in df.columns if "FPCA" in c]
    lab=[c for c in df.columns if "[Whole blood]" in c or "[Serum]" in c]
    demo=["Sex","Age"]
    meta=["PID","day_from_dx","first_shock_day","first_aki_day","primary_at_risk",
          "secondary_at_risk","exploratory_at_risk","primary_any_early_complication",
          "secondary_septic_shock","exploratory_any_AKI"]
    OBSERVATION_FLAGS=["pulse_observed","sbp_observed","dbp_observed",
                       "temperature_observed","respiration_observed",
                       "endpoint_day","horizon_observed_shock","horizon_observed_aki",
                       "horizon_observed_composite"]
    nursing=[c for c in df.columns if c not in fpca+lab+demo+meta+OBSERVATION_FLAGS]
    traj,traj_cols=trajectory_features(df,fpca)

# initial load so module-level references resolve; the outcome loop reloads per outcome.
load_outcome_frames("aki")
vs=pd.read_csv(VITALS)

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
    else:
        w0=df[df["secondary_at_risk"]==1].copy();t0=w0["day_from_dx"]
        aa=(w0["first_aki_day"].notna())&(w0["first_aki_day"]<=t0)
        w=w0[~aa].copy();t=w["day_from_dx"]
        s3=((w["first_shock_day"]>t)&(w["first_shock_day"]<=t+3))
        a3=((w["first_aki_day"]>t)&(w["first_aki_day"]<=t+3))
        w["y"]=((s3)|(a3)).astype(int)
    return apply_observation_censoring(w.reset_index(drop=True), outcome)

# FIX (review item 4): the LSTM is included in the SAME patient-level CV selection as the
# other four configurations, so the selection procedure matches what the Methods describe.
CONFIGS=["Summary/Logistic","Summary/XGBoost","Trajectory/Logistic","Trajectory/XGBoost","Trajectory/LSTM"]

# ---------- numpy LSTM (identical to 01_train_three_models.py) ----------
import math
class NumpyLSTM:
    def __init__(self,input_dim,hidden_dim=16,lr=0.015,l2=1e-4,seed=RNG_SEED):
        rng=np.random.default_rng(seed);scale=1.0/math.sqrt(input_dim+hidden_dim)
        self.input_dim=input_dim;self.hidden_dim=hidden_dim;self.lr=lr;self.l2=l2
        self.W=rng.normal(0,scale,size=(input_dim+hidden_dim,4*hidden_dim));self.b=np.zeros(4*hidden_dim)
        self.v=rng.normal(0,1.0/math.sqrt(hidden_dim),size=hidden_dim);self.bo=0.0
    def forward(self,X,mask):
        n,tmax,_=X.shape;h=np.zeros((n,self.hidden_dim));c=np.zeros((n,self.hidden_dim));cache=[]
        for t in range(tmax):
            z=np.c_[X[:,t,:],h]@self.W+self.b
            i=sigmoid(z[:,:self.hidden_dim]);f=sigmoid(z[:,self.hidden_dim:2*self.hidden_dim])
            o=sigmoid(z[:,2*self.hidden_dim:3*self.hidden_dim]);g=np.tanh(z[:,3*self.hidden_dim:])
            c_new=f*c+i*g;h_new=o*np.tanh(c_new);m=mask[:,t][:,None]
            h=np.where(m,h_new,h);c=np.where(m,c_new,c);cache.append((X[:,t,:],cache and None))
        logits=h@self.v+self.bo;return sigmoid(logits),h
    def fit(self,X,mask,y,epochs=25,batch_size=128):
        rng=np.random.default_rng(RNG_SEED);pos=max(1,int(y.sum()));neg=max(1,int(len(y)-y.sum()))
        wall=np.where(y==1,len(y)/(2*pos),len(y)/(2*neg))
        for _ in range(epochs):
            order=rng.permutation(len(y))
            for start in range(0,len(y),batch_size):
                idx=order[start:start+batch_size];xb,mb,yb,wb=X[idx],mask[idx],y[idx],wall[idx]
                # forward with full cache
                n,tmax,_=xb.shape;h=np.zeros((n,self.hidden_dim));c=np.zeros((n,self.hidden_dim));cache=[]
                for t in range(tmax):
                    z=np.c_[xb[:,t,:],h]@self.W+self.b
                    i=sigmoid(z[:,:self.hidden_dim]);f=sigmoid(z[:,self.hidden_dim:2*self.hidden_dim])
                    o=sigmoid(z[:,2*self.hidden_dim:3*self.hidden_dim]);g=np.tanh(z[:,3*self.hidden_dim:])
                    c_new=f*c+i*g;h_new=o*np.tanh(c_new);m=mb[:,t][:,None]
                    cache.append((xb[:,t,:],h,c,i,f,o,g,c_new,h_new,m));h=np.where(m,h_new,h);c=np.where(m,c_new,c)
                p=sigmoid(h@self.v+self.bo)
                dlogit=((p-yb)*wb/len(yb))[:,None]
                dv=(dlogit[:,0][:,None]*h).sum(axis=0)+self.l2*self.v;dbo=float(dlogit.sum())
                dh=dlogit@self.v[None,:];dc_next=np.zeros_like(dh);dW=np.zeros_like(self.W);db=np.zeros_like(self.b)
                for t in reversed(range(len(cache))):
                    x_t,h_prev,c_prev,i,f,o,g,c_new,h_new,m=cache[t]
                    dh_cur=dh*m;tanh_c=np.tanh(c_new);do=dh_cur*tanh_c
                    dc=dh_cur*o*(1-tanh_c**2)+dc_next*m;df=dc*c_prev;di=dc*g;dg=dc*i
                    dz=np.c_[di*i*(1-i),df*f*(1-f),do*o*(1-o),dg*(1-g**2)]*m
                    dW+=np.c_[x_t,h_prev].T@dz;db+=dz.sum(axis=0)
                    dconcat=dz@self.W.T;dh=dconcat[:,self.input_dim:]+dh*(1-m);dc_next=dc*f
                dW+=self.l2*self.W
                for grad in [dW,db,dv]: np.clip(grad,-3.0,3.0,out=grad)
                self.W-=self.lr*dW;self.b-=self.lr*db;self.v-=self.lr*dv;self.bo-=self.lr*dbo
        return self
    def predict_proba(self,X,mask):
        n,tmax,_=X.shape;h=np.zeros((n,self.hidden_dim));c=np.zeros((n,self.hidden_dim))
        for t in range(tmax):
            z=np.c_[X[:,t,:],h]@self.W+self.b
            i=sigmoid(z[:,:self.hidden_dim]);f=sigmoid(z[:,self.hidden_dim:2*self.hidden_dim])
            o=sigmoid(z[:,2*self.hidden_dim:3*self.hidden_dim]);g=np.tanh(z[:,3*self.hidden_dim:])
            c_new=f*c+i*g;h_new=o*np.tanh(c_new);m=mask[:,t][:,None]
            h=np.where(m,h_new,h);c=np.where(m,c_new,c)
        return sigmoid(h@self.v+self.bo)

def seq_from_scaled(work, scaled, rows):
    """Build the (n, day, feature) LSTM tensor for `rows` from an ALREADY-SCALED matrix.
    Scaling must have been fitted on the inner-training fold only."""
    by_key={(int(p),int(d)):scaled[i] for i,(p,d) in enumerate(zip(work["PID"],work["day_from_dx"]))}
    idx=np.where(rows)[0]
    mx=CFG.LANDMARK_MAX_DAY+1; nf=scaled.shape[1]
    X=np.zeros((len(idx),mx,nf)); mask=np.zeros((len(idx),mx),bool)
    pids=work["PID"].astype(int).to_numpy(); days=work["day_from_dx"].astype(int).to_numpy()
    for k,i in enumerate(idx):
        p,day=pids[i],days[i]
        for d in range(day+1):
            v=by_key.get((p,d))
            if v is not None: X[k,d,:]=v; mask[k,d]=True
    return X,mask

def fit_predict(rep,algo,xtr,ytr,xte):
    if algo=="XGBoost": return fit_xgb(xtr,ytr,xte)
    return BinaryLogistic().fit(xtr,ytr).predict_proba(xte)

print("="*80)
print("item 2: nested CV (train 5-fold) best selection vs (test 1)")
print("="*80)

# BEST_CONFIG in config.py records the outcome of this selection procedure.
SELECTED=CFG.BEST_CONFIG
SELECTION_LOG={}
summary=[]

for oc in ["aki","shock","composite"]:
    load_outcome_frames(oc)   # per-outcome table (fPCA basis is outcome-specific)
    work=get_workset(oc)
    trp,tep=patient_split(work,'y')
    trm=work["PID"].isin(trp).to_numpy(); tem=work["PID"].isin(tep).to_numpy()
    y=work['y'].to_numpy(); ytr,yte=y[trm],y[tem]

    # design matrices
    traj_w=work[["PID","day_from_dx"]].merge(traj.drop_duplicates(["PID","day_from_dx"]),on=["PID","day_from_dx"],how="left").reset_index(drop=True)
    vsum_w,vsum_cols=vital_summary(vs,work[["PID","day_from_dx"]])
    base=demo+lab+nursing
    Xsum=pd.concat([vsum_w[vsum_cols].reset_index(drop=True),work[base].reset_index(drop=True)],axis=1).apply(pd.to_numeric,errors="coerce").to_numpy(float)
    Xtraj=pd.concat([traj_w[traj_cols].reset_index(drop=True),work[base].reset_index(drop=True)],axis=1).apply(pd.to_numeric,errors="coerce").to_numpy(float)
    seq_feats=fpca+lab+demo+nursing                       # LSTM input, same as 01
    Xseq_raw=work[seq_feats].apply(pd.to_numeric,errors="coerce").to_numpy(float)

    # ---- INNER CV on TRAIN only (patient-level 5-fold) ----
    train_pids=work.loc[trm,"PID"].to_numpy()
    y_by_pid=work.groupby("PID")['y'].max().to_dict()
    uniq=list(dict.fromkeys(train_pids))
    rng=np.random.default_rng(RNG_SEED)
    pos=[p for p in uniq if y_by_pid[p]==1]; neg=[p for p in uniq if y_by_pid[p]==0]
    rng.shuffle(pos); rng.shuffle(neg)
    folds=[[] for _ in range(5)]
    for i,p in enumerate(pos): folds[i%5].append(p)
    for i,p in enumerate(neg): folds[i%5].append(p)

    Xtr_sum=Xsum[trm]
    # FIX (review item 3): the fPCA basis is REFITTED INSIDE EACH FOLD, on the at-risk landmark
    # curves of the inner-training patients only.  Previously the basis was fitted once on the
    # whole outer training set and reused in every fold, so inner-validation patients helped
    # define the basis and the CV-OOF AUROC used for SELECTION was optimistic for the
    # trajectory configurations.  The septic-shock CV margin is ~5e-5, so this could decide it.
    at_risk_keys=set(map(tuple, work[["PID","day_from_dx"]].astype(int).to_numpy()))
    cv_auroc={c:[] for c in CONFIGS}
    cv_oof={c:np.full(len(ytr),np.nan) for c in CONFIGS}
    for f in range(5):
        val=set(folds[f])
        vm=np.array([pid in val for pid in train_pids]); fm=~vm
        if vm.sum()==0 or fm.sum()==0: continue

        # ---- fold-specific fPCA basis -> fold-specific trajectory design matrix
        fit_pids=[p for p in dict.fromkeys(train_pids) if p not in val]
        fold_fp=fpca_fold.fpca_scores_for_fold(fit_pids, at_risk_keys)
        fold_fp_cols=[c for c in fold_fp.columns if "_FPCA" in c]
        fold_base=work[["PID","day_from_dx"]].merge(fold_fp,on=["PID","day_from_dx"],how="left")
        f_traj,f_traj_cols=fpca_fold.trajectory_features(fold_base,fold_fp_cols)
        f_traj_w=work[["PID","day_from_dx"]].merge(
            f_traj.drop_duplicates(["PID","day_from_dx"]),on=["PID","day_from_dx"],how="left")
        Xtraj_fold=pd.concat([f_traj_w[f_traj_cols].reset_index(drop=True),
                              work[base].reset_index(drop=True)],axis=1
                             ).apply(pd.to_numeric,errors="coerce").to_numpy(float)
        Xtr_traj=Xtraj_fold[trm]

        # standardize using inner-train stats only
        mu_s,sd_s=standardize_fit(Xtr_sum[fm]); mu_t,sd_t=standardize_fit(Xtr_traj[fm])
        xs_f=standardize_apply(Xtr_sum[fm],mu_s,sd_s); xs_v=standardize_apply(Xtr_sum[vm],mu_s,sd_s)
        xt_f=standardize_apply(Xtr_traj[fm],mu_t,sd_t); xt_v=standardize_apply(Xtr_traj[vm],mu_t,sd_t)
        yf=ytr[fm]
        for c in CONFIGS:
            if c=="Trajectory/LSTM": continue          # handled below (needs sequences)
            rep,algo=c.split("/")
            xf,xv=(xs_f,xs_v) if rep=="Summary" else (xt_f,xt_v)
            p=fit_predict(rep,algo,xf,yf,xv)
            cv_oof[c][vm]=p

        # ---- Trajectory/LSTM: fold-specific fPCA scores + inner-train-only scaling
        fold_seq=work[["PID","day_from_dx"]].merge(fold_fp,on=["PID","day_from_dx"],how="left")
        Xseq_fold=pd.concat([fold_seq[fold_fp_cols].reset_index(drop=True),
                             work[lab+demo+nursing].reset_index(drop=True)],axis=1
                            ).apply(pd.to_numeric,errors="coerce").to_numpy(float)
        Xseq_tr=Xseq_fold[trm]
        mu_q,sd_q=standardize_fit(Xseq_tr[fm])
        scaled_all=np.full_like(Xseq_fold,np.nan)
        scaled_all[trm]=standardize_apply(Xseq_tr,mu_q,sd_q)
        work_tr=work.loc[trm].reset_index(drop=True)
        scaled_tr=scaled_all[trm]
        Xf,mf=seq_from_scaled(work_tr,scaled_tr,fm)
        Xv,mv=seq_from_scaled(work_tr,scaled_tr,vm)
        lstm=NumpyLSTM(input_dim=Xf.shape[2],hidden_dim=16).fit(Xf,mf,yf,epochs=25)
        cv_oof["Trajectory/LSTM"][vm]=lstm.predict_proba(Xv,mv)
    # CV metric = OOF AUROC over the whole training set
    print(f"\n{'='*80}\n{oc.upper()} - inner-CV out-of-fold AUROC (training set only; selection metric)\n{'='*80}")
    cv_ranked=[]
    for c in CONFIGS:
        ok=~np.isnan(cv_oof[c])
        au=auc_roc(ytr[ok],cv_oof[c][ok]); ap=auc_pr(ytr[ok],cv_oof[c][ok])
        cv_ranked.append((c,au,ap))
    cv_ranked.sort(key=lambda z:z[1],reverse=True)
    for i,(c,au,ap) in enumerate(cv_ranked):
        mark=" <- CV BEST" if i==0 else ""
        print(f"  {i+1}. {c:22} CV-OOF AUROC {au:.3f}  AP {ap:.3f}{mark}")
    cv_best=cv_ranked[0][0]
    SELECTION_LOG[oc]=cv_ranked          # for results/selected_config.json

    # ---- test AUROC (console diagnostic only; NOT used for selection or Table 2) ----
    # This quick check refits each configuration on the training split and scores the held-out
    # test set, purely to print alongside the CV winner. fit_predict() routes anything that is
    # not XGBoost through logistic regression, so it CANNOT run the numpy LSTM correctly; the LSTM
    # is therefore excluded here to avoid printing a mislabeled logistic value as "LSTM". The real
    # held-out LSTM evaluation is done in 01_train_three_models.py and shown in Figure 2.
    mu_s,sd_s=standardize_fit(Xsum[trm]); mu_t,sd_t=standardize_fit(Xtraj[trm])
    xs_tr=standardize_apply(Xsum[trm],mu_s,sd_s); xs_te=standardize_apply(Xsum[tem],mu_s,sd_s)
    xt_tr=standardize_apply(Xtraj[trm],mu_t,sd_t); xt_te=standardize_apply(Xtraj[tem],mu_t,sd_t)
    test_auroc={}
    for c in CONFIGS:
        rep,algo=c.split("/")
        if algo=="LSTM":
            continue   # see note above; fit_predict cannot run the LSTM
        xtr_,xte_=(xs_tr,xs_te) if rep=="Summary" else (xt_tr,xt_te)
        test_auroc[c]=auc_roc(yte,fit_predict(rep,algo,xtr_,ytr,xte_))
    test_best=max(test_auroc,key=test_auroc.get)

    print(f"\n  CV-selected best (training only): {cv_best}")
    print(f"  config.BEST_CONFIG              : {SELECTED[oc]}")
    print(f"  test-set AUROC of CV-selected   : {test_auroc.get(cv_best, float('nan')):.3f}")
    match = (cv_best==SELECTED[oc])
    summary.append((oc,SELECTED[oc],cv_best,test_best,match))

print("\n"+"="*80)
print("Summary")
print("="*80)
for oc,sel,cv,tb,m in summary:
    print(f"  {oc:10} config={sel:20} CV-selected={cv:20} {'match' if m else 'DIFFERS'}")
print()
print("Note: model selection used the TRAINING set only (patient-level 5-fold CV).")
print("The held-out test set was used once, for the final evaluation reported in the paper.")
print("Selection is not perfectly stable at this sample size; see the paper's Discussion.")


# --------------------------------------------------------------------------------------
# Persist the CV winner so downstream scripts cannot drift from a manually typed
# config.BEST_CONFIG (review item).  Any mismatch is printed loudly.
import json as _json
_sel={}
for _o,_rank in SELECTION_LOG.items():
    _b=_rank[0]; _r=_rank[1] if len(_rank)>1 else None
    _sel[_o]={"selected":_b[0],"cv_oof_auroc":round(float(_b[1]),6),
              "runner_up":(_r[0] if _r else None),
              "runner_up_cv_oof_auroc":(round(float(_r[1]),6) if _r else None),
              "margin":(round(float(_b[1]-_r[1]),6) if _r else None)}
_p=CFG.RESULTS_DIR/"selected_config.json"
_json.dump(_sel,open(_p,"w"),indent=1)
print("")
print("wrote "+str(_p))

# --- persist the FULL CV ranking for Multimedia Appendix 4, Table S4 ---
import csv as _csv
with open(CFG.RESULTS_DIR/"cv_selection_full.csv","w",newline="") as _f:
    _w=_csv.writer(_f); _w.writerow(["outcome","config","cv_oof_auroc","cv_oof_ap"])
    for _o,_rank in SELECTION_LOG.items():
        for _c,_au,_ap in _rank:
            _w.writerow([_o,_c,round(float(_au),6),round(float(_ap),6)])
print("wrote "+str(CFG.RESULTS_DIR/"cv_selection_full.csv"))
for _o,_v in _sel.items():
    _cfg=CFG.BEST_CONFIG.get(_o)
    _flag=""  if _cfg==_v["selected"] else "   <-- config.BEST_CONFIG DIFFERS"
    print("  {:10s} CV winner {:20s} margin {:+.6f}   config={}{}".format(
        _o,_v["selected"],_v["margin"],_cfg,_flag))
