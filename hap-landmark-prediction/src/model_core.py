"""Side-effect-free model core.

All shared definitions (utilities, models, metrics, feature builders) used by the training,
recalibration, export, and figure scripts. Importing this module does NOT read data, train
anything, or write files — that is what let a single `import` in a figure script silently
retrain every outcome and overwrite the canonical result tables. Scripts now import from here.

Nothing in this file executes at import time except definitions.
"""
from __future__ import annotations
import sys, warnings, math
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as CFG
import numpy as np, pandas as pd
import xgboost as xgb

RNG_SEED = CFG.RNG_SEED
LANDMARK_MAX_DAY = CFG.LANDMARK_MAX_DAY

# ---------- shared utilities ----------
def sigmoid(z): return 1.0/(1.0+np.exp(-np.clip(z,-35,35)))
def patient_split(df,outcome):
    rng=np.random.default_rng(RNG_SEED);py=df.groupby("PID")[outcome].max().reset_index();tr=[];te=[]
    for cls in [0,1]:
        v=py.loc[py[outcome]==cls,"PID"].to_numpy().copy();rng.shuffle(v)
        n=max(1,int(round(len(v)*0.30)));te.extend(v[:n]);tr.extend(v[n:])
    return np.array(tr),np.array(te)
def standardize(mat,trm,tem):
    tr=mat[trm];te=mat[tem]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore");mu=np.nanmean(tr,0);sd=np.nanstd(tr,0)
    mu=np.where(np.isfinite(mu),mu,0.0);sd=np.where(np.isfinite(sd),sd,1.0);sd[sd==0]=1.0
    return (np.where(np.isnan(tr),mu,tr)-mu)/sd,(np.where(np.isnan(te),mu,te)-mu)/sd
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
    # Summarize the 5 vital signs only. CBC/CRP enter separately as laboratory features, so
    # summarizing them here would double-count. 6 statistics incl. count -> 5 x 6 = 30 features.
    VITAL5={"\ub9e5\ubc15","SBP","DBP","\uccb4\uc628","\ud638\ud761"}
    v=vs[vs["vital_name"].isin(VITAL5)].rename(columns={"rel_day":"day_from_dx"})
    stats=["mean","min","max","median","std","count"]
    wide=v.pivot_table(index=["PID","day_from_dx"],columns="vital_name",values=stats,aggfunc="first")
    wide.columns=[f"vs_{vn}_{st}" for st,vn in wide.columns];wide=wide.reset_index()
    m=keys.merge(wide,on=["PID","day_from_dx"],how="left")
    return m,[c for c in m.columns if c.startswith("vs_")]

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
    clf=xgb.XGBClassifier(n_estimators=300,max_depth=3,learning_rate=0.04,subsample=0.8,colsample_bytree=0.8,min_child_weight=5,reg_lambda=2.0,gamma=0.5,scale_pos_weight=spw,eval_metric="logloss",random_state=RNG_SEED,n_jobs=1)
    clf.fit(xtr,ytr);return clf.predict_proba(xte)[:,1]

# ---------- numpy LSTM ----------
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

def build_sequences(work,feature_cols,trm,tem):
    mat=work[feature_cols].apply(pd.to_numeric,errors="coerce").to_numpy(float)
    xtr,xte=standardize(mat,trm,tem);scaled=np.empty_like(mat);scaled[trm]=xtr;scaled[tem]=xte
    by_key={(int(p),int(d)):scaled[i] for i,(p,d) in enumerate(zip(work["PID"],work["day_from_dx"]))}
    n=len(work);mx=LANDMARK_MAX_DAY+1;X=np.zeros((n,mx,len(feature_cols)));mask=np.zeros((n,mx),bool)
    for i,(p,day) in enumerate(zip(work["PID"].astype(int),work["day_from_dx"].astype(int))):
        for d in range(day+1):
            v=by_key.get((p,d))
            if v is not None: X[i,d,:]=v;mask[i,d]=True
    return X,mask

# ---------- metrics ----------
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
    # Standard non-interpolated average precision (sklearn). The previous hand-rolled version
    # advanced the PR curve one ROW at a time, so tied scores were not grouped into a single
    # threshold and the value depended on the within-tie ordering of positives and negatives
    # (e.g. y=[1,0], s=[0.5,0.5] gave 1.0 instead of 0.5). average_precision_score groups ties
    # by threshold and is invariant to row order, matching the manuscript's stated AP definition.
    from sklearn.metrics import average_precision_score
    y=np.asarray(y).astype(int)
    if y.sum()==0:return np.nan
    return float(average_precision_score(y,s))
def cluster_ci(pid,y,s,metric,n=CFG.N_BOOTSTRAP):
    # Metric-specific validity of a bootstrap replicate:
    #   AUROC  -> needs both classes present (0 < positives < n)
    #   AP     -> needs at least one positive (average_precision_score is undefined with none)
    #   Brier  -> defined for ANY nonempty replicate, including one-class samples
    # The old code applied the AUROC rule to every metric, which needlessly discarded valid
    # one-class replicates from the Brier CI (this can matter for the rare AKI outcome).
    mname=getattr(metric,"__name__","")
    if mname=="brier":
        valid=lambda yy: len(yy)>0
    elif mname in ("auc_pr","average_precision"):
        valid=lambda yy: yy.sum()>0
    else:  # auc_roc and anything else needing both classes
        valid=lambda yy: 0<yy.sum()<len(yy)
    y=np.asarray(y);s=np.asarray(s);pid=np.asarray(pid);upid=np.unique(pid);rng=np.random.default_rng(RNG_SEED);vals=[]
    for _ in range(n):
        samp=rng.choice(upid,len(upid),replace=True)
        idx=np.concatenate([np.where(pid==p)[0] for p in samp])
        yy=y[idx]
        if valid(yy): vals.append(metric(yy,s[idx]))
    return (np.percentile(vals,2.5),np.percentile(vals,97.5)) if vals else (np.nan,np.nan)
def class_metrics(y,s,thr=0.5):
    yp=(s>=thr).astype(int);tp=((yp==1)&(y==1)).sum();fp=((yp==1)&(y==0)).sum();fn=((yp==0)&(y==1)).sum();tn=((yp==0)&(y==0)).sum()
    rec=tp/max(1,tp+fn);prec=tp/max(1,tp+fp);spec=tn/max(1,tn+fp)
    f1=2*prec*rec/max(1e-9,prec+rec);bal=(rec+spec)/2
    return dict(Recall=rec,Precision=prec,F1=f1,Bal_acc=bal,Brier=float(np.mean((s-y)**2)))
def net_benefit(y,s,pt):
    yp=(s>=pt).astype(int);tp=((yp==1)&(y==1)).sum();fp=((yp==1)&(y==0)).sum();n=len(y)
    return tp/n-(fp/n)*(pt/(1-pt))

