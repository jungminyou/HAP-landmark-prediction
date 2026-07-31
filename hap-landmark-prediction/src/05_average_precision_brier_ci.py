"""
Patient-cluster bootstrap 95% CIs for average precision and the Brier score (Table 2).

Reads the saved test-set predictions written by 01_train_three_models.py, so the point
estimates here are guaranteed to match the ones in three_model_metrics.csv.

Writes:
    ap_brier_ci.csv
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as CFG

CFG.banner()
import numpy as np, pandas as pd
from pathlib import Path
R = CFG.RESULTS_DIR
RNG = CFG.RNG_SEED

def auc_pr(y,s):
    # Standard non-interpolated AP (sklearn); tie-order invariant. See model_core.auc_pr.
    from sklearn.metrics import average_precision_score
    y=np.asarray(y)
    if y.sum()==0: return np.nan
    return float(average_precision_score(y,s))
def brier(y,s): return float(np.mean((s-y)**2))

def cluster_ci(pid,y,s,fn,B=CFG.N_BOOTSTRAP):
    rng=np.random.default_rng(RNG)
    uniq=np.unique(pid)
    grp={p:np.where(pid==p)[0] for p in uniq}
    # Metric-specific replicate validity (see model_core.cluster_ci): Brier is defined for any
    # nonempty replicate; AP needs >=1 positive; AUROC needs both classes.
    fname=getattr(fn,"__name__","")
    if fname=="brier":
        valid=lambda yy: len(yy)>0
    elif fname in ("auc_pr","average_precision"):
        valid=lambda yy: yy.sum()>0
    else:
        valid=lambda yy: len(np.unique(yy))>=2
    vals=[]
    for _ in range(B):
        samp=rng.choice(uniq,len(uniq),replace=True)
        idx=np.concatenate([grp[p] for p in samp])
        if not valid(y[idx]): continue
        vals.append(fn(y[idx],s[idx]))
    if not vals: return (np.nan,np.nan)
    return (float(np.percentile(vals,2.5)), float(np.percentile(vals,97.5)))

CONFIGS=["Summary/Logistic","Summary/XGBoost","Trajectory/Logistic","Trajectory/XGBoost","Trajectory/LSTM"]
rows=[]
for oc in ['aki','shock','composite']:
    d=pd.read_csv(R/f"three_model_preds_{oc}.csv")
    pid=d['PID'].to_numpy(); y=d['y_true'].to_numpy()
    for c in CONFIGS:
        s=d[c].to_numpy()
        ap=auc_pr(y,s); ap_lo,ap_hi=cluster_ci(pid,y,s,auc_pr)
        br=brier(y,s); br_lo,br_hi=cluster_ci(pid,y,s,brier)
        rows.append(dict(Outcome=oc,Config=c,AP=round(ap,3),AP_lo=round(ap_lo,3),AP_hi=round(ap_hi,3),
                         Brier=round(br,3),Brier_lo=round(br_lo,3),Brier_hi=round(br_hi,3)))
        print(f"{oc:10} {c:22} AP {ap:.3f} ({ap_lo:.3f}-{ap_hi:.3f})  Brier {br:.3f} ({br_lo:.3f}-{br_hi:.3f})")
pd.DataFrame(rows).to_csv(R/"ap_brier_ci.csv",index=False)
print("\nsaved: ap_brier_ci.csv")
