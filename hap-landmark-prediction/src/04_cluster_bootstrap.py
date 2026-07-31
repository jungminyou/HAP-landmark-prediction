"""
Paired patient-cluster bootstrap for between-model AUROC differences.

Landmark rows are correlated within a patient, so the bootstrap resamples PATIENTS, not
person-days. For each replicate the same resampled patients are scored by both models, giving
a paired difference; the two-sided P value is the proportion of replicates in which the
difference reverses sign. A standard DeLong test is reported alongside for reference; it
ignores the within-patient clustering and is therefore anticonservative here.

Writes:
    delong_cluster_compare.csv
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as CFG

CFG.banner()
import numpy as np, pandas as pd
from pathlib import Path
from scipy import stats

OUT = CFG.RESULTS_DIR
# FIX: read the selected configuration from config.py (was hardcoded).
BEST=dict(CFG.BEST_CONFIG)
NAME={"aki":"AKI","shock":"Septic shock","composite":"Composite"}
CFGS=["Summary/Logistic","Summary/XGBoost","Trajectory/Logistic","Trajectory/XGBoost","Trajectory/LSTM"]

def auc_roc(y,s):
    y=np.asarray(y);s=np.asarray(s);npos=y.sum();nneg=len(y)-npos
    if npos==0 or nneg==0: return np.nan
    o=np.argsort(s);r=np.empty(len(s));ss=s[o];i=0
    while i<len(s):
        j=i+1
        while j<len(s) and ss[j]==ss[i]: j+=1
        r[o[i:j]]=(i+1+j)/2;i=j
    return (r[y==1].sum()-npos*(npos+1)/2)/(npos*nneg)

# ---- DeLong ----
def compute_midrank(x):
    J=np.argsort(x);Z=x[J];N=len(x);T=np.zeros(N,float);i=0
    while i<N:
        j=i
        while j<N and Z[j]==Z[i]:j+=1
        T[i:j]=0.5*(i+j-1)+1;i=j
    T2=np.empty(N,float);T2[J]=T;return T2
def fastDeLong(preds_sorted,m):
    n=preds_sorted.shape[1]-m;k=preds_sorted.shape[0]
    pos=preds_sorted[:,:m];neg=preds_sorted[:,m:]
    tx=np.empty((k,m));ty=np.empty((k,n));tz=np.empty((k,m+n))
    for r in range(k):
        tx[r]=compute_midrank(pos[r]);ty[r]=compute_midrank(neg[r]);tz[r]=compute_midrank(preds_sorted[r])
    aucs=(tz[:,:m].sum(axis=1)/m-(m+1)/2.0)/n
    v01=(tz[:,:m]-tx)/n;v10=1.0-(tz[:,m:]-ty)/m
    sx=np.cov(v01);sy=np.cov(v10)
    if k==1:sx=np.array([[float(sx)]]);sy=np.array([[float(sy)]])
    return aucs,sx/m+sy/n
def delong_p(y,sa,sb):
    y=np.asarray(y).astype(int);o=np.argsort(-y);y=y[o];m=int(y.sum())
    preds=np.vstack([np.asarray(sa)[o],np.asarray(sb)[o]])
    aucs,cov=fastDeLong(preds,m);var=cov[0,0]+cov[1,1]-2*cov[0,1]
    if var<=0:return aucs[0],aucs[1],1.0
    z=(aucs[0]-aucs[1])/np.sqrt(var);return float(aucs[0]),float(aucs[1]),float(2*(1-stats.norm.cdf(abs(z))))

# ---- cluster bootstrap paired ----
def cluster_bootstrap_delta_p(pid,y,sa,sb,n_boot=CFG.N_BOOTSTRAP_PAIRED,seed=CFG.RNG_SEED):
    """Two-sided P value from the distribution of paired dAUROC over patient-cluster resamples."""
    pid=np.asarray(pid);y=np.asarray(y);sa=np.asarray(sa);sb=np.asarray(sb)
    uniq=np.unique(pid)
    grouped={p:np.where(pid==p)[0] for p in uniq}
    rng=np.random.default_rng(seed)
    obs_delta=auc_roc(y,sa)-auc_roc(y,sb)
    deltas=[]
    for _ in range(n_boot):
        samp=rng.choice(uniq,len(uniq),replace=True)
        idx=np.concatenate([grouped[p] for p in samp])
        yy=y[idx]
        if len(np.unique(yy))<2: continue
        d=auc_roc(yy,sa[idx])-auc_roc(yy,sb[idx])
        deltas.append(d)
    deltas=np.array(deltas)
    if len(deltas)<10: return obs_delta,np.nan,np.nan,np.nan
    # P: bootstrap 0 included (percentile )
    # H0: delta=0. p = 2*min(P(delta<=0), P(delta>=0))
    p_le=np.mean(deltas<=0);p_ge=np.mean(deltas>=0)
    p=2*min(p_le,p_ge);p=min(p,1.0)
    lo,hi=np.percentile(deltas,[2.5,97.5])
    return obs_delta,lo,hi,p

print("="*100)
print("item 4: DeLong vs cluster bootstrap (best vs each comparator)")
print("="*100)

rows=[]
for oc in ["aki","shock","composite"]:
    d=pd.read_csv(OUT/f"three_model_preds_{oc}.csv")
    y=d["y_true"].to_numpy();pid=d["PID"].to_numpy() if "PID" in d.columns else None
    best=BEST[oc];sb=d[best].to_numpy()
    print(f"\n{'='*100}\n{NAME[oc]} (best={best})\n{'='*100}")
    print(f"{'comparator':22} {'ΔAUROC':>8} {'DeLong P':>9} {'clusterBS P':>12} {'BS 95%CI':>20}")
    for cfg in CFGS:
        if cfg==best: continue
        sc=d[cfg].to_numpy()
        a,b,p_delong=delong_p(y,sb,sc)
        if pid is not None:
            delta,lo,hi,p_bs=cluster_bootstrap_delta_p(pid,y,sb,sc)
        else:
            delta,lo,hi,p_bs=a-b,np.nan,np.nan,np.nan
        rows.append({"outcome":NAME[oc],"best":best,"comparator":cfg,
                     "delta_auroc":round(a-b,3),
                     "bs_ci_lo":round(lo,3) if lo==lo else None,
                     "bs_ci_hi":round(hi,3) if hi==hi else None,
                     # kept only for the isolated diagnostics file below, not the primary CSV
                     "_p_delong":round(p_delong,4),
                     "_p_cluster_bs":round(p_bs,4) if p_bs==p_bs else None})
        ci=f"[{lo:+.3f},{hi:+.3f}]" if lo==lo else "N/A"
        print(f"{cfg:22} {a-b:>+8.3f} {ci:>20}")

res=pd.DataFrame(rows)
# Primary release CSV: ΔAUROC and its patient-cluster 95% CI only. The manuscript reports these
# exploratory, post-selection comparisons by whether the CI includes zero, NOT by a P value (an
# ordinary paired-bootstrap tail area is not a null-distribution test), so P values are kept out
# of the primary artifact to prevent them being re-used as formal significance tests.
primary_cols=["outcome","best","comparator","delta_auroc","bs_ci_lo","bs_ci_hi"]
res[primary_cols].to_csv(OUT/"delong_cluster_compare.csv",index=False)
print("\n\nsaved: delong_cluster_compare.csv (ΔAUROC + 95% CI only)")

# Isolated diagnostics: the two tail-area quantities, explicitly marked as not used or
# interpreted in the manuscript. Kept for transparency/reproducibility of the audit only.
DIAG=OUT/"diagnostics"; DIAG.mkdir(exist_ok=True)
diag=res[["outcome","comparator","_p_delong","_p_cluster_bs"]].rename(
    columns={"_p_delong":"p_delong","_p_cluster_bs":"p_cluster_bs"})
diag.to_csv(DIAG/"deprecated_p_values.csv",index=False)
(DIAG/"README.txt").write_text(
    "deprecated_p_values.csv contains DeLong and paired-bootstrap tail areas that are NOT used or\n"
    "interpreted in the manuscript. The manuscript summarizes model comparisons by the paired\n"
    "patient-cluster 95% CI (whether it includes zero). These P values are retained only for\n"
    "transparency of the code audit and must not be reported as formal significance tests.\n")
print("saved: diagnostics/deprecated_p_values.csv (not used in manuscript)")

# The manuscript reports these exploratory, post-selection comparisons by whether the paired
# patient-cluster 95% CI includes zero, NOT by a hypothesis-test P value.
print("\n"+"="*100)
print("paired patient-cluster 95% CI: does it include zero?")
print("="*100)
for _,r in res.iterrows():
    lo, hi = r.get("bs_ci_lo"), r.get("bs_ci_hi")
    if lo is None or hi is None:
        verdict = "n/a"
    else:
        verdict = "includes zero" if (lo <= 0 <= hi) else "excludes zero"
    print(f"  {r['outcome']:13} vs {r['comparator']:20} ΔAUROC {r['delta_auroc']:+.3f}  95% CI {verdict}")
