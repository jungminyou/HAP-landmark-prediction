"""
Figures 4A-4C: SHAP attribution for each outcome, one standalone figure per outcome.

Each panel uses the representation that cross-validation selected for that outcome, and
explains the SELECTED model directly. An outcome whose selected model is XGBoost is explained
with exact TreeSHAP on that model; an outcome whose selected model is logistic regression is
explained with exact shap.LinearExplainer on the fitted logistic coefficients. No XGBoost
surrogate is used for any figure.

Feature labels are rendered in English; the underlying EMR column names are Korean and are
mapped for display only (see NUR_EN / nice()).

Writes:
    shap_feature_importance.csv  -- the attribution table quoted in the Results
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as CFG

CFG.banner()
import numpy as np, pandas as pd
from pathlib import Path
import warnings, shap
import xgboost as xgb
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.font_manager as fm

for fp in [f.fname for f in fm.fontManager.ttflist if f.name=="Liberation Sans"]: fm.fontManager.addfont(fp)
matplotlib.rcParams["font.family"]="Liberation Sans"; matplotlib.rcParams["pdf.fonttype"]=42; matplotlib.rcParams["axes.unicode_minus"]=False

df=pd.read_csv(CFG.DATASET_PATH)
vs=pd.read_csv(CFG.VITALS_PATH)
FIG = CFG.FIGURES_DIR; RNG_SEED = CFG.RNG_SEED

NUR_EN={"과거력_고혈암":"HTN history","배뇨_catheter":"Urinary catheter","과거력_당뇨":"Diabetes history","과거력_암":"Cancer history","과거력_결핵":"TB history","과거력_간염":"Hepatitis history","투약개수":"Polypharmacy","영양상태_체중변화3개월":"Weight change (3 mo)","영양상태_체중변화1개월":"Weight change (1 mo)","영양상태_체중변화":"Weight change","수면장애":"Sleep disturbance","통증":"Pain","피부_상처":"Skin wound","순환기계_부종":"Edema","순환기계":"Circulatory symptom","호흡기계":"Respiratory symptom","소화기계":"GI symptom","배뇨장애":"Urinary difficulty","배변장애":"Bowel difficulty","기능평가":"Functional status","ADL_낙상":"Fall risk","ADL_보조기":"Mobility aid","신경계_지남력":"Orientation","신경계_의사소통":"Communication","신경계_마비":"Paralysis","신경계_정서":"Affect","시력장애":"Visual impairment","청력장애":"Hearing impairment","흡연력":"Smoking history","음주력":"Alcohol history","결혼상태":"Marital status","보호자":"Caregiver","운동":"Exercise","입원 및 수술":"Prior admission/surgery","맥박":"Pulse","호흡":"Respiration","체온":"Temperature"}
def nice(f):
    f=f.replace("vs_","")
    for k,v in NUR_EN.items(): f=f.replace(k,v)
    f=f.replace("[Whole blood]","").replace("[Serum]","").replace("_"," ")
    f=f.replace("SBP","SBP").replace("DBP","DBP")
    return f.strip()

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
def fitx(xtr,ytr):
    spw=(len(ytr)-ytr.sum())/max(1,ytr.sum())
    clf=xgb.XGBClassifier(n_estimators=300,max_depth=3,learning_rate=0.04,subsample=0.8,colsample_bytree=0.8,min_child_weight=5,reg_lambda=2.0,gamma=0.5,scale_pos_weight=spw,eval_metric="logloss",random_state=RNG_SEED,n_jobs=1)
    clf.fit(xtr,ytr);return clf

from model_core import BinaryLogistic

def fit_logistic(xtr, ytr):
    """Fit the selected standardized logistic model and return it."""
    return BinaryLogistic().fit(xtr, ytr)

def logistic_shap(mdl, xtr, xte):
    """Exact SHAP values for a standardized linear-logit model via shap.LinearExplainer.
    BinaryLogistic stores beta with beta[0] = intercept, so coef = beta[1:] and the model is
    logit(p) = intercept + coef . x. LinearExplainer gives additive, exact SHAP values on the
    log-odds scale, which is the correct explanation of THIS model. We pass the full training
    background and prefer the modern masker API, falling back to the older keyword on shap
    versions that predate it."""
    coef = np.asarray(mdl.beta[1:], float)
    intercept = float(mdl.beta[0])
    xtr = np.asarray(xtr, float)
    try:
        masker = shap.maskers.Independent(xtr, max_samples=xtr.shape[0])
        explainer = shap.LinearExplainer((coef, intercept), masker)
    except (AttributeError, TypeError):
        explainer = shap.LinearExplainer(
            (coef, intercept), xtr, feature_perturbation="interventional")
    sv = explainer.shap_values(xte)
    return np.asarray(sv)

def vital_summary(vs,keys):
    VITAL5={"\ub9e5\ubc15","SBP","DBP","\uccb4\uc628","\ud638\ud761"}
    v=vs[vs["vital_name"].isin(VITAL5)].rename(columns={"rel_day":"day_from_dx"});stats=["mean","min","max","median","std","count"]
    wide=v.pivot_table(index=["PID","day_from_dx"],columns="vital_name",values=stats,aggfunc="first")
    wide.columns=[f"vs_{vn}_{st}" for st,vn in wide.columns];wide=wide.reset_index()
    m=keys.merge(wide,on=["PID","day_from_dx"],how="left")
    return m,[c for c in m.columns if c.startswith("vs_")]


fpca=[c for c in df.columns if "_FPCA" in c];lab=[c for c in df.columns if "[Whole blood]" in c or "[Serum]" in c];demo=["Sex","Age"]
meta=["PID","day_from_dx","first_shock_day","first_aki_day","complications","complication_day","primary_at_risk","secondary_at_risk","exploratory_at_risk","primary_any_early_complication","secondary_septic_shock","exploratory_any_AKI"]
OBSERVATION_FLAGS=["pulse_observed","sbp_observed","dbp_observed",
                   "temperature_observed","respiration_observed",
                   # FIX: 00d_observation_censor.py adds these BOOKKEEPING columns. They encode
                   # the censoring rule itself (and the patient's discharge time), so leaving them
                   # in the exclusion-based `nursing` block let the models read the label-generating
                   # process: horizon_observed_aki alone took 19.4% of the AKI SHAP attribution.
                   "endpoint_day","horizon_observed_shock","horizon_observed_aki",
                   "horizon_observed_composite"]
# FIX (review item 1): these observation-availability indicators are emitted by
# 00b_build_fpca.py for bookkeeping. They are NOT predictors: the manuscript states that no
# missingness indicators were used, and leaving them in the exclusion-based `nursing` block
# silently added 5 features (101->106, 116->121) and gave the "same-day" summary model access
# to cumulative monitoring history.
nursing=[c for c in df.columns if c not in fpca+lab+demo+meta+OBSERVATION_FLAGS]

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
traj,traj_cols=trajf(df,fpca)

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

def get_work(outcome, df):
    if outcome=="shock":
        ar=(df['secondary_at_risk']==1)|(df['secondary_at_risk']==True);w=df[ar].copy().reset_index(drop=True)
        t=w['day_from_dx'];w['y']=((w['first_shock_day']>t)&(w['first_shock_day']<=t+CFG.HORIZON_DAYS)).astype(int)
    elif outcome=="aki":
        ar=(df['exploratory_at_risk']==1)|(df['exploratory_at_risk']==True);w=df[ar].copy().reset_index(drop=True)
        t=w['day_from_dx'];w['y']=((w['first_aki_day']>t)&(w['first_aki_day']<=t+CFG.HORIZON_DAYS)).astype(int)
    else:
        ar=(df['secondary_at_risk']==1)|(df['secondary_at_risk']==True);w0=df[ar].copy().reset_index(drop=True)
        t0=w0['day_from_dx'];aa=(w0['first_aki_day'].notna())&(w0['first_aki_day']<=t0);w=w0[~aa].copy().reset_index(drop=True)
        t=w['day_from_dx'];s3=((w['first_shock_day']>t)&(w['first_shock_day']<=t+CFG.HORIZON_DAYS));a3=((w['first_aki_day']>t)&(w['first_aki_day']<=t+CFG.HORIZON_DAYS))
        w['y']=((s3)|(a3)).astype(int)
    return apply_observation_censoring(w, outcome)

_shap_store=[]
# Figure 4 is emitted as THREE standalone panels (4A/4B/4C), one per outcome, rather than a
# single 1x3 composite.  The combined figure was 6538x2335 px, far outside typical journal figure-size
# guidance, and the y-axis feature labels became unreadable when scaled to a printable width.
# FIX: the representation follows CFG.BEST_CONFIG.  TreeSHAP needs a tree ensemble, so an
# outcome whose selected model is XGBoost is explained with EXACTLY that model; an outcome
# whose selected model is logistic regression is explained with the XGBoost model fitted on
# the SAME feature set (stated as such in the caption).
USE_TRAJ={o: CFG.BEST_CONFIG[o].split("/")[0]=="Trajectory" for o in ["aki","shock","composite"]}
_NM={"aki":"AKI","shock":"Septic shock","composite":"Composite"}
LAB={o:f"({chr(65+i)}) {_NM[o]} — {'trajectory' if USE_TRAJ[o] else 'summary'} model"
     for i,o in enumerate(["aki","shock","composite"])}
PANEL={"aki":"A","shock":"B","composite":"C"}
for oc in ["aki","shock","composite"]:
    fig,ax=plt.subplots(1,1,figsize=(8.5,6.0))
    # FIX (review item 2): the fPCA basis is OUTCOME-SPECIFIC, so the modelling table must be
    # reloaded inside the loop.  Previously df was read once from CFG.DATASET_PATH, which after
    # run_all.sh's outcome loop points at modelling_table_composite.csv -- so the septic-shock
    # trajectory SHAP was explaining a model built on the COMPOSITE fPCA basis.
    _p = CFG.REPO_ROOT/"data"/"fpca"/f"modelling_table_{oc}.csv"
    df = pd.read_csv(_p) if _p.exists() else pd.read_csv(CFG.DATASET_PATH)
    fpca=[c for c in df.columns if "_FPCA" in c]
    nursing=[c for c in df.columns if c not in fpca+lab+demo+meta+OBSERVATION_FLAGS]
    traj,traj_cols=trajf(df,fpca)
    w=get_work(oc, df)
    vsum,vcols=vital_summary(vs,w[["PID","day_from_dx"]])
    cols=demo+lab+nursing  # day_from_dx EXCLUDED, matching the primary analysis
    if USE_TRAJ[oc]:
        tw=w[["PID","day_from_dx"]].merge(traj.drop_duplicates(["PID","day_from_dx"]),on=["PID","day_from_dx"],how="left").reset_index(drop=True)
        feat=traj_cols+cols
        X=pd.concat([tw[traj_cols].reset_index(drop=True),w[cols].reset_index(drop=True)],axis=1)[feat].apply(pd.to_numeric,errors="coerce").to_numpy(float)
    else:
        feat=vcols+cols
        X=pd.concat([vsum[vcols].reset_index(drop=True),w[cols].reset_index(drop=True)],axis=1)[feat].apply(pd.to_numeric,errors="coerce").to_numpy(float)
    trp,tep=psplit(w,'y');trm=w["PID"].isin(trp).to_numpy();tem=w["PID"].isin(tep).to_numpy()
    y=w['y'].to_numpy();xtr,xte=stdz(X,trm,tem)
    # Explain the SELECTED model for each outcome. XGBoost -> exact TreeSHAP; logistic
    # regression -> exact LinearExplainer on the fitted coefficients (review item 3). No
    # XGBoost surrogate is used for the composite any more.
    algo_sel = CFG.BEST_CONFIG[oc].split("/")[1]
    if algo_sel == "Logistic":
        mdl=fit_logistic(xtr,y[trm]);sv=logistic_shap(mdl,xtr,xte)
    else:
        clf=fitx(xtr,y[trm]);sv=shap.TreeExplainer(clf).shap_values(xte)
    _shap_store.append((oc, list(feat), sv))   # raw feature names, for the attribution table
    names=[nice(f) for f in feat]
    plt.sca(ax)
    shap.summary_plot(sv,features=xte,feature_names=names,max_display=10,show=False,plot_size=None,color_bar=True)
    ax.set_title(LAB[oc],fontsize=14,fontweight="bold",pad=10)
    ax.set_xlabel("SHAP value",fontsize=12)
    ax.tick_params(axis="y",labelsize=11)
    ax.tick_params(axis="x",labelsize=10)
    fig.tight_layout()
    stem=f"Figure4{PANEL[oc]}_SHAP_{oc}"
    fig.savefig(FIG/f"{stem}.png",dpi=300,bbox_inches="tight")
    fig.savefig(FIG/f"{stem}.pdf",bbox_inches="tight")
    plt.close(fig)
    print(f"saved {stem}")

# Also write the attribution table quoted in the paper, so the percentages in the
# Results (e.g. SBP min 12.6% for septic shock) can be checked directly.
rows=[]
for oc, feats, svals in _shap_store:
    imp = np.abs(svals).mean(0)
    share = imp / imp.sum()
    def block(f):
        # FIX: trajectory features (e.g. pulse_FPCA1_current) were falling through to
        # "nursing", which inflated the nursing share for any trajectory-based model.
        if "_FPCA" in f: return "vital trajectory"
        if f.startswith("vs_"): return "vital summary"
        if "[Whole blood]" in f or "[Serum]" in f: return "laboratory"
        if f in ("Sex","Age"): return "demographics"
        return "nursing"
    for f, v, sh in zip(feats, imp, share):
        rows.append(dict(outcome=oc, feature=f, block=block(f),
                         mean_abs_shap=round(float(v),5), share_pct=round(float(sh)*100,2)))
imp_df=pd.DataFrame(rows).sort_values(["outcome","share_pct"], ascending=[True,False])
imp_df.to_csv(CFG.RESULTS_DIR/"shap_feature_importance.csv", index=False)

print("\nTop 5 features per outcome (share of total attribution):")
for oc in imp_df["outcome"].unique():
    sub=imp_df[imp_df["outcome"]==oc].head(5)
    print(f"  {oc}:")
    for _,r in sub.iterrows():
        print(f"    {r['feature'][:40]:40} {r['share_pct']:5.1f}%")
print("\nAttribution by block (% of total):")
print(imp_df.groupby(["outcome","block"])["share_pct"].sum().round(1).to_string())
print("\nsaved shap_feature_importance.csv")

# Merge the three panels into ONE submission figure with a 2x2 landscape layout: AKI (A) and
# septic shock (B) on the top row, composite (C) centered on the bottom row. A vertical stack
# produced an extreme portrait ratio (~0.46) that Word squashed into a landscape box; this 2x2
# layout has a ~1.38 ratio that matches the manuscript's figure box, so panels are not distorted.
try:
    from PIL import Image as _Image
    _panels = [FIG / f"Figure4{p}_SHAP_{n}.png" for p, n in
               [("A", "aki"), ("B", "shock"), ("C", "composite")]]
    if all(p.exists() for p in _panels):
        _A, _B, _C = [_Image.open(p).convert("RGB") for p in _panels]
        _pw = max(_A.width, _B.width, _C.width)
        _ph = max(_A.height, _B.height, _C.height)
        def _fit(_im):
            _c = _Image.new("RGB", (_pw, _ph), "white"); _c.paste(_im, (0, 0)); return _c
        _A, _B, _C = _fit(_A), _fit(_B), _fit(_C)
        _gap = 40
        _W = _pw * 2 + _gap
        _H = _ph * 2 + _gap
        _merged = _Image.new("RGB", (_W, _H), "white")
        _merged.paste(_A, (0, 0))
        _merged.paste(_B, (_pw + _gap, 0))
        _merged.paste(_C, ((_W - _pw) // 2, _ph + _gap))
        _merged.save(FIG / "Figure4_SHAP.png")
        print("saved Figure4_SHAP.png (2x2 A/B/C layout for submission)")
except Exception as _e:
    print(f"  [warn] panel merge skipped: {_e}")
