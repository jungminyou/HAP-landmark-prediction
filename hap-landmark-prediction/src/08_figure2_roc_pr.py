"""Figure 2: discrimination across the three outcomes, each with its selected model.

(A) ROC curves, (B) precision-recall curves. One curve per outcome, using the
configuration selected for that outcome by cross-validation within the training set
(config.BEST_CONFIG). Built directly from the saved test-set predictions, so the
numbers on the figure match the tables exactly.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as CFG

CFG.banner()

import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = CFG.RESULTS_DIR
FIG = CFG.FIGURES_DIR

COL = {"aki": "#d62728", "shock": "#1f77b4", "composite": "#2ca02c"}
NAME = {"aki": "AKI", "shock": "Septic shock", "composite": "Composite"}
PRETTY = {"Summary/Logistic": "summary, logistic",
          "Summary/XGBoost": "summary, XGBoost",
          "Trajectory/Logistic": "trajectory, logistic",
          "Trajectory/XGBoost": "trajectory, XGBoost",
          "Trajectory/LSTM": "trajectory, LSTM"}


def auc_roc(y, s):
    npos = y.sum(); nneg = len(y) - npos
    if npos == 0 or nneg == 0: return np.nan
    o = np.argsort(s); r = np.empty(len(s)); ss = s[o]; i = 0
    while i < len(s):
        j = i + 1
        while j < len(s) and ss[j] == ss[i]: j += 1
        r[o[i:j]] = (i + 1 + j) / 2; i = j
    return (r[y == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg)


def roc_curve(y, s):
    # Standard sklearn ROC curve so the plotted staircase groups tied scores by threshold and
    # does not depend on within-tie row order. sklearn returns fpr, tpr; we return (fpr, tpr).
    from sklearn.metrics import roc_curve as _roc
    fpr, tpr, _ = _roc(y, s)
    return fpr, tpr


def auc_pr(y, s):
    # Standard non-interpolated AP (sklearn); tie-order invariant. See model_core.auc_pr.
    from sklearn.metrics import average_precision_score
    y = np.asarray(y)
    if y.sum() == 0:
        return float("nan")
    return float(average_precision_score(y, s))


def pr_curve(y, s):
    # Standard threshold-based PR curve (sklearn). precision_recall_curve returns precision and
    # recall arrays ending at (recall=0, precision=1); we return recall, precision for plotting.
    from sklearn.metrics import precision_recall_curve
    prec, rec, _ = precision_recall_curve(y, s)
    # sklearn orders from high-threshold (recall 0) to low; reverse so recall increases for the plot
    return rec[::-1], prec[::-1]


fig, axes = plt.subplots(1, 2, figsize=(15.4, 7.0))

# ---- (A) ROC ----
ax = axes[0]
ax.plot([0, 1], [0, 1], color="#999", lw=1.1, ls="--", label="Chance")
for oc in CFG.OUTCOMES:
    cfg = CFG.BEST_CONFIG[oc]
    d = pd.read_csv(R / f"three_model_preds_{oc}.csv")
    y = d["y_true"].to_numpy(); p = d[cfg].to_numpy()
    fpr, tpr = roc_curve(y, p)
    ax.plot(fpr, tpr, color=COL[oc], lw=2.4,
            label=f"{NAME[oc]} ({PRETTY[cfg]}): AUROC {auc_roc(y, p):.3f}")
ax.set_xlim(0, 1); ax.set_ylim(0, 1.001); ax.set_aspect("equal", "box")
ax.set_xlabel("1 - Specificity (false positive rate)", fontsize=12)
ax.set_ylabel("Sensitivity (true positive rate)", fontsize=12)
ax.set_title("(A) Receiver operating characteristic", fontsize=14, fontweight="bold", pad=10)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(fontsize=10, frameon=False, loc="lower right")
ax.grid(alpha=0.25, lw=0.5); ax.tick_params(labelsize=10.5)

# ---- (B) precision-recall ----
ax = axes[1]
for oc in CFG.OUTCOMES:
    cfg = CFG.BEST_CONFIG[oc]
    d = pd.read_csv(R / f"three_model_preds_{oc}.csv")
    y = d["y_true"].to_numpy(); p = d[cfg].to_numpy()
    prev = y.mean()
    rec, prec = pr_curve(y, p)
    ax.plot(rec, prec, color=COL[oc], lw=2.4,
            label=f"{NAME[oc]} ({PRETTY[cfg]}): AP {auc_pr(y, p):.3f}")
    ax.axhline(prev, color=COL[oc], lw=1.0, ls=":", alpha=0.8)
ax.set_xlim(0, 1); ax.set_ylim(0, 1.001); ax.set_aspect("equal", "box")
ax.set_xlabel("Recall (sensitivity)", fontsize=12)
ax.set_ylabel("Precision (positive predictive value)", fontsize=12)
ax.set_title("(B) Precision-recall", fontsize=14, fontweight="bold", pad=10)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(fontsize=10, frameon=False, loc="upper right")
ax.grid(alpha=0.25, lw=0.5); ax.tick_params(labelsize=10.5)
# The dotted prevalence lines are explained in the figure caption rather than annotated on the
# axes, where the text crowded the x-axis and the red PR curve.

fig.suptitle("Discrimination across the three outcomes (held-out test set)",
             fontsize=15, fontweight="bold", y=0.99)
fig.tight_layout(w_pad=2.5)
fig.savefig(FIG / "Figure2_ROC_PR.png", dpi=220, bbox_inches="tight")
fig.savefig(FIG / "Figure2_ROC_PR.pdf", bbox_inches="tight")
plt.close(fig)

print("saved Figure2_ROC_PR (three outcomes, selected model each)")
for oc in CFG.OUTCOMES:
    cfg = CFG.BEST_CONFIG[oc]
    d = pd.read_csv(R / f"three_model_preds_{oc}.csv")
    y = d["y_true"].to_numpy(); p = d[cfg].to_numpy()
    print(f"  {NAME[oc]:13} {cfg:18} AUROC {auc_roc(y, p):.3f}  AP {auc_pr(y, p):.3f}  "
          f"prevalence {y.mean():.3f}")
