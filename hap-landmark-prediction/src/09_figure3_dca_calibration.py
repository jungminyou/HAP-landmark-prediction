"""
Figure 3: decision curves and calibration plots, raw versus out-of-fold recalibrated.

Built from the curves saved by 03_recalibration_oof.py, so the figure cannot drift from the
numbers in Table 4.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as CFG

CFG.banner()
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

R = CFG.RESULTS_DIR
FIG = CFG.FIGURES_DIR;FIG.mkdir(parents=True,exist_ok=True)
OUTF = CFG.FIGURES_DIR

dca=pd.read_csv(R/"dca_oof_curves.csv")
cal=pd.read_csv(R/"cal_oof_curves.csv")

NAME={"AKI":"AKI","Septic shock":"Septic shock","Composite":"Composite"}
COL={"AKI":"#C44E52","Septic shock":"#4C72B0","Composite":"#55A868"}
ORDER=["AKI","Septic shock","Composite"]

fig,axes=plt.subplots(1,2,figsize=(12.5,5.8))

# (A) DCA
ax=axes[0]
# treat-all per outcome (faint dashed)
for oc in ORDER:
    sub=dca[dca["outcome"]==oc].sort_values("pt")
    ax.plot(sub["pt"],sub["NB_treat_all"],color=COL[oc],lw=1.0,ls="--",alpha=0.30,zorder=1)
for oc in ORDER:
    sub=dca[dca["outcome"]==oc].sort_values("pt")
    ax.plot(sub["pt"],sub["NB_raw"],color=COL[oc],lw=1.6,ls=":",alpha=0.85,zorder=3)
    ax.plot(sub["pt"],sub["NB_platt"],color=COL[oc],lw=2.6,label=oc,zorder=4)
ax.axhline(0,color="#333",lw=1.5,ls="--",label="Treat none",zorder=6)
ax.plot([],[],color="#888",lw=1.6,ls=":",alpha=0.85,label="Raw (dotted)")
ax.plot([],[],color="#888",lw=2.6,label="Recalibrated (solid)")
ax.plot([],[],color="#888",lw=1.0,ls="--",alpha=0.5,label="Treat all (per outcome)")
ax.set_xlim(0.02,0.40);ax.set_ylim(-0.05,0.20)
ax.set_xlabel("Threshold probability",fontsize=11);ax.set_ylabel("Net benefit",fontsize=11)
ax.set_title("(A) Decision curve (raw vs recalibrated)",fontsize=12,fontweight="bold")
ax.spines[["top","right"]].set_visible(False);ax.legend(fontsize=8,frameon=False,loc="upper right");ax.grid(alpha=0.25,lw=0.5)

# (B) Calibration
ax=axes[1];ax.plot([0,1],[0,1],color="#333",lw=1.5,ls="--",label="Perfect",zorder=6)
for oc in ORDER:
    raw=cal[(cal["outcome"]==oc)&(cal["which"]=="raw")&(cal["n"]>=10)].sort_values("mean_pred")
    plt_=cal[(cal["outcome"]==oc)&(cal["which"]=="platt")&(cal["n"]>=10)].sort_values("mean_pred")
    ax.plot(raw["mean_pred"],raw["obs_freq"],color=COL[oc],lw=1.6,ls=":",alpha=0.85,zorder=3)
    ax.plot(plt_["mean_pred"],plt_["obs_freq"],color=COL[oc],lw=2.6,marker="s",ms=4,label=oc,zorder=4)
ax.set_xlim(0,0.6);ax.set_ylim(0,0.6);ax.set_aspect("equal","box")
ax.set_xlabel("Mean predicted probability",fontsize=11);ax.set_ylabel("Observed event rate",fontsize=11)
ax.set_title("(B) Calibration (dotted = raw, solid = recalibrated)",fontsize=12,fontweight="bold")
ax.spines[["top","right"]].set_visible(False);ax.legend(fontsize=9,frameon=False,loc="upper left");ax.grid(alpha=0.25,lw=0.5)

fig.suptitle("Clinical utility and calibration across three outcomes",fontsize=13,fontweight="bold",y=1.0)
fig.tight_layout()
fig.savefig(FIG/"Figure3_DCA_Calibration.png",dpi=300,bbox_inches="tight")
fig.savefig(FIG/"Figure3_DCA_Calibration.pdf",bbox_inches="tight")
plt.close(fig)
print("saved ThreeModel_DCA_Recal_2panel (OOF, from saved curves)")

# check dimensions
from PIL import Image
im=Image.open(FIG/"Figure3_DCA_Calibration.png")
print("PNG size:",im.size)
