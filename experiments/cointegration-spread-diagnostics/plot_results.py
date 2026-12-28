"""Generate results figure from actual CSV and one pre-specified paired path."""
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pairs import simulate_pair, fit_formation, spread_from_fit
from run_experiment import FORMATION, TOTAL, EVALUATION

BASE=Path(__file__).resolve().parent
def main():
    with (BASE/"results/summary.csv").open(newline="",encoding="utf-8") as f:
        rows=list(csv.DictReader(f))
    colors=["#126a76","#c58630","#6e7787"]
    fig,axes=plt.subplots(2,2,figsize=(11,7.5),gridspec_kw={"height_ratios":[1.1,1]})
    top=axes[0,0]; ax2=axes[0,1]
    seed=EVALUATION.start
    x,y=simulate_pair(seed,"cointegrated",TOTAL,FORMATION)
    fb=fit_formation(x[:FORMATION],y[:FORMATION])
    for ax,sc,title in [(top,"cointegrated","Stable hedge relationship"),(ax2,"slope_break","Hedge relationship changes")]:
        xx,yy=simulate_pair(seed,sc,TOTAL,FORMATION)
        spread=spread_from_fit(xx,yy,fb)
        ax.plot(np.arange(TOTAL),spread,color=colors[0] if sc=="cointegrated" else colors[1],lw=1.1)
        ax.axvspan(0,FORMATION-1,color="#e7edf1",alpha=.7,label="Formation")
        ax.axvline(FORMATION-.5,ls="--",lw=1,color="#344454")
        ax.axhline(0,color="#6d7380",lw=.8)
        ax.set_title(title,loc="left",fontweight="bold")
        ax.set_xlabel("Simulated day"); ax.set_ylabel("Frozen hedge residual")
    lo=min(top.get_ylim()[0],ax2.get_ylim()[0]); hi=max(top.get_ylim()[1],ax2.get_ylim()[1])
    top.set_ylim(lo,hi); ax2.set_ylim(lo,hi)
    top.legend(frameon=False,loc="upper left",fontsize=9)
    scenarios=["cointegrated","correlated_null","slope_break"]
    display=["Stable pair","Correlated null","Slope break"]
    gates=["Residual DF","Matched correlation","Correlation > 0.8"]
    ax=axes[1,0]; bx=axes[1,1]
    p=np.arange(3)
    for i,gate in enumerate(gates):
        rs=[next(r for r in rows if r["scenario"]==s and r["gate"]==gate) for s in scenarios]
        ax.bar(p+(i-1)*.23,[float(r["acceptance_rate"])*100 for r in rs],.22,color=colors[i],label=gate)
        bx.bar(p+(i-1)*.23,[float(r["median_skill"])*100 for r in rs],.22,color=colors[i])
    ax.set_xticks(p,display,rotation=12); bx.set_xticks(p,display,rotation=12)
    ax.set_ylabel("Accepted formation paths (%)")
    ax.set_ylim(0,112); ax.set_title("Selection from formation data",loc="left",fontweight="bold")
    ax.legend(frameon=False,fontsize=8,loc="upper center",bbox_to_anchor=(.5,-.17),ncol=2)
    bx.axhline(0,color="#6d7380",lw=.8)
    bx.set_ylabel("Median skill vs random walk (%)")
    bx.set_title("Held-out spread forecast skill",loc="left",fontweight="bold")
    for a in axes.ravel():
        a.spines[["top","right"]].set_visible(False)
        a.grid(axis="y",alpha=.2)
    fig.suptitle("Correlation is not cointegration — synthetic pair diagnostics",fontsize=16,fontweight="bold",x=.06,ha="left")
    fig.text(.06,.937,"Same preselected seed for example paths; 500 independent paths/scenario for summary. No trading P&L.",fontsize=9,color="#56616d")
    fig.tight_layout(rect=(0,.03,1,.92),h_pad=2.2)
    fig.savefig(BASE/"results/pair_diagnostics.png",dpi=160,bbox_inches="tight")
    plt.close(fig)
if __name__=="__main__": main()
