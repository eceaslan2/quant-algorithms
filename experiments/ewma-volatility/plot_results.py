"""Generate a forecast trace and paired QLIKE differences (matplotlib optional)."""

import csv
from pathlib import Path
from math import sqrt
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from volatility import forecasts, synthetic_returns
from run_experiment import SEED, N, WARMUP, DECAY, WINDOW

BASE = Path(__file__).resolve().parent
RESULTS = BASE / "results"


def main() -> None:
    returns, truth = synthetic_returns(N, SEED, "switching")
    e, b = forecasts(returns, decay=DECAY, window=WINDOW, warmup=WARMUP)
    scale = lambda v: sqrt(252*v)*100
    with (RESULTS / "summary.csv").open(newline="", encoding="utf-8") as file:
        summary = [r for r in csv.DictReader(file) if r["metric"] == "qlike"]
    with (RESULTS / "matched_memory_summary.csv").open(newline="", encoding="utf-8") as file:
        matched = [r for r in csv.DictReader(file) if r["metric"] == "qlike"]
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(10, 7.2), gridspec_kw={"height_ratios":[2,1]})
    fig.patch.set_facecolor("white")
    t = range(WARMUP, N)
    ax.step(t, [scale(v) for v in truth[WARMUP:]], where="post", color="#64748b", lw=1.2, alpha=.7, label="Latent volatility (evaluation-only)")
    ax.plot(t, [scale(v) for v in e], color="#007d8b", lw=1.45, label="EWMA (0.94)")
    ax.plot(t, [scale(v) for v in b], color="#cb6c2a", lw=1.05, label="Rolling (20 days)", alpha=.85)
    ax.set_xlim(60, 349)
    ax.set_ylabel("Annualized volatility (%)")
    ax.set_xlabel("Simulated day (fixed seed, first 290 forecasts)")
    ax.set_title("One switching-regime path: forecast before observing the return", loc="left", fontweight="bold")
    ax.legend(loc="upper right", ncol=1, fontsize=9, frameon=False)
    ax.grid(axis="y", alpha=.2)
    for i, rows in enumerate((summary, matched)):
        for j, r in enumerate(rows):
            d, lo, hi = [float(r[k]) for k in ("paired_delta","ci_low","ci_high")]
            y = 1-j + (0.13 if i==0 else -0.13)
            bx.errorbar(d,y,xerr=[[d-lo],[hi-d]], fmt="o", capsize=4, color=["#007d8b","#cb6c2a"][i], label=["vs 20-day rolling","vs 32-day rolling"][i] if j==0 else None)
    bx.axvline(0, color="#64748b", linewidth=1, linestyle="--")
    bx.set_yticks([1,0], ["Stationary","Switching"])
    bx.set_ylim(-.45,1.45)
    bx.set_xlabel("Mean paired QLIKE difference (EWMA − rolling); negative favors EWMA")
    bx.set_title("Paired results across 200 paths per scenario (approx. 95% intervals)", loc="left", fontweight="bold")
    bx.grid(axis="x", alpha=.2)
    bx.legend(frameon=False, loc="best", fontsize=9)
    for pair in (ax,bx):
        pair.spines[["top","right"]].set_visible(False)
    fig.tight_layout(pad=2)
    fig.savefig(RESULTS / "forecast_comparison.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
