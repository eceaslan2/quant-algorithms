"""Reproduce the fixed-parameter, paired simulation study and its CSV outputs."""

import csv
from math import sqrt
from pathlib import Path
from statistics import mean, stdev
from volatility import (
    forecasts, synthetic_returns, qlike, oracle_excess, annualized_vol_pp_error
)

SEED = 20261227
PATHS = 200
N = 1250
WARMUP = 60
DECAY = 0.94
WINDOW = 20
SCENARIOS = ("stationary", "switching")
METRICS = ("qlike", "oracle_excess_qlike", "annualized_vol_mae_pp")


def evaluate_path(scenario: str, seed: int, *, window: int = WINDOW) -> dict:
    returns, truth = synthetic_returns(N, seed, scenario)
    ewma, rolling = forecasts(returns, decay=DECAY, window=window, warmup=WARMUP)
    row = {"scenario": scenario, "seed": seed, "forecasts": N-WARMUP}
    for model, predicted in (("ewma", ewma), ("rolling", rolling)):
        pairs = list(zip(predicted, returns[WARMUP:], truth[WARMUP:], strict=True))
        values = (
            mean(qlike(v, r*r) for v, r, _ in pairs),
            mean(oracle_excess(v, h) for v, _, h in pairs),
            mean(annualized_vol_pp_error(v, h) for v, _, h in pairs),
        )
        for name, value in zip(METRICS, values, strict=True):
            row[f"{model}_{name}"] = value
    return row


def summarize(rows: list[dict]) -> list[dict]:
    summary = []
    for scenario in SCENARIOS:
        subset = [r for r in rows if r["scenario"] == scenario]
        for metric in METRICS:
            e = [r[f"ewma_{metric}"] for r in subset]
            b = [r[f"rolling_{metric}"] for r in subset]
            d = [x-y for x, y in zip(e, b, strict=True)]
            md = mean(d)
            se = stdev(d) / sqrt(len(d))
            summary.append({
                "scenario": scenario, "metric": metric, "paths": len(subset),
                "forecasts_per_model": sum(r["forecasts"] for r in subset),
                "ewma": mean(e), "rolling": mean(b), "paired_delta": md,
                "ci_low": md-1.96*se, "ci_high": md+1.96*se,
            })
    return summary


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    base = Path(__file__).resolve().parent
    output = base / "results"
    output.mkdir(exist_ok=True)
    rows = [
        evaluate_path(scenario, SEED+i)
        for scenario in SCENARIOS for i in range(PATHS)
    ]
    summary = summarize(rows)
    write_csv(output / "per_path.csv", rows)
    write_csv(output / "summary.csv", summary)
    for r in summary:
        print(f"{r['scenario']:10s} {r['metric']:25s} "
              f"EWMA {r['ewma']:9.5f} | rolling {r['rolling']:9.5f} | "
              f"delta {r['paired_delta']:+.5f} "
              f"[{r['ci_low']:+.5f}, {r['ci_high']:+.5f}]")
    # Exploratory robustness check: match the EWMA effective sample size.
    matched = [
        evaluate_path(scenario, SEED+i, window=32)
        for scenario in SCENARIOS for i in range(PATHS)
    ]
    write_csv(output / "matched_memory_per_path.csv", matched)
    write_csv(output / "matched_memory_summary.csv", summarize(matched))
    print("Matched-memory sensitivity: 32-day rolling variance")
    for r in summarize(matched):
        print(f"{r['scenario']:10s} {r['metric']:25s} "
              f"EWMA {r['ewma']:9.5f} | rolling {r['rolling']:9.5f} | "
              f"delta {r['paired_delta']:+.5f} "
              f"[{r['ci_low']:+.5f}, {r['ci_high']:+.5f}]")
    print(f"{PATHS} paths/scenario, {N-WARMUP} forecasts/path/model")


if __name__ == "__main__":
    main()
