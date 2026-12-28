"""Reproduce the separate null calibration, untouched evaluation and paired comparisons."""
import csv
from pathlib import Path
import numpy as np
from pairs import simulate_pair, fit_formation, null_cutoffs, forecast_errors

BASE = Path(__file__).resolve().parent
RESULTS = BASE / "results"
FORMATION, TOTAL = 320, 560
CALIBRATION = range(41000, 43000)
EVALUATION = range(51000, 51500)
SCENARIOS = ("cointegrated", "correlated_null", "slope_break")


def evaluate(scenario, seed, df_cut, corr_cut):
    x,y = simulate_pair(seed, scenario, TOTAL, FORMATION)
    f = fit_formation(x[:FORMATION],y[:FORMATION])
    ar,rw,skill = forecast_errors(x,y,FORMATION,f)
    return dict(scenario=scenario,seed=seed,beta=f.beta,df_t=f.df_t,phi=f.phi,
                correlation=f.return_correlation,
                df_accept=int(f.df_t<df_cut),
                corr_accept=int(f.return_correlation>corr_cut),
                corr_80_accept=int(f.return_correlation>.8),
                ar_mse=ar,rw_mse=rw,skill=skill)


def save(name, rows):
    with (RESULTS/name).open("w",newline="",encoding="utf-8") as file:
        w=csv.DictWriter(file,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader(); w.writerows(rows)


def summarize(rows):
    out=[]
    for scenario in SCENARIOS:
        subset=[r for r in rows if r["scenario"]==scenario]
        for gate,key in (("Residual DF","df_accept"),("Matched correlation","corr_accept"),
                         ("Correlation > 0.8","corr_80_accept"),("No gate",None)):
            accepted=[r for r in subset if key is None or r[key]]
            skill=np.array([r["skill"] for r in accepted])
            # Use paths as the observational unit, not individual serially dependent errors.
            out.append(dict(scenario=scenario,gate=gate,paths=len(subset),accepted=len(accepted),
                acceptance_rate=len(accepted)/len(subset),
                mean_skill=float(skill.mean()) if len(skill) else "",
                median_skill=float(np.median(skill)) if len(skill) else "",
                positive_skill_rate=float(np.mean(skill>0)) if len(skill) else ""))
    return out


def main():
    RESULTS.mkdir(exist_ok=True)
    df,corr=null_cutoffs(CALIBRATION,FORMATION)
    rows=[evaluate(s,seed,df,corr) for s in SCENARIOS for seed in EVALUATION]
    summary=summarize(rows)
    save("calibration.csv",[dict(calibration_paths=len(CALIBRATION),df_cutoff=df,correlation_cutoff=corr)])
    save("per_path.csv",rows)
    save("summary.csv",summary)
    print(f"Calibration: DF {df:.5f}; correlation {corr:.5f}")
    for r in summary:
        skill=f"{r['mean_skill']:+.4f}" if r["mean_skill"]!="" else "n/a"
        print(f"{r['scenario']:16} {r['gate']:21} {r['accepted']:3}/{r['paths']} mean skill {skill}")

if __name__=="__main__":
    main()
