# Cointegration spread diagnostics

**Research date:** 28 December 2026  
**Status:** Completed synthetic experiment; AI-assisted research prototype.

## Research question

Can a formation-period residual mean-reversion diagnostic distinguish a genuinely cointegrated pair from two highly correlated but independently drifting log-price series? Does that diagnosis remain useful when the hedge relationship changes on untouched holdout data?

This is a screening and forecasting experiment, not a trading backtest.

## Mathematical specification

Fit the formation-only OLS regression $y_t=\alpha+\beta x_t+s_t$. Here $x_t,y_t$ are simulated log-price levels and $s_t$ is the frozen hedge residual. In the stable data-generating process, $s_t$ is modeled as a stationary AR(1) process (the true coefficient is 0.9):

$$s_t=\phi s_{t-1}+\epsilon_t,\qquad |\phi|<1.$$

The Engle–Granger-style residual diagnostic uses the unaugmented Dickey–Fuller regression (no intercept, no lagged differences): $\Delta s_t=\gamma s_{t-1}+u_t$. The score is $\widehat\gamma/SE(\widehat\gamma)$; more negative values indicate evidence against the residual unit-root null. Because OLS residuals are estimated, ordinary Student t or standard univariate DF critical values are inappropriate. **This implementation uses empirical null cutoffs from 2,000 independently simulated calibration paths**, not conventional Engle–Granger p-values or critical tables. There is no lag selection or individual I(1) pretest; the generator defines the integration properties.

The first benchmark is Pearson correlation of formation-period log returns, with a transparent threshold of 0.8. A second correlation gate uses the 95th percentile of the same independent null calibration scores, matching a nominal 5% false acceptance rate to the DF gate.

Each gate selects candidates using only formation data. The conditional forecast is $\widehat{s}_t=\widehat\phi s_{t-1}$, with $\widehat\phi$ estimated by no-intercept OLS on formation residuals. The forecast benchmark, persistence, uses $\widehat{s}_t=s_{t-1}$. Score the frozen model's one-step predictions on holdout using

$$\text{skill}=1-\frac{\mathrm{MSE}_{AR(1)}}{\mathrm{MSE}_{persistence}}.$$

Positive skill means lower squared prediction error, not investment return. Negative skill can be unbounded below. Report both mean and median per-path skill.

## Experimental design

| Component | Fixed specification |
| --- | --- |
| Data | Local synthetic log prices; no market-data dependency |
| Market factor | Random walk with independent zero-mean Gaussian increments, daily SD 0.012 |
| Stable pair | $y_t=1.2x_t+s_t$, stationary AR(1) residual with coefficient 0.9 and innovation SD 0.006 |
| Correlated null | $y_t=1.2x_t+z_t$, where $z_t$ is an independent random walk with innovation SD 0.006 |
| Slope break | Same formation as stable pair; hedge slope changes from 1.2 to 2.0 at start of holdout; factor contribution is continuous at the change point |
| Formation | 320 simulated observations (0–319) |
| Holdout | 240 observations (320–559), including first out-of-sample step |
| Null calibration | 2,000 simulated paths; seeds 41000–42999, never used for evaluation |
| Evaluation | 500 seeds/scenario (51000–51499), independent across seeds; scenarios paired using the same seeds |
| Primary statistic | Selection/acceptance rate, and held-out AR(1) spread forecast skill within the selected group |

No hedge or autoregressive coefficient is updated on holdout, and no holdout observation enters selection. The example figure uses the first evaluation seed rather than a favorable picked path. The stable and break scenarios are identical through formation, so a formation-only gate cannot possibly distinguish them in advance. Even though labeled as cointegrated by construction, a finite training sample produces noisy beta and phi estimates.

## Results

The finite-sample null-calibrated DF threshold was **-3.36561** and the matched correlation threshold **0.93574**. Each simulation scenario contained 500 paths.

![Synthetic spread paths, selection rates and held-out forecast skill](results/pair_diagnostics.png)

### Selection and false positives

| Scenario | Residual DF | Matched correlation | Correlation > 0.8 |
| --- | ---: | ---: | ---: |
| Stable cointegrated | 492/500 (98.4%) | 5/500 (1.0%) | 500/500 (100%) |
| Correlated null | 27/500 (5.4%) | 28/500 (5.6%) | 500/500 (100%) |
| Slope break | 492/500 (98.4%) | 5/500 (1.0%) | 500/500 (100%) |

The correlation filter with fixed 0.8 threshold accepts all non-cointegrated pairs in this deliberately highly correlated null. Raising the threshold to match the approximately 5% false positive rate dramatically reduces power against the chosen cointegrated process. This demonstrates that high short-run return correlation cannot identify a stationary long-run residual; the particular rates depend on the constructed distributions.

### Forecast skill on DF-selected paths (not trading P&L)

| Scenario | Accepted paths | Mean skill | Median skill | Positive skill rate |
| --- | ---: | ---: | ---: | ---: |
| Stable cointegrated | 492 | +2.33% | +3.89% | 81.5% |
| Correlated null | 27 | -72.97% | -43.61% | 0.0% |
| Slope break | 492 | -112.90% | -55.71% | 3.3% |

The accepted stable pairs have modest positive mean skill versus persistence. False positives are particularly costly in forecast-error terms: the estimated AR model tends to pull the spread toward zero even when it drifts. More importantly, the exact same formation results are followed by poor forecasting after the slope break. A statistically convincing formation-period screen is not a guarantee of persistence in the future.

The skill tables describe selected populations, not a paired comparison between gates on an identical selected subset. For selection-independent context, the no-gate mean skills are +2.35%, -14.15%, and -111.34% respectively. Matched-correlation results for stable/break paths have only five selected observations and should not be generalized. Full unrounded path-level and aggregate outputs are in [per_path.csv](results/per_path.csv), [summary.csv](results/summary.csv), and [calibration.csv](results/calibration.csv).

## Run locally

Python 3.11+ and NumPy. Tested in Python 3.12.16 with NumPy 2.3.5; matplotlib 3.10.8 is used only for the figure.

From this directory:

```bash
python -m pip install -r requirements.txt
python -m unittest -v
python run_experiment.py
python plot_results.py
```

- `pairs.py` — deterministic synthetic generator; formation OLS, DF statistic, simulation-calibrated thresholds, and fixed-coefficient forecast errors.
- `run_experiment.py` — independent calibration, evaluation, path-level and summary CSV outputs.
- `test_pairs.py` — 12 regression tests, including manual OLS/DF calculations, seed reproducibility, calibration/evaluation separation, exact formation invariance to a future break, forecast alignment, and summary accounting.
- `plot_results.py` — recreates the figure from the actual output.

## Limitations and next test

- Residual DF is intentionally unaugmented, and the finite-sample thresholds are calibrated for this specific synthetic null, sample length, and regression specification. They are **not universal Engle–Granger critical values**. Real market work would require integration-order checks, appropriate deterministic terms/lag selection, and valid residual-based inference.
- The null is deliberately highly correlated and Gaussian; the alternatives use one fixed AR persistence. This is diagnostic, not empirical market evidence.
- The break timing and magnitude are constructed stress assumptions; no structural break timing is inferred from future data.
- No transaction costs, execution, financing, borrow, dollar-neutral portfolio construction, sizing, multiple-testing corrections or live data; no profitability conclusion.
- 500 independent seeds approximate conditional model performance, not uncertainty about actual markets; selected subsamples vary in size.

A natural extension is a rolling or sequential residual-stability monitor calibrated on a separate development sample, tested on new unknown-time breaks, with false-alarm and detection-delay metrics.

*AI-assisted research prototype for learning and reproducible evaluation; not a claim of live trading performance.*
