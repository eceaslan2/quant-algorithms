# EWMA volatility forecasting vs. rolling variance

**Research date:** 27 December 2026  
**Status:** Completed synthetic experiment; AI-assisted research prototype.

## Research question

Does exponentially weighted moving average (EWMA) produce more accurate one-day-ahead conditional variance forecasts than a trailing 20-day rolling mean of squared returns, under constant volatility and abrupt latent volatility changes?

Hypothesis: decaying weights may reduce the influence of stale returns as regimes change. A longer effective memory may also smooth noise in stationary regimes. Neither model is fitted to the evaluation data; the primary comparison uses fixed parameters (0.94 and 20 days). An additional, exploratory 32-day baseline checks whether differences in effective sample size explain the results.

## Mathematical specification

Let $r_t$ be a daily decimal return, assumed to have conditional mean zero, and $v_t$ the forecast of its variance, made before observing $r_t$.

- EWMA: $v_t = \lambda v_{t-1} + (1-\lambda)r_{t-1}^2$, with $\lambda=0.94$.
- Rolling: $v_t = \frac{1}{w}\sum_{i=1}^{w}r_{t-i}^2$, with $w=20$.
- Initialization: the EWMA at day 60 is the mean of the first 60 squared returns; the rolling estimate uses only the last $w$ of those observations. Both variances are floored at $10^{-12}$ for numerical stability.
- Under a zero-mean model, squared returns provide a noisy unbiased proxy for conditional variance. The observable QLIKE score (up to a target-only term) is $L(v_t,r_t^2)=\log(v_t)+r_t^2/v_t$; lower is better. Negative absolute values arise naturally from log decimal variance; compare differences, not ratios of negative scores.
- Synthetic data also provide latent variance $h_t$ for evaluation only. Expected QLIKE regret to the oracle is $h_t/v_t-\log(h_t/v_t)-1$. Annualized volatility MAE is the mean of $100\sqrt{252}|\sqrt{v_t}-\sqrt{h_t}|$ in percentage points, not percent relative error.

EWMA half-life is $\log(0.5)/\log(0.94)\approx11.2$ days. Its infinite-history effective sample size, under independent equally distributed observations, is $(1+\lambda)/(1-\lambda)\approx32.3$. The 20-day baseline therefore does not have matched effective memory; the 32-day sensitivity check addresses that difference.

## Controlled experiment

| Setting | Specification |
| --- | --- |
| Data | Generated locally, **synthetic only**; no market data or external services |
| Stationary regime | Independent Gaussian shocks; daily volatility fixed at 1.0% |
| Switching regime | Two-state Markov chain: low daily volatility 0.7%, high 2.4%; low→high probability 3%, high→low 8% per observation |
| Sampling | 200 simulated paths per scenario, 1,250 observations each; seed 20261227 through 20261426 |
| Warmup | First 60 observations; remaining 1,190 observations are scored for each path |
| Forecast alignment | Each model predicts day t using returns observed through day t-1; the actual return is incorporated only after the forecast is issued |
| Comparison | Both estimators receive identical paths and warmup. No model observes the latent Markov state or future returns |
| Uncertainty | Paired path-level differences; approximate 95% intervals using 1.96 times the standard error across 200 independent paths, not across autocorrelated daily scores |

This design evaluates 238,000 one-step forecasts per model per scenario. The two scenarios share Gaussian shock streams for comparability; intervals are computed separately by scenario. There is no parameter search on the scored sample and no claim of independent real-market out-of-sample validation.

## Results

![Forecast trace and paired QLIKE differences](results/forecast_comparison.png)

| Scenario | Metric (lower is better) | EWMA 0.94 | Rolling 20 | Paired difference [approx. 95% CI] |
| --- | --- | ---: | ---: | ---: |
| Stationary | Observable QLIKE | -8.17712 | -8.14955 | -0.02757 [-0.02865, -0.02648] |
| Stationary | Oracle QLIKE regret | 0.03277 | 0.06037 | -0.02760 [-0.02845, -0.02675] |
| Stationary | Annualized volatility MAE (pp) | 1.56104 | 2.00935 | -0.44830 [-0.45715, -0.43945] |
| Switching | Observable QLIKE | -7.69593 | -7.56479 | -0.13114 [-0.13861, -0.12368] |
| Switching | Oracle QLIKE regret | 0.56255 | 0.69324 | -0.13069 [-0.13739, -0.12399] |
| Switching | Annualized volatility MAE (pp) | 8.24816 | 8.04261 | +0.20554 [+0.17767, +0.23341] |

The EWMA wins on QLIKE in both controlled scenarios. The switching-regime result is not universal across metrics: the 20-day rolling model has a smaller mean absolute annualized volatility error. QLIKE more heavily penalizes underestimated variance at large realized squares, whereas absolute volatility error measures a symmetric discrepancy on the volatility scale.

### Matched-memory sensitivity

| Scenario | EWMA QLIKE | Rolling 32 QLIKE | Paired difference [approx. 95% CI] |
| --- | ---: | ---: | ---: |
| Stationary | -8.17712 | -8.17468 | -0.00244 [-0.00330, -0.00158] |
| Switching | -7.69593 | -7.53191 | -0.16402 [-0.17082, -0.15722] |

The stationary QLIKE advantage nearly disappears when the baseline uses similar effective memory. The switching result remains favorable to EWMA under this generator. This 32-day comparison was an exploratory robustness check added after the initial comparison; it is not an independent holdout.

See [primary summary](results/summary.csv), [paired path results](results/per_path.csv), [matched-memory summary](results/matched_memory_summary.csv), and [matched-memory paths](results/matched_memory_per_path.csv) for unrounded reproducible outputs.

## Run locally

Python 3.10+; model, simulation, and tests use the Python standard library. The optional figure requires matplotlib (generated with Python 3.12.16 and matplotlib 3.10.8).

From this experiment directory:

```bash
python -m unittest -v
python run_experiment.py
python -m pip install -r requirements-plot.txt
python plot_results.py
```

- `volatility.py`: EWMA and rolling forecasts, simulation and scoring functions.
- `run_experiment.py`: fixed-parameter paired evaluation and CSVs.
- `test_volatility.py`: 13 tests including exact hand calculation, causality (same-day shock and appended-future tests), initialization, variance floor, random seed reproducibility, scoring, and input validation.
- `plot_results.py`: recreates the forecast trace and paired intervals.

## Limitations and next test

- The generator assumes Gaussian conditional returns, constant zero conditional mean, a fixed two-state switching model and an arbitrary transition matrix. It has no heavy tails, leverage effect, trading calendar gaps or intraday volatility.
- Realized daily squared returns are noisy. Latent variance is known only because this is synthetic data; it is not observed in live markets.
- The approximate paired intervals quantify Monte Carlo variation conditional on this model, not uncertainty about actual markets.
- QLIKE and volatility MAE answer different questions; the preferred estimator depends on the specified target. Memory matching is only approximate (initialization and serial dependence affect it).
- No position sizing, costs, VaR calibration, P&L, or trading profitability is evaluated.

A logical next experiment is to test variance forecasts under heavy-tailed innovations and on independently held-out authorized market data, with model parameters selected exclusively from a chronological training period.

*AI-assisted research prototype for learning and reproducible evaluation; not a claim of live trading performance.*
