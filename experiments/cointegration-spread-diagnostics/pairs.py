"""Formation-only cointegration diagnostics on controlled synthetic log prices."""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class FormationFit:
    intercept: float
    beta: float
    df_t: float
    return_correlation: float
    phi: float


def _pair(x, y):
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if x.ndim != 1 or x.shape != y.shape or len(x) < 4:
        raise ValueError("equal one-dimensional arrays with at least four observations required")
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError("nonfinite prices")
    return x, y


def residual_df_t(spread):
    """Unaugmented residual DF t-score, no intercept; NOT a textbook ADF p-value."""
    s = np.asarray(spread, dtype=float)
    if s.ndim != 1 or len(s) < 4 or not np.isfinite(s).all():
        raise ValueError("invalid spread")
    lag, delta = s[:-1], np.diff(s)
    xx = float(lag @ lag)
    if xx <= 1e-20:
        raise ValueError("degenerate spread")
    gamma = float(lag @ delta / xx)
    error = delta - gamma * lag
    residual_var = float(error @ error / (len(delta) - 1))
    if residual_var <= 1e-20:
        raise ValueError("degenerate DF regression")
    return gamma / np.sqrt(residual_var / xx)


def fit_formation(x, y):
    """Fit y = alpha + beta*x + residual; all supplied observations are formation-only."""
    x, y = _pair(x, y)
    if np.var(x) <= 1e-20 or np.var(np.diff(x)) <= 1e-20 or np.var(np.diff(y)) <= 1e-20:
        raise ValueError("degenerate price or return series")
    alpha, beta = np.linalg.lstsq(np.column_stack([np.ones(len(x)), x]), y, rcond=None)[0]
    spread = y - alpha - beta*x
    phi = float(spread[:-1] @ spread[1:] / (spread[:-1] @ spread[:-1]))
    return FormationFit(float(alpha), float(beta), float(residual_df_t(spread)),
                        float(np.corrcoef(np.diff(x), np.diff(y))[0,1]), phi)


def spread_from_fit(x, y, fit):
    x, y = _pair(x, y)
    return y - fit.intercept - fit.beta*x


def simulate_pair(seed, scenario, n=560, formation=320):
    """Generate log-price levels, not real market prices.

    All scenarios share a random-walk market factor. The null has separate
    cumulative idiosyncratic shocks; the alternatives have a stationary AR(1)
    residual. The break scenario changes the slope only after formation while
    preserving the factor contribution's continuity at the boundary.
    """
    if scenario not in ("cointegrated", "correlated_null", "slope_break"):
        raise ValueError("unknown scenario")
    if not 4 <= formation < n:
        raise ValueError("invalid split")
    rng = np.random.default_rng(seed)
    dx = rng.normal(0, .012, n)
    innovations = rng.normal(0, .006, n)
    x = np.cumsum(dx)
    beta = 1.2
    if scenario == "correlated_null":
        return x, beta*x + np.cumsum(innovations)
    phi = .9
    s = np.empty(n)
    # Start at the AR(1) stationary distribution, independent of subsequent shocks.
    s[0] = rng.normal(0, .006/np.sqrt(1-phi**2))
    for t in range(1, n):
        s[t] = phi*s[t-1] + innovations[t]
    y = beta*x + s
    if scenario == "slope_break":
        y[formation:] += .8*(x[formation:]-x[formation-1])
    return x, y


def null_cutoffs(seeds, formation=320):
    """Estimate 5% lower DF and upper correlation cutoffs using separate null paths."""
    scores = [fit_formation(*[a[:formation] for a in simulate_pair(
        seed, "correlated_null", n=formation+1, formation=formation)])
              for seed in seeds]
    if len(scores) < 20:
        raise ValueError("at least 20 calibration seeds required")
    return (float(np.quantile([f.df_t for f in scores], .05)),
            float(np.quantile([f.return_correlation for f in scores], .95)))


def forecast_errors(x, y, formation, fit):
    """Frozen hedge/AR coefficient; one-step spread forecasts on held-out data.

    The current close s[t-1] is known when forecasting s[t]. No trading fills,
    position sizes or P&L are estimated.
    """
    s = spread_from_fit(x, y, fit)
    if not 4 <= formation < len(s):
        raise ValueError("invalid formation")
    current, previous = s[formation:], s[formation-1:-1]
    ar = current - fit.phi*previous
    rw = current - previous
    ar_mse, rw_mse = float(np.mean(ar**2)), float(np.mean(rw**2))
    if rw_mse <= 1e-20:
        raise ValueError("degenerate holdout")
    return ar_mse, rw_mse, 1-ar_mse/rw_mse
