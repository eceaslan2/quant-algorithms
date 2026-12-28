"""One-step-ahead conditional variance forecasts for zero-mean returns."""

from collections import deque
from math import fsum, isfinite, log, sqrt
from random import Random
from typing import Sequence

FLOOR = 1e-12


def forecasts(
    returns: Sequence[float], *, decay: float = 0.94,
    window: int = 20, warmup: int = 60,
) -> tuple[list[float], list[float]]:
    """Predict variance for observation t using observations strictly before t.

    Both outputs contain n-warmup forecasts, aligned with returns[warmup:].
    The initial EWMA uses the first warmup squared returns; the rolling
    baseline uses the last window of those returns. Both assume mean zero.
    """
    if not isfinite(decay) or not 0 < decay < 1:
        raise ValueError("decay must be in (0, 1)")
    if window < 1 or warmup < window or len(returns) <= warmup:
        raise ValueError("require 1 <= window <= warmup < len(returns)")
    if any(not isfinite(r) for r in returns):
        raise ValueError("returns must be finite")
    squares = [r * r for r in returns]
    if any(not isfinite(x) for x in squares):
        raise ValueError("squared returns must be finite")
    variance = max(FLOOR, fsum(squares[:warmup]) / warmup)
    recent = deque(squares[warmup-window:warmup], maxlen=window)
    ewma, rolling = [], []
    for t in range(warmup, len(returns)):
        ewma.append(variance)
        rolling.append(max(FLOOR, fsum(recent) / window))
        # Observe r_t only AFTER issuing the forecast for r_t.
        variance = max(FLOOR, decay * variance + (1-decay) * squares[t])
        recent.append(squares[t])
    return ewma, rolling


def synthetic_returns(
    n: int, seed: int, scenario: str
) -> tuple[list[float], list[float]]:
    """Generate returns and latent variances; the latter are evaluation-only.

    Stationary: sigma = 1.0% per day.
    Switching: independent two-state Markov chain. Low sigma = 0.7%, high
    sigma = 2.4%; transitions low->high 3%, high->low 8% per observation.
    """
    if n < 1 or scenario not in {"stationary", "switching"}:
        raise ValueError("invalid length or scenario")
    # Separate state/shock streams so shocks are paired across scenarios.
    states, shocks = Random(seed), Random(seed + 10_000_000)
    high = False
    returns, variances = [], []
    for _ in range(n):
        if scenario == "switching":
            u = states.random()
            if high:
                high = not (u < 0.08)
            else:
                high = u < 0.03
            sigma = 0.024 if high else 0.007
        else:
            sigma = 0.01
        variances.append(sigma * sigma)
        returns.append(sigma * shocks.gauss(0, 1))
    return returns, variances


def qlike(variance: float, realized_square: float) -> float:
    """QLIKE score up to a target-only term; smaller is better."""
    if not isfinite(variance) or variance <= 0:
        raise ValueError("forecast variance must be positive and finite")
    if not isfinite(realized_square) or realized_square < 0:
        raise ValueError("realized square must be finite and nonnegative")
    return log(variance) + realized_square / variance


def oracle_excess(variance: float, truth: float) -> float:
    """Expected QLIKE regret relative to knowing the latent variance."""
    if not (isfinite(variance) and isfinite(truth) and variance > 0 and truth > 0):
        raise ValueError("variances must be finite and positive")
    ratio = truth / variance
    return ratio - log(ratio) - 1


def annualized_vol_pp_error(variance: float, truth: float) -> float:
    """Absolute volatility error, annualized percentage points (252 days)."""
    return abs(sqrt(252 * variance) - sqrt(252 * truth)) * 100
