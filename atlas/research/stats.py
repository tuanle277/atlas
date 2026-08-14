"""Professional research statistics — the bar a desk actually reviews.

Implements:
  - Purged walk-forward with embargo (López de Prado)
  - Deflated Sharpe Ratio (Bailey & López de Prado)
  - Bootstrap CIs for IC / Sharpe
  - Probabilistic Sharpe Ratio
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats


@dataclass
class PurgedSplit:
    train_idx: np.ndarray
    test_idx: np.ndarray
    embargo_idx: np.ndarray


@dataclass
class PurgedWalkForward:
    """
    Chronological CV that purges overlapping label horizons and embargos
    a gap after each test block — standard for financial ML validation.
    """

    n_splits: int = 5
    train_ratio: float = 0.6
    embargo_frac: float = 0.01
    purge_horizon: int = 1  # label horizon in steps

    def split(self, n: int) -> list[PurgedSplit]:
        if n < 50:
            raise ValueError("series too short for purged CV")
        test_size = max(10, n // (self.n_splits + 2))
        embargo = max(1, int(n * self.embargo_frac))
        splits: list[PurgedSplit] = []
        cursor = int(n * self.train_ratio)
        for _ in range(self.n_splits):
            test_start = cursor
            test_end = min(n, test_start + test_size)
            if test_end - test_start < 5:
                break
            # Purge: drop train samples whose labels overlap test
            purge = self.purge_horizon
            train_end = max(0, test_start - purge)
            train_idx = np.arange(0, train_end)
            test_idx = np.arange(test_start, test_end)
            emb_start = test_end
            emb_end = min(n, test_end + embargo)
            embargo_idx = np.arange(emb_start, emb_end)
            splits.append(PurgedSplit(train_idx, test_idx, embargo_idx))
            cursor = emb_end
            if cursor >= n - 5:
                break
        return splits


def information_coefficient(pred: np.ndarray, real: np.ndarray) -> float:
    pred, real = np.asarray(pred, float), np.asarray(real, float)
    mask = np.isfinite(pred) & np.isfinite(real)
    pred, real = pred[mask], real[mask]
    if len(pred) < 5 or pred.std() < 1e-15 or real.std() < 1e-15:
        return 0.0
    return float(np.corrcoef(pred, real)[0, 1])


def rank_ic(pred: np.ndarray, real: np.ndarray) -> float:
    pred, real = np.asarray(pred, float), np.asarray(real, float)
    mask = np.isfinite(pred) & np.isfinite(real)
    pred, real = pred[mask], real[mask]
    if len(pred) < 5:
        return 0.0
    return information_coefficient(stats.rankdata(pred), stats.rankdata(real))


def sharpe_ratio(returns: np.ndarray, periods_per_year: float = 252.0) -> float:
    r = np.asarray(returns, float)
    r = r[np.isfinite(r)]
    if len(r) < 2 or r.std() < 1e-15:
        return 0.0
    return float(np.sqrt(periods_per_year) * r.mean() / r.std(ddof=1))


def probabilistic_sharpe_ratio(
    returns: np.ndarray,
    sr_benchmark: float = 0.0,
    periods_per_year: float = 252.0,
) -> float:
    """
    PSR = Φ( (SR̂ - SR*) / σ̂_SR )
    Probability that true SR exceeds benchmark.
    """
    r = np.asarray(returns, float)
    r = r[np.isfinite(r)]
    n = len(r)
    if n < 10:
        return 0.0
    sr = sharpe_ratio(r, periods_per_year=1.0)  # per-period
    # Moments
    skew = float(stats.skew(r))
    kurt = float(stats.kurtosis(r, fisher=False))  # Pearson
    # σ(SR) ≈ sqrt( (1 - skew·SR + (kurt-1)/4 · SR²) / (n-1) )
    var_sr = (1.0 - skew * sr + ((kurt - 1.0) / 4.0) * sr**2) / max(n - 1, 1)
    if var_sr <= 0:
        return 1.0 if sr > sr_benchmark else 0.0
    return float(stats.norm.cdf((sr - sr_benchmark) / np.sqrt(var_sr)))


def deflated_sharpe_ratio(
    returns: np.ndarray,
    n_trials: int,
    periods_per_year: float = 252.0,
    skew: float | None = None,
    kurtosis: float | None = None,
) -> float:
    """
    DSR: P(true SR > 0 after correcting for selection bias across n_trials).
    Bailey & López de Prado (2014).

    Observed SR is the non-annualized sample SR: mean/std * sqrt(n).
    """
    r = np.asarray(returns, float)
    r = r[np.isfinite(r)]
    n = len(r)
    if n < 10 or n_trials < 1:
        return 0.0
    # Non-annualized observed Sharpe used in the DSR paper
    sr = float(r.mean() / (r.std(ddof=1) + 1e-15) * np.sqrt(n))
    skew = float(stats.skew(r)) if skew is None else skew
    kurt = float(stats.kurtosis(r, fisher=False)) if kurtosis is None else kurtosis

    # Expected max SR under N independent null trials (standard normal order statistic approx)
    e_max = (1.0 - np.euler_gamma) * stats.norm.ppf(1 - 1.0 / n_trials) + np.euler_gamma * stats.norm.ppf(
        1 - 1.0 / (n_trials * np.e)
    )
    # Variance of the SR estimator
    var_sr = (1.0 - skew * sr + ((kurt - 1.0) / 4.0) * sr**2) / max(n - 1, 1)
    # The paper scales moments for the non-annualized SR; clamp pathological kurtosis
    var_sr = max(var_sr, 1e-8)
    return float(stats.norm.cdf((sr - e_max) / np.sqrt(var_sr)))


@dataclass
class BootstrapResult:
    estimate: float
    ci_low: float
    ci_high: float
    std: float
    n_boot: int


def bootstrap_metric(
    x: np.ndarray,
    y: np.ndarray | None,
    fn,
    n_boot: int = 500,
    alpha: float = 0.05,
    seed: int = 0,
) -> BootstrapResult:
    """Bootstrap CI for a bivariate metric fn(x,y) or univariate fn(x)."""
    rng = np.random.default_rng(seed)
    x = np.asarray(x, float)
    n = len(x)
    stats_ = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        if y is None:
            stats_.append(float(fn(x[idx])))
        else:
            yy = np.asarray(y, float)
            stats_.append(float(fn(x[idx], yy[idx])))
    arr = np.asarray(stats_)
    return BootstrapResult(
        estimate=float(np.mean(arr)),
        ci_low=float(np.quantile(arr, alpha / 2)),
        ci_high=float(np.quantile(arr, 1 - alpha / 2)),
        std=float(arr.std()),
        n_boot=n_boot,
    )
