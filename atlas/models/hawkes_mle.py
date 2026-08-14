"""Hawkes process MLE calibration on event timestamps."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from atlas.market.hawkes import HawkesProcess


@dataclass
class HawkesMLEResult:
    mu: np.ndarray
    alpha: np.ndarray
    beta: np.ndarray
    loglik: float
    n_events: int


def _exp_hawkes_loglik(
    events: list[list[float]],
    mu: np.ndarray,
    alpha: np.ndarray,
    beta: np.ndarray,
    t_max: float,
) -> float:
    """
    Log-likelihood for multivariate exponential Hawkes (Ogata).
    Uses recursive R_ij for efficiency on moderate tapes.
    """
    n = len(mu)
    ll = 0.0
    # Compensator ∫ λ
    for i in range(n):
        ll -= mu[i] * t_max
        for j in range(n):
            for tk in events[j]:
                if tk < t_max:
                    ll -= (alpha[i, j] / beta[i, j]) * (1.0 - np.exp(-beta[i, j] * (t_max - tk)))

    # Intensity at events
    for i in range(n):
        for t in events[i]:
            lam = mu[i]
            for j in range(n):
                for tk in events[j]:
                    if tk < t:
                        lam += alpha[i, j] * np.exp(-beta[i, j] * (t - tk))
            ll += np.log(max(lam, 1e-15))
    return float(ll)


@dataclass
class HawkesCalibrator:
    """Maximum-likelihood calibration of exponential Hawkes."""

    n_types: int = 6
    max_events_per_type: int = 200  # truncate for speed in research scaffold

    def fit(
        self,
        events: list[list[float]],
        t_max: float | None = None,
    ) -> HawkesMLEResult:
        n = self.n_types
        events = [e[-self.max_events_per_type :] for e in events]
        t_max = t_max or max((max(e) if e else 0.0) for e in events) + 1e-6

        # Parameterize: mu (n), alpha diag+off (n*n), beta shared positive
        def unpack(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            mu = np.exp(x[:n])
            alpha = np.exp(x[n : n + n * n]).reshape(n, n) * 0.5
            beta = np.exp(x[n + n * n :]) + 0.1
            beta = np.broadcast_to(beta.reshape(n, 1), (n, n)).copy()
            return mu, alpha, beta

        x0 = np.concatenate(
            [
                np.log(np.full(n, 0.5)),
                np.log(np.full(n * n, 0.2)),
                np.log(np.full(n, 1.5)),
            ]
        )

        def objective(x: np.ndarray) -> float:
            mu, alpha, beta = unpack(x)
            return -_exp_hawkes_loglik(events, mu, alpha, beta, t_max)

        res = minimize(objective, x0, method="L-BFGS-B", options={"maxiter": 80})
        mu, alpha, beta = unpack(res.x)
        ll = _exp_hawkes_loglik(events, mu, alpha, beta, t_max)
        return HawkesMLEResult(
            mu=mu,
            alpha=alpha,
            beta=beta,
            loglik=ll,
            n_events=sum(len(e) for e in events),
        )

    def fit_process(self, process_events: list[tuple[float, int]], t_max: float) -> HawkesProcess:
        buckets: list[list[float]] = [[] for _ in range(self.n_types)]
        for t, j in process_events:
            if 0 <= j < self.n_types:
                buckets[j].append(t)
        result = self.fit(buckets, t_max=t_max)
        return HawkesProcess(n_types=self.n_types, mu=result.mu, alpha=result.alpha, beta=result.beta)
