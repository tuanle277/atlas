"""Hawkes point-process model for market event intensities."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


EVENT_NAMES = (
    "buy",
    "sell",
    "cancel_bid",
    "cancel_ask",
    "limit_bid",
    "limit_ask",
)


@dataclass
class HawkesProcess:
    """
    Multivariate exponential Hawkes process:

        λ_i(t) = μ_i + Σ_j Σ_{t_k^j < t} α_ij exp(-β_ij (t - t_k^j))

    Used to estimate self-/cross-excitation among LOB event types.
    """

    n_types: int = 6
    mu: np.ndarray = field(default_factory=lambda: np.full(6, 0.5))
    alpha: np.ndarray = field(default_factory=lambda: 0.3 * np.eye(6))
    beta: np.ndarray = field(default_factory=lambda: np.full((6, 6), 1.5))
    event_times: list[list[float]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.mu = np.asarray(self.mu, dtype=np.float64)
        self.alpha = np.asarray(self.alpha, dtype=np.float64)
        self.beta = np.asarray(self.beta, dtype=np.float64)
        if not self.event_times:
            self.event_times = [[] for _ in range(self.n_types)]

    def intensity(self, t: float) -> np.ndarray:
        lam = self.mu.copy()
        for j in range(self.n_types):
            for tk in self.event_times[j]:
                if tk >= t:
                    break
                dt = t - tk
                lam += self.alpha[:, j] * np.exp(-self.beta[:, j] * dt)
        return np.maximum(lam, 1e-12)

    def record(self, event_type: int, t: float) -> None:
        self.event_times[event_type].append(t)

    def next_event_probs(self, t: float) -> np.ndarray:
        """P(next event = j | F_t) ∝ λ_j(t)."""
        lam = self.intensity(t)
        return lam / lam.sum()

    def bid_depletion_prob(self, t: float) -> float:
        """
        Heuristic P(bid depletes before ask): elevated cancel_bid + sell
        relative to cancel_ask + buy.
        """
        p = self.next_event_probs(t)
        # indices: buy=0, sell=1, cancel_bid=2, cancel_ask=3
        bid_pressure = p[1] + p[2]
        ask_pressure = p[0] + p[3]
        total = bid_pressure + ask_pressure
        return float(bid_pressure / total) if total > 0 else 0.5

    def simulate(
        self,
        t_max: float,
        rng: np.random.Generator | None = None,
    ) -> list[tuple[float, int]]:
        """Ogata thinning simulation. Returns [(time, type), ...]."""
        rng = rng or np.random.default_rng()
        events: list[tuple[float, int]] = []
        t = 0.0
        # Upper bound on intensity for thinning
        while t < t_max:
            lam = self.intensity(t)
            lam_star = float(lam.sum() * 1.5 + 1e-6)
            w = rng.exponential(1.0 / lam_star)
            t = t + w
            if t > t_max:
                break
            lam_new = self.intensity(t)
            if rng.uniform() * lam_star <= lam_new.sum():
                j = int(rng.choice(self.n_types, p=lam_new / lam_new.sum()))
                self.record(j, t)
                events.append((t, j))
        return events

    @classmethod
    def calibrated_demo(cls, seed: int = 0) -> HawkesProcess:
        """Self-exciting buy/sell with mild cross-excitation."""
        rng = np.random.default_rng(seed)
        mu = np.array([0.8, 0.8, 1.2, 1.2, 1.5, 1.5])
        alpha = 0.15 * np.eye(6) + 0.05 * rng.random((6, 6))
        # Buy → buy, sell → sell excitation
        alpha[0, 0] = 0.45
        alpha[1, 1] = 0.45
        alpha[0, 1] = 0.1
        alpha[1, 0] = 0.1
        beta = np.full((6, 6), 2.0)
        return cls(mu=mu, alpha=alpha, beta=beta)
