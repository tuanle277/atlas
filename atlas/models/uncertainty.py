"""Conformal prediction intervals for abstention."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np


@dataclass
class ConformalCalibrator:
    """
    Split-conformal absolute residual scores.
    Abstain when predicted interval width > budget or 0 ∉ predictive set for direction.
    """

    alpha: float = 0.1  # 90% coverage
    window: int = 500
    scores: deque[float] = field(default_factory=deque)

    def update(self, y_true: float, y_pred: float) -> None:
        self.scores.append(abs(y_true - y_pred))
        if len(self.scores) > self.window:
            self.scores.popleft()

    @property
    def quantile(self) -> float:
        if len(self.scores) < 20:
            return 1e-3
        # Finite-sample conformal quantile
        n = len(self.scores)
        q = np.ceil((n + 1) * (1 - self.alpha)) / n
        return float(np.quantile(self.scores, min(q, 1.0)))

    def interval(self, y_pred: float) -> tuple[float, float]:
        q = self.quantile
        return y_pred - q, y_pred + q

    def should_trade(self, y_pred: float, cost: float, min_edge: float = 0.0) -> bool:
        # Cold start: fall back to simple edge check
        if len(self.scores) < 30:
            return abs(y_pred) > cost + min_edge
        lo, hi = self.interval(y_pred)
        if y_pred > 0:
            return lo > cost + min_edge
        if y_pred < 0:
            return hi < -(cost + min_edge)
        return False

    def coverage_estimate(self, residuals: np.ndarray) -> float:
        q = self.quantile
        return float(np.mean(np.abs(residuals) <= q)) if len(residuals) else 0.0
