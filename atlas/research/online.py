"""Online calibration — update θ from (prediction, outcome) pairs."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np


@dataclass
class OnlineCalibrator:
    """
    Rolling IC, calibration slope/intercept, and simple gain adaptation:
        μ ← g * μ_raw  where g tracks realized efficiency.
    """

    window: int = 200
    preds: deque[float] = field(default_factory=deque)
    reals: deque[float] = field(default_factory=deque)
    gain: float = 1.0
    bias: float = 0.0

    def update(self, predicted: float, realized: float) -> None:
        self.preds.append(predicted)
        self.reals.append(realized)
        if len(self.preds) > self.window:
            self.preds.popleft()
            self.reals.popleft()
        if len(self.preds) >= 30:
            p = np.asarray(self.preds)
            r = np.asarray(self.reals)
            # OLS: r ≈ bias + gain * p
            var = float(np.var(p))
            if var > 1e-16:
                cov = float(np.cov(p, r)[0, 1])
                self.gain = float(np.clip(cov / var, 0.1, 2.0))
                self.bias = float(r.mean() - self.gain * p.mean())

    def calibrate(self, mu_raw: float) -> float:
        return self.bias + self.gain * mu_raw

    @property
    def rolling_ic(self) -> float:
        if len(self.preds) < 10:
            return 0.0
        p, r = np.asarray(self.preds), np.asarray(self.reals)
        if p.std() < 1e-12 or r.std() < 1e-12:
            return 0.0
        return float(np.corrcoef(p, r)[0, 1])

    @property
    def mse(self) -> float:
        if not self.preds:
            return 0.0
        p, r = np.asarray(self.preds), np.asarray(self.reals)
        return float(np.mean((p - r) ** 2))

    def diagnostics(self) -> dict[str, float]:
        return {
            "rolling_ic": self.rolling_ic,
            "gain": self.gain,
            "bias": self.bias,
            "mse": self.mse,
            "n": float(len(self.preds)),
        }
