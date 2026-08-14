"""Complete alpha library — every strategy implements AlphaModel."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np
from scipy.stats import norm

from atlas.alpha.fusion import ReturnDistribution
from atlas.core.types import Horizon
from atlas.market.state import MarketState


def _q(mu: float, sigma: float) -> dict[float, float]:
    return {q: float(norm.ppf(q, loc=mu, scale=max(sigma, 1e-12))) for q in (0.05, 0.25, 0.5, 0.75, 0.95)}


@dataclass
class StatArbAlpha:
    """Cointegration / residual mean-reversion proxy via microprice z-score."""

    name: str = "stat_arb"
    horizon: Horizon = "5min"
    window: int = 50
    _hist: deque[float] = field(default_factory=deque)

    def predict(self, state: MarketState) -> ReturnDistribution:
        z = (state.microprice - state.mid) / max(state.mid, 1e-8)
        self._hist.append(z)
        if len(self._hist) > self.window:
            self._hist.popleft()
        arr = np.asarray(self._hist)
        mu_z, sd = float(arr.mean()), float(arr.std() + 1e-8)
        score = (z - mu_z) / sd
        mu = -0.0003 * np.clip(score, -3, 3)
        sigma = max(state.volatility, 1e-4) * 2
        return ReturnDistribution(self.horizon, float(mu), float(sigma), _q(mu, sigma))


@dataclass
class CrossSectionalAlpha:
    """Rank / residual vs market — needs cross-section; single-name uses OFI residual."""

    name: str = "cross_sectional"
    horizon: Horizon = "1d"
    market_ofi: float = 0.0

    def predict(self, state: MarketState) -> ReturnDistribution:
        residual = (state.ofi - self.market_ofi) / 100.0
        mu = 1e-4 * np.tanh(residual)
        sigma = max(state.volatility, 1e-4) * 4
        return ReturnDistribution(self.horizon, float(mu), float(sigma), _q(mu, sigma))

    def set_market(self, market_ofi: float) -> None:
        self.market_ofi = market_ofi


@dataclass
class FactorResidualAlpha:
    """Idiosyncratic return after stripping market beta proxy."""

    name: str = "factor_residual"
    horizon: Horizon = "1h"
    beta: float = 1.0
    market_ret: float = 0.0

    def predict(self, state: MarketState) -> ReturnDistribution:
        raw = np.tanh(state.ofi / 80.0) * max(state.volatility, 1e-4)
        mu = raw - self.beta * self.market_ret
        sigma = max(state.volatility, 1e-4) * 3
        return ReturnDistribution(self.horizon, float(mu), float(sigma), _q(mu, sigma))


@dataclass
class VolatilityAlpha:
    """Trade vol-of-vol / realized vs implied-proxy (spread as IV proxy)."""

    name: str = "volatility"
    horizon: Horizon = "1h"
    _vols: deque[float] = field(default_factory=deque)

    def predict(self, state: MarketState) -> ReturnDistribution:
        self._vols.append(state.volatility)
        if len(self._vols) > 100:
            self._vols.popleft()
        rv = float(np.mean(self._vols)) if self._vols else state.volatility
        iv_proxy = state.spread / max(state.mid, 1e-8) * 50
        # Long vol when RV << IV proxy (mean-revert vol)
        mu = 0.0002 * np.tanh(iv_proxy - rv * 10)
        sigma = max(rv, 1e-4) * 2
        return ReturnDistribution(self.horizon, float(mu), float(sigma), _q(mu, sigma))


@dataclass
class EventAlpha:
    """Event / news intensity via Hawkes buy-sell imbalance spike."""

    name: str = "event"
    horizon: Horizon = "5min"

    def predict(self, state: MarketState) -> ReturnDistribution:
        lam = state.hawkes_intensity
        buy, sell = float(lam[0]), float(lam[1])
        intensity = buy + sell
        imbalance = (buy - sell) / max(intensity, 1e-8)
        spike = float(intensity > np.median(lam) * 1.5)
        mu = 2e-4 * imbalance * spike
        sigma = max(state.volatility, 1e-4) * (1 + spike)
        return ReturnDistribution(self.horizon, float(mu), float(sigma), _q(mu, sigma))


@dataclass
class RegimeAlpha:
    """Regime-conditioned directional prior."""

    name: str = "regime"
    horizon: Horizon = "1h"
    # trending, mean_rev, high_vol indices match RegimeHMM order
    trend_boost: float = 1e-4

    def predict(self, state: MarketState) -> ReturnDistribution:
        rp = state.regime_probs
        trending = float(rp[1]) if len(rp) > 1 else 0.0
        mean_rev = float(rp[2]) if len(rp) > 2 else 0.0
        crisis = float(rp[5]) if len(rp) > 5 else 0.0
        direction = np.sign(state.ofi) if abs(state.ofi) > 1 else 0.0
        mu = self.trend_boost * trending * direction - 0.5 * self.trend_boost * mean_rev * direction
        mu *= 1.0 - 0.8 * crisis  # de-risk in crisis
        sigma = max(state.volatility, 1e-4) * (1 + 2 * crisis + float(rp[4]) if len(rp) > 4 else 1)
        return ReturnDistribution(self.horizon, float(mu), float(sigma), _q(mu, sigma))
