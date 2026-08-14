"""Distributional alpha forecasts and mixture-of-experts fusion."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from atlas.core.types import DEFAULT_HORIZONS, Horizon
from atlas.market.state import MarketState


@dataclass
class ReturnDistribution:
    """Predictive distribution for a single horizon."""

    horizon: Horizon
    mu: float
    sigma: float
    quantiles: dict[float, float] = field(default_factory=dict)

    @property
    def confidence_ratio(self) -> float:
        """S = μ / σ — edge relative to uncertainty."""
        return self.mu / self.sigma if self.sigma > 1e-12 else 0.0

    def should_trade(self, cost: float, k: float = 1.0) -> bool:
        """Abstain unless |μ| > c + kσ."""
        return abs(self.mu) > cost + k * self.sigma


@dataclass
class AlphaForecast:
    """Multi-horizon distributional forecast for one asset."""

    symbol: str
    distributions: dict[Horizon, ReturnDistribution]
    fill_prob: float = 0.5
    adverse_prob: float = 0.5
    regime_probs: np.ndarray | None = None
    epistemic_uncertainty: float = 0.0

    def primary(self, horizon: Horizon = "1min") -> ReturnDistribution:
        return self.distributions[horizon]


class AlphaModel(Protocol):
    name: str
    horizon: Horizon

    def predict(self, state: MarketState) -> ReturnDistribution: ...


@dataclass
class MicrostructureAlpha:
    """Order-flow / imbalance alpha for short horizons."""

    name: str = "order_flow"
    horizon: Horizon = "1s"
    ofi_coef: float = 1e-5
    imb_coef: float = 5e-4

    def predict(self, state: MarketState) -> ReturnDistribution:
        mu = self.ofi_coef * state.ofi + self.imb_coef * state.imbalance.get(1, 0.0)
        sigma = max(state.volatility, 1e-4) * 0.5 + 1e-4
        q = _normal_quantiles(mu, sigma)
        return ReturnDistribution(self.horizon, mu, sigma, q)


@dataclass
class MeanReversionAlpha:
    name: str = "mean_reversion"
    horizon: Horizon = "5min"
    lookback_dev: float = 0.0
    strength: float = 0.3

    def predict(self, state: MarketState) -> ReturnDistribution:
        # Microprice vs mid as short-term dislocation
        dislocation = (state.microprice - state.mid) / max(state.mid, 1e-8)
        mu = -self.strength * dislocation
        sigma = max(state.volatility, 1e-4) * 2.0
        return ReturnDistribution(self.horizon, mu, sigma, _normal_quantiles(mu, sigma))


@dataclass
class MomentumAlpha:
    name: str = "momentum"
    horizon: Horizon = "1h"
    coef: float = 0.2

    def predict(self, state: MarketState) -> ReturnDistribution:
        # Use recent return embedded in feature vector if available; else ofi proxy
        mu = self.coef * np.tanh(state.ofi / 50.0) * max(state.volatility, 1e-4)
        sigma = max(state.volatility, 1e-4) * 3.0
        return ReturnDistribution(self.horizon, mu, sigma, _normal_quantiles(mu, sigma))


@dataclass
class LiquidityAlpha:
    name: str = "liquidity"
    horizon: Horizon = "10s"

    def predict(self, state: MarketState) -> ReturnDistribution:
        # Bid depletion → negative short-horizon expected return
        mu = (0.5 - state.bid_depletion_prob) * 2e-4
        sigma = max(state.spread / max(state.mid, 1e-8), 1e-5)
        return ReturnDistribution(self.horizon, mu, sigma, _normal_quantiles(mu, sigma))


def _normal_quantiles(mu: float, sigma: float) -> dict[float, float]:
    from scipy.stats import norm

    levels = (0.05, 0.25, 0.5, 0.75, 0.95)
    return {q: float(norm.ppf(q, loc=mu, scale=sigma)) for q in levels}


@dataclass
class AlphaFusionEngine:
    """
    Regime-conditioned mixture of experts:

        μ̂_t = Σ_k g_k(z_t) α_t^{(k)}
    """

    models: list[AlphaModel] = field(default_factory=list)
    cost_bps: float = 1.0

    def __post_init__(self) -> None:
        if not self.models:
            from atlas.alpha.library import (
                CrossSectionalAlpha,
                EventAlpha,
                FactorResidualAlpha,
                RegimeAlpha,
                StatArbAlpha,
                VolatilityAlpha,
            )

            self.models = [
                MicrostructureAlpha(),
                MeanReversionAlpha(),
                MomentumAlpha(),
                LiquidityAlpha(),
                StatArbAlpha(),
                CrossSectionalAlpha(),
                FactorResidualAlpha(),
                VolatilityAlpha(),
                EventAlpha(),
                RegimeAlpha(),
            ]

    def gate(self, state: MarketState) -> np.ndarray:
        """Softmax gate over experts using regime belief + horizon priors."""
        n = len(self.models)
        logits = np.zeros(n)
        rp = state.regime_probs
        for i, m in enumerate(self.models):
            if m.name == "order_flow":
                logits[i] = 1.0 + 2.0 * (rp[1] + rp[4])
            elif m.name == "mean_reversion":
                logits[i] = 1.0 + 3.0 * rp[2]
            elif m.name == "momentum":
                logits[i] = 1.0 + 2.5 * rp[1]
            elif m.name == "liquidity":
                logits[i] = 1.0 + 2.0 * (rp[3] + rp[5])
            elif m.name == "stat_arb":
                logits[i] = 1.0 + 2.0 * rp[2]
            elif m.name == "cross_sectional":
                logits[i] = 1.2
            elif m.name == "factor_residual":
                logits[i] = 1.0 + 1.5 * rp[1]
            elif m.name == "volatility":
                logits[i] = 1.0 + 2.0 * (rp[4] + rp[5])
            elif m.name == "event":
                logits[i] = 1.0 + 2.5 * float(np.max(state.hawkes_intensity) > 1.0)
            elif m.name == "regime":
                logits[i] = 1.5
            else:
                logits[i] = 1.0
        e = np.exp(logits - logits.max())
        return e / e.sum()

    def fuse(self, state: MarketState, symbol: str = "ASSET") -> AlphaForecast:
        weights = self.gate(state)
        preds = [m.predict(state) for m in self.models]

        # Aggregate into multi-horizon map (each expert owns its horizon; blend same-horizon)
        by_horizon: dict[Horizon, list[tuple[float, ReturnDistribution]]] = {}
        for w, p in zip(weights, preds):
            by_horizon.setdefault(p.horizon, []).append((w, p))

        distributions: dict[Horizon, ReturnDistribution] = {}
        expert_mus = []
        for h, items in by_horizon.items():
            wsum = sum(w for w, _ in items) or 1.0
            mu = sum(w * p.mu for w, p in items) / wsum
            var = sum(w * (p.sigma**2 + p.mu**2) for w, p in items) / wsum - mu**2
            sigma = float(np.sqrt(max(var, 1e-12)))
            distributions[h] = ReturnDistribution(h, float(mu), sigma, _normal_quantiles(mu, sigma))
            expert_mus.append(mu)

        # Fill missing horizons with scaled primary
        primary = next(iter(distributions.values()))
        for h in DEFAULT_HORIZONS:
            if h not in distributions:
                scale = _horizon_scale(h) / _horizon_scale(primary.horizon)
                mu = primary.mu * scale
                sigma = primary.sigma * np.sqrt(abs(scale))
                distributions[h] = ReturnDistribution(
                    h, float(mu), float(sigma), _normal_quantiles(mu, sigma)
                )

        epi = float(np.var(expert_mus)) if len(expert_mus) > 1 else 0.0
        fill = float(np.clip(0.5 + 0.3 * (1 - state.bid_depletion_prob), 0.05, 0.95))
        adverse = float(np.clip(state.volatility * 50 + state.spread / max(state.mid, 1), 0.05, 0.95))

        return AlphaForecast(
            symbol=symbol,
            distributions=distributions,
            fill_prob=fill,
            adverse_prob=adverse,
            regime_probs=state.regime_probs.copy(),
            epistemic_uncertainty=epi,
        )

    def cross_section(
        self,
        states: dict[str, MarketState],
        horizon: Horizon = "1min",
    ) -> tuple[np.ndarray, np.ndarray, list[str]]:
        """Return (μ, diag-σ) vectors across symbols."""
        symbols = sorted(states)
        mus, sigs = [], []
        for sym in symbols:
            fc = self.fuse(states[sym], sym)
            d = fc.primary(horizon) if horizon in fc.distributions else next(iter(fc.distributions.values()))
            # Shrink by epistemic uncertainty
            shrink = 1.0 / (1.0 + 10.0 * fc.epistemic_uncertainty)
            mus.append(d.mu * shrink)
            sigs.append(d.sigma)
        return np.array(mus), np.array(sigs), symbols


def _horizon_scale(h: Horizon) -> float:
    mapping = {
        "100ms": 0.1,
        "1s": 1.0,
        "10s": 10.0,
        "1min": 60.0,
        "5min": 300.0,
        "1h": 3600.0,
        "1d": 86400.0,
    }
    return mapping[h]
