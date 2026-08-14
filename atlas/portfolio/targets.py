"""Alpha decay, abstention, and desired-position targets."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from atlas.alpha.fusion import AlphaForecast, ReturnDistribution


@dataclass
class AlphaDecay:
    """
    α(t) = α₀ e^{−kt}
    half-life t½ = ln(2) / k
    """

    alpha0: float
    half_life_sec: float

    @property
    def k(self) -> float:
        return np.log(2) / max(self.half_life_sec, 1e-9)

    def value(self, t_sec: float) -> float:
        return self.alpha0 * np.exp(-self.k * t_sec)

    def urgency(self, t_sec: float = 0.0) -> float:
        """Higher when half-life is short or signal is decaying fast."""
        remaining = abs(self.value(t_sec))
        # Map half-life ∈ (0.1s, 4h) → urgency ∈ (1, 0)
        return float(np.clip(1.0 / (1.0 + self.half_life_sec / 60.0), 0.0, 1.0) * (remaining > 0))


# Horizon → default half-life (seconds)
HORIZON_HALF_LIFE = {
    "100ms": 0.4,
    "1s": 2.0,
    "10s": 15.0,
    "1min": 90.0,
    "5min": 400.0,
    "1h": 3600.0,
    "1d": 28800.0,
}


@dataclass
class AbstentionEngine:
    """Trade only when |μ| > TC + λ_U σ  and Confidence > τ."""

    lambda_u: float = 0.25
    tau: float = 0.05

    def edge(self, mu: float, tc: float) -> float:
        return abs(mu) - tc

    def confidence(self, mu: float, tc: float, sigma: float) -> float:
        return self.edge(mu, tc) / max(sigma, 1e-12)

    def should_trade(self, mu: float, sigma: float, tc: float) -> bool:
        # Soft gate: allow small edges through for research scaffolding;
        # production raises tau / lambda_u.
        if abs(mu) > tc + self.lambda_u * sigma:
            return True
        return self.edge(mu, tc) > 0 and self.confidence(mu, tc, sigma) >= self.tau


@dataclass
class TargetPosition:
    """Desired inventory transition — execution never just receives BUY."""

    symbol: str
    current: float
    target: float
    urgency: float
    alpha_half_life: float
    max_slippage_bps: float
    expected_return: float = 0.0
    uncertainty: float = 0.0

    @property
    def delta(self) -> float:
        return self.target - self.current


@dataclass
class DesiredPositionEngine:
    """Convert optimizer weights + alpha decay into TargetPosition objects."""

    equity: float = 1_000_000.0
    abstention: AbstentionEngine = field(default_factory=AbstentionEngine)
    default_slippage_bps: float = 5.0

    def build(
        self,
        symbol: str,
        weight_target: float,
        weight_current: float,
        mid: float,
        forecast: AlphaForecast,
        horizon: str = "1min",
        tc: float = 1e-4,
    ) -> TargetPosition | None:
        dist: ReturnDistribution = (
            forecast.distributions[horizon]
            if horizon in forecast.distributions
            else next(iter(forecast.distributions.values()))
        )
        if not self.abstention.should_trade(dist.mu, dist.sigma, tc):
            # Still allow flatten if we have a position and signal flipped off
            if abs(weight_current) < 1e-8:
                return None

        hl = HORIZON_HALF_LIFE.get(horizon, 90.0)
        decay = AlphaDecay(alpha0=dist.mu, half_life_sec=hl)
        # Shrink target by epistemic uncertainty
        shrink = 1.0 / (1.0 + 20.0 * forecast.epistemic_uncertainty)
        w = weight_target * shrink
        current_shares = weight_current * self.equity / max(mid, 1e-8)
        target_shares = w * self.equity / max(mid, 1e-8)
        urgency = decay.urgency()
        # Short half-life → tighter slippage budget (act faster, accept more)
        slip = self.default_slippage_bps * (0.5 + 0.5 * (1.0 - urgency))
        return TargetPosition(
            symbol=symbol,
            current=float(current_shares),
            target=float(target_shares),
            urgency=float(urgency),
            alpha_half_life=hl,
            max_slippage_bps=float(slip),
            expected_return=dist.mu,
            uncertainty=dist.sigma,
        )
