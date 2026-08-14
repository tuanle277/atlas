"""Smart order routing across venues."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Venue:
    name: str
    fee_bps: float = 1.0
    latency_us: float = 50.0
    base_fill_prob: float = 0.7
    adverse_coef: float = 0.1
    impact_coef: float = 0.05


@dataclass
class VenueCost:
    venue: str
    total: float
    fill_prob: float
    expected_slippage: float
    adverse: float
    fees: float
    latency_cost: float


@dataclass
class SmartOrderRouter:
    """
    Route to v* = argmin C_v where

        C_v = E[impact] + E[slippage] + fees
              + λ_AE E[adverse] + λ_L E[latency]
    """

    venues: list[Venue] = field(default_factory=list)
    lambda_adverse: float = 1.0
    lambda_latency: float = 1e-6

    def __post_init__(self) -> None:
        if not self.venues:
            self.venues = [
                Venue("PRIMARY", fee_bps=1.0, latency_us=40, base_fill_prob=0.75),
                Venue("DARK", fee_bps=0.5, latency_us=80, base_fill_prob=0.45, adverse_coef=0.05),
                Venue("LIT_B", fee_bps=1.2, latency_us=55, base_fill_prob=0.7, impact_coef=0.04),
            ]

    def score(
        self,
        size: float,
        spread: float,
        volatility: float,
        adverse_prior: float = 0.2,
    ) -> list[VenueCost]:
        results = []
        for v in self.venues:
            fill = float(np.clip(v.base_fill_prob * np.exp(-0.0001 * abs(size)), 0.05, 0.99))
            slip = 0.5 * spread * (1.0 - fill)
            impact = v.impact_coef * (abs(size) ** 0.5) * volatility
            adverse = v.adverse_coef * adverse_prior * volatility
            fees = (v.fee_bps / 1e4) * abs(size)
            lat = self.lambda_latency * v.latency_us * volatility
            total = impact + slip + fees + self.lambda_adverse * adverse + lat
            results.append(
                VenueCost(
                    venue=v.name,
                    total=float(total),
                    fill_prob=fill,
                    expected_slippage=float(slip),
                    adverse=float(adverse),
                    fees=float(fees),
                    latency_cost=float(lat),
                )
            )
        return sorted(results, key=lambda c: c.total)

    def route(self, size: float, spread: float, volatility: float, adverse_prior: float = 0.2) -> VenueCost:
        return self.score(size, spread, volatility, adverse_prior)[0]
