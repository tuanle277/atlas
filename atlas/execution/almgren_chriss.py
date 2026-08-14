"""Optimal execution: Almgren–Chriss schedule."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class AlmgrenChrissParams:
    """
    Temporary impact η, permanent impact γ_impact, risk aversion λ,
    volatility σ, horizon T, inventory X.
    """

    eta: float = 1e-3
    permanent_impact: float = 1e-4
    risk_aversion: float = 1e-6
    sigma: float = 0.01
    T: float = 1.0
    X: float = 1.0
    n_steps: int = 50

    @property
    def kappa(self) -> float:
        """κ ∝ sqrt(λ σ² / η)."""
        return float(np.sqrt(self.risk_aversion * self.sigma**2 / max(self.eta, 1e-16)))


@dataclass
class ExecutionSchedule:
    times: np.ndarray
    remaining: np.ndarray
    trade_rate: np.ndarray
    expected_cost: float
    cost_variance: float


@dataclass
class AlmgrenChrissExecutor:
    """
    Continuous AC trajectory:

        x(t) = X * sinh(κ(T − t)) / sinh(κ T)

    High κ → faster execution (risk-averse); high η → slower (impact-averse).
    """

    params: AlmgrenChrissParams

    def schedule(self) -> ExecutionSchedule:
        p = self.params
        t = np.linspace(0.0, p.T, p.n_steps + 1)
        kappa = p.kappa
        if kappa * p.T < 1e-8:
            # Linear VWAP-like schedule when risk term vanishes
            remaining = p.X * (1.0 - t / p.T)
        else:
            remaining = p.X * np.sinh(kappa * (p.T - t)) / np.sinh(kappa * p.T)

        trade = -np.diff(remaining, prepend=remaining[0])
        trade[0] = 0.0
        # Expected cost ≈ permanent + temporary
        # E[C] ≈ γ X²/2 + η Σ v² Δt  (discrete approx)
        dt = p.T / p.n_steps
        rates = -np.diff(remaining) / dt
        temp = p.eta * float(np.sum(rates**2) * dt)
        perm = 0.5 * p.permanent_impact * p.X**2
        # Var(C) ≈ σ² Σ x(t)² Δt
        var = p.sigma**2 * float(np.sum(remaining[:-1] ** 2) * dt)
        return ExecutionSchedule(
            times=t,
            remaining=remaining,
            trade_rate=np.concatenate([[0.0], rates]),
            expected_cost=temp + perm,
            cost_variance=var,
        )

    def slice_orders(self, side_sign: int = 1) -> list[tuple[float, float]]:
        """Return list of (time, signed_quantity) child orders."""
        sched = self.schedule()
        dt = self.params.T / self.params.n_steps
        orders = []
        for i in range(1, len(sched.times)):
            qty = side_sign * (sched.remaining[i - 1] - sched.remaining[i])
            if abs(qty) > 1e-12:
                orders.append((float(sched.times[i - 1] + dt / 2), float(qty)))
        return orders
