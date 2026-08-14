"""Avellaneda–Stoikov market-making quotes."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class ASParams:
    gamma: float = 0.1  # risk aversion
    sigma: float = 0.02
    T: float = 1.0
    k: float = 1.5  # fill intensity decay
    A: float = 140.0  # base intensity
    xi: float = 0.0  # optional inventory skew overlay


@dataclass
class ASQuotes:
    reservation: float
    optimal_spread: float
    bid: float
    ask: float
    bid_distance: float
    ask_distance: float
    intensity_bid: float
    intensity_ask: float


@dataclass
class AvellanedaStoikovMM:
    """
    Reservation price:

        r = S − q γ σ² (T − t)

    Optimal half-spread (symmetric approx):

        δ* = γ σ² (T − t) + (1/γ) ln(1 + γ/k)

    Quotes: bid = r − δ*, ask = r + δ*
    Fill intensity: λ(δ) = A e^{−k δ}
    """

    params: ASParams = field(default_factory=ASParams)

    def quotes(self, mid: float, inventory: float, t: float = 0.0) -> ASQuotes:
        p = self.params
        tau = max(p.T - t, 1e-6)
        reservation = mid - inventory * p.gamma * p.sigma**2 * tau - p.xi
        half = p.gamma * p.sigma**2 * tau + (1.0 / p.gamma) * np.log(1.0 + p.gamma / p.k)
        bid = reservation - half
        ask = reservation + half
        db = mid - bid
        da = ask - mid
        return ASQuotes(
            reservation=float(reservation),
            optimal_spread=float(2 * half),
            bid=float(bid),
            ask=float(ask),
            bid_distance=float(db),
            ask_distance=float(da),
            intensity_bid=float(p.A * np.exp(-p.k * db)),
            intensity_ask=float(p.A * np.exp(-p.k * da)),
        )

    def simulate_session(
        self,
        mid_path: np.ndarray,
        dt: float = 0.01,
        rng: np.random.Generator | None = None,
    ) -> dict[str, np.ndarray]:
        """Simple inventory path under AS quoting on a midprice path."""
        rng = rng or np.random.default_rng()
        n = len(mid_path)
        inv = np.zeros(n)
        pnl = np.zeros(n)
        cash = 0.0
        q = 0.0
        for i in range(n - 1):
            t = i * dt
            qte = self.quotes(float(mid_path[i]), q, t)
            # Poisson fills
            if rng.random() < qte.intensity_bid * dt:
                cash -= qte.bid
                q += 1
            if rng.random() < qte.intensity_ask * dt:
                cash += qte.ask
                q -= 1
            inv[i + 1] = q
            pnl[i + 1] = cash + q * mid_path[i + 1]
        return {"inventory": inv, "pnl": pnl, "mid": mid_path}
