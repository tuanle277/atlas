"""Inventory-aware market-making strategy integrated into ATLAS."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from atlas.core.types import Side
from atlas.execution.avellaneda_stoikov import ASParams, AvellanedaStoikovMM
from atlas.market.state import MarketState


@dataclass
class MMQuote:
    bid: float
    ask: float
    bid_size: float
    ask_size: float
    reservation: float
    inventory: float


@dataclass
class MarketMakingStrategy:
    """
    Standalone AS market maker with regime-adaptive γ and size.
    """

    params: ASParams = field(default_factory=ASParams)
    inventory: float = 0.0
    max_inventory: float = 100.0
    base_size: float = 100.0
    cash: float = 0.0
    pnl: float = 0.0
    quotes_log: list[MMQuote] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.mm = AvellanedaStoikovMM(params=self.params)

    def on_state(self, state: MarketState, t: float = 0.0) -> MMQuote:
        # Adapt risk aversion in high-vol / crisis regimes
        rp = state.regime_probs
        high_vol = float(rp[4] + rp[5]) if len(rp) > 5 else 0.0
        self.mm.params.gamma = self.params.gamma * (1 + 2 * high_vol)
        self.mm.params.sigma = max(state.volatility, 1e-4) * 10

        q = self.mm.quotes(state.mid, self.inventory, t)
        # Skew sizes with inventory
        bid_sz = self.base_size * (1.0 if self.inventory < self.max_inventory else 0.1)
        ask_sz = self.base_size * (1.0 if self.inventory > -self.max_inventory else 0.1)
        if self.inventory > 0:
            ask_sz *= 1.5
            bid_sz *= 0.5
        elif self.inventory < 0:
            bid_sz *= 1.5
            ask_sz *= 0.5

        quote = MMQuote(
            bid=q.bid,
            ask=q.ask,
            bid_size=bid_sz,
            ask_size=ask_sz,
            reservation=q.reservation,
            inventory=self.inventory,
        )
        self.quotes_log.append(quote)
        return quote

    def on_fill(self, side: Side, price: float, qty: float) -> None:
        if side == Side.BUY:
            self.inventory += qty
            self.cash -= price * qty
        else:
            self.inventory -= qty
            self.cash += price * qty
        self.pnl = self.cash + self.inventory * price
