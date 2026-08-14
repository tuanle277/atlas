"""Multi-venue books with clock synchronization."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from atlas.core.events import MarketEvent
from atlas.market.orderbook_l3 import L3OrderBook


@dataclass
class VenueClock:
    """Per-venue exchange clock vs local receive clock."""

    venue: str
    offset_ns: int = 0  # exchange - local estimate
    drift_ppb: float = 0.0
    last_exchange_ns: int = 0
    last_receive_ns: int = 0

    def sync(self, ts_exchange: int, ts_receive: int) -> None:
        """Simple one-way offset update with EMA."""
        sample = ts_exchange - ts_receive
        if self.last_receive_ns == 0:
            self.offset_ns = sample
        else:
            self.offset_ns = int(0.9 * self.offset_ns + 0.1 * sample)
            dt_ex = ts_exchange - self.last_exchange_ns
            dt_rx = ts_receive - self.last_receive_ns
            if dt_rx > 0:
                self.drift_ppb = 1e9 * (dt_ex - dt_rx) / dt_rx
        self.last_exchange_ns = ts_exchange
        self.last_receive_ns = ts_receive

    def to_local(self, ts_exchange: int) -> int:
        return ts_exchange - self.offset_ns

    def to_exchange(self, ts_local: int) -> int:
        return ts_local + self.offset_ns


@dataclass
class MultiVenueBook:
    """Consolidated view across venues with per-venue L3 books."""

    symbols: list[str] = field(default_factory=lambda: ["AAPL"])
    venues: list[str] = field(default_factory=lambda: ["XNAS", "XNYS", "ARCX", "BATS", "EDGX"])
    books: dict[tuple[str, str], L3OrderBook] = field(default_factory=dict)
    clocks: dict[str, VenueClock] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for v in self.venues:
            self.clocks.setdefault(v, VenueClock(venue=v))
            for s in self.symbols:
                self.books.setdefault((s, v), L3OrderBook(symbol=s))

    def on_event(self, event: MarketEvent) -> None:
        venue = event.venue.split("/")[0]
        if venue not in self.clocks:
            self.clocks[venue] = VenueClock(venue=venue)
            for s in self.symbols:
                self.books.setdefault((s, venue), L3OrderBook(symbol=s))
        self.clocks[venue].sync(event.ts_exchange, event.ts_receive)

    def nbbo(self, symbol: str) -> tuple[float | None, float | None, str | None, str | None]:
        """National best bid/offer across venues."""
        best_bid, best_ask = None, None
        bid_v, ask_v = None, None
        for (sym, venue), book in self.books.items():
            if sym != symbol:
                continue
            bb, ba = book.best_bid(), book.best_ask()
            if bb is not None and (best_bid is None or bb > best_bid):
                best_bid, bid_v = bb, venue
            if ba is not None and (best_ask is None or ba < best_ask):
                best_ask, ask_v = ba, venue
        return best_bid, best_ask, bid_v, ask_v

    def clock_skew_matrix_ns(self) -> dict[str, int]:
        return {v: c.offset_ns for v, c in self.clocks.items()}
