"""SIP / consolidated quote & trade feed handler (normalized)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

import numpy as np
import pandas as pd

from atlas.core.events import MarketEvent, MarketEventType
from atlas.core.types import Side


@dataclass
class SipQuote:
    ts_exchange: int
    ts_receive: int
    symbol: str
    bid: float
    bid_size: float
    ask: float
    ask_size: float
    bid_venue: str
    ask_venue: str


@dataclass
class SipTrade:
    ts_exchange: int
    ts_receive: int
    symbol: str
    price: float
    size: float
    venue: str
    side: Side | None = None


class SipNormalizer:
    """Convert SIP-like records into canonical MarketEvents."""

    def quote_to_event(self, q: SipQuote) -> MarketEvent:
        return MarketEvent(
            ts_exchange=q.ts_exchange,
            ts_receive=q.ts_receive,
            venue=f"{q.bid_venue}/{q.ask_venue}",
            symbol=q.symbol,
            event_type=MarketEventType.QUOTE,
            price=0.5 * (q.bid + q.ask),
            quantity=q.bid_size + q.ask_size,
            meta={
                "bid": q.bid,
                "ask": q.ask,
                "bid_size": q.bid_size,
                "ask_size": q.ask_size,
                "bid_venue": q.bid_venue,
                "ask_venue": q.ask_venue,
            },
        )

    def trade_to_event(self, t: SipTrade) -> MarketEvent:
        return MarketEvent(
            ts_exchange=t.ts_exchange,
            ts_receive=t.ts_receive,
            venue=t.venue,
            symbol=t.symbol,
            event_type=MarketEventType.TRADE,
            price=t.price,
            quantity=t.size,
            side=t.side,
        )

    def from_dataframe(self, quotes: pd.DataFrame) -> Iterator[MarketEvent]:
        for row in quotes.itertuples(index=False):
            q = SipQuote(
                ts_exchange=int(row.ts_exchange),
                ts_receive=int(getattr(row, "ts_receive", row.ts_exchange)),
                symbol=str(row.symbol),
                bid=float(row.bid),
                bid_size=float(row.bid_size),
                ask=float(row.ask),
                ask_size=float(row.ask_size),
                bid_venue=str(getattr(row, "bid_venue", "SIP")),
                ask_venue=str(getattr(row, "ask_venue", "SIP")),
            )
            yield self.quote_to_event(q)


def synthesize_sip_day(symbol: str = "AAPL", n: int = 500, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    mid = 190.0
    rows = []
    ts = 1_000_000_000_000
    venues = ["XNAS", "XNYS", "ARCX", "BATS", "EDGX"]
    for i in range(n):
        ts += int(rng.integers(50_000, 2_000_000))
        mid *= np.exp(rng.normal(0, 5e-5))
        spread = 0.01 * rng.choice([1, 1, 1, 2])
        rows.append(
            {
                "ts_exchange": ts,
                "ts_receive": ts + int(rng.integers(200, 8000)),
                "symbol": symbol,
                "bid": mid - spread / 2,
                "ask": mid + spread / 2,
                "bid_size": float(rng.integers(100, 2000)),
                "ask_size": float(rng.integers(100, 2000)),
                "bid_venue": venues[int(rng.integers(0, len(venues)))],
                "ask_venue": venues[int(rng.integers(0, len(venues)))],
            }
        )
    return pd.DataFrame(rows)
