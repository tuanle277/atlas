"""Limit order book reconstruction and microstructure features."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterator

import numpy as np

from atlas.core.types import EventType, Side


@dataclass(slots=True)
class BookLevel:
    price: float
    size: float


@dataclass
class LimitOrderBook:
    """L2 book with fixed depth. Prices are absolute; sizes are shares."""

    depth: int = 10
    bids: list[BookLevel] = field(default_factory=list)
    asks: list[BookLevel] = field(default_factory=list)
    last_trade_price: float | None = None
    timestamp_ns: int = 0

    def best_bid(self) -> float | None:
        return self.bids[0].price if self.bids else None

    def best_ask(self) -> float | None:
        return self.asks[0].price if self.asks else None

    def mid(self) -> float | None:
        bb, ba = self.best_bid(), self.best_ask()
        if bb is None or ba is None:
            return None
        return 0.5 * (bb + ba)

    def spread(self) -> float | None:
        bb, ba = self.best_bid(), self.best_ask()
        if bb is None or ba is None:
            return None
        return ba - bb

    def microprice(self) -> float | None:
        """Volume-weighted microprice at top of book."""
        if not self.bids or not self.asks:
            return None
        qb, qa = self.bids[0].size, self.asks[0].size
        if qb + qa <= 0:
            return self.mid()
        return (self.asks[0].price * qb + self.bids[0].price * qa) / (qa + qb)

    def imbalance(self, levels: int = 1) -> float:
        """I = (Qb - Qa) / (Qb + Qa) over the first `levels`."""
        n = min(levels, len(self.bids), len(self.asks))
        if n == 0:
            return 0.0
        qb = sum(self.bids[i].size for i in range(n))
        qa = sum(self.asks[i].size for i in range(n))
        denom = qb + qa
        return 0.0 if denom <= 0 else (qb - qa) / denom

    def depth_imbalances(self, depths: tuple[int, ...] = (1, 5, 10, 20)) -> dict[int, float]:
        return {d: self.imbalance(d) for d in depths}

    def total_depth(self, side: Side, levels: int | None = None) -> float:
        book = self.bids if side == Side.BUY else self.asks
        n = len(book) if levels is None else min(levels, len(book))
        return float(sum(book[i].size for i in range(n)))

    def feature_vector(self) -> np.ndarray:
        """
        Classic DeepLOB-style flattened book:
        [pb1, qb1, ..., pbL, qbL, pa1, qa1, ..., paL, qaL]
        """
        L = self.depth
        x = np.zeros(4 * L, dtype=np.float64)
        for i in range(min(L, len(self.bids))):
            x[2 * i] = self.bids[i].price
            x[2 * i + 1] = self.bids[i].size
        offset = 2 * L
        for i in range(min(L, len(self.asks))):
            x[offset + 2 * i] = self.asks[i].price
            x[offset + 2 * i + 1] = self.asks[i].size
        return x

    def apply_snapshot(
        self,
        bid_prices: np.ndarray,
        bid_sizes: np.ndarray,
        ask_prices: np.ndarray,
        ask_sizes: np.ndarray,
        timestamp_ns: int = 0,
    ) -> None:
        self.bids = [
            BookLevel(float(p), float(s))
            for p, s in zip(bid_prices[: self.depth], bid_sizes[: self.depth])
            if s > 0
        ]
        self.asks = [
            BookLevel(float(p), float(s))
            for p, s in zip(ask_prices[: self.depth], ask_sizes[: self.depth])
            if s > 0
        ]
        self.timestamp_ns = timestamp_ns

    def copy(self) -> LimitOrderBook:
        return LimitOrderBook(
            depth=self.depth,
            bids=[BookLevel(b.price, b.size) for b in self.bids],
            asks=[BookLevel(a.price, a.size) for a in self.asks],
            last_trade_price=self.last_trade_price,
            timestamp_ns=self.timestamp_ns,
        )


@dataclass(slots=True)
class BookEvent:
    timestamp_ns: int
    event_type: EventType
    side: Side
    price: float
    size: float
    order_id: int | None = None


@dataclass
class OrderFlowTracker:
    """Tracks order-flow imbalance between successive book updates."""

    prev_bid_qty: float = 0.0
    prev_ask_qty: float = 0.0
    prev_bid_px: float | None = None
    prev_ask_px: float | None = None

    def update(self, book: LimitOrderBook) -> float:
        """
        Cont–Kukanov–Stoikov style OFI at top of book.
        OFI = ΔQ_bid − ΔQ_ask with price-change conventions.
        """
        bb, ba = book.best_bid(), book.best_ask()
        qb = book.bids[0].size if book.bids else 0.0
        qa = book.asks[0].size if book.asks else 0.0

        d_bid = 0.0
        d_ask = 0.0

        if bb is not None and self.prev_bid_px is not None:
            if bb > self.prev_bid_px:
                d_bid = qb
            elif bb < self.prev_bid_px:
                d_bid = -self.prev_bid_qty
            else:
                d_bid = qb - self.prev_bid_qty

        if ba is not None and self.prev_ask_px is not None:
            if ba < self.prev_ask_px:
                d_ask = qa
            elif ba > self.prev_ask_px:
                d_ask = -self.prev_ask_qty
            else:
                d_ask = qa - self.prev_ask_qty

        ofi = d_bid - d_ask
        self.prev_bid_qty, self.prev_ask_qty = qb, qa
        self.prev_bid_px, self.prev_ask_px = bb, ba
        return ofi


def synthetic_book(
    mid: float = 100.0,
    spread: float = 0.02,
    depth: int = 10,
    base_size: float = 100.0,
    rng: np.random.Generator | None = None,
) -> LimitOrderBook:
    """Generate a realistic synthetic L2 snapshot."""
    rng = rng or np.random.default_rng()
    tick = spread / 2
    book = LimitOrderBook(depth=depth)
    bids, asks = [], []
    for i in range(depth):
        bids.append(BookLevel(mid - tick - i * tick, base_size * rng.uniform(0.5, 1.5)))
        asks.append(BookLevel(mid + tick + i * tick, base_size * rng.uniform(0.5, 1.5)))
    book.bids = bids
    book.asks = asks
    return book


def iter_synthetic_tape(
    n_events: int = 1000,
    mid0: float = 100.0,
    depth: int = 10,
    seed: int = 42,
) -> Iterator[tuple[LimitOrderBook, float, int]]:
    """Yield (book, ofi, timestamp_ns) from a simple random-walk tape."""
    rng = np.random.default_rng(seed)
    book = synthetic_book(mid=mid0, depth=depth, rng=rng)
    ofi_tracker = OrderFlowTracker()
    ts = 0
    for _ in range(n_events):
        mid = book.mid() or mid0
        mid += rng.normal(0, 0.005)
        # Rebalance sizes to induce OFI
        for lvl in book.bids:
            lvl.size = max(1.0, lvl.size + rng.normal(0, 10))
            lvl.price = mid - (book.spread() or 0.02) / 2 - book.bids.index(lvl) * 0.01
        for lvl in book.asks:
            lvl.size = max(1.0, lvl.size + rng.normal(0, 10))
            lvl.price = mid + (book.spread() or 0.02) / 2 + book.asks.index(lvl) * 0.01
        # Fix prices cleanly
        spread = 0.02
        for i, lvl in enumerate(book.bids):
            lvl.price = mid - spread / 2 - i * 0.01
        for i, lvl in enumerate(book.asks):
            lvl.price = mid + spread / 2 + i * 0.01
        ts += int(rng.integers(100_000, 5_000_000))  # 0.1–5 ms
        book.timestamp_ns = ts
        ofi = ofi_tracker.update(book)
        yield book.copy(), ofi, ts
