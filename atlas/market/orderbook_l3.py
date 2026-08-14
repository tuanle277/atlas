"""L3 order-by-order book with explicit queue position."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterator

from atlas.core.types import Side
from atlas.market.lob import BookLevel, LimitOrderBook


@dataclass
class BookOrder:
    order_id: int
    side: Side
    price: float
    quantity: float
    timestamp_ns: int
    remaining: float | None = None
    hidden: float = 0.0  # iceberg hidden qty
    display: float | None = None
    is_ours: bool = False

    def __post_init__(self) -> None:
        if self.remaining is None:
            self.remaining = self.quantity
        if self.display is None:
            self.display = self.quantity - self.hidden


@dataclass
class PriceLevel:
    price: float
    orders: list[BookOrder] = field(default_factory=list)

    @property
    def total_visible(self) -> float:
        return float(sum(o.display or 0 for o in self.orders if (o.remaining or 0) > 0))

    def queue_ahead(self, order_id: int) -> float:
        ahead = 0.0
        for o in self.orders:
            if o.order_id == order_id:
                return ahead
            ahead += o.remaining or 0.0
        return ahead


@dataclass
class L3OrderBook:
    """
    Full depth with per-order queue. Supports iceberg (hidden size).
    Price-time priority.
    """

    symbol: str = "AAPL"
    bids: dict[float, PriceLevel] = field(default_factory=dict)
    asks: dict[float, PriceLevel] = field(default_factory=dict)
    orders: dict[int, BookOrder] = field(default_factory=dict)
    timestamp_ns: int = 0
    last_trade_price: float | None = None

    def best_bid(self) -> float | None:
        live = [p for p, lvl in self.bids.items() if lvl.total_visible > 0]
        return max(live) if live else None

    def best_ask(self) -> float | None:
        live = [p for p, lvl in self.asks.items() if lvl.total_visible > 0]
        return min(live) if live else None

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

    def add(self, order: BookOrder) -> None:
        self.orders[order.order_id] = order
        book = self.bids if order.side == Side.BUY else self.asks
        lvl = book.setdefault(order.price, PriceLevel(price=order.price))
        lvl.orders.append(order)
        self.timestamp_ns = max(self.timestamp_ns, order.timestamp_ns)

    def cancel(self, order_id: int, qty: float | None = None) -> float:
        """Cancel qty (or all). Returns cancelled quantity."""
        if order_id not in self.orders:
            return 0.0
        o = self.orders[order_id]
        rem = o.remaining or 0.0
        take = rem if qty is None else min(qty, rem)
        o.remaining = rem - take
        if o.display is not None:
            o.display = max(0.0, o.display - take)
        if (o.remaining or 0) <= 1e-12:
            self._remove(order_id)
        return take

    def delete(self, order_id: int) -> None:
        self.cancel(order_id, None)

    def _remove(self, order_id: int) -> None:
        o = self.orders.pop(order_id, None)
        if o is None:
            return
        book = self.bids if o.side == Side.BUY else self.asks
        lvl = book.get(o.price)
        if lvl:
            lvl.orders = [x for x in lvl.orders if x.order_id != order_id]
            if not lvl.orders:
                book.pop(o.price, None)

    def queue_ahead(self, order_id: int) -> float:
        o = self.orders.get(order_id)
        if o is None:
            return 0.0
        book = self.bids if o.side == Side.BUY else self.asks
        lvl = book.get(o.price)
        return lvl.queue_ahead(order_id) if lvl else 0.0

    def execute(self, order_id: int, qty: float) -> float:
        """Reduce resting order by execution; replenish iceberg display if needed."""
        if order_id not in self.orders:
            return 0.0
        o = self.orders[order_id]
        rem = o.remaining or 0.0
        take = min(qty, rem)
        o.remaining = rem - take
        if o.display is not None:
            o.display = max(0.0, (o.display or 0) - take)
            # Iceberg replenishment
            if o.display <= 1e-12 and o.hidden > 0 and (o.remaining or 0) > 0:
                show = min(o.hidden, o.remaining or 0)
                o.display = show
                o.hidden -= show
        if (o.remaining or 0) <= 1e-12:
            self._remove(order_id)
        return take

    def to_l2(self, depth: int = 10) -> LimitOrderBook:
        book = LimitOrderBook(depth=depth)
        bid_px = sorted(self.bids.keys(), reverse=True)[:depth]
        ask_px = sorted(self.asks.keys())[:depth]
        book.bids = [BookLevel(p, self.bids[p].total_visible) for p in bid_px]
        book.asks = [BookLevel(p, self.asks[p].total_visible) for p in ask_px]
        book.timestamp_ns = self.timestamp_ns
        book.last_trade_price = self.last_trade_price
        return book

    def apply_market_order(self, side: Side, qty: float) -> list[tuple[int, float, float]]:
        """
        Walk the book with price-time priority.
        Returns list of (order_id, fill_qty, price).
        """
        fills: list[tuple[int, float, float]] = []
        remaining = qty
        book = self.asks if side == Side.BUY else self.bids
        prices = sorted(book.keys()) if side == Side.BUY else sorted(book.keys(), reverse=True)
        for px in prices:
            if remaining <= 0:
                break
            lvl = book[px]
            for o in list(lvl.orders):
                if remaining <= 0:
                    break
                take = min(remaining, o.remaining or 0.0)
                if take <= 0:
                    continue
                self.execute(o.order_id, take)
                fills.append((o.order_id, take, px))
                remaining -= take
                self.last_trade_price = px
        return fills
