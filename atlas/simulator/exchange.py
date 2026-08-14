"""Event-driven limit-order-book exchange simulator."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Callable

import numpy as np

from atlas.core.types import OrderType, Side
from atlas.market.lob import LimitOrderBook


class OrderStatus(str, Enum):
    NEW = "new"
    SUBMITTED = "submitted"
    PARTIAL = "partial"
    FILLED = "filled"
    CANCELLED = "cancelled"
    REJECTED = "rejected"


@dataclass
class SimOrder:
    order_id: int
    side: Side
    quantity: float
    order_type: OrderType
    limit_price: float | None
    decision_ts_ns: int
    submit_ts_ns: int
    exchange_ts_ns: int | None = None
    filled: float = 0.0
    avg_price: float = 0.0
    queue_position: float = 0.0
    status: OrderStatus = OrderStatus.NEW
    fees: float = 0.0
    impact: float = 0.0
    venue: str = "SIM"


@dataclass
class Fill:
    order_id: int
    quantity: float
    price: float
    timestamp_ns: int
    fee: float
    is_maker: bool


@dataclass
class SimulatorConfig:
    latency_us: int = 50
    fee_bps: float = 1.0
    impact_coef: float = 1e-4
    tick_size: float = 0.01
    lot_size: float = 1.0


@dataclass
class ExchangeSimulator:
    """
    Event-driven matching with latency, queue position, partial fills, fees, impact.

    Flow:
        strategy decision → +latency → exchange → match → fill/cancel → book update
    """

    book: LimitOrderBook
    config: SimulatorConfig = field(default_factory=SimulatorConfig)
    orders: dict[int, SimOrder] = field(default_factory=dict)
    fills: list[Fill] = field(default_factory=list)
    _next_id: int = 1
    clock_ns: int = 0
    on_fill: Callable[[Fill], None] | None = None

    def submit(
        self,
        side: Side,
        quantity: float,
        order_type: OrderType = OrderType.LIMIT,
        limit_price: float | None = None,
        decision_ts_ns: int | None = None,
        venue: str = "SIM",
    ) -> SimOrder:
        decision = decision_ts_ns if decision_ts_ns is not None else self.clock_ns
        latency_ns = int(self.config.latency_us * 1_000)
        submit = decision + latency_ns
        if order_type == OrderType.LIMIT and limit_price is None:
            mid = self.book.mid() or 100.0
            limit_price = mid - self.config.tick_size if side == Side.BUY else mid + self.config.tick_size

        oid = self._next_id
        self._next_id += 1
        order = SimOrder(
            order_id=oid,
            side=side,
            quantity=quantity,
            order_type=order_type,
            limit_price=limit_price,
            decision_ts_ns=decision,
            submit_ts_ns=submit,
            status=OrderStatus.SUBMITTED,
            venue=venue,
        )
        # Queue position: size ahead at that price
        order.queue_position = self._queue_ahead(side, limit_price)
        self.orders[oid] = order
        self._match(order)
        return order

    def _queue_ahead(self, side: Side, price: float | None) -> float:
        if price is None:
            return 0.0
        levels = self.book.bids if side == Side.BUY else self.book.asks
        for lvl in levels:
            if abs(lvl.price - price) < 1e-12:
                return lvl.size
        return 0.0

    def _match(self, order: SimOrder) -> None:
        order.exchange_ts_ns = order.submit_ts_ns
        self.clock_ns = max(self.clock_ns, order.submit_ts_ns)
        remaining = order.quantity - order.filled

        if order.order_type == OrderType.MARKET:
            self._take_liquidity(order, remaining, aggressive=True)
            return

        # Limit: cross if marketable, else rest (simplified: rest as queue only)
        assert order.limit_price is not None
        marketable = (
            (order.side == Side.BUY and self.book.best_ask() is not None and order.limit_price >= self.book.best_ask())
            or (
                order.side == Side.SELL
                and self.book.best_bid() is not None
                and order.limit_price <= self.book.best_bid()
            )
        )
        if marketable:
            self._take_liquidity(order, remaining, aggressive=True)
        else:
            # Resting: may get filled as queue depletes — probabilistic for demo
            self._resting_fill_chance(order)

    def _take_liquidity(self, order: SimOrder, remaining: float, aggressive: bool) -> None:
        levels = self.book.asks if order.side == Side.BUY else self.book.bids
        filled_qty = 0.0
        notional = 0.0
        while remaining > 0 and levels:
            lvl = levels[0]
            take = min(remaining, lvl.size)
            px = lvl.price
            # Temporary impact
            impact = self.config.impact_coef * take
            px = px + impact if order.side == Side.BUY else px - impact
            fee = (self.config.fee_bps / 1e4) * take * px
            fill = Fill(
                order_id=order.order_id,
                quantity=take,
                price=px,
                timestamp_ns=order.exchange_ts_ns or self.clock_ns,
                fee=fee,
                is_maker=not aggressive,
            )
            self.fills.append(fill)
            if self.on_fill:
                self.on_fill(fill)
            filled_qty += take
            notional += take * px
            order.fees += fee
            order.impact += impact * take
            remaining -= take
            lvl.size -= take
            if lvl.size <= 1e-12:
                levels.pop(0)

        if filled_qty > 0:
            prev = order.filled
            order.filled += filled_qty
            order.avg_price = (order.avg_price * prev + notional) / order.filled
            order.status = OrderStatus.FILLED if remaining <= 1e-12 else OrderStatus.PARTIAL
            self.book.last_trade_price = order.avg_price

    def _resting_fill_chance(self, order: SimOrder, fill_frac: float = 0.3) -> None:
        """Simplified: if we're near top of queue, get a partial fill."""
        if order.queue_position > order.quantity * 2:
            return
        qty = min(order.quantity - order.filled, order.quantity * fill_frac)
        if qty <= 0:
            return
        px = order.limit_price or (self.book.mid() or 100.0)
        fee = (self.config.fee_bps / 1e4) * qty * px * 0.5  # maker rebate-ish
        fill = Fill(
            order_id=order.order_id,
            quantity=qty,
            price=px,
            timestamp_ns=order.submit_ts_ns,
            fee=fee,
            is_maker=True,
        )
        self.fills.append(fill)
        if self.on_fill:
            self.on_fill(fill)
        prev = order.filled
        order.filled += qty
        order.avg_price = (order.avg_price * prev + qty * px) / order.filled
        order.fees += fee
        order.status = OrderStatus.PARTIAL if order.filled < order.quantity else OrderStatus.FILLED

    def cancel(self, order_id: int) -> SimOrder:
        order = self.orders[order_id]
        if order.status in (OrderStatus.FILLED, OrderStatus.CANCELLED):
            return order
        order.status = OrderStatus.CANCELLED
        return order

    def implementation_shortfall(self, order: SimOrder, decision_price: float) -> float:
        """IS = Σ q_i P_i − Q P_decision (signed for buys)."""
        if order.filled <= 0:
            return 0.0
        signed = 1 if order.side == Side.BUY else -1
        return signed * (order.avg_price - decision_price) * order.filled

    @classmethod
    def from_mid(cls, mid: float = 100.0, depth: int = 10, **kwargs: object) -> ExchangeSimulator:
        from atlas.market.lob import synthetic_book

        book = synthetic_book(mid=mid, depth=depth)
        fields = SimulatorConfig.__dataclass_fields__
        config = SimulatorConfig(**{k: v for k, v in kwargs.items() if k in fields})  # type: ignore[arg-type]
        return cls(book=book, config=config)
