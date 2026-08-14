"""Order Management System — order state machine and positions."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from uuid import uuid4

from atlas.core.events import FillEvent, OrderEvent, TimeInForce
from atlas.core.types import OrderType, Side


class OrderState(str, Enum):
    CREATED = "CREATED"
    RISK_APPROVED = "RISK_APPROVED"
    SENT = "SENT"
    ACKNOWLEDGED = "ACKNOWLEDGED"
    PARTIALLY_FILLED = "PARTIALLY_FILLED"
    FILLED = "FILLED"
    CANCEL_PENDING = "CANCEL_PENDING"
    CANCELLED = "CANCELLED"
    REJECTED = "REJECTED"


_ALLOWED: dict[OrderState, set[OrderState]] = {
    OrderState.CREATED: {OrderState.RISK_APPROVED, OrderState.REJECTED},
    OrderState.RISK_APPROVED: {OrderState.SENT, OrderState.REJECTED},
    OrderState.SENT: {OrderState.ACKNOWLEDGED, OrderState.REJECTED, OrderState.CANCEL_PENDING},
    OrderState.ACKNOWLEDGED: {
        OrderState.PARTIALLY_FILLED,
        OrderState.FILLED,
        OrderState.CANCEL_PENDING,
        OrderState.REJECTED,
    },
    OrderState.PARTIALLY_FILLED: {
        OrderState.PARTIALLY_FILLED,
        OrderState.FILLED,
        OrderState.CANCEL_PENDING,
    },
    OrderState.CANCEL_PENDING: {OrderState.CANCELLED, OrderState.FILLED, OrderState.PARTIALLY_FILLED},
    OrderState.FILLED: set(),
    OrderState.CANCELLED: set(),
    OrderState.REJECTED: set(),
}


@dataclass
class ManagedOrder:
    order_id: str
    parent_order_id: str
    strategy_id: str
    symbol: str
    venue: str
    side: Side
    quantity: float
    order_type: OrderType
    price: float | None
    tif: TimeInForce
    state: OrderState = OrderState.CREATED
    filled: float = 0.0
    avg_price: float = 0.0
    fees: float = 0.0
    ts_decision: int = 0
    ts_send: int = 0
    transitions: list[tuple[OrderState, OrderState]] = field(default_factory=list)

    def transition(self, new: OrderState) -> None:
        if new not in _ALLOWED[self.state] and new != self.state:
            raise ValueError(f"illegal transition {self.state} → {new}")
        self.transitions.append((self.state, new))
        self.state = new


@dataclass
class PortfolioState:
    positions: dict[str, float] = field(default_factory=dict)
    cash: float = 1_000_000.0
    realized_pnl: float = 0.0

    def apply_fill(self, fill: FillEvent, side: Side) -> None:
        signed = fill.quantity if side == Side.BUY else -fill.quantity
        prev = self.positions.get(fill.symbol, 0.0)
        self.positions[fill.symbol] = prev + signed
        self.cash -= signed * fill.price + fill.fee


@dataclass
class OMS:
    """Persist every order transition; strategy never sees FIX tags."""

    strategy_id: str = "atlas"
    orders: dict[str, ManagedOrder] = field(default_factory=dict)
    portfolio: PortfolioState = field(default_factory=PortfolioState)
    outbound: list[OrderEvent] = field(default_factory=list)

    def create(
        self,
        symbol: str,
        side: Side,
        quantity: float,
        order_type: OrderType,
        price: float | None,
        venue: str,
        ts_decision: int,
        parent_order_id: str | None = None,
        tif: TimeInForce = TimeInForce.DAY,
    ) -> ManagedOrder:
        oid = str(uuid4())
        parent = parent_order_id or oid
        order = ManagedOrder(
            order_id=oid,
            parent_order_id=parent,
            strategy_id=self.strategy_id,
            symbol=symbol,
            venue=venue,
            side=side,
            quantity=quantity,
            order_type=order_type,
            price=price,
            tif=tif,
            ts_decision=ts_decision,
        )
        self.orders[oid] = order
        return order

    def approve(self, order_id: str) -> ManagedOrder:
        o = self.orders[order_id]
        o.transition(OrderState.RISK_APPROVED)
        return o

    def reject(self, order_id: str) -> ManagedOrder:
        o = self.orders[order_id]
        o.transition(OrderState.REJECTED)
        return o

    def send(self, order_id: str, ts_send: int) -> OrderEvent:
        o = self.orders[order_id]
        o.transition(OrderState.SENT)
        o.ts_send = ts_send
        evt = OrderEvent(
            ts_decision=o.ts_decision,
            ts_send=ts_send,
            strategy_id=o.strategy_id,
            parent_order_id=o.parent_order_id,
            child_order_id=o.order_id,
            symbol=o.symbol,
            venue=o.venue,
            side=o.side,
            price=o.price,
            quantity=o.quantity - o.filled,
            order_type=o.order_type,
            tif=o.tif,
        )
        self.outbound.append(evt)
        return evt

    def acknowledge(self, order_id: str) -> ManagedOrder:
        o = self.orders[order_id]
        o.transition(OrderState.ACKNOWLEDGED)
        return o

    def apply_fill(self, fill: FillEvent) -> ManagedOrder:
        o = self.orders[fill.order_id]
        if o.state == OrderState.SENT:
            o.transition(OrderState.ACKNOWLEDGED)
        prev = o.filled
        o.filled += fill.quantity
        o.avg_price = (o.avg_price * prev + fill.price * fill.quantity) / o.filled
        o.fees += fill.fee
        if o.filled + 1e-12 >= o.quantity:
            o.transition(OrderState.FILLED)
        else:
            o.transition(OrderState.PARTIALLY_FILLED)
        self.portfolio.apply_fill(fill, o.side)
        return o

    def cancel(self, order_id: str) -> ManagedOrder:
        o = self.orders[order_id]
        o.transition(OrderState.CANCEL_PENDING)
        o.transition(OrderState.CANCELLED)
        return o
