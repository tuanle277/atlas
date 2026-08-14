"""Broker adapters — paper and FIX placeholders. Strategy never sees FIX tags."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from atlas.core.events import FillEvent, OrderEvent
from atlas.oms.orders import OMS


class Broker(ABC):
    @abstractmethod
    def submit(self, order: OrderEvent) -> None: ...

    @abstractmethod
    def cancel(self, order_id: str) -> None: ...

    @abstractmethod
    def poll_fills(self) -> list[FillEvent]: ...


@dataclass
class PaperBroker(Broker):
    """Routes orders into the event-driven simulator / OMS."""

    oms: OMS
    pending_fills: list[FillEvent] = field(default_factory=list)
    submitted: list[OrderEvent] = field(default_factory=list)

    def submit(self, order: OrderEvent) -> None:
        self.submitted.append(order)

    def cancel(self, order_id: str) -> None:
        if order_id in self.oms.orders:
            self.oms.cancel(order_id)

    def poll_fills(self) -> list[FillEvent]:
        out = list(self.pending_fills)
        self.pending_fills.clear()
        return out


@dataclass
class FixGateway:
    """
    Translates internal NewOrder/Cancel/ExecutionReport ↔ FIX.
    Tag encoding intentionally omitted — adapter boundary only.
    """

    session_id: str = "ATLAS"

    def encode_new_order(self, order: OrderEvent) -> dict:
        return {
            "MsgType": "D",
            "ClOrdID": order.child_order_id,
            "Symbol": order.symbol,
            "Side": "1" if int(order.side) > 0 else "2",
            "OrderQty": order.quantity,
            "Price": order.price,
            "OrdType": "2" if order.price is not None else "1",
            "TimeInForce": order.tif.value,
            "TransactTime": order.ts_send,
        }

    def decode_execution_report(self, msg: dict) -> FillEvent | None:
        if msg.get("ExecType") not in ("F", "1", "2"):  # trade / partial / fill
            return None
        from atlas.core.events import LiquidityFlag
        from atlas.core.types import Side

        return FillEvent(
            ts_exchange=int(msg.get("TransactTime", 0)),
            ts_receive=int(msg.get("TransactTime", 0)),
            order_id=str(msg["ClOrdID"]),
            symbol=str(msg["Symbol"]),
            venue=str(msg.get("LastMkt", "FIX")),
            price=float(msg["LastPx"]),
            quantity=float(msg["LastQty"]),
            fee=float(msg.get("Commission", 0.0)),
            liquidity_flag=LiquidityFlag.UNKNOWN,
            side=Side.BUY if msg.get("Side") == "1" else Side.SELL,
        )
