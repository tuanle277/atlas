"""FIX session manager — full message lifecycle without tag soup in strategies."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Callable
from uuid import uuid4

from atlas.brokers.base import FixGateway
from atlas.core.events import FillEvent, OrderEvent


class FixSessionState(str, Enum):
    DISCONNECTED = "DISCONNECTED"
    LOGON_SENT = "LOGON_SENT"
    ACTIVE = "ACTIVE"
    LOGOUT_SENT = "LOGOUT_SENT"


@dataclass
class FixSession:
    """
    Paper FIX session: Logon → Heartbeat → NewOrderSingle → ExecutionReport.
    Live mode swaps transport; strategy still only sees OrderEvent/FillEvent.
    """

    sender_comp_id: str = "ATLAS"
    target_comp_id: str = "BROKER"
    heart_bt_int: int = 30
    state: FixSessionState = FixSessionState.DISCONNECTED
    seq_out: int = 1
    seq_in: int = 1
    gateway: FixGateway = field(default_factory=FixGateway)
    outbound: list[dict] = field(default_factory=list)
    inbound: list[dict] = field(default_factory=list)
    on_fill: Callable[[FillEvent], None] | None = None

    def logon(self) -> dict:
        msg = {
            "MsgType": "A",
            "SenderCompID": self.sender_comp_id,
            "TargetCompID": self.target_comp_id,
            "MsgSeqNum": self.seq_out,
            "HeartBtInt": self.heart_bt_int,
            "EncryptMethod": 0,
        }
        self.seq_out += 1
        self.state = FixSessionState.LOGON_SENT
        self.outbound.append(msg)
        # Auto-ack for paper
        self._accept_logon()
        return msg

    def _accept_logon(self) -> None:
        self.state = FixSessionState.ACTIVE
        self.inbound.append({"MsgType": "A", "MsgSeqNum": self.seq_in})
        self.seq_in += 1

    def heartbeat(self) -> dict:
        msg = {"MsgType": "0", "MsgSeqNum": self.seq_out}
        self.seq_out += 1
        self.outbound.append(msg)
        return msg

    def send_order(self, order: OrderEvent) -> dict:
        if self.state != FixSessionState.ACTIVE:
            raise RuntimeError("FIX session not active")
        msg = self.gateway.encode_new_order(order)
        msg["MsgSeqNum"] = self.seq_out
        msg["SenderCompID"] = self.sender_comp_id
        msg["TargetCompID"] = self.target_comp_id
        self.seq_out += 1
        self.outbound.append(msg)
        # Paper fill simulation hook — full fill at limit/market
        er = {
            "MsgType": "8",
            "ExecType": "2",
            "ClOrdID": order.child_order_id,
            "Symbol": order.symbol,
            "Side": "1" if int(order.side) > 0 else "2",
            "LastPx": order.price or 0.0,
            "LastQty": order.quantity,
            "TransactTime": order.ts_send,
            "Commission": 0.0,
            "LastMkt": order.venue,
        }
        self.inbound.append(er)
        self.seq_in += 1
        fill = self.gateway.decode_execution_report(er)
        if fill and self.on_fill:
            self.on_fill(fill)
        return msg

    def logout(self) -> dict:
        msg = {"MsgType": "5", "MsgSeqNum": self.seq_out}
        self.seq_out += 1
        self.state = FixSessionState.LOGOUT_SENT
        self.outbound.append(msg)
        self.state = FixSessionState.DISCONNECTED
        return msg
