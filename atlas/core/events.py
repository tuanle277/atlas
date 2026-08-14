"""Canonical ATLAS event model — shared by every subsystem.

Critical timestamp separation:
    t_exchange ≠ t_receive ≠ t_decision ≠ t_send
"""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field

from atlas.core.types import OrderType, Side


class MarketEventType(str, Enum):
    ADD = "ADD"
    MODIFY = "MODIFY"
    CANCEL = "CANCEL"
    TRADE = "TRADE"
    QUOTE = "QUOTE"
    HALT = "HALT"
    RESUME = "RESUME"
    AUCTION = "AUCTION"
    REFERENCE = "REFERENCE"
    CORPORATE_ACTION = "CORPORATE_ACTION"
    SNAPSHOT = "SNAPSHOT"


class LiquidityFlag(str, Enum):
    MAKER = "maker"
    TAKER = "taker"
    UNKNOWN = "unknown"


class TimeInForce(str, Enum):
    DAY = "DAY"
    IOC = "IOC"
    FOK = "FOK"
    GTC = "GTC"


class MarketEvent(BaseModel):
    """Normalized exchange / feed event."""

    ts_exchange: int  # ns
    ts_receive: int  # ns
    venue: str
    symbol: str
    event_type: MarketEventType
    sequence_number: int = 0
    price: float | None = None
    quantity: float | None = None
    side: Side | None = None
    order_id: int | None = None
    meta: dict[str, Any] = Field(default_factory=dict)

    model_config = {"extra": "forbid"}


class OrderEvent(BaseModel):
    """Internal order intent / wire event."""

    ts_decision: int
    ts_send: int
    strategy_id: str
    parent_order_id: str
    child_order_id: str
    symbol: str
    venue: str
    side: Side
    price: float | None
    quantity: float
    order_type: OrderType
    tif: TimeInForce = TimeInForce.DAY
    meta: dict[str, Any] = Field(default_factory=dict)


class FillEvent(BaseModel):
    """Execution report fill."""

    ts_exchange: int
    ts_receive: int
    order_id: str
    symbol: str
    venue: str
    price: float
    quantity: float
    fee: float = 0.0
    liquidity_flag: LiquidityFlag = LiquidityFlag.UNKNOWN
    side: Side | None = None


class SimEventKind(str, Enum):
    MARKET = "market"
    STRATEGY = "strategy"
    ORDER = "order"
    FILL = "fill"
    TIMER = "timer"
    RISK = "risk"


class TimedEvent(BaseModel):
    """Priority-queue payload for the event-driven simulator."""

    ts: int  # simulation clock ns
    kind: SimEventKind
    payload: dict[str, Any] = Field(default_factory=dict)
    sequence: int = 0  # tie-breaker

    model_config = {"extra": "forbid"}
