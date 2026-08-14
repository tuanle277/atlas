"""Shared types, enums, and configuration."""

from __future__ import annotations

from enum import Enum, IntEnum
from typing import Literal

from pydantic import BaseModel, Field


class Environment(str, Enum):
    BACKTEST = "backtest"
    REPLAY = "replay"
    PAPER = "paper"
    LIVE = "live"


class Side(IntEnum):
    BUY = 1
    SELL = -1


class OrderType(str, Enum):
    MARKET = "market"
    LIMIT = "limit"
    CANCEL = "cancel"


class EventType(str, Enum):
    ADD = "add"
    CANCEL = "cancel"
    TRADE = "trade"
    MODIFY = "modify"
    SNAPSHOT = "snapshot"


class Regime(str, Enum):
    LOW_VOL = "low_vol"
    TRENDING = "trending"
    MEAN_REVERTING = "mean_reverting"
    LIQUIDITY_SHOCK = "liquidity_shock"
    HIGH_VOL = "high_vol"
    CRISIS = "crisis"


Horizon = Literal["100ms", "1s", "10s", "1min", "5min", "1h", "1d"]

DEFAULT_HORIZONS: tuple[Horizon, ...] = ("100ms", "1s", "10s", "1min", "5min", "1h", "1d")


class AtlasConfig(BaseModel):
    """Top-level runtime configuration."""

    environment: Environment = Environment.BACKTEST
    book_depth: int = Field(default=10, ge=1, le=50)
    risk_aversion: float = Field(default=1.0, gt=0)
    max_leverage: float = Field(default=2.0, gt=0)
    max_single_name: float = Field(default=0.1, gt=0, le=1)
    max_drawdown: float = Field(default=0.1, gt=0, le=1)
    latency_us: int = Field(default=50, ge=0)
    fee_bps: float = Field(default=1.0, ge=0)
