"""Corporate actions and point-in-time universe management."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime
from enum import Enum

import pandas as pd


class CorpActionType(str, Enum):
    SPLIT = "SPLIT"
    DIVIDEND = "DIVIDEND"
    SPINOFF = "SPINOFF"
    MERGER = "MERGER"
    SYMBOL_CHANGE = "SYMBOL_CHANGE"
    DELIST = "DELIST"
    LIST = "LIST"


@dataclass
class CorporateAction:
    symbol: str
    action_type: CorpActionType
    effective_date: date
    availability_time: datetime  # when the market knew — leakage guard
    ratio: float = 1.0  # split factor or cash dividend
    new_symbol: str | None = None
    meta: dict = field(default_factory=dict)


@dataclass
class UniverseMembership:
    symbol: str
    start: date
    end: date | None  # None = still active
    reason: str = "index"


@dataclass
class PointInTimeUniverse:
    """
    Enforce t_feature ≤ t_decision via availability_time.
    Delisted names drop out; splits adjust prices/volumes.
    """

    memberships: list[UniverseMembership] = field(default_factory=list)
    actions: list[CorporateAction] = field(default_factory=list)

    def active_symbols(self, as_of: date) -> list[str]:
        out = []
        for m in self.memberships:
            if m.start <= as_of and (m.end is None or as_of <= m.end):
                out.append(m.symbol)
        return sorted(set(out))

    def actions_available(self, as_of: datetime) -> list[CorporateAction]:
        return [a for a in self.actions if a.availability_time <= as_of]

    def adjust_price(self, symbol: str, price: float, as_of: date) -> float:
        """Apply split adjustments effective on/before as_of (backward adj)."""
        px = price
        for a in sorted(self.actions, key=lambda x: x.effective_date, reverse=True):
            if a.symbol != symbol or a.action_type != CorpActionType.SPLIT:
                continue
            if a.effective_date <= as_of:
                px *= a.ratio
        return px

    def adjust_series(self, symbol: str, df: pd.DataFrame, price_col: str = "price") -> pd.DataFrame:
        out = df.copy()
        for a in self.actions:
            if a.symbol != symbol or a.action_type != CorpActionType.SPLIT:
                continue
            # Prices before effective date get multiplied by ratio (backward)
            mask = out["date"] < a.effective_date if "date" in out.columns else slice(None)
            if "date" in out.columns:
                out.loc[out["date"] < a.effective_date, price_col] *= a.ratio
        return out

    @classmethod
    def demo_sp500_slice(cls) -> PointInTimeUniverse:
        syms = ["AAPL", "MSFT", "GOOGL", "AMZN", "META", "NVDA", "JPM", "XOM"]
        memberships = [
            UniverseMembership(s, date(2018, 1, 1), None) for s in syms
        ]
        # Example: AAPL 4-for-1 split Aug 2020 — available night before
        actions = [
            CorporateAction(
                "AAPL",
                CorpActionType.SPLIT,
                date(2020, 8, 31),
                datetime(2020, 8, 28, 16, 5),
                ratio=0.25,  # backward adjust: pre-split prices * 0.25
            ),
            CorporateAction(
                "FB",
                CorpActionType.SYMBOL_CHANGE,
                date(2022, 6, 9),
                datetime(2022, 6, 8, 16, 0),
                new_symbol="META",
            ),
        ]
        return cls(memberships=memberships, actions=actions)
