"""Full P&L attribution by strategy, symbol, venue, regime, hour."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any


@dataclass
class AttributionRecord:
    pnl: float
    symbol: str
    strategy: str = "ensemble"
    venue: str = ""
    regime: str = ""
    hour: int = 0
    model: str = ""
    exec_algo: str = ""
    holding_sec: float = 0.0
    alpha: float = 0.0
    factor: float = 0.0
    timing: float = 0.0
    spread: float = 0.0
    impact: float = 0.0
    fees: float = 0.0


@dataclass
class AttributionEngine:
    """
    PnL = α + factor + timing − spread − impact − fees − borrow − funding
    Slice by strategy / symbol / sector / venue / model / regime / ToD / algo.
    """

    records: list[AttributionRecord] = field(default_factory=list)

    def add(self, rec: AttributionRecord) -> None:
        self.records.append(rec)

    def _sum(self, key: str) -> dict[str, float]:
        out: dict[str, float] = defaultdict(float)
        for r in self.records:
            out[str(getattr(r, key))] += r.pnl
        return dict(out)

    def by_symbol(self) -> dict[str, float]:
        return self._sum("symbol")

    def by_strategy(self) -> dict[str, float]:
        return self._sum("strategy")

    def by_venue(self) -> dict[str, float]:
        return self._sum("venue")

    def by_regime(self) -> dict[str, float]:
        return self._sum("regime")

    def by_hour(self) -> dict[int, float]:
        out: dict[int, float] = defaultdict(float)
        for r in self.records:
            out[r.hour] += r.pnl
        return dict(out)

    def by_algo(self) -> dict[str, float]:
        return self._sum("exec_algo")

    def components(self) -> dict[str, float]:
        keys = ("alpha", "factor", "timing", "spread", "impact", "fees")
        return {k: float(sum(getattr(r, k) for r in self.records)) for k in keys}

    def total(self) -> float:
        return float(sum(r.pnl for r in self.records))

    def report(self) -> dict[str, Any]:
        return {
            "total": self.total(),
            "components": self.components(),
            "by_symbol": self.by_symbol(),
            "by_strategy": self.by_strategy(),
            "by_venue": self.by_venue(),
            "by_regime": self.by_regime(),
            "by_hour": self.by_hour(),
            "by_algo": self.by_algo(),
        }
