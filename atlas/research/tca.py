"""Transaction-cost analysis — implementation shortfall decomposition."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class TCABreakdown:
    """
    IS ≈ spread + impact + delay + opportunity + fees
    """

    decision_price: float
    arrival_price: float
    end_price: float
    filled_qty: float
    avg_fill_price: float
    side_sign: int
    spread_cost: float = 0.0
    impact: float = 0.0
    delay: float = 0.0
    opportunity: float = 0.0
    fees: float = 0.0

    @property
    def implementation_shortfall(self) -> float:
        if self.filled_qty <= 0:
            return 0.0
        return self.side_sign * (self.avg_fill_price - self.decision_price)

    @property
    def is_bps(self) -> float:
        return 1e4 * self.implementation_shortfall / max(self.decision_price, 1e-8)

    @property
    def total_decomposed(self) -> float:
        return self.spread_cost + self.impact + self.delay + self.opportunity + self.fees

    def as_dict(self) -> dict[str, float]:
        return {
            "is": self.implementation_shortfall,
            "is_bps": self.is_bps,
            "spread": self.spread_cost,
            "impact": self.impact,
            "delay": self.delay,
            "opportunity": self.opportunity,
            "fees": self.fees,
            "sum_parts": self.total_decomposed,
        }


@dataclass
class TCAEngine:
    """Decompose execution quality for every parent order."""

    records: list[TCABreakdown] = field(default_factory=list)

    def analyze(
        self,
        decision_price: float,
        arrival_price: float,
        end_price: float,
        avg_fill_price: float,
        filled_qty: float,
        unfilled_qty: float,
        side_sign: int,
        half_spread: float,
        fees: float,
    ) -> TCABreakdown:
        # All costs in price units (signed so positive = bad for us)
        spread = half_spread
        delay = side_sign * (arrival_price - decision_price)
        impact = side_sign * (avg_fill_price - arrival_price) if filled_qty > 0 else 0.0
        # Opportunity: adverse move on unfilled
        opportunity = side_sign * (end_price - decision_price) * (
            unfilled_qty / max(filled_qty + unfilled_qty, 1e-8)
        )
        fee_px = fees / max(filled_qty, 1e-8) if filled_qty > 0 else 0.0
        br = TCABreakdown(
            decision_price=decision_price,
            arrival_price=arrival_price,
            end_price=end_price,
            filled_qty=filled_qty,
            avg_fill_price=avg_fill_price,
            side_sign=side_sign,
            spread_cost=spread,
            impact=impact,
            delay=delay,
            opportunity=opportunity,
            fees=fee_px,
        )
        self.records.append(br)
        return br

    def summary(self) -> dict[str, float]:
        if not self.records:
            return {}
        mapping = {
            "is_bps": lambda r: r.is_bps,
            "spread": lambda r: r.spread_cost,
            "impact": lambda r: r.impact,
            "delay": lambda r: r.delay,
            "opportunity": lambda r: r.opportunity,
            "fees": lambda r: r.fees,
        }
        return {k: float(np_mean([fn(r) for r in self.records])) for k, fn in mapping.items()}


def np_mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0
