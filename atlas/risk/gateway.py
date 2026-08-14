"""Independent risk gateway — hard infrastructure controls."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

import numpy as np


class RiskAction(str, Enum):
    APPROVE = "approve"
    REJECT = "reject"
    KILL = "kill"


@dataclass
class RiskLimits:
    max_gross: float = 2.0
    max_net: float = 0.5
    max_single_name: float = 0.1
    max_order_size: float = 0.05
    max_order_rate_per_sec: float = 50.0
    max_daily_loss: float = 0.02
    max_drawdown: float = 0.1
    max_price_deviation: float = 0.05
    max_stale_data_ms: float = 500.0
    min_model_confidence: float = 0.0


@dataclass
class RiskSnapshot:
    positions: dict[str, float]
    equity: float
    peak_equity: float
    daily_pnl: float
    last_data_ts_ns: int
    clock_ns: int
    orders_last_sec: int = 0
    model_confidence: float = 1.0


@dataclass
class RiskDecision:
    action: RiskAction
    reason: str
    checks: dict[str, bool] = field(default_factory=dict)


@dataclass
class RiskGateway:
    """
    Strategy → ORDER REQUEST → Risk Gateway → Approve / Reject / Kill.

    Limits are hard controls, not model outputs.
    """

    limits: RiskLimits = field(default_factory=RiskLimits)
    killed: bool = False
    kill_reason: str | None = None

    def check_order(
        self,
        symbol: str,
        side_sign: int,
        size: float,
        price: float,
        mid: float,
        snapshot: RiskSnapshot,
    ) -> RiskDecision:
        if self.killed:
            return RiskDecision(RiskAction.KILL, self.kill_reason or "kill switch active")

        checks: dict[str, bool] = {}
        positions = dict(snapshot.positions)
        delta = side_sign * abs(size)
        projected = positions.get(symbol, 0.0) + delta

        checks["order_size"] = abs(size) <= self.limits.max_order_size * snapshot.equity / max(mid, 1e-8)
        checks["single_name"] = abs(projected) * mid <= self.limits.max_single_name * snapshot.equity
        gross = sum(abs(p) for p in positions.values()) * mid + abs(size) * mid
        net = (sum(positions.values()) + delta) * mid
        checks["gross"] = gross <= self.limits.max_gross * snapshot.equity
        checks["net"] = abs(net) <= self.limits.max_net * snapshot.equity
        checks["order_rate"] = snapshot.orders_last_sec < self.limits.max_order_rate_per_sec
        checks["daily_loss"] = snapshot.daily_pnl >= -self.limits.max_daily_loss * snapshot.equity
        dd = (snapshot.peak_equity - snapshot.equity) / max(snapshot.peak_equity, 1e-8)
        checks["drawdown"] = dd <= self.limits.max_drawdown
        checks["price_dev"] = abs(price - mid) / max(mid, 1e-8) <= self.limits.max_price_deviation
        stale_ms = (snapshot.clock_ns - snapshot.last_data_ts_ns) / 1e6
        checks["stale_data"] = stale_ms <= self.limits.max_stale_data_ms
        checks["confidence"] = snapshot.model_confidence >= self.limits.min_model_confidence

        # Kill switches
        if not checks["drawdown"]:
            self.killed = True
            self.kill_reason = "max drawdown breached"
            return RiskDecision(RiskAction.KILL, self.kill_reason, checks)
        if not checks["daily_loss"]:
            self.killed = True
            self.kill_reason = "daily loss limit"
            return RiskDecision(RiskAction.KILL, self.kill_reason, checks)
        if not checks["stale_data"]:
            self.killed = True
            self.kill_reason = "stale market data"
            return RiskDecision(RiskAction.KILL, self.kill_reason, checks)

        failed = [k for k, ok in checks.items() if not ok]
        if failed:
            return RiskDecision(RiskAction.REJECT, f"failed: {', '.join(failed)}", checks)
        return RiskDecision(RiskAction.APPROVE, "ok", checks)

    def reset_kill(self) -> None:
        self.killed = False
        self.kill_reason = None
