"""Parent-order execution planner with alpha-decay urgency."""

from __future__ import annotations

from dataclasses import dataclass, field

from atlas.execution.almgren_chriss import AlmgrenChrissExecutor, AlmgrenChrissParams
from atlas.execution.fills import AdverseSelectionModel, FillModel
from atlas.execution.router import SmartOrderRouter
from atlas.portfolio.targets import TargetPosition


@dataclass
class ParentOrder:
    symbol: str
    side_sign: int
    quantity: float
    urgency: float
    max_slippage_bps: float
    alpha_half_life: float
    style: str  # passive | aggressive | mixed
    venue: str
    schedule: list[tuple[float, float]] = field(default_factory=list)  # (t, qty)
    fill_prob: float = 0.5
    adverse: float = 0.0


@dataclass
class ExecutionPlanner:
    """
    Desired inventory transition → parent order + child schedule.
    Adaptive: short half-life / high urgency → more aggressive.
    """

    router: SmartOrderRouter = field(default_factory=SmartOrderRouter)
    fill_model: FillModel = field(default_factory=FillModel)
    adverse_model: AdverseSelectionModel = field(default_factory=AdverseSelectionModel)

    def create(
        self,
        target: TargetPosition,
        mid: float,
        spread: float,
        volatility: float,
        ofi: float = 0.0,
        imbalance: float = 0.0,
        queue_ahead: float = 0.0,
    ) -> ParentOrder | None:
        qty = abs(target.delta)
        if qty < 1e-8:
            return None
        side_sign = 1 if target.delta > 0 else -1

        fill_p = self.fill_model.fill_probability(
            distance_from_mid=0.5 * spread,
            mid=mid,
            queue_ahead=queue_ahead,
            ofi=ofi,
            imbalance=imbalance,
            spread=spread,
            volatility=volatility,
            side_sign=side_sign,
        )
        adverse = self.adverse_model.expected_adverse(
            side_sign, ofi, imbalance, volatility, spread, mid
        )
        style = self.adverse_model.choose_style(
            alpha=target.expected_return,
            side_sign=side_sign,
            fill_prob=fill_p,
            adverse=adverse,
            spread=spread,
            mid=mid,
        )
        # Urgency overlay: decaying alpha → tilt aggressive
        if target.urgency > 0.7 and style == "passive":
            style = "mixed"
        if target.urgency > 0.9:
            style = "aggressive"

        venue = self.router.route(qty, spread, volatility).venue

        # Horizon shrinks with urgency
        T = max(0.05, 1.0 * (1.0 - 0.8 * target.urgency))
        ac = AlmgrenChrissExecutor(
            AlmgrenChrissParams(
                X=qty,
                sigma=max(volatility, 1e-4),
                eta=1e-3,
                risk_aversion=1e-5 * (1.0 + 5.0 * target.urgency),
                T=T,
                n_steps=max(5, int(10 * (1.0 - 0.5 * target.urgency))),
            )
        )
        schedule = ac.slice_orders(side_sign=side_sign)

        # Mixed: first 40% aggressive slice sizing marker via meta in schedule times
        return ParentOrder(
            symbol=target.symbol,
            side_sign=side_sign,
            quantity=qty,
            urgency=target.urgency,
            max_slippage_bps=target.max_slippage_bps,
            alpha_half_life=target.alpha_half_life,
            style=style,
            venue=venue,
            schedule=schedule,
            fill_prob=fill_p,
            adverse=adverse,
        )
