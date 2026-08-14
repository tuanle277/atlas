"""Unified strategy interface across BACKTEST / REPLAY / PAPER / LIVE."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from atlas.alpha.fusion import AlphaFusionEngine
from atlas.core.types import Environment, Horizon, Side
from atlas.execution.almgren_chriss import AlmgrenChrissExecutor, AlmgrenChrissParams
from atlas.execution.router import SmartOrderRouter
from atlas.market.state import MarketState, MarketStateEngine
from atlas.portfolio.optimizer import PortfolioOptimizer
from atlas.risk.gateway import RiskAction, RiskGateway, RiskSnapshot
from atlas.simulator.exchange import ExchangeSimulator, OrderType


class Strategy(Protocol):
    def on_state(self, state: MarketState) -> None: ...


@dataclass
class AtlasPipeline:
    """
    State estimation → Alpha → Portfolio → Execution → Risk → Exchange.

    Same code path for every Environment.
    """

    environment: Environment = Environment.BACKTEST
    state_engine: MarketStateEngine = field(default_factory=MarketStateEngine)
    alpha: AlphaFusionEngine = field(default_factory=AlphaFusionEngine)
    optimizer: PortfolioOptimizer = field(
        default_factory=lambda: PortfolioOptimizer(
            risk_aversion=1.0,
            robust_radius=0.25,
            cvar_weight=0.0,
            cost_aversion=0.1,
        )
    )
    router: SmartOrderRouter = field(default_factory=SmartOrderRouter)
    risk: RiskGateway = field(default_factory=RiskGateway)
    simulator: ExchangeSimulator | None = None
    horizon: Horizon = "1min"
    symbols: list[str] = field(default_factory=lambda: ["ASSET"])
    weights: dict[str, float] = field(default_factory=dict)
    equity: float = 1_000_000.0
    peak_equity: float = 1_000_000.0
    daily_pnl: float = 0.0
    positions: dict[str, float] = field(default_factory=dict)
    pnl_history: list[float] = field(default_factory=list)
    decision_log: list[dict] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.simulator is None:
            self.simulator = ExchangeSimulator.from_mid(100.0)
        for s in self.symbols:
            self.positions.setdefault(s, 0.0)
            self.weights.setdefault(s, 0.0)

    def on_book(self, book, ofi: float | None = None, symbol: str = "ASSET") -> dict:
        state = self.state_engine.update(book, ofi)
        forecast = self.alpha.fuse(state, symbol)
        dist = forecast.primary(self.horizon) if self.horizon in forecast.distributions else next(
            iter(forecast.distributions.values())
        )

        # Single-asset → disable market-neutrality (would force w=0)
        self.optimizer.constraints.market_neutral = False
        mu = np.array([dist.mu])
        sig = np.array([dist.sigma])
        w_prev = np.array([self.weights.get(symbol, 0.0)])
        # Scale alpha so optimizer can act on microstructure signals
        mu_scaled = mu * 50.0
        result = self.optimizer.optimize(mu_scaled, sig, w_prev)
        target_w = float(np.clip(result.weights[0], -self.optimizer.constraints.max_position, self.optimizer.constraints.max_position))
        # Confidence-based sizing overlay when optimizer is inert
        if abs(target_w) < 1e-6 and dist.should_trade(cost=1e-5, k=0.25):
            target_w = float(np.clip(0.02 * np.sign(dist.mu) * min(abs(dist.confidence_ratio), 3.0), -0.05, 0.05))
        delta_w = target_w - self.weights.get(symbol, 0.0)

        decision = {
            "mid": state.mid,
            "mu": dist.mu,
            "sigma": dist.sigma,
            "confidence": dist.confidence_ratio,
            "regime": state.regime.value,
            "target_weight": target_w,
            "delta_weight": delta_w,
            "abstain": not dist.should_trade(cost=1e-4, k=0.5),
            "risk": None,
            "order": None,
            "venue": None,
        }

        if decision["abstain"] or abs(delta_w) < 1e-6:
            self.decision_log.append(decision)
            return decision

        notional = abs(delta_w) * self.equity
        qty = notional / max(state.mid, 1e-8)
        side = Side.BUY if delta_w > 0 else Side.SELL
        venue = self.router.route(qty, state.spread, state.volatility, forecast.adverse_prob)
        decision["venue"] = venue.venue

        # Execution schedule (informational for child orders)
        ac = AlmgrenChrissExecutor(
            AlmgrenChrissParams(
                X=qty,
                sigma=max(state.volatility, 1e-4),
                risk_aversion=1e-5,
                eta=1e-3,
                T=1.0,
                n_steps=10,
            )
        )
        child = ac.slice_orders(side_sign=int(side))
        first_qty = abs(child[0][1]) if child else qty

        snap = RiskSnapshot(
            positions=self.positions,
            equity=self.equity,
            peak_equity=self.peak_equity,
            daily_pnl=self.daily_pnl,
            last_data_ts_ns=state.timestamp_ns,
            clock_ns=state.timestamp_ns,
            model_confidence=float(np.max(state.regime_probs)),
        )
        risk_decision = self.risk.check_order(
            symbol, int(side), first_qty, state.mid, state.mid, snap
        )
        decision["risk"] = risk_decision.action.value
        if risk_decision.action != RiskAction.APPROVE:
            self.decision_log.append(decision)
            return decision

        if self.environment in (Environment.BACKTEST, Environment.REPLAY, Environment.PAPER):
            assert self.simulator is not None
            self.simulator.book = book.copy()
            order = self.simulator.submit(
                side=side,
                quantity=first_qty,
                order_type=OrderType.LIMIT,
                limit_price=state.microprice,
                decision_ts_ns=state.timestamp_ns,
                venue=venue.venue,
            )
            decision["order"] = {
                "id": order.order_id,
                "filled": order.filled,
                "avg_price": order.avg_price,
                "status": order.status.value,
                "fees": order.fees,
                "is": self.simulator.implementation_shortfall(order, state.mid),
            }
            # Mark-to-market update (simplified)
            signed = int(side) * order.filled
            self.positions[symbol] = self.positions.get(symbol, 0.0) + signed
            self.weights[symbol] = target_w
            pnl = -int(side) * order.filled * (order.avg_price - state.mid) - order.fees
            self.daily_pnl += pnl
            self.equity += pnl
            self.peak_equity = max(self.peak_equity, self.equity)
            self.pnl_history.append(pnl)

        self.decision_log.append(decision)
        return decision
