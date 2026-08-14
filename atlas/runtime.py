"""ATLAS heartbeat — the platform runtime loop.

Data → State → Alpha → Risk Model → Portfolio → Execution → Risk Gate → OMS → Exchange
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from atlas.alpha.fusion import AlphaFusionEngine
from atlas.brokers.base import PaperBroker
from atlas.core.events import MarketEvent, MarketEventType
from atlas.core.types import Environment, OrderType, Side
from atlas.execution.planner import ExecutionPlanner, ParentOrder
from atlas.features.engine import MicrostructureFeatureEngine
from atlas.market.lob import LimitOrderBook, OrderFlowTracker, synthetic_book
from atlas.market.state import MarketStateEngine
from atlas.monitoring.metrics import AtlasMonitor
from atlas.oms.orders import OMS
from atlas.portfolio.optimizer import PortfolioConstraints, PortfolioOptimizer
from atlas.portfolio.targets import DesiredPositionEngine, TargetPosition
from atlas.research.validation import PnLAttribution, compute_metrics
from atlas.risk.gateway import RiskAction, RiskGateway, RiskSnapshot
from atlas.risk.model import RiskModel
from atlas.simulator.engine import EventDrivenSimulator, LatencyModel


@dataclass
class HeartbeatConfig:
    environment: Environment = Environment.BACKTEST
    equity: float = 1_000_000.0
    horizon: str = "1min"
    symbols: list[str] = field(default_factory=lambda: ["AAPL"])
    tc: float = 1e-4
    risk_aversion: float = 1.0
    robust_radius: float = 0.25


@dataclass
class AtlasRuntime:
    """
    while market.is_running():
        events → state → forecasts → risk → targets → parent/child orders
        → risk gateway → oms → fills → portfolio → attribution → monitor
    """

    config: HeartbeatConfig = field(default_factory=HeartbeatConfig)
    state_engine: MarketStateEngine = field(default_factory=MarketStateEngine)
    features: MicrostructureFeatureEngine = field(default_factory=MicrostructureFeatureEngine)
    alpha: AlphaFusionEngine = field(default_factory=AlphaFusionEngine)
    optimizer: PortfolioOptimizer = field(default_factory=PortfolioOptimizer)
    desired: DesiredPositionEngine = field(default_factory=DesiredPositionEngine)
    planner: ExecutionPlanner = field(default_factory=ExecutionPlanner)
    risk_gate: RiskGateway = field(default_factory=RiskGateway)
    oms: OMS = field(default_factory=OMS)
    monitor: AtlasMonitor = field(default_factory=AtlasMonitor)
    ofi_tracker: OrderFlowTracker = field(default_factory=OrderFlowTracker)
    risk_model: RiskModel | None = None
    sim: EventDrivenSimulator | None = None
    broker: PaperBroker | None = None
    books: dict[str, LimitOrderBook] = field(default_factory=dict)
    weights: dict[str, float] = field(default_factory=dict)
    attribution: PnLAttribution = field(default_factory=PnLAttribution)
    decision_log: list[dict[str, Any]] = field(default_factory=list)
    pnl_history: list[float] = field(default_factory=list)
    peak_equity: float = 0.0
    equity: float = 0.0

    def __post_init__(self) -> None:
        self.equity = self.config.equity
        self.peak_equity = self.config.equity
        self.desired.equity = self.config.equity
        self.optimizer = PortfolioOptimizer(
            risk_aversion=self.config.risk_aversion,
            robust_radius=self.config.robust_radius,
            cost_aversion=0.1,
            constraints=PortfolioConstraints(market_neutral=False, max_position=0.1, max_leverage=2.0),
        )
        for sym in self.config.symbols:
            self.books[sym] = synthetic_book(mid=100.0)
            self.weights[sym] = 0.0
            self.oms.portfolio.positions[sym] = 0.0
        book0 = self.books[self.config.symbols[0]]
        self.sim = EventDrivenSimulator(book=book0, oms=self.oms, latency=LatencyModel())
        self.broker = PaperBroker(oms=self.oms)
        self.sim.on_market = self._on_market_event

    # ------------------------------------------------------------------ heartbeat

    def step_book(self, book: LimitOrderBook, symbol: str | None = None) -> dict[str, Any]:
        """Convenience: one L2 snapshot → full heartbeat cycle."""
        symbol = symbol or self.config.symbols[0]
        self.books[symbol] = book
        ofi = self.ofi_tracker.update(book)
        state = self.state_engine.update(book, ofi)
        feats = self.features.compute(state, book, symbol)
        forecast = self.alpha.fuse(state, symbol)
        dist = (
            forecast.distributions[self.config.horizon]
            if self.config.horizon in forecast.distributions
            else next(iter(forecast.distributions.values()))
        )

        # Risk model (single-name diagonal fallback)
        mu = np.array([dist.mu * 50.0])
        sig = np.diag([max(dist.sigma, 1e-4) ** 2])
        if self.risk_model is not None and symbol in self.risk_model.symbols:
            i = self.risk_model.symbols.index(symbol)
            sig = self.risk_model.covariance[i : i + 1, i : i + 1]

        w_prev = np.array([self.weights.get(symbol, 0.0)])
        port = self.optimizer.optimize(mu, sig, w_prev)
        w_tgt = float(np.clip(port.weights[0], -0.1, 0.1))
        if abs(w_tgt) < 1e-6 and abs(dist.mu) > self.config.tc:
            w_tgt = float(np.clip(0.02 * np.sign(dist.mu), -0.05, 0.05))

        target = self.desired.build(
            symbol=symbol,
            weight_target=w_tgt,
            weight_current=self.weights.get(symbol, 0.0),
            mid=state.mid,
            forecast=forecast,
            horizon=self.config.horizon,
            tc=self.config.tc,
        )
        # Optimizer already sized — force a target when |Δw| is material
        if target is None and abs(w_tgt - self.weights.get(symbol, 0.0)) > 1e-6:
            from atlas.portfolio.targets import HORIZON_HALF_LIFE, TargetPosition

            hl = HORIZON_HALF_LIFE.get(self.config.horizon, 90.0)
            cur = self.weights.get(symbol, 0.0) * self.equity / max(state.mid, 1e-8)
            tgt = w_tgt * self.equity / max(state.mid, 1e-8)
            target = TargetPosition(
                symbol=symbol,
                current=float(cur),
                target=float(tgt),
                urgency=float(min(1.0, 1.0 / (1.0 + hl / 60.0))),
                alpha_half_life=hl,
                max_slippage_bps=5.0,
                expected_return=dist.mu,
                uncertainty=dist.sigma,
            )

        record: dict[str, Any] = {
            "symbol": symbol,
            "mid": state.mid,
            "mu": dist.mu,
            "sigma": dist.sigma,
            "regime": state.regime.value,
            "features": feats.values,
            "target": None,
            "parent": None,
            "risk": None,
            "order": None,
        }

        if target is None or abs(target.delta) < 1e-6:
            self.decision_log.append(record)
            return record

        parent = self.planner.create(
            target,
            mid=state.mid,
            spread=state.spread,
            volatility=state.volatility,
            ofi=state.ofi,
            imbalance=state.imbalance.get(1, 0.0),
        )
        record["target"] = target
        record["parent"] = parent
        if parent is None:
            self.decision_log.append(record)
            return record

        child_qty = abs(parent.schedule[0][1]) if parent.schedule else parent.quantity * 0.1
        side = Side.BUY if parent.side_sign > 0 else Side.SELL
        px = state.microprice if parent.style != "aggressive" else (
            book.best_ask() if side == Side.BUY else book.best_bid()
        )
        if parent.style == "aggressive":
            px = book.best_ask() if side == Side.BUY else book.best_bid()
        else:
            px = state.microprice

        snap = RiskSnapshot(
            positions=dict(self.oms.portfolio.positions),
            equity=self.equity,
            peak_equity=self.peak_equity,
            daily_pnl=self.attribution.net,
            last_data_ts_ns=state.timestamp_ns,
            clock_ns=state.timestamp_ns,
            model_confidence=float(np.max(state.regime_probs)),
        )
        decision = self.risk_gate.check_order(
            symbol, int(side), child_qty, px or state.mid, state.mid, snap
        )
        record["risk"] = decision.action.value
        if decision.action != RiskAction.APPROVE:
            self.decision_log.append(record)
            return record

        order = self.oms.create(
            symbol=symbol,
            side=side,
            quantity=child_qty,
            order_type=OrderType.MARKET if parent.style == "aggressive" else OrderType.LIMIT,
            price=None if parent.style == "aggressive" else px,
            venue=parent.venue,
            ts_decision=state.timestamp_ns,
        )
        self.oms.approve(order.order_id)
        order_evt = self.oms.send(order.order_id, ts_send=state.timestamp_ns + 50_000)
        assert self.broker is not None and self.sim is not None
        self.broker.submit(order_evt)
        self.sim.book = book
        self.sim.push_order(order_evt)
        self.sim.run_until(end_ns=state.timestamp_ns + 10_000_000)

        managed = self.oms.orders[order.order_id]
        record["order"] = {
            "id": managed.order_id,
            "state": managed.state.value,
            "filled": managed.filled,
            "avg_price": managed.avg_price,
            "fees": managed.fees,
            "style": parent.style,
            "urgency": parent.urgency,
            "venue": parent.venue,
        }
        if managed.filled > 0:
            pnl = -int(side) * managed.filled * (managed.avg_price - state.mid) - managed.fees
            self.attribution.alpha += max(pnl, 0)
            self.attribution.impact += managed.fees
            self.attribution.fees += managed.fees
            self.equity += pnl
            self.peak_equity = max(self.peak_equity, self.equity)
            self.pnl_history.append(pnl)
            self.weights[symbol] = w_tgt

        self.monitor.update(
            pnl=self.equity - self.config.equity,
            gross=sum(abs(p) * state.mid for p in self.oms.portfolio.positions.values()),
            net=sum(p * state.mid for p in self.oms.portfolio.positions.values()),
            drawdown=(self.peak_equity - self.equity) / max(self.peak_equity, 1e-8),
        )
        self.decision_log.append(record)
        return record

    def _on_market_event(self, event: MarketEvent) -> None:
        """Hook for event-bus driven mode."""
        return None

    def report(self) -> dict[str, Any]:
        rets = np.array(self.pnl_history) / self.config.equity if self.pnl_history else np.zeros(1)
        metrics = compute_metrics(rets, attribution=self.attribution)
        return {
            "equity": self.equity,
            "decisions": len(self.decision_log),
            "trades": sum(1 for d in self.decision_log if d.get("order")),
            "sharpe": metrics.sharpe,
            "max_drawdown": metrics.max_drawdown,
            "attribution": self.attribution.as_dict(),
            "monitor": self.monitor.snapshot,
        }
