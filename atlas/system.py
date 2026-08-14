"""
ATLAS Complete System — the full mathematical information flow.

Observe X_t → infer z_t → forecast p(r|z) → risk Σ
→ portfolio w* → Δw → execution v* → route → risk gate
→ fills → attribution → online learning
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np

from atlas.alpha.fusion import AlphaFusionEngine
from atlas.alpha.market_making import MarketMakingStrategy
from atlas.core.types import Environment, OrderType, Side
from atlas.data.lake import DataLake
from atlas.execution.adaptive import AdaptiveExecutionController, ExecState
from atlas.features.engine import MicrostructureFeatureEngine
from atlas.market.lob import LimitOrderBook, iter_synthetic_tape
from atlas.models.foundation import FoundationPredictor, MultimodalMarketModel
from atlas.models.uncertainty import ConformalCalibrator
from atlas.oms.orders import OMS
from atlas.portfolio.optimizer import PortfolioConstraints, PortfolioOptimizer
from atlas.portfolio.targets import HORIZON_HALF_LIFE, TargetPosition
from atlas.research.attribution import AttributionEngine, AttributionRecord
from atlas.research.online import OnlineCalibrator
from atlas.research.tca import TCAEngine
from atlas.risk.gateway import RiskAction, RiskGateway, RiskSnapshot
from atlas.risk.model import RiskModel
from atlas.risk.stress import StressTester
from atlas.runtime import AtlasRuntime, HeartbeatConfig


@dataclass
class CompleteConfig:
    symbols: list[str] = field(default_factory=lambda: ["AAPL", "MSFT", "GOOGL"])
    equity: float = 1_000_000.0
    horizon: str = "1min"
    environment: Environment = Environment.BACKTEST
    lake_root: str = "data/lake"
    use_foundation: bool = True
    use_conformal: bool = True
    use_mm: bool = True
    risk_aversion: float = 1.0
    robust_radius: float = 0.35
    cvar_weight: float = 0.15


@dataclass
class CompleteSystem:
    """
    The finished ATLAS causal trail as one object.

    One trade:
      market event → LOB pressure → state → regime → MoE α
      → conformal gate → risk model → portfolio → target
      → adaptive execution → venue → pre-trade risk → OMS
      → fills → TCA → attribution → online calibration
    """

    config: CompleteConfig = field(default_factory=CompleteConfig)
    runtime: AtlasRuntime = field(init=False)
    fusion: AlphaFusionEngine = field(default_factory=AlphaFusionEngine)
    conformal: ConformalCalibrator = field(default_factory=ConformalCalibrator)
    online: OnlineCalibrator = field(default_factory=OnlineCalibrator)
    attribution: AttributionEngine = field(default_factory=AttributionEngine)
    tca: TCAEngine = field(default_factory=TCAEngine)
    adaptive: AdaptiveExecutionController = field(default_factory=AdaptiveExecutionController)
    mm: MarketMakingStrategy | None = None
    foundation: FoundationPredictor | None = None
    lake: DataLake | None = None
    stress: StressTester = field(default_factory=StressTester)
    risk_model: RiskModel | None = None
    trail: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.runtime = AtlasRuntime(
            HeartbeatConfig(
                environment=self.config.environment,
                equity=self.config.equity,
                horizon=self.config.horizon,
                symbols=self.config.symbols,
                risk_aversion=self.config.risk_aversion,
                robust_radius=self.config.robust_radius,
            )
        )
        self.runtime.alpha = self.fusion
        self.runtime.optimizer = PortfolioOptimizer(
            risk_aversion=self.config.risk_aversion,
            robust_radius=self.config.robust_radius,
            cvar_weight=self.config.cvar_weight,
            cost_aversion=0.1,
            constraints=PortfolioConstraints(market_neutral=len(self.config.symbols) > 1),
        )
        self.lake = DataLake(Path(self.config.lake_root))
        if self.config.use_mm:
            self.mm = MarketMakingStrategy()
        if self.config.use_foundation:
            self.foundation = FoundationPredictor(MultimodalMarketModel())
        # Warm risk model from synthetic returns
        rng = np.random.default_rng(0)
        rets = rng.normal(0, 0.01, size=(120, len(self.config.symbols)))
        self.risk_model = RiskModel.build(self.config.symbols, rets, n_factors=min(3, len(self.config.symbols)))
        self.runtime.risk_model = self.risk_model
        self.stress.equity = self.config.equity

    def step(self, book: LimitOrderBook, symbol: str) -> dict[str, Any]:
        """Full causal step for one symbol snapshot."""
        # --- state ---
        ofi = self.runtime.ofi_tracker.update(book)
        state = self.runtime.state_engine.update(book, ofi)
        feats = self.runtime.features.compute(state, book, symbol)

        # --- foundation model (optional neural prior) ---
        foundation_out = None
        if self.foundation is not None:
            lob = np.stack([book.feature_vector()] * 8)  # short seq proxy
            evt = np.random.randn(8, 16).astype(np.float32) * 0.01
            fac = np.array(
                [
                    state.volatility,
                    state.spread / max(state.mid, 1),
                    state.ofi / 100,
                    state.imbalance.get(1, 0),
                    state.liquidity / 1e4,
                    *state.regime_probs[:3],
                ],
                dtype=np.float32,
            )
            if len(fac) < 8:
                fac = np.pad(fac, (0, 8 - len(fac)))
            foundation_out = self.foundation.predict(lob.astype(np.float32), evt, fac[:8])

        # --- MoE alpha ---
        forecast = self.fusion.fuse(state, symbol)
        dist = (
            forecast.distributions[self.config.horizon]
            if self.config.horizon in forecast.distributions
            else next(iter(forecast.distributions.values()))
        )
        mu_raw = dist.mu
        if foundation_out is not None:
            mu_raw = 0.7 * mu_raw + 0.3 * float(foundation_out["mu"][0, 3])  # blend 1min-ish head

        mu_cal = self.online.calibrate(mu_raw)
        sigma = dist.sigma

        # --- conformal abstention ---
        trade_ok = True
        if self.config.use_conformal:
            trade_ok = self.conformal.should_trade(mu_cal, cost=self.runtime.config.tc)

        # --- portfolio ---
        idx = self.config.symbols.index(symbol) if symbol in self.config.symbols else 0
        n = len(self.config.symbols)
        mu_vec = np.zeros(n)
        mu_vec[idx] = mu_cal * 50.0
        sig = self.risk_model.covariance if self.risk_model else np.diag(np.full(n, sigma**2))
        w_prev = np.array([self.runtime.weights.get(s, 0.0) for s in self.config.symbols])
        if n == 1:
            self.runtime.optimizer.constraints.market_neutral = False
        port = self.runtime.optimizer.optimize(
            mu_vec,
            sig,
            w_prev,
            scenarios=self.risk_model.scenarios if self.risk_model else None,
        )
        w_tgt = float(np.clip(port.weights[idx], -0.1, 0.1))
        if abs(w_tgt) < 1e-6 and abs(mu_cal) > self.runtime.config.tc:
            w_tgt = float(np.clip(0.02 * np.sign(mu_cal), -0.05, 0.05))

        # --- market making quotes (parallel strategy) ---
        mm_quote = self.mm.on_state(state) if self.mm else None

        trail: dict[str, Any] = {
            "symbol": symbol,
            "mid": state.mid,
            "regime": state.regime.value,
            "features": {k: feats.values[k] for k in list(feats.values)[:8]},
            "mu_raw": mu_raw,
            "mu_calibrated": mu_cal,
            "sigma": sigma,
            "epistemic": forecast.epistemic_uncertainty,
            "conformal_ok": trade_ok,
            "interval": self.conformal.interval(mu_cal),
            "experts": len(self.fusion.models),
            "target_weight": w_tgt,
            "mm": None if mm_quote is None else {"bid": mm_quote.bid, "ask": mm_quote.ask},
            "order": None,
            "tca": None,
        }

        if not trade_ok and abs(self.runtime.weights.get(symbol, 0.0)) < 1e-8:
            self.trail.append(trail)
            return trail

        # --- desired position + adaptive execution ---
        hl = HORIZON_HALF_LIFE.get(self.config.horizon, 90.0)
        cur_sh = self.runtime.weights.get(symbol, 0.0) * self.config.equity / max(state.mid, 1e-8)
        tgt_sh = w_tgt * self.config.equity / max(state.mid, 1e-8)
        target = TargetPosition(
            symbol=symbol,
            current=float(cur_sh),
            target=float(tgt_sh),
            urgency=float(min(1.0, 1.0 / (1.0 + hl / 60.0))),
            alpha_half_life=hl,
            max_slippage_bps=4.0,
            expected_return=mu_cal,
            uncertainty=sigma,
        )
        if abs(target.delta) < 1e-6:
            self.trail.append(trail)
            return trail

        exec_state = ExecState(
            spread=state.spread,
            depth=state.liquidity,
            ofi=state.ofi,
            volatility=state.volatility,
            fill_probability=forecast.fill_prob,
            alpha_decay_rate=np.log(2) / hl,
            inventory_remaining=abs(target.delta),
            elapsed_frac=0.0,
        )
        rate = self.adaptive.trade_rate(exec_state)
        style = self.adaptive.style(exec_state, rate)
        child_qty = max(rate, abs(target.delta) * 0.1)
        side = Side.BUY if target.delta > 0 else Side.SELL
        px = book.best_ask() if (style == "aggressive" and side == Side.BUY) else (
            book.best_bid() if style == "aggressive" else state.microprice
        )

        parent = self.runtime.planner.create(
            target, state.mid, state.spread, state.volatility, state.ofi, state.imbalance.get(1, 0.0)
        )
        venue = parent.venue if parent else "SIM"

        snap = RiskSnapshot(
            positions=dict(self.runtime.oms.portfolio.positions),
            equity=self.runtime.equity,
            peak_equity=self.runtime.peak_equity,
            daily_pnl=float(getattr(self.runtime, "daily_pnl", self.runtime.attribution.net)),
            last_data_ts_ns=state.timestamp_ns,
            clock_ns=state.timestamp_ns,
            model_confidence=float(np.max(state.regime_probs)),
        )
        decision = self.runtime.risk_gate.check_order(
            symbol, int(side), child_qty, px or state.mid, state.mid, snap
        )
        trail["risk"] = decision.action.value
        if decision.action != RiskAction.APPROVE:
            self.trail.append(trail)
            return trail

        # --- OMS + simulate ---
        order = self.runtime.oms.create(
            symbol=symbol,
            side=side,
            quantity=child_qty,
            order_type=OrderType.MARKET if style == "aggressive" else OrderType.LIMIT,
            price=None if style == "aggressive" else px,
            venue=venue,
            ts_decision=state.timestamp_ns,
        )
        self.runtime.oms.approve(order.order_id)
        order_evt = self.runtime.oms.send(order.order_id, ts_send=state.timestamp_ns + 50_000)
        assert self.runtime.sim is not None
        self.runtime.sim.book = book
        self.runtime.sim.push_order(order_evt)
        self.runtime.sim.run_until(end_ns=state.timestamp_ns + 10_000_000)
        managed = self.runtime.oms.orders[order.order_id]

        decision_px = state.mid
        arrival_px = state.microprice
        end_px = book.mid() or state.mid
        tca = self.tca.analyze(
            decision_price=decision_px,
            arrival_price=arrival_px,
            end_price=end_px,
            avg_fill_price=managed.avg_price or decision_px,
            filled_qty=managed.filled,
            unfilled_qty=max(0.0, child_qty - managed.filled),
            side_sign=int(side),
            half_spread=0.5 * state.spread,
            fees=managed.fees,
        )

        pnl = 0.0
        if managed.filled > 0:
            pnl = -int(side) * managed.filled * (managed.avg_price - state.mid) - managed.fees
            self.runtime.equity += pnl
            self.runtime.peak_equity = max(self.runtime.peak_equity, self.runtime.equity)
            if not hasattr(self.runtime, "daily_pnl"):
                self.runtime.daily_pnl = 0.0  # type: ignore[attr-defined]
            self.runtime.daily_pnl += pnl  # type: ignore[attr-defined]
            self.runtime.weights[symbol] = w_tgt
            self.runtime.pnl_history.append(pnl)

            # Online + conformal learn from realized mid move proxy
            realized = np.log((end_px) / decision_px) if decision_px > 0 else 0.0
            self.online.update(mu_cal, realized)
            self.conformal.update(realized, mu_cal)

            self.attribution.add(
                AttributionRecord(
                    pnl=pnl,
                    symbol=symbol,
                    strategy="ensemble",
                    venue=venue,
                    regime=state.regime.value,
                    hour=int((state.timestamp_ns // 1_000_000_000) % 86400) // 3600,
                    exec_algo=style,
                    alpha=max(pnl, 0),
                    impact=tca.impact * managed.filled,
                    spread=tca.spread_cost * managed.filled,
                    fees=managed.fees,
                )
            )

        trail["order"] = {
            "filled": managed.filled,
            "avg_price": managed.avg_price,
            "style": style,
            "urgency": target.urgency,
            "venue": venue,
            "rate": rate,
        }
        trail["tca"] = tca.as_dict()
        trail["online"] = self.online.diagnostics()
        self.trail.append(trail)
        return trail

    def run_synthetic(self, n_events: int = 200, seed: int = 7) -> dict[str, Any]:
        """Drive complete system on synthetic multi-symbol tape."""
        for i, (book, _ofi, ts) in enumerate(iter_synthetic_tape(n_events=n_events, seed=seed)):
            book.timestamp_ns = ts
            symbol = self.config.symbols[i % len(self.config.symbols)]
            # Slight mid offset per symbol
            mid = book.mid() or 100.0
            for lvl in book.bids:
                lvl.price = mid * (1 - 0.0001 * (self.config.symbols.index(symbol))) - (book.bids.index(lvl) + 1) * 0.01
            for lvl in book.asks:
                lvl.price = mid * (1 + 0.0001 * (self.config.symbols.index(symbol))) + (book.asks.index(lvl) + 1) * 0.01
            self.step(book, symbol)

        weights = np.array([self.runtime.weights.get(s, 0.0) for s in self.config.symbols])
        stress = []
        if self.risk_model is not None:
            stress = [
                {"name": r.name, "pnl_pct": r.pnl_pct, "worst": r.worst_name}
                for r in self.stress.run(weights, self.config.symbols, self.risk_model)
            ]

        return {
            "equity": self.runtime.equity,
            "steps": len(self.trail),
            "trades": sum(1 for t in self.trail if t.get("order")),
            "abstentions": sum(1 for t in self.trail if not t.get("conformal_ok")),
            "attribution": self.attribution.report(),
            "tca": self.tca.summary(),
            "online": self.online.diagnostics(),
            "stress": stress,
            "experts": len(self.fusion.models),
            "causal_sample": next((t for t in reversed(self.trail) if t.get("order")), self.trail[-1] if self.trail else {}),
        }
