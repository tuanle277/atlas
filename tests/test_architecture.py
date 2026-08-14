"""Architecture reference tests for ATLAS v0.2 layers."""

from __future__ import annotations

import numpy as np
import pytest

from atlas.core.events import MarketEvent, MarketEventType, OrderEvent, TimeInForce
from atlas.core.types import OrderType, Side
from atlas.execution.fills import AdverseSelectionModel, FillModel
from atlas.execution.planner import ExecutionPlanner
from atlas.features.engine import LabelEngine, MicrostructureFeatureEngine
from atlas.market.lob import iter_synthetic_tape, synthetic_book
from atlas.market.state import MarketStateEngine
from atlas.monitoring.metrics import DriftMonitor
from atlas.oms.orders import OMS, OrderState
from atlas.portfolio.targets import AlphaDecay, DesiredPositionEngine, TargetPosition
from atlas.risk.model import FactorRiskModel, RiskModel, ScenarioEngine
from atlas.runtime import AtlasRuntime, HeartbeatConfig
from atlas.simulator.engine import EventDrivenSimulator, LatencyModel
from atlas.alpha.fusion import AlphaFusionEngine


def test_canonical_market_event_timestamps():
    e = MarketEvent(
        ts_exchange=100,
        ts_receive=150,
        venue="XNAS",
        symbol="AAPL",
        event_type=MarketEventType.TRADE,
        price=190.0,
        quantity=100,
        side=Side.BUY,
    )
    assert e.ts_receive > e.ts_exchange


def test_alpha_decay_half_life():
    d = AlphaDecay(alpha0=0.01, half_life_sec=10.0)
    assert d.value(10.0) == pytest.approx(0.005, rel=1e-3)
    assert d.urgency() > 0


def test_factor_risk_model_psd():
    rng = np.random.default_rng(0)
    rets = rng.normal(0, 0.01, size=(100, 5))
    fm = FactorRiskModel.from_returns(rets, n_factors=2)
    cov = fm.covariance()
    eig = np.linalg.eigvalsh(cov)
    assert np.all(eig > -1e-10)


def test_scenario_stress_keys():
    rng = np.random.default_rng(0)
    rets = rng.normal(0, 0.01, size=(50, 3))
    stress = ScenarioEngine().stress(rets)
    assert "spy_down_8" in stress


def test_oms_state_machine():
    oms = OMS()
    o = oms.create("AAPL", Side.BUY, 100, OrderType.LIMIT, 190.0, "XNAS", ts_decision=1)
    oms.approve(o.order_id)
    oms.send(o.order_id, ts_send=2)
    oms.acknowledge(o.order_id)
    assert o.state == OrderState.ACKNOWLEDGED


def test_fill_and_adverse_models():
    fp = FillModel().fill_probability(0.01, 100.0, 500, 10.0, 0.2, 0.02, 0.001, 1)
    assert 0 < fp < 1
    style = AdverseSelectionModel().choose_style(0.001, 1, fp, -0.01, 0.02, 100.0)
    assert style in ("passive", "aggressive")


def test_event_driven_sim_priority_queue():
    book = synthetic_book()
    sim = EventDrivenSimulator(book=book, latency=LatencyModel(spike_prob=0.0))
    sim.push(100, __import__("atlas.core.events", fromlist=["SimEventKind"]).SimEventKind.TIMER, {})
    sim.push(50, __import__("atlas.core.events", fromlist=["SimEventKind"]).SimEventKind.TIMER, {})
    item1 = sim._pq[0]  # heap root is soonest after pushes — pop to verify
    from atlas.core.events import SimEventKind

    sim2 = EventDrivenSimulator(book=book)
    sim2.push(200, SimEventKind.TIMER)
    sim2.push(100, SimEventKind.TIMER)
    first = __import__("heapq").heappop(sim2._pq)
    assert first.ts == 100


def test_label_engine_horizons():
    ts = np.arange(0, 20) * 1_000_000_000
    mids = 100 * np.exp(np.cumsum(np.random.default_rng(0).normal(0, 0.001, 20)))
    labels = LabelEngine(horizons=("1s", "10s")).forward_returns(mids, ts)
    assert "1s" in labels
    assert np.isfinite(labels["1s"][0])


def test_features_engine():
    st = MarketStateEngine().update(synthetic_book())
    fv = MicrostructureFeatureEngine().compute(st, synthetic_book(), "AAPL")
    assert "relative_spread" in fv.values
    assert fv.availability_time_ns == st.timestamp_ns


def test_execution_planner_target():
    tp = TargetPosition("AAPL", 0, 1000, urgency=0.8, alpha_half_life=2.0, max_slippage_bps=3.0, expected_return=0.001)
    parent = ExecutionPlanner().create(tp, mid=100, spread=0.02, volatility=0.01)
    assert parent is not None
    assert parent.quantity == 1000
    assert len(parent.schedule) > 0


def test_drift_psi():
    rng = np.random.default_rng(0)
    m = DriftMonitor()
    m.set_reference("x", rng.normal(0, 1, 1000))
    for v in rng.normal(0.5, 1, 200):
        m.observe("x", float(v))
    assert m.psi("x") >= 0


def test_heartbeat_runtime_smoke():
    rt = AtlasRuntime(HeartbeatConfig(symbols=["AAPL"], equity=1_000_000))
    for book, ofi, ts in iter_synthetic_tape(n_events=40, seed=1):
        book.timestamp_ns = ts
        rt.step_book(book, "AAPL")
    report = rt.report()
    assert report["decisions"] == 40
    assert "attribution" in report


def test_risk_model_build():
    rng = np.random.default_rng(0)
    syms = ["A", "B", "C"]
    rets = rng.normal(0, 0.01, size=(80, 3))
    rm = RiskModel.build(syms, rets, n_factors=2)
    assert rm.covariance.shape == (3, 3)
