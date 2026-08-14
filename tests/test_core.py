"""Core unit tests for ATLAS modules."""

from __future__ import annotations

import numpy as np
import pytest

from atlas.alpha.fusion import AlphaFusionEngine
from atlas.core.types import OrderType, Side
from atlas.execution.almgren_chriss import AlmgrenChrissExecutor, AlmgrenChrissParams
from atlas.execution.avellaneda_stoikov import AvellanedaStoikovMM
from atlas.execution.router import SmartOrderRouter
from atlas.market.hawkes import HawkesProcess
from atlas.market.lob import OrderFlowTracker, synthetic_book
from atlas.market.state import MarketStateEngine, RegimeHMM
from atlas.models.deeplob import DeepLOBEncoder
from atlas.portfolio.optimizer import PortfolioOptimizer
from atlas.research.validation import WalkForwardCV, compute_metrics, point_in_time_join
from atlas.risk.gateway import RiskAction, RiskGateway, RiskSnapshot
from atlas.simulator.exchange import ExchangeSimulator
import pandas as pd
import torch


def test_lob_microprice_and_imbalance():
    book = synthetic_book(mid=100.0, spread=0.02, depth=5)
    # Skew bid size up
    book.bids[0].size = 1000
    book.asks[0].size = 100
    micro = book.microprice()
    assert micro is not None
    assert micro > book.mid()  # more bid size → micro closer to ask
    assert book.imbalance(1) > 0


def test_ofi_tracker():
    tracker = OrderFlowTracker()
    b1 = synthetic_book(mid=100.0)
    ofi1 = tracker.update(b1)
    b2 = b1.copy()
    b2.bids[0].size += 50
    ofi2 = tracker.update(b2)
    assert ofi2 == pytest.approx(50.0)


def test_hawkes_intensity_and_probs():
    hp = HawkesProcess.calibrated_demo(0)
    hp.record(0, 0.1)
    lam = hp.intensity(0.2)
    assert lam.shape == (6,)
    assert np.all(lam > 0)
    p = hp.next_event_probs(0.2)
    assert pytest.approx(p.sum()) == 1.0


def test_regime_hmm_updates():
    hmm = RegimeHMM.default()
    x = hmm.means[2] + np.random.default_rng(0).normal(0, 0.01, size=6)
    post = hmm.update(x)
    assert post.shape == (6,)
    assert pytest.approx(post.sum()) == 1.0


def test_market_state_engine():
    eng = MarketStateEngine()
    book = synthetic_book()
    st = eng.update(book)
    assert st.mid > 0
    assert st.feature_vector.ndim == 1
    assert st.regime_probs.shape == (6,)


def test_alpha_fusion_abstention():
    eng = AlphaFusionEngine()
    st = MarketStateEngine().update(synthetic_book())
    fc = eng.fuse(st)
    assert len(fc.distributions) >= 4
    d = fc.primary("1s") if "1s" in fc.distributions else next(iter(fc.distributions.values()))
    assert d.sigma > 0


def test_portfolio_market_neutral():
    mu = np.array([0.01, -0.005, 0.002, 0.0])
    sig = np.eye(4) * 0.02
    res = PortfolioOptimizer(risk_aversion=2.0, robust_radius=0.5).optimize(mu, sig)
    assert abs(res.weights.sum()) < 1e-5
    assert np.abs(res.weights).sum() <= 2.0 + 1e-5


def test_almgren_chriss_monotonic():
    ac = AlmgrenChrissExecutor(AlmgrenChrissParams(X=1000, n_steps=20))
    sched = ac.schedule()
    assert sched.remaining[0] == pytest.approx(1000)
    assert sched.remaining[-1] == pytest.approx(0.0, abs=1e-6)
    assert np.all(np.diff(sched.remaining) <= 1e-9)


def test_avellaneda_stoikov_inventory_skew():
    mm = AvellanedaStoikovMM()
    long_q = mm.quotes(100.0, inventory=10.0)
    short_q = mm.quotes(100.0, inventory=-10.0)
    assert long_q.reservation < short_q.reservation


def test_smart_router_picks_venue():
    best = SmartOrderRouter().route(1000, spread=0.02, volatility=0.01)
    assert best.venue
    assert best.total >= 0


def test_simulator_market_order_fill():
    sim = ExchangeSimulator.from_mid(100.0)
    order = sim.submit(Side.BUY, 50, OrderType.MARKET)
    assert order.filled > 0
    assert order.avg_price > 0
    is_ = sim.implementation_shortfall(order, 100.0)
    assert isinstance(is_, float)


def test_risk_gateway_rejects_large_order():
    gw = RiskGateway()
    snap = RiskSnapshot(
        positions={},
        equity=100_000,
        peak_equity=100_000,
        daily_pnl=0.0,
        last_data_ts_ns=0,
        clock_ns=0,
    )
    # Enormous order
    d = gw.check_order("AAPL", 1, 1_000_000, 100.0, 100.0, snap)
    assert d.action == RiskAction.REJECT


def test_walk_forward_no_shuffle():
    splits = WalkForwardCV(50, 10, 10, step=10).split(100)
    assert len(splits) >= 1
    for s in splits:
        assert s.train_end <= s.val_start <= s.val_end <= s.test_start


def test_point_in_time_join():
    events = pd.DataFrame({"timestamp": [10, 20, 30], "y": [1, 2, 3]})
    feats = pd.DataFrame({"timestamp": [5, 15, 25], "x": [0.1, 0.2, 0.3]})
    joined = point_in_time_join(events, feats)
    assert list(joined["x"]) == [0.1, 0.2, 0.3]


def test_metrics():
    rng = np.random.default_rng(0)
    r = rng.normal(0.001, 0.01, 100)
    m = compute_metrics(r, predictions=r, realized=r)
    assert np.isfinite(m.sharpe)


def test_deeplob_forward():
    model = DeepLOBEncoder(book_depth=10, n_horizons=3)
    x = torch.randn(2, 20, 40)
    out = model(x)
    assert out["mu"].shape == (2, 3)
    assert out["sigma"].shape == (2, 3)
