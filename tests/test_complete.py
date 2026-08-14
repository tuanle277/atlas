"""Tests for the complete ATLAS model."""

from __future__ import annotations

import numpy as np
import torch

from atlas.alpha.fusion import AlphaFusionEngine
from atlas.alpha.market_making import MarketMakingStrategy
from atlas.execution.adaptive import AdaptiveExecutionController, ExecState, POVExecutor, VWAPExecutor
from atlas.market.lob import synthetic_book
from atlas.market.state import MarketStateEngine
from atlas.models.foundation import MultimodalMarketModel
from atlas.models.uncertainty import ConformalCalibrator
from atlas.research.attribution import AttributionEngine, AttributionRecord
from atlas.research.online import OnlineCalibrator
from atlas.research.tca import TCAEngine
from atlas.risk.model import RiskModel
from atlas.risk.stress import StressTester
from atlas.system import CompleteConfig, CompleteSystem


def test_full_alpha_library_count():
    eng = AlphaFusionEngine()
    assert len(eng.models) == 10
    st = MarketStateEngine().update(synthetic_book())
    fc = eng.fuse(st, "AAPL")
    assert len(fc.distributions) >= 7


def test_foundation_model_heads():
    m = MultimodalMarketModel()
    lob = torch.randn(2, 16, 40)
    evt = torch.randn(2, 16, 16)
    fac = torch.randn(2, 8)
    out = m(lob, evt, fac)
    assert out["mu"].shape == (2, 7)
    assert out["quantiles"].shape == (2, 7, 5)
    assert out["fill_prob"].shape == (2,)
    assert out["regime_probs"].shape == (2, 6)


def test_conformal_abstention():
    c = ConformalCalibrator(alpha=0.1)
    for i in range(50):
        c.update(0.001 * (i % 3 - 1), 0.0)
    assert c.quantile > 0
    # Near-zero pred should abstain
    assert c.should_trade(0.0, cost=1e-4) is False


def test_adaptive_vwap_pov():
    vwap = VWAPExecutor(n_slices=10).schedule(1000)
    assert abs(sum(s.quantity for s in vwap) - 1000) < 1e-6
    assert POVExecutor(0.1).slice_qty(5000, 1000) == 500
    ctrl = AdaptiveExecutionController()
    rate = ctrl.trade_rate(
        ExecState(0.02, 1e4, 1.0, 0.01, 0.5, 0.02, 1000, 0.1)
    )
    assert rate >= 0


def test_tca_and_attribution():
    tca = TCAEngine().analyze(100, 100.01, 100.05, 100.02, 100, 0, 1, 0.01, 0.5)
    assert "is_bps" in tca.as_dict()
    att = AttributionEngine()
    att.add(AttributionRecord(pnl=10, symbol="AAPL", venue="XNAS", regime="trending", exec_algo="passive"))
    att.add(AttributionRecord(pnl=-3, symbol="MSFT", venue="ARCX", regime="crisis", exec_algo="aggressive"))
    r = att.report()
    assert r["total"] == 7
    assert "AAPL" in r["by_symbol"]


def test_online_calibrator():
    cal = OnlineCalibrator()
    rng = np.random.default_rng(0)
    for _ in range(40):
        p = rng.normal(0, 0.001)
        cal.update(p, 0.5 * p + rng.normal(0, 0.0001))
    assert 0.1 <= cal.gain <= 2.0
    assert abs(cal.calibrate(0.001) - (cal.bias + cal.gain * 0.001)) < 1e-12


def test_stress_tester():
    rng = np.random.default_rng(0)
    syms = ["A", "B", "C"]
    rm = RiskModel.build(syms, rng.normal(0, 0.01, (80, 3)))
    results = StressTester().run(np.array([0.1, -0.05, 0.0]), syms, rm)
    assert len(results) >= 3


def test_mm_strategy():
    mm = MarketMakingStrategy()
    st = MarketStateEngine().update(synthetic_book())
    q = mm.on_state(st)
    assert q.ask > q.bid


def test_complete_system_end_to_end():
    sys = CompleteSystem(
        CompleteConfig(symbols=["AAPL", "MSFT"], equity=1_000_000, use_foundation=True, use_conformal=True)
    )
    report = sys.run_synthetic(n_events=60, seed=3)
    assert report["steps"] == 60
    assert report["experts"] == 10
    assert "attribution" in report
    assert "causal_sample" in report
    # Causal trail keys
    sample = report["causal_sample"]
    assert "mu_calibrated" in sample
    assert "regime" in sample
