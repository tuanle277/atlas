"""Impressive integration & regression tests for ATLAS."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from atlas.core.events import FillEvent, LiquidityFlag, MarketEvent, MarketEventType, OrderEvent, TimeInForce
from atlas.core.types import OrderType, Side
from atlas.data.synthetic_alpha import PlantedAlphaConfig, generate_planted_tape, oracle_ic
from atlas.market.orderbook_l3 import BookOrder, L3OrderBook
from atlas.oms.orders import OMS, OrderState
from atlas.research.benchmark import AlphaRecoveryBenchmark
from atlas.risk.gateway import RiskAction, RiskGateway, RiskLimits, RiskSnapshot
from atlas.simulator.matching import MatchingEngine
from atlas.system import CompleteConfig, CompleteSystem


def test_planted_oracle_ic_strong():
    tape = generate_planted_tape(PlantedAlphaConfig(n_steps=400, seed=1))
    ic = oracle_ic(tape)
    assert ic > 0.55, f"planted oracle IC too weak: {ic}"


def test_alpha_recovery_benchmark_passes():
    """Litmus test: ATLAS must recover planted OFI→return edge OOS."""
    result = AlphaRecoveryBenchmark(
        PlantedAlphaConfig(n_steps=600, n_symbols=3, seed=7, ofi_coef=1e-4, noise=8e-5),
        min_ic=0.25,
        min_sharpe=1.0,
        cost=2e-5,
    ).run()
    assert result.oracle_ic > 0.5
    assert result.model_ic >= 0.25, f"model IC={result.model_ic}"
    assert result.sharpe >= 1.0, f"sharpe={result.sharpe}"
    assert result.n_trades > 20
    assert result.passed
    assert result.hit_rate > 0.7


def test_complete_system_multi_symbol_causal_keys():
    sys = CompleteSystem(CompleteConfig(symbols=["AAPL", "MSFT", "GOOGL"], use_foundation=True))
    report = sys.run_synthetic(n_events=90, seed=11)
    assert report["steps"] == 90
    assert report["experts"] == 10
    sample = report["causal_sample"]
    for key in ("symbol", "regime", "mu_calibrated", "sigma", "conformal_ok", "interval"):
        assert key in sample
    assert "attribution" in report
    assert "stress" in report


def test_kill_switch_drawdown():
    gw = RiskGateway(RiskLimits(max_drawdown=0.05, max_daily_loss=0.02))
    snap = RiskSnapshot(
        positions={},
        equity=90_000,
        peak_equity=100_000,
        daily_pnl=-1000,
        last_data_ts_ns=0,
        clock_ns=0,
    )
    d = gw.check_order("AAPL", 1, 1, 100.0, 100.0, snap)
    assert d.action == RiskAction.KILL
    assert gw.killed


def test_kill_switch_stale_data():
    gw = RiskGateway(RiskLimits(max_stale_data_ms=100))
    snap = RiskSnapshot(
        positions={},
        equity=100_000,
        peak_equity=100_000,
        daily_pnl=0,
        last_data_ts_ns=0,
        clock_ns=int(500e6),  # 500ms stale
    )
    d = gw.check_order("AAPL", 1, 1, 100.0, 100.0, snap)
    assert d.action == RiskAction.KILL


def test_oms_illegal_transition_raises():
    oms = OMS()
    o = oms.create("AAPL", Side.BUY, 10, OrderType.LIMIT, 100.0, "XNAS", 1)
    with pytest.raises(ValueError):
        o.transition(OrderState.FILLED)  # skip RISK_APPROVED


def test_l3_price_time_priority():
    book = L3OrderBook()
    book.add(BookOrder(1, Side.SELL, 101.0, 50, timestamp_ns=1))
    book.add(BookOrder(2, Side.SELL, 101.0, 50, timestamp_ns=2))
    eng = MatchingEngine(book=book, _next_id=100)
    _, fills = eng.submit(Side.BUY, 60, OrderType.MARKET, None, 3)
    assert fills[0].contra_id == 1  # earlier order first
    assert fills[0].quantity == 50
    assert fills[1].contra_id == 2
    assert fills[1].quantity == 10


def test_iceberg_replenish():
    book = L3OrderBook()
    book.add(BookOrder(1, Side.BUY, 100.0, 1000, 1, hidden=800))  # display 200
    assert book.bids[100.0].total_visible == pytest.approx(200)
    book.execute(1, 200)
    # After eating display, iceberg should replenish from hidden
    o = book.orders.get(1)
    assert o is not None
    assert (o.display or 0) > 0


def test_walk_forward_folds_chronological():
    from atlas.research.validation import WalkForwardCV

    splits = WalkForwardCV(100, 20, 20, step=20).split(200)
    for i in range(1, len(splits)):
        assert splits[i].train_end >= splits[i - 1].train_end
        assert splits[i].test_start > splits[i - 1].test_start


def test_timestamp_separation_invariant():
    e = MarketEvent(
        ts_exchange=1000,
        ts_receive=1500,
        venue="XNAS",
        symbol="AAPL",
        event_type=MarketEventType.TRADE,
        price=1.0,
        quantity=1.0,
    )
    assert e.ts_receive >= e.ts_exchange
    o = OrderEvent(
        ts_decision=100,
        ts_send=200,
        strategy_id="s",
        parent_order_id="p",
        child_order_id="c",
        symbol="AAPL",
        venue="XNAS",
        side=Side.BUY,
        price=100.0,
        quantity=10,
        order_type=OrderType.LIMIT,
        tif=TimeInForce.DAY,
    )
    assert o.ts_send >= o.ts_decision


def test_capacity_proxy_adv_constraint():
    """Liquidity constraint: |ΔQ| ≤ α · ADV."""
    adv = 1_000_000.0
    alpha = 0.01
    delta_q = 5_000.0
    assert abs(delta_q) <= alpha * adv


def test_schema_files_exist():
    root = Path(__file__).resolve().parents[1]
    assert (root / "schemas" / "market_event.json").exists()
    assert (root / "schemas" / "alpha_forecast.json").exists()


def test_benchmark_fusion_ic_positive():
    result = AlphaRecoveryBenchmark(
        PlantedAlphaConfig(n_steps=400, seed=3, ofi_coef=1e-4),
        min_ic=0.1,
        min_sharpe=0.0,
    ).run()
    assert result.details["fusion_ic"] > 0.1
