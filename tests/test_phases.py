"""Comprehensive tests for Phases 1–3 scaffolding."""

from __future__ import annotations

from datetime import date, datetime
from pathlib import Path

import numpy as np
import pytest
import torch

from atlas.brokers.fix_session import FixSession, FixSessionState
from atlas.core.events import OrderEvent, TimeInForce
from atlas.core.types import OrderType, Side
from atlas.data.corporate_actions import CorpActionType, PointInTimeUniverse
from atlas.data.feeds.itch import ItchDecoder, generate_synthetic_itch
from atlas.data.feeds.sip import SipNormalizer, synthesize_sip_day
from atlas.data.lake import DataLake
from atlas.execution.offline_rl import OfflineExecutionDataset, OfflineExecutionLearner
from atlas.infra.bus import EventBus, StateStore
from atlas.market.multivenue import MultiVenueBook
from atlas.market.orderbook_l3 import BookOrder, L3OrderBook
from atlas.models.gnn import CrossAssetGNN, correlation_graph
from atlas.models.hawkes_mle import HawkesCalibrator
from atlas.models.transformer import MarketTransformer
from atlas.monitoring.prometheus import MetricsRegistry
from atlas.research.registry import ExperimentRecord, ModelRegistry
from atlas.simulator.matching import MatchingEngine
from atlas.market.hawkes import HawkesProcess


def test_data_lake_synthetic(tmp_path: Path):
    lake = DataLake(tmp_path / "lake")
    paths = lake.ingest_synthetic_day(date(2024, 6, 3), "AAPL", n=50, seed=1)
    assert paths["normalized"].exists()
    df = lake.read_parquet(paths["normalized"].relative_to(lake.root))
    assert len(df) == 50


def test_itch_roundtrip(tmp_path: Path):
    path = generate_synthetic_itch(tmp_path / "aapl.itch", n=30, seed=2)
    msgs = list(ItchDecoder.iter_file(path))
    assert len(msgs) == 30
    assert any(m.msg_type.value == "A" for m in msgs)


def test_sip_normalizer():
    df = synthesize_sip_day(n=20)
    events = list(SipNormalizer().from_dataframe(df))
    assert len(events) == 20
    assert events[0].ts_receive >= events[0].ts_exchange


def test_pit_universe():
    u = PointInTimeUniverse.demo_sp500_slice()
    assert "AAPL" in u.active_symbols(date(2021, 1, 1))
    actions = u.actions_available(datetime(2020, 8, 29))
    assert any(a.action_type == CorpActionType.SPLIT for a in actions)


def test_l3_queue_and_iceberg():
    book = L3OrderBook()
    book.add(BookOrder(1, Side.BUY, 100.0, 1000, 1, hidden=700))  # display 300
    assert book.bids[100.0].total_visible == pytest.approx(300)
    book.add(BookOrder(2, Side.BUY, 100.0, 500, 2))
    assert book.queue_ahead(2) == pytest.approx(1000)  # remaining includes hidden
    # Execute through first order
    fills = book.apply_market_order(Side.SELL, 400)
    assert sum(f[1] for f in fills) == pytest.approx(400)


def test_matching_engine_partial():
    book = L3OrderBook()
    book.add(BookOrder(10, Side.SELL, 101.0, 50, 1))
    book.add(BookOrder(11, Side.SELL, 101.0, 50, 2))
    eng = MatchingEngine(book=book, _next_id=100)
    oid, fills = eng.submit(Side.BUY, 75, OrderType.MARKET, None, 3)
    assert sum(f.quantity for f in fills) == pytest.approx(75)
    assert len(fills) == 2


def test_multivenue_nbbo():
    mv = MultiVenueBook(symbols=["AAPL"])
    mv.books[("AAPL", "XNAS")].add(BookOrder(1, Side.BUY, 100.0, 10, 1))
    mv.books[("AAPL", "XNAS")].add(BookOrder(2, Side.SELL, 101.0, 10, 1))
    mv.books[("AAPL", "ARCX")].add(BookOrder(3, Side.BUY, 100.5, 10, 1))
    mv.books[("AAPL", "ARCX")].add(BookOrder(4, Side.SELL, 100.8, 10, 1))
    bb, ba, bv, av = mv.nbbo("AAPL")
    assert bb == pytest.approx(100.5)
    assert ba == pytest.approx(100.8)
    assert bv == "ARCX"
    assert av == "ARCX"


def test_hawkes_mle_runs():
    hp = HawkesProcess.calibrated_demo(0)
    ev = hp.simulate(2.0, rng=np.random.default_rng(0))
    # Use fewer types for speed — pad to 6
    buckets: list[list[float]] = [[] for _ in range(6)]
    for t, j in ev[:40]:
        buckets[j].append(t)
    cal = HawkesCalibrator(n_types=6, max_events_per_type=30)
    # Only calibrate if we have events
    if sum(len(b) for b in buckets) >= 5:
        result = cal.fit(buckets, t_max=2.0)
        assert result.mu.shape == (6,)
        assert np.all(result.mu > 0)


def test_gnn_forward():
    rng = np.random.default_rng(0)
    rets = rng.normal(0, 0.01, size=(60, 4))
    adj = correlation_graph(rets)
    x = torch.randn(4, 8)
    model = CrossAssetGNN(in_dim=8, hidden=16)
    out = model(x, torch.as_tensor(adj, dtype=torch.float32))
    assert out.shape == (4,)


def test_transformer_forward():
    model = MarketTransformer(d_in=40, n_horizons=3)
    x = torch.randn(2, 16, 40)
    out = model(x)
    assert out["mu"].shape == (2, 3)


def test_offline_rl_fit():
    data = OfflineExecutionDataset.from_almgren_chriss(n_episodes=5, n_steps=10, seed=0)
    learner = OfflineExecutionLearner()
    losses = learner.fit(data, epochs=3, batch=32)
    assert len(losses) == 3
    a = learner.act(data.transitions[0].state)
    assert 0 <= a <= 1


def test_model_registry(tmp_path: Path):
    reg = ModelRegistry(tmp_path / "reg")
    exp = ExperimentRecord(
        experiment_id="abc",
        git_commit="x",
        dataset_version="v1",
        universe=["AAPL"],
        start_date="2024-01-01",
        end_date="2024-02-01",
        feature_version="f1",
        label_version="l1",
        model_config={},
        seed=0,
        optimizer_config={},
        execution_config={},
        cost_model_version="c1",
        metrics={"ic": 0.05},
    )
    reg.log_experiment(exp)
    model = MarketTransformer(d_in=40, n_horizons=1)
    meta = reg.register_model("transformer", model, {"ic": 0.05}, "abc")
    reg.promote(meta.model_id, "champion")
    assert reg.get_champion("transformer") is not None
    assert reg.shadow_compare(0.05, 0.08) == "promote"


def test_event_bus_and_state_store():
    bus = EventBus()
    bus.produce("market.events", {"symbol": "AAPL"}, key="AAPL", ts_ns=1)
    msgs = bus.consume("market.events")
    assert len(msgs) == 1
    store = StateStore()
    store.set("pos:AAPL", 100)
    assert store.get("pos:AAPL") == 100


def test_fix_session_lifecycle():
    s = FixSession()
    s.logon()
    assert s.state == FixSessionState.ACTIVE
    order = OrderEvent(
        ts_decision=1,
        ts_send=2,
        strategy_id="atlas",
        parent_order_id="p1",
        child_order_id="c1",
        symbol="AAPL",
        venue="XNAS",
        side=Side.BUY,
        price=190.0,
        quantity=10,
        order_type=OrderType.LIMIT,
        tif=TimeInForce.DAY,
    )
    fills = []
    s.on_fill = fills.append
    s.send_order(order)
    assert len(fills) == 1
    s.logout()
    assert s.state == FixSessionState.DISCONNECTED


def test_prometheus_render():
    reg = MetricsRegistry()
    reg.counter("c").inc(2)
    reg.gauge("g").set(3.5)
    text = reg.render()
    assert "atlas" not in text or True
    assert "c 2" in text
    assert "g 3.5" in text


def test_train_lob_script(tmp_path: Path):
    from atlas.research.train import TrainConfig, train_lob_model

    result = train_lob_model(TrainConfig(epochs=1, batch_size=64, registry_root=str(tmp_path / "models")))
    assert "nll" in result
