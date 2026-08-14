"""Event-driven simulation engine with latency sampling and priority queue."""

from __future__ import annotations

import heapq
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from atlas.core.events import FillEvent, LiquidityFlag, MarketEvent, OrderEvent, SimEventKind, TimedEvent
from atlas.core.types import OrderType, Side
from atlas.market.lob import LimitOrderBook
from atlas.oms.orders import OMS
from atlas.simulator.exchange import ExchangeSimulator, SimulatorConfig


@dataclass
class LatencyModel:
    """
    L = L_feed + L_decode + L_strategy + L_risk + L_network + L_exchange
    Each component sampled from a distribution (lognormal μ,σ in log-µs).
    """

    feed_us: tuple[float, float] = (2.0, 0.3)
    decode_us: tuple[float, float] = (1.0, 0.2)
    strategy_us: tuple[float, float] = (3.5, 0.5)  # ~log µs
    risk_us: tuple[float, float] = (1.5, 0.2)
    network_us: tuple[float, float] = (3.9, 0.4)  # ~50µs median
    exchange_us: tuple[float, float] = (2.5, 0.3)
    spike_prob: float = 0.01
    spike_mult: float = 20.0
    rng: np.random.Generator = field(default_factory=lambda: np.random.default_rng(0))

    def _sample(self, mu_log: float, sigma: float) -> float:
        x = float(self.rng.lognormal(mu_log, sigma))
        if self.rng.random() < self.spike_prob:
            x *= self.spike_mult
        return x

    def sample_path(self) -> dict[str, float]:
        parts = {
            "feed": self._sample(*self.feed_us),
            "decode": self._sample(*self.decode_us),
            "strategy": self._sample(*self.strategy_us),
            "risk": self._sample(*self.risk_us),
            "network": self._sample(*self.network_us),
            "exchange": self._sample(*self.exchange_us),
        }
        parts["total"] = sum(parts.values())
        return parts

    def delay_ns(self, *components: str) -> int:
        path = self.sample_path()
        if not components:
            return int(path["total"] * 1_000)
        return int(sum(path[c] for c in components) * 1_000)


@dataclass(order=True)
class _PQItem:
    ts: int
    sequence: int
    event: TimedEvent = field(compare=False)


@dataclass
class EventDrivenSimulator:
    """
    Global priority queue sorted by event time.

    while queue:
        event = pop()
        clock.advance(event.ts)
        dispatch(event)
    """

    book: LimitOrderBook
    oms: OMS = field(default_factory=OMS)
    latency: LatencyModel = field(default_factory=LatencyModel)
    exchange: ExchangeSimulator | None = None
    clock_ns: int = 0
    _seq: int = 0
    _pq: list[_PQItem] = field(default_factory=list)
    on_market: Callable[[MarketEvent], None] | None = None
    fills: list[FillEvent] = field(default_factory=list)
    history: list[TimedEvent] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.exchange is None:
            self.exchange = ExchangeSimulator(book=self.book, config=SimulatorConfig())

    def push(self, ts: int, kind: SimEventKind, payload: dict[str, Any] | None = None) -> None:
        self._seq += 1
        evt = TimedEvent(ts=ts, kind=kind, payload=payload or {}, sequence=self._seq)
        heapq.heappush(self._pq, _PQItem(ts=ts, sequence=self._seq, event=evt))

    def push_market(self, market: MarketEvent) -> None:
        self.push(market.ts_receive, SimEventKind.MARKET, {"market": market.model_dump()})

    def push_order(self, order: OrderEvent) -> None:
        # Network + exchange latency after send
        delay = self.latency.delay_ns("network", "exchange")
        self.push(order.ts_send + delay, SimEventKind.ORDER, {"order": order.model_dump()})

    def run_until(self, end_ns: int | None = None, max_events: int = 100_000) -> None:
        n = 0
        while self._pq and n < max_events:
            item = heapq.heappop(self._pq)
            if end_ns is not None and item.ts > end_ns:
                heapq.heappush(self._pq, item)
                break
            self.clock_ns = item.ts
            self.history.append(item.event)
            self._dispatch(item.event)
            n += 1

    def _dispatch(self, evt: TimedEvent) -> None:
        if evt.kind == SimEventKind.MARKET:
            market = MarketEvent.model_validate(evt.payload["market"])
            if self.on_market:
                self.on_market(market)
        elif evt.kind == SimEventKind.ORDER:
            order = OrderEvent.model_validate(evt.payload["order"])
            self._match_order(order)
        elif evt.kind == SimEventKind.FILL:
            fill = FillEvent.model_validate(evt.payload["fill"])
            self.oms.apply_fill(fill)
            self.fills.append(fill)

    def _match_order(self, order: OrderEvent) -> None:
        assert self.exchange is not None
        self.exchange.book = self.book
        self.exchange.clock_ns = self.clock_ns
        sim_order = self.exchange.submit(
            side=order.side,
            quantity=order.quantity,
            order_type=order.order_type,
            limit_price=order.price,
            decision_ts_ns=order.ts_decision,
            venue=order.venue,
        )
        # Acknowledge
        if order.child_order_id in self.oms.orders:
            try:
                self.oms.acknowledge(order.child_order_id)
            except ValueError:
                pass
        if sim_order.filled > 0:
            fill = FillEvent(
                ts_exchange=self.clock_ns,
                ts_receive=self.clock_ns + self.latency.delay_ns("feed"),
                order_id=order.child_order_id,
                symbol=order.symbol,
                venue=order.venue,
                price=sim_order.avg_price,
                quantity=sim_order.filled,
                fee=sim_order.fees,
                liquidity_flag=LiquidityFlag.TAKER
                if order.order_type == OrderType.MARKET
                else LiquidityFlag.MAKER,
                side=order.side,
            )
            # Deliver fill after receive latency
            self.push(fill.ts_receive, SimEventKind.FILL, {"fill": fill.model_dump()})
