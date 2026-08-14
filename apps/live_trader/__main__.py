"""Live trader entrypoint (same heartbeat; FIX session for order egress)."""

from __future__ import annotations

from atlas.brokers.fix_session import FixSession
from atlas.core.types import Environment
from atlas.market.lob import iter_synthetic_tape
from atlas.monitoring.prometheus import get_registry, start_metrics_server
from atlas.runtime import AtlasRuntime, HeartbeatConfig


def main(n_events: int = 50, metrics_port: int = 9108) -> None:
    start_metrics_server(metrics_port)
    reg = get_registry()
    orders_c = reg.counter("atlas_orders_total", "Orders submitted")
    pnl_g = reg.gauge("atlas_pnl", "Session PnL")

    session = FixSession()
    session.logon()

    rt = AtlasRuntime(
        HeartbeatConfig(environment=Environment.LIVE, symbols=["AAPL"], equity=1_000_000.0)
    )
    for book, _ofi, ts in iter_synthetic_tape(n_events=n_events, seed=11):
        book.timestamp_ns = ts
        rec = rt.step_book(book, "AAPL")
        if rec.get("order"):
            orders_c.inc()
        pnl_g.set(rt.equity - rt.config.equity)

    session.logout()
    print(rt.report())
    print(f"metrics on :{metrics_port}/metrics")


if __name__ == "__main__":
    main()
