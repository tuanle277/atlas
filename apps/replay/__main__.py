"""Replay entrypoint (historical events at sim speed)."""

from __future__ import annotations

from atlas.core.types import Environment
from atlas.market.lob import iter_synthetic_tape
from atlas.runtime import AtlasRuntime, HeartbeatConfig


def main(n_events: int = 100) -> None:
    rt = AtlasRuntime(
        HeartbeatConfig(environment=Environment.REPLAY, symbols=["AAPL"])
    )
    for book, _ofi, ts in iter_synthetic_tape(n_events=n_events, seed=5):
        book.timestamp_ns = ts
        rt.step_book(book, "AAPL")
    print(rt.report())


if __name__ == "__main__":
    main()
