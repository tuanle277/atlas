"""Minimal monitoring dashboard printout."""

from __future__ import annotations

from rich.console import Console
from rich.table import Table

from atlas.market.lob import iter_synthetic_tape
from atlas.runtime import AtlasRuntime, HeartbeatConfig

console = Console()


def main(n_events: int = 80) -> None:
    rt = AtlasRuntime(HeartbeatConfig(symbols=["AAPL"]))
    for book, _ofi, ts in iter_synthetic_tape(n_events=n_events, seed=9):
        book.timestamp_ns = ts
        rt.step_book(book, "AAPL")
    snap = rt.monitor.snapshot
    report = rt.report()
    table = Table(title="ATLAS Monitor")
    table.add_column("Metric")
    table.add_column("Value", justify="right")
    for k, v in [
        ("PnL", f"${snap.pnl:,.2f}"),
        ("Gross", f"${snap.gross:,.0f}"),
        ("Net", f"${snap.net:,.0f}"),
        ("Drawdown", f"{snap.drawdown:.4%}"),
        ("Decisions", str(report["decisions"])),
        ("Trades", str(report["trades"])),
        ("Sharpe", f"{report['sharpe']:.3f}"),
    ]:
        table.add_row(k, v)
    console.print(table)


if __name__ == "__main__":
    main()
