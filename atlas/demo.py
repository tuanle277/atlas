#!/usr/bin/env python3
"""Complete ATLAS model demo — full causal trail."""

from __future__ import annotations

from rich.console import Console
from rich.panel import Panel
from rich.pretty import Pretty
from rich.table import Table

from atlas.system import CompleteConfig, CompleteSystem

console = Console()


def run_demo(n_events: int = 150, seed: int = 7) -> None:
    console.print(
        Panel.fit(
            "[bold]ATLAS Complete Model[/bold]\n"
            "X → z → p(r|z) → Σ → w* → v* → venue → risk → fills → TCA → learn",
            border_style="cyan",
        )
    )
    system = CompleteSystem(
        CompleteConfig(
            symbols=["AAPL", "MSFT", "GOOGL"],
            equity=1_000_000.0,
            use_foundation=True,
            use_conformal=True,
            use_mm=True,
            cvar_weight=0.15,
        )
    )
    report = system.run_synthetic(n_events=n_events, seed=seed)

    table = Table(title="Complete System")
    table.add_column("Metric")
    table.add_column("Value", justify="right")
    for k in ("steps", "trades", "abstentions", "experts", "equity"):
        table.add_row(k, str(report[k]))
    online = report["online"]
    table.add_row("rolling IC", f"{online.get('rolling_ic', 0):.3f}")
    table.add_row("cal gain", f"{online.get('gain', 1):.3f}")
    att = report["attribution"]
    table.add_row("attr total", f"{att.get('total', 0):.4f}")
    console.print(table)

    console.print("\n[cyan]Causal sample (last trade)[/cyan]")
    sample = {k: report["causal_sample"].get(k) for k in (
        "symbol", "mid", "regime", "mu_raw", "mu_calibrated", "sigma",
        "conformal_ok", "interval", "target_weight", "order", "tca", "mm",
    )}
    console.print(Pretty(sample, expand_all=False))

    if report.get("stress"):
        console.print("\n[cyan]Stress[/cyan]")
        for s in report["stress"]:
            console.print(f"  {s['name']}: {s['pnl_pct']:.2%}  worst={s['worst']}")

    console.print("\n[green]Complete model online.[/green] Strategies are experiments on ATLAS.")


if __name__ == "__main__":
    run_demo()
