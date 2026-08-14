"""ATLAS CLI."""

from __future__ import annotations

import typer
from rich.console import Console
from rich.table import Table

app = typer.Typer(help="ATLAS — Adaptive Trading, Learning, Allocation & Simulation")
console = Console()


@app.command()
def research(
    seed: int = typer.Option(11, help="Study seed"),
    out: str = typer.Option("research/reports", help="Report directory"),
) -> None:
    """Generate a desk-grade strategy promotion memo."""
    from pathlib import Path

    from rich.markdown import Markdown

    from atlas.research.desk import ResearchDesk

    memo = ResearchDesk(output_dir=Path(out)).run_promotion_study(seed=seed)
    console.print(
        f"\n[bold]{memo.recommendation}[/bold]  score={memo.score:.2f}/10\n"
        f"wrote {memo.sections.get('_path')}\n"
    )
    console.print(Markdown(memo.sections["executive"]))
    if memo.sections.get("desk_metrics"):
        console.print(Markdown(memo.sections["desk_metrics"]))
    if memo.sections.get("flam"):
        console.print(Markdown(memo.sections["flam"]))
    console.print(Markdown(memo.sections["checklist"]))


@app.command()
def showcase() -> None:
    """Planted-alpha recovery + promotion memo (desk showcase)."""
    from atlas.showcase import run_showcase

    run_showcase()


@app.command()
def demo(events: int = typer.Option(150, help="Synthetic events")) -> None:
    """Run the complete causal-trail system."""
    from atlas.demo import run_demo

    run_demo(n_events=events)


@app.command("complete")
def complete_cmd(events: int = typer.Option(150, help="Synthetic events")) -> None:
    """Alias for demo — full ATLAS model."""
    from atlas.demo import run_demo

    run_demo(n_events=events)


@app.command()
def train(
    model: str = typer.Option("deeplob", help="deeplob | transformer"),
    epochs: int = typer.Option(3, help="Training epochs"),
) -> None:
    """Train LOB encoder and register champion/challenger."""
    from atlas.research.train import TrainConfig, train_lob_model

    result = train_lob_model(TrainConfig(model=model, epochs=epochs))
    console.print(result)


@app.command()
def lake(
    root: str = typer.Option("data/lake", help="Lake root"),
    symbol: str = "AAPL",
    n: int = 1000,
) -> None:
    """Ingest a synthetic day into the Parquet lake."""
    from datetime import date

    from atlas.data.lake import DataLake

    paths = DataLake(root).ingest_synthetic_day(date.today(), symbol, n=n)
    for k, v in paths.items():
        console.print(f"{k}: {v}")


@app.command()
def discover(
    seed: int = typer.Option(11, help="Study seed"),
) -> None:
    """Discovery Engine — knockoffs, PID, double ML, signatures, IRM, ACI."""
    from rich.markdown import Markdown

    from atlas.research.discovery import build_discovery_engine

    eng = build_discovery_engine(seed=seed)
    console.print(
        f"\n[bold green]Discovery Engine[/bold green]  score={eng.score:.1f}/8  "
        f"{'DISCOVERED' if eng.passed else 'NULL'}\n"
    )
    console.print(Markdown(eng.to_markdown()))


@app.command()
def identify(
    seed: int = typer.Option(11, help="Study seed"),
) -> None:
    """Identification Lab — e-process, Jordà IRF, HSIC, Geweke, Doob–Meyer, IV."""
    from rich.markdown import Markdown

    from atlas.research.identify import build_identification_lab

    lab = build_identification_lab(seed=seed)
    console.print(
        f"\n[bold yellow]Identification Lab[/bold yellow]  score={lab.score:.1f}/8  "
        f"{'IDENTIFIED' if lab.passed else 'UNDER-IDENTIFIED'}\n"
    )
    console.print(Markdown(lab.to_markdown()))


@app.command()
def integrity(
    seed: int = typer.Option(11, help="Study seed"),
) -> None:
    """Alpha Integrity Suite — meta-labeling, orthogonality, frontier, stress lab."""
    from rich.markdown import Markdown

    from atlas.research.integrity import build_integrity_suite

    suite = build_integrity_suite(seed=seed)
    console.print(
        f"\n[bold magenta]Alpha Integrity Suite[/bold magenta]  score={suite.score:.1f}/5  "
        f"{'CERTIFIED' if suite.passed else 'NEEDS WORK'}\n"
    )
    console.print(Markdown(suite.to_markdown()))


@app.command()
def passport(
    seed: int = typer.Option(11, help="Study seed"),
) -> None:
    """Generate an Alpha Causal Passport (TE, Shapley, spectral, adversarial)."""
    from rich.markdown import Markdown

    from atlas.research.passport import build_alpha_passport

    pp = build_alpha_passport(seed=seed)
    console.print(f"\n[bold cyan]Alpha Causal Passport[/bold cyan]  score={pp.score:.1f}/5  "
                  f"{'CERTIFIED' if pp.passed else 'NEEDS WORK'}\n")
    console.print(Markdown(pp.to_markdown()))


@app.command()
def info() -> None:
    """Show package layers."""
    table = Table(title="ATLAS Layers")
    table.add_column("Layer")
    table.add_column("Module")
    table.add_column("Role")
    rows = [
        ("Data", "atlas.data", "Lake · ITCH · SIP · corporate actions"),
        ("Events", "atlas.core.events", "Canonical timestamps"),
        ("L3 / venues", "atlas.market", "Queue · NBBO · clock sync"),
        ("Features", "atlas.features", "Microstructure + labels"),
        ("Models", "atlas.models", "DeepLOB · Transformer · GNN · Hawkes MLE"),
        ("Alpha", "atlas.alpha", "MoE fusion"),
        ("Risk", "atlas.risk", "Factor Σ + gateway"),
        ("Portfolio", "atlas.portfolio", "Optimizer + TargetPosition"),
        ("Execution", "atlas.execution", "Planner · AC · RL · SOR"),
        ("OMS / FIX", "atlas.oms / brokers", "State machine · FIX session"),
        ("Simulator", "atlas.simulator", "Matching · latency · PQ"),
        ("Infra", "atlas.infra", "Bus · Redis-like · metadata"),
        ("Research", "atlas.research", "Registry · walk-forward · train"),
        ("Monitor", "atlas.monitoring", "Prometheus · drift"),
    ]
    for r in rows:
        table.add_row(*r)
    console.print(table)


if __name__ == "__main__":
    app()
