"""Showcase: desk-grade research — recovery + promotion memo."""

from __future__ import annotations

from pathlib import Path

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table

from atlas.data.synthetic_alpha import PlantedAlphaConfig, generate_planted_tape, oracle_ic
from atlas.research.benchmark import AlphaRecoveryBenchmark
from atlas.research.desk import ResearchDesk
from atlas.system import CompleteConfig, CompleteSystem

console = Console()


def run_showcase() -> dict:
    console.print(
        Panel.fit(
            "[bold cyan]ATLAS — Quant Research Desk Showcase[/bold cyan]\n"
            "Not a student LSTM demo.\n"
            "Knockoffs · PID · Double ML · Signatures · IRM · ACI · e-process · Jordà",
            border_style="cyan",
        )
    )

    cfg = PlantedAlphaConfig(n_steps=700, n_symbols=4, seed=11, ofi_coef=1e-4, noise=7e-5)
    tape = generate_planted_tape(cfg)
    console.print(
        f"\n[dim]Planted tape[/dim]  T={cfg.n_steps}  N={cfg.n_symbols}  "
        f"β={cfg.ofi_coef}  oracle IC={oracle_ic(tape):.4f}"
    )

    bench = AlphaRecoveryBenchmark(cfg, min_ic=0.25, min_sharpe=1.0, cost=2e-5)
    result = bench.run()
    d = result.as_dict()

    table = Table(title="Walk-Forward Recovery", header_style="bold")
    table.add_column("Metric")
    table.add_column("Value", justify="right")
    for k in ("oracle_ic", "model_ic", "rank_ic", "fusion_ic", "sharpe", "hit_rate", "n_trades"):
        table.add_row(k, f"{d[k]:.4f}" if isinstance(d[k], float) else str(d[k]))
    console.print(table)

    console.print("\n[cyan]Research Desk — Promotion Study[/cyan]")
    memo = ResearchDesk(output_dir=Path("research/reports"), n_trials_for_dsr=12).run_promotion_study(seed=11)
    console.print(f"\n[bold]{memo.recommendation}[/bold]   score [bold]{memo.score:.2f}/10[/bold]")
    console.print(f"[dim]{memo.sections.get('_path')}[/dim]\n")
    console.print(Markdown(memo.sections["executive"]))
    if memo.sections.get("desk_metrics"):
        console.print(Markdown("## Metric battery"))
        console.print(Markdown(memo.sections["desk_metrics"]))
    if memo.sections.get("flam"):
        console.print(Markdown(memo.sections["flam"]))
    if memo.sections.get("passport"):
        console.print(Markdown("## Alpha Causal Passport"))
        console.print(Markdown(memo.sections["passport"]))
    if memo.sections.get("integrity"):
        console.print(Markdown("## Alpha Integrity Suite"))
        console.print(Markdown(memo.sections["integrity"]))
    if memo.sections.get("identify"):
        console.print(Markdown("## Identification Lab"))
        console.print(Markdown(memo.sections["identify"]))
    if memo.sections.get("discovery"):
        console.print(Markdown("## Discovery Engine"))
        console.print(Markdown(memo.sections["discovery"]))
    console.print(Markdown(memo.sections["checklist"]))

    console.print("\n[cyan]CompleteSystem[/cyan] architecture heartbeat")
    report = CompleteSystem(CompleteConfig(symbols=["AAPL", "MSFT"])).run_synthetic(80, seed=5)
    console.print(
        f"steps={report['steps']}  trades={report['trades']}  "
        f"experts={report['experts']}  abstentions={report['abstentions']}"
    )
    console.print("\n[green]Desk showcase complete.[/green]")
    return {"benchmark": d, "memo_score": memo.score, "recommendation": memo.recommendation}


if __name__ == "__main__":
    run_showcase()
