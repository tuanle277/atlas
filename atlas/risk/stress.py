"""Portfolio stress testing framework."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from atlas.risk.model import RiskModel, ScenarioEngine


@dataclass
class StressResult:
    name: str
    pnl: float
    pnl_pct: float
    worst_name: str
    worst_pnl: float


@dataclass
class StressTester:
    """Apply named shocks and factor scenarios to current weights."""

    equity: float = 1_000_000.0

    def run(self, weights: np.ndarray, symbols: list[str], risk: RiskModel) -> list[StressResult]:
        scenarios = risk.stress or ScenarioEngine().stress(
            risk.scenarios if risk.scenarios is not None else np.zeros((1, len(weights)))
        )
        results = []
        for name, shock in scenarios.items():
            if len(shock) != len(weights):
                shock = np.resize(shock, len(weights))
            pnl_vec = weights * shock * self.equity
            total = float(pnl_vec.sum())
            i = int(np.argmin(pnl_vec))
            results.append(
                StressResult(
                    name=name,
                    pnl=total,
                    pnl_pct=total / self.equity,
                    worst_name=symbols[i] if symbols else str(i),
                    worst_pnl=float(pnl_vec[i]),
                )
            )
        return results

    def passes(self, results: list[StressResult], max_loss_pct: float = 0.05) -> bool:
        return all(r.pnl_pct >= -max_loss_pct for r in results)
