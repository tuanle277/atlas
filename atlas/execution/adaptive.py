"""POV, VWAP, and adaptive execution controllers."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from atlas.execution.almgren_chriss import AlmgrenChrissExecutor, AlmgrenChrissParams
from atlas.execution.offline_rl import OfflineExecutionLearner


@dataclass
class ExecState:
    spread: float
    depth: float
    ofi: float
    volatility: float
    fill_probability: float
    alpha_decay_rate: float  # k in e^{-kt}
    inventory_remaining: float
    elapsed_frac: float
    volume_so_far: float = 0.0
    adv: float = 1e6


@dataclass
class ChildSlice:
    time_frac: float
    quantity: float
    style: str  # passive | aggressive


@dataclass
class VWAPExecutor:
    """Volume-weighted schedule over a volume curve."""

    n_slices: int = 20

    def schedule(self, quantity: float, volume_curve: np.ndarray | None = None) -> list[ChildSlice]:
        if volume_curve is None:
            # U-shape proxy
            t = np.linspace(0, 1, self.n_slices)
            volume_curve = 1.5 - np.abs(t - 0.5)
            volume_curve = volume_curve / volume_curve.sum()
        w = volume_curve / volume_curve.sum()
        return [
            ChildSlice(time_frac=float(i / self.n_slices), quantity=float(quantity * w[i]), style="passive")
            for i in range(len(w))
            if w[i] * quantity > 1e-12
        ]


@dataclass
class POVExecutor:
    """Participate at target % of market volume."""

    participation: float = 0.1
    max_participation: float = 0.3

    def slice_qty(self, market_volume: float, remaining: float) -> float:
        p = float(np.clip(self.participation, 0.01, self.max_participation))
        return float(min(remaining, p * max(market_volume, 0.0)))


@dataclass
class AdaptiveExecutionController:
    """
    Continually recompute v*_t = π(E_t).
    Urgency rises when alpha decays; pauses when spread blows out unless urgency dominates.
    """

    ac_risk: float = 1e-5
    rl: OfflineExecutionLearner | None = None
    spread_pause_mult: float = 3.0
    baseline_spread: float = 0.01

    def trade_rate(self, state: ExecState) -> float:
        # Alpha urgency
        urgency = float(np.clip(state.alpha_decay_rate * 60.0, 0.0, 1.0))
        remaining = max(state.inventory_remaining, 0.0)

        # Spread regime
        spread_ratio = state.spread / max(self.baseline_spread, 1e-8)
        if spread_ratio > self.spread_pause_mult and urgency < 0.7:
            return 0.0

        # AC-like instantaneous rate
        ac = AlmgrenChrissExecutor(
            AlmgrenChrissParams(
                X=max(remaining, 1e-8),
                sigma=max(state.volatility, 1e-4),
                risk_aversion=self.ac_risk * (1 + 5 * urgency),
                eta=1e-3 * max(spread_ratio, 0.5),
                T=max(1e-3, 1.0 - state.elapsed_frac),
                n_steps=10,
            )
        )
        sched = ac.schedule()
        base = float(abs(sched.trade_rate[1])) if len(sched.trade_rate) > 1 else remaining * 0.1

        # Optional RL overlay
        if self.rl is not None:
            s = np.array(
                [
                    remaining,
                    state.spread,
                    state.ofi,
                    state.volatility,
                    1.0 - state.elapsed_frac,
                    state.fill_probability,
                    urgency,
                ],
                dtype=np.float64,
            )
            frac = self.rl.act(s)
            return float(np.clip(frac * remaining, 0, remaining))

        # Blend with fill probability (passive when fills likely)
        if state.fill_probability > 0.6 and urgency < 0.5:
            return float(0.3 * base)
        return float(min(remaining, base * (1 + urgency)))

    def style(self, state: ExecState, rate: float) -> str:
        urgency = float(np.clip(state.alpha_decay_rate * 60.0, 0, 1))
        if urgency > 0.85 or rate > 0.4 * max(state.inventory_remaining, 1e-8):
            return "aggressive"
        if state.fill_probability > 0.55:
            return "passive"
        return "mixed"
