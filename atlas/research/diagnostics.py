"""Alpha decay, expert ablation, capacity, and cost-sensitivity analysis."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from atlas.alpha.fusion import AlphaFusionEngine, MicrostructureAlpha
from atlas.data.synthetic_alpha import PlantedAlphaConfig, generate_planted_tape
from atlas.market.state import MarketStateEngine
from atlas.research.stats import information_coefficient, sharpe_ratio


@dataclass
class DecayCurve:
    horizons: list[int]
    ics: list[float]
    half_life_steps: float

    def as_dict(self) -> dict:
        return {
            "horizons": self.horizons,
            "ics": self.ics,
            "half_life_steps": self.half_life_steps,
        }


def estimate_alpha_decay(
    pred: np.ndarray,
    returns_path: np.ndarray,
    max_horizon: int = 20,
) -> DecayCurve:
    """
    IC(h) = Corr(pred_t, r_{t→t+h}) for h = 1..H.
    Fit IC(h) ≈ IC0 * exp(-k h); half-life = ln2 / k.
    """
    pred = np.asarray(pred, float)
    rets = np.asarray(returns_path, float)
    # returns_path is single-step; build cumulative
    T = min(len(pred), len(rets))
    horizons, ics = [], []
    for h in range(1, max_horizon + 1):
        # Cumulative return over next h steps: sum of single-step fwd returns
        cum = np.array([np.nansum(rets[t : t + h]) for t in range(T - h)])
        p = pred[: T - h]
        ic = information_coefficient(p, cum)
        horizons.append(h)
        ics.append(ic)
    # Fit log|IC| vs h for positive ICs
    arr = np.asarray(ics)
    pos = arr > 1e-6
    if pos.sum() >= 3:
        h = np.asarray(horizons)[pos]
        y = np.log(arr[pos])
        k = -float(np.polyfit(h, y, 1)[0])
        half = float(np.log(2) / k) if k > 1e-8 else float(max_horizon)
    else:
        half = float(max_horizon)
    return DecayCurve(horizons, ics, half)


@dataclass
class AblationResult:
    baseline_ic: float
    drops: dict[str, float]  # expert -> IC drop when removed
    ranking: list[tuple[str, float]]

    def as_dict(self) -> dict:
        return {
            "baseline_ic": self.baseline_ic,
            "drops": self.drops,
            "ranking": self.ranking,
        }


def expert_ablation(
    cfg: PlantedAlphaConfig | None = None,
    horizon_key: str = "1s",
) -> AblationResult:
    """Leave-one-expert-out IC on planted tape — proves MoE isn't theater."""
    cfg = cfg or PlantedAlphaConfig(n_steps=400, n_symbols=2, seed=5)
    tape = generate_planted_tape(cfg)
    T, N = tape.ofis.shape

    def preds_with_models(models) -> np.ndarray:
        out = np.zeros((T, N))
        for j in range(N):
            eng = MarketStateEngine()
            fusion = AlphaFusionEngine(models=list(models))
            for t in range(T):
                st = eng.update(tape.books[t][j], ofi=float(tape.ofis[t, j]))
                fc = fusion.fuse(st, tape.symbols[j])
                d = fc.distributions.get(horizon_key) or next(iter(fc.distributions.values()))
                out[t, j] = d.mu
        return out

    full = AlphaFusionEngine()
    baseline_models = list(full.models)
    base_pred = preds_with_models(baseline_models)
    mask = np.isfinite(tape.forward_returns)
    baseline_ic = information_coefficient(base_pred[mask], tape.forward_returns[mask])

    drops: dict[str, float] = {}
    for i, m in enumerate(baseline_models):
        subset = [x for j, x in enumerate(baseline_models) if j != i]
        # Keep at least MicrostructureAlpha if emptying
        if not subset:
            subset = [MicrostructureAlpha()]
        p = preds_with_models(subset)
        ic = information_coefficient(p[mask], tape.forward_returns[mask])
        drops[m.name] = float(baseline_ic - ic)

    ranking = sorted(drops.items(), key=lambda kv: -kv[1])
    return AblationResult(baseline_ic=baseline_ic, drops=drops, ranking=ranking)


@dataclass
class CapacityPoint:
    participation: float
    sharpe: float
    net_ic: float
    avg_impact_bps: float


@dataclass
class CapacityCurve:
    points: list[CapacityPoint]
    optimal_participation: float
    breakeven_participation: float

    def as_dict(self) -> dict:
        return {
            "points": [p.__dict__ for p in self.points],
            "optimal_participation": self.optimal_participation,
            "breakeven_participation": self.breakeven_participation,
        }


def capacity_analysis(
    pred: np.ndarray,
    real: np.ndarray,
    participations: list[float] | None = None,
    impact_coef: float = 0.1,
    spread_bps: float = 1.0,
) -> CapacityCurve:
    """
    Net return ≈ sign(pred)*|pred_scaled|*real - spread - impact * sqrt(participation).
    Find participation that maximizes Sharpe and where Sharpe crosses 0.
    """
    participations = participations or [0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5]
    pred, real = np.asarray(pred, float), np.asarray(real, float)
    mask = np.isfinite(pred) & np.isfinite(real)
    pred, real = pred[mask], real[mask]
    points: list[CapacityPoint] = []
    for p in participations:
        impact = impact_coef * np.sqrt(p) * 1e-4  # return units
        spread = spread_bps * 1e-4
        pos = np.sign(pred)
        gross = pos * real
        net = gross - spread - impact
        sr = sharpe_ratio(net, periods_per_year=1.0) * np.sqrt(len(net))  # sample SR
        # scale to comparable
        sr = float(net.mean() / (net.std() + 1e-12) * np.sqrt(max(len(net), 1)))
        nic = information_coefficient(pred, net)
        points.append(
            CapacityPoint(
                participation=p,
                sharpe=sr,
                net_ic=nic,
                avg_impact_bps=float(impact * 1e4),
            )
        )
    best = max(points, key=lambda x: x.sharpe)
    be = next((pt.participation for pt in points if pt.sharpe <= 0), points[-1].participation)
    return CapacityCurve(points=points, optimal_participation=best.participation, breakeven_participation=be)


@dataclass
class CostSensitivity:
    costs_bps: list[float]
    sharpes: list[float]
    breakeven_bps: float

    def as_dict(self) -> dict:
        return {
            "costs_bps": self.costs_bps,
            "sharpes": self.sharpes,
            "breakeven_bps": self.breakeven_bps,
        }


def cost_sensitivity(
    pred: np.ndarray,
    real: np.ndarray,
    costs_bps: list[float] | None = None,
) -> CostSensitivity:
    costs_bps = costs_bps or [0.0, 0.5, 1.0, 2.0, 3.0, 5.0, 8.0, 10.0]
    pred, real = np.asarray(pred, float), np.asarray(real, float)
    mask = np.isfinite(pred) & np.isfinite(real)
    pred, real = pred[mask], real[mask]
    sharpes = []
    for c in costs_bps:
        cost = c * 1e-4
        pos = np.sign(pred)
        # turnover proxy: position change
        turn = np.abs(np.diff(pos, prepend=0))
        net = pos * real - cost * turn
        sr = float(net.mean() / (net.std() + 1e-12) * np.sqrt(len(net)))
        sharpes.append(sr)
    be = next((c for c, s in zip(costs_bps, sharpes) if s <= 0), costs_bps[-1])
    return CostSensitivity(costs_bps=costs_bps, sharpes=sharpes, breakeven_bps=float(be))
