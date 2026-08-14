"""Walk-forward validation and P&L attribution."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class WalkForwardSplit:
    train_start: int
    train_end: int
    val_start: int
    val_end: int
    test_start: int
    test_end: int


@dataclass
class WalkForwardCV:
    """
    Expanding/rolling walk-forward splits. Never shuffle time series.

        Train_{1:t} → Val_{t+1:t+h} → Test_{t+h+1:t+2h}
    """

    train_size: int
    val_size: int
    test_size: int
    step: int | None = None
    expanding: bool = True

    def split(self, n: int) -> list[WalkForwardSplit]:
        step = self.step or self.test_size
        splits: list[WalkForwardSplit] = []
        train_end = self.train_size
        while True:
            val_start = train_end
            val_end = val_start + self.val_size
            test_start = val_end
            test_end = test_start + self.test_size
            if test_end > n:
                break
            train_start = 0 if self.expanding else train_end - self.train_size
            splits.append(
                WalkForwardSplit(train_start, train_end, val_start, val_end, test_start, test_end)
            )
            train_end += step
        return splits


@dataclass
class PnLAttribution:
    alpha: float = 0.0
    beta: float = 0.0
    spread: float = 0.0
    impact: float = 0.0
    fees: float = 0.0
    borrow: float = 0.0
    funding: float = 0.0

    @property
    def net(self) -> float:
        return (
            self.alpha
            + self.beta
            - self.spread
            - self.impact
            - self.fees
            - self.borrow
            - self.funding
        )

    def as_dict(self) -> dict[str, float]:
        return {
            "alpha": self.alpha,
            "beta": self.beta,
            "spread": self.spread,
            "impact": self.impact,
            "fees": self.fees,
            "borrow": self.borrow,
            "funding": self.funding,
            "net": self.net,
        }


@dataclass
class PerformanceReport:
    sharpe: float
    sortino: float
    max_drawdown: float
    cvar_99: float
    turnover: float
    hit_rate: float
    information_coefficient: float
    implementation_shortfall: float
    total_pnl: float
    attribution: PnLAttribution
    extras: dict[str, float] = field(default_factory=dict)


def compute_metrics(
    returns: np.ndarray,
    predictions: np.ndarray | None = None,
    realized: np.ndarray | None = None,
    turnover: float = 0.0,
    is_cost: float = 0.0,
    attribution: PnLAttribution | None = None,
    periods_per_year: float = 252.0,
) -> PerformanceReport:
    returns = np.asarray(returns, dtype=np.float64)
    mu = returns.mean()
    sigma = returns.std(ddof=1) if len(returns) > 1 else 1e-12
    downside = returns[returns < 0]
    down_sigma = downside.std(ddof=1) if len(downside) > 1 else 1e-12
    sharpe = float(np.sqrt(periods_per_year) * mu / max(sigma, 1e-12))
    sortino = float(np.sqrt(periods_per_year) * mu / max(down_sigma, 1e-12))
    equity = np.cumsum(returns)
    peak = np.maximum.accumulate(equity)
    dd = (peak - equity)
    max_dd = float(dd.max()) if len(dd) else 0.0
    # CVaR of losses
    losses = -returns
    q = np.quantile(losses, 0.99) if len(losses) else 0.0
    cvar = float(losses[losses >= q].mean()) if np.any(losses >= q) else float(q)

    hit = 0.0
    ic = 0.0
    if predictions is not None and realized is not None and len(predictions) == len(realized):
        hit = float(np.mean(np.sign(predictions) == np.sign(realized)))
        if len(predictions) > 2:
            ic = float(np.corrcoef(predictions, realized)[0, 1])
            if np.isnan(ic):
                ic = 0.0

    return PerformanceReport(
        sharpe=sharpe,
        sortino=sortino,
        max_drawdown=max_dd,
        cvar_99=cvar,
        turnover=turnover,
        hit_rate=hit,
        information_coefficient=ic,
        implementation_shortfall=is_cost,
        total_pnl=float(returns.sum()),
        attribution=attribution or PnLAttribution(alpha=float(returns.sum())),
    )


def point_in_time_join(
    events: pd.DataFrame,
    features: pd.DataFrame,
    event_ts: str = "timestamp",
    feature_ts: str = "timestamp",
) -> pd.DataFrame:
    """
    As-of / point-in-time join: each event only sees features with ts <= event ts.
    Prevents look-ahead leakage.
    """
    e = events.sort_values(event_ts)
    f = features.sort_values(feature_ts)
    return pd.merge_asof(e, f, left_on=event_ts, right_on=feature_ts, direction="backward")
