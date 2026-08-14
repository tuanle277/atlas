"""Drift detection and monitoring metrics."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class DriftMonitor:
    """Compare P_train(X) vs P_live(X) via PSI / KS."""

    train_ref: dict[str, np.ndarray] = field(default_factory=dict)
    live_buf: dict[str, list[float]] = field(default_factory=dict)
    window: int = 500

    def set_reference(self, name: str, values: np.ndarray) -> None:
        self.train_ref[name] = np.asarray(values, dtype=np.float64)

    def observe(self, name: str, value: float) -> None:
        buf = self.live_buf.setdefault(name, [])
        buf.append(value)
        if len(buf) > self.window:
            buf.pop(0)

    def psi(self, name: str, bins: int = 10) -> float:
        if name not in self.train_ref or name not in self.live_buf or len(self.live_buf[name]) < 20:
            return 0.0
        ref = self.train_ref[name]
        live = np.asarray(self.live_buf[name])
        qs = np.linspace(0, 100, bins + 1)
        edges = np.unique(np.percentile(ref, qs))
        if len(edges) < 3:
            return 0.0
        e_ref, _ = np.histogram(ref, bins=edges)
        e_live, _ = np.histogram(live, bins=edges)
        p = e_ref / max(e_ref.sum(), 1)
        q = e_live / max(e_live.sum(), 1)
        p = np.clip(p, 1e-6, None)
        q = np.clip(q, 1e-6, None)
        return float(np.sum((q - p) * np.log(q / p)))

    def ks(self, name: str) -> float:
        if name not in self.train_ref or name not in self.live_buf:
            return 0.0
        from scipy.stats import ks_2samp

        return float(ks_2samp(self.train_ref[name], self.live_buf[name]).statistic)


@dataclass
class MonitorSnapshot:
    pnl: float = 0.0
    gross: float = 0.0
    net: float = 0.0
    beta: float = 0.0
    var: float = 0.0
    drawdown: float = 0.0
    ic: float = 0.0
    fill_rate: float = 0.0
    avg_impact_bps: float = 0.0
    reject_rate: float = 0.0
    alerts: list[str] = field(default_factory=list)


@dataclass
class AtlasMonitor:
    drift: DriftMonitor = field(default_factory=DriftMonitor)
    snapshot: MonitorSnapshot = field(default_factory=MonitorSnapshot)
    rolling_ic: list[float] = field(default_factory=list)

    def update(self, **kwargs: float) -> MonitorSnapshot:
        for k, v in kwargs.items():
            if hasattr(self.snapshot, k):
                setattr(self.snapshot, k, v)
        return self.snapshot
