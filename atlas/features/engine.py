"""Feature / microstructure engine and label generation."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from atlas.core.types import DEFAULT_HORIZONS, Horizon
from atlas.market.lob import LimitOrderBook
from atlas.market.state import MarketState


HORIZON_NS: dict[str, int] = {
    "100ms": 100_000_000,
    "1s": 1_000_000_000,
    "5s": 5_000_000_000,
    "10s": 10_000_000_000,
    "30s": 30_000_000_000,
    "1min": 60_000_000_000,
    "5min": 300_000_000_000,
    "30m": 1_800_000_000_000,
    "1h": 3_600_000_000_000,
    "1d": 86_400_000_000_000,
}


@dataclass
class FeatureVector:
    """X_t = [LOB, trade, vol, liquidity, factor, crossasset]."""

    timestamp_ns: int
    symbol: str
    values: dict[str, float]
    availability_time_ns: int  # point-in-time: when feature was knowable

    def as_array(self, keys: list[str] | None = None) -> np.ndarray:
        keys = keys or sorted(self.values)
        return np.array([self.values[k] for k in keys], dtype=np.float64)


@dataclass
class MicrostructureFeatureEngine:
    """Compute microstructure + technical features from MarketState / book."""

    depths: tuple[int, ...] = (1, 2, 5, 10, 20)
    _mids: list[float] = field(default_factory=list)

    def compute(self, state: MarketState, book: LimitOrderBook, symbol: str = "ASSET") -> FeatureVector:
        mid = state.mid
        self._mids.append(mid)
        if len(self._mids) > 500:
            self._mids.pop(0)

        rel_spread = state.spread / mid if mid > 0 else 0.0
        micro_dev = (state.microprice - mid) / mid if mid > 0 else 0.0
        depth_slope_bid = self._slope([b.size for b in book.bids[:10]])
        depth_slope_ask = self._slope([a.size for a in book.asks[:10]])

        # Short momentum / reversal from mid path
        mom_1 = 0.0
        rev_1 = 0.0
        if len(self._mids) >= 20 and self._mids[-20] > 0:
            mom_1 = np.log(self._mids[-1] / self._mids[-20])
            rev_1 = -mom_1

        values: dict[str, float] = {
            "spread": state.spread,
            "relative_spread": rel_spread,
            "microprice_deviation": micro_dev,
            "ofi": state.ofi,
            "realized_vol": state.volatility,
            "liquidity": state.liquidity,
            "bid_depletion_prob": state.bid_depletion_prob,
            "depth_slope_bid": depth_slope_bid,
            "depth_slope_ask": depth_slope_ask,
            "short_momentum": float(mom_1),
            "short_reversal": float(rev_1),
            "vwap_deviation": micro_dev,  # proxy until trade VWAP wired
        }
        for k, v in state.imbalance.items():
            values[f"imbalance_{k}"] = v
        for i, lam in enumerate(state.hawkes_intensity):
            values[f"hawkes_{i}"] = float(lam)
        for i, p in enumerate(state.regime_probs):
            values[f"regime_{i}"] = float(p)

        return FeatureVector(
            timestamp_ns=state.timestamp_ns,
            symbol=symbol,
            values=values,
            availability_time_ns=state.timestamp_ns,
        )

    @staticmethod
    def _slope(sizes: list[float]) -> float:
        if len(sizes) < 2:
            return 0.0
        x = np.arange(len(sizes), dtype=np.float64)
        y = np.asarray(sizes, dtype=np.float64)
        return float(np.polyfit(x, y, 1)[0])


@dataclass
class LabelEngine:
    """Multi-horizon distributional labels — not binary up/down."""

    horizons: tuple[str, ...] = ("100ms", "1s", "10s", "1min", "5min", "1h", "1d")
    quantiles: tuple[float, ...] = (0.05, 0.25, 0.5, 0.75, 0.95)

    def forward_returns(self, mids: np.ndarray, timestamps_ns: np.ndarray) -> dict[str, np.ndarray]:
        """
        For each t, compute log(m_{t+h}/m_t) using the first mid at or after t+h.
        Returns dict horizon -> array (nan where unavailable).
        """
        n = len(mids)
        out: dict[str, np.ndarray] = {}
        for h in self.horizons:
            h_ns = HORIZON_NS.get(h, HORIZON_NS["1min"])
            labels = np.full(n, np.nan)
            j = 0
            for i in range(n):
                target = timestamps_ns[i] + h_ns
                while j < n and timestamps_ns[j] < target:
                    j += 1
                if j < n and mids[i] > 0 and mids[j] > 0:
                    labels[i] = np.log(mids[j] / mids[i])
            out[h] = labels
        return out

    def quantile_targets(self, returns: np.ndarray) -> dict[float, float]:
        clean = returns[np.isfinite(returns)]
        if len(clean) == 0:
            return {q: 0.0 for q in self.quantiles}
        return {q: float(np.quantile(clean, q)) for q in self.quantiles}
