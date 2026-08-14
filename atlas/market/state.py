"""Market state engine: LOB features + regime + latent summary."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from atlas.core.types import Regime, Side
from atlas.market.hawkes import HawkesProcess
from atlas.market.lob import LimitOrderBook, OrderFlowTracker


REGIME_LIST = list(Regime)


@dataclass
class MarketState:
    """Snapshot of inferred market state at time t."""

    timestamp_ns: int
    mid: float
    spread: float
    microprice: float
    imbalance: dict[int, float]
    ofi: float
    volatility: float
    liquidity: float
    hawkes_intensity: np.ndarray
    bid_depletion_prob: float
    regime_probs: np.ndarray
    feature_vector: np.ndarray
    latent: np.ndarray | None = None

    @property
    def regime(self) -> Regime:
        return REGIME_LIST[int(np.argmax(self.regime_probs))]

    @property
    def confidence(self) -> float:
        return float(np.max(self.regime_probs))


@dataclass
class RegimeHMM:
    """
    Gaussian HMM over microstructure features for regime inference.

        P(Z_t | Z_{t-1}) = A
        X_t | Z_t = k ~ N(μ_k, Σ_k)
    """

    n_regimes: int = 6
    n_features: int = 6
    transition: np.ndarray = field(default_factory=lambda: np.eye(6))
    means: np.ndarray = field(default_factory=lambda: np.zeros((6, 6)))
    covs: np.ndarray = field(default_factory=lambda: np.stack([np.eye(6)] * 6))
    prior: np.ndarray = field(default_factory=lambda: np.ones(6) / 6)
    belief: np.ndarray = field(default_factory=lambda: np.ones(6) / 6)

    def __post_init__(self) -> None:
        self.transition = np.asarray(self.transition, dtype=np.float64)
        self.means = np.asarray(self.means, dtype=np.float64)
        self.covs = np.asarray(self.covs, dtype=np.float64)
        self.prior = np.asarray(self.prior, dtype=np.float64)
        self.belief = self.prior.copy()

    @classmethod
    def default(cls) -> RegimeHMM:
        n = 6
        # Mild persistence
        A = 0.85 * np.eye(n) + 0.15 / (n - 1) * (1 - np.eye(n))
        means = np.array(
            [
                [0.0, 0.01, 0.0, 0.001, 0.5, 0.3],   # low_vol
                [0.002, 0.02, 0.3, 0.01, 0.6, 0.4],  # trending
                [-0.001, 0.015, -0.2, 0.005, 0.5, 0.5],  # mean_reverting
                [0.0, 0.05, 0.0, 0.02, 0.2, 0.7],   # liquidity_shock
                [0.0, 0.04, 0.1, 0.03, 0.4, 0.5],   # high_vol
                [0.0, 0.08, 0.0, 0.05, 0.15, 0.9],  # crisis
            ]
        )
        covs = np.stack([np.diag([1e-6, 1e-4, 0.05, 1e-5, 0.05, 0.05]) for _ in range(n)])
        return cls(transition=A, means=means, covs=covs)

    def _emission_loglik(self, x: np.ndarray) -> np.ndarray:
        ll = np.zeros(self.n_regimes)
        for k in range(self.n_regimes):
            diff = x - self.means[k]
            cov = self.covs[k]
            try:
                sign, logdet = np.linalg.slogdet(cov)
                if sign <= 0:
                    ll[k] = -1e6
                    continue
                inv = np.linalg.solve(cov, diff)
                ll[k] = -0.5 * (logdet + diff @ inv + self.n_features * np.log(2 * np.pi))
            except np.linalg.LinAlgError:
                ll[k] = -1e6
        return ll

    def update(self, x: np.ndarray) -> np.ndarray:
        """Bayesian filter step; returns posterior P(Z_t | X_{1:t})."""
        predict = self.transition.T @ self.belief
        ll = self._emission_loglik(x)
        # Numerically stable softmax of log(predict) + ll
        log_post = np.log(predict + 1e-15) + ll
        log_post -= log_post.max()
        post = np.exp(log_post)
        post /= post.sum()
        self.belief = post
        return post.copy()


@dataclass
class MarketStateEngine:
    """
    Multimodal market-state encoder (classical + latent projection).

    Produces MarketState from LOB + order flow + Hawkes + regime HMM.
    Neural heads (Transformer / GNN) plug in via `latent_encoder`.
    """

    book_depth: int = 10
    ofi_tracker: OrderFlowTracker = field(default_factory=OrderFlowTracker)
    hawkes: HawkesProcess = field(default_factory=HawkesProcess.calibrated_demo)
    regime_model: RegimeHMM = field(default_factory=RegimeHMM.default)
    returns_buffer: list[float] = field(default_factory=list)
    _last_mid: float | None = None
    _hawkes_t: float = 0.0

    def update(self, book: LimitOrderBook, ofi: float | None = None) -> MarketState:
        mid = book.mid() or 0.0
        spread = book.spread() or 0.0
        micro = book.microprice() or mid
        imb = book.depth_imbalances()
        if ofi is None:
            ofi = self.ofi_tracker.update(book)

        ret = 0.0
        if self._last_mid and self._last_mid > 0:
            ret = np.log(mid / self._last_mid)
            self.returns_buffer.append(ret)
            if len(self.returns_buffer) > 100:
                self.returns_buffer.pop(0)
        self._last_mid = mid

        vol = float(np.std(self.returns_buffer)) if len(self.returns_buffer) > 2 else 0.0
        liquidity = book.total_depth(Side.BUY) + book.total_depth(Side.SELL)

        # Advance Hawkes clock in seconds
        dt = max((book.timestamp_ns - getattr(self, "_last_ts", book.timestamp_ns)) / 1e9, 1e-6)
        self._last_ts = book.timestamp_ns
        self._hawkes_t += dt
        # Map OFI sign to buy/sell market order excitation
        if ofi > 0:
            self.hawkes.record(0, self._hawkes_t)
        elif ofi < 0:
            self.hawkes.record(1, self._hawkes_t)

        intensity = self.hawkes.intensity(self._hawkes_t)
        deplete = self.hawkes.bid_depletion_prob(self._hawkes_t)

        obs = np.array(
            [
                ret,
                spread / max(mid, 1e-8),
                imb.get(1, 0.0),
                vol,
                min(liquidity / 1e4, 1.0),
                abs(ofi) / 100.0,
            ],
            dtype=np.float64,
        )
        regime_probs = self.regime_model.update(obs)

        feats = np.concatenate(
            [
                book.feature_vector(),
                [
                    mid,
                    spread,
                    micro,
                    ofi,
                    vol,
                    liquidity,
                    deplete,
                    *imb.values(),
                    *intensity,
                    *regime_probs,
                ],
            ]
        )

        return MarketState(
            timestamp_ns=book.timestamp_ns,
            mid=mid,
            spread=spread,
            microprice=micro,
            imbalance=imb,
            ofi=ofi,
            volatility=vol,
            liquidity=liquidity,
            hawkes_intensity=intensity,
            bid_depletion_prob=deplete,
            regime_probs=regime_probs,
            feature_vector=feats,
        )
