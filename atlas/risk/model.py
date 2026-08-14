"""Dynamic covariance, factor risk, and scenario engines."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class FactorRiskModel:
    """
    r_t = B_t f_t + ε_t
    Σ_t = B Σ_f Bᵀ + D
    """

    loadings: np.ndarray  # (N, K)
    factor_cov: np.ndarray  # (K, K)
    idiosyncratic: np.ndarray  # (N,) variances
    factor_names: list[str] = field(default_factory=list)

    def covariance(self) -> np.ndarray:
        b, sf, d = self.loadings, self.factor_cov, self.idiosyncratic
        return b @ sf @ b.T + np.diag(d)

    def exposures(self, weights: np.ndarray) -> np.ndarray:
        return self.loadings.T @ weights

    @classmethod
    def from_returns(
        cls,
        returns: np.ndarray,
        n_factors: int = 3,
        factor_names: list[str] | None = None,
    ) -> FactorRiskModel:
        """PCA statistical factor model with diagonal residual D."""
        t, n = returns.shape
        x = returns - returns.mean(axis=0, keepdims=True)
        cov = np.cov(x, rowvar=False)
        eigvals, eigvecs = np.linalg.eigh(cov)
        idx = np.argsort(eigvals)[::-1]
        k = min(n_factors, n)
        loadings = eigvecs[:, idx[:k]] * np.sqrt(np.maximum(eigvals[idx[:k]], 1e-12))
        factor_scores = x @ loadings
        sf = np.cov(factor_scores, rowvar=False)
        if sf.ndim == 0:
            sf = np.array([[float(sf)]])
        recon = (loadings @ factor_scores.T).T
        resid = x - recon
        d = np.maximum(resid.var(axis=0), 1e-10)
        names = factor_names or [f"PC{i+1}" for i in range(k)]
        return cls(loadings=loadings, factor_cov=sf, idiosyncratic=d, factor_names=names)


@dataclass
class ScenarioEngine:
    """Generate return scenarios for CVaR / stress."""

    n_scenarios: int = 500
    seed: int = 0

    def historical_bootstrap(self, returns: np.ndarray) -> np.ndarray:
        rng = np.random.default_rng(self.seed)
        idx = rng.integers(0, len(returns), size=self.n_scenarios)
        return returns[idx]

    def monte_carlo(self, mu: np.ndarray, sigma: np.ndarray) -> np.ndarray:
        rng = np.random.default_rng(self.seed)
        return rng.multivariate_normal(mu, sigma, size=self.n_scenarios)

    def stress(
        self,
        base: np.ndarray,
        market_shock: float = -0.08,
        vol_mult: float = 2.0,
        liquidity_mult: float = 0.25,
    ) -> dict[str, np.ndarray]:
        """Named stress scenarios (row vectors over assets)."""
        n = base.shape[1] if base.ndim == 2 else len(base)
        market = np.full(n, market_shock)
        high_vol = base.std(axis=0) * vol_mult if base.ndim == 2 else np.full(n, 0.05 * vol_mult)
        liq = np.full(n, -0.03 / max(liquidity_mult, 1e-6) * 0.25)
        return {
            "spy_down_8": market,
            "vol_x2": -high_vol,
            "liquidity_crunch": liq,
            "sector_shock": np.full(n, -0.12),
        }


@dataclass
class RiskModel:
    """Unified risk view consumed by the portfolio optimizer."""

    symbols: list[str]
    covariance: np.ndarray
    factor_model: FactorRiskModel | None = None
    scenarios: np.ndarray | None = None
    stress: dict[str, np.ndarray] = field(default_factory=dict)
    liquidity_adv: np.ndarray | None = None  # ADV per symbol

    @classmethod
    def build(
        cls,
        symbols: list[str],
        returns: np.ndarray,
        n_factors: int = 3,
        n_scenarios: int = 500,
    ) -> RiskModel:
        fm = FactorRiskModel.from_returns(returns, n_factors=n_factors)
        cov = fm.covariance()
        # Shrink mildly toward diagonal
        cov = 0.8 * cov + 0.2 * np.diag(np.diag(cov))
        scen = ScenarioEngine(n_scenarios=n_scenarios).historical_bootstrap(returns)
        stress = ScenarioEngine().stress(returns)
        adv = np.full(len(symbols), 1e6)
        return cls(
            symbols=symbols,
            covariance=cov,
            factor_model=fm,
            scenarios=scen,
            stress=stress,
            liquidity_adv=adv,
        )
