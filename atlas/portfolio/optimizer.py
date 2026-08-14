"""Portfolio construction: mean-variance, robust DRO, CVaR."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import minimize


@dataclass
class PortfolioConstraints:
    market_neutral: bool = True
    max_leverage: float = 2.0
    max_position: float = 0.1
    factor_loadings: np.ndarray | None = None  # (N, K)
    max_factor_exposure: float = 0.05


@dataclass
class TransactionCostModel:
    """C(Δw) = cᵀ|Δw| + Δwᵀ Λ Δw."""

    linear_bps: float = 1.0
    impact_coef: float = 0.1

    def cost(self, delta_w: np.ndarray) -> float:
        linear = (self.linear_bps / 1e4) * np.abs(delta_w).sum()
        impact = float(delta_w @ (self.impact_coef * delta_w))
        return linear + impact


@dataclass
class PortfolioResult:
    weights: np.ndarray
    expected_return: float
    variance: float
    cvar: float | None
    turnover: float
    cost: float
    status: str


@dataclass
class PortfolioOptimizer:
    """
    Solve:

        max_w  μᵀw − (λ/2) wᵀΣw − γ C(w − w_{t-1})

    with optional ellipsoidal robustification and CVaR.
    """

    risk_aversion: float = 1.0
    cost_aversion: float = 1.0
    robust_radius: float = 0.0
    cvar_alpha: float = 0.99
    cvar_weight: float = 0.0
    constraints: PortfolioConstraints = field(default_factory=PortfolioConstraints)
    tcost: TransactionCostModel = field(default_factory=TransactionCostModel)

    def optimize(
        self,
        mu: np.ndarray,
        sigma: np.ndarray,
        w_prev: np.ndarray | None = None,
        scenarios: np.ndarray | None = None,
    ) -> PortfolioResult:
        mu = np.asarray(mu, dtype=np.float64)
        sigma = np.asarray(sigma, dtype=np.float64)
        n = len(mu)
        if w_prev is None:
            w_prev = np.zeros(n)
        if sigma.ndim == 1:
            sigma = np.diag(sigma**2)

        # Ensure PSD
        sigma = 0.5 * (sigma + sigma.T)
        eigvals, eigvecs = np.linalg.eigh(sigma)
        eigvals = np.maximum(eigvals, 1e-10)
        sigma = eigvecs @ np.diag(eigvals) @ eigvecs.T

        # Uncertainty ellipsoid matrix S ≈ diag of prediction variance
        S = np.diag(np.diag(sigma))

        bounds = [(-self.constraints.max_position, self.constraints.max_position) for _ in range(n)]

        def objective(w: np.ndarray) -> float:
            ret = float(mu @ w)
            if self.robust_radius > 0:
                ret -= self.robust_radius * float(np.sqrt(max(w @ S @ w, 0.0)))
            risk = 0.5 * self.risk_aversion * float(w @ sigma @ w)
            delta = w - w_prev
            cost = self.cost_aversion * self.tcost.cost(delta)
            cvar_pen = 0.0
            if self.cvar_weight > 0 and scenarios is not None:
                cvar_pen = self.cvar_weight * self._cvar(-scenarios @ w, self.cvar_alpha)
            return -(ret - risk - cost - cvar_pen)

        cons = []
        if self.constraints.market_neutral:
            cons.append({"type": "eq", "fun": lambda w: float(np.sum(w))})
        cons.append(
            {
                "type": "ineq",
                "fun": lambda w: self.constraints.max_leverage - float(np.sum(np.abs(w))),
            }
        )
        if self.constraints.factor_loadings is not None:
            B = self.constraints.factor_loadings

            def factor_cons(w: np.ndarray, k: int = 0) -> float:
                expos = B.T @ w
                return self.constraints.max_factor_exposure - abs(float(expos[k]))

            for k in range(B.shape[1]):
                cons.append({"type": "ineq", "fun": lambda w, k=k: factor_cons(w, k)})

        x0 = w_prev.copy()
        if self.constraints.market_neutral and abs(x0.sum()) > 1e-8:
            x0 -= x0.mean()

        res = minimize(
            objective,
            x0,
            method="SLSQP",
            bounds=bounds,
            constraints=cons,
            options={"maxiter": 500, "ftol": 1e-10},
        )
        w = res.x
        delta = w - w_prev
        var = float(w @ sigma @ w)
        cvar = None
        if scenarios is not None:
            cvar = self._cvar(-scenarios @ w, self.cvar_alpha)

        return PortfolioResult(
            weights=w,
            expected_return=float(mu @ w),
            variance=var,
            cvar=cvar,
            turnover=float(np.abs(delta).sum()),
            cost=self.tcost.cost(delta),
            status="ok" if res.success else f"failed:{res.message}",
        )

    @staticmethod
    def _cvar(losses: np.ndarray, alpha: float) -> float:
        """
        Rockafellar–Uryasev:

            CVaR_α = min_ξ  ξ + 1/((1-α)N) Σ (L_i − ξ)+
        """
        losses = np.asarray(losses, dtype=np.float64)
        n = len(losses)
        if n == 0:
            return 0.0

        def obj(xi: np.ndarray) -> float:
            x = float(xi[0])
            return x + np.maximum(losses - x, 0.0).sum() / ((1 - alpha) * n)

        res = minimize(obj, np.array([np.quantile(losses, alpha)]), method="Nelder-Mead")
        return float(res.fun)

    @staticmethod
    def shrink_covariance(returns: np.ndarray, intensity: float = 0.2) -> np.ndarray:
        """Ledoit–Wolf-style shrinkage toward diagonal."""
        t, n = returns.shape
        sample = np.cov(returns, rowvar=False)
        if n == 1:
            return sample.reshape(1, 1)
        target = np.diag(np.diag(sample))
        return (1 - intensity) * sample + intensity * target
