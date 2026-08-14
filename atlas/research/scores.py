"""Frontier scores — proper scoring, conditional tests, generalization bounds.

Novel committee metrics beyond IC / DM / CRPS:

  Giacomini–White CPA     conditional predictive ability (not just unconditional DM)
  Vuong closeness         non-nested Gaussian log-likelihood ratio
  PAC-Bayes IC bound      McAllester-style lower bound on expected IC
  Energy distance         Székely–Rizzo forecast vs residual energy
  Wasserstein-1 skill     earth-mover skill vs climatology
  PIT uniformity          Diebold–Gunther–Tay Kolmogorov–Smirnov
  Winkler interval        proper interval score at 90%
  Dawid–Sebastiani        log σ² + z²  (Gaussian proper score)
  Spherical score         density / ||p||₂
  Harvey–Liu–Zhu minBTR   trials needed to explain the t-stat by luck
  Kendall τ               rank concordance (robust IC)
  Murphy Brier split      reliability vs resolution
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy import stats

from atlas.research.metrics import _finite, _finite_pair, brier_score
from atlas.research.stats import information_coefficient


@dataclass
class FrontierScores:
    gw_tstat: float = 0.0
    gw_pvalue: float = 1.0
    vuong_z: float = 0.0
    vuong_p: float = 1.0
    pacbayes_ic: float = 0.0
    energy: float = 0.0
    w1_skill: float = 0.0
    pit_ks_p: float = 1.0
    winkler: float = 0.0
    dawid_sebastiani: float = 0.0
    spherical: float = 0.0
    min_btr: float = 0.0
    kendall_tau: float = 0.0
    murphy_resolution: float = 0.0
    murphy_reliability: float = 0.0

    def as_dict(self) -> dict:
        return asdict(self)

    def to_markdown(self) -> str:
        return "\n".join(
            [
                "Proper scores, conditional tests, and generalization bounds — the layer after DM/CRPS.",
                "",
                "| Metric | Value | Read |",
                "|---|---:|---|",
                f"| Giacomini–White t | {self.gw_tstat:.3f} | conditional PA vs zero; p={self.gw_pvalue:.2e} |",
                f"| Vuong z (vs lag-1) | {self.vuong_z:.3f} | non-nested LLR; p={self.vuong_p:.2e} |",
                f"| PAC-Bayes IC lower bound | **{self.pacbayes_ic:.4f}** | McAllester; survives complexity |",
                f"| Energy distance | {self.energy:.5f} | Székely–Rizzo residual energy |",
                f"| Wasserstein-1 skill | **{self.w1_skill:.3f}** | >0 beats climatology EMD |",
                f"| PIT KS p-value | {self.pit_ks_p:.3f} | Diebold–Gunther–Tay; high ⇒ calibrated |",
                f"| Winkler 90% interval | {self.winkler:.6f} | proper interval score (lower better) |",
                f"| Dawid–Sebastiani | {self.dawid_sebastiani:.3f} | log σ² + z² (lower better) |",
                f"| Spherical score | {self.spherical:.3f} | density / \\|p\\|₂ (higher better) |",
                f"| Harvey–Liu–Zhu minBTR | **{self.min_btr:.1f}** | trials luck would need to match t |",
                f"| Kendall τ | {self.kendall_tau:.4f} | rank concordance |",
                f"| Murphy resolution | {self.murphy_resolution:.4f} | Brier: sharpness of probabilities |",
                f"| Murphy reliability | {self.murphy_reliability:.4f} | Brier: calibration term (lower better) |",
            ]
        )


def giacomini_white(
    loss_a: np.ndarray,
    loss_b: np.ndarray,
    *,
    lags: int = 3,
) -> tuple[float, float]:
    """
    Giacomini–White (2006) conditional predictive ability.

    H0: E[d_t | ℱ_{t-1}] = 0 with d = L_b − L_a. Wald test of intercept + lag-d.
    Positive t ⇒ A better *conditionally*, not just on average.
    """
    d = _finite(np.asarray(loss_b, float) - np.asarray(loss_a, float))
    n = len(d)
    if n < 40:
        return 0.0, 1.0
    y = d[1:]
    X = np.column_stack([np.ones(len(y)), d[:-1]])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    # HAC of moment X'ε
    uX = resid[:, None] * X
    S = uX.T @ uX / len(y)
    L = min(lags, len(y) - 1)
    for k in range(1, L + 1):
        w = 1.0 - k / (L + 1)
        g = uX[k:].T @ uX[:-k] / len(y)
        S += w * (g + g.T)
    xtx = X.T @ X / len(y)
    try:
        vcov = np.linalg.pinv(xtx) @ S @ np.linalg.pinv(xtx) / len(y)
        # Wald on both coefficients
        wald = float(beta @ np.linalg.pinv(vcov) @ beta)
    except np.linalg.LinAlgError:
        return 0.0, 1.0
    pval = float(stats.chi2.sf(max(wald, 0.0), 2))
    t = float(beta[0] / np.sqrt(max(vcov[0, 0], 1e-18)))
    return t, pval


def vuong_test(pred: np.ndarray, real: np.ndarray, sigma: np.ndarray) -> tuple[float, float]:
    """Vuong (1989) vs lag-1 Gaussian: z > 0 ⇒ model closer to the truth."""
    p, r = _finite_pair(pred, real)
    n = len(p)
    if n < 30:
        return 0.0, 1.0
    sig = np.asarray(sigma, float).ravel()
    if len(sig) != n:
        sig = np.full(n, float(np.mean(sig)) if sig.size else float(r.std() or 1e-4))
    sig = np.maximum(sig, 1e-12)
    lag = np.r_[0.0, r[:-1]]
    sig0 = max(float(r.std()), 1e-12)
    ll_m = -0.5 * np.log(2 * np.pi) - np.log(sig) - 0.5 * ((r - p) / sig) ** 2
    ll_0 = -0.5 * np.log(2 * np.pi) - np.log(sig0) - 0.5 * ((r - lag) / sig0) ** 2
    m = ll_m - ll_0
    se = float(m.std(ddof=1) / np.sqrt(n))
    z = float(m.mean() / max(se, 1e-18))
    return z, float(2 * stats.norm.sf(abs(z)))


def pacbayes_ic_bound(pred: np.ndarray, real: np.ndarray, *, kl: float = 2.0, delta: float = 0.05) -> float:
    """
    McAllester PAC-Bayes: IC − √((KL + log(2√n/δ)) / (2n)).
    KL ≈ log(#experts) default 2 nats. Lower bound on expected IC.
    """
    p, r = _finite_pair(pred, real)
    n = len(p)
    if n < 20:
        return 0.0
    ic = information_coefficient(p, r)
    rad = np.sqrt((kl + np.log(2.0 * np.sqrt(n) / delta)) / (2.0 * n))
    return float(ic - rad)


def energy_distance(pred: np.ndarray, real: np.ndarray) -> float:
    """Energy distance between residual and a Gaussian match — 0 is well specified."""
    p, r = _finite_pair(pred, real)
    e = r - p
    if len(e) < 20:
        return 0.0
    # subsample for O(n²)
    if len(e) > 250:
        rng = np.random.default_rng(0)
        e = e[rng.choice(len(e), 250, replace=False)]
    g = np.random.default_rng(1).normal(e.mean(), e.std() + 1e-12, len(e))
    def _ed(a, b):
        return float(np.mean(np.abs(a[:, None] - b[None, :])))
    return float(2 * _ed(e, g) - _ed(e, e) - _ed(g, g))


def wasserstein_skill(pred: np.ndarray, real: np.ndarray) -> float:
    """1 − W1(pred, r) / W1(climatology, r). >0 beats the unconditional law."""
    p, r = _finite_pair(pred, real)
    if len(p) < 20:
        return 0.0
    ps, rs = np.sort(p), np.sort(r)
    clim = np.full_like(rs, r.mean())
    w_m = float(np.mean(np.abs(ps - rs)))
    w_c = float(np.mean(np.abs(np.sort(clim) - rs)))
    return float(1.0 - w_m / max(w_c, 1e-12))


def pit_ks_pvalue(pred: np.ndarray, real: np.ndarray, sigma: np.ndarray) -> float:
    """PIT of N(μ,σ²); KS test vs Uniform(0,1). High p ⇒ calibrated densities."""
    p, r = _finite_pair(pred, real)
    sig = np.asarray(sigma, float).ravel()
    if len(sig) != len(p):
        sig = np.full_like(p, float(np.mean(sig)) if sig.size else 1e-4)
    sig = np.maximum(sig, 1e-12)
    pit = stats.norm.cdf((r - p) / sig)
    pit = np.clip(pit, 1e-6, 1 - 1e-6)
    if len(pit) < 20:
        return 1.0
    return float(stats.kstest(pit, "uniform").pvalue)


def winkler_score(pred: np.ndarray, real: np.ndarray, sigma: np.ndarray, alpha: float = 0.1) -> float:
    """Winkler / interval score for (α/2, 1−α/2) Gaussian intervals. Lower better."""
    p, r = _finite_pair(pred, real)
    sig = np.asarray(sigma, float).ravel()
    if len(sig) != len(p):
        sig = np.full_like(p, float(np.mean(sig)) if sig.size else 1e-4)
    sig = np.maximum(sig, 1e-12)
    z = float(stats.norm.ppf(1 - alpha / 2))
    lo, hi = p - z * sig, p + z * sig
    width = hi - lo
    under = np.clip(lo - r, 0, None)
    over = np.clip(r - hi, 0, None)
    return float(np.mean(width + (2 / alpha) * (under + over)))


def dawid_sebastiani(pred: np.ndarray, real: np.ndarray, sigma: np.ndarray) -> float:
    p, r = _finite_pair(pred, real)
    sig = np.asarray(sigma, float).ravel()
    if len(sig) != len(p):
        sig = np.full_like(p, float(np.mean(sig)) if sig.size else 1e-4)
    sig = np.maximum(sig, 1e-12)
    z = (r - p) / sig
    return float(np.mean(np.log(sig**2) + z**2))


def spherical_score(pred: np.ndarray, real: np.ndarray, sigma: np.ndarray) -> float:
    """Gaussian spherical score φ(y)/‖φ‖₂. Higher better."""
    p, r = _finite_pair(pred, real)
    sig = np.asarray(sigma, float).ravel()
    if len(sig) != len(p):
        sig = np.full_like(p, float(np.mean(sig)) if sig.size else 1e-4)
    sig = np.maximum(sig, 1e-12)
    z = (r - p) / sig
    dens = stats.norm.pdf(z) / sig
    # ‖N(μ,σ²)‖₂ = (4πσ²)^{-1/4}
    nrm = (4 * np.pi * sig**2) ** -0.25
    return float(np.mean(dens / np.maximum(nrm, 1e-12)))


def harvey_liu_zhu_minbtr(tstat: float, n: int) -> float:
    """
    Harvey, Liu & Zhu (2016): min. bound of trials (minBTR).
    How many unreported tests would make this t-stat insignificant.
    """
    if n < 10 or abs(tstat) < 1e-9:
        return 0.0
    # Approximate: N such that deflated |t| = 1.96
    # t_defl ≈ t / √(1 + (N-1) * Var) with haircut; simplified:
    # minBTR ≈ exp(t²/2) / n  scaled — use closed form from HLZ appendix:
    # P(max of N t-stats > t) = 1 − Φ(t)^N ⇒ N = log(0.05) / log(Φ(t))
    phi = float(stats.norm.cdf(abs(tstat)))
    if phi >= 1.0 - 1e-15:
        return float(n * 1000)
    return float(np.log(0.05) / np.log(phi))


def kendall_tau(pred: np.ndarray, real: np.ndarray) -> float:
    p, r = _finite_pair(pred, real)
    if len(p) < 10:
        return 0.0
    if len(p) > 800:
        rng = np.random.default_rng(0)
        idx = rng.choice(len(p), 800, replace=False)
        p, r = p[idx], r[idx]
    return float(stats.kendalltau(p, r).statistic)


def murphy_brier_decomposition(
    prob_up: np.ndarray,
    realized_up: np.ndarray,
    n_bins: int = 8,
) -> tuple[float, float]:
    """Murphy (1973): BS = reliability − resolution + uncertainty. Return (res, rel)."""
    p = np.clip(np.asarray(prob_up, float).ravel(), 0, 1)
    y = np.asarray(realized_up, float).ravel()
    m = np.isfinite(p) & np.isfinite(y)
    p, y = p[m], y[m]
    if len(p) < n_bins * 5:
        return 0.0, 0.0
    ybar = float(y.mean())
    bins = np.linspace(0, 1, n_bins + 1)
    rel = res = 0.0
    for i in range(n_bins):
        sel = (p >= bins[i]) & (p < bins[i + 1] if i < n_bins - 1 else p <= bins[i + 1])
        nk = int(sel.sum())
        if nk == 0:
            continue
        pk, yk = float(p[sel].mean()), float(y[sel].mean())
        rel += nk * (pk - yk) ** 2
        res += nk * (yk - ybar) ** 2
    n = len(p)
    return float(res / n), float(rel / n)


def compute_frontier_scores(
    pred: np.ndarray,
    real: np.ndarray,
    *,
    sigma: np.ndarray | None = None,
    ic_tstat: float = 0.0,
) -> FrontierScores:
    p, r = _finite_pair(pred, real)
    s = FrontierScores()
    if len(p) < 30:
        return s
    sig = np.asarray(sigma if sigma is not None else (np.std(r - p) + 1e-6), float).ravel()
    if len(sig) != len(p):
        sig = np.full_like(p, float(np.mean(sig)) if sig.size else 1e-4)
    loss_m = (p - r) ** 2
    loss_0 = r**2
    s.gw_tstat, s.gw_pvalue = giacomini_white(loss_m, loss_0)
    s.vuong_z, s.vuong_p = vuong_test(p, r, sig)
    s.pacbayes_ic = pacbayes_ic_bound(p, r)
    s.energy = energy_distance(p, r)
    s.w1_skill = wasserstein_skill(p, r)
    s.pit_ks_p = pit_ks_pvalue(p, r, sig)
    s.winkler = winkler_score(p, r, sig)
    s.dawid_sebastiani = dawid_sebastiani(p, r, sig)
    s.spherical = spherical_score(p, r, sig)
    s.min_btr = harvey_liu_zhu_minbtr(ic_tstat if ic_tstat else information_coefficient(p, r) * np.sqrt(len(p)), len(p))
    s.kendall_tau = kendall_tau(p, r)
    prob = stats.norm.cdf(p / np.maximum(sig, 1e-8))
    s.murphy_resolution, s.murphy_reliability = murphy_brier_decomposition(prob, (r > 0).astype(float))
    return s
