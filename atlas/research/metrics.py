"""Desk-grade metric battery.

What a PM / research committee actually asks after IC and Sharpe:

  Grinold–Kahn FLAM     IR ≈ IC × √breadth × TC
  HAC t-stat on IC      Newey–West, overlapping labels
  Diebold–Mariano       vs naive / lag-1 (HLN small-sample)
  Clark–West            nested MSPE vs zero forecast
  SPA / MCS / White RC  Hansen SPA, model confidence set, reality check
  CRPS / CRPSS / Brier  distributional + probabilistic skill
  Quantile buckets      monotonicity of predicted vs realized
  PT / ROC-AUC          Pesaran–Timmermann directional accuracy
  Campbell–Thompson R²  OOS R² vs historical mean
  ICIR / partial IC     rolling IC stability; skill net of lagged returns
  Distance correlation  nonlinear dependence (Székely)
  Tail battery          Sortino, Calmar, Omega, CVaR, Rachev, Ulcer, K-ratio
  CS vs TS IC           cross-sectional vs time-series skill
  Ljung–Box / VR / H    stale-alpha, Lo–MacKinlay, Hurst
  Kelly fraction        growth-optimal sizing diagnostic
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
from scipy import stats

from atlas.research.stats import information_coefficient, rank_ic


def _finite_pair(pred: np.ndarray, real: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    p = np.asarray(pred, float).ravel()
    r = np.asarray(real, float).ravel()
    m = np.isfinite(p) & np.isfinite(r)
    return p[m], r[m]


def _finite(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, float).ravel()
    return x[np.isfinite(x)]


# ---------------------------------------------------------------------------
# Predictive skill
# ---------------------------------------------------------------------------


def ic_tstat_hac(pred: np.ndarray, real: np.ndarray, lags: int = 5) -> tuple[float, float, float]:
    """
    Newey–West HAC t-stat for the correlation (via Fisher-z of pairwise products).

    Returns (ic, t_stat, p_value).
    """
    p, r = _finite_pair(pred, real)
    n = len(p)
    if n < 10 or p.std() < 1e-15 or r.std() < 1e-15:
        return 0.0, 0.0, 1.0
    pz = (p - p.mean()) / p.std(ddof=1)
    rz = (r - r.mean()) / r.std(ddof=1)
    u = pz * rz  # E[u] = IC
    ic = float(u.mean())
    # HAC variance
    u0 = u - ic
    gamma0 = float(np.dot(u0, u0) / n)
    var = gamma0
    L = min(lags, n - 1)
    for k in range(1, L + 1):
        w = 1.0 - k / (L + 1)
        cov = float(np.dot(u0[k:], u0[:-k]) / n)
        var += 2.0 * w * cov
    se = np.sqrt(max(var, 1e-18) / n)
    t = ic / se
    pval = float(2 * stats.norm.sf(abs(t)))
    return ic, float(t), pval


def diebold_mariano(
    loss_a: np.ndarray,
    loss_b: np.ndarray,
    lags: int = 1,
) -> tuple[float, float]:
    """
    DM test: H0 equal predictive accuracy. Positive t ⇒ model A better (lower loss).
    Returns (t_stat, p_value).
    """
    d = _finite(np.asarray(loss_b, float) - np.asarray(loss_a, float))
    n = len(d)
    if n < 10:
        return 0.0, 1.0
    mu = float(d.mean())
    d0 = d - mu
    gamma0 = float(np.dot(d0, d0) / n)
    var = gamma0
    L = min(lags, n - 1)
    for k in range(1, L + 1):
        w = 1.0 - k / (L + 1)
        var += 2.0 * w * float(np.dot(d0[k:], d0[:-k]) / n)
    se = np.sqrt(max(var, 1e-18) / n)
    t = mu / se
    return float(t), float(2 * stats.norm.sf(abs(t)))


def spa_pvalue(
    losses_champion: np.ndarray,
    losses_benchmarks: list[np.ndarray],
    n_boot: int = 200,
    seed: int = 0,
) -> float:
    """
    Hansen SPA-lite: H0 = no alternative has lower expected loss than the champion.

    High p-value ⇒ fail to reject that the champion is best.
    d_{k,t} = L_champ,t − L_k,t ; H0: max_k E[d_k] ≤ 0.
    """
    rng = np.random.default_rng(seed)
    c = np.asarray(losses_champion, float)
    rel = []
    for b in losses_benchmarks:
        bb = np.asarray(b, float)
        n = min(len(c), len(bb))
        rel.append(c[:n] - bb[:n])
    if not rel:
        return 1.0
    R = np.vstack(rel)  # (K, n)
    K, n = R.shape
    dbar = R.mean(axis=1)
    t_obs = float(np.max(dbar))
    center = np.minimum(dbar, 0.0)
    boots = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boots[i] = float(np.max(R[:, idx].mean(axis=1) - center))
    return float(np.mean(boots >= t_obs))


def crps_gaussian(mu: np.ndarray, sigma: np.ndarray, y: np.ndarray) -> float:
    """Closed-form CRPS for N(μ, σ²) forecasts (Gneiting & Raftery)."""
    mu, y = _finite_pair(mu, y)
    sig = np.asarray(sigma, float).ravel()
    if len(sig) != len(mu):
        fill = float(np.nanmean(sig)) if sig.size and np.isfinite(sig).any() else 1e-4
        sig = np.full_like(mu, fill)
    sig = np.maximum(sig, 1e-12)
    z = (y - mu) / sig
    phi = stats.norm.pdf(z)
    Phi = stats.norm.cdf(z)
    crps = sig * (z * (2 * Phi - 1) + 2 * phi - 1.0 / np.sqrt(np.pi))
    return float(np.mean(crps))


def pinball_loss(y: np.ndarray, qhat: np.ndarray, tau: float) -> float:
    e = np.asarray(y, float) - np.asarray(qhat, float)
    m = np.isfinite(e)
    e = e[m]
    if len(e) == 0:
        return 0.0
    return float(np.mean(np.maximum(tau * e, (tau - 1.0) * e)))


def expected_calibration_error(
    prob_up: np.ndarray,
    realized_up: np.ndarray,
    n_bins: int = 10,
) -> float:
    p = np.clip(np.asarray(prob_up, float), 0, 1)
    y = np.asarray(realized_up, float)
    m = np.isfinite(p) & np.isfinite(y)
    p, y = p[m], y[m]
    if len(p) < n_bins:
        return 0.0
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        sel = (p >= bins[i]) & (p < bins[i + 1] if i < n_bins - 1 else p <= bins[i + 1])
        if sel.sum() == 0:
            continue
        ece += (sel.mean()) * abs(float(y[sel].mean()) - float(p[sel].mean()))
    return float(ece)


def quantile_bucket_table(pred: np.ndarray, real: np.ndarray, n_buckets: int = 5) -> list[dict]:
    """Mean realized return by predicted-quantile bucket — must be monotonic."""
    p, r = _finite_pair(pred, real)
    if len(p) < n_buckets * 5:
        return []
    qs = np.quantile(p, np.linspace(0, 1, n_buckets + 1))
    qs[0], qs[-1] = -np.inf, np.inf
    rows = []
    for i in range(n_buckets):
        sel = (p >= qs[i]) & (p < qs[i + 1] if i < n_buckets - 1 else p <= qs[i + 1])
        rows.append(
            {
                "bucket": i + 1,
                "n": int(sel.sum()),
                "mean_pred": float(p[sel].mean()) if sel.any() else 0.0,
                "mean_real": float(r[sel].mean()) if sel.any() else 0.0,
                "hit_rate": float(np.mean(np.sign(p[sel]) == np.sign(r[sel]))) if sel.any() else 0.0,
            }
        )
    return rows


def bucket_monotonicity(rows: list[dict]) -> float:
    """Spearman of bucket index vs mean realized — 1.0 is perfectly ordered."""
    if len(rows) < 3:
        return 0.0
    x = np.arange(len(rows))
    y = np.array([r["mean_real"] for r in rows])
    if y.std() < 1e-18:
        return 0.0
    return float(stats.spearmanr(x, y).statistic)


def cross_sectional_ic(pred: np.ndarray, real: np.ndarray) -> float:
    """Mean Spearman IC across dates. pred/real shape (T, N). Needs N ≥ 3."""
    p = np.asarray(pred, float)
    r = np.asarray(real, float)
    if p.ndim != 2:
        return information_coefficient(p, r)
    ics = []
    for t in range(p.shape[0]):
        pt, rt = p[t], r[t]
        m = np.isfinite(pt) & np.isfinite(rt)
        pt, rt = pt[m], rt[m]
        if len(pt) < 3 or pt.std() < 1e-15 or rt.std() < 1e-15:
            continue
        rho = stats.spearmanr(pt, rt).statistic
        if np.isfinite(rho):
            ics.append(float(rho))
    return float(np.mean(ics)) if ics else 0.0


def time_series_ic(pred: np.ndarray, real: np.ndarray) -> float:
    """Mean Pearson IC across names. pred/real shape (T, N)."""
    p = np.asarray(pred, float)
    r = np.asarray(real, float)
    if p.ndim != 2:
        return information_coefficient(p, r)
    ics = []
    for j in range(p.shape[1]):
        ic = information_coefficient(p[:, j], r[:, j])
        ics.append(ic)
    return float(np.nanmean(ics)) if ics else 0.0


# ---------------------------------------------------------------------------
# Grinold–Kahn
# ---------------------------------------------------------------------------


@dataclass
class FLAM:
    """Fundamental Law of Active Management: IR ≈ IC × √BR × TC."""

    ic: float
    breadth: float
    transfer_coefficient: float
    implied_ir: float
    realized_ir: float
    residual: float  # realized − implied (model miss)


def fundamental_law(
    pred: np.ndarray,
    real: np.ndarray,
    positions: np.ndarray | None = None,
    n_independent: float | None = None,
) -> FLAM:
    p, r = _finite_pair(pred, real)
    ic = information_coefficient(p, r)
    if n_independent is None:
        # Approximate independent bets by effective sample after AR(1)
        if len(p) > 5:
            ac = float(np.corrcoef(p[1:], p[:-1])[0, 1]) if p.std() > 0 else 0.0
            ac = float(np.clip(ac, -0.99, 0.99))
            n_independent = len(p) * (1 - ac) / (1 + ac)
        else:
            n_independent = float(len(p))
    br = max(float(n_independent), 1.0)
    if positions is None:
        positions = np.sign(p)
    pos = np.asarray(positions, float).ravel()[: len(p)]
    # TC = corr(forecast, implemented positions)
    tc = information_coefficient(p, pos)
    implied = ic * np.sqrt(br) * tc
    pnl = pos * r
    realized = float(pnl.mean() / (pnl.std() + 1e-12) * np.sqrt(len(pnl)))
    return FLAM(
        ic=ic,
        breadth=br,
        transfer_coefficient=tc,
        implied_ir=float(implied),
        realized_ir=realized,
        residual=float(realized - implied),
    )


# ---------------------------------------------------------------------------
# Tail / path metrics
# ---------------------------------------------------------------------------


def sortino_ratio(returns: np.ndarray, periods_per_year: float = 1.0) -> float:
    r = _finite(returns)
    if len(r) < 2:
        return 0.0
    down = r[r < 0]
    dd = float(down.std(ddof=1)) if len(down) > 1 else 1e-12
    return float(np.sqrt(periods_per_year) * r.mean() / max(dd, 1e-12))


def calmar_ratio(returns: np.ndarray) -> float:
    r = _finite(returns)
    if len(r) < 2:
        return 0.0
    eq = np.cumsum(r)
    peak = np.maximum.accumulate(eq)
    dd = float((peak - eq).max()) if len(eq) else 0.0
    return float(r.sum() / max(dd, 1e-12))


def omega_ratio(returns: np.ndarray, threshold: float = 0.0) -> float:
    r = _finite(returns)
    gains = float(np.clip(r - threshold, 0, None).sum())
    losses = float(np.clip(threshold - r, 0, None).sum())
    return float(gains / max(losses, 1e-12))


def cvar(returns: np.ndarray, alpha: float = 0.95) -> float:
    """Expected shortfall of *losses* (−R) at level α."""
    r = _finite(returns)
    if len(r) == 0:
        return 0.0
    losses = -r
    q = np.quantile(losses, alpha)
    tail = losses[losses >= q]
    return float(tail.mean()) if len(tail) else float(q)


def tail_ratio(returns: np.ndarray, q: float = 0.95) -> float:
    r = _finite(returns)
    if len(r) < 20:
        return 0.0
    up = float(np.quantile(r, q))
    dn = float(abs(np.quantile(r, 1 - q)))
    return float(up / max(dn, 1e-12))


def max_dd_duration(returns: np.ndarray) -> int:
    r = _finite(returns)
    if len(r) < 2:
        return 0
    eq = np.cumsum(r)
    peak = np.maximum.accumulate(eq)
    in_dd = eq < peak - 1e-15
    longest = cur = 0
    for flag in in_dd:
        cur = cur + 1 if flag else 0
        longest = max(longest, cur)
    return int(longest)


def ljung_box_pvalue(returns: np.ndarray, lags: int = 10) -> float:
    r = _finite(returns)
    n = len(r)
    if n < lags + 5:
        return 1.0
    r = r - r.mean()
    acf = np.array([np.dot(r[k:], r[:-k]) / np.dot(r, r) for k in range(1, lags + 1)])
    q = n * (n + 2) * np.sum(acf**2 / (n - np.arange(1, lags + 1)))
    return float(stats.chi2.sf(q, lags))


def kelly_fraction(pred: np.ndarray, real: np.ndarray) -> float:
    """
    f* ≈ μ / σ² on signed bets. Clipped to [0, 1] as a diagnostic, not a sizer.
    """
    p, r = _finite_pair(pred, real)
    pnl = np.sign(p) * r
    var = float(pnl.var())
    if var < 1e-18:
        return 0.0
    return float(np.clip(pnl.mean() / var, 0.0, 1.0))


def herfindahl(weights: np.ndarray) -> tuple[float, float]:
    """HHI and effective N = 1 / Σ w² (on |weights|)."""
    w = np.abs(np.asarray(weights, float).ravel())
    s = w.sum()
    if s <= 0:
        return 0.0, 0.0
    p = w / s
    hhi = float(np.dot(p, p))
    return hhi, float(1.0 / max(hhi, 1e-12))


# ---------------------------------------------------------------------------
# Forecast skill — committee extras
# ---------------------------------------------------------------------------


def campbell_thompson_r2(pred: np.ndarray, real: np.ndarray) -> float:
    """OOS R² vs expanding historical mean (Campbell & Thompson 2008)."""
    p, r = _finite_pair(pred, real)
    n = len(r)
    if n < 20:
        return 0.0
    expanding = np.cumsum(r) / np.arange(1, n + 1)
    naive = np.r_[0.0, expanding[:-1]]
    sse_m = float(np.sum((r - p) ** 2))
    sse_n = float(np.sum((r - naive) ** 2))
    if sse_n < 1e-18:
        return 0.0
    return float(1.0 - sse_m / sse_n)


def theil_u(pred: np.ndarray, real: np.ndarray) -> float:
    """Theil's U: RMSE(model) / RMSE(lag-1). < 1 beats the random walk."""
    p, r = _finite_pair(pred, real)
    if len(r) < 3:
        return 1.0
    lag = np.r_[0.0, r[:-1]]
    rmse_m = float(np.sqrt(np.mean((r - p) ** 2)))
    rmse_n = float(np.sqrt(np.mean((r - lag) ** 2)))
    return float(rmse_m / max(rmse_n, 1e-18))


def pesaran_timmermann(pred: np.ndarray, real: np.ndarray) -> tuple[float, float, float]:
    """
    Pesaran–Timmermann (1992) directional accuracy.

    Returns (hit_rate, t_stat, p_value). H0: no directional skill.
    """
    p, r = _finite_pair(pred, real)
    sx = np.sign(p)
    sy = np.sign(r)
    m = (sx != 0) & (sy != 0)
    sx, sy = sx[m], sy[m]
    n = len(sx)
    if n < 20:
        return 0.5, 0.0, 1.0
    hit = float(np.mean(sx == sy))
    py = float(np.mean(sy > 0))
    px = float(np.mean(sx > 0))
    pstar = py * px + (1 - py) * (1 - px)
    v_pstar = (
        pstar * (1 - pstar) / n
        - ((2 * py - 1) ** 2 * px * (1 - px)) / n
        - ((2 * px - 1) ** 2 * py * (1 - py)) / n
    )
    se = np.sqrt(max(v_pstar, 1e-18))
    t = (hit - pstar) / se
    return hit, float(t), float(2 * stats.norm.sf(abs(t)))


def roc_auc_direction(pred: np.ndarray, real: np.ndarray) -> float:
    """Mann–Whitney AUC for P(up). 0.5 = coin flip."""
    p, r = _finite_pair(pred, real)
    y = (r > 0).astype(float)
    pos = p[y == 1]
    neg = p[y == 0]
    if len(pos) < 5 or len(neg) < 5:
        return 0.5
    # P(score_pos > score_neg) + 0.5 P(equal)
    res = stats.mannwhitneyu(pos, neg, alternative="greater", method="asymptotic")
    return float(res.statistic / (len(pos) * len(neg)))


def brier_score(prob_up: np.ndarray, realized_up: np.ndarray) -> float:
    p, y = _finite_pair(prob_up, realized_up)
    p = np.clip(p, 0, 1)
    y = np.clip(y, 0, 1)
    if len(p) == 0:
        return 0.0
    return float(np.mean((p - y) ** 2))


def brier_skill_score(prob_up: np.ndarray, realized_up: np.ndarray) -> float:
    """1 − BS / BS_climatology. > 0 beats the unconditional frequency."""
    p, y = _finite_pair(prob_up, realized_up)
    if len(p) < 10:
        return 0.0
    clim = np.full_like(p, float(y.mean()))
    bs = brier_score(p, y)
    bs0 = brier_score(clim, y)
    if bs0 < 1e-18:
        return 0.0
    return float(1.0 - bs / bs0)


def log_score(mu: np.ndarray, sigma: np.ndarray, y: np.ndarray) -> float:
    """Mean Gaussian log score (higher is better)."""
    mu, y = _finite_pair(mu, y)
    sig = np.asarray(sigma, float).ravel()
    if len(sig) != len(mu):
        sig = np.full_like(mu, float(np.nanmean(sig)) if sig.size else 1e-4)
    sig = np.maximum(sig, 1e-12)
    z = (y - mu) / sig
    return float(np.mean(-0.5 * np.log(2 * np.pi) - np.log(sig) - 0.5 * z**2))


def crpss(mu: np.ndarray, sigma: np.ndarray, y: np.ndarray) -> float:
    """CRPS skill vs climatological N(ȳ, s). > 0 beats climatology."""
    mu, y = _finite_pair(mu, y)
    if len(y) < 10:
        return 0.0
    sig = np.asarray(sigma, float).ravel()
    if len(sig) != len(mu):
        sig = np.full_like(mu, float(np.mean(sig)) if sig.size else float(y.std() or 1e-4))
    model = crps_gaussian(mu, sig, y)
    clim = crps_gaussian(np.full_like(y, y.mean()), np.full_like(y, max(y.std(), 1e-8)), y)
    if clim < 1e-18:
        return 0.0
    return float(1.0 - model / clim)


def clark_west(
    pred: np.ndarray,
    real: np.ndarray,
    lags: int = 1,
) -> tuple[float, float]:
    """
    Clark–West (2007) nested MSPE: H0 model = nested zero forecast.

    Positive t ⇒ the larger model has genuine skill.
    """
    p, r = _finite_pair(pred, real)
    n = len(p)
    if n < 20:
        return 0.0, 1.0
    f = r**2 - (r - p) ** 2 + p**2  # adj. MSPE differential vs zero
    mu = float(f.mean())
    d0 = f - mu
    gamma0 = float(np.dot(d0, d0) / n)
    var = gamma0
    L = min(lags, n - 1)
    for k in range(1, L + 1):
        w = 1.0 - k / (L + 1)
        var += 2.0 * w * float(np.dot(d0[k:], d0[:-k]) / n)
    se = np.sqrt(max(var, 1e-18) / n)
    t = mu / se
    return float(t), float(stats.norm.sf(t))  # one-sided: model better


def harvey_leybourne_newbold(dm_t: float, n: int, h: int = 1) -> float:
    """HLN small-sample correction of the Diebold–Mariano t-stat."""
    if n <= 1:
        return 0.0
    adj = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    return float(dm_t * adj)


def rolling_icir(pred: np.ndarray, real: np.ndarray, window: int = 40) -> float:
    """ICIR = mean(rolling IC) / std(rolling IC) × √n_windows."""
    p, r = _finite_pair(pred, real)
    if len(p) < window + 10:
        return 0.0
    ics = []
    for i in range(0, len(p) - window + 1, max(window // 4, 1)):
        sl = slice(i, i + window)
        ic = information_coefficient(p[sl], r[sl])
        if np.isfinite(ic):
            ics.append(ic)
    ics = np.asarray(ics)
    if len(ics) < 4 or ics.std() < 1e-15:
        return 0.0
    return float(ics.mean() / ics.std(ddof=1) * np.sqrt(len(ics)))


def partial_ic(pred: np.ndarray, real: np.ndarray) -> float:
    """IC(pred, r) after residualizing r on lagged r — skill net of momentum."""
    p, r = _finite_pair(pred, real)
    if len(r) < 20:
        return 0.0
    lag = np.r_[0.0, r[:-1]]
    if lag.std() < 1e-15:
        return information_coefficient(p, r)
    beta = float(np.dot(lag - lag.mean(), r - r.mean()) / np.dot(lag - lag.mean(), lag - lag.mean()))
    resid = r - beta * lag
    return information_coefficient(p, resid)


def distance_correlation(x: np.ndarray, y: np.ndarray, max_n: int = 400) -> float:
    """Székely distance correlation. Captures nonlinear dependence. O(n²)."""
    a, b = _finite_pair(x, y)
    n = len(a)
    if n < 10:
        return 0.0
    if n > max_n:
        rng = np.random.default_rng(0)
        idx = rng.choice(n, size=max_n, replace=False)
        a, b = a[idx], b[idx]
        n = max_n
    dx = np.abs(a[:, None] - a[None, :])
    dy = np.abs(b[:, None] - b[None, :])
    ax = dx - dx.mean(axis=1, keepdims=True) - dx.mean(axis=0, keepdims=True) + dx.mean()
    ay = dy - dy.mean(axis=1, keepdims=True) - dy.mean(axis=0, keepdims=True) + dy.mean()
    dcov = float(np.mean(ax * ay))
    dvarx = float(np.mean(ax * ax))
    dvary = float(np.mean(ay * ay))
    denom = np.sqrt(max(dvarx * dvary, 1e-18))
    return float(np.sqrt(max(dcov, 0.0) / denom))


def mutual_information(x: np.ndarray, y: np.ndarray, bins: int = 8) -> float:
    """Histogram MI in nats. 0 = independent."""
    a, b = _finite_pair(x, y)
    if len(a) < bins * 4:
        return 0.0
    c, _, _ = np.histogram2d(a, b, bins=bins)
    pxy = c / c.sum()
    px = pxy.sum(axis=1, keepdims=True)
    py = pxy.sum(axis=0, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = pxy / (px * py)
        log = np.log(np.where(ratio > 0, ratio, 1.0))
    return float(np.nansum(pxy * log))


def white_reality_check(
    loss_benchmark: np.ndarray,
    loss_models: list[np.ndarray],
    n_boot: int = 200,
    seed: int = 0,
) -> float:
    """
    White (2000) Reality Check.

    H0: no candidate beats the benchmark. Low p ⇒ some model is better.
    """
    rng = np.random.default_rng(seed)
    b = np.asarray(loss_benchmark, float)
    rel = []
    for m in loss_models:
        mm = np.asarray(m, float)
        n = min(len(b), len(mm))
        rel.append(b[:n] - mm[:n])  # positive if model has lower loss
    if not rel:
        return 1.0
    R = np.vstack(rel)
    K, n = R.shape
    t_obs = float(np.max(np.sqrt(n) * R.mean(axis=1)))
    boots = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        centered = R[:, idx] - R.mean(axis=1, keepdims=True)
        boots[i] = float(np.max(np.sqrt(n) * centered.mean(axis=1)))
    return float(np.mean(boots >= t_obs))


def mcs_pvalue(
    losses_champion: np.ndarray,
    losses_rivals: list[np.ndarray],
    n_boot: int = 150,
    seed: int = 0,
) -> float:
    """
    Hansen–Lunde–Nason MCS-lite: bootstrap p that the champion stays in the
    superior set vs the listed rivals. High p ⇒ champion is not eliminated.
    """
    rng = np.random.default_rng(seed)
    c = np.asarray(losses_champion, float)
    diffs = []
    for r in losses_rivals:
        rr = np.asarray(r, float)
        n = min(len(c), len(rr))
        diffs.append(c[:n] - rr[:n])  # >0 means rival better
    if not diffs:
        return 1.0
    D = np.vstack(diffs)
    K, n = D.shape
    t_obs = float(np.max(np.sqrt(n) * D.mean(axis=1) / (D.std(axis=1) + 1e-12)))
    boots = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        db = D[:, idx]
        boots[i] = float(np.max(np.sqrt(n) * (db.mean(axis=1) - D.mean(axis=1)) / (db.std(axis=1) + 1e-12)))
    return float(np.mean(boots >= t_obs))


# ---------------------------------------------------------------------------
# Path / risk extras
# ---------------------------------------------------------------------------


def profit_factor(returns: np.ndarray) -> float:
    r = _finite(returns)
    gains = float(r[r > 0].sum())
    losses = float(-r[r < 0].sum())
    return float(gains / max(losses, 1e-12))


def gain_to_pain(returns: np.ndarray) -> float:
    r = _finite(returns)
    pain = float(-r[r < 0].sum())
    return float(r.sum() / max(pain, 1e-12))


def ulcer_index(returns: np.ndarray) -> float:
    r = _finite(returns)
    if len(r) < 2:
        return 0.0
    eq = np.cumsum(r)
    peak = np.maximum.accumulate(eq)
    dd = (peak - eq) / np.maximum(np.abs(peak), 1e-12)
    return float(np.sqrt(np.mean(dd**2)))


def ulcer_performance(returns: np.ndarray) -> float:
    r = _finite(returns)
    ui = ulcer_index(r)
    return float(r.mean() / max(ui, 1e-12))


def k_ratio(returns: np.ndarray) -> float:
    """Zephyr K-ratio: t-stat of equity-curve slope, scaled by √n / n."""
    r = _finite(returns)
    n = len(r)
    if n < 10:
        return 0.0
    eq = np.cumsum(r)
    t = np.arange(n, dtype=float)
    t = t - t.mean()
    slope = float(np.dot(t, eq - eq.mean()) / np.dot(t, t))
    resid = eq - eq.mean() - slope * t
    se = float(np.sqrt(np.sum(resid**2) / max(n - 2, 1) / np.dot(t, t)))
    return float(slope / max(se, 1e-18) / n)


def rachev_ratio(returns: np.ndarray, a: float = 0.95, b: float = 0.95) -> float:
    """E[tail gain] / E[tail loss]."""
    r = _finite(returns)
    if len(r) < 20:
        return 0.0
    up = r[r >= np.quantile(r, a)]
    dn = -r[r <= np.quantile(r, 1 - b)]
    return float(up.mean() / max(float(dn.mean()) if len(dn) else 1e-12, 1e-12))


def kappa(returns: np.ndarray, threshold: float = 0.0, moment: int = 3) -> float:
    """Kaplan–Knowles Kappa (generalized Sortino)."""
    r = _finite(returns)
    if len(r) < 5:
        return 0.0
    lpm = float(np.mean(np.clip(threshold - r, 0, None) ** moment))
    return float((r.mean() - threshold) / max(lpm ** (1.0 / moment), 1e-12))


def sterling_ratio(returns: np.ndarray) -> float:
    r = _finite(returns)
    if len(r) < 2:
        return 0.0
    eq = np.cumsum(r)
    peak = np.maximum.accumulate(eq)
    dd = peak - eq
    avg_dd = float(dd[dd > 0].mean()) if (dd > 0).any() else 1e-12
    return float(r.sum() / max(avg_dd, 1e-12))


def burke_ratio(returns: np.ndarray) -> float:
    r = _finite(returns)
    if len(r) < 2:
        return 0.0
    eq = np.cumsum(r)
    peak = np.maximum.accumulate(eq)
    dd = peak - eq
    return float(r.sum() / max(float(np.sqrt(np.sum(dd**2))), 1e-12))


def cornish_fisher_var(returns: np.ndarray, alpha: float = 0.95) -> float:
    """Modified VaR using skew/kurtosis (Cornish–Fisher). Loss convention."""
    r = _finite(returns)
    if len(r) < 10:
        return 0.0
    z = float(stats.norm.ppf(alpha))
    s = float(stats.skew(r))
    k = float(stats.kurtosis(r, fisher=True))
    z_cf = z + (z**2 - 1) * s / 6 + (z**3 - 3 * z) * k / 24 - (2 * z**3 - 5 * z) * s**2 / 36
    return float(-(r.mean() + z_cf * r.std(ddof=1)))


def jarque_bera_pvalue(returns: np.ndarray) -> float:
    r = _finite(returns)
    if len(r) < 20:
        return 1.0
    return float(stats.jarque_bera(r).pvalue)


def hurst_exponent(returns: np.ndarray) -> float:
    """R/S Hurst. ~0.5 random walk, >0.5 persistent, <0.5 mean-reverting."""
    r = _finite(returns)
    n = len(r)
    if n < 64:
        return 0.5
    ns = [2**k for k in range(4, int(np.log2(n)) + 1) if 2**k <= n // 2]
    if len(ns) < 3:
        return 0.5
    rs = []
    for m in ns:
        n_win = n // m
        vals = []
        for i in range(n_win):
            chunk = r[i * m : (i + 1) * m]
            z = np.cumsum(chunk - chunk.mean())
            r_rng = float(z.max() - z.min())
            s = float(chunk.std(ddof=1))
            if s > 1e-15:
                vals.append(r_rng / s)
        if vals:
            rs.append(float(np.mean(vals)))
        else:
            rs.append(np.nan)
    x = np.log(np.array(ns, float))
    y = np.log(np.array(rs, float))
    msk = np.isfinite(y)
    if msk.sum() < 3:
        return 0.5
    slope = float(np.polyfit(x[msk], y[msk], 1)[0])
    return float(np.clip(slope, 0.0, 1.0))


def variance_ratio(returns: np.ndarray, q: int = 2) -> tuple[float, float]:
    """Lo–MacKinlay overlapping VR(q). Returns (VR, p-value) under homoskedastic H0."""
    r = _finite(returns)
    n = len(r)
    if n < q * 10:
        return 1.0, 1.0
    mu = float(r.mean())
    sigma2 = float(np.sum((r - mu) ** 2) / (n - 1))
    # overlapping q-period returns
    rq = np.array([np.sum(r[i : i + q]) for i in range(n - q + 1)])
    sigma_q = float(np.sum((rq - q * mu) ** 2) / (q * (n - q + 1) * (1 - 1.0 / n)))
    vr = sigma_q / max(sigma2, 1e-18)
    # asymptotic variance under H0, homoskedastic
    avar = 2 * (2 * q - 1) * (q - 1) / (3 * q * n)
    z = (vr - 1.0) / np.sqrt(max(avar, 1e-18))
    return float(vr), float(2 * stats.norm.sf(abs(z)))


def turnover(positions: np.ndarray) -> float:
    """Mean one-way turnover of signed positions."""
    w = np.asarray(positions, float).ravel()
    w = w[np.isfinite(w)]
    if len(w) < 2:
        return 0.0
    return float(np.mean(np.abs(np.diff(w))) / 2.0)


def conviction_sharpe(pred: np.ndarray, real: np.ndarray, q: float = 0.8) -> float:
    """Sharpe of signed PnL when |pred| is in the top (1−q) conviction slice."""
    p, r = _finite_pair(pred, real)
    if len(p) < 30:
        return 0.0
    thr = np.quantile(np.abs(p), q)
    sel = np.abs(p) >= thr
    pnl = np.sign(p[sel]) * r[sel]
    if len(pnl) < 5 or pnl.std() < 1e-15:
        return 0.0
    return float(pnl.mean() / pnl.std() * np.sqrt(len(pnl)))


def win_rate(returns: np.ndarray) -> float:
    r = _finite(returns)
    r = r[r != 0]
    if len(r) == 0:
        return 0.0
    return float(np.mean(r > 0))


def avg_win_loss(returns: np.ndarray) -> float:
    r = _finite(returns)
    w = r[r > 0]
    l = -r[r < 0]
    if len(w) == 0 or len(l) == 0:
        return 0.0
    return float(w.mean() / max(l.mean(), 1e-12))


# ---------------------------------------------------------------------------
# Bundle
# ---------------------------------------------------------------------------


@dataclass
class DeskMetrics:
    ic: float = 0.0
    rank_ic: float = 0.0
    ic_tstat: float = 0.0
    ic_pvalue: float = 1.0
    cs_ic: float = 0.0
    ts_ic: float = 0.0
    flam_ic: float = 0.0
    flam_breadth: float = 0.0
    flam_tc: float = 0.0
    flam_implied_ir: float = 0.0
    flam_realized_ir: float = 0.0
    dm_tstat: float = 0.0
    dm_pvalue: float = 1.0
    dm_hln: float = 0.0
    spa_pvalue: float = 1.0
    mcs_pvalue: float = 1.0
    white_rc_pvalue: float = 1.0
    clark_west_t: float = 0.0
    clark_west_p: float = 1.0
    crps: float = 0.0
    crpss: float = 0.0
    log_score: float = 0.0
    ece: float = 0.0
    brier: float = 0.0
    brier_skill: float = 0.0
    oos_r2: float = 0.0
    theil_u: float = 1.0
    hit_rate: float = 0.5
    pt_tstat: float = 0.0
    pt_pvalue: float = 1.0
    roc_auc: float = 0.5
    icir: float = 0.0
    partial_ic: float = 0.0
    dcor: float = 0.0
    mi: float = 0.0
    bucket_mono: float = 0.0
    sortino: float = 0.0
    calmar: float = 0.0
    omega: float = 0.0
    cvar_95: float = 0.0
    tail_ratio: float = 0.0
    rachev: float = 0.0
    kappa3: float = 0.0
    ulcer: float = 0.0
    upi: float = 0.0
    k_ratio: float = 0.0
    sterling: float = 0.0
    burke: float = 0.0
    profit_factor: float = 0.0
    gain_to_pain: float = 0.0
    win_rate: float = 0.0
    avg_win_loss: float = 0.0
    cf_var_95: float = 0.0
    jb_pvalue: float = 1.0
    hurst: float = 0.5
    vr: float = 1.0
    vr_pvalue: float = 1.0
    turnover: float = 0.0
    conviction_sharpe: float = 0.0
    max_dd_bars: int = 0
    ljung_box_p: float = 1.0
    kelly: float = 0.0
    buckets: list[dict] = field(default_factory=list)

    def as_dict(self) -> dict:
        d = asdict(self)
        return d


def compute_desk_metrics(
    pred: np.ndarray,
    real: np.ndarray,
    *,
    pred_2d: np.ndarray | None = None,
    real_2d: np.ndarray | None = None,
    sigma: np.ndarray | None = None,
    seed: int = 0,
) -> DeskMetrics:
    p, r = _finite_pair(pred, real)
    m = DeskMetrics()
    if len(p) < 10:
        return m
    ic, tstat, pval = ic_tstat_hac(p, r)
    m.ic = ic
    m.rank_ic = rank_ic(p, r)
    m.ic_tstat = tstat
    m.ic_pvalue = pval
    if pred_2d is not None and real_2d is not None:
        m.cs_ic = cross_sectional_ic(pred_2d, real_2d)
        m.ts_ic = time_series_ic(pred_2d, real_2d)
    flam = fundamental_law(p, r)
    m.flam_ic = flam.ic
    m.flam_breadth = flam.breadth
    m.flam_tc = flam.transfer_coefficient
    m.flam_implied_ir = flam.implied_ir
    m.flam_realized_ir = flam.realized_ir

    # Losses: MSE of model vs zero forecast vs lag-1
    loss_m = (p - r) ** 2
    loss_0 = r**2
    lag = np.concatenate([[0.0], r[:-1]])
    loss_lag = (lag - r) ** 2
    m.dm_tstat, m.dm_pvalue = diebold_mariano(loss_m, loss_0, lags=3)
    m.dm_hln = harvey_leybourne_newbold(m.dm_tstat, len(p), h=1)
    m.spa_pvalue = spa_pvalue(loss_m, [loss_0, loss_lag], n_boot=150, seed=seed)
    m.mcs_pvalue = mcs_pvalue(loss_m, [loss_0, loss_lag], n_boot=120, seed=seed)
    m.white_rc_pvalue = white_reality_check(loss_0, [loss_m], n_boot=150, seed=seed)
    m.clark_west_t, m.clark_west_p = clark_west(p, r, lags=3)

    sig = np.asarray(sigma if sigma is not None else np.std(r - p) + 1e-6, float).ravel()
    if len(sig) != len(p):
        sig = np.full_like(p, float(np.mean(sig)) if sig.size else 1e-4)
    m.crps = crps_gaussian(p, sig, r)
    m.crpss = crpss(p, sig, r)
    m.log_score = log_score(p, sig, r)
    prob_up = stats.norm.cdf(p / np.maximum(sig, 1e-8))
    y_up = (r > 0).astype(float)
    m.ece = expected_calibration_error(prob_up, y_up)
    m.brier = brier_score(prob_up, y_up)
    m.brier_skill = brier_skill_score(prob_up, y_up)
    m.oos_r2 = campbell_thompson_r2(p, r)
    m.theil_u = theil_u(p, r)
    m.hit_rate, m.pt_tstat, m.pt_pvalue = pesaran_timmermann(p, r)
    m.roc_auc = roc_auc_direction(p, r)
    m.icir = rolling_icir(p, r)
    m.partial_ic = partial_ic(p, r)
    m.dcor = distance_correlation(p, r)
    m.mi = mutual_information(p, r)
    m.buckets = quantile_bucket_table(p, r, n_buckets=5)
    m.bucket_mono = bucket_monotonicity(m.buckets)

    pos = np.sign(p)
    pnl = pos * r
    m.sortino = sortino_ratio(pnl)
    m.calmar = calmar_ratio(pnl)
    m.omega = omega_ratio(pnl)
    m.cvar_95 = cvar(pnl, 0.95)
    m.tail_ratio = tail_ratio(pnl)
    m.rachev = rachev_ratio(pnl)
    m.kappa3 = kappa(pnl, moment=3)
    m.ulcer = ulcer_index(pnl)
    m.upi = ulcer_performance(pnl)
    m.k_ratio = k_ratio(pnl)
    m.sterling = sterling_ratio(pnl)
    m.burke = burke_ratio(pnl)
    m.profit_factor = profit_factor(pnl)
    m.gain_to_pain = gain_to_pain(pnl)
    m.win_rate = win_rate(pnl)
    m.avg_win_loss = avg_win_loss(pnl)
    m.cf_var_95 = cornish_fisher_var(pnl)
    m.jb_pvalue = jarque_bera_pvalue(pnl)
    m.hurst = hurst_exponent(pnl)
    m.vr, m.vr_pvalue = variance_ratio(pnl, q=2)
    m.turnover = turnover(pos)
    m.conviction_sharpe = conviction_sharpe(p, r)
    m.max_dd_bars = max_dd_duration(pnl)
    m.ljung_box_p = ljung_box_pvalue(pnl)
    m.kelly = kelly_fraction(p, r)
    return m
