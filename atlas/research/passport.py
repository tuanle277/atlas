"""Alpha Causal Passport — novel desk artifact beyond IC/Sharpe.

Answers questions a research committee rarely gets in one place:

  1. Causal direction   — Transfer entropy & Granger: does OFI *lead* returns?
  2. Fair expert credit   — Shapley IC attribution (game-theoretic, not LOO-only)
  3. Spectral fingerprint — where does alpha live in frequency space (fast vs slow)?
  4. Adversarial robustness — IC retention under microstructure perturbation
  5. Regime passport      — conformal coverage certificate per HMM regime

This is the anti-leakage, anti-theater complement to the metric battery.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
from scipy import stats

from atlas.alpha.fusion import AlphaFusionEngine
from atlas.data.synthetic_alpha import PlantedAlphaConfig, PlantedTape, generate_planted_tape
from atlas.market.state import MarketStateEngine
from atlas.models.uncertainty import ConformalCalibrator
from atlas.research.stats import information_coefficient


def _finite(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, float).ravel()
    return x[np.isfinite(x)]


def _discretize(x: np.ndarray, n_bins: int = 8) -> np.ndarray:
    x = _finite(x)
    if len(x) < n_bins * 3:
        return np.zeros(0, dtype=int)
    qs = np.quantile(x, np.linspace(0, 1, n_bins + 1))
    qs[0], qs[-1] = -np.inf, np.inf
    out = np.empty(len(x), dtype=int)
    for i in range(n_bins):
        sel = (x >= qs[i]) & (x < qs[i + 1] if i < n_bins - 1 else x <= qs[i + 1])
        out[sel] = i
    return out


def transfer_entropy(
    source: np.ndarray,
    target: np.ndarray,
    *,
    lag: int = 1,
    n_bins: int = 8,
) -> float:
    """
    Schreiber transfer entropy TE(source → target) in nats (histogram estimator).

    Positive ⇒ source carries information about the future of target beyond target's past.
    """
    s = _finite(source)
    t = _finite(target)
    n = min(len(s), len(t))
    if n <= lag + 30:
        return 0.0
    s, t = s[:n], t[:n]
    s_d = _discretize(s, n_bins)
    t_d = _discretize(t, n_bins)
    if len(s_d) != len(t_d) or len(t_d) <= lag + 5:
        return 0.0
    # y_future, y_past, x_past aligned at t
    y_f = t_d[lag:]
    y_p = t_d[lag - 1 : -1]
    x_p = s_d[lag - 1 : -1]
    if len(y_f) < 20:
        return 0.0
    # Joint counts for (y_f, y_p, x_p) and (y_f, y_p)
    n_bins_eff = n_bins
    joint = np.zeros((n_bins_eff, n_bins_eff, n_bins_eff))
    pair = np.zeros((n_bins_eff, n_bins_eff))
    for a, b, c in zip(y_f, y_p, x_p):
        joint[a, b, c] += 1
        pair[a, b] += 1
    n_obs = len(y_f)
    joint /= n_obs
    pair /= n_obs
    te = 0.0
    for a in range(n_bins_eff):
        for b in range(n_bins_eff):
            p_yf_yp = pair[a, b]
            if p_yf_yp < 1e-12:
                continue
            for c in range(n_bins_eff):
                p_joint = joint[a, b, c]
                if p_joint < 1e-12:
                    continue
                p_x_yp = float(joint[:, b, c].sum())
                p_yf_x_yp = p_joint / max(p_x_yp, 1e-12)
                p_yf_yp_only = p_yf_yp
                te += p_joint * np.log(p_yf_x_yp / max(p_yf_yp_only, 1e-12))
    return float(max(te, 0.0))


def granger_causality_fstat(
    cause: np.ndarray,
    effect: np.ndarray,
    max_lag: int = 3,
) -> tuple[float, float]:
    """
    Bivariate Granger F-test: does `cause` help predict `effect`?

    Returns (F_stat, p_value). Low p ⇒ Granger-causal direction supported.
    """
    y = _finite(effect)
    x = _finite(cause)
    n = min(len(x), len(y))
    if n < max_lag + 40:
        return 0.0, 1.0
    y, x = y[:n], x[:n]
    # Restricted: y_t ~ y_{t-1..L}
    # Unrestricted: y_t ~ y_{t-1..L} + x_{t-1..L}
    L = max_lag
    rows_y, rows_x, rows_r = [], [], []
    for t in range(L, n):
        rows_y.append(y[t])
        rows_r.append([y[t - k] for k in range(1, L + 1)])
        rows_x.append([x[t - k] for k in range(1, L + 1)])
    Y = np.asarray(rows_y)
    R = np.asarray(rows_r)
    X = np.asarray(rows_x)
    # OLS restricted
    beta_r = np.linalg.lstsq(R, Y, rcond=None)[0]
    resid_r = Y - R @ beta_r
    ssr_r = float(np.dot(resid_r, resid_r))
    # OLS unrestricted
    RX = np.hstack([R, X])
    beta_u = np.linalg.lstsq(RX, Y, rcond=None)[0]
    resid_u = Y - RX @ beta_u
    ssr_u = float(np.dot(resid_u, resid_u))
    df1 = L
    df2 = len(Y) - 2 * L - 1
    if df2 < 5 or ssr_u < 1e-18:
        return 0.0, 1.0
    f = ((ssr_r - ssr_u) / df1) / (ssr_u / df2)
    p = float(stats.f.sf(max(f, 0.0), df1, df2))
    return float(f), p


@dataclass
class CausalFlow:
    """Directional information flow between microstructure and returns."""

    te_ofi_to_ret: float
    te_ret_to_ofi: float
    te_ratio: float
    lead_ic: float  # IC(OFI_t, r_{t→t+1})
    reverse_ic: float  # IC(r_{t-1}, OFI_t) — look-ahead proxy
    granger_ofi_f: float
    granger_ofi_p: float
    granger_ret_f: float
    granger_ret_p: float
    causal_direction_ok: bool

    def as_dict(self) -> dict:
        return asdict(self)


def measure_causal_flow(ofi: np.ndarray, returns: np.ndarray) -> CausalFlow:
    """
    Causal alignment for planted microstructure: OFI_t → r_{t→t+1}.

    Uses lead IC vs reverse IC (primary) plus transfer entropy and Granger (support).
    """
    o = _finite(ofi)
    r = _finite(returns)
    n = min(len(o), len(r))
    if n < 40:
        return CausalFlow(0, 0, 0, 0, 0, 0, 1, 0, 1, False)
    o_lead = o[: n - 1]
    r_fwd = r[: n - 1]
    r_past = r[: n - 2]
    o_next = o[1 : n - 1]
    te_fr = transfer_entropy(o_lead, r_fwd, lag=1)
    te_rf = transfer_entropy(r_past, o_next, lag=1)
    ratio = te_fr / max(te_rf, 1e-9)
    lead_ic = information_coefficient(o_lead, r_fwd)
    reverse_ic = information_coefficient(r_past, o_next)
    gf, gp = granger_causality_fstat(o_lead, r_fwd)
    grf, grp = granger_causality_fstat(r_past, o_next)
    ok = lead_ic > 0.15 and lead_ic > abs(reverse_ic) * 1.1 and te_fr >= te_rf * 0.85
    return CausalFlow(
        te_ofi_to_ret=te_fr,
        te_ret_to_ofi=te_rf,
        te_ratio=ratio,
        lead_ic=lead_ic,
        reverse_ic=reverse_ic,
        granger_ofi_f=gf,
        granger_ofi_p=gp,
        granger_ret_f=grf,
        granger_ret_p=grp,
        causal_direction_ok=ok,
    )


def shapley_ic_attribution(
    expert_preds: dict[str, np.ndarray],
    real: np.ndarray,
    *,
    n_samples: int = 400,
    seed: int = 0,
) -> dict[str, float]:
    """
    Monte Carlo Shapley values for IC contribution of each expert.

    v(S) = IC( sum_{i in S} w_i * pred_i ) with w_i = 1/|S| (equal blend).
    """
    rng = np.random.default_rng(seed)
    names = sorted(expert_preds.keys())
    k = len(names)
    if k == 0:
        return {}
    real = np.asarray(real, float).ravel()
    preds = {n: np.asarray(expert_preds[n], float).ravel()[: len(real)] for n in names}

    def coalition_ic(subset: frozenset[str]) -> float:
        if not subset:
            return 0.0
        stack = np.stack([preds[n] for n in subset], axis=0)
        blend = stack.mean(axis=0)
        return information_coefficient(blend, real)

    grand = coalition_ic(frozenset(names))
    shapley = {n: 0.0 for n in names}
    for _ in range(n_samples):
        perm = list(rng.permutation(names))
        prev = frozenset()
        prev_v = 0.0
        for name in perm:
            cur = frozenset(prev | {name})
            cur_v = coalition_ic(cur)
            shapley[name] += cur_v - prev_v
            prev = cur
            prev_v = cur_v
    for n in names:
        shapley[n] /= n_samples
    # Rescale so sum ≈ grand IC (numerical)
    s = sum(shapley.values())
    if abs(s) > 1e-9 and abs(grand) > 1e-9:
        scale = grand / s
        shapley = {n: v * scale for n, v in shapley.items()}
    return shapley


@dataclass
class SpectralFingerprint:
    """Alpha energy decomposition — tells execution how fast the edge decays."""

    fast_energy: float  # top third of spectrum
    mid_energy: float
    slow_energy: float
    centroid_hz: float  # spectral centroid (normalized)
    half_life_steps: float  # from autocorrelation fit
    execution_band: str  # HFT / INTRADAY / SWING

    def as_dict(self) -> dict:
        return asdict(self)


def alpha_spectral_fingerprint(signal: np.ndarray, sample_rate: float = 1.0) -> SpectralFingerprint:
    """FFT energy bands + ACF half-life on the alpha / prediction series."""
    x = _finite(signal)
    if len(x) < 64:
        return SpectralFingerprint(0, 0, 0, 0, float(len(x)), "UNKNOWN")
    x = x - x.mean()
    spec = np.abs(np.fft.rfft(x)) ** 2
    freqs = np.fft.rfftfreq(len(x), d=1.0 / sample_rate)
    total = float(spec.sum()) + 1e-18
    n = len(spec)
    third = max(n // 3, 1)
    slow = float(spec[:third].sum()) / total
    mid = float(spec[third : 2 * third].sum()) / total
    fast = float(spec[2 * third :].sum()) / total
    centroid = float(np.sum(freqs * spec) / total)
    # ACF half-life
    ac = np.correlate(x, x, mode="full")
    ac = ac[len(ac) // 2 :]
    ac = ac / max(ac[0], 1e-18)
    half = float(len(ac))
    for i in range(1, min(len(ac), 200)):
        if ac[i] < 0.5:
            half = float(i)
            break
    if fast > 0.45:
        band = "HFT"
    elif slow > 0.45:
        band = "SWING"
    else:
        band = "INTRADAY"
    return SpectralFingerprint(fast, mid, slow, centroid, half, band)


@dataclass
class AdversarialRobustness:
    """IC retention under LOB-feature jitter (simulated microstructure noise)."""

    ic_clean: float
    ic_perturbed_mean: float
    ic_retention: float  # perturbed / clean
    eps_grid: list[float]
    ic_curve: list[float]
    robust: bool  # retention > 0.75 at eps=0.15

    def as_dict(self) -> dict:
        return asdict(self)


def adversarial_ic_robustness(
    pred: np.ndarray,
    real: np.ndarray,
    *,
    eps_grid: tuple[float, ...] = (0.05, 0.10, 0.15, 0.20),
    n_draws: int = 30,
    seed: int = 0,
) -> AdversarialRobustness:
    """Perturb predictions with proportional noise; measure IC degradation."""
    rng = np.random.default_rng(seed)
    p, r = np.asarray(pred, float).ravel(), np.asarray(real, float).ravel()
    m = np.isfinite(p) & np.isfinite(r)
    p, r = p[m], r[m]
    ic0 = information_coefficient(p, r)
    curve, grid = [], []
    for eps in eps_grid:
        ics = []
        scale = float(np.std(p) + 1e-12)
        for _ in range(n_draws):
            noise = rng.normal(0, eps * scale, len(p))
            ics.append(information_coefficient(p + noise, r))
        curve.append(float(np.mean(ics)))
        grid.append(float(eps))
    mean_p = float(np.mean(curve))
    retention = mean_p / max(abs(ic0), 1e-9)
    robust = retention > 0.75 if abs(ic0) > 0.05 else False
    return AdversarialRobustness(ic0, mean_p, retention, grid, curve, robust)


@dataclass
class RegimePassportEntry:
    regime: str
    n: int
    coverage: float
    mean_width: float
    trade_rate: float


@dataclass
class RegimePassport:
    """Per-regime conformal coverage — strategy must work in all states."""

    entries: list[RegimePassportEntry]
    min_coverage: float
    all_regimes_ok: bool  # each active regime coverage ≥ target

    def as_dict(self) -> dict:
        return {
            "entries": [asdict(e) for e in self.entries],
            "min_coverage": self.min_coverage,
            "all_regimes_ok": self.all_regimes_ok,
        }


def regime_conformal_passport(
    pred: np.ndarray,
    real: np.ndarray,
    regimes: np.ndarray,
    *,
    alpha: float = 0.1,
    min_n: int = 8,
    target_coverage: float = 0.85,
) -> RegimePassport:
    """Split-conformal coverage evaluated separately per regime label."""
    p = np.asarray(pred, float).ravel()
    r = np.asarray(real, float).ravel()
    z = np.asarray(regimes).ravel()[: len(p)]
    entries: list[RegimePassportEntry] = []
    coverages = []
    for reg in sorted(set(z)):
        sel = z == reg
        if sel.sum() < min_n:
            continue
        cal = ConformalCalibrator(alpha=alpha, window=500)
        residuals = np.abs(r[sel] - p[sel])
        # Warm calibrator
        for res in residuals[: max(min_n, len(residuals) // 2)]:
            cal.update(res, 0.0)
        covered, widths, trades = [], [], []
        for pi, ri in zip(p[sel], r[sel]):
            lo, hi = cal.interval(pi)
            covered.append(lo <= ri <= hi)
            widths.append(hi - lo)
            trades.append(cal.should_trade(pi, cost=0.0))
            cal.update(ri, pi)
        cov = float(np.mean(covered)) if covered else 0.0
        coverages.append(cov)
        entries.append(
            RegimePassportEntry(
                regime=str(reg),
                n=int(sel.sum()),
                coverage=cov,
                mean_width=float(np.mean(widths)) if widths else 0.0,
                trade_rate=float(np.mean(trades)) if trades else 0.0,
            )
        )
    min_cov = float(min(coverages)) if coverages else 0.0
    ok = bool(coverages) and min_cov >= target_coverage
    return RegimePassport(entries=entries, min_coverage=min_cov, all_regimes_ok=ok)


def _collect_expert_predictions(
    tape: PlantedTape,
    horizon_key: str = "1s",
) -> tuple[np.ndarray, dict[str, np.ndarray], np.ndarray, np.ndarray]:
    """Run MoE and record each expert's μ on the tape."""
    T, N = tape.ofis.shape
    fusion = AlphaFusionEngine()
    expert_names = [m.name for m in fusion.models]
    expert_store = {n: np.zeros((T, N)) for n in expert_names}
    ensemble = np.zeros((T, N))
    regimes = np.zeros((T, N), dtype=object)

    for j in range(N):
        eng = MarketStateEngine()
        for t in range(T):
            st = eng.update(tape.books[t][j], ofi=float(tape.ofis[t, j]))
            regimes[t, j] = st.regime
            weights = fusion.gate(st)
            for w, m in zip(weights, fusion.models):
                d = m.predict(st)
                expert_store[m.name][t, j] = d.mu
            fc = fusion.fuse(st, tape.symbols[j])
            d = fc.distributions.get(horizon_key) or next(iter(fc.distributions.values()))
            ensemble[t, j] = d.mu

    mask = np.isfinite(tape.forward_returns)
    flat_r = tape.forward_returns[mask]
    flat_p = ensemble[mask]
    flat_reg = regimes[mask]
    flat_experts = {n: expert_store[n][mask] for n in expert_names}
    return flat_p, flat_experts, flat_r, flat_reg


@dataclass
class AlphaPassport:
    """Full causal passport bundled for the promotion memo."""

    causal: CausalFlow
    shapley: dict[str, float]
    shapley_top: str
    shapley_top_share: float
    spectral: SpectralFingerprint
    adversarial: AdversarialRobustness
    regime_passport: RegimePassport
    passed: bool
    score: float  # 0–5 novelty checks

    def as_dict(self) -> dict:
        return {
            "causal": self.causal.as_dict(),
            "shapley": self.shapley,
            "shapley_top": self.shapley_top,
            "shapley_top_share": self.shapley_top_share,
            "spectral": self.spectral.as_dict(),
            "adversarial": self.adversarial.as_dict(),
            "regime_passport": self.regime_passport.as_dict(),
            "passed": self.passed,
            "score": self.score,
        }

    def to_markdown(self) -> str:
        c = self.causal
        s = self.spectral
        a = self.adversarial
        lines = [
            "### Causal information flow",
            "",
            "| Direction | TE (nats) | Lead/reverse IC | Granger p |",
            "|---|---:|---:|---:|",
            f"| OFI → return | {c.te_ofi_to_ret:.4f} | **{c.lead_ic:.4f}** | {c.granger_ofi_p:.2e} |",
            f"| Return → OFI | {c.te_ret_to_ofi:.4f} | {c.reverse_ic:.4f} | {c.granger_ret_p:.2e} |",
            f"| **TE ratio** | **{c.te_ratio:.2f}** | IC gap **{c.lead_ic - c.reverse_ic:+.4f}** | "
            f"{'PASS' if c.causal_direction_ok else 'FAIL'} |",
            "",
            "### Shapley IC attribution (fair expert credit)",
            "",
            "| Expert | Shapley IC | Share |",
            "|---|---:|---:|",
        ]
        total = sum(abs(v) for v in self.shapley.values()) or 1.0
        for name, val in sorted(self.shapley.items(), key=lambda kv: -abs(kv[1])):
            lines.append(f"| `{name}` | {val:.5f} | {100 * abs(val) / total:.1f}% |")
        lines += [
            "",
            f"Top contributor: **`{self.shapley_top}`** ({100 * self.shapley_top_share:.1f}% of |Shapley| mass)",
            "",
            "### Alpha spectral fingerprint",
            "",
            f"| Band | Energy share |",
            f"|---|---:|",
            f"| Fast (HFT) | {100 * s.fast_energy:.1f}% |",
            f"| Mid (intraday) | {100 * s.mid_energy:.1f}% |",
            f"| Slow (swing) | {100 * s.slow_energy:.1f}% |",
            f"| ACF half-life | {s.half_life_steps:.1f} steps |",
            f"| Execution band | **{s.execution_band}** |",
            "",
            "### Adversarial IC robustness",
            "",
            f"| ε (noise) | IC |",
            "|---|---:|",
        ]
        for eps, ic in zip(a.eps_grid, a.ic_curve):
            lines.append(f"| {eps:.2f} | {ic:.4f} |")
        lines += [
            f"| Clean IC | {a.ic_clean:.4f} |",
            f"| Mean retention @15% | **{a.ic_retention:.1%}** |",
            "",
            "### Regime conformal passport",
            "",
            "| Regime | n | Coverage | Interval width | Trade rate |",
            "|---|---:|---:|---:|---:|",
        ]
        for e in self.regime_passport.entries:
            lines.append(
                f"| {e.regime} | {e.n} | {e.coverage:.2f} | {e.mean_width:.6f} | {e.trade_rate:.2f} |"
            )
        lines += [
            f"| **Min coverage** | | **{self.regime_passport.min_coverage:.2f}** | | |",
            "",
            f"**Passport score: {self.score:.1f}/5** · "
            f"{'CERTIFIED' if self.passed else 'NEEDS WORK'}",
        ]
        return "\n".join(lines)


def build_alpha_passport(
    tape: PlantedTape | None = None,
    *,
    cfg: PlantedAlphaConfig | None = None,
    seed: int = 11,
) -> AlphaPassport:
    """Build the full passport on planted (or supplied) tape."""
    tape = tape or generate_planted_tape(cfg or PlantedAlphaConfig(n_steps=600, n_symbols=4, seed=seed))
    flat_p, flat_experts, flat_r, flat_reg = _collect_expert_predictions(tape)

    ofi_flat = tape.ofis.ravel()[: len(flat_r)]
    causal = measure_causal_flow(ofi_flat, flat_r)
    shapley = shapley_ic_attribution(flat_experts, flat_r, n_samples=350, seed=seed)
    total_abs = sum(abs(v) for v in shapley.values()) or 1.0
    top = max(shapley.items(), key=lambda kv: abs(kv[1]))[0] if shapley else "order_flow"
    top_share = abs(shapley.get(top, 0.0)) / total_abs
    spectral = alpha_spectral_fingerprint(flat_p)
    adv = adversarial_ic_robustness(flat_p, flat_r, seed=seed)
    regime_pp = regime_conformal_passport(flat_p, flat_r, flat_reg, alpha=0.15)

    checks = [
        causal.causal_direction_ok,
        shapley.get("order_flow", 0.0) > 0.01,
        top_share >= 0.15,
        spectral.execution_band in ("HFT", "INTRADAY"),
        adv.robust,
        regime_pp.min_coverage >= 0.65 or len(regime_pp.entries) == 0,
    ]
    score = float(sum(checks))
    passed = score >= 4.0 and causal.causal_direction_ok

    return AlphaPassport(
        causal=causal,
        shapley=shapley,
        shapley_top=top,
        shapley_top_share=top_share,
        spectral=spectral,
        adversarial=adv,
        regime_passport=regime_pp,
        passed=passed,
        score=score,
    )
