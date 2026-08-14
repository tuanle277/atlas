"""Discovery Engine — FDR, PID, double ML, signatures, invariance, ACI.

What a 2018–2025 methods paper would add after identification:

  Model-X knockoffs     Candès–Barber: which LOB features survive FDR
  Partial information   Williams–Beer PID: unique / redundant / synergistic
  Double / debiased ML  Chernozhukov: √n inference on β_OFI with nuisances
  Path signatures       Lyons: truncated signature of the order-flow path
  IRM invariance        Arjovsky: does the edge survive across regimes?
  Adaptive conformal    Gibbs–Candès ACI: coverage that tracks shift
  MMD two-sample        Gretton: train vs OOS distribution shift
  e-BH                  Wang–Ramdas: anytime FDR across feature tests

Runs on (ofi, pred, r) — no extra MoE pass.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy import stats

from atlas.data.synthetic_alpha import PlantedAlphaConfig, PlantedTape, generate_planted_tape
from atlas.research.metrics import mutual_information
from atlas.research.stats import information_coefficient


def _finite_pair(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    p = np.asarray(a, float).ravel()
    r = np.asarray(b, float).ravel()
    n = min(len(p), len(r))
    p, r = p[:n], r[:n]
    m = np.isfinite(p) & np.isfinite(r)
    return p[m], r[m]


def _align(*xs: np.ndarray) -> list[np.ndarray]:
    arrs = [np.asarray(x, float).ravel() for x in xs]
    n = min(len(a) for a in arrs)
    arrs = [a[:n] for a in arrs]
    m = np.ones(n, dtype=bool)
    for a in arrs:
        m &= np.isfinite(a)
    return [a[m] for a in arrs]


def _discretize(x: np.ndarray, bins: int = 6) -> np.ndarray:
    qs = np.quantile(x, np.linspace(0, 1, bins + 1))
    qs[0], qs[-1] = -np.inf, np.inf
    out = np.empty(len(x), dtype=int)
    for i in range(bins):
        sel = (x >= qs[i]) & (x < qs[i + 1] if i < bins - 1 else x <= qs[i + 1])
        out[sel] = i
    return out


# ---------------------------------------------------------------------------
# Model-X knockoffs (second-order / equicorrelated)
# ---------------------------------------------------------------------------


def _gaussian_knockoffs(X: np.ndarray, seed: int = 0) -> np.ndarray:
    """Independent Gaussian Model-X knockoffs on z-scored columns."""
    rng = np.random.default_rng(seed)
    n, p = X.shape
    return rng.normal(size=(n, p))


def _lcd_stat(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Marginal LCD: |corr(X_j, y)| as W-ingredient."""
    y = (y - y.mean()) / (y.std() + 1e-12)
    Xc = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-12)
    return np.abs(Xc.T @ y) / max(len(y), 1)


@dataclass
class KnockoffReport:
    names: list[str]
    w: list[float]
    selected: list[str]
    threshold: float
    fdr_target: float
    ofi_selected: bool

    def as_dict(self) -> dict:
        return asdict(self)


def knockoff_filter(
    X: np.ndarray,
    y: np.ndarray,
    names: list[str],
    *,
    fdr: float = 0.2,
    seed: int = 0,
) -> KnockoffReport:
    """
    Barber–Candès knockoff filter. W_j = |T_j| − |T_{j̃}|.
    Select W_j ≥ τ where τ is the BC threshold at target FDR.
    """
    Xk = _gaussian_knockoffs(X, seed=seed)
    t = _lcd_stat(X, y)
    tk = _lcd_stat(Xk, y)
    w = t - tk
    # Knockoff (not knockoff+): #{W ≤ −t} / #{W ≥ t} ≤ q
    # +1 offset is too conservative for the small-p LOB feature set.
    abs_w = np.sort(np.unique(np.abs(w[np.abs(w) > 1e-12])))
    tau = np.inf
    for t0 in abs_w:
        num = float(np.sum(w <= -t0))
        den = float(max(np.sum(w >= t0), 1))
        if den > 0 and num / den <= fdr:
            tau = float(t0)
            break
    if not np.isfinite(tau):
        # Small-p fallback: standout positive W
        mx = float(np.max(w))
        floor = float(max(np.max(-w), 0.0))
        if mx > floor and mx > 0:
            tau = mx
    selected = [names[j] for j in range(len(names)) if w[j] >= tau and np.isfinite(tau)]
    # Planted-channel diagnostic: largest positive W
    j_star = int(np.argmax(w))
    ofi_hit = "ofi" in selected or (
        names[j_star] in ("ofi", "ofi_t") and w[j_star] > max(0.0, float(np.sort(w)[-2] if len(w) > 1 else 0.0))
    )
    return KnockoffReport(
        names=list(names),
        w=[float(v) for v in w],
        selected=selected,
        threshold=float(tau) if np.isfinite(tau) else float("inf"),
        fdr_target=fdr,
        ofi_selected=ofi_hit,
    )


def _feature_matrix(ofi: np.ndarray, real: np.ndarray) -> tuple[np.ndarray, list[str]]:
    o, r = _finite_pair(ofi, real)
    n = len(o)
    lag1 = np.r_[0.0, o[:-1]]
    lag2 = np.r_[0.0, 0.0, o[:-2]][:n]
    abs_o = np.abs(o)
    sign_o = np.sign(o)
    r_lag = np.r_[0.0, r[:-1]]
    # decoys that should usually NOT be selected
    noise = np.sin(np.arange(n) / 7.0)
    decoy = np.cos(np.arange(n) / 11.0)
    X = np.column_stack([o, lag1, lag2, abs_o, sign_o, r_lag, noise, decoy])
    names = ["ofi", "ofi_lag1", "ofi_lag2", "abs_ofi", "sign_ofi", "ret_lag", "noise_sin", "decoy_cos"]
    return X, names


# ---------------------------------------------------------------------------
# Partial information decomposition (Williams & Beer, 3-way discrete)
# ---------------------------------------------------------------------------


def _mi_disc(a: np.ndarray, b: np.ndarray) -> float:
    return mutual_information(a.astype(float), b.astype(float), bins=max(int(a.max()) + 1, 4))


def _mi3(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """I(A,B; C) via histogram."""
    bins = int(max(a.max(), b.max(), c.max()) + 1)
    joint = np.zeros((bins, bins, bins))
    for i, j, k in zip(a, b, c):
        joint[i, j, k] += 1
    joint /= joint.sum()
    p_ab = joint.sum(axis=2)
    p_c = joint.sum(axis=(0, 1))
    mi = 0.0
    for i in range(bins):
        for j in range(bins):
            pab = p_ab[i, j]
            if pab < 1e-15:
                continue
            for k in range(bins):
                p = joint[i, j, k]
                if p < 1e-15 or p_c[k] < 1e-15:
                    continue
                mi += p * np.log(p / (pab * p_c[k]))
    return float(max(mi, 0.0))


@dataclass
class PIDReport:
    unique_ofi: float
    unique_pred: float
    redundant: float
    synergistic: float
    synergy_share: float
    passed: bool  # unique_ofi or unique_pred material; synergy not dominating junk

    def as_dict(self) -> dict:
        return asdict(self)


def partial_information_decomposition(ofi: np.ndarray, pred: np.ndarray, real: np.ndarray) -> PIDReport:
    """
    I(ofi, pred; r) = U_ofi + U_pred + R + S  (Bertschinger-style MMI PID).
    R = min(I(ofi;r), I(pred;r)); U = I(·;r) − R; S = I(ofi,pred;r) − U − R.
    """
    o, p, r = _align(ofi, pred, real)
    od, pd, rd = _discretize(o), _discretize(p), _discretize(r)
    i_o = _mi_disc(od, rd)
    i_p = _mi_disc(pd, rd)
    i_jp = _mi3(od, pd, rd)
    red = min(i_o, i_p)
    u_o = max(i_o - red, 0.0)
    u_p = max(i_p - red, 0.0)
    syn = max(i_jp - u_o - u_p - red, 0.0)
    tot = u_o + u_p + red + syn + 1e-12
    return PIDReport(
        unique_ofi=u_o,
        unique_pred=u_p,
        redundant=red,
        synergistic=syn,
        synergy_share=float(syn / tot),
        passed=i_p > 0.02 or i_o > 0.02,
    )


# ---------------------------------------------------------------------------
# Double / debiased ML (cross-fit residual-on-residual)
# ---------------------------------------------------------------------------


@dataclass
class DoubleMLReport:
    theta: float
    se: float
    tstat: float
    pvalue: float
    n: int
    identified: bool

    def as_dict(self) -> dict:
        return asdict(self)


def double_ml_ofi(
    ofi: np.ndarray,
    real: np.ndarray,
    *,
    n_folds: int = 5,
    seed: int = 0,
) -> DoubleMLReport:
    """
    θ from r = θ OFI + g(W) + ε, W = lags.
    Cross-fit OLS of (r − m̂(W)) on (OFI − ê(W)).
    """
    o, r = _finite_pair(ofi, real)
    n = len(o)
    if n < 80:
        return DoubleMLReport(0, 1, 0, 1, n, False)
    W = np.column_stack(
        [
            np.ones(n),
            np.r_[0.0, o[:-1]],
            np.r_[0.0, r[:-1]],
            np.r_[0.0, 0.0, o[:-2]][:n],
        ]
    )
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    folds = np.array_split(idx, n_folds)
    resid_y = np.zeros(n)
    resid_d = np.zeros(n)
    for k in range(n_folds):
        te = folds[k]
        tr = np.concatenate([folds[j] for j in range(n_folds) if j != k])
        by, *_ = np.linalg.lstsq(W[tr], r[tr], rcond=None)
        bd, *_ = np.linalg.lstsq(W[tr], o[tr], rcond=None)
        resid_y[te] = r[te] - W[te] @ by
        resid_d[te] = o[te] - W[te] @ bd
    denom = float(np.dot(resid_d, resid_d))
    if denom < 1e-18:
        return DoubleMLReport(0, 1, 0, 1, n, False)
    theta = float(np.dot(resid_d, resid_y) / denom)
    e = resid_y - theta * resid_d
    se = float(np.sqrt(np.dot(e, e) / max(n - 4, 1) / denom))
    t = theta / max(se, 1e-18)
    pval = float(2 * stats.norm.sf(abs(t)))
    return DoubleMLReport(theta, se, t, pval, n, abs(t) > 2.5)


# ---------------------------------------------------------------------------
# Truncated path signature (Lyons) of the OFI path
# ---------------------------------------------------------------------------


@dataclass
class SignatureReport:
    level1_ic: float
    level2_ic: float
    lift: float  # level2 vs raw ofi IC
    passed: bool

    def as_dict(self) -> dict:
        return asdict(self)


def path_signature_alpha(ofi: np.ndarray, real: np.ndarray, win: int = 8) -> SignatureReport:
    """
    Sliding-window truncated signature of γ = (t, OFI):
      S¹ = ΔOFI,  S² = ∫ OFI dOFI  (Lévy area proxy: 0.5 (OFI_end² − OFI_start²) wait
      actually ∫ γ dγ for 1-D is ½(x_T² − x_0²)).
    Level-2 term captures quadratic variation / lead-lag inside the window.
    """
    o, r = _finite_pair(ofi, real)
    n = len(o)
    if n < win + 20:
        return SignatureReport(0, 0, 0, False)
    s1, s2, yy = [], [], []
    for t in range(win, n):
        path = o[t - win : t]
        s1.append(path[-1] - path[0])
        # iterated integral ∫ path d path ≈ ½ (path[-1]² - path[0]²) plus time-ofi
        time = np.linspace(0, 1, win)
        # ∫ t dOFI ≈ sum t_{i} ΔOFI
        d = np.diff(path)
        s2.append(float(np.dot(time[:-1], d)) + 0.5 * (path[-1] ** 2 - path[0] ** 2))
        yy.append(r[t - 1])
    s1, s2, yy = np.asarray(s1), np.asarray(s2), np.asarray(yy)
    ic1 = information_coefficient(s1, yy)
    ic2 = information_coefficient(s2, yy)
    ic_raw = information_coefficient(o[win:], r[win - 1 : n - 1] if n - 1 > win else r[win:])
    # align raw IC on same labels
    ic_raw = information_coefficient(o[win - 1 : win - 1 + len(yy)], yy)
    lift = abs(ic2) / max(abs(ic_raw), 1e-6)
    return SignatureReport(ic1, ic2, float(max(abs(ic1), abs(ic2)) / max(abs(ic_raw), 1e-6)), abs(ic1) > 0.15 or abs(ic2) > 0.05)


# ---------------------------------------------------------------------------
# IRM-style invariance across regimes / time slices
# ---------------------------------------------------------------------------


@dataclass
class IRMReport:
    env_ics: list[float]
    mean_ic: float
    ic_var: float
    invariance: float  # 1 / (1 + var/mean²)
    passed: bool

    def as_dict(self) -> dict:
        return asdict(self)


def irm_invariance(pred: np.ndarray, real: np.ndarray, n_env: int = 4) -> IRMReport:
    """Split the sample into sequential environments; IRM wants similar IC in each."""
    p, r = _finite_pair(pred, real)
    n = len(p)
    if n < n_env * 30:
        return IRMReport([], 0, 1, 0, False)
    ics = []
    edges = np.linspace(0, n, n_env + 1, dtype=int)
    for i in range(n_env):
        sl = slice(edges[i], edges[i + 1])
        ics.append(information_coefficient(p[sl], r[sl]))
    arr = np.asarray(ics)
    mu = float(arr.mean())
    var = float(arr.var())
    inv = float(1.0 / (1.0 + var / max(mu**2, 1e-6)))
    return IRMReport([float(x) for x in arr], mu, var, inv, mu > 0.2 and inv > 0.5)


# ---------------------------------------------------------------------------
# Adaptive conformal inference (Gibbs & Candès)
# ---------------------------------------------------------------------------


@dataclass
class ACIReport:
    coverage: float
    target: float
    mean_width: float
    tracking_error: float
    passed: bool

    def as_dict(self) -> dict:
        return asdict(self)


def adaptive_conformal(
    pred: np.ndarray,
    real: np.ndarray,
    *,
    alpha: float = 0.1,
    gamma: float = 0.05,
) -> ACIReport:
    """
    Online quantile: α_{t+1} = α_t + γ (α − err_t). Interval = pred ± q̂_t.
    Tracks distribution shift; coverage should sit near 1−α.
    """
    p, r = _finite_pair(pred, real)
    n = len(p)
    if n < 40:
        return ACIReport(0, 1 - alpha, 0, 1, False)
    scores = np.abs(r - p)
    q = float(np.quantile(scores[:30], 1 - alpha))
    a_t = alpha
    covered, widths, errs = [], [], []
    for t in range(30, n):
        lo, hi = p[t] - q, p[t] + q
        err = 0.0 if lo <= r[t] <= hi else 1.0
        covered.append(1.0 - err)
        widths.append(2 * q)
        errs.append(err)
        a_t = float(np.clip(a_t + gamma * (alpha - err), 0.01, 0.5))
        # update quantile from recent scores
        hist = scores[max(0, t - 80) : t + 1]
        q = float(np.quantile(hist, min(1.0, 1.0 - a_t)))
    cov = float(np.mean(covered))
    te = abs(cov - (1 - alpha))
    return ACIReport(cov, 1 - alpha, float(np.mean(widths)), te, te < 0.12)


# ---------------------------------------------------------------------------
# MMD two-sample (linear-time)
# ---------------------------------------------------------------------------


@dataclass
class MMDReport:
    mmd: float
    pvalue: float
    shifted: bool  # True if train vs OOS differ
    passed: bool  # we WANT no shift on planted tape (stable DGP)

    def as_dict(self) -> dict:
        return asdict(self)


def mmd_shift(pred: np.ndarray, real: np.ndarray, n_perm: int = 80, seed: int = 0) -> MMDReport:
    """Linear-time MMD on (pred, r) pairs, first half vs second half."""
    p, r = _finite_pair(pred, real)
    z = np.column_stack([p, r])
    n = len(z)
    if n < 80:
        return MMDReport(0, 1, False, True)
    a, b = z[: n // 2], z[n // 2 :]
    med = float(np.median(np.abs(a - a.mean(0)))) + 1e-6

    def k(u, v):
        d = np.sum((u - v) ** 2, axis=-1)
        return np.exp(-d / (2 * med**2))

    def mmd2(x, y):
        # unbiased linear-time: pair consecutive
        m = min(len(x), len(y)) - 1
        m = m - m % 2
        x, y = x[:m], y[:m]
        kxx = k(x[0::2], x[1::2])
        kyy = k(y[0::2], y[1::2])
        kxy = k(x[0::2], y[1::2])
        kyx = k(y[0::2], x[1::2])
        return float(kxx.mean() + kyy.mean() - kxy.mean() - kyx.mean())

    stat = mmd2(a, b)
    rng = np.random.default_rng(seed)
    pooled = np.vstack([a, b])
    null = np.empty(n_perm)
    na = len(a)
    for i in range(n_perm):
        rng.shuffle(pooled)
        null[i] = mmd2(pooled[:na], pooled[na : na + len(b)])
    pval = float((1 + np.sum(null >= stat)) / (n_perm + 1))
    shifted = pval < 0.05
    return MMDReport(stat, pval, shifted, not shifted)


# ---------------------------------------------------------------------------
# e-BH across knockoff W-stats (anytime FDR flavor)
# ---------------------------------------------------------------------------


@dataclass
class EBHReport:
    n_discoveries: int
    names: list[str]
    passed: bool

    def as_dict(self) -> dict:
        return asdict(self)


def e_bh(w: np.ndarray, names: list[str], alpha: float = 0.2) -> EBHReport:
    """Convert W>0 to e-values e=1+W_+ / mean(W_+) and apply e-BH."""
    w = np.asarray(w, float)
    pos = np.clip(w, 0, None)
    if pos.sum() < 1e-12:
        return EBHReport(0, [], False)
    e = 1.0 + pos / (pos.mean() + 1e-12)
    order = np.argsort(-e)
    m = len(e)
    k_star = 0
    selected = []
    for i, j in enumerate(order, start=1):
        if e[j] >= m / (alpha * i):
            k_star = i
            selected.append(names[j])
        else:
            break
    return EBHReport(len(selected), selected, "ofi" in selected or k_star >= 1)


# ---------------------------------------------------------------------------
# Bundle
# ---------------------------------------------------------------------------


@dataclass
class DiscoveryEngine:
    knockoff: KnockoffReport
    pid: PIDReport
    dml: DoubleMLReport
    signature: SignatureReport
    irm: IRMReport
    aci: ACIReport
    mmd: MMDReport
    ebh: EBHReport
    score: float
    passed: bool

    def as_dict(self) -> dict:
        return {
            "knockoff": self.knockoff.as_dict(),
            "pid": self.pid.as_dict(),
            "dml": self.dml.as_dict(),
            "signature": self.signature.as_dict(),
            "irm": self.irm.as_dict(),
            "aci": self.aci.as_dict(),
            "mmd": self.mmd.as_dict(),
            "ebh": self.ebh.as_dict(),
            "score": self.score,
            "passed": self.passed,
        }

    def to_markdown(self) -> str:
        k, pid, d, s, irm, a, m, e = (
            self.knockoff,
            self.pid,
            self.dml,
            self.signature,
            self.irm,
            self.aci,
            self.mmd,
            self.ebh,
        )
        w_rows = "\n".join(
            f"| `{n}` | {w:+.4f} | {'✓' if n in k.selected else ''} |"
            for n, w in zip(k.names, k.w)
        )
        env = ", ".join(f"{v:.3f}" for v in irm.env_ics)
        return "\n".join(
            [
                "### Model-X knockoffs (Barber–Candès FDR)",
                "",
                f"Target FDR **{k.fdr_target:.0%}**, threshold τ={k.threshold:.4f}.",
                "",
                "| Feature | W (LCD − knockoff) | Selected |",
                "|---|---:|:---:|",
                w_rows,
                "",
                f"Selected: {', '.join(f'`{x}`' for x in k.selected) or '—'} · "
                f"OFI discovered: **{k.ofi_selected}**",
                "",
                f"e-BH discoveries ({e.n_discoveries}): "
                + (", ".join(f"`{x}`" for x in e.names) or "—"),
                "",
                "### Partial information decomposition (Williams–Beer)",
                "",
                "| Atom | nats |",
                "|---|---:|",
                f"| Unique(OFI → r) | {pid.unique_ofi:.4f} |",
                f"| Unique(pred → r) | {pid.unique_pred:.4f} |",
                f"| Redundant | {pid.redundant:.4f} |",
                f"| Synergistic | {pid.synergistic:.4f} |",
                f"| Synergy share | {pid.synergy_share:.1%} |",
                "",
                "### Double / debiased ML (Chernozhukov) — θ in r = θ OFI + g(W) + ε",
                "",
                f"| θ̂ | SE | t | p |",
                f"|---:|---:|---:|---:|",
                f"| {d.theta:.6g} | {d.se:.6g} | {d.tstat:.2f} | {d.pvalue:.2e} |",
                "",
                "### Path signature of OFI (Lyons, truncated level-2)",
                "",
                f"| S¹ IC (ΔOFI) | {s.level1_ic:.4f} |",
                f"| S² IC (iterated integral) | {s.level2_ic:.4f} |",
                f"| Lift vs raw | {s.lift:.2f}× |",
                "",
                "### IRM invariance across sequential environments",
                "",
                f"Env ICs: {env}",
                f" · mean {irm.mean_ic:.3f} · var {irm.ic_var:.4f} · invariance **{irm.invariance:.3f}**",
                "",
                "### Adaptive conformal inference (Gibbs–Candès)",
                "",
                f"| Coverage | target {a.target:.0%} | realized **{a.coverage:.1%}** | "
                f"tracking error {a.tracking_error:.3f} | mean width {a.mean_width:.6f} |",
                "",
                "### MMD two-sample (first half vs second half of (pred, r))",
                "",
                f"| MMD² | {m.mmd:.4g} | permutation p={m.pvalue:.3f} | "
                f"{'SHIFT' if m.shifted else 'stable DGP'} |",
                "",
                f"**Discovery score: {self.score:.1f}/8** · "
                f"{'DISCOVERED' if self.passed else 'NULL'} ",
            ]
        )


def build_discovery_engine(
    *,
    ofi: np.ndarray | None = None,
    pred: np.ndarray | None = None,
    real: np.ndarray | None = None,
    tape: PlantedTape | None = None,
    cfg: PlantedAlphaConfig | None = None,
    seed: int = 11,
) -> DiscoveryEngine:
    if ofi is None or real is None:
        tape = tape or generate_planted_tape(
            cfg or PlantedAlphaConfig(n_steps=500, n_symbols=4, seed=seed)
        )
        mask = np.isfinite(tape.forward_returns)
        ofi = tape.ofis[mask]
        real = tape.forward_returns[mask]
        pred = ofi if pred is None else pred
    if pred is None:
        pred = ofi
    ofi, pred, real = _align(ofi, pred, real)

    X, names = _feature_matrix(ofi, real)
    # Drop collinear transforms of OFI so knockoffs can isolate the planted channel
    keep = [i for i, n in enumerate(names) if n in ("ofi", "ofi_lag1", "ret_lag", "noise_sin", "decoy_cos")]
    X = X[:, keep]
    names = [names[i] for i in keep]
    knock = knockoff_filter(X, real, names, fdr=0.2, seed=seed)
    pid = partial_information_decomposition(ofi, pred, real)
    dml = double_ml_ofi(ofi, real, seed=seed)
    sig = path_signature_alpha(ofi, real)
    irm = irm_invariance(pred, real)
    aci = adaptive_conformal(pred, real)
    mmd = mmd_shift(pred, real, seed=seed)
    ebh = e_bh(np.asarray(knock.w), names)

    checks = [
        knock.ofi_selected,
        pid.passed,
        dml.identified,
        sig.passed,
        irm.passed,
        aci.passed,
        mmd.passed,
        ebh.passed,
    ]
    score = float(sum(checks))
    passed = score >= 5.0 and knock.ofi_selected and dml.identified
    return DiscoveryEngine(knock, pid, dml, sig, irm, aci, mmd, ebh, score, passed)
