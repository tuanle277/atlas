# Professional Research Desk

What separates ATLAS from a student trading project is the **research committee artifact**.

## Generate a promotion memo

```bash
atlas research
# → research/reports/promotion_memo_*.md
```

## What the memo contains

1. **Leakage audit** — PIT joins, label purge, corporate-action `availability_time`
2. **IC / Rank IC / ICIR / partial IC** with **bootstrap 95% CIs**
3. **Distance correlation** and histogram **mutual information**
4. **Purged walk-forward + embargo** (López de Prado)
5. **Probabilistic Sharpe** and **Deflated Sharpe** (Bailey & López de Prado)
6. **HAC t-stat**, **Diebold–Mariano + HLN**, **Clark–West**
7. **Hansen SPA**, **MCS**, **White Reality Check**
8. **CRPS / CRPSS / Brier skill / ECE**, quantile-bucket monotonicity
9. **Pesaran–Timmermann**, **ROC-AUC**, Campbell–Thompson **OOS R²**, Theil's U
10. **Grinold–Kahn FLAM** (IC × √breadth × TC)
11. **Sortino / Calmar / Omega / CVaR / Rachev / Ulcer / K-ratio / Kappa-3**
12. **Hurst, Lo–MacKinlay VR, turnover, conviction Sharpe**
13. **Alpha decay curve** → half-life for execution urgency
14. **Leave-one-expert-out ablation**
15. **Capacity curve** (participation vs Sharpe / impact)
16. **Cost sensitivity** → breakeven bps
17. **Pass/fail checklist** → `PROMOTE TO PAPER` / `CONDITIONAL` / `REJECT`

## Alpha Causal Passport (novel)

```bash
atlas passport
# or embedded as §10 in `atlas research` memos
```

Answers questions IC/Sharpe cannot:

| Check | Method |
|---|---|
| Causal direction | Transfer entropy + lead vs reverse IC (anti-leakage) |
| Fair expert credit | Shapley IC attribution (game-theoretic) |
| Execution band | FFT spectral fingerprint (HFT / INTRADAY / SWING) |
| Robustness | Adversarial IC retention under feature jitter |
| Regime passport | Per-regime conformal coverage certificate |

Passport score ≥4/5 + causal OK → +0.5 on promotion score.

## Alpha Integrity Suite (novel)

```bash
atlas integrity
# or embedded as §11 in `atlas research` memos
```

Proves the strategy is *tradeable* and *stress-resilient*, not just predictive:

| Check | Method |
|---|---|
| Meta-labeling | López de Prado — when to act on primary signals (lift vs base rate) |
| Expert orthogonality | Correlation matrix, effective # experts, redundancy index |
| Capacity Pareto knee | Sharpe vs participation frontier + bootstrap CI on knee |
| Stress lab | Vol spike, spread blowout, sign noise, latency, attenuation |
| Information efficiency | MI(pred,r) / MI(ofi,r) capture ratio |

Integrity certified (≥4/5) → +0.5 on promotion score.

## Identification Lab (research-level)

```bash
atlas identify
# or embedded as §12 in `atlas research` memos
```

This is identification, not another scorecard. Methods a 2020s paper would actually run:

| Check | Method |
|---|---|
| Anytime-valid inference | Howard–Ramdas e-process — peek at IC without inflating Type I |
| Local projections | Jordà (2005) IRF of returns to an OFI shock + HAC bands |
| Kernel CI | Gretton HSIC — nonlinear dependence / residual leakage |
| Spectral causality | Geweke (1982) F_{OFI→r}(ω) vs F_{r→OFI}(ω) |
| PnL decomposition | Doob–Meyer: predictable compensator vs martingale luck |
| IV / 2SLS | Lagged OFI instruments contemporaneous flow |
| No-regret | Cover universal portfolio as a benchmark |
| Structural break | CUSUM / Page on rolling IC — is the edge still alive? |

Identified (≥5/8 + e-process + IRF) → +0.5 on promotion score.

## Discovery Engine (research-level)

```bash
atlas discover
# or embedded as §13 in `atlas research` memos
```

FDR-controlled feature discovery and modern causal ML — after identification, *what* is discovered:

| Check | Method |
|---|---|
| Model-X knockoffs | Barber–Candès: which LOB features survive target FDR |
| e-BH | Wang–Ramdas anytime FDR across W-statistics |
| Partial information | Williams–Beer unique / redundant / synergistic atoms |
| Double ML | Chernozhukov √n inference on β_OFI with cross-fit nuisances |
| Path signatures | Lyons truncated signature of the OFI path |
| IRM | Arjovsky invariance of IC across sequential environments |
| Adaptive conformal | Gibbs–Candès ACI — coverage that tracks shift |
| MMD | Gretton two-sample: first half vs second half of (pred, r) |

Discovered (≥5/8 + knockoff OFI + DML) → +0.5 on promotion score.

## Pass bar (tests)

```bash
pytest tests/test_professional.py tests/test_metrics.py tests/test_passport.py tests/test_integrity.py tests/test_identify.py tests/test_discovery.py -q
```

A planted microstructure edge must:

- Survive purged CV
- Clear DSR after multiple-testing correction
- Show material ablation for `order_flow`
- Pass leakage audit
- Beat zero on DM / Clark–West / White RC
- Score ≥ 8 → **PROMOTE TO PAPER**
