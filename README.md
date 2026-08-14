# ATLAS

**Adaptive Trading, Learning, Allocation & Simulation** — v0.10

A desk-grade quant research & execution platform — not a student price-prediction project.

## What a research committee actually reviews

```bash
atlas research          # promotion memo (purged CV, DSR, ablation, capacity, leakage)
atlas passport          # Alpha Causal Passport (TE, Shapley, spectral, adversarial)
atlas integrity         # Meta-labeling, orthogonality, Pareto knee, stress lab
atlas identify          # Identification Lab (e-process, Jordà IRF, HSIC, Geweke, Doob–Meyer)
atlas discover          # Discovery Engine (knockoffs, PID, double ML, signatures, IRM, ACI)
atlas showcase          # full desk showcase
pytest -q               # full desk suite
```

The memo includes:

| Section | Method |
|---|---|
| Leakage audit | PIT joins, label purge, corporate-action availability |
| Predictive power | IC / Rank IC / ICIR / partial IC + bootstrap 95% CI |
| Dependence | Distance correlation, mutual information |
| OOS R² | Campbell–Thompson vs expanding mean; Theil's U |
| Directional | Pesaran–Timmermann, ROC-AUC, hit rate |
| Validation | Purged walk-forward + embargo (López de Prado) |
| HAC t-stat on IC | Newey–West, overlapping labels |
| Diebold–Mariano | vs zero forecast + Harvey–Leybourne–Newbold |
| Clark–West | nested MSPE vs zero |
| Hansen SPA / MCS / White RC | champion vs zero & lag-1 |
| CRPS / CRPSS / Brier / ECE | distributional skill + calibration |
| Quantile buckets | monotonicity of E[r] by predicted quantile |
| Grinold–Kahn FLAM | IR ≈ IC × √breadth × TC |
| Tail battery | Sortino, Calmar, Omega, CVaR, Rachev, Ulcer, K-ratio, Kappa-3 |
| Path | Hurst, Lo–MacKinlay VR, turnover, conviction Sharpe |
| Kelly f* | growth-optimal diagnostic (not a sizer) |
| Alpha decay | IC(h) curve → half-life |
| Ablation | Leave-one-expert-out |
| Capacity | Participation vs Sharpe / impact |
| Costs | Breakeven bps surface |
| Decision | PROMOTE TO PAPER / CONDITIONAL / REJECT |
| **Alpha Causal Passport** | Transfer entropy · Granger · Shapley IC · spectral band · adversarial robustness · regime conformal |
| **Alpha Integrity Suite** | Meta-labeling · expert orthogonality · capacity Pareto knee · stress scenarios · MI efficiency |
| **Identification Lab** | Anytime e-process · Jordà IRF · HSIC · Geweke · Doob–Meyer · IV/2SLS · Cover · CUSUM |
| **Discovery Engine** | Model-X knockoffs · PID · Double ML · path signatures · IRM · ACI · MMD · e-BH |
| **Frontier scores** | Giacomini–White · Vuong · PAC-Bayes IC · W1 skill · PIT · Winkler · minBTR · Kendall τ |

## Causal engine

```text
X → z → p(r|z) → Σ → w* → v* → venue → risk → fills → TCA → learn
```

10-expert MoE · foundation model · conformal abstention · L3/OMS/FIX · factor+CVaR risk.

Strategies are experiments. **ATLAS is the project.**
