"""Strategy promotion memo — the artifact a research committee reviews."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from atlas.data.synthetic_alpha import PlantedAlphaConfig, generate_planted_tape, oracle_ic
from atlas.research.benchmark import AlphaRecoveryBenchmark
from atlas.research.diagnostics import (
    capacity_analysis,
    cost_sensitivity,
    estimate_alpha_decay,
    expert_ablation,
)
from atlas.research.leakage import LeakageAuditor
from atlas.research.stats import (
    PurgedWalkForward,
    bootstrap_metric,
    deflated_sharpe_ratio,
    information_coefficient,
    probabilistic_sharpe_ratio,
    rank_ic,
    sharpe_ratio,
)
from atlas.research.discovery import build_discovery_engine
from atlas.research.identify import build_identification_lab
from atlas.research.integrity import build_integrity_suite
from atlas.research.passport import build_alpha_passport
from atlas.research.metrics import compute_desk_metrics
from atlas.research.scores import compute_frontier_scores
from atlas.alpha.fusion import MicrostructureAlpha
from atlas.market.state import MarketStateEngine


@dataclass
class PromotionMemo:
    """Full professional research package."""

    title: str
    generated_at: str
    sections: dict = field(default_factory=dict)
    recommendation: str = "REJECT"
    score: float = 0.0

    def to_markdown(self) -> str:
        s = self.sections
        lines = [
            f"# {self.title}",
            "",
            f"*Generated: {self.generated_at}*",
            "",
            f"## Recommendation: **{self.recommendation}** (score {self.score:.2f}/10)",
            "",
            "---",
            "",
            "## 1. Executive Summary",
            "",
            s.get("executive", ""),
            "",
            "## 2. Data & Leakage Audit",
            "",
            s.get("leakage", ""),
            "",
            "## 3. Predictive Power",
            "",
            s.get("predictive", ""),
            "",
            "## 3b. Desk Metric Battery",
            "",
            s.get("desk_metrics", ""),
            "",
            "## 3c. Directional, Distributional & Dependence",
            "",
            s.get("skill_extra", ""),
            "",
            "## 3d. Frontier Scores",
            "",
            s.get("frontier", ""),
            "",
            "## 4. Purged Walk-Forward & Multiple Testing",
            "",
            s.get("validation", ""),
            "",
            "## 5. Alpha Decay",
            "",
            s.get("decay", ""),
            "",
            "## 6. Expert Ablation",
            "",
            s.get("ablation", ""),
            "",
            "## 7. Capacity & Cost Sensitivity",
            "",
            s.get("capacity", ""),
            "",
            "## 8. Risk, Tails & Path Diagnostics",
            "",
            s.get("risk", ""),
            "",
            "## 8b. Grinold–Kahn FLAM",
            "",
            s.get("flam", ""),
            "",
            "## 8c. Path Microstructure",
            "",
            s.get("path_micro", ""),
            "",
            "## 9. Promotion Criteria Checklist",
            "",
            s.get("checklist", ""),
            "",
            "## 10. Alpha Causal Passport",
            "",
            s.get("passport", ""),
            "",
            "## 11. Alpha Integrity Suite",
            "",
            s.get("integrity", ""),
            "",
            "## 12. Identification Lab",
            "",
            s.get("identify", ""),
            "",
            "## 13. Discovery Engine",
            "",
            s.get("discovery", ""),
            "",
            "---",
            "",
            "*ATLAS Research Desk — not investment advice. Internal research artifact.*",
            "",
        ]
        return "\n".join(lines)


@dataclass
class ResearchDesk:
    """
    Runs the full professional evaluation pipeline and emits a promotion memo.
    This is what separates a student project from desk-grade research.
    """

    n_trials_for_dsr: int = 20  # assumed independent configs tried
    output_dir: Path = field(default_factory=lambda: Path("research/reports"))

    def run_promotion_study(self, seed: int = 11) -> PromotionMemo:
        cfg = PlantedAlphaConfig(n_steps=800, n_symbols=4, seed=seed, ofi_coef=9e-5, noise=8e-5)
        tape = generate_planted_tape(cfg)
        T, N = tape.ofis.shape

        # Predictions
        preds = np.zeros((T, N))
        for j in range(N):
            eng = MarketStateEngine()
            alpha = MicrostructureAlpha()
            for t in range(T):
                st = eng.update(tape.books[t][j], ofi=float(tape.ofis[t, j]))
                preds[t, j] = alpha.predict(st).mu

        mask = np.isfinite(tape.forward_returns)
        flat_p = preds[mask]
        flat_r = tape.forward_returns[mask]

        # Purged CV ICs
        pw = PurgedWalkForward(n_splits=5, train_ratio=0.55, embargo_frac=0.02, purge_horizon=1)
        fold_ics = []
        oos_pnl = []
        for sp in pw.split(T - 1):
            # test predictions
            tp, tr = [], []
            for t in sp.test_idx:
                if t >= T - 1:
                    continue
                for j in range(N):
                    if np.isfinite(tape.forward_returns[t, j]):
                        tp.append(preds[t, j])
                        tr.append(float(tape.forward_returns[t, j]))
                        # trade
                        if abs(preds[t, j]) > 2e-5:
                            oos_pnl.append(np.sign(preds[t, j]) * float(tape.forward_returns[t, j]) - 2e-5)
            if len(tp) > 5:
                fold_ics.append(information_coefficient(np.array(tp), np.array(tr)))

        oos = np.asarray(oos_pnl) if oos_pnl else np.zeros(1)
        ic = information_coefficient(flat_p, flat_r)
        ric = rank_ic(flat_p, flat_r)
        ic_boot = bootstrap_metric(flat_p, flat_r, information_coefficient, n_boot=300, seed=seed)
        sr = float(oos.mean() / (oos.std() + 1e-12) * np.sqrt(len(oos)))
        psr = probabilistic_sharpe_ratio(oos, sr_benchmark=0.0, periods_per_year=1.0)
        dsr = deflated_sharpe_ratio(oos, n_trials=self.n_trials_for_dsr, periods_per_year=1.0)

        dm = compute_desk_metrics(
            flat_p,
            flat_r,
            pred_2d=preds,
            real_2d=tape.forward_returns,
            sigma=np.full_like(flat_p, float(np.std(flat_r - flat_p) + 1e-8)),
            seed=seed,
        )
        frontier = compute_frontier_scores(
            flat_p,
            flat_r,
            sigma=np.full_like(flat_p, float(np.std(flat_r - flat_p) + 1e-8)),
            ic_tstat=dm.ic_tstat,
        )

        # Decay on first symbol
        decay = estimate_alpha_decay(preds[:, 0], tape.forward_returns[:, 0], max_horizon=15)
        abl = expert_ablation(PlantedAlphaConfig(n_steps=300, n_symbols=2, seed=seed))
        cap = capacity_analysis(flat_p, flat_r)
        cost = cost_sensitivity(flat_p, flat_r)
        leak = LeakageAuditor().run(labels_horizon=1, train_end=400, test_start=401)

        # Classic benchmark
        bench = AlphaRecoveryBenchmark(cfg, min_ic=0.2, min_sharpe=0.5, cost=2e-5).run()

        # Scorecard 0-10
        score = 0.0
        score += 2.0 if leak.passed else 0.0
        score += 2.0 if ic > 0.3 else max(0.0, ic) * 2
        score += 1.5 if (fold_ics and float(np.mean(fold_ics)) > 0.2) else 0.0
        score += 1.5 if dsr > 0.9 else max(0.0, dsr) * 1.5
        score += 1.0 if 0 < decay.half_life_steps < 15 else 0.5
        score += 1.0 if cost.breakeven_bps >= 1.0 else 0.3
        score += 1.0 if bench.passed else 0.0
        score = float(min(10.0, score))

        passport = build_alpha_passport(tape=tape, seed=seed)
        integrity = build_integrity_suite(tape=tape, seed=seed)
        ident = build_identification_lab(
            tape=tape, seed=seed, pred=flat_p, real=flat_r, ofi=tape.ofis[mask]
        )
        disco = build_discovery_engine(
            ofi=tape.ofis[mask], pred=flat_p, real=flat_r, seed=seed
        )
        if passport.passed:
            score = float(min(10.0, score + 0.5))
        if integrity.passed:
            score = float(min(10.0, score + 0.5))
        if ident.passed:
            score = float(min(10.0, score + 0.5))
        if disco.passed:
            score = float(min(10.0, score + 0.5))

        if score >= 8.0 and leak.passed and passport.causal.causal_direction_ok:
            rec = "PROMOTE TO PAPER"
        elif score >= 6.0 and leak.passed:
            rec = "CONDITIONAL — more capacity work"
        else:
            rec = "REJECT"

        memo = PromotionMemo(
            title="ATLAS Microstructure OFI Strategy — Promotion Memo",
            generated_at=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
            recommendation=rec,
            score=score,
        )

        memo.sections["executive"] = (
            f"Planted-edge validation study on synthetic L2 tape (T={cfg.n_steps}, N={cfg.n_symbols}).\n\n"
            f"- Oracle IC: **{oracle_ic(tape):.4f}**\n"
            f"- Model IC: **{ic:.4f}** (95% CI [{ic_boot.ci_low:.4f}, {ic_boot.ci_high:.4f}])\n"
            f"- HAC t-stat (IC): **{dm.ic_tstat:.2f}** (p={dm.ic_pvalue:.2e})\n"
            f"- Rank IC: **{ric:.4f}** · CS-IC **{dm.cs_ic:.4f}** · TS-IC **{dm.ts_ic:.4f}** · ICIR **{dm.icir:.2f}**\n"
            f"- Partial IC (net of lag-r): **{dm.partial_ic:.4f}** · dCor **{dm.dcor:.3f}** · MI **{dm.mi:.3f}**\n"
            f"- OOS R² (Campbell–Thompson): **{dm.oos_r2:.3f}** · Theil U **{dm.theil_u:.3f}**\n"
            f"- Hit **{dm.hit_rate:.3f}** · PT t **{dm.pt_tstat:.2f}** · ROC-AUC **{dm.roc_auc:.3f}**\n"
            f"- FLAM implied IR: **{dm.flam_implied_ir:.2f}** (IC×√BR×TC, BR={dm.flam_breadth:.0f}, TC={dm.flam_tc:.2f})\n"
            f"- DM t=**{dm.dm_tstat:.2f}** (HLN **{dm.dm_hln:.2f}**) · CW t=**{dm.clark_west_t:.2f}**\n"
            f"- SPA p=**{dm.spa_pvalue:.3f}** · MCS p=**{dm.mcs_pvalue:.3f}** · White RC p=**{dm.white_rc_pvalue:.3f}**\n"
            f"- CRPS **{dm.crps:.6f}** · CRPSS **{dm.crpss:.3f}** · Brier skill **{dm.brier_skill:.3f}** · ECE **{dm.ece:.3f}**\n"
            f"- OOS Sharpe: **{sr:.2f}** · Sortino **{dm.sortino:.2f}** · Omega **{dm.omega:.2f}** · Calmar **{dm.calmar:.2f}**\n"
            f"- PF **{dm.profit_factor:.2f}** · GTP **{dm.gain_to_pain:.2f}** · Rachev **{dm.rachev:.2f}** · UPI **{dm.upi:.2f}**\n"
            f"- CVaR95 **{dm.cvar_95:.6f}** · CF-VaR **{dm.cf_var_95:.6f}** · Kelly f* **{dm.kelly:.3f}**\n"
            f"- Probabilistic SR: **{psr:.3f}** · Deflated SR (N={self.n_trials_for_dsr}): **{dsr:.3f}**\n"
            f"- Alpha half-life: **{decay.half_life_steps:.1f}** steps\n"
            f"- Cost breakeven: **{cost.breakeven_bps:.1f}** bps · participation **{cap.optimal_participation:.0%}**\n"
            f"- Causal passport: TE ratio **{passport.causal.te_ratio:.2f}** · Shapley top **`{passport.shapley_top}`** · "
            f"spectral **{passport.spectral.execution_band}** · adv retention **{passport.adversarial.ic_retention:.0%}**\n"
            f"- Integrity: meta lift **{integrity.meta.lift:.2f}×** · effective experts **{integrity.ortho.effective_experts:.1f}** · "
            f"knee **{integrity.frontier.knee_participation:.0%}** · stress IC ret **{integrity.stress.worst_ic_retention:.0%}**\n"
            f"- Identification: anytime-p **{ident.eprocess.anytime_pvalue:.2e}** · IRF peak h=**{ident.irf.peak_horizon}** · "
            f"Doob predictable **{ident.doob.predictable_share:.0%}** · Cover beat **{ident.cover.beat_cover}** · "
            f"{'IDENTIFIED' if ident.passed else 'UNDER-IDENTIFIED'}\n"
            f"- Discovery: knockoff OFI **{disco.knockoff.ofi_selected}** · DML t=**{disco.dml.tstat:.1f}** · "
            f"IRM inv **{disco.irm.invariance:.2f}** · ACI cov **{disco.aci.coverage:.0%}** · "
            f"{'DISCOVERED' if disco.passed else 'NULL'}\n"
            f"- Frontier: GW t=**{frontier.gw_tstat:.2f}** · Vuong z=**{frontier.vuong_z:.2f}** · "
            f"PAC-Bayes IC **{frontier.pacbayes_ic:.3f}** · W1 skill **{frontier.w1_skill:.2f}** · "
            f"Kendall τ **{frontier.kendall_tau:.3f}** · minBTR **{frontier.min_btr:.0f}**\n"
        )

        leak_lines = ["| Check | Status | Detail |", "|---|---|---|"]
        for f in leak.findings:
            st = "PASS" if f.passed else "FAIL"
            leak_lines.append(f"| `{f.name}` | **{st}** | {f.detail} |")
        memo.sections["leakage"] = "\n".join(leak_lines) + f"\n\nAudit passed: **{leak.passed}**"

        memo.sections["predictive"] = (
            f"| Metric | Value |\n|---|---|\n"
            f"| IC | {ic:.4f} |\n"
            f"| Rank IC | {ric:.4f} |\n"
            f"| HAC t-stat / p | {dm.ic_tstat:.2f} / {dm.ic_pvalue:.2e} |\n"
            f"| Cross-sectional IC | {dm.cs_ic:.4f} |\n"
            f"| Time-series IC | {dm.ts_ic:.4f} |\n"
            f"| ICIR (rolling) | {dm.icir:.3f} |\n"
            f"| Partial IC (net lag-r) | {dm.partial_ic:.4f} |\n"
            f"| Distance correlation | {dm.dcor:.4f} |\n"
            f"| Mutual information (nats) | {dm.mi:.4f} |\n"
            f"| Bootstrap IC 95% CI | [{ic_boot.ci_low:.4f}, {ic_boot.ci_high:.4f}] |\n"
            f"| Hit rate (bench) | {bench.hit_rate:.3f} |\n"
            f"| OOS R² (Campbell–Thompson) | {dm.oos_r2:.4f} |\n"
            f"| Theil's U | {dm.theil_u:.4f} |\n"
            f"| CRPS | {dm.crps:.6f} |\n"
            f"| CRPSS vs climatology | {dm.crpss:.4f} |\n"
            f"| Directional ECE | {dm.ece:.4f} |\n"
            f"| Quantile-bucket Spearman | {dm.bucket_mono:.3f} |\n"
        )

        bkt = dm.buckets
        bkt_rows = "\n".join(
            f"| Q{row['bucket']} | {row['n']} | {row['mean_pred']:+.6f} | {row['mean_real']:+.6f} | {row['hit_rate']:.3f} |"
            for row in bkt
        ) or "| — | — | — | — | — |"
        memo.sections["desk_metrics"] = (
            f"### Forecast skill tests\n\n"
            f"| Test | Statistic | p-value |\n|---|---|---|\n"
            f"| Diebold–Mariano vs zero forecast | {dm.dm_tstat:.3f} | {dm.dm_pvalue:.2e} |\n"
            f"| Harvey–Leybourne–Newbold (small-sample DM) | {dm.dm_hln:.3f} | — |\n"
            f"| Clark–West nested MSPE vs zero | {dm.clark_west_t:.3f} | {dm.clark_west_p:.2e} |\n"
            f"| Pesaran–Timmermann directional | {dm.pt_tstat:.3f} | {dm.pt_pvalue:.2e} |\n"
            f"| Hansen SPA vs {{zero, lag-1}} (H0: champ best) | — | {dm.spa_pvalue:.3f} |\n"
            f"| MCS inclusion (champion vs rivals) | — | {dm.mcs_pvalue:.3f} |\n"
            f"| White Reality Check (H0: nothing beats zero) | — | {dm.white_rc_pvalue:.3f} |\n"
            f"| Ljung–Box on strategy PnL (lag 10) | — | {dm.ljung_box_p:.3f} |\n"
            f"| Lo–MacKinlay VR(2) | {dm.vr:.3f} | {dm.vr_pvalue:.3f} |\n\n"
            f"### Predicted-quantile buckets (must be monotonic)\n\n"
            f"| Bucket | N | E[pred] | E[realized] | Hit |\n|---|---|---|---|---|\n{bkt_rows}\n"
        )

        memo.sections["skill_extra"] = (
            f"| Metric | Value | Read |\n|---|---|---|\n"
            f"| Hit rate | {dm.hit_rate:.3f} | directional accuracy |\n"
            f"| ROC-AUC | {dm.roc_auc:.3f} | ranking of up-days |\n"
            f"| Brier | {dm.brier:.4f} | quadratic probability score |\n"
            f"| Brier skill | {dm.brier_skill:.3f} | vs climatology; >0 is skill |\n"
            f"| Log score | {dm.log_score:.3f} | Gaussian predictive density |\n"
            f"| Conviction Sharpe (top 20% \\|pred\\|) | {dm.conviction_sharpe:.2f} | size where it counts |\n"
        )
        memo.sections["frontier"] = frontier.to_markdown()

        memo.sections["flam"] = (
            f"Grinold–Kahn: IR ≈ IC × √breadth × TC\n\n"
            f"| Piece | Value |\n|---|---|\n"
            f"| IC | {dm.flam_ic:.4f} |\n"
            f"| Breadth (AR(1)-adjusted) | {dm.flam_breadth:.1f} |\n"
            f"| Transfer coefficient | {dm.flam_tc:.4f} |\n"
            f"| Implied IR | {dm.flam_implied_ir:.3f} |\n"
            f"| Realized IR | {dm.flam_realized_ir:.3f} |\n"
            f"| Residual (realized − implied) | {dm.flam_realized_ir - dm.flam_implied_ir:.3f} |\n"
        )

        fold_str = ", ".join(f"{x:.3f}" for x in fold_ics)
        memo.sections["validation"] = (
            f"Purged walk-forward with embargo (López de Prado).\n\n"
            f"- Folds: {len(fold_ics)}\n"
            f"- Fold ICs: {fold_str}\n"
            f"- Mean fold IC: **{np.mean(fold_ics):.4f}**\n"
            f"- PSR: **{psr:.3f}** (P(SR>0))\n"
            f"- DSR: **{dsr:.3f}** after {self.n_trials_for_dsr} trials\n"
            f"- Classical bench passed: **{bench.passed}**\n"
        )

        decay_rows = "\n".join(
            f"| {h} | {icv:.4f} |" for h, icv in zip(decay.horizons[:8], decay.ics[:8])
        )
        memo.sections["decay"] = (
            f"| Horizon (steps) | IC |\n|---|---|\n{decay_rows}\n\n"
            f"Estimated half-life: **{decay.half_life_steps:.2f}** steps. "
            f"Execution urgency must match this decay.\n"
        )

        abl_rows = "\n".join(f"| `{n}` | {d:.5f} |" for n, d in abl.ranking[:8])
        memo.sections["ablation"] = (
            f"Baseline MoE IC: **{abl.baseline_ic:.4f}**\n\n"
            f"| Expert removed | IC drop |\n|---|---|\n{abl_rows}\n"
        )

        cap_rows = "\n".join(
            f"| {p.participation:.0%} | {p.sharpe:.2f} | {p.avg_impact_bps:.2f} |"
            for p in cap.points
        )
        cost_rows = "\n".join(
            f"| {c:.1f} | {s:.2f} |" for c, s in zip(cost.costs_bps, cost.sharpes)
        )
        memo.sections["capacity"] = (
            f"### Participation curve\n\n"
            f"| Participation | Sharpe | Impact (bps) |\n|---|---|---|\n{cap_rows}\n\n"
            f"Optimal: **{cap.optimal_participation:.0%}** · "
            f"Breakeven: **{cap.breakeven_participation:.0%}**\n\n"
            f"### Cost sensitivity\n\n"
            f"| Cost (bps) | Sharpe |\n|---|---|\n{cost_rows}\n\n"
            f"Breakeven cost: **{cost.breakeven_bps:.1f} bps**\n"
        )

        memo.sections["risk"] = (
            f"Independent risk gateway (Rule 15c3-5 style) plus path diagnostics on OOS signed PnL.\n\n"
            f"| Metric | Value |\n|---|---|\n"
            f"| Sortino | {dm.sortino:.3f} |\n"
            f"| Calmar | {dm.calmar:.3f} |\n"
            f"| Sterling | {dm.sterling:.3f} |\n"
            f"| Burke | {dm.burke:.3f} |\n"
            f"| Omega | {dm.omega:.3f} |\n"
            f"| Kappa-3 | {dm.kappa3:.3f} |\n"
            f"| CVaR 95% (loss) | {dm.cvar_95:.6f} |\n"
            f"| Cornish–Fisher VaR 95% | {dm.cf_var_95:.6f} |\n"
            f"| Tail ratio (95/5) | {dm.tail_ratio:.3f} |\n"
            f"| Rachev (95/95) | {dm.rachev:.3f} |\n"
            f"| Profit factor | {dm.profit_factor:.3f} |\n"
            f"| Gain-to-pain | {dm.gain_to_pain:.3f} |\n"
            f"| Ulcer index | {dm.ulcer:.6f} |\n"
            f"| Ulcer performance | {dm.upi:.3f} |\n"
            f"| K-ratio | {dm.k_ratio:.4f} |\n"
            f"| Win rate | {dm.win_rate:.3f} |\n"
            f"| Avg win / avg loss | {dm.avg_win_loss:.3f} |\n"
            f"| Max DD duration (bars) | {dm.max_dd_bars} |\n"
            f"| Kelly fraction (diagnostic) | {dm.kelly:.3f} |\n"
            f"| Ljung–Box p (PnL AC) | {dm.ljung_box_p:.3f} |\n"
            f"| Jarque–Bera p | {dm.jb_pvalue:.3f} |\n"
        )

        memo.sections["path_micro"] = (
            f"| Metric | Value | Read |\n|---|---|---|\n"
            f"| Hurst (R/S) | {dm.hurst:.3f} | >0.5 persistent PnL, <0.5 mean-reverting |\n"
            f"| Variance ratio VR(2) | {dm.vr:.3f} | Lo–MacKinlay; 1 = RW |\n"
            f"| VR p-value | {dm.vr_pvalue:.3f} | reject RW if small |\n"
            f"| Turnover (one-way) | {dm.turnover:.3f} | mean \\|Δsign\\| / 2 |\n"
            f"| Conviction Sharpe | {dm.conviction_sharpe:.2f} | top-quintile \\|pred\\| |\n"
        )

        checks = [
            ("Leakage audit", leak.passed),
            ("OOS IC > 0.25", ic > 0.25),
            ("Mean purged-fold IC > 0.2", float(np.mean(fold_ics)) > 0.2 if fold_ics else False),
            ("DSR > 0.85", dsr > 0.85),
            ("PSR > 0.95", psr > 0.95),
            ("Cost breakeven ≥ 1bps", cost.breakeven_bps >= 1.0),
            ("Half-life identified", 0 < decay.half_life_steps < 20),
            ("Ablation: order_flow material", abl.drops.get("order_flow", 0) > 0.01),
            ("HAC IC t-stat > 3", abs(dm.ic_tstat) > 3),
            ("DM vs zero p < 0.01", dm.dm_pvalue < 0.01),
            ("Clark–West p < 0.01", dm.clark_west_p < 0.01),
            ("Pesaran–Timmermann p < 0.01", dm.pt_pvalue < 0.01),
            ("OOS R² > 0", dm.oos_r2 > 0),
            ("Theil U < 1", dm.theil_u < 1.0),
            ("ROC-AUC > 0.6", dm.roc_auc > 0.6),
            ("CRPSS > 0", dm.crpss > 0),
            ("Partial IC > 0.2 (not just momentum)", dm.partial_ic > 0.2),
            ("Bucket monotonicity > 0.8", dm.bucket_mono > 0.8),
            ("Omega > 1", dm.omega > 1.0),
            ("Profit factor > 1", dm.profit_factor > 1.0),
            ("SPA: champion not inferior (p>0.10)", dm.spa_pvalue > 0.10),
            ("MCS: champion included (p>0.10)", dm.mcs_pvalue > 0.10),
            ("White RC: beats naive (p<0.10)", dm.white_rc_pvalue < 0.10),
            ("Causal: OFI Granger-leads returns", passport.causal.causal_direction_ok),
            ("Shapley: order_flow material", passport.shapley.get("order_flow", 0) > 0.01),
            ("Adversarial IC retention ≥75%", passport.adversarial.robust),
            ("Passport certified (≥4/5)", passport.passed),
            ("Meta-label lift > 1.1×", integrity.meta.lift > 1.1),
            ("MoE effective experts ≥ 2", integrity.ortho.effective_experts >= 2.0),
            ("Capacity knee identified", integrity.frontier.knee_sharpe > 0),
            ("Stress IC retention ≥25%", integrity.stress.worst_ic_retention >= 0.25),
            ("Info capture efficiency ≥35%", integrity.info.efficiency >= 0.35),
            ("Integrity certified (≥4/5)", integrity.passed),
            ("Anytime e-process rejects IC≤0", ident.eprocess.rejected),
            ("Local-projection IRF identified", ident.irf.identified),
            ("HSIC: pred depends on r", ident.hsic.skill_dependent),
            ("Doob–Meyer predictable share >15%", ident.doob.identified_edge),
            ("Beats Cover universal portfolio", ident.cover.beat_cover),
            ("CUSUM: no structural break", ident.breaks.stable),
            ("Identification lab (≥5/8)", ident.passed),
            ("Knockoff FDR selects OFI", disco.knockoff.ofi_selected),
            ("Double ML θ identified (|t|>2.5)", disco.dml.identified),
            ("IRM invariance across envs", disco.irm.passed),
            ("ACI coverage tracks target", disco.aci.passed),
            ("MMD: stable DGP (no split shift)", disco.mmd.passed),
            ("Discovery engine (≥5/8)", disco.passed),
            ("Giacomini–White p < 0.05", frontier.gw_pvalue < 0.05),
            ("Vuong vs lag-1 z > 2", frontier.vuong_z > 2),
            ("PAC-Bayes IC bound > 0", frontier.pacbayes_ic > 0),
            ("Wasserstein-1 skill > 0", frontier.w1_skill > 0),
            ("Kendall τ > 0.3", frontier.kendall_tau > 0.3),
        ]
        cl = ["| Criterion | Result |", "|---|---|"]
        for name, ok in checks:
            cl.append(f"| {name} | {'PASS' if ok else 'FAIL'} |")
        memo.sections["checklist"] = "\n".join(cl)
        memo.sections["passport"] = passport.to_markdown()
        memo.sections["integrity"] = integrity.to_markdown()
        memo.sections["identify"] = ident.to_markdown()
        memo.sections["discovery"] = disco.to_markdown()

        # Persist
        self.output_dir.mkdir(parents=True, exist_ok=True)
        out = self.output_dir / f"promotion_memo_{seed}.md"
        out.write_text(memo.to_markdown())
        memo.sections["_path"] = str(out)
        return memo
