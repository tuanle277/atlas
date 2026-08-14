"""Professional desk-grade research tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from atlas.data.synthetic_alpha import PlantedAlphaConfig, generate_planted_tape
from atlas.research.desk import ResearchDesk
from atlas.research.diagnostics import capacity_analysis, cost_sensitivity, estimate_alpha_decay, expert_ablation
from atlas.research.leakage import LeakageAuditor
from atlas.research.stats import (
    PurgedWalkForward,
    bootstrap_metric,
    deflated_sharpe_ratio,
    information_coefficient,
    probabilistic_sharpe_ratio,
    sharpe_ratio,
)


def test_purged_walk_forward_no_overlap():
    pw = PurgedWalkForward(n_splits=4, train_ratio=0.5, embargo_frac=0.02, purge_horizon=2)
    splits = pw.split(200)
    assert len(splits) >= 2
    for sp in splits:
        assert sp.train_idx.max() < sp.test_idx.min() - 1  # purged gap
        if len(sp.embargo_idx):
            assert sp.embargo_idx.min() >= sp.test_idx.max()


def test_deflated_sharpe_high_for_strong_signal():
    rng = np.random.default_rng(0)
    # Strong edge
    r = 0.002 + rng.normal(0, 0.001, 500)
    dsr = deflated_sharpe_ratio(r, n_trials=10, periods_per_year=1.0)
    assert dsr > 0.9


def test_deflated_sharpe_low_for_noise():
    rng = np.random.default_rng(1)
    r = rng.normal(0, 0.01, 200)
    dsr = deflated_sharpe_ratio(r, n_trials=50, periods_per_year=1.0)
    assert dsr < 0.5


def test_psr_and_bootstrap_ic():
    rng = np.random.default_rng(2)
    x = rng.normal(0, 1, 300)
    y = 0.8 * x + rng.normal(0, 0.3, 300)
    boot = bootstrap_metric(x, y, information_coefficient, n_boot=200, seed=2)
    assert boot.ci_low > 0.5
    r = 0.001 + rng.normal(0, 0.0005, 300)
    assert probabilistic_sharpe_ratio(r, periods_per_year=1.0) > 0.9


def test_alpha_decay_half_life_finite():
    tape = generate_planted_tape(PlantedAlphaConfig(n_steps=300, n_symbols=1, seed=0))
    # pred = ofi
    pred = tape.ofis[:, 0]
    decay = estimate_alpha_decay(pred, tape.forward_returns[:, 0], max_horizon=12)
    assert decay.ics[0] > 0.5
    assert 0 < decay.half_life_steps < 50


def test_ablation_order_flow_matters():
    abl = expert_ablation(PlantedAlphaConfig(n_steps=250, n_symbols=2, seed=4))
    assert abl.baseline_ic > 0.5
    assert abl.drops.get("order_flow", 0) > 0.05


def test_capacity_and_cost_curves():
    rng = np.random.default_rng(0)
    p = rng.normal(0, 1, 400)
    r = 0.001 * p + rng.normal(0, 0.0005, 400)
    cap = capacity_analysis(p, r)
    assert cap.optimal_participation > 0
    cost = cost_sensitivity(p, r)
    assert cost.breakeven_bps >= 0
    assert cost.sharpes[0] >= cost.sharpes[-1] - 1e-6  # higher cost → lower/equal sharpe


def test_leakage_audit_passes():
    report = LeakageAuditor().run(labels_horizon=1, train_end=100, test_start=102)
    assert report.passed
    names = {f.name for f in report.findings}
    assert "corporate_action_availability" in names
    assert "label_purge" in names


def test_leakage_audit_catches_overlap():
    report = LeakageAuditor().run(labels_horizon=5, train_end=100, test_start=101)
    purge = next(f for f in report.findings if f.name == "label_purge")
    assert purge.passed is False


def test_promotion_memo_generates(tmp_path: Path):
    desk = ResearchDesk(output_dir=tmp_path, n_trials_for_dsr=15)
    memo = desk.run_promotion_study(seed=11)
    assert memo.score >= 6.0
    assert memo.recommendation in ("PROMOTE TO PAPER", "CONDITIONAL — more capacity work", "REJECT")
    md = memo.to_markdown()
    assert "Deflated SR" in md
    assert "Leakage" in md
    path = Path(memo.sections["_path"])
    assert path.exists()
    assert "PROMOTE" in md or "CONDITIONAL" in md or "REJECT" in md


def test_promotion_memo_promote_quality(tmp_path: Path):
    """With planted edge, desk should recommend paper trading."""
    desk = ResearchDesk(output_dir=tmp_path, n_trials_for_dsr=10)
    memo = desk.run_promotion_study(seed=7)
    assert memo.score >= 7.5
    assert memo.recommendation == "PROMOTE TO PAPER"
    assert "Bootstrap IC" in memo.to_markdown()
    assert "Diebold" in memo.to_markdown()
    assert "FLAM" in memo.to_markdown() or "Grinold" in memo.to_markdown()
    assert "Pesaran" in memo.to_markdown()
    assert "Clark" in memo.to_markdown()
    assert "Campbell" in memo.to_markdown()
    assert "Causal Passport" in memo.to_markdown() or "Shapley" in memo.to_markdown()
    assert "Identification" in memo.to_markdown() or "e-process" in memo.to_markdown()
    assert "knockoff" in memo.to_markdown().lower() or "Double" in memo.to_markdown()
    assert "PAC-Bayes" in memo.to_markdown() or "Giacomini" in memo.to_markdown()
