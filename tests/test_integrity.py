"""Alpha Integrity Suite tests."""

from __future__ import annotations

import numpy as np

from atlas.data.synthetic_alpha import PlantedAlphaConfig, generate_planted_tape
from atlas.research.integrity import (
    build_integrity_suite,
    capacity_pareto_frontier,
    expert_orthogonality,
    information_efficiency,
    meta_labeling_report,
    stress_scenario_lab,
)


def test_meta_labeling_beats_base_rate():
    rng = np.random.default_rng(0)
    x = rng.normal(0, 1, 500)
    y = 0.8 * x + rng.normal(0, 0.3, 500)
    m = meta_labeling_report(x, y, cost=0.01)
    assert m.lift > 1.0
    assert m.precision >= m.base_rate
    assert m.roc_auc > 0.55


def test_orthogonality_detects_redundancy():
    rng = np.random.default_rng(1)
    n = 200
    a = rng.normal(0, 1, n)
    b = a + rng.normal(0, 0.05, n)
    c = rng.normal(0, 1, n)
    o_red = expert_orthogonality({"a": a, "b": b, "c": c})
    o_div = expert_orthogonality({"a": a, "c": c, "d": rng.normal(0, 1, n)})
    assert o_red.max_corr > o_div.max_corr
    assert o_red.redundancy_index > o_div.redundancy_index


def test_capacity_frontier_has_knee():
    rng = np.random.default_rng(2)
    p = rng.normal(0, 1, 400)
    r = 0.001 * p + rng.normal(0, 0.0004, 400)
    fr = capacity_pareto_frontier(p, r, n_boot=40, seed=2)
    assert len(fr.points) >= 8
    assert 0.01 <= fr.knee_participation <= 0.5
    assert fr.bootstrap_knee_lo <= fr.knee_participation <= fr.bootstrap_knee_hi + 0.15


def test_stress_lab_retention_strong_edge():
    rng = np.random.default_rng(3)
    p = rng.normal(0, 1, 500)
    r = 0.01 * p + rng.normal(0, 0.001, 500)
    lab = stress_scenario_lab(p, r, seed=3)
    assert len(lab.scenarios) == 5
    core = [s for s in lab.scenarios if s.name != "latency_1bar_lag"]
    assert min(s.ic_retention for s in core) > 0.3


def test_information_efficiency():
    rng = np.random.default_rng(4)
    ofi = rng.normal(0, 1, 400)
    pred = 0.9 * ofi + rng.normal(0, 0.2, 400)
    ret = 0.8 * ofi + rng.normal(0, 0.3, 400)
    inf = information_efficiency(ofi, pred, ret)
    assert inf.efficiency > 0.4
    assert inf.mi_model > inf.mi_source * 0.3


def test_full_integrity_suite_planted():
    tape = generate_planted_tape(PlantedAlphaConfig(n_steps=500, n_symbols=4, seed=11, ofi_coef=1e-4))
    suite = build_integrity_suite(tape=tape, seed=11)
    assert suite.score >= 3.0
    assert suite.meta.base_rate > 0
    assert suite.ortho.effective_experts >= 2
    md = suite.to_markdown()
    assert "Meta-labeling" in md
    assert "Stress scenario" in md
    assert "Pareto" in md
