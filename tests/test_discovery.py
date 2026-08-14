"""Discovery Engine tests — knockoffs, PID, double ML, signatures, IRM, ACI."""

from __future__ import annotations

import numpy as np

from atlas.data.synthetic_alpha import PlantedAlphaConfig, generate_planted_tape
from atlas.research.discovery import (
    adaptive_conformal,
    build_discovery_engine,
    double_ml_ofi,
    irm_invariance,
    knockoff_filter,
    mmd_shift,
    partial_information_decomposition,
    path_signature_alpha,
)


def test_knockoff_selects_true_feature():
    rng = np.random.default_rng(0)
    n = 400
    ofi = rng.normal(0, 1, n)
    junk = rng.normal(0, 1, n)
    y = 0.8 * ofi + rng.normal(0, 0.4, n)
    X = np.column_stack([ofi, junk, rng.normal(0, 1, n)])
    rep = knockoff_filter(X, y, ["ofi", "junk", "noise"], fdr=0.2, seed=0)
    assert "ofi" in rep.selected
    assert rep.w[0] > rep.w[1]


def test_pid_redundant_when_pred_is_ofi():
    rng = np.random.default_rng(1)
    ofi = rng.normal(0, 1, 500)
    r = 0.7 * ofi + rng.normal(0, 0.4, 500)
    pid = partial_information_decomposition(ofi, ofi, r)
    assert pid.passed
    assert pid.redundant > pid.unique_pred * 0.5 or pid.redundant > 0.02


def test_double_ml_recovers_positive_theta():
    rng = np.random.default_rng(2)
    n = 500
    ofi = rng.normal(0, 1, n)
    ofi[1:] += 0.2 * ofi[:-1]
    r = 0.3 * ofi + rng.normal(0, 0.5, n)
    dml = double_ml_ofi(ofi, r, seed=2)
    assert dml.theta > 0.1
    assert dml.identified
    assert dml.pvalue < 0.01


def test_signature_level1_has_skill():
    rng = np.random.default_rng(3)
    ofi = rng.normal(0, 1, 400)
    r = 0.5 * ofi + rng.normal(0, 0.5, 400)
    sig = path_signature_alpha(ofi, r)
    assert sig.passed
    assert abs(sig.level1_ic) > 0.1


def test_irm_stable_on_stationary_edge():
    rng = np.random.default_rng(4)
    p = rng.normal(0, 1, 400)
    r = 0.6 * p + rng.normal(0, 0.5, 400)
    irm = irm_invariance(p, r, n_env=4)
    assert irm.passed
    assert irm.invariance > 0.5
    assert min(irm.env_ics) > 0.2


def test_aci_tracks_coverage():
    rng = np.random.default_rng(5)
    p = rng.normal(0, 1, 400)
    r = p + rng.normal(0, 0.3, 400)
    aci = adaptive_conformal(p, r, alpha=0.1)
    assert aci.passed
    assert abs(aci.coverage - 0.9) < 0.12


def test_mmd_stable_on_iid():
    rng = np.random.default_rng(6)
    p = rng.normal(0, 1, 400)
    r = 0.5 * p + rng.normal(0, 0.5, 400)
    m = mmd_shift(p, r, n_perm=50, seed=6)
    assert m.passed  # no shift


def test_full_discovery_on_planted_tape():
    tape = generate_planted_tape(PlantedAlphaConfig(n_steps=400, n_symbols=3, seed=11, ofi_coef=1.2e-4))
    mask = np.isfinite(tape.forward_returns)
    eng = build_discovery_engine(ofi=tape.ofis[mask], pred=tape.ofis[mask], real=tape.forward_returns[mask], seed=11)
    assert eng.knockoff.ofi_selected
    assert eng.dml.identified
    assert eng.score >= 5.0
    assert eng.passed
    md = eng.to_markdown()
    assert "knockoff" in md.lower()
    assert "Double" in md
    assert "signature" in md.lower()
    assert "IRM" in md
