"""Identification Lab tests — anytime inference, IRF, HSIC, Geweke, Doob–Meyer."""

from __future__ import annotations

import numpy as np

from atlas.data.synthetic_alpha import PlantedAlphaConfig, generate_planted_tape
from atlas.research.identify import (
    anytime_e_process,
    build_identification_lab,
    cover_universal_regret,
    cusum_break_scan,
    doob_meyer_pnl,
    geweke_causality,
    hsic_test,
    iv_2sls,
    local_projection_irf,
)


def test_eprocess_rejects_true_edge():
    rng = np.random.default_rng(0)
    x = rng.normal(0, 1, 400)
    y = 0.6 * x + rng.normal(0, 0.5, 400)
    e = anytime_e_process(x, y)
    assert e.rejected
    assert e.anytime_pvalue < 0.05
    assert e.e_max > 20


def test_eprocess_does_not_reject_noise():
    rng = np.random.default_rng(1)
    x = rng.normal(0, 1, 300)
    y = rng.normal(0, 1, 300)
    e = anytime_e_process(x, y, alpha=0.01)
    assert e.anytime_pvalue > 0.01 or not e.rejected


def test_local_projection_identifies_contemporaneous_shock():
    rng = np.random.default_rng(2)
    n = 500
    ofi = rng.normal(0, 1, n)
    r = 0.4 * ofi + rng.normal(0, 0.5, n)
    irf = local_projection_irf(ofi, r, max_h=6)
    assert irf.identified
    assert abs(irf.irf[0]) > 0.15
    assert irf.peak_horizon <= 2


def test_hsic_detects_dependence():
    rng = np.random.default_rng(3)
    x = rng.normal(0, 1, 200)
    y = x**2 + rng.normal(0, 0.2, 200)
    z = rng.normal(0, 1, 200)
    s_dep, p_dep = hsic_test(x, y, n_perm=40, seed=3)
    s_ind, p_ind = hsic_test(x, z, n_perm=40, seed=3)
    assert p_dep < 0.05
    assert p_ind > p_dep


def test_doob_meyer_predictable_share():
    rng = np.random.default_rng(4)
    p = rng.normal(0, 1, 400)
    r = 0.5 * p + rng.normal(0, 0.4, 400)
    d = doob_meyer_pnl(p, r)
    assert d.identified_edge
    assert d.predictable_share > 0.15


def test_iv_ols_recovers_sign():
    rng = np.random.default_rng(5)
    n = 400
    ofi = rng.normal(0, 1, n)
    ofi[1:] += 0.3 * ofi[:-1]
    r = 0.2 * ofi + rng.normal(0, 0.5, n)
    iv = iv_2sls(ofi, r)
    assert iv.passed
    assert iv.beta_ols > 0


def test_cover_and_cusum_stable_edge():
    rng = np.random.default_rng(6)
    p = rng.normal(0, 1, 400)
    r = 0.4 * p + rng.normal(0, 0.5, 400)
    c = cover_universal_regret(p, r)
    assert c.strategy_wealth > 1.0
    b = cusum_break_scan(p, r, window=50)
    assert b.stable
    assert b.rolling_ic_end > 0


def test_geweke_runs():
    rng = np.random.default_rng(7)
    x = rng.normal(0, 1, 300)
    y = np.zeros(300)
    for t in range(1, 300):
        y[t] = 0.4 * x[t - 1] + 0.2 * y[t - 1] + rng.normal(0, 0.5)
    g = geweke_causality(x, y, max_lag=3)
    assert len(g.freqs) >= 8
    assert g.peak_f >= 0


def test_full_lab_on_planted_tape():
    tape = generate_planted_tape(PlantedAlphaConfig(n_steps=400, n_symbols=3, seed=11, ofi_coef=1.2e-4))
    lab = build_identification_lab(tape=tape, seed=11)
    assert lab.eprocess.rejected
    assert lab.irf.identified
    assert lab.doob.identified_edge
    assert lab.score >= 5.0
    assert lab.passed
    md = lab.to_markdown()
    assert "e-process" in md
    assert "Jordà" in md or "IRF" in md
    assert "HSIC" in md
    assert "Doob" in md
