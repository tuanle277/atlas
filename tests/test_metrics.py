"""Desk metric battery tests — fast, no full promotion run."""

from __future__ import annotations

import numpy as np

from atlas.research.metrics import (
    compute_desk_metrics,
    crps_gaussian,
    diebold_mariano,
    expected_calibration_error,
    fundamental_law,
    ic_tstat_hac,
    omega_ratio,
    quantile_bucket_table,
    bucket_monotonicity,
    spa_pvalue,
    tail_ratio,
)


def test_hac_ic_tstat_strong():
    rng = np.random.default_rng(0)
    x = rng.normal(0, 1, 400)
    y = 0.7 * x + rng.normal(0, 0.4, 400)
    ic, t, p = ic_tstat_hac(x, y, lags=5)
    assert ic > 0.5
    assert t > 8
    assert p < 1e-6


def test_dm_and_spa_prefer_true_model():
    rng = np.random.default_rng(1)
    y = rng.normal(0, 1, 300)
    pred = 0.8 * y + rng.normal(0, 0.2, 300)
    loss_m = (pred - y) ** 2
    loss_0 = y**2
    loss_lag = np.r_[0, y[:-1]]
    loss_lag = (loss_lag - y) ** 2
    t, p = diebold_mariano(loss_m, loss_0, lags=2)
    assert t > 3
    assert p < 0.01
    spa = spa_pvalue(loss_m, [loss_0, loss_lag], n_boot=80, seed=1)
    assert spa > 0.2


def test_crps_better_for_calibrated_sigma():
    rng = np.random.default_rng(2)
    y = rng.normal(0, 1, 500)
    mu = np.zeros(500)
    good = crps_gaussian(mu, np.ones(500), y)
    bad = crps_gaussian(mu, np.full(500, 5.0), y)
    assert good < bad


def test_ece_low_when_calibrated():
    rng = np.random.default_rng(3)
    p = rng.uniform(0.2, 0.8, 2000)
    y = (rng.random(2000) < p).astype(float)
    assert expected_calibration_error(p, y, n_bins=8) < 0.08


def test_quantile_buckets_monotonic():
    rng = np.random.default_rng(4)
    p = rng.normal(0, 1, 800)
    r = 0.9 * p + rng.normal(0, 0.2, 800)
    rows = quantile_bucket_table(p, r, n_buckets=5)
    assert len(rows) == 5
    assert bucket_monotonicity(rows) > 0.9
    assert rows[0]["mean_real"] < rows[-1]["mean_real"]


def test_flam_positive_ir():
    rng = np.random.default_rng(5)
    p = rng.normal(0, 1, 500)
    r = 0.4 * p + rng.normal(0, 0.8, 500)
    flam = fundamental_law(p, r)
    assert flam.ic > 0.2
    assert flam.breadth > 10
    assert flam.implied_ir > 0
    assert flam.realized_ir > 0


def test_omega_and_tail_ratio_strong_edge():
    rng = np.random.default_rng(6)
    r = 0.01 + rng.normal(0, 0.005, 400)
    assert omega_ratio(r) > 2
    assert tail_ratio(r) > 1


def test_cs_ic_works_with_four_names():
    rng = np.random.default_rng(8)
    T, N = 80, 4
    pred = rng.normal(0, 1, (T, N))
    real = 0.7 * pred + rng.normal(0, 0.4, (T, N))
    from atlas.research.metrics import cross_sectional_ic, time_series_ic

    assert cross_sectional_ic(pred, real) > 0.4
    assert time_series_ic(pred, real) > 0.4


def test_compute_desk_metrics_bundle():
    rng = np.random.default_rng(7)
    T, N = 120, 4
    pred = rng.normal(0, 1, (T, N))
    real = 0.6 * pred + rng.normal(0, 0.5, (T, N))
    m = compute_desk_metrics(pred.ravel(), real.ravel(), pred_2d=pred, real_2d=real, seed=7)
    assert m.cs_ic > 0.2 or m.ts_ic > 0.4
    assert m.ic_tstat > 5
    assert m.dm_tstat > 0
    assert m.bucket_mono > 0.5
    assert m.omega > 1
    assert m.crps > 0
    assert m.flam_implied_ir != 0
    assert len(m.buckets) == 5
    assert m.oos_r2 > 0
    assert m.theil_u < 1
    assert m.roc_auc > 0.6
    assert m.hit_rate > 0.55
    assert m.profit_factor > 1
    assert m.dcor > 0.3
    assert m.crpss > 0
    assert m.clark_west_t > 2
    assert m.pt_pvalue < 0.05
    assert m.white_rc_pvalue < 0.2
    assert m.mcs_pvalue > 0.1


def test_campbell_thompson_and_theil():
    rng = np.random.default_rng(9)
    x = rng.normal(0, 1, 300)
    y = 0.8 * x + rng.normal(0, 0.3, 300)
    from atlas.research.metrics import campbell_thompson_r2, theil_u

    assert campbell_thompson_r2(x, y) > 0.3
    assert theil_u(x, y) < 0.8


def test_pesaran_timmermann_and_auc():
    rng = np.random.default_rng(10)
    x = rng.normal(0, 1, 400)
    y = 0.9 * x + rng.normal(0, 0.4, 400)
    from atlas.research.metrics import pesaran_timmermann, roc_auc_direction

    hit, t, p = pesaran_timmermann(x, y)
    assert hit > 0.7
    assert t > 5
    assert p < 1e-4
    assert roc_auc_direction(x, y) > 0.8


def test_clark_west_and_white_rc():
    rng = np.random.default_rng(11)
    y = rng.normal(0, 1, 300)
    pred = 0.7 * y + rng.normal(0, 0.25, 300)
    from atlas.research.metrics import clark_west, white_reality_check, mcs_pvalue

    t, p = clark_west(pred, y)
    assert t > 3
    assert p < 0.01
    loss_m = (pred - y) ** 2
    loss_0 = y**2
    assert white_reality_check(loss_0, [loss_m], n_boot=80, seed=11) < 0.15
    assert mcs_pvalue(loss_m, [loss_0], n_boot=80, seed=11) > 0.2


def test_partial_ic_not_just_momentum():
    rng = np.random.default_rng(12)
    x = rng.normal(0, 1, 400)
    y = 0.6 * x + rng.normal(0, 0.5, 400)
    from atlas.research.metrics import partial_ic, distance_correlation

    assert partial_ic(x, y) > 0.4
    assert distance_correlation(x, y) > 0.4


def test_path_extras_strong_edge():
    rng = np.random.default_rng(13)
    r = 0.008 + rng.normal(0, 0.004, 500)
    from atlas.research.metrics import gain_to_pain, profit_factor, rachev_ratio, ulcer_index

    assert profit_factor(r) > 2
    assert gain_to_pain(r) > 1
    assert rachev_ratio(r) > 1
    assert ulcer_index(r) >= 0
