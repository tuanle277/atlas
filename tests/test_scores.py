"""Frontier score tests — GW, Vuong, PAC-Bayes, W1, PIT, Kendall, minBTR."""

from __future__ import annotations

import numpy as np

from atlas.research.scores import (
    compute_frontier_scores,
    giacomini_white,
    harvey_liu_zhu_minbtr,
    kendall_tau,
    pacbayes_ic_bound,
    vuong_test,
    wasserstein_skill,
)


def test_giacomini_white_prefers_true_model():
    rng = np.random.default_rng(0)
    y = rng.normal(0, 1, 400)
    pred = 0.7 * y + rng.normal(0, 0.3, 400)
    t, p = giacomini_white((pred - y) ** 2, y**2)
    assert t > 2
    assert p < 0.05


def test_vuong_positive_for_true_model():
    rng = np.random.default_rng(1)
    y = rng.normal(0, 1, 400)
    pred = 0.8 * y + rng.normal(0, 0.25, 400)
    z, p = vuong_test(pred, y, np.full(400, 0.3))
    assert z > 3
    assert p < 0.01


def test_pacbayes_bound_below_ic_but_positive():
    rng = np.random.default_rng(2)
    x = rng.normal(0, 1, 500)
    y = 0.7 * x + rng.normal(0, 0.4, 500)
    bound = pacbayes_ic_bound(x, y)
    assert bound > 0.3
    assert bound < 0.8


def test_wasserstein_skill_positive():
    rng = np.random.default_rng(3)
    x = rng.normal(0, 1, 400)
    y = 0.9 * x + rng.normal(0, 0.2, 400)
    assert wasserstein_skill(x, y) > 0.3


def test_kendall_and_minbtr():
    rng = np.random.default_rng(4)
    x = rng.normal(0, 1, 300)
    y = 0.8 * x + rng.normal(0, 0.3, 300)
    assert kendall_tau(x, y) > 0.4
    assert harvey_liu_zhu_minbtr(8.0, 300) > 10


def test_frontier_bundle():
    rng = np.random.default_rng(5)
    T, N = 150, 4
    pred = rng.normal(0, 1, (T, N))
    real = 0.65 * pred + rng.normal(0, 0.45, (T, N))
    s = compute_frontier_scores(pred.ravel(), real.ravel(), ic_tstat=12.0)
    assert s.gw_tstat > 0
    assert s.vuong_z > 2
    assert s.pacbayes_ic > 0.2
    assert s.w1_skill > 0
    assert s.kendall_tau > 0.3
    assert s.min_btr > 1
    assert "PAC-Bayes" in s.to_markdown()
