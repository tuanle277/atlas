"""Alpha Causal Passport tests."""

from __future__ import annotations

import numpy as np

from atlas.data.synthetic_alpha import PlantedAlphaConfig, generate_planted_tape
from atlas.research.passport import (
    adversarial_ic_robustness,
    alpha_spectral_fingerprint,
    build_alpha_passport,
    granger_causality_fstat,
    measure_causal_flow,
    shapley_ic_attribution,
    transfer_entropy,
)


def test_transfer_entropy_prefers_causal_direction():
    rng = np.random.default_rng(0)
    n = 600
    ofi = rng.normal(0, 1, n)
    ret = np.zeros(n)
    for t in range(n - 1):
        ret[t] = 0.7 * ofi[t] + rng.normal(0, 0.25)
    flow = measure_causal_flow(ofi, ret)
    assert flow.lead_ic > 0.5
    assert flow.lead_ic > abs(flow.reverse_ic)
    assert flow.causal_direction_ok


def test_granger_ofi_causes_returns():
    rng = np.random.default_rng(1)
    n = 400
    x = rng.normal(0, 1, n)
    y = np.zeros(n)
    for t in range(n - 1):
        y[t + 1] = 0.5 * x[t] + rng.normal(0, 0.4)
    f, p = granger_causality_fstat(x, y)
    assert f > 2
    assert p < 0.05


def test_shapley_attributes_expert_credit():
    rng = np.random.default_rng(2)
    n = 300
    real = rng.normal(0, 1, n)
    good = 0.8 * real + rng.normal(0, 0.2, n)
    noise = rng.normal(0, 1, n)
    sh = shapley_ic_attribution({"alpha": good, "junk": noise}, real, n_samples=200, seed=2)
    assert sh["alpha"] > sh["junk"]
    assert sh["alpha"] > 0.3


def test_spectral_fingerprint_fast_alpha():
    rng = np.random.default_rng(3)
    # High-frequency oscillation + drift
    t = np.arange(600)
    sig = 0.01 * np.sin(t / 2) + rng.normal(0, 0.002, 600)
    fp = alpha_spectral_fingerprint(sig)
    assert fp.fast_energy + fp.mid_energy + fp.slow_energy > 0.99
    assert fp.execution_band in ("HFT", "INTRADAY", "SWING")


def test_adversarial_robustness_strong_signal():
    rng = np.random.default_rng(4)
    x = rng.normal(0, 1, 400)
    y = 0.75 * x + rng.normal(0, 0.3, 400)
    adv = adversarial_ic_robustness(x, y, seed=4)
    assert adv.ic_clean > 0.5
    assert adv.ic_retention > 0.7
    assert adv.robust


def test_full_passport_on_planted_tape():
    tape = generate_planted_tape(PlantedAlphaConfig(n_steps=500, n_symbols=4, seed=11, ofi_coef=1.2e-4))
    pp = build_alpha_passport(tape=tape, seed=11)
    assert pp.causal.lead_ic > 0.3
    assert pp.causal.causal_direction_ok
    assert pp.shapley.get("order_flow", 0) > 0
    assert pp.score >= 4.0
    md = pp.to_markdown()
    assert "Shapley" in md
    assert "TE ratio" in md
    assert "spectral" in md.lower()
