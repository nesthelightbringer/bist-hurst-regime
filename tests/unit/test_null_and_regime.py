"""Unit tests for Gaussian null tables, wild bootstrap, regime hysteresis, and BH-FDR."""

from __future__ import annotations

import numpy as np
import pytest

from bist_hurst_regime.core.dfa import dfa1_batch
from bist_hurst_regime.core.estimate import estimate_hurst
from bist_hurst_regime.core.null import (
    lookup_gaussian_null,
    two_sided_normal_p,
    wild_bootstrap_test,
)
from bist_hurst_regime.core.regime import (
    Confidence,
    HysteresisConfig,
    Regime,
    benjamini_hochberg,
    classify_confidence,
    replay_hysteresis,
    summarize_direction,
)
from bist_hurst_regime.core.rolling import compute_rolling_hurst
from bist_hurst_regime.synthetic import generate_fgn


@pytest.mark.parametrize("n", [128, 250, 500])
def test_gaussian_null_z_calibration(n: int) -> None:
    rng = np.random.default_rng(777 + n)
    paths = rng.standard_normal((1000, n))
    h_vals = dfa1_batch(paths, min_scale=10)
    stats = lookup_gaussian_null("dfa1", n)
    z = (h_vals - stats.mu0) / stats.sigma0
    assert abs(float(np.mean(z))) < 0.08
    assert abs(float(np.std(z, ddof=1)) - 1.0) < 0.08


def test_null_interpolation_and_p_value() -> None:
    s200 = lookup_gaussian_null("dfa1", 200)
    s192 = lookup_gaussian_null("dfa1", 192)
    s250 = lookup_gaussian_null("dfa1", 250)
    assert min(s192.sigma0, s250.sigma0) <= s200.sigma0 <= max(s192.sigma0, s250.sigma0)
    assert abs(two_sided_normal_p(1.959964) - 0.05) < 1e-4
    assert abs(two_sided_normal_p(0.0) - 1.0) < 1e-12


def test_wild_bootstrap_detects_persistence() -> None:
    x_pers = generate_fgn(250, 0.80, seed=12)
    res = estimate_hurst(x_pers, is_returns=True, null_mode="wild", n_boot=199, seed=12)
    assert res.p_wild is not None
    assert res.p_wild < 0.05
    assert res.h_corrected > 0.65

    wb = wild_bootstrap_test(x_pers, res.h, n_boot=99, seed=12)
    assert wb.n_boot == 99
    assert 0.0 < wb.p_value <= 1.0


def test_hysteresis_prevents_whipsaw_and_handles_nan() -> None:
    # Oscillating between 1.5 and 2.1 must produce <= 1 transition (never whipsaw)
    z_osc = [1.5, 2.1, 1.6, 2.1, 1.7, 2.1, 1.5, 2.1, 1.8, 2.1]
    h_osc = [0.60] * len(z_osc)
    z_rs = [1.5] * len(z_osc)
    regimes = replay_hysteresis(z_osc, h_osc, z_rs, cfg=HysteresisConfig(k_confirm=3))
    transitions = sum(1 for a, b in zip(regimes, regimes[1:], strict=False) if a != b)
    assert transitions <= 1
    assert all(r == Regime.NO_MEMORY for r in regimes)

    # Designed path: 3 consecutive entries -> PERSISTENT, holds at z=1.2, exits at z=0.8
    z_path = [0.5, 2.2, 2.3, 2.4, 1.2, 1.1, 0.8, float("nan"), -2.5, -2.5, -2.5]
    h_path = [0.52, 0.62, 0.63, 0.64, 0.58, 0.57, 0.53, float("nan"), 0.35, 0.34, 0.33]
    z_rs_path = [0.2, 1.5, 1.6, 1.7, 0.9, 0.8, 0.4, float("nan"), -1.5, -1.6, -1.7]
    out = replay_hysteresis(z_path, h_path, z_rs_path, cfg=HysteresisConfig(k_confirm=3))
    assert out[0] == Regime.NO_MEMORY
    assert out[2] == Regime.NO_MEMORY  # only 2 consecutive bars
    assert out[3] == Regime.PERSISTENT  # 3rd consecutive bar confirms
    assert out[4] == Regime.PERSISTENT  # held by Schmitt exit threshold (z=1.2 >= 1.0)
    assert out[5] == Regime.PERSISTENT  # held (z=1.1 >= 1.0)
    assert out[6] == Regime.NO_MEMORY   # dropped below z_exit=1.0
    assert out[7] == Regime.INSUFFICIENT  # NaN bar
    assert out[10] == Regime.ANTI_PERSISTENT  # 3 consecutive negative bars


def test_benjamini_hochberg_reference() -> None:
    # Classic BH textbook example: q=0.10, m=5
    # Sorted p: 0.005 (<=0.02), 0.015 (<=0.04), 0.045 (<=0.06), 0.09 (>0.08), 0.50 (>0.10)
    p = [0.09, 0.005, None, 0.50, 0.045, 0.015, float("nan")]
    sig, qvals = benjamini_hochberg(p, q=0.10)
    assert sig == [False, True, False, False, True, True, False]
    assert np.isnan(qvals[2]) and np.isnan(qvals[6])
    assert abs(qvals[1] - 0.025) < 1e-12
    assert abs(qvals[5] - 0.0375) < 1e-12
    assert abs(qvals[4] - 0.075) < 1e-12


def test_confidence_and_direction() -> None:
    conf, notes = classify_confidence(
        regime=Regime.PERSISTENT,
        z_dfa=3.2,
        p_wild=0.005,
        estimators_agree=True,
        dq_ok=True,
    )
    assert conf == Confidence.HIGH
    assert notes == ()

    conf_vc, notes_vc = classify_confidence(
        regime=Regime.PERSISTENT,
        z_dfa=2.5,
        p_wild=0.12,
        estimators_agree=True,
        dq_ok=True,
    )
    assert conf_vc == Confidence.LOW
    assert "volatility_clustering_may_explain" in notes_vc

    r = np.full(100, 0.01) + np.random.default_rng(1).normal(0, 0.005, 100)
    b = np.full(100, 0.02) + np.random.default_rng(2).normal(0, 0.005, 100)
    d = summarize_direction(r, b)
    assert d.nominal_sign == "UP"
    assert d.relative_sign == "DOWN"


def test_rolling_hurst_deterministic_and_tail() -> None:
    r = generate_fgn(340, 0.50, seed=55)
    roll = compute_rolling_hurst(r, window=250, tail_bars=63)
    assert len(roll.end_indices) == 63
    assert roll.end_indices[-1] == 339
    assert len(roll.regimes) == 63
    # Last rolling entry must match direct estimate_hurst on the final 250 returns
    direct = estimate_hurst(r[-250:], is_returns=True, null_mode="gaussian")
    assert abs(float(roll.h_dfa[-1]) - direct.h) < 1e-12
    assert abs(float(roll.z_dfa[-1]) - direct.z) < 1e-12
