"""Unit tests for core Hurst estimators (DFA-1, Anis-Lloyd-Peters R/S, GHE)."""

from __future__ import annotations

import time

import numpy as np
import pytest

from bist_hurst_regime.core.dfa import dfa1, dfa1_batch
from bist_hurst_regime.core.ghe import ghe
from bist_hurst_regime.core.returns import demean, prices_to_log_returns, validate_returns
from bist_hurst_regime.core.rs import (
    anis_lloyd_expected_rs,
    rs_anis_lloyd,
    rs_anis_lloyd_batch,
)
from bist_hurst_regime.core.scales import log_spaced_scales, ols_slope_r2
from bist_hurst_regime.synthetic import generate_fbm, generate_fgn


def test_returns_and_scales_helpers() -> None:
    prices = np.array([100.0, 110.0, 99.0])
    r = prices_to_log_returns(prices)
    np.testing.assert_allclose(r, np.log([1.1, 0.9]))
    assert abs(float(np.mean(demean(r)))) < 1e-12

    with pytest.raises(ValueError):
        prices_to_log_returns(np.array([100.0, 0.0, 105.0]))
    with pytest.raises(ValueError):
        validate_returns(np.ones(10))

    scales = log_spaced_scales(250, min_scale=10)
    assert scales[0] == 10
    assert scales[-1] <= 62
    assert len(scales) >= 12

    slope, intercept, r2 = ols_slope_r2(np.array([1.0, 2.0, 3.0]), np.array([3.0, 5.0, 7.0]))
    assert abs(slope - 2.0) < 1e-12
    assert abs(intercept - 1.0) < 1e-12
    assert abs(r2 - 1.0) < 1e-12


def test_dfa1_white_noise_and_fbm_asymptotic() -> None:
    rng = np.random.default_rng(12345)
    # Average over 8 long paths to separate asymptotic behavior from single-path variance
    white_paths = rng.standard_normal((8, 16384))
    wn_alphas = dfa1_batch(white_paths, min_scale=16, max_scale=1024)
    assert abs(float(np.mean(wn_alphas)) - 0.50) < 0.02

    bm_paths = np.cumsum(white_paths, axis=1)
    bm_alphas = dfa1_batch(bm_paths, min_scale=16, max_scale=1024)
    assert abs(float(np.mean(bm_alphas)) - 1.50) < 0.03

    single = dfa1(white_paths[0], min_scale=16, max_scale=1024)
    assert single.r2 > 0.99


def test_dfa1_fgn_ordering_and_speed() -> None:
    x_anti = generate_fgn(1024, 0.25, seed=10)
    x_rw = generate_fgn(1024, 0.50, seed=10)
    x_pers = generate_fgn(1024, 0.75, seed=10)

    h_anti = dfa1(x_anti).alpha
    h_rw = dfa1(x_rw).alpha
    h_pers = dfa1(x_pers).alpha

    assert h_anti < 0.35
    assert 0.42 < h_rw < 0.58
    assert h_pers > 0.65

    # Speed requirement: single N=250 DFA-1 < 2 ms (average over 200 calls)
    x250 = generate_fgn(250, 0.5, seed=99)
    dfa1(x250)  # warm-up
    t0 = time.perf_counter()
    for _ in range(200):
        dfa1(x250)
    per_call_ms = (time.perf_counter() - t0) * 1000.0 / 200.0
    assert per_call_ms < 2.0, f"DFA-1 N=250 took {per_call_ms:.3f} ms (limit 2.0 ms)"


def test_dfa1_batch_matches_single() -> None:
    paths = generate_fgn(250, 0.65, seed=7, n_paths=12)
    batch_res = dfa1_batch(paths)
    single_res = np.array([dfa1(p).alpha for p in paths])
    np.testing.assert_allclose(batch_res, single_res, atol=1e-12)


@pytest.mark.parametrize("n", [10, 25, 50, 100])
def test_anis_lloyd_expected_rs_matches_monte_carlo(n: int) -> None:
    rng = np.random.default_rng(2026 + n)
    m = 8000
    x = rng.standard_normal((m, n))
    dev = x - np.mean(x, axis=1, keepdims=True)
    cum = np.cumsum(dev, axis=1)
    r_val = np.maximum(np.max(cum, axis=1), 0.0) - np.minimum(np.min(cum, axis=1), 0.0)
    s_val = np.std(x, axis=1, ddof=0)
    mc_mean = float(np.mean(r_val / s_val))
    analytical = anis_lloyd_expected_rs(n)
    # Exact Anis-Lloyd (ddof=0) formula matches Monte Carlo within 1%
    assert abs(analytical - mc_mean) / mc_mean < 0.01


def test_rs_anis_lloyd_removes_small_sample_bias_and_batch_matches() -> None:
    paths = generate_fgn(250, 0.50, seed=42, n_paths=400)
    h_al_batch = rs_anis_lloyd_batch(paths)
    # Uncorrected R/S has ~0.55-0.59 mean; AL-Peters should sit near 0.50
    assert abs(float(np.mean(h_al_batch)) - 0.50) < 0.03

    for i in range(5):
        single = rs_anis_lloyd(paths[i])
        assert abs(single.h_al - float(h_al_batch[i])) < 1e-12
        # Raw R/S should be systematically higher than AL-corrected on white noise
    raw_mean = float(np.mean([rs_anis_lloyd(paths[i]).h_raw for i in range(100)]))
    al_mean = float(np.mean(h_al_batch[:100]))
    assert raw_mean > al_mean + 0.02


def test_ghe_brownian_and_drift_invariance() -> None:
    r = generate_fgn(16384, 0.50, seed=11)
    res = ghe(r)
    assert abs(res.h2 - 0.50) < 0.02
    assert abs(res.h1 - 0.50) < 0.02

    # Adding large inflationary nominal drift must NOT alter demeaned GHE
    res_drifted = ghe(r + 0.05)
    assert abs(res_drifted.h1 - res.h1) < 1e-10
    assert abs(res_drifted.h2 - res.h2) < 1e-10

    # Persistent fGn should yield higher H(2) than anti-persistent fGn
    fbm_check = generate_fbm(256, 0.70, seed=3)
    assert len(fbm_check) == 256
    assert ghe(generate_fgn(1024, 0.75, seed=3)).h2 > 0.65
    assert ghe(generate_fgn(1024, 0.25, seed=3)).h2 < 0.35
