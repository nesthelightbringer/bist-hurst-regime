"""Unit tests for synthetic stochastic process generators."""

from __future__ import annotations

import numpy as np
import pytest

from bist_hurst_regime.synthetic import (
    fgn_autocovariance,
    generate_ar1,
    generate_fbm,
    generate_fgn,
    generate_garch11_t,
    generate_gbm_returns,
    inject_price_jump,
    returns_to_prices,
)


@pytest.mark.parametrize("hurst", [0.25, 0.50, 0.75])
def test_davies_harte_lag1_acf_and_variance(hurst: float) -> None:
    x = generate_fgn(32768, hurst, seed=42)
    assert x.shape == (32768,)
    assert abs(float(np.var(x)) - 1.0) < 0.04
    emp_acf1 = float(np.corrcoef(x[:-1], x[1:])[0, 1])
    theo_acf1 = 0.5 * (2.0 ** (2.0 * hurst) - 2.0)
    assert abs(emp_acf1 - theo_acf1) < 0.02


def test_fgn_deterministic_seed_and_batch() -> None:
    a = generate_fgn(250, 0.7, seed=123)
    b = generate_fgn(250, 0.7, seed=123)
    np.testing.assert_array_equal(a, b)

    batch = generate_fgn(250, 0.3, seed=123, n_paths=10)
    assert batch.shape == (10, 250)


def test_fbm_variance_scaling() -> None:
    hurst = 0.70
    paths = generate_fbm(256, hurst, seed=7, n_paths=1000)
    # Var(B_H(t)) = t^(2H); check ratio Var(B_H(128)) / Var(B_H(32)) ~ 4^(2H)
    var32 = float(np.var(paths[:, 31]))
    var128 = float(np.var(paths[:, 127]))
    ratio = var128 / var32
    expected = 4.0 ** (2.0 * hurst)
    assert abs(ratio - expected) / expected < 0.15


def test_gbm_drift_break_and_prices() -> None:
    r = generate_gbm_returns(200, mu=0.0, sigma=0.01, drift_break=(100, 0.01), seed=1)
    assert float(np.mean(r[100:])) > float(np.mean(r[:100])) + 0.005
    p = returns_to_prices(r, s0=100.0)
    assert p.shape == (201,)
    assert p[0] == 100.0
    jumped = inject_price_jump(p, 50, factor=0.5)
    np.testing.assert_allclose(jumped[50:], p[50:] * 0.5)


def test_ar1_empirical_phi() -> None:
    x = generate_ar1(20000, phi=0.35, seed=99)
    emp = float(np.corrcoef(x[:-1], x[1:])[0, 1])
    assert abs(emp - 0.35) < 0.025


def test_garch11_volatility_clustering_and_heavy_tails() -> None:
    r = generate_garch11_t(20000, alpha=0.08, beta=0.90, df=4.0, seed=5)
    r2 = r * r
    acf_sq = float(np.corrcoef(r2[:-1], r2[1:])[0, 1])
    # Squared returns must exhibit positive autocorrelation (vol clustering)
    assert acf_sq > 0.05
    # Excess kurtosis should be clearly positive
    kurt = float(np.mean((r / np.std(r)) ** 4)) - 3.0
    assert kurt > 3.0


def test_invalid_params_raise() -> None:
    with pytest.raises(ValueError):
        fgn_autocovariance(10, 1.0)
    with pytest.raises(ValueError):
        generate_ar1(100, phi=1.0)
    with pytest.raises(ValueError):
        generate_garch11_t(100, alpha=0.5, beta=0.6)
