"""Unit and fast Monte Carlo tests for Lo (1991) modified R/S."""

from __future__ import annotations

import math

import numpy as np
import pytest

from bist_hurst_regime import LoRSResult, estimate_lo_rs
from bist_hurst_regime.core.lo_rs import (
    _lo_direct_sf,
    _lo_dual_cdf,
    andrews_ar1_lag,
    lo_range_cdf,
    lo_range_sf,
    lo_rs_batch,
)
from bist_hurst_regime.synthetic import generate_ar1, generate_fgn


def test_lo_range_cdf_critical_values() -> None:
    """Published Lo (1991) critical values match within +/-2e-4."""
    assert lo_range_cdf(0.809) == pytest.approx(0.0248, abs=2e-4)
    assert lo_range_cdf(1.862) == pytest.approx(0.9749, abs=2e-4)
    assert lo_range_cdf(0.861) == pytest.approx(0.0498, abs=2e-4)
    assert lo_range_cdf(1.747) == pytest.approx(0.9499, abs=2e-4)


def test_lo_dual_and_direct_series_agree_and_small_tail_accurate() -> None:
    """Dual Jacobi theta CDF and 1 - direct SF agree to 1e-12 on [0.5, 3.0]; F(0.1) < 1e-100."""
    grid = np.linspace(0.5, 3.0, 51)
    for v in grid:
        vf = float(v)
        dual_f = _lo_dual_cdf(vf)
        direct_f = 1.0 - _lo_direct_sf(vf)
        assert abs(dual_f - direct_f) < 1e-12
        assert lo_range_cdf(vf) + lo_range_sf(vf) == pytest.approx(1.0, abs=1e-15)

    f_small = lo_range_cdf(0.1)
    assert 0.0 < f_small < 1e-100

    assert lo_range_cdf(0.0) == 0.0
    assert lo_range_cdf(-1.5) == 0.0
    assert lo_range_sf(0.0) == 1.0
    assert lo_range_cdf(float("inf")) == 1.0
    assert lo_range_sf(float("inf")) == 0.0
    assert math.isnan(lo_range_cdf(float("nan")))
    assert math.isnan(lo_range_sf(float("nan")))


def test_andrews_ar1_lag_symmetry_and_cap() -> None:
    """Andrews lag uses |rho1| symmetrically and caps at n // 10."""
    for rho in (0.05, 0.2, 0.3, 0.6, 0.95):
        assert andrews_ar1_lag(rho, 500) == andrews_ar1_lag(-rho, 500)
    assert andrews_ar1_lag(0.0, 500) == 0
    assert andrews_ar1_lag(0.999, 300) == 30
    assert andrews_ar1_lag(-0.999, 300) == 30

    # Alternating series triggers q_capped warning at N=300
    alt = np.tile(np.array([1.0, -1.0], dtype=np.float64), 150)
    res = estimate_lo_rs(alt)
    assert res.q_lag == 30
    assert "q_capped" in res.warnings


def test_lo_q0_matches_hand_computed_v() -> None:
    """q=0 matches exact hand-computed classical R/S statistic V."""
    rng = np.random.default_rng(12345)
    r = rng.standard_normal(128)
    res = estimate_lo_rs(r, q=0)
    assert isinstance(res, LoRSResult)
    assert res.q_lag == 0
    assert res.n == 128

    d = r - np.mean(r)
    cum = np.cumsum(d)
    r_range = max(0.0, float(np.max(cum))) - min(0.0, float(np.min(cum)))
    sigma_0 = math.sqrt(float(np.sum(d * d) / len(r)))
    v_hand = r_range / (math.sqrt(len(r)) * sigma_0)
    p_hand = min(1.0, 2.0 * min(lo_range_cdf(v_hand), lo_range_sf(v_hand)))

    assert res.sigma_q == pytest.approx(sigma_0, rel=1e-13, abs=1e-15)
    assert res.v_stat == pytest.approx(v_hand, rel=1e-13, abs=1e-15)
    assert res.p_value == pytest.approx(p_hand, rel=1e-13, abs=1e-15)


def test_lo_scale_shift_invariance_and_guards() -> None:
    """Lo V and p are invariant to affine scaling/shifting; degenerate/invalid inputs guarded."""
    r = generate_ar1(250, phi=0.25, seed=7)
    base = estimate_lo_rs(r)
    transformed = estimate_lo_rs(3.7 * r - 12.5)
    neg_scaled = estimate_lo_rs(-2.5 * r + 4.0)

    assert transformed.q_lag == base.q_lag
    assert transformed.v_stat == pytest.approx(base.v_stat, rel=1e-12)
    assert transformed.p_value == pytest.approx(base.p_value, rel=1e-12)
    assert transformed.sigma_q == pytest.approx(3.7 * base.sigma_q, rel=1e-12)
    assert neg_scaled.v_stat == pytest.approx(base.v_stat, rel=1e-12)

    # Constant series -> NaN + degenerate_variance
    const = np.full(100, 0.01, dtype=np.float64)
    c_res = estimate_lo_rs(const)
    assert math.isnan(c_res.v_stat)
    assert math.isnan(c_res.p_value)
    assert math.isnan(c_res.sigma_q)
    assert "degenerate_variance" in c_res.warnings

    # Non-finite values -> NaN + warning
    bad = r.copy()
    bad[10] = np.nan
    nf_res = estimate_lo_rs(bad)
    assert math.isnan(nf_res.v_stat)
    assert "non_finite_returns" in nf_res.warnings

    # N < 32 -> NaN + warning
    short_res = estimate_lo_rs(r[:31])
    assert math.isnan(short_res.v_stat)
    assert any(w.startswith("insufficient_n:") for w in short_res.warnings)

    # Non-1-D raises ValueError
    with pytest.raises(ValueError):
        estimate_lo_rs(np.zeros((10, 10)))

    # Invalid explicit q raises ValueError
    with pytest.raises(ValueError):
        estimate_lo_rs(r, q=-1)
    with pytest.raises(ValueError):
        estimate_lo_rs(r, q=len(r))


def test_lo_scalar_matches_batch() -> None:
    """Vectorized lo_rs_batch matches scalar estimate_lo_rs across diverse paths."""
    paths = generate_ar1(200, phi=0.35, seed=99, n_paths=15)
    paths = np.vstack([paths, np.full((1, 200), 5.0)])
    for q_opt in (None, 0, 5):
        v_b, q_b, p_b = lo_rs_batch(paths, q=q_opt)
        for i in range(paths.shape[0]):
            s = estimate_lo_rs(paths[i], q=q_opt)
            assert int(q_b[i]) == s.q_lag
            if math.isnan(s.v_stat):
                assert math.isnan(float(v_b[i]))
                assert math.isnan(float(p_b[i]))
            else:
                assert float(v_b[i]) == pytest.approx(s.v_stat, rel=1e-13, abs=1e-15)
                assert float(p_b[i]) == pytest.approx(s.p_value, rel=1e-13, abs=1e-15)


def test_lo_fast_mc_ar1_rejection_gap() -> None:
    """Fast MC: at AR(1) phi=0.3, N=500, M=300, Lo rate + 0.08 < classical rate."""
    paths = generate_ar1(500, phi=0.3, seed=20261218, n_paths=300)
    _, _, p_classic = lo_rs_batch(paths, q=0)
    _, _, p_lo = lo_rs_batch(paths, q=None)
    classic_rate = float(np.mean(p_classic < 0.05))
    lo_rate = float(np.mean(p_lo < 0.05))
    assert lo_rate + 0.08 < classic_rate


def test_lo_white_noise_smoke() -> None:
    """Sanity check on white noise paths."""
    paths = generate_fgn(250, 0.5, seed=42, n_paths=100)
    v, q, p = lo_rs_batch(paths)
    assert np.all(np.isfinite(v))
    assert np.all(q >= 0)
    assert np.all((p >= 0.0) & (p <= 1.0))
