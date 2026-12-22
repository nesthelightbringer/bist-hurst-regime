"""Unit tests for GPH (1983) and Local Whittle (Robinson 1995) spectral estimators."""

from __future__ import annotations

import math

import numpy as np
import pytest

from bist_hurst_regime import SpectralResult, estimate_gph, estimate_local_whittle
from bist_hurst_regime.core.null import two_sided_normal_p
from bist_hurst_regime.core.spectral import (
    gph_batch,
    local_whittle_batch,
    periodogram,
)
from bist_hurst_regime.synthetic import generate_fbm, generate_fgn


def test_periodogram_equals_direct_dft() -> None:
    """periodogram() matches a brute-force direct DFT definition to 1e-12."""
    rng = np.random.default_rng(77)
    r = rng.standard_normal(96)
    m = 15
    freqs, pgram = periodogram(r, m)

    d = r - np.mean(r)
    t = np.arange(len(r), dtype=np.float64)
    for idx in range(m):
        j = idx + 1
        lam = 2.0 * math.pi * j / len(r)
        dft = np.sum(d * np.exp(-1j * lam * t))
        expected_i = (abs(dft) ** 2) / (2.0 * math.pi * len(r))
        assert float(freqs[idx]) == pytest.approx(lam, rel=1e-14)
        assert float(pgram[idx]) == pytest.approx(expected_i, rel=1e-12, abs=1e-14)


def test_gph_equals_np_polyfit_and_se_formulas() -> None:
    """GPH d equals np.polyfit slope; SE, CI, H, and p match exact definitions."""
    r = generate_fgn(500, 0.70, seed=11)
    res = estimate_gph(r)
    assert isinstance(res, SpectralResult)
    assert res.method == "gph"
    assert res.bandwidth == int(math.floor(500**0.5))
    assert res.n == 500
    assert res.warnings == ()

    freqs, pgram = periodogram(r, res.bandwidth)
    x = -np.log(4.0 * (np.sin(0.5 * freqs) ** 2))
    y = np.log(pgram)
    slope, _ = np.polyfit(x, y, 1)
    sxx = float(np.sum((x - np.mean(x)) ** 2))
    expected_se = math.pi / math.sqrt(6.0 * sxx)
    expected_se_asymp = math.pi / math.sqrt(24.0 * res.bandwidth)

    assert res.d == pytest.approx(float(slope), rel=1e-12, abs=1e-13)
    assert res.h == pytest.approx(res.d + 0.5, abs=1e-15)
    assert res.se == pytest.approx(expected_se, rel=1e-13)
    assert res.se_asymptotic == pytest.approx(expected_se_asymp, rel=1e-13)
    assert res.ci_low == pytest.approx(res.h - 1.96 * res.se, abs=1e-15)
    assert res.ci_high == pytest.approx(res.h + 1.96 * res.se, abs=1e-15)
    assert res.p_value == pytest.approx(two_sided_normal_p(res.d / res.se), abs=1e-15)


def test_local_whittle_beats_dense_grid_on_objective() -> None:
    """Local Whittle score root achieves objective R(d) <= dense grid minimum."""
    r = generate_fgn(500, 0.72, seed=23)
    res = estimate_local_whittle(r)
    assert res.method == "local_whittle"
    assert res.bandwidth == int(math.floor(500**0.65))
    assert res.warnings == ()

    freqs, pgram = periodogram(r, res.bandwidth)
    log_f = np.log(freqs)
    ell = log_f - np.mean(log_f)

    def objective_r(d_val: float) -> float:
        return float(
            np.log(np.mean((freqs ** (2.0 * d_val)) * pgram)) - 2.0 * d_val * np.mean(log_f)
        )

    grid = np.linspace(-0.49, 0.49, 2001)
    grid_vals = np.array([objective_r(float(dv)) for dv in grid])
    best_grid_val = float(np.min(grid_vals))
    best_grid_d = float(grid[int(np.argmin(grid_vals))])

    lw_val = objective_r(res.d)
    assert lw_val <= best_grid_val + 1e-14
    assert abs(res.d - best_grid_d) < 1e-3

    expected_se = 1.0 / (2.0 * math.sqrt(float(np.dot(ell, ell))))
    expected_se_asymp = 1.0 / (2.0 * math.sqrt(float(res.bandwidth)))
    assert res.se == pytest.approx(expected_se, rel=1e-13)
    assert res.se_asymptotic == pytest.approx(expected_se_asymp, rel=1e-13)
    assert res.h == pytest.approx(res.d + 0.5, abs=1e-15)
    assert res.ci_low == pytest.approx(res.h - 1.96 * res.se, abs=1e-15)
    assert res.ci_high == pytest.approx(res.h + 1.96 * res.se, abs=1e-15)
    assert res.p_value == pytest.approx(two_sided_normal_p(res.d / res.se), abs=1e-15)


def test_spectral_scalar_equals_batch() -> None:
    """gph_batch and local_whittle_batch match scalar estimators on all paths."""
    fgn_paths = generate_fgn(250, 0.65, seed=55, n_paths=10)
    fbm_path = generate_fbm(250, 0.70, seed=56, n_paths=1)[None, :]
    const_path = np.full((1, 250), 3.0)
    paths = np.vstack([fgn_paths, fbm_path, const_path])

    for m_opt in (None, 20):
        d_gph, se_gph = gph_batch(paths, m=m_opt)
        d_lw, se_lw = local_whittle_batch(paths, m=m_opt)

        for i in range(paths.shape[0]):
            sg = estimate_gph(paths[i], m=m_opt)
            sl = estimate_local_whittle(paths[i], m=m_opt)
            if math.isnan(sg.d):
                assert math.isnan(float(d_gph[i]))
            else:
                assert float(d_gph[i]) == pytest.approx(sg.d, rel=1e-13, abs=1e-14)
                assert se_gph == pytest.approx(sg.se, rel=1e-13)
            if math.isnan(sl.d):
                assert math.isnan(float(d_lw[i]))
            else:
                assert float(d_lw[i]) == pytest.approx(sl.d, rel=1e-13, abs=1e-14)
                assert se_lw == pytest.approx(sl.se, rel=1e-13)


def test_spectral_bandwidth_errors_boundary_and_guards() -> None:
    """Verify bandwidth ValueErrors, boundary_solution warning, scale/shift invariance, and guards."""
    r = generate_fgn(100, 0.50, seed=19)

    # Bandwidth out of [4, (n-1)//2] = [4, 49]
    for fn in (estimate_gph, estimate_local_whittle):
        with pytest.raises(ValueError):
            fn(r, m=3)
        with pytest.raises(ValueError):
            fn(r, m=50)
        with pytest.raises(ValueError):
            fn(r, alpha=0.0)
        with pytest.raises(ValueError):
            fn(r, alpha=1.0)
        with pytest.raises(ValueError):
            fn(np.zeros((5, 50)))

    # Non-finite and N < 32 return NaN + warning
    bad = r.copy()
    bad[0] = np.inf
    for fn in (estimate_gph, estimate_local_whittle):
        nf = fn(bad)
        assert math.isnan(nf.d)
        assert "non_finite_returns" in nf.warnings

        short = fn(r[:31])
        assert math.isnan(short.d)
        assert any(w.startswith("insufficient_n:") for w in short.warnings)

    # Constant series -> zero_periodogram_ordinate
    const = np.full(100, 1.5)
    assert "zero_periodogram_ordinate" in estimate_gph(const).warnings
    assert "zero_periodogram_ordinate" in estimate_local_whittle(const).warnings

    # Boundary warning for Local Whittle at +0.49 (integrated random walk) and -0.49 (differenced WN)
    rw = generate_fbm(256, 0.70, seed=8)
    lw_hi = estimate_local_whittle(rw)
    assert lw_hi.d == pytest.approx(0.49, abs=1e-6)
    assert "boundary_solution" in lw_hi.warnings

    diff_wn = np.diff(generate_fgn(257, 0.50, seed=9))
    lw_lo = estimate_local_whittle(diff_wn)
    assert lw_lo.d == pytest.approx(-0.49, abs=1e-6)
    assert "boundary_solution" in lw_lo.warnings

    # Affine invariance
    g1 = estimate_gph(r)
    g2 = estimate_gph(5.2 * r + 7.1)
    assert g2.d == pytest.approx(g1.d, rel=1e-12, abs=1e-13)
    assert g2.p_value == pytest.approx(g1.p_value, rel=1e-12)

    w1 = estimate_local_whittle(r)
    w2 = estimate_local_whittle(-4.3 * r + 2.9)
    assert w2.d == pytest.approx(w1.d, rel=1e-12, abs=1e-13)
    assert w2.p_value == pytest.approx(w1.p_value, rel=1e-12)


def test_spectral_non_dyadic_constant_series_returns_nan() -> None:
    """Non-dyadic constant float series (tiny demean residue) must return NaN, not boundary d=0.49."""
    for val in (0.1, 0.007):
        const = np.full(333, val, dtype=np.float64)
        g = estimate_gph(const)
        w = estimate_local_whittle(const)
        assert math.isnan(g.d) and math.isnan(g.p_value)
        assert math.isnan(w.d) and math.isnan(w.p_value)
        assert "degenerate_variance" in w.warnings or "zero_periodogram_ordinate" in w.warnings

    batch = np.vstack([np.full(333, 0.1), np.full(333, 0.007)])
    dg, _ = gph_batch(batch)
    dw, _ = local_whittle_batch(batch)
    assert np.all(np.isnan(dg))
    assert np.all(np.isnan(dw))
