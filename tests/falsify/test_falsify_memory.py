"""Adversarial falsification of the v0.2.0 memory estimators (Lo modified R/S, GPH, Local Whittle).

Written from the Claude Opus 5.6 blueprint (Sections 0, 1, 2, 4) ONLY. Every reference value here is
computed by an independent brute-force implementation inside this file; no W1 internals are reused.
Never loosen a tolerance to make code pass -- report the bug to the module owner instead.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from bist_hurst_regime.core.lo_rs import (
    andrews_ar1_lag,
    estimate_lo_rs,
    lo_range_cdf,
    lo_range_sf,
    lo_rs_batch,
)
from bist_hurst_regime.core.spectral import (
    estimate_gph,
    estimate_local_whittle,
    gph_batch,
    local_whittle_batch,
    periodogram,
)

# --------------------------------------------------------------------------------------
# Independent reference implementations (deliberately naive / O(N^2))
# --------------------------------------------------------------------------------------


def _ref_periodogram(r: np.ndarray, m: int) -> tuple[np.ndarray, np.ndarray]:
    n = len(r)
    t = np.arange(n)
    lam = 2.0 * np.pi * np.arange(1, m + 1) / n
    ii = np.empty(m)
    for j in range(1, m + 1):
        z = np.sum(r * np.exp(-1j * lam[j - 1] * t))
        ii[j - 1] = (z.real**2 + z.imag**2) / (2.0 * np.pi * n)
    return lam, ii


def _ref_lo(r: np.ndarray, q: int) -> tuple[float, float]:
    """Brute-force Lo (1991) modified R/S: returns (V, sigma_q). gamma_j uses 1/N."""
    n = len(r)
    d = r - r.mean()
    gamma = [sum(d[t] * d[t - j] for t in range(j, n)) / n for j in range(q + 1)]
    var = gamma[0] + 2.0 * sum((1.0 - j / (q + 1.0)) * gamma[j] for j in range(1, q + 1))
    s = np.cumsum(d)
    rng = max(0.0, float(s.max())) - min(0.0, float(s.min()))
    return rng / (math.sqrt(n) * math.sqrt(var)), math.sqrt(var)


def _ref_andrews(rho: float, n: int) -> int:
    rho = min(abs(rho), 0.99)
    q = math.floor((1.5 * n) ** (1.0 / 3.0) * (2.0 * rho / (1.0 - rho * rho)) ** (2.0 / 3.0))
    return min(q, n // 10)


def _ref_kuiper_direct_sf(v: float, k_max: int = 400) -> float:
    k = np.arange(1, k_max + 1, dtype=float)
    return float(np.sum(2.0 * (4.0 * k**2 * v**2 - 1.0) * np.exp(-2.0 * k**2 * v**2)))


def _ref_kuiper_dual_cdf(v: float, k_max: int = 400) -> float:
    k = np.arange(1, k_max + 1, dtype=float)
    return float(
        math.sqrt(2.0 * math.pi) * math.pi**2 * v**-3
        * np.sum(k**2 * np.exp(-(math.pi**2) * k**2 / (2.0 * v**2)))
    )


def _norm_two_sided_p(z: float) -> float:
    return math.erfc(abs(z) / math.sqrt(2.0))


def _ar1(phi: float, n: int, m: int, seed: int, burn: int = 200) -> np.ndarray:
    rng = np.random.default_rng(seed)
    e = rng.standard_normal((m, n + burn))
    x = np.empty_like(e)
    x[:, 0] = e[:, 0]
    for t in range(1, n + burn):
        x[:, t] = phi * x[:, t - 1] + e[:, t]
    return np.ascontiguousarray(x[:, burn:])


def _series(n: int = 400, seed: int = 11) -> np.ndarray:
    rng = np.random.default_rng(seed)
    e = rng.standard_normal(n + 50)
    x = np.zeros_like(e)
    for t in range(1, len(e)):
        x[t] = 0.25 * x[t - 1] + e[t]
    return x[50:] * 0.013 + 0.0004


# --------------------------------------------------------------------------------------
# Periodogram
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("n", [64, 65, 200])
def test_periodogram_equals_direct_dft(n: int) -> None:
    r = _series(n, seed=n)
    m = max(4, int(n**0.5))
    lam_ref, i_ref = _ref_periodogram(r, m)
    lam, ii = periodogram(r - r.mean(), m)
    np.testing.assert_allclose(np.asarray(lam), lam_ref, rtol=1e-12, atol=0)
    np.testing.assert_allclose(np.asarray(ii), i_ref, rtol=1e-9, atol=1e-18)


def test_periodogram_nonnegative_and_length() -> None:
    r = _series(256, 3)
    lam, ii = periodogram(r - r.mean(), 16)
    assert len(lam) == len(ii) == 16
    assert np.all(np.asarray(ii) >= 0)
    assert np.all(np.diff(np.asarray(lam)) > 0)


# --------------------------------------------------------------------------------------
# Lo modified R/S
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("q", [0, 1, 4, 9])
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_lo_statistic_matches_bruteforce_for_explicit_q(q: int, seed: int) -> None:
    r = _series(300, seed)
    v_ref, sigma_ref = _ref_lo(r, q)
    res = estimate_lo_rs(r, q=q)
    assert res.q_lag == q
    assert res.n == 300
    assert res.v_stat == pytest.approx(v_ref, rel=1e-9)
    assert res.sigma_q == pytest.approx(sigma_ref, rel=1e-9)


def test_lo_q0_equals_hand_computed_classical_range_over_sd() -> None:
    r = np.array([0.01, -0.02, 0.015, 0.03, -0.01, 0.0, -0.025, 0.02] * 8)
    d = r - r.mean()
    s = np.cumsum(d)
    expected = (max(0.0, s.max()) - min(0.0, s.min())) / (math.sqrt(len(r)) * math.sqrt(np.mean(d * d)))
    assert estimate_lo_rs(r, q=0).v_stat == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("seed", [5, 6, 7, 8])
def test_lo_default_lag_is_andrews_of_abs_rho1_and_p_value_formula(seed: int) -> None:
    r = _series(350, seed)
    d = r - r.mean()
    g0 = float(np.sum(d * d)) / len(r)
    g1 = float(np.sum(d[1:] * d[:-1])) / len(r)
    q_expected = _ref_andrews(g1 / g0, len(r))
    res = estimate_lo_rs(r)
    assert res.q_lag == q_expected
    v_ref, _ = _ref_lo(r, q_expected)
    assert res.v_stat == pytest.approx(v_ref, rel=1e-9)
    f, sf = lo_range_cdf(res.v_stat), lo_range_sf(res.v_stat)
    assert res.p_value == pytest.approx(min(1.0, 2.0 * min(f, sf)), rel=1e-9, abs=1e-15)


def test_andrews_lag_matches_formula_symmetric_and_capped() -> None:
    rng = np.random.default_rng(0)
    checked = 0
    for rho in rng.uniform(-0.98, 0.98, 60):
        for n in (64, 250, 500, 1000, 4000):
            x = (1.5 * n) ** (1 / 3) * (2 * abs(rho) / (1 - rho * rho)) ** (2 / 3)
            if abs(x - round(x)) < 1e-9:
                continue  # avoid ties at the floor boundary
            q = andrews_ar1_lag(float(rho), n)
            assert q == _ref_andrews(float(rho), n)
            assert q == andrews_ar1_lag(-float(rho), n), "must use |rho1|, never q=0 for rho<=0"
            assert 0 <= q <= n // 10
            checked += 1
    assert checked > 200
    assert andrews_ar1_lag(0.0, 250) == 0
    # Negative autocorrelation must NOT collapse to q=0 (Section 0 correction).
    assert andrews_ar1_lag(-0.3, 500) >= 1
    # |rho| clamp at 0.99: rho=1 and rho>1 finite, capped at n//10.
    assert andrews_ar1_lag(1.0, 300) == andrews_ar1_lag(0.99, 300) <= 30
    assert andrews_ar1_lag(0.9999, 300) <= 30


def test_lo_lag_cap_and_warning_on_alternating_series() -> None:
    n = 300
    rng = np.random.default_rng(1)
    r = np.where(np.arange(n) % 2 == 0, 1.0, -1.0) * 0.01 + rng.standard_normal(n) * 1e-4
    res = estimate_lo_rs(r)
    assert res.q_lag <= n // 10
    assert res.q_lag == n // 10, "alternating series must hit the cap"
    assert any("q_capped" in w for w in res.warnings)


def test_lo_explicit_q_not_flagged_capped_when_below_cap() -> None:
    res = estimate_lo_rs(_series(300, 4), q=2)
    assert not any("q_capped" in w for w in res.warnings)


@pytest.mark.parametrize("v", [0.809, 0.861, 1.747, 1.862])
def test_lo_cdf_critical_values(v: float) -> None:
    expected = {0.809: 0.0248, 0.861: 0.0498, 1.747: 0.9499, 1.862: 0.9749}[v]
    assert lo_range_cdf(v) == pytest.approx(expected, abs=2e-4)
    assert lo_range_cdf(v) + lo_range_sf(v) == pytest.approx(1.0, abs=1e-12)


def test_lo_cdf_matches_independent_direct_and_dual_series() -> None:
    for v in np.linspace(0.5, 3.0, 51):
        v = float(v)
        direct_sf = _ref_kuiper_direct_sf(v)
        assert lo_range_cdf(v) == pytest.approx(1.0 - direct_sf, abs=1e-12)
        assert lo_range_sf(v) == pytest.approx(direct_sf, abs=1e-12)
        if v < 1.0:
            assert lo_range_cdf(v) == pytest.approx(_ref_kuiper_dual_cdf(v), abs=1e-12)


def test_lo_cdf_lower_tail_uses_dual_series_not_truncated_direct() -> None:
    # The naive 20-term direct series returns ~0.009 at v=0.1; truth is ~1e-210.
    assert 0.0 <= lo_range_cdf(0.1) < 1e-100
    assert lo_range_sf(0.1) == pytest.approx(1.0, abs=1e-12)
    assert lo_range_cdf(0.3) == pytest.approx(_ref_kuiper_dual_cdf(0.3), rel=1e-6, abs=1e-30)
    assert lo_range_cdf(0.0) == 0.0
    assert lo_range_cdf(-1.0) == 0.0
    assert lo_range_sf(-1.0) == 1.0
    assert lo_range_cdf(8.0) == pytest.approx(1.0, abs=1e-12)


def test_lo_cdf_monotone_and_in_unit_interval() -> None:
    vs = np.linspace(0.05, 4.0, 400)
    f = np.array([lo_range_cdf(float(v)) for v in vs])
    assert np.all(f >= 0.0) and np.all(f <= 1.0)
    assert np.all(np.diff(f) >= -1e-12)
    assert np.all(np.isfinite(f))


def test_lo_cdf_matches_brownian_bridge_range_monte_carlo() -> None:
    """Whole-distribution check independent of the series: q=0 V on iid noise is a bridge range."""
    rng = np.random.default_rng(20261222)
    n, m = 1500, 4000
    x = rng.standard_normal((m, n))
    d = x - x.mean(axis=1, keepdims=True)
    s = np.cumsum(d, axis=1)
    rng_ = np.maximum(0.0, s.max(axis=1)) - np.minimum(0.0, s.min(axis=1))
    v = rng_ / (math.sqrt(n) * np.sqrt(np.mean(d * d, axis=1)))
    # Discrete-time walks understate the continuous range by 2*0.5826/sqrt(n) (Siegmund correction).
    v = v + 2.0 * 0.5826 / math.sqrt(n)
    for level in (0.1, 0.5, 0.9):
        v_q = float(np.quantile(v, level))
        assert lo_range_cdf(v_q) == pytest.approx(level, abs=0.03)


@pytest.mark.parametrize("scale,shift", [(7.5, 0.0), (1.0, 123.0), (1e-3, -4.2), (250.0, 1e3)])
def test_lo_scale_shift_invariance(scale: float, shift: float) -> None:
    r = _series(400, 9)
    a, b = estimate_lo_rs(r), estimate_lo_rs(r * scale + shift)
    assert a.q_lag == b.q_lag
    assert a.v_stat == pytest.approx(b.v_stat, rel=1e-8)
    assert a.p_value == pytest.approx(b.p_value, rel=1e-6, abs=1e-12)


def test_lo_batch_equals_scalar() -> None:
    paths = np.stack([_series(300, s) for s in range(12)])
    v, q, p = lo_rs_batch(paths)
    for i in range(len(paths)):
        one = estimate_lo_rs(paths[i])
        assert int(q[i]) == one.q_lag
        assert v[i] == pytest.approx(one.v_stat, rel=1e-9)
        assert p[i] == pytest.approx(one.p_value, rel=1e-8, abs=1e-14)
    v0, q0, _ = lo_rs_batch(paths, q=0)
    assert np.all(q0 == 0)
    assert v0[0] == pytest.approx(_ref_lo(paths[0], 0)[0], rel=1e-9)


def test_lo_degenerate_and_invalid_inputs() -> None:
    const = estimate_lo_rs(np.full(200, 0.01))
    assert math.isnan(const.v_stat) and math.isnan(const.p_value)
    assert any("degenerate_variance" in w for w in const.warnings)

    bad = _series(200, 1)
    bad[10] = np.nan
    res = estimate_lo_rs(bad)
    assert math.isnan(res.v_stat) and res.warnings
    inf = _series(200, 1)
    inf[3] = np.inf
    assert math.isnan(estimate_lo_rs(inf).v_stat)

    short = estimate_lo_rs(_series(200, 1)[:20])
    assert math.isnan(short.v_stat) and short.warnings

    with pytest.raises(ValueError):
        estimate_lo_rs(np.ones((10, 10)))
    with pytest.raises(ValueError):
        estimate_lo_rs(np.zeros((3, 100)))


def test_lo_rejection_rate_ar_negative_not_inflated_by_q0() -> None:
    """phi=-0.3: |rho1| lag must keep size sane (q=0 would reject ~35%)."""
    paths = _ar1(-0.3, 500, 300, seed=77)
    _, _, p = lo_rs_batch(paths)
    assert float(np.mean(p < 0.05)) <= 0.12


def test_fast_mc_ar_positive_lo_beats_classical_by_gap() -> None:
    """Spec Section 4: phi=0.3, N=500, M=300, fixed seed: Lo rate + 0.08 < classical rate."""
    paths = _ar1(0.3, 500, 300, seed=20261218)
    _, _, p_lo = lo_rs_batch(paths)
    _, q0, p_cl = lo_rs_batch(paths, q=0)
    assert np.all(q0 == 0)
    lo_rate, cl_rate = float(np.mean(p_lo < 0.05)), float(np.mean(p_cl < 0.05))
    assert lo_rate + 0.08 < cl_rate, f"lo={lo_rate:.3f} classical={cl_rate:.3f}"
    assert lo_rate <= 0.12


def test_fast_mc_white_noise_lo_size() -> None:
    paths = np.random.default_rng(31).standard_normal((300, 500))
    _, _, p = lo_rs_batch(paths)
    assert float(np.mean(p < 0.05)) <= 0.12


# --------------------------------------------------------------------------------------
# GPH
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("n,seed", [(256, 1), (500, 2), (1000, 3)])
def test_gph_equals_polyfit_on_independent_dft(n: int, seed: int) -> None:
    r = _series(n, seed)
    m = int(n**0.5)
    lam, ii = _ref_periodogram(r - r.mean(), m)
    x = -np.log(4.0 * np.sin(lam / 2.0) ** 2)
    slope = np.polyfit(x, np.log(ii), 1)[0]
    sxx = float(np.sum((x - x.mean()) ** 2))
    res = estimate_gph(r)
    assert res.method == "gph"
    assert res.bandwidth == m and res.n == n
    assert res.d == pytest.approx(slope, rel=1e-8, abs=1e-10)
    assert res.h == pytest.approx(slope + 0.5, rel=1e-8, abs=1e-10)
    assert res.se == pytest.approx(math.pi / math.sqrt(6.0 * sxx), rel=1e-9)
    assert res.se_asymptotic == pytest.approx(math.pi / math.sqrt(24.0 * m), rel=1e-9)
    assert res.ci_low == pytest.approx(res.h - 1.96 * res.se, rel=1e-9)
    assert res.ci_high == pytest.approx(res.h + 1.96 * res.se, rel=1e-9)
    assert res.p_value == pytest.approx(_norm_two_sided_p(res.d / res.se), rel=1e-7, abs=1e-12)


def test_gph_explicit_bandwidth_and_alpha() -> None:
    r = _series(400, 4)
    assert estimate_gph(r, m=30).bandwidth == 30
    assert estimate_gph(r, alpha=0.6).bandwidth == int(400**0.6)


# --------------------------------------------------------------------------------------
# Local Whittle
# --------------------------------------------------------------------------------------


def _ref_lw_objective(d: np.ndarray, lam: np.ndarray, ii: np.ndarray) -> np.ndarray:
    ml = np.mean(np.log(lam))
    return np.array([np.log(np.mean(lam ** (2.0 * di) * ii)) - 2.0 * di * ml for di in d])


@pytest.mark.parametrize("n,seed", [(250, 1), (500, 2), (1000, 3), (777, 4)])
def test_local_whittle_root_beats_dense_grid(n: int, seed: int) -> None:
    r = _series(n, seed)
    m = int(n**0.65)
    lam, ii = _ref_periodogram(r - r.mean(), m)
    grid = np.linspace(-0.49, 0.49, 19601)
    obj = _ref_lw_objective(grid, lam, ii)
    d_grid = float(grid[int(np.argmin(obj))])
    res = estimate_local_whittle(r)
    assert res.method == "local_whittle"
    assert res.bandwidth == m
    r_hat = float(_ref_lw_objective(np.array([res.d]), lam, ii)[0])
    assert r_hat <= float(obj.min()) + 1e-12, "root must not lose to a dense grid"
    assert abs(res.d - d_grid) <= 2 * (grid[1] - grid[0])
    ell = np.log(lam) - np.mean(np.log(lam))
    assert res.se == pytest.approx(1.0 / (2.0 * math.sqrt(float(np.sum(ell**2)))), rel=1e-9)
    assert res.se_asymptotic == pytest.approx(1.0 / (2.0 * math.sqrt(m)), rel=1e-9)
    assert res.h == pytest.approx(res.d + 0.5, abs=1e-12)
    assert res.ci_low == pytest.approx(res.h - 1.96 * res.se, rel=1e-9)
    assert res.p_value == pytest.approx(_norm_two_sided_p(res.d / res.se), rel=1e-7, abs=1e-12)
    # score at the root is ~0
    w = np.exp(2.0 * res.d * ell) * ii
    assert float(np.sum(w * ell) / np.sum(w)) == pytest.approx(0.0, abs=1e-9)


def test_local_whittle_boundary_solution_warning_and_bounds() -> None:
    walk_as_returns = np.cumsum(np.random.default_rng(5).standard_normal(600))
    res = estimate_local_whittle(walk_as_returns)
    assert -0.49 - 1e-9 <= res.d <= 0.49 + 1e-9
    assert res.d == pytest.approx(0.49, abs=1e-5)
    assert any("boundary_solution" in w for w in res.warnings)
    interior = estimate_local_whittle(np.random.default_rng(6).standard_normal(600))
    assert not any("boundary_solution" in w for w in interior.warnings)


# --------------------------------------------------------------------------------------
# Spectral shared guards, invariances, batch equality
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("est", [estimate_gph, estimate_local_whittle])
@pytest.mark.parametrize("scale,shift", [(9.0, 0.0), (1.0, 55.0), (1e-3, -2.0)])
def test_spectral_scale_shift_invariance(est, scale: float, shift: float) -> None:  # type: ignore[no-untyped-def]
    r = _series(500, 12)
    a, b = est(r), est(r * scale + shift)
    assert a.d == pytest.approx(b.d, abs=1e-7)
    assert a.se == pytest.approx(b.se, rel=1e-9)


@pytest.mark.parametrize("est", [estimate_gph, estimate_local_whittle])
def test_spectral_bandwidth_errors(est) -> None:  # type: ignore[no-untyped-def]
    r = _series(100, 1)
    for bad in (0, 1, 3, (100 - 1) // 2 + 1, 500):
        with pytest.raises(ValueError):
            est(r, m=bad)
    assert est(r, m=4).bandwidth == 4
    assert est(r, m=(100 - 1) // 2).bandwidth == 49


def test_spectral_default_bandwidth_clamped() -> None:
    r = _series(40, 2)  # 40**0.5=6, 40**0.65 = 10
    assert estimate_gph(r).bandwidth == int(40**0.5)
    assert estimate_local_whittle(r).bandwidth == int(40**0.65)
    r = _series(32, 2)  # 32**0.65 = 9 ; (32-1)//2 = 15
    assert 4 <= estimate_local_whittle(r).bandwidth <= 15
    # alpha tiny -> floor below 4 must clamp UP to 4
    assert estimate_gph(_series(100, 2), alpha=0.1).bandwidth == 4
    # alpha large -> must clamp DOWN to (N-1)//2
    assert estimate_local_whittle(_series(100, 2), alpha=0.99).bandwidth == 49


@pytest.mark.parametrize("est", [estimate_gph, estimate_local_whittle])
def test_spectral_degenerate_nan_nd_guards(est) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(ValueError):
        est(np.ones((20, 20)))
    bad = _series(200, 1)
    bad[7] = np.nan
    res = est(bad)
    assert math.isnan(res.d) and math.isnan(res.h) and res.warnings
    assert not any(math.isfinite(x) for x in (res.ci_low, res.ci_high, res.p_value))
    short = est(_series(200, 1)[:20])
    assert math.isnan(short.d) and short.warnings


def test_gph_constant_series_is_nan_with_zero_ordinate_warning() -> None:
    res = estimate_gph(np.full(256, 0.02))
    assert math.isnan(res.d) and math.isnan(res.h)
    assert any("zero_periodogram_ordinate" in w for w in res.warnings)
    lw = estimate_local_whittle(np.full(256, 0.02))
    assert math.isnan(lw.d), "constant data must not yield a silent finite Local Whittle d"


def test_spectral_batch_equals_scalar() -> None:
    paths = np.stack([_series(400, s) for s in range(8)])
    d_g, se_g = gph_batch(paths)
    d_l, se_l = local_whittle_batch(paths)
    for i in range(len(paths)):
        g, w = estimate_gph(paths[i]), estimate_local_whittle(paths[i])
        assert d_g[i] == pytest.approx(g.d, abs=1e-9)
        assert d_l[i] == pytest.approx(w.d, abs=1e-7)
    assert se_g == pytest.approx(estimate_gph(paths[0]).se, rel=1e-9)
    assert se_l == pytest.approx(estimate_local_whittle(paths[0]).se, rel=1e-9)
    d_m, _ = gph_batch(paths, m=25)
    assert d_m[0] == pytest.approx(estimate_gph(paths[0], m=25).d, abs=1e-9)


def test_spectral_recovers_long_memory_sign() -> None:
    """Sanity: fractionally integrated (d=0.3) noise is detected as H>0.5 by both estimators."""
    rng = np.random.default_rng(99)
    n, d_true = 2048, 0.3
    k = np.arange(1, n)
    psi = np.concatenate(([1.0], np.cumprod((k - 1 + d_true) / k)))
    e = rng.standard_normal(n + n)
    x = np.convolve(e, psi)[n : 2 * n]
    assert estimate_gph(x).d > 0.1
    assert estimate_local_whittle(x).d > 0.1
    assert estimate_local_whittle(x).d == pytest.approx(d_true, abs=0.15)
