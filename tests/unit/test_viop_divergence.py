"""Unit tests for VİOP spot-futures Hurst divergence and paired block bootstrap."""

from __future__ import annotations

import math
from datetime import date

import numpy as np
import pandas as pd
import pytest

from bist_hurst_regime.core.dfa import dfa1
from bist_hurst_regime.core.null import default_min_scale
from bist_hurst_regime.core.returns import prices_to_log_returns
from bist_hurst_regime.synthetic import generate_fgn, generate_garch11_t, returns_to_prices
from bist_hurst_regime.viop.continuous import (
    ContinuousContract,
    MissingRollOverlapError,
    NonPositivePriceError,
    RollEvent,
    RollRule,
    UnadjustedRollError,
)
from bist_hurst_regime.viop.divergence import (
    estimate_divergence,
    paired_block_bootstrap_delta,
)


def _make_continuous(
    dates: pd.DatetimeIndex,
    adj_close: np.ndarray,
    *,
    raw_close: np.ndarray | None = None,
    dte: np.ndarray | None = None,
    underlying: str = "THYAO",
    adjustment: str = "ratio",
    rolls: tuple[RollEvent, ...] = (),
) -> ContinuousContract:
    raw = adj_close.copy() if raw_close is None else raw_close
    days_to_exp = np.full(len(dates), 30, dtype=np.int64) if dte is None else dte
    df = pd.DataFrame(
        {
            "Close": adj_close,
            "RawClose": raw,
            "Contract": ["F_THYAO1226"] * len(dates),
            "Expiry": [date(2026, 12, 31)] * len(dates),
            "DaysToExpiry": days_to_exp,
            "Volume": np.full(len(dates), 1000.0),
            "OpenInterest": np.full(len(dates), 5000.0),
        },
        index=dates,
    )
    return ContinuousContract(
        underlying=underlying,
        df=df,
        rolls=rolls,
        adjustment=adjustment,  # type: ignore[arg-type]
        rule=RollRule(),
        price_field="Settlement",
        warnings=(),
    )


def test_identical_legs_zero_delta_p_one() -> None:
    r = generate_fgn(250, 0.65, seed=7) * 0.02
    boot = paired_block_bootstrap_delta(r, r, n_boot=199, seed=42)
    assert boot.delta == 0.0
    assert boot.p_value == 1.0
    assert boot.ci_low == 0.0
    assert boot.ci_high == 0.0
    assert boot.boot_mean == 0.0
    assert boot.boot_std == 0.0
    assert boot.block_length == math.ceil(math.sqrt(250))
    assert boot.n_boot == 199

    dates = pd.bdate_range("2024-01-02", periods=251)
    prices = returns_to_prices(r, s0=100.0)
    spot = pd.Series(prices, index=dates)
    cc = _make_continuous(dates, prices)
    div = estimate_divergence(spot, cc, n_boot=199, seed=42)
    assert div.delta_h == 0.0
    assert div.p_value == 1.0
    assert div.ci_low == 0.0
    assert div.ci_high == 0.0
    assert math.isclose(div.return_corr, 1.0, abs_tol=1e-12)
    assert math.isclose(div.mean_log_basis, 0.0, abs_tol=1e-12)
    assert math.isclose(div.mean_annualized_basis, 0.0, abs_tol=1e-12)


def test_delta_equals_alpha_diff_exact() -> None:
    r_spot = generate_fgn(250, 0.45, seed=11) * 0.02
    r_fut = generate_fgn(250, 0.72, seed=12) * 0.02
    dates = pd.bdate_range("2024-01-02", periods=251)
    spot = pd.Series(returns_to_prices(r_spot, s0=100.0), index=dates)
    cc = _make_continuous(dates, returns_to_prices(r_fut, s0=102.0))

    div = estimate_divergence(spot, cc, n_boot=199, seed=101)
    min_s = default_min_scale(250)
    expected_delta = dfa1(r_fut, min_scale=min_s).alpha - dfa1(r_spot, min_scale=min_s).alpha

    assert math.isclose(div.delta_h, expected_delta, abs_tol=1e-14)
    assert math.isclose(div.h_futures - div.h_spot, div.delta_h, abs_tol=1e-14)


def test_same_seed_reproducible() -> None:
    r_spot = generate_fgn(250, 0.50, seed=21) * 0.02
    r_fut = generate_fgn(250, 0.65, seed=22) * 0.02

    b1 = paired_block_bootstrap_delta(r_spot, r_fut, n_boot=199, seed=77)
    b2 = paired_block_bootstrap_delta(r_spot, r_fut, n_boot=199, seed=77)
    assert b1 == b2


def test_ci_excludes_zero_iff_p_le_005() -> None:
    # Mix of clearly divergent, moderate, and near-null pairs.
    pairs = [
        (generate_fgn(250, 0.25, seed=1) * 0.02, generate_fgn(250, 0.80, seed=2) * 0.02),
        (generate_fgn(250, 0.80, seed=3) * 0.02, generate_fgn(250, 0.25, seed=4) * 0.02),
        (generate_fgn(250, 0.50, seed=5) * 0.02, generate_fgn(250, 0.50, seed=6) * 0.02),
        (generate_fgn(250, 0.45, seed=7) * 0.02, generate_fgn(250, 0.60, seed=8) * 0.02),
    ]
    for n_boot in (99, 199, 999):
        for rs, rf in pairs:
            res = paired_block_bootstrap_delta(rs, rf, n_boot=n_boot, seed=42)
            ci_excludes_zero = (res.ci_low > 0.0) or (res.ci_high < 0.0)
            assert ci_excludes_zero == (res.p_value <= 0.05)


def test_swapping_legs_flips_sign() -> None:
    r_spot = generate_fgn(250, 0.40, seed=31) * 0.02
    r_fut = generate_fgn(250, 0.70, seed=32) * 0.02

    res_ab = paired_block_bootstrap_delta(r_spot, r_fut, n_boot=199, seed=55)
    res_ba = paired_block_bootstrap_delta(r_fut, r_spot, n_boot=199, seed=55)

    assert math.isclose(res_ba.delta, -res_ab.delta, abs_tol=1e-14)
    assert math.isclose(res_ba.ci_low, -res_ab.ci_high, abs_tol=1e-14)
    assert math.isclose(res_ba.ci_high, -res_ab.ci_low, abs_tol=1e-14)
    assert math.isclose(res_ba.p_value, res_ab.p_value, abs_tol=1e-14)
    assert math.isclose(res_ba.boot_mean, -res_ab.boot_mean, abs_tol=1e-14)
    assert math.isclose(res_ba.boot_std, res_ab.boot_std, abs_tol=1e-14)


def test_mismatched_dates_join_on_prices() -> None:
    all_dates = pd.bdate_range("2024-01-02", periods=300)
    r_s = generate_fgn(299, 0.50, seed=41) * 0.02
    r_f = generate_fgn(299, 0.68, seed=42) * 0.02
    p_s = returns_to_prices(r_s, s0=100.0)
    p_f = returns_to_prices(r_f, s0=105.0)

    # Drop distinct dates from each leg so their date indices do not match.
    spot_mask = np.ones(len(all_dates), dtype=bool)
    fut_mask = np.ones(len(all_dates), dtype=bool)
    spot_mask[[5, 17, 42, 100, 150]] = False
    fut_mask[[10, 23, 88, 151, 210]] = False

    spot_series = pd.Series(p_s[spot_mask], index=all_dates[spot_mask])
    cc = _make_continuous(all_dates[fut_mask], p_f[fut_mask])

    div = estimate_divergence(spot_series, cc, n_boot=199, seed=99)

    common = all_dates[spot_mask & fut_mask]
    expected_r_s = prices_to_log_returns(p_s[spot_mask & fut_mask])
    expected_r_f = prices_to_log_returns(p_f[spot_mask & fut_mask])
    min_s = default_min_scale(len(expected_r_s))
    expected_delta = dfa1(expected_r_f, min_scale=min_s).alpha - dfa1(expected_r_s, min_scale=min_s).alpha

    assert div.n == len(common) - 1
    assert div.start == common[0].date().isoformat()
    assert div.end == common[-1].date().isoformat()
    assert math.isclose(div.delta_h, expected_delta, abs_tol=1e-14)


def test_basis_uses_raw_futures_and_spot_raw() -> None:
    dates = pd.bdate_range("2024-01-02", periods=201)
    r_s = generate_fgn(200, 0.50, seed=61) * 0.015
    spot_raw_prices = returns_to_prices(r_s, s0=100.0)
    # Dividend-adjusted spot is scaled down by 0.85 (would distort basis if used).
    spot_adj_prices = spot_raw_prices * 0.85

    carry = 0.40
    dte = np.full(len(dates), 45, dtype=np.int64)
    fut_raw_prices = spot_raw_prices * np.exp(carry * dte / 365.0)
    # Ratio-adjusted futures scaled up 2.5x relative to RawClose.
    fut_adj_prices = fut_raw_prices * 2.5

    cc = _make_continuous(dates, fut_adj_prices, raw_close=fut_raw_prices, dte=dte)
    div = estimate_divergence(
        pd.Series(spot_adj_prices, index=dates),
        cc,
        spot_raw=pd.Series(spot_raw_prices, index=dates),
        n_boot=99,
        seed=42,
    )

    expected_log_basis = carry * 45.0 / 365.0
    assert math.isclose(div.mean_log_basis, expected_log_basis, abs_tol=1e-12)
    assert math.isclose(div.mean_annualized_basis, carry, abs_tol=1e-12)


def test_window_and_insufficient_n_warning() -> None:
    dates = pd.bdate_range("2024-01-02", periods=301)
    r = generate_fgn(300, 0.55, seed=71) * 0.02
    prices = returns_to_prices(r, s0=100.0)
    spot = pd.Series(prices, index=dates)
    cc = _make_continuous(dates, prices)

    div_win = estimate_divergence(spot, cc, window=150, n_boot=99, seed=42)
    assert div_win.n == 150
    assert div_win.warnings == ()

    div_short = estimate_divergence(spot.iloc[:50], cc, n_boot=99, seed=42, min_n=128)
    assert div_short.n == 49
    assert math.isnan(div_short.delta_h)
    assert math.isnan(div_short.p_value)
    assert any(w.startswith("insufficient_n:") for w in div_short.warnings)


def test_divergence_error_guards() -> None:
    dates = pd.bdate_range("2024-01-02", periods=151)
    r = generate_fgn(150, 0.50, seed=81) * 0.02
    prices = returns_to_prices(r, s0=100.0)
    spot = pd.Series(prices, index=dates)

    roll_ok = RollEvent(
        roll_date=date(2024, 3, 28),
        from_contract="F1",
        to_contract="F2",
        from_price=100.0,
        to_price=103.0,
        ratio_factor=1.03,
        diff_offset=3.0,
        reason="days_before_expiry",
    )
    cc_unadj = _make_continuous(dates, prices, adjustment="none", rolls=(roll_ok,))
    with pytest.raises(UnadjustedRollError):
        estimate_divergence(spot, cc_unadj, n_boot=49)

    roll_miss = RollEvent(
        roll_date=date(2024, 3, 28),
        from_contract="F1",
        to_contract="F2",
        from_price=100.0,
        to_price=float("nan"),
        ratio_factor=float("nan"),
        diff_offset=float("nan"),
        reason="missing_overlap",
    )
    cc_miss = _make_continuous(dates, prices, rolls=(roll_miss,))
    with pytest.raises(MissingRollOverlapError):
        estimate_divergence(spot, cc_miss, n_boot=49)

    bad_prices = prices.copy()
    bad_prices[5] = -1.0
    cc_neg = _make_continuous(dates, bad_prices, adjustment="difference")
    with pytest.raises(NonPositivePriceError):
        estimate_divergence(spot, cc_neg, n_boot=49)

    with pytest.raises(ValueError):
        paired_block_bootstrap_delta(r[:100], r[:90], n_boot=49)
    with pytest.raises(ValueError):
        paired_block_bootstrap_delta(r.reshape(10, 15), r.reshape(10, 15), n_boot=49)
    with pytest.raises(ValueError):
        paired_block_bootstrap_delta(r, r, n_boot=49, block_length=0)


@pytest.mark.slow
def test_divergence_null_rejection_white_noise_and_garch() -> None:
    """R=300 Monte Carlo check under white-noise and GARCH(1,1)-t(4) nulls: rejection <= 0.13."""
    r_trials = 300
    n = 250
    n_boot = 199

    # 1. Correlated iid Gaussian white noise (rho = 0.95, true Delta H* = 0).
    rng_wn = np.random.default_rng(202601)
    z1 = rng_wn.standard_normal((r_trials, n)) * 0.02
    z2 = rng_wn.standard_normal((r_trials, n)) * 0.02
    rho = 0.95
    wn_spot = z1
    wn_fut = rho * z1 + math.sqrt(1.0 - rho * rho) * z2

    wn_rejects = 0
    for i in range(r_trials):
        res = paired_block_bootstrap_delta(wn_spot[i], wn_fut[i], n_boot=n_boot, seed=1000 + i)
        if res.p_value <= 0.05:
            wn_rejects += 1
    wn_rate = wn_rejects / r_trials
    assert wn_rate <= 0.13, f"White-noise null rejection rate too high: {wn_rate:.3f}"

    # 2. Correlated GARCH(1,1)-t(4) volatility clustering (true Delta H* = 0).
    g_a = generate_garch11_t(n, seed=202602, n_paths=r_trials)
    g_b = generate_garch11_t(n, seed=202603, n_paths=r_trials)
    garch_spot = g_a
    garch_fut = rho * g_a + math.sqrt(1.0 - rho * rho) * g_b

    garch_rejects = 0
    for i in range(r_trials):
        res = paired_block_bootstrap_delta(
            garch_spot[i], garch_fut[i], n_boot=n_boot, seed=2000 + i
        )
        if res.p_value <= 0.05:
            garch_rejects += 1
    garch_rate = garch_rejects / r_trials
    assert garch_rate <= 0.13, f"GARCH null rejection rate too high: {garch_rate:.3f}"
