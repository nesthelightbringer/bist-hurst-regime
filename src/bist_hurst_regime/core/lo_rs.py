"""Lo (1991) modified Rescaled Range (R/S) test with Andrews (1991) AR(1) lag selection.

Pure NumPy implementation (zero SciPy dependency) using:
- Sample autocovariance divided by N (not N - j) so the Bartlett kernel long-run
  variance estimate is guaranteed non-negative.
- Andrews (1991) AR(1) plug-in lag using ``|rho_1|`` capped at ``0.99`` and
  ``q <= n // 10`` so negative autocorrelation never silently collapses to ``q = 0``
  and alternating series cannot blow up the truncation lag.
- Dual Jacobi theta series for ``0 < v < 1`` and direct survival series for
  ``v >= 1`` (``K = 20``) for full float64 accuracy across the entire domain.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]

_SERIES_K = 20
_K_RANGE = np.arange(1, _SERIES_K + 1, dtype=np.float64)
_K2_RANGE = _K_RANGE * _K_RANGE
_PI_SQ = math.pi * math.pi
_DUAL_PREFACTOR = math.sqrt(2.0 * math.pi) * _PI_SQ
_MIN_N = 32
_GAMMA0_TOL = 1e-24
_SIGMA_RATIO_TOL = 1e-12


@dataclass(frozen=True)
class LoRSResult:
    """Output of Lo (1991) modified R/S long-memory test."""

    v_stat: float
    q_lag: int
    p_value: float
    sigma_q: float
    n: int
    warnings: tuple[str, ...]


def _lo_direct_sf(v: float) -> float:
    """Direct survival function series ``SF(v) = 2 * sum_{k=1..K} (4 k^2 v^2 - 1) exp(-2 k^2 v^2)``."""
    v2 = v * v
    total = 0.0
    for k in range(1, _SERIES_K + 1):
        kv2 = (k * k) * v2
        total += (4.0 * kv2 - 1.0) * math.exp(-2.0 * kv2)
    return min(1.0, max(0.0, 2.0 * total))


def _lo_dual_cdf(v: float) -> float:
    """Dual Jacobi theta CDF ``F(v) = sqrt(2*pi) * pi^2 * v^-3 * sum_{k=1..K} k^2 exp(-pi^2 k^2 / (2 v^2))``."""
    if v < 0.05:
        # pi^2 / (2 * 0.05^2) ~= 1974 > 745: exact IEEE-754 float64 underflow
        return 0.0
    inv_2v2 = _PI_SQ / (2.0 * v * v)
    total = 0.0
    for k in range(1, _SERIES_K + 1):
        k2 = float(k * k)
        total += k2 * math.exp(-k2 * inv_2v2)
    val = _DUAL_PREFACTOR * (v ** -3.0) * total
    return min(1.0, max(0.0, val))


def lo_range_cdf(v: float) -> float:
    """Asymptotic CDF ``F_V(v)`` of the range of a Brownian bridge (Lo 1991, eq. 3.6)."""
    if math.isnan(v):
        return float("nan")
    if v <= 0.0:
        return 0.0
    if v >= 20.0:
        return 1.0
    if v < 1.0:
        return _lo_dual_cdf(v)
    return 1.0 - _lo_direct_sf(v)


def lo_range_sf(v: float) -> float:
    """Asymptotic survival function ``1 - F_V(v)`` of the range of a Brownian bridge."""
    if math.isnan(v):
        return float("nan")
    if v <= 0.0:
        return 1.0
    if v >= 20.0:
        return 0.0
    if v >= 1.0:
        return _lo_direct_sf(v)
    return 1.0 - _lo_dual_cdf(v)


def _lo_p_value_batch(v_arr: FloatArray) -> FloatArray:
    """Vectorized two-sided p-value ``min(1, 2 * min(F(v), SF(v)))``."""
    p_out = np.full(v_arr.shape, np.nan, dtype=np.float64)
    finite = np.isfinite(v_arr)
    if not np.any(finite):
        return p_out

    # v <= 0 or v >= 20 -> p = 0.0
    extreme = finite & ((v_arr <= 0.0) | (v_arr >= 20.0))
    p_out[extreme] = 0.0

    # 0 < v < 1: dual theta CDF
    low_mask = finite & (v_arr > 0.0) & (v_arr < 1.0)
    if np.any(low_mask):
        v_low = v_arr[low_mask]
        f_low = np.zeros_like(v_low)
        nz = v_low >= 0.05
        if np.any(nz):
            vn = v_low[nz]
            inv_2v2 = _PI_SQ / (2.0 * vn * vn)
            exponents = -inv_2v2[:, None] * _K2_RANGE[None, :]
            terms = _K2_RANGE[None, :] * np.exp(exponents)
            f_nz = np.clip(_DUAL_PREFACTOR * (vn ** -3.0) * np.sum(terms, axis=1), 0.0, 1.0)
            f_low[nz] = f_nz
        p_out[low_mask] = np.minimum(1.0, 2.0 * np.minimum(f_low, 1.0 - f_low))

    # 1 <= v < 20: direct survival series
    high_mask = finite & (v_arr >= 1.0) & (v_arr < 20.0)
    if np.any(high_mask):
        v_hi = v_arr[high_mask]
        kv2 = (v_hi * v_hi)[:, None] * _K2_RANGE[None, :]
        sf_hi = np.clip(2.0 * np.sum((4.0 * kv2 - 1.0) * np.exp(-2.0 * kv2), axis=1), 0.0, 1.0)
        p_out[high_mask] = np.minimum(1.0, 2.0 * np.minimum(1.0 - sf_hi, sf_hi))

    return p_out


def _andrews_ar1_lag_raw(rho1: float, n: int) -> int:
    """Uncapped Andrews (1991) AR(1) plug-in lag using ``min(|rho1|, 0.99)``."""
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")
    if not math.isfinite(rho1):
        return 0
    rho = min(abs(float(rho1)), 0.99)
    if rho == 0.0:
        return 0
    factor = (2.0 * rho) / (1.0 - rho * rho)
    return int(math.floor(((1.5 * float(n)) ** (1.0 / 3.0)) * (factor ** (2.0 / 3.0))))


def andrews_ar1_lag(rho1: float, n: int) -> int:
    """Andrews (1991) AR(1) plug-in truncation lag for Bartlett kernel, capped at ``n // 10``."""
    raw = _andrews_ar1_lag_raw(rho1, n)
    return min(raw, n // 10)


def _validate_q(q: int | None, n: int) -> int | None:
    if q is None:
        return None
    if isinstance(q, bool) or not isinstance(q, (int, np.integer)):
        raise ValueError(f"q must be an integer or None, got {q!r}")
    q_int = int(q)
    if q_int < 0 or (n > 0 and q_int >= n):
        raise ValueError(f"q must be in [0, {max(0, n - 1)}], got {q_int}")
    return q_int


def _nan_result(n: int, q_lag: int, warnings: tuple[str, ...]) -> LoRSResult:
    nan = float("nan")
    return LoRSResult(
        v_stat=nan,
        q_lag=q_lag,
        p_value=nan,
        sigma_q=nan,
        n=n,
        warnings=warnings,
    )


def estimate_lo_rs(returns: ArrayLike, *, q: int | None = None) -> LoRSResult:
    """Compute Lo (1991) modified R/S statistic, lag ``q``, and two-sided p-value.

    Parameters
    ----------
    returns:
        1-D return series.
    q:
        Optional explicit Bartlett truncation lag (``q = 0`` gives classical R/S
        evaluated under Lo's Brownian-bridge range distribution). When ``None``,
        uses Andrews (1991) AR(1) plug-in selection capped at ``n // 10``.
    """
    arr = np.asarray(returns, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"Expected 1-D returns array, got shape {arr.shape}")

    n = int(arr.shape[0])
    q_explicit = _validate_q(q, n)
    default_q = 0 if q_explicit is None else q_explicit

    if not np.all(np.isfinite(arr)):
        return _nan_result(n, default_q, ("non_finite_returns",))
    if n < _MIN_N:
        return _nan_result(n, default_q, (f"insufficient_n:{n}<{_MIN_N}",))

    d = arr - float(np.mean(arr))
    gamma_0 = float(np.dot(d, d) / float(n))
    if not math.isfinite(gamma_0) or gamma_0 <= _GAMMA0_TOL:
        return _nan_result(n, default_q, ("degenerate_variance",))

    warnings_list: list[str] = []
    if q_explicit is None:
        gamma_1 = float(np.dot(d[1:], d[:-1]) / float(n))
        rho1 = gamma_1 / gamma_0
        q_raw = _andrews_ar1_lag_raw(rho1, n)
        q_cap = n // 10
        if q_raw > q_cap:
            q_eff = q_cap
            warnings_list.append("q_capped")
        else:
            q_eff = q_raw
    else:
        q_eff = q_explicit

    if q_eff == 0:
        sigma_q_sq = gamma_0
    else:
        denom = float(q_eff + 1)
        weighted_sum = 0.0
        for j in range(1, q_eff + 1):
            gamma_j = float(np.dot(d[j:], d[:-j]) / float(n))
            weighted_sum += (1.0 - float(j) / denom) * gamma_j
        sigma_q_sq = gamma_0 + 2.0 * weighted_sum

    if not math.isfinite(sigma_q_sq) or sigma_q_sq <= _SIGMA_RATIO_TOL * gamma_0:
        warnings_list.append("degenerate_variance")
        return _nan_result(n, q_eff, tuple(warnings_list))

    sigma_q = math.sqrt(sigma_q_sq)
    cum = np.cumsum(d)
    r_range = max(0.0, float(np.max(cum))) - min(0.0, float(np.min(cum)))
    v_stat = r_range / (math.sqrt(float(n)) * sigma_q)

    cdf = lo_range_cdf(v_stat)
    sf = lo_range_sf(v_stat)
    p_value = min(1.0, 2.0 * min(cdf, sf))

    return LoRSResult(
        v_stat=float(v_stat),
        q_lag=q_eff,
        p_value=float(p_value),
        sigma_q=float(sigma_q),
        n=n,
        warnings=tuple(warnings_list),
    )


def lo_rs_batch(
    paths: FloatArray,
    *,
    q: int | None = None,
) -> tuple[FloatArray, IntArray, FloatArray]:
    """Vectorized Lo (1991) modified R/S over a 2-D batch of paths ``(n_paths, n)``.

    Returns ``(v_stats, q_lags, p_values)``.
    """
    arr = np.asarray(paths, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2-D array (n_paths, n), got shape {arr.shape}")

    n_paths, n = int(arr.shape[0]), int(arr.shape[1])
    q_explicit = _validate_q(q, n)

    if n < _MIN_N or n_paths == 0:
        q_fill = 0 if q_explicit is None else q_explicit
        return (
            np.full(n_paths, np.nan, dtype=np.float64),
            np.full(n_paths, q_fill, dtype=np.int64),
            np.full(n_paths, np.nan, dtype=np.float64),
        )

    finite_mask = np.all(np.isfinite(arr), axis=1)
    safe_arr = np.where(finite_mask[:, None], arr, 0.0)
    d = safe_arr - np.mean(safe_arr, axis=1, keepdims=True)
    gamma_0 = np.sum(d * d, axis=1) / float(n)
    gamma_ok = finite_mask & np.isfinite(gamma_0) & (gamma_0 > _GAMMA0_TOL)

    if q_explicit is None:
        gamma_1 = np.sum(d[:, 1:] * d[:, :-1], axis=1) / float(n)
        with np.errstate(divide="ignore", invalid="ignore"):
            rho1 = np.where(gamma_ok, gamma_1 / gamma_0, 0.0)
        rho = np.minimum(np.abs(rho1), 0.99)
        factor = (2.0 * rho) / (1.0 - rho * rho)
        q_raw = np.floor(((1.5 * float(n)) ** (1.0 / 3.0)) * (factor ** (2.0 / 3.0))).astype(
            np.int64
        )
        q_arr = np.where(gamma_ok, np.minimum(q_raw, n // 10), 0).astype(np.int64)
    else:
        q_arr = np.full(n_paths, q_explicit, dtype=np.int64)

    max_q = int(np.max(q_arr)) if n_paths > 0 else 0
    if max_q == 0:
        sigma_q_sq = gamma_0.copy()
    else:
        weighted = np.zeros(n_paths, dtype=np.float64)
        denom = (q_arr + 1).astype(np.float64)
        for j in range(1, max_q + 1):
            active = gamma_ok & (q_arr >= j)
            if not np.any(active):
                break
            d_act = d[active]
            gamma_j = np.sum(d_act[:, j:] * d_act[:, :-j], axis=1) / float(n)
            weighted[active] += (1.0 - float(j) / denom[active]) * gamma_j
        sigma_q_sq = gamma_0 + 2.0 * weighted

    valid = gamma_ok & np.isfinite(sigma_q_sq) & (sigma_q_sq > _SIGMA_RATIO_TOL * gamma_0)

    v_arr = np.full(n_paths, np.nan, dtype=np.float64)
    if np.any(valid):
        cum = np.cumsum(d[valid], axis=1)
        r_range = np.maximum(0.0, np.max(cum, axis=1)) - np.minimum(0.0, np.min(cum, axis=1))
        sigma_q = np.sqrt(sigma_q_sq[valid])
        v_arr[valid] = r_range / (math.sqrt(float(n)) * sigma_q)

    p_arr = _lo_p_value_batch(v_arr)
    return v_arr, q_arr, p_arr
