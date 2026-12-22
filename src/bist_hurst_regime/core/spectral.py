"""Semiparametric spectral long-memory estimators: GPH (1983) and Local Whittle (Robinson 1995).

Pure NumPy implementation (zero SciPy dependency) using:
- One-sided periodogram ``I(lambda_j) = |rfft(d)[j]|^2 / (2 * pi * N)`` on Fourier
  frequencies ``lambda_j = 2 * pi * j / N`` for ``j = 1 .. m``.
- Finite-sample standard errors (``pi / sqrt(6 * Sxx)`` for GPH and
  ``1 / (2 * sqrt(sum(ell^2)))`` for Local Whittle) for confidence intervals and
  two-sided p-values, while also reporting asymptotic SEs for transparency.
- Global convex minimization via 50 bisection iterations on the strictly increasing
  Local Whittle score function ``g(d) = 0`` over ``[-0.49, 0.49]``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .null import two_sided_normal_p

FloatArray = NDArray[np.float64]

_MIN_N = 32
_MIN_M = 4
_LW_BOUND = 0.49
_LW_BISECT_STEPS = 50
_LW_BOUNDARY_TOL = 1e-6
_DEGENERATE_VAR_TOL = 1e-24


@dataclass(frozen=True)
class SpectralResult:
    """Output of a semiparametric spectral long-memory estimator (GPH or Local Whittle)."""

    method: str
    d: float
    h: float
    bandwidth: int
    se: float
    se_asymptotic: float
    ci_low: float
    ci_high: float
    p_value: float
    n: int
    warnings: tuple[str, ...]


def _resolve_bandwidth(n: int, m: int | None, alpha: float) -> int:
    """Validate explicit ``m`` or compute default ``floor(n**alpha)`` clamped to ``[4, (n-1)//2]``."""
    max_m = (n - 1) // 2
    if m is not None:
        if isinstance(m, bool) or not isinstance(m, (int, np.integer)):
            raise ValueError(f"Bandwidth m must be an integer or None, got {m!r}")
        m_int = int(m)
        if m_int < _MIN_M or m_int > max_m:
            raise ValueError(f"Bandwidth m must be in [{_MIN_M}, {max_m}] for n={n}, got {m_int}")
        return m_int

    if not math.isfinite(alpha) or not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    raw_m = int(math.floor(float(n) ** float(alpha)))
    return max(_MIN_M, min(max_m, raw_m))


def periodogram(returns: FloatArray, m: int) -> tuple[FloatArray, FloatArray]:
    """Compute Fourier frequencies ``lambda_j`` and periodogram ``I(lambda_j)`` for ``j = 1..m``.

    Uses demeaned returns ``d = r - mean(r)`` and ``I = |rfft(d)[1:m+1]|^2 / (2 * pi * N)``.
    """
    arr = np.asarray(returns, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"Expected 1-D returns array, got shape {arr.shape}")
    n = int(arr.shape[0])
    max_m = (n - 1) // 2
    if isinstance(m, bool) or not isinstance(m, (int, np.integer)):
        raise ValueError(f"m must be an integer, got {m!r}")
    m_int = int(m)
    if m_int < 1 or m_int > max_m:
        raise ValueError(f"m must be in [1, {max_m}] for n={n}, got {m_int}")

    d = arr - float(np.mean(arr))
    fft_vals = np.fft.rfft(d)[1 : m_int + 1]
    freqs = (2.0 * math.pi * np.arange(1, m_int + 1, dtype=np.float64)) / float(n)
    pgram = (fft_vals.real * fft_vals.real + fft_vals.imag * fft_vals.imag) / (
        2.0 * math.pi * float(n)
    )
    return freqs, np.asarray(pgram, dtype=np.float64)


def _nan_spectral(method: str, n: int, bandwidth: int, warnings: tuple[str, ...]) -> SpectralResult:
    nan = float("nan")
    return SpectralResult(
        method=method,
        d=nan,
        h=nan,
        bandwidth=bandwidth,
        se=nan,
        se_asymptotic=nan,
        ci_low=nan,
        ci_high=nan,
        p_value=nan,
        n=n,
        warnings=warnings,
    )


def estimate_gph(
    returns: ArrayLike,
    *,
    m: int | None = None,
    alpha: float = 0.5,
) -> SpectralResult:
    """Geweke-Porter-Hudak (1983) log-periodogram estimator of memory parameter ``d``.

    Default bandwidth is ``m = floor(N**alpha)`` with ``alpha = 0.5``, clamped to
    ``[4, (N - 1) // 2]``. Explicit ``m`` outside that range raises ``ValueError``.
    """
    arr = np.asarray(returns, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"Expected 1-D returns array, got shape {arr.shape}")
    n = int(arr.shape[0])

    if m is not None:
        m_eff = _resolve_bandwidth(n, m, alpha)
    elif not math.isfinite(alpha) or not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    else:
        m_eff = 0

    if not np.all(np.isfinite(arr)):
        return _nan_spectral("gph", n, m_eff, ("non_finite_returns",))
    if n < _MIN_N:
        return _nan_spectral("gph", n, m_eff, (f"insufficient_n:{n}<{_MIN_N}",))

    if m is None:
        m_eff = _resolve_bandwidth(n, None, alpha)

    freqs, pgram = periodogram(arr, m_eff)
    if not np.all(np.isfinite(pgram)) or np.any(pgram <= 0.0):
        return _nan_spectral("gph", n, m_eff, ("zero_periodogram_ordinate",))
    centered = arr - float(np.mean(arr))
    if float(np.mean(centered * centered)) <= _DEGENERATE_VAR_TOL:
        return _nan_spectral("gph", n, m_eff, ("degenerate_variance",))

    x = -np.log(4.0 * (np.sin(0.5 * freqs) ** 2))
    y = np.log(pgram)
    x_c = x - float(np.mean(x))
    sxx = float(np.dot(x_c, x_c))
    d_hat = float(np.dot(x_c, y - float(np.mean(y))) / sxx)

    se = math.pi / math.sqrt(6.0 * sxx)
    se_asymp = math.pi / math.sqrt(24.0 * float(m_eff))
    h_hat = d_hat + 0.5
    ci_low = h_hat - 1.96 * se
    ci_high = h_hat + 1.96 * se
    p_val = two_sided_normal_p(d_hat / se)

    return SpectralResult(
        method="gph",
        d=d_hat,
        h=h_hat,
        bandwidth=m_eff,
        se=se,
        se_asymptotic=se_asymp,
        ci_low=ci_low,
        ci_high=ci_high,
        p_value=p_val,
        n=n,
        warnings=(),
    )


def _lw_score(d_val: float, ell: FloatArray, pgram: FloatArray) -> float:
    """Centered Local Whittle score ``g(d) = sum(exp(2*d*ell) * I * ell) / sum(exp(2*d*ell) * I)``."""
    u = 2.0 * d_val * ell
    u_shifted = u - float(np.max(u))
    weights = np.exp(u_shifted) * pgram
    denom = float(np.sum(weights))
    if denom <= 0.0 or not math.isfinite(denom):
        return float("nan")
    return float(np.dot(weights, ell) / denom)


def estimate_local_whittle(
    returns: ArrayLike,
    *,
    m: int | None = None,
    alpha: float = 0.65,
) -> SpectralResult:
    """Robinson (1995) Gaussian semiparametric (Local Whittle) estimator of ``d``.

    Default bandwidth is ``m = floor(N**alpha)`` with ``alpha = 0.65``, clamped to
    ``[4, (N - 1) // 2]``. Minimizes the strictly convex concentrated objective by
    bisecting the increasing score function ``g(d) = 0`` over ``[-0.49, 0.49]``.
    """
    arr = np.asarray(returns, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"Expected 1-D returns array, got shape {arr.shape}")
    n = int(arr.shape[0])

    if m is not None:
        m_eff = _resolve_bandwidth(n, m, alpha)
    elif not math.isfinite(alpha) or not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    else:
        m_eff = 0

    if not np.all(np.isfinite(arr)):
        return _nan_spectral("local_whittle", n, m_eff, ("non_finite_returns",))
    if n < _MIN_N:
        return _nan_spectral("local_whittle", n, m_eff, (f"insufficient_n:{n}<{_MIN_N}",))

    if m is None:
        m_eff = _resolve_bandwidth(n, None, alpha)

    freqs, pgram = periodogram(arr, m_eff)
    if not np.all(np.isfinite(pgram)) or float(np.sum(pgram)) <= 0.0:
        return _nan_spectral("local_whittle", n, m_eff, ("zero_periodogram_ordinate",))
    centered = arr - float(np.mean(arr))
    if float(np.mean(centered * centered)) <= _DEGENERATE_VAR_TOL:
        return _nan_spectral("local_whittle", n, m_eff, ("degenerate_variance",))

    log_freqs = np.log(freqs)
    ell = log_freqs - float(np.mean(log_freqs))

    lo = -_LW_BOUND
    hi = _LW_BOUND
    g_lo = _lw_score(lo, ell, pgram)
    g_hi = _lw_score(hi, ell, pgram)

    if not (math.isfinite(g_lo) and math.isfinite(g_hi)):
        return _nan_spectral("local_whittle", n, m_eff, ("zero_periodogram_ordinate",))

    if g_lo >= 0.0:
        d_hat = lo
    elif g_hi <= 0.0:
        d_hat = hi
    else:
        for _ in range(_LW_BISECT_STEPS):
            mid = 0.5 * (lo + hi)
            if _lw_score(mid, ell, pgram) < 0.0:
                lo = mid
            else:
                hi = mid
        d_hat = 0.5 * (lo + hi)

    warnings_list: list[str] = []
    if abs(d_hat - (-_LW_BOUND)) <= _LW_BOUNDARY_TOL or abs(d_hat - _LW_BOUND) <= _LW_BOUNDARY_TOL:
        warnings_list.append("boundary_solution")

    se = 1.0 / (2.0 * math.sqrt(float(np.dot(ell, ell))))
    se_asymp = 1.0 / (2.0 * math.sqrt(float(m_eff)))
    h_hat = d_hat + 0.5
    ci_low = h_hat - 1.96 * se
    ci_high = h_hat + 1.96 * se
    p_val = two_sided_normal_p(d_hat / se)

    return SpectralResult(
        method="local_whittle",
        d=d_hat,
        h=h_hat,
        bandwidth=m_eff,
        se=se,
        se_asymptotic=se_asymp,
        ci_low=ci_low,
        ci_high=ci_high,
        p_value=p_val,
        n=n,
        warnings=tuple(warnings_list),
    )


def gph_batch(paths: FloatArray, *, m: int | None = None) -> tuple[FloatArray, float]:
    """Vectorized GPH estimator over a 2-D batch of paths ``(n_paths, n)``.

    Returns ``(d_estimates, finite_sample_se)``.
    """
    arr = np.asarray(paths, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2-D array (n_paths, n), got shape {arr.shape}")
    n_paths, n = int(arr.shape[0]), int(arr.shape[1])

    if m is not None:
        m_eff = _resolve_bandwidth(n, m, 0.5)
    elif n < _MIN_N:
        return np.full(n_paths, np.nan, dtype=np.float64), float("nan")
    else:
        m_eff = _resolve_bandwidth(n, None, 0.5)

    if n < _MIN_N:
        return np.full(n_paths, np.nan, dtype=np.float64), float("nan")

    freqs = (2.0 * math.pi * np.arange(1, m_eff + 1, dtype=np.float64)) / float(n)
    x = -np.log(4.0 * (np.sin(0.5 * freqs) ** 2))
    x_c = x - float(np.mean(x))
    sxx = float(np.dot(x_c, x_c))
    se = math.pi / math.sqrt(6.0 * sxx)

    d_out = np.full(n_paths, np.nan, dtype=np.float64)
    if n_paths == 0:
        return d_out, se

    finite_mask = np.all(np.isfinite(arr), axis=1)
    if not np.any(finite_mask):
        return d_out, se

    safe_arr = arr[finite_mask]
    d_mat = safe_arr - np.mean(safe_arr, axis=1, keepdims=True)
    gamma0 = np.mean(d_mat * d_mat, axis=1)
    fft_mat = np.fft.rfft(d_mat, axis=1)[:, 1 : m_eff + 1]
    pgram = (fft_mat.real * fft_mat.real + fft_mat.imag * fft_mat.imag) / (2.0 * math.pi * float(n))

    pos_mask = (gamma0 > _DEGENERATE_VAR_TOL) & np.all(np.isfinite(pgram) & (pgram > 0.0), axis=1)
    if np.any(pos_mask):
        y = np.log(pgram[pos_mask])
        d_valid = (y @ x_c) / sxx
        finite_indices = np.flatnonzero(finite_mask)
        d_out[finite_indices[pos_mask]] = d_valid

    return d_out, se


def _lw_score_batch(d_vals: FloatArray, ell: FloatArray, pgram: FloatArray) -> FloatArray:
    """Vectorized Local Whittle score for shape ``(k,)`` values against ``(k, m)`` periodograms."""
    u = 2.0 * d_vals[:, None] * ell[None, :]
    u = u - np.max(u, axis=1, keepdims=True)
    weights = np.exp(u) * pgram
    denom = np.sum(weights, axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.asarray((weights @ ell) / denom, dtype=np.float64)


def local_whittle_batch(paths: FloatArray, *, m: int | None = None) -> tuple[FloatArray, float]:
    """Vectorized Local Whittle estimator over a 2-D batch of paths ``(n_paths, n)``.

    Returns ``(d_estimates, finite_sample_se)``.
    """
    arr = np.asarray(paths, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2-D array (n_paths, n), got shape {arr.shape}")
    n_paths, n = int(arr.shape[0]), int(arr.shape[1])

    if m is not None:
        m_eff = _resolve_bandwidth(n, m, 0.65)
    elif n < _MIN_N:
        return np.full(n_paths, np.nan, dtype=np.float64), float("nan")
    else:
        m_eff = _resolve_bandwidth(n, None, 0.65)

    if n < _MIN_N:
        return np.full(n_paths, np.nan, dtype=np.float64), float("nan")

    freqs = (2.0 * math.pi * np.arange(1, m_eff + 1, dtype=np.float64)) / float(n)
    log_freqs = np.log(freqs)
    ell = log_freqs - float(np.mean(log_freqs))
    se = 1.0 / (2.0 * math.sqrt(float(np.dot(ell, ell))))

    d_out = np.full(n_paths, np.nan, dtype=np.float64)
    if n_paths == 0:
        return d_out, se

    finite_mask = np.all(np.isfinite(arr), axis=1)
    if not np.any(finite_mask):
        return d_out, se

    safe_arr = arr[finite_mask]
    d_mat = safe_arr - np.mean(safe_arr, axis=1, keepdims=True)
    gamma0 = np.mean(d_mat * d_mat, axis=1)
    fft_mat = np.fft.rfft(d_mat, axis=1)[:, 1 : m_eff + 1]
    pgram = (fft_mat.real * fft_mat.real + fft_mat.imag * fft_mat.imag) / (2.0 * math.pi * float(n))

    pos_mask = (
        (gamma0 > _DEGENERATE_VAR_TOL)
        & np.all(np.isfinite(pgram), axis=1)
        & (np.sum(pgram, axis=1) > 0.0)
    )
    if not np.any(pos_mask):
        return d_out, se

    p_valid = pgram[pos_mask]
    k_valid = int(p_valid.shape[0])
    d_valid = np.full(k_valid, np.nan, dtype=np.float64)

    lo_init = np.full(k_valid, -_LW_BOUND, dtype=np.float64)
    hi_init = np.full(k_valid, _LW_BOUND, dtype=np.float64)
    g_lo = _lw_score_batch(lo_init, ell, p_valid)
    g_hi = _lw_score_batch(hi_init, ell, p_valid)

    at_lo = g_lo >= 0.0
    at_hi = (~at_lo) & (g_hi <= 0.0)
    interior = (~at_lo) & (~at_hi) & np.isfinite(g_lo) & np.isfinite(g_hi)

    d_valid[at_lo] = -_LW_BOUND
    d_valid[at_hi] = _LW_BOUND

    if np.any(interior):
        p_int = p_valid[interior]
        lo: FloatArray = np.full(int(np.sum(interior)), -_LW_BOUND, dtype=np.float64)
        hi: FloatArray = np.full(int(np.sum(interior)), _LW_BOUND, dtype=np.float64)
        for _ in range(_LW_BISECT_STEPS):
            mid = 0.5 * (lo + hi)
            g_mid = _lw_score_batch(mid, ell, p_int)
            neg = g_mid < 0.0
            lo = np.asarray(np.where(neg, mid, lo), dtype=np.float64)
            hi = np.asarray(np.where(neg, hi, mid), dtype=np.float64)
        d_valid[interior] = 0.5 * (lo + hi)

    finite_indices = np.flatnonzero(finite_mask)
    d_out[finite_indices[pos_mask]] = d_valid
    return d_out, se
