"""Anis-Lloyd-Peters bias-corrected Rescaled Range (R/S) estimator.

Fixes all small-sample flaws of classic R/S:
- Uses population standard deviation (ddof=0) to match Anis-Lloyd theory.
- Uses forward + backward segmentation so recent bars are never dropped.
- Subtracts analytical expected log E[(R/S)_n] (Anis & Lloyd 1976; Peters 1994).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from numpy.typing import NDArray

from .scales import IntArray, log_spaced_scales, ols_slope_batch, ols_slope_r2

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class RSResult:
    """Output of Anis-Lloyd-Peters R/S estimation."""

    h_al: float
    h_raw: float
    r2: float
    scales: IntArray
    rs_means: FloatArray
    expected_rs: FloatArray
    n: int


@lru_cache(maxsize=2048)
def anis_lloyd_expected_rs(n: int) -> float:
    """Exact analytical expected R/S for iid Gaussian series of length n (ddof=0).

    Anis & Lloyd (1976, Biometrika):
        E[(R/S)_n] = (Gamma((n-1)/2) / (sqrt(pi) * Gamma(n/2)))
                     * sum_{i=1}^{n-1} sqrt((n - i) / i)

    Note: Peters (1994) multiplies by ``(n - 0.5) / n`` specifically to adjust
    for ``ddof=1`` sample std. Because we compute R/S with population std
    (``ddof=0``), the exact Anis-Lloyd formula matches Monte Carlo to <0.3%.
    Uses ``math.lgamma`` (overflow-free) and Stirling asymptotic ``sqrt(2 / (n * pi))``
    for ``n > 340``.
    """
    if n < 2:
        raise ValueError(f"n must be >= 2, got {n}")
    if n > 340:
        gamma_ratio = math.sqrt(2.0 / (n * math.pi))
    else:
        log_ratio = (
            math.lgamma(0.5 * (n - 1))
            - math.lgamma(0.5 * n)
            - 0.5 * math.log(math.pi)
        )
        gamma_ratio = math.exp(log_ratio)

    idx = np.arange(1, n, dtype=np.float64)
    series_sum = float(np.sum(np.sqrt((n - idx) / idx)))
    return gamma_ratio * series_sum


def _rs_mean_single(x: FloatArray, s: int) -> float:
    """Compute mean R/S across forward + backward segments of length s (ddof=0)."""
    n = len(x)
    n_seg = n // s
    if n_seg < 1:
        return float("nan")

    fwd = x[: n_seg * s].reshape(n_seg, s)
    segs: FloatArray
    if n % s == 0:
        segs = fwd
    else:
        bwd = x[n - n_seg * s :].reshape(n_seg, s)
        segs = np.vstack((fwd, bwd))

    dev = segs - np.mean(segs, axis=1, keepdims=True)
    cum = np.cumsum(dev, axis=1)
    # cum[:, -1] == 0 up to numerical precision; include 0 via min/max bounds
    r_val = np.maximum(np.max(cum, axis=1), 0.0) - np.minimum(np.min(cum, axis=1), 0.0)
    s_val = np.std(segs, axis=1, ddof=0)

    valid = s_val > 1e-12
    if not np.any(valid):
        return float("nan")
    return float(np.mean(r_val[valid] / s_val[valid]))


def rs_anis_lloyd(
    series: NDArray[np.floating],
    *,
    min_scale: int = 10,
    max_scale: int | None = None,
    num_scales: int = 16,
    scales: IntArray | None = None,
) -> RSResult:
    """Compute Anis-Lloyd-Peters bias-corrected R/S Hurst exponent.

    ``H_AL = 0.5 + slope(ln(R/S_n) - ln(E[(R/S)_n]) ~ ln(n))``
    """
    x = np.asarray(series, dtype=np.float64)
    n = len(x)
    if x.ndim != 1 or n < 20 or not np.all(np.isfinite(x)):
        empty_i = np.array([], dtype=np.int64)
        empty_f = np.array([], dtype=np.float64)
        return RSResult(
            h_al=float("nan"),
            h_raw=float("nan"),
            r2=float("nan"),
            scales=empty_i,
            rs_means=empty_f,
            expected_rs=empty_f,
            n=n,
        )

    scale_arr = (
        np.asarray(scales, dtype=np.int64)
        if scales is not None
        else log_spaced_scales(n, min_scale=min_scale, max_scale=max_scale, num_scales=num_scales)
    )
    if len(scale_arr) < 4:
        nan_f = np.full(len(scale_arr), np.nan, dtype=np.float64)
        return RSResult(
            h_al=float("nan"),
            h_raw=float("nan"),
            r2=float("nan"),
            scales=scale_arr,
            rs_means=nan_f,
            expected_rs=nan_f,
            n=n,
        )

    rs_means = np.array([_rs_mean_single(x, int(s)) for s in scale_arr], dtype=np.float64)
    exp_rs = np.array([anis_lloyd_expected_rs(int(s)) for s in scale_arr], dtype=np.float64)

    valid = np.isfinite(rs_means) & (rs_means > 0.0) & (exp_rs > 0.0)
    if int(np.sum(valid)) < 4:
        return RSResult(
            h_al=float("nan"),
            h_raw=float("nan"),
            r2=float("nan"),
            scales=scale_arr,
            rs_means=rs_means,
            expected_rs=exp_rs,
            n=n,
        )

    log_s = np.log(scale_arr[valid].astype(np.float64))
    log_rs = np.log(rs_means[valid])
    log_adj = log_rs - np.log(exp_rs[valid])

    h_raw, _, r2 = ols_slope_r2(log_s, log_rs)
    slope_adj, _, _ = ols_slope_r2(log_s, log_adj)
    h_al = 0.5 + slope_adj

    return RSResult(
        h_al=float(h_al),
        h_raw=float(h_raw),
        r2=float(r2),
        scales=scale_arr,
        rs_means=rs_means,
        expected_rs=exp_rs,
        n=n,
    )


def rs_anis_lloyd_batch(
    paths: FloatArray,
    *,
    min_scale: int = 10,
    max_scale: int | None = None,
    num_scales: int = 16,
    scales: IntArray | None = None,
) -> FloatArray:
    """Vectorized Anis-Lloyd-Peters R/S over a 2-D batch of paths ``(n_paths, n)``."""
    arr = np.asarray(paths, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2-D array (n_paths, n), got shape {arr.shape}")
    n_paths, n = arr.shape

    scale_arr = (
        np.asarray(scales, dtype=np.int64)
        if scales is not None
        else log_spaced_scales(n, min_scale=min_scale, max_scale=max_scale, num_scales=num_scales)
    )
    if len(scale_arr) < 4:
        return np.full(n_paths, np.nan, dtype=np.float64)

    exp_rs = np.array([anis_lloyd_expected_rs(int(s)) for s in scale_arr], dtype=np.float64)
    log_adj = np.empty((n_paths, len(scale_arr)), dtype=np.float64)

    for idx, s_val in enumerate(scale_arr):
        s = int(s_val)
        n_seg = n // s
        fwd = arr[:, : n_seg * s].reshape(n_paths, n_seg, s)
        segs: FloatArray
        if n % s == 0:
            segs = fwd
        else:
            bwd = arr[:, n - n_seg * s :].reshape(n_paths, n_seg, s)
            segs = np.concatenate((fwd, bwd), axis=1)

        dev = segs - np.mean(segs, axis=2, keepdims=True)
        cum = np.cumsum(dev, axis=2)
        r_val = np.maximum(np.max(cum, axis=2), 0.0) - np.minimum(np.min(cum, axis=2), 0.0)
        s_val_std = np.std(segs, axis=2, ddof=0)

        with np.errstate(divide="ignore", invalid="ignore"):
            rs = np.where(s_val_std > 1e-12, r_val / s_val_std, np.nan)
            rs_mean = np.nanmean(rs, axis=1)
            log_adj[:, idx] = np.log(rs_mean) - math.log(exp_rs[idx])

    return 0.5 + ols_slope_batch(np.log(scale_arr.astype(np.float64)), log_adj)
