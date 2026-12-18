"""Detrended Fluctuation Analysis (DFA-1) — primary Hurst estimator.

Vectorized closed-form linear detrending with forward + backward segmentation
so the most recent bars are never discarded.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .scales import IntArray, log_spaced_scales, ols_slope_batch, ols_slope_r2

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class DFAResult:
    """Raw output of a DFA-1 fit."""

    alpha: float
    r2: float
    scales: IntArray
    fluctuations: FloatArray
    n: int


def _dfa1_fluctuation_single(profile: FloatArray, s: int) -> float:
    """Compute F(s) for 1-D integrated profile at scale s (forward + backward)."""
    n = len(profile)
    n_seg = n // s
    if n_seg < 1:
        return float("nan")

    fwd = profile[: n_seg * s].reshape(n_seg, s)
    segs: FloatArray
    if n % s == 0:
        segs = fwd
    else:
        bwd = profile[n - n_seg * s :].reshape(n_seg, s)
        segs = np.vstack((fwd, bwd))

    # Closed-form OLS linear detrend over centered grid t_c = 0..s-1 - (s-1)/2
    t_c = np.arange(s, dtype=np.float64) - 0.5 * (s - 1)
    sum_t2 = s * (s * s - 1.0) / 12.0

    centered = segs - np.mean(segs, axis=1, keepdims=True)
    # SSE per segment = sum(centered^2) - (centered @ t_c)^2 / sum_t2
    tot_ss = np.sum(centered * centered, axis=1)
    proj = centered @ t_c
    sse = np.maximum(tot_ss - (proj * proj) / sum_t2, 0.0)
    f2 = float(np.mean(sse) / s)
    return float(np.sqrt(f2))


def dfa1(
    series: NDArray[np.floating],
    *,
    min_scale: int = 10,
    max_scale: int | None = None,
    num_scales: int = 16,
    scales: IntArray | None = None,
) -> DFAResult:
    """Compute 1st-order Detrended Fluctuation Analysis (DFA-1).

    Parameters
    ----------
    series:
        1-D series (typically log-returns for fGn/equities, where ``alpha ≈ H``;
        for fBm input, ``alpha ≈ H + 1``).
    """
    x = np.asarray(series, dtype=np.float64)
    n = len(x)
    if x.ndim != 1 or n < 20 or not np.all(np.isfinite(x)):
        return DFAResult(
            alpha=float("nan"),
            r2=float("nan"),
            scales=np.array([], dtype=np.int64),
            fluctuations=np.array([], dtype=np.float64),
            n=n,
        )

    scale_arr = (
        np.asarray(scales, dtype=np.int64)
        if scales is not None
        else log_spaced_scales(n, min_scale=min_scale, max_scale=max_scale, num_scales=num_scales)
    )
    if len(scale_arr) < 4:
        return DFAResult(
            alpha=float("nan"),
            r2=float("nan"),
            scales=scale_arr,
            fluctuations=np.full(len(scale_arr), np.nan, dtype=np.float64),
            n=n,
        )

    profile = np.cumsum(x - np.mean(x))
    flucts = np.array([_dfa1_fluctuation_single(profile, int(s)) for s in scale_arr], dtype=np.float64)

    valid = np.isfinite(flucts) & (flucts > 0.0)
    if int(np.sum(valid)) < 4:
        return DFAResult(
            alpha=float("nan"),
            r2=float("nan"),
            scales=scale_arr,
            fluctuations=flucts,
            n=n,
        )

    slope, _, r2 = ols_slope_r2(np.log(scale_arr[valid].astype(np.float64)), np.log(flucts[valid]))
    return DFAResult(
        alpha=slope,
        r2=r2,
        scales=scale_arr,
        fluctuations=flucts,
        n=n,
    )


def dfa1_batch(
    paths: FloatArray,
    *,
    min_scale: int = 10,
    max_scale: int | None = None,
    num_scales: int = 16,
    scales: IntArray | None = None,
) -> FloatArray:
    """Vectorized DFA-1 over a 2-D batch of paths with shape ``(n_paths, n)``."""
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

    profiles = np.cumsum(arr - np.mean(arr, axis=1, keepdims=True), axis=1)
    log_f = np.empty((n_paths, len(scale_arr)), dtype=np.float64)

    for idx, s_val in enumerate(scale_arr):
        s = int(s_val)
        n_seg = n // s
        t_c = np.arange(s, dtype=np.float64) - 0.5 * (s - 1)
        sum_t2 = s * (s * s - 1.0) / 12.0

        fwd = profiles[:, : n_seg * s].reshape(n_paths, n_seg, s)
        if n % s == 0:
            segs = fwd
        else:
            bwd = profiles[:, n - n_seg * s :].reshape(n_paths, n_seg, s)
            segs = np.concatenate((fwd, bwd), axis=1)

        centered = segs - np.mean(segs, axis=2, keepdims=True)
        tot_ss = np.sum(centered * centered, axis=2)
        proj = centered @ t_c
        sse = np.maximum(tot_ss - (proj * proj) / sum_t2, 0.0)
        f2 = np.mean(sse, axis=1) / s
        with np.errstate(divide="ignore", invalid="ignore"):
            log_f[:, idx] = 0.5 * np.log(f2)

    return ols_slope_batch(np.log(scale_arr.astype(np.float64)), log_f)
