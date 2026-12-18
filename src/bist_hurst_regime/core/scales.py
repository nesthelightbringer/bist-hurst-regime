"""Scale generation and closed-form log-log OLS regression utilities."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]


def log_spaced_scales(
    n: int,
    *,
    min_scale: int = 10,
    max_scale: int | None = None,
    num_scales: int = 16,
) -> IntArray:
    """Generate unique integer log-spaced scales in [min_scale, max_scale].

    By default ``max_scale = n // 4`` so every scale has at least 4
    non-overlapping segments per direction (up to 8 with forward+backward).
    """
    if max_scale is None:
        max_scale = n // 4
    if min_scale < 4:
        raise ValueError(f"min_scale must be >= 4, got {min_scale}")
    if max_scale < min_scale:
        return np.array([], dtype=np.int64)

    raw = np.geomspace(float(min_scale), float(max_scale), num=max(num_scales, 4))
    scales = np.unique(np.round(raw).astype(np.int64))
    scales = scales[(scales >= min_scale) & (scales <= max_scale)]
    return scales


def ols_slope_r2(x: FloatArray, y: FloatArray) -> tuple[float, float, float]:
    """Closed-form OLS regression y = intercept + slope * x.

    Returns ``(slope, intercept, r_squared)``.
    """
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    if len(x_arr) < 2:
        return (float("nan"), float("nan"), float("nan"))

    x_mean = float(np.mean(x_arr))
    y_mean = float(np.mean(y_arr))
    dx = x_arr - x_mean
    dy = y_arr - y_mean
    ss_xx = float(np.dot(dx, dx))
    if ss_xx <= 0.0:
        return (float("nan"), float("nan"), float("nan"))

    ss_xy = float(np.dot(dx, dy))
    slope = ss_xy / ss_xx
    intercept = y_mean - slope * x_mean

    ss_yy = float(np.dot(dy, dy))
    if ss_yy <= 0.0:
        r2 = 1.0 if abs(slope) < 1e-12 else 0.0
    else:
        r2 = float((ss_xy * ss_xy) / (ss_xx * ss_yy))
        r2 = min(max(r2, 0.0), 1.0)
    return (float(slope), float(intercept), r2)


def ols_slope_batch(x: FloatArray, y_matrix: FloatArray) -> FloatArray:
    """Vectorized OLS slope of each row in ``y_matrix`` (M, K) against 1-D ``x`` (K,)."""
    x_arr = np.asarray(x, dtype=np.float64)
    dx = x_arr - np.mean(x_arr)
    ss_xx = float(np.dot(dx, dx))
    if ss_xx <= 0.0:
        return np.full(y_matrix.shape[0], np.nan, dtype=np.float64)
    dy = y_matrix - np.mean(y_matrix, axis=1, keepdims=True)
    return np.asarray((dy @ dx) / ss_xx, dtype=np.float64)
