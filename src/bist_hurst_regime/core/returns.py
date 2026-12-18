"""Return preprocessing utilities (pure NumPy)."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


def prices_to_log_returns(prices: NDArray[np.floating] | list[float]) -> FloatArray:
    """Convert a 1-D strictly positive finite price series into log-returns."""
    p = np.asarray(prices, dtype=np.float64)
    if p.ndim != 1:
        raise ValueError(f"Expected 1-D price array, got shape {p.shape}")
    if len(p) < 2:
        raise ValueError(f"Need at least 2 prices to compute returns, got {len(p)}")
    if not np.all(np.isfinite(p)):
        raise ValueError("Price series contains NaN or Inf values")
    if np.any(p <= 0.0):
        raise ValueError("Price series contains non-positive values")
    return np.diff(np.log(p))


def demean(x: NDArray[np.floating]) -> FloatArray:
    """Subtract sample mean along the last axis."""
    arr = np.asarray(x, dtype=np.float64)
    return np.asarray(arr - np.mean(arr, axis=-1, keepdims=True), dtype=np.float64)


def validate_returns(returns: NDArray[np.floating] | list[float]) -> FloatArray:
    """Validate a 1-D finite return array."""
    r = np.asarray(returns, dtype=np.float64)
    if r.ndim != 1:
        raise ValueError(f"Expected 1-D return array, got shape {r.shape}")
    if len(r) < 16:
        raise ValueError(f"Need at least 16 returns, got {len(r)}")
    if not np.all(np.isfinite(r)):
        raise ValueError("Return series contains NaN or Inf values")
    return r
