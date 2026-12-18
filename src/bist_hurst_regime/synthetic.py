"""Synthetic stochastic process generators for Hurst estimator validation.

Pure NumPy implementations (no SciPy dependency):
- Exact fractional Gaussian noise (fGn) and fractional Brownian motion (fBm)
  via the Davies-Harte circulant embedding algorithm.
- Geometric Brownian Motion (GBM) with optional piecewise drift break.
- Stationary AR(1) short-memory process.
- GARCH(1,1) with standardized Student-t innovations (volatility clustering + fat tails).
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


def _as_rng(seed: int | np.random.Generator | None) -> np.random.Generator:
    if isinstance(seed, np.random.Generator):
        return seed
    return np.random.default_rng(seed)


def fgn_autocovariance(n: int, hurst: float) -> FloatArray:
    """Exact autocovariance gamma(k) for unit-variance fGn, k = 0..n-1."""
    if not (0.0 < hurst < 1.0):
        raise ValueError(f"hurst must be in (0, 1), got {hurst}")
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")
    k = np.arange(n, dtype=np.float64)
    h2 = 2.0 * hurst
    return np.asarray(
        0.5 * (np.abs(k + 1.0) ** h2 - 2.0 * (np.abs(k) ** h2) + np.abs(k - 1.0) ** h2),
        dtype=np.float64,
    )


def _cholesky_fgn(n: int, hurst: float, rng: np.random.Generator, n_paths: int) -> FloatArray:
    """Exact Cholesky fallback if circulant embedding encounters negative eigenvalues."""
    gamma = fgn_autocovariance(n, hurst)
    idx = np.abs(np.arange(n)[:, None] - np.arange(n)[None, :])
    cov = gamma[idx]
    chol = np.linalg.cholesky(cov)
    z = rng.standard_normal((n, n_paths))
    return np.asarray((chol @ z).T, dtype=np.float64)  # shape (n_paths, n)


def generate_fgn(
    n: int,
    hurst: float,
    *,
    seed: int | np.random.Generator | None = None,
    n_paths: int = 1,
) -> FloatArray:
    """Generate exact unit-variance fractional Gaussian noise via Davies-Harte.

    Parameters
    ----------
    n:
        Length of each series.
    hurst:
        True Hurst exponent in ``(0, 1)``.
    seed:
        Random seed or ``numpy.random.Generator``.
    n_paths:
        Number of independent paths. When ``n_paths == 1``, returns shape ``(n,)``;
        otherwise returns shape ``(n_paths, n)``.
    """
    if not (0.0 < hurst < 1.0):
        raise ValueError(f"hurst must be in (0, 1), got {hurst}")
    if n < 2:
        raise ValueError(f"n must be >= 2, got {n}")
    if n_paths < 1:
        raise ValueError(f"n_paths must be >= 1, got {n_paths}")

    rng = _as_rng(seed)

    if abs(hurst - 0.5) < 1e-12:
        out = rng.standard_normal((n_paths, n))
        return out[0] if n_paths == 1 else out

    # Circulant embedding size M = 2 * m with m = next power of 2 >= n
    m = 1 << (n - 1).bit_length()
    if m < n:
        m *= 2
    big_m = 2 * m

    gamma = fgn_autocovariance(m, hurst)
    first_row = np.empty(big_m, dtype=np.float64)
    first_row[:m] = gamma
    first_row[m] = 0.0
    first_row[m + 1 :] = gamma[m - 1 : 0 : -1]

    eigvals = np.fft.rfft(first_row).real
    if np.min(eigvals) < -1e-10:
        # Rare extreme H -> 1 fallback
        paths = _cholesky_fgn(n, hurst, rng, n_paths)
        return paths[0] if n_paths == 1 else paths

    eigvals = np.maximum(eigvals, 0.0)
    sqrt_eig = np.sqrt(eigvals)

    # Hermitian spectrum for rfft -> irfft:
    # rfft length is m + 1 (indices 0 .. m).
    # For real output X = sqrt(M) * irfft(W, n=M) = (1/sqrt(M)) * sum_k W_k e^{2pi i k j / M}
    # Var(W_0) = lambda_0, Var(W_m) = lambda_m, and for 1..m-1: Re(W_k), Im(W_k) ~ N(0, lambda_k / 2).
    w = np.empty((n_paths, m + 1), dtype=np.complex128)
    w[:, 0] = sqrt_eig[0] * rng.standard_normal(n_paths)
    w[:, m] = sqrt_eig[m] * rng.standard_normal(n_paths)

    if m > 1:
        scale = sqrt_eig[1:m] / np.sqrt(2.0)
        re = rng.standard_normal((n_paths, m - 1)) * scale
        im = rng.standard_normal((n_paths, m - 1)) * scale
        w[:, 1:m] = re + 1j * im

    # numpy irfft divides by big_m, so multiply by sqrt(big_m)
    x = np.fft.irfft(w, n=big_m, axis=1) * np.sqrt(float(big_m))
    paths = np.ascontiguousarray(x[:, :n], dtype=np.float64)
    return paths[0] if n_paths == 1 else paths


def generate_fbm(
    n: int,
    hurst: float,
    *,
    seed: int | np.random.Generator | None = None,
    n_paths: int = 1,
) -> FloatArray:
    """Generate fractional Brownian motion by cumulative sum of exact fGn."""
    increments = generate_fgn(n, hurst, seed=seed, n_paths=n_paths)
    return np.asarray(np.cumsum(increments, axis=-1), dtype=np.float64)


def generate_gbm_returns(
    n: int,
    *,
    mu: float = 0.002,
    sigma: float = 0.025,
    drift_break: tuple[int, float] | None = None,
    seed: int | np.random.Generator | None = None,
    n_paths: int = 1,
) -> FloatArray:
    """Generate GBM log-returns with optional piecewise drift break.

    Parameters
    ----------
    drift_break:
        Optional ``(break_index, mu_after)`` tuple; drift switches from ``mu``
        to ``mu_after`` at ``break_index``.
    """
    if n < 2:
        raise ValueError(f"n must be >= 2, got {n}")
    if sigma <= 0:
        raise ValueError(f"sigma must be > 0, got {sigma}")
    rng = _as_rng(seed)

    drift = np.full(n, mu, dtype=np.float64)
    if drift_break is not None:
        b_idx, mu_after = drift_break
        if not (0 < b_idx < n):
            raise ValueError(f"drift_break index {b_idx} out of range (0, {n})")
        drift[b_idx:] = mu_after

    noise = rng.standard_normal((n_paths, n)) * sigma
    paths = noise + drift[None, :]
    return paths[0] if n_paths == 1 else paths


def returns_to_prices(log_returns: FloatArray, s0: float = 100.0) -> FloatArray:
    """Convert 1-D log-returns (length N) to price levels (length N + 1)."""
    r = np.asarray(log_returns, dtype=np.float64)
    log_p = np.concatenate(([0.0], np.cumsum(r)))
    return np.asarray(float(s0) * np.exp(log_p), dtype=np.float64)


def generate_ar1(
    n: int,
    *,
    phi: float = 0.2,
    sigma: float = 1.0,
    burn_in: int = 200,
    seed: int | np.random.Generator | None = None,
    n_paths: int = 1,
) -> FloatArray:
    """Generate stationary AR(1) series x_t = phi * x_{t-1} + sigma * eps_t."""
    if abs(phi) >= 1.0:
        raise ValueError(f"|phi| must be < 1 for stationarity, got {phi}")
    if n < 2:
        raise ValueError(f"n must be >= 2, got {n}")
    rng = _as_rng(seed)

    total = n + burn_in
    eps = rng.standard_normal((n_paths, total)) * sigma
    out = np.empty((n_paths, total), dtype=np.float64)
    state: FloatArray = np.zeros(n_paths, dtype=np.float64)
    for t in range(total):
        state = phi * state + eps[:, t]
        out[:, t] = state
    paths = np.ascontiguousarray(out[:, burn_in:], dtype=np.float64)
    return paths[0] if n_paths == 1 else paths


def generate_garch11_t(
    n: int,
    *,
    omega: float = 1e-5,
    alpha: float = 0.08,
    beta: float = 0.90,
    df: float = 4.0,
    burn_in: int = 500,
    seed: int | np.random.Generator | None = None,
    n_paths: int = 1,
) -> FloatArray:
    """Generate GARCH(1,1) returns with unit-variance Student-t(df) innovations."""
    if alpha < 0 or beta < 0 or alpha + beta >= 1.0:
        raise ValueError(f"Require alpha>=0, beta>=0, alpha+beta<1; got {alpha}, {beta}")
    if df <= 2.0:
        raise ValueError(f"df must be > 2 for finite variance, got {df}")
    if n < 2:
        raise ValueError(f"n must be >= 2, got {n}")
    rng = _as_rng(seed)

    total = n + burn_in
    # Standardize t(df) to unit variance: Var(t_df) = df / (df - 2)
    z = rng.standard_t(df, size=(n_paths, total)) * np.sqrt((df - 2.0) / df)
    out = np.empty((n_paths, total), dtype=np.float64)

    uncond_var = omega / (1.0 - alpha - beta)
    var: FloatArray = np.full(n_paths, uncond_var, dtype=np.float64)
    prev_r2: FloatArray = np.full(n_paths, uncond_var, dtype=np.float64)

    for t in range(total):
        var = omega + alpha * prev_r2 + beta * var
        r = np.sqrt(var) * z[:, t]
        out[:, t] = r
        prev_r2 = r * r

    paths = np.ascontiguousarray(out[:, burn_in:], dtype=np.float64)
    return paths[0] if n_paths == 1 else paths


def inject_price_jump(prices: FloatArray, index: int, factor: float = 0.5) -> FloatArray:
    """Multiply prices[index:] by factor to simulate an unadjusted split/corporate action."""
    arr: FloatArray = np.asarray(prices, dtype=np.float64).copy()
    if not (1 <= index < len(arr)):
        raise ValueError(f"index {index} must be in [1, {len(arr) - 1}]")
    arr[index:] *= factor
    return arr
