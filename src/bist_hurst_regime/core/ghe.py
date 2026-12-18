"""Generalized Hurst Exponent (GHE, Di Matteo 2007) — diagnostic estimator.

Always operates on the demeaned log-price profile (linear drift removed) so
inflationary nominal drift in BIST equities does not create a quadratic mu^2 * tau^2
upward bias.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .scales import IntArray, ols_slope_r2

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class GHEResult:
    """Output of Generalized Hurst Exponent estimation for q=1 and q=2."""

    h1: float
    h2: float
    tau_min: int
    tau_max: int
    taus: IntArray
    k1: FloatArray
    k2: FloatArray
    n: int


def ghe(
    returns: NDArray[np.floating],
    *,
    tau_max_low: int = 5,
    tau_max_high: int = 19,
) -> GHEResult:
    """Estimate GHE H(1) and H(2) averaged over tau_max in [tau_max_low, tau_max_high].

    Parameters
    ----------
    returns:
        1-D log-return series of length N.
    """
    r = np.asarray(returns, dtype=np.float64)
    n = len(r)
    if r.ndim != 1 or n < 20 or not np.all(np.isfinite(r)):
        empty_i = np.array([], dtype=np.int64)
        empty_f = np.array([], dtype=np.float64)
        return GHEResult(
            h1=float("nan"),
            h2=float("nan"),
            tau_min=tau_max_low,
            tau_max=tau_max_high,
            taus=empty_i,
            k1=empty_f,
            k2=empty_f,
            n=n,
        )

    # Cap tau_max_high so every lag has plenty of samples
    eff_high = min(tau_max_high, max(tau_max_low, n // 4))
    eff_low = min(tau_max_low, eff_high)

    # Demeaned log-price profile: X[0] = 0, X[N] = 0 (linear drift eliminated)
    x_demeaned = r - np.mean(r)
    profile = np.concatenate(([0.0], np.cumsum(x_demeaned)))

    taus = np.arange(1, eff_high + 1, dtype=np.int64)
    k1 = np.empty(eff_high, dtype=np.float64)
    k2 = np.empty(eff_high, dtype=np.float64)

    for idx, tau in enumerate(taus):
        diffs = np.abs(profile[int(tau) :] - profile[: -int(tau)])
        k1[idx] = float(np.mean(diffs))
        k2[idx] = float(np.mean(diffs * diffs))

    if np.any(k1 <= 0.0) or np.any(k2 <= 0.0):
        return GHEResult(
            h1=float("nan"),
            h2=float("nan"),
            tau_min=eff_low,
            tau_max=eff_high,
            taus=taus,
            k1=k1,
            k2=k2,
            n=n,
        )

    log_taus = np.log(taus.astype(np.float64))
    log_k1 = np.log(k1)
    log_k2 = np.log(k2)

    h1_vals: list[float] = []
    h2_vals: list[float] = []
    for t_max in range(eff_low, eff_high + 1):
        s1, _, _ = ols_slope_r2(log_taus[:t_max], log_k1[:t_max])
        s2, _, _ = ols_slope_r2(log_taus[:t_max], log_k2[:t_max])
        if np.isfinite(s1):
            h1_vals.append(s1)
        if np.isfinite(s2):
            h2_vals.append(0.5 * s2)

    h1 = float(np.mean(h1_vals)) if h1_vals else float("nan")
    h2 = float(np.mean(h2_vals)) if h2_vals else float("nan")

    return GHEResult(
        h1=h1,
        h2=h2,
        tau_min=eff_low,
        tau_max=eff_high,
        taus=taus,
        k1=k1,
        k2=k2,
        n=n,
    )
