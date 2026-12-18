"""Unified Hurst estimation combining DFA-1, Anis-Lloyd R/S, GHE, and null calibration."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .dfa import dfa1
from .ghe import ghe
from .null import (
    default_min_scale,
    lookup_gaussian_null,
    two_sided_normal_p,
    wild_bootstrap_test,
)
from .returns import prices_to_log_returns
from .rs import rs_anis_lloyd

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]


@dataclass(frozen=True)
class HurstResult:
    """Comprehensive Hurst estimation output (never clipped or pre-rounded)."""

    # Primary estimator: DFA-1
    h: float
    h_corrected: float
    z: float
    p_gauss: float
    p_wild: float | None
    ci_low: float
    ci_high: float
    r2: float
    scales: IntArray
    fluctuations: FloatArray

    # Secondary estimator: Anis-Lloyd R/S
    h_rs_al: float
    h_rs_al_corrected: float
    h_rs_raw: float
    z_rs_al: float
    r2_rs: float

    # Diagnostic: Generalized Hurst Exponent (demeaned)
    h_ghe_q1: float
    h_ghe_q2: float

    # Metadata
    n: int
    method: str
    null_mode: str
    low_precision: bool
    warnings: tuple[str, ...]

    @property
    def estimators_agree_sign(self) -> bool:
        """True if DFA-1*, R/S-AL*, and GHE(2) all lie on the same side of 0.5."""
        vals = (self.h_corrected, self.h_rs_al_corrected, self.h_ghe_q2)
        if not all(math.isfinite(v) for v in vals):
            return False
        return all(v > 0.5 for v in vals) or all(v < 0.5 for v in vals)


def _insufficient_result(n: int, null_mode: str, warning: str) -> HurstResult:
    nan = float("nan")
    return HurstResult(
        h=nan,
        h_corrected=nan,
        z=nan,
        p_gauss=nan,
        p_wild=None,
        ci_low=nan,
        ci_high=nan,
        r2=nan,
        scales=np.array([], dtype=np.int64),
        fluctuations=np.array([], dtype=np.float64),
        h_rs_al=nan,
        h_rs_al_corrected=nan,
        h_rs_raw=nan,
        z_rs_al=nan,
        r2_rs=nan,
        h_ghe_q1=nan,
        h_ghe_q2=nan,
        n=n,
        method="dfa1",
        null_mode=null_mode,
        low_precision=True,
        warnings=(warning,),
    )


def estimate_hurst(
    series: NDArray[np.floating] | list[float],
    *,
    is_returns: bool = False,
    null_mode: str = "wild",
    n_boot: int = 299,
    seed: int | np.random.Generator | None = 42,
    min_n: int = 128,
    force: bool = False,
) -> HurstResult:
    """Estimate Hurst exponent with DFA-1 (primary), Anis-Lloyd R/S (secondary), and GHE (diagnostic).

    Parameters
    ----------
    series:
        1-D price series (default) or log-returns when ``is_returns=True``.
    null_mode:
        ``"wild"`` (Gaussian table + ticker-level Rademacher sign-flip bootstrap)
        or ``"gaussian"`` (fast Gaussian null table only).
    min_n:
        Minimum required return count (default 128). Series shorter than ``min_n``
        return NaN unless ``force=True`` (which flags ``low_precision=True``).
    """
    if null_mode not in ("wild", "gaussian"):
        raise ValueError(f"null_mode must be 'wild' or 'gaussian', got {null_mode!r}")

    arr = np.asarray(series, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"Expected 1-D series, got shape {arr.shape}")

    try:
        returns = arr if is_returns else prices_to_log_returns(arr)
    except ValueError as exc:
        return _insufficient_result(len(arr), null_mode, f"invalid_input:{exc}")

    n = len(returns)
    if not np.all(np.isfinite(returns)):
        return _insufficient_result(n, null_mode, "non_finite_returns")

    warnings_list: list[str] = []
    low_precision = False
    if n < min_n:
        if not force or n < 32:
            return _insufficient_result(n, null_mode, f"insufficient_n:{n}<{min_n}")
        low_precision = True
        warnings_list.append(f"low_precision:n={n}<{min_n}")

    min_s = default_min_scale(n)
    dfa_res = dfa1(returns, min_scale=min_s)
    rs_res = rs_anis_lloyd(returns, min_scale=min_s)
    ghe_res = ghe(returns)

    if not math.isfinite(dfa_res.alpha):
        return _insufficient_result(n, null_mode, "dfa_fit_failed")

    null_dfa = lookup_gaussian_null("dfa1", n)
    null_rs = lookup_gaussian_null("rs_al", n)

    h_corr = dfa_res.alpha - null_dfa.mu0 + 0.5
    z_dfa = (dfa_res.alpha - null_dfa.mu0) / null_dfa.sigma0
    p_gauss = two_sided_normal_p(z_dfa)
    ci_low = h_corr - 1.96 * null_dfa.sigma0
    ci_high = h_corr + 1.96 * null_dfa.sigma0

    h_rs_corr = (
        rs_res.h_al - null_rs.mu0 + 0.5 if math.isfinite(rs_res.h_al) else float("nan")
    )
    z_rs = (
        (rs_res.h_al - null_rs.mu0) / null_rs.sigma0 if math.isfinite(rs_res.h_al) else float("nan")
    )

    p_wild: float | None = None
    if null_mode == "wild":
        wb = wild_bootstrap_test(
            returns,
            dfa_res.alpha,
            method="dfa1",
            n_boot=n_boot,
            seed=seed,
            min_scale=min_s,
        )
        p_wild = wb.p_value if math.isfinite(wb.p_value) else None

    # Diagnostic warnings (never clip or silence extreme estimates)
    if dfa_res.alpha < -0.2 or dfa_res.alpha > 1.2:
        warnings_list.append(f"fit_warning:extreme_h={dfa_res.alpha:.4f}")
    if math.isfinite(dfa_res.r2) and dfa_res.r2 < 0.85:
        warnings_list.append(f"fit_warning:low_r2={dfa_res.r2:.3f}")

    return HurstResult(
        h=dfa_res.alpha,
        h_corrected=h_corr,
        z=z_dfa,
        p_gauss=p_gauss,
        p_wild=p_wild,
        ci_low=ci_low,
        ci_high=ci_high,
        r2=dfa_res.r2,
        scales=dfa_res.scales,
        fluctuations=dfa_res.fluctuations,
        h_rs_al=rs_res.h_al,
        h_rs_al_corrected=h_rs_corr,
        h_rs_raw=rs_res.h_raw,
        z_rs_al=z_rs,
        r2_rs=rs_res.r2,
        h_ghe_q1=ghe_res.h1,
        h_ghe_q2=ghe_res.h2,
        n=n,
        method="dfa1",
        null_mode=null_mode,
        low_precision=low_precision,
        warnings=tuple(warnings_list),
    )
