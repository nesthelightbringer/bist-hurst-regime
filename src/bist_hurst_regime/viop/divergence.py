"""Spot-futures Hurst divergence and paired circular block bootstrap."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import cast

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

from ..core.dfa import dfa1, dfa1_batch
from ..core.null import default_min_scale, lookup_gaussian_null
from ..core.returns import prices_to_log_returns
from .continuous import (
    ContinuousContract,
    MissingRollOverlapError,
    NonPositivePriceError,
    UnadjustedRollError,
)

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class PairedBootstrapResult:
    """Paired circular moving-block bootstrap summary for ``Delta H* = alpha_fut - alpha_spot``."""

    delta: float
    ci_low: float
    ci_high: float
    p_value: float
    boot_mean: float
    boot_std: float
    block_length: int
    n_boot: int


@dataclass(frozen=True)
class SpotFuturesDivergence:
    """Spot-vs-futures Hurst divergence, paired bootstrap inference, and raw basis diagnostics."""

    underlying: str
    n: int
    start: str
    end: str
    h_spot: float
    h_futures: float
    delta_h: float
    ci_low: float
    ci_high: float
    p_value: float
    block_length: int
    n_boot: int
    seed: int
    return_corr: float
    mean_log_basis: float
    mean_annualized_basis: float
    warnings: tuple[str, ...]


def _normalize_date_index(idx: pd.Index) -> pd.DatetimeIndex:
    """Normalize an index to timezone-naive midnight Timestamps."""
    dt_idx = pd.DatetimeIndex(pd.to_datetime(idx))
    if dt_idx.tz is not None:
        dt_idx = dt_idx.tz_localize(None)
    return cast(pd.DatetimeIndex, dt_idx.normalize())


def paired_block_bootstrap_delta(
    r_spot: ArrayLike,
    r_futures: ArrayLike,
    *,
    n_boot: int = 999,
    block_length: int | None = None,
    seed: int = 42,
) -> PairedBootstrapResult:
    """Paired circular moving-block bootstrap for ``delta = alpha_fut - alpha_spot``.

    Uses identical circular block indices for both return legs to preserve their
    contemporaneous cross-correlation and short-range serial dependence. Because
    the finite-sample DFA-1 Gaussian null mean ``mu_0(N)`` is identical for both
    equal-length legs, it cancels exactly: ``Delta H* = alpha_fut - alpha_spot``.

    Confidence intervals and p-values use the centred symmetric pivot
    ``e_b = |delta_b - mean(delta_b)|`` so that the 95% CI excludes 0 if and
    only if ``p_value <= 0.05`` (for ``n_boot >= 19``).
    """
    rs = np.asarray(r_spot, dtype=np.float64)
    rf = np.asarray(r_futures, dtype=np.float64)
    if rs.ndim != 1 or rf.ndim != 1:
        raise ValueError(
            f"Expected 1-D return arrays, got shapes {rs.shape} and {rf.shape}"
        )
    if len(rs) != len(rf):
        raise ValueError(
            f"r_spot and r_futures must have equal length, got {len(rs)} and {len(rf)}"
        )
    if n_boot < 1:
        raise ValueError(f"n_boot must be >= 1, got {n_boot}")

    n = len(rs)
    if n < 20:
        raise ValueError(f"Need at least 20 aligned returns, got {n}")
    if not np.all(np.isfinite(rs)) or not np.all(np.isfinite(rf)):
        raise ValueError("Return arrays must contain only finite values")

    blk = int(math.ceil(math.sqrt(float(n)))) if block_length is None else int(block_length)
    if blk < 1 or blk > n:
        raise ValueError(f"block_length must be in [1, {n}], got {blk}")

    min_s = default_min_scale(n)
    alpha_spot = dfa1(rs, min_scale=min_s).alpha
    alpha_fut = dfa1(rf, min_scale=min_s).alpha
    delta = float(alpha_fut - alpha_spot)
    if not math.isfinite(delta):
        nan = float("nan")
        return PairedBootstrapResult(
            delta=nan,
            ci_low=nan,
            ci_high=nan,
            p_value=nan,
            boot_mean=nan,
            boot_std=nan,
            block_length=blk,
            n_boot=0,
        )

    rng = np.random.default_rng(seed)
    n_blocks = int(math.ceil(n / blk))
    starts = rng.integers(0, n, size=(n_boot, n_blocks))
    offsets = np.arange(blk, dtype=np.int64)
    idx = ((starts[:, :, None] + offsets[None, None, :]) % n).reshape(n_boot, n_blocks * blk)[
        :, :n
    ]

    boot_spot = rs[idx]
    boot_fut = rf[idx]
    boot_alpha_spot = dfa1_batch(boot_spot, min_scale=min_s)
    boot_alpha_fut = dfa1_batch(boot_fut, min_scale=min_s)
    boot_deltas = boot_alpha_fut - boot_alpha_spot

    valid = boot_deltas[np.isfinite(boot_deltas)]
    n_valid = len(valid)
    if n_valid == 0:
        nan = float("nan")
        return PairedBootstrapResult(
            delta=delta,
            ci_low=nan,
            ci_high=nan,
            p_value=nan,
            boot_mean=nan,
            boot_std=nan,
            block_length=blk,
            n_boot=0,
        )

    boot_mean = float(np.mean(valid))
    boot_std = float(np.std(valid, ddof=1)) if n_valid > 1 else 0.0
    e_b = np.abs(valid - boot_mean)
    e_sorted = np.sort(e_b)

    # Exact ceil(0.95 * (n_valid + 1)) in integer arithmetic (19/20) to avoid float jitter.
    k_rank = (19 * (n_valid + 1) + 19) // 20
    k_idx = min(k_rank, n_valid) - 1
    radius = float(e_sorted[k_idx])

    ci_low = float(delta - radius)
    ci_high = float(delta + radius)
    exceed = int(np.sum(e_b >= abs(delta)))
    p_value = float((1 + exceed) / (n_valid + 1))

    return PairedBootstrapResult(
        delta=delta,
        ci_low=ci_low,
        ci_high=ci_high,
        p_value=p_value,
        boot_mean=boot_mean,
        boot_std=boot_std,
        block_length=blk,
        n_boot=n_valid,
    )


def estimate_divergence(
    spot_close: pd.Series,
    futures: ContinuousContract,
    *,
    spot_raw: pd.Series | None = None,
    window: int | None = None,
    n_boot: int = 999,
    block_length: int | None = None,
    seed: int = 42,
    min_n: int = 128,
) -> SpotFuturesDivergence:
    """Estimate spot-vs-futures Hurst divergence on date-aligned prices.

    Inner-joins spot and futures **prices** on dates first, then computes
    log-returns so both legs span identical trading horizons. Basis metrics
    always use the raw held futures price (``RawClose``) against ``spot_raw``
    when provided (falling back to ``spot_close``).
    """
    if futures.adjustment == "none" and len(futures.rolls) > 0:
        raise UnadjustedRollError(
            "Cannot estimate divergence on an unadjusted continuous contract with rolls"
        )
    if any(r.reason == "missing_overlap" for r in futures.rolls):
        raise MissingRollOverlapError(
            "Cannot estimate divergence on a continuous contract with missing roll overlap"
        )
    if window is not None and window < 1:
        raise ValueError(f"window must be >= 1, got {window}")
    if min_n < 20:
        raise ValueError(f"min_n must be >= 20, got {min_n}")
    if n_boot < 1:
        raise ValueError(f"n_boot must be >= 1, got {n_boot}")

    spot_s = spot_close.dropna().copy()
    spot_s.index = _normalize_date_index(spot_s.index)
    if spot_s.index.has_duplicates:
        raise ValueError("spot_close contains duplicate dates")
    spot_s = spot_s.sort_index()

    fut_df = futures.df.copy()
    fut_df.index = _normalize_date_index(fut_df.index)
    if fut_df.index.has_duplicates:
        raise ValueError("futures.df contains duplicate dates")
    fut_df = fut_df.sort_index()

    common_dates = spot_s.index.intersection(fut_df.index).sort_values()
    if window is not None and len(common_dates) > window + 1:
        common_dates = common_dates[-(window + 1) :]

    warnings_list: list[str] = list(futures.warnings)
    n_prices = len(common_dates)
    n = max(0, n_prices - 1)
    start = pd.Timestamp(common_dates[0]).date().isoformat() if n_prices > 0 else ""
    end = pd.Timestamp(common_dates[-1]).date().isoformat() if n_prices > 0 else ""

    if n < min_n:
        nan = float("nan")
        warnings_list.append(f"insufficient_n:{n}<{min_n}")
        blk_fallback = (
            int(block_length)
            if block_length is not None
            else (int(math.ceil(math.sqrt(float(n)))) if n > 0 else 0)
        )
        return SpotFuturesDivergence(
            underlying=futures.underlying,
            n=n,
            start=start,
            end=end,
            h_spot=nan,
            h_futures=nan,
            delta_h=nan,
            ci_low=nan,
            ci_high=nan,
            p_value=nan,
            block_length=blk_fallback,
            n_boot=0,
            seed=seed,
            return_corr=nan,
            mean_log_basis=nan,
            mean_annualized_basis=nan,
            warnings=tuple(warnings_list),
        )

    p_spot = spot_s.loc[common_dates].to_numpy(dtype=np.float64)
    p_fut_adj = fut_df.loc[common_dates, "Close"].to_numpy(dtype=np.float64)

    if np.any(~np.isfinite(p_fut_adj)):
        raise MissingRollOverlapError(
            "Continuous contract Close contains non-finite values on aligned dates"
        )
    if np.any(p_fut_adj <= 0.0):
        raise NonPositivePriceError(
            "Continuous contract Close contains non-positive values on aligned dates"
        )

    r_spot = prices_to_log_returns(p_spot)
    r_futures = prices_to_log_returns(p_fut_adj)

    min_s = default_min_scale(n)
    dfa_spot = dfa1(r_spot, min_scale=min_s)
    dfa_fut = dfa1(r_futures, min_scale=min_s)
    null_dfa = lookup_gaussian_null("dfa1", n)

    h_spot = float(dfa_spot.alpha - null_dfa.mu0 + 0.5)
    h_futures = float(dfa_fut.alpha - null_dfa.mu0 + 0.5)
    delta_h = float(dfa_fut.alpha - dfa_spot.alpha)

    boot = paired_block_bootstrap_delta(
        r_spot,
        r_futures,
        n_boot=n_boot,
        block_length=block_length,
        seed=seed,
    )

    std_s = float(np.std(r_spot))
    std_f = float(np.std(r_futures))
    if std_s > 0.0 and std_f > 0.0:
        return_corr = float(np.corrcoef(r_spot, r_futures)[0, 1])
    else:
        return_corr = float("nan")

    # Basis uses raw held futures price (RawClose) vs spot_raw (or spot_close).
    p_fut_raw = fut_df.loc[common_dates, "RawClose"].to_numpy(dtype=np.float64)
    if spot_raw is not None:
        raw_s = spot_raw.dropna().copy()
        raw_s.index = _normalize_date_index(raw_s.index)
        if raw_s.index.has_duplicates:
            raise ValueError("spot_raw contains duplicate dates")
        raw_s = raw_s.sort_index()
        aligned_raw = raw_s.reindex(common_dates)
        if bool(aligned_raw.isna().any()):
            warnings_list.append("spot_raw_partial_overlap")
        p_spot_basis = aligned_raw.to_numpy(dtype=np.float64)
    else:
        p_spot_basis = p_spot

    valid_basis = (
        np.isfinite(p_fut_raw)
        & np.isfinite(p_spot_basis)
        & (p_fut_raw > 0.0)
        & (p_spot_basis > 0.0)
    )
    if bool(np.any(valid_basis)):
        log_basis = np.full(n_prices, np.nan, dtype=np.float64)
        log_basis[valid_basis] = np.log(p_fut_raw[valid_basis] / p_spot_basis[valid_basis])
        mean_log_basis = float(np.mean(log_basis[valid_basis]))
        if "DaysToExpiry" in fut_df.columns:
            dte = fut_df.loc[common_dates, "DaysToExpiry"].to_numpy(dtype=np.float64)
            valid_ann = valid_basis & np.isfinite(dte) & (dte > 0.0)
            if bool(np.any(valid_ann)):
                mean_annualized_basis = float(
                    np.mean(log_basis[valid_ann] * (365.0 / dte[valid_ann]))
                )
            else:
                mean_annualized_basis = float("nan")
        else:
            mean_annualized_basis = float("nan")
    else:
        mean_log_basis = float("nan")
        mean_annualized_basis = float("nan")

    return SpotFuturesDivergence(
        underlying=futures.underlying,
        n=n,
        start=start,
        end=end,
        h_spot=h_spot,
        h_futures=h_futures,
        delta_h=delta_h,
        ci_low=boot.ci_low,
        ci_high=boot.ci_high,
        p_value=boot.p_value,
        block_length=boot.block_length,
        n_boot=boot.n_boot,
        seed=seed,
        return_corr=return_corr,
        mean_log_basis=mean_log_basis,
        mean_annualized_basis=mean_annualized_basis,
        warnings=tuple(warnings_list),
    )
