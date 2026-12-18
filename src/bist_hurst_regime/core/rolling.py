"""Vectorized rolling Hurst & stateless hysteresis replay."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from numpy.typing import NDArray

from .dfa import dfa1_batch
from .null import default_min_scale, lookup_gaussian_null
from .regime import HysteresisConfig, Regime, replay_hysteresis
from .rs import rs_anis_lloyd_batch

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]


@dataclass(frozen=True)
class RollingHurstResult:
    """Rolling Hurst series over return end-indices (0-based into the return array)."""

    end_indices: IntArray
    h_dfa: FloatArray
    h_dfa_corrected: FloatArray
    z_dfa: FloatArray
    ci_low: FloatArray
    ci_high: FloatArray
    h_rs_al: FloatArray
    z_rs_al: FloatArray
    regimes: list[Regime]


def compute_rolling_hurst(
    returns: NDArray[np.floating],
    *,
    window: int = 250,
    step: int = 1,
    tail_bars: int | None = None,
    hysteresis_cfg: HysteresisConfig | None = None,
) -> RollingHurstResult:
    """Compute vectorized rolling DFA-1, Anis-Lloyd R/S, z-scores, and replayed regimes.

    Parameters
    ----------
    returns:
        1-D log-return array of length ``T``.
    window:
        Rolling return window size ``N``.
    step:
        Stride between evaluated window end positions (default 1).
    tail_bars:
        If provided, only evaluate the last ``tail_bars`` window positions (much faster
        for stateless hysteresis replay where ``L = 60 + k_confirm`` suffices).
    """
    r = np.asarray(returns, dtype=np.float64)
    if r.ndim != 1:
        raise ValueError(f"Expected 1-D returns array, got shape {r.shape}")
    if step < 1:
        raise ValueError(f"step must be >= 1, got {step}")

    n_total = len(r)
    if n_total < window or window < 32:
        empty_i = np.array([], dtype=np.int64)
        empty_f = np.array([], dtype=np.float64)
        return RollingHurstResult(
            end_indices=empty_i,
            h_dfa=empty_f,
            h_dfa_corrected=empty_f,
            z_dfa=empty_f,
            ci_low=empty_f,
            ci_high=empty_f,
            h_rs_al=empty_f,
            z_rs_al=empty_f,
            regimes=[],
        )

    # All candidate end indices: window-1 .. n_total-1
    all_ends: IntArray = np.arange(window - 1, n_total, dtype=np.int64)
    if step > 1:
        # Anchor to include the very last bar
        offset = (len(all_ends) - 1) % step
        all_ends = all_ends[offset::step]
    if tail_bars is not None and tail_bars > 0 and len(all_ends) > tail_bars:
        all_ends = all_ends[-tail_bars:]

    # Build contiguous window matrix via sliding_window_view
    windows_all = sliding_window_view(r, window_shape=window)
    start_indices = all_ends - (window - 1)
    windows = np.ascontiguousarray(windows_all[start_indices], dtype=np.float64)

    # Mask windows containing any NaN/Inf
    finite_mask = np.all(np.isfinite(windows), axis=1)
    n_eval = len(all_ends)
    h_dfa = np.full(n_eval, np.nan, dtype=np.float64)
    h_rs = np.full(n_eval, np.nan, dtype=np.float64)

    min_s = default_min_scale(window)
    if np.any(finite_mask):
        valid_w = windows[finite_mask]
        h_dfa[finite_mask] = dfa1_batch(valid_w, min_scale=min_s)
        h_rs[finite_mask] = rs_anis_lloyd_batch(valid_w, min_scale=min_s)

    null_dfa = lookup_gaussian_null("dfa1", window)
    null_rs = lookup_gaussian_null("rs_al", window)

    h_dfa_corr = h_dfa - null_dfa.mu0 + 0.5
    z_dfa = (h_dfa - null_dfa.mu0) / null_dfa.sigma0
    ci_low = h_dfa_corr - 1.96 * null_dfa.sigma0
    ci_high = h_dfa_corr + 1.96 * null_dfa.sigma0
    z_rs = (h_rs - null_rs.mu0) / null_rs.sigma0

    regimes = replay_hysteresis(z_dfa, h_dfa_corr, z_rs, cfg=hysteresis_cfg)

    return RollingHurstResult(
        end_indices=all_ends,
        h_dfa=h_dfa,
        h_dfa_corrected=h_dfa_corr,
        z_dfa=z_dfa,
        ci_low=ci_low,
        ci_high=ci_high,
        h_rs_al=h_rs,
        z_rs_al=z_rs,
        regimes=regimes,
    )
