"""Regime classification, stateless Schmitt-trigger hysteresis, direction, and BH-FDR."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum

import numpy as np
from numpy.typing import NDArray


class Regime(str, Enum):
    """Memory regime labels (no trend-strength or breakout-destiny overclaims)."""

    PERSISTENT = "PERSISTENT"
    ANTI_PERSISTENT = "ANTI_PERSISTENT"
    NO_MEMORY = "NO_MEMORY"
    INSUFFICIENT = "INSUFFICIENT"


class Confidence(str, Enum):
    """Qualitative confidence tier combining z-score, wild p-value, agreement, and DQ."""

    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"


@dataclass(frozen=True)
class HysteresisConfig:
    """Parameters for raw regime decision and Schmitt-trigger dwell confirmation."""

    z_enter: float = 2.0
    z_exit: float = 1.0
    effect_floor: float = 0.05
    z_rs_confirm: float = 1.0
    k_confirm: int = 3


@dataclass(frozen=True)
class DirectionSummary:
    """Separate directional drift summary (nominal and XU100-relative)."""

    nominal_mean: float
    nominal_t: float
    nominal_sign: str  # "UP" | "DOWN" | "FLAT"
    relative_mean: float | None = None
    relative_t: float | None = None
    relative_sign: str | None = None


def raw_regime_signal(
    z_dfa: float,
    h_dfa_corrected: float,
    z_rs_al: float,
    *,
    cfg: HysteresisConfig | None = None,
) -> int | None:
    """Compute single-bar raw memory signal in ``{+1, -1, 0}`` or ``None`` if NaN."""
    c = cfg or HysteresisConfig()
    if not (math.isfinite(z_dfa) and math.isfinite(h_dfa_corrected) and math.isfinite(z_rs_al)):
        return None

    if (
        z_dfa >= c.z_enter
        and (h_dfa_corrected - 0.5) >= c.effect_floor
        and z_rs_al >= c.z_rs_confirm
    ):
        return 1
    if (
        z_dfa <= -c.z_enter
        and (0.5 - h_dfa_corrected) >= c.effect_floor
        and z_rs_al <= -c.z_rs_confirm
    ):
        return -1
    return 0


def replay_hysteresis(
    z_dfa_series: NDArray[np.floating] | list[float],
    h_corr_series: NDArray[np.floating] | list[float],
    z_rs_series: NDArray[np.floating] | list[float],
    *,
    cfg: HysteresisConfig | None = None,
) -> list[Regime]:
    """Deterministically replay Schmitt-trigger + k_confirm hysteresis over a rolling window series.

    State rules:
    - Entry into ``+1`` (``PERSISTENT``) requires ``k_confirm`` consecutive bars with raw signal ``+1``
      (symmetric for ``-1`` / ``ANTI_PERSISTENT``).
    - Stay in ``+1`` as long as ``z_dfa >= z_exit`` (symmetric ``z_dfa <= -z_exit`` for ``-1``).
    - Drop to ``NO_MEMORY`` immediately once the stay threshold is breached (unless an opposite
      ``k_confirm`` streak completes directly).
    - Any NaN bar outputs ``INSUFFICIENT`` and resets state & streaks.
    """
    c = cfg or HysteresisConfig()
    z_dfa = np.asarray(z_dfa_series, dtype=np.float64)
    h_corr = np.asarray(h_corr_series, dtype=np.float64)
    z_rs = np.asarray(z_rs_series, dtype=np.float64)
    if not (len(z_dfa) == len(h_corr) == len(z_rs)):
        raise ValueError("Input series for replay_hysteresis must have equal length")

    state = 0  # -1, 0, +1
    pos_streak = 0
    neg_streak = 0
    out: list[Regime] = []

    for i in range(len(z_dfa)):
        raw = raw_regime_signal(float(z_dfa[i]), float(h_corr[i]), float(z_rs[i]), cfg=c)
        if raw is None:
            state = 0
            pos_streak = 0
            neg_streak = 0
            out.append(Regime.INSUFFICIENT)
            continue

        if raw == 1:
            pos_streak += 1
            neg_streak = 0
        elif raw == -1:
            neg_streak += 1
            pos_streak = 0
        else:
            pos_streak = 0
            neg_streak = 0

        if state == 1:
            if neg_streak >= c.k_confirm:
                state = -1
            elif float(z_dfa[i]) < c.z_exit:
                state = 0
        elif state == -1:
            if pos_streak >= c.k_confirm:
                state = 1
            elif float(z_dfa[i]) > -c.z_exit:
                state = 0
        else:
            if pos_streak >= c.k_confirm:
                state = 1
            elif neg_streak >= c.k_confirm:
                state = -1

        if state == 1:
            out.append(Regime.PERSISTENT)
        elif state == -1:
            out.append(Regime.ANTI_PERSISTENT)
        else:
            out.append(Regime.NO_MEMORY)

    return out


def classify_confidence(
    *,
    regime: Regime,
    z_dfa: float,
    p_wild: float | None,
    estimators_agree: bool,
    dq_ok: bool,
) -> tuple[Confidence, tuple[str, ...]]:
    """Assign confidence tier and explanatory notes."""
    notes: list[str] = []
    if regime in (Regime.NO_MEMORY, Regime.INSUFFICIENT) or not dq_ok or not math.isfinite(z_dfa):
        if not dq_ok:
            notes.append("dq_degraded")
        return (Confidence.LOW, tuple(notes))

    if p_wild is not None and math.isfinite(p_wild) and p_wild >= 0.05:
        notes.append("volatility_clustering_may_explain")

    p_wild_strong = p_wild is not None and math.isfinite(p_wild) and p_wild < 0.01
    if abs(z_dfa) >= 3.0 and p_wild_strong and estimators_agree and dq_ok:
        return (Confidence.HIGH, tuple(notes))
    if p_wild is None or (math.isfinite(p_wild) and p_wild < 0.05):
        return (Confidence.MEDIUM, tuple(notes))
    return (Confidence.LOW, tuple(notes))


def summarize_direction(
    returns: NDArray[np.floating],
    benchmark_returns: NDArray[np.floating] | None = None,
) -> DirectionSummary:
    """Compute mean return and t-stat (nominal and optional XU100-relative)."""
    r = np.asarray(returns, dtype=np.float64)
    n = len(r)
    if n < 2 or not np.all(np.isfinite(r)):
        return DirectionSummary(float("nan"), float("nan"), "FLAT")

    nom_mean = float(np.mean(r))
    nom_sd = float(np.std(r, ddof=1))
    nom_t = nom_mean / (nom_sd / math.sqrt(n)) if nom_sd > 1e-12 else 0.0
    nom_sign = "UP" if nom_t > 0.5 else ("DOWN" if nom_t < -0.5 else "FLAT")

    rel_mean: float | None = None
    rel_t: float | None = None
    rel_sign: str | None = None
    if benchmark_returns is not None:
        b = np.asarray(benchmark_returns, dtype=np.float64)
        if len(b) == n and np.all(np.isfinite(b)):
            ex = r - b
            rel_mean = float(np.mean(ex))
            rel_sd = float(np.std(ex, ddof=1))
            rel_t = rel_mean / (rel_sd / math.sqrt(n)) if rel_sd > 1e-12 else 0.0
            rel_sign = "UP" if rel_t > 0.5 else ("DOWN" if rel_t < -0.5 else "FLAT")

    return DirectionSummary(
        nominal_mean=nom_mean,
        nominal_t=nom_t,
        nominal_sign=nom_sign,
        relative_mean=rel_mean,
        relative_t=rel_t,
        relative_sign=rel_sign,
    )


def benjamini_hochberg(
    p_values: Sequence[float | None] | NDArray[np.floating],
    *,
    q: float = 0.10,
) -> tuple[list[bool], list[float]]:
    """Benjamini-Hochberg FDR procedure handling None/NaN entries cleanly.

    Returns ``(significant_flags, bh_adjusted_q_values)`` aligned with ``p_values``.
    """
    n_total = len(p_values)
    sig = [False] * n_total
    adj = [float("nan")] * n_total

    valid_idx: list[int] = []
    valid_p: list[float] = []
    for i, val in enumerate(p_values):
        if val is not None and math.isfinite(float(val)):
            valid_idx.append(i)
            valid_p.append(min(max(float(val), 0.0), 1.0))

    m = len(valid_p)
    if m == 0:
        return (sig, adj)

    order = np.argsort(valid_p, kind="mergesort")
    sorted_p = np.array([valid_p[int(k)] for k in order], dtype=np.float64)
    ranks = np.arange(1, m + 1, dtype=np.float64)

    # Step-up BH q-values: monotone from right to left
    raw_q = sorted_p * (m / ranks)
    mono_q = np.minimum.accumulate(raw_q[::-1])[::-1]
    mono_q = np.clip(mono_q, 0.0, 1.0)

    # Significant if largest k with p_(k) <= (k/m) * q
    below = np.where(sorted_p <= (ranks / m) * q)[0]
    k_max = int(below[-1]) if len(below) > 0 else -1

    for pos, ord_idx in enumerate(order):
        orig_i = valid_idx[int(ord_idx)]
        adj[orig_i] = float(mono_q[pos])
        sig[orig_i] = pos <= k_max

    return (sig, adj)
