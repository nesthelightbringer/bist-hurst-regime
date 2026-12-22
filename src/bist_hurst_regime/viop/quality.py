"""Data-quality gate for VİOP futures chains and their continuous series.

Five flags (all LOW except ``liquidity_unknown`` which is WARN):

``expired_contract``
    Any contract has bars after its expiry, or ``as_of`` lies past the last held contract's
    expiry.
``missing_roll_overlap``
    Any ``missing_overlap`` roll event.
``illiquid_front_month``
    Over **held segments only** (thin back months never count), the share of bars whose volume
    or open interest is below the minimum exceeds ``illiquid_threshold``.
``unadjusted_roll_jump``
    On the first bar after a roll, the continuous return differs from the incoming contract's
    own return by more than ``jump_tol`` (exact return identity; for ``difference`` adjustment
    price changes are divided by the raw incoming price). A size threshold cannot work: a 40%
    annualized carry roll jump is only about 3%.
``liquidity_unknown``
    Volume and open interest are both missing on the held segments.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd

from bist_hurst_regime.data.quality import QualityLevel
from bist_hurst_regime.viop.continuous import ContinuousContract
from bist_hurst_regime.viop.contracts import FuturesContractBars

__all__ = ["ViopQualityReport", "assess_viop_quality"]


@dataclass(frozen=True)
class ViopQualityReport:
    """Outcome of the VİOP DQ gate."""

    level: QualityLevel
    flags: tuple[str, ...]
    expired_contracts: tuple[str, ...]
    missing_overlap_dates: tuple[str, ...]
    roll_jump_dates: tuple[str, ...]
    max_roll_jump: float
    illiquid_ratio: float

    @property
    def ok(self) -> bool:
        return self.level != QualityLevel.LOW


def _roll_jumps(cc: ContinuousContract) -> list[tuple[str, float]]:
    """``(first bar date after roll, |continuous return - incoming own return|)`` per roll."""
    df = cc.df
    out: list[tuple[str, float]] = []
    if df.empty:
        return out
    close = df["Close"].to_numpy(dtype=np.float64)
    raw = df["RawClose"].to_numpy(dtype=np.float64)
    contracts = df["Contract"].to_numpy()
    index = df.index
    for ev in cc.rolls:
        if ev.reason == "missing_overlap":
            continue
        roll_ts = pd.Timestamp(ev.roll_date)
        pos = int(index.searchsorted(roll_ts, side="right"))  # first bar after the roll
        if pos >= len(df) or pos == 0 or contracts[pos] != ev.to_contract:
            continue
        if cc.adjustment == "difference":
            cont = (close[pos] - close[pos - 1]) / ev.to_price
            own = (raw[pos] - ev.to_price) / ev.to_price
        else:
            with np.errstate(invalid="ignore", divide="ignore"):
                cont = float(np.log(close[pos] / close[pos - 1]))
                own = float(np.log(raw[pos] / ev.to_price))
        gap = abs(cont - own)
        if np.isnan(gap):
            continue
        out.append((pd.Timestamp(index[pos]).date().isoformat(), float(gap)))
    return out


def assess_viop_quality(
    chain: Sequence[FuturesContractBars],
    cc: ContinuousContract,
    *,
    as_of: date | None = None,
    illiquid_threshold: float = 0.20,
    min_volume: float = 1.0,
    min_open_interest: float = 1.0,
    jump_tol: float = 1e-6,
) -> ViopQualityReport:
    """Run the VİOP DQ gate on a contract chain and its continuous series."""
    flags: list[str] = []

    # expired_contract ---------------------------------------------------------------
    expired: list[str] = []
    for bars in chain:
        expiry_ts = pd.Timestamp(bars.spec.expiry)
        idx = pd.DatetimeIndex(bars.df.index).normalize()
        if bool((idx > expiry_ts).any()):
            expired.append(bars.spec.contract_code)
    if as_of is not None and not cc.df.empty:
        last_expiry = pd.Timestamp(cc.df["Expiry"].iloc[-1]).date()
        if as_of > last_expiry:
            code = str(cc.df["Contract"].iloc[-1])
            if code not in expired:
                expired.append(code)
    if expired:
        flags.append("expired_contract")

    # missing_roll_overlap -----------------------------------------------------------
    missing = tuple(e.roll_date.isoformat() for e in cc.rolls if e.reason == "missing_overlap")
    if missing:
        flags.append("missing_roll_overlap")

    # illiquid_front_month / liquidity_unknown (held segments only) --------------------
    ratio = 0.0
    unknown = True
    if not cc.df.empty:
        vol = cc.df["Volume"].to_numpy(dtype=np.float64)
        oi = cc.df["OpenInterest"].to_numpy(dtype=np.float64)
        unknown = not (bool(np.isfinite(vol).any()) or bool(np.isfinite(oi).any()))
        if not unknown:
            with np.errstate(invalid="ignore"):
                illiquid = (vol < min_volume) | (oi < min_open_interest)  # NaN -> False
            ratio = float(np.mean(illiquid))
    if ratio > illiquid_threshold:
        flags.append("illiquid_front_month")

    # unadjusted_roll_jump -----------------------------------------------------------
    jumps = _roll_jumps(cc)
    max_jump = max((g for _, g in jumps), default=0.0)
    flagged = [d for d, g in jumps if g > jump_tol]
    if flagged:
        flags.append("unadjusted_roll_jump")

    if unknown:
        flags.append("liquidity_unknown")

    low_flags = {
        "expired_contract",
        "missing_roll_overlap",
        "illiquid_front_month",
        "unadjusted_roll_jump",
    }
    if any(f in low_flags for f in flags):
        level = QualityLevel.LOW
    elif flags:
        level = QualityLevel.WARN
    else:
        level = QualityLevel.GOOD
    return ViopQualityReport(
        level=level,
        flags=tuple(flags),
        expired_contracts=tuple(expired),
        missing_overlap_dates=missing,
        roll_jump_dates=tuple(flagged),
        max_roll_jump=max_jump,
        illiquid_ratio=ratio,
    )
