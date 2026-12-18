"""Data quality (DQ) gate for BIST OHLCV series."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date
from enum import Enum

import numpy as np
import pandas as pd

# BIST reduced the daily spot price limit from +-20% to +-10% on 2020-03-13
BIST_LIMIT_CHANGE_DATE = date(2020, 3, 13)
# Use |ln(1 - limit)| + 0.025 buffer so legitimate limit-down days are never falsely flagged
DAILY_JUMP_THRESHOLD_POST_2020 = abs(math.log(0.90)) + 0.025  # ~0.1304
DAILY_JUMP_THRESHOLD_PRE_2020 = abs(math.log(0.80)) + 0.025   # ~0.2481


class QualityLevel(str, Enum):
    """Overall DQ grade."""

    GOOD = "good"
    WARN = "warn"
    LOW = "low"


@dataclass(frozen=True)
class DataQualityReport:
    """Data quality diagnostics for a price series."""

    level: QualityLevel
    n_bars: int
    n_returns: int
    zero_return_ratio: float
    gap_ratio: float
    max_abs_log_return: float
    suspected_corporate_action_dates: tuple[str, ...]
    flags: tuple[str, ...]

    @property
    def ok(self) -> bool:
        return self.level != QualityLevel.LOW


def assess_data_quality(
    df: pd.DataFrame,
    *,
    timeframe: str = "D",
    window_bars: int | None = None,
    stale_threshold: float = 0.20,
    gap_threshold: float = 0.05,
) -> DataQualityReport:
    """Run BIST-specific data quality checks on the active tail of an OHLCV DataFrame."""
    tf = timeframe.upper()
    if df.empty or "Close" not in df.columns:
        return DataQualityReport(
            level=QualityLevel.LOW,
            n_bars=0,
            n_returns=0,
            zero_return_ratio=1.0,
            gap_ratio=1.0,
            max_abs_log_return=float("nan"),
            suspected_corporate_action_dates=(),
            flags=("empty_series",),
        )

    work = df.dropna(subset=["Close"])
    if window_bars is not None and len(work) > window_bars:
        work = work.iloc[-window_bars:]

    closes = work["Close"].to_numpy(dtype=np.float64)
    n_bars = len(closes)
    if n_bars < 2 or np.any(~np.isfinite(closes)) or np.any(closes <= 0.0):
        return DataQualityReport(
            level=QualityLevel.LOW,
            n_bars=n_bars,
            n_returns=max(0, n_bars - 1),
            zero_return_ratio=1.0,
            gap_ratio=1.0,
            max_abs_log_return=float("nan"),
            suspected_corporate_action_dates=(),
            flags=("invalid_prices",),
        )

    returns = np.diff(np.log(closes))
    n_ret = len(returns)
    flags: list[str] = []

    zero_ratio = float(np.mean(np.abs(returns) < 1e-12))
    if zero_ratio > stale_threshold:
        flags.append("stale")

    max_abs_ret = float(np.max(np.abs(returns)))
    ca_dates: list[str] = []

    idx = pd.DatetimeIndex(work.index)
    if tf == "D":
        for i in range(n_ret):
            bar_date = idx[i + 1].date()
            thresh = (
                DAILY_JUMP_THRESHOLD_POST_2020
                if bar_date >= BIST_LIMIT_CHANGE_DATE
                else DAILY_JUMP_THRESHOLD_PRE_2020
            )
            if abs(float(returns[i])) > thresh:
                ca_dates.append(bar_date.isoformat())
        if ca_dates:
            flags.append("suspected_unadjusted_corporate_action")
    elif tf == "W":
        # 5 consecutive 10% limit days max ~0.52; flag extreme unadjusted drops > 0.60
        for i in range(n_ret):
            if abs(float(returns[i])) > 0.60:
                ca_dates.append(idx[i + 1].date().isoformat())
        if ca_dates:
            flags.append("suspected_unadjusted_corporate_action")

    # Gap ratio vs expected BIST calendar (allowing ~5% Turkish public holidays)
    gap_ratio = 0.0
    if tf == "D" and n_bars >= 10:
        b_days = len(pd.bdate_range(idx[0].normalize(), idx[-1].normalize()))
        expected_bist_days = max(1.0, b_days * 0.95)
        gap_ratio = max(0.0, 1.0 - (n_bars / expected_bist_days))
        if gap_ratio > gap_threshold:
            flags.append("gaps")
    elif tf == "W" and n_bars >= 10:
        expected_weeks = max(1.0, ((idx[-1] - idx[0]).days / 7.0) + 1.0)
        gap_ratio = max(0.0, 1.0 - (n_bars / expected_weeks))
        if gap_ratio > gap_threshold:
            flags.append("gaps")

    if "stale" in flags or "suspected_unadjusted_corporate_action" in flags:
        level = QualityLevel.LOW
    elif "gaps" in flags:
        level = QualityLevel.WARN
    else:
        level = QualityLevel.GOOD

    return DataQualityReport(
        level=level,
        n_bars=n_bars,
        n_returns=n_ret,
        zero_return_ratio=zero_ratio,
        gap_ratio=gap_ratio,
        max_abs_log_return=max_abs_ret,
        suspected_corporate_action_dates=tuple(ca_dates),
        flags=tuple(flags),
    )
