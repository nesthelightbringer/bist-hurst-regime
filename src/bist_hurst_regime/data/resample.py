"""Timeframe resampling (D -> W-FRI / ME) and experimental 1H intraday return extraction."""

from __future__ import annotations

from collections.abc import Hashable
from datetime import datetime
from typing import cast

import numpy as np
import pandas as pd

from .calendar import drop_unclosed_bars, normalize_datetime_index

_OHLCV_AGG: dict[str, str] = {
    "Open": "first",
    "High": "max",
    "Low": "min",
    "Close": "last",
    "Volume": "sum",
}


def resample_ohlcv(
    df: pd.DataFrame,
    target_tf: str,
    *,
    now: datetime | None = None,
) -> pd.DataFrame:
    """Resample closed daily OHLCV bars to ``D``, ``W`` (W-FRI), or ``M`` (ME).

    For ``1H``, passes through closed hourly bars without cross-session grouping.
    """
    tf = target_tf.upper()
    if df.empty:
        return cast(pd.DataFrame, df.copy())

    base = normalize_datetime_index(df)
    if tf == "1H":
        return drop_unclosed_bars(base, "1H", now=now)

    # Always filter out unclosed daily bars first before weekly/monthly aggregation
    daily_closed = drop_unclosed_bars(base, "D", now=now)
    if daily_closed.empty or tf == "D":
        return daily_closed

    agg: dict[Hashable, str] = {c: _OHLCV_AGG[c] for c in daily_closed.columns if c in _OHLCV_AGG}
    if "Close" not in agg:
        raise ValueError("DataFrame must contain a 'Close' column for resampling")

    if tf == "W":
        res = daily_closed.resample("W-FRI").agg(agg)
        res = res.dropna(subset=["Close"])
        return drop_unclosed_bars(res, "W", now=now)

    if tf == "M":
        res = daily_closed.resample("ME").agg(agg)
        res = res.dropna(subset=["Close"])
        return drop_unclosed_bars(res, "M", now=now)

    raise ValueError(f"Unsupported timeframe '{target_tf}'. Supported: D, W, M, 1H")


def extract_intraday_1h_returns(df_1h: pd.DataFrame) -> tuple[np.ndarray, pd.DatetimeIndex]:
    """Extract experimental 1H log-returns with overnight gaps excluded and hourly vol standardized.

    Only retains consecutive bars belonging to the exact same BIST trading date,
    then divides each return by the sample standard deviation of its hour-of-day
    bucket to remove the intraday U-shaped volatility periodicity.
    """
    if df_1h.empty or "Close" not in df_1h.columns or len(df_1h) < 3:
        return (np.array([], dtype=np.float64), pd.DatetimeIndex([]))

    clean = normalize_datetime_index(df_1h).dropna(subset=["Close"])
    closes = clean["Close"].to_numpy(dtype=np.float64)
    idx = pd.DatetimeIndex(clean.index)

    # Keep only intra-session transitions where date(t) == date(t-1)
    same_day = idx[1:].date == idx[:-1].date
    valid_price = (closes[1:] > 0.0) & (closes[:-1] > 0.0)
    mask = same_day & valid_price
    if not np.any(mask):
        return (np.array([], dtype=np.float64), pd.DatetimeIndex([]))

    raw_ret = np.log(closes[1:][mask] / closes[:-1][mask])
    ret_idx = idx[1:][mask]
    hours = ret_idx.hour.to_numpy()

    # Standardize each hour-of-day bucket by its sample std (if >= 10 observations)
    std_ret = raw_ret.copy()
    overall_std = float(np.std(raw_ret, ddof=1)) if len(raw_ret) > 1 else 1.0
    for hr in np.unique(hours):
        h_mask = hours == hr
        if int(np.sum(h_mask)) >= 10:
            sd = float(np.std(raw_ret[h_mask], ddof=1))
            if sd > 1e-12:
                std_ret[h_mask] = raw_ret[h_mask] * (overall_std / sd)

    return (np.asarray(std_ret, dtype=np.float64), ret_idx)
