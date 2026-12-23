"""BIST trading session calendar and closed-bar filtering (Europe/Istanbul)."""

from __future__ import annotations

from datetime import date, datetime, time, timedelta
from typing import cast
from zoneinfo import ZoneInfo

import pandas as pd

BIST_TZ = ZoneInfo("Europe/Istanbul")
BIST_OPEN_TIME = time(10, 0)
BIST_CLOSE_CUTOFF = time(18, 15)  # Closing auction completes by 18:08-18:10 IST


def now_istanbul(now: datetime | None = None) -> datetime:
    """Return timezone-aware current time in Europe/Istanbul."""
    if now is None:
        return datetime.now(tz=BIST_TZ)
    if now.tzinfo is None:
        return now.replace(tzinfo=BIST_TZ)
    return now.astimezone(BIST_TZ)


def last_closed_session_date(now: datetime | None = None) -> date:
    """Return the latest weekday whose BIST session has closed (holidays are not modelled)."""
    ref = now_istanbul(now)
    day = ref.date() if ref.time() >= BIST_CLOSE_CUTOFF else ref.date() - timedelta(days=1)
    while day.weekday() >= 5:
        day -= timedelta(days=1)
    return day


def normalize_datetime_index(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure DatetimeIndex is sorted, deduplicated, and tz-naive in Istanbul local time."""
    if df.empty:
        return cast(pd.DataFrame, df.copy())
    out = cast(pd.DataFrame, df.copy())
    idx = pd.DatetimeIndex(out.index)
    if idx.tz is not None:
        idx = idx.tz_convert(BIST_TZ).tz_localize(None)
    out.index = idx
    out.index.name = "Date"
    out = cast(pd.DataFrame, out[~out.index.duplicated(keep="last")].sort_index())
    return out


def drop_unclosed_bars(
    df: pd.DataFrame,
    timeframe: str,
    *,
    now: datetime | None = None,
) -> pd.DataFrame:
    """Remove any trailing bar whose BIST trading period has not yet closed."""
    if df.empty:
        return cast(pd.DataFrame, df.copy())

    out = normalize_datetime_index(df)
    ref = now_istanbul(now)
    ref_naive = ref.replace(tzinfo=None)
    tf = timeframe.upper()

    if tf in ("D", "1D"):
        # Keep strictly prior dates; keep today only if >= 18:15 IST
        last_allowed_date = ref.date() if ref.time() >= BIST_CLOSE_CUTOFF else (ref.date() - timedelta(days=1))
        mask = out.index.date <= last_allowed_date  # type: ignore[attr-defined]
        return cast(pd.DataFrame, out.loc[mask].copy())

    if tf in ("W", "1W"):
        # W-FRI bar labelled on Friday is closed only after Friday 18:15 IST
        keep: list[bool] = []
        for ts in out.index:
            close_dt = datetime.combine(ts.date(), BIST_CLOSE_CUTOFF)
            keep.append(close_dt <= ref_naive)
        return cast(pd.DataFrame, out.loc[keep].copy())

    if tf in ("M", "1M", "ME"):
        # Month-end bar labelled on calendar month-end is closed after that day's 18:15 IST
        keep_m: list[bool] = []
        for ts in out.index:
            close_dt = datetime.combine(ts.date(), BIST_CLOSE_CUTOFF)
            keep_m.append(close_dt <= ref_naive)
        return cast(pd.DataFrame, out.loc[keep_m].copy())

    if tf in ("1H", "60M"):
        # Bar timestamp is bar open time; closed once ts + 1 hour <= ref_naive
        cutoff = ref_naive - timedelta(hours=1)
        return cast(pd.DataFrame, out.loc[out.index <= cutoff].copy())

    return out
