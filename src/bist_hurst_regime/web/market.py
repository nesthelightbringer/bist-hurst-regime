"""Cache-only XU100 benchmark snapshot for the dashboard top bar (never hits network)."""

from __future__ import annotations

import math

import numpy as np

from ..data.cache import DiskBarCache
from ..universe.loader import BENCHMARK_SYMBOL


def read_cached_market_snapshot(cache: DiskBarCache | None = None) -> dict[str, object] | None:
    """Return latest cached XU100 close and daily percentage change, or None if uncached."""
    bar_cache = cache or DiskBarCache()
    bars = bar_cache.load(BENCHMARK_SYMBOL, "1d")
    if bars is None or bars.df.empty or "Close" not in bars.df.columns:
        return None

    clean = bars.df.dropna(subset=["Close"])
    if len(clean) == 0:
        return None

    last_close = float(clean["Close"].iloc[-1])
    if not math.isfinite(last_close):
        return None
    bar_date = clean.index[-1].strftime("%Y-%m-%d")

    chg_pct: float | None = None
    if len(clean) >= 2:
        prev_close = float(clean["Close"].iloc[-2])
        if math.isfinite(prev_close) and prev_close > 0.0:
            val = (last_close / prev_close - 1.0) * 100.0
            if np.isfinite(val):
                chg_pct = round(val, 2)

    return {
        "symbol": BENCHMARK_SYMBOL,
        "xu100_close": round(last_close, 2),
        "chg_pct": chg_pct,
        "bar_date": bar_date,
    }
