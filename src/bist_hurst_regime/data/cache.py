"""Incremental on-disk OHLCV cache with corporate-action splice protection."""

from __future__ import annotations

import os
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from platformdirs import user_cache_dir

from .calendar import normalize_datetime_index, now_istanbul
from .provider import Bars, DataProvider, normalize_bist_symbol


class DiskBarCache:
    """Per-symbol CSV disk cache stored under platformdirs cache directory."""

    def __init__(self, cache_dir: str | Path | None = None) -> None:
        if cache_dir is None:
            self.cache_dir = Path(user_cache_dir("bist-hurst-regime")) / "bars"
        else:
            self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._io_lock = threading.Lock()

    def _path_for(self, symbol: str, interval: str) -> Path:
        safe_sym = normalize_bist_symbol(symbol).replace("/", "_")
        safe_iv = interval.lower()
        return self.cache_dir / f"{safe_sym}_{safe_iv}.csv"

    def load(self, symbol: str, interval: str) -> Bars | None:
        path = self._path_for(symbol, interval)
        if not path.exists():
            return None
        try:
            df = pd.read_csv(path, parse_dates=["Date"], index_col="Date")
            df = normalize_datetime_index(df)
            if df.empty or "Close" not in df.columns:
                return None
            return Bars(symbol=normalize_bist_symbol(symbol), interval=interval, df=df)
        except Exception:
            return None

    def save(self, bars: Bars) -> None:
        if bars.df.empty:
            return
        path = self._path_for(bars.symbol, bars.interval)
        tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        df = normalize_datetime_index(bars.df)
        with self._io_lock:
            df.to_csv(tmp, index=True, date_format="%Y-%m-%d %H:%M:%S")
            for attempt in range(5):
                try:
                    os.replace(tmp, path)
                    return
                except PermissionError:
                    if attempt == 4:
                        raise
                    time.sleep(0.02 * (attempt + 1))


class CachedDataProvider:
    """Wraps a ``DataProvider`` with incremental disk caching and splice detection."""

    def __init__(
        self,
        upstream: DataProvider,
        *,
        cache: DiskBarCache | None = None,
        overlap_days: int = 5,
        splice_tolerance: float = 0.005,
    ) -> None:
        self.upstream = upstream
        self.cache = cache or DiskBarCache()
        self.overlap_days = overlap_days
        self.splice_tolerance = splice_tolerance

    def fetch_batch(
        self,
        symbols: list[str],
        *,
        interval: str = "1d",
        start: str | None = None,
        end: str | None = None,
        now: datetime | None = None,
    ) -> dict[str, Bars]:
        norm_syms = [normalize_bist_symbol(s) for s in symbols]
        ref_date = now_istanbul(now).date()
        results: dict[str, Bars] = {}

        need_full: list[str] = []
        need_incr: dict[str, tuple[Bars, str]] = {}

        for sym in norm_syms:
            cached = self.cache.load(sym, interval)
            if cached is None or cached.df.empty:
                need_full.append(sym)
                continue

            first_cached = cached.df.index[0].date()
            last_cached = cached.df.index[-1].date()

            if start is not None:
                req_start = pd.Timestamp(start).date()
                if first_cached > req_start + timedelta(days=10):
                    need_full.append(sym)
                    continue

            # If cache already reaches yesterday/today (for daily), still fetch incremental unless today closed
            if interval.lower() == "1d" and last_cached >= ref_date:
                results[sym] = cached
                continue

            incr_start = (last_cached - timedelta(days=self.overlap_days)).isoformat()
            need_incr[sym] = (cached, incr_start)

        # 1. Incremental refresh grouped by earliest incremental start
        if need_incr:
            earliest = min(s for _, s in need_incr.values())
            fetched_incr = self.upstream.fetch_batch(
                list(need_incr.keys()),
                interval=interval,
                start=earliest,
                end=end,
            )
            for sym, (cached, _) in need_incr.items():
                fresh = fetched_incr.get(sym)
                if fresh is None or fresh.df.empty:
                    results[sym] = cached
                    continue
                if self._has_adjustment_mismatch(cached.df, fresh.df):
                    need_full.append(sym)
                else:
                    merged_df = pd.concat([cached.df, fresh.df])
                    merged_df = normalize_datetime_index(merged_df)
                    merged = Bars(symbol=sym, interval=interval, df=merged_df)
                    self.cache.save(merged)
                    results[sym] = merged

        # 2. Full fetch for cache misses or corporate-action adjustment mismatches
        if need_full:
            fetched_full = self.upstream.fetch_batch(
                need_full,
                interval=interval,
                start=start,
                end=end,
            )
            for sym, bars in fetched_full.items():
                if not bars.df.empty:
                    self.cache.save(bars)
                    results[sym] = bars

        return results

    def _has_adjustment_mismatch(self, old_df: pd.DataFrame, new_df: pd.DataFrame) -> bool:
        """Detect retroactive adjusted-close changes (splits/dividends) on overlapping dates."""
        common = old_df.index.intersection(new_df.index)
        if len(common) == 0:
            return False
        old_c = old_df.loc[common, "Close"].to_numpy(dtype=np.float64)
        new_c = new_df.loc[common, "Close"].to_numpy(dtype=np.float64)
        valid = np.isfinite(old_c) & np.isfinite(new_c) & (old_c > 0.0)
        if not np.any(valid):
            return False
        rel_diff = np.max(np.abs(new_c[valid] - old_c[valid]) / old_c[valid])
        return bool(rel_diff > self.splice_tolerance)
