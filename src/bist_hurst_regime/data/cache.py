"""Incremental on-disk OHLCV cache with coverage metadata and splice protection."""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from platformdirs import user_cache_dir

from .calendar import (
    BIST_CLOSE_CUTOFF,
    BIST_TZ,
    last_closed_session_date,
    normalize_datetime_index,
    now_istanbul,
)
from .fetch_control import checkpoint
from .provider import Bars, DataProvider, ProviderUnavailableError, normalize_bist_symbol

logger = logging.getLogger("bist_hurst_regime.data.cache")


@dataclass(frozen=True)
class CacheMeta:
    """Sidecar metadata recording requested history coverage and last fetch timestamp."""

    covered_from: date | None = None
    fetched_at: datetime | None = None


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

    def _meta_path_for(self, symbol: str, interval: str) -> Path:
        safe_sym = normalize_bist_symbol(symbol).replace("/", "_")
        safe_iv = interval.lower()
        return self.cache_dir / f"{safe_sym}_{safe_iv}.meta.json"

    @staticmethod
    def _replace_file(tmp: Path, dst: Path) -> None:
        for attempt in range(5):
            try:
                os.replace(tmp, dst)
                return
            except PermissionError:
                if attempt == 4:
                    raise
                time.sleep(0.02 * (attempt + 1))

    @staticmethod
    def _unlink_file(path: Path) -> None:
        for attempt in range(5):
            try:
                path.unlink()
                return
            except FileNotFoundError:
                return
            except PermissionError:
                if attempt == 4:
                    raise
                time.sleep(0.02 * (attempt + 1))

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

    def load_meta(self, symbol: str, interval: str) -> CacheMeta:
        """Load sidecar metadata for ``(symbol, interval)``; missing or corrupt returns empty ``CacheMeta()``."""
        meta_path = self._meta_path_for(symbol, interval)
        if not meta_path.exists():
            return CacheMeta()
        try:
            raw = json.loads(meta_path.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                return CacheMeta()

            covered_raw = raw.get("covered_from")
            covered_from: date | None = None
            if covered_raw is not None:
                if not isinstance(covered_raw, str):
                    return CacheMeta()
                covered_from = date.fromisoformat(covered_raw)

            fetched_raw = raw.get("fetched_at")
            fetched_at: datetime | None = None
            if fetched_raw is not None:
                if not isinstance(fetched_raw, str):
                    return CacheMeta()
                fetched_at = now_istanbul(datetime.fromisoformat(fetched_raw))

            return CacheMeta(covered_from=covered_from, fetched_at=fetched_at)
        except Exception:
            return CacheMeta()

    def save(self, bars: Bars, *, meta: CacheMeta | None = None) -> None:
        """Crash-safe save: delete old metadata -> replace CSV -> write new metadata."""
        if bars.df.empty:
            return
        path = self._path_for(bars.symbol, bars.interval)
        meta_path = self._meta_path_for(bars.symbol, bars.interval)
        suffix = f"{os.getpid()}.{threading.get_ident()}.tmp"
        tmp_csv = path.with_name(f"{path.name}.{suffix}")
        tmp_meta = meta_path.with_name(f"{meta_path.name}.{suffix}")
        df = normalize_datetime_index(bars.df)
        with self._io_lock:
            self._unlink_file(meta_path)
            df.to_csv(tmp_csv, index=True, date_format="%Y-%m-%d %H:%M:%S")
            self._replace_file(tmp_csv, path)
            if meta is not None:
                payload: dict[str, str | None] = {
                    "covered_from": (
                        meta.covered_from.isoformat() if meta.covered_from is not None else None
                    ),
                    "fetched_at": (
                        now_istanbul(meta.fetched_at).isoformat()
                        if meta.fetched_at is not None
                        else None
                    ),
                }
                tmp_meta.write_text(json.dumps(payload, indent=2), encoding="utf-8")
                self._replace_file(tmp_meta, meta_path)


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
        self.last_warnings: tuple[str, ...] = ()
        # Symbols served from cache although they may miss the last closed session
        self.last_outdated: frozenset[str] = frozenset()

    def fetch_batch(
        self,
        symbols: list[str],
        *,
        interval: str = "1d",
        start: str | None = None,
        end: str | None = None,
        now: datetime | None = None,
    ) -> dict[str, Bars]:
        self.last_warnings = ()
        self.last_outdated = frozenset()
        norm_syms = list(dict.fromkeys(normalize_bist_symbol(s) for s in symbols))
        if not norm_syms:
            return {}

        ref_now = now_istanbul(now)
        ref_date = ref_now.date()
        is_daily = interval.lower() == "1d"
        req_start: date | None = pd.Timestamp(start).date() if start is not None else None
        close_today = datetime.combine(ref_date, BIST_CLOSE_CUTOFF, tzinfo=BIST_TZ)

        results: dict[str, Bars] = {}
        cached_by_sym: dict[str, Bars] = {}
        meta_by_sym: dict[str, CacheMeta] = {}
        need_full: dict[str, str | None] = {}
        need_incr: dict[str, tuple[Bars, str]] = {}

        for sym in norm_syms:
            cached = self.cache.load(sym, interval)
            meta = self.cache.load_meta(sym, interval)
            if cached is None or cached.df.empty:
                need_full[sym] = start
                continue

            cached_by_sym[sym] = cached
            meta_by_sym[sym] = meta

            first_cached = cached.df.index[0].date()
            last_cached = cached.df.index[-1].date()

            # 1. Coverage check: sufficient if bars reach req_start+10d or covered_from <= req_start
            if req_start is not None:
                covered_by_bars = first_cached <= req_start + timedelta(days=10)
                covered_by_meta = meta.covered_from is not None and meta.covered_from <= req_start
                if not (covered_by_bars or covered_by_meta):
                    need_full[sym] = start
                    continue

            # 2. Daily short-circuit (#5): before 18:15 serve cache; at/after 18:15 require fetched_at >= 18:15
            if is_daily and last_cached >= ref_date:
                if ref_now < close_today:
                    results[sym] = cached
                    continue
                if meta.fetched_at is not None and now_istanbul(meta.fetched_at) >= close_today:
                    results[sym] = cached
                    continue

            incr_start = (last_cached - timedelta(days=self.overlap_days)).isoformat()
            need_incr[sym] = (cached, incr_start)

        outage_exc: ProviderUnavailableError | None = None
        stale_syms: list[str] = []

        # 3. Incremental refresh grouped by earliest incremental start
        if need_incr:
            earliest = min(s for _, s in need_incr.values())
            checkpoint()
            try:
                fetched_incr = self.upstream.fetch_batch(
                    list(need_incr.keys()),
                    interval=interval,
                    start=earliest,
                    end=end,
                )
            except ProviderUnavailableError as exc:
                outage_exc = exc
                for sym, (cached, _) in need_incr.items():
                    results[sym] = cached
                    stale_syms.append(sym)
            else:
                for sym, (cached, _) in need_incr.items():
                    fresh = fetched_incr.get(sym)
                    if fresh is None or fresh.df.empty:
                        results[sym] = cached
                        stale_syms.append(sym)
                        continue
                    if self._has_adjustment_mismatch(cached.df, fresh.df):
                        need_full[sym] = self._splice_full_start(
                            is_daily=is_daily,
                            start=start,
                            req_start=req_start,
                            cached=cached,
                            meta=meta_by_sym.get(sym, CacheMeta()),
                        )
                    else:
                        merged_df = pd.concat([cached.df, fresh.df])
                        merged_df = normalize_datetime_index(merged_df)
                        merged = Bars(symbol=sym, interval=interval, df=merged_df)
                        prev_meta = meta_by_sym.get(sym, CacheMeta())
                        new_meta = CacheMeta(
                            covered_from=prev_meta.covered_from,
                            fetched_at=ref_now,
                        )
                        self.cache.save(merged, meta=new_meta)
                        results[sym] = merged

        # 4. Grouped full fetches (skip all remaining upstream calls if upstream already failed)
        if need_full:
            if outage_exc is not None:
                for sym in need_full:
                    prev_cached = cached_by_sym.get(sym)
                    if prev_cached is not None:
                        results[sym] = prev_cached
                        stale_syms.append(sym)
            else:
                groups: dict[str | None, list[str]] = {}
                for sym, full_start in need_full.items():
                    groups.setdefault(full_start, []).append(sym)

                for group_start, group_syms in groups.items():
                    if outage_exc is not None:
                        for sym in group_syms:
                            prev_cached = cached_by_sym.get(sym)
                            if prev_cached is not None and sym not in results:
                                results[sym] = prev_cached
                                stale_syms.append(sym)
                        continue

                    checkpoint()
                    try:
                        fetched_full = self.upstream.fetch_batch(
                            group_syms,
                            interval=interval,
                            start=group_start,
                            end=end,
                        )
                    except ProviderUnavailableError as exc:
                        outage_exc = exc
                        for sym in group_syms:
                            prev_cached = cached_by_sym.get(sym)
                            if prev_cached is not None and sym not in results:
                                results[sym] = prev_cached
                                stale_syms.append(sym)
                        continue

                    covered_from = (
                        pd.Timestamp(group_start).date() if group_start is not None else None
                    )
                    for sym in group_syms:
                        bars = fetched_full.get(sym)
                        prev_cached = cached_by_sym.get(sym)
                        if bars is None or bars.df.empty:
                            if prev_cached is not None:
                                results[sym] = prev_cached
                                stale_syms.append(sym)
                            continue

                        norm_df = normalize_datetime_index(bars.df)
                        if is_daily and prev_cached is not None and not prev_cached.df.empty:
                            first_old = prev_cached.df.index[0].date()
                            first_new = norm_df.index[0].date()
                            if first_new > first_old + timedelta(days=10):
                                logger.warning(
                                    "Ignoring shrunken daily history for %s (new start %s > old start %s + 10d)",
                                    sym,
                                    first_new,
                                    first_old,
                                )
                                results[sym] = prev_cached
                                continue

                        clean_bars = Bars(symbol=sym, interval=interval, df=norm_df)
                        new_meta = CacheMeta(covered_from=covered_from, fetched_at=ref_now)
                        self.cache.save(clean_bars, meta=new_meta)
                        results[sym] = clean_bars

        if outage_exc is not None and not results:
            raise outage_exc

        self.last_outdated = frozenset(
            sym
            for sym in stale_syms
            if sym in need_full  # wrong adjustment basis or incomplete history
            or not (is_daily and self._is_current(results[sym], meta_by_sym[sym], ref_now))
        )

        if stale_syms:
            unique_stale = list(dict.fromkeys(stale_syms))
            preview = ", ".join(unique_stale[:5])
            if len(unique_stale) > 5:
                preview += ", ..."
            noun = "symbol" if len(unique_stale) == 1 else "symbols"
            self.last_warnings = (
                f"stale_cache:{interval}: {len(unique_stale)} {noun} ({preview})",
            )
        elif outage_exc is not None:
            missing = [s for s in norm_syms if s not in results]
            if missing:
                preview = ", ".join(missing[:5])
                if len(missing) > 5:
                    preview += ", ..."
                noun = "symbol" if len(missing) == 1 else "symbols"
                self.last_warnings = (
                    f"stale_cache:{interval}: upstream unavailable; {len(missing)} {noun} missing ({preview})",
                )

        return results

    @staticmethod
    def _is_current(cached: Bars, meta: CacheMeta, ref_now: datetime) -> bool:
        """True if cached daily bars already hold the final bar of the last closed session."""
        session = last_closed_session_date(ref_now)
        if cached.df.index[-1].date() < session or meta.fetched_at is None:
            return False
        session_close = datetime.combine(session, BIST_CLOSE_CUTOFF, tzinfo=BIST_TZ)
        return now_istanbul(meta.fetched_at) >= session_close

    @staticmethod
    def _splice_full_start(
        *,
        is_daily: bool,
        start: str | None,
        req_start: date | None,
        cached: Bars,
        meta: CacheMeta,
    ) -> str | None:
        if not is_daily:
            return start
        candidates: list[date] = [cached.df.index[0].date()]
        if req_start is not None:
            candidates.append(req_start)
        if meta.covered_from is not None:
            candidates.append(meta.covered_from)
        return min(candidates).isoformat()

    def _has_adjustment_mismatch(self, old_df: pd.DataFrame, new_df: pd.DataFrame) -> bool:
        """Detect retroactive adjusted-close changes (splits/dividends) on overlapping dates.

        Ignores the last cached bar (which may be a partial intraday bar) unless it is the
        sole overlapping bar (e.g. after a long holiday).
        """
        common = old_df.index.intersection(new_df.index)
        if len(common) == 0:
            return False
        if len(common) > 1:
            last_cached_ts = old_df.index[-1]
            if last_cached_ts in common:
                common = common.drop(last_cached_ts)
            if len(common) == 0:
                return False
        old_c = old_df.loc[common, "Close"].to_numpy(dtype=np.float64)
        new_c = new_df.loc[common, "Close"].to_numpy(dtype=np.float64)
        valid = np.isfinite(old_c) & np.isfinite(new_c) & (old_c > 0.0)
        if not np.any(valid):
            return False
        rel_diff = float(np.max(np.abs(new_c[valid] - old_c[valid]) / old_c[valid]))
        return bool(rel_diff > self.splice_tolerance)
