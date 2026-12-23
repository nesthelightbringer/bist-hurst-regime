"""Yahoo Finance batch DataProvider (single-lane executor, circuit breaker, clone guard).

IMPORTANT: yfinance shares module-level state (cookie/crumb locks and caches) and
concurrent ``yf.download`` calls can clone ticker datasets across symbols.
To guarantee strict serialization while still bounding wall-clock waits, every
``yf.download`` call is submitted to a single process-wide worker thread
(``_YF_LANE = ThreadPoolExecutor(max_workers=1)``). If a caller abandons a slow
or hung download at ``chunk_deadline``, the abandoned call keeps that single lane
occupied until it returns, so two ``yf.download`` invocations can never overlap.
"""

from __future__ import annotations

import logging
import threading
import time
import warnings
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, wait
from datetime import datetime, timedelta
from typing import Any, TypeVar

import pandas as pd

from .calendar import normalize_datetime_index
from .fetch_control import checkpoint, interruptible_sleep
from .provider import (
    Bars,
    ProviderRateLimitedError,
    ProviderUnavailableError,
    assert_no_cloned_series,
    normalize_bist_symbol,
    to_yahoo_symbol,
)

logger = logging.getLogger("bist_hurst_regime.data.yahoo")

_T = TypeVar("_T")

_YF_LANE = ThreadPoolExecutor(max_workers=1, thread_name_prefix="bhr-yf")


class _RateLimitWatcher(logging.Handler):
    """Detect HTTP 429 failures, which ``yf.download`` only logs and never raises."""

    def __init__(self) -> None:
        super().__init__(level=logging.ERROR)
        self.hit = False

    def emit(self, record: logging.LogRecord) -> None:
        if "too many requests" in record.getMessage().lower():
            self.hit = True


class CircuitBreaker:
    """Thread-safe cooldown circuit breaker for upstream provider outages."""

    def __init__(
        self,
        cooldown_s: float = 60.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.cooldown_s = cooldown_s
        self._clock = clock
        self._lock = threading.Lock()
        self._open_until: float | None = None

    def is_open(self) -> bool:
        """Return True while the breaker is tripped and cooldown has not elapsed."""
        with self._lock:
            if self._open_until is None:
                return False
            if self._clock() >= self._open_until:
                self._open_until = None
                return False
            return True

    def trip(self) -> None:
        """Open the breaker for ``cooldown_s`` seconds."""
        with self._lock:
            self._open_until = self._clock() + self.cooldown_s

    def reset(self) -> None:
        """Close the breaker immediately."""
        with self._lock:
            self._open_until = None


_DEFAULT_BREAKER = CircuitBreaker()


class YahooDataProvider:
    """Batch Yahoo Finance OHLCV fetcher with timeout, circuit breaker, and clone guard."""

    def __init__(
        self,
        *,
        # The hold is per download call, so fetch all of XU100 in one call
        batch_size: int = 120,
        max_retries: int = 2,
        backoff_base: float = 1.5,
        batch_sleep: float = 0.5,
        # Yahoo can hold the first request of a session for ~20 s before answering
        timeout: float = 30.0,
        chunk_deadline: float = 90.0,
        breaker: CircuitBreaker | None = None,
    ) -> None:
        self.batch_size = batch_size
        self.max_retries = max_retries
        self.backoff_base = backoff_base
        self.batch_sleep = batch_sleep
        self.timeout = timeout
        self.chunk_deadline = chunk_deadline
        self.breaker = breaker if breaker is not None else _DEFAULT_BREAKER

    def fetch_batch(
        self,
        symbols: list[str],
        *,
        interval: str = "1d",
        start: str | None = None,
        end: str | None = None,
    ) -> dict[str, Bars]:
        norm_syms = list(dict.fromkeys(normalize_bist_symbol(s) for s in symbols))
        if not norm_syms:
            return {}

        if self.breaker.is_open():
            raise ProviderUnavailableError("Yahoo circuit breaker is open")

        try:
            import yfinance as yf
        except ImportError as exc:
            raise ImportError(
                "yfinance is required for YahooDataProvider. Install with: "
                "pip install 'bist-hurst-regime[yahoo]'"
            ) from exc

        eff_start = start
        if eff_start is None:
            # Explicit start dates avoid yfinance's IPO-date period bug
            days_back = 720 if interval.lower() == "1h" else 365 * 6
            eff_start = (datetime.now() - timedelta(days=days_back)).strftime("%Y-%m-%d")

        results: dict[str, Bars] = {}
        chunks = (len(norm_syms) + self.batch_size - 1) // self.batch_size

        for chunk_idx, i in enumerate(range(0, len(norm_syms), self.batch_size), start=1):
            if self.breaker.is_open():
                if results:
                    break
                raise ProviderUnavailableError("Yahoo circuit breaker is open")

            checkpoint(f"{chunk_idx}/{chunks}")

            chunk_syms = norm_syms[i : i + self.batch_size]
            yf_syms = [to_yahoo_symbol(s) for s in chunk_syms]
            try:
                df = self._download_with_retry(
                    yf,
                    yf_syms,
                    interval=interval,
                    start=eff_start,
                    end=end,
                )
            except ProviderUnavailableError:
                if results:
                    logger.warning(
                        "Yahoo tripped mid-run on chunk %d/%d; returning %d partial symbols",
                        chunk_idx,
                        chunks,
                        len(results),
                    )
                    break
                raise

            if df is None or df.empty:
                continue

            self._extract_chunk(df, chunk_syms, yf_syms, interval, results)

            if i + self.batch_size < len(norm_syms) and self.batch_sleep > 0:
                interruptible_sleep(self.batch_sleep)

        assert_no_cloned_series(results)
        return results

    def _run_in_lane(self, fn: Callable[[], _T]) -> _T:
        """Execute ``fn`` on the single Yahoo worker lane with polling and a hard deadline."""
        fut = _YF_LANE.submit(fn)
        deadline = time.monotonic() + self.chunk_deadline
        try:
            while True:
                checkpoint()
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    if fut.done():
                        return fut.result()
                    raise ProviderUnavailableError(
                        f"Yahoo exceeded {self.chunk_deadline:.0f}s"
                    )
                done, _ = wait({fut}, timeout=min(0.25, remaining))
                if done:
                    return fut.result()
        finally:
            fut.cancel()  # only affects a call that has not started

    def _download_with_retry(
        self,
        yf_mod: Any,
        yf_syms: list[str],
        *,
        interval: str,
        start: str,
        end: str | None,
    ) -> pd.DataFrame | None:
        attempts = max(1, self.max_retries)
        last_exc: Exception | None = None

        for attempt in range(attempts):
            t0 = time.monotonic()
            watcher = _RateLimitWatcher()

            def _call(
                watcher: _RateLimitWatcher = watcher,
            ) -> tuple[pd.DataFrame | None, Exception | None]:
                yf_logger = logging.getLogger("yfinance")
                yf_logger.addHandler(watcher)
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        raw: pd.DataFrame | None = yf_mod.download(
                            tickers=yf_syms,
                            start=start,
                            end=end,
                            interval=interval,
                            group_by="ticker",
                            auto_adjust=True,
                            progress=False,
                            threads=True,
                            timeout=self.timeout,
                        )
                    return raw, None
                except Exception as err:
                    return None, err
                finally:
                    yf_logger.removeHandler(watcher)

            try:
                df, exc = self._run_in_lane(_call)
            except ProviderUnavailableError:
                self.breaker.trip()
                raise

            elapsed = time.monotonic() - t0
            rate_limited = watcher.hit or "too many requests" in str(exc).lower()
            if rate_limited:
                # Never retry into a rate limit; keep whatever symbols did arrive.
                self.breaker.trip()
            if exc is None and df is not None and not df.empty and not df.dropna(how="all").empty:
                return df

            if rate_limited:
                raise ProviderRateLimitedError(
                    "Yahoo rate limit (HTTP 429): too many requests, try again later"
                )

            last_exc = exc
            if exc is not None:
                logger.warning(
                    "Yahoo batch download attempt %d/%d failed in %.2fs (%s)",
                    attempt + 1,
                    attempts,
                    elapsed,
                    exc,
                )
            else:
                logger.warning(
                    "Yahoo batch download attempt %d/%d returned empty in %.2fs (%d symbols)",
                    attempt + 1,
                    attempts,
                    elapsed,
                    len(yf_syms),
                )

            if elapsed >= self.timeout:
                self.breaker.trip()
                detail = str(exc) if exc is not None else "empty response"
                raise ProviderUnavailableError(
                    f"Yahoo slow failure ({elapsed:.1f}s >= {self.timeout:.1f}s): {detail}"
                )

            if attempt + 1 < attempts:
                interruptible_sleep(self.backoff_base * (2**attempt))

        if len(yf_syms) >= 5 or last_exc is not None:
            self.breaker.trip()
            detail = str(last_exc) if last_exc is not None else f"empty response for {len(yf_syms)} symbols"
            raise ProviderUnavailableError(f"Yahoo unavailable after {attempts} attempts: {detail}")

        return None

    @staticmethod
    def _extract_chunk(
        df: pd.DataFrame,
        chunk_syms: list[str],
        yf_syms: list[str],
        interval: str,
        out: dict[str, Bars],
    ) -> None:
        cols_keep = ["Open", "High", "Low", "Close", "Volume"]
        if isinstance(df.columns, pd.MultiIndex):
            lvl0 = set(df.columns.get_level_values(0))
            lvl1 = set(df.columns.get_level_values(1))
            for sym, ysym in zip(chunk_syms, yf_syms, strict=True):
                raw_sub: pd.DataFrame | pd.Series | None = None
                if ysym in lvl0:
                    raw_sub = df[ysym].copy()
                elif ysym in lvl1:
                    raw_sub = df.xs(ysym, axis=1, level=1).copy()
                if not isinstance(raw_sub, pd.DataFrame) or "Close" not in raw_sub.columns:
                    continue
                avail = [c for c in cols_keep if c in raw_sub.columns]
                sub = raw_sub[avail].dropna(subset=["Close"])
                if not sub.empty:
                    out[sym] = Bars(
                        symbol=sym,
                        interval=interval,
                        df=normalize_datetime_index(sub),
                    )
        elif len(chunk_syms) == 1:
            sym = chunk_syms[0]
            if "Close" in df.columns:
                avail = [c for c in cols_keep if c in df.columns]
                sub = df[avail].dropna(subset=["Close"])
                if not sub.empty:
                    out[sym] = Bars(
                        symbol=sym,
                        interval=interval,
                        df=normalize_datetime_index(sub),
                    )
