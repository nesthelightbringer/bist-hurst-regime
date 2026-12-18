"""Yahoo Finance batch DataProvider (single-threaded outer loop, exponential backoff, clone guard).

IMPORTANT: Never wrap ``yf.download`` in an external ``ThreadPoolExecutor``;
yfinance shares module-level state and concurrent calls clone ticker datasets.
Instead, we issue sequential batch calls via ``yf.download(tickers=[...], group_by="ticker")``.
"""

from __future__ import annotations

import logging
import time
import warnings
from datetime import datetime, timedelta
from typing import Any

import pandas as pd

from .calendar import normalize_datetime_index
from .provider import (
    Bars,
    assert_no_cloned_series,
    normalize_bist_symbol,
    to_yahoo_symbol,
)

logger = logging.getLogger("bist_hurst_regime.data.yahoo")


class YahooDataProvider:
    """Batch Yahoo Finance OHLCV fetcher with retry and clone-integrity guard."""

    def __init__(
        self,
        *,
        batch_size: int = 50,
        max_retries: int = 3,
        backoff_base: float = 1.5,
        batch_sleep: float = 0.5,
    ) -> None:
        self.batch_size = batch_size
        self.max_retries = max_retries
        self.backoff_base = backoff_base
        self.batch_sleep = batch_sleep

    def fetch_batch(
        self,
        symbols: list[str],
        *,
        interval: str = "1d",
        start: str | None = None,
        end: str | None = None,
    ) -> dict[str, Bars]:
        try:
            import yfinance as yf
        except ImportError as exc:
            raise ImportError(
                "yfinance is required for YahooDataProvider. Install with: "
                "pip install 'bist-hurst-regime[yahoo]'"
            ) from exc

        norm_syms = list(dict.fromkeys(normalize_bist_symbol(s) for s in symbols))
        if not norm_syms:
            return {}

        eff_start = start
        if eff_start is None:
            # Explicit start dates avoid yfinance's IPO-date period bug
            days_back = 720 if interval.lower() == "1h" else 365 * 6
            eff_start = (datetime.now() - timedelta(days=days_back)).strftime("%Y-%m-%d")

        results: dict[str, Bars] = {}
        for i in range(0, len(norm_syms), self.batch_size):
            chunk_syms = norm_syms[i : i + self.batch_size]
            yf_syms = [to_yahoo_symbol(s) for s in chunk_syms]
            df = self._download_with_retry(yf, yf_syms, interval=interval, start=eff_start, end=end)
            if df is None or df.empty:
                continue

            self._extract_chunk(df, chunk_syms, yf_syms, interval, results)

            if i + self.batch_size < len(norm_syms) and self.batch_sleep > 0:
                time.sleep(self.batch_sleep)

        assert_no_cloned_series(results)
        return results

    def _download_with_retry(
        self,
        yf_mod: Any,
        yf_syms: list[str],
        *,
        interval: str,
        start: str,
        end: str | None,
    ) -> pd.DataFrame | None:
        for attempt in range(self.max_retries):
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    df: pd.DataFrame | None = yf_mod.download(
                        tickers=yf_syms,
                        start=start,
                        end=end,
                        interval=interval,
                        group_by="ticker",
                        auto_adjust=True,
                        progress=False,
                        threads=True,
                    )
                if df is not None and not df.empty:
                    return df
            except Exception as exc:
                logger.warning(
                    "Yahoo batch download attempt %d/%d failed (%s)",
                    attempt + 1,
                    self.max_retries,
                    exc,
                )
            if attempt + 1 < self.max_retries:
                time.sleep(self.backoff_base * (2**attempt))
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
