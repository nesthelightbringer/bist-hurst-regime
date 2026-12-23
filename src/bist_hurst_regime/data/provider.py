"""DataProvider protocol, Bars container, and clone-integrity guard."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Protocol

import numpy as np
import pandas as pd


class DataIntegrityError(RuntimeError):
    """Raised when fetched data violates integrity invariants (e.g. cloned series)."""


class ProviderUnavailableError(RuntimeError):
    """Raised when an upstream market data provider is unreachable or tripped."""


class ProviderRateLimitedError(ProviderUnavailableError):
    """Raised when an upstream market data provider rejects requests with HTTP 429."""


@dataclass(frozen=True)
class Bars:
    """Normalized OHLCV bar container for a single symbol and base interval."""

    symbol: str
    interval: str
    df: pd.DataFrame

    @property
    def closes(self) -> np.ndarray:
        return np.asarray(self.df["Close"].dropna().to_numpy(dtype=np.float64), dtype=np.float64)


class DataProvider(Protocol):
    """Abstract batch OHLCV provider interface."""

    def fetch_batch(
        self,
        symbols: list[str],
        *,
        interval: str = "1d",
        start: str | None = None,
        end: str | None = None,
    ) -> dict[str, Bars]:
        """Fetch OHLCV bars for ``symbols`` at ``interval``."""
        ...


def normalize_bist_symbol(symbol: str) -> str:
    """Return canonical BIST symbol without ``.IS`` suffix (e.g. ``THYAO``, ``XU100``)."""
    clean = symbol.strip().upper()
    if clean.endswith(".IS"):
        clean = clean[:-3]
    return clean


def to_yahoo_symbol(symbol: str) -> str:
    """Convert canonical BIST symbol to Yahoo Finance symbol (e.g. ``THYAO.IS``)."""
    clean = normalize_bist_symbol(symbol)
    if clean.startswith("^"):
        return clean
    return f"{clean}.IS"


def assert_no_cloned_series(bars_map: dict[str, Bars], *, min_bars: int = 30) -> None:
    """Guard against yfinance thread-safety cloning bug.

    Raises ``DataIntegrityError`` if two distinct symbols have hash-identical
    close price sequences of length ``>= min_bars``.
    """
    seen: dict[str, str] = {}
    for symbol, bars in bars_map.items():
        if bars.df.empty or "Close" not in bars.df.columns:
            continue
        closes = bars.closes
        if len(closes) < min_bars:
            continue
        digest = hashlib.sha256(np.round(closes, 6).tobytes()).hexdigest()
        other = seen.get(digest)
        if other is not None and other != symbol:
            raise DataIntegrityError(
                f"Cloned close series detected between '{other}' and '{symbol}' "
                f"(interval={bars.interval}, len={len(closes)}, sha256={digest[:12]})"
            )
        seen[digest] = symbol
