"""Scans must not produce signals from cached bars that miss the last closed session."""

from __future__ import annotations

from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bist_hurst_regime.data.cache import CachedDataProvider, CacheMeta, DiskBarCache
from bist_hurst_regime.data.calendar import BIST_TZ, last_closed_session_date
from bist_hurst_regime.data.provider import Bars, ProviderUnavailableError
from bist_hurst_regime.scanner.config import ScanConfig
from bist_hurst_regime.scanner.scan import RegimeScanner

TUE = pd.Timestamp("2026-12-22")
WED_NOON = datetime(2026, 12, 23, 12, 0, tzinfo=BIST_TZ)
TUE_EVENING = datetime(2026, 12, 22, 19, 0, tzinfo=BIST_TZ)


def _bars(sym: str, end: pd.Timestamp, seed: int) -> Bars:
    idx = pd.bdate_range(end=end, periods=400)
    close = 100.0 * np.exp(np.cumsum(np.random.default_rng(seed).normal(0.0, 0.01, len(idx))))
    df = pd.DataFrame(
        {"Open": close, "High": close, "Low": close, "Close": close, "Volume": 1e6}, index=idx
    )
    return Bars(symbol=sym, interval="1d", df=df)


class _Upstream:
    """Serves the given symbols and raises when it has none."""

    def __init__(self, bars: dict[str, Bars] | None = None) -> None:
        self.bars = bars or {}

    def fetch_batch(
        self,
        symbols: list[str],
        *,
        interval: str = "1d",
        start: str | None = None,
        end: str | None = None,
    ) -> dict[str, Bars]:
        if not self.bars:
            raise ProviderUnavailableError("simulated outage")
        return {s: self.bars[s] for s in symbols if s in self.bars}


def _scanner(
    tmp_path: Path, last_bar: pd.Timestamp, fetched_at: datetime, upstream: _Upstream
) -> RegimeScanner:
    cache = DiskBarCache(tmp_path / "cache")
    for seed, sym in enumerate(("THYAO", "GARAN", "XU100")):
        cache.save(
            _bars(sym, last_bar, seed),
            meta=CacheMeta(covered_from=date(2010, 1, 1), fetched_at=fetched_at),
        )
    return RegimeScanner(provider=CachedDataProvider(upstream, cache=cache))


def _cfg(**kw: bool) -> ScanConfig:
    return ScanConfig(
        symbols=("THYAO", "GARAN"), timeframes=("D",), null_mode="gaussian", save_history=False, **kw
    )


MONDAY_CACHE = (TUE - pd.Timedelta(days=1), datetime(2026, 12, 21, 19, 0, tzinfo=BIST_TZ))


def test_last_closed_session_date() -> None:
    assert last_closed_session_date(WED_NOON) == date(2026, 12, 22)
    assert last_closed_session_date(TUE_EVENING) == date(2026, 12, 22)
    assert last_closed_session_date(datetime(2026, 12, 21, 9, 0, tzinfo=BIST_TZ)) == date(2026, 12, 18)


def test_outage_with_outdated_cache_fails_unless_allowed(tmp_path: Path) -> None:
    scanner = _scanner(tmp_path, *MONDAY_CACHE, _Upstream())
    with pytest.raises(ProviderUnavailableError, match="out of date"):
        scanner.run(_cfg(), now=WED_NOON)
    with pytest.raises(ProviderUnavailableError, match="out of date"):
        scanner.analyze_ticker("THYAO", timeframes=("D",), config=_cfg(), now=WED_NOON)

    res = scanner.run(_cfg(allow_stale=True), now=WED_NOON)
    assert {s.bar_date for s in res.signals} == {"2026-12-21"}


def test_outage_with_complete_cache_still_scans(tmp_path: Path) -> None:
    res = _scanner(tmp_path, TUE, TUE_EVENING, _Upstream()).run(_cfg(), now=WED_NOON)
    assert {s.bar_date for s in res.signals} == {"2026-12-22"}


def test_intraday_snapshot_is_not_treated_as_final_close(tmp_path: Path) -> None:
    midday = datetime(2026, 12, 22, 12, 0, tzinfo=BIST_TZ)
    with pytest.raises(ProviderUnavailableError, match="out of date"):
        _scanner(tmp_path, TUE, midday, _Upstream()).run(_cfg(), now=WED_NOON)


def test_partial_refresh_excludes_only_outdated_symbols(tmp_path: Path) -> None:
    fresh: dict[str, Bars] = {}
    for i, s in ((0, "THYAO"), (2, "XU100")):
        old = _bars(s, MONDAY_CACHE[0], i).df
        fresh[s] = Bars(s, "1d", pd.concat([old, old.iloc[[-1]].set_axis([TUE])]))
    res = _scanner(tmp_path, *MONDAY_CACHE, _Upstream(fresh)).run(_cfg(), now=WED_NOON)
    assert [(s.symbol, s.bar_date) for s in res.signals] == [("THYAO", "2026-12-22")]
    assert ("GARAN", "D", "stale_data") in res.skipped
    assert any(w.startswith("stale_excluded:1d") for w in res.warnings)
