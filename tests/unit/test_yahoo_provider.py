"""Offline unit tests for YahooDataProvider (single-lane executor, breaker, cancellation)."""

from __future__ import annotations

import logging
import sys
import threading
import time
from types import ModuleType
from typing import Any

import numpy as np
import pandas as pd
import pytest

from bist_hurst_regime.data.fetch_control import fetch_hook
from bist_hurst_regime.data.provider import ProviderRateLimitedError, ProviderUnavailableError
from bist_hurst_regime.data.yahoo import CircuitBreaker, YahooDataProvider


def _make_ohlcv_df(seed: int = 1, n_days: int = 40, start: str = "2025-01-02") -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start=start, periods=n_days)
    close = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.015, size=n_days)))
    return pd.DataFrame(
        {
            "Open": close * 0.998,
            "High": close * 1.01,
            "Low": close * 0.99,
            "Close": close,
            "Volume": np.full(n_days, 500_000.0),
        },
        index=dates,
    )


def _make_multi_df(yf_syms: list[str], *, start_seed: int = 1) -> pd.DataFrame:
    frames = {
        sym: _make_ohlcv_df(seed=start_seed + idx)
        for idx, sym in enumerate(yf_syms)
    }
    return pd.concat(frames, axis=1)


def _install_fake_yf(monkeypatch: pytest.MonkeyPatch, download_fn: Any) -> None:
    mod = ModuleType("yfinance")
    mod.download = download_fn  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "yfinance", mod)


def test_timeout_is_forwarded(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: list[dict[str, Any]] = []

    def fake_download(**kwargs: Any) -> pd.DataFrame:
        captured.append(kwargs)
        return _make_ohlcv_df(seed=1)

    _install_fake_yf(monkeypatch, fake_download)

    prov = YahooDataProvider(timeout=7.5, breaker=CircuitBreaker())
    res = prov.fetch_batch(["THYAO"], interval="1d", start="2025-01-01")
    assert "THYAO" in res
    assert len(captured) == 1
    assert captured[0]["timeout"] == 7.5

    default_prov = YahooDataProvider(breaker=CircuitBreaker())
    assert default_prov.timeout == 30.0
    assert default_prov.batch_size == 120
    assert default_prov.max_retries == 2
    assert default_prov.chunk_deadline == 90.0


def test_slow_empty_trips_without_retry(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = 0

    def fake_download(**kwargs: Any) -> pd.DataFrame:
        nonlocal calls
        calls += 1
        time.sleep(0.08)
        return pd.DataFrame()

    _install_fake_yf(monkeypatch, fake_download)

    breaker = CircuitBreaker(cooldown_s=60.0)
    prov = YahooDataProvider(
        max_retries=3,
        timeout=0.05,
        chunk_deadline=5.0,
        backoff_base=0.01,
        breaker=breaker,
    )

    with pytest.raises(ProviderUnavailableError):
        prov.fetch_batch(["THYAO"], interval="1d", start="2025-01-01")

    assert calls == 1
    assert breaker.is_open()


def test_fast_empty_small_chunk_does_not_trip(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = 0

    def fake_download(**kwargs: Any) -> pd.DataFrame:
        nonlocal calls
        calls += 1
        return pd.DataFrame()

    _install_fake_yf(monkeypatch, fake_download)

    breaker = CircuitBreaker(cooldown_s=60.0)
    prov = YahooDataProvider(
        max_retries=2,
        timeout=5.0,
        chunk_deadline=5.0,
        backoff_base=0.01,
        breaker=breaker,
    )

    res = prov.fetch_batch(["DELIST1", "DELIST2"], interval="1d", start="2025-01-01")
    assert res == {}
    assert calls == 2
    assert not breaker.is_open()


def test_deadline_abandons_hung_download(monkeypatch: pytest.MonkeyPatch) -> None:
    release_evt = threading.Event()
    exited_evt = threading.Event()
    calls = 0

    def fake_download(**kwargs: Any) -> pd.DataFrame:
        nonlocal calls
        calls += 1
        try:
            release_evt.wait(timeout=5.0)
            return pd.DataFrame()
        finally:
            exited_evt.set()

    _install_fake_yf(monkeypatch, fake_download)

    breaker = CircuitBreaker(cooldown_s=60.0)
    prov = YahooDataProvider(
        max_retries=2,
        timeout=5.0,
        chunk_deadline=0.15,
        backoff_base=0.01,
        breaker=breaker,
    )

    t0 = time.monotonic()
    try:
        with pytest.raises(ProviderUnavailableError, match="exceeded"):
            prov.fetch_batch(["THYAO"], interval="1d", start="2025-01-01")
        elapsed = time.monotonic() - t0
        assert elapsed < 1.0
        assert calls == 1
        assert breaker.is_open()
    finally:
        release_evt.set()
        assert exited_evt.wait(timeout=2.0)


def test_open_breaker_skips_download_until_cooldown(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = 0

    def fake_download(**kwargs: Any) -> pd.DataFrame:
        nonlocal calls
        calls += 1
        return _make_ohlcv_df(seed=5)

    _install_fake_yf(monkeypatch, fake_download)

    clock_now = [100.0]
    breaker = CircuitBreaker(cooldown_s=60.0, clock=lambda: clock_now[0])
    prov = YahooDataProvider(breaker=breaker)

    breaker.trip()
    with pytest.raises(ProviderUnavailableError):
        prov.fetch_batch(["THYAO"], interval="1d", start="2025-01-01")
    assert calls == 0

    clock_now[0] = 159.5
    with pytest.raises(ProviderUnavailableError):
        prov.fetch_batch(["THYAO"], interval="1d", start="2025-01-01")
    assert calls == 0

    clock_now[0] = 160.0
    res = prov.fetch_batch(["THYAO"], interval="1d", start="2025-01-01")
    assert "THYAO" in res
    assert calls == 1
    assert not breaker.is_open()


def test_partial_results_returned_when_later_chunk_trips(monkeypatch: pytest.MonkeyPatch) -> None:
    chunk_calls: list[list[str]] = []

    def fake_download(**kwargs: Any) -> pd.DataFrame:
        tickers = list(kwargs["tickers"])
        chunk_calls.append(tickers)
        if len(chunk_calls) == 1:
            return _make_multi_df(tickers, start_seed=10)
        time.sleep(0.08)
        return pd.DataFrame()

    _install_fake_yf(monkeypatch, fake_download)

    breaker = CircuitBreaker(cooldown_s=60.0)
    prov = YahooDataProvider(
        batch_size=2,
        max_retries=2,
        timeout=0.05,
        chunk_deadline=5.0,
        batch_sleep=0.0,
        backoff_base=0.01,
        breaker=breaker,
    )

    res = prov.fetch_batch(
        ["THYAO", "GARAN", "ASELS", "AKBNK", "KCHOL", "SAHOL"],
        interval="1d",
        start="2025-01-01",
    )
    assert set(res.keys()) == {"THYAO", "GARAN"}
    assert breaker.is_open()
    assert len(chunk_calls) == 2


def test_cancel_during_download_and_backoff_is_prompt(monkeypatch: pytest.MonkeyPatch) -> None:
    class _CancelledError(RuntimeError):
        pass

    # Part A: cancel while download is blocked inside _YF_LANE
    release_evt = threading.Event()
    exited_evt = threading.Event()
    details_seen: list[str] = []

    def blocked_download(**kwargs: Any) -> pd.DataFrame:
        try:
            release_evt.wait(timeout=5.0)
            return pd.DataFrame()
        finally:
            exited_evt.set()

    _install_fake_yf(monkeypatch, blocked_download)

    prov_dl = YahooDataProvider(
        chunk_deadline=10.0,
        timeout=5.0,
        max_retries=2,
        breaker=CircuitBreaker(),
    )

    start_a = time.monotonic()

    def cancel_after_100ms(detail: str) -> None:
        if detail:
            details_seen.append(detail)
        if time.monotonic() - start_a >= 0.1:
            raise _CancelledError("cancelled during download")

    try:
        with fetch_hook(cancel_after_100ms), pytest.raises(_CancelledError, match="download"):
            prov_dl.fetch_batch(["THYAO"], interval="1d", start="2025-01-01")
        assert time.monotonic() - start_a < 1.0
        assert "1/1" in details_seen
    finally:
        release_evt.set()
        assert exited_evt.wait(timeout=2.0)

    # Part B: cancel during retry backoff sleep
    backoff_calls = 0

    def fast_empty_download(**kwargs: Any) -> pd.DataFrame:
        nonlocal backoff_calls
        backoff_calls += 1
        return pd.DataFrame()

    _install_fake_yf(monkeypatch, fast_empty_download)

    prov_backoff = YahooDataProvider(
        chunk_deadline=10.0,
        timeout=5.0,
        max_retries=2,
        backoff_base=10.0,
        breaker=CircuitBreaker(),
    )

    start_b = time.monotonic()

    def cancel_in_backoff(detail: str) -> None:
        if backoff_calls >= 1 and time.monotonic() - start_b >= 0.1:
            raise _CancelledError("cancelled during backoff")

    with fetch_hook(cancel_in_backoff), pytest.raises(_CancelledError, match="backoff"):
        prov_backoff.fetch_batch(["THYAO"], interval="1d", start="2025-01-01")
    assert time.monotonic() - start_b < 1.0
    assert backoff_calls == 1


def test_downloads_never_overlap_after_abandonment(monkeypatch: pytest.MonkeyPatch) -> None:
    lock = threading.Lock()
    active = 0
    max_active = 0
    first_entered = threading.Event()
    release_first = threading.Event()
    first_exited = threading.Event()
    call_num = 0

    def serialized_download(**kwargs: Any) -> pd.DataFrame:
        nonlocal active, max_active, call_num
        with lock:
            call_num += 1
            my_call = call_num
            active += 1
            if active > max_active:
                max_active = active
        try:
            if my_call == 1:
                first_entered.set()
                release_first.wait(timeout=5.0)
                return pd.DataFrame()
            return _make_ohlcv_df(seed=99)
        finally:
            with lock:
                active -= 1
            if my_call == 1:
                first_exited.set()

    _install_fake_yf(monkeypatch, serialized_download)

    prov1 = YahooDataProvider(
        chunk_deadline=0.15,
        timeout=5.0,
        max_retries=1,
        breaker=CircuitBreaker(),
    )
    prov2 = YahooDataProvider(
        chunk_deadline=3.0,
        timeout=5.0,
        max_retries=1,
        breaker=CircuitBreaker(),
    )

    def _release_soon() -> None:
        time.sleep(0.15)
        release_first.set()

    releaser: threading.Thread | None = None
    try:
        with pytest.raises(ProviderUnavailableError):
            prov1.fetch_batch(["THYAO"], interval="1d", start="2025-01-01")
        assert first_entered.is_set()
        assert not first_exited.is_set()

        # Launch second fetch while first abandoned download still occupies _YF_LANE
        releaser = threading.Thread(target=_release_soon, daemon=True)
        releaser.start()

        res2 = prov2.fetch_batch(["GARAN"], interval="1d", start="2025-01-01")
        assert "GARAN" in res2
        assert max_active == 1
    finally:
        release_first.set()
        if releaser is not None:
            releaser.join(timeout=2.0)
        assert first_exited.wait(timeout=2.0)


def _log_yf_429() -> None:
    logging.getLogger("yfinance").error("['X.IS']: Too Many Requests. Rate limited. Try after a while.")


def test_rate_limit_is_reported_and_not_retried(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = 0

    def limited_download(**kwargs: Any) -> pd.DataFrame:
        nonlocal calls
        calls += 1
        _log_yf_429()
        return pd.DataFrame()

    _install_fake_yf(monkeypatch, limited_download)
    breaker = CircuitBreaker()
    prov = YahooDataProvider(max_retries=3, backoff_base=0.01, breaker=breaker)

    with pytest.raises(ProviderRateLimitedError, match="429"):
        prov.fetch_batch(["THYAO"], interval="1d", start="2025-01-01")
    assert calls == 1
    assert breaker.is_open()


def test_partial_rate_limit_keeps_data_and_stops_requests(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = 0

    def partly_limited_download(**kwargs: Any) -> pd.DataFrame:
        nonlocal calls
        calls += 1
        _log_yf_429()
        return _make_multi_df(list(kwargs["tickers"])[:1])

    _install_fake_yf(monkeypatch, partly_limited_download)
    prov = YahooDataProvider(batch_size=2, batch_sleep=0.0, breaker=CircuitBreaker())

    res = prov.fetch_batch(["THYAO", "GARAN", "ASELS", "AKBNK"], interval="1d", start="2025-01-01")
    assert set(res) == {"THYAO"}
    assert calls == 1
