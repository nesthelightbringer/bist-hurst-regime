"""API, scan job lifecycle, XSS fixture, store roundtrip, and cache concurrency tests."""

from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import date, datetime, timedelta
from datetime import time as dt_time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from bist_hurst_regime.core.null import lookup_gaussian_null
from bist_hurst_regime.data.cache import CachedDataProvider, CacheMeta, DiskBarCache
from bist_hurst_regime.data.calendar import BIST_TZ, now_istanbul
from bist_hurst_regime.data.csv_provider import CSVDataProvider
from bist_hurst_regime.data.fetch_control import checkpoint, interruptible_sleep
from bist_hurst_regime.data.provider import Bars, ProviderUnavailableError
from bist_hurst_regime.scanner import HistoryStore, RegimeScanner, ScanConfig
from bist_hurst_regime.universe import Universe, UniverseConstituent
from bist_hurst_regime.web import create_app
from bist_hurst_regime.web.jobs import FETCH_LOCK


def _poll_until_done(client: TestClient, job_id: str, timeout: float = 15.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    last: dict[str, Any] = {}
    while time.monotonic() < deadline:
        resp = client.get(f"/api/scans/{job_id}")
        assert resp.status_code == 200
        last = resp.json()
        if last["state"] in ("done", "failed", "cancelled"):
            return last
        time.sleep(0.05)
    raise AssertionError(f"Job {job_id} timed out; last={last}")


def test_empty_results_returns_204_then_scan_populates(
    tmp_path: Path,
    synthetic_csv_provider: CSVDataProvider,
    synthetic_universe: Universe,
) -> None:
    store = HistoryStore(tmp_path / "hist.sqlite")
    cache = DiskBarCache(tmp_path / "cache")

    def _factory() -> RegimeScanner:
        return RegimeScanner(provider=synthetic_csv_provider, store=store, cache=cache)

    # Patch scanner.run inside factory to scan only the 5 synthetic symbols cleanly
    class _FixedSymbolsScanner(RegimeScanner):
        def run(self, config: ScanConfig | None = None, **kwargs: Any) -> Any:
            from dataclasses import replace

            cfg = replace(config or ScanConfig(), symbols=synthetic_universe.symbols)
            return super().run(cfg, **kwargs)

    app = create_app(
        scanner_factory=lambda: _FixedSymbolsScanner(
            provider=synthetic_csv_provider, store=store, cache=cache
        ),
        store=store,
        cache=cache,
        universe=synthetic_universe,
    )
    client = TestClient(app)

    # Empty store -> 204
    assert client.get("/api/results").status_code == 204

    # Submit scan -> 202 -> done
    r_post = client.post(
        "/api/scans",
        json={"index": "XU100", "timeframes": ["D", "W"], "n_boot": 99},
    )
    assert r_post.status_code == 202
    job_id = r_post.json()["job_id"]
    final = _poll_until_done(client, job_id)
    assert final["state"] == "done"
    assert final["done"] == final["total"] == 10
    assert final["scan_id"]

    # Results now populated and strictly JSON-valid (no NaN)
    r_res = client.get("/api/results")
    assert r_res.status_code == 200
    payload = r_res.json()
    assert payload["counts"]["total"] == 5
    assert payload["counts"]["dq"] >= 1  # CANTE injected -50% jump
    by_sym = {row["symbol"]: row for row in payload["rows"]}
    assert by_sym["CANTE"]["tf"]["D"]["dq"] == "low"
    assert by_sym["CANTE"]["tf"]["D"]["regime"] == "INSUFFICIENT"

    # Ticker endpoint checks + LRU cache speed
    t0 = time.perf_counter()
    r_tk1 = client.get("/api/tickers/THYAO?tf=D,W&bars=120")
    assert r_tk1.status_code == 200
    tk = r_tk1.json()
    d_obj = tk["timeframes"]["D"]
    assert len(d_obj["history"]["t"]) <= 120
    assert len(d_obj["fit"]["scales"]) == len(d_obj["fit"]["fluct"]) > 0
    expected_sigma0 = lookup_gaussian_null("dfa1", d_obj["signal"]["n"]).sigma0
    assert abs(d_obj["bands"]["sigma0"] - expected_sigma0) < 1e-12
    assert d_obj["estimators"]["agree"] == all(p is True for p in d_obj["estimators"]["pips"])

    t1 = time.perf_counter()
    r_tk2 = client.get("/api/tickers/THYAO?tf=D,W&bars=120")
    dt_cached = time.perf_counter() - t1
    assert r_tk2.status_code == 200
    assert r_tk2.json() == tk
    assert dt_cached < max(0.05, (t1 - t0))


def test_job_conflict_cancel_and_error_sanitization(
    tmp_path: Path,
    synthetic_universe: Universe,
) -> None:
    store = HistoryStore(tmp_path / "hist.sqlite")
    cache = DiskBarCache(tmp_path / "cache")
    started = threading.Event()
    release = threading.Event()

    class _SlowScanner(RegimeScanner):
        def run(self, config: ScanConfig | None = None, **kwargs: Any) -> Any:
            cb = kwargs.get("progress_cb")
            if cb:
                cb(0, 2, "fetch:1d")
            started.set()
            release.wait(timeout=5.0)
            if cb:
                cb(1, 2, "eval:THYAO/D")
            raise RuntimeError("boom\nsecond line traceback detail")

    app = create_app(
        scanner_factory=lambda: _SlowScanner(store=store, cache=cache),
        store=store,
        cache=cache,
        universe=synthetic_universe,
    )
    client = TestClient(app)

    r1 = client.post("/api/scans", json={"timeframes": ["D"], "n_boot": 99})
    assert r1.status_code == 202
    job_id = r1.json()["job_id"]
    assert started.wait(timeout=3.0)

    # Concurrent POST -> 409
    r2 = client.post("/api/scans", json={"timeframes": ["D"], "n_boot": 99})
    assert r2.status_code == 409

    # Cancel -> cancelled
    r_del = client.delete(f"/api/scans/{job_id}")
    assert r_del.status_code == 200
    release.set()
    st = _poll_until_done(client, job_id)
    assert st["state"] == "cancelled"

    # Next job fails -> sanitized single-line error
    release.set()
    r3 = client.post("/api/scans", json={"timeframes": ["D"], "n_boot": 99})
    assert r3.status_code == 202
    st_fail = _poll_until_done(client, r3.json()["job_id"])
    assert st_fail["state"] == "failed"
    assert "\n" not in (st_fail["error"] or "")
    assert "boom" in (st_fail["error"] or "")


def test_xss_payload_in_universe_name_returned_as_literal_json(
    tmp_path: Path,
    synthetic_csv_provider: CSVDataProvider,
) -> None:
    xss = "<img src=x onerror=alert(1)>"
    uni = Universe(
        name="XU100",
        symbols=("THYAO",),
        constituents=(UniverseConstituent("THYAO", xss, "XUHIZ", "XULAS", True, True, True),),
        as_of="2026-12-18",
        period="2026-Q4",
        source_url="test://xss",
    )
    store = HistoryStore(tmp_path / "xss.sqlite")
    scanner = RegimeScanner(provider=synthetic_csv_provider, store=store)
    scanner.run(ScanConfig(symbols=("THYAO",), timeframes=("D",), n_boot=99, save_history=True))

    app = create_app(
        scanner_factory=lambda: scanner,
        store=store,
        cache=DiskBarCache(tmp_path / "cache"),
        universe=uni,
    )
    client = TestClient(app)

    r = client.get("/api/results")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("application/json")
    assert r.json()["rows"][0]["name"] == xss


def test_progress_cb_store_roundtrip_and_concurrent_cache_writes(
    tmp_path: Path,
    synthetic_csv_provider: CSVDataProvider,
) -> None:
    store = HistoryStore(tmp_path / "roundtrip.sqlite")
    scanner = RegimeScanner(provider=synthetic_csv_provider, store=store)
    events: list[tuple[int, int, str]] = []

    res = scanner.run(
        ScanConfig(symbols=("THYAO", "GARAN"), timeframes=("D", "W"), n_boot=99, save_history=True),
        progress_cb=lambda d, t, p: events.append((d, t, p)),
    )

    eval_events = [e for e in events if e[2].startswith("eval:")]
    assert len(eval_events) == 4
    dones = [e[0] for e in events]
    assert dones == sorted(dones)
    assert events[-1][2] == "save"

    # Store roundtrip equals original to_dict()
    loaded = store.latest_scan()
    assert loaded is not None
    assert loaded.scan_id == res.scan_id
    orig_by_key = {(s.symbol, s.timeframe): s.to_dict() for s in res.signals}
    load_by_key = {(s.symbol, s.timeframe): s.to_dict() for s in loaded.signals}
    assert load_by_key == orig_by_key

    # 8-thread concurrent cache write on same symbol must not raise PermissionError
    cache = DiskBarCache(tmp_path / "conc_cache")
    df = pd.DataFrame(
        {"Close": np.linspace(10.0, 20.0, 40)},
        index=pd.bdate_range("2025-01-02", periods=40),
    )
    bars = Bars(symbol="THYAO", interval="1d", df=df)

    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(cache.save, bars) for _ in range(16)]
        for f in futs:
            f.result()

    reloaded = cache.load("THYAO", "1d")
    assert reloaded is not None
    assert len(reloaded.df) == 40


def test_cancel_mid_fetch_is_prompt(
    tmp_path: Path,
    synthetic_universe: Universe,
) -> None:
    store = HistoryStore(tmp_path / "hist.sqlite")
    cache = DiskBarCache(tmp_path / "cache")
    in_fetch = threading.Event()
    phases_seen: list[str] = []

    class _HangingProvider:
        def fetch_batch(
            self,
            symbols: list[str],
            *,
            interval: str = "1d",
            start: str | None = None,
            end: str | None = None,
        ) -> dict[str, Bars]:
            checkpoint("1/3")
            checkpoint("")  # empty heartbeat must preserve "1/3"
            in_fetch.set()
            interruptible_sleep(10.0, poll=0.05)
            return {}

    class _FixedSymbolsScanner(RegimeScanner):
        def run(self, config: ScanConfig | None = None, **kwargs: Any) -> Any:
            orig_cb = kwargs.get("progress_cb")

            def _wrapped_cb(d: int, t: int, p: str) -> None:
                phases_seen.append(p)
                if orig_cb is not None:
                    orig_cb(d, t, p)

            kwargs["progress_cb"] = _wrapped_cb
            cfg = replace(config or ScanConfig(), symbols=synthetic_universe.symbols)
            return super().run(cfg, **kwargs)

    app = create_app(
        scanner_factory=lambda: _FixedSymbolsScanner(
            provider=_HangingProvider(), store=store, cache=cache
        ),
        store=store,
        cache=cache,
        universe=synthetic_universe,
    )
    with TestClient(app) as client:
        r_post = client.post("/api/scans", json={"timeframes": ["D"], "n_boot": 99})
        assert r_post.status_code == 202
        job_id = r_post.json()["job_id"]
        assert in_fetch.wait(timeout=3.0)

        t0 = time.monotonic()
        r_del = client.delete(f"/api/scans/{job_id}")
        assert r_del.status_code == 200
        st = _poll_until_done(client, job_id, timeout=3.0)
        elapsed = time.monotonic() - t0

        assert st["state"] == "cancelled"
        assert elapsed < 1.0
        assert store.latest_scan() is None
        # Verify detail preservation across empty heartbeats
        fetch_phases = [p for p in phases_seen if p.startswith("fetch:1d ")]
        assert fetch_phases and all(p == "fetch:1d 1/3" for p in fetch_phases)


def test_cancel_while_waiting_for_fetch_lock(
    tmp_path: Path,
    synthetic_csv_provider: CSVDataProvider,
    synthetic_universe: Universe,
) -> None:
    store = HistoryStore(tmp_path / "hist.sqlite")
    cache = DiskBarCache(tmp_path / "cache")

    app = create_app(
        scanner_factory=lambda: RegimeScanner(
            provider=synthetic_csv_provider, store=store, cache=cache
        ),
        store=store,
        cache=cache,
        universe=synthetic_universe,
    )
    assert FETCH_LOCK.acquire(timeout=2.0)
    try:
        with TestClient(app) as client:
            r_post = client.post("/api/scans", json={"timeframes": ["D"], "n_boot": 99})
            assert r_post.status_code == 202
            job_id = r_post.json()["job_id"]

            # Wait until job enters waiting:data phase
            deadline = time.monotonic() + 3.0
            saw_waiting = False
            while time.monotonic() < deadline:
                st_now = client.get(f"/api/scans/{job_id}").json()
                if st_now["phase"] == "waiting:data":
                    saw_waiting = True
                    break
                time.sleep(0.05)
            assert saw_waiting, "Job never entered waiting:data while FETCH_LOCK was held"

            t0 = time.monotonic()
            r_del = client.delete(f"/api/scans/{job_id}")
            assert r_del.status_code == 200
            st = _poll_until_done(client, job_id, timeout=3.0)
            elapsed = time.monotonic() - t0

            assert st["state"] == "cancelled"
            assert elapsed < 1.0
            assert store.latest_scan() is None
    finally:
        FETCH_LOCK.release()


def test_ticker_served_from_cache_while_lock_held(
    tmp_path: Path,
    synthetic_universe: Universe,
) -> None:
    store = HistoryStore(tmp_path / "hist.sqlite")
    cache = DiskBarCache(tmp_path / "cache")

    # Seed disk cache with fresh daily bars for THYAO and XU100
    ref_now = now_istanbul()
    dates = pd.bdate_range(end=ref_now.date() + timedelta(days=3), periods=400)
    rng = np.random.default_rng(77)
    fresh_meta = CacheMeta(
        covered_from=date(2000, 1, 1),
        fetched_at=datetime.combine(ref_now.date(), dt_time(23, 59), tzinfo=BIST_TZ),
    )
    for sym in ("THYAO", "XU100"):
        rets = rng.normal(0.0005, 0.015, size=len(dates))
        closes = 100.0 * np.exp(np.cumsum(rets))
        df = pd.DataFrame(
            {
                "Open": closes * 0.999,
                "High": closes * 1.01,
                "Low": closes * 0.99,
                "Close": closes,
                "Volume": np.full(len(dates), 1_000_000.0),
            },
            index=dates,
        )
        cache.save(Bars(symbol=sym, interval="1d", df=df), meta=fresh_meta)

    calls: list[bool] = []

    class _CountingScanner(RegimeScanner):
        def analyze_ticker(self, symbol: str, **kwargs: Any) -> Any:
            calls.append(bool(kwargs.get("offline", False)))
            return super().analyze_ticker(symbol, **kwargs)

    app = create_app(
        scanner_factory=lambda: _CountingScanner(store=store, cache=cache),
        store=store,
        cache=cache,
        universe=synthetic_universe,
    )

    with TestClient(app) as client:
        assert FETCH_LOCK.acquire(timeout=2.0)
        try:
            r1 = client.get("/api/tickers/THYAO?tf=D&bars=120")
            assert r1.status_code == 200
            assert "D" in r1.json()["timeframes"]
            assert calls == [True]

            # Must NOT be cached in LRU when served while lock is held
            r2 = client.get("/api/tickers/THYAO?tf=D&bars=120")
            assert r2.status_code == 200
            assert calls == [True, True]
        finally:
            FETCH_LOCK.release()

        # Once lock is free and cache is fresh (no warnings), payload IS stored in LRU
        r3 = client.get("/api/tickers/THYAO?tf=D&bars=120")
        assert r3.status_code == 200
        assert calls == [True, True, False]

        r4 = client.get("/api/tickers/THYAO?tf=D&bars=120")
        assert r4.status_code == 200
        assert calls == [True, True, False]


def test_cold_ticker_returns_503_while_lock_held(
    tmp_path: Path,
    synthetic_universe: Universe,
) -> None:
    store = HistoryStore(tmp_path / "hist.sqlite")
    cache = DiskBarCache(tmp_path / "cache")

    app = create_app(
        scanner_factory=lambda: RegimeScanner(store=store, cache=cache),
        store=store,
        cache=cache,
        universe=synthetic_universe,
    )

    with TestClient(app) as client:
        assert FETCH_LOCK.acquire(timeout=2.0)
        try:
            resp = client.get("/api/tickers/THYAO?tf=D&bars=120")
            assert resp.status_code == 503
            assert resp.headers.get("retry-after") == "5"
            assert "unavailable" in resp.json()["detail"].lower()

            # Even if XU100 benchmark is warm in cache, a cold ticker must still return 503
            dates = pd.bdate_range("2024-01-02", periods=300)
            df = pd.DataFrame({"Close": np.linspace(100.0, 120.0, len(dates))}, index=dates)
            cache.save(Bars(symbol="XU100", interval="1d", df=df))

            resp2 = client.get("/api/tickers/THYAO?tf=D&bars=120")
            assert resp2.status_code == 503
            assert resp2.headers.get("retry-after") == "5"
        finally:
            FETCH_LOCK.release()


def test_cold_outage_fails_job_and_saves_no_scan(
    tmp_path: Path,
    synthetic_universe: Universe,
) -> None:
    store = HistoryStore(tmp_path / "hist.sqlite")
    cache = DiskBarCache(tmp_path / "cache")

    class _OutageProvider:
        def fetch_batch(
            self,
            symbols: list[str],
            *,
            interval: str = "1d",
            start: str | None = None,
            end: str | None = None,
        ) -> dict[str, Bars]:
            raise ProviderUnavailableError("Yahoo Finance cookie timeout (outage)")

    class _OutageScanner(RegimeScanner):
        def run(self, config: ScanConfig | None = None, **kwargs: Any) -> Any:
            cfg = replace(config or ScanConfig(), symbols=synthetic_universe.symbols)
            return super().run(cfg, **kwargs)

    cached_outage = CachedDataProvider(_OutageProvider(), cache=cache)
    app = create_app(
        scanner_factory=lambda: _OutageScanner(provider=cached_outage, store=store, cache=cache),
        store=store,
        cache=cache,
        universe=synthetic_universe,
    )

    with TestClient(app) as client:
        r_post = client.post("/api/scans", json={"timeframes": ["D"], "n_boot": 99})
        assert r_post.status_code == 202
        final = _poll_until_done(client, r_post.json()["job_id"])

        assert final["state"] == "failed"
        assert final["scan_id"] is None
        assert final["error"] is not None
        assert "timeout" in final["error"].lower() or "outage" in final["error"].lower()
        assert store.latest_scan() is None
        assert client.get("/api/results").status_code == 204


def test_cold_fast_empty_ticker_returns_503(
    tmp_path: Path,
    synthetic_universe: Universe,
) -> None:
    store = HistoryStore(tmp_path / "hist.sqlite")
    cache = DiskBarCache(tmp_path / "cache")

    class _EmptyProvider:
        def fetch_batch(
            self,
            symbols: list[str],
            *,
            interval: str = "1d",
            start: str | None = None,
            end: str | None = None,
        ) -> dict[str, Bars]:
            return {}

    cached_empty = CachedDataProvider(_EmptyProvider(), cache=cache)
    app = create_app(
        scanner_factory=lambda: RegimeScanner(provider=cached_empty, store=store, cache=cache),
        store=store,
        cache=cache,
        universe=synthetic_universe,
    )

    with TestClient(app) as client:
        # Completely cold cache + fast empty upstream (<5 symbols) -> 503
        resp = client.get("/api/tickers/THYAO?tf=D&bars=120")
        assert resp.status_code == 503
        assert resp.headers.get("retry-after") == "5"

        # Warm XU100 benchmark + cold THYAO + fast empty upstream -> still 503
        dates = pd.bdate_range("2024-01-02", periods=300)
        df = pd.DataFrame({"Close": np.linspace(100.0, 120.0, len(dates))}, index=dates)
        cache.save(Bars(symbol="XU100", interval="1d", df=df))

        resp2 = client.get("/api/tickers/THYAO?tf=D&bars=120")
        assert resp2.status_code == 503
        assert resp2.headers.get("retry-after") == "5"


def test_cold_fast_empty_small_scan_fails_and_saves_no_scan(
    tmp_path: Path,
    synthetic_universe: Universe,
) -> None:
    store = HistoryStore(tmp_path / "hist.sqlite")
    cache = DiskBarCache(tmp_path / "cache")

    class _EmptyProvider:
        def fetch_batch(
            self,
            symbols: list[str],
            *,
            interval: str = "1d",
            start: str | None = None,
            end: str | None = None,
        ) -> dict[str, Bars]:
            return {}

    class _SmallScanScanner(RegimeScanner):
        def run(self, config: ScanConfig | None = None, **kwargs: Any) -> Any:
            # <5 symbols simulates a small sector scan where Yahoo fast-empty does not trip
            cfg = replace(config or ScanConfig(), symbols=("THYAO", "GARAN"))
            return super().run(cfg, **kwargs)

    cached_empty = CachedDataProvider(_EmptyProvider(), cache=cache)
    app = create_app(
        scanner_factory=lambda: _SmallScanScanner(provider=cached_empty, store=store, cache=cache),
        store=store,
        cache=cache,
        universe=synthetic_universe,
    )

    with TestClient(app) as client:
        r_post = client.post("/api/scans", json={"timeframes": ["D"], "n_boot": 99})
        assert r_post.status_code == 202
        final = _poll_until_done(client, r_post.json()["job_id"])

        assert final["state"] == "failed"
        assert final["scan_id"] is None
        assert final["error"] is not None
        assert "no bars" in final["error"].lower()
        assert store.latest_scan() is None
        assert client.get("/api/results").status_code == 204
