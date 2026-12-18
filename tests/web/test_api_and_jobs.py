"""API, scan job lifecycle, XSS fixture, store roundtrip, and cache concurrency tests."""

from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from bist_hurst_regime.core.null import lookup_gaussian_null
from bist_hurst_regime.data.cache import DiskBarCache
from bist_hurst_regime.data.csv_provider import CSVDataProvider
from bist_hurst_regime.data.provider import Bars
from bist_hurst_regime.scanner import HistoryStore, RegimeScanner, ScanConfig
from bist_hurst_regime.universe import Universe, UniverseConstituent
from bist_hurst_regime.web import create_app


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
