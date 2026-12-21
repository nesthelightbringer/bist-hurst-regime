"""Web API tests for live universe reloading, metadata fields, pinning, and ticker cache keys."""

from __future__ import annotations

import time
from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from bist_hurst_regime.data.cache import DiskBarCache
from bist_hurst_regime.data.csv_provider import CSVDataProvider
from bist_hurst_regime.scanner import HistoryStore, RegimeScanner, ScanConfig
from bist_hurst_regime.synthetic import generate_fgn, generate_gbm_returns, returns_to_prices
from bist_hurst_regime.universe.loader import (
    TABLE_SCHEMA,
    UNIVERSE_DIR_ENV,
    Universe,
    UniverseConstituent,
    UniverseTable,
    read_packaged_table,
    universe_cache_dir,
)
from bist_hurst_regime.universe.updater import write_table
from bist_hurst_regime.web import create_app


def _seed_csv_provider(tmp_path: Path, symbols: tuple[str, ...]) -> CSVDataProvider:
    dates = pd.bdate_range("2022-01-03", periods=450)
    data_dir = tmp_path / "csvs"
    data_dir.mkdir(parents=True, exist_ok=True)
    for idx, sym in enumerate(symbols):
        if sym == "XU100":
            rets = generate_gbm_returns(len(dates) - 1, mu=0.0007, sigma=0.012, seed=500 + idx)
        else:
            rets = generate_fgn(len(dates) - 1, 0.72, seed=600 + idx) * 0.015 + 0.0004
        closes = returns_to_prices(rets, s0=100.0)
        df = pd.DataFrame(
            {
                "Date": dates,
                "Open": closes * 0.999,
                "High": closes * 1.01,
                "Low": closes * 0.99,
                "Close": closes,
                "Volume": [1_000_000.0] * len(dates),
            }
        )
        df.to_csv(data_dir / f"{sym}.csv", index=False)
    return CSVDataProvider(data_dir)


def _next_valid_as_of(pkg: UniverseTable, offset_days: int = 1) -> str:
    pkg_date = date.fromisoformat(str(pkg.meta["as_of"]))
    base = max(pkg_date, date.today())
    return (base + timedelta(days=offset_days)).isoformat()


def _swap_one_xu100_only_ticker(
    pkg: UniverseTable,
    *,
    new_symbol: str,
    new_name: str,
    new_sub_sector: str,
    new_as_of: str,
) -> UniverseTable:
    rows = list(pkg.rows)
    replaced = False
    for i, c in enumerate(rows):
        if c.xu100 and not c.xu050 and not c.xu030:
            rows[i] = UniverseConstituent(
                symbol=new_symbol,
                name=new_name,
                main_sector=c.main_sector or "XUSIN",
                sub_sector=new_sub_sector,
                xu030=False,
                xu050=False,
                xu100=True,
            )
            replaced = True
            break
    assert replaced, "Expected at least one XU100-only constituent in packaged table"
    meta = dict(pkg.meta)
    meta["as_of"] = new_as_of
    meta["schema"] = TABLE_SCHEMA
    return UniverseTable(rows=tuple(rows), meta=meta, origin="cached")


def _rename_constituent(
    pkg: UniverseTable,
    *,
    symbol: str,
    new_name: str,
    new_as_of: str,
) -> UniverseTable:
    rows = [
        replace(c, name=new_name) if c.symbol == symbol else c
        for c in pkg.rows
    ]
    meta = dict(pkg.meta)
    meta["as_of"] = new_as_of
    meta["schema"] = TABLE_SCHEMA
    return UniverseTable(rows=tuple(rows), meta=meta, origin="cached")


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


def test_universe_endpoint_exposes_source_origin_and_refresh_due(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(UNIVERSE_DIR_ENV, str(tmp_path / "uni_cache"))
    store = HistoryStore(tmp_path / "hist.sqlite")
    cache = DiskBarCache(tmp_path / "cache")

    app = create_app(
        scanner_factory=lambda: RegimeScanner(store=store, cache=cache),
        store=store,
        cache=cache,
    )
    with TestClient(app) as client:
        resp = client.get("/api/universe")
        assert resp.status_code == 200
        data = resp.json()
        assert data["source_origin"] == "packaged"
        assert isinstance(data["refresh_due"], bool)
        assert data["as_of"]
        assert len(data["constituents"]) == 100

        # Decision: POST /api/universe/refresh is intentionally not exposed
        r_refresh = client.post("/api/universe/refresh", json={})
        assert r_refresh.status_code in (404, 405)

    # Pinned stale universe -> refresh_due is True
    stale_uni = Universe(
        name="XU100",
        symbols=("THYAO",),
        constituents=(UniverseConstituent("THYAO", "THY", "XUHIZ", "XULAS", True, True, True),),
        as_of="2024-01-02",
        period="2024-Q1",
        source_url="test://stale",
        source_origin="custom",
    )
    stale_app = create_app(
        scanner_factory=lambda: RegimeScanner(store=store, cache=cache),
        store=store,
        cache=cache,
        universe=stale_uni,
    )
    with TestClient(stale_app) as client:
        d_stale = client.get("/api/universe").json()
        assert d_stale["source_origin"] == "custom"
        assert d_stale["refresh_due"] is True

    # Pinned fresh universe -> refresh_due is False
    fresh_uni = replace(stale_uni, as_of=date.today().isoformat(), source_origin="cached")
    fresh_app = create_app(
        scanner_factory=lambda: RegimeScanner(store=store, cache=cache),
        store=store,
        cache=cache,
        universe=fresh_uni,
    )
    with TestClient(fresh_app) as client:
        d_fresh = client.get("/api/universe").json()
        assert d_fresh["source_origin"] == "cached"
        assert d_fresh["refresh_due"] is False


def test_newly_added_ticker_and_sector_accepted_without_restart(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(UNIVERSE_DIR_ENV, str(tmp_path / "uni_cache"))
    store = HistoryStore(tmp_path / "hist.sqlite")
    cache = DiskBarCache(tmp_path / "cache")
    provider = _seed_csv_provider(tmp_path, ("NEWCO", "THYAO", "XU100"))

    class _SingleSymbolScanner(RegimeScanner):
        def run(self, config: ScanConfig | None = None, **kwargs: Any) -> Any:
            cfg = replace(config or ScanConfig(), symbols=("NEWCO",))
            return super().run(cfg, **kwargs)

    app = create_app(
        scanner_factory=lambda: _SingleSymbolScanner(provider=provider, store=store, cache=cache),
        store=store,
        cache=cache,
    )

    with TestClient(app) as client:
        # Before local cache update: NEWCO and XNEWC are rejected
        r_u0 = client.get("/api/universe")
        assert r_u0.status_code == 200
        assert r_u0.json()["source_origin"] == "packaged"
        assert all(c["symbol"] != "NEWCO" for c in r_u0.json()["constituents"])

        assert client.get("/api/tickers/NEWCO?tf=D&bars=120").status_code == 404
        assert client.get("/api/history?symbol=NEWCO").status_code == 404
        assert client.post("/api/scans", json={"sector": "XNEWC", "timeframes": ["D"], "n_boot": 99}).status_code == 422

        # Write updated local universe table (simulating CLI update or scan auto-refresh)
        pkg = read_packaged_table()
        new_as_of = _next_valid_as_of(pkg, offset_days=1)
        updated_table = _swap_one_xu100_only_ticker(
            pkg,
            new_symbol="NEWCO",
            new_name="NEWCO HOLDING",
            new_sub_sector="XNEWC",
            new_as_of=new_as_of,
        )
        write_table(universe_cache_dir(), updated_table)

        # Without restarting the app, all endpoints pick up NEWCO and XNEWC
        r_u1 = client.get("/api/universe")
        assert r_u1.status_code == 200
        u1 = r_u1.json()
        assert u1["source_origin"] == "cached"
        assert u1["as_of"] == new_as_of
        assert u1["refresh_due"] is False
        assert any(c["symbol"] == "NEWCO" and c["sub_sector"] == "XNEWC" for c in u1["constituents"])

        r_tk = client.get("/api/tickers/NEWCO?tf=D&bars=120")
        assert r_tk.status_code == 200
        tk = r_tk.json()
        assert tk["symbol"] == "NEWCO"
        assert tk["name"] == "NEWCO HOLDING"
        assert tk["sub_sector"] == "XNEWC"

        r_hist = client.get("/api/history?symbol=NEWCO")
        assert r_hist.status_code == 200

        r_scan = client.post("/api/scans", json={"sector": "XNEWC", "timeframes": ["D"], "n_boot": 99})
        assert r_scan.status_code == 202
        st = _poll_until_done(client, r_scan.json()["job_id"])
        assert st["state"] == "done"


def test_pinned_universe_stays_pinned_despite_local_cache_updates(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    synthetic_universe: Universe,
) -> None:
    monkeypatch.setenv(UNIVERSE_DIR_ENV, str(tmp_path / "uni_cache"))
    store = HistoryStore(tmp_path / "hist.sqlite")
    cache = DiskBarCache(tmp_path / "cache")

    app = create_app(
        scanner_factory=lambda: RegimeScanner(store=store, cache=cache),
        store=store,
        cache=cache,
        universe=synthetic_universe,
    )

    with TestClient(app) as client:
        pkg = read_packaged_table()
        new_as_of = _next_valid_as_of(pkg, offset_days=1)
        updated_table = _swap_one_xu100_only_ticker(
            pkg,
            new_symbol="NEWCO",
            new_name="NEWCO HOLDING",
            new_sub_sector="XNEWC",
            new_as_of=new_as_of,
        )
        write_table(universe_cache_dir(), updated_table)

        r_u = client.get("/api/universe")
        assert r_u.status_code == 200
        data = r_u.json()
        assert data["as_of"] == synthetic_universe.as_of
        assert [c["symbol"] for c in data["constituents"]] == list(synthetic_universe.symbols)

        assert client.get("/api/tickers/NEWCO?tf=D&bars=120").status_code == 404
        assert client.get("/api/history?symbol=NEWCO").status_code == 404


def test_ticker_cache_not_reused_across_as_of_values(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(UNIVERSE_DIR_ENV, str(tmp_path / "uni_cache"))
    store = HistoryStore(tmp_path / "hist.sqlite")
    cache = DiskBarCache(tmp_path / "cache")
    provider = _seed_csv_provider(tmp_path, ("THYAO", "XU100"))

    analyze_calls: list[str] = []

    class _CountingScanner(RegimeScanner):
        def analyze_ticker(self, symbol: str, **kwargs: Any) -> Any:
            analyze_calls.append(symbol)
            return super().analyze_ticker(symbol, **kwargs)

    app = create_app(
        scanner_factory=lambda: _CountingScanner(provider=provider, store=store, cache=cache),
        store=store,
        cache=cache,
    )

    pkg = read_packaged_table()
    as_of_1 = _next_valid_as_of(pkg, offset_days=1)
    as_of_2 = _next_valid_as_of(pkg, offset_days=2)

    with TestClient(app) as client:
        # 1. Packaged as_of -> miss, then hit
        r1 = client.get("/api/tickers/THYAO?tf=D&bars=120")
        assert r1.status_code == 200
        assert len(analyze_calls) == 1

        r2 = client.get("/api/tickers/THYAO?tf=D&bars=120")
        assert r2.status_code == 200
        assert len(analyze_calls) == 1

        # 2. Local universe updated to as_of_1 without running a scan -> LRU must miss
        table_v1 = _rename_constituent(
            pkg,
            symbol="THYAO",
            new_name="THYAO V1 NAME",
            new_as_of=as_of_1,
        )
        write_table(universe_cache_dir(), table_v1)

        r3 = client.get("/api/tickers/THYAO?tf=D&bars=120")
        assert r3.status_code == 200
        assert r3.json()["name"] == "THYAO V1 NAME"
        assert len(analyze_calls) == 2

        # Same as_of_1 -> cached again
        r4 = client.get("/api/tickers/THYAO?tf=D&bars=120")
        assert r4.status_code == 200
        assert r4.json()["name"] == "THYAO V1 NAME"
        assert len(analyze_calls) == 2

        # 3. Local universe updated again to as_of_2 -> LRU must miss again
        table_v2 = _rename_constituent(
            pkg,
            symbol="THYAO",
            new_name="THYAO V2 NAME",
            new_as_of=as_of_2,
        )
        write_table(universe_cache_dir(), table_v2)

        r5 = client.get("/api/tickers/THYAO?tf=D&bars=120")
        assert r5.status_code == 200
        assert r5.json()["name"] == "THYAO V2 NAME"
        assert len(analyze_calls) == 3
