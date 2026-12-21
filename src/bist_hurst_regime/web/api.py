"""FastAPI REST router for /api/* endpoints."""

from __future__ import annotations

import re
import threading
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from typing import Any

from fastapi import APIRouter, HTTPException, Query, Response, status

from ..data.cache import DiskBarCache
from ..data.provider import ProviderUnavailableError, normalize_bist_symbol
from ..scanner.config import ScanConfig
from ..scanner.scan import RegimeScanner
from ..scanner.store import HistoryStore
from ..universe.loader import (
    BENCHMARK_SYMBOL,
    Universe,
    load_universe,
    needs_universe_refresh,
    universe_cache_dir,
)
from .jobs import FETCH_LOCK, JobStore
from .market import read_cached_market_snapshot
from .schemas import ScanRequest, TimeframeEnum
from .serialize import build_results_payload, build_ticker_payload, json_safe

_SYMBOL_RE = re.compile(r"^[A-Za-z0-9]{2,6}(\.IS)?$")


class _TickerLRUCache:
    """Thread-safe LRU(64) cache for /api/tickers/{sym} payloads."""

    def __init__(self, maxsize: int = 64) -> None:
        self._maxsize = maxsize
        self._lock = threading.Lock()
        self._data: OrderedDict[tuple[object, ...], dict[str, Any]] = OrderedDict()

    def get(self, key: tuple[object, ...]) -> dict[str, Any] | None:
        with self._lock:
            val = self._data.get(key)
            if val is not None:
                self._data.move_to_end(key)
            return val

    def set(self, key: tuple[object, ...], value: dict[str, Any]) -> None:
        with self._lock:
            self._data[key] = value
            self._data.move_to_end(key)
            while len(self._data) > self._maxsize:
                self._data.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._data.clear()


@dataclass(frozen=True)
class _UniverseSnapshot:
    """Immutable per-request view of the active universe and derived allowlists."""

    universe: Universe
    allowed_symbols: frozenset[str]
    allowed_sectors: frozenset[str]
    refresh_due: bool


def _today() -> date:
    return date.today()


def _build_snapshot(uni: Universe, *, today: date) -> _UniverseSnapshot:
    allowed_symbols = frozenset(uni.symbols) | {BENCHMARK_SYMBOL}
    allowed_sectors = frozenset(
        s
        for c in uni.constituents
        for s in (c.main_sector, c.sub_sector)
        if s
    )
    refresh_due = needs_universe_refresh({"as_of": uni.as_of}, today)
    return _UniverseSnapshot(
        universe=uni,
        allowed_symbols=allowed_symbols,
        allowed_sectors=allowed_sectors,
        refresh_due=refresh_due,
    )


def _local_metadata_signature(today: date) -> tuple[date, str, int | None, int | None, int | None]:
    meta_path = universe_cache_dir() / "metadata.json"
    try:
        st = meta_path.stat()
        return (today, str(meta_path), st.st_mtime_ns, st.st_size, st.st_ino)
    except OSError:
        return (today, str(meta_path), None, None, None)


class _UniverseHolder:
    """Lock-protected holder that reloads the active universe when local metadata or date changes."""

    def __init__(self, pinned: Universe | None = None) -> None:
        self._lock = threading.Lock()
        self._pinned = pinned
        self._key: tuple[object, ...] | None = None
        self._snapshot: _UniverseSnapshot | None = None
        if pinned is not None:
            today = _today()
            self._snapshot = _build_snapshot(pinned, today=today)
            self._key = ("pinned", today)

    def current(self) -> _UniverseSnapshot:
        today = _today()
        if self._pinned is not None:
            key: tuple[object, ...] = ("pinned", today)
            with self._lock:
                if self._snapshot is not None and self._key == key:
                    return self._snapshot
                snap = _build_snapshot(self._pinned, today=today)
                self._snapshot = snap
                self._key = key
                return snap

        sig = _local_metadata_signature(today)
        with self._lock:
            if self._snapshot is not None and self._key == sig:
                return self._snapshot
            sig_locked = _local_metadata_signature(today)
            if self._snapshot is not None and self._key == sig_locked:
                return self._snapshot
            uni = load_universe("XU100", today=today)
            snap = _build_snapshot(uni, today=today)
            self._snapshot = snap
            self._key = sig_locked
            return snap


def build_api_router(
    *,
    scanner_factory: Callable[[], RegimeScanner],
    store: HistoryStore,
    cache: DiskBarCache,
    universe: Universe | None = None,
) -> tuple[APIRouter, JobStore]:
    """Create the ``/api`` router and its backing ``JobStore``."""
    router = APIRouter(prefix="/api")
    universe_holder = _UniverseHolder(pinned=universe)

    ticker_cache = _TickerLRUCache(maxsize=64)
    job_store = JobStore(
        scanner_factory=scanner_factory,
        on_scan_complete=ticker_cache.clear,
    )

    @router.get("/universe")
    def get_universe() -> dict[str, Any]:
        snap = universe_holder.current()
        uni = snap.universe
        sectors: dict[str, dict[str, list[str]]] = {}
        for c in uni.constituents:
            m = c.main_sector or "OTHER"
            sub = c.sub_sector or "OTHER"
            sectors.setdefault(m, {}).setdefault(sub, []).append(c.symbol)
        return json_safe(  # type: ignore[no-any-return]
            {
                "name": uni.name,
                "as_of": uni.as_of,
                "period": uni.period,
                "benchmark": uni.benchmark,
                "source_origin": uni.source_origin,
                "stale_warning": uni.stale_warning,
                "refresh_due": snap.refresh_due,
                "sectors": sectors,
                "constituents": [
                    {
                        "symbol": c.symbol,
                        "name": c.name,
                        "main_sector": c.main_sector,
                        "sub_sector": c.sub_sector,
                        "xu030": c.xu030,
                        "xu050": c.xu050,
                        "xu100": c.xu100,
                    }
                    for c in uni.constituents
                ],
            }
        )

    @router.get("/results")
    def get_results(
        scan_id: str = Query(default="latest", max_length=64),
    ) -> Any:
        result = store.latest_scan() if scan_id == "latest" else store.load_scan(scan_id)
        if result is None:
            return Response(status_code=status.HTTP_204_NO_CONTENT)
        snap = universe_holder.current()
        market = read_cached_market_snapshot(cache)
        return build_results_payload(result, universe=snap.universe, market=market)

    @router.get("/history")
    def get_history(
        limit: int = Query(default=50, ge=1, le=500),
        symbol: str | None = Query(default=None, max_length=12),
    ) -> dict[str, Any]:
        norm_sym: str | None = None
        if symbol is not None:
            if not _SYMBOL_RE.match(symbol):
                raise HTTPException(status_code=422, detail="Invalid symbol format")
            snap = universe_holder.current()
            norm_sym = normalize_bist_symbol(symbol)
            if norm_sym not in snap.allowed_symbols:
                raise HTTPException(status_code=404, detail=f"Symbol '{norm_sym}' not in universe")

        scans = store.list_scans(limit=limit)
        transitions = store.list_transitions(limit=limit, symbol=norm_sym)
        return json_safe({"scans": scans, "transitions": transitions})  # type: ignore[no-any-return]

    @router.post("/scans", status_code=status.HTTP_202_ACCEPTED)
    def start_scan(req: ScanRequest) -> dict[str, Any]:
        sector_val: str | None = None
        if req.sector is not None and req.sector.strip():
            snap = universe_holder.current()
            sec = req.sector.strip().upper()
            if sec not in snap.allowed_sectors:
                raise HTTPException(status_code=422, detail=f"Unknown BIST sector '{sec}'")
            sector_val = sec

        cfg = ScanConfig(
            index=req.index,
            sector=sector_val,
            timeframes=tuple(tf.value for tf in req.timeframes),
            window_override=req.window,
            null_mode=req.null_mode,
            n_boot=req.n_boot,
            allow_experimental=req.experimental,
            use_cache=True,
            save_history=True,
        )
        job_id, running_id = job_store.submit(cfg)
        if job_id is None:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail={"error": "Scan already running", "job_id": running_id},
            )
        return {"job_id": job_id, "state": "queued"}

    @router.get("/scans/{job_id}")
    def get_scan_job(job_id: str) -> dict[str, Any]:
        if not re.match(r"^[a-f0-9]{6,32}$", job_id):
            raise HTTPException(status_code=422, detail="Invalid job_id")
        st = job_store.get(job_id)
        if st is None:
            raise HTTPException(status_code=404, detail="Job not found")
        return json_safe(st)  # type: ignore[no-any-return]

    @router.delete("/scans/{job_id}")
    def cancel_scan_job(job_id: str) -> dict[str, Any]:
        if not re.match(r"^[a-f0-9]{6,32}$", job_id):
            raise HTTPException(status_code=422, detail="Invalid job_id")
        st = job_store.cancel(job_id)
        if st is None:
            raise HTTPException(status_code=404, detail="Job not found")
        return json_safe(st)  # type: ignore[no-any-return]

    @router.get("/tickers/{sym}")
    def get_ticker(
        sym: str,
        tf: str = Query(default="D,W,M", max_length=20),
        bars: int = Query(default=500, ge=30, le=2000),
        experimental: bool = Query(default=False),
        null_mode: str = Query(default="wild", pattern="^(wild|gaussian)$"),
    ) -> dict[str, Any]:
        if not _SYMBOL_RE.match(sym):
            raise HTTPException(status_code=422, detail="Invalid ticker symbol format")
        snap = universe_holder.current()
        norm_sym = normalize_bist_symbol(sym)
        if norm_sym not in snap.allowed_symbols:
            raise HTTPException(status_code=404, detail=f"Symbol '{norm_sym}' not in universe")

        raw_tfs = [t.strip().upper() for t in tf.split(",") if t.strip()]
        if not raw_tfs:
            raise HTTPException(status_code=422, detail="At least one timeframe is required")
        valid_tf_values = {e.value for e in TimeframeEnum}
        for t in raw_tfs:
            if t not in valid_tf_values:
                raise HTTPException(status_code=422, detail=f"Invalid timeframe '{t}'")
            if t == "1H" and not experimental:
                raise HTTPException(status_code=422, detail="Timeframe '1H' requires experimental=true")

        tf_tuple = tuple(dict.fromkeys(raw_tfs))
        latest = store.latest_scan()
        scan_anchor = latest.scan_id if latest is not None else "none"
        cache_key = (
            norm_sym,
            tf_tuple,
            bars,
            experimental,
            null_mode,
            scan_anchor,
            snap.universe.as_of,
        )
        cached = ticker_cache.get(cache_key)
        if cached is not None:
            return cached

        cfg = ScanConfig(
            timeframes=tf_tuple,
            null_mode=null_mode,
            n_boot=199,
            allow_experimental=experimental,
            use_cache=True,
            save_history=False,
        )
        scanner = scanner_factory()
        locked = FETCH_LOCK.acquire(timeout=1.0)
        try:
            profile = scanner.analyze_ticker(
                norm_sym,
                timeframes=tf_tuple,
                config=cfg,
                tail_bars=bars,
                offline=not locked,
            )
        except ProviderUnavailableError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Market data temporarily unavailable",
                headers={"Retry-After": "5"},
            ) from exc
        finally:
            if locked:
                FETCH_LOCK.release()

        payload = build_ticker_payload(profile, universe=snap.universe)
        if locked and not profile.warnings:
            ticker_cache.set(cache_key, payload)
        return payload

    return router, job_store
