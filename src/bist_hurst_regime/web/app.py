"""FastAPI application factory with strict local security middleware."""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from fastapi import FastAPI, Request, Response
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

from ..data.cache import DiskBarCache
from ..scanner.scan import RegimeScanner
from ..scanner.store import HistoryStore
from ..universe.loader import Universe
from .api import build_api_router

STATIC_DIR = Path(__file__).resolve().parent / "static"

CSP_POLICY = (
    "default-src 'self'; "
    "script-src 'self'; "
    "style-src 'self'; "
    "img-src 'self' data: blob:; "
    "connect-src 'self'; "
    "object-src 'none'; "
    "base-uri 'none'; "
    "frame-ancestors 'none'"
)


def create_app(
    *,
    scanner_factory: Callable[[], RegimeScanner] | None = None,
    store: HistoryStore | None = None,
    cache: DiskBarCache | None = None,
    universe: Universe | None = None,
    allow_remote: bool = False,
) -> FastAPI:
    """Create the local Obsidian Desk FastAPI application (no CORS, strict CSP/CSRF)."""
    bar_cache = cache or DiskBarCache()
    hist_store = store or HistoryStore()

    def _default_factory() -> RegimeScanner:
        return RegimeScanner(store=hist_store, cache=bar_cache)

    factory = scanner_factory or _default_factory

    api_router, job_store = build_api_router(
        scanner_factory=factory,
        store=hist_store,
        cache=bar_cache,
        universe=universe,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        yield
        job_store.shutdown()

    app = FastAPI(
        title="bist-hurst-regime",
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
        lifespan=lifespan,
    )

    # DNS-rebinding protection (local-only by default; testserver allowed for Starlette TestClient)
    if not allow_remote:
        app.add_middleware(
            TrustedHostMiddleware,
            allowed_hosts=["127.0.0.1", "localhost", "[::1]", "testserver"],
        )

    @app.middleware("http")
    async def security_middleware(
        request: Request,
        call_next: Callable[[Request], Any],
    ) -> Response:
        # CSRF defense for state-mutating endpoints
        if request.method in ("POST", "DELETE", "PUT", "PATCH"):
            origin = request.headers.get("origin")
            if origin is not None:
                parsed = urlparse(origin)
                req_host = (request.headers.get("host") or "").split(":")[0].lower()
                orig_host = (parsed.hostname or "").lower()
                if not orig_host or orig_host != req_host:
                    return JSONResponse(
                        status_code=403,
                        content={"detail": "Cross-origin state-mutating request forbidden"},
                    )
            if request.method == "POST":
                ctype = (request.headers.get("content-type") or "").split(";")[0].strip().lower()
                if ctype != "application/json":
                    return JSONResponse(
                        status_code=415,
                        content={"detail": "Content-Type must be application/json"},
                    )

        response: Response = await call_next(request)
        response.headers["Content-Security-Policy"] = CSP_POLICY
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        # Explicitly never emit CORS headers
        return response

    app.include_router(api_router)

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/")
    def serve_index() -> Response:
        index_path = STATIC_DIR / "index.html"
        if not index_path.exists():
            return JSONResponse(
                status_code=503,
                content={"detail": "Static assets not found"},
            )
        return FileResponse(index_path, media_type="text/html; charset=utf-8")

    return app
