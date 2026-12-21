# Changelog

All notable changes to `bist-hurst-regime` are documented in this file.

## [Unreleased]

### Planned (v0.2)
- VİOP single-stock futures support (continuous-contract roll handling, expiry-aware DQ gate, spot–futures H* divergence).
- Short-range vs. long-range memory separation (Lo modified R/S and Local Whittle / GPH estimators).

## [0.1.1] - 2026-12-21

### Fixed
- **#1 — Market data fetch hang, repeated post-2020 IPO re-downloads, and unresponsive scan cancellation:**
  - Added per-call HTTP timeout (`timeout=5.0`), single-lane worker thread with hard chunk deadline (`chunk_deadline=30.0`), and lock-protected `CircuitBreaker` (`cooldown_s=60.0`) in `YahooDataProvider` so Yahoo cookie/crumb outages fail fast without overlapping `yfinance` calls.
  - Added cooperative `ContextVar` fetch cancellation hook (`data/fetch_control.py`) with `interruptible_sleep` so `CANCEL` takes effect within 1 s during downloads, retry backoffs, or `FETCH_LOCK` waits, and wired `JobStore.shutdown()` to signal cancellation to the active job.
  - Added sidecar cache coverage metadata (`{SYM}_{iv}.meta.json`) in `DiskBarCache`/`CachedDataProvider` so post-2020 IPO symbols are not re-downloaded on every scan, splice re-fetches preserve long cached histories with a daily shrink guard, and upstream outages fall back cleanly to unmerged cached bars with `stale_cache` warnings (failing cleanly on cold-cache outages without saving an empty scan).
  - Updated `GET /api/tickers/{sym}` to fall back to offline cached bars when `FETCH_LOCK` is held by a running scan (skipping LRU caching for stale/offline responses and returning HTTP `503` with `Retry-After: 5` on cold cache misses), and appended scan-level warnings to the Obsidian Desk status bar on scan completion.
- **#5 — Post-close scans reusing intraday bars as the daily close:**
  - Recorded `fetched_at` timestamps in cache metadata so daily bars cached before the `18:15 IST` BIST close cutoff are refreshed once by the first post-close scan, and ignored the potentially partial last cached bar during corporate-action splice checks (unless it is the sole overlap bar).

### Changed
- **#2 — Live CI status badges:** Replaced the static hardcoded-count CI badge in `README.md` (and added the matching badge in `README.tr.md`) with the live GitHub Actions workflow status badge for `ci.yml` on `main`.

## [0.1.0] - 2026-12-18

### Added
- Clean `src/bist_hurst_regime` package architecture (`pyproject.toml`, MIT license, offline GitHub Actions CI across Python 3.10–3.13).
- Pure-NumPy vectorized **DFA-1** (forward + backward segmentation), exact **Anis–Lloyd (1976) R/S** (`ddof=0`), and demeaned **GHE ($q=1,2$)**.
- Precomputed deterministic Gaussian null tables (`_null_tables.json`) + ticker-level Rademacher **Wild bootstrap** + **Benjamini–Hochberg FDR** ($q=0.10$).
- Stateless deterministic **Schmitt-trigger hysteresis** replay over closed BIST bars (`Europe/Istanbul`, `18:15 IST` daily cutoff).
- Official Borsa İstanbul **XU100 / XU050 / XU030** constituent universe (`scripts/update_universe.py`) with official main/sub sector codes and >100-day staleness warnings.
- Batch `YahooDataProvider` (single-threaded outer loop, exponential backoff, SHA-256 clone-integrity guard), `CSVDataProvider`, Windows thread-safe incremental disk cache with corporate-action splice protection, and BIST-aware DQ gate (`±20%` pre-2020-03-13 / `±10%` post-2020-03-13).
- `bist-hurst` CLI (`scan`, `ticker`, `estimate`, `validate`, `universe`, `serve`) and SQLite audit history store.
- Exact Davies–Harte synthetic validation benchmark suite (`bist-hurst validate`).
- **Obsidian Desk Local Web Dashboard (`bist-hurst serve`)**: FastAPI (`127.0.0.1`, no CORS, `TrustedHostMiddleware`, CSRF protection, strict CSP `style-src 'self'`, zero external requests) + zero-build Vanilla ESM + vendored `uPlot v1.6.31` (SHA-256 verified), featuring `EQS SCREENER` + Split Inspector, `MAP & VOLCANO` + Top-25 Forest Plot, `TRANSITIONS` + DQ Quarantine, `/` command bar, and `G` (`GRAB`) JSON/PNG/standalone-SVG export.
