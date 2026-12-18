# Changelog

All notable changes to `bist-hurst-regime` are documented in this file.

## [Unreleased]

### Planned (v0.2)
- VİOP single-stock futures support (continuous-contract roll handling, expiry-aware DQ gate, spot–futures H* divergence).
- Short-range vs. long-range memory separation (Lo modified R/S and Local Whittle / GPH estimators).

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
