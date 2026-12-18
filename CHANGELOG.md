# Changelog

## [0.2.0] - 2026-12-18

### Added
- **Obsidian Desk Local Web Dashboard (`bist-hurst serve`)**: FastAPI (`127.0.0.1`, no CORS, TrustedHost, CSRF, strict CSP `style-src 'self'`, zero external requests) + zero-build Vanilla ESM + vendored `uPlot v1.6.31` (SHA-256 verified).
- **Tab 1 (`EQS SCREENER`)**: Dual-TF (`D` & `W`) high-density `24px` table with 72px inline SVG `95% CI` whiskers, 3-pip estimator agreement, `NO_MEMORY` cutoff divider, sector/3-3/DQ filters, and resizable Split Inspector (`uPlot` rolling `H*(t) ± 1.96σ0` + Schmitt hysteresis ribbon + SVG log-log `F(s) vs s`).
- **Tab 2 (`MAP & VOLCANO`)**: Squarified BIST Sector Treemap (Main → Sub → Ticker), Cross-Sectional Volcano Plot (`|z_dfa|` / `-log10(p_used)` toggle with BH-FDR threshold), and Top-25 CI Forest Plot.
- **Tab 3 (`TRANSITIONS`)**: Bar-dated SQLite Schmitt transitions + DQ Quarantine Audit panel.
- Global `/` / `Ctrl+K` command bar, full keyboard map (`↑/↓`, `1/2/3`, `A/F/Q/S/L/C/Y`, `Shift+S`, `?`), and `G` (`GRAB`) JSON/PNG/standalone-SVG export.
- Scanner cooperative cancellation (`ScanCancelledError`), `progress_cb`, `TickerProfile.estimates`, `HistoryStore.load_scan/latest_scan/list_transitions`, and Windows thread-safe `DiskBarCache.save()`.

## [0.1.0] - 2026-12-18

### Added
- Clean `src/bist_hurst_regime` package architecture (`pyproject.toml`, MIT license, GitHub Actions CI).
- Pure-NumPy vectorized **DFA-1** (forward + backward), exact **Anis–Lloyd (1976) R/S** (`ddof=0`), and demeaned **GHE ($q=1,2$)**.
- Precomputed deterministic Gaussian null tables (`_null_tables.json`) + ticker-level Rademacher **Wild bootstrap** + **Benjamini–Hochberg FDR**.
- Stateless deterministic **Schmitt-trigger hysteresis** replay over closed BIST bars (`Europe/Istanbul`).
- Official Borsa İstanbul **XU100 / XU050 / XU030** constituent universe (`scripts/update_universe.py`) with official BIST sector codes and staleness checks.
- Batch `YahooDataProvider` (single-threaded outer loop, exponential backoff, SHA-256 clone-integrity guard), `CSVDataProvider`, incremental disk cache with corporate-action splice protection, and BIST-aware DQ gate.
- `bist-hurst` CLI (`scan`, `ticker`, `estimate`, `validate`, `universe`) and SQLite audit history store.
- Exact Davies–Harte synthetic validation benchmark suite (`bist-hurst validate`).

### Changed
- Archived legacy `BIST100HurstEx` codebase under git tag `legacy-v3`.
- Removed minute bars (`1m`–`30m`), cross-session resamples (`4H`, `6H`, `12H`, `3D`), fake liquidity tiers, and fake yfinance sector mappings.
