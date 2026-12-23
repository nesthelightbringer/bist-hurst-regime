# Changelog

All notable changes to `bist-hurst-regime` are documented in this file.

## [Unreleased]

## [0.2.1] - 2026-12-23

### Fixed
- **#7 — Live Yahoo data came back empty when Yahoo held the first request of a session for ~20 s:** raised the `YahooDataProvider` defaults to `timeout=30.0` and `chunk_deadline=90.0` (previously 5 s and 30 s), and `batch_size=120` (previously 20) so XU100 pays that wait once instead of six times. During a real outage a scan now takes longer to give up; `CANCEL` still takes effect within 1 s.
- **#8 — HTTP 429 was reported as "no data":** `yf.download` only logs rate limits, so they are now detected and raised as `ProviderRateLimitedError` without retrying. Symbols that did arrive are kept.

### Changed
- **#9 — Scans no longer produce signals from out-of-date cached bars.** If a refresh fails and the cache may miss the last closed session, affected symbols are skipped as `stale_data`, and the scan fails if none are left. Pass `--allow-stale` (`ScanConfig.allow_stale`) for the old behaviour. The dashboard ticker view still shows cached bars while a scan holds the fetch lock.

## [0.2.0] - 2026-12-22

### Added
- **#4 — Short-range vs. long-range memory diagnostics (pure NumPy, zero SciPy):**
  - Added **Lo (1991) modified R/S** (`core/lo_rs.py`: `LoRSResult`, `lo_range_cdf`, `lo_range_sf`, `andrews_ar1_lag`, `estimate_lo_rs`, `lo_rs_batch`) with Bartlett-kernel long-run variance, Andrews AR(1) lag selection using $|\hat{\rho}_1|$ capped at $\lfloor N/10 \rfloor$, degenerate-variance guard, and dual Jacobi theta CDF/SF evaluation across the entire domain.
  - Added **GPH log-periodogram** and **Robinson (1995) Local Whittle** semiparametric estimators (`core/spectral.py`: `SpectralResult`, `periodogram`, `estimate_gph`, `estimate_local_whittle`, `gph_batch`, `local_whittle_batch`) using exact score bisection for Local Whittle and finite-sample standard errors for well-calibrated CIs and p-values.
  - Added the Monte Carlo memory validation suite (`validation.py`: `MemoryValidationRow`, `run_memory_validation`, `format_memory_validation_markdown`) and CLI `bist-hurst validate --suite {core,memory}` plus `bist-hurst estimate --diagnostics` (emitting strict JSON `null` for non-finite values).
- **#3 — VİOP single-stock futures support (`bist_hurst_regime.viop`, offline BYOD CSV):**
  - Added contract schema & loader (`viop/contracts.py`: `ContractDataError`, `FuturesContractSpec`, `FuturesContractBars`, `load_contracts`) supporting both single multi-contract CSVs and directories of per-contract CSVs with strict ISO date parsing and `(Underlying, Expiry)` disambiguation.
  - Added continuous-contract roll engine (`viop/continuous.py`: `RollRule`, `RollEvent`, `ContinuousContract`, `build_continuous`, `continuous_log_returns`) supporting `days_before_expiry` and `volume_oi_crossover` rules, `ratio`/`difference`/`none` adjustments, early-termination calendar guard, and explicit `MissingRollOverlapError`, `NonPositivePriceError`, and `UnadjustedRollError` guards.
  - Added VİOP-specific Data Quality gate (`viop/quality.py`: `ViopQualityReport`, `assess_viop_quality`) detecting `expired_contract`, `missing_roll_overlap`, `illiquid_front_month` (held segments only), `unadjusted_roll_jump` (by exact return identity), and `liquidity_unknown`.
  - Added spot–futures Hurst divergence (`viop/divergence.py`: `PairedBootstrapResult`, `SpotFuturesDivergence`, `paired_block_bootstrap_delta`, `estimate_divergence`) using date-aligned price joins, exact $\mu_0(N)$ cancellation ($\Delta \hat{H}^* = \hat{\alpha}_{\text{fut}} - \hat{\alpha}_{\text{spot}}$), paired circular moving-block bootstrap with centred symmetric CI ($p \le 0.05 \iff 0 \notin \text{CI}_{95}$), and raw held-futures basis diagnostics (`spot_raw` supported).
  - Added synthetic multi-contract VİOP generator (`viop/synthetic.py`: `SyntheticViop`, `generate_synthetic_viop`), CLI subcommands `bist-hurst viop roll` and `bist-hurst viop divergence`, and comprehensive user documentation in `docs/viop.md`.

### Changed
- Updated `README.md`, `README.tr.md`, `docs/methodology.md`, and `docs/validation.md` for `v0.2.0` (including bumping the release tag install example to `@v0.2.0` and documenting empirical Monte Carlo limits).

## [0.1.2] - 2026-12-22

### Added
- **#6 — Automatic BIST index constituent updates on quarterly reviews and interim changes:**
  - Added an offline-first universe loader and validated user-local cache (`universe/loader.py`, `universe/updater.py`): `load_universe()` never accesses the network, prefers the newer valid table between packaged data and the local cache (`BIST_HURST_UNIVERSE_DIR` or platform cache directory), rejects corrupt/partial/hash-mismatched/far-future (>21 days) local tables, and writes LF-only CSV+JSON files atomically with Windows `PermissionError` retries.
  - Added automatic scan-time refresh (`scanner/scan.py`) when a new calendar quarter starts or the active list is at least 30 days old, bounded to ~8 s with cooperative 1 s cancellation (`fetch_control`), a 24-hour failure cooldown with non-fatal scan warnings, and strict opt-out for custom providers, custom symbols, custom universe files, and injected clocks.
  - Added `bist-hurst universe update [--force]` (works from both git and wheel installs and reports added/removed tickers, sector changes, and notices), `bist-hurst universe check --json` (exposing `as_of`, `period`, `source_origin`, integrity errors, counts, `stale_warning`, and `refresh_due`), and `bist-hurst scan --no-universe-update`.
  - Updated the Obsidian Desk web API and UI (`web/api.py`, `web/static/js/app.js`, `web/static/js/topbar.js`) with a lock-protected live universe holder that picks up refreshed constituents without a server restart, keys the ticker cache on `as_of`, adds `source_origin` and `refresh_due` to `GET /api/universe`, and renders universe origin plus a `UNIVERSE STALE` badge.
  - Added `.github/workflows/update-universe.yml` to check Borsa İstanbul during quarterly review windows (`Jan/Apr/Jul/Oct 1–5`) and monthly interim checks (`15th`), run the full offline test suite, and open or update one PR from `automation/universe-update` only when constituents, names, sectors, or the quarter change.

### Fixed
- **#6 — Dead BIST sub-sector mappings and CSV line endings:** Replaced obsolete sector codes (`XILET` → `XILTM` for `TCELL`/`TTKOM`, `XARAC` → `XAKUR` for `ISMEN`), added `XGSYO` and `XYORT`, preserved previous sector assignments with notices when upstream codes are unknown or renamed, and forced LF line endings in generated universe CSVs.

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
