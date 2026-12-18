# Changelog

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
