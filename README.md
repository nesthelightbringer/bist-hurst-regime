# bist-hurst-regime

> Statistically calibrated Hurst exponent regime detection engine for **BIST100** equities (DFA-1, Anis–Lloyd R/S, GHE, Wild bootstrap, Benjamini–Hochberg FDR, and stateless Schmitt-trigger hysteresis).

[Türkçe Dokümantasyon](README.tr.md) · [Methodology](docs/methodology.md) · [Synthetic Validation](docs/validation.md)

---

## Why This Library Exists

Naive Hurst exponent scanners on short financial windows (e.g., classic R/S with $N=125$ and fixed `0.40 / 0.60` cutoffs) suffer from severe finite-sample upward bias ($E[\hat{H}_{\text{R/S}}] \approx 0.56\text{–}0.60$ on pure white noise), high standard error ($\sigma_{\hat{H}} \approx 0.08\text{–}0.11$), whipsaw transitions, and unadjusted corporate-action artifacts.

`bist-hurst-regime` fixes these systematically:

- **Three complementary pure-NumPy estimators** (no `scipy` dependency):
  - **Primary:** Vectorized **DFA-1** (1st-order Detrended Fluctuation Analysis) with forward + backward segmentation so recent bars are never dropped.
  - **Secondary:** **Anis–Lloyd (1976) bias-corrected R/S** using population standard deviation (`ddof=0`) and analytical $E[(R/S)_n]$.
  - **Diagnostic:** **Generalized Hurst Exponent (GHE, $q=1,2$)** computed on the demeaned log-price profile (immune to inflationary nominal drift).
- **Rigorous finite-sample calibration & uncertainty:**
  - Precomputed deterministic **Gaussian null tables** ($\mu_0(N), \sigma_0(N)$) giving bias-corrected $\hat{H}^*$, $z$-scores, and 95% confidence bands.
  - Ticker-level **Wild (Rademacher sign-flip) bootstrap** preserving volatility clustering and fat tails (`|r_t|`) while testing directional memory.
  - Cross-sectional **Benjamini–Hochberg FDR** ($q = 0.10$) across all scanned `(symbol, timeframe)` pairs.
- **Stateless Schmitt-trigger hysteresis:** Deterministically replayed over trailing closed BIST bars (`Europe/Istanbul`), preventing whipsaw flips and state-file drift.
- **Official BIST100 universe (`XU100`, `XU050`, `XU030`):** Packaged from Borsa İstanbul's official equity index constituent file with official BIST sector codes and staleness warnings.
- **BIST-aware Data Quality (DQ) gate & clone guard:** Drops unclosed intraday/daily/weekly bars, flags stale series and suspected unadjusted corporate actions (respecting the March 2020 `±20% → ±10%` BIST price limit change), and raises `DataIntegrityError` if any two symbols share hash-identical close series.

> **Statistical Reality Check:** At $N = 250$ daily returns, the null standard error of DFA-1 is $\sigma_0 \approx 0.079$. Most BIST100 equities most of the time will classify as `NO_MEMORY`. **That is the statistically correct outcome** — not a bug.

---

## Installation

```bash
pip install -e ".[yahoo,cli,web]"
```

Optional extras:
- `yahoo`: live OHLCV fetching via `yfinance` (single-threaded batch mode with retry and clone guard)
- `cli`: rich terminal tables via `rich`
- `web`: local **Obsidian Desk** web dashboard (`fastapi`, `uvicorn`, vendored `uPlot`, zero Node/CDN)
- `dev`: `pytest`, `ruff`, `mypy`, `httpx`, `build`

---

## 30-Second Quickstart

### CLI

```bash
# Verify official BIST100 / XU050 / XU030 universe integrity
bist-hurst universe check

# Run synthetic Monte Carlo validation benchmark
bist-hurst validate --quick

# Scan official BIST100 on Daily (N=250) and Weekly (N=156) closed bars
bist-hurst scan --index XU100 --tf D,W

# Scan only BIST banking sector inside XU100 and export CSV
bist-hurst scan --index XU100 --sector XBANK --tf D,W --out xbank.csv

# Multi-timeframe profile + rolling H* history for a single ticker
bist-hurst ticker THYAO --tf D,W,M --history

# Bring-your-own-data CSV estimation (no network required)
bist-hurst estimate --csv prices.csv --column Close

# Launch local Obsidian Desk web dashboard (127.0.0.1:8080, zero external requests)
bist-hurst serve
```

### Python API

```python
from bist_hurst_regime import RegimeScanner, ScanConfig, estimate_hurst
from bist_hurst_regime.synthetic import generate_fgn

# 1. Direct estimation on any 1-D price or return array
returns = generate_fgn(250, hurst=0.75, seed=42)
res = estimate_hurst(returns, is_returns=True, null_mode="wild")
print(f"H*={res.h_corrected:.3f} [{res.ci_low:.3f}, {res.ci_high:.3f}], z={res.z:+.2f}, p_wild={res.p_wild:.3f}")

# 2. Official XU030 / XU100 scan
scanner = RegimeScanner()
scan_res = scanner.run(ScanConfig(index="XU030", timeframes=("D", "W")))
df = scan_res.to_dataframe()
print(df[["symbol", "timeframe", "h_dfa_corrected", "z_dfa", "regime", "confidence"]].head())
```

---

## Timeframes

| Timeframe | Source | Default Window $N$ | Confirm Bars (`k_confirm`) | Notes |
|---|---|---:|---:|---|
| `D` (Primary) | Closed `1d` bars (`18:15` IST cutoff) | `250` (`--window 500` optional) | 3 | Standard daily horizon |
| `W` (Secondary) | Resampled `W-FRI` from closed `1d` | `156` (~3 years) | 2 | Closed Fridays only |
| `M` (Profile) | Resampled `ME` from closed `1d` | `120` | 1 | Flagged `low_precision` |
| `1H` *(Experimental)* | Closed `1h` bars (`--experimental`) | `480` | 4 | Overnight gaps excluded + hourly vol normalized |

Minute bars (`1m`–`30m`) and cross-session resamples (`6H`, `12H`, `3D`) are intentionally excluded due to microstructure bid-ask bounce and overnight-gap contamination.

---

## Known Limitations

1. **Short-range vs. long-range memory:** Finite-sample DFA-1 and R/S cannot fully separate strong short-range AR(1) autocorrelation from true long-range dependence (quantified explicitly in [docs/validation.md](docs/validation.md)).
2. **Observer-only:** `PERSISTENT` / `ANTI_PERSISTENT` measure statistical memory, **not** price direction or trend profitability. Always evaluate direction separately (nominal and XU100-relative returns are reported alongside memory).
3. **Data source:** Yahoo Finance data is unofficial, delayed/unverified for corporate actions, and is **not redistributed** in this repository. For production research, plug in a licensed `DataProvider` or local CSVs.

---

## Disclaimer

This software is provided strictly for quantitative research and educational purposes. It does **not** constitute investment advice under Capital Markets Board of Türkiye (SPK) regulations or any other jurisdiction. See [LICENSE](LICENSE) (MIT).
