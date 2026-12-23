# bist-hurst-regime

[![Python](https://img.shields.io/badge/python-3.10%2B-3776AB)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-22C58B)](LICENSE)
[![Validation](https://img.shields.io/badge/validation-Davies--Harte%20MC%20PASS-E59A2B)](docs/validation.md)
[![CI](https://github.com/nesthelightbringer/bist-hurst-regime/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/nesthelightbringer/bist-hurst-regime/actions/workflows/ci.yml)

> Statistically calibrated Hurst exponent regime detection engine for **BIST100** equities and **VİOP** single-stock futures — **DFA-1**, **Anis–Lloyd R/S**, **GHE**, **Lo modified R/S**, **GPH & Local Whittle**, **Wild bootstrap**, **Benjamini–Hochberg FDR**, **stateless Schmitt hysteresis**, and a zero-build local **Obsidian Desk** dashboard.

[Türkçe Dokümantasyon](README.tr.md) · [Methodology](docs/methodology.md) · [Validation Benchmarks](docs/validation.md) · [VİOP Guide](docs/viop.md) · [Security](SECURITY.md)

> ⚠️ **Research & Education Only:** Not investment advice under Capital Markets Board of Türkiye (SPK) regulations or any other jurisdiction. Yahoo Finance data is unofficial and not redistributed.

<p align="center">
  <img src="docs/screenshots/eqs-screener.png" alt="Obsidian Desk — EQS Screener and Split Inspector showing dual-TF H* table with 95% CI whiskers, uPlot rolling H*(t) Schmitt hysteresis chart, and DFA-1 log-log power-law fit" width="100%">
</p>
<p align="center">
  <sub>Snapshot: Official BIST100 (XU100), D/W, bar date 2026-12-18 · Inspector: GLYHO (W) · Yahoo Finance data (unofficial) · Not investment advice</sub>
</p>

---

## Why This Library Exists

Naive Hurst exponent scanners on short financial windows (e.g., classic R/S with $N=125$, `ddof=1`, and fixed `0.40 / 0.60` cutoffs) suffer from severe finite-sample upward bias: on an identical `2026-12-18` `XU100` daily snapshot, naive R/S averages **`H = 0.590`** and flags **44% of BIST100** (including `THYAO` at `0.628` and `AKBNK` at `0.667`) as *"Strong Trend"*.

`bist-hurst-regime` fixes this systematically:

- **Six complementary pure-NumPy estimators** (zero `scipy` dependency):
  - **Primary:** Vectorized **DFA-1** (1st-order Detrended Fluctuation Analysis) with forward + backward segmentation so recent bars are never dropped.
  - **Secondary:** **Anis–Lloyd (1976) bias-corrected R/S** using population standard deviation (`ddof=0`) and exact analytical $E[(R/S)_n]$.
  - **Diagnostic:** **Generalized Hurst Exponent (GHE, $q=1,2$)** computed on the demeaned log-price profile (immune to inflationary nominal drift).
  - **Short- vs. Long-Range Memory Diagnostics (`v0.2.0`):** **Lo (1991) modified R/S** (Bartlett kernel + Andrews AR(1) lag + exact dual Jacobi theta CDF), **GPH log-periodogram**, and **Robinson (1995) Local Whittle** semiparametric estimator to separate AR(1) short-range autocorrelation from true long-range memory.
- **VİOP single-stock futures (`v0.2.0`, BYOD CSV):** Multi-contract & directory CSV loader, back-adjusted continuous-contract roll engine (`days_before_expiry` and `volume_oi_crossover`, `ratio` vs. `difference` adjustment), expiry/overlap/liquidity/roll-jump DQ gate, and **spot–futures $\Delta \hat{H}^*$ divergence** via paired circular block bootstrap ([docs/viop.md](docs/viop.md)).
- **Finite-sample calibration & multiple-testing control:**
  - Precomputed deterministic **Gaussian null tables** ($\mu_0(N), \sigma_0(N)$) giving bias-corrected $\hat{H}^*$, $z$-scores, and 95% confidence bands.
  - Ticker-level **Wild (Rademacher sign-flip) bootstrap** preserving BIST volatility clustering and fat tails (`|r_t|`) while testing directional memory.
  - Cross-sectional **Benjamini–Hochberg FDR** ($q = 0.10$) across all scanned `(symbol, timeframe)` pairs.
- **Stateless Schmitt-trigger hysteresis:** Deterministically replayed over trailing closed BIST bars (`Europe/Istanbul`, `18:15 IST` cutoff), eliminating whipsaw flips and state-file drift.
- **Official BIST100 universe (`XU100`, `XU050`, `XU030`):** Built directly from Borsa İstanbul's official equity index constituent file with official BIST sector codes (`XUSIN`, `XUMAL`, `XUHIZ`, `XUTEK`, `XBANK`, `XHOLD`, …), automatic refresh on quarterly index reviews or after 30 days (cached locally for both git and wheel installs; opt out via `--no-universe-update` or refresh on demand with `bist-hurst universe update`), and >100-day staleness warnings.
- **BIST-aware Data Quality (DQ) gate & clone guard:** Drops unclosed bars, flags stale series and suspected unadjusted corporate actions (respecting the March 2020 `±20% → ±10%` BIST price limit change), and raises `DataIntegrityError` if any two symbols share hash-identical close series.

> **Statistical Reality Check:** At $N = 250$ daily returns, the null standard error of DFA-1 is $\sigma_0 \approx 0.079$. On the `2026-12-18` `XU100` daily scan, **94/100** stocks classify as `NO_MEMORY` (including `THYAO` and `ASELS`), `2` as `ANTI_PERSISTENT`, and `4` are DQ-quarantined (`INSUFFICIENT`). **That is the statistically honest result.**

---

## Installation

```bash
git clone https://github.com/nesthelightbringer/bist-hurst-regime.git
cd bist-hurst-regime
pip install -e ".[all]"
```

Or install directly from a release tag:

```bash
pip install "bist-hurst-regime[all] @ git+https://github.com/nesthelightbringer/bist-hurst-regime@v0.2.1"
```

Optional extras:
- `yahoo`: live OHLCV fetching via `yfinance` (single-threaded batch mode with retry and SHA-256 clone guard)
- `cli`: formatted terminal tables via `rich`
- `web`: local **Obsidian Desk** web dashboard (`fastapi`, `uvicorn`, vendored `uPlot`, zero Node/CDN)
- `dev`: `pytest`, `ruff`, `mypy`, `httpx`, `build`

---

## 30-Second Quickstart

### CLI

```bash
# Verify official BIST100 / XU050 / XU030 universe integrity (use --json for machine output)
bist-hurst universe check

# Manually refresh official constituents from Borsa İstanbul (works from git or wheel installs)
bist-hurst universe update

# Run synthetic Davies-Harte Monte Carlo validation benchmark (offline)
bist-hurst validate --quick

# Run short- vs. long-range memory validation suite (Lo R/S, GPH, Local Whittle)
bist-hurst validate --suite memory --quick

# Scan official BIST100 on Daily (N=250) and Weekly (N=156) closed bars
# (auto-refreshes constituents on new quarter / >=30d; pass --no-universe-update to skip)
bist-hurst scan --index XU100 --tf D,W
bist-hurst scan --index XU100 --tf D,W --no-universe-update

# Multi-timeframe profiles & rolling H* history for THYAO and ASELS
bist-hurst ticker THYAO --tf D,W,M --history
bist-hurst ticker ASELS --tf D,W,M --history

# Scan only BIST banking sector inside XU100 and export CSV
bist-hurst scan --index XU100 --sector XBANK --tf D,W --out xbank.csv

# Bring-your-own-data CSV estimation (with optional Lo R/S + GPH + Local Whittle diagnostics)
bist-hurst estimate --csv prices.csv --column Close --diagnostics

# VİOP continuous-contract roll & spot-futures Hurst divergence (offline BYOD CSV)
bist-hurst viop roll --contracts thyao_viop.csv --rule days_before_expiry --adjust ratio --out thyao_cont.csv
bist-hurst viop divergence --spot thyao_spot.csv --futures thyao_viop.csv --window 250 --format json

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

# 2. Scan THYAO and ASELS across Daily & Weekly closed bars
scanner = RegimeScanner()
scan_res = scanner.run(ScanConfig(symbols=("THYAO", "ASELS"), timeframes=("D", "W"), save_history=False))
df = scan_res.to_dataframe()
print(df[["symbol", "timeframe", "h_dfa_corrected", "z_dfa", "p_wild", "regime", "relative_sign"]])
```

---

## Obsidian Desk (Local Web Dashboard)

`bist-hurst serve` starts a hardened loopback-only (`127.0.0.1:8080`) dashboard with **zero Node build step**, **zero external CDN/font requests**, strict CSP (`default-src 'self'; style-src 'self'`), and vendored `uPlot v1.6.31`:

- **Tab 1 (`EQS SCREENER`):** Dual-TF (`D` & `W`) high-density `24px` grid with fixed-scale 72px inline SVG `95% CI` whiskers, 3-estimator agreement pips, `NO_MEMORY` cutoff divider, and a resizable Split Inspector (`uPlot` rolling `H*(t) ± 1.96σ0` + Schmitt transition ribbon + SVG log-log `F(s) vs s`).
- **Tab 2 (`MAP & VOLCANO`):** Official BIST sector hierarchy treemap (`Main → Sub → Ticker`, equal-weighted), cross-sectional Volcano Plot (`|z_dfa|` ⇄ `-log10(p)` with BH-FDR line), and 1-click Top-25 CI Forest Plot.
- **Tab 3 (`TRANSITIONS`):** Bar-dated SQLite Schmitt transitions and DQ Quarantine Audit.
- **Keyboard-first:** `/` or `Ctrl+K` command bar (`THYAO D`, `ASELS W`, `XBANK`, `SCAN XU030 D,W`), `↑/↓` live inspector, `1/2/3` tabs, `A/F/Q/S/L/C/Y` toggles, `G` (`GRAB`) JSON/PNG/standalone-SVG export, `?` shortcut help.

<p align="center">
  <img src="docs/screenshots/map-volcano.png" alt="Obsidian Desk — BIST Sector Treemap and Cross-Sectional Volcano Plot" width="100%">
</p>

---

## Offline Validation Summary

Reproducible via `bist-hurst validate --n 250 --m 500` and `python scripts/compare_naive_vs_calibrated.py` (full tables in [docs/validation.md](docs/validation.md)):

| Test | Result |
|---|---|
| iid Gaussian White Noise ($N=250$, $M=500$) | Mean $\hat{H}^* = 0.5020$, two-sided FP = **4.8%** |
| Persistent fGn ($H=0.75$, $N=250 / 500$) | Detection power = **80.2%** / **96.4%** |
| Anti-persistent fGn ($H=0.25$, $N=250 / 500$) | Detection power = **94.4%** / **99.8%** |
| GARCH(1,1)-t(4) Vol Clustering ($N=500$) | Wild bootstrap $p<0.05$ rate = **5.3%** |
| Official `XU100` Daily (`2026-12-18`) | Naive R/S: **44% Strong Trend** (`THYAO` `0.628`) → Calibrated: **94% `NO_MEMORY`** (`THYAO` `0.573`, `ASELS` `0.461`), **4 DQ-quarantined** |

---

## Timeframes

| Timeframe | Source | Default Window $N$ | Confirm Bars (`k_confirm`) | Notes |
|---|---|---:|---:|---|
| `D` (Primary) | Closed `1d` bars (`18:15` IST cutoff) | `250` (`--window 500` optional) | 3 | Standard daily horizon |
| `W` (Secondary) | Resampled `W-FRI` from closed `1d` | `156` (~3 years) | 2 | Closed Fridays only |
| `M` (Profile) | Resampled `ME` from closed `1d` | `120` | 1 | Flagged `low_precision` |
| `1H` *(Experimental)* | Closed `1h` bars (`--experimental`) | `480` | 4 | Overnight gaps excluded + hourly vol normalized |

Minute bars (`1m`–`30m`) and cross-session resamples (`6H`, `12H`, `3D`) are excluded due to bid-ask bounce and overnight-gap contamination.

---

## Roadmap

- **v0.1 (shipped):** Official **BIST100 spot equities** (`XU100`/`XU050`/`XU030` with quarterly/interim auto-refresh), `D`/`W`/`M` + experimental `1H`, pure-NumPy calibrated core, CLI, and Obsidian Desk local dashboard.
- **v0.2 (current):** **VİOP single-stock futures** (`bist_hurst_regime.viop` — BYOD CSV loader, back-adjusted continuous-contract roll engine, expiry/roll-jump DQ gate, paired circular block bootstrap spot–futures $\Delta \hat{H}^*$ divergence) and **short- vs. long-range memory diagnostics** (**Lo modified R/S**, **GPH**, and **Local Whittle** estimators with Monte Carlo validation tables).
- **Later:** Licensed `DataProvider` plugins, point-in-time historical `XU100` backtesting, and market-wide Hurst breadth index.

---

## Contributors

- [@nesthelightbringer](https://github.com/nesthelightbringer) *(maintainer)*
- [@adecust](https://github.com/adecust)

See [CONTRIBUTING.md](CONTRIBUTING.md) for development setup and offline quality gates.

---

## License & Disclaimer

MIT License — see [LICENSE](LICENSE). This software is strictly for quantitative research and educational purposes and does **not** constitute investment advice under SPK regulations.
