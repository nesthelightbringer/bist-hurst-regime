# VİOP Single-Stock Futures & Spot–Futures Divergence

`bist_hurst_regime.viop` adds offline-first **Borsa İstanbul VİOP** single-stock futures support: CSV contract loading, back-adjusted continuous-contract construction, expiry- and roll-aware Data Quality (DQ) checks, and paired circular block bootstrap testing for spot–futures Hurst divergence ($\Delta \hat{H}^*$).

> **Bring Your Own Data (BYOD):** `bist-hurst-regime` does not redistribute proprietary vendor feeds or binary market-data formats. All VİOP workflows operate on clean, auditable UTF-8 CSV files (single multi-contract file or one CSV per contract).

---

## 1. Borsa İstanbul VİOP Contract Specifications

Per Borsa İstanbul's published VİOP Single Stock Futures specifications:

- **Contract size:** **100 shares** of the underlying equity per standard contract (non-standard corporate-action contracts such as `N1`/`N2` may carry adjusted multipliers).
- **Contract months:** **Three concurrent contract months** listed simultaneously (near month plus the next two calendar months).
- **Expiry:** The **last business day** of the contract month.
- **Settlement type:** **Physical delivery** of the underlying shares.
- **Price field:** Daily **Settlement** price (`Settlement`, default) or last traded **Close** (`Close`). Note that when a contract has no trades on a given day, Borsa İstanbul's daily settlement price may be the previous day's settlement or a theoretical price — always inspect the liquidity DQ flags alongside `Settlement`.

Official references:
- [Borsa İstanbul — Single Stock Futures](https://borsaistanbul.com/en/markets/viop/futures/single-stock-futures)
- [Borsa İstanbul — VİOP Contract Codes](https://borsaistanbul.com/en/markets/viop/contract-specifications/contract-codes)

---

## 2. CSV Input Schema

`load_contracts(path, *, underlying=None, contracts=None, date_format="%Y-%m-%d")` accepts either:

1. **Single-file mode:** One CSV containing bars for multiple contracts (and optionally multiple underlyings).
2. **Directory mode:** A directory containing one `.csv` file per contract. If the `Contract` column is omitted in directory mode, the file stem (e.g. `F_THYAO0326.csv` → `F_THYAO0326`) is used automatically.

### Columns

| Column | Required | Notes |
|---|---|---|
| `Date` | Yes | Strict ISO `YYYY-MM-DD` unless `date_format` is passed |
| `Contract` | Yes *(optional in dir mode)* | Contract code; falls back to CSV file stem in directory mode |
| `Underlying` | Yes | Spot ticker symbol (e.g. `THYAO`, `AKBNK`, `GARAN`) |
| `Expiry` | Yes | Explicit expiry date (`YYYY-MM-DD`); **never** inferred from `Contract` code |
| `Close` | Yes | Daily closing price (strictly positive) |
| `Settlement` | Yes | Daily settlement price (strictly positive; default roll price field) |
| `Volume` | Yes | Traded contract volume (may be `NaN` if unavailable) |
| `OpenInterest` | Yes | End-of-day open interest (may be `NaN` if unavailable) |
| `Open`, `High`, `Low` | No | Optional OHLC fields |
| `Multiplier` | No | Contract multiplier (default `100.0`) |
| `Currency` | No | Currency code (default `"TRY"`) |

### Strict Validation Rules

`load_contracts()` raises `ContractDataError` (a `ValueError` subclass) on:
- Missing required columns or unparseable dates (strict parsing against `date_format`).
- Duplicate `Date` entries within the same contract.
- Non-positive (`<= 0`) or infinite prices in `Close` / `Settlement` (blank or `NaN` price cells are parsed as `NaN` and skipped by the roll engine when selecting valid bars).
- An `Expiry` or `Multiplier` value that changes across rows of the same contract.
- Duplicate `(Underlying, Expiry)` pairs across distinct contracts (for example, standard and `N1`/`N2` corporate-action contracts sharing an expiry date with different multipliers). Pass `contracts=[...]` explicitly to disambiguate.

Returned contracts are sorted strictly ascending by `Expiry`.

---

## 3. Continuous-Contract Roll Engine

`build_continuous(chain, *, rule=None, adjustment="ratio", price_field="Settlement")` splices sorted contracts into a single continuous `DataFrame` with columns:

`Close` *(adjusted)*, `RawClose` *(held contract's unadjusted price)*, `Contract`, `Expiry`, `DaysToExpiry`, `Volume`, `OpenInterest`.

### Exact Roll Convention

- The `roll_date` close belongs to the **outgoing** contract ($P_{\text{out}}$). From the very next trading bar onward, bars come from the **incoming** contract ($P_{\text{in}}$).
- On `roll_date`, the overlap factors are:
  $$\text{ratio\_factor} = \frac{P_{\text{in}}}{P_{\text{out}}}, \qquad \text{diff\_offset} = P_{\text{in}} - P_{\text{out}}$$
- Earlier segments are back-adjusted by the cumulative product (for `ratio`) or cumulative sum (for `difference`) of **all later** roll factors. The most recent contract stays equal to its raw prices.
- Under `adjustment="ratio"`, the continuous log-return on every bar — including the first bar after each roll — matches the held contract's own log-return to floating-point precision ($\approx 10^{-15}$).

### Trading Calendar & Early-Termination Guard

- The trading calendar is the sorted union of observed dates across all contracts in `chain`.
- Let $b$ be the number of business days after the last observed date up to a contract's `Expiry` ($0$ if already past expiry), and $k = \text{roll\_days\_before\_expiry}$ (default `2`).
  - If $b > k$, **no roll is generated yet** (preventing phantom rolls when a dataset ends weeks before expiry).
  - Otherwise the target roll index is $(\text{last calendar index} \le \text{expiry}) - (k - b)$.
- If no later contract has bars after the front contract, the front contract is held through expiry.

### Roll Rules (`RollRule`)

1. **`days_before_expiry`** *(default, `roll_days_before_expiry=2`)*:
   Rolls on the last common date between outgoing and incoming contracts in `(previous_roll, target]`; if none exists, uses the first common date in `(target, expiry]`.
2. **`volume_oi_crossover`** *(`crossover_metric` in `{"volume", "open_interest", "either"}`)*:
   Triggers when the incoming contract strictly exceeds the outgoing contract (`next > front`, `NaN` never triggers) at close $s$, and executes on the first common date strictly **after** the signal in `(s, deadline]` (avoiding look-ahead). If no crossover occurs before `deadline` (given by `roll_days_before_expiry`), falls back to the days rule. Rolls never reverse back to an earlier contract.

### Adjustment Methods & Safety Guards

| `adjustment` | Price formula (prior to roll) | Return identity | Risks / Guards |
|---|---|---|---|
| `"ratio"` *(default)* | $P_{\text{raw}} \times \prod_{\text{later}} (P_{\text{in}}/P_{\text{out}})$ | Exact log-return identity on every bar | Recommended for DFA-1, R/S, and spectral estimators |
| `"difference"` | $P_{\text{raw}} + \sum_{\text{later}} (P_{\text{in}} - P_{\text{out}})$ | Preserves point spreads, distorts percentage returns | Can become $\le 0$ under deep backwardation (negative carry); `continuous_log_returns()` raises `NonPositivePriceError` |
| `"none"` | $P_{\text{raw}}$ (unadjusted splice) | Contains artificial roll jumps | `continuous_log_returns()` and `estimate_divergence()` raise `UnadjustedRollError` if $\ge 1$ roll occurred |

- **Missing roll overlap:** If outgoing and incoming contracts share no valid overlapping bar on the roll window, `build_continuous()` **never** silently substitutes a factor of `1.0`. Instead it records a `missing_overlap` roll event with `NaN` factor, propagates `NaN` to all earlier adjusted prices, triggers the `missing_roll_overlap` DQ flag, and causes `continuous_log_returns()` / `estimate_divergence()` to raise `MissingRollOverlapError`.

---

## 4. VİOP Data Quality (DQ) Gate

`assess_viop_quality(chain, cc, *, as_of=None, illiquid_threshold=0.20, min_volume=1.0, min_open_interest=1.0, jump_tol=1e-6)` checks five futures-specific failure modes:

| Flag | Condition | DQ Level |
|---|---|---|
| `expired_contract` | Any contract has bars after its `Expiry`, or `as_of` is past the last held contract's `Expiry` | `LOW` |
| `missing_roll_overlap` | Any `RollEvent` has `reason == "missing_overlap"` | `LOW` |
| `illiquid_front_month` | Over **held segments only** (thin back months are ignored), share of bars below `min_volume` or `min_open_interest` exceeds `illiquid_threshold` (default 20%) | `LOW` |
| `unadjusted_roll_jump` | On the first bar after a roll, $\lvert\text{continuous return} - \text{incoming contract's own return}\rvert > \text{jump\_tol}$ (for `difference`, compares price change divided by raw price). Catches small carry jumps (e.g. ~3% on a 40% annualized carry roll) that spot-equity DQ limits (`~13%`) would miss. | `LOW` |
| `liquidity_unknown` | Both `Volume` and `OpenInterest` are completely missing (`NaN`) across held bars | `WARN` |

---

## 5. Spot–Futures Hurst Divergence & Basis

`estimate_divergence(spot_close, futures, *, spot_raw=None, window=None, n_boot=999, block_length=None, seed=42, min_n=128)` tests whether a single-stock futures contract exhibits a statistically different DFA-1 Hurst exponent than its underlying spot equity:

1. **Price-level alignment first:** Spot and futures **prices** are inner-joined on trading dates *before* computing log-returns. (Joining precomputed returns would silently mix single-day and multi-day horizons across calendar gaps.)
2. **Exact finite-sample bias cancellation:** Because both legs share identical aligned length $N$, the DFA-1 Gaussian null mean $\mu_0(N)$ cancels identically:
   $$\Delta \hat{H}^* = \hat{H}^*_{\text{fut}} - \hat{H}^*_{\text{spot}} = \hat{\alpha}_{\text{fut}} - \hat{\alpha}_{\text{spot}}$$
3. **Paired circular moving-block bootstrap:** Draws $B = 999$ sets of circular block start indices of block length $L = \lceil \sqrt{N} \rceil$ ($16$ at $N=250$, $23$ at $N=500$) and applies the **same** resampled index matrix to both legs simultaneously, preserving contemporaneous spot–futures correlation and short-range serial structure.
4. **Centred symmetric confidence interval & p-value:** With $e_b = |\Delta_b - \bar{\Delta}_{\text{boot}}|$,
   $$\text{CI}_{95} = \Delta \hat{H}^* \pm e_{(\lceil 0.95 (B+1) \rceil)}, \qquad p = \frac{1 + \#\{e_b \ge |\Delta \hat{H}^*|\}}{B + 1}$$
   By construction, $\text{CI}_{95}$ excludes $0$ if and only if $p \le 0.05$ (for $B \ge 19$).
5. **Raw basis diagnostics:** `mean_log_basis` ($\overline{\ln(F_{\text{raw}} / S_{\text{raw}})}$) and `mean_annualized_basis` ($\overline{\ln(F_{\text{raw}} / S_{\text{raw}}) \cdot 365 / \text{DaysToExpiry}}$) **always** use the held contract's unadjusted `RawClose`, never back-adjusted `Close`.

### Important Statistical Caveats

- **Empirical null rejection rate:** Under white-noise and GARCH(1,1)-$t(4)$ nulls at $L = \lceil \sqrt{N} \rceil$, empirical 5% rejection rates range from roughly **2.7% to 8.7%** (simulation SE $\approx 1.3\text{ pp}$ at $R=300$). Treat the paired bootstrap CI as an approximate finite-sample reference rather than exact 95.0% coverage.
- **Basis noise effect:** Even when futures and spot share the exact same underlying stochastic process, pure i.i.d. basis noise induces a small negative true divergence ($\Delta H^* \approx -0.015$) via microstructure-like mean reversion in the futures leg. Statistical significance in $\Delta \hat{H}^*$ therefore measures a difference in finite-sample scaling — it does **not** by itself prove different long-range memory.

---

## 6. Market Microstructure Notes & Known Limitations (`v0.2.0`)

1. **Dividend-adjusted spot closes distort basis:** Equity feeds such as Yahoo Finance often adjust historical spot `Close` prices backward for cash dividends, whereas VİOP futures `RawClose` prices reflect unadjusted spot + carry at each historical date. Passing a dividend-adjusted spot series as both return series and basis denominator systematically distorts `mean_log_basis` and `mean_annualized_basis`. Use `spot_raw` (CLI `--spot-raw-column`) to pass unadjusted spot closes for basis while keeping dividend-adjusted spot closes for log-returns.
2. **Holiday and half-day expiries:** Borsa İstanbul official calendar exceptions (religious holidays, half-day eves) can shift the final trading session of a month. The roll engine treats the **last observed trading date $\le \text{Expiry}$** in the supplied contract calendar as day 0.
3. **Daily price limits:** Borsa İstanbul's VİOP pages specify a $\pm 20\%$ daily price limit with a $\pm 10\%$ limit *"until a second notice"*. Because this threshold is subject to exchange notices, no VİOP DQ rule hardcodes a daily price limit cutoff; roll integrity is verified by exact return identity (`unadjusted_roll_jump`) instead.
4. **Intra-contract corporate actions:** `v0.2.0` does not automatically detect or adjust for splits, rights issues, or multiplier changes occurring *mid-life* inside an already-listed contract. Users must supply corporate-action-adjusted contract history and pass `contracts=[...]` if standard and `N1`/`N2` contracts coexist on the same expiry.

---

## 7. CLI & Python Examples

### CLI

```bash
# Build a ratio-adjusted continuous contract from a CSV file or directory
bist-hurst viop roll --contracts thyao_viop.csv --underlying THYAO --rule days_before_expiry --roll-days 2 --adjust ratio --out thyao_cont.csv

# Inspect continuous contract roll schedule & DQ report as strict JSON
bist-hurst viop roll --contracts viop_dir/ --rule volume_oi_crossover --crossover-metric either --format json

# Estimate spot-vs-futures Hurst divergence (with separate raw spot column for basis)
bist-hurst viop divergence \
  --spot thyao_spot.csv \
  --spot-column AdjClose \
  --spot-raw-column RawClose \
  --futures thyao_viop.csv \
  --window 250 \
  --n-boot 999 \
  --seed 42 \
  --format json
```

### Python API

```python
from bist_hurst_regime.viop import (
    RollRule,
    assess_viop_quality,
    build_continuous,
    estimate_divergence,
    generate_synthetic_viop,
    load_contracts,
)

# 1. Offline synthetic demo (zero network, 40% TRY carry)
syn = generate_synthetic_viop(underlying="THYAO", n_days=400, h=0.5, carry=0.40, seed=42)
cc = build_continuous(syn.contracts, rule=RollRule(kind="days_before_expiry", roll_days_before_expiry=2))
dq = assess_viop_quality(syn.contracts, cc)
div = estimate_divergence(syn.spot, cc, window=250, n_boot=999, seed=42)
print(
    f"{div.underlying}: H*_spot={div.h_spot:.3f}, H*_fut={div.h_futures:.3f}, "
    f"Delta={div.delta_h:+.3f} [{div.ci_low:+.3f}, {div.ci_high:+.3f}], "
    f"p={div.p_value:.3f}, ann_basis={div.mean_annualized_basis:+.1%}, DQ={dq.level.value}"
)

# 2. Load real BYOD contract CSVs (single file or directory)
# chain = load_contracts("data/viop/THYAO/", underlying="THYAO")
```
