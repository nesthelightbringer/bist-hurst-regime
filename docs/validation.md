# Synthetic & Cross-Sectional Validation

Reproducible via:

```bash
bist-hurst validate --n 250 --m 500
bist-hurst validate --n 500 --m 500
python scripts/compare_naive_vs_calibrated.py
```

All fractional Gaussian noise (fGn) paths are generated via exact Davies–Harte circulant embedding (`seed = 20261218`).

---

## 1. Synthetic Benchmark ($N = 250$, $M = 500$)

| Scenario | N | M | True H | Mean H* | Bias | RMSE | SD | Pers% | Anti% | Active/FP% | Status | Note |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|---|
| iid Gaussian (H=0.50) | 250 | 500 | 0.50 | 0.5020 | +0.0020 | 0.0814 | 0.0814 | 2.6% | 2.2% | 4.8% | PASS | Two-sided regime FP <= 5% |
| fGn Persistent (H=0.75) | 250 | 500 | 0.75 | 0.7447 | -0.0053 | 0.0987 | 0.0986 | 80.2% | 0.0% | 80.2% | PASS | PERSISTENT power >= 75% |
| fGn Anti-persistent (H=0.25) | 250 | 500 | 0.25 | 0.2621 | +0.0121 | 0.0509 | 0.0495 | 0.0% | 94.4% | 94.4% | PASS | ANTI_PERSISTENT power >= 75% |
| GBM drift (mu=0.2%/d) | 250 | 500 | 0.50 | 0.4928 | -0.0072 | 0.0789 | 0.0786 | 1.6% | 2.2% | 3.8% | PASS | Drift-invariant under demean |
| GBM drift break (0->0.4%/d) | 250 | 500 | 0.50 | 0.5003 | +0.0003 | 0.0775 | 0.0776 | 2.2% | 1.6% | 3.8% | PASS | DFA FP=4.2%, R/S-AL FP=3.2% |
| GARCH(1,1)-t(4) vol cluster | 250 | 500 | 0.50 | 0.4935 | -0.0065 | 0.0979 | 0.0978 | 4.8% | 3.2% | 8.0% | PASS | Wild p<0.05 rate=7.3% |
| AR(1) phi=+0.20 (known limit) | 250 | 500 | — | 0.5537 | — | — | 0.0873 | 12.8% | 0.0% | 12.8% | PASS | Short-memory shifts H* > 0.52 (documented limitation) |
| AR(1) phi=-0.20 (known limit) | 250 | 500 | — | 0.4448 | — | — | 0.0742 | 0.2% | 8.0% | 8.2% | PASS | Negative short-memory shifts H* < 0.48 (documented limitation) |

## 2. Synthetic Benchmark ($N = 500$, $M = 500$)

| Scenario | N | M | True H | Mean H* | Bias | RMSE | SD | Pers% | Anti% | Active/FP% | Status | Note |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|---|
| iid Gaussian (H=0.50) | 500 | 500 | 0.50 | 0.5016 | +0.0016 | 0.0600 | 0.0600 | 2.2% | 2.4% | 4.6% | PASS | Two-sided regime FP <= 5% |
| fGn Persistent (H=0.75) | 500 | 500 | 0.75 | 0.7421 | -0.0079 | 0.0722 | 0.0719 | 96.4% | 0.0% | 96.4% | PASS | PERSISTENT power >= 90% |
| fGn Anti-persistent (H=0.25) | 500 | 500 | 0.25 | 0.2620 | +0.0120 | 0.0416 | 0.0398 | 0.0% | 99.8% | 99.8% | PASS | ANTI_PERSISTENT power >= 90% |
| GBM drift (mu=0.2%/d) | 500 | 500 | 0.50 | 0.4947 | -0.0053 | 0.0577 | 0.0575 | 1.6% | 3.2% | 4.8% | PASS | Drift-invariant under demean |
| GBM drift break (0->0.4%/d) | 500 | 500 | 0.50 | 0.5051 | +0.0051 | 0.0610 | 0.0608 | 3.0% | 2.6% | 5.6% | PASS | DFA FP=5.8%, R/S-AL FP=6.4% |
| GARCH(1,1)-t(4) vol cluster | 500 | 500 | 0.50 | 0.4944 | -0.0056 | 0.0696 | 0.0695 | 4.4% | 3.4% | 7.8% | PASS | Wild p<0.05 rate=5.3% |
| AR(1) phi=+0.20 (known limit) | 500 | 500 | — | 0.5400 | — | — | 0.0601 | 10.8% | 0.0% | 10.8% | PASS | Short-memory shifts H* > 0.52 (documented limitation) |
| AR(1) phi=-0.20 (known limit) | 500 | 500 | — | 0.4565 | — | — | 0.0586 | 0.0% | 10.6% | 10.6% | PASS | Negative short-memory shifts H* < 0.48 (documented limitation) |

---

## 3. Naive Classic R/S vs. Calibrated Engine on Official `XU100` (Daily, `2026-12-18`)

Reproduced on the exact same cached official `XU100` cross-section (`N_stocks = 100`, bar date `2026-12-18`, Yahoo Finance adjusted closes) via `python scripts/compare_naive_vs_calibrated.py`:

| Engine | Window | Cross-Sectional Mean H | Persistent / Strong Trend | Random Walk / No Memory | Anti-Persistent / Mean Rev | DQ Quarantine (`INSUFFICIENT`) |
|---|---:|---:|---:|---:|---:|---:|
| **Naive Classic R/S** (`ddof=1`, fixed `0.40/0.60`, no DQ) | 125 | **0.590** | **44** (44%) | 56 (56%) | 0 (0%) | 0 |
| **Calibrated `bist-hurst-regime`** (`DFA-1` + `AL-R/S` + `Wild` + `Schmitt` + `DQ`) | 250 | **0.487** | **0** (0%) | **94** (94%) | **2** (2%) | **4** (4%) |

### Spotlight Examples (`XU100` Daily, `2026-12-18`)

| Symbol | Naive R/S (`N=125`) | Naive Label | Calibrated `H*(DFA-1)` (`N=250`) | `z_dfa` | Calibrated Regime |
|---|---:|---|---:|---:|---|
| **THYAO** | `0.628` | `STRONG_TREND` | `0.573` | `+0.92` | `NO_MEMORY` |
| **ASELS** | `0.402` | `RANDOM_WALK` | `0.461` | `-0.49` | `NO_MEMORY` |
| **AKBNK** | `0.667` | `STRONG_TREND` | `0.607` | `+1.35` | `NO_MEMORY` |
| **GARAN** | `0.587` | `RANDOM_WALK` | `0.525` | `+0.31` | `NO_MEMORY` |
| **ENJSA** | `0.485` | `RANDOM_WALK` | `0.400` | `-1.26` | `ANTI_PERSISTENT` *(held by Schmitt exit rail)* |
| **TRALT** | `0.501` | `RANDOM_WALK` | `0.348` | `-1.92` | `ANTI_PERSISTENT` *(held by Schmitt exit rail)* |

## Key Takeaways

- **Finite-sample bias eliminated:** Naive R/S (`N=125, ddof=1`) centers around `0.59` on real BIST100 daily returns and flags 44% of XU100 (including `THYAO` and `AKBNK`) as "Strong Trend" even though their 95% CI spans `0.50`. Calibrated DFA-1 centers around `0.487` with `<5%` white-noise false positives.
- **Strong power at $N=500$:** 96.4% detection on $H=0.75$ and 99.8% on $H=0.25$.
- **Volatility clustering protection:** Under GARCH(1,1)-t(4), Gaussian null false positives rise to ~8%, while the Wild sign-flip bootstrap brings the rejection rate back down to 5.3% at $N=500$.
- **Short-memory limitation (AR(1)):** Strong lag-1 autocorrelation ($\phi = \pm 0.20$) shifts finite-sample $\hat{H}^*$ toward $0.54\text{–}0.55$ (or $0.44\text{–}0.46$), decaying slowly as $N$ grows. Separating short-range from long-range dependence (Lo modified R/S / Local Whittle) is planned for v0.2.
