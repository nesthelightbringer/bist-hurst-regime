# Synthetic & Cross-Sectional Validation

Reproducible via:

```bash
bist-hurst validate --n 250 --m 500
bist-hurst validate --n 500 --m 500
bist-hurst validate --suite memory --m 5000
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

---

## 4. Short- vs. Long-Memory Diagnostics Benchmark (Lo R/S, GPH, Local Whittle)

Regenerated from shipped code via `run_memory_validation(n_values=(250, 500, 1000), m=5000, seed=20261218)` (`bist-hurst validate --suite memory --m 5000`). "Classical R/S" evaluates Lo's statistic $V$ with $q = 0$ under the exact same Brownian-bridge range distribution; `AL-R/S` reports two-sided $|z_{\text{AL}}| \ge 1.96$; GPH and Local Whittle use their finite-sample standard errors for two-sided 5% tests.

| Scenario | N | M | True d | Classical R/S (5%) | Lo R/S (5%) | Lo MC SE | AL-R/S (5%) | GPH Mean d | GPH SD | GPH Rej% | LW Mean d | LW SD | LW Rej% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| White noise (H=0.50) | 250 | 5000 | +0.0 | 6.6% | 5.6% | 0.003 | 4.9% | +0.0061 | 0.2151 | 4.9% | -0.0090 | 0.1007 | 6.0% |
| AR(1) phi=-0.3 | 250 | 5000 | +0.0 | 36.1% | 3.7% | 0.003 | 19.8% | -0.0057 | 0.2167 | 4.9% | -0.0307 | 0.1004 | 6.8% |
| AR(1) phi=-0.1 | 250 | 5000 | +0.0 | 12.4% | 6.2% | 0.003 | 5.9% | -0.0038 | 0.2209 | 4.9% | -0.0206 | 0.1012 | 6.5% |
| AR(1) phi=+0.1 | 250 | 5000 | +0.0 | 6.7% | 5.6% | 0.003 | 6.9% | +0.0040 | 0.2154 | 5.0% | +0.0043 | 0.1012 | 5.8% |
| AR(1) phi=+0.3 | 250 | 5000 | +0.0 | 19.7% | 4.1% | 0.003 | 23.3% | +0.0158 | 0.2156 | 5.0% | +0.0505 | 0.0993 | 8.0% |
| fGn (H=0.30) | 250 | 5000 | -0.2 | 88.7% | 27.5% | 0.006 | 71.1% | -0.2028 | 0.2201 | 14.5% | -0.2252 | 0.1032 | 61.3% |
| fGn (H=0.70) | 250 | 5000 | +0.2 | 60.4% | 14.0% | 0.005 | 59.9% | +0.2046 | 0.2183 | 14.6% | +0.1992 | 0.1027 | 54.0% |
| White noise (H=0.50) | 500 | 5000 | +0.0 | 6.5% | 6.0% | 0.003 | 5.4% | +0.0030 | 0.1726 | 5.4% | -0.0077 | 0.0774 | 6.3% |
| AR(1) phi=-0.3 | 500 | 5000 | +0.0 | 34.6% | 3.9% | 0.003 | 26.7% | -0.0035 | 0.1669 | 4.5% | -0.0190 | 0.0785 | 6.8% |
| AR(1) phi=-0.1 | 500 | 5000 | +0.0 | 11.0% | 6.1% | 0.003 | 7.0% | +0.0026 | 0.1703 | 5.1% | -0.0111 | 0.0769 | 6.0% |
| AR(1) phi=+0.1 | 500 | 5000 | +0.0 | 6.8% | 5.7% | 0.003 | 7.4% | -0.0005 | 0.1708 | 5.4% | -0.0003 | 0.0769 | 5.3% |
| AR(1) phi=+0.3 | 500 | 5000 | +0.0 | 21.5% | 4.0% | 0.003 | 29.2% | +0.0046 | 0.1685 | 4.7% | +0.0294 | 0.0760 | 6.9% |
| fGn (H=0.30) | 500 | 5000 | -0.2 | 96.0% | 38.7% | 0.007 | 96.4% | -0.1976 | 0.1722 | 20.8% | -0.2164 | 0.0782 | 81.7% |
| fGn (H=0.70) | 500 | 5000 | +0.2 | 77.6% | 26.0% | 0.006 | 86.5% | +0.2027 | 0.1688 | 22.2% | +0.1966 | 0.0778 | 74.3% |
| White noise (H=0.50) | 1000 | 5000 | +0.0 | 6.1% | 5.7% | 0.003 | 5.1% | +0.0031 | 0.1360 | 4.8% | -0.0018 | 0.0583 | 5.3% |
| AR(1) phi=-0.3 | 1000 | 5000 | +0.0 | 34.7% | 4.2% | 0.003 | 33.9% | -0.0013 | 0.1352 | 4.7% | -0.0129 | 0.0590 | 6.5% |
| AR(1) phi=-0.1 | 1000 | 5000 | +0.0 | 9.4% | 5.4% | 0.003 | 8.1% | +0.0024 | 0.1360 | 4.7% | -0.0072 | 0.0587 | 5.5% |
| AR(1) phi=+0.1 | 1000 | 5000 | +0.0 | 7.3% | 5.5% | 0.003 | 8.8% | +0.0022 | 0.1351 | 4.7% | +0.0004 | 0.0593 | 5.6% |
| AR(1) phi=+0.3 | 1000 | 5000 | +0.0 | 25.1% | 5.2% | 0.003 | 39.0% | +0.0069 | 0.1361 | 5.1% | +0.0193 | 0.0588 | 7.0% |
| fGn (H=0.30) | 1000 | 5000 | -0.2 | 99.4% | 54.6% | 0.007 | 100.0% | -0.2003 | 0.1382 | 29.7% | -0.2112 | 0.0585 | 95.4% |
| fGn (H=0.70) | 1000 | 5000 | +0.2 | 89.3% | 40.3% | 0.007 | 99.0% | +0.2037 | 0.1385 | 32.8% | +0.2012 | 0.0598 | 92.2% |

### Documented Diagnostic Limitations

1. **Low finite-sample power of Lo's test at $N = 250$:** At $N = 250$, Lo modified R/S achieves only **14.0%** power at $H = 0.70$ (MC SE `0.005`) and **27.5%** at $H = 0.30$ (MC SE `0.006`), rising to 26.0% / 38.7% at $N = 500$ and 40.3% / 54.6% at $N = 1000$. Failure to reject under Lo's test is therefore **not** evidence of absence of long memory; Lo R/S is a conservative short-memory filter rather than a high-power detector.
2. **Lower-tail skew in Lo's white-noise rejections:** Under iid Gaussian white noise ($M = 5000$), Lo's two-sided rejections fall predominantly in the lower tail ($F(V_q) < 0.025$):
   - $N = 250$: **5.6%** total = **4.4%** lower tail vs. **1.1%** upper tail.
   - $N = 500$: **6.0%** total = **4.6%** lower tail vs. **1.5%** upper tail.
   - $N = 1000$: **5.7%** total = **3.6%** lower tail vs. **2.1%** upper tail.
3. **Short-memory leakage in Local Whittle at small $N$:** With default bandwidth $m = \lfloor N^{0.65} \rfloor$, Local Whittle achieves much higher long-memory power than GPH (54.0%–61.3% at $N = 250$, 92.2%–95.4% at $N = 1000$), but retains a positive finite-sample bias of **+0.0505** (8.0% rejection) under $\text{AR}(1)$ $\phi = +0.3$ at $N = 250$ (decaying to `+0.0294` at $N = 500$ and `+0.0193` at $N = 1000$). Conversely, GPH ($m = \lfloor N^{0.5} \rfloor$) stays nearly unbiased (`+0.0158` at $N = 250$, 5.0% rejection) at the cost of roughly double the standard error and lower power.

## Key Takeaways

- **Finite-sample bias eliminated:** Naive R/S (`N=125, ddof=1`) centers around `0.59` on real BIST100 daily returns and flags 44% of XU100 (including `THYAO` and `AKBNK`) as "Strong Trend" even though their 95% CI spans `0.50`. Calibrated DFA-1 centers around `0.487` with `<5%` white-noise false positives.
- **Strong power at $N=500$:** 96.4% detection on $H=0.75$ and 99.8% on $H=0.25$.
- **Volatility clustering protection:** Under GARCH(1,1)-t(4), Gaussian null false positives rise to ~8%, while the Wild sign-flip bootstrap brings the rejection rate back down to 5.3% at $N=500$.
- **Short-memory separation (`v0.2.0`):** Strong lag-1 autocorrelation ($\phi = \pm 0.20\text{–}0.30$) inflates classical R/S (19.7%–36.1% false rejections) and shifts finite-sample DFA-1 $\hat{H}^*$ toward $0.54\text{–}0.55$ (or $0.44\text{–}0.46$). Lo modified R/S (3.7%–6.2% across all white-noise and AR(1) cells), GPH (4.5%–5.4% size), and Local Whittle are now available via `bist-hurst estimate --diagnostics` and `bist-hurst validate --suite memory` to cross-check whether an apparent persistence signal survives short-memory adjustment.
