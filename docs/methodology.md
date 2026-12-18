# Methodology

## 1. Input Preprocessing & Data Quality Gate

Given adjusted closing prices $P_0, \dots, P_N$ from **closed** BIST bars (`Europe/Istanbul`, daily cutoff `18:15 IST` after closing auction):

1. Compute log-returns $r_t = \ln(P_t / P_{t-1})$ and demean $x_t = r_t - \bar{r}$.
2. Run Data Quality (DQ) checks on the active window:
   - **Stale series:** fraction of $|r_t| < 10^{-12}$ exceeding 20% $\Rightarrow$ `quality = low`.
   - **Suspected unadjusted corporate action:** daily $|r_t| > |\ln(0.90)| + 0.025 \approx 0.1304$ for dates $\ge$ `2020-03-13` (BIST $\pm 10\%$ daily limit), or $|r_t| > |\ln(0.80)| + 0.025 \approx 0.2481$ prior to `2020-03-13` ($\pm 20\%$ limit) $\Rightarrow$ `quality = low`.
   - **Missing bars:** $>5\%$ missing beyond expected BIST trading days (allowing $\sim 5\%$ Turkish public holidays) $\Rightarrow$ `quality = warn`.
   - **Clone integrity guard:** SHA-256 hash of rounded close series compared across all fetched symbols; any collision raises `DataIntegrityError`.

---

## 2. Estimators

No clipping (`[0, 1]`) or rounding is applied to raw estimates. Estimates outside `[-0.2, 1.2]` or with OLS $R^2 < 0.85$ emit explicit `fit_warning` flags.

### 2.1 Primary: Detrended Fluctuation Analysis (DFA-1)

Following Peng et al. (1994) and Kantelhardt et al. (2001):

1. Build the integrated profile $Y(k) = \sum_{i=1}^{k} x_i$.
2. Choose log-spaced integer scales $s \in [s_{\min}, \lfloor N/4 \rfloor]$ ($s_{\min} = 10$ for $N \ge 128$, $8$ for $N < 128$, ~12–16 unique values).
3. Partition $Y$ into $N_s = \lfloor N / s \rfloor$ non-overlapping segments from the start **and** $N_s$ segments from the end (when $N \bmod s \neq 0$), ensuring the most recent bars are always used.
4. Fit an OLS line $\hat{y}_\nu$ on each segment $\nu$ via closed-form centered projection and compute:
   $$F(s) = \sqrt{\frac{1}{2 N_s} \sum_{\nu=1}^{2 N_s} \frac{1}{s} \sum_{j=1}^{s} \big(Y_{\nu, j} - \hat{y}_{\nu, j}\big)^2}$$
5. Estimate $\hat{\alpha}$ as the OLS slope of $\ln F(s)$ on $\ln s$. For fractional Gaussian noise (returns), $\alpha \approx H$; for fractional Brownian motion (integrated levels), $\alpha \approx H + 1$.

### 2.2 Secondary: Anis–Lloyd Bias-Corrected R/S

Following Anis & Lloyd (1976, Biometrika) and Weron (2002):

1. On forward + backward segments of length $n$, compute cumulative deviations from segment mean, range $R = \max(C) - \min(C)$, and **population** standard deviation $S = \text{std}(\cdot, \text{ddof}=0)$.
2. Compute exact analytical expected R/S under iid Gaussian noise (`ddof=0`):
   $$E[(R/S)_n] = \frac{\Gamma\big((n-1)/2\big)}{\sqrt{\pi}\,\Gamma(n/2)} \sum_{i=1}^{n-1} \sqrt{\frac{n - i}{i}}$$
   computed via `math.lgamma` (with asymptotic $\sqrt{2/(n\pi)}$ for $n > 340$).
3. Estimate the bias-corrected Hurst exponent:
   $$\hat{H}_{\text{AL}} = 0.5 + \text{slope}\big(\ln\overline{(R/S)}_n - \ln E[(R/S)_n] \sim \ln n\big)$$

### 2.3 Diagnostic: Generalized Hurst Exponent (GHE, $q=1,2$)

Following Di Matteo (2007), computed on the **demeaned** log-price profile $X(t) = \sum_{i \le t} (r_i - \bar{r})$ so nominal drift cannot bias $K_q(\tau)$:

$$K_q(\tau) = \langle |X(t + \tau) - X(t)|^q \rangle \propto \tau^{q H(q)}$$

averaged over $\tau_{\max} \in [5, \min(19, \lfloor N/4 \rfloor)]$.

---

## 3. Finite-Sample Null Calibration, Wild Bootstrap, and FDR

- **Gaussian Null Table (`core/_null_tables.json`):** Precomputed over $M = 5000$ iid $\mathcal{N}(0, 1)$ paths (fixed seed `20261218`) at $N \in \{64, 96, 128, 192, 250, 384, 500, 768, 1024\}$ with log-$N$ interpolation:
  $$\hat{H}^* = \hat{H} - \mu_0(N) + 0.5, \qquad z = \frac{\hat{H} - \mu_0(N)}{\sigma_0(N)}, \qquad \text{CI}_{95} \approx \hat{H}^* \pm 1.96\,\sigma_0(N)$$
- **Wild (Rademacher Sign-Flip) Bootstrap:** For each ticker, draw $M = 299$ independent Rademacher sign vectors $\varepsilon^{(b)} \in \{-1, +1\}^N$ and evaluate DFA-1 on $x_t^{(b)} = \varepsilon_t^{(b)} x_t$. This preserves $|r_t|$ (volatility clustering and heavy tails) while destroying directional memory:
  $$p_{\text{wild}} = \frac{1 + \#\{|\hat{H}_b - \bar{H}_{\text{boot}}| \ge |\hat{H} - \bar{H}_{\text{boot}}|\}}{M + 1}$$
- **Benjamini–Hochberg FDR ($q = 0.10$):** Applied across all scanned `(symbol, timeframe)` pairs using $p_{\text{wild}}$ (falling back to $p_{\text{gauss}}$ in Gaussian-only mode).

---

## 4. Regime Classification & Stateless Hysteresis

Single-bar raw signal:
- `+1` (`PERSISTENT` candidate): $z_{\text{dfa}} \ge 2.0 \;\land\; (\hat{H}^*_{\text{dfa}} - 0.5) \ge 0.05 \;\land\; z_{\text{rs\_AL}} \ge 1.0$.
- `-1` (`ANTI_PERSISTENT` candidate): symmetric negative condition.
- `0` otherwise.

Schmitt-trigger dwell state machine replayed deterministically over the trailing $L = 60 + k_{\text{confirm}}$ closed bars:
- **Entry:** requires `k_confirm` consecutive bars of `+1` (or `-1`). Default `k_confirm`: `D=3`, `W=2`, `M=1`, `1H=4`.
- **Stay:** remains active while $|z_{\text{dfa}}| \ge 1.0$ in the active direction; exits immediately to `NO_MEMORY` otherwise.
- **Direction (separate field):** reports window mean return and $t$-stat both nominally and relative to `XU100` ($r_i - r_{\text{XU100}}$).

---

## References

- Hurst, H. E. (1951). Long-term storage capacity of reservoirs. *Transactions of the American Society of Civil Engineers*, 116, 770–799.
- Anis, A. A., & Lloyd, E. H. (1976). The expected value of the adjusted rescaled Hurst range of independent normal summands. *Biometrika*, 63(1), 111–116.
- Lo, A. W. (1991). Long-term memory in stock market prices. *Econometrica*, 59(5), 1279–1313.
- Peters, E. E. (1994). *Fractal Market Analysis*. Wiley.
- Peng, C.-K., et al. (1994). Mosaic organization of DNA nucleotides. *Physical Review E*, 49(2), 1685–1689.
- Benjamini, Y., & Hochberg, Y. (1995). Controlling the false discovery rate. *JRSS-B*, 57(1), 289–300.
- Kantelhardt, J. W., et al. (2001). Detecting long-range correlations with detrended fluctuation analysis. *Physica A*, 295, 441–454.
- Weron, R. (2002). Estimating long-range dependence: finite sample properties and confidence intervals. *Physica A*, 312, 285–299.
- Di Matteo, T. (2007). Multi-scaling in finance. *Quantitative Finance*, 7(1), 21–36.
