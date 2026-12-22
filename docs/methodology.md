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

### 2.4 Diagnostic: Lo (1991) Modified R/S Test (Short- vs. Long-Memory Separation)

Classical R/S and DFA-1 cannot distinguish true long-range dependence ($d \neq 0$) from short-range autocorrelation such as stationary $\text{AR}(1)$. Lo (1991) replaces the sample standard deviation in the R/S denominator with the Bartlett-kernel long-run standard deviation $\hat{\sigma}_q$:

1. Demean returns $d_t = r_t - \bar{r}$ and compute sample autocovariances divided by $N$ (not $N - j$, ensuring non-negativity of the Bartlett kernel):
   $$\hat{\gamma}_j = \frac{1}{N} \sum_{t=j}^{N-1} d_t d_{t-j}, \qquad \hat{\sigma}_q^2 = \hat{\gamma}_0 + 2 \sum_{j=1}^{q} \left(1 - \frac{j}{q + 1}\right) \hat{\gamma}_j$$
   If $\hat{\gamma}_0 \le 10^{-24}$ or $\hat{\sigma}_q^2 \le 10^{-12}\hat{\gamma}_0$, the estimator returns `NaN` with warning `degenerate_variance` rather than silently falling back to $\hat{\gamma}_0$.
2. Select truncation lag $q$ via Andrews' (1991) AR(1) plug-in rule using $\rho = \min(|\hat{\gamma}_1 / \hat{\gamma}_0|, 0.99)$ (taking $|\hat{\rho}_1|$ avoids collapsing negative AR(1) series to $q = 0$, which otherwise inflates false rejections to ~35% at $\phi = -0.3$):
   $$q = \min\!\left(\left\lfloor \left(\frac{3N}{2}\right)^{1/3} \left(\frac{2\rho}{1 - \rho^2}\right)^{2/3} \right\rfloor,\; \left\lfloor \frac{N}{10} \right\rfloor\right)$$
   Capping at $\lfloor N / 10 \rfloor$ emits `q_capped`.
3. Compute the modified R/S statistic $V_q = \big(\max(0, \max_k S_k) - \min(0, \min_k S_k)\big) / (\sqrt{N}\,\hat{\sigma}_q)$ where $S_k = \sum_{t=1}^{k} d_t$.
4. Evaluate the exact asymptotic range-of-Brownian-bridge distribution with $K = 20$ terms using the direct survival series for $v \ge 1$ and the dual Jacobi theta series for $0 < v < 1$ (preventing catastrophic cancellation in the lower tail):
   $$\text{SF}(v) = 2 \sum_{k=1}^{20} (4 k^2 v^2 - 1) e^{-2 k^2 v^2} \quad (v \ge 1), \qquad F(v) = \sqrt{2\pi}\,\pi^2 v^{-3} \sum_{k=1}^{20} k^2 e^{-\pi^2 k^2 / (2 v^2)} \quad (0 < v < 1)$$
   with two-sided $p$-value $p = \min\big(1, 2 \min(F(V_q), \text{SF}(V_q))\big)$.

### 2.5 Diagnostic: Semiparametric Spectral Estimators (GPH & Local Whittle)

Both estimators operate in the frequency domain on the lowest $m$ Fourier frequencies $\lambda_j = 2\pi j / N$ ($j = 1, \dots, m$), where short-memory dynamics are locally flat while long memory exhibits a spectral pole $f(\lambda) \propto \lambda^{-2d}$ ($H = d + 0.5$):

$$I(\lambda_j) = \frac{1}{2\pi N} \left| \sum_{t=0}^{N-1} (r_t - \bar{r}) e^{-i \lambda_j t} \right|^2$$

Default bandwidths are $m = \lfloor N^{0.5} \rfloor$ for GPH and $m = \lfloor N^{0.65} \rfloor$ for Local Whittle, clamped to $[4, \lfloor(N-1)/2\rfloor]$ (explicit $m$ outside this range raises `ValueError`).

- **GPH (Geweke & Porter-Hudak, 1983):** Regresses $\ln I(\lambda_j)$ on $x_j = -\ln\big(4\sin^2(\lambda_j / 2)\big)$ by OLS to obtain $\hat{d}$. Any $I(\lambda_j) \le 0$ returns `NaN` with `zero_periodogram_ordinate`. Finite-sample $\text{SE} = \pi / \sqrt{6 S_{xx}}$ is used for $\text{CI}_{95}$ and two-sided normal $p$-values (preserving nominal 5% white-noise size, whereas the asymptotic $\pi / \sqrt{24 m}$ over-rejects at 10–13% for $N \le 1000$); both SEs are reported.
- **Local Whittle (Robinson, 1995):** With $\ell_j = \ln \lambda_j - \overline{\ln \lambda}$, minimizes the strictly convex concentrated objective $R(d) = \ln\big(\frac{1}{m}\sum_{j=1}^{m} e^{2 d \ell_j} I(\lambda_j)\big)$ over $d \in [-0.49, 0.49]$ via 50 bisection iterations on the strictly increasing score function:
  $$g(d) = \frac{\sum_{j=1}^{m} e^{2 d \ell_j} I(\lambda_j) \ell_j}{\sum_{j=1}^{m} e^{2 d \ell_j} I(\lambda_j)} = 0$$
  Solutions within $10^{-6}$ of $\pm 0.49$ emit `boundary_solution`. Finite-sample $\text{SE} = 1 / \big(2\sqrt{\sum_{j=1}^{m} \ell_j^2}\big)$ (with asymptotic $1 / (2\sqrt{m})$ also reported).
- Both report $\hat{H} = \hat{d} + 0.5$, $\text{CI}_{95} = \hat{H} \pm 1.96\,\text{SE}$, and $p = 2\Phi(-|\hat{d}|/\text{SE})$.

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
- Geweke, J., & Porter-Hudak, S. (1983). The estimation and application of long memory time series models. *Journal of Time Series Analysis*, 4(4), 221–238.
- Andrews, D. W. K. (1991). Heteroskedasticity and autocorrelation consistent covariance matrix estimation. *Econometrica*, 59(3), 817–858.
- Lo, A. W. (1991). Long-term memory in stock market prices. *Econometrica*, 59(5), 1279–1313.
- Peters, E. E. (1994). *Fractal Market Analysis*. Wiley.
- Peng, C.-K., et al. (1994). Mosaic organization of DNA nucleotides. *Physical Review E*, 49(2), 1685–1689.
- Benjamini, Y., & Hochberg, Y. (1995). Controlling the false discovery rate. *JRSS-B*, 57(1), 289–300.
- Robinson, P. M. (1995). Gaussian semiparametric estimation of long range dependence. *Annals of Statistics*, 23(5), 1630–1661.
- Kantelhardt, J. W., et al. (2001). Detecting long-range correlations with detrended fluctuation analysis. *Physica A*, 295, 441–454.
- Weron, R. (2002). Estimating long-range dependence: finite sample properties and confidence intervals. *Physica A*, 312, 285–299.
- Di Matteo, T. (2007). Multi-scaling in finance. *Quantitative Finance*, 7(1), 21–36.
