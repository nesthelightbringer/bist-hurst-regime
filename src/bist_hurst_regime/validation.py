"""Synthetic Monte Carlo validation benchmark suite (Davies-Harte fGn, GBM, GARCH, AR(1)).

Used both by ``bist-hurst validate`` and ``tests/validation/test_synthetic_validation.py``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .core.dfa import dfa1_batch
from .core.lo_rs import lo_rs_batch
from .core.null import default_min_scale, lookup_gaussian_null, wild_bootstrap_test
from .core.regime import HysteresisConfig, raw_regime_signal
from .core.rs import rs_anis_lloyd_batch
from .core.spectral import gph_batch, local_whittle_batch
from .synthetic import (
    generate_ar1,
    generate_fgn,
    generate_garch11_t,
    generate_gbm_returns,
)


@dataclass(frozen=True)
class ValidationRow:
    """Single row of the synthetic validation benchmark report."""

    scenario: str
    n: int
    m: int
    true_h: float | None
    mean_h_corr: float
    bias: float | None
    rmse: float | None
    sd_h: float
    persistent_rate: float
    anti_persistent_rate: float
    false_positive_rate: float
    rs_al_fp_rate: float | None
    wild_fp_rate: float | None
    passed: bool
    note: str = ""


def _evaluate_paths(
    paths: np.ndarray,
    *,
    scenario: str,
    true_h: float | None,
    check_wild: bool = False,
    wild_sample: int = 120,
    seed: int = 42,
) -> tuple[ValidationRow, dict[str, float]]:
    m, n = paths.shape
    min_s = default_min_scale(n)

    h_dfa = dfa1_batch(paths, min_scale=min_s)
    h_rs = rs_anis_lloyd_batch(paths, min_scale=min_s)

    null_dfa = lookup_gaussian_null("dfa1", n)
    null_rs = lookup_gaussian_null("rs_al", n)

    h_corr = h_dfa - null_dfa.mu0 + 0.5
    z_dfa = (h_dfa - null_dfa.mu0) / null_dfa.sigma0
    z_rs = (h_rs - null_rs.mu0) / null_rs.sigma0

    cfg = HysteresisConfig()
    raw_sigs = np.array(
        [
            raw_regime_signal(float(z_dfa[i]), float(h_corr[i]), float(z_rs[i]), cfg=cfg) or 0
            for i in range(m)
        ],
        dtype=np.int64,
    )
    pers_rate = float(np.mean(raw_sigs == 1))
    anti_rate = float(np.mean(raw_sigs == -1))
    fp_rate = float(np.mean(np.abs(z_dfa) >= 1.96))
    rs_fp_rate = float(np.mean(np.abs(z_rs) >= 1.96))

    wild_fp: float | None = None
    if check_wild:
        k = min(wild_sample, m)
        rng = np.random.default_rng(seed + 999)
        wild_ps = [
            wild_bootstrap_test(
                paths[i],
                float(h_dfa[i]),
                method="dfa1",
                n_boot=199,
                seed=int(rng.integers(0, 2**31 - 1)),
                min_scale=min_s,
            ).p_value
            for i in range(k)
        ]
        wild_fp = float(np.mean(np.array(wild_ps) < 0.05))

    mean_h = float(np.mean(h_corr))
    sd_h = float(np.std(h_corr, ddof=1))
    bias = (mean_h - true_h) if true_h is not None else None
    rmse = (
        float(np.sqrt(np.mean((h_corr - true_h) ** 2))) if true_h is not None else None
    )

    extra = {
        "regime_active_rate": pers_rate + anti_rate,
        "z_fp_rate": fp_rate,
        "rs_fp_rate": rs_fp_rate,
    }
    row = ValidationRow(
        scenario=scenario,
        n=n,
        m=m,
        true_h=true_h,
        mean_h_corr=mean_h,
        bias=bias,
        rmse=rmse,
        sd_h=sd_h,
        persistent_rate=pers_rate,
        anti_persistent_rate=anti_rate,
        false_positive_rate=pers_rate + anti_rate,
        rs_al_fp_rate=rs_fp_rate,
        wild_fp_rate=wild_fp,
        passed=True,
    )
    return row, extra


def run_validation_suite(
    *,
    n: int = 250,
    m: int = 500,
    quick: bool = False,
    seed: int = 20261218,
) -> list[ValidationRow]:
    """Run the full synthetic validation benchmark suite at sample size ``n``."""
    eff_m = 200 if quick else m
    tol_mult = 1.5 if quick else 1.0
    rows: list[ValidationRow] = []

    # 1. iid Gaussian white noise (H = 0.50)
    paths_wn = generate_fgn(n, 0.50, seed=seed + 1, n_paths=eff_m)
    r1, e1 = _evaluate_paths(paths_wn, scenario="iid Gaussian (H=0.50)", true_h=0.50)
    ok1 = abs(r1.mean_h_corr - 0.50) <= 0.02 * tol_mult and e1["regime_active_rate"] <= 0.05 * tol_mult
    rows.append(ValidationRow(**{**r1.__dict__, "passed": ok1, "note": "Two-sided regime FP <= 5%"}))

    # 2. Persistent fGn (H = 0.75)
    paths_p = generate_fgn(n, 0.75, seed=seed + 2, n_paths=eff_m)
    r2, _ = _evaluate_paths(paths_p, scenario="fGn Persistent (H=0.75)", true_h=0.75)
    assert r2.bias is not None and r2.rmse is not None
    # Note: at N=250 with dual-estimator confirmation (z_dfa>=2 & z_rs>=1), power scales with N
    min_power = 0.75 if n <= 250 else 0.90
    ok2 = (
        abs(r2.bias) <= 0.05 * tol_mult
        and r2.rmse <= 0.11 * tol_mult
        and r2.persistent_rate >= min_power / (1.08 if quick else 1.0)
    )
    rows.append(
        ValidationRow(**{**r2.__dict__, "passed": ok2, "note": f"PERSISTENT power >= {min_power:.0%}"})
    )

    # 3. Anti-persistent fGn (H = 0.25)
    paths_a = generate_fgn(n, 0.25, seed=seed + 3, n_paths=eff_m)
    r3, _ = _evaluate_paths(paths_a, scenario="fGn Anti-persistent (H=0.25)", true_h=0.25)
    assert r3.bias is not None and r3.rmse is not None
    ok3 = (
        abs(r3.bias) <= 0.06 * tol_mult
        and r3.rmse <= 0.11 * tol_mult
        and r3.anti_persistent_rate >= min_power / (1.08 if quick else 1.0)
    )
    rows.append(
        ValidationRow(**{**r3.__dict__, "passed": ok3, "note": f"ANTI_PERSISTENT power >= {min_power:.0%}"})
    )

    # 4. GBM with inflationary BIST-like constant drift (mu=0.002/day, sigma=0.025)
    paths_gbm = generate_gbm_returns(n, mu=0.002, sigma=0.025, seed=seed + 4, n_paths=eff_m)
    r4, e4 = _evaluate_paths(paths_gbm, scenario="GBM drift (mu=0.2%/d)", true_h=0.50)
    ok4 = abs(r4.mean_h_corr - 0.50) <= 0.02 * tol_mult and e4["regime_active_rate"] <= 0.05 * tol_mult
    rows.append(ValidationRow(**{**r4.__dict__, "passed": ok4, "note": "Drift-invariant under demean"}))

    # 5. GBM with mid-window drift break (0 -> 0.004/day)
    paths_brk = generate_gbm_returns(
        n, mu=0.0, sigma=0.025, drift_break=(n // 2, 0.004), seed=seed + 5, n_paths=eff_m
    )
    r5, e5 = _evaluate_paths(paths_brk, scenario="GBM drift break (0->0.4%/d)", true_h=0.50)
    ok5 = e5["regime_active_rate"] <= 0.07 * tol_mult
    rows.append(
        ValidationRow(
            **{
                **r5.__dict__,
                "passed": ok5,
                "note": f"DFA FP={e5['z_fp_rate']:.1%}, R/S-AL FP={e5['rs_fp_rate']:.1%}",
            }
        )
    )

    # 6. GARCH(1,1) with Student-t(4) innovations (vol clustering + fat tails)
    paths_g = generate_garch11_t(
        n, omega=1e-5, alpha=0.08, beta=0.90, df=4.0, seed=seed + 6, n_paths=eff_m
    )
    r6, e6 = _evaluate_paths(
        paths_g,
        scenario="GARCH(1,1)-t(4) vol cluster",
        true_h=0.50,
        check_wild=True,
        wild_sample=80 if quick else 150,
        seed=seed + 6,
    )
    ok6 = (
        e6["regime_active_rate"] <= 0.08 * tol_mult
        and (r6.wild_fp_rate is not None and r6.wild_fp_rate <= 0.09 * tol_mult)
    )
    rows.append(
        ValidationRow(
            **{
                **r6.__dict__,
                "passed": ok6,
                "note": f"Wild p<0.05 rate={r6.wild_fp_rate:.1%}" if r6.wild_fp_rate is not None else "",
            }
        )
    )

    # 7. AR(1) phi=+0.20 (documented short-memory limitation)
    paths_ar_pos = generate_ar1(n, phi=0.20, seed=seed + 7, n_paths=eff_m)
    r7, _ = _evaluate_paths(paths_ar_pos, scenario="AR(1) phi=+0.20 (known limit)", true_h=None)
    ok7 = r7.mean_h_corr > 0.52
    rows.append(
        ValidationRow(
            **{
                **r7.__dict__,
                "passed": ok7,
                "note": "Short-memory shifts H* > 0.52 (sign matches +phi; documented limitation)",
            }
        )
    )

    # 8. AR(1) phi=-0.20 (documented short-memory limitation)
    paths_ar_neg = generate_ar1(n, phi=-0.20, seed=seed + 8, n_paths=eff_m)
    r8, _ = _evaluate_paths(paths_ar_neg, scenario="AR(1) phi=-0.20 (known limit)", true_h=None)
    ok8 = r8.mean_h_corr < 0.48
    rows.append(
        ValidationRow(
            **{
                **r8.__dict__,
                "passed": ok8,
                "note": "Negative short-memory shifts H* < 0.48 (sign matches -phi; documented limitation)",
            }
        )
    )

    return rows


def format_validation_markdown(rows: list[ValidationRow]) -> str:
    """Format validation results as a GitHub-flavored Markdown table."""
    lines = [
        "| Scenario | N | M | True H | Mean H* | Bias | RMSE | SD | Pers% | Anti% | Active/FP% | Status | Note |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|---|",
    ]
    for r in rows:
        th = f"{r.true_h:.2f}" if r.true_h is not None else "—"
        bias = f"{r.bias:+.4f}" if r.bias is not None else "—"
        rmse = f"{r.rmse:.4f}" if r.rmse is not None else "—"
        st = "PASS" if r.passed else "FAIL"
        lines.append(
            f"| {r.scenario} | {r.n} | {r.m} | {th} | {r.mean_h_corr:.4f} | {bias} | {rmse} | "
            f"{r.sd_h:.4f} | {r.persistent_rate:.1%} | {r.anti_persistent_rate:.1%} | "
            f"{r.false_positive_rate:.1%} | {st} | {r.note} |"
        )
    return "\n".join(lines)


_Z_0975 = 1.959963984540054


@dataclass(frozen=True)
class MemoryValidationRow:
    """Single cell of the short- vs long-memory diagnostic validation suite."""

    scenario: str
    n: int
    m: int
    true_d: float | None
    classical_rs_rate: float
    lo_rate: float
    al_rs_rate: float
    gph_mean_d: float
    gph_sd: float
    gph_rate: float
    lw_mean_d: float
    lw_sd: float
    lw_rate: float

    @staticmethod
    def mc_se(rate: float, m: int) -> float:
        """Binomial Monte Carlo standard error ``sqrt(p * (1 - p) / M)``."""
        if m <= 0 or not math.isfinite(rate):
            return float("nan")
        p = min(1.0, max(0.0, float(rate)))
        return math.sqrt(p * (1.0 - p) / float(m))


def _evaluate_memory_paths(
    paths: np.ndarray,
    *,
    scenario: str,
    true_d: float | None,
) -> MemoryValidationRow:
    arr = np.atleast_2d(np.asarray(paths, dtype=np.float64))
    m_paths, n = int(arr.shape[0]), int(arr.shape[1])
    min_s = default_min_scale(n)

    _, _, p_classical = lo_rs_batch(arr, q=0)
    _, _, p_lo = lo_rs_batch(arr, q=None)
    h_rs = rs_anis_lloyd_batch(arr, min_scale=min_s)
    null_rs = lookup_gaussian_null("rs_al", n)
    z_rs = (h_rs - null_rs.mu0) / null_rs.sigma0

    d_gph, se_gph = gph_batch(arr)
    d_lw, se_lw = local_whittle_batch(arr)

    valid_c = p_classical[np.isfinite(p_classical)]
    valid_lo = p_lo[np.isfinite(p_lo)]
    valid_rs = z_rs[np.isfinite(z_rs)]
    valid_gph = d_gph[np.isfinite(d_gph)]
    valid_lw = d_lw[np.isfinite(d_lw)]

    classical_rate = float(np.mean(valid_c < 0.05)) if len(valid_c) > 0 else float("nan")
    lo_rate = float(np.mean(valid_lo < 0.05)) if len(valid_lo) > 0 else float("nan")
    al_rs_rate = float(np.mean(np.abs(valid_rs) >= 1.96)) if len(valid_rs) > 0 else float("nan")

    gph_mean = float(np.mean(valid_gph)) if len(valid_gph) > 0 else float("nan")
    gph_sd = float(np.std(valid_gph, ddof=1)) if len(valid_gph) > 1 else float("nan")
    gph_rate = (
        float(np.mean(np.abs(valid_gph / se_gph) > _Z_0975))
        if len(valid_gph) > 0 and math.isfinite(se_gph) and se_gph > 0.0
        else float("nan")
    )

    lw_mean = float(np.mean(valid_lw)) if len(valid_lw) > 0 else float("nan")
    lw_sd = float(np.std(valid_lw, ddof=1)) if len(valid_lw) > 1 else float("nan")
    lw_rate = (
        float(np.mean(np.abs(valid_lw / se_lw) > _Z_0975))
        if len(valid_lw) > 0 and math.isfinite(se_lw) and se_lw > 0.0
        else float("nan")
    )

    return MemoryValidationRow(
        scenario=scenario,
        n=n,
        m=m_paths,
        true_d=true_d,
        classical_rs_rate=classical_rate,
        lo_rate=lo_rate,
        al_rs_rate=al_rs_rate,
        gph_mean_d=gph_mean,
        gph_sd=gph_sd,
        gph_rate=gph_rate,
        lw_mean_d=lw_mean,
        lw_sd=lw_sd,
        lw_rate=lw_rate,
    )


def run_memory_validation(
    *,
    n_values: tuple[int, ...] = (250, 500, 1000),
    m: int = 2000,
    seed: int = 20261218,
) -> list[MemoryValidationRow]:
    """Run the 7-process x len(n_values) short- vs long-memory Monte Carlo validation suite."""
    rows: list[MemoryValidationRow] = []
    for n in n_values:
        cell_specs: list[tuple[str, float | None, np.ndarray]] = [
            (
                "White noise (H=0.50)",
                0.0,
                generate_fgn(n, 0.50, seed=seed + n * 100 + 1, n_paths=m),
            ),
            (
                "AR(1) phi=-0.3",
                0.0,
                generate_ar1(n, phi=-0.3, seed=seed + n * 100 + 2, n_paths=m),
            ),
            (
                "AR(1) phi=-0.1",
                0.0,
                generate_ar1(n, phi=-0.1, seed=seed + n * 100 + 3, n_paths=m),
            ),
            (
                "AR(1) phi=+0.1",
                0.0,
                generate_ar1(n, phi=0.1, seed=seed + n * 100 + 4, n_paths=m),
            ),
            (
                "AR(1) phi=+0.3",
                0.0,
                generate_ar1(n, phi=0.3, seed=seed + n * 100 + 5, n_paths=m),
            ),
            (
                "fGn (H=0.30)",
                -0.2,
                generate_fgn(n, 0.30, seed=seed + n * 100 + 6, n_paths=m),
            ),
            (
                "fGn (H=0.70)",
                0.2,
                generate_fgn(n, 0.70, seed=seed + n * 100 + 7, n_paths=m),
            ),
        ]
        for scenario, true_d, paths in cell_specs:
            rows.append(_evaluate_memory_paths(paths, scenario=scenario, true_d=true_d))
    return rows


def format_memory_validation_markdown(rows: list[MemoryValidationRow]) -> str:
    """Format short- vs long-memory validation results as a GitHub-flavored Markdown table."""
    lines = [
        "| Scenario | N | M | True d | Classical R/S (5%) | Lo R/S (5%) | Lo MC SE | AL-R/S (5%) | GPH Mean d | GPH SD | GPH Rej% | LW Mean d | LW SD | LW Rej% |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        td = f"{r.true_d:+.1f}" if r.true_d is not None else "—"
        lo_se = MemoryValidationRow.mc_se(r.lo_rate, r.m)
        lines.append(
            f"| {r.scenario} | {r.n} | {r.m} | {td} | "
            f"{r.classical_rs_rate:.1%} | {r.lo_rate:.1%} | {lo_se:.3f} | {r.al_rs_rate:.1%} | "
            f"{r.gph_mean_d:+.4f} | {r.gph_sd:.4f} | {r.gph_rate:.1%} | "
            f"{r.lw_mean_d:+.4f} | {r.lw_sd:.4f} | {r.lw_rate:.1%} |"
        )
    return "\n".join(lines)
