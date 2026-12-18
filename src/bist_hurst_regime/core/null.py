"""Gaussian null calibration tables and Wild (sign-flip) bootstrap null."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from functools import lru_cache
from importlib import resources

import numpy as np
from numpy.typing import NDArray

from .dfa import dfa1_batch
from .rs import rs_anis_lloyd_batch

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class NullStats:
    """Finite-sample Gaussian null distribution summary for a given (method, N)."""

    mu0: float
    sigma0: float
    q025: float
    q975: float


@dataclass(frozen=True)
class WildBootstrapResult:
    """Result of ticker-level Rademacher sign-flip (wild) bootstrap test."""

    p_value: float
    boot_mean: float
    boot_std: float
    n_boot: int


def default_min_scale(n: int) -> int:
    """Default minimum scale aligned with precomputed null tables."""
    return 8 if n < 128 else 10


@lru_cache(maxsize=1)
def _load_raw_tables() -> dict[str, dict[str, dict[str, float]]]:
    data_file = resources.files("bist_hurst_regime.core").joinpath("_null_tables.json")
    raw = json.loads(data_file.read_text(encoding="utf-8"))
    methods = raw["methods"]
    if not isinstance(methods, dict):
        raise RuntimeError("Corrupt _null_tables.json: missing methods dict")
    return methods  # type: ignore[return-value]


def lookup_gaussian_null(method: str, n: int) -> NullStats:
    """Interpolate Gaussian null ``(mu0, sigma0, q025, q975)`` in ``ln(N)``.

    Extrapolates cleanly beyond the largest tabulated N using asymptotic
    ``sigma0 ~ 1/sqrt(N)`` scaling and ``mu0`` clamped at the boundary.
    """
    tables = _load_raw_tables()
    if method not in tables:
        raise ValueError(f"Unknown null method '{method}'. Expected one of {sorted(tables)}")

    entries = tables[method]
    sizes = sorted(int(k) for k in entries)
    log_sizes = np.log(np.array(sizes, dtype=np.float64))

    mu_arr = np.array([entries[str(s)]["mu0"] for s in sizes], dtype=np.float64)
    sd_arr = np.array([entries[str(s)]["sigma0"] for s in sizes], dtype=np.float64)
    q025_arr = np.array([entries[str(s)]["q025"] for s in sizes], dtype=np.float64)
    q975_arr = np.array([entries[str(s)]["q975"] for s in sizes], dtype=np.float64)

    n_clamped = max(n, 20)
    log_n = math.log(float(n_clamped))

    if n_clamped <= sizes[0]:
        scale_sd = math.sqrt(sizes[0] / float(n_clamped))
        mu0 = float(mu_arr[0])
        sigma0 = float(sd_arr[0] * scale_sd)
        return NullStats(
            mu0=mu0,
            sigma0=sigma0,
            q025=mu0 - 1.96 * sigma0,
            q975=mu0 + 1.96 * sigma0,
        )

    if n_clamped >= sizes[-1]:
        scale_sd = math.sqrt(sizes[-1] / float(n_clamped))
        mu0 = float(mu_arr[-1])
        sigma0 = float(sd_arr[-1] * scale_sd)
        return NullStats(
            mu0=mu0,
            sigma0=sigma0,
            q025=mu0 - 1.96 * sigma0,
            q975=mu0 + 1.96 * sigma0,
        )

    mu0 = float(np.interp(log_n, log_sizes, mu_arr))
    sigma0 = float(np.interp(log_n, log_sizes, sd_arr))
    q025 = float(np.interp(log_n, log_sizes, q025_arr))
    q975 = float(np.interp(log_n, log_sizes, q975_arr))
    return NullStats(mu0=mu0, sigma0=sigma0, q025=q025, q975=q975)


def two_sided_normal_p(z: float) -> float:
    """Exact two-sided standard normal p-value via ``math.erfc``."""
    if not math.isfinite(z):
        return float("nan")
    return float(math.erfc(abs(z) / math.sqrt(2.0)))


def wild_bootstrap_test(
    returns: NDArray[np.floating],
    observed_h: float,
    *,
    method: str = "dfa1",
    n_boot: int = 299,
    seed: int | np.random.Generator | None = 42,
    min_scale: int | None = None,
) -> WildBootstrapResult:
    """Ticker-level Rademacher sign-flip (wild) bootstrap test.

    Multiplies demeaned returns by iid ``eps_t in {-1, +1}``, preserving the
    entire ``|r_t|`` volatility-clustering and fat-tail structure while
    destroying all directional memory.
    """
    r = np.asarray(returns, dtype=np.float64)
    n = len(r)
    if not math.isfinite(observed_h) or n < 20 or n_boot < 1:
        return WildBootstrapResult(
            p_value=float("nan"),
            boot_mean=float("nan"),
            boot_std=float("nan"),
            n_boot=0,
        )

    rng = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)
    x = r - np.mean(r)
    signs = rng.choice(np.array([-1.0, 1.0], dtype=np.float64), size=(n_boot, n))
    boot_paths = signs * x[None, :]

    ms = default_min_scale(n) if min_scale is None else min_scale
    if method == "dfa1":
        boot_h = dfa1_batch(boot_paths, min_scale=ms)
    elif method == "rs_al":
        boot_h = rs_anis_lloyd_batch(boot_paths, min_scale=ms)
    else:
        raise ValueError(f"Unsupported wild bootstrap method '{method}'")

    valid = boot_h[np.isfinite(boot_h)]
    if len(valid) == 0:
        return WildBootstrapResult(
            p_value=float("nan"),
            boot_mean=float("nan"),
            boot_std=float("nan"),
            n_boot=0,
        )

    center = float(np.mean(valid))
    boot_std = float(np.std(valid, ddof=1)) if len(valid) > 1 else float("nan")
    exceed = int(np.sum(np.abs(valid - center) >= abs(observed_h - center)))
    p_val = (1.0 + exceed) / (len(valid) + 1.0)
    return WildBootstrapResult(
        p_value=float(p_val),
        boot_mean=center,
        boot_std=boot_std,
        n_boot=len(valid),
    )
