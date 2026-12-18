"""Deterministically generate Gaussian null lookup tables for DFA-1 and R/S-AL.

Usage:
    python scripts/build_null_tables.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from bist_hurst_regime.core.dfa import dfa1_batch
from bist_hurst_regime.core.rs import rs_anis_lloyd_batch

SAMPLE_SIZES = [64, 96, 128, 192, 250, 384, 500, 768, 1024]
N_PATHS = 5000
SEED = 20261218


def default_min_scale(n: int) -> int:
    return 8 if n < 128 else 10


def build_tables(
    sample_sizes: list[int] | None = None,
    n_paths: int = N_PATHS,
    seed: int = SEED,
) -> dict[str, object]:
    sizes = sample_sizes or SAMPLE_SIZES
    rng = np.random.default_rng(seed)

    dfa_entries: dict[str, dict[str, float]] = {}
    rs_entries: dict[str, dict[str, float]] = {}

    for n in sizes:
        min_s = default_min_scale(n)
        # Generate in chunks of 1000 to keep peak RAM modest
        dfa_vals: list[np.ndarray] = []
        rs_vals: list[np.ndarray] = []
        remaining = n_paths
        while remaining > 0:
            batch = min(1000, remaining)
            paths = rng.standard_normal((batch, n))
            dfa_vals.append(dfa1_batch(paths, min_scale=min_s))
            rs_vals.append(rs_anis_lloyd_batch(paths, min_scale=min_s))
            remaining -= batch

        dfa_all = np.concatenate(dfa_vals)
        rs_all = np.concatenate(rs_vals)
        dfa_all = dfa_all[np.isfinite(dfa_all)]
        rs_all = rs_all[np.isfinite(rs_all)]

        dfa_entries[str(n)] = {
            "mu0": float(np.mean(dfa_all)),
            "sigma0": float(np.std(dfa_all, ddof=1)),
            "q025": float(np.quantile(dfa_all, 0.025)),
            "q975": float(np.quantile(dfa_all, 0.975)),
            "min_scale": float(min_s),
        }
        rs_entries[str(n)] = {
            "mu0": float(np.mean(rs_all)),
            "sigma0": float(np.std(rs_all, ddof=1)),
            "q025": float(np.quantile(rs_all, 0.025)),
            "q975": float(np.quantile(rs_all, 0.975)),
            "min_scale": float(min_s),
        }

    return {
        "schema_version": 1,
        "seed": seed,
        "n_paths": n_paths,
        "sample_sizes": sizes,
        "methods": {
            "dfa1": dfa_entries,
            "rs_al": rs_entries,
        },
    }


def main() -> None:
    out_path = (
        Path(__file__).resolve().parents[1]
        / "src"
        / "bist_hurst_regime"
        / "core"
        / "_null_tables.json"
    )
    payload = build_tables()
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Wrote Gaussian null tables to {out_path}")
    methods = payload["methods"]
    assert isinstance(methods, dict)
    for method_name, entries in methods.items():
        print(f"\n[{method_name}]")
        for n_str, stats in entries.items():
            print(
                f"  N={int(n_str):>4d} | mu0={stats['mu0']:.4f} | "
                f"sigma0={stats['sigma0']:.4f} | "
                f"q2.5={stats['q025']:.4f} | q97.5={stats['q975']:.4f}"
            )


if __name__ == "__main__":
    main()
