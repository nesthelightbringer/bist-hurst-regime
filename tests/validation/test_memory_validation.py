"""Monte Carlo short- vs long-memory validation tests (Lo R/S, GPH, Local Whittle)."""

from __future__ import annotations

import math

import pytest

from bist_hurst_regime.validation import (
    MemoryValidationRow,
    format_memory_validation_markdown,
    run_memory_validation,
)


def test_memory_validation_helpers_smoke() -> None:
    """Fast smoke test for mc_se and markdown formatting."""
    assert MemoryValidationRow.mc_se(0.05, 2000) == pytest.approx(
        math.sqrt(0.05 * 0.95 / 2000.0), rel=1e-12
    )
    rows = run_memory_validation(n_values=(64,), m=20, seed=123)
    assert len(rows) == 7
    md = format_memory_validation_markdown(rows)
    assert "| Scenario |" in md
    assert "AR(1) phi=+0.3" in md


@pytest.mark.slow
def test_memory_validation_full_21_cells() -> None:
    """Full 21-cell (7 scenarios x N in {250, 500, 1000}) Monte Carlo validation at M=2000."""
    m = 2000
    rows = run_memory_validation(n_values=(250, 500, 1000), m=m, seed=20261218)
    assert len(rows) == 21

    by_key = {(r.scenario, r.n): r for r in rows}

    # 1. N=500 AR(1) phi=+0.3: classical R/S vs Lo R/S gap exceeds 5 combined MC SEs
    ar_pos_500 = by_key[("AR(1) phi=+0.3", 500)]
    se_classic = MemoryValidationRow.mc_se(ar_pos_500.classical_rs_rate, m)
    se_lo = MemoryValidationRow.mc_se(ar_pos_500.lo_rate, m)
    combined_se = math.sqrt(se_classic * se_classic + se_lo * se_lo)
    assert ar_pos_500.classical_rs_rate - ar_pos_500.lo_rate > 5.0 * combined_se

    # 2. Size control: Lo rejection rate <= 0.08 across all white noise and AR(1) cells
    null_scenarios = (
        "White noise (H=0.50)",
        "AR(1) phi=-0.3",
        "AR(1) phi=-0.1",
        "AR(1) phi=+0.1",
        "AR(1) phi=+0.3",
    )
    for n in (250, 500, 1000):
        for scen in null_scenarios:
            row = by_key[(scen, n)]
            assert row.lo_rate <= 0.08, f"{scen} N={n}: lo_rate={row.lo_rate:.4f} > 0.08"

    # 3. Documented limit: Lo power < 0.35 at N=250 for both fGn H=0.30 and H=0.70
    for fgn_scen in ("fGn (H=0.30)", "fGn (H=0.70)"):
        row_250 = by_key[(fgn_scen, 250)]
        assert row_250.lo_rate < 0.35, f"{fgn_scen} N=250: lo_rate={row_250.lo_rate:.4f} >= 0.35"

    # 4. Documented limit: Local Whittle still exhibits positive short-memory bias at phi=+0.3, N=250
    ar_pos_250 = by_key[("AR(1) phi=+0.3", 250)]
    assert ar_pos_250.lw_mean_d > 0.02
