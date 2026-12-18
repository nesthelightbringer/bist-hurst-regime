"""Monte Carlo synthetic validation suite (@pytest.mark.slow)."""

from __future__ import annotations

import pytest

from bist_hurst_regime.validation import run_validation_suite


@pytest.mark.slow
@pytest.mark.parametrize("n", [250, 500])
def test_synthetic_validation_benchmark(n: int) -> None:
    rows = run_validation_suite(n=n, m=400, quick=False)
    failed = [r for r in rows if not r.passed]
    assert not failed, f"Validation failed for N={n}: " + ", ".join(
        f"{r.scenario} (mean={r.mean_h_corr:.4f}, fp={r.false_positive_rate:.1%}, note={r.note})"
        for r in failed
    )
